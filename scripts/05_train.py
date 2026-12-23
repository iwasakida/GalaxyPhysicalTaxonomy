"""Train and score shared/private CNN–MLP pilot representations."""
import copy

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.linalg import orthogonal_procrustes
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from common import atomic_parquet, context, pcs, record
from modeling import OBS, readout, retrieval, standardizer
from multimodal import GalaxyEncoder, loss_terms, normalized


def epoch(model, dataset, batches, cfg, weights, optimizer=None):
    values, counts = [], []
    model.train(optimizer is not None)
    with torch.set_grad_enabled(optimizer is not None):
        for batch in batches:
            if len(batch) < 2:
                continue
            terms = loss_terms(model, *(x[batch] for x in dataset), cfg["temperature"])
            loss = terms @ weights
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            values.append(torch.cat((loss.detach().reshape(1), terms.detach())))
            counts.append(len(batch))
    return np.average(torch.stack(values).cpu().numpy(), axis=0, weights=counts)


def train(dataset, tr, va, settings, seed, dim, weight, out):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = dataset[0].device
    model = GalaxyEncoder(dim, settings["private_dim"], dataset[0].shape[-1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"])
    weights = torch.tensor([settings["weights"][0], settings["weights"][1], settings["weights"][1], weight],
                           device=device)
    va = torch.as_tensor(va, device=device)
    all_rows, best, best_epoch = [], np.inf, 0
    best_state = None
    for index in range(1, settings["epochs"] + 1):
        shuffled = torch.as_tensor(rng.permutation(tr), device=device)
        batches = shuffled.split(settings["batch_size"])
        tr_loss = epoch(model, dataset, batches, settings, weights, optimizer)
        # Keep the validation candidate set fixed for all architectures and seeds.
        va_loss = epoch(model, dataset, [va], settings, weights)
        for name, values in (("train", tr_loss), ("validation", va_loss)):
            all_rows.append(dict(epoch=index, split=name, **dict(zip(
                ["total", "infonce", "image_mse", "spectrum_mse", "cross_covariance"], values))))
        if settings.get("verbose_epochs"):
            print(f"seed={seed} epoch={index} train={tr_loss[0]:.5f} inner={va_loss[0]:.5f}", flush=True)
        if va_loss[0] < best - 1e-5:
            best = va_loss[0]
            best_epoch = index
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        if index - best_epoch >= settings["patience"]:
            break
    model.load_state_dict(best_state)
    torch.save({"weights": best_state, "dimensions": dim, "private": settings["private_dim"],
                "width": dataset[0].shape[-1], "epoch": best_epoch, "training_device": str(device)}, out / "model.pt")
    pd.DataFrame(all_rows).to_csv(out / "learning_curve.csv", index=False)
    model.eval()
    coordinates = []
    with torch.no_grad():
        for start in range(0, len(dataset[0]), 512):
            ci, ui, cs, us = model(*(x[start:start + 512] for x in dataset))
            ci, cs = normalized(ci), normalized(cs)
            c = (ci + cs) / 2
            coordinates.append([a.cpu().numpy() for a in (c, ci, ui, cs, us)])
    return best_epoch, best, [np.concatenate(cols) for cols in zip(*coordinates)]


def options(parser):
    parser.add_argument("--skip-existing", action="store_true")


def main():
    args, cfg, run, _ = context(options)
    torch.set_num_threads(2)
    b, t = cfg["baseline"], cfg["training"]
    frame = pd.read_parquet(run / "features.parquet")
    arrays = np.load(run / "image_arrays.npz", allow_pickle=False)
    if not np.array_equal(arrays["targetid"], frame.targetid):
        raise ValueError("Image and feature order differ")
    tr = np.flatnonzero(frame.split.eq("train"))
    va = np.flatnonzero(frame.split.eq("validation"))
    if len(tr) < 64 or len(va) < 16:
        raise ValueError("Paired samples too sparse for neural pilot")
    block = 4
    n, channels, h, w = arrays["linear"].shape
    shape = (n, channels, h // block, block, w // block, block)
    mask = arrays["mask"]
    linear = np.arcsinh(arrays["linear"] / arrays["scale"][None, :, None, None])
    counts = mask.reshape(shape).sum(axis=(3, 5))
    image = np.where(mask, linear, 0).reshape(shape).sum(axis=(3, 5)) / np.maximum(counts, 1)
    spec = frame[pcs(cfg["spectral_seed"])].to_numpy(float)
    spec_scaler = StandardScaler().fit(spec[tr])
    obs = frame[OBS].to_numpy()
    image_nuisance = frame[["aperture_r_mag", "r50_px"]].to_numpy()
    spec_nuisance = frame[["z", "continuum_snr"]].to_numpy()
    image_cols = [c for c in frame if c.startswith(("ann_", "color_", "c_", "asym_", "img_pc"))]
    img_feat = frame[image_cols].to_numpy()
    dataset = (torch.tensor(image, dtype=torch.float32), torch.tensor(counts > 0),
               torch.tensor(spec_scaler.transform(spec), dtype=torch.float32))
    root = run / "neural"
    root.mkdir(exist_ok=True)
    joblib.dump({"spec_scaler": spec_scaler, "asinh_scale": arrays["scale"], "block": block,
                 "spec_columns": pcs(cfg["spectral_seed"])}, root / "transforms.joblib")
    results = []
    settings = [(dim, t["weights"][2]) for dim in t["common_dims"]] + [(4, 0.0)]
    for dim, weight in settings:
        for seed in t["seeds"]:
            name = f"c{dim}-cov{weight:g}-seed{seed}"
            out = root / name
            out.mkdir(exist_ok=True)
            path = out / "summary.json"
            if args.skip_existing and path.exists():
                import json
                results.append(json.loads(path.read_text()))
                continue
            best_epoch, best, coords = train(dataset, tr, va, t, seed, dim, weight, out)
            c, ci, ui, cs, us = coords
            table = frame[["targetid", "split", "healpix"]].copy()
            for prefix, values in zip(("common", "img_common", "img_private", "spec_common", "spec_private"), coords):
                for i, column in enumerate(values.T, start=1):
                    table[f"{prefix}_{i}"] = column
            atomic_parquet(table, out / "coordinates.parquet")
            fused = np.column_stack([c, ui, us])
            joint = np.column_stack([img_feat, spec])
            scaler = standardizer().fit(joint[tr])
            standardized = scaler.transform(joint)
            pca = PCA(n_components=fused.shape[1], random_state=seed).fit(standardized[tr])
            variants = {
                "obs": obs,
                "D_concat": np.column_stack([obs, joint]),
                "D_dimension_matched": np.column_stack([obs, pca.transform(standardized)]),
                "shared": np.column_stack([obs, c]),
                "specific": np.column_stack([obs, ui, us]),
                "all": np.column_stack([obs, fused]),
                "image_native": np.column_stack([image_nuisance, ci, ui]),
                "image_native_obs": image_nuisance,
                "image_native_features": np.column_stack([image_nuisance, img_feat]),
                "spec_native": np.column_stack([spec_nuisance, cs, us]),
                "spec_native_raw": np.column_stack([spec_nuisance, spec]),
            }
            predictions, scores, models = readout(frame, variants, b)
            if predictions:
                atomic_parquet(pd.concat(predictions, ignore_index=True), out / "predictions.parquet")
                pd.DataFrame(scores).to_csv(out / "metrics.csv", index=False)
            joblib.dump(models, out / "readouts.joblib")
            def transfer(a, target):
                predictor = make_pipeline(standardizer(), Ridge(alpha=b["ridge_alpha"]))
                predictor.fit(a[tr], target[tr])
                return float(r2_score(target[va], predictor.predict(a[va])))
            diag = {
                "run": name, "common_dim": dim, "cov_weight": weight, "seed": seed, "epoch": best_epoch,
                "validation_training_objective": float(best), **retrieval(frame.iloc[va], ci[va], cs[va], b),
                "mass_readout": scores,
                "variance_validation": {p: a[va].var(axis=0).tolist() for p, a in zip(
                    ("common", "img_common", "img_private", "spec_common", "spec_private"), coords)},
                "validation_r2_image_to_spec_latent": transfer(np.column_stack([ci, ui]), spec),
                "validation_r2_spec_to_img_features": transfer(np.column_stack([cs, us]), img_feat[:, -8:]),
                "validation_r2_shared_to_z": transfer(c, frame.z.to_numpy()),
                "validation_r2_shared_to_snr": transfer(c, frame.continuum_snr.to_numpy()),
            }
            record(path, diag)
            results.append(diag)
            print(name, best_epoch, round(best, 3), diag["recall_img_to_spec"], flush=True)
    record(root / "training_summary.json", results)
    for dim in t["common_dims"]:
        weight = t["weights"][2]
        tables = [pd.read_parquet(root / f"c{dim}-cov{weight:g}-seed{s}" / "coordinates.parquet") for s in t["seeds"]]
        base = tables[0]
        columns = [c for c in base if c.startswith(("common_", "img_common_", "img_private_", "spec_common_", "spec_private_"))]
        all_seeds = [base[columns].to_numpy()]
        for tab in tables[1:]:
            if not tab.targetid.equals(base.targetid):
                raise ValueError("Neural seed identifiers differ")
            aligned = tab[columns].to_numpy().copy()
            for prefix in ("common_", "img_common_", "img_private_", "spec_common_", "spec_private_"):
                k = [i for i, c in enumerate(columns) if c.startswith(prefix)]
                x = aligned[:, k]
                y = base.iloc[:, base.columns.get_indexer([columns[i] for i in k])].to_numpy()
                cmx, cmy = x[tr].mean(0), y[tr].mean(0)
                rotation, _ = orthogonal_procrustes(x[tr] - cmx, y[tr] - cmy)
                aligned[:, k] = (x - cmx) @ rotation + cmy
            all_seeds.append(aligned)
        agreement = base[["targetid", "split", "healpix"]].copy()
        for c, s in zip(columns, np.std(all_seeds, axis=0, ddof=1).T):
            agreement[f"seed_sd_{c}"] = s
        atomic_parquet(agreement, root / f"seed_dispersion_c{dim}.parquet")


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
