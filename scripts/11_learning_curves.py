"""Compare nested training sizes with an unchanged sky-held-out validation set."""
from argparse import ArgumentParser
from importlib import import_module
import json
from pathlib import Path

from astropy.io import fits
from joblib import dump
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch

from common import atomic_parquet, context, pcs, record
from modeling import OBS, RegularizedCCA, readout, retrieval, standardizer

BASELINE = import_module("03_features")
NEURAL = import_module("05_train")


def context_args(parser: ArgumentParser):
    parser.add_argument("--mode", choices=["catalog", "image"], required=True)
    parser.add_argument("--neural", action="store_true")
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu",
                        help="Device for the neural encoder without changing its training settings")
    parser.add_argument("--max-size", type=int)
    parser.add_argument("--min-size", type=int, default=128)
    parser.add_argument("--append", action="store_true")


def assembled_images(run, manifest, nval, max_size):
    files = sorted((run / "image_shards").glob("part-*.parquet"))
    frames = []
    for path in files:
        summary = pd.read_parquet(path, columns=["targetid", "split", "sample_order", "status"])
        if ((summary.split.eq("train") & summary.sample_order.le(max_size * 2)) |
            (summary.split.eq("validation") & summary.sample_order.le(nval))).any():
            frames.append(pd.read_parquet(path))
    if not frames:
        raise ValueError("No image shards available")
    distributed = pd.concat(frames, ignore_index=True).drop_duplicates("targetid", keep="last")
    reuse = run / "pilot_reused.parquet"
    frames = distributed
    if reuse.exists():
        pilot = pd.read_parquet(reuse)
        # Retain successful pilot objects first and keep the fixed validation queue intact.
        frames = pd.concat([pilot.loc[pilot.status.eq("ok")], distributed], ignore_index=True)
        frames = frames.drop_duplicates("targetid", keep="first")
    val = frames.loc[frames.split.eq("validation") & frames.sample_order.le(nval)]
    if len(val) != nval:
        raise ValueError(f"Fixed validation queue is incomplete ({len(val)}/{nval})")
    passed = val.loc[val.status.eq("ok")].sort_values("sample_order")
    freeze = run / "fixed_image_validation.parquet"
    if not freeze.exists():
        atomic_parquet(passed[["targetid", "sample_order"]], freeze)
    fixed = pd.read_parquet(freeze).targetid
    if not fixed.isin(passed.targetid).all():
        raise ValueError("A checked validation cutout was lost")
    tr = frames.loc[frames.split.eq("train") & frames.status.eq("ok")].sort_values("sample_order").head(max_size)
    selected = pd.concat([tr, passed.loc[passed.targetid.isin(fixed)]], ignore_index=True)
    return manifest.drop(columns="sample_order").merge(selected, on=["targetid", "split"], validate="one_to_one",
                                                      sort=False).sort_values(["split", "sample_order"]).reset_index(drop=True)


def catalog_data(manifest, raw):
    labeled = manifest.loc[manifest.group_match.fillna(False) & manifest.group_logmstar.notna()]
    path = raw / "bgs-groups-dr1-v1.0.fits"
    with fits.open(path, memmap=True) as f:
        src = f["GALAXIES"].data
        keep = np.isin(src["TARGETID"], labeled.targetid.to_numpy()) & (src["Z_ASSIGNED_FLAG"] == 0)
        sub = src[keep]
        phot = pd.DataFrame({"targetid": sub["TARGETID"].astype(np.int64), "group_color_gr": sub["G_R"].astype(float),
                             "catalog_z": sub["Z"].astype(float)})
    phot = phot.loc[~phot.targetid.duplicated(keep=False)]
    joined = manifest.merge(phot, on="targetid", how="left", validate="one_to_one")
    if not (joined.loc[joined.group_match.fillna(False), "z"] -
            joined.loc[joined.group_match.fillna(False), "catalog_z"]).abs().le(1e-4).all():
        raise ValueError("Official group catalog redshift mismatch")
    return joined.sort_values(["split", "sample_order"]).reset_index(drop=True)


def group_bootstrap(errors, blocks, repeats, seed):
    _, order = np.unique(blocks, return_inverse=True)
    count = np.bincount(order)
    sums = np.bincount(order, weights=errors)
    rng = np.random.default_rng(seed)
    scores = np.empty(repeats)
    for begin in range(0, repeats, 32):
        stop = min(begin + 32, repeats)
        draws = rng.integers(len(count), size=(stop - begin, len(count)))
        scores[begin:stop] = sums[draws].sum(1) / count[draws].sum(1)
    return np.quantile(scores, [.025, .975]).tolist()


def compare(frame, image, spec, obs, cfg, n):
    training = frame.split.eq("train").to_numpy()
    validation = ~training
    b = cfg["baseline"]
    joint = np.column_stack([image, spec])
    cca = RegularizedCCA(b["cca_components"], b["cca_regularization"], b["ridge_alpha"]).fit(image[training], spec[training])
    common, ri, rs = cca.transform(image, spec)
    ci, cs = cca.project(image, spec)
    options = {"A_conditions": obs, "B_image_or_photometry": np.column_stack([obs, image]),
               "C_spectrum": np.column_stack([obs, spec]), "D_concat": np.column_stack([obs, joint]),
               "E_cca_residual": np.column_stack([obs, common, ri, rs])}
    predictions, results, algorithms = readout(frame, options, b)
    query = retrieval(frame.loc[validation], ci[validation], cs[validation], b) if "aperture_r_mag" in frame else {}
    return predictions, results, query, {"readouts": algorithms, "cca": cca}


def neural_options(frame, image32, mask32, spec, obs, image_features, cfg, n, out, device):
    tr = np.flatnonzero(frame.split.eq("train"))
    training_blocks = frame.iloc[tr].healpix.to_numpy()
    shuffled = np.random.default_rng(cfg["seed"]).permutation(np.unique(training_blocks))
    nblocks = min(len(shuffled) - 1, max(6, len(shuffled) // 8))
    stopping = np.flatnonzero(frame.split.eq("train") & frame.healpix.isin(shuffled[:nblocks]))
    fit_ids = tr[~np.isin(tr, stopping)]
    if len(fit_ids) < 64 or len(stopping) < 10:
        return [], [], []
    if len(stopping) > 384:
        stopping = np.random.default_rng(cfg["seed"]).choice(stopping, 384, replace=False)
    spec_scaler = StandardScaler().fit(spec[fit_ids])
    joint = np.column_stack([image_features, spec])
    joint_scaler = standardizer().fit(joint[tr])
    standardized = joint_scaler.transform(joint)
    compressed = PCA(n_components=8, random_state=cfg["seed"]).fit(standardized[tr])
    dataset = (torch.tensor(image32, dtype=torch.float32, device=device),
               torch.tensor(mask32, dtype=torch.bool, device=device),
               torch.tensor(spec_scaler.transform(spec), dtype=torch.float32, device=device))
    settings = cfg["training"] | {"epochs": 25, "patience": 5, "verbose_epochs": n >= 32768}
    all_predictions, all_scores, diagnostics = [], [], []
    for seed in cfg["scale"]["curve_seeds"]:
        model_dir = out / "cnn" / f"n{n}-seed{seed}"
        model_dir.mkdir(parents=True, exist_ok=True)
        epoch, best, (c, ci, ui, cs, us) = NEURAL.train(dataset, fit_ids, stopping, settings, seed, 4,
                                                       settings["weights"][2], model_dir)
        modes = {"F_joint": np.column_stack([obs, c, ui, us]),
                 "F_shared": np.column_stack([obs, c]),
                 "F_image_native": np.column_stack([frame[["aperture_r_mag", "r50_px"]], ci, ui]),
                 "F_spectrum_native": np.column_stack([frame[["z", "continuum_snr"]], cs, us]),
                 "D_pca8": np.column_stack([obs, compressed.transform(standardized)])}
        predictions, scores, models = readout(frame, modes, cfg["baseline"])
        all_predictions += [p.assign(seed=seed) for p in predictions]
        all_scores += [s | {"seed": seed} for s in scores]
        va = frame.split.eq("validation").to_numpy()
        diagnostics.append({"seed": seed, "n_train_encoder": len(fit_ids), "n_stopping": len(stopping),
                            "best_epoch": epoch, "inner_loss": best, "training_device": device, **retrieval(frame.loc[va], ci[va], cs[va], cfg["baseline"])})
        dump({"spec_scaler": spec_scaler, "readouts": models, "concat_scaler": joint_scaler,
              "concat_pca": compressed}, model_dir / "transforms.joblib")
        print(f"n={n} CNN seed={seed} epoch={epoch}", flush=True)
    return all_predictions, all_scores, diagnostics


def pooled_pixels(frame, keep_encoder_inputs):
    n = len(frame)
    reduced = np.empty((n, 3 * 16 * 16), dtype=np.float32)
    image, validity = [], []
    for begin in range(0, n, 512):
        part = frame.iloc[begin:begin + 512]
        a = np.stack([np.frombuffer(x, dtype="<f2") for x in part.cnn32]).reshape(-1, 3, 32, 32)
        b = np.stack([np.unpackbits(np.frombuffer(x, dtype=np.uint8), count=3072) for x in part.cnn32_mask])
        b = b.reshape(a.shape).astype(bool)
        values, _ = BASELINE.block_pool(a.astype(np.float32), b, 2)
        reduced[begin:begin + len(part)] = values.reshape(len(part), -1)
        if keep_encoder_inputs:
            image.append(a)
            validity.append(b)
    return reduced, np.concatenate(image) if image else None, np.concatenate(validity) if validity else None


def plot(table, output, mode):
    fig, ax = plt.subplots(figsize=(9, 5.1), layout="constrained")
    labels = {"A_conditions": "A · Observing conditions", "B_image_or_photometry": "B · Image features" if mode == "image" else "B · Catalog color",
              "C_spectrum": "C · Spectrum PCs", "D_concat": "D · Concatenation", "E_cca_residual": "E · CCA and residuals",
              "F_joint": "F · CNN–MLP joint", "F_shared": "F · Shared coordinates", "F_image_native": "F · Image-only coordinates",
              "F_spectrum_native": "F · Spectrum-only coordinates", "D_pca8": "D · Concatenation compressed to 8 PCs"}
    for name, history in table.groupby("method", sort=False):
        x_axis = "n_input_pairs_fit" if mode == "catalog" else "n_train_pairs"
        aggregate = history.groupby(x_axis).mae.agg(["mean", "min", "max"]).reset_index()
        line, = ax.plot(aggregate[x_axis], aggregate["mean"], "o-", label=labels.get(name, name))
        if (aggregate["max"] > aggregate["min"]).any():
            ax.fill_between(aggregate[x_axis], aggregate["min"], aggregate["max"], alpha=.14, color=line.get_color())
    ax.set(xscale="log", title=f"DESI {mode}: fixed sky-held-out stellar mass labels",
           xlabel="Labeled training galaxies" if mode == "catalog" else "Training image–spectrum pairs",
           ylabel="Validation MAE (dex)")
    if mode == "image":
        sizes = sorted(table.n_train_pairs.unique())
        ticks = [x for x, following in zip(sizes, sizes[1:]) if following / x >= 1.12] + sizes[-1:]
        ax.set_xticks(ticks, [f"{n:,}" for n in ticks])
        ax.minorticks_off()
    ax.grid(alpha=.22)
    ax.legend(fontsize=8)
    fig.savefig(output, dpi=155)
    plt.close(fig)


def main():
    args, cfg, run, raw = context(context_args)
    out = run / f"curves_{args.mode}"
    out.mkdir(exist_ok=True)
    max_size = args.max_size or max(cfg["scale"]["curve_sizes"])
    manifest = pd.read_parquet(run / "manifest.parquet")
    if args.mode == "catalog":
        data = catalog_data(manifest, raw)
        factors = ["z", "group_app_mag_r", "continuum_snr"]
    else:
        data = assembled_images(run, manifest, cfg["scale"]["validation_size"], max_size)
        factors = OBS
    sizes = [n for n in cfg["scale"]["curve_sizes"] if args.min_size <= n <= min(max_size, data.split.eq("train").sum())]
    actual = min(max_size, int(data.split.eq("train").sum()))
    if actual >= args.min_size and actual not in sizes:
        sizes.append(actual)
    if not sizes:
        raise ValueError("Acquire at least 128 training pairs")
    cpu_count = 2
    torch.set_num_threads(cpu_count)
    fixed_val = data.loc[data.split.eq("validation")].copy()
    if args.mode == "catalog":
        # Use the full separate photometric-catalog validation partition. This is
        # a high-N reference experiment with no pixel input.
        fixed_val = fixed_val.loc[fixed_val.group_match.fillna(False)]
    all_predictions, all_scores, retrieval_rows = [], [], []
    chunk = data.loc[data.split.eq("train")]
    size_audit = []
    for n in sizes:
        training = chunk.head(n)
        if args.mode == "image":
            registry = out / f"n{n}-training.parquet"
            if registry.exists():
                frozen = pd.read_parquet(registry).targetid
                if len(frozen) != n or not frozen.is_unique:
                    raise ValueError("Invalid frozen training prefix")
                training = chunk.set_index("targetid").loc[frozen].reset_index()
            else:
                atomic_parquet(training[["targetid", "sample_order"]], registry)
        frame = pd.concat([training, fixed_val], ignore_index=True)
        obs = frame[factors].to_numpy(float)
        spec = frame[pcs(cfg["spectral_seed"])].to_numpy(float)
        if args.mode == "catalog":
            # CCA must see finite photometry for its image-side analog. Recover a
            # label-selected reference curve and expose the actual fit count.
            # The nested prefix is over full eligibility, not over labels.
            keep = frame.group_match.fillna(False) & frame.group_color_gr.notna() & frame.group_logmstar.notna()
            frame = frame.loc[keep].reset_index(drop=True)
            obs = frame[factors].to_numpy(float)
            spec = frame[pcs(cfg["spectral_seed"])].to_numpy(float)
            image = frame[["group_color_gr"]].to_numpy()
            local_cfg = cfg | {"baseline": cfg["baseline"] | {"cca_components": 1}}
        else:
            vector, pixels, mask = pooled_pixels(frame, args.neural)
            pca = PCA(n_components=8, svd_solver="randomized", random_state=cfg["seed"]).fit(vector[:n])
            columns = [c for c in frame if c.startswith(("ann_", "color_", "c_", "asym_"))]
            image = np.column_stack([frame[columns].to_numpy(), pca.transform(vector)])
            local_cfg = cfg
        print(f"Preparing {args.mode} n={n}, dimensions {image.shape}, {spec.shape}", flush=True)
        predictions, stats, query, models = compare(frame, image, spec, obs, local_cfg, n)
        if args.mode == "image":
            models["pixel_pca"] = pca
            models["image_columns"] = columns
        if args.neural and args.mode == "image":
            pred, tests, searches = neural_options(frame, pixels, mask, spec, obs, image, cfg, n, out, args.device)
            predictions += pred
            stats += tests
            retrieval_rows += [q | {"n_train_pairs": n, "method": "CNN"} for q in searches]
        if query:
            retrieval_rows.append(query | {"n_train_pairs": n, "method": "CCA"})
        if predictions:
            dump(models, out / f"n{n}-baselines.joblib")
        reference = next((p.set_index("targetid").residual.abs() for p in predictions
                          if p.method.iloc[0] == "D_concat"), pd.Series(dtype=float))
        for p, result in zip(predictions, stats):
            error = p.residual.abs().to_numpy()
            blocks = p.healpix.to_numpy()
            delta = reference.reindex(p.targetid).to_numpy() - error
            lo, hi = group_bootstrap(error, blocks, cfg["evaluation"]["bootstrap"], cfg["seed"])
            d_lo, d_hi = group_bootstrap(delta, blocks, cfg["evaluation"]["bootstrap"], cfg["seed"])
            all_predictions.append(p.assign(n_train_pairs=n, seed=result.get("seed", 0)))
            all_scores.append(result | {"n_train_pairs": n, "n_input_pairs_fit": int(frame.split.eq("train").sum()),
                                        "mae_lo": lo, "mae_hi": hi, "D_minus_method": float(delta.mean()),
                                        "improvement_lo": d_lo, "improvement_hi": d_hi})
        size_audit.append({"n_prefix": n, "training_total_usable": int(frame.split.eq("train").sum()),
                           "n_valid": len(fixed_val), "n_training_mass_labels":
                               int((frame.split.eq("train") & frame.group_logmstar.notna()).sum())})
        print(args.mode, size_audit[-1], flush=True)
    if not all_scores:
        raise ValueError("No sizes had enough stellar mass labels")
    scores = pd.DataFrame(all_scores)
    prediction_table = pd.concat(all_predictions, ignore_index=True)
    if args.append and (out / "metrics.csv").exists():
        old_scores = pd.read_csv(out / "metrics.csv")
        old_predictions = pd.read_parquet(out / "predictions.parquet")
        scores = pd.concat([old_scores.loc[~old_scores.n_train_pairs.isin(sizes)], scores], ignore_index=True)
        prediction_table = pd.concat([old_predictions.loc[~old_predictions.n_train_pairs.isin(sizes)], prediction_table],
                                     ignore_index=True)
        audit_path = out / "curve_audit.json"
        if audit_path.exists():
            previous = json.loads(audit_path.read_text())
            size_audit = [s for s in previous["sizes"] if s["n_prefix"] not in sizes] + size_audit
    if prediction_table.groupby(["n_train_pairs", "method", "seed"]).targetid.apply(tuple).nunique() != 1:
        raise ValueError("Validation ID set changed between methods or sizes")
    atomic_parquet(prediction_table, out / "predictions.parquet")
    scores.to_csv(out / "metrics.csv", index=False)
    if retrieval_rows:
        retrieval_table = pd.DataFrame(retrieval_rows)
        if args.append and (out / "retrieval.csv").exists():
            previous = pd.read_csv(out / "retrieval.csv")
            retrieval_table = pd.concat([previous.loc[~previous.n_train_pairs.isin(sizes)], retrieval_table], ignore_index=True)
        retrieval_table.to_csv(out / "retrieval.csv", index=False)
    record(out / "curve_audit.json", {"mode": args.mode, "sizes": size_audit, "validation_targets": len(fixed_val),
                                     "interval": "2,000 validation HEALPix block bootstrap resamples for fixed predictions"})
    plot(scores, out / "learning_curves.png", args.mode)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
