"""Measure transfer to MaNGA Dn4000 with frozen pixel and spectrum representations."""
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module

from joblib import load
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
import torch

from common import ROOT, atomic_parquet, context, digest, pcs, record
from modeling import OBS, standardizer
from multimodal import GalaxyEncoder, normalized

ACQUIRE = import_module("09_acquire_scale")
EXTERNAL = import_module("12_manga_comparison")


def parse_options(parser):
    parser.add_argument("--training-size", required=True, type=int)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--baselines-only", action="store_true",
                        help="Compare A–E when no neural checkpoint exists for the training size")
    parser.add_argument("--fixed-cohort", action="store_true",
                        help="Reuse the published MaNGA objects, cutouts and folds and write a size-specific result")


def download(frame, cfg, run, raw, retry_failed):
    cache = raw / f'{cfg["image"]["layer"]}/{cfg["image"]["size"]}-{cfg["image"]["pixscale"]}-{cfg["image"]["bands"]}'
    cache.mkdir(parents=True, exist_ok=True)
    path = run / "manga_validation_cutouts.parquet"
    completed = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=["targetid", "status"])
    attempted = completed.loc[completed.status.eq("ok")] if retry_failed else completed
    todo = frame.loc[~frame.targetid.isin(attempted.targetid)]
    with ThreadPoolExecutor(max_workers=2) as workers:
        for i in range(0, len(todo), 16):
            task = [workers.submit(ACQUIRE.extract, row, cfg, cache, {}) for row in todo.iloc[i:i + 16].itertuples()]
            added = pd.DataFrame([call.result() for call in task])
            completed = (pd.concat([completed, added], ignore_index=True).drop_duplicates("targetid", keep="last")
                         if len(completed) else added)
            if completed.targetid.dtype != np.int64:
                raise ValueError("Cutout TARGETID lost its int64 representation")
            atomic_parquet(completed.drop(columns="wcs_header", errors="ignore"), path)
            print("MaNGA cutouts", len(completed), "/", len(frame), completed.status.value_counts().to_dict(), flush=True)
    return completed


def representations(usable, cfg, baseline, model_folder, baselines_only=False):
    checkpoint_path = model_folder / "model.pt"
    pixels = np.stack([np.frombuffer(x, dtype="<f2") for x in usable.cnn32]).reshape(-1, 3, 32, 32)
    masks = np.stack([np.unpackbits(np.frombuffer(x, dtype=np.uint8), count=3072) for x in usable.cnn32_mask])
    masks = masks.reshape(pixels.shape).astype(bool)
    small, _ = ACQUIRE.features.block_pool(pixels.astype(np.float32), masks, 2)
    vector = small.reshape(len(small), -1)
    image = np.column_stack([usable[baseline["image_columns"]].to_numpy(), baseline["pixel_pca"].transform(vector)])
    spec = usable[pcs(cfg["spectral_seed"])].to_numpy(float)
    obs = usable[OBS].to_numpy(float)
    c, rx, ry = baseline["cca"].transform(image, spec)
    options = {"A_conditions": obs, "B_image": np.column_stack([obs, image]),
               "C_spectrum": np.column_stack([obs, spec]), "D_concat": np.column_stack([obs, image, spec]),
               "E_cca_residual": np.column_stack([obs, c, rx, ry])}
    if not baselines_only:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        scaling = load(model_folder / "transforms.joblib")
        network = GalaxyEncoder(checkpoint["dimensions"], checkpoint["private"], checkpoint["width"])
        network.load_state_dict(checkpoint["weights"])
        network.eval()
        with torch.no_grad():
            ci, ui, cs, us = network(torch.tensor(pixels, dtype=torch.float32), torch.tensor(masks),
                                     torch.tensor(scaling["spec_scaler"].transform(spec), dtype=torch.float32))
            fused = torch.cat([(normalized(ci) + normalized(cs)) / 2, ui, us], 1).numpy()
        options["F_shared_private"] = np.column_stack([obs, fused])
        joined = np.column_stack([image, spec])
        compressed = scaling["concat_pca"].transform(scaling["concat_scaler"].transform(joined))
        options["D_pca8"] = np.column_stack([obs, compressed])
    return options


def main():
    args, cfg, run, raw = context(parse_options)
    torch.set_num_threads(2)
    image_models = run / "curves_image"
    baseline_path = image_models / f"n{args.training_size}-baselines.joblib"
    model_folder = image_models / "cnn" / f"n{args.training_size}-seed42"
    checkpoint_path = model_folder / "model.pt"
    baseline = load(baseline_path)
    external = pd.read_parquet(run / "manga_analysis_sample.parquet")
    src = (ROOT / cfg["sources"]["objects"]).resolve()
    positions = pd.read_parquet(src, columns=["targetid", "ra_deg", "dec_deg"])
    frame = external.merge(positions, on="targetid", validate="one_to_one")
    if args.fixed_cohort:
        previous = pd.read_parquet(run / "manga_pixel_predictions.parquet")
        reference = previous.loc[previous.method.eq("D_concat")].reset_index(drop=True)
        cutouts = pd.read_parquet(run / "manga_validation_cutouts.parquet")
    else:
        cutouts = download(frame, cfg, run, raw, args.retry_failed)
    usable = frame.merge(cutouts.loc[cutouts.status.eq("ok")], on=["targetid", "split"], validate="one_to_one")
    if args.fixed_cohort:
        if not reference.targetid.is_unique or not reference.targetid.isin(usable.targetid).all():
            raise ValueError("Frozen MaNGA cohort missing exact cutout IDs")
        usable = usable.set_index("targetid").loc[reference.targetid].reset_index()
        if not np.array_equal(usable.dn4000_outer_minus_inner, reference.dn4000_outer_minus_inner):
            raise ValueError("Frozen MaNGA outcome values changed")
    if len(usable) < 30:
        raise ValueError("Too few checked MaNGA cutouts")
    if usable.targetid.isin(pd.read_parquet(run / "manifest.parquet", columns=["targetid"]).targetid).any():
        raise ValueError("External galaxy leaked into batch training")
    options = representations(usable, cfg, baseline, model_folder, args.baselines_only)
    # Group and HEALPix memberships are frozen before fitting any outcome predictor.
    groups = EXTERNAL.merge_sky_group(usable)
    y = usable.dn4000_outer_minus_inner.to_numpy(float)
    predictions = {key: np.full(len(usable), np.nan) for key in options}
    if args.fixed_cohort:
        folds = reference.fold.to_numpy()
        if not np.array_equal(groups, reference.sky_group):
            raise ValueError("Frozen MaNGA sky or galaxy group assignment changed")
        splits = [(np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)) for fold in range(5)]
    else:
        folds = np.full(len(usable), -1)
        splits = GroupKFold(5).split(usable, y, groups)
    if args.fixed_cohort and (set(folds) != set(range(5)) or any(
            len(np.unique(folds[groups == block])) != 1 for block in np.unique(groups))):
        raise ValueError("Frozen MaNGA group spans folds")
    for fold, (tr, va) in enumerate(splits):
        if not args.fixed_cohort:
            folds[va] = fold
        for name, representation in options.items():
            model = make_pipeline(standardizer(), Ridge(alpha=cfg["baseline"]["ridge_alpha"]))
            predictions[name][va] = model.fit(representation[tr], y[tr]).predict(representation[va])
    reference = np.abs(y - predictions["D_concat"])
    metrics, files = [], []
    for name, p in predictions.items():
        err = np.abs(y - p)
        diff = reference - err
        lo, hi = EXTERNAL.interval(diff, groups, cfg["seed"])
        metrics.append({"method": name, "n": len(usable), "mae": float(err.mean()),
                        "D_minus_method": float(diff.mean()), "improvement_lo": lo, "improvement_hi": hi})
        files.append(usable[["targetid", "mangaid", "dn4000_outer_minus_inner", "vae_split"]].assign(
            method=name, sky_group=groups, fold=folds, prediction=p))
    output = run / "manga_pixel_curve" / f"n{args.training_size}" if args.fixed_cohort else run
    output.mkdir(parents=True, exist_ok=True)
    atomic_parquet(pd.concat(files, ignore_index=True), output / "manga_pixel_predictions.parquet")
    pd.DataFrame(metrics).to_csv(output / "manga_pixel_metrics.csv", index=False)
    record(output / "manga_pixel_audit.json", {"n": len(usable), "training_pairs": args.training_size, "seed": 42,
            "frozen_cca_sha256": digest(baseline_path),
            "encoder_checkpoint_sha256": None if args.baselines_only else digest(checkpoint_path),
            "n_blocks": len(np.unique(groups)), "overlap_frozen_spectral_vae_train": int(usable.vae_split.eq("train").sum())})
    print(pd.DataFrame(metrics).to_string(index=False))


if __name__ == "__main__":
    main()
