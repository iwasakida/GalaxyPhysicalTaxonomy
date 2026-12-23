"""Compare matched interpolation controls and annular phase perturbations."""
from importlib import import_module

import matplotlib.pyplot as plt
from joblib import load
import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from common import atomic_parquet, context, pcs, record
from modeling import OBS, readout
from imaging import rgb

features = import_module("03_features")


def ellipse_grid(shape, cx, cy, q, pa):
    yy, xx = np.indices(shape)
    x, y = xx - cx, yy - cy
    cp, sp = np.cos(pa), np.sin(pa)
    major, minor = cp * x + sp * y, (-sp * x + cp * y) / q
    return np.hypot(major, minor), np.arctan2(minor, major)


def warp(linear, valid, cx, cy, q, pa, angles, edges):
    rr, theta = ellipse_grid(linear.shape[-2:], cx, cy, q, pa)
    ring = np.searchsorted(edges, rr, side="right")
    phi = theta - np.asarray(angles)[ring]
    ma, mi = rr * np.cos(phi), q * rr * np.sin(phi)
    cp, sp = np.cos(pa), np.sin(pa)
    yy, xx = np.indices(rr.shape)
    stationary = np.asarray(angles)[ring] == 0
    mapped = [np.where(stationary, yy, cy + sp * ma + cp * mi),
              np.where(stationary, xx, cx + cp * ma - sp * mi)]
    image, masks = [], []
    for plane, mask in zip(linear, valid):
        mask_ok = map_coordinates(mask.astype(float), mapped, order=1, mode="constant", cval=0) > 0.999
        plane = map_coordinates(plane, mapped, order=1, mode="constant", cval=0)
        image.append(np.where(mask_ok, plane, 0))
        masks.append(mask_ok)
    return np.stack(image), np.stack(masks), ring


def diagnostic(linear, valid, image, mask, ring):
    agreement = valid & mask
    rows = []
    for r in np.unique(ring):
        area = agreement & (ring == r)
        before = np.where(area, linear, 0).sum(axis=(1, 2))
        after = np.where(area, image, 0).sum(axis=(1, 2))
        scale = np.maximum(np.where(area, np.abs(linear), 0).sum(axis=(1, 2)), 1e-9)
        diff = (after - before) / scale
        def color(first, second):
            if min(*before[[first, second]], *after[[first, second]]) <= 0:
                return np.nan
            return -2.5 * np.log10((after[first] / after[second]) / (before[first] / before[second]))
        rows.append({"ring": int(r), "flux_change_g": diff[0], "flux_change_r": diff[1], "flux_change_z": diff[2],
                     "delta_gr_mag": color(0, 1), "delta_rz_mag": color(1, 2),
                     "joint_coverage": float(agreement[:, ring == r].mean())})
    return rows


def roughness(image, mask, area):
    east = area[:, 1:] & area[:, :-1] & mask[:, 1:] & mask[:, :-1]
    north = area[1:] & area[:-1] & mask[1:] & mask[:-1]
    grad = np.concatenate([(image[:, 1:] - image[:, :-1])[east], (image[1:] - image[:-1])[north]])
    return float(np.sqrt(np.mean(grad ** 2))) if len(grad) else np.nan


def background_corr(plane, mask, outside):
    region = outside[:, 1:] & outside[:, :-1] & mask[:, 1:] & mask[:, :-1]
    a, b = plane[:, 1:][region], plane[:, :-1][region]
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 10 and min(np.std(a), np.std(b)) > 0 else np.nan


def psf_proxy(shape, cx, cy, q, pa, angles, edges):
    y, x = np.indices(shape)
    # A fixed artificial point source tests the interpolation response without using survey PSF estimates.
    x0, y0 = cx + 13, cy
    psf = np.exp(-((x - x0) ** 2 + (y - y0) ** 2) / (2 * 2 ** 2))
    moved, _, _ = warp(psf[None, ...], np.ones_like(psf, dtype=bool)[None, ...], cx, cy, q, pa, angles, edges)
    def size(z):
        total = z.sum()
        if total <= 0:
            return np.nan
        mx, my = (z * x).sum() / total, (z * y).sum() / total
        return np.sqrt((z * ((x - mx) ** 2 + (y - my) ** 2)).sum() / total)
    return float(size(moved[0]) / size(psf)), float(moved.sum() / psf.sum())


def main():
    _, cfg, run, _ = context()
    root = run / "ablation"
    root.mkdir(exist_ok=True)
    frame = pd.read_parquet(run / "features.parquet")
    arrays = np.load(run / "image_arrays.npz", allow_pickle=False)
    if not np.array_equal(arrays["targetid"], frame.targetid):
        raise ValueError("Image and feature order differ")
    linear, masks = arrays["linear"], arrays["mask"]
    tr = frame.split.eq("train").to_numpy()
    obs = frame[OBS].to_numpy()
    spec = frame[pcs(cfg["spectral_seed"])].to_numpy()
    fixed = np.column_stack([obs, spec])
    pca = load(run / "image_pca.joblib")
    edges = [4, 8, 16, 24, 32, 40]
    records, summary, individual = [], [], []
    image_features = [c for c in frame if c.startswith(("ann_", "color_", "c_", "asym_", "img_pc"))]
    radial_features = [c for c in frame if c.startswith(("ann_", "color_"))]
    orig = frame[image_features].to_numpy()
    radial = frame[radial_features].to_numpy()
    original = np.column_stack([fixed, orig])
    initial, results, models = readout(frame, {"original": original, "radial": np.column_stack([fixed, radial])},
                                        cfg["baseline"])
    if not models:
        raise ValueError("Ablation requires matching train and validation stellar mass labels")
    summary.extend([m | {"variant": "unchanged", "seed": cfg["seed"], "kind": "original"} for m in results])
    for preds in initial:
        individual.append(preds.assign(variant="unchanged", seed=cfg["seed"], kind="original"))
    example = None
    val_good = frame.index[~frame.split.eq("train") & frame.axis_ratio.gt(.55) &
                           frame.r50_px.gt(8) & ~frame.center_review]
    example_index = int(val_good[0]) if len(val_good) else int(frame.index[~frame.split.eq("train")][0])
    for seed in cfg["training"]["seeds"]:
        rng = np.random.default_rng(seed)
        phases = rng.uniform(-np.pi, np.pi, size=(len(frame), len(edges)))
        for kind in ("identity", "global", "center", "outer", "all"):
            warped, warped_masks, metrics = [], [], []
            for i, row in enumerate(frame.itertuples(index=False)):
                q = float(np.clip(row.axis_ratio, .35, 1.)) if np.isfinite(row.axis_ratio) else 1.
                pa = float(row.position_angle_rad) if np.isfinite(row.position_angle_rad) else 0.
                angles = np.zeros(len(edges) + 1)
                if kind == "global":
                    angles[:] = phases[i, 0]
                if kind in ("center", "all"):
                    angles[:3] = phases[i, :3]
                if kind in ("outer", "all"):
                    angles[3:6] = phases[i, 3:6]
                image, mask, ring = warp(linear[i], masks[i], row.cx, row.cy, q, pa, angles, edges)
                warped.append(image)
                warped_masks.append(mask)
                rr, _ = ellipse_grid(image.shape[-2:], row.cx, row.cy, q, pa)
                seam = np.min(np.abs(rr[..., None] - edges), axis=-1) < 1.5
                noise_before = background_corr(linear[i, 1], masks[i, 1], rr > 46)
                noise_after = background_corr(image[1], mask[1], rr > 46)
                size_ratio, psf_flux_ratio = psf_proxy(image.shape[-2:], row.cx, row.cy, q, pa, angles, edges)
                meta = {"targetid": row.targetid, "seed": seed, "variant": kind, "axis_ratio": q,
                        "r50_px": row.r50_px, "center_review": row.center_review,
                        "noise_correlation_delta": noise_after - noise_before,
                        "seam_rms_before": roughness(linear[i, 1], masks[i, 1], seam),
                        "seam_rms_after": roughness(image[1], mask[1], seam),
                        "synthetic_psf_size_ratio": size_ratio, "synthetic_psf_flux_ratio": psf_flux_ratio}
                records.extend(m | meta for m in diagnostic(linear[i], masks[i], image, mask, ring))
                metrics.append(features.photometry(image, mask, row.cx, row.cy, cfg["features"]))
            if seed == cfg["training"]["seeds"][0]:
                if example is None:
                    example = {"original": linear[example_index]}
                example[kind] = warped[example_index]
            transformed = np.arcsinh(np.stack(warped) / arrays["scale"][None, :, None, None]).astype(np.float32)
            small, _ = features.block_pool(transformed, np.stack(warped_masks), 8)
            pixel = small.reshape(len(small), -1)
            refit_pca = PCA(n_components=pca.n_components_, random_state=seed).fit(pixel[tr])
            table = pd.DataFrame(metrics)
            for prefix, components in (("fixed", pca.transform(pixel)), ("refit", refit_pca.transform(pixel))):
                for column, values in enumerate(components.T, start=1):
                    table[f"img_pc{column}"] = values
                x = np.column_stack([fixed, table[image_features].to_numpy()])
                if prefix == "fixed":
                    preds = initial[0].drop(columns=["prediction", "residual"]).copy()
                    valid = frame.index[frame.targetid.isin(preds.targetid)]
                    preds["prediction"] = models["original"].predict(x[valid])
                    preds["residual"] = preds.prediction - preds.group_logmstar
                    stats = [{"mae": float(preds.residual.abs().mean()), "n_validation": len(preds)}]
                    predictions = [preds]
                else:
                    predictions, stats, _ = readout(frame, {"original": x}, cfg["baseline"])
                for p in predictions:
                    individual.append(p.assign(variant=kind, seed=seed, kind=prefix))
                summary.extend([m | {"variant": kind, "seed": seed, "kind": prefix} for m in stats])
    atomic_parquet(pd.DataFrame(records), root / "warp_quality.parquet")
    losses = pd.concat(individual, ignore_index=True)
    base = losses.loc[losses.kind.eq("original") & losses.method.eq("original"), ["targetid", "residual"]]
    losses = losses.merge(base.rename(columns={"residual": "reference_residual"}), on="targetid", validate="many_to_one")
    losses["delta_absolute_error"] = losses.residual.abs() - losses.reference_residual.abs()
    atomic_parquet(losses, root / "paired_predictions.parquet")
    scores = pd.DataFrame(summary)
    scores.to_csv(root / "summary.csv", index=False)
    record(root / "definition.json", {"edges_px": edges, "angle": "shared across grz, elliptical frame",
           "interpolation": "bilinear inverse mapping including identity, mask footprint >0.999",
           "group_model": "ridge with observation conditions, spectra and image features",
           "psf": "injected artificial Gaussian only", "quality_limitation": "bright neighbors and maskbits not confirmed",
           "outside_scramble_px": 40, "example_targetid": int(frame.iloc[example_index].targetid)})
    fig, axes = plt.subplots(1, len(example), figsize=(12, 3))
    for ax, (name, im) in zip(axes, example.items()):
        ax.imshow(rgb(im), origin="lower")
        ax.set_title(name)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(root / "example.png", dpi=150)
    plt.close(fig)
    print(scores.groupby(["kind", "variant"]).mae.mean().to_string())


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
