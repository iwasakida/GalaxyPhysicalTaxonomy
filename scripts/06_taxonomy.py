"""Explore continuous coordinates, mixture stability and matched real examples."""
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from common import ROOT, atomic_parquet, context, pcs, record
from imaging import rgb


def intrinsic_dimension(values):
    distances, _ = cKDTree(values).query(values, k=3)
    r1, r2 = distances[:, 1:].T
    good = (r1 > 0) & (r2 > r1)
    return float(1 / np.log(r2[good] / r1[good]).mean()) if good.any() else None


def mixture(values, tr, va, blocks, seed, mode):
    scaler = StandardScaler().fit(values[tr])
    x = scaler.transform(values)
    unique = np.unique(blocks[tr])
    block_indices = {g: tr[blocks[tr] == g] for g in unique}
    results, models = [], {}
    for k in range(1, 11):
        base = GaussianMixture(k, covariance_type="diag", reg_covar=.003, n_init=4, random_state=seed).fit(x[tr])
        models[k] = base
        labels = base.predict(x[va])
        rng = np.random.default_rng(seed)
        aris, seeds = [], []
        for _ in range(12):
            ids = rng.choice(unique, len(unique), replace=True)
            boot = np.concatenate([block_indices[g] for g in ids])
            variant_seed = int(rng.integers(2**31))
            boot_model = GaussianMixture(k, covariance_type="diag", reg_covar=.003,
                                         n_init=2, random_state=variant_seed).fit(x[boot])
            refit = GaussianMixture(k, covariance_type="diag", reg_covar=.003,
                                    n_init=2, random_state=variant_seed).fit(x[tr])
            aris.append(adjusted_rand_score(labels, boot_model.predict(x[va])))
            seeds.append(adjusted_rand_score(labels, refit.predict(x[va])))
        valley = []
        for i in range(k):
            for j in range(i + 1, k):
                line = np.linspace(base.means_[i], base.means_[j], 41)
                density = base.score_samples(line)
                valley.append(max(0, min(density[0], density[-1]) - density.min()))
        results.append(dict(mode=mode, k=k, train_bic=base.bic(x[tr]), validation_log_likelihood=base.score(x[va]),
                            ari_block_median=float(np.median(aris)), ari_seed_median=float(np.median(seeds)),
                            median_log_density_valley=float(np.median(valley)) if valley else 0.))
    selected = min(results, key=lambda item: item["train_bic"])
    base = models[selected["k"]]
    return x, base.predict_proba(x), results, selected, scaler, base


def illustrative_pair(x, y, condition, ids):
    """Find similar inputs in one modality with a large departure in the other."""
    a = np.linalg.norm(x[:, None, :] - x[None, :, :], axis=-1)
    b = np.linalg.norm(y[:, None, :] - y[None, :, :], axis=-1)
    upper = np.triu(condition, k=1)
    if not upper.any():
        return None
    near = np.quantile(a[upper], .15)
    best = np.argmax(np.where(upper & (a <= near), b, -np.inf))
    i, j = np.unravel_index(best, a.shape)
    return [int(ids[i]), int(ids[j])]


def draw_cases(path, data, arrays, cases, src):
    if not cases:
        return
    wave = np.load(src / "wavelength_angstrom.npy", allow_pickle=False)
    fig, axes = plt.subplots(len(cases), 2, figsize=(10, len(cases) * 2.05), squeeze=False,
                             gridspec_kw={"width_ratios": [1, 3]})
    for (kind, idx), (left, right) in zip(cases, axes):
        row = data.iloc[idx]
        left.imshow(rgb(arrays["linear"][idx]), origin="lower")
        left.plot(row.cx, row.cy, "+", color="cyan", ms=6)
        left.axis("off")
        left.set_title(f"{kind}\n{row.targetid}", fontsize=8)
        shard = src / "spectra" / str(row.shard)
        if not shard.suffix:
            shard = shard.with_suffix(".npz")
        with np.load(shard, allow_pickle=False) as spectra:
            index = int(row.shard_row)
            if "targetid" in spectra and int(spectra["targetid"][index]) != int(row.targetid):
                raise ValueError(f"Spectrum identity mismatch for {row.targetid}")
            flux = spectra["flux"][index]
            mask = spectra["valid"][index].astype(bool)
        right.plot(wave, np.where(mask, flux, np.nan), lw=.55)
        right.set_title(f"z={row.z:.3f}   continuum S/N={row.continuum_snr:.1f}" +
                        ("   central peak flagged" if row.center_review else ""), fontsize=8)
        right.set_xlim(wave.min(), wave.max())
        right.set_ylabel("Normalized flux", fontsize=8)
    axes[-1, 1].set_xlabel("Rest wavelength (Å)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    _, cfg, run, _ = context()
    frame = pd.read_parquet(run / "features.parquet")
    root = run / "taxonomy"
    root.mkdir(exist_ok=True)
    neural = run / "neural" / "c4-cov0.1-seed42"
    coords = pd.read_parquet(neural / "coordinates.parquet")
    if not coords.targetid.equals(frame.targetid):
        raise ValueError("Taxonomy and features IDs differ")
    names = {
        "shared": [c for c in coords if c.startswith("common_")],
        "paired": [c for c in coords if c.startswith(("common_", "img_private_", "spec_private_"))],
        "image": [c for c in coords if c.startswith(("img_common_", "img_private_"))],
        "spectrum": [c for c in coords if c.startswith(("spec_common_", "spec_private_"))],
    }
    tr = np.flatnonzero(frame.split.eq("train"))
    va = np.flatnonzero(frame.split.eq("validation"))
    blocks = frame.healpix.to_numpy()
    models, tables, diagnostics, probabilities = {}, [], [], {}
    uncertainty = run / "neural" / "seed_dispersion_c4.parquet"
    fig, axes = plt.subplots(1, len(names), figsize=(14, 3.7))
    for (mode, columns), ax in zip(names.items(), axes):
        x, prob, metrics, selected, scaler, model = mixture(coords[columns].to_numpy(), tr, va, blocks, cfg["seed"], mode)
        probabilities[mode] = prob
        tables.extend(metrics)
        selected["train_intrinsic_dimension_2nn"] = intrinsic_dimension(x[tr])
        diagnostics.append(selected)
        cat = frame[["targetid", "split", "healpix", "center_review", "r_peak_offset_px", "r50_px", "axis_ratio"]].copy()
        cat = cat.join(coords[columns]).assign(mode=mode, model_version=neural.name,
                                               max_component=prob.argmax(1) + 1, ambiguity=1 - prob.max(1))
        for i, col in enumerate(prob.T, start=1):
            cat[f"p_component_{i}"] = col
        if uncertainty.exists():
            cat = cat.merge(pd.read_parquet(uncertainty, columns=["targetid", *[f"seed_sd_{c}" for c in columns]]),
                            on="targetid", validate="one_to_one")
        atomic_parquet(cat, root / f"catalog_{mode}.parquet")
        models[mode] = {"scaler": scaler, "mixture": model, "columns": columns}
        pca = PCA(n_components=2).fit(x[tr])
        display = pca.transform(x)
        ax.scatter(*display[tr].T, s=5, alpha=.2, color="0.4")
        ax.scatter(*display[va].T, s=16, c=prob[va].argmax(1), cmap="tab10")
        ax.set(title=f"{mode}: BIC k={selected['k']}", xlabel="Display PC1", ylabel="Display PC2")
    fig.tight_layout()
    fig.savefig(root / "latent_views.png", dpi=150)
    plt.close(fig)
    joblib.dump(models, root / "mixture_models.joblib")
    pd.DataFrame(tables).to_csv(root / "mixtures.csv", index=False)
    p = probabilities["paired"]
    q = probabilities["image"]
    known = p.argmax(1)
    # Map image component responsibilities to paired hard assignments using training objects.
    target = np.eye(p.shape[1])[known[tr]]
    mapping = q[tr].T @ target
    mapping /= np.maximum(mapping.sum(axis=1, keepdims=True), 1e-9)
    image_prediction = q[va] @ mapping
    confidence = image_prediction.max(1)
    correct = image_prediction.argmax(1) == known[va]
    calibration = []
    for lo, hi in zip([0., .4, .6, .8], [.4, .6, .8, 1.01]):
        member = (confidence >= lo) & (confidence < hi)
        if member.any():
            calibration.append(dict(lower=lo, upper=hi, count=int(member.sum()),
                                    confidence=float(confidence[member].mean()), agreement=float(correct[member].mean())))
    record(root / "summary.json", {
        "model": neural.name, "continuous_coordinates_are_primary": True,
        "exploratory_mixtures": diagnostics, "block_count_train": len(np.unique(blocks[tr])),
        "image_to_paired_agreement": float(correct.mean()), "image_to_paired_calibration": calibration,
        "image_to_paired_brier": float(np.mean(np.sum((image_prediction - np.eye(p.shape[1])[known[va]]) ** 2, axis=1))),
    })
    np.save(root / "image_component_mapping.npy", mapping)
    cases = []
    for k in np.unique(known[va]):
        valid = va[known[va] == k]
        cases.append((f"Representative component {k + 1}", int(valid[np.argmax(p[valid, k])])))
    cases = cases[:4] + [("Most ambiguous", int(va[np.argmin(p[va].max(1))]))]
    spec_cols = pcs(cfg["spectral_seed"])
    image_cols = ["c_r", "asym_r", "r50_px", "axis_ratio", "color_gr_16"]
    image = StandardScaler().fit_transform(frame[image_cols].fillna(frame.iloc[tr][image_cols].median()))
    spec = StandardScaler().fit(frame.iloc[tr][spec_cols]).transform(frame[spec_cols])
    check = va[~frame.iloc[va].center_review.to_numpy(bool)]
    z = frame.iloc[check].z.to_numpy()
    mag = frame.iloc[check].aperture_r_mag.to_numpy()
    similar_obs = (np.abs(z[:, None] - z) < .03) & (np.abs(mag[:, None] - mag) < 1.)
    ids = frame.iloc[check].targetid.to_numpy()
    for name, a, b in (("Similar image features", image, spec), ("Similar spectrum PCs", spec, image)):
        pair = illustrative_pair(a[check], b[check], similar_obs, ids)
        if pair:
            cases.extend((name, int(frame.index[frame.targetid.eq(t)][0])) for t in pair)
    pd.DataFrame([(case, int(frame.iloc[idx].targetid)) for case, idx in cases],
                 columns=["example", "targetid"]).to_csv(root / "examples.csv", index=False)
    arrays = np.load(run / "image_arrays.npz", allow_pickle=False)
    src = (ROOT / cfg["sources"]["objects"]).parent
    draw_cases(root / "examples.png", frame, arrays, cases, src)
    print(pd.DataFrame(diagnostics).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
