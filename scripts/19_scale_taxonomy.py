"""Full-scale continuous taxonomy, GMM stability, image-only transfer, and bidirectional real-galaxy atlas."""
from datetime import datetime
from importlib import import_module
from pathlib import Path
import sqlite3

from astropy.io import fits
from joblib import dump
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, r2_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from common import ROOT, atomic_parquet, context, pcs, record
from imaging import rgb

BENCH = import_module("17_full_scale_benchmark")


def intrinsic_dim_2nn(values, max_n=10000, seed=42):
    if len(values) > max_n:
        idx = np.random.default_rng(seed).choice(len(values), max_n, replace=False)
        values = values[idx]
    distances, _ = cKDTree(values).query(values, k=3)
    r1, r2 = distances[:, 1:].T
    good = (r1 > 0) & (r2 > r1)
    return float(1.0 / np.log(r2[good] / r1[good]).mean()) if good.any() else None


def fit_mixture_suite(values, tr_idx, va_idx, blocks, seed, mode, max_fit=30000):
    rng = np.random.default_rng(seed)
    scaler = StandardScaler().fit(values[tr_idx])
    x = scaler.transform(values)
    fit_idx = rng.choice(tr_idx, max_fit, replace=False) if len(tr_idx) > max_fit else tr_idx
    fit_blocks = blocks[fit_idx]
    uniq_blocks = np.unique(fit_blocks)
    block_map = {b: fit_idx[fit_blocks == b] for b in uniq_blocks}

    rows, models = [], {}
    for k in range(1, 11):
        base = GaussianMixture(k, covariance_type="diag", reg_covar=0.003, n_init=3, random_state=seed).fit(x[fit_idx])
        models[k] = base
        va_labels = base.predict(x[va_idx])
        aris_blk, aris_seed = [], []
        for _ in range(10):
            chosen = rng.choice(uniq_blocks, len(uniq_blocks), replace=True)
            boot = np.concatenate([block_map[b] for b in chosen])
            vseed = int(rng.integers(2**31))
            m_boot = GaussianMixture(k, covariance_type="diag", reg_covar=0.003, n_init=1, random_state=vseed).fit(x[boot])
            m_seed = GaussianMixture(k, covariance_type="diag", reg_covar=0.003, n_init=1, random_state=vseed).fit(x[fit_idx])
            aris_blk.append(adjusted_rand_score(va_labels, m_boot.predict(x[va_idx])))
            aris_seed.append(adjusted_rand_score(va_labels, m_seed.predict(x[va_idx])))
        valleys = []
        for i in range(k):
            for j in range(i + 1, k):
                line = np.linspace(base.means_[i], base.means_[j], 31)
                dens = base.score_samples(line)
                valleys.append(max(0.0, float(min(dens[0], dens[-1]) - dens.min())))
        rows.append({
            "mode": mode, "k": k,
            "train_bic": float(base.bic(x[fit_idx])),
            "val_log_likelihood": float(base.score(x[va_idx])),
            "ari_block_median": float(np.median(aris_blk)),
            "ari_seed_median": float(np.median(aris_seed)),
            "median_log_density_valley": float(np.median(valleys)) if valleys else 0.0,
        })
    selected = min(rows, key=lambda r: r["train_bic"])
    best_model = models[selected["k"]]
    return x, best_model.predict_proba(x), rows, selected, scaler, best_model


def load_fits_rgb(fits_path):
    with fits.open(fits_path) as hdul:
        data = np.asarray(hdul[0].data, dtype=np.float32)
    return rgb(data)


def load_spectrum(src_dir, shard, shard_row, targetid):
    p = src_dir / "spectra" / str(shard)
    if not p.suffix:
        p = p.with_suffix(".npz")
    with np.load(p, allow_pickle=False) as sp:
        idx = int(shard_row)
        if "targetid" in sp and int(sp["targetid"][idx]) != int(targetid):
            raise ValueError(f"Spectrum targetid mismatch: {targetid}")
        flux = sp["flux"][idx]
        valid = sp["valid"][idx].astype(bool)
    return np.where(valid, flux, np.nan)


def select_bidirectional_gallery(df_va, c_img_va, c_spec_va):
    """Select 3 rows of 5 galaxies:
    1) Similar visual morphology, spanning quiescent -> star-forming spectra
    2) Similar spectrum, spanning compact/smooth -> extended/asymmetric morphology
    3) Largest image-spectrum discrepancy ||c_img - c_spec||
    """
    clean = (
        df_va["center_review"].fillna(0).eq(0)
        & df_va["r50_px"].between(5.5, 22.0)
        & df_va["continuum_snr"].gt(8.0)
        & df_va["observed_dn4000"].between(0.9, 2.5)
        & df_va["fs_log_ssfr"].between(-14.0, -8.0)
        & df_va["fits_path"].notna()
    ).to_numpy()
    sub = df_va.loc[clean].reset_index(drop=True)
    ci_sub = c_img_va[clean]
    cs_sub = c_spec_va[clean]

    # 1) Similar visual morphology (disk/spiral-like anchor), ordered by observed_dn4000
    morph_cols = ["z", "aperture_r_mag", "r50_px", "c_r", "asym_r", "axis_ratio"]
    m_mat = StandardScaler().fit_transform(sub[morph_cols].fillna(sub[morph_cols].median()))
    # Choose well-resolved intermediate-inclination anchor with rich neighborhood
    cand_mask = (sub["r50_px"].between(8.0, 15.0) & sub["axis_ratio"].between(0.55, 0.85)
                 & sub["z"].between(0.05, 0.11)).to_numpy()
    cand_idx = np.flatnonzero(cand_mask)
    tree_m = cKDTree(m_mat)
    best_row1, best_span1 = None, -1.0
    for idx in cand_idx[::max(1, len(cand_idx) // 300)]:
        nbrs = tree_m.query_ball_point(m_mat[idx], r=0.85)
        if len(nbrs) < 12:
            continue
        dn = sub.iloc[nbrs]["observed_dn4000"].to_numpy()
        span = float(np.quantile(dn, 0.95) - np.quantile(dn, 0.05))
        if span > best_span1:
            best_span1 = span
            order = np.argsort(dn)
            picks = [nbrs[order[int(round(q * (len(order) - 1)))]] for q in np.linspace(0.02, 0.98, 5)]
            best_row1 = picks

    # 2) Similar spectrum (matched z, mag, pc1..pc6), ordered by visual morphology (c_r - asym_r)
    spec_cols = ["z", "aperture_r_mag", "pc1_20261218", "pc2_20261218", "pc3_20261218",
                 "pc4_20261218", "pc5_20261218", "pc6_20261218"]
    s_mat = StandardScaler().fit_transform(sub[spec_cols].fillna(sub[spec_cols].median()))
    tree_s = cKDTree(s_mat)
    morph_score = (
        StandardScaler().fit_transform(sub[["r50_px"]].to_numpy()).ravel()
        + StandardScaler().fit_transform(sub[["asym_r"]].fillna(0).to_numpy()).ravel()
        - StandardScaler().fit_transform(sub[["c_r"]].fillna(0).to_numpy()).ravel()
    )
    best_row2, best_span2 = None, -1.0
    for idx in cand_idx[::max(1, len(cand_idx) // 300)]:
        nbrs = tree_s.query_ball_point(s_mat[idx], r=0.85)
        if len(nbrs) < 12:
            continue
        ms = morph_score[nbrs]
        span = float(np.quantile(ms, 0.95) - np.quantile(ms, 0.05))
        if span > best_span2:
            best_span2 = span
            order = np.argsort(ms)
            picks = [nbrs[order[int(round(q * (len(order) - 1)))]] for q in np.linspace(0.02, 0.98, 5)]
            best_row2 = picks

    # 3) Largest image-spectrum discrepancy ||c_img - c_spec|| (with clean fits & high S/N)
    disc = np.linalg.norm(ci_sub - cs_sub, axis=1)
    top_disc = np.argsort(disc)[::-1]
    # Pick 5 well-separated high-discrepancy galaxies (avoiding extreme z outliers)
    row3 = []
    for idx in top_disc:
        if 0.04 <= sub.iloc[idx]["z"] <= 0.14:
            row3.append(int(idx))
        if len(row3) == 5:
            break

    return sub, best_row1, best_row2, row3, disc


def plot_bidirectional_atlas(path, sub, row1, row2, row3, disc, src_dir):
    wave = np.load(src_dir / "wavelength_angstrom.npy", allow_pickle=False)
    groups = [
        ("A. Similar visual morphology -> ordered by spectroscopic state (SF to Quiescent)", row1),
        ("B. Similar DESI spectrum -> ordered by visual morphology (Compact to Extended/Asymmetric)", row2),
        ("C. Largest image-spectrum discrepancy ||c_img - c_spec||", row3),
    ]
    fig = plt.figure(figsize=(15.5, 11.2), layout="constrained")
    outer = fig.add_gridspec(3, 1, hspace=0.28)
    records = []
    for g_idx, (title, picks) in enumerate(groups):
        inner = outer[g_idx].subgridspec(2, 5, height_ratios=[2.1, 1.0], hspace=0.06, wspace=0.08)
        for col_i, idx in enumerate(picks):
            r = sub.iloc[idx]
            records.append({
                "panel": title[:1], "rank": col_i + 1, "targetid": int(r.targetid),
                "z": float(r.z), "aperture_r_mag": float(r.aperture_r_mag),
                "r50_px": float(r.r50_px), "c_r": float(r.c_r), "asym_r": float(r.asym_r),
                "axis_ratio": float(r.axis_ratio), "observed_dn4000": float(r.observed_dn4000),
                "fs_log_ssfr": float(r.fs_log_ssfr), "discrepancy": float(disc[idx]),
            })
            ax_im = fig.add_subplot(inner[0, col_i])
            im_rgb = load_fits_rgb(r.fits_path)
            ax_im.imshow(im_rgb, origin="lower")
            ax_im.plot(r.cx, r.cy, "+", color="cyan", ms=5, lw=0.8)
            ax_im.axis("off")
            if col_i == 2:
                ax_im.set_title(f"{title}\nID={int(r.targetid)} | z={r.z:.3f}, Dn4000={r.observed_dn4000:.2f}", fontsize=8.5)
            else:
                ax_im.set_title(f"ID={int(r.targetid)}\nz={r.z:.3f}, Dn4000={r.observed_dn4000:.2f}, C={r.c_r:.2f}", fontsize=7.5)

            ax_sp = fig.add_subplot(inner[1, col_i])
            flux = load_spectrum(src_dir, r.shard, r.shard_row, r.targetid)
            ax_sp.plot(wave, flux, lw=0.45, color="#1f4e79")
            ax_sp.set_xlim(wave.min(), wave.max())
            ax_sp.set_yticks([])
            if g_idx == 2:
                ax_sp.set_xlabel("Rest λ (Å)", fontsize=7)
            else:
                ax_sp.set_xticklabels([])
            ax_sp.tick_params(labelsize=6.5)
            ax_sp.text(0.03, 0.80, f"log sSFR={r.fs_log_ssfr:.1f}\nR50={r.r50_px:.1f}px A={r.asym_r:.2f}",
                       transform=ax_sp.transAxes, fontsize=6.5, va="top",
                       bbox=dict(boxstyle="round,pad=0.15", fc="white", alpha=0.75, ec="none"))
    fig.savefig(path, dpi=165)
    plt.close(fig)
    return pd.DataFrame(records)


def main():
    _, cfg, run, _ = context()
    out = run / "taxonomy_v2"
    out.mkdir(exist_ok=True)
    db_path = run / "galaxy_database.sqlite3"
    coords = pd.read_parquet(run / "multimodal_v2" / "coordinates_all.parquet")

    con = sqlite3.connect(f"file:{db_path}?mode=ro&immutable=1", uri=True)
    df = pd.read_sql_query("""
        SELECT
            g.targetid, g.split, g.healpix, g.z, g.continuum_snr, g.shard, g.shard_row,
            g.pc1_20261218, g.pc2_20261218, g.pc3_20261218, g.pc4_20261218, g.pc5_20261218, g.pc6_20261218,
            d.fits_path, d.cx, d.cy, d.center_review, d.aperture_r_mag, d.r50_px, d.axis_ratio,
            d.c_r, d.asym_r, d.color_gr_16, d.color_rz_16,
            f.fs_logmstar, f.fs_sfr, f.fs_age, f.fs_tauv,
            s.observed_dn4000
        FROM galaxies g
        JOIN development_images d ON g.targetid = d.targetid AND g.split = d.split
        LEFT JOIN fastspecfit f ON g.targetid = f.targetid
        LEFT JOIN spectral_diagnostics s ON g.targetid = s.targetid
        WHERE d.status = 'ok'
        ORDER BY g.split, g.sample_order
    """, con)
    con.close()
    df["targetid"] = df["targetid"].astype(np.int64)
    if not coords["targetid"].equals(df["targetid"]):
        raise ValueError("Coordinate and database targetid ordering mismatch")
    sfr = df["fs_sfr"].to_numpy(float)
    ms = df["fs_logmstar"].to_numpy(float)
    ok = np.isfinite(sfr) & np.isfinite(ms) & (ms > 5) & (ms < 14)
    ssfr = np.full(len(df), np.nan)
    ssfr[ok] = np.log10(np.maximum(sfr[ok], 1e-5)) - ms[ok]
    df["fs_log_ssfr"] = ssfr

    tr_idx = np.flatnonzero(df["split"].eq("train"))
    va_idx = np.flatnonzero(df["split"].eq("validation"))
    blocks = df["healpix"].to_numpy()

    # 1) Spearman correlations between latent coordinates and physical observables on validation
    coord_cols = [c for c in coords.columns if c.startswith(("common_", "img_private_", "spec_private_"))]
    phys_cols = ["z", "fs_logmstar", "fs_log_ssfr", "fs_age", "fs_tauv", "observed_dn4000",
                 "aperture_r_mag", "color_gr_16", "color_rz_16", "r50_px", "c_r", "asym_r", "axis_ratio"]
    corr_mat = pd.DataFrame(index=coord_cols, columns=phys_cols, dtype=float)
    va_coords = coords.iloc[va_idx]
    va_df = df.iloc[va_idx]
    for cc in coord_cols:
        x = va_coords[cc].to_numpy(float)
        for pc in phys_cols:
            y = va_df[pc].to_numpy(float)
            m = np.isfinite(x) & np.isfinite(y)
            corr_mat.loc[cc, pc] = float(spearmanr(x[m], y[m]).statistic) if m.sum() > 20 else np.nan
    corr_mat.to_csv(out / "axis_correlations.csv")

    fig, ax = plt.subplots(figsize=(10.5, 5.2), layout="constrained")
    im = ax.imshow(corr_mat.to_numpy(float), cmap="RdBu_r", vmin=-0.85, vmax=0.85, aspect="auto")
    ax.set_xticks(range(len(phys_cols)), phys_cols, rotation=35, ha="right", fontsize=8.5)
    ax.set_yticks(range(len(coord_cols)), coord_cols, fontsize=8.5)
    for i in range(len(coord_cols)):
        for j in range(len(phys_cols)):
            v = corr_mat.iloc[i, j]
            ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(v) > 0.45 else "black")
    fig.colorbar(im, ax=ax, label="Spearman ρ (validation, N=29,076)")
    ax.set_title("Physical & Morphological Correlations of Shared and Private Coordinates")
    fig.savefig(out / "axis_correlations.png", dpi=160)
    plt.close(fig)

    # 2) GMM stability & continuity analysis across 4 inference modes
    modes = {
        "shared": [c for c in coords if c.startswith("common_")],
        "paired": [c for c in coords if c.startswith(("common_", "img_private_", "spec_private_"))],
        "image": [c for c in coords if c.startswith(("img_common_", "img_private_"))],
        "spectrum": [c for c in coords if c.startswith(("spec_common_", "spec_private_"))],
    }
    mix_rows, diagnostics, probs, saved_mix = [], [], {}, {}
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), layout="constrained")
    for (mode, cols), ax in zip(modes.items(), axes):
        print(f"Fitting GMM stability for mode={mode} ({len(cols)}D)...", flush=True)
        x, prob, rows, sel, scaler, model = fit_mixture_suite(
            coords[cols].to_numpy(float), tr_idx, va_idx, blocks, cfg["seed"], mode
        )
        probs[mode] = prob
        mix_rows.extend(rows)
        sel["intrinsic_dim_2nn_train"] = intrinsic_dim_2nn(x[tr_idx], seed=cfg["seed"])
        diagnostics.append(sel)
        saved_mix[mode] = {"scaler": scaler, "model": model, "columns": cols}
        pca = PCA(n_components=2, random_state=cfg["seed"]).fit(x[tr_idx])
        disp = pca.transform(x[va_idx])
        sub_plot = np.random.default_rng(cfg["seed"]).choice(len(disp), min(5000, len(disp)), replace=False)
        ax.scatter(disp[sub_plot, 0], disp[sub_plot, 1], s=3, alpha=0.45, c=prob[va_idx][sub_plot].argmax(1), cmap="tab10")
        ax.set(title=f"{mode} ({len(cols)}D): BIC k={sel['k']}, ARI={sel['ari_block_median']:.2f}",
               xlabel="PC1", ylabel="PC2")
    fig.savefig(out / "latent_views.png", dpi=155)
    plt.close(fig)
    pd.DataFrame(mix_rows).to_csv(out / "mixtures.csv", index=False)
    dump(saved_mix, out / "mixture_models.joblib")

    # 3) Image-only -> Paired transfer (cluster agreement, calibration, and continuous shared R2)
    p = probs["paired"]
    q = probs["image"]
    known = p.argmax(1)
    target_oh = np.eye(p.shape[1])[known[tr_idx]]
    mapping = q[tr_idx].T @ target_oh
    mapping /= np.maximum(mapping.sum(axis=1, keepdims=True), 1e-9)
    img_pred_prob = q[va_idx] @ mapping
    conf = img_pred_prob.max(1)
    correct = img_pred_prob.argmax(1) == known[va_idx]
    brier = float(np.mean(np.sum((img_pred_prob - np.eye(p.shape[1])[known[va_idx]]) ** 2, axis=1)))
    calib = []
    for lo, hi in zip([0.0, 0.3, 0.5, 0.7, 0.85], [0.3, 0.5, 0.7, 0.85, 1.01]):
        m = (conf >= lo) & (conf < hi)
        if m.any():
            calib.append({"lo": lo, "hi": hi, "n": int(m.sum()),
                          "mean_conf": float(conf[m].mean()), "agreement": float(correct[m].mean())})

    ci_va = coords.iloc[va_idx][[c for c in coords if c.startswith("img_common_")]].to_numpy(float)
    cs_va = coords.iloc[va_idx][[c for c in coords if c.startswith("spec_common_")]].to_numpy(float)
    c_va = coords.iloc[va_idx][[c for c in coords if c.startswith("common_")]].to_numpy(float)
    r2_ci_to_c = float(r2_score(c_va, ci_va))
    r2_ci_to_cs = float(r2_score(cs_va, ci_va))

    # 4) Bidirectional real-galaxy atlas
    print("Selecting bidirectional real-galaxy atlas from 29,076 validation galaxies...", flush=True)
    sub, row1, row2, row3, disc = select_bidirectional_gallery(va_df.reset_index(drop=True), ci_va, cs_va)
    src_dir = (ROOT / cfg["sources"]["objects"]).parent
    atlas_df = plot_bidirectional_atlas(out / "examples_bidirectional.png", sub, row1, row2, row3, disc, src_dir)
    atlas_df.to_csv(out / "examples_bidirectional.csv", index=False)

    # Save compact validation catalog (continuous coords + uncertainty + exploratory GMM)
    cat_val = va_df[["targetid", "split", "healpix", "z", "center_review", "r50_px", "axis_ratio"]].reset_index(drop=True)
    cat_val = pd.concat([cat_val, va_coords.drop(columns=["targetid", "split", "healpix"]).reset_index(drop=True)], axis=1)
    cat_val["paired_component"] = known[va_idx] + 1
    cat_val["paired_ambiguity"] = 1.0 - p[va_idx].max(1)
    cat_val["image_pred_component"] = img_pred_prob.argmax(1) + 1
    cat_val["image_pred_confidence"] = conf
    cat_val["img_spec_discrepancy"] = np.linalg.norm(ci_va - cs_va, axis=1)
    atomic_parquet(cat_val, out / "validation_taxonomy_catalog.parquet")

    summary = {
        "updated": datetime.now().astimezone().isoformat(timespec="seconds"),
        "n_train": int(len(tr_idx)),
        "n_val": int(len(va_idx)),
        "continuous_coordinates_are_primary": True,
        "exploratory_mixtures": diagnostics,
        "image_to_paired_cluster_agreement": float(correct.mean()),
        "image_to_paired_brier": brier,
        "image_to_paired_calibration": calib,
        "val_r2_img_common_to_paired_common": r2_ci_to_c,
        "val_r2_img_common_to_spec_common": r2_ci_to_cs,
    }
    record(out / "taxonomy_summary.json", summary)
    print("\n=== TAXONOMY SUMMARY ===")
    print(pd.DataFrame(diagnostics).to_string(index=False))
    print(f"Image-only -> Paired cluster agreement: {correct.mean():.3f}, Brier: {brier:.3f}")
    print(f"Image-only c_img -> paired c R2: {r2_ci_to_c:.3f}, c_img -> c_spec R2: {r2_ci_to_cs:.3f}")


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
