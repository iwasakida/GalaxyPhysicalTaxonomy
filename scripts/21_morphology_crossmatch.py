"""Compute CAS, Gini, M20 on DR9 FITS and cross-match MaNGA Visual Morphology (T-Type, Bars, Tidal)."""
from datetime import datetime
from importlib import import_module
import sqlite3

from astropy.io import fits
from joblib import load
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
import torch

from common import ROOT, atomic_parquet, context, pcs, record
from modeling import standardizer

BENCH = import_module("17_full_scale_benchmark")
V2 = import_module("18_improved_multimodal")


def compute_cas_gini_m20(r_plane, valid, cx, cy, r50_px):
    """Compute standard non-parametric morphology: C, A, S, Gini, M20 on r-band linear flux."""
    h, w = r_plane.shape
    yy, xx = np.indices((h, w))
    rr = np.hypot(xx - cx, yy - cy)
    # Background subtraction from outer annulus (44..60 px)
    sky_mask = valid & (rr >= 44) & (rr <= 60)
    sky = float(np.median(r_plane[sky_mask])) if sky_mask.sum() > 20 else 0.0
    img = np.where(valid, r_plane - sky, 0.0)

    # Aperture radius = min(40, max(12, 2.5 * r50))
    r_ap = float(np.clip(2.5 * r50_px if np.isfinite(r50_px) and r50_px > 2 else 18.0, 12.0, 40.0))
    ap_mask = valid & (rr <= r_ap)
    if ap_mask.sum() < 25:
        return dict(C_cas=np.nan, A_cas=np.nan, S_cas=np.nan, Gini=np.nan, M20=np.nan)

    # 1) Concentration C = 5 * log10(r80 / r20)
    radii = np.linspace(1.0, r_ap, 80)
    enc = np.array([img[valid & (rr <= rad)].sum() for rad in radii])
    total = enc[-1]
    if total <= 0:
        return dict(C_cas=np.nan, A_cas=np.nan, S_cas=np.nan, Gini=np.nan, M20=np.nan)
    r20 = float(np.interp(0.2 * total, enc, radii))
    r80 = float(np.interp(0.8 * total, enc, radii))
    C_cas = float(5.0 * np.log10(max(r80, 0.5) / max(r20, 0.5)))

    # 2) Asymmetry A (180-deg rotation around center, background-corrected)
    rot = img[::-1, ::-1]
    v_both = ap_mask & valid[::-1, ::-1]
    denom = float(np.abs(img[v_both]).sum())
    A_raw = float(np.abs(img[v_both] - rot[v_both]).sum() / denom) if denom > 0 else np.nan
    bg_both = sky_mask & valid[::-1, ::-1]
    if bg_both.sum() > 20 and denom > 0:
        bg_a = float(np.abs(img[bg_both] - rot[bg_both]).sum() * (v_both.sum() / bg_both.sum()) / denom)
        A_cas = max(0.0, A_raw - bg_a)
    else:
        A_cas = A_raw

    # 3) Smoothness / Clumpiness S (residual after Gaussian smoothing with sigma = 0.25 * r_ap, excluding core r<2px)
    sigma = max(1.0, 0.2 * r_ap)
    smooth = gaussian_filter(img, sigma=sigma)
    s_mask = ap_mask & (rr >= 2.0)
    resid = np.maximum(img - smooth, 0.0)
    s_denom = float(np.abs(img[s_mask]).sum())
    S_cas = float(resid[s_mask].sum() / s_denom) if s_denom > 0 else np.nan

    # 4) Gini coefficient on positive pixels inside aperture (Lotz+2004)
    vals = np.sort(np.abs(img[ap_mask]))
    n = len(vals)
    mean_v = vals.mean()
    if mean_v > 0 and n > 5:
        idx = np.arange(1, n + 1, dtype=float)
        Gini = float(((2.0 * idx - n - 1.0) * vals).sum() / (mean_v * n * (n - 1.0)))
    else:
        Gini = np.nan

    # 5) M20 (second-order moment of brightest 20% of galaxy flux, Lotz+2004)
    pos_mask = ap_mask & (img > 0)
    if pos_mask.sum() > 10:
        f_pos = img[pos_mask]
        y_pos, x_pos = yy[pos_mask], xx[pos_mask]
        x_c = float((f_pos * x_pos).sum() / f_pos.sum())
        y_c = float((f_pos * y_pos).sum() / f_pos.sum())
        m_i = f_pos * ((x_pos - x_c) ** 2 + (y_pos - y_c) ** 2)
        m_tot = float(m_i.sum())
        order = np.argsort(f_pos)[::-1]
        csum = np.cumsum(f_pos[order])
        k20 = max(1, int(np.searchsorted(csum, 0.2 * f_pos.sum()) + 1))
        m_20 = float(m_i[order[:k20]].sum())
        M20 = float(np.log10(max(m_20, 1e-12) / max(m_tot, 1e-12)))
    else:
        M20 = np.nan

    return dict(C_cas=C_cas, A_cas=A_cas, S_cas=S_cas, Gini=Gini, M20=M20)


def main():
    _, cfg, run, _ = context()
    out = run / "morphology_crossmatch"
    out.mkdir(exist_ok=True)
    db_path = run / "galaxy_database.sqlite3"

    # 1) Load DESI validation coordinates + physical catalog (stratified 3,000 galaxies for CAS/Gini/M20)
    coords = pd.read_parquet(run / "multimodal_v2" / "coordinates_all.parquet")
    con = sqlite3.connect(f"file:{db_path}?mode=ro&immutable=1", uri=True)
    va_df = pd.read_sql_query("""
        SELECT
            g.targetid, g.split, g.healpix, g.z, g.sample_order,
            d.fits_path, d.cx, d.cy, d.r50_px, d.axis_ratio, d.center_review,
            p.group_quiescent, p.group_is_sat, p.fs_vdisp, p.fs_fiber_fraction_r
        FROM galaxies g
        JOIN development_images d ON g.targetid = d.targetid AND g.split = d.split
        LEFT JOIN physical_catalog p ON g.targetid = p.targetid
        WHERE g.split = 'validation' AND d.status = 'ok'
        ORDER BY g.sample_order
    """, con)
    con.close()
    va_df["targetid"] = va_df["targetid"].astype(np.int64)
    va_coords = coords.loc[coords["split"].eq("validation")].reset_index(drop=True)
    merged_va = va_df.merge(va_coords, on=["targetid", "split", "healpix"], validate="one_to_one")

    rng = np.random.default_rng(cfg["seed"])
    n_morph = min(3000, len(merged_va))
    sel_idx = np.sort(rng.choice(len(merged_va), n_morph, replace=False))
    sub = merged_va.iloc[sel_idx].reset_index(drop=True)
    print(f"Computing CAS, Gini, M20 for {len(sub):,} DESI validation galaxies...", flush=True)
    morph_rows = []
    for r in sub.itertuples(index=False):
        with fits.open(r.fits_path) as hdul:
            arr = np.asarray(hdul[0].data, dtype=np.float32)
        r_plane = arr[1]
        valid = np.isfinite(r_plane)
        morph_rows.append(compute_cas_gini_m20(np.where(valid, r_plane, 0.0), valid, r.cx, r.cy, r.r50_px))
    morph_df = pd.concat([sub[["targetid", "healpix", "z", "r50_px", "axis_ratio", "center_review",
                               "group_quiescent", "group_is_sat", "fs_vdisp", "fs_fiber_fraction_r"]],
                          pd.DataFrame(morph_rows)], axis=1)
    atomic_parquet(morph_df, out / "desi_val_morphology_3000.parquet")

    # Compute Spearman correlations and 5-fold R2 from latent spaces to CAS/Gini/M20/quiescent/vdisp
    coord_cols = [c for c in sub.columns if c.startswith(("common_", "img_private_", "spec_private_"))]
    morph_targets = ["C_cas", "A_cas", "S_cas", "Gini", "M20", "axis_ratio", "group_quiescent", "fs_vdisp"]
    corr_desi = pd.DataFrame(index=coord_cols, columns=morph_targets, dtype=float)
    for cc in coord_cols:
        x = sub[cc].to_numpy(float)
        for mt in morph_targets:
            y = morph_df[mt].to_numpy(float)
            m = np.isfinite(x) & np.isfinite(y)
            corr_desi.loc[cc, mt] = float(spearmanr(x[m], y[m]).statistic) if m.sum() > 30 else np.nan
    corr_desi.to_csv(out / "desi_morphology_correlations.csv")

    # Predict CAS/Gini/M20 from shared vs img_private vs spec_private vs joint (5-fold HEALPix GroupKFold)
    groups = sub["healpix"].to_numpy()
    spaces = {
        "common_4D": sub[[f"common_{i}" for i in range(1, 5)]].to_numpy(float),
        "img_private_4D": sub[[f"img_private_{i}" for i in range(1, 5)]].to_numpy(float),
        "spec_private_4D": sub[[f"spec_private_{i}" for i in range(1, 5)]].to_numpy(float),
        "V2_joint_12D": sub[coord_cols].to_numpy(float),
        "V2_image_only_8D": sub[[f"img_common_{i}" for i in range(1, 5)] +
                                [f"img_private_{i}" for i in range(1, 5)]].to_numpy(float),
    }
    r2_rows = []
    for mt in morph_targets:
        y = morph_df[mt].to_numpy(float)
        ok = np.isfinite(y)
        if ok.sum() < 100:
            continue
        gkf = GroupKFold(5)
        for sname, X in spaces.items():
            preds = np.full(ok.sum(), np.nan)
            X_ok, y_ok, g_ok = X[ok], y[ok], groups[ok]
            for tr, va in gkf.split(X_ok, y_ok, g_ok):
                m = make_pipeline(standardizer(), Ridge(alpha=10.0)).fit(X_ok[tr], y_ok[tr])
                preds[va] = m.predict(X_ok[va])
            r2_rows.append({"dataset": "DESI_val_3000", "target": mt, "space": sname,
                            "n": int(ok.sum()), "r2": float(r2_score(y_ok, preds)),
                            "spearman": float(spearmanr(y_ok, preds).statistic)})

    # 2) Cross-match MaNGA 149 against MaNGA Visual Morphology (T-Type, Bars, Edge_on, Tidal, CAS)
    print("Cross-matching MaNGA 149 with MaNGA Visual Morphology (T-Type, Bars, Tidal)...", flush=True)
    manga = pd.read_parquet(run / "manga_analysis_sample.parquet")
    cutouts = pd.read_parquet(run / "manga_validation_cutouts.parquet")
    usable = manga.merge(cutouts.loc[cutouts.status.eq("ok")], on=["targetid", "split"],
                         suffixes=("_nsa", ""), validate="one_to_one")
    vm_path = ROOT.parent / "MaNGA_BarCompleteness" / "raw" / "manga_visual_morpho-2.0.1.fits"
    with fits.open(vm_path) as hdul:
        d = hdul[1].data
        vm = pd.DataFrame({
            "plateifu": [str(x).strip() for x in d["plateifu"]],
            "vm_type": [str(x).strip() for x in d["Type"]],
            "TType": np.asarray(d["TType"], dtype=float),
            "Unsure": np.asarray(d["Unsure"], dtype=float),
            "Bars": np.asarray(d["Bars"], dtype=float),
            "Edge_on": np.asarray(d["Edge_on"], dtype=float),
            "Tidal": np.asarray(d["Tidal"], dtype=float),
            "vm_C": np.asarray(d["C"], dtype=float),
            "vm_A": np.asarray(d["A"], dtype=float),
            "vm_S": np.asarray(d["S"], dtype=float),
            "cas_flag": np.asarray(d["cas_flag"], dtype=int),
        })
    vm = vm.drop_duplicates("plateifu", keep="first")
    usable["plateifu_clean"] = usable["plateifu"].astype(str).str.strip()
    m_vm = usable.merge(vm, left_on="plateifu_clean", right_on="plateifu", how="left", suffixes=("", "_vm"))
    n_matched = int(m_vm["TType"].notna().sum())
    unmatch_rate = float(1.0 - n_matched / len(m_vm))
    print(f"MaNGA Visual Morphology matched: {n_matched}/{len(m_vm)} (unmatched rate={unmatch_rate:.3f})", flush=True)

    # Encode MaNGA 149 with frozen V2 seed42
    tforms = load(run / "multimodal_v2" / "transforms.joblib")
    ckpt = torch.load(run / "multimodal_v2" / "seed42" / "model.pt", map_location="cpu", weights_only=True)
    model = V2.SharedPrivateNetV2(ckpt["img_feat_dim"], ckpt["spec_dim"], ckpt["common_dim"], ckpt["private_dim"], ckpt["use_cnn"])
    model.load_state_dict(ckpt["weights"])
    vec = BENCH.pooled16_from_blobs(m_vm["cnn32"], m_vm["cnn32_mask"])
    img_raw = np.column_stack([m_vm[BENCH.IMAGE_PHOT_COLS].to_numpy(float), tforms["pixel_pca"].transform(vec)])
    spec_raw = m_vm[pcs(cfg["spectral_seed"])].to_numpy(float)
    c, ci, ui, cs, us = V2.encode_all(model, m_vm, tforms["img_scaler"].transform(img_raw),
                                      tforms["spec_scaler"].transform(spec_raw), use_cnn=ckpt["use_cnn"])

    m_spaces = {
        "common_4D": c,
        "img_private_4D": ui,
        "spec_private_4D": us,
        "V2_joint_12D": np.column_stack([c, ui, us]),
        "V2_image_only_8D": np.column_stack([ci, ui]),
    }
    m_groups = m_vm["healpix"].to_numpy()
    for mt in ["TType", "Bars", "Tidal", "vm_C", "vm_A", "sersic_n"]:
        y = m_vm[mt].to_numpy(float)
        if mt in ("vm_C", "vm_A"):
            y = np.where((m_vm["cas_flag"].fillna(-1) == 0) & (y > -90), y, np.nan)
        elif mt == "TType":
            y = np.where(y > -90, y, np.nan)
        elif mt in ("Bars", "Tidal"):
            y = np.where((y >= 0) & (y <= 5), y, np.nan)
        ok = np.isfinite(y)
        if ok.sum() < 40:
            continue
        gkf = GroupKFold(5)
        for sname, X in m_spaces.items():
            preds = np.full(ok.sum(), np.nan)
            X_ok, y_ok, g_ok = X[ok], y[ok], m_groups[ok]
            for tr, va in gkf.split(X_ok, y_ok, g_ok):
                reg = make_pipeline(standardizer(), Ridge(alpha=10.0)).fit(X_ok[tr], y_ok[tr])
                preds[va] = reg.predict(X_ok[va])
            r2_rows.append({"dataset": f"MaNGA_VM_{int(ok.sum())}", "target": mt, "space": sname,
                            "n": int(ok.sum()), "r2": float(r2_score(y_ok, preds)),
                            "spearman": float(spearmanr(y_ok, preds).statistic)})

    r2_df = pd.DataFrame(r2_rows)
    r2_df.to_csv(out / "morphology_readout_r2.csv", index=False)

    # Heatmap of DESI CAS/Gini/M20 correlations
    fig, ax = plt.subplots(figsize=(9.0, 5.2), layout="constrained")
    im = ax.imshow(corr_desi.to_numpy(float), cmap="RdBu_r", vmin=-0.8, vmax=0.8, aspect="auto")
    ax.set_xticks(range(len(morph_targets)), morph_targets, rotation=30, ha="right", fontsize=9)
    ax.set_yticks(range(len(coord_cols)), coord_cols, fontsize=8.5)
    for i in range(len(coord_cols)):
        for j in range(len(morph_targets)):
            v = corr_desi.iloc[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=7.5,
                        color="white" if abs(v) > 0.4 else "black")
    fig.colorbar(im, ax=ax, label="Spearman ρ (DESI validation, N=3,000)")
    ax.set_title("Morphological Indicators (CAS, Gini, M20, Quiescent, σ*) vs Shared/Private Coordinates")
    fig.savefig(out / "desi_morphology_correlations.png", dpi=160)
    plt.close(fig)

    record(out / "morphology_summary.json", {
        "updated": datetime.now().astimezone().isoformat(timespec="seconds"),
        "desi_val_n": int(len(sub)),
        "manga_total": int(len(m_vm)),
        "manga_visual_morpho_matched": n_matched,
        "manga_visual_morpho_unmatch_rate": unmatch_rate,
    })

    print("\n=== MORPHOLOGY READOUT (5-fold GroupKFold R2 & Spearman) ===")
    piv = r2_df.pivot(index=["dataset", "target"], columns="space", values="r2")[
        ["common_4D", "img_private_4D", "spec_private_4D", "V2_image_only_8D", "V2_joint_12D"]
    ]
    print(piv.round(3).to_string())


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
