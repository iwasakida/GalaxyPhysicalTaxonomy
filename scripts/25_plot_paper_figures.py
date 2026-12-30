"""Generate journal-grade scientific PDF figures (Cooray+22 / Uchida+25 design language)."""
import json
from pathlib import Path
import shutil
import sqlite3

from astropy.io import fits
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from common import ROOT, context
import figure_style as fs
from imaging import rgb


def bundle_tables(run: Path, tdir: Path):
    tdir.mkdir(parents=True, exist_ok=True)
    copies = {
        "cca_paired_gains.csv": run / "cca_size_comparison" / "paired_gains.csv",
        "curves_image_metrics.csv": run / "curves_image" / "metrics.csv",
        "full_scale_metrics.csv": run / "full_scale" / "full_scale_metrics.csv",
        "multimodal_v2_metrics.csv": run / "multimodal_v2" / "metrics_v2.csv",
        "taxonomy_mixtures.csv": run / "taxonomy_v2" / "mixtures.csv",
        "taxonomy_axis_correlations.csv": run / "taxonomy_v2" / "axis_correlations.csv",
        "taxonomy_examples_bidirectional.csv": run / "taxonomy_v2" / "examples_bidirectional.csv",
        "morphology_readout_r2.csv": run / "morphology_crossmatch" / "morphology_readout_r2.csv",
        "morphology_correlations.csv": run / "morphology_crossmatch" / "desi_morphology_correlations.csv",
        "ablation_linear_summary.csv": run / "ablation_scale" / "ablation_summary.csv",
        "ablation_linear_stratified.csv": run / "ablation_scale" / "ablation_stratified.csv",
        "ablation_cnn64_summary.csv": run / "ablation_cnn64" / "cnn64_ablation_summary.csv",
        "final_test_metrics.csv": run / "final_test" / "final_test_metrics.csv",
        "final_test_summary.json": run / "final_test" / "final_test_summary.json",
        "taxonomy_summary.json": run / "taxonomy_v2" / "taxonomy_summary.json",
        "multimodal_v2_summary.json": run / "multimodal_v2" / "summary_v2.json",
        "test_protocol_audit.json": run / "final_test" / "test_protocol_audit.json",
    }
    for name, src in copies.items():
        if src.exists():
            shutil.copy2(src, tdir / name)


def build_manifold_bins(run: Path, tdir: Path, nbins=22):
    """Build Cooray+22 Fig. 4 style 2D binned medians on (Shared PC1, Image-Private PC1)."""
    out_csv = tdir / "manifold_2d_bins.csv"
    db = run / "galaxy_database.sqlite3"
    coords_path = run / "multimodal_v2" / "coordinates_all.parquet"
    if not (db.exists() and coords_path.exists()) and out_csv.exists():
        return pd.read_csv(out_csv)

    coords = pd.read_parquet(coords_path)
    tr = coords["split"].eq("train").to_numpy()
    va = coords["split"].eq("validation").to_numpy()
    c_cols = [f"common_{i}" for i in range(1, 5)]
    ui_cols = [f"img_private_{i}" for i in range(1, 5)]
    c_pc1 = PCA(n_components=1, random_state=42).fit(coords.loc[tr, c_cols]).transform(coords.loc[va, c_cols]).ravel()
    ui_pc1 = PCA(n_components=1, random_state=42).fit(coords.loc[tr, ui_cols]).transform(coords.loc[va, ui_cols]).ravel()

    con = sqlite3.connect(f"file:{db}?mode=ro&immutable=1", uri=True)
    va_df = pd.read_sql_query("""
        SELECT g.targetid, d.asym_r, d.c_r, f.fs_logmstar, f.fs_sfr, s.observed_dn4000
        FROM galaxies g
        JOIN development_images d ON g.targetid = d.targetid AND g.split = d.split
        LEFT JOIN fastspecfit f ON g.targetid = f.targetid
        LEFT JOIN spectral_diagnostics s ON g.targetid = s.targetid
        WHERE g.split = 'validation' AND d.status = 'ok'
        ORDER BY g.sample_order
    """, con)
    con.close()
    va_df["targetid"] = va_df["targetid"].astype(np.int64)
    if not coords.loc[va, "targetid"].reset_index(drop=True).equals(va_df["targetid"]):
        raise ValueError("Validation targetid ordering mismatch")

    # Orient shared PC1 so stellar mass increases to the right, and img_private PC1 so asymmetry increases upward
    if np.corrcoef(c_pc1, va_df["fs_logmstar"].fillna(10.0))[0, 1] < 0:
        c_pc1 = -c_pc1
    if np.corrcoef(ui_pc1, va_df["asym_r"].fillna(0.1))[0, 1] < 0:
        ui_pc1 = -ui_pc1

    sfr = va_df["fs_sfr"].to_numpy(float)
    ms = va_df["fs_logmstar"].to_numpy(float)
    ok = np.isfinite(sfr) & np.isfinite(ms) & (ms > 5) & (ms < 14)
    ssfr = np.full(len(va_df), np.nan)
    ssfr[ok] = np.log10(np.maximum(sfr[ok], 1e-5)) - ms[ok]
    va_df["fs_log_ssfr"] = ssfr

    x_lo, x_hi = np.quantile(c_pc1, [0.01, 0.99])
    y_lo, y_hi = np.quantile(ui_pc1, [0.01, 0.99])
    x_edges = np.linspace(x_lo, x_hi, nbins + 1)
    y_edges = np.linspace(y_lo, y_hi, nbins + 1)
    xi = np.digitize(c_pc1, x_edges) - 1
    yi = np.digitize(ui_pc1, y_edges) - 1

    rows = []
    for ix in range(nbins):
        for iy in range(nbins):
            m = (xi == ix) & (yi == iy)
            cnt = int(m.sum())
            if cnt < 8:
                continue
            rows.append({
                "ix": ix, "iy": iy,
                "x_center": float(0.5 * (x_edges[ix] + x_edges[ix + 1])),
                "y_center": float(0.5 * (y_edges[iy] + y_edges[iy + 1])),
                "x_lo": float(x_edges[ix]), "x_hi": float(x_edges[ix + 1]),
                "y_lo": float(y_edges[iy]), "y_hi": float(y_edges[iy + 1]),
                "count": cnt,
                "med_logmstar": float(np.nanmedian(va_df.loc[m, "fs_logmstar"])),
                "med_log_ssfr": float(np.nanmedian(va_df.loc[m, "fs_log_ssfr"])),
                "med_dn4000": float(np.nanmedian(va_df.loc[m, "observed_dn4000"])),
                "med_asym_r": float(np.nanmedian(va_df.loc[m, "asym_r"])),
            })
    df_bins = pd.DataFrame(rows)
    df_bins.to_csv(out_csv, index=False)
    return df_bins


def make_fig1(tdir: Path, fdir: Path):
    """Fig 1 (Uchida+25 dot-and-interval style): CCA scaling, stellar mass & multi-target readout, retrieval."""
    gains = pd.read_csv(tdir / "cca_paired_gains.csv")
    desi_g = gains.loc[gains["dataset"].eq("DESI stellar mass")].copy()
    full_m = pd.read_csv(tdir / "full_scale_metrics.csv")
    f113 = full_m.loc[full_m["subset"].eq("DESI_val_fixed113") & full_m["method"].eq("E_cca2_residual")].iloc[0]
    desi_g = pd.concat([
        desi_g[["n_train_pairs", "cca_gain", "gain_lo", "gain_hi"]],
        pd.DataFrame([{"n_train_pairs": 243195, "cca_gain": f113["D_minus_method"],
                       "gain_lo": f113["gain_lo"], "gain_hi": f113["gain_hi"]}]),
    ], ignore_index=True)

    v2 = pd.read_csv(tdir / "multimodal_v2_metrics.csv")
    te = pd.read_csv(tdir / "final_test_metrics.csv")
    te_m = te.loc[te["target"].eq("group_logmstar")].set_index("method")
    fs_m = full_m.loc[full_m["subset"].eq("DESI_val_full5716") & full_m["target"].eq("group_logmstar")].set_index("method")
    v2_m = v2.loc[(v2["seed"] == 42) & (v2["subset"] == "DESI_val_full5716")].set_index("method")
    te_sum = json.loads((tdir / "final_test_summary.json").read_text())

    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.55), layout="constrained")

    # (a) Linear CCA gain vs N
    ax = axes[0]
    x = desi_g["n_train_pairs"].to_numpy(float)
    y = desi_g["cca_gain"].to_numpy(float)
    lo = y - desi_g["gain_lo"].to_numpy(float)
    hi = desi_g["gain_hi"].to_numpy(float) - y
    ax.axhline(0, color=fs.ZERO, ls=":", lw=0.8)
    ax.errorbar(x, y, yerr=[lo, hi], fmt="o-", color=fs.INDIGO, capsize=2.2, lw=1.0, ms=3.5, elinewidth=0.8)
    ax.set_xscale("log")
    ax.set_xticks([512, 2048, 8192, 32768, 243195], ["512", "2k", "8k", "33k", "243k"])
    ax.minorticks_off()
    ax.set_xlabel(r"Training pairs $N$")
    ax.set_ylabel(r"$\mathrm{MAE}(D) - \mathrm{MAE}(E_{\mathrm{CCA}})$ (dex)")
    ax.yaxis.set_major_locator(MaxNLocator(5))
    fs.tag(ax, "a")

    # (b) Forest dot-and-interval plot of Stellar mass MAE (Val 5,716 vs Frozen Test 172)
    ax = axes[1]
    methods = [
        ("A0_z_total_grz", r"A0 ($z+grz$)"),
        ("B_image", "B (Image)"),
        ("C_spectrum", "C (Spec)"),
        ("D_pca8", "D (PCA-8)"),
        ("V2_joint", "V2 (12D)"),
        ("D_concat", "D (44D)"),
    ]
    ypos = np.arange(len(methods))
    val_x, val_lo, val_hi, te_x, te_lo, te_hi = [], [], [], [], [], []
    for m, _ in methods:
        row_v = v2_m.loc[m] if m == "V2_joint" else fs_m.loc[m]
        row_t = te_m.loc[m]
        val_x.append(row_v["mae"])
        val_lo.append(row_v["mae"] - row_v["mae_lo"])
        val_hi.append(row_v["mae_hi"] - row_v["mae"])
        te_x.append(row_t["mae"])
        te_lo.append(row_t["mae"] - row_t["mae_lo"])
        te_hi.append(row_t["mae_hi"] - row_t["mae"])
    ax.errorbar(val_x, ypos - 0.13, xerr=[val_lo, val_hi], fmt="o", color=fs.INDIGO,
                ms=3.8, capsize=2.0, elinewidth=0.85, label="Val (5,716)")
    ax.errorbar(te_x, ypos + 0.13, xerr=[te_lo, te_hi], fmt="D", color=fs.OCHRE,
                ms=3.5, capsize=2.0, elinewidth=0.85, label="Test (172)")
    ax.set_yticks(ypos, [lbl for _, lbl in methods])
    ax.invert_yaxis()
    ax.set_xlabel("Stellar mass MAE (dex)")
    ax.set_xlim(0.08, 0.255)
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.legend(loc="lower right", handletextpad=0.3, fontsize=7.2)
    fs.tag(ax, "b", loc="tr")

    # (c) Cross-modal retrieval Recall@10 on Frozen Test (dot + seed spread, NO thick bars)
    ax = axes[2]
    ret = te_sum["retrieval"]
    chance = ret["cca2"]["chance"] * 100
    ax.axvline(chance, color=fs.ZERO, ls=":", lw=0.9, label=f"Chance ({chance:.1f}%)")
    rows_ret = [
        ("CCA (2D)\nImg → Spec", [ret["cca2"]["recall_img_to_spec"] * 100], fs.INDIGO, "o"),
        ("CCA (2D)\nSpec → Img", [ret["cca2"]["recall_spec_to_img"] * 100], fs.INDIGO, "s"),
        ("V2 (4D)\nImg → Spec", [ret[f"v2_seed{s}"]["recall_img_to_spec"] * 100 for s in (42, 43, 44)], fs.TEAL, "D"),
        ("V2 (4D)\nSpec → Img", [ret[f"v2_seed{s}"]["recall_spec_to_img"] * 100 for s in (42, 43, 44)], fs.TEAL, "D"),
    ]
    y3 = np.arange(len(rows_ret))
    for i, (_, vals, col, mk) in enumerate(rows_ret):
        mean_v = float(np.mean(vals))
        ax.hlines(i, chance, mean_v, color=col, lw=0.9, alpha=0.55)
        if len(vals) > 1:
            ax.scatter(vals, [i] * len(vals), s=14, color=col, alpha=0.45, zorder=3)
        ax.scatter([mean_v], [i], s=26, color=col, marker=mk, zorder=4)
        ax.text(mean_v + 1.6, i, f"{mean_v:.1f}%", va="center", ha="left", fontsize=7.2, color=fs.INK)
    ax.set_yticks(y3, [r[0] for r in rows_ret])
    ax.invert_yaxis()
    ax.set_xlabel("Test Recall@10 (%)")
    ax.set_xlim(0, 62)
    ax.set_ylim(len(rows_ret) - 0.45, -0.65)
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.legend(loc="upper right", bbox_to_anchor=(0.99, 0.86), fontsize=7.0, handlelength=1.4)
    fs.tag(ax, "c", loc="tr")

    fs.save_pdf(fig, fdir / "fig1_scaling_and_benchmarks.pdf")


def make_fig2(df_bins: pd.DataFrame, tdir: Path, fdir: Path):
    """Fig 2: Top row Cooray+22 Fig.4 manifold property maps; Bottom row Uchida+25 R2 dot-plot & calibration."""
    r2 = pd.read_csv(tdir / "morphology_readout_r2.csv")
    tax = json.loads((tdir / "taxonomy_summary.json").read_text())
    te_sum = json.loads((tdir / "final_test_summary.json").read_text())

    fig = plt.figure(figsize=(7.4, 5.15), layout="constrained")
    gs = fig.add_gridspec(2, 1, height_ratios=[1.08, 1.0], hspace=0.14)

    # Top row: 4 Cooray+22 style 2D binned-median maps on (Shared PC1, Image-Private PC1)
    gs_top = gs[0].subgridspec(1, 4, wspace=0.08)
    x_edges = np.sort(np.unique(np.concatenate([df_bins["x_lo"], df_bins["x_hi"]])))
    y_edges = np.sort(np.unique(np.concatenate([df_bins["y_lo"], df_bins["y_hi"]])))
    nx, ny = len(x_edges) - 1, len(y_edges) - 1

    fields = [
        ("med_logmstar", r"$\log_{10}(M_\star/M_\odot)$", "cividis", "a"),
        ("med_log_ssfr", r"$\log_{10}(\mathrm{sSFR}/\mathrm{yr}^{-1})$", "viridis", "b"),
        ("med_dn4000", r"$D_{\mathrm{n}}4000$", "magma", "c"),
        ("med_asym_r", r"Asymmetry $A_r$", "Blues", "d"),
    ]
    for idx, (col, label, cmap_name, letter) in enumerate(fields):
        ax = fig.add_subplot(gs_top[0, idx])
        grid = np.full((ny, nx), np.nan)
        for r in df_bins.itertuples(index=False):
            grid[int(r.iy), int(r.ix)] = getattr(r, col)
        vmin, vmax = np.nanquantile(grid, [0.03, 0.97])
        mesh = ax.pcolormesh(x_edges, y_edges, grid, cmap=cmap_name, vmin=vmin, vmax=vmax,
                             edgecolors="white", linewidth=0.18, shading="flat")
        ax.set_facecolor("#eceff1")
        ax.set_xlabel(r"Shared PC1 ($c$)")
        if idx == 0:
            ax.set_ylabel(r"Image-private PC1 ($u_{\mathrm{img}}$)")
        else:
            ax.tick_params(labelleft=False)
        ax.xaxis.set_major_locator(MaxNLocator(3))
        ax.yaxis.set_major_locator(MaxNLocator(4))
        fs.tag(ax, letter)
        cb = fig.colorbar(mesh, ax=ax, location="top", pad=0.02, shrink=0.96, aspect=20, extend="both")
        cb.set_label(label, fontsize=8.0, labelpad=2.5)
        cb.ax.xaxis.set_major_locator(MaxNLocator(3))
        cb.ax.tick_params(labelsize=7.2)

    # Bottom row: (e) Cleveland dot plot of 5-fold GroupKFold R2, (f) Image-only transfer calibration
    gs_bot = gs[1].subgridspec(1, 2, width_ratios=[1.45, 1.0], wspace=0.22)

    ax_e = fig.add_subplot(gs_bot[0, 0])
    targets_order = [
        ("DESI_val_3000", "A_cas", r"Asymmetry $A$ (DESI)"),
        ("DESI_val_3000", "S_cas", r"Clumpiness $S$ (DESI)"),
        ("DESI_val_3000", "Gini", r"Gini (DESI)"),
        ("DESI_val_3000", "fs_vdisp", r"Velocity disp. $\sigma_\star$ (DESI)"),
        ("DESI_val_3000", "group_quiescent", r"Quiescence (DESI)"),
        ("MaNGA_VM_148", "TType", r"Hubble T-Type (MaNGA)"),
        ("MaNGA_VM_149", "sersic_n", r"Sérsic $n$ (MaNGA)"),
        ("MaNGA_VM_147", "Bars", r"Bar score (MaNGA)"),
    ]
    spaces = [
        ("common_4D", r"Shared $c$", fs.INDIGO, "o", -0.18),
        ("img_private_4D", r"Img priv. $u_{\mathrm{img}}$", fs.CRIMSON, "s", -0.06),
        ("spec_private_4D", r"Spec priv. $u_{\mathrm{spec}}$", fs.SLATE, "^", 0.06),
        ("V2_joint_12D", r"Joint (12D)", fs.TEAL, "D", 0.18),
    ]
    ax_e.axvline(0, color=fs.ZERO, ls=":", lw=0.75)
    yp = np.arange(len(targets_order))
    for i in yp:
        ax_e.axhline(i, color="#edf0f1", lw=0.6, zorder=-2)
    for sname, slabel, scol, smk, dy in spaces:
        xs = []
        for ds, tg, _ in targets_order:
            row = r2.loc[r2["dataset"].eq(ds) & r2["target"].eq(tg) & r2["space"].eq(sname)]
            xs.append(max(0.0, float(row["r2"].iloc[0])) if len(row) else 0.0)
        ax_e.scatter(xs, yp + dy, s=22, color=scol, marker=smk, label=slabel, zorder=4)
    ax_e.set_yticks(yp, [t[2] for t in targets_order])
    ax_e.invert_yaxis()
    ax_e.set_xlim(-0.02, 0.72)
    ax_e.set_xlabel(r"5-fold HEALPix GroupKFold $R^2$")
    ax_e.legend(loc="lower right", ncol=2, columnspacing=0.8, handletextpad=0.25, fontsize=7.0)
    fs.tag(ax_e, "e", loc="tr")

    # (f) Image-only cluster calibration curve (Uchida+25 Fig.5 style)
    ax_f = fig.add_subplot(gs_bot[0, 1])
    cal = pd.DataFrame(tax["image_to_paired_calibration"])
    ax_f.plot([0.2, 1.0], [0.2, 1.0], color=fs.ZERO, ls=":", lw=0.9, label="Ideal 1:1")
    ax_f.plot(cal["mean_conf"], cal["agreement"], "o-", color=fs.INDIGO, ms=4.2, lw=1.1,
              label="Validation (29,076)")
    # Overlay overall & high-conf frozen test points
    te_tr = te_sum["image_only_transfer"]
    ax_f.scatter([0.89], [te_tr["high_conf_gt085_agreement"]], s=36, marker="D", color=fs.TEAL, zorder=5,
                 label=f"Test $p\\geq 0.85$ ({te_tr['high_conf_gt085_agreement']*100:.1f}%)")
    ax_f.text(0.05, 0.78,
              f"Image-only transfer (test):\n"
              f"$R^2(c_{{\\mathrm{{img}}}}\\to c_{{\\mathrm{{spec}}}}) = {te_tr['r2_c_img_to_c_spec_seed42']:.3f}$\n"
              f"$R^2(c_{{\\mathrm{{img}}}}\\to c) = {te_tr['r2_c_img_to_c']:.3f}$\n"
              f"10-GMM agree = {te_tr['cluster_agreement_10gmm']*100:.1f}%",
              transform=ax_f.transAxes, fontsize=7.2, va="top",
              bbox={"facecolor": "white", "edgecolor": "#d0d5d9", "lw": 0.5, "pad": 2.5})
    ax_f.set_xlim(0.22, 0.98)
    ax_f.set_ylim(0.22, 0.98)
    ax_f.set_xlabel("Image-only predicted probability")
    ax_f.set_ylabel("Empirical paired-GMM agreement")
    ax_f.legend(loc="lower right", fontsize=6.9, handletextpad=0.3)
    fs.tag(ax_f, "f")

    fs.save_pdf(fig, fdir / "fig2_disentanglement_morphology.pdf")


def make_fig3(run: Path, tdir: Path, fdir: Path, cfg):
    """Fig 3: Scientific Bidirectional Real-Galaxy Atlas with wavelength guides and clean serif labels."""
    ex = pd.read_csv(tdir / "taxonomy_examples_bidirectional.csv")
    con = sqlite3.connect(f"file:{run / 'galaxy_database.sqlite3'}?mode=ro&immutable=1", uri=True)
    ids_sql = ",".join(str(int(x)) for x in ex["targetid"])
    meta = pd.read_sql_query(f"""
        SELECT g.targetid, g.shard, g.shard_row, d.fits_path, d.cx, d.cy
        FROM galaxies g
        JOIN development_images d ON g.targetid = d.targetid AND g.split = d.split
        WHERE g.targetid IN ({ids_sql}) AND d.status = 'ok'
    """, con)
    con.close()
    meta["targetid"] = meta["targetid"].astype(np.int64)
    ex["targetid"] = ex["targetid"].astype(np.int64)
    ex = ex.merge(meta, on="targetid", validate="one_to_one")

    src_dir = (ROOT / cfg["sources"]["objects"]).parent
    wave = np.load(src_dir / "wavelength_angstrom.npy", allow_pickle=False)

    headers = {
        "A": r"(a) Matched visual morphology — ordered by spectroscopic state (star-forming $\rightarrow$ quiescent)",
        "B": r"(b) Matched DESI spectrum — ordered by visual morphology (compact elliptical $\rightarrow$ interacting)",
        "C": r"(c) Largest image–spectrum discrepancy $\|c_{\mathrm{img}} - c_{\mathrm{spec}}\|$ (anomalies, blends & artifacts)",
    }
    fig = plt.figure(figsize=(7.4, 7.6))
    outer = fig.add_gridspec(3, 1, hspace=0.48, top=0.945, bottom=0.05, left=0.025, right=0.985)
    for g_idx, pkey in enumerate(["A", "B", "C"]):
        sub = ex.loc[ex["panel"].eq(pkey)].sort_values("rank").reset_index(drop=True)
        ax_hdr = fig.add_subplot(outer[g_idx])
        ax_hdr.set_axis_off()
        ax_hdr.set_title(headers[pkey], fontsize=8.5, loc="left", pad=22)

        inner = outer[g_idx].subgridspec(2, 5, height_ratios=[2.0, 1.05], hspace=0.08, wspace=0.07)
        for col_i, r in enumerate(sub.itertuples(index=False)):
            ax_im = fig.add_subplot(inner[0, col_i])
            with fits.open(r.fits_path) as hdul:
                arr = np.asarray(hdul[0].data, dtype=np.float32)
            ax_im.imshow(rgb(arr), origin="lower")
            ax_im.plot(r.cx, r.cy, "+", color="cyan", ms=4.0, mew=0.65)
            ax_im.axis("off")
            ax_im.set_title(
                rf"$z={r.z:.3f},\ D_{{\mathrm{{n}}}}={r.observed_dn4000:.2f}$" + "\n" +
                rf"$R_{{50}}={r.r50_px:.1f}\,\mathrm{{px}},\ A={r.asym_r:.2f}$",
                fontsize=6.6, pad=2.0,
            )

            ax_sp = fig.add_subplot(inner[1, col_i])
            fs.wave_guides(ax_sp)
            p = src_dir / "spectra" / str(r.shard)
            if not p.suffix:
                p = p.with_suffix(".npz")
            with np.load(p, allow_pickle=False) as sp:
                idx = int(r.shard_row)
                flux = np.where(sp["valid"][idx].astype(bool), sp["flux"][idx], np.nan)
            ax_sp.plot(wave, flux, lw=0.42, color=fs.INDIGO)
            ax_sp.set_yticks([])
            ax_sp.tick_params(top=False, right=False, labelsize=6.4)
            if g_idx == 2:
                ax_sp.set_xlabel(r"Rest $\lambda$ (Å)", fontsize=7.0)
            else:
                ax_sp.set_xticklabels([])

    fs.save_pdf(fig, fdir / "fig3_bidirectional_atlas.pdf", dpi=200)


def make_fig4(tdir: Path, fdir: Path):
    """Fig 4 (Uchida+25 forest-plot style): Azimuthal phase-scrambling ablation (Linear vs 64x64 CNN)."""
    lin = pd.read_csv(tdir / "ablation_linear_summary.csv")
    cnn = pd.read_csv(tdir / "ablation_cnn64_summary.csv")

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.15), sharex=True, layout="constrained")

    # (a) Linear image-only refit
    ax = axes[0]
    variants = [
        ("radial_only", "Radial only"),
        ("global", "Global rot."),
        ("center", "Center scram."),
        ("outer", "Outer scram."),
        ("all", "All rings scram."),
    ]
    sub_m = lin.loc[lin["regime"].eq("image_only") & lin["target"].eq("group_logmstar")
                    & lin["eval_type"].isin(["radial_only", "refit_retrained"])]
    sub_d = lin.loc[lin["regime"].eq("image_only") & lin["target"].eq("observed_dn4000")
                    & lin["eval_type"].isin(["radial_only", "refit_retrained"])]
    agg_m = sub_m.groupby("variant")[["delta_vs_orig", "delta_lo", "delta_hi"]].mean().reindex([v[0] for v in variants])
    agg_d = sub_d.groupby("variant")[["delta_vs_orig", "delta_lo", "delta_hi"]].mean().reindex([v[0] for v in variants])

    yp = np.arange(len(variants))
    ax.axvline(0, color=fs.ZERO, ls=":", lw=0.85)
    ax.errorbar(agg_m["delta_vs_orig"], yp - 0.14,
                xerr=[agg_m["delta_vs_orig"] - agg_m["delta_lo"], agg_m["delta_hi"] - agg_m["delta_vs_orig"]],
                fmt="o", color=fs.INDIGO, ms=3.8, capsize=2.2, elinewidth=0.85, label=r"$M_\star$ (dex)")
    ax.errorbar(agg_d["delta_vs_orig"], yp + 0.14,
                xerr=[agg_d["delta_vs_orig"] - agg_d["delta_lo"], agg_d["delta_hi"] - agg_d["delta_vs_orig"]],
                fmt="s", color=fs.OCHRE, ms=3.6, capsize=2.2, elinewidth=0.85, label=r"$D_{\mathrm{n}}4000$")
    ax.set_yticks(yp, [v[1] for v in variants])
    ax.set_ylim(len(variants) - 0.45, -0.82)
    ax.set_xlabel(r"$\Delta\mathrm{MAE}$ vs. original (positive = worse)")
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2, fontsize=7.2)
    fs.tag(ax, "a", "Linear image-only")

    # (b) 64x64 Residual CNN ablation
    ax = axes[1]
    c_items = [
        ("frozen_sensitivity", "center", "Frozen: center"),
        ("frozen_sensitivity", "outer", "Frozen: outer"),
        ("frozen_sensitivity", "all", "Frozen: all rings"),
        ("refit_retrained", "global", "Refit: global rot."),
        ("refit_retrained", "all", "Refit: all rings"),
    ]
    c_agg = cnn.groupby(["target", "eval_type", "variant"])[["delta_vs_orig", "delta_lo", "delta_hi"]].mean()
    yp2 = np.arange(len(c_items))
    ax.axvline(0, color=fs.ZERO, ls=":", lw=0.85)
    for dy, tname, fmt, col, lbl in [
        (-0.14, "group_logmstar", "o", fs.INDIGO, r"$M_\star$ (dex)"),
        (0.14, "observed_dn4000", "s", fs.OCHRE, r"$D_{\mathrm{n}}4000$"),
    ]:
        xs, xlo, xhi = [], [], []
        for et, va, _ in c_items:
            row = c_agg.loc[(tname, et, va)]
            xs.append(row["delta_vs_orig"])
            xlo.append(row["delta_vs_orig"] - row["delta_lo"])
            xhi.append(row["delta_hi"] - row["delta_vs_orig"])
        ax.errorbar(xs, yp2 + dy, xerr=[xlo, xhi], fmt=fmt, color=col, ms=3.8, capsize=2.2, elinewidth=0.85, label=lbl)
    ax.set_yticks(yp2, [c[2] for c in c_items])
    ax.set_ylim(len(c_items) - 0.45, -0.82)
    ax.set_xlabel(r"$\Delta\mathrm{MAE}$ vs. original CNN (positive = worse)")
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2, fontsize=7.2)
    fs.tag(ax, "b", r"$64\times64$ CNN (3 seeds)", loc="tr")

    fs.save_pdf(fig, fdir / "fig4_azimuthal_ablation.pdf")


def main():
    _, cfg, run, _ = context()
    fs.configure()
    pdir = ROOT / "paper"
    fdir = pdir / "figures"
    tdir = pdir / "tables"
    fdir.mkdir(parents=True, exist_ok=True)
    tdir.mkdir(parents=True, exist_ok=True)
    bundle_tables(run, tdir)
    df_bins = build_manifold_bins(run, tdir)
    make_fig1(tdir, fdir)
    make_fig2(df_bins, tdir, fdir)
    make_fig3(run, tdir, fdir, cfg)
    make_fig4(tdir, fdir)
    print("Regenerated all 4 scientific PDF figures and bundled manifold_2d_bins.csv.")


if __name__ == "__main__":
    main()
