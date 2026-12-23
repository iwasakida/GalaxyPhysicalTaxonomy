"""Generate publication-quality vector PDF figures and bundled aggregate tables for the manuscript."""
from pathlib import Path
import shutil

from astropy.io import fits
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import ROOT, context
from imaging import rgb


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.2,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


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


def make_fig1(tdir: Path, fdir: Path):
    """Fig 1: (a) CCA gain shrinkage vs N, (b) Validation & Final Test stellar mass + retrieval."""
    import json

    gains = pd.read_csv(tdir / "cca_paired_gains.csv")
    desi_g = gains.loc[gains["dataset"].eq("DESI stellar mass")].copy()
    # Add N=243,195 point from full_scale_metrics (fixed 113)
    fs = pd.read_csv(tdir / "full_scale_metrics.csv")
    f113 = fs.loc[fs["subset"].eq("DESI_val_fixed113") & fs["method"].eq("E_cca2_residual")].iloc[0]
    extra = pd.DataFrame([{
        "n_train_pairs": 243195, "cca_gain": f113["D_minus_method"],
        "gain_lo": f113["gain_lo"], "gain_hi": f113["gain_hi"],
    }])
    desi_g = pd.concat([desi_g[["n_train_pairs", "cca_gain", "gain_lo", "gain_hi"]], extra], ignore_index=True)

    v2 = pd.read_csv(tdir / "multimodal_v2_metrics.csv")
    v2_s42 = v2.loc[(v2["seed"] == 42) & (v2["subset"] == "DESI_val_full29k") & (v2["method"] == "V2_joint")]
    te = pd.read_csv(tdir / "final_test_metrics.csv")
    te_m = te.loc[te["target"].eq("group_logmstar")].set_index("method")
    fs_m = fs.loc[fs["subset"].eq("DESI_val_full5716") & fs["target"].eq("group_logmstar")].set_index("method")
    v2_m = v2.loc[(v2["seed"] == 42) & (v2["subset"] == "DESI_val_full5716")].set_index("method")
    te_sum = json.loads((tdir / "final_test_summary.json").read_text())

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.35), layout="constrained")

    # Panel (a): CCA gain vs N
    ax = axes[0]
    x = desi_g["n_train_pairs"].to_numpy(float)
    y = desi_g["cca_gain"].to_numpy(float)
    lo = y - desi_g["gain_lo"].to_numpy(float)
    hi = desi_g["gain_hi"].to_numpy(float) - y
    ax.axhline(0, color="0.45", ls="--", lw=0.9)
    ax.errorbar(x, y, yerr=[lo, hi], fmt="o-", color="#1f5a99", capsize=3, lw=1.4, ms=4.5)
    ax.set_xscale("log")
    ax.set_title("(a) Linear CCA gain vanishes at scale", fontweight="bold")
    ax.set_xlabel("Training image–spectrum pairs (N)")
    ax.set_ylabel("MAE(D_concat) − MAE(E_CCA) [dex]")
    ax.set_xticks([512, 2048, 8192, 32768, 243195], ["512", "2k", "8k", "33k", "243k"])
    ax.minorticks_off()
    ax.grid(alpha=0.22)

    # Panel (b): Stellar mass MAE across Val (5,716) and Frozen Test (172)
    ax = axes[1]
    methods = ["A0_z_total_grz", "B_image", "C_spectrum", "V2_joint", "D_concat"]
    labels = ["A0\nz+grz", "B\nImage", "C\nSpec", "V2\n12D", "D\n44D"]
    val_vals = [
        fs_m.loc["A0_z_total_grz", "mae"], fs_m.loc["B_image", "mae"],
        fs_m.loc["C_spectrum", "mae"], v2_m.loc["V2_joint", "mae"], fs_m.loc["D_concat", "mae"],
    ]
    val_lo = [
        val_vals[0] - fs_m.loc["A0_z_total_grz", "mae_lo"], val_vals[1] - fs_m.loc["B_image", "mae_lo"],
        val_vals[2] - fs_m.loc["C_spectrum", "mae_lo"], val_vals[3] - v2_m.loc["V2_joint", "mae_lo"],
        val_vals[4] - fs_m.loc["D_concat", "mae_lo"],
    ]
    val_hi = [
        fs_m.loc["A0_z_total_grz", "mae_hi"] - val_vals[0], fs_m.loc["B_image", "mae_hi"] - val_vals[1],
        fs_m.loc["C_spectrum", "mae_hi"] - val_vals[2], v2_m.loc["V2_joint", "mae_hi"] - val_vals[3],
        fs_m.loc["D_concat", "mae_hi"] - val_vals[4],
    ]
    te_vals = [te_m.loc[m, "mae"] for m in methods]
    te_lo = [te_m.loc[m, "mae"] - te_m.loc[m, "mae_lo"] for m in methods]
    te_hi = [te_m.loc[m, "mae_hi"] - te_m.loc[m, "mae"] for m in methods]
    pos = np.arange(len(methods))
    w = 0.36
    ax.bar(pos - w / 2, val_vals, w, yerr=[val_lo, val_hi], capsize=2.5,
           color="#4c78a8", label="Validation (5,716)", alpha=0.92)
    ax.bar(pos + w / 2, te_vals, w, yerr=[te_lo, te_hi], capsize=2.5,
           color="#e45756", label="Frozen Test (172)", alpha=0.88)
    ax.set_xticks(pos, labels)
    ax.set_ylabel("Stellar mass MAE (dex)")
    ax.set_title("(b) Stellar mass readout (95% sky-block CI)", fontweight="bold")
    ax.set_ylim(0, 0.255)
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", alpha=0.22)

    # Panel (c): Final test bidirectional retrieval Recall@10 (921 queries)
    ax = axes[2]
    ret = te_sum["retrieval"]
    chance = ret["cca2"]["chance"] * 100
    i2s = [ret["cca2"]["recall_img_to_spec"] * 100,
           np.mean([ret[f"v2_seed{s}"]["recall_img_to_spec"] for s in (42, 43, 44)]) * 100]
    s2i = [ret["cca2"]["recall_spec_to_img"] * 100,
           np.mean([ret[f"v2_seed{s}"]["recall_spec_to_img"] for s in (42, 43, 44)]) * 100]
    p2 = np.arange(2)
    ax.axhline(chance, color="0.35", ls="--", lw=1.0, label=f"Chance ({chance:.1f}%)")
    ax.bar(p2 - 0.18, i2s, 0.34, color="#2a9d8f", label="Image → Spec")
    ax.bar(p2 + 0.18, s2i, 0.34, color="#e9c46a", edgecolor="0.35", lw=0.6, label="Spec → Image")
    for i in range(2):
        ax.text(p2[i] - 0.18, i2s[i] + 1.2, f"{i2s[i]:.1f}%", ha="center", fontsize=7.5)
        ax.text(p2[i] + 0.18, s2i[i] + 1.2, f"{s2i[i]:.1f}%", ha="center", fontsize=7.5)
    ax.set_xticks(p2, ["Linear CCA\n(2D)", "SharedPrivateNetV2\n(4D, 3-seed mean)"])
    ax.set_ylabel("Test Recall@10 (%)")
    ax.set_title("(c) Cross-modal retrieval (N=921 test)", fontweight="bold")
    ax.set_ylim(0, 60)
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.22)

    fig.savefig(fdir / "fig1_scaling_and_benchmarks.pdf")
    plt.close(fig)


def make_fig2(tdir: Path, fdir: Path):
    """Fig 2: (a) Latent-physical Spearman heatmap, (b) Morphology & physical R2 disentanglement."""
    corr = pd.read_csv(tdir / "taxonomy_axis_correlations.csv", index_col=0)
    r2 = pd.read_csv(tdir / "morphology_readout_r2.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3), gridspec_kw={"width_ratios": [1.22, 1.0]}, layout="constrained")

    # Panel (a): Spearman correlation heatmap
    ax = axes[0]
    short_phys = ["z", "M*", "sSFR", "Age", "τV", "Dn4000", "r_mag", "g−r", "r−z", "R50", "C_r", "A_r", "b/a"]
    mat = corr.to_numpy(float)
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-0.88, vmax=0.88, aspect="auto")
    ax.set_xticks(range(len(short_phys)), short_phys, rotation=32, ha="right")
    ylabels = [c.replace("common_", "c").replace("img_private_", "u_img").replace("spec_private_", "u_spec")
               for c in corr.index]
    ax.set_yticks(range(len(ylabels)), ylabels)
    ax.axhline(3.5, color="black", lw=1.0)
    ax.axhline(7.5, color="black", lw=1.0)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=6.1,
                    color="white" if abs(v) > 0.45 else "black")
    fig.colorbar(im, ax=ax, shrink=0.88, pad=0.02, label="Spearman ρ (validation, N=29,076)")
    ax.set_title("(a) Shared vs. private coordinate correlations", fontweight="bold")

    # Panel (b): Grouped bar chart of 5-fold GroupKFold R2
    ax = axes[1]
    targets_order = [
        ("DESI_val_3000", "A_cas", "Asym A\n(DESI)"),
        ("DESI_val_3000", "S_cas", "Clump S\n(DESI)"),
        ("DESI_val_3000", "Gini", "Gini\n(DESI)"),
        ("DESI_val_3000", "fs_vdisp", "σ*\n(DESI)"),
        ("DESI_val_3000", "group_quiescent", "Quiesc.\n(DESI)"),
        ("MaNGA_VM_148", "TType", "T-Type\n(MaNGA)"),
        ("MaNGA_VM_149", "sersic_n", "Sérsic n\n(MaNGA)"),
        ("MaNGA_VM_147", "Bars", "Bars\n(MaNGA)"),
    ]
    spaces = [("common_4D", "Shared c (4D)", "#1f5a99"),
              ("img_private_4D", "Img private u_img (4D)", "#e45756"),
              ("spec_private_4D", "Spec private u_spec (4D)", "#54a24b"),
              ("V2_joint_12D", "Joint [c,u_img,u_spec]", "#72b7b2")]
    y_pos = np.arange(len(targets_order))
    h = 0.19
    for s_idx, (sname, slabel, scolor) in enumerate(spaces):
        vals = []
        for ds, tg, _ in targets_order:
            row = r2.loc[r2["dataset"].eq(ds) & r2["target"].eq(tg) & r2["space"].eq(sname)]
            vals.append(max(0.0, float(row["r2"].iloc[0])) if len(row) else 0.0)
        ax.barh(y_pos + (s_idx - 1.5) * h, vals, h, color=scolor, label=slabel, alpha=0.92)
    ax.set_yticks(y_pos, [t[2] for t in targets_order])
    ax.invert_yaxis()
    ax.set_xlabel("5-fold HEALPix GroupKFold R²")
    ax.set_xlim(0, 0.72)
    ax.set_title("(b) Morphological & physical separation", fontweight="bold")
    ax.legend(frameon=False, loc="lower right", fontsize=7.0)
    ax.grid(axis="x", alpha=0.22)

    fig.savefig(fdir / "fig2_disentanglement_morphology.pdf")
    plt.close(fig)


def make_fig3(run: Path, tdir: Path, fdir: Path, cfg):
    """Fig 3: Clean publication-grade Bidirectional Real Galaxy Atlas (zero title overlap)."""
    import sqlite3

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

    panel_titles = {
        "A": "A. Similar visual morphology — ordered by spectroscopic state (star-forming → quiescent)",
        "B": "B. Similar DESI spectrum — ordered by visual morphology (compact elliptical → interacting/asymmetric)",
        "C": "C. Largest image–spectrum discrepancy ||c_img − c_spec|| (anomalies, blends & imaging artifacts)",
    }
    fig = plt.figure(figsize=(11.2, 9.4))
    outer = fig.add_gridspec(3, 1, hspace=0.34, top=0.955, bottom=0.05, left=0.03, right=0.985)
    for g_idx, pkey in enumerate(["A", "B", "C"]):
        sub = ex.loc[ex["panel"].eq(pkey)].sort_values("rank").reset_index(drop=True)
        # Add clean group header via invisible subplot
        ax_hdr = fig.add_subplot(outer[g_idx])
        ax_hdr.set_axis_off()
        ax_hdr.set_title(panel_titles[pkey], fontsize=9.2, fontweight="bold", loc="left", pad=12)

        inner = outer[g_idx].subgridspec(2, 5, height_ratios=[2.05, 1.0], hspace=0.06, wspace=0.08)
        for col_i, r in enumerate(sub.itertuples(index=False)):
            ax_im = fig.add_subplot(inner[0, col_i])
            with fits.open(r.fits_path) as hdul:
                arr = np.asarray(hdul[0].data, dtype=np.float32)
            ax_im.imshow(rgb(arr), origin="lower")
            ax_im.plot(r.cx, r.cy, "+", color="cyan", ms=4.5, lw=0.7)
            ax_im.axis("off")
            ax_im.set_title(f"z={r.z:.3f}  Dn4000={r.observed_dn4000:.2f}  C={r.c_r:.2f}", fontsize=7.0, pad=2)

            ax_sp = fig.add_subplot(inner[1, col_i])
            p = src_dir / "spectra" / str(r.shard)
            if not p.suffix:
                p = p.with_suffix(".npz")
            with np.load(p, allow_pickle=False) as sp:
                idx = int(r.shard_row)
                flux = np.where(sp["valid"][idx].astype(bool), sp["flux"][idx], np.nan)
            ax_sp.plot(wave, flux, lw=0.42, color="#1f4e79")
            ax_sp.set_xlim(wave.min(), wave.max())
            ax_sp.set_yticks([])
            if g_idx == 2:
                ax_sp.set_xlabel("Rest λ (Å)", fontsize=7.0)
            else:
                ax_sp.set_xticklabels([])
            ax_sp.tick_params(labelsize=6.5)
            ax_sp.text(0.03, 0.88, f"sSFR={r.fs_log_ssfr:.1f}  R50={r.r50_px:.1f}px  A={r.asym_r:.2f}",
                       transform=ax_sp.transAxes, fontsize=5.8, va="top",
                       bbox=dict(boxstyle="round,pad=0.14", fc="white", alpha=0.80, ec="none"))

    fig.savefig(fdir / "fig3_bidirectional_atlas.pdf", dpi=180)
    plt.close(fig)


def make_fig4(tdir: Path, fdir: Path):
    """Fig 4: Azimuthal phase-scrambling ablation (Linear image-only vs 64x64 CNN)."""
    lin = pd.read_csv(tdir / "ablation_linear_summary.csv")
    cnn = pd.read_csv(tdir / "ablation_cnn64_summary.csv")

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.45), layout="constrained")

    # Panel (a): Linear image-only refit (group_logmstar & observed_dn4000)
    ax = axes[0]
    variants = ["radial_only", "global", "center", "outer", "all"]
    vlabels = ["Radial\nonly", "Global\nrot.", "Center\nscram.", "Outer\nscram.", "All rings\nscram."]
    sub_m = lin.loc[lin["regime"].eq("image_only") & lin["target"].eq("group_logmstar")
                    & lin["eval_type"].isin(["radial_only", "refit_retrained"])]
    sub_d = lin.loc[lin["regime"].eq("image_only") & lin["target"].eq("observed_dn4000")
                    & lin["eval_type"].isin(["radial_only", "refit_retrained"])]
    agg_m = sub_m.groupby("variant")[["delta_vs_orig", "delta_lo", "delta_hi"]].mean().reindex(variants)
    agg_d = sub_d.groupby("variant")[["delta_vs_orig", "delta_lo", "delta_hi"]].mean().reindex(variants)

    pos = np.arange(len(variants))
    ax.axhline(0, color="0.45", ls="--", lw=0.9)
    ax.errorbar(pos - 0.12, agg_m["delta_vs_orig"],
                yerr=[agg_m["delta_vs_orig"] - agg_m["delta_lo"], agg_m["delta_hi"] - agg_m["delta_vs_orig"]],
                fmt="o", capsize=3, color="#1f5a99", label="Stellar mass (dex)")
    ax.errorbar(pos + 0.12, agg_d["delta_vs_orig"],
                yerr=[agg_d["delta_vs_orig"] - agg_d["delta_lo"], agg_d["delta_hi"] - agg_d["delta_vs_orig"]],
                fmt="s", capsize=3, color="#e45756", label="Dn4000")
    ax.set_xticks(pos, vlabels)
    ax.set_ylabel("ΔMAE vs. original (positive = worse)")
    ax.set_title("(a) Linear image-only refit (N=1,000 val)", fontweight="bold")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.22)

    # Panel (b): 64x64 Residual CNN (frozen sensitivity center/outer/all + retrained global/all)
    ax = axes[1]
    c_items = [
        ("frozen_sensitivity", "center", "Frozen\ncenter"),
        ("frozen_sensitivity", "outer", "Frozen\nouter"),
        ("frozen_sensitivity", "all", "Frozen\nall rings"),
        ("refit_retrained", "global", "Refit\nglobal"),
        ("refit_retrained", "all", "Refit\nall rings"),
    ]
    c_agg = cnn.groupby(["target", "eval_type", "variant"])[["delta_vs_orig", "delta_lo", "delta_hi"]].mean()
    pos2 = np.arange(len(c_items))
    ax.axhline(0, color="0.45", ls="--", lw=0.9)
    for offset, tname, fmt, col, lbl in [
        (-0.14, "group_logmstar", "o", "#1f5a99", "Stellar mass (dex)"),
        (0.14, "observed_dn4000", "s", "#e45756", "Dn4000"),
    ]:
        ys, ylo, yhi = [], [], []
        for et, va, _ in c_items:
            row = c_agg.loc[(tname, et, va)]
            ys.append(row["delta_vs_orig"])
            ylo.append(row["delta_vs_orig"] - row["delta_lo"])
            yhi.append(row["delta_hi"] - row["delta_vs_orig"])
        ax.errorbar(pos2 + offset, ys, yerr=[ylo, yhi], fmt=fmt, capsize=3, color=col, label=lbl)
    ax.set_xticks(pos2, [x[2] for x in c_items])
    ax.set_ylabel("ΔMAE vs. original CNN (positive = worse)")
    ax.set_title("(b) 64×64 Residual CNN ablation (3 seeds, N=1,000 val)", fontweight="bold")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.22)

    fig.savefig(fdir / "fig4_azimuthal_ablation.pdf")
    plt.close(fig)


def main():
    _, cfg, run, _ = context()
    pdir = ROOT / "paper"
    fdir = pdir / "figures"
    tdir = pdir / "tables"
    fdir.mkdir(parents=True, exist_ok=True)
    tdir.mkdir(parents=True, exist_ok=True)
    bundle_tables(run, tdir)
    make_fig1(tdir, fdir)
    make_fig2(tdir, fdir)
    make_fig3(run, tdir, fdir, cfg)
    make_fig4(tdir, fdir)
    print("Generated paper/figures/fig1..fig4.pdf and bundled paper/tables/.")


if __name__ == "__main__":
    main()
