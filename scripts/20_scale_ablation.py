"""Large-scale azimuthal structure ablation (Section 8: radial color profile vs spiral arms/bars)."""
from argparse import ArgumentParser
from datetime import datetime
from importlib import import_module
import sqlite3

from astropy.io import fits
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

from common import atomic_parquet, context, pcs, record
from imaging import rgb
from modeling import OBS, standardizer

FEATURES = import_module("03_features")
ABLATION = import_module("07_ablation")
BENCH = import_module("17_full_scale_benchmark")


def parse_args(parser: ArgumentParser):
    parser.add_argument("--n-train", type=int, default=2000)
    parser.add_argument("--n-val", type=int, default=1000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])


def load_ablation_sample(db_path, n_train, n_val, seed):
    con = sqlite3.connect(f"file:{db_path}?mode=ro&immutable=1", uri=True)
    df = pd.read_sql_query("""
        SELECT
            g.targetid, g.split, g.healpix, g.z, g.continuum_snr, g.sample_order,
            g.group_match, g.group_logmstar,
            g.pc1_20261218, g.pc2_20261218, g.pc3_20261218, g.pc4_20261218, g.pc5_20261218, g.pc6_20261218,
            d.fits_path, d.cx, d.cy, d.center_review, d.aperture_r_mag, d.r50_px, d.axis_ratio, d.position_angle_rad,
            f.fs_logmstar, f.fs_sfr, f.fs_age, f.fs_tauv,
            s.observed_dn4000
        FROM galaxies g
        JOIN development_images d ON g.targetid = d.targetid AND g.split = d.split
        LEFT JOIN fastspecfit f ON g.targetid = f.targetid
        LEFT JOIN spectral_diagnostics s ON g.targetid = s.targetid
        WHERE d.status = 'ok' AND g.group_match = 1 AND g.group_logmstar IS NOT NULL
          AND g.group_logmstar BETWEEN 5 AND 14
        ORDER BY g.split, g.sample_order
    """, con)
    con.close()
    df["targetid"] = df["targetid"].astype(np.int64)
    sfr = df["fs_sfr"].to_numpy(float)
    ms = df["fs_logmstar"].to_numpy(float)
    ok = np.isfinite(sfr) & np.isfinite(ms) & (ms > 5) & (ms < 14)
    ssfr = np.full(len(df), np.nan)
    ssfr[ok] = np.log10(np.maximum(sfr[ok], 1e-5)) - ms[ok]
    df["fs_log_ssfr"] = ssfr

    rng = np.random.default_rng(seed)
    tr = df.loc[df["split"].eq("train")]
    va = df.loc[df["split"].eq("validation")]
    tr_sel = tr.iloc[np.sort(rng.choice(len(tr), min(n_train, len(tr)), replace=False))]
    va_sel = va.iloc[np.sort(rng.choice(len(va), min(n_val, len(va)), replace=False))]
    return pd.concat([tr_sel, va_sel], ignore_index=True)


def load_linear_fits(df):
    n = len(df)
    linear = np.empty((n, 3, 128, 128), dtype=np.float32)
    masks = np.empty((n, 3, 128, 128), dtype=bool)
    for i, path in enumerate(df["fits_path"]):
        with fits.open(path) as hdul:
            arr = np.asarray(hdul[0].data, dtype=np.float32)
        linear[i] = np.where(np.isfinite(arr), arr, 0.0)
        masks[i] = np.isfinite(arr)
    return linear, masks


def extract_features_from_warped(warped, warped_masks, df, cfg, asinh_scale):
    rows = []
    for i, r in enumerate(df.itertuples(index=False)):
        rows.append(FEATURES.photometry(warped[i], warped_masks[i], r.cx, r.cy, cfg["features"]))
    tab = pd.DataFrame(rows)
    transformed = np.arcsinh(warped / asinh_scale[None, :, None, None]).astype(np.float32)
    small, _ = FEATURES.block_pool(transformed, warped_masks, 8)
    pix = small.reshape(len(small), -1)
    return tab, pix


def main():
    args, cfg, run, _ = context(parse_args)
    out = run / "ablation_scale"
    out.mkdir(exist_ok=True)
    db_path = run / "galaxy_database.sqlite3"
    print(f"Loading ablation sample (n_train={args.n_train}, n_val={args.n_val})...", flush=True)
    df = load_ablation_sample(db_path, args.n_train, args.n_val, cfg["seed"])
    tr_mask = df["split"].eq("train").to_numpy()
    va_mask = ~tr_mask
    print(f"Loaded train={tr_mask.sum()}, val={va_mask.sum()} across "
          f"{df.loc[va_mask, 'healpix'].nunique()} val HEALPix blocks", flush=True)

    print("Reading 128x128 linear FITS...", flush=True)
    linear, masks = load_linear_fits(df)
    asinh_scale = np.full(3, 0.04, dtype=np.float32)

    print("Extracting unchanged baseline features...", flush=True)
    orig_tab, orig_pix = extract_features_from_warped(linear, masks, df, cfg, asinh_scale)
    orig_pca = PCA(n_components=8, svd_solver="randomized", random_state=cfg["seed"]).fit(orig_pix[tr_mask])
    orig_pcs = orig_pca.transform(orig_pix)
    for k in range(8):
        orig_tab[f"img_pc{k+1}"] = orig_pcs[:, k]

    img_cols = [c for c in orig_tab.columns if c.startswith(("ann_", "color_", "c_", "asym_", "img_pc"))]
    radial_cols = [c for c in orig_tab.columns if c.startswith(("ann_", "color_"))]

    obs_img_only = df[["aperture_r_mag", "r50_px", "axis_ratio"]].to_numpy(float)
    obs_all = df[OBS].to_numpy(float)
    spec = df[pcs(cfg["spectral_seed"])].to_numpy(float)

    targets = [
        ("group_logmstar", df["group_logmstar"].to_numpy(float)),
        ("fs_log_ssfr", df["fs_log_ssfr"].to_numpy(float)),
        ("observed_dn4000", df["observed_dn4000"].to_numpy(float)),
    ]
    # Test BOTH image-only mode (where azimuthal morphology matters most!) and paired (obs+spec+img) mode!
    regimes = [
        ("image_only", obs_img_only),
        ("paired_obs_spec", np.column_stack([obs_all, spec])),
    ]

    # Fit frozen unchanged models and radial-only baselines
    frozen_models = {}
    base_errors = {}
    summary_rows = []
    blocks_va = df.loc[va_mask, "healpix"].to_numpy()
    alpha = cfg["baseline"]["ridge_alpha"]

    for reg_name, base_X in regimes:
        X_full = np.column_stack([base_X, orig_tab[img_cols].to_numpy(float)])
        X_rad = np.column_stack([base_X, orig_tab[radial_cols].to_numpy(float)])
        for tname, y in targets:
            tr_ok = tr_mask & np.isfinite(y)
            va_ok = va_mask & np.isfinite(y)
            m_full = make_pipeline(standardizer(), Ridge(alpha=alpha)).fit(X_full[tr_ok], y[tr_ok])
            m_rad = make_pipeline(standardizer(), Ridge(alpha=alpha)).fit(X_rad[tr_ok], y[tr_ok])
            p_full = m_full.predict(X_full[va_ok])
            p_rad = m_rad.predict(X_rad[va_ok])
            e_full = np.abs(p_full - y[va_ok])
            e_rad = np.abs(p_rad - y[va_ok])
            frozen_models[(reg_name, tname)] = m_full
            base_errors[(reg_name, tname)] = (va_ok, e_full)
            b_va = df.loc[va_ok, "healpix"].to_numpy()
            lo_f, hi_f = BENCH.block_bootstrap_ci(e_full, b_va, 2000, cfg["seed"])
            lo_r, hi_r = BENCH.block_bootstrap_ci(e_rad - e_full, b_va, 2000, cfg["seed"])
            summary_rows.append({
                "regime": reg_name, "target": tname, "eval_type": "unchanged", "variant": "original",
                "seed": 0, "n_val": int(va_ok.sum()), "mae": float(e_full.mean()),
                "delta_vs_orig": 0.0, "delta_lo": 0.0, "delta_hi": 0.0, "mae_lo": lo_f, "mae_hi": hi_f,
            })
            summary_rows.append({
                "regime": reg_name, "target": tname, "eval_type": "radial_only", "variant": "radial_only",
                "seed": 0, "n_val": int(va_ok.sum()), "mae": float(e_rad.mean()),
                "delta_vs_orig": float((e_rad - e_full).mean()), "delta_lo": lo_r, "delta_hi": hi_r,
                "mae_lo": np.nan, "mae_hi": np.nan,
            })

    edges = [4, 8, 16, 24, 32, 40]
    variants_list = ("global", "center", "outer", "all")
    strat_rows = []
    # Keep example image for visualization
    val_idx_all = np.flatnonzero(va_mask)
    good_ex = val_idx_all[(df.iloc[val_idx_all]["r50_px"] > 10) & (df.iloc[val_idx_all]["axis_ratio"] > 0.6)
                          & (df.iloc[val_idx_all]["center_review"].fillna(0) == 0)]
    ex_i = int(good_ex[0]) if len(good_ex) else int(val_idx_all[0])
    ex_imgs = {"original": linear[ex_i]}

    for seed in args.seeds:
        rng = np.random.default_rng(seed)
        phases = rng.uniform(-np.pi, np.pi, size=(len(df), len(edges)))
        for kind in variants_list:
            print(f"Warping seed={seed} variant={kind}...", flush=True)
            warped = np.empty_like(linear)
            wmasks = np.empty_like(masks)
            for i, r in enumerate(df.itertuples(index=False)):
                q = float(np.clip(r.axis_ratio, 0.35, 1.0)) if np.isfinite(r.axis_ratio) else 1.0
                pa = float(r.position_angle_rad) if np.isfinite(r.position_angle_rad) else 0.0
                angles = np.zeros(len(edges) + 1)
                if kind == "global":
                    angles[:] = phases[i, 0]
                if kind in ("center", "all"):
                    angles[:3] = phases[i, :3]
                if kind in ("outer", "all"):
                    angles[3:6] = phases[i, 3:6]
                im_w, mk_w, _ = ABLATION.warp(linear[i], masks[i], r.cx, r.cy, q, pa, angles, edges)
                warped[i] = im_w
                wmasks[i] = mk_w
            if seed == args.seeds[0]:
                ex_imgs[kind] = warped[ex_i].copy()

            tab_w, pix_w = extract_features_from_warped(warped, wmasks, df, cfg, asinh_scale)
            refit_pca = PCA(n_components=8, svd_solver="randomized", random_state=seed).fit(pix_w[tr_mask])
            pcs_fixed = orig_pca.transform(pix_w)
            pcs_refit = refit_pca.transform(pix_w)

            for eval_type, pcs_use in (("frozen_sensitivity", pcs_fixed), ("refit_retrained", pcs_refit)):
                tw = tab_w.copy()
                for k in range(8):
                    tw[f"img_pc{k+1}"] = pcs_use[:, k]
                X_img_w = tw[img_cols].to_numpy(float)
                for reg_name, base_X in regimes:
                    X_w = np.column_stack([base_X, X_img_w])
                    for tname, y in targets:
                        tr_ok = tr_mask & np.isfinite(y)
                        va_ok, e_orig = base_errors[(reg_name, tname)]
                        if eval_type == "frozen_sensitivity":
                            pred = frozen_models[(reg_name, tname)].predict(X_w[va_ok])
                        else:
                            m = make_pipeline(standardizer(), Ridge(alpha=alpha)).fit(X_w[tr_ok], y[tr_ok])
                            pred = m.predict(X_w[va_ok])
                        e_w = np.abs(pred - y[va_ok])
                        diff = e_w - e_orig  # positive = degradation from scrambling
                        b_va = df.loc[va_ok, "healpix"].to_numpy()
                        d_lo, d_hi = BENCH.block_bootstrap_ci(diff, b_va, 2000, cfg["seed"])
                        summary_rows.append({
                            "regime": reg_name, "target": tname, "eval_type": eval_type, "variant": kind,
                            "seed": seed, "n_val": int(va_ok.sum()), "mae": float(e_w.mean()),
                            "delta_vs_orig": float(diff.mean()), "delta_lo": d_lo, "delta_hi": d_hi,
                            "mae_lo": np.nan, "mae_hi": np.nan,
                        })
                        # Stratified breakdown on seed 42 (resolved vs compact, face-on vs edge-on)
                        if seed == args.seeds[0] and reg_name == "image_only" and eval_type == "refit_retrained":
                            va_df = df.loc[va_ok]
                            for sname, smask in [
                                ("resolved_r50_gt8", va_df["r50_px"].gt(8.0).to_numpy()),
                                ("compact_r50_le8", va_df["r50_px"].le(8.0).to_numpy()),
                                ("faceon_q_gt0.7", va_df["axis_ratio"].gt(0.7).to_numpy()),
                                ("inclined_q_le0.7", va_df["axis_ratio"].le(0.7).to_numpy()),
                            ]:
                                if smask.sum() >= 30:
                                    sl, sh = BENCH.block_bootstrap_ci(diff[smask], b_va[smask], 2000, cfg["seed"])
                                    strat_rows.append({
                                        "target": tname, "variant": kind, "stratum": sname,
                                        "n": int(smask.sum()), "delta_vs_orig": float(diff[smask].mean()),
                                        "delta_lo": sl, "delta_hi": sh,
                                    })

    res_df = pd.DataFrame(summary_rows)
    res_df.to_csv(out / "ablation_summary.csv", index=False)
    pd.DataFrame(strat_rows).to_csv(out / "ablation_stratified.csv", index=False)

    # Save example figure
    fig, axes = plt.subplots(1, len(ex_imgs), figsize=(13, 2.8), layout="constrained")
    for ax, (name, im) in zip(axes, ex_imgs.items()):
        ax.imshow(rgb(im), origin="lower")
        ax.set_title(name, fontsize=9)
        ax.axis("off")
    fig.savefig(out / "example_warps.png", dpi=155)
    plt.close(fig)

    record(out / "ablation_meta.json", {
        "updated": datetime.now().astimezone().isoformat(timespec="seconds"),
        "n_train": int(tr_mask.sum()), "n_val": int(va_mask.sum()),
        "n_val_blocks": int(df.loc[va_mask, "healpix"].nunique()),
        "seeds": args.seeds, "edges_px": edges,
        "example_targetid": int(df.iloc[ex_i]["targetid"]),
    })

    print("\n=== AZIMUTHAL ABLATION SUMMARY (Mean across seeds) ===")
    agg = res_df.groupby(["regime", "target", "eval_type", "variant"], sort=False)[
        ["mae", "delta_vs_orig", "delta_lo", "delta_hi"]
    ].mean().reset_index()
    print(agg.to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
