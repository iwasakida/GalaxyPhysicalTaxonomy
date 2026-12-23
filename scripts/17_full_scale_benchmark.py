"""Full-scale (N=243,195 train / 29,076 val + 149 MaNGA) multimodal baseline benchmark."""
from datetime import datetime
from importlib import import_module
import json
import sqlite3

from joblib import dump
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

from common import atomic_parquet, context, pcs, record
from modeling import OBS, RegularizedCCA, retrieval, standardizer

BASELINE = import_module("03_features")
EXTERNAL = import_module("12_manga_comparison")


IMAGE_PHOT_COLS = [
    "ann_g_4", "ann_g_8", "ann_g_16", "ann_g_24", "ann_g_32", "c_g", "asym_g",
    "ann_r_4", "ann_r_8", "ann_r_16", "ann_r_24", "ann_r_32", "c_r", "asym_r",
    "ann_z_4", "ann_z_8", "ann_z_16", "ann_z_24", "ann_z_32", "c_z", "asym_z",
    "color_gr_4", "color_gr_8", "color_gr_16", "color_gr_24", "color_gr_32",
    "color_rz_4", "color_rz_8", "color_rz_16", "color_rz_24", "color_rz_32",
]


def flux_to_mag(flux):
    arr = np.asarray(flux, dtype=float)
    out = np.full_like(arr, np.nan)
    pos = np.isfinite(arr) & (arr > 0)
    out[pos] = 22.5 - 2.5 * np.log10(arr[pos])
    return out


def block_bootstrap_ci(values, blocks, repeats, seed):
    _, inv = np.unique(blocks, return_inverse=True)
    counts = np.bincount(inv)
    sums = np.bincount(inv, weights=values)
    rng = np.random.default_rng(seed)
    n_blocks = len(counts)
    scores = np.empty(repeats, dtype=float)
    for start in range(0, repeats, 64):
        stop = min(start + 64, repeats)
        draws = rng.integers(n_blocks, size=(stop - start, n_blocks))
        scores[start:stop] = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    lo, hi = np.quantile(scores, [0.025, 0.975])
    return float(lo), float(hi)


def load_development(db_path):
    con = sqlite3.connect(f"file:{db_path}?mode=ro&immutable=1", uri=True)
    phot_sql = ", ".join(f"d.{c}" for c in IMAGE_PHOT_COLS)
    query = f"""
        SELECT
            g.targetid, g.split, g.healpix, g.z, g.continuum_snr, g.sample_order,
            g.group_match, g.group_logmstar, g.group_app_mag_r,
            g.pc1_20261218, g.pc2_20261218, g.pc3_20261218, g.pc4_20261218, g.pc5_20261218, g.pc6_20261218,
            g.pc1_20261219, g.pc2_20261219, g.pc3_20261219, g.pc4_20261219, g.pc5_20261219, g.pc6_20261219,
            d.aperture_r_mag, d.r50_px, d.axis_ratio, d.center_review,
            d.flux_g, d.flux_r, d.flux_z,
            {phot_sql},
            d.cnn32, d.cnn32_mask,
            f.fs_logmstar, f.fs_sfr, f.fs_age, f.fs_tauv,
            s.observed_dn4000,
            CASE WHEN fv.targetid IS NOT NULL THEN 1 ELSE 0 END AS fixed_validation
        FROM galaxies g
        JOIN development_images d ON g.targetid = d.targetid AND g.split = d.split
        LEFT JOIN fastspecfit f ON g.targetid = f.targetid
        LEFT JOIN spectral_diagnostics s ON g.targetid = s.targetid
        LEFT JOIN fixed_image_validation fv ON g.targetid = fv.targetid
        WHERE d.status = 'ok'
        ORDER BY g.split, g.sample_order
    """
    df = pd.read_sql_query(query, con)
    con.close()
    df["targetid"] = df["targetid"].astype(np.int64)
    df["total_mag_g"] = flux_to_mag(df["flux_g"])
    df["total_mag_r"] = flux_to_mag(df["flux_r"])
    df["total_mag_z"] = flux_to_mag(df["flux_z"])
    df["total_gr"] = df["total_mag_g"] - df["total_mag_r"]
    df["total_rz"] = df["total_mag_r"] - df["total_mag_z"]
    sfr = df["fs_sfr"].to_numpy(float)
    mstar = df["fs_logmstar"].to_numpy(float)
    valid_ssfr = np.isfinite(sfr) & np.isfinite(mstar) & (mstar > 5) & (mstar < 14)
    ssfr = np.full(len(df), np.nan)
    ssfr[valid_ssfr] = np.log10(np.maximum(sfr[valid_ssfr], 1e-5)) - mstar[valid_ssfr]
    df["fs_log_ssfr"] = ssfr
    return df


def pooled16_from_blobs(cnn32_col, mask_col):
    n = len(cnn32_col)
    out = np.empty((n, 3 * 16 * 16), dtype=np.float32)
    step = 2048
    for start in range(0, n, step):
        stop = min(start + step, n)
        a = np.stack([np.frombuffer(x, dtype="<f2") for x in cnn32_col.iloc[start:stop]]).reshape(-1, 3, 32, 32)
        b = np.stack([np.unpackbits(np.frombuffer(x, dtype=np.uint8), count=3072) for x in mask_col.iloc[start:stop]])
        b = b.reshape(a.shape).astype(bool)
        pooled, _ = BASELINE.block_pool(a.astype(np.float32), b, 2)
        out[start:stop] = pooled.reshape(stop - start, -1)
    return out


def evaluate_target(df, tr_mask, va_mask, target_name, y_all, variants, ridge_alpha, seed, bootstrap_reps, subset_name):
    tr = tr_mask & np.isfinite(y_all)
    va = va_mask & np.isfinite(y_all)
    y_tr, y_va = y_all[tr], y_all[va]
    blocks = df.loc[va, "healpix"].to_numpy()
    preds = {}
    for name, X in variants.items():
        pipe = make_pipeline(standardizer(), Ridge(alpha=ridge_alpha))
        pipe.fit(X[tr], y_tr)
        preds[name] = pipe.predict(X[va])
    ref_err = np.abs(preds["D_concat"] - y_va)
    rows = []
    for name, pred in preds.items():
        err = np.abs(pred - y_va)
        diff = ref_err - err
        mae_lo, mae_hi = block_bootstrap_ci(err, blocks, bootstrap_reps, seed)
        d_lo, d_hi = block_bootstrap_ci(diff, blocks, bootstrap_reps, seed)
        rows.append({
            "subset": subset_name,
            "target": target_name,
            "method": name,
            "n_train": int(tr.sum()),
            "n_val": int(va.sum()),
            "n_blocks": int(len(np.unique(blocks))),
            "mae": float(err.mean()),
            "mae_lo": mae_lo,
            "mae_hi": mae_hi,
            "rmse": float(np.sqrt(np.mean((pred - y_va) ** 2))),
            "D_minus_method": float(diff.mean()),
            "gain_lo": d_lo,
            "gain_hi": d_hi,
        })
    return rows


def evaluate_manga(run, cfg, pixel_pca, cca2, cca4, joint_scaler, joint_pca8):
    previous = pd.read_parquet(run / "manga_pixel_predictions.parquet")
    ref = previous.loc[previous.method.eq("D_concat")].reset_index(drop=True)
    external = pd.read_parquet(run / "manga_analysis_sample.parquet")
    cutouts = pd.read_parquet(run / "manga_validation_cutouts.parquet")
    usable = external.merge(cutouts.loc[cutouts.status.eq("ok")], on=["targetid", "split"],
                            suffixes=("_nsa", ""), validate="one_to_one")
    usable = usable.set_index("targetid").loc[ref.targetid].reset_index()
    if not np.array_equal(usable.dn4000_outer_minus_inner, ref.dn4000_outer_minus_inner):
        raise ValueError("MaNGA frozen outcome mismatch")
    usable["total_mag_g"] = flux_to_mag(usable["flux_g"])
    usable["total_mag_r"] = flux_to_mag(usable["flux_r"])
    usable["total_mag_z"] = flux_to_mag(usable["flux_z"])
    usable["total_gr"] = usable["total_mag_g"] - usable["total_mag_r"]
    usable["total_rz"] = usable["total_mag_r"] - usable["total_mag_z"]
    usable["ha_ew_outer_minus_inner"] = usable["ha_ew_ring3"] - usable["ha_ew_ring0"]
    usable["hdelta_a_outer_minus_inner"] = usable["hdelta_a_ring3"] - usable["hdelta_a_ring0"]

    vec = pooled16_from_blobs(usable["cnn32"], usable["cnn32_mask"])
    img = np.column_stack([usable[IMAGE_PHOT_COLS].to_numpy(float), pixel_pca.transform(vec)])
    spec = usable[pcs(cfg["spectral_seed"])].to_numpy(float)
    obs = usable[OBS].to_numpy(float)
    a0 = usable[["z", "total_mag_g", "total_mag_r", "total_mag_z", "total_gr", "total_rz"]].to_numpy(float)
    img_only = np.column_stack([usable[["aperture_r_mag", "r50_px", "axis_ratio"]].to_numpy(float), img])
    joint = np.column_stack([img, spec])
    d_pca8 = joint_pca8.transform(joint_scaler.transform(joint))
    c2, ri2, rs2 = cca2.transform(img, spec)
    c4, _, _ = cca4.transform(img, spec)

    variants = {
        "A0_z_total_grz": a0,
        "A_conditions": obs,
        "B_image_only": img_only,
        "B_image": np.column_stack([obs, img]),
        "C_spectrum": np.column_stack([obs, spec]),
        "D_concat": np.column_stack([obs, joint]),
        "D_pca8": np.column_stack([obs, d_pca8]),
        "E_cca2_residual": np.column_stack([obs, c2, ri2, rs2]),
        "E_cca2_common": np.column_stack([obs, c2]),
        "E_cca4_common": np.column_stack([obs, c4]),
    }

    groups = ref.sky_group.to_numpy()
    folds = ref.fold.to_numpy()
    splits = [(np.flatnonzero(folds != f), np.flatnonzero(folds == f)) for f in range(5)]
    targets = [
        ("dn4000_outer_minus_inner", usable["dn4000_outer_minus_inner"].to_numpy(float)),
        ("ha_ew_outer_minus_inner", usable["ha_ew_outer_minus_inner"].to_numpy(float)),
        ("hdelta_a_outer_minus_inner", usable["hdelta_a_outer_minus_inner"].to_numpy(float)),
    ]
    rows = []
    for tname, y in targets:
        preds = {k: np.full(len(usable), np.nan) for k in variants}
        for tr, va in splits:
            for name, X in variants.items():
                pipe = make_pipeline(standardizer(), Ridge(alpha=cfg["baseline"]["ridge_alpha"]))
                pipe.fit(X[tr], y[tr])
                preds[name][va] = pipe.predict(X[va])
        ref_err = np.abs(y - preds["D_concat"])
        for name, pred in preds.items():
            err = np.abs(y - pred)
            diff = ref_err - err
            mae_lo, mae_hi = block_bootstrap_ci(err, groups, cfg["evaluation"]["bootstrap"], cfg["seed"])
            d_lo, d_hi = block_bootstrap_ci(diff, groups, cfg["evaluation"]["bootstrap"], cfg["seed"])
            rows.append({
                "subset": "MaNGA_149_5fold",
                "target": tname,
                "method": name,
                "n_train": int(len(usable) * 4 // 5),
                "n_val": int(len(usable)),
                "n_blocks": int(len(np.unique(groups))),
                "mae": float(err.mean()),
                "mae_lo": mae_lo,
                "mae_hi": mae_hi,
                "rmse": float(np.sqrt(np.mean((y - pred) ** 2))),
                "D_minus_method": float(diff.mean()),
                "gain_lo": d_lo,
                "gain_hi": d_hi,
            })
    return rows


def main():
    _, cfg, run, _ = context()
    out = run / "full_scale"
    out.mkdir(exist_ok=True)
    db_path = run / "galaxy_database.sqlite3"
    print("Loading full development set from SQLite...", flush=True)
    df = load_development(db_path)
    tr_mask = df["split"].eq("train").to_numpy()
    va_mask = df["split"].eq("validation").to_numpy()
    va_fixed_mask = va_mask & df["fixed_validation"].eq(1).to_numpy()
    print(f"Loaded train={tr_mask.sum():,}, val={va_mask.sum():,}, fixed_val={va_fixed_mask.sum():,}", flush=True)

    print("Computing 16x16 pooled pixels & PCA on train...", flush=True)
    vec = pooled16_from_blobs(df["cnn32"], df["cnn32_mask"])
    pixel_pca = PCA(n_components=8, svd_solver="randomized", random_state=cfg["seed"]).fit(vec[tr_mask])
    img_pcs = pixel_pca.transform(vec)
    del vec
    img = np.column_stack([df[IMAGE_PHOT_COLS].to_numpy(float), img_pcs])
    obs = df[OBS].to_numpy(float)
    a0 = df[["z", "total_mag_g", "total_mag_r", "total_mag_z", "total_gr", "total_rz"]].to_numpy(float)
    img_only = np.column_stack([df[["aperture_r_mag", "r50_px", "axis_ratio"]].to_numpy(float), img])

    b = cfg["baseline"]
    all_rows = []
    retrieval_summary = {}
    saved_models = None

    for spec_seed in (20261218, 20261219):
        print(f"Fitting CCA & PCA for spectral seed {spec_seed}...", flush=True)
        spec = df[pcs(spec_seed)].to_numpy(float)
        joint = np.column_stack([img, spec])
        joint_scaler = standardizer().fit(joint[tr_mask])
        joint_std = joint_scaler.transform(joint)
        joint_pca8 = PCA(n_components=8, svd_solver="randomized", random_state=cfg["seed"]).fit(joint_std[tr_mask])
        d_pca8 = joint_pca8.transform(joint_std)

        cca2 = RegularizedCCA(2, b["cca_regularization"], b["ridge_alpha"]).fit(img[tr_mask], spec[tr_mask])
        c2, ri2, rs2 = cca2.transform(img, spec)
        cca4 = RegularizedCCA(4, b["cca_regularization"], b["ridge_alpha"]).fit(img[tr_mask], spec[tr_mask])
        c4, _, _ = cca4.transform(img, spec)

        variants = {
            "A0_z_total_grz": a0,
            "A_conditions": obs,
            "B_image_only": img_only,
            "B_image": np.column_stack([obs, img]),
            "C_spectrum": np.column_stack([obs, spec]),
            "D_concat": np.column_stack([obs, joint]),
            "D_pca8": np.column_stack([obs, d_pca8]),
            "E_cca2_residual": np.column_stack([obs, c2, ri2, rs2]),
            "E_cca2_common": np.column_stack([obs, c2]),
            "E_cca4_common": np.column_stack([obs, c4]),
        }

        group_ok = df["group_match"].fillna(0).astype(bool).to_numpy()
        y_group = np.where(group_ok, df["group_logmstar"].to_numpy(float), np.nan)
        y_group = np.where((y_group >= 5) & (y_group <= 14), y_group, np.nan)

        if spec_seed == 20261218:
            # 1) Frozen 113 validation subset (for continuity with PROGRESS.md)
            all_rows.extend(evaluate_target(
                df, tr_mask, va_fixed_mask, "group_logmstar", y_group, variants,
                b["ridge_alpha"], cfg["seed"], cfg["evaluation"]["bootstrap"], "DESI_val_fixed113"
            ))
            # 2) Full 5,716 validation subset (group_logmstar)
            all_rows.extend(evaluate_target(
                df, tr_mask, va_mask, "group_logmstar", y_group, variants,
                b["ridge_alpha"], cfg["seed"], cfg["evaluation"]["bootstrap"], "DESI_val_full5716"
            ))
            # 3) Full 29,076 validation subset (FastSpecFit & spectral diagnostics)
            for tname, col, lo_v, hi_v in [
                ("fs_logmstar", "fs_logmstar", 5.0, 14.0),
                ("fs_log_ssfr", "fs_log_ssfr", -16.0, -6.0),
                ("fs_age", "fs_age", 0.0, 15.0),
                ("fs_tauv", "fs_tauv", 0.0, 10.0),
                ("observed_dn4000", "observed_dn4000", 0.5, 3.5),
            ]:
                y = df[col].to_numpy(float)
                y = np.where(np.isfinite(y) & (y >= lo_v) & (y <= hi_v), y, np.nan)
                all_rows.extend(evaluate_target(
                    df, tr_mask, va_mask, tname, y, variants,
                    b["ridge_alpha"], cfg["seed"], cfg["evaluation"]["bootstrap"], "DESI_val_full29k"
                ))
            # 4) Bidirectional retrieval on fixed 509 validation images
            ci2, cs2 = cca2.project(img, spec)
            ci4, cs4 = cca4.project(img, spec)
            retrieval_summary["cca2_fixed509"] = retrieval(df.loc[va_fixed_mask], ci2[va_fixed_mask], cs2[va_fixed_mask], b)
            retrieval_summary["cca4_fixed509"] = retrieval(df.loc[va_fixed_mask], ci4[va_fixed_mask], cs4[va_fixed_mask], b)
            saved_models = {
                "pixel_pca": pixel_pca,
                "image_columns": IMAGE_PHOT_COLS,
                "cca2": cca2,
                "cca4": cca4,
                "joint_scaler": joint_scaler,
                "joint_pca8": joint_pca8,
                "n_train": int(tr_mask.sum()),
                "n_val": int(va_mask.sum()),
            }
            print("Evaluating MaNGA 149 (Dn4000, Halpha EW, Hdelta_A gradients)...", flush=True)
            all_rows.extend(evaluate_manga(run, cfg, pixel_pca, cca2, cca4, joint_scaler, joint_pca8))
        else:
            # Reproducibility check on spectral seed 20261219
            all_rows.extend(evaluate_target(
                df, tr_mask, va_mask, "group_logmstar_seed20261219", y_group, variants,
                b["ridge_alpha"], cfg["seed"], cfg["evaluation"]["bootstrap"], "DESI_val_full5716"
            ))

    dump(saved_models, out / "baselines_n243195.joblib")
    metrics_df = pd.DataFrame(all_rows)
    metrics_df.to_csv(out / "full_scale_metrics.csv", index=False)
    record(out / "full_scale_summary.json", {
        "updated": datetime.now().astimezone().isoformat(timespec="seconds"),
        "n_train": int(tr_mask.sum()),
        "n_val": int(va_mask.sum()),
        "n_val_fixed": int(va_fixed_mask.sum()),
        "retrieval": retrieval_summary,
    })

    # Print concise summary tables
    for (subset, target), grp in metrics_df.groupby(["subset", "target"], sort=False):
        print(f"\n=== {subset} | {target} (n_val={grp.n_val.iloc[0]:,}, blocks={grp.n_blocks.iloc[0]:,}) ===")
        for r in grp.itertuples(index=False):
            print(f"  {r.method:18s} MAE={r.mae:.5f} [{r.mae_lo:.5f}, {r.mae_hi:.5f}]  "
                  f"D-m={r.D_minus_method:+.5f} [{r.gain_lo:+.5f}, {r.gain_hi:+.5f}]")
    print("\nRetrieval (fixed 509):", json.dumps(retrieval_summary, indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
