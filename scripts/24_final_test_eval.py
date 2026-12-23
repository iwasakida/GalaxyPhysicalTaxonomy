"""One-shot frozen evaluation on the pre-registered DESI test split (N=1,024)."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from importlib import import_module
import json

from joblib import load
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
import torch

from common import atomic_parquet, context, digest, pcs, record
from modeling import OBS, retrieval, standardizer

ACQUIRE = import_module("09_acquire_scale")
BENCH = import_module("17_full_scale_benchmark")
V2 = import_module("18_improved_multimodal")


def parse_args(parser: ArgumentParser):
    parser.add_argument("--fetch", action="store_true", help="Fetch DR9 FITS cutouts for test_manifest_1024")
    parser.add_argument("--evaluate", action="store_true", help="Run strictly frozen one-shot evaluation")
    parser.add_argument("--workers", type=int, default=4)


def fetch_test_cutouts(manifest, cfg, raw, out, workers):
    cache = raw / f'{cfg["image"]["layer"]}/{cfg["image"]["size"]}-{cfg["image"]["pixscale"]}-{cfg["image"]["bands"]}'
    cache.mkdir(parents=True, exist_ok=True)
    path = out / "test_cutouts_1024.parquet"
    completed = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=["targetid", "status"])
    ok_ids = set(completed.loc[completed.status.eq("ok"), "targetid"].astype(np.int64)) if len(completed) else set()
    todo = manifest.loc[~manifest.targetid.isin(ok_ids)]
    print(f"Test cutouts: {len(ok_ids)}/{len(manifest)} already ok, fetching {len(todo)}...", flush=True)
    if len(todo):
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for start in range(0, len(todo), 64):
                chunk = todo.iloc[start:start + 64]
                futs = [pool.submit(ACQUIRE.extract, r, cfg, cache, {}) for r in chunk.itertuples()]
                added = pd.DataFrame([f.result() for f in futs])
                completed = (pd.concat([completed, added], ignore_index=True).drop_duplicates("targetid", keep="last")
                             if len(completed) else added)
                completed["targetid"] = completed["targetid"].astype(np.int64)
                atomic_parquet(completed.drop(columns="wcs_header", errors="ignore"), path)
                counts = completed.status.value_counts().to_dict()
                print(f"  progress {len(completed)}/{len(manifest)} {counts}", flush=True)
    return completed


def run_frozen_evaluation(manifest, cfg, run, out):
    torch.set_num_threads(4)
    # Verify protocol hashes match frozen files
    proto = json.loads((out / "test_protocol_audit.json").read_text())
    expected = proto["frozen_sha256"]
    checks = {
        "baselines_n243195": run / "full_scale" / "baselines_n243195.joblib",
        "v2_transforms": run / "multimodal_v2" / "transforms.joblib",
        "v2_seed42": run / "multimodal_v2" / "seed42" / "model.pt",
        "v2_seed43": run / "multimodal_v2" / "seed43" / "model.pt",
        "v2_seed44": run / "multimodal_v2" / "seed44" / "model.pt",
        "taxonomy_mixtures": run / "taxonomy_v2" / "mixture_models.joblib",
        "test_manifest_1024": out / "test_manifest_1024.parquet",
    }
    for k, p in checks.items():
        if digest(p) != expected[k]:
            raise ValueError(f"Frozen artifact hash mismatch for {k}!")
    print("Verified SHA-256 of all 7 frozen protocol artifacts.", flush=True)

    cutouts = pd.read_parquet(out / "test_cutouts_1024.parquet")
    usable = manifest.merge(cutouts.loc[cutouts.status.eq("ok")], on=["targetid", "split"], validate="one_to_one")
    usable["targetid"] = usable["targetid"].astype(np.int64)
    usable["total_mag_g"] = BENCH.flux_to_mag(usable["flux_g"])
    usable["total_mag_r"] = BENCH.flux_to_mag(usable["flux_r"])
    usable["total_mag_z"] = BENCH.flux_to_mag(usable["flux_z"])
    usable["total_gr"] = usable["total_mag_g"] - usable["total_mag_r"]
    usable["total_rz"] = usable["total_mag_r"] - usable["total_mag_z"]
    sfr = usable["fs_sfr"].to_numpy(float)
    ms = usable["fs_logmstar"].to_numpy(float)
    ok_ssfr = np.isfinite(sfr) & np.isfinite(ms) & (ms > 5) & (ms < 14)
    ssfr = np.full(len(usable), np.nan)
    ssfr[ok_ssfr] = np.log10(np.maximum(sfr[ok_ssfr], 1e-5)) - ms[ok_ssfr]
    usable["fs_log_ssfr"] = ssfr
    print(f"Usable test cutouts: {len(usable)}/{len(manifest)} across {usable['healpix'].nunique()} HEALPix blocks", flush=True)

    # Load frozen train set (strictly train only!) to fit Ridge readouts
    print("Loading train set from SQLite for frozen readout fitting...", flush=True)
    dev_df = BENCH.load_development(run / "galaxy_database.sqlite3")
    tr_df = dev_df.loc[dev_df["split"].eq("train")].reset_index(drop=True)
    del dev_df

    base = load(run / "full_scale" / "baselines_n243195.joblib")
    tforms = load(run / "multimodal_v2" / "transforms.joblib")
    pixel_pca = base["pixel_pca"]
    cca2 = base["cca2"]
    joint_scaler = base["joint_scaler"]
    joint_pca8 = base["joint_pca8"]

    # Build train & test baseline representations using frozen transforms
    tr_vec = BENCH.pooled16_from_blobs(tr_df["cnn32"], tr_df["cnn32_mask"])
    tr_img = np.column_stack([tr_df[BENCH.IMAGE_PHOT_COLS].to_numpy(float), pixel_pca.transform(tr_vec)])
    del tr_vec
    te_vec = BENCH.pooled16_from_blobs(usable["cnn32"], usable["cnn32_mask"])
    te_img = np.column_stack([usable[BENCH.IMAGE_PHOT_COLS].to_numpy(float), pixel_pca.transform(te_vec)])
    del te_vec

    tr_spec = tr_df[pcs(cfg["spectral_seed"])].to_numpy(float)
    te_spec = usable[pcs(cfg["spectral_seed"])].to_numpy(float)
    tr_obs = tr_df[OBS].to_numpy(float)
    te_obs = usable[OBS].to_numpy(float)

    tr_a0 = tr_df[["z", "total_mag_g", "total_mag_r", "total_mag_z", "total_gr", "total_rz"]].to_numpy(float)
    te_a0 = usable[["z", "total_mag_g", "total_mag_r", "total_mag_z", "total_gr", "total_rz"]].to_numpy(float)
    tr_img_only = np.column_stack([tr_df[["aperture_r_mag", "r50_px", "axis_ratio"]].to_numpy(float), tr_img])
    te_img_only = np.column_stack([usable[["aperture_r_mag", "r50_px", "axis_ratio"]].to_numpy(float), te_img])

    tr_joint = np.column_stack([tr_img, tr_spec])
    te_joint = np.column_stack([te_img, te_spec])
    tr_dpca8 = joint_pca8.transform(joint_scaler.transform(tr_joint))
    te_dpca8 = joint_pca8.transform(joint_scaler.transform(te_joint))

    tr_c2, tr_ri2, tr_rs2 = cca2.transform(tr_img, tr_spec)
    te_c2, te_ri2, te_rs2 = cca2.transform(te_img, te_spec)
    te_ci2, te_cs2 = cca2.project(te_img, te_spec)

    # Load frozen train V2 coordinates (seed42) and encode test with all 3 frozen seeds
    tr_coords_all = pd.read_parquet(run / "multimodal_v2" / "coordinates_all.parquet")
    tr_v2 = tr_coords_all.loc[tr_coords_all["split"].eq("train")].reset_index(drop=True)
    if not tr_v2["targetid"].equals(tr_df["targetid"]):
        raise ValueError("Train coordinate targetid mismatch")

    te_img_std = tforms["img_scaler"].transform(te_img)
    te_spec_std = tforms["spec_scaler"].transform(te_spec)
    v2_test_seeds = {}
    retrieval_res = {"cca2": retrieval(usable, te_ci2, te_cs2, cfg["baseline"])}
    for s in (42, 43, 44):
        ckpt = torch.load(run / "multimodal_v2" / f"seed{s}" / "model.pt", map_location="cpu", weights_only=True)
        m = V2.SharedPrivateNetV2(ckpt["img_feat_dim"], ckpt["spec_dim"], ckpt["common_dim"], ckpt["private_dim"], ckpt["use_cnn"])
        m.load_state_dict(ckpt["weights"])
        c, ci, ui, cs, us = V2.encode_all(m, usable, te_img_std, te_spec_std, use_cnn=ckpt["use_cnn"])
        v2_test_seeds[s] = (c, ci, ui, cs, us)
        retrieval_res[f"v2_seed{s}"] = retrieval(usable, ci, cs, cfg["baseline"])

    # Primary seed42 representations
    tr_c = tr_v2[[f"common_{i}" for i in range(1, 5)]].to_numpy(float)
    tr_ci = tr_v2[[f"img_common_{i}" for i in range(1, 5)]].to_numpy(float)
    tr_ui = tr_v2[[f"img_private_{i}" for i in range(1, 5)]].to_numpy(float)
    tr_cs = tr_v2[[f"spec_common_{i}" for i in range(1, 5)]].to_numpy(float)
    tr_us = tr_v2[[f"spec_private_{i}" for i in range(1, 5)]].to_numpy(float)
    te_c, te_ci, te_ui, te_cs, te_us = v2_test_seeds[42]

    rep_pairs = {
        "A0_z_total_grz": (tr_a0, te_a0),
        "A_conditions": (tr_obs, te_obs),
        "B_image_only": (tr_img_only, te_img_only),
        "B_image": (np.column_stack([tr_obs, tr_img]), np.column_stack([te_obs, te_img])),
        "C_spectrum": (np.column_stack([tr_obs, tr_spec]), np.column_stack([te_obs, te_spec])),
        "D_concat": (np.column_stack([tr_obs, tr_joint]), np.column_stack([te_obs, te_joint])),
        "D_pca8": (np.column_stack([tr_obs, tr_dpca8]), np.column_stack([te_obs, te_dpca8])),
        "E_cca2_residual": (np.column_stack([tr_obs, tr_c2, tr_ri2, tr_rs2]), np.column_stack([te_obs, te_c2, te_ri2, te_rs2])),
        "V2_joint": (np.column_stack([tr_obs, tr_c, tr_ui, tr_us]), np.column_stack([te_obs, te_c, te_ui, te_us])),
        "V2_shared": (np.column_stack([tr_obs, tr_c]), np.column_stack([te_obs, te_c])),
        "V2_image_only": (
            np.column_stack([tr_df[["aperture_r_mag", "r50_px", "axis_ratio"]].to_numpy(float), tr_ci, tr_ui]),
            np.column_stack([usable[["aperture_r_mag", "r50_px", "axis_ratio"]].to_numpy(float), te_ci, te_ui]),
        ),
        "V2_spec_only": (
            np.column_stack([tr_df[["z", "continuum_snr"]].to_numpy(float), tr_cs, tr_us]),
            np.column_stack([usable[["z", "continuum_snr"]].to_numpy(float), te_cs, te_us]),
        ),
    }

    # Evaluate across all pre-registered targets
    targets = [
        ("group_logmstar", "group_logmstar", "group_logmstar", 5.0, 14.0),
        ("fs_logmstar", "fs_logmstar", "fs_logmstar", 5.0, 14.0),
        ("fs_log_ssfr", "fs_log_ssfr", "fs_log_ssfr", -16.0, -6.0),
        ("fs_age", "fs_age", "fs_age", 0.0, 15.0),
        ("fs_tauv", "fs_tauv", "fs_tauv", 0.0, 10.0),
        ("dn4000", "observed_dn4000", "fs_dn4000", 0.5, 3.5),
    ]
    rows = []
    alpha = cfg["baseline"]["ridge_alpha"]
    for tname, tr_col, te_col, lo_v, hi_v in targets:
        y_tr = tr_df[tr_col].to_numpy(float)
        y_te = usable[te_col].to_numpy(float)
        if tname == "group_logmstar":
            y_tr = np.where(tr_df["group_match"].fillna(0).astype(bool), y_tr, np.nan)
            y_te = np.where(usable["group_match"].fillna(False).astype(bool), y_te, np.nan)
        tr_ok = np.isfinite(y_tr) & (y_tr >= lo_v) & (y_tr <= hi_v)
        te_ok = np.isfinite(y_te) & (y_te >= lo_v) & (y_te <= hi_v)
        blocks = usable.loc[te_ok, "healpix"].to_numpy()
        preds = {}
        for mname, (Xtr, Xte) in rep_pairs.items():
            pipe = make_pipeline(standardizer(), Ridge(alpha=alpha)).fit(Xtr[tr_ok], y_tr[tr_ok])
            preds[mname] = pipe.predict(Xte[te_ok])
        ref_err = np.abs(preds["D_concat"] - y_te[te_ok])
        for mname, pred in preds.items():
            err = np.abs(pred - y_te[te_ok])
            diff = ref_err - err
            mlo, mhi = BENCH.block_bootstrap_ci(err, blocks, cfg["evaluation"]["bootstrap"], cfg["seed"])
            dlo, dhi = BENCH.block_bootstrap_ci(diff, blocks, cfg["evaluation"]["bootstrap"], cfg["seed"])
            rows.append({
                "target": tname, "method": mname, "n_train": int(tr_ok.sum()), "n_test": int(te_ok.sum()),
                "n_blocks": int(len(np.unique(blocks))), "mae": float(err.mean()),
                "mae_lo": mlo, "mae_hi": mhi, "rmse": float(np.sqrt(np.mean((pred - y_te[te_ok]) ** 2))),
                "D_minus_method": float(diff.mean()), "gain_lo": dlo, "gain_hi": dhi,
            })

    # Image-only -> Paired taxonomy transfer on test (frozen mixture models & mapping)
    mix = load(run / "taxonomy_v2" / "mixture_models.joblib")
    p_mod = mix["paired"]
    q_mod = mix["image"]
    x_tr_p = p_mod["scaler"].transform(np.column_stack([tr_c, tr_ui, tr_us]))
    x_tr_q = q_mod["scaler"].transform(np.column_stack([tr_ci, tr_ui]))
    p_tr = p_mod["model"].predict_proba(x_tr_p)
    q_tr = q_mod["model"].predict_proba(x_tr_q)
    known_tr = p_tr.argmax(1)
    mapping = q_tr.T @ np.eye(p_tr.shape[1])[known_tr]
    mapping /= np.maximum(mapping.sum(axis=1, keepdims=True), 1e-9)

    p_te = p_mod["model"].predict_proba(p_mod["scaler"].transform(np.column_stack([te_c, te_ui, te_us])))
    q_te = q_mod["model"].predict_proba(q_mod["scaler"].transform(np.column_stack([te_ci, te_ui])))
    known_te = p_te.argmax(1)
    pred_te = q_te @ mapping
    conf = pred_te.max(1)
    agree = pred_te.argmax(1) == known_te
    brier = float(np.mean(np.sum((pred_te - np.eye(p_te.shape[1])[known_te]) ** 2, axis=1)))
    r2_ci_c = float(r2_score(te_c, te_ci))
    r2_ci_cs = float(r2_score(te_cs, te_ci))
    r2_seeds = {f"seed{s}": float(r2_score(v2_test_seeds[s][3], v2_test_seeds[s][1])) for s in (42, 43, 44)}

    res_df = pd.DataFrame(rows)
    res_df.to_csv(out / "final_test_metrics.csv", index=False)
    summary = {
        "evaluated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "n_test_planned": int(len(manifest)),
        "n_test_ok": int(len(usable)),
        "n_test_blocks": int(usable["healpix"].nunique()),
        "retrieval": retrieval_res,
        "image_only_transfer": {
            "r2_c_img_to_c": r2_ci_c,
            "r2_c_img_to_c_spec_seed42": r2_ci_cs,
            "r2_c_img_to_c_spec_all_seeds": r2_seeds,
            "cluster_agreement_10gmm": float(agree.mean()),
            "cluster_brier_10gmm": brier,
            "high_conf_gt085_n": int((conf >= 0.85).sum()),
            "high_conf_gt085_agreement": float(agree[conf >= 0.85].mean()) if (conf >= 0.85).any() else None,
        },
    }
    record(out / "final_test_summary.json", summary)

    print("\n=== FINAL ONE-SHOT DESI TEST SPLIT RESULTS ===")
    for tname, grp in res_df.groupby("target", sort=False):
        print(f"\n[{tname}] (n_test={grp.n_test.iloc[0]}, blocks={grp.n_blocks.iloc[0]})")
        for r in grp.itertuples(index=False):
            print(f"  {r.method:16s} MAE={r.mae:.5f} [{r.mae_lo:.5f}, {r.mae_hi:.5f}]  "
                  f"D-m={r.D_minus_method:+.5f} [{r.gain_lo:+.5f}, {r.gain_hi:+.5f}]")
    print("\nRetrieval & Image-only Transfer:", json.dumps(summary, indent=2))


def main():
    args, cfg, run, raw = context(parse_args)
    out = run / "final_test"
    manifest = pd.read_parquet(out / "test_manifest_1024.parquet")
    if args.fetch:
        fetch_test_cutouts(manifest, cfg, raw, out, args.workers)
    if args.evaluate:
        run_frozen_evaluation(manifest, cfg, run, out)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
