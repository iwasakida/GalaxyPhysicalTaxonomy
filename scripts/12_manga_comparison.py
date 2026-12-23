"""Compare catalog and DESI spectrum predictors on MaNGA held-out sky regions."""
from pathlib import Path

from astropy.io import fits
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline

from common import ROOT, atomic_parquet, context, digest, pcs, record
from modeling import RegularizedCCA, standardizer

PATTERNS = ["gr", "ri", "iz", "axis_ratio", "sersic_n"]


def drp_photometry(path):
    with fits.open(path, memmap=True) as f:
        d = f["MANGA"].data
        mags = d["nsa_elpetro_absmag"].astype(float)
        return pd.DataFrame({
            "plateifu": np.char.strip(d["plateifu"]),
            "drp_mangaid": np.char.strip(d["mangaid"]),
            "mr": mags[:, 4], "gr": mags[:, 3] - mags[:, 4],
            "ri": mags[:, 4] - mags[:, 5], "iz": mags[:, 5] - mags[:, 6],
            "axis_ratio": d["nsa_elpetro_ba"].astype(float), "sersic_n": d["nsa_sersic_n"].astype(float),
            "bad_nsa_mag": ~np.all((mags[:, 3:7] > -30) & (mags[:, 3:7] < -5), axis=1),
        })


def merge_sky_group(frame):
    rows, cols = [], []
    for column in ["parent_healpix", "igrp"]:
        for members in frame.groupby(column).indices.values():
            rows.extend([members[0]] * len(members))
            cols.extend(members)
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(frame), len(frame)))
    return connected_components(graph, directed=False, return_labels=True)[1]


def interval(values, block, seed, reps=2000):
    _, inverse = np.unique(block, return_inverse=True)
    sums = np.bincount(inverse, weights=values)
    counts = np.bincount(inverse)
    draws = np.random.default_rng(seed).integers(len(sums), size=(reps, len(sums)))
    draws = sums[draws].sum(1) / counts[draws].sum(1)
    return np.quantile(draws, [.025, .975]).tolist()


def assessment(frame, cfg, name):
    n = len(frame)
    block = merge_sky_group(frame)
    if n < 30 or len(np.unique(block)) < 5:
        return [], pd.DataFrame(), {"sample": name, "n": n, "status": "insufficient_targets_or_blocks"}
    y = frame.dn4000_outer_minus_inner.to_numpy(float)
    o = frame[["z", "mr", "continuum_snr", "psf_over_re"]].to_numpy(float)
    i = frame[PATTERNS].to_numpy(float)
    s = frame[pcs(cfg["spectral_seed"])].to_numpy(float)
    options = {
        "A_conditions": np.column_stack([o]),
        "B_NSA_photometry_morphology": np.column_stack([o, i]),
        "C_DESI_spectrum": np.column_stack([o, s]),
        "D_concat": np.column_stack([o, i, s]),
    }
    predictions = {key: np.full(n, np.nan) for key in [*options, "E_cca_residual"]}
    folds = np.full(n, -1)
    for fold, (tr, va) in enumerate(GroupKFold(5).split(frame, y, block)):
        cca = RegularizedCCA(2, .2, 10).fit(i[tr], s[tr])
        c, ri, rs = cca.transform(i, s)
        options["E_cca_residual"] = np.column_stack([o, c, ri, rs])
        folds[va] = fold
        for method, x in options.items():
            reg = make_pipeline(standardizer(), Ridge(alpha=cfg["baseline"]["ridge_alpha"])).fit(x[tr], y[tr])
            predictions[method][va] = reg.predict(x[va])
    stats, output = [], []
    baseline = np.abs(y - predictions["D_concat"])
    for label, pred in predictions.items():
        error = np.abs(y - pred)
        lo, hi = interval(error, block, cfg["seed"])
        delta_lo, delta_hi = interval(baseline - error, block, cfg["seed"])
        stats.append({"sample": name, "n": n, "n_blocks": len(np.unique(block)), "method": label,
                      "mae": error.mean(), "mae_lo": lo, "mae_hi": hi,
                      "D_minus_method": (baseline - error).mean(), "improvement_lo": delta_lo, "improvement_hi": delta_hi})
        output.append(frame[["targetid", "mangaid", "plateifu", "vae_split", "dn4000_outer_minus_inner"]].assign(
            sample=name, method=label, fold=folds, sky_group=block, prediction=pred))
    return stats, pd.concat(output, ignore_index=True), {"sample": name, "n": n,
          "n_blocks": len(np.unique(block)), "folds": pd.Series(folds).value_counts().sort_index().tolist(),
          "overlap_frozen_vae_train": int(frame.vae_split.eq("train").sum()), "status": "ok"}


def dap_coverage(path):
    with fits.open(path, memmap=True) as f:
        d = f["HYB10-MILESHC-MASTARSSP"].data
        return pd.DataFrame({"plateifu": np.char.strip(d["PLATEIFU"]),
                             "dap_done": d["DAPDONE"].astype(bool),
                             "rcov90_arcsec": d["RCOV90"].astype(float),
                             "outer_g_median_snr": d["SNR_MED"][:, 0].astype(float)})


def main():
    _, cfg, run, raw = context()
    labels = pd.read_parquet(run / "manga_radial_labels.parquet")
    assert not labels.vae_split.eq("test").any()
    latent_columns = ["targetid", "split", "z", "continuum_snr", *pcs(cfg["spectral_seed"])]
    path = (ROOT / cfg["sources"]["latent"]).resolve()
    latent = pd.read_parquet(path, columns=latent_columns, filters=[("split", "in", ["train", "validation"]),
                                                                    ("targetid", "in", labels.targetid.tolist())])
    phot = drp_photometry(raw / "drpall-v3_1_1.fits")
    frame = labels.merge(latent, on="targetid", validate="one_to_one").merge(phot, on="plateifu", validate="one_to_one")
    if len(frame) != len(labels) or not frame.vae_split.eq(frame.split).all() or not frame.mangaid.eq(frame.drp_mangaid).all():
        raise ValueError("MaNGA / spectrum cross-match changed")
    with fits.open(raw / "bgs-groups-dr1-v1.0.fits") as f:
        src = f["GALAXIES"].data
        sub = src[np.isin(src["TARGETID"], frame.targetid.to_numpy()) & (src["Z_ASSIGNED_FLAG"] == 0)]
        groups = pd.DataFrame({"targetid": sub["TARGETID"].astype(np.int64), "igrp": sub["IGRP"].astype(np.int64)})
        groups = groups.loc[~groups.targetid.duplicated(keep=False)]
    frame = frame.merge(groups.assign(igrp=groups.igrp.astype("Int64")), on="targetid", how="left", validate="one_to_one")
    # This is the parent at NSIDE=8 of the nested DESI catalogue NSIDE=64 HEALPix.
    frame["parent_healpix"] = frame.healpix // 64
    valid = frame.loc[~frame.bad_nsa_mag & frame.axis_ratio.between(.05, 1) & frame.sersic_n.between(.1, 10) &
                      np.isfinite(frame.dn4000_outer_minus_inner) & frame.psf_over_re.gt(0)].reset_index(drop=True)
    dap_path = raw / "dapall-v3_1_1-3.1.0.fits"
    valid = valid.merge(dap_coverage(dap_path), on="plateifu", how="left", validate="one_to_one")
    if not valid.dap_done.fillna(False).all():
        raise ValueError("DAPall has no completed analysis for a MAPS label")
    valid["rcov90_re"] = valid.rcov90_arcsec / valid.effective_radius_arcsec
    atomic_parquet(valid, run / "manga_analysis_sample.parquet")
    all_stats, all_pred, audits = [], [], []
    for name, subset in [("all_quality", valid),
                         ("resolved_re_gt_psf", valid.loc[valid.resolved_re_gt_psf]),
                         ("resolved_and_rcov90_ge_1p35re",
                          valid.loc[valid.resolved_re_gt_psf & valid.rcov90_re.ge(1.35)])]:
        stats, pred, audit = assessment(subset.reset_index(drop=True), cfg, name)
        all_stats += stats
        all_pred.append(pred)
        audits.append(audit)
    pd.DataFrame(all_stats).to_csv(run / "manga_curve_comparison.csv", index=False)
    atomic_parquet(pd.concat(all_pred, ignore_index=True), run / "manga_block_predictions.parquet")
    record(run / "manga_comparison_audit.json", {
        "endpoint": "MaNGA outer-minus-inner Dn4000", "observations": audits,
        "bare_pixel_images_used": False, "fold_definition": "five folds of unioned NSIDE=8 sky cells or DESI group ID",
        "reference": "D_concat, intervals bootstrap existing held-out predictions by block",
        "source_drpall_sha256": digest(raw / "drpall-v3_1_1.fits"),
        "source_dapall_sha256": digest(dap_path),
        "main_hypothesis_independent_of_spectral_pretraining": False,
    })
    print(pd.DataFrame(all_stats).to_string(index=False))


if __name__ == "__main__":
    main()
