"""Frozen representation transfer to SDSS DR17 radial indices on new DESI matches."""

import sys
from importlib import import_module

import numpy as np
import pandas as pd
import torch
from astropy.coordinates import SkyCoord
from astropy.io import fits
from common import ROOT, atomic_parquet, context, pcs, record
from joblib import load
from modeling import OBS, standardizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

transfer = import_module("13_manga_pixel_validation")
external = import_module("12_manga_comparison")
v2 = import_module("18_improved_multimodal")
sys.path.insert(0, str(ROOT.parent / "GalaxySpectra-VAE/scripts"))
from train_desi_predictive import PredictiveVAE


def encode_spectra(plan, out, cfg):
    seed = cfg["spectral_seed"]
    columns = ["targetid", "continuum_snr", *pcs(seed)]
    latent = ROOT / cfg["sources"]["latent"]
    old = pd.read_parquet(
        latent,
        columns=columns,
        filters=[
            ("targetid", "in", plan.loc[plan.split.ne("external"), "targetid"].tolist())
        ],
    )
    model = PredictiveVAE(6)
    weights = (
        latent.parents[1]
        / "desi-dr1-bgs-predictive/models"
        / f"vae-06-{seed}/weights.pt"
    )
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.eval()
    pca = np.load(latent.parent / "latent_pca.npz")
    ids = plan.loc[plan.split.eq("external"), "targetid"].tolist()
    batches = [old]
    for start in range(0, len(ids), 128):
        valid_rows = []
        for tid in ids[start : start + 128]:
            path = out / "spectra" / f"{tid}.npz"
            if not path.is_file():
                continue
            with np.load(path) as f:
                assert int(f["targetid"]) == tid
                mask = f["valid"]
                if (
                    f["normalized"]
                    and mask.sum() >= 3892
                    and np.isfinite(f["continuum_snr"])
                ):
                    valid_rows.append(
                        (tid, float(f["continuum_snr"]), f["flux"], f["ivar"], mask)
                    )
        if not valid_rows:
            continue
        keys, snr, *arrays = zip(*valid_rows)
        with torch.inference_mode():
            mean, _ = model.encode_observed(
                *(torch.from_numpy(np.stack(x)) for x in arrays)
            )
        scores = (
            (mean.numpy() - pca[f"center_{seed}"])
            @ pca[f"basis_{seed}"]
            / np.sqrt(pca[f"variance_{seed}"])
        )
        assert np.isfinite(scores).all()
        batches.append(
            pd.DataFrame(scores.astype("f4"), columns=pcs(seed)).assign(
                targetid=keys, continuum_snr=snr
            )
        )
    return pd.concat(batches, ignore_index=True)


def assemble(run, raw, cfg, out):
    plan = pd.read_parquet(out / "plan.parquet").drop_duplicates("targetid")
    obs = pd.read_parquet(out / "observations.parquet")
    obs = obs.loc[
        obs.plateifu.isin(pd.read_parquet(out / "plan.parquet").plateifu)
    ].copy()
    obs["min_bins"] = obs[["dn4000_bins_ring0", "dn4000_bins_ring3"]].min(
        axis=1, skipna=False
    )
    obs["psf_over_re"] = obs.psf_arcsec / obs.effective_radius_arcsec
    # SDSS DR17: bit 30 means CRITICAL for both products, DAP bit 5 means BADGEOM.
    good = ((obs.drp3qual.fillna(-1).astype("int64") & (1 << 30)) == 0) & (
        (obs.dapqual.fillna(-1).astype("int64") & ((1 << 30) | (1 << 5))) == 0
    )
    obs["strict"] = obs.status.eq("ok")
    use = (
        obs.status.isin(["ok", "quality_flags"])
        & good
        & obs.min_bins.ge(5)
        & obs.psf_over_re.gt(0)
    )
    use &= np.isfinite(obs.dn4000_outer_minus_inner)
    chosen = (
        obs.loc[use]
        .sort_values(
            ["strict", "resolved_re_gt_psf", "min_bins", "psf_over_re", "plateifu"],
            ascending=[False, False, False, True, True],
        )
        .drop_duplicates("targetid")
    )
    base = plan.drop(columns=["plateifu", "drp3qual"])
    chosen = chosen.drop(
        columns=[
            "healpix",
            "sep_arcsec",
            "delta_z",
            "mangaid",
            "url",
            "source",
            "error",
            "bytes",
        ]
    )
    registry = base.merge(chosen, on="targetid", how="left", validate="one_to_one")
    registry = registry.merge(
        encode_spectra(plan, out, cfg), on="targetid", how="left", validate="one_to_one"
    )
    cut = pd.read_parquet(out / "manga_validation_cutouts.parquet")
    registry["image_ok"] = registry.targetid.isin(
        cut.loc[cut.status.eq("ok"), "targetid"]
    )
    registry["spec_ok"] = np.isfinite(
        registry[pcs(cfg["spectral_seed"]) + ["continuum_snr"]]
    ).all(axis=1)
    registry["globally_unique"] = registry.targetid.isin(
        pd.read_parquet(out / "zpix.parquet").query("match_status == 'unique'").targetid
    )
    objects = pd.read_parquet(
        ROOT / cfg["sources"]["objects"], columns=["ra_deg", "dec_deg"]
    )
    _, sep, _ = SkyCoord(
        registry.ra_deg, registry.dec_deg, unit="deg"
    ).match_to_catalog_sky(SkyCoord(objects.ra_deg, objects.dec_deg, unit="deg"))
    registry["prior_distance_arcsec"] = sep.arcsec
    registry["independent"] = registry.split.eq("external") & (
        sep.arcsec > cfg["external_arcsec"]
    )
    registry["accepted"] = (
        registry.image_ok & registry.spec_ok & registry.plateifu.notna()
    )
    atomic_parquet(registry, out / "registry.parquet")
    selected = registry.loc[registry.accepted].copy()
    frame = selected.merge(
        cut, on=["targetid", "split"], validate="one_to_one", suffixes=("_obs", "")
    )
    assert len(frame) == len(selected) and frame.mangaid.is_unique
    with fits.open(raw / "bgs-groups-dr1-v1.0.fits") as h:
        data = h["GALAXIES"].data
        data = data[
            np.isin(data["TARGETID"], frame.targetid) & (data["Z_ASSIGNED_FLAG"] == 0)
        ]
        groups = pd.DataFrame(
            {
                "targetid": data["TARGETID"].astype("int64"),
                "igrp": data["IGRP"].astype("int64"),
            }
        )
        groups = groups.drop_duplicates("targetid", keep=False).astype(
            {"igrp": "Int64"}
        )
    frame = frame.merge(groups, how="left", on="targetid", validate="one_to_one")
    frame["parent_healpix"] = frame.healpix // 64
    atomic_parquet(frame, out / "sample.parquet")
    return frame


def representations(run, frame, cfg):
    root = run / "curves_image"
    opts = transfer.representations(
        frame, cfg, load(root / "n243195-baselines.joblib"), root / "cnn/n243195-seed42"
    )
    obs = frame[OBS].to_numpy(float)
    opts["morphology"] = np.column_stack([obs, frame[["c_r", "asym_r", "axis_ratio"]]])
    directory = run / "multimodal_v2"
    tr = load(directory / "transforms.joblib")
    vec = v2.BENCH.pooled16_from_blobs(frame.cnn32, frame.cnn32_mask)
    img = np.column_stack(
        [frame[tr["image_columns"]].to_numpy(float), tr["pixel_pca"].transform(vec)]
    )
    x = tr["img_scaler"].transform(img)
    y = tr["spec_scaler"].transform(frame[pcs(cfg["spectral_seed"])].to_numpy(float))
    for seed in (42, 43, 44):
        checkpoint = torch.load(
            directory / f"seed{seed}/model.pt", map_location="cpu", weights_only=True
        )
        model = v2.SharedPrivateNetV2(
            *(
                checkpoint[k]
                for k in (
                    "img_feat_dim",
                    "spec_dim",
                    "common_dim",
                    "private_dim",
                    "use_cnn",
                )
            )
        )
        model.load_state_dict(checkpoint["weights"])
        common, _ci, ui, _cs, us = v2.encode_all(
            model, frame, x, y, checkpoint["use_cnn"]
        )
        paired = np.column_stack([common, ui, us])
        opts[f"V2_joint_{seed}"] = np.column_stack([obs, paired])
        if seed == 42:
            mix = load(run / "taxonomy_v2/mixture_models.joblib")["paired"]
            prob = mix["model"].predict_proba(mix["scaler"].transform(paired))
            opts["V2_membership"] = np.column_stack([obs, prob])
            opts["V2_common"] = np.column_stack([obs, common])
    return opts


def assess(frame, opts, sample, outcome, cfg):
    target = frame[f"{outcome}_ring3"] - frame[f"{outcome}_ring0"]
    keep = (
        np.isfinite(target)
        & frame[f"{outcome}_bins_ring3"].ge(5)
        & frame[f"{outcome}_bins_ring0"].ge(5)
    )
    frame = frame.loc[keep]
    idx = frame.index.to_numpy()
    y = target.loc[idx].to_numpy()
    groups = external.merge_sky_group(frame.reset_index(drop=True))
    if len(np.unique(groups)) < 5:
        raise ValueError("Insufficient sky blocks")
    folds = np.full(len(y), -1)
    predictions = {k: np.full(len(y), np.nan) for k in opts}
    for f, (train, test) in enumerate(GroupKFold(5).split(frame, y, groups)):
        folds[test] = f
        assert not set(groups[train]) & set(groups[test])
        for name, x in opts.items():
            reg = make_pipeline(
                standardizer(), Ridge(alpha=cfg["baseline"]["ridge_alpha"])
            )
            fit_x, test_x = x[idx[train]], x[idx[test]]
            if sample == "winsorized":
                low, high = np.nanquantile(fit_x, [0.005, 0.995], axis=0)
                fit_x = np.clip(fit_x, low, high)
                test_x = np.clip(test_x, low, high)
            predictions[name][test] = reg.fit(fit_x, y[train]).predict(test_x)
    assert (folds >= 0).all()
    predictions["V2_ensemble"] = np.mean(
        [predictions[f"V2_joint_{seed}"] for seed in (42, 43, 44)], axis=0
    )
    table = frame[["targetid", "mangaid", "plateifu"]].assign(
        sample=sample, outcome=outcome, fold=folds, block=groups, truth=y, **predictions
    )
    stats = []
    reference = np.abs(predictions["D_concat"] - y)
    for name, pred in predictions.items():
        assert np.isfinite(pred).all()
        error = np.abs(pred - y)
        gain = reference - error
        low, high = external.interval(gain, groups, cfg["seed"])
        mae_low, mae_high = external.interval(error, groups, cfg["seed"])
        stats.append(
            {
                "sample": sample,
                "outcome": outcome,
                "method": name,
                "n": len(y),
                "blocks": len(set(groups)),
                "mae": error.mean(),
                "mae_low": mae_low,
                "mae_high": mae_high,
                "rmse": np.sqrt(np.mean(error**2)),
                "gain": gain.mean(),
                "gain_low": low,
                "gain_high": high,
            }
        )
    return stats, table


def main():
    _, cfg, run, raw = context()
    out = run / "manga_expanded"
    frame = assemble(run, raw, cfg, out).reset_index(drop=True)
    opts = representations(run, frame, cfg)
    original = pd.read_parquet(run / "manga_analysis_sample.parquet")
    prior = frame.set_index("targetid").loc[original.targetid]
    assert np.array_equal(
        prior.dn4000_outer_minus_inner, original.dn4000_outer_minus_inner
    )
    # Reproduce the previous evaluation on the exact IDs and folds before expanding.
    old = pd.read_parquet(
        run / "manga_pixel_curve/n243195/manga_pixel_predictions.parquet"
    )
    old_idx = (
        frame.reset_index()
        .set_index("targetid")
        .loc[old.query("method=='D_concat'").targetid, "index"]
    )
    _, check = assess(frame.loc[old_idx], opts, "original", "dn4000", cfg)
    for name, rows in old.groupby("method"):
        ordered = check.set_index("targetid").loc[rows.targetid]
        assert np.array_equal(ordered.fold, rows.fold)
        np.testing.assert_allclose(ordered[name], rows.prediction, atol=1e-5)
    strict = frame.strict.eq(True) & frame.globally_unique
    clean = strict & frame.independent
    samples = {
        "independent_strict": clean,
        "all_strict": strict,
        "independent_warnings": frame.independent & frame.globally_unique,
        "all_warnings": frame.globally_unique,
        "winsorized": clean,
        "centered": clean & frame.center_review.eq(False),
        "resolved": clean & frame.resolved_re_gt_psf.eq(True),
        "main_bright": clean
        & frame.desi_survey.eq("main")
        & frame.program.eq("bright")
        & frame.z.ge(0.03)
        & frame.z.lt(0.15),
    }
    results, predictions = [], []
    for name, keep in samples.items():
        if keep.sum() < 50:
            continue
        outcomes = (
            ["dn4000", "ha_ew", "hdelta_a"]
            if name == "independent_strict"
            else ["dn4000"]
        )
        for outcome in outcomes:
            stats, pred = assess(frame.loc[keep], opts, name, outcome, cfg)
            results.extend(stats)
            predictions.append(pred)
    metrics = pd.DataFrame(results)
    metrics.to_csv(out / "metrics.csv", index=False)
    atomic_parquet(
        pd.concat(predictions, ignore_index=True), out / "predictions.parquet"
    )
    record(
        out / "audit.json",
        {
            "original_ids_reproduced": len(check),
            "samples": {
                k: {
                    "size": int(v.sum()),
                    "overlap_vae_train": int((v & frame.split.eq("train")).sum()),
                }
                for k, v in samples.items()
            },
        },
    )
    print(
        metrics.query(
            "outcome=='dn4000' and method in ['C_spectrum','D_concat','E_cca_residual','V2_ensemble']"
        ).to_string(index=False)
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        main()
