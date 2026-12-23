"""Audit external sample feasibility and define grouped Brier comparisons."""
import math

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline

from common import ROOT, atomic_parquet, context, digest, record
from modeling import standardizer


def hi_labels(frame, threshold):
    detection = frame.HIsrc.ne(4)
    quality = (~detection | (frame.HIconf_flag.eq(0) & (~frame.HIsrc.eq(3) | frame.HI_FLAG.eq(1))))
    finite = np.isfinite(frame.lgGF) & frame.lgGF.between(-10, 3)
    below = frame.lgGF.le(math.log10(threshold))
    return np.select([~quality | ~finite, below, detection], ["bad", "negative", "positive"], default="censored")


def connected_groups(frame):
    """Keep sightlines sharing either a DESI HEALPix or a known xGASS group together."""
    rows, cols = [], []
    for key, usable in (("healpix", frame.healpix.notna()),
                        ("group_id_B", frame.env_code_B.ne(-1) & frame.group_id_B.gt(0))):
        for _, members in frame.loc[usable].groupby(key):
            at = members.index.to_numpy()
            rows.extend([at[0]] * len(at))
            cols.extend(at)
    return connected_components(coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(frame), len(frame))),
                                directed=False, return_labels=True)[1]


def paired_brier_bounds(y, reference, proposed):
    """Return the attainable lower and upper improvements per object."""
    delta0 = reference ** 2 - proposed ** 2
    delta1 = (1 - reference) ** 2 - (1 - proposed) ** 2
    known = np.where(y == 1, delta1, delta0)
    return np.where(np.isnan(y), np.minimum(delta0, delta1), known), np.where(
        np.isnan(y), np.maximum(delta0, delta1), known
    )


def block_interval(values, groups, repeats, seed):
    unique = np.unique(groups)
    lookup = [values[groups == block] for block in unique]
    rng = np.random.default_rng(seed)
    samples = [np.concatenate([lookup[i] for i in rng.integers(len(unique), size=len(unique))]).mean()
               for _ in range(repeats)]
    return np.quantile(samples, [.025, .975]).tolist()


def grouped_brier(frame, features, reference, proposed, repeats, seed):
    """Fit identical classifiers in the external sample on pre-frozen representations."""
    groups = connected_groups(frame)
    known = frame.label.isin(["positive", "negative"]).to_numpy()
    y = frame.label.map({"positive": 1.0, "negative": 0.0}).to_numpy(float)
    fits = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    predictions = {k: np.full(len(frame), np.nan) for k in features}
    # Split every group, including groups with censored members only.
    folds = fits.split(frame, np.where(known, y, 2), groups)
    for train, held in folds:
        train = train[known[train]]
        if len(np.unique(y[train])) != 2:
            raise ValueError("External fold lacks one class")
        for method, x in features.items():
            clf = make_pipeline(standardizer(), LogisticRegression(C=1)).fit(x[train], y[train])
            predictions[method][held] = clf.predict_proba(x[held])[:, 1]
    lo, hi = paired_brier_bounds(y, predictions[reference], predictions[proposed])
    decisive = lo[known]
    return {"n_blocks": len(np.unique(groups)),
            "brier": {k: float(np.mean((p[known] - y[known]) ** 2)) for k, p in predictions.items()},
            "improvement": float(decisive.mean()),
            "ci95": block_interval(decisive, groups[known], repeats, seed),
            "censored_improvement_bounds": [float(lo.mean()), float(hi.mean())]}


def options(parser):
    parser.add_argument("--frozen-representations", type=Path,
                        help="Parquet with targetid and feature columns prefixed D__ or proposed__")


def main():
    args, cfg, run, _ = context(options)
    settings = cfg["evaluation"]
    matches = pd.read_parquet(run / "external_matches.parquet")
    xgass = matches.loc[matches.survey.eq("xGASS") & matches.match_status.eq("unique")].reset_index(drop=True)
    xgass["label"] = hi_labels(xgass, settings["hi_threshold"])
    xgass["external_block"] = connected_groups(xgass)
    atomic_parquet(xgass, run / "xgass_external_label_audit.parquet")
    coverage = xgass.groupby(["split", "label"]).size().rename("n").reset_index()
    eligible = xgass.loc[xgass.label.isin(("positive", "negative"))]
    counts = eligible.label.value_counts()
    manga = matches.loc[matches.survey.eq("MaNGA")]
    radial_path = ROOT.parent / "MaNGA_RadialManifold" / "profiles.csv"
    observation_path = radial_path.with_name("observations.csv")
    observations = pd.read_csv(observation_path)
    profiles = pd.read_csv(radial_path)
    usable = observations.loc[observations.used, ["mangaid", "plateifu"]]
    vetted = profiles.merge(usable, on=["mangaid", "plateifu"], validate="many_to_one")
    inner = vetted.loc[np.isclose(vetted.radius_re, .45) & vetted.dn4000_bins.ge(3)]
    outer = vetted.loc[np.isclose(vetted.radius_re, 1.35) & vetted.dn4000_bins.ge(3)]
    radial = inner.merge(outer, on=["mangaid", "plateifu"], suffixes=("_inner", "_outer"),
                         validate="one_to_one")
    radial["dn4000_outer_minus_inner"] = radial.dn4000_outer - radial.dn4000_inner
    overlap = manga.loc[manga.match_status.eq("unique")].merge(
        radial, left_on="external_id", right_on="mangaid", validate="one_to_one")
    atomic_parquet(overlap, run / "manga_radial_label_audit.parquet")
    blocks = eligible.external_block.nunique()
    shortages = {
        "decisive_additional_at_least": max(0, settings["minimum_decisive"] - len(eligible)),
        "positive_additional_at_least": max(0, settings["minimum_per_class"] - int(counts.get("positive", 0))),
        "negative_additional_at_least": max(0, settings["minimum_per_class"] - int(counts.get("negative", 0))),
        "blocks_additional_at_least": max(0, settings["minimum_blocks"] - blocks),
    }
    report = {
        "primary": "Brier score for M_HI/M_star > 0.05, improvement = Brier(D) − Brier(proposed)",
        "status": "insufficient_external_matches" if any(shortages.values()) else "frozen_external_representations_required",
        "xgass_unique_total": len(xgass), "xgass_decisive": len(eligible), "xgass_decisive_blocks": int(blocks),
        "xgass_by_vae_split": coverage.to_dict("records"), **shortages,
        "minimums": settings, "xgass_overlap_vae_train": int(xgass.split.eq("train").sum()),
        "manga_unique_by_vae_split": {str(k): int(v) for k, v in manga.loc[manga.match_status.eq("unique"), "split"].value_counts().items()},
        "manga_local_radial_profile_count": len(radial),
        "manga_local_quality_profile_overlap": len(overlap),
        "manga_local_profile_sha256": digest(radial_path),
        "manga_local_observations_sha256": digest(observation_path),
        "manga_dn4000_evaluation": "requires DAP quality-controlled radial profiles for the positional overlap",
        "final_desi_test_scores_computed": False,
    }
    if args.frozen_representations is not None and not any(shortages.values()):
        representation = pd.read_parquet(args.frozen_representations)
        if representation.targetid.dtype != np.int64 or not representation.targetid.is_unique:
            raise ValueError("Frozen representations require unique int64 TARGETIDs")
        retained = xgass.loc[xgass.label.ne("bad")].merge(representation, on="targetid", how="left",
                                                        validate="one_to_one", indicator=True)
        if not retained._merge.eq("both").all():
            raise ValueError("Frozen representations must cover the eligible external sample")
        values = {name: retained.filter(regex=f"^{name}__").to_numpy(float) for name in ("D", "proposed")}
        if any(x.shape[1] == 0 or not np.isfinite(x).all() for x in values.values()):
            raise ValueError("Provide finite D__ and proposed__ representation columns")
        report["evaluation"] = grouped_brier(retained, values, "D", "proposed", settings["bootstrap"], cfg["seed"])
        report["representation_sha256"] = digest(args.frozen_representations)
        report["status"] = "scored"
    record(run / "external_evaluation.json", report)
    print(coverage.to_string(index=False), "\n", shortages)


if __name__ == "__main__":
    main()
