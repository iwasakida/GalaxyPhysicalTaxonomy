"""Associations of six-way SFH disagreement with observational and fitted properties."""

import functools
import operator
from importlib import import_module

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import SplineTransformer
from threadpoolctl import threadpool_limits

diag = import_module("42_sfh_diagnostics")
prev = import_module("30_axis_rotation")
out = diag.out
groups = {
    "controls": ["mass", "z", "ba", "sersic"],
    "quality": [
        "snr_inner",
        "snr_outer",
        "psf_over_re",
        "n_inner",
        "n_outer",
        "continuum_snr",
    ],
    "lines": [
        "dn4000_inner",
        "dn4000_outer",
        "ha_ew_inner",
        "ha_ew_outer",
        "hdelta_a_inner",
        "hdelta_a_outer",
    ],
    "dust": ["ebv_inner", "ebv_outer"],
    "age": ["age", "age_grad"],
    "metal": ["metal", "metal_grad"],
    "dust_gap": ["gap_ebv_inner", "gap_ebv_outer"],
    "age_gap": ["gap_age", "gap_age_grad"],
    "metal_gap": ["gap_metal", "gap_metal_grad"],
}
features = functools.reduce(operator.iadd, groups.values(), [])


def classify(d):
    a = (
        d[[f"{m}_{k}" for m in ["miles", "mastar"] for k in ["equal", "area", "mass"]]]
        .to_numpy()
        .reshape(-1, 2, 3)
    )
    s = np.sign(a)
    varied = (s.max(2) != s.min(2)).any(1)
    model = (s[:, 0] != s[:, 1]).any(1)
    tied = (s == 0).any((1, 2))
    d["category"] = np.select(
        [tied, model & varied, model, varied],
        ["tie", "both", "model_only", "weight_only"],
        default="agree",
    )
    d["mixed"] = d.category.ne("agree")
    d["strong"] = (d.six_min < -0.01) & (d.six_max > 0.01)
    d["model_only"] = d.category.eq("model_only")
    for key, left, right in [
        ("equal", "miles_equal", "mastar_equal"),
        ("area", "miles_area", "mastar_area"),
        ("miles_mass", "miles_mass", "mastar_other_mass"),
        ("mastar_mass", "miles_other_mass", "mastar_mass"),
    ]:
        d["flip_" + key] = d[left] * d[right] < 0
    flips = d.filter(regex="^flip_")
    d["fixed_flip"] = flips.any(axis=1)
    d["all_fixed_flip"] = flips.all(axis=1)
    return d


def build():
    p = diag.p
    d = pd.read_csv(p.out / "recent_by_galaxy.csv").merge(
        pd.read_parquet(p.src / "histories.parquet"),
        on="mangaid",
        validate="one_to_one",
    )
    d = classify(d)
    assert (
        d.strict.all()
        and len(d) == 1930
        and d.mixed.sum() == 768
        and (d.mixed == d.six_sign.eq("mixed_or_tied")).all()
    )
    assert d.groupby("block").fold.nunique().max() == 1
    a = np.load(out / "diagnostics.npz")
    np.testing.assert_array_equal(a["miles_snr"], a["mastar_snr"])
    bins = pd.DataFrame(
        {
            "idx": a["galaxy"],
            "outer": a["radius"] >= 1.2,
            "snr": a["miles_snr"],
            "miles_ebv": a["miles_ebv"],
            "mastar_ebv": a["mastar_ebv"],
        }
    )
    for outer, name in [(False, "inner"), (True, "outer")]:
        g = bins[bins.outer == outer].groupby("idx")
        t = g.median(numeric_only=True)
        t["n"] = g.size()
        d = d.join(
            t[["snr", "miles_ebv", "mastar_ebv", "n"]].add_suffix("_" + name),
            on="index",
        )
    for k in ["age", "metal", "age_grad", "metal_grad", "ebv_inner", "ebv_outer"]:
        x, y = d["miles_" + k], d["mastar_" + k]
        d[k] = (x + y) / 2
        d["gap_" + k] = (x - y).abs()
    d["sf"] = d.bpt_sf & d.ha_ew_inner.gt(6) & d.balmer.between(2, 8)
    d["quality_cut"] = (
        d.resolved_re_gt_psf & d.n_inner.ge(10) & d.n_outer.ge(10) & d.snr_outer.ge(10)
    )
    d["complete"] = d[features].notna().all(axis=1)
    d.to_parquet(out / "diagnosis.parquet", index=False)
    d.loc[
        d.mixed,
        [
            "mangaid",
            "plateifu",
            "category",
            "strong",
            "fixed_flip",
            "all_fixed_flip",
            "six_min",
            "six_max",
            "quality_cut",
            "sf",
            *features,
            "balmer",
        ],
    ].to_csv(out / "cases.csv", index=False)
    print(pd.crosstab(d.category, [d.strong, d.fixed_flip]))
    print(
        d.groupby("category")[
            ["mixed", "all_fixed_flip", "quality_cut", "complete"]
        ].sum()
    )
    return d


def describe(d):
    rows = []
    for label, v in [
        ("all", d),
        ("sf", d[d.sf]),
        ("quality", d[d.quality_cut]),
        ("low_quality", d[~d.quality_cut]),
        ("strong", d[d.strong | ~d.mixed]),
    ]:
        for var in [
            *features,
            "balmer",
            "miles_age",
            "mastar_age",
            "miles_metal",
            "mastar_metal",
        ]:
            w = v.dropna(subset=[var])
            a, b = w.loc[w.mixed, var], w.loc[~w.mixed, var]
            rows.append(
                [
                    label,
                    var,
                    len(a),
                    len(b),
                    a.median(),
                    b.median(),
                    *a.quantile([0.25, 0.75]),
                    *b.quantile([0.25, 0.75]),
                ]
            )
    pd.DataFrame(
        rows,
        columns=[
            "sample",
            "feature",
            "mixed_n",
            "agree_n",
            "mixed",
            "agree",
            "mixed_q1",
            "mixed_q3",
            "agree_q1",
            "agree_q3",
        ],
    ).to_csv(out / "medians.csv", index=False)
    rows = []
    for key in ["quality_cut", "sf", "resolved_re_gt_psf", "complete"]:
        for val, v in d.groupby(key):
            rows.append(
                [
                    key,
                    val,
                    len(v),
                    v.mixed.sum(),
                    v.mixed.mean(),
                    *prev.interval(v.mixed.to_numpy(float), v.block),
                ]
            )
    pd.DataFrame(
        rows, columns=["flag", "value", "n", "mixed", "fraction", "lo", "hi"]
    ).to_csv(out / "rates.csv", index=False)


def lpm(v, target, label, cols):
    # Linear probability changes across half the rank range, clustered sandwich SE.
    x = np.c_[np.ones(len(v)), rankdata(v[cols].to_numpy(), axis=0) / len(v)]
    y = v[target].to_numpy(float)
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    score = x * (y - x @ beta)[:, None]
    summed = pd.DataFrame(score).groupby(v.block.to_numpy()).sum().to_numpy()
    influence = summed @ np.linalg.inv(x.T @ x)
    se = np.sqrt((influence**2).sum(0) * len(summed) / (len(summed) - 1))
    return [
        [label, target, len(v), col, 50 * b, 50 * (b - 1.96 * s), 50 * (b + 1.96 * s)]
        for col, b, s in zip(cols, beta[1:], se[1:], strict=True)
    ]


def scores(v, target, label):
    y = v[target].to_numpy(int)
    tests = {
        "controls": ["controls"],
        "observed": ["controls", "quality", "lines"],
        "shared": list(groups)[:6],
        "full": list(groups),
    }
    tests.update(
        {"omit_" + key: [k for k in groups if k != key] for key in list(groups)[1:]}
    )
    tests["no_quality_obs"] = ["controls", "lines"]
    for family in ("age", "dust", "metal"):
        tests["omit_all_" + family] = [k for k in groups if not k.startswith(family)]
    pred = {key: np.zeros(len(v)) for key in tests}
    for fold in range(5):
        te = v.fold.to_numpy() == fold
        tr = ~te
        blocks = {}
        for key, cols in groups.items():
            q = prev.transform(v[cols].to_numpy(), tr)
            blocks[key] = (
                SplineTransformer(n_knots=4, degree=2, include_bias=False)
                .fit(q[tr])
                .transform(q)
            )
        for key, parts in tests.items():
            x = np.column_stack([blocks[g] for g in parts])
            pred[key][te] = (
                LogisticRegression(max_iter=500)
                .fit(x[tr], y[tr])
                .predict_proba(x[te])[:, 1]
            )
    rows = []
    for key, p in pred.items():
        ref = {
            "controls": "controls",
            "observed": "controls",
            "shared": "observed",
            "full": "shared",
        }.get(key, key)
        aug = (
            "observed"
            if key == "no_quality_obs"
            else "full"
            if key.startswith("omit") or key == "no_gaps"
            else key
        )
        delta = (pred[ref] - y) ** 2 - (pred[aug] - y) ** 2
        rows.append(
            [
                label,
                target,
                len(v),
                int(y.sum()),
                key,
                roc_auc_score(y, p),
                np.mean((p - y) ** 2),
                ref,
                aug,
                delta.mean(),
                *prev.interval(delta, v.block),
            ]
        )
    if label == "complete":
        pd.DataFrame(dict(mangaid=v.mangaid, fold=v.fold, mixed=y, **pred)).to_csv(
            out / "oof.csv", index=False
        )
    return rows


def analyze(d):
    rows = []
    effects = []
    for label, mask, target in [
        ("complete", d.complete, "mixed"),
        ("quality", d.quality_cut, "mixed"),
        ("large", d.strong | ~d.mixed, "strong"),
        ("model_only", d.model_only | ~d.mixed, "model_only"),
        ("sf", d.sf, "mixed"),
    ]:
        v = d[mask & d.complete].copy()
        rows.extend(scores(v, target, label))
        effects.extend(lpm(v, target, label, features))
        effects.extend(lpm(v, target, label + "_observed", features[:16]))
        if label == "sf":
            effects.extend(lpm(v, target, "balmer", features[:16] + ["balmer"]))
    pd.DataFrame(
        rows,
        columns=[
            "sample",
            "target",
            "n",
            "cases",
            "method",
            "auc",
            "brier",
            "baseline",
            "augmented",
            "improvement",
            "lo",
            "hi",
        ],
    ).to_csv(out / "performance.csv", index=False)
    pd.DataFrame(
        effects, columns=["sample", "target", "n", "feature", "pp", "lo", "hi"]
    ).to_csv(out / "adjusted.csv", index=False)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        d = build()
        describe(d)
        analyze(d)
