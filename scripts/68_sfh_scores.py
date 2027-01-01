"""Paired galaxy-level scores, sign abstention, block intervals and checks."""

from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

out = Path(__file__).resolve().parents[1] / "runs/scale-v1/sfh_controls"


def interval(g, arr):
    _, j = np.unique(g.block, return_inverse=True)
    n = j.max() + 1
    w = np.random.default_rng(921).multinomial(n, np.full(n, 1 / n), 2000)
    return [
        np.mean(arr),
        *np.quantile(
            (w @ np.bincount(j, weights=arr)) / (w @ np.bincount(j)), [0.025, 0.975]
        ),
    ]


def policy(a, b, t):
    return (a * b > 0) & (np.minimum(abs(a), abs(b)) >= t)


def choose(g, mode):
    y = g.truth
    a, b = g["miles_" + mode], g["mastar_" + mode]
    for t in np.arange(101) / 100:
        ok = policy(a, b, t)
        keep = ok & (y != 0)
        if (
            keep.sum() >= 100
            and ((a * y)[keep] > 0).mean() >= 0.80
            and ok[y == 0].mean() <= 0.10
        ):
            return t
    return np.inf


def main():
    d = pd.read_csv(out / "recovered.csv")
    keys = ["mangaid", "block", "fold", "group", "dispersion", "source", "truth"]
    assert len(d) == 7720 and d.notna().all().all() and d.mangaid.nunique() == 1930
    assert (
        not d.duplicated(keys + ["side"]).any()
        and d.groupby("block").fold.nunique().max() == 1
    )
    assert d.groupby("mangaid").size().eq(4).all()
    delta = (
        d.query('side=="outer"').drop(columns="side").set_index(keys)
        - d.query('side=="inner"').drop(columns="side").set_index(keys)
    ).reset_index()
    assert len(delta) == 3860 and delta.notna().all().all()
    data = np.load(out / "injected.npz")
    np.testing.assert_allclose(
        np.diff(data["mass"][:, :, 8:20].sum(-1), axis=1).ravel(),
        data["truth"],
        atol=1e-12,
    )
    assert np.array_equal(delta.groupby("mangaid").truth.first().values, data["truth"])
    for a in ["fsps", "galaxev"]:
        assert np.all(delta.source.value_counts().loc[a] == 1930)
    delta["self"] = np.where(delta.source == "fsps", delta.gls_fsps, delta.gls_galaxev)
    delta["cross"] = np.where(delta.source == "fsps", delta.gls_galaxev, delta.gls_fsps)
    fields = [
        "self",
        "cross",
        "miles_free",
        "mastar_free",
        "miles_known",
        "mastar_known",
    ]
    rows = []
    for mode in ["free", "known"]:
        a, b = delta["miles_" + mode], delta["mastar_" + mode]
        thresholds = delta.groupby("fold").size()
        for fold in thresholds.index:
            cut = choose(delta[delta.fold != fold], mode)
            ix = delta.fold == fold
            delta.loc[ix, "cut_" + mode] = cut
        for label, t in [
            ("agree", 0),
            ("both03", 0.03),
            ("both10", 0.10),
            ("selected", delta["cut_" + mode]),
        ]:
            ok = policy(a, b, t)
            keep = ok & (delta.truth != 0)
            z = delta.truth == 0
            rows.append(
                [
                    mode,
                    label,
                    keep.sum(),
                    (~z).sum(),
                    keep[~z].mean(),
                    (a[keep] * delta.truth[keep] > 0).mean(),
                    ok[z].mean(),
                    ok[z].sum(),
                    z.sum(),
                ]
            )
    pd.DataFrame(
        rows,
        columns=[
            "mode",
            "rule",
            "kept",
            "total",
            "coverage",
            "accuracy",
            "null_rate",
            "null_kept",
            "null_n",
        ],
    ).to_csv(out / "policy.csv", index=False)
    delta.to_csv(out / "predictions.csv", index=False)
    rows = []
    for label, g in [("all", delta), *delta.groupby("group"), *delta.groupby("source")]:
        for val in [-1, 0, 0.03, 0.1]:
            v = (g[g.truth.ne(0)] if val < 0 else g[g.truth.abs().eq(val)]).copy()
            measures = {}
            for f in fields:
                measures[f] = v[f] * v.truth > 0 if val else v[f].abs() > 0.03
                measures[f + "_mae"] = abs(v[f] - v.truth)
            for mode in ["free", "known"]:
                measures["flip_" + mode] = v["miles_" + mode] * v["mastar_" + mode] < 0
            for a, b in [
                ("self", "cross"),
                ("miles_free", "mastar_free"),
                ("flip_known", "flip_free"),
            ]:
                measures[a + "_minus_" + b] = measures[a].astype(float) - measures[
                    b
                ].astype(float)
            for k, arr in measures.items():
                rows.append(
                    [label, val, k, len(v), v.mangaid.nunique(), *interval(v, arr)]
                )
    pd.DataFrame(
        rows,
        columns=[
            "group",
            "absolute",
            "method",
            "pairs",
            "galaxies",
            "mean",
            "lo",
            "hi",
        ],
    ).to_csv(out / "scores.csv", index=False)
    v = pd.read_csv(out / "sample.csv",float_precision="round_trip")
    assert set(v.mangaid) == set(delta.mangaid)
    rows = []
    for col in [
        "miles_equal",
        "mastar_equal",
        "miles_area",
        "mastar_area",
        "miles_mass",
        "mastar_mass",
    ]:
        rows.append([col, (v[col] > 0).sum(), *interval(v, v[col] > 0)])
    for sign in ["outer", "inner", "mixed_or_tied"]:
        rows.append(
            [sign, v.six_sign.eq(sign).sum(), *interval(v, v.six_sign.eq(sign))]
        )
    rows.append(["reversals", v.all_fixed_flip.sum(), *interval(v, v.all_fixed_flip)])
    pd.DataFrame(rows, columns=["setting", "n", "mean", "lo", "hi"]).to_csv(
        out / "observed.csv", index=False
    )
    print(v.block.nunique(), v.z.median(), v.z.min(), v.z.max())


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
