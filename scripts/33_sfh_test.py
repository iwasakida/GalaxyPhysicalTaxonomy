"""Test held-out stellar population histories using frozen V2 scores."""

from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import Ridge
from sklearn.preprocessing import SplineTransformer
from threadpoolctl import threadpool_limits

prev = import_module("30_axis_rotation")
out = Path(__file__).resolve().parents[1] / "runs/scale-v1/radial_sfh"
windows = ["young", "recent", "middle", "old"]
controls = prev.ctrl
ha = ["ha_ew_inner", "ha_ew_outer"]
extra = ["dn4000_inner", "dn4000_outer", "hdelta_a_inner", "hdelta_a_outer"]
axes = [
    f"{a}_{i}" for a in ("common", "img_private", "spec_private") for i in range(1, 5)
]


def assemble():
    d = pd.read_parquet(out / "matched.parquet")
    a = np.load(out / "annuli.npz")
    ssp = a["ssp"].astype(float)
    w = ssp[:, :, 2]
    assert np.allclose(w.sum(1), 1, atol=0.0001)
    age = np.digitize(ssp[:, :, 0], np.log10([0.1, 1, 4]) + 1e-6)
    x = pd.DataFrame({key: (w * (age == j)).sum(1) for j, key in enumerate(windows)})
    assert np.allclose(x.sum(axis=1), 1, atol=0.0001)
    x["index"] = a["galaxy"]
    x["outer"] = a["radius"] >= 1.2
    for flag, name in [(False, "inner"), (True, "outer")]:
        group = x[x.outer == flag].groupby("index")[windows]
        block = group.mean()
        block["bins"] = group.size()
        d = d.join(block.add_suffix("_" + name), on="index")
    for key in windows:
        d[key + "_delta"] = d[key + "_outer"] - d[key + "_inner"]
    d["eligible"] = d.bins_inner.ge(5) & d.bins_outer.ge(5)
    d.to_parquet(out / "histories.parquet", index=False)
    print(pd.crosstab(d.strict, d.eligible))
    return d[d.eligible].reset_index(drop=True)


def run(d):
    rows = []
    predicted = []
    for label, cols in [
        ("controls", controls),
        ("ha", controls + ha),
        ("indices", controls + ha + extra),
    ]:
        v = d.dropna(subset=cols).copy()
        tr0 = v.strict.to_numpy(bool)
        fields = [k + "_" + j for k in windows for j in ["inner", "outer", "delta"]]
        truth = v[fields].to_numpy()
        y = np.empty_like(truth)
        y[tr0] = rankdata(truth[tr0], axis=0) / tr0.sum()
        for j in range(len(fields)):
            ref = np.sort(truth[tr0, j])
            y[~tr0, j] = (
                np.searchsorted(ref, truth[~tr0, j], "left")
                + np.searchsorted(ref, truth[~tr0, j], "right")
                + 1
            ) / (2 * len(ref))
        pred = np.full((len(v), len(fields), 4), np.nan)
        f = v.fold.to_numpy()
        for k in range(6):
            test = (f == k) if k < 5 else ~tr0
            train = tr0 & ~test
            base = prev.transform(v[cols].to_numpy(), train)
            b = (
                SplineTransformer(n_knots=6, include_bias=False)
                .fit(base[train])
                .transform(base)
            )
            z = prev.transform(v[axes].to_numpy(), train)
            for j, n in enumerate([0, 4, 8, 12]):
                x = np.c_[b, z[:, :n]]
                pred[test, :, j] = (
                    Ridge(alpha=1).fit(x[train], y[train]).predict(x[test])
                )
        assert np.isfinite(pred).all()
        if label == "ha":
            for j, col in enumerate(fields):
                t = v[["mangaid", "fold", "strict"]].copy()
                t["indicator"] = col
                t["rank"] = y[:, j]
                t["base"] = pred[:, j, 0]
                t["full"] = pred[:, j, 3]
                predicted.append(t)
        sf = (v.bpt_sf & v.ha_ew_inner.gt(6) & v.balmer.between(2, 8)).to_numpy()
        for name, mask in [
            ("strict", tr0),
            ("resolved", tr0 & v.resolved_re_gt_psf.eq(True).to_numpy(bool)),
            ("sf", tr0 & sf),
            ("warnings", ~tr0),
        ]:
            block = v.loc[mask, "expanded_block" if name == "warnings" else "block"]
            loss = (pred[mask] - y[mask, :, None]) ** 2 / y[mask].var(0)[:, None]
            for j, col in enumerate(fields):
                for h in range(3):
                    delta = loss[:, j, h] - loss[:, j, 3]
                    rows.append(
                        [
                            label,
                            name,
                            col,
                            len(block),
                            block.nunique(),
                            h * 4,
                            1 - loss[:, j, h].mean(),
                            1 - loss[:, j, 3].mean(),
                            delta.mean(),
                            *prev.interval(delta, block),
                        ]
                    )
    pd.concat(predicted).to_parquet(out / "predictions.parquet", index=False)
    result = pd.DataFrame(
        rows,
        columns=[
            "adjust",
            "sample",
            "indicator",
            "n",
            "blocks",
            "base_axes",
            "base",
            "full",
            "gain",
            "lo",
            "hi",
        ],
    )
    result.to_csv(out / "comparison.csv", index=False)
    print(result.query("base_axes==0 and indicator=='recent_delta'").round(4))


def links(d):
    v = d[d.strict].copy()
    rows = []
    for window in windows:
        for region in ["inner", "outer", "delta"]:
            col = window + "_" + region
            x = v[col]
            rows.append(
                [
                    col,
                    len(x),
                    x.median(),
                    x.mean(),
                    (x == 0).mean(),
                    (x > 0).mean(),
                    *prev.interval(x.to_numpy(), v.block),
                ]
            )
    pd.DataFrame(
        rows,
        columns=[
            "indicator",
            "n",
            "median",
            "mean",
            "zero",
            "positive",
            "mean_lo",
            "mean_hi",
        ],
    ).to_csv(out / "summary.csv", index=False)
    rows = []
    for label, cols in [("controls", controls), ("ha", controls + ha)]:
        c = np.c_[np.ones(len(v)), rankdata(v[cols], axis=0)]
        for region in ["inner", "outer", "delta"]:
            x = rankdata(v[axes + [a + "_" + region for a in windows]], axis=0)
            r = x - c @ np.linalg.lstsq(c, x, rcond=None)[0]
            corr = np.corrcoef(r.T)
            for i, axis in enumerate(axes):
                for j, win in enumerate(windows):
                    rows.append(
                        [
                            label,
                            region,
                            axis,
                            win,
                            corr[i, 12 + j],
                            *prev.interval((r[:, i], r[:, 12 + j]), v.block, True),
                        ]
                    )
    pd.DataFrame(
        rows, columns=["adjust", "region", "axis", "window", "rho", "lo", "hi"]
    ).to_csv(out / "associations.csv", index=False)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        data = assemble()
        run(data)
        links(data)
