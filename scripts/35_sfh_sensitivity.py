"""Post hoc robustness of recent SFH contrast to pooling and subgroup training."""

from importlib import import_module

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import Ridge
from sklearn.preprocessing import SplineTransformer
from threadpoolctl import threadpool_limits

m = import_module("33_sfh_test")
out = m.out
v = pd.read_parquet(out / "histories.parquet").query("strict and eligible").copy()
a = np.load(out / "annuli.npz")
age = a["ssp"][:, :, 0]
w = a["ssp"][:, :, 2]
x = pd.DataFrame(
    {
        "index": a["galaxy"],
        "outer": a["radius"] >= 1.2,
        "recent": (w * ((age > -1 + 1e-6) & (age <= 1e-6))).sum(1),
    }
)
med = x.groupby(["index", "outer"]).recent.median().unstack()
v["median_delta"] = v["index"].map(med[True] - med[False])
assert v.median_delta.notna().all() and v.groupby("block").fold.nunique().max() == 1
sf = v.bpt_sf & v.ha_ew_inner.gt(6) & v.balmer.between(2, 8)
rows = []
with threadpool_limits(limits=1):
    for method in ["recent_delta", "median_delta"]:
        y = rankdata(v[method]) / len(v)
        for sample, mask in [
            ("all", v.strict),
            ("sf", sf),
            ("bins10", v.bins_inner.ge(10) & v.bins_outer.ge(10)),
        ]:
            keep = mask.to_numpy()
            pred = np.full((len(v), 2), np.nan)
            for k in range(5):
                tr = keep & (v.fold.to_numpy() != k)
                test = keep & ~tr
                t = m.prev.transform(v[m.controls + m.ha].to_numpy(), tr)
                z = m.prev.transform(v[m.axes].to_numpy(), tr)
                b = (
                    SplineTransformer(n_knots=6, include_bias=False)
                    .fit(t[tr])
                    .transform(t)
                )
                for j, features in enumerate([b, np.c_[b, z]]):
                    pred[test, j] = (
                        Ridge(alpha=1).fit(features[tr], y[tr]).predict(features[test])
                    )
            loss = (pred[keep] - y[keep, None]) ** 2 / y[keep].var()
            gain = loss[:, 0] - loss[:, 1]
            rows.append(
                [
                    method,
                    sample,
                    len(gain),
                    v.loc[mask, method].gt(0).mean(),
                    v.loc[mask, method].median(),
                    1 - loss[:, 0].mean(),
                    1 - loss[:, 1].mean(),
                    gain.mean(),
                    *m.prev.interval(gain, v.loc[mask, "block"]),
                ]
            )
table = pd.DataFrame(
    rows,
    columns=[
        "indicator",
        "train_test",
        "n",
        "outer_higher",
        "median",
        "base",
        "full",
        "gain",
        "lo",
        "hi",
    ],
)
ref = pd.read_csv(out / "comparison.csv").query(
    "sample=='strict' and base_axes==0 and adjust=='ha' and indicator=='recent_delta'"
)
np.testing.assert_allclose(table.gain.iloc[0], ref.gain.iloc[0])
table.to_csv(out / "sensitivity.csv", index=False)
print(table.round(4).to_string(index=False))
