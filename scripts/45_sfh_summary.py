"""Quantify observed activity and single-feature sensitivity and export the case list."""

from importlib import import_module

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import SplineTransformer
from threadpoolctl import threadpool_limits

m = import_module("43_sfh_causes")
out = m.out


def run():
    d = pd.read_parquet(out / "diagnosis.parquet")
    cases = d[d.mixed].merge(
        pd.read_csv(out / "snr_cases.csv").drop(columns="mixed"),
        on="mangaid",
        validate="one_to_one",
    )
    assert len(cases) == 768
    cases.to_csv(out / "cases_detailed.csv", index=False)
    counts = d.groupby("category").agg(
        n=("mangaid", "size"),
        strong=("strong", "sum"),
        fixed=("fixed_flip", "sum"),
        all_fixed=("all_fixed_flip", "sum"),
        active=("sf", "sum"),
    )
    counts.to_csv(out / "categories.csv")
    rows = []
    for var in [
        "age",
        "age_grad",
        "gap_age",
        "gap_age_grad",
        "snr_inner",
        "ebv_inner",
        "metal",
        "dn4000_inner",
    ]:
        for i, v in d.dropna(subset=[var]).groupby(pd.qcut(d[var], 4, labels=False)):
            rows.append(
                [
                    var,
                    i + 1,
                    len(v),
                    v[var].median(),
                    v.mixed.mean(),
                    *m.prev.interval(v.mixed.to_numpy(float), v.block),
                ]
            )
    pd.DataFrame(
        rows, columns=["var", "quartile", "n", "median", "rate", "lo", "hi"]
    ).to_csv(out / "quartiles.csv", index=False)
    x = d.copy()
    x["sf"] = x.sf.astype(float)
    effects = m.lpm(
        x, "mixed", "activity", m.groups["controls"] + m.groups["quality"] + ["sf"]
    )
    print(effects[-1])
    pd.DataFrame(
        effects, columns=["sample", "target", "n", "feature", "pp", "lo", "hi"]
    ).to_csv(out / "activity.csv", index=False)
    v = d[d.complete].copy()
    y = v.mixed.to_numpy(int)
    features = m.features
    subsets = {"all": features, "basic": features[:10], "observed": features[:16]}
    for f in ["age", "age_grad", "gap_age", "gap_age_grad"]:
        subsets["without_" + f] = [j for j in features if j != f]
    probs = {k: np.zeros(len(v)) for k in subsets}
    for fold in range(5):
        te = v.fold.to_numpy() == fold
        tr = ~te
        q = m.prev.transform(v[features].to_numpy(), tr)
        x = (
            SplineTransformer(n_knots=4, degree=2, include_bias=False)
            .fit(q[tr])
            .transform(q)
            .reshape(len(v), len(features), -1)
        )
        for k, cols in subsets.items():
            a = x[:, [features.index(i) for i in cols]].reshape(len(v), -1)
            probs[k][te] = (
                LogisticRegression(max_iter=500)
                .fit(a[tr], y[tr])
                .predict_proba(a[te])[:, 1]
            )
    ref = pd.read_csv(out / "oof.csv").set_index("mangaid").loc[v.mangaid]
    np.testing.assert_allclose(probs["all"], ref.full, atol=1e-6)
    rows = []
    for k, p in probs.items():
        aug = "observed" if k == "basic" else "all"
        gain = (p - y) ** 2 - (probs[aug] - y) ** 2
        rows.append(
            [
                k,
                aug,
                m.roc_auc_score(y, p),
                gain.mean(),
                *m.prev.interval(gain, v.block),
            ]
        )
    tab = pd.DataFrame(rows, columns=["base", "aug", "auc", "gain", "lo", "hi"])
    tab.to_csv(out / "specific.csv", index=False)
    print(tab.round(4))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
