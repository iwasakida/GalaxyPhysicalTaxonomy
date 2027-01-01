"""Check paired changes in galaxy-level classifications and estimate fold-pooled AUC."""

from importlib import import_module

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, roc_auc_score
from threadpoolctl import threadpool_limits

m = import_module("38_sfh_compare")
out = m.out


def main():
    frame = pd.read_parquet(out / "profiles.parquet").query(
        "bins_inner>=5 and bins_outer>=5"
    )
    ids = pd.read_parquet(m.prev.out / "matched.parquet").query("strict")[
        ["index", "mangaid", "block"]
    ]
    data = frame.merge(ids, on="index", validate="many_to_one")
    d = data.pivot(index="mangaid", columns=["model", "method"], values="recent_delta")
    block = ids.set_index("mangaid").loc[d.index, "block"].to_numpy()
    pred = pd.read_parquet(out / "predictions.parquet").query("strict and adjust=='ha'")
    # Same rank scale as the full sample, but retrain using only star-forming galaxies.
    v = (
        pd.read_parquet(m.prev.out / "matched.parquet")
        .set_index("mangaid")
        .loc[d.index]
    )
    sf = (v.bpt_sf & v.ha_ew_inner.gt(6) & v.balmer.between(2, 8)).to_numpy()
    truth = m.rankdata(d.to_numpy(), axis=0) / len(d)
    estimates = np.full((*truth.shape, 2), np.nan)
    for fold in range(5):
        tr = sf & (v.fold.to_numpy() != fold)
        test = sf & ~tr
        base = m.prev.prev.transform(v[m.prev.controls + m.prev.ha].to_numpy(), tr)
        z = m.prev.prev.transform(v[m.prev.axes].to_numpy(), tr)
        b = (
            m.SplineTransformer(n_knots=6, include_bias=False)
            .fit(base[tr])
            .transform(base)
        )
        for j, x in enumerate([b, np.c_[b, z]]):
            estimates[test, :, j] = (
                m.Ridge(alpha=1).fit(x[tr], truth[tr]).predict(x[test])
            )
    loss = (estimates[sf] - truth[sf, :, None]) ** 2 / truth[sf].var(0)[:, None]
    rows = []
    for j, key in enumerate(d.columns):
        diff = loss[:, j, 0] - loss[:, j, 1]
        rows.append(
            [
                *key,
                len(diff),
                1 - loss[:, j, 0].mean(),
                1 - loss[:, j, 1].mean(),
                diff.mean(),
                *m.interval(diff, block[sf]),
            ]
        )
    pd.DataFrame(
        rows, columns=["model", "method", "n", "base", "full", "gain", "lo", "hi"]
    ).to_csv(out / "sf_retrained.csv", index=False)
    classifications = []
    shifts = []
    for key in d.columns:
        model, method = key
        a = d[key].to_numpy()
        p = (
            pred[(pred.model == model) & (pred.method == method)]
            .set_index("mangaid")
            .loc[d.index]
        )
        for cutoff in [0, 0.01, 0.05]:
            keep = np.abs(a) > cutoff
            y = a[keep] > 0
            classifications.append(
                [
                    *key,
                    cutoff,
                    len(y),
                    sum(y),
                    roc_auc_score(y, p.base[keep]),
                    roc_auc_score(y, p.full[keep]),
                ]
            )
        for ref in [("miles", method), (model, "equal"), (model, "mass")]:
            if key == ref:
                continue
            b = d[ref].to_numpy()
            change = (a > 0).astype(float) - (b > 0)
            shifts.append(
                [
                    *key,
                    *ref,
                    len(a),
                    int((a == 0).sum()),
                    int(((a > 0) & (b <= 0)).sum()),
                    int(((a <= 0) & (b > 0)).sum()),
                    cohen_kappa_score(np.sign(a), np.sign(b)),
                    change.mean(),
                    *m.interval(change, block),
                    (a - b).mean(),
                    *m.interval(a - b, block),
                ]
            )
    pd.DataFrame(
        classifications,
        columns=["model", "method", "cutoff", "n", "outer_n", "auc_base", "auc_full"],
    ).to_csv(out / "direction.csv", index=False)
    pd.DataFrame(
        shifts,
        columns=[
            "model",
            "method",
            "ref_model",
            "ref_method",
            "n",
            "ties",
            "became_positive",
            "lost_positive",
            "kappa",
            "fraction_change",
            "frac_lo",
            "frac_hi",
            "mean_change",
            "mean_lo",
            "mean_hi",
        ],
    ).to_csv(out / "shifts.csv", index=False)
    consensus = []
    for methods in [["equal", "area", "mass"], ["equal", "area", "mass", "median"]]:
        vals = d.loc[:, d.columns.get_level_values(1).isin(methods)].to_numpy()
        for threshold in [0, 0.01, 0.05]:
            pos = (vals > threshold).all(1).astype(float)
            neg = (vals < -threshold).all(1).astype(float)
            consensus.append(
                [
                    "+".join(methods),
                    threshold,
                    len(vals),
                    int(pos.sum()),
                    int(neg.sum()),
                    pos.mean(),
                    *m.interval(pos, block),
                ]
            )
    pd.DataFrame(
        consensus,
        columns=[
            "methods",
            "threshold",
            "n",
            "outer_all",
            "inner_all",
            "fraction",
            "lo",
            "hi",
        ],
    ).to_csv(out / "consensus.csv", index=False)
    d.columns = ["_".join(pair) for pair in d.columns]
    six = d[
        [
            f"{model}_{method}"
            for model in m.models
            for method in ["equal", "area", "mass"]
        ]
    ]
    d["six_sign"] = np.select(
        [(six > 0).all(axis=1), (six < 0).all(axis=1)],
        ["outer", "inner"],
        default="mixed_or_tied",
    )
    d["six_min"] = six.min(axis=1)
    d["six_max"] = six.max(axis=1)
    d.to_csv(out / "recent_by_galaxy.csv")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
