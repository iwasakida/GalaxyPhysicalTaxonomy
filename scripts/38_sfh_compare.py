"""Compare matched stellar population models with common fold-local regressions."""

from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import SplineTransformer
from threadpoolctl import threadpool_limits

prev = import_module("33_sfh_test")
interval = prev.prev.interval
out = Path(__file__).resolve().parents[1] / "runs/scale-v1/sfh_models"
models = ["miles", "mastar"]
methods = ["equal", "median", "area", "mass", "other_mass"]


def fractions(ssp):
    age = np.digitize(ssp[:, :, 0], np.log10([0.1, 1, 4]) + 1e-6)
    return np.column_stack(
        [(ssp[:, :, 2].astype(float) * (age == i)).sum(1) for i in range(4)]
    )


def aggregate(x, group, weight):
    denom = weight.groupby(group).sum()
    return x.mul(weight, axis=0).groupby(group).sum().div(denom, axis=0)


def profiles(a):
    group = a["galaxy"].astype(int) * 2 + (a["radius"] >= 1.2)
    count = pd.Series(group).value_counts()
    mass = 10.0 ** a["logmass"].astype(float)
    results = []
    for j, model in enumerate(models):
        x = pd.DataFrame(fractions(a[model]), columns=prev.windows)
        assert np.allclose(x.sum(axis=1), 1, atol=0.0001)
        for method, weight in zip(
            methods,
            [None, None, a["area"].astype(float), mass[:, j], mass[:, 1 - j]],
            strict=True,
        ):
            if method == "median":
                agg = x.groupby(group).median()
            elif method == "equal":
                agg = x.groupby(group).mean()
            else:
                agg = aggregate(x, group, pd.Series(weight))
            agg["bins"] = count
            inner = agg[agg.index % 2 == 0].copy()
            outer = agg[agg.index % 2 == 1].copy()
            inner.index //= 2
            outer.index //= 2
            frame = inner.add_suffix("_inner").join(
                outer.add_suffix("_outer"), how="inner"
            )
            for col in prev.windows:
                frame[col + "_delta"] = frame[col + "_outer"] - frame[col + "_inner"]
            frame["model"] = model
            frame["method"] = method
            results.append(frame.rename_axis("index").reset_index())
    return pd.concat(results, ignore_index=True)


def design(v, cols):
    trainable = v.strict.to_numpy()
    folds = v.fold.to_numpy()
    for k in range(6):
        te = folds == k if k < 5 else ~trainable
        tr = trainable & ~te
        base = prev.prev.transform(v[cols].to_numpy(), tr)
        b = (
            SplineTransformer(n_knots=6, include_bias=False)
            .fit(base[tr])
            .transform(base)
        )
        z = prev.prev.transform(v[prev.axes].to_numpy(), tr)
        yield tr, te, b, z


def predict(v, cols, truth):
    good = v.strict.to_numpy()
    y = np.zeros_like(truth)
    y[good] = rankdata(truth[good], axis=0) / good.sum()
    for j in range(y.shape[1]):
        ref = np.sort(truth[good, j])
        t = truth[~good, j]
        y[~good, j] = (
            np.searchsorted(ref, t) + np.searchsorted(ref, t, "right") + 1
        ) / (2 * len(ref))
    pred = np.full((*truth.shape, 2), np.nan)
    for tr, te, b, z in design(v, cols):
        for j, x in enumerate([b, np.c_[b, z]]):
            pred[te, :, j] = (
                Ridge(alpha=1).fit(x[tr], y[tr]).predict(x[te]).reshape(te.sum(), -1)
            )
    assert np.isfinite(pred).all()
    return y, pred


def summary(v, wide):
    rows = []
    pairs = []
    block = v.block.to_numpy()
    for method in methods:
        for window in prev.windows:
            values = []
            for model in models:

                def field(region, model=model, method=method, window=window):
                    return wide[(window + "_" + region, model, method)].to_numpy()

                delta = field("delta")
                values.append(delta)
                pos = (delta > 0).astype(float)
                rows.append(
                    [
                        model,
                        method,
                        window,
                        len(delta),
                        field("inner").mean(),
                        field("outer").mean(),
                        delta.mean(),
                        *interval(delta, block),
                        np.median(delta),
                        pos.sum(),
                        pos.mean(),
                        *interval(pos, block),
                    ]
                )
            a, b = values
            same = (np.sign(a) == np.sign(b)).astype(float)
            pairs.append(
                [
                    method,
                    window,
                    len(a),
                    spearmanr(a, b).statistic,
                    same.mean(),
                    *interval(same, block),
                    (b - a).mean(),
                    *interval(b - a, block),
                    int(((a > 0) & (b > 0)).sum()),
                    int(((a < 0) & (b < 0)).sum()),
                ]
            )
    pd.DataFrame(
        rows,
        columns=[
            "model",
            "method",
            "window",
            "n",
            "inner",
            "outer",
            "delta",
            "lo",
            "hi",
            "median",
            "outer_n",
            "outer_fraction",
            "frac_lo",
            "frac_hi",
        ],
    ).to_csv(out / "summary.csv", index=False)
    pd.DataFrame(
        pairs,
        columns=[
            "method",
            "window",
            "n",
            "spearman",
            "sign_agreement",
            "sign_lo",
            "sign_hi",
            "mastar_minus_miles",
            "lo",
            "hi",
            "both_outer",
            "both_inner",
        ],
    ).to_csv(out / "pairs.csv", index=False)


def evaluate(d, wide):
    rows = []
    contrasts = []
    predictions = []
    for name, cols in [
        ("ha", prev.controls + prev.ha),
        ("indices", prev.controls + prev.ha + prev.extra),
    ]:
        v = d.dropna(subset=cols)
        y, pred = predict(v, cols, wide.loc[v.index].to_numpy())
        strict = v.strict.to_numpy()
        sf = (v.bpt_sf & v.ha_ew_inner.gt(6) & v.balmer.between(2, 8)).to_numpy()
        for sample, sel in [
            ("strict", strict),
            ("sf", strict & sf),
            ("warnings", ~strict),
            ("resolved", strict & v.resolved_re_gt_psf.eq(True).to_numpy(bool)),
        ]:
            block = v.loc[
                sel, "expanded_block" if sample == "warnings" else "block"
            ].to_numpy()
            loss = (pred[sel] - y[sel, :, None]) ** 2 / y[sel].var(0)[:, None]
            gains = {}
            for j, (field, model, method) in enumerate(wide.columns):
                if field != "recent_delta" and (sample != "strict" or name != "ha"):
                    continue
                g = loss[:, j, 0] - loss[:, j, 1]
                rows.append(
                    [
                        name,
                        sample,
                        field,
                        model,
                        method,
                        len(g),
                        1 - loss[:, j, 0].mean(),
                        1 - loss[:, j, 1].mean(),
                        g.mean(),
                        *interval(g, block),
                    ]
                )
                if field == "recent_delta":
                    gains[model, method] = g
                    if sample in ["strict", "warnings"]:
                        t = v.loc[sel, ["mangaid", "fold", "strict"]].copy()
                        t["adjust"], t["model"], t["method"] = name, model, method
                        t["rank"], t["base"], t["full"] = (
                            y[sel, j],
                            pred[sel, j, 0],
                            pred[sel, j, 1],
                        )
                        predictions.append(t)
            for key, g in gains.items():
                for ref in [("miles", key[1]), (key[0], "equal")]:
                    if key != ref:
                        diff = g - gains[ref]
                        contrasts.append(
                            [
                                name,
                                sample,
                                *key,
                                *ref,
                                diff.mean(),
                                *interval(diff, block),
                            ]
                        )
    pd.DataFrame(
        rows,
        columns=[
            "adjust",
            "sample",
            "field",
            "model",
            "method",
            "n",
            "base",
            "full",
            "gain",
            "lo",
            "hi",
        ],
    ).to_csv(out / "comparison.csv", index=False)
    pd.DataFrame(
        contrasts,
        columns=[
            "adjust",
            "sample",
            "model",
            "method",
            "ref_model",
            "ref_method",
            "gain_diff",
            "lo",
            "hi",
        ],
    ).to_csv(out / "contrasts.csv", index=False)
    pd.concat(predictions).to_parquet(out / "predictions.parquet", index=False)


def reproduce(d):
    old = np.load(prev.out / "annuli.npz")
    x = (
        pd.Series(fractions(old["ssp"])[:, 1])
        .groupby(old["galaxy"].astype(int) * 2 + (old["radius"] >= 1.2))
        .mean()
    )
    v = d[d.eligible].dropna(subset=prev.controls + prev.ha)
    t = x.loc[v.index * 2 + 1].to_numpy() - x.loc[v.index * 2].to_numpy()
    np.testing.assert_allclose(t, v.recent_delta)
    y, p = predict(v, prev.controls + prev.ha, t[:, None])
    mask = v.strict.to_numpy()
    score = 1 - ((p[mask, 0] - y[mask]) ** 2).mean(0) / y[mask].var()
    ref = pd.read_csv(prev.out / "comparison.csv").query(
        "adjust=='ha' and sample=='strict' and indicator=='recent_delta' and base_axes==0"
    )
    np.testing.assert_allclose(score, ref[["base", "full"]].values[0], atol=1e-8)
    print("Reference", mask.sum(), score)


def main():
    d = pd.read_parquet(prev.out / "histories.parquet").set_index("index")
    reproduce(d)
    frame = profiles(np.load(out / "paired.npz"))
    frame.to_parquet(out / "profiles.parquet", index=False)
    valid = frame.query("bins_inner>=5 and bins_outer>=5")
    fields = [a + "_" + b for a in prev.windows for b in ["inner", "outer", "delta"]]
    wide = valid.pivot(index="index", columns=["model", "method"], values=fields)
    assert wide.notna().all().all() and wide.shape[1] == 120
    d = d.loc[d.index.isin(wide.index)]
    assert (
        d.eligible.all()
        and d.mangaid.is_unique
        and d.groupby("block").fold.nunique().max() == 1
    )
    print("Paired", d.strict.value_counts())
    summary(d[d.strict], wide.loc[d[d.strict].index])
    evaluate(d, wide)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
