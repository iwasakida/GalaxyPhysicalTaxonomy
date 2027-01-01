"""Fold-local compression and supervised rotation of frozen V2 coordinates."""

import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import QuantileTransformer
from threadpoolctl import threadpool_limits

root = Path(__file__).resolve().parents[1] / "runs/scale-v1"
src = root / "axis_physics"
out = root / "axis_rotation"
ctrl = ["z", "psf_over_re", "ba", "continuum_snr", "mass"]
targets = ["miles_age", "sersic", "ha_ew_inner", "miles_metal", "ha_ew_delta"]
names = ["Age", "Structure", "Emission", "Metal", "Contrast"]


def transform(x, tr):
    return QuantileTransformer(n_quantiles=100, random_state=42).fit(x[tr]).transform(x)


def interval(x, block, corr=False):
    _, idx = np.unique(block, return_inverse=True)
    n = idx.max() + 1
    weights = np.random.default_rng(42).multinomial(n, np.ones(n) / n, 2000)

    def sums(v):
        return weights @ np.bincount(idx, weights=v)

    count = sums(np.ones(len(idx)))
    if corr:
        a, b = x
        aa, bb = sums(a), sums(b)
        vals = (sums(a * b) - aa * bb / count) / np.sqrt(
            (sums(a * a) - aa**2 / count) * (sums(b * b) - bb**2 / count)
        )
    else:
        vals = sums(x) / count
    return np.quantile(vals, [0.025, 0.975])


def compression(d, axes, old):
    rows, variance = [], []
    for var, ref in old.groupby("indicator"):
        c = [i for i in ctrl if i != var]
        v = d.dropna(subset=c + [var])
        y = rankdata(v[var]) / len(v)
        pred = np.zeros((len(y), 5))
        for f in range(5):
            tr = v.fold.to_numpy() != f
            x = transform(v[axes + c].to_numpy(), tr)
            pca = PCA(svd_solver="full").fit(x[tr, :4])
            z = pca.transform(x[:, :4])
            if var == "mass":
                variance.append(pca.explained_variance_ratio_)
            for k in range(5):
                features = np.c_[x[:, 4:], z[:, :k]]
                pred[~tr, k] = (
                    Ridge(alpha=1).fit(features[tr], y[tr]).predict(features[~tr])
                )
        loss = (pred - y[:, None]) ** 2 / y.var()
        r = 1 - loss.mean(0)
        assert abs(r[-1] - ref.query("augmented=='all'").full_r2.iloc[0]) < 1e-7
        for k in range(5):
            rows.append(
                [
                    var,
                    len(v),
                    k,
                    r[k],
                    r[k] - r[-1],
                    *interval(loss[:, 4] - loss[:, k], v.block),
                ]
            )
    pd.DataFrame(variance, columns=list("1234")).to_csv(
        out / "variance.csv", index=False
    )
    pd.DataFrame(
        rows, columns=["indicator", "n", "pcs", "r2", "delta_vs4", "lo", "hi"]
    ).to_csv(out / "compression.csv", index=False)


def rotate(d, axes, fields):
    v = d.dropna(subset=ctrl + fields).copy()
    scores = np.empty((len(v), 3, 5))
    truth = np.empty((len(v), len(fields)))
    for f in range(5):
        tr = v.fold.to_numpy() != f
        c = np.c_[np.ones(len(v)), transform(v[ctrl].to_numpy(), tr)]

        def adjust(a, tr=tr, c=c):
            q = transform(v[a].to_numpy(), tr)
            return q - c @ np.linalg.lstsq(c[tr], q[tr], rcond=None)[0]

        x = adjust(axes)
        y = adjust(fields)
        truth[~tr] = y[~tr]
        fitted = Ridge(alpha=1).fit(x[tr], y[tr, :5]).predict(x)
        _, s, _ = np.linalg.svd(fitted[tr], full_matrices=False)
        assert s.min() > 1e-8
        # Nearest orthogonal scores to standardized predictions, symmetric in labels.
        a = fitted / fitted[tr].std(0)
        w, b = np.linalg.eigh(a[tr].T @ a[tr] / tr.sum())
        assert w.min() > 1e-10
        scores[~tr, 0] = a[~tr] @ (b / np.sqrt(w)) @ b.T
        scores[~tr, 1] = a[~tr]
        _, r = np.linalg.qr(a[tr])
        scores[~tr, 2] = (
            a[~tr] @ np.linalg.inv(r) * np.sign(np.diag(r)) * np.sqrt(tr.sum())
        )
    rows = []
    for k, mode in enumerate(["symmetric", "original", "ordered"]):
        z = scores[:, k]
        pd.DataFrame(np.corrcoef(z.T), index=names, columns=names).to_csv(
            out / f"{mode}.csv"
        )
        for i, name in enumerate(names):
            v[mode + "_" + name] = z[:, i]
            for j, field in enumerate(fields):
                pair = (z[:, i], truth[:, j])
                rows.append(
                    [
                        mode,
                        name,
                        field,
                        np.corrcoef(*pair)[0, 1],
                        *interval(pair, v.block, True),
                    ]
                )
    table = pd.DataFrame(rows, columns=["mode", "axis", "indicator", "r", "lo", "hi"])
    table.to_csv(out / "validation.csv", index=False)
    v.to_parquet(out / "scores.parquet", index=False)
    return table, len(v)


def conditional(d, axes):
    from sklearn.preprocessing import SplineTransformer

    rows = []
    sf = d.bpt_sf & d.ha_ew_inner.gt(6) & d.balmer.between(2, 8)
    for key, subset in [
        ("strict", d),
        ("resolved", d[d.resolved_re_gt_psf.eq(True)]),
        ("active", d[sf]),
    ]:
        for var, hold in [
            ("ha_ew_outer", "ha_ew_inner"),
            ("dn4000_outer", "dn4000_inner"),
            ("mastar_metal", "mastar_age"),
            ("miles_metal", "miles_age"),
            ("mastar_age", "mastar_metal"),
            ("miles_age", "miles_metal"),
        ]:
            v = subset.dropna(subset=ctrl + [hold, var])
            y = rankdata(v[var]) / len(v)
            pred = np.empty((len(v), 3))
            for f in range(5):
                tr = v.fold.to_numpy() != f
                c = transform(v[ctrl + [hold]].to_numpy(), tr)
                base = (
                    SplineTransformer(n_knots=6, include_bias=False)
                    .fit(c[tr])
                    .transform(c)
                )
                x = transform(v[axes].to_numpy(), tr)
                for j, k in enumerate([0, 8, 12]):
                    a = np.c_[base, x[:, :k]]
                    pred[~tr, j] = Ridge(alpha=1).fit(a[tr], y[tr]).predict(a[~tr])
            loss = (pred - y[:, None]) ** 2 / y.var()
            for j in (0, 1):
                delta = loss[:, j] - loss[:, 2]
                rows.append(
                    [
                        key,
                        var,
                        hold,
                        len(v),
                        8 * j,
                        1 - loss[:, j].mean(),
                        1 - loss[:, 2].mean(),
                        delta.mean(),
                        *interval(delta, v.block),
                    ]
                )
    pd.DataFrame(
        rows,
        columns=[
            "sample",
            "target",
            "given",
            "n",
            "base_axes",
            "base",
            "full",
            "gain",
            "lo",
            "hi",
        ],
    ).to_csv(out / "conditional.csv", index=False)


def plot(table):
    fig, axs = plt.subplots(1, 2, figsize=(10, 5), layout="constrained")
    for ax, mode, title in zip(
        axs,
        ["original", "symmetric"],
        ["Predicted indicators", "After symmetric whitening"],
    ):
        a = (
            table[table["mode"] == mode]
            .pivot(index="indicator", columns="axis", values="r")
            .loc[
                targets
                + [
                    "mastar_age",
                    "mastar_metal",
                    "sigma",
                    "dn4000_inner",
                    "miles_age_grad",
                    "miles_metal_grad",
                ],
                names,
            ]
        )
        im = ax.imshow(a, cmap="RdBu_r", vmin=-0.8, vmax=0.8, aspect="auto")
        ax.set_xticks(range(5), names, rotation=25, ha="right")
        ax.set_yticks(range(len(a)), a.index)
        ax.set_title(title)
        for (i, j), x in np.ndenumerate(a.values):
            ax.text(
                j,
                i,
                f"{x:.2f}",
                ha="center",
                va="center",
                color="white" if abs(x) > 0.48 else "#172339",
            )
    fig.colorbar(im, ax=axs, label="Out-of-fold residual correlation")
    fig.savefig(out / "rotation.png", dpi=180)


if __name__ == "__main__":
    out.mkdir(exist_ok=True)
    p = src / "coordinates.parquet"
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    assert digest == json.loads((src / "audit.json").read_text())["sha256"][p.name]
    d = pd.read_parquet(p).query("strict == True").reset_index(drop=True)
    assert (
        len(d) == d.mangaid.nunique() == 2126
        and d.groupby("block").fold.nunique().max() == 1
    )
    axes = d.columns[-12:].tolist()
    assert axes[:4] == [f"common_{i}" for i in range(1, 5)]
    old = pd.read_csv(src / "increment.csv")
    fields = targets + sorted(set(old.indicator) - set(targets + ["mass"]))
    with threadpool_limits(limits=1):
        compression(d, axes, old)
        table, n = rotate(d, axes, fields)
        conditional(d, axes)
        plot(table)
    print(n)
