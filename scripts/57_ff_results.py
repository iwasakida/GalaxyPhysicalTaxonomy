"""Paired recovery, observational partial ranks and spatial checks."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from threadpoolctl import threadpool_limits

out = Path(__file__).resolve().parents[1] / "runs/scale-v1/ff_uv_ir"


def weights(block):
    _, j = np.unique(block, return_inverse=True)
    n = j.max() + 1
    return np.random.default_rng(982).multinomial(n, np.ones(n) / n, 2000)[:, j]


def estimate(x, block):
    w = weights(block)
    est = w @ x / w.sum(1)
    return np.mean(x), *np.quantile(est, [0.025, 0.975])


def recover(prefix=""):
    d = pd.read_csv(out / ("expanded.csv" if prefix else "paired.csv"))
    if prefix:
        idx = ["mangaid", "source", "true", "side"]
        retry = pd.read_csv(out / "retry.csv").set_index(idx)
        d = d.set_index(idx)
        assert (
            d.index.is_unique
            and retry.index.is_unique
            and retry.index.isin(d.index).all()
        )
        d.update(retry)
        d = d.reset_index()
        ref = pd.read_csv(out / "full.csv").set_index(idx)
        left = d.set_index(idx).loc[ref.index]
        assert len(left) == 712
        print("Max difference vs pilot", (left - ref).abs().max().max())
        d.to_csv(out / "expanded_final.csv", index=False)
    assert len(d) == 7120 and d.mangaid.nunique() == 356 and d.notna().all().all()
    keys = ["mangaid", "block", "source", "true"]
    assert (
        not d.duplicated(keys + ["side"]).any()
        and (d.groupby("mangaid").size() == 20).all()
    )
    cols = [a + "_" + b for a in ["miles", "mastar"] for b in ["free", "known"]]
    assert d[cols].min().min() >= 0 and d[cols].max().max() <= 1.000001
    delta = (
        d.query("side=='outer'").set_index(keys)[cols]
        - d.query("side=='inner'").set_index(keys)[cols]
    ).reset_index()
    assert len(delta) == 3560 and delta.notna().all().all()
    delta.to_csv(out / (prefix + "contrasts.csv"), index=False)
    rows = []
    for source in ["both", "fsps", "galaxev"]:
        sub = delta if source == "both" else delta[delta.source == source]
        for c in [0, 0.03, 0.1, -1]:
            g = (sub[sub.true.abs() == c] if c >= 0 else sub[sub.true != 0]).copy()
            for fit in ["free", "known"]:
                a, b = g["miles_" + fit], g["mastar_" + fit]
                g["opposite_" + fit] = a * b < 0
                for name, x in zip(["miles", "mastar"], [a, b]):
                    g[name + "_mae_" + fit] = abs(x - g.true)
                    g[name + "_bias_" + fit] = x - g.true
                    if c != 0:
                        g[name + "_correct_" + fit] = x * g.true > 0
                        g[name + "_tie_" + fit] = x == 0
                    else:
                        g[name + "_false_" + fit] = x.abs() > 0.03
            for key in list(g):
                if key.endswith("_free") and key not in cols:
                    g[key[:-4] + "change"] = g[key[:-4] + "known"].astype(float) - g[
                        key
                    ].astype(float)
            u = g.groupby(["mangaid", "block"]).mean(numeric_only=True).reset_index()
            for key in u:
                if key not in keys + cols:
                    rows.append(
                        [source, c, key, len(g), *estimate(u[key].values, u.block)]
                    )
    pd.DataFrame(
        rows,
        columns=[
            "source",
            "abs_true_minus1_pooled",
            "metric",
            "pairs",
            "mean",
            "lo",
            "hi",
        ],
    ).to_csv(out / (prefix + "metrics.csv"), index=False)
    for model in ("miles", "mastar"):
        x = d[model + "_ebv"] - d.ebv
        print(model, "E bias,MAE", x.mean(), abs(x).mean())
    return delta


def partial(x, block):
    # Resample block totals of cross-products, refitting controls on fixed ranks.
    x = rankdata(x, axis=0) / len(x)
    w = np.vstack([np.ones(len(x)), weights(block)])
    w = w / w.sum(1)[:, None]
    mu = w @ x
    cov = (w @ np.einsum("ij,ik->ijk", x, x).reshape(len(x), -1)).reshape(
        len(w), x.shape[1], -1
    ) - mu[:, :, None] * mu[:, None, :]
    prec = np.linalg.pinv(cov, hermitian=True)
    rho = -prec[:, 0, 1] / np.sqrt(prec[:, 0, 0] * prec[:, 1, 1])
    return (
        rho[0],
        *np.quantile(rho[1:], [0.025, 0.975]),
        2 * norm.sf(abs(rho[0]) / rho[1:].std(ddof=1)),
    )


def ratio(d, a, b, cut):
    ok = (d[a + "_sn"] >= cut) & (d[b + "_sn"] >= cut)
    return np.log10(d[a].where(ok) / d[b].where(ok))


def observe():
    d = pd.read_csv(out / "photometry.csv")
    rows = []
    for cut in [5, 3]:
        d["NUV_r"] = -2.5 * ratio(d, "nsa_nuv", "nsa_r", cut)
        d["FUV_NUV"] = -2.5 * ratio(d, "nsa_fuv", "nsa_nuv", cut)
        for band in ["w3", "w4"]:
            for den in ["w1", "nuv"]:
                d[band + "_" + den] = ratio(d, band + "_total", den + "_total", cut)
        for sample, mask in [
            ("sf", d.sf),
            ("all", d.mass.notna()),
            ("foreground", d.sf),
            (
                "matched",
                d.sf & d[["NUV_r", "FUV_NUV", "w3_w1", "w3_nuv"]].notna().all(axis=1),
            ),
        ]:
            for y in ["NUV_r", "FUV_NUV", "w3_w1", "w3_nuv", "w4_w1", "w4_nuv"]:
                for x, other in [("ha_ew_inner", "balmer"), ("balmer", "ha_ew_inner")]:
                    cols = [y, x, other, "mass", "z", "ba"] + (
                        ["mw_nuv"] if sample == "foreground" else []
                    )
                    g = d[mask].dropna(subset=cols)
                    if len(g) > 15:
                        rows.append(
                            [
                                sample,
                                cut,
                                y,
                                x,
                                len(g),
                                g.block.nunique(),
                                *partial(g[cols].values, g.block),
                            ]
                        )
    scores = pd.DataFrame(
        rows,
        columns=[
            "sample",
            "sn",
            "indicator",
            "predictor",
            "n",
            "blocks",
            "rho",
            "lo",
            "hi",
            "p",
        ],
    )
    main = scores.query(
        "sample=='sf' and sn==3 and indicator not in ['w4_w1','w4_nuv']"
    ).sort_values("p")
    assert len(main) == 8
    scores.loc[main.index, "holm"] = np.minimum(
        1, np.maximum.accumulate(main.p.values * np.arange(8, 0, -1))
    )
    scores.to_csv(out / "partial.csv", index=False)
    print(scores.loc[main.index].round(4).to_string(index=False))
    spatial = []
    for a, b in [("nuv", "w1"), ("w3", "w1"), ("w3", "nuv")]:
        key = "delta_" + a + "_" + b
        d[key] = ratio(d, a + "_outer", b + "_outer", 3) - ratio(
            d, a + "_inner", b + "_inner", 3
        )
        g = d.dropna(subset=[key])
        if len(g) >= 5:
            for label, x in [
                ("positive", g[key] > 0),
                ("mean", g[key]),
                ("same_Ha", g[key] * g.ha_ew_delta > 0),
                ("same_MILES", g[key] * g.miles_equal > 0),
            ]:
                spatial.append([key, label, len(g), *estimate(x.values, g.block)])
    pd.DataFrame(
        spatial, columns=["contrast", "metric", "n", "value", "lo", "hi"]
    ).to_csv(out / "spatial.csv", index=False)
    d.to_csv(out / "review_356.csv", index=False)


if __name__ == "__main__":
    with threadpool_limits(1):
        observe()
        recover()
        recover("expanded_")
