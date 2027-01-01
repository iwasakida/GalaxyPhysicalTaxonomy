"""Exploratory held-out predictions for the optical proxies, with common samples."""

from importlib import import_module

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

stats = import_module("57_ff_results")
out = stats.out


def predict(g, target, columns):
    x = np.column_stack([np.ones(len(g)), g[columns].values])
    y = g[target].to_numpy()
    pred = np.full(len(g), np.nan)
    for b in g.block.unique():
        hold = (g.block == b).to_numpy()
        beta = np.linalg.lstsq(x[~hold], y[~hold], rcond=None)[0]
        pred[hold] = x[hold] @ beta
    assert np.isfinite(pred).all()
    return pred


def main():
    d = pd.read_csv(out / "diagnostics.csv")
    d["log_ew"] = np.log10(d.ha_ew_inner.where(d.ha_ew_inner > 0))
    d["log_bd"] = np.log10(d.balmer.where(d.balmer > 0))
    features = ["NUV_r", "w3_nuv", "w3_w1"]
    rows = []
    predictions = []
    for group, subset in [
        ("common", d.sf),
        (
            "strict",
            d.sf
            & (d.nsa_nuv_sn >= 5)
            & (d.nuv_total_sn >= 5)
            & (d.w3_total_sn >= 5)
            & (d.w1_total_sn >= 5)
            & (d.nsa_r_sn >= 5),
        ),
    ]:
        g = d[subset].dropna(
            subset=features + ["log_bd", "log_ew", "mass", "z", "ba", "mw_nuv"]
        )
        for target, other in [("log_ew", "log_bd"), ("log_bd", "log_ew")]:
            base = ["mass", "z", "ba", "mw_nuv", other]
            tab = (
                g[["mangaid", "block", target]].copy().rename(columns={target: "truth"})
            )
            tab["sample"], tab["target"] = group, target
            for label, add in [
                ("base", []),
                ("nuv", ["NUV_r"]),
                ("w3_nuv", ["w3_nuv"]),
                ("w3_w1", ["w3_w1"]),
                ("all", features),
            ]:
                tab[label] = predict(g, target, base + add)
                err = (tab.truth - tab[label]).abs()
                gain = (tab.truth - tab.base).abs() - err
                gain_nuv = (tab.truth - tab.nuv).abs() - err if "nuv" in tab else None
                rows.append(
                    [
                        group,
                        len(g),
                        g.block.nunique(),
                        target,
                        label,
                        err.mean(),
                        *stats.estimate(gain.values, g.block),
                        *(
                            stats.estimate(gain_nuv.values, g.block)
                            if gain_nuv is not None
                            else [np.nan] * 3
                        ),
                    ]
                )
            predictions.append(tab)
    pd.concat(predictions).to_csv(out / "predictions.csv", index=False)
    cv = pd.DataFrame(
        rows,
        columns=[
            "sample",
            "n",
            "blocks",
            "target",
            "inputs",
            "mae",
            "gain",
            "lo",
            "hi",
            "gain_over_nuv",
            "lo_nuv",
            "hi_nuv",
        ],
    )
    cv.to_csv(out / "prediction_scores.csv", index=False)
    print(cv[cv["sample"] == "common"].round(4).to_string(index=False))
    checks = []
    for b in ["nuv", "fuv"]:
        valid = d[(d["nsa_" + b + "_sn"] >= 3) & (d[b + "_total_sn"] >= 3)]
        checks.append(
            [b, len(valid), spearmanr(valid["nsa_" + b], valid[b + "_total"]).statistic]
        )
    pd.DataFrame(checks, columns=["band", "n", "rho"]).to_csv(
        out / "uv_consistency.csv", index=False
    )
    # Repeat the annular tests on identical objects and then within SF galaxies.
    ys = ["delta_nuv_w1", "delta_w3_w1", "delta_w3_nuv"]
    u = d.dropna(subset=ys + ["delta_ew", "delta_ring_bd"])
    rows = []
    for sample, g in [("common", u), ("sf", u[u.sf])]:
        for y in ys:
            for x, c in [("delta_ew", "delta_ring_bd"), ("delta_ring_bd", "delta_ew")]:
                if len(g) >= 12:
                    rows.append(
                        [
                            sample,
                            len(g),
                            g.block.nunique(),
                            y,
                            x,
                            *stats.partial(g[[y, x, c]].values, g.block),
                        ]
                    )
    a = pd.DataFrame(
        rows, columns=["sample", "n", "blocks", "y", "x", "rho", "lo", "hi", "p"]
    )
    a.to_csv(out / "ring_checks.csv", index=False)
    print(a.round(3).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
