"""Record joint directional evidence without assigning a true stellar history."""

from importlib import import_module

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

stats = import_module("57_ff_results")
out = stats.out


def rings():
    d = pd.read_csv(out / "diagnostics.csv")
    matched = pd.read_csv(out / "psf_measurements.csv")
    d["joint"] = d.mangaid.isin(matched.mangaid)
    d["joint_flag"] = "unresolved_or_missing"
    d["both_dust_signs"] = ((d.delta_ring_bd < 0) & (d.delta_w3_nuv < 0)).where(d.joint)
    d["both_young_signs"] = ((d.delta_ew > 0) & (d.delta_nuv_w1 > 0)).where(d.joint)
    g = d[d.joint].copy()
    assert len(g) == 28 and (g.delta_ring_bd < 0).all()
    d.loc[g.index, "joint_flag"] = np.select(
        [
            (g.delta_w3_nuv < 0) & (g.delta_ew > 0) & (g.delta_nuv_w1 > 0),
            g.delta_w3_nuv < 0,
            (g.delta_ew > 0) & (g.delta_nuv_w1 > 0),
        ],
        ["both", "dust_only", "young_only"],
        default="neither",
    )
    d.to_csv(out / "cases_356.csv", index=False)
    records = []
    for label, sub in [
        ("joint", g),
        ("sf", g[g.sf]),
        ("bounded", g[g.ratio_outer.ge(2.86)]),
        ("strict", g[(g.delta_ring_bd.abs() > 0.03) & (g.delta_ew.abs() > 0.05)]),
    ]:
        for key, x in [
            ("lower_decrement", sub.delta_ring_bd < 0),
            ("lower_w3_nuv", sub.delta_w3_nuv < 0),
            ("higher_ew", sub.delta_ew > 0),
            ("higher_nuv_w1", sub.delta_nuv_w1 > 0),
            ("ew_miles_same", sub.delta_ew * sub.miles_equal > 0),
            ("ew_mastar_same", sub.delta_ew * sub.mastar_equal > 0),
        ]:
            records.append(
                [label, key, len(sub), x.sum(), *stats.estimate(x.values, sub.block)]
            )
    pd.DataFrame(
        records, columns=["sample", "indicator", "n", "count", "fraction", "lo", "hi"]
    ).to_csv(out / "joint_signs.csv", index=False)
    print(g.groupby(["both_dust_signs", "both_young_signs"]).size())


def paired():
    rows = []
    for prefix in ["", "expanded_"]:
        d = pd.read_csv(out / (prefix + "contrasts.csv"))
        for c in [0.03, 0.1, -1]:
            g = (d[d.true != 0] if c < 0 else d[d.true.abs() == c]).copy()
            for mode in ["free", "known"]:
                x = g["miles_" + mode] * g.true
                y = g["mastar_" + mode] * g.true
                g["accuracy_difference_" + mode] = (x > 0).astype(float) - (
                    y > 0
                ).astype(float)
                g["both_wrong_" + mode] = (x < 0) & (y < 0)
                g["both_correct_" + mode] = (x > 0) & (y > 0)
                g["either_zero_" + mode] = (x == 0) | (y == 0)
                g["flip_" + mode] = x * y < 0
            g["persists"] = g.flip_free & g.flip_known
            g["removed"] = g.flip_free & ~g.flip_known
            g["introduced"] = ~g.flip_free & g.flip_known
            cols = list(g.columns[len(d.columns) :])
            a = g.groupby(["mangaid", "block"])[cols].mean().reset_index()
            for key in cols:
                rows.append(
                    [
                        prefix or "reduced",
                        c,
                        key,
                        len(g),
                        g[key].sum(),
                        *stats.estimate(a[key].values, a.block),
                    ]
                )
    pd.DataFrame(rows, columns=["grid", "contrast", "metric", "n", "sum", "value", "lo", "hi"]).to_csv(
        out / "joint_mock.csv", index=False
    )


if __name__ == "__main__":
    with threadpool_limits(1):
        rings()
        paired()
