"""Block-paired simulation diagnostics and held-out, footprint-specific photometry checks."""

from importlib import import_module

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

f = import_module("48_sfh_forward")
out = f.out
interval = f.io.prev.interval


def mock(v):
    d = pd.read_parquet(out / "recoveries.parquet")
    d["matched"] = np.where(d.source == "fsps", d.fsps, d.galaxev)
    d["cross"] = np.where(d.source == "galaxev", d.fsps, d.galaxev)
    d["size"] = d.true.abs()
    d["flip"] = (
        (d.fsps * d.galaxev < 0) & (d.fsps.abs() > 1e-6) & (d.galaxev.abs() > 1e-6)
    ).astype(float)
    for key in ["matched", "cross"]:
        d[key + "_mae"] = (d[key] - d.true).abs()
        d[key + "_correct"] = np.where(
            d.true == 0, np.nan, (d[key] * np.sign(d.true) > 1e-6).astype(float)
        )
        d[key + "_spurious"] = np.where(
            d.true == 0, (d[key].abs() > 0.03).astype(float), np.nan
        )
    assert d.query("case=='no_noise'").matched_mae.max() < 1e-6
    cols = ["flip"] + [
        k + "_" + a
        for k in ["matched", "cross"]
        for a in ["mae", "correct", "spurious"]
    ]
    t = d.groupby(["case", "size", "mangaid"])[cols].mean().reset_index()
    t.to_csv(out / "mock_by_galaxy.csv", index=False)
    rows = []
    for (case, size), g in t.groupby(["case", "size"]):
        block = v.loc[g.mangaid, "block"].to_numpy()
        assert len(g) == 356
        for k in cols:
            if g[k].notna().all():
                rows.append(
                    [case, size, k, g[k].mean(), *interval(g[k].to_numpy(), block)]
                )
    pd.DataFrame(rows, columns=["case", "size", "metric", "value", "lo", "hi"]).to_csv(
        out / "mock_summary.csv", index=False
    )
    d.groupby(["source", "case", "true"])[cols].mean().to_csv(
        out / "mock_by_source.csv"
    )


def observations(v):
    t = (
        pd.read_parquet(out / "predicted_colours.parquet")
        .query("case=='native'")
        .copy()
    )
    t["fold"] = v.loc[t.mangaid, "fold"].to_numpy()
    controls = t.primary & t.six_sign.ne("mixed_or_tied")
    for k in ["gr", "rz"]:
        t["err_" + k] = t[k] - t["raw_" + k]
        for fold in range(5):
            bias = (
                t[controls & t.fold.ne(fold)]
                .groupby(["synthesis", "history", "north"])["err_" + k]
                .median()
            )
            select = t.fold.eq(fold)
            keys = pd.MultiIndex.from_frame(
                t.loc[select, ["synthesis", "history", "north"]]
            )
            t.loc[select, "corr_" + k] = (
                t.loc[select, "err_" + k].to_numpy() - bias.reindex(keys).to_numpy()
            )
    rows = []
    for spec, values in [
        ("native", (abs(t.err_gr) + abs(t.err_rz)) / 2),
        ("gr", abs(t.err_gr)),
        ("rz", abs(t.err_rz)),
        ("capped", ((abs(t.err_gr) + abs(t.err_rz)) / 2).clip(upper=0.15)),
        ("calibrated", (abs(t.corr_gr) + abs(t.corr_rz)) / 2),
    ]:
        t["loss"] = values
        u = t.pivot_table(index="mangaid", columns="history", values="loss").join(
            v[
                [
                    "primary",
                    "all_fixed_flip",
                    "block",
                    "north",
                    "six_sign",
                    "ba",
                    "quality_cut",
                ]
            ]
        )
        if spec in ["native", "calibrated"]:
            v[spec + "_diff"] = u.mastar - u.miles
        for label, mask in [
            ("primary", u.primary),
            ("north", u.primary & u.north),
            ("south", u.primary & ~u.north),
            ("quality", u.primary & u.quality_cut),
            ("face_on", u.primary & u.ba.gt(0.65)),
        ]:
            x = u[mask & u.all_fixed_flip]
            diff = (x.mastar - x.miles).to_numpy()
            rows.append(
                [
                    spec,
                    label,
                    len(x),
                    x.miles.mean(),
                    x.mastar.mean(),
                    diff.mean(),
                    *interval(diff, x.block),
                    np.median(diff),
                    (diff > 0).mean(),
                    *interval((diff > 0).astype(float), x.block),
                ]
            )
    pd.DataFrame(
        rows,
        columns=[
            "loss",
            "group",
            "n",
            "miles",
            "mastar",
            "mean",
            "lo",
            "hi",
            "median",
            "miles_closer",
            "win_lo",
            "win_hi",
        ],
    ).to_csv(out / "sensitivity.csv", index=False)
    # Negative colour and Dn4000 contrasts, or positive HδA, are separate observables.
    v["blue_gr"] = v.raw_gr < 0
    v["blue_rz"] = v.raw_rz < 0
    v["low_dn"] = v.dn4000_delta < 0
    v["high_hd"] = v.hdelta_a_delta > 0
    v["four_out"] = v.blue_gr & v.blue_rz & v.low_dn & v.high_hd
    v["four_in"] = (
        (v.raw_gr > 0) & (v.raw_rz > 0) & (v.dn4000_delta > 0) & (v.hdelta_a_delta < 0)
    )
    runs = []
    for cohort, mask in [
        ("reverse", v.all_fixed_flip),
        ("reverse_miles_outer", v.all_fixed_flip & v.miles_equal.gt(0)),
        ("reverse_mastar_outer", v.all_fixed_flip & v.mastar_equal.gt(0)),
        ("agree_outer", v.six_sign.eq("outer")),
        ("agree_inner", v.six_sign.eq("inner")),
    ]:
        x = v[mask & v.primary]
        for k in ["blue_gr", "blue_rz", "low_dn", "high_hd", "four_out", "four_in"]:
            runs.append(
                [
                    cohort,
                    k,
                    len(x),
                    x[k].sum(),
                    x[k].mean(),
                    *interval(x[k].to_numpy(float), x.block),
                ]
            )
    pd.DataFrame(
        runs, columns=["group", "feature", "n", "count", "fraction", "lo", "hi"]
    ).to_csv(out / "observed_signs.csv", index=False)
    x = v[v.all_fixed_flip].copy()
    mock = (
        pd.read_csv(out / "mock_by_galaxy.csv")
        .query("case=='noise' and size==0.03")
        .set_index("mangaid")
    )
    x["mock_flip_3pp"] = mock.flip
    x["mock_cross_correct_3pp"] = mock.cross_correct
    cols = [
        "plateifu",
        "primary",
        "full",
        "north",
        "raw_gr",
        "raw_rz",
        "dn4000_delta",
        "hdelta_a_delta",
        "ha_ew_delta",
        "four_out",
        "four_in",
        "miles_equal",
        "mastar_equal",
        "miles_mass",
        "mastar_mass",
        "native_diff",
        "calibrated_diff",
        "mock_flip_3pp",
        "mock_cross_correct_3pp",
    ]
    x[cols].to_csv(out / "cases_356.csv")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        data = pd.read_parquet(out / "imaging.parquet").set_index("mangaid")
        mock(data)
        observations(data)
