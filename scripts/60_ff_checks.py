"""Check the search and quantify sensitivity to templates and resolution."""

from importlib import import_module

import numpy as np
import pandas as pd
from astropy.io import fits
from threadpoolctl import threadpool_limits

stats = import_module("57_ff_results")
out = stats.out


def validate():
    keys = ["mangaid", "source", "true", "side"]

    def read(name):
        frame = pd.read_csv(out / (name + ".csv")).set_index(keys)
        assert frame.index.is_unique
        return frame

    full, small, ref, ctr = (
        read("full"),
        read("check"),
        read("reference"),
        pd.read_csv(out / "control.csv"),
    )
    assert len(full) == len(small) == 712 and len(ref) == 6 and len(ctr) == 2848
    baseline = read("paired").loc[small.index]
    for x, y in [(small, baseline), (ref, full.loc[ref.index])]:
        np.testing.assert_allclose(x, y, atol=1e-10, rtol=0)
        print(len(x), "spectra max abs difference", np.abs(x - y).max().max())
    rows = []
    for label, tab in [
        ("small", baseline.reset_index()),
        ("full", full.reset_index()),
        ("control", ctr[ctr.factor == 1]),
        ("control3", ctr[ctr.factor == 3]),
    ]:
        idx = ["mangaid", "block", "source", "true"]
        a = tab.set_index(idx + ["side"])
        assert a.index.is_unique
        d = (a.xs("outer", level="side") - a.xs("inner", level="side")).reset_index()
        for n, g in d.groupby("source") if "control" in label else [("both", d)]:
            for mode in ["free", "known"]:
                t = g[g.true != 0]
                for model in ["miles", "mastar"]:
                    x = t[model + "_" + mode]
                    for measure, score in [
                        ("correct", x * t.true > 0),
                        ("mae", abs(x - t.true)),
                    ]:
                        rows.append(
                            [
                                label,
                                n,
                                mode,
                                model,
                                measure,
                                len(t),
                                *stats.estimate(score.values, t.block),
                            ]
                        )
                rows.append(
                    [
                        label,
                        n,
                        mode,
                        "both",
                        "opposite",
                        len(t),
                        *stats.estimate(
                            (t["miles_" + mode] * t["mastar_" + mode] < 0).values,
                            t.block,
                        ),
                    ]
                )
    pd.DataFrame(
        rows,
        columns=["grid", "source", "mode", "model", "measure", "n", "mean", "lo", "hi"],
    ).to_csv(out / "sensitivity.csv", index=False)


def radial():
    d = pd.read_csv(out / "review_356.csv")
    with fits.open(out.parents[2] / "data/raw/dapall-v3_1_1-3.1.0.fits") as f:
        t = f["HYB10-MILESHC-MASTARSSP"].data
        idx = pd.Index(t["PLATEIFU"].astype(str)).get_indexer(d.plateifu)
        assert (idx >= 0).all()
        channels = [
            next(
                int(k[3:]) - 1
                for k, v in f[0].header.items()
                if k.startswith("ELG") and v == key
            )
            for key in ["Ha-6564", "Hb-4862"]
        ]
        inner = t["EMLINE_GFLUX_1RE"][idx][:, channels].astype(float)
        total = t["EMLINE_GFLUX_TOT"][idx][:, channels].astype(float)
        exterior = total - inner
        np.testing.assert_allclose(inner[:, 0] / inner[:, 1], d.balmer)
        d["balmer_outside"] = np.where(
            (exterior > 0).all(axis=1), exterior[:, 0] / exterior[:, 1], np.nan
        )
    rings = pd.read_csv(out / "balmer.csv")
    d = d.merge(
        rings[["plateifu", "ratio_inner", "ratio_outer"]], how="left", validate="1:1"
    )
    d["delta_ew"] = np.log10(
        d.ha_ew_outer.where(d.ha_ew_outer > 0) / d.ha_ew_inner.where(d.ha_ew_inner > 0)
    )
    d["delta_bd"] = np.log10(
        d.balmer_outside.where(d.balmer_outside.between(2, 8))
        / d.balmer.where(d.balmer.between(2, 8))
    )
    d["delta_ring_bd"] = np.log10(
        d.ratio_outer.where(d.ratio_outer.between(2, 8))
        / d.ratio_inner.where(d.ratio_inner.between(2, 8))
    ).where(d.effective_radius_arcsec >= 8)
    d["usable"] = (
        d.sf & d.primary & d.delta_bd.notna() & d.delta_ew.notna() & d.ha_ew_outer.gt(6)
    )
    d["diagnostic"] = np.select(
        [
            d.usable & (d.delta_ew > 0) & (d.delta_bd < 0),
            d.usable & (d.delta_ew > 0),
            d.usable & (d.delta_bd < 0),
            d.usable,
        ],
        ["higher_EW_lower_BD", "higher_EW_only", "lower_BD_only", "neither"],
        default="insufficient",
    )
    d.to_csv(out / "diagnostics.csv", index=False)
    rows = []
    for scope, mask in [
        ("usable", d.usable),
        (
            "bounded",
            d.usable & d.balmer.between(2.86, 6) & d.balmer_outside.between(2.86, 6),
        ),
        ("resolved", d.effective_radius_arcsec >= 8),
    ]:
        dust = "delta_bd" if scope != "resolved" else "delta_ring_bd"
        for y in [
            "raw_gr",
            "delta_nuv_w1",
            "delta_w3_w1",
            "delta_w3_nuv",
            "miles_equal",
            "mastar_equal",
        ]:
            for x, other in [("delta_ew", dust), (dust, "delta_ew")]:
                cols = [y, x, other] + (
                    ["mass", "z", "ba"] if scope != "resolved" else []
                )
                g = d[mask].dropna(subset=cols)
                if len(g) >= 15:
                    rows.append(
                        [scope, y, x, len(g), *stats.partial(g[cols].values, g.block)]
                    )
    pd.DataFrame(
        rows, columns=["scope", "response", "predictor", "n", "rho", "lo", "hi", "p"]
    ).to_csv(out / "radial.csv", index=False)
    print(d.query("usable and raw_gr<0").diagnostic.value_counts())


if __name__ == "__main__":
    with threadpool_limits(1):
        radial()
        validate()
