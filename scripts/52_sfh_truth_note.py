"""Cross-check sign stability and render a page at final size."""

from importlib import import_module

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

f = import_module("48_sfh_forward")
out = f.out


def cases():
    c = pd.read_csv(out / "cases_356.csv").set_index("mangaid")
    v = pd.read_csv(out / "swap_individual.csv").query("all_fixed_flip and valid_swap")
    w = v.pivot(
        index="mangaid", columns=["model", "library"], values=["native", "flat", "swap"]
    )
    w = w.sort_index(axis=1)
    ok = w.notna().all(axis=1)
    for model in f.models:
        for case in ["native", "flat", "swap"]:
            c[model + "_" + case] = w[(case, model)].mean(axis=1).where(ok)
        c[model + "_native_best"] = (c[model + "_native"] < c[model + "_swap"]) & (
            c[model + "_native"] < c[model + "_flat"]
        )
    c["suitable"] = c.primary & c.miles_flat.notna() & c.mastar_flat.notna()
    c["status"] = np.select(
        [
            ~c.primary,
            ~c.suitable,
            c.miles_native_best & c.mastar_native_best,
            c.miles_native_best,
            c.mastar_native_best,
        ],
        ["image_cut", "missing_component", "both", "miles_only", "mastar_only"],
        default="neither",
    )
    c.to_csv(out / "review_356.csv")
    print(c.status.value_counts())
    print(c.groupby("status")[["four_in", "four_out"]].sum())
    # Sensitivity to paired mass-sign reversals and selection by current activity.
    t = c.join(
        pd.read_parquet(out / "imaging.parquet").set_index("mangaid")[
            ["block", "sf", "ha_ew_inner", "ha_ew_outer"]
        ]
    )
    rows = []
    for key, mask in [
        ("all", t.primary),
        ("opposite_mass", t.primary & ((t.miles_mass * t.mastar_mass) < 0)),
        ("active", t.primary & t.sf),
        ("weak_lines", t.primary & t.ha_ew_inner.lt(6) & t.ha_ew_outer.lt(6)),
        ("other", t.primary & ~t.sf),
    ]:
        for col in ["native_diff", "calibrated_diff"]:
            vals = t.loc[mask, col].to_numpy()
            rows.append(
                [
                    key,
                    col,
                    len(vals),
                    vals.mean(),
                    *f.io.prev.interval(vals, t.loc[mask, "block"]),
                ]
            )
    tab = pd.DataFrame(rows, columns=["group", "metric", "n", "difference", "lo", "hi"])
    tab.to_csv(out / "subgroups.csv", index=False)
    print(tab.round(4).to_string(index=False))


def plot():
    s = pd.read_csv(out / "mock_summary.csv").query('metric=="flip" and size>0')
    t = pd.read_csv(out / "sensitivity.csv")
    tables = [
        t[t.loss.eq("native") & t.group.isin(["primary", "north", "south"])],
        t[t.group.eq("primary") & t.loss.isin(["gr", "rz", "calibrated"])],
    ]
    data = pd.concat(tables)
    assert data.group.tolist() == [
        "primary",
        "north",
        "south",
        "primary",
        "primary",
        "primary",
    ]
    np.testing.assert_allclose(data.mastar - data.miles, data["mean"])
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "font.size": 9,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "text.color": "#122c3d",
        }
    )
    fig = plt.figure(figsize=(7.45, 5.65))
    fig.text(
        0.04,
        0.935,
        "Testing radial star formation histories in 356 galaxies",
        fontsize=14,
        weight="bold",
    )
    fig.text(
        0.04,
        0.875,
        "Known-input spectral simulations and an independent test with Legacy Surveys DR9 imaging",
        fontsize=10,
    )
    ax = fig.add_axes([0.162, 0.415, 0.279, 0.32])
    bx = fig.add_axes([0.656, 0.415, 0.305, 0.32])
    for i, (size, label, color, symbol) in enumerate(
        [(0.03, "3 pp", "#00648b", "o"), (0.1, "10 pp", "#b54820", "s")]
    ):
        a = (
            s[s["size"] == size]
            .set_index("case")
            .loc[["no_noise", "high_sn", "noise", "dust_error"]]
        )
        ax.errorbar(
            100 * a.value,
            np.arange(4) + (i - 0.5) * 0.32,
            xerr=100 * np.array([a.value - a.lo, a.hi - a.value]),
            fmt=symbol,
            label=label,
            color=color,
            ms=4,
            capsize=2,
        )
    ax.set_ylim(3.55, -0.55)
    ax.set_xlim(0, 42)
    ax.set_yticks(range(4), ["No noise", "3× S/N", "Local S/N", "Dust error"])
    ax.set_xlabel("Opposite recovered signs (%)")
    ax.set_title("A   Mock spectra", weight="bold", loc="left", pad=11, fontsize=10)
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="center",
        bbox_to_anchor=(0.35, 0.804),
        frameon=False,
        ncol=2,
        fontsize=8,
    )
    bx.errorbar(
        data["mean"],
        np.arange(6),
        xerr=[data["mean"] - data.lo, data.hi - data["mean"]],
        fmt="D",
        color="#00648b",
        ms=4,
        capsize=2,
    )
    bx.set_yticks(
        range(6),
        ["Both colours", "North", "South", "g − r only", "r − z only", "Calibrated"],
    )
    bx.set_ylim(5.55, -0.55)
    bx.axvline(0, ls="--", color=".45", lw=0.85)
    bx.set_title(
        "B   Observed colour gradients", loc="left", weight="bold", fontsize=10, pad=11
    )
    bx.set_xlabel("MAE difference (mag)")
    for panel in (ax, bx):
        panel.tick_params(labelsize=8)
        panel.grid(axis="y", color=".92")
    lines = [
        "Fig. 1. Recovery of recent stellar mass contrasts and prediction of outer minus inner colours.",
        "A compares two template fits to the same synthetic spectrum pair. The true contrast for ages",
        "above 0.1 and up to 1 Gyr is ±3 or ±10 percentage points (pp). Dust error includes noise at local S/N.",
        "B compares mean absolute errors (MaStar history minus MILES history) in 313 resolved galaxies with",
        "complete annuli. North and south contain 158 and 155 galaxies. Calibration uses separate control galaxies.",
        "Bars show 95% intervals from 2,000 sky and group block resamples. Lower colour error does not prove",
        "that the fitted history is correct. The simulation uses FSPS and GALAXEV with non-negative least squares.",
    ]
    for i, line in enumerate(lines):
        fig.text(
            0.04,
            0.262 - i * 0.033,
            line,
            fontsize=8.4,
            weight="bold" if not i else "normal",
        )
    fig.savefig(out / "note.pdf")
    fig.savefig(out / "summary.png", dpi=200)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        cases()
        plot()
