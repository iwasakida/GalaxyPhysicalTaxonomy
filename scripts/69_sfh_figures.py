"""Draw figures from verified model pairs, controlled injections and photometry."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
out = root / "runs/scale-v1/sfh_controls"
dest = root / "paper/radial-histories/figures"
plt.rcParams.update(
    {
        "font.size": 8.1,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "axes.labelsize": 8.4,
        "axes.titlesize": 9,
        "axes.titleweight": "bold",
    }
)
blue = "#135a81"
orange = "#b84816"
grey = "#606673"


def save(fig, name):
    fig.savefig(dest / (name + ".pdf"))
    fig.savefig(dest / (name + ".png"), dpi=200)
    plt.close(fig)


def bars(ax, g, y, c=blue, marker="o", label=None, scale=100):
    ax.errorbar(
        g["mean"] * scale,
        y,
        xerr=np.array([g["mean"] - g.lo, g.hi - g["mean"]]) * scale,
        fmt=marker,
        ms=4.2,
        color=c,
        elinewidth=1.15,
        capsize=2,
        label=label,
    )


def observed():
    d = pd.read_csv(out.parent / "sfh_models/recent_by_galaxy.csv")
    t = pd.read_csv(out / "observed.csv").set_index("setting")
    assert len(d) == 1930
    fig = plt.figure(figsize=(6.55, 2.7))
    a = fig.add_axes([0.103, 0.20, 0.31, 0.68])
    b = fig.add_axes([0.622, 0.20, 0.35, 0.68])
    x, y = 100 * d.miles_equal, 100 * d.mastar_equal
    a.axhline(0, lw=0.7, color=grey)
    a.axvline(0, lw=0.7, color=grey)
    a.plot([-100, 100], [-100, 100], ls=":", lw=0.7, color=grey)
    for mask, c, m in [(x * y >= 0, blue, "o"), (x * y < 0, orange, "x")]:
        a.scatter(x[mask], y[mask], c=c, marker=m, alpha=0.53, s=5, linewidth=0.45)
    lim = np.ceil(max(x.abs().max(), y.abs().max()) / 10) * 10
    a.set(
        xlim=(-lim, lim),
        ylim=(-lim, lim),
        xlabel="MILES contrast (pp)",
        ylabel="MaStar contrast (pp)",
    )
    a.set_title("A   Equal bin weights", loc="left")
    for j, (model, m, c) in enumerate([("miles", "o", blue), ("mastar", "s", orange)]):
        g = t.loc[[model + "_" + w for w in ["equal", "area", "mass"]]]
        bars(b, g, np.arange(3) + 0.14 * (2 * j - 1), c, m, ["MILES", "MaStar"][j])
    b.axvline(50, lw=0.7, color=grey, ls="--")
    b.set_yticks(range(3), ["Equal", "Area", "Mass"])
    b.set(ylim=(2.5, -0.85), xlim=(45, 93), xlabel="Positive contrast (%)")
    b.set_title("B   Outer excess by weight", loc="left")
    b.legend(
        ncol=2,
        frameon=False,
        loc="upper right",
        handletextpad=0.12,
        columnspacing=0.6,
        fontsize=7.6,
    )
    save(fig, "catalogue")


def recovery():
    t = pd.read_csv(out / "scores.csv")
    fig = plt.figure(figsize=(6.55, 2.78))
    a = fig.add_axes([0.22, 0.20, 0.316, 0.67])
    b = fig.add_axes([0.648, 0.20, 0.316, 0.67])
    for panel, v, title in [(a, -1, "A   Correct sign"), (b, 0, "B   False excess")]:
        for j, (group, c, m) in enumerate(
            [("agreement", blue, "o"), ("reversal", orange, "s")]
        ):
            g = (
                t[(t.group == group) & (t.absolute == v)]
                .set_index("method")
                .loc[
                    [
                        "self",
                        "cross",
                        "miles_free",
                        "mastar_free",
                        "miles_known",
                        "mastar_known",
                    ]
                ]
            )
            bars(panel, g, np.arange(6) + 0.14 * (2 * j - 1), c, m, group.capitalize())
        panel.set(xlim=(-2, 102), ylim=(5.55, -0.55), xlabel="Mock pairs (%)")
        panel.set_yticks(
            range(6),
            [
                "Matched GLS",
                "Crossed GLS",
                "MILES fitted",
                "MaStar fitted",
                "MILES input",
                "MaStar input",
            ]
            if panel == a
            else [""] * 6,
        )
        panel.set_title(title, loc="left")
        panel.grid(axis="y", color=".91")
    fig.legend(
        *a.get_legend_handles_labels(),
        ncol=2,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.60, 1.035),
    )
    save(fig, "controls")


def tracers():
    d = pd.read_csv(out.parent / "ff_uv_ir/ring_checks.csv").query("sample=='common'")
    assert d.n.eq(28).all()
    u = pd.read_csv(out.parent / "ff_uv_ir/cases_356.csv").query("joint")
    fig = plt.figure(figsize=(6.55, 2.65))
    a = fig.add_axes([0.102, 0.215, 0.313, 0.63])
    b = fig.add_axes([0.626, 0.215, 0.34, 0.63])
    for k, c, m in [(True, blue, "o"), (False, orange, "x")]:
        g = u[(u.delta_ew > 0) == k]
        a.scatter(
            g.delta_ring_bd,
            g.delta_w3_nuv,
            c=c,
            marker=m,
            s=18,
            label="EW rises" if k else "EW falls",
        )
    a.axhline(0, ls="--", color=grey, lw=0.8)
    a.set(xlabel="Δ log (Hα/Hβ)", ylabel="Δ log (W3/NUV)")
    a.set_title("A   Annular differences", loc="left", pad=19)
    for j, (x, c, m, l) in enumerate(
        [("delta_ew", blue, "o", "Hα EW"), ("delta_ring_bd", orange, "s", "Hα/Hβ")]
    ):
        g = (
            d[d.x == x]
            .set_index("y")
            .loc[["delta_nuv_w1", "delta_w3_w1", "delta_w3_nuv"]]
            .rename(columns={"rho": "mean"})
        )
        bars(b, g, np.arange(3) + 0.14 * (2 * j - 1), c, m, l, 1)
    b.set_yticks(range(3), ["NUV/W1", "W3/W1", "W3/NUV"])
    b.set(xlim=(-1, 1), ylim=(2.5, -0.5), xlabel="Partial rank correlation")
    b.set_title("B   Conditional associations", loc="left", pad=19)
    b.axvline(0, ls="--", color=grey, lw=0.8)
    for panel in [a, b]:
        panel.legend(
            ncol=2,
            frameon=False,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.985),
            columnspacing=0.55,
            handletextpad=0.05,
            fontsize=7.5,
        )
    save(fig, "tracers")


if __name__ == "__main__":
    observed()
    recovery()
    tracers()
