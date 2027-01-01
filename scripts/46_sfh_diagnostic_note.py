"""Render the diagnostic note from the checked cohort rates and held-out predictions."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

out = Path(__file__).resolve().parents[1] / "runs/scale-v1/sfh_disagreement"
r = pd.read_csv(out / "rates.csv").set_index(["flag", "value"])
p = pd.read_csv(out / "performance.csv").query("sample=='complete'").set_index("method")
o = pd.read_csv(out / "oof.csv")
assert len(o) == 1915
plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "font.size": 9,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "text.color": "#132e42",
    }
)
fig = plt.figure(figsize=(7.45, 5.45))
fig.text(
    0.04,
    0.935,
    "When do stellar population models disagree?",
    fontsize=15,
    weight="bold",
)
fig.text(
    0.04,
    0.878,
    "MaNGA   /   1,930 galaxies   /   Outer minus inner mass fraction at stellar ages of 0.1–1 Gyr",
    fontsize=9.4,
)
ax = fig.add_axes([0.21, 0.425, 0.235, 0.329])
bx = fig.add_axes([0.675, 0.425, 0.29, 0.329])
for i, (k, label) in enumerate(
    [("sf", "Star-forming"), ("quality_cut", "Quality cut")]
):
    for j in (0, 1):
        a = r.loc[k, bool(1 - j)]
        assert np.isclose(a.mixed / a.n, a.fraction)
        ax.errorbar(
            a.fraction * 100,
            i * 2 + j,
            xerr=[[100 * (a.fraction - a.lo)], [100 * (a.hi - a.fraction)]],
            fmt="o" if j == 0 else "s",
            color="#075a85" if j == 0 else "#bc4e18",
            capsize=2,
        )
ax.set_yticks(
    range(4), ["Star-forming (766)", "Other (1,164)", "Pass (775)", "Other (1,155)"]
)
ax.set_ylim(3.5, -0.5)
ax.axvline(100 * 768 / 1930, ls="--", color=".5", lw=0.9)
ax.set_xlabel("Disagreement (%)")
ax.set_title("A   Observed rates", loc="left", fontweight="bold", fontsize=10, pad=11)
for i, k in enumerate(
    ["omit_all_age", "omit_lines", "omit_all_metal", "omit_all_dust", "omit_quality"]
):
    a = p.loc[k]
    np.testing.assert_allclose(
        ((o[k] - o.mixed) ** 2 - (o.full - o.mixed) ** 2).mean(), a.improvement
    )
    bx.errorbar(
        a.improvement,
        i,
        xerr=[[a.improvement - a.lo], [a.hi - a.improvement]],
        fmt="D",
        color="#075a85",
        capsize=2,
    )
bx.axvline(0, ls="--", color=".5", lw=0.9)
bx.set_ylim(4.5, -0.5)
bx.set_yticks(
    range(5), ["Age", "Spectral indices", "Metallicity", "Reddening", "Quality"]
)
bx.set_xlabel("Brier score reduction")
bx.set_title(
    "B   Predictive contribution", loc="left", fontweight="bold", fontsize=10, pad=11
)
for panel in (ax, bx):
    panel.tick_params(labelsize=8)
    panel.grid(axis="y", color=".92", lw=0.6)
lines = [
    "Fig. 1. Disagreement includes reversals and ties across two models and three weighting rules.",
    "A compares star-forming galaxies with the remainder and, separately, galaxies passing quality cuts",
    "with the remainder. Cuts require a resolved radius, ≥10 bins in each annulus and outer median S/N ≥10.",
    "B shows how much each feature group reduces five-fold prediction error when added to all others",
    "(1,915 complete cases). Age, metallicity and reddening include model means and absolute differences.",
    "Bars show 95% intervals from 2,000 block resamples. Dashed lines mark the full rate (A) and zero gain (B).",
    "Models share spectra, so the association with fitted age does not establish a physical cause.",
]
for i, line in enumerate(lines):
    fig.text(
        0.04,
        0.268 - i * 0.033,
        line,
        fontsize=8.5,
        weight="bold" if not i else "normal",
    )
fig.savefig(out / "note.pdf")
fig.savefig(out / "diagnosis.png", dpi=200)
