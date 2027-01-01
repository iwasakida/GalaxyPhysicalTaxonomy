"""Rebuild the short research note at final page size from verified CSVs."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

out = Path(__file__).resolve().parents[1] / "runs/scale-v1/sfh_models"
summary = pd.read_csv(out / "summary.csv").query("window=='recent'")
scores = pd.read_csv(out / "comparison.csv").query(
    "field=='recent_delta' and adjust=='ha' and sample=='strict'"
)
pairs = pd.read_csv(out / "pairs.csv").query("window=='recent'")
d = summary.merge(
    scores,
    on=["method", "model", "n"],
    suffixes=("_frac", "_r2"),
    validate="one_to_one",
)
assert len(d) == 10 and d.n.nunique() == 1
np.testing.assert_allclose(d.outer - d.inner, d.delta)
np.testing.assert_allclose(d.full - d.base, d.gain)
np.testing.assert_allclose(d.outer_n / d.n, d.outer_fraction)
methods = ["equal", "median", "area", "mass"]
labels = ["Equal bins", "Median", "Area", "Mass"]
plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "font.size": 9,
        "text.color": "#12283b",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
fig = plt.figure(figsize=(7.4, 5.4))
fig.text(
    0.045,
    0.936,
    "Recent stellar populations across MaNGA galaxies",
    fontsize=15,
    weight="bold",
)
fig.text(
    0.046,
    0.885,
    f"FIREFLY    /    {int(d.n.iloc[0]):,} matched galaxies    /    Stellar ages above 0.1 and up to 1 Gyr",
    fontsize=10,
)
axes = [
    fig.add_axes([left, 0.407, width, 0.32])
    for left, width in [(0.157, 0.213), (0.458, 0.212), (0.755, 0.212)]
]
for j, (model, label, marker, color) in enumerate(
    [("miles", "MILES", "o", "#00668c"), ("mastar", "MaStar", "s", "#b4471a")]
):
    sub = d[d.model == model].set_index("method").loc[methods]
    for ax, (x, l, h, factor) in zip(
        axes,
        [
            ("delta", "lo_frac", "hi_frac", 100),
            ("outer_fraction", "frac_lo", "frac_hi", 100),
            ("gain", "lo_r2", "hi_r2", 1),
        ],
        strict=True,
    ):
        ax.errorbar(
            sub[x] * factor,
            np.arange(4) + (j - 0.5) * 0.30,
            xerr=np.array([sub[x] - sub[l], sub[h] - sub[x]]) * factor,
            fmt=marker,
            color=color,
            label=label,
            markersize=4,
            capsize=2,
            lw=1.3,
        )
for i, (ax, title, unit, ref) in enumerate(
    zip(
        axes,
        ["A   Mean contrast", "B   Outer higher", "C   Prediction gain"],
        ["Outer − inner (pp)", "Galaxies (%)", "ΔR²"],
        [0, 50, 0],
        strict=True,
    )
):
    ax.set_title(title, fontsize=9.6, loc="left", weight="bold", pad=9)
    ax.axvline(ref, color=".45", lw=0.8, ls="--", zorder=0)
    ax.set_ylim(3.6, -0.6)
    ax.set_yticks(range(4), labels if i == 0 else [""] * 4)
    ax.set_xlabel(unit)
    ax.tick_params(labelsize=8)
    ax.locator_params(axis="x", nbins=4)
    ax.grid(axis="y", color="0.9", lw=0.6)
fig.legend(
    *axes[0].get_legend_handles_labels(),
    loc="center",
    bbox_to_anchor=(0.5, 0.827),
    frameon=False,
    ncol=2,
)
lines = [
    "Fig. 1. Sensitivity of radial stellar mass fractions to population models and weighting.",
    "A shows the mean difference in local mass fractions (percentage points, pp) between outer",
    "(1.2–1.5 effective radii) and inner (0.3–0.6) annuli. B counts galaxies with a positive difference.",
    "C shows the change in five-fold rank R² after adding 12 latent coordinates to inner and outer",
    "Hα equivalent widths and five controls. Each annulus includes at least five matched bins.",
    "Points show estimates. Bars show 95% intervals from 2,000 block resamples with fixed predictions.",
    "Dashed lines mark zero difference (A, C) or 50% (B). Mass weights use each model’s bin totals.",
]
for i, line in enumerate(lines):
    fig.text(
        0.046,
        0.261 - i * 0.033,
        line,
        fontsize=8.6,
        weight="bold" if not i else "normal",
    )
fig.savefig(out / "note.pdf")
fig.savefig(out / "comparison.png", dpi=200)
