"""Render a stand-alone verification page from the final tabulations."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

out = Path(__file__).resolve().parents[1] / "runs/scale-v1/ff_uv_ir"


def figure():
    plt.rcParams.update(
        {
            "font.size": 8.5,
            "pdf.fonttype": 42,
            "axes.spines.right": False,
            "axes.spines.top": False,
        }
    )
    fig = plt.figure(figsize=(7.1, 5.25))
    ax = fig.add_axes([0.17, 0.438, 0.285, 0.385])
    bx = fig.add_axes([0.663, 0.438, 0.305, 0.385])
    order = ["miles_correct", "mastar_correct", "opposite"]
    labels = ["MILES correct", "MaStar correct", "Opposite signs"]
    p = pd.read_csv(out / "partial.csv").query("sample=='sf' and sn==3")
    stats = (
        pd.read_csv(out / "expanded_metrics.csv")
        .query("source=='both' and abs_true_minus1_pooled==-1")
        .set_index("metric")
    )
    assert stats.pairs.eq(2848).all()
    ys = ["NUV_r", "FUV_NUV", "w3_w1", "w3_nuv"]
    for j, (mode, pred, color, marker, l1, l2) in enumerate(
        [
            ("free", "ha_ew_inner", "#006087", "o", "Fitted dust", "Hα EW"),
            ("known", "balmer", "#ad4710", "s", "Input dust", "Hα/Hβ"),
        ]
    ):
        m = stats.loc[[k + "_" + mode for k in order]]
        s = p[p.predictor == pred].set_index("indicator").loc[ys]
        for panel, values, mid, scale, label in [
            (ax, m, "mean", 100, l1),
            (bx, s, "rho", 1, l2),
        ]:
            panel.errorbar(
                values[mid] * scale,
                np.arange(len(values)) + 0.16 * (2 * j - 1),
                xerr=np.array([values[mid] - values.lo, values.hi - values[mid]])
                * scale,
                fmt=marker,
                ms=4,
                capsize=2,
                color=color,
                label=label,
                lw=1.2,
            )
    ax.set_yticks(range(3), labels)
    ax.set_xlabel("Mock pairs (%)")
    ax.set_xlim(25, 75)
    ax.set_xticks([30, 40, 50, 60, 70])
    ax.set_ylim(2.5, -0.5)
    bx.set_yticks(
        range(4),
        [
            f"{label} ({n})"
            for label, n in zip(["NUV − r", "FUV − NUV", "W3/W1", "W3/NUV"], s.n)
        ],
    )
    bx.set_ylim(3.5, -0.5)
    bx.axvline(0, color=".55", ls="--", lw=0.9, zorder=-1)
    bx.set_xlim(-1, 1)
    bx.set_xlabel("Partial rank correlation")
    for a, title in [(ax, "A   FIREFLY recovery"), (bx, "B   Star-forming galaxies")]:
        a.set_title(title, fontsize=10, weight="bold", loc="left", pad=36)
        a.legend(
            frameon=False,
            loc="lower center",
            bbox_to_anchor=(0.49, 1.01),
            ncol=2,
            fontsize=8,
            handletextpad=0.1,
            columnspacing=0.7,
        )
        a.grid(axis="y", color=".92")
        a.tick_params(labelsize=8)
    lines = [
        "Fig. 1. Dust constraints and the sign of the recent stellar mass contrast.",
        "A shows 2,848 paired simulations for 356 galaxies, two generators and four nonzero input contrasts.",
        "Correct means recovering the sign of the outer minus inner mass fraction difference for ages above",
        "0.1 and up to 1 Gyr. Opposite signs means the two fits disagree in direction. The expanded search",
        "uses 198 MILES and 306 MaStar templates, with fitted or known input attenuation.",
        "B compares UV colours and infrared flux ratios with Hα equivalent width (EW) and the Balmer ratio.",
        "Each coefficient adjusts for the other line diagnostic, stellar mass, redshift and axis ratio.",
        "Counts in parentheses require detections in both bands. Bars in both panels show 95% intervals",
        "from 2,000 sky and group block resamples. The line diagnostics do not give true stellar ages.",
    ]
    for i, line in enumerate(lines):
        fig.text(
            0.042,
            0.30 - 0.032 * i,
            line,
            fontsize=8.5,
            weight="bold" if i == 0 else "normal",
        )
    fig.savefig(out / "note.pdf")
    fig.savefig(out / "summary.png", dpi=200)


if __name__ == "__main__":
    figure()
