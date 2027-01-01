"""Visualize radial gains and score the direction of recent mass contrast."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import roc_auc_score

p = Path(__file__).resolve().parents[1] / "runs/scale-v1/radial_sfh"
d = pd.read_parquet(p / "histories.parquet").query("eligible")
pred = pd.read_parquet(p / "predictions.parquet").query("indicator=='recent_delta'")
d = d.merge(
    pred, on=["mangaid", "strict"], validate="one_to_one", suffixes=("", "_pred")
)
result = []
for sample, mask in [
    ("strict", d.strict),
    ("warnings", ~d.strict),
    ("resolved", d.strict & d.resolved_re_gt_psf),
]:
    for cutoff in [0, 0.01, 0.05]:
        z = d[mask & d.recent_delta.abs().gt(cutoff)]
        y = z.recent_delta.gt(0)
        result.append(
            [
                sample,
                cutoff,
                len(z),
                y.sum(),
                (~y).sum(),
                roc_auc_score(y, z.base),
                roc_auc_score(y, z.full),
            ]
        )
pd.DataFrame(
    result,
    columns=[
        "sample",
        "cutoff",
        "n",
        "outer_higher",
        "inner_higher",
        "auc_base",
        "auc_full",
    ],
).to_csv(p / "direction.csv", index=False)

g = pd.read_csv(p / "comparison.csv").query("base_axes==0 and sample=='strict'")
windows = ["young", "recent", "middle", "old"]
texts = ["≤ 0.1", "0.1–1", "1–4", "> 4"]
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
for shift, region, color, lab in [
    (-0.17, "inner", "#216688", "Inner"),
    (0.17, "outer", "#d76b3d", "Outer"),
]:
    x = np.arange(4) + shift
    vals = d.loc[d.strict, [k + "_" + region for k in windows]]
    bars = ax.bar(x, vals.mean(), width=0.32, label=lab, color=color)
    ax.bar_label(bars, labels=[f"{a:.1%}" for a in vals.mean()], fontsize=7, padding=2)
ax.set_xticks(range(4), texts)
ax.set_xlabel("SSP age (Gyr)")
ax.set_ylabel("Mean local mass weight")
ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.set_ylim(0, ax.get_ylim()[1] * 1.14)
ax.legend(frameon=False)
ax.set_title(f"MaNGA + FIREFLY MILES  (N = {d.strict.sum():,})")
for i, (key, lab, color) in enumerate(
    [
        ("ha", "Hα + controls", "#216688"),
        ("indices", "Hα + Dn4000 + HδA + controls", "#d76b3d"),
    ]
):
    z = g[g.adjust == key].set_index("indicator").loc[[k + "_delta" for k in windows]]
    bx.errorbar(
        z.gain,
        np.arange(4) + (i - 0.5) * 0.16,
        xerr=[z.gain - z.lo, z.hi - z.gain],
        fmt="o",
        color=color,
        label=lab,
        capsize=3,
    )
bx.axvline(0, ls=":", color="gray")
bx.set_yticks(range(4), texts)
bx.set_ylim(4.4, -0.5)
bx.set_ylabel("SSP age (Gyr)")
bx.set_xlabel("Out-of-fold ΔR² with 12 latent coordinates")
bx.set_title("Outer − inner mass weight")
bx.legend(loc="lower left", fontsize=9, frameon=False)
for a in (ax, bx):
    a.spines[["right", "top"]].set_visible(False)
fig.savefig(p / "history.png", dpi=180)
