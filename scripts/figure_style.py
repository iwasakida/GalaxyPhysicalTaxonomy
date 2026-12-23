"""Shared scientific publication typography and palette (Cooray+22 / Uchida+25 style)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

INK = "#20252a"
INDIGO = "#3b4994"
OCHRE = "#b16124"
TEAL = "#16776d"
CRIMSON = "#9e3647"
SLATE = "#617080"
ZERO = "#707982"
GRID = "#c7cdd1"

WAVE_LIMITS = (3650, 7300)
LINES = {
    3728: r"$[\mathrm{O\,II}]$",
    4863: r"$\mathrm{H}\beta$",
    5008: r"$[\mathrm{O\,III}]$",
    6565: r"$\mathrm{H}\alpha$",
}


def configure():
    plt.rcParams.update({
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "font.size": 8.8,
        "axes.labelsize": 9.2,
        "axes.titlesize": 9.2,
        "axes.linewidth": 0.65,
        "axes.edgecolor": INK,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.width": 0.45,
        "ytick.minor.width": 0.45,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.frameon": False,
        "legend.fontsize": 7.8,
        "pdf.fonttype": 42,
        "pdf.compression": 9,
    })


def tag(ax, letter, text="", loc="tl"):
    x, ha = (0.04, "left") if loc == "tl" else (0.96, "right")
    ax.text(
        x, 0.94, f"({letter})" + (f" {text}" if text else ""),
        transform=ax.transAxes, ha=ha, va="top", fontsize=8.3,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88, "pad": 1.0},
        zorder=8,
    )


def wave_guides(ax):
    ax.set(xlim=WAVE_LIMITS, xticks=(4000, 5000, 6000, 7000))
    ax.axvspan(3900, 4100, color="#edf0f1", lw=0, zorder=-3)
    for wl in LINES:
        ax.axvline(wl, color=GRID, lw=0.5, ls=":", zorder=-1)
    ax.yaxis.set_major_locator(MaxNLocator(3))


def save_pdf(fig, path, dpi=180):
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.04,
                metadata={"Creator": "GalaxyPhysicalTaxonomy figure scripts", "CreationDate": None})
    plt.close(fig)
