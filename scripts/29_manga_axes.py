"""Interpret the frozen V2 axes with independent MaNGA measurements."""

from importlib import import_module

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from astropy.io import fits
from common import ROOT, atomic_parquet, context, digest, record
from scipy.linalg import orthogonal_procrustes
from scipy.stats import false_discovery_control, rankdata, t
from threadpoolctl import threadpool_limits

transfer = import_module("28_manga_transfer")
AXES = [
    f"{name}_{i}"
    for name in ("common", "img_private", "spec_private")
    for i in range(1, 5)
]
SHORT = [f"{prefix}{i}" for prefix in "CIS" for i in range(1, 5)]
CONTROLS = ["z", "psf_over_re", "ba", "continuum_snr", "mass"]
LINES = ["dn4000", "ha_ew", "hdelta_a"]
OUTCOMES = ["mass", "sersic", "sigma", "balmer"] + [
    name + "_" + region for region in ("inner", "outer", "delta") for name in LINES
]
FF = {
    "age": "LW_AGE_1Re",
    "mw_age": "MW_AGE_1Re",
    "metal": "LW_Z_1Re",
    "age_grad": "LW_AGE_GRADIENT",
    "metal_grad": "LW_Z_GRADIENT",
}


def properties(frame, raw):
    with fits.open(raw / "drpall-v3_1_1.fits") as f:
        drp = f["MANGA"].data
        parent = pd.DataFrame(
            {
                "plateifu": np.char.strip(drp["plateifu"]),
                "mangaid": np.char.strip(drp["mangaid"]),
                "mass": drp["nsa_elpetro_mass"].astype(float),
                "ba": drp["nsa_elpetro_ba"].astype(float),
                "sersic": drp["nsa_sersic_n"].astype(float),
            }
        )
    with fits.open(raw / "dapall-v3_1_1-3.1.0.fits") as f:
        tab = f["HYB10-MILESHC-MASTARSSP"].data
        flux = tab["EMLINE_GFLUX_1RE"].astype(float)

        def line(label):
            (channel,) = [
                int(k[3:]) - 1
                for k, v in f[0].header.items()
                if k.startswith("ELG") and v == label
            ]
            return flux[:, channel]

        ha, hb = line("Ha-6564"), line("Hb-4862")
        ratio = np.divide(
            ha, hb, out=np.full(len(ha), np.nan), where=(ha > 0) & (hb > 0)
        )
        nii, oiii = line("NII-6585"), line("OIII-5008")
        with np.errstate(divide="ignore", invalid="ignore"):
            x, y = np.log10(nii / ha), np.log10(oiii / hb)
            sf = (
                (ha > 0)
                & (hb > 0)
                & (nii > 0)
                & (oiii > 0)
                & (x < 0.05)
                & (y < 1.3 + 0.61 / (x - 0.05))
            )
        dap = pd.DataFrame(
            {
                "plateifu": np.char.strip(tab["PLATEIFU"]),
                "sigma": tab["STELLAR_SIGMA_1RE"].astype(float),
                "balmer": ratio,
                "bpt_sf": sf,
            }
        )
    data = frame.merge(parent, on=["plateifu", "mangaid"], validate="one_to_one").merge(
        dap, on="plateifu", validate="one_to_one"
    )
    assert len(data) == len(frame)
    for model in ("miles", "mastar"):
        path = ROOT.parent / "MaNGA_GasStellarMetallicity" / "raw" / f"{model}.fits"
        with fits.open(path) as f:
            info = f["GALAXY_INFO"].data
            ff = pd.DataFrame(
                {
                    key: np.char.strip(info[key.upper()])
                    for key in ("plateifu", "mangaid")
                }
            )
            for key, label in FF.items():
                part = f[
                    "GRADIENT_PARAMETERS"
                    if "GRADIENT" in label
                    else "GLOBAL_PARAMETERS"
                ].data
                values = part[label].astype(float)
                err = part[label + "_ERROR"].astype(float)
                ff[model + "_" + key] = np.where(
                    (values > -90) & np.isfinite(err) & (err > 0), values, np.nan
                )
            data = data.merge(
                ff, on=["plateifu", "mangaid"], how="left", validate="one_to_one"
            )
    for col in ["mass", "sigma", "ba", "sersic"]:
        data.loc[data[col] <= 0, col] = np.nan
    data.loc[data.ba > 1, "ba"] = np.nan
    data["mass"] = np.log10(data.mass)
    for name in LINES:
        for j, region in [(0, "inner"), (3, "outer")]:
            data[name + "_" + region] = data[f"{name}_ring{j}"].where(
                data[f"{name}_bins_ring{j}"] >= 5
            )
        data[name + "_delta"] = data[name + "_outer"] - data[name + "_inner"]
    return data


def residual(x, design):
    return x - design @ np.linalg.lstsq(design, x, rcond=None)[0]


def unit(x):
    return x / np.linalg.norm(x, axis=0)


def aligned(x, base, fold):
    result = np.empty_like(x)
    for i in np.unique(fold):
        train = fold != i
        for start in (0, 4, 8):
            cols = slice(start, start + 4)
            a, b = x[:, cols], base[:, cols]
            ma, mb = a[train].mean(0), b[train].mean(0)
            rotation, _ = orthogonal_procrustes(a[train] - ma, b[train] - mb)
            result[~train, cols] = (a[~train] - ma) @ rotation + mb
    return result


def correlations(x, y, ctrl, block, seed):
    # Rank-linear adjustment. Recompute the residual covariance for every sky-block draw.
    a, b = unit(residual(x, ctrl)), unit(residual(y, ctrl))
    rho = a.T @ b
    influence = a * b[:, None] - 0.5 * (a * a + b[:, None] ** 2) * rho
    groups, idx = np.unique(block, return_inverse=True)
    score = np.zeros((len(groups), len(AXES)))
    np.add.at(score, idx, influence)
    se = np.sqrt(np.sum(score**2, axis=0) * len(groups) / (len(groups) - 1))
    p = 2 * t.sf(abs(rho / se), len(groups) - 1)
    draws = np.random.default_rng(seed).multinomial(
        len(groups), np.ones(len(groups)) / len(groups), 2000
    )

    def sums(arr):
        out = np.zeros((len(groups), arr.shape[1]))
        np.add.at(out, idx, arr)
        return draws @ out

    n = sums(np.ones((len(b), 1)))
    sx, sy = sums(a), sums(b[:, None])
    cov = sums(a * b[:, None]) - sx * sy / n
    boot = cov / np.sqrt(
        (sums(a * a) - sx**2 / n) * (sums(b[:, None] ** 2) - sy**2 / n)
    )
    lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
    return rho, p, lo, hi


def analyze(frame, coords, fields, seed):
    records = []
    for var in fields:
        controls = [c for c in CONTROLS if c != var]
        ok = np.isfinite(frame[controls + [var]]).all(axis=1).to_numpy()
        subset = frame.loc[ok]
        y = rankdata(subset[var])
        design = np.column_stack([np.ones(len(y)), rankdata(subset[controls], axis=0)])
        x = rankdata(coords[42][ok], axis=0)
        raw = unit(x - x.mean(0)).T @ unit(y - y.mean())
        stats = correlations(x, y, design, subset.block.to_numpy(), seed)
        table = pd.DataFrame(dict(zip(["rho", "p", "lo", "hi"], stats)))
        table["raw"] = raw
        for other in sorted(set(coords) - {42}):
            other_x = rankdata(coords[other][ok], axis=0)
            table[f"aligned_{other}"] = unit(residual(other_x, design)).T @ unit(
                residual(y, design)
            )
        for i, axis in enumerate(AXES):
            other = np.column_stack([design, np.delete(x, i, axis=1)])
            table.loc[i, "unique_rho"] = unit(residual(x[:, i], other)) @ unit(
                residual(y, other)
            )
        records.append(
            table.assign(
                axis=AXES, indicator=var, n=len(y), blocks=subset.block.nunique()
            )
        )
    results = pd.concat(records, ignore_index=True)
    results["q"] = false_discovery_control(results.p.to_numpy())
    return results


def predict_blocks(frame, fields, seed):
    """Out-of-fold R² on physical measurements, with training-only rank transforms."""
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import QuantileTransformer

    rows = []
    for var in fields:
        controls = [c for c in CONTROLS if c != var]
        sample = frame.dropna(subset=controls + [var])
        y = sample[var].to_numpy()
        fold = sample.fold.to_numpy()
        # Ranks of the outcome define a common scale, independent of model predictions.
        y = rankdata(y) / len(y)
        groups = {
            "controls": controls,
            "common": controls + AXES[:4],
            "all": controls + AXES,
            "no_image_private": controls + AXES[:4] + AXES[8:],
            "no_spec_private": controls + AXES[:8],
        }
        scores = {}
        for key, columns in groups.items():
            x = sample[columns].to_numpy()
            pred = np.zeros(len(y))
            for f in range(5):
                train = fold != f
                transformer = QuantileTransformer(
                    n_quantiles=100, random_state=seed
                ).fit(x[train])
                model = Ridge(alpha=1).fit(transformer.transform(x[train]), y[train])
                pred[~train] = model.predict(transformer.transform(x[~train]))
            scores[key] = (pred - y) ** 2 / np.var(y)
        for baseline, augmented in [
            ("controls", "common"),
            ("common", "all"),
            ("no_image_private", "all"),
            ("no_spec_private", "all"),
        ]:
            delta = scores[baseline] - scores[augmented]
            lo, hi = transfer.external.interval(delta, sample.block.to_numpy(), seed)
            rows.append(
                {
                    "indicator": var,
                    "n": len(y),
                    "baseline": baseline,
                    "augmented": augmented,
                    "base_r2": 1 - scores[baseline].mean(),
                    "full_r2": 1 - scores[augmented].mean(),
                    "delta": delta.mean(),
                    "lo": lo,
                    "hi": hi,
                }
            )
    return pd.DataFrame(rows)


def plot(results, path):
    names = [
        "Mass",
        "Sérsic n",
        "Stellar σ",
        "Hα/Hβ",
        "Inner Dₙ4000",
        "Inner Hα EW",
        "Inner HδA",
        "Outer Dₙ4000",
        "Outer Hα EW",
        "Outer HδA",
        "Δ Dₙ4000",
        "Δ Hα EW",
        "Δ HδA",
        "LW age",
        "MW age",
        "[Z/H]",
        "Age slope",
        "[Z/H] slope",
    ]
    fields = OUTCOMES + ["miles_" + k for k in FF]
    fig, axes = plt.subplots(1, 2, figsize=(14, 7.4), layout="constrained", sharey=True)
    for ax, key, title in zip(
        axes, ["raw", "rho"], ["Observed rank correlation", "Adjusted rank correlation"]
    ):

        def pivot(col):
            return (
                results.pivot(index="indicator", columns="axis", values=col)
                .loc[fields, AXES]
                .to_numpy()
            )

        scores = pivot(key)
        im = ax.imshow(scores, aspect="auto", cmap="RdBu_r", vmin=-0.8, vmax=0.8)
        ax.set_xticks(range(12), SHORT)
        ax.set_yticks(range(len(names)), names)
        ax.set_title(title)
        for j in [3.5, 7.5]:
            ax.axvline(j, color="white", lw=2)
        for j in [3.5, 6.5, 9.5, 12.5]:
            ax.axhline(j, color="white", lw=1.6)
        if key == "rho":
            rows, cols = np.where(pivot("q") < 0.05)
            ax.scatter(
                cols, rows, s=10, color="#171717", edgecolor="white", linewidth=0.4
            )
    fig.colorbar(im, ax=axes, label="Spearman ρ", shrink=0.75)
    fig.suptitle(
        "MaNGA · C shared / I image-private / S spectrum-private     • adjusted FDR < 5%     Δ outer − inner"
    )
    fig.savefig(path, dpi=165)
    plt.close(fig)


def main():
    _, cfg, run, raw = context()
    out = run / "axis_physics"
    out.mkdir(exist_ok=True)
    src = run / "manga_expanded"
    sample = pd.read_parquet(src / "sample.parquet")
    data = sample.loc[sample.independent & sample.globally_unique].reset_index(
        drop=True
    )
    fixed = pd.read_parquet(src / "predictions.parquet").query(
        "sample=='independent_strict' and outcome=='dn4000'"
    )
    data = properties(data, raw).merge(
        fixed[["targetid", "fold", "block", "truth"]],
        on="targetid",
        how="left",
        validate="one_to_one",
    )
    strict = data.strict.eq(True).to_numpy()
    assert strict.sum() == len(fixed) == 2126 and np.array_equal(
        strict, data.fold.notna()
    )
    assert np.allclose(data.loc[strict, "truth"], data.loc[strict, "dn4000_delta"])
    assert data.prior_distance_arcsec.gt(3).all() and data.mangaid.is_unique
    opts = transfer.representations(run, data, cfg)
    base = opts["V2_joint_42"][:, -12:]
    data[AXES] = base
    data["expanded_block"] = transfer.external.merge_sky_group(data)
    fields = OUTCOMES + [m + "_" + k for m in ("miles", "mastar") for k in FF]
    atomic_parquet(
        data[
            [
                "targetid",
                "mangaid",
                "plateifu",
                "strict",
                "bpt_sf",
                "block",
                "expanded_block",
                "fold",
                "resolved_re_gt_psf",
                *CONTROLS,
                *fields[1:],
                *AXES,
            ]
        ],
        out / "coordinates.parquet",
    )
    main = data.loc[strict].copy()
    coords = {42: base[strict]}
    stable = pd.DataFrame({"axis": AXES})
    for seed in [43, 44]:
        coords[seed] = aligned(
            opts[f"V2_joint_{seed}"][strict, -12:], coords[42], main.fold.to_numpy()
        )
        stable[f"seed_{seed}"] = np.diag(
            np.corrcoef(coords[42].T, coords[seed].T)[:12, 12:]
        )
    stable.to_csv(out / "axis_stability.csv", index=False)
    main[AXES].corr(method="spearman").to_csv(out / "axis_correlations.csv")
    results = analyze(main, coords, fields, cfg["seed"])
    results.to_csv(out / "partial.csv", index=False)
    predict_blocks(main, fields, cfg["seed"]).to_csv(out / "increment.csv", index=False)
    active = main.bpt_sf & main.ha_ew_inner.gt(6) & main.balmer.between(2, 8)
    analyze(
        main.loc[active],
        {k: v[active.to_numpy()] for k, v in coords.items()},
        ["balmer", "ha_ew_inner", "ha_ew_delta", "dn4000_inner"],
        cfg["seed"],
    ).to_csv(out / "star_forming.csv", index=False)
    plot(results, out / "axis_map.png")
    for name, subset in [
        ("warnings", data.assign(block=data.expanded_block)),
        ("resolved", main.loc[main.resolved_re_gt_psf.eq(True)]),
    ]:
        x = subset[AXES].to_numpy()
        sensitivity = analyze(subset, {42: x}, fields, cfg["seed"])
        sensitivity.to_csv(out / f"{name}.csv", index=False)
    record(
        out / "audit.json",
        {
            "strict": len(main),
            "blocks": main.block.nunique(),
            "expanded": len(data),
            "tests": len(results),
            "resolved": int(main.resolved_re_gt_psf.sum()),
            "sha256": {
                p.name: digest(p)
                for p in [
                    src / "sample.parquet",
                    src / "predictions.parquet",
                    out / "coordinates.parquet",
                    out / "partial.csv",
                ]
            },
        },
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        main()
