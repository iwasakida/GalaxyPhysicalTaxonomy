"""Predict DR9 colour contrasts from each annular history using two external SSP sets."""

from importlib import import_module

import numpy as np
import pandas as pd
from astropy.table import Table
from threadpoolctl import threadpool_limits

io = import_module("47_sfh_imaging")
out = io.out
libs = ["fsps", "galaxev"]
models = ["miles", "mastar"]


def library(name):
    a = np.load(io.lib / (name + ".npz"))
    return (
        np.log10(a["ages"]),
        a["metals"],
        a["lam"],
        a["templates"] / a["masses"][None, :, :],
    )


def bracket(grid, x):
    j = np.searchsorted(grid, x).clip(1, len(grid) - 1)
    t = np.clip((x - grid[j - 1]) / (grid[j] - grid[j - 1]), 0, 1)
    return [(j - 1, 1 - t), (j, t)]


def filters(north):
    names = (
        ["BASS-g", "BASS-r", "MzLS-z"] if north else ["decam2014-" + k for k in "grz"]
    )
    curves = []
    for name in names:
        t = Table.read(io.lib / (name + ".ecsv"))
        wave = t["wavelength"].quantity.to_value("Angstrom")
        tr = np.asarray(t["response"])
        assert np.all(np.diff(wave) > 0) and 3200 < wave[tr > 0.1].min() < 10500
        curves.append((wave, tr))
    return curves


def attenuation(wave, ebv):
    return 10 ** (-0.4 * 4 * 5500 / wave * ebv)


def photogrid(name, z, north):
    age, metal, lam, flux = library(name)
    sel = (lam > 2500) & (lam < 12000)
    lam = lam[sel]
    flux = flux[sel].reshape(len(lam), -1)
    curves = [filters(flag) for flag in [False, True]]
    ids, inv = np.unique(np.rint(z * 1000).astype(int) * 2 + north, return_inverse=True)
    phot = []
    eff = []
    for key in ids:
        obs = lam * (1 + int(key // 2) / 1000)
        resp = np.column_stack(
            [np.interp(obs, x, y, left=0, right=0) for x, y in curves[key % 2]]
        )
        d = resp * np.gradient(obs)[:, None]
        eff.append((d * lam[:, None]).sum(0) / d.sum(0))
        weights = d * obs[:, None] / (d / obs[:, None]).sum(0)
        phot.append((flux.T @ weights).reshape(len(age), len(metal), 3))
    return age, metal, np.stack(phot), np.stack(eff), inv


def integrate(ssp, grid, idx, allow_zero=False):
    age, metal, phot, _, _ = grid
    a, z, w = ssp.astype(float).transpose(2, 0, 1)
    assert a.shape[0] == len(idx)
    f = np.zeros((len(idx), 3))
    for i, wa in bracket(age, a):
        for j, wz in bracket(metal, z):
            f += ((w * wa * wz)[:, :, None] * phot[idx[:, None], i, j]).sum(axis=1)
    assert np.all(f >= 0) if allow_zero else np.all(f > 0)
    return f


def combine(group, f, mass, n):
    total = np.column_stack(
        [np.bincount(group, weights=band * mass, minlength=2 * n) for band in f.T]
    )
    c = io.colour(total)
    return c[1::2] - c[::2]


def forward():
    v = (
        pd.read_parquet(out / "imaging.parquet")
        .sort_values("index")
        .reset_index(drop=True)
    )
    a = np.load(io.run / "sfh_models/paired.npz")
    b = np.load(io.src / "diagnostics.npz")
    for k in ["galaxy", "bin_id", "radius"]:
        np.testing.assert_array_equal(a[k], b[k])
    keep = np.isin(a["galaxy"], v["index"])
    g = np.searchsorted(v["index"], a["galaxy"][keep])
    group = g * 2 + (a["radius"][keep] >= 1.2)
    assert np.bincount(group).min() >= 5
    mass = 10.0 ** a["logmass"][keep].astype(float)
    dust = np.stack([b[k + "_ebv"][keep] for k in models], 1)
    frames = []
    for name in libs:
        grid = photogrid(name, v.z.to_numpy(), v.north.to_numpy())
        idx = grid[-1][g]
        eff = grid[3][idx]
        for j, model in enumerate(models):
            f = integrate(a[model][keep], grid, idx)
            for case, m, e in [
                ("native", mass[:, j], dust[:, j]),
                ("no_dust", mass[:, j], dust[:, j] * 0),
                ("same_dust", mass[:, j], dust.mean(1)),
                ("same_mass", np.sqrt(mass.prod(1)), dust[:, j]),
                ("common", np.sqrt(mass.prod(1)), dust.mean(1)),
            ]:
                delta = combine(group, f * attenuation(eff, e[:, None]), m, len(v))
                frame = v[
                    [
                        "mangaid",
                        "block",
                        "all_fixed_flip",
                        "six_sign",
                        "primary",
                        "valid",
                        "north",
                        "raw_gr",
                        "raw_rz",
                        "median_gr",
                        "median_rz",
                        "smooth_gr",
                        "smooth_rz",
                    ]
                ].copy()
                frame["synthesis"], frame["history"], frame["case"] = name, model, case
                frame["gr"], frame["rz"] = delta.T
                frames.append(frame)
    pd.concat(frames, ignore_index=True).to_parquet(
        out / "predicted_colours.parquet", index=False
    )


def assess():
    d = pd.read_parquet(out / "predicted_colours.parquet")
    rows = []
    score = []
    keys = [
        "mangaid",
        "synthesis",
        "case",
        "block",
        "all_fixed_flip",
        "six_sign",
        "primary",
        "valid",
        "north",
    ]
    for measure in ["raw", "median", "smooth"]:
        d["err"] = (abs(d.gr - d[measure + "_gr"]) + abs(d.rz - d[measure + "_rz"])) / 2
        v = d.pivot(index=keys, columns="history", values="err").dropna().reset_index()
        for case, w in v.groupby("case"):
            for library in libs + ["average"]:
                t = (
                    w[w.synthesis == library]
                    if library != "average"
                    else w.groupby(
                        [k for k in keys if k != "synthesis"], as_index=False
                    )[models].mean()
                )
                for cohort, sel in [
                    ("flips", t.primary & t.all_fixed_flip),
                    ("all_flips", t.all_fixed_flip),
                    ("control", t.primary & t.six_sign.ne("mixed_or_tied")),
                    ("north", t.primary & t.all_fixed_flip & t.north),
                    ("south", t.primary & t.all_fixed_flip & ~t.north),
                ]:
                    x = t[sel]
                    diff = (x.mastar - x.miles).to_numpy()
                    rows.append(
                        [
                            cohort,
                            measure,
                            case,
                            library,
                            len(x),
                            x.miles.mean(),
                            x.mastar.mean(),
                            diff.mean(),
                            *io.prev.interval(diff, x.block),
                            (diff > 0).mean(),
                        ]
                    )
                if library == "average":
                    t = t[t.all_fixed_flip].copy()
                    t["measure"] = measure
                    score.append(t)
    pd.DataFrame(
        rows,
        columns=[
            "sample",
            "measurement",
            "scenario",
            "library",
            "n",
            "miles_mae",
            "mastar_mae",
            "difference",
            "lo",
            "hi",
            "miles_closer",
        ],
    ).to_csv(out / "photometric_test.csv", index=False)
    pd.concat(score).to_csv(out / "individual_errors.csv", index=False)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        forward()
        assess()
