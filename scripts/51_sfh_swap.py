"""Swap only the recent mass fractions between annuli, preserving luminosities per component mass."""

from importlib import import_module

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

f = import_module("48_sfh_forward")
out = f.out


def components(group, flux, mass):
    return np.column_stack([np.bincount(group, weights=mass * x) for x in flux.T])


def replace(total, recent, frac, target):
    return (
        recent * (target / frac)[:, None]
        + (total - recent) * ((1 - target) / (1 - frac))[:, None]
    )


def main():
    v = (
        pd.read_parquet(out / "imaging.parquet")
        .sort_values("index")
        .reset_index(drop=True)
    )
    a = np.load(f.io.run / "sfh_models/paired.npz")
    b = np.load(f.io.src / "diagnostics.npz")
    keep = np.isin(a["galaxy"], v["index"])
    g = np.searchsorted(v["index"], a["galaxy"][keep])
    group = 2 * g + (a["radius"][keep] >= 1.2)
    profiles = pd.read_parquet(out / "predicted_colours.parquet").query(
        "case=='native'"
    )
    frames = []
    for name in f.libs:
        grid = f.photogrid(name, v.z.to_numpy(), v.north.to_numpy())
        idx = grid[-1][g]
        for j, model in enumerate(f.models):
            s = a[model][keep]
            mass = 10.0 ** a["logmass"][keep, j].astype(float)
            atten = f.attenuation(grid[3][idx], b[model + "_ebv"][keep, None])
            full = components(group, f.integrate(s, grid, idx) * atten, mass)
            s[:, :, 2] *= (s[:, :, 0] > -1 + 1e-6) & (s[:, :, 0] <= 1e-6)
            frac = np.bincount(
                group, weights=mass * s[:, :, 2].astype(float).sum(1)
            ) / np.bincount(group, weights=mass)
            np.testing.assert_allclose(
                frac[1::2] - frac[::2], v[model + "_mass"], atol=1e-7
            )
            valid = (frac > 1e-6) & (frac < 1 - 1e-6)
            use = valid[::2] & valid[1::2]
            # Integrated recent light can be zero locally.
            young = components(
                group, f.integrate(s, grid, idx, allow_zero=True) * atten, mass
            )
            t = v[
                ["mangaid", "block", "primary", "north", "all_fixed_flip", "six_sign"]
            ].copy()
            t["model"] = model
            t["library"] = name
            t["valid_swap"] = use
            t["contrast"] = frac[1::2] - frac[::2]
            truth = v[["raw_gr", "raw_rz"]].to_numpy()
            pred = (
                profiles[(profiles.synthesis == name) & (profiles.history == model)]
                .set_index("mangaid")
                .loc[v.mangaid, ["gr", "rz"]]
                .to_numpy()
            )
            for label, tar in [
                ("native", frac),
                ("swap", frac.reshape(-1, 2)[:, ::-1].ravel()),
                ("flat", np.repeat(frac.reshape(-1, 2).mean(1), 2)),
            ]:
                with np.errstate(divide="ignore", invalid="ignore"):
                    c = (
                        f.io.colour(replace(full, young, frac, tar))
                        if label != "native"
                        else f.io.colour(full)
                    )
                    delta = c[1::2] - c[::2]
                if label == "native":
                    np.testing.assert_allclose(delta, pred, atol=1e-7)
                t[label] = np.abs(delta - truth).mean(1)
            frames.append(t)
    d = pd.concat(frames, ignore_index=True)
    d.to_csv(out / "swap_individual.csv", index=False)
    k = ["mangaid", "block", "primary", "north", "all_fixed_flip", "six_sign", "model"]
    valid = d.groupby("mangaid").valid_swap.all()
    u = (
        d[d.mangaid.isin(valid[valid].index)]
        .groupby(k, as_index=False)[["native", "swap", "flat", "contrast"]]
        .mean()
    )
    rows = []
    for label, mask in [
        ("flips", u.all_fixed_flip),
        ("controls", u.six_sign.ne("mixed_or_tied")),
        ("north", u.north & u.all_fixed_flip),
        ("south", ~u.north & u.all_fixed_flip),
    ]:
        for model in f.models:
            x = u[mask & u.primary & u.model.eq(model)]
            for mode in ["swap", "flat"]:
                gain = (x[mode] - x.native).to_numpy()
                rows.append(
                    [
                        label,
                        model,
                        mode,
                        len(x),
                        x.native.mean(),
                        x[mode].mean(),
                        gain.mean(),
                        *f.io.prev.interval(gain, x.block),
                        (gain > 0).mean(),
                    ]
                )
    table = pd.DataFrame(
        rows,
        columns=[
            "sample",
            "model",
            "intervention",
            "n",
            "native",
            "modified",
            "gain",
            "lo",
            "hi",
            "fraction_prefer_native",
        ],
    )
    table.to_csv(out / "swap.csv", index=False)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
