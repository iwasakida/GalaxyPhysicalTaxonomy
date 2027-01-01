"""Controlled stellar-continuum recovery at the S/N of the 356 reversals."""

from importlib import import_module

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.optimize import nnls
from threadpoolctl import threadpool_limits

f = import_module("48_sfh_forward")
out = f.out
wave = np.arange(3800, 7000, 5.0)
ages = np.array([0.025, 0.079, 0.2, 0.5, 1.0, 1.58, 3.16, 7.94, 12.59])
metals = np.array([-0.7, -0.4, 0.0, 0.2])
recent = (ages > 0.1) & (ages <= 1)
contrasts = np.array([-0.10, -0.03, 0.0, 0.03, 0.10])


def templates(name):
    age, z, lam, t = f.library(name)
    x = interp1d(lam, t, axis=0)(wave)
    a, b = np.meshgrid(np.log10(ages), metals, indexing="ij")
    flux = np.zeros((len(wave), a.size))
    for i, u in f.bracket(age, a.ravel()):
        for j, v in f.bracket(z, b.ravel()):
            flux += x[:, i, j] * (u * v)
    return flux


def truth(v):
    # Young and intermediate components are shared between opposite injections.
    y = np.column_stack([v.young_inner, v.young_outer]).clip(0, 0.08)
    z = v.metal.fillna(v.metal.median()).to_numpy()
    slope = v.metal_grad.fillna(v.metal_grad.median()).to_numpy()
    metal = np.column_stack([z - 0.55 * slope, z + 0.35 * slope])
    zw = np.zeros((len(v), 2, len(metals)))
    for j, w in f.bracket(metals, metal):
        np.put_along_axis(zw, j[..., None], w[..., None], axis=2)
    new = 0.1 + contrasts[:, None, None] * np.array([-0.5, 0.5])
    mix = np.zeros((len(contrasts), len(v), 2, len(ages)))
    mix[:, :, :, :2] = y[None, :, :, None] * [0.3, 0.7]
    mix[:, :, :, 2:5] = new[..., None] * [0.2, 0.5, 0.3]
    mix[:, :, :, 5:7] = [0.09, 0.11]
    mix[:, :, :, 7:] = (0.8 - y[None, :, :] - new)[..., None] * [0.6, 0.4]
    mass = (mix[..., None] * zw[None, :, :, None, :]).reshape(
        len(contrasts), len(v), 2, -1
    )
    np.testing.assert_allclose(mass.sum(-1), 1)
    np.testing.assert_allclose(
        np.diff(mass[..., np.repeat(recent, len(metals))].sum(-1), axis=2)[:, :, 0],
        np.tile(contrasts[:, None], (1, len(v))),
        atol=1e-9,
    )
    return mass


def recover(flux, proj):
    scale, q, r = proj
    y = flux @ q
    w = np.array([nnls(r, s, maxiter=1000)[0] for s in y]) / scale
    return w[:, np.repeat(recent, len(metals))].sum(1) / w.sum(1)


def main():
    v = (
        pd.read_parquet(out / "imaging.parquet")
        .query("all_fixed_flip")
        .sort_values("mangaid")
    )
    n = len(v)
    assert n == 356
    masses = truth(v)
    np.savez_compressed(
        out / "injections.npz",
        mangaid=v.mangaid.to_numpy(str),
        mass=masses,
        ages=ages,
        metals=metals,
        contrast=contrasts,
        wavelength=wave,
    )
    t = {k: templates(k) for k in f.libs}
    projections = {k: (x.mean(0), *np.linalg.qr(x / x.mean(0))) for k, x in t.items()}
    ebv = v[["ebv_inner", "ebv_outer"]].to_numpy()
    sn = v[["snr_inner", "snr_outer"]].to_numpy()
    atten = f.attenuation(wave, ebv[..., None])
    saved = []
    rows = []
    for source, temp in t.items():
        for i, c in enumerate(contrasts):
            rng = np.random.default_rng(230 + i)
            intrinsic = masses[i] @ temp.T
            obs = intrinsic * atten
            scale = obs.mean(2, keepdims=True) / sn[..., None]
            saved.append(obs[0])
            for rep in range(6):
                noisy = obs + scale * rng.normal(size=obs.shape)
                err = rng.normal(0, 0.035, ebv.shape)
                for case, flux in [
                    ("no_noise", intrinsic),
                    ("noise", noisy / atten),
                    ("high_sn", (obs + (noisy - obs) / 3) / atten),
                    (
                        "dust_error",
                        noisy
                        / f.attenuation(wave, np.maximum(0, ebv + err)[..., None]),
                    ),
                ]:
                    if rep and case == "no_noise":
                        continue
                    table = pd.DataFrame(
                        {
                            "mangaid": v.mangaid.to_numpy(),
                            "source": source,
                            "true": c,
                            "case": case,
                            "rep": rep,
                        }
                    )
                    for k, proj in projections.items():
                        est = recover(flux.reshape(2 * n, -1), proj).reshape(n, 2)
                        table[k] = est[:, 1] - est[:, 0]
                    rows.append(table)
    np.savez_compressed(
        out / "example_spectra.npz",
        spectra=np.array(saved),
        mangaid=str(v.mangaid.iloc[0]),
        wave=wave,
    )
    pd.concat(rows, ignore_index=True).to_parquet(
        out / "recoveries.parquet", index=False
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
