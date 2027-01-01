"""Common-resolution, correlated-noise benchmark with non-reversal controls."""

import os

os.environ.update(OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
import multiprocessing as mp
import sys
import time
from importlib import import_module

import numpy as np
import pandas as pd
from astropy.io import fits
from ff_search import search
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import nnls
from scipy.signal import lfilter
from threadpoolctl import threadpool_limits

f = import_module("56_ff_recovery")
m = f.mock
out = f.out.parent / "sfh_controls"
air = np.arange(3800.0, 7000.0, 1.0)
sel = np.arange(100, 3001, 2)
vac = np.array(f.fm.airtovac(air.copy()))
rho = 0.4


def library(n):
    # Raw SSP luminosity per initial mass, without division by surviving mass.
    a = np.load(m.f.io.lib / (n + ".npz"))
    raw = interp1d(a["lam"], a["templates"], axis=0)(air)
    age, z = np.meshgrid(np.log10(m.ages), m.metals, indexing="ij")
    flux = np.zeros((len(air), age.size))
    for i, u in m.f.bracket(np.log10(a["ages"]), age.ravel()):
        for j, v in m.f.bracket(a["metals"], z.ravel()):
            flux += raw[:, i, j] * (u * v)
    return flux.T


def smooth(x, native, sigma):
    # Interpolate normalized Gaussian kernels with a 0.25-Angstrom sigma grid.
    s = np.sqrt(
        (5**2 - np.asarray(native) ** 2) / 2.35482**2 + (vac * sigma / 299792.458) ** 2
    )
    assert np.isfinite(s).all()
    result = np.zeros((len(x), len(sel)))
    for j in np.unique(np.r_[np.floor(s[sel] * 4), np.ceil(s[sel] * 4)]):
        w = np.maximum(0, 1 - abs(s[sel] * 4 - j))
        ix = sel[w > 0]
        margin = int(np.ceil(4 * j / 4)) + 1
        start = max(0, ix.min() - margin)
        result[:, w > 0] += (
            gaussian_filter1d(x[:, start : ix.max() + margin + 1], j / 4, axis=1)[
                :, ix - start
            ]
            * w[w > 0]
        )
    return result


def white(x):
    y = x.copy()
    y[..., 1:] = (x[..., 1:] - rho * x[..., :-1]) / np.sqrt(1 - rho**2)
    return y


def gls(lib, y, att):
    a = white(lib * att)
    scale = a.mean(1)
    w = nnls((a / scale[:, None]).T, white(y), maxiter=1000)[0] / scale
    return w[np.repeat(m.recent, len(m.metals))].sum() / w.sum()


def worker(i):
    r = d.iloc[i]
    rng = np.random.default_rng(50201 + i)
    j = int(assignment[i])
    k = int(np.rint(r.sigma / 10))
    x = cache[k]
    rows = []
    for h, side in enumerate(["inner", "outer"]):
        sn = r["snr_" + side]
        ebv = r["ebv_" + side]
        att = f.curve(ebv)
        u = rng.normal(size=len(att))
        u[1:] *= np.sqrt(1 - rho**2)
        noise = lfilter([1], [1, -rho], u)
        err = np.full_like(att, 1 / sn)
        for g, name in enumerate(m.f.libs):
            y = (mass[j, i, h] @ x[g]) * att
            y = y / np.median(y) + noise * err
            values = [gls(lib, y, att) for lib in x[:2]]
            for q, (s, _, a, z) in enumerate(configs):
                s.case = (r.mangaid, name, float(m.contrasts[j]), side)
                values.extend(f.fit(y, err, att, (s, x[q + 2], a, z)))
            rows.append(
                [
                    r.mangaid,
                    r.block,
                    r.fold,
                    r.group,
                    k * 10,
                    name,
                    m.contrasts[j],
                    side,
                    sn,
                    ebv,
                ]
                + values
            )
    return rows


if __name__ == "__main__":
    threadpool_limits(1)
    d = (
        pd.read_csv(out / "sample.csv",float_precision="round_trip")
        .sort_values("mangaid")
        .reset_index(drop=True)
    )
    d["group"] = np.where(
        d.all_fixed_flip, "reversal", np.where(d.mixed, "other", "agreement")
    )
    assert len(d) == 1930 and d.groupby("block").fold.nunique().max() == 1
    mass = m.truth(d)
    assignment = np.empty(len(d), int)
    rng = np.random.default_rng(31872)
    for ix in d.groupby("group").indices.values():
        assignment[rng.permutation(ix)] = np.arange(len(ix)) % 5
    f.out = out
    f.wave = vac
    verify = "--verify" in sys.argv
    if not verify:
        f.ff.fitter = f.dust.fitter = search
    configs = [f.setup("m11", "MILES"), f.setup("MaStar", "gold")]
    w, r = fits.getdata(f.src / "stellar_population_models/MaStar_SSP_v1.1.fits.gz", 2)[
        :2
    ]
    native = [2.51, 2.51, 2.55, vac / np.interp(vac, w, r)]
    raw = [library(n) for n in m.f.libs] + [c[1] for c in configs]
    cache = {
        k: [smooth(a, b, k * 10) for a, b in zip(raw, native)]
        for k in np.unique(np.rint(d.sigma / 10).astype(int))
    }
    f.wave = vac[sel]
    f.curve.cache_clear()
    np.savez_compressed(
        out / "injected.npz",
        mangaid=d.mangaid.to_numpy(str),
        wave=f.wave,
        mass=mass[assignment, np.arange(len(d))],
        truth=m.contrasts[assignment],
    )
    cols = [
        "mangaid",
        "block",
        "fold",
        "group",
        "dispersion",
        "source",
        "truth",
        "side",
        "sn",
        "ebv",
        "gls_fsps",
        "gls_galaxev",
        "miles_ebv",
        "miles_free",
        "miles_known",
        "mastar_ebv",
        "mastar_free",
        "mastar_known",
    ]
    t = time.time()
    rows = []
    if verify:
        indices = [
            d.index[d.group == label][0] for label in ("agreement", "other", "reversal")
        ]
        for i in indices:
            rows.extend(worker(int(i)))
        ref = pd.DataFrame(rows, columns=cols)
        a = pd.read_csv(out / "recovered.csv")
        a = (
            a[a.mangaid.isin(ref.mangaid)]
            .set_index(["mangaid", "source", "side"])
            .sort_index()
        )
        b = ref.set_index(["mangaid", "source", "side"]).sort_index()
        assert a.index.equals(b.index)
        print("max abs difference", abs(a[cols[10:]] - b[cols[10:]]).max().max())
        ref.to_csv(out / "reference.csv", index=False)
        sys.exit()
    with mp.get_context("fork").Pool(8) as pool:
        for i, new in enumerate(pool.imap(worker, range(len(d)))):
            rows.extend(new)
            if (i + 1) % 100 == 0 or i + 1 == len(d):
                print(i + 1, time.time() - t, flush=True)
                pd.DataFrame(rows, columns=cols).to_csv(
                    out / "recovered.csv", index=False
                )
