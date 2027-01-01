"""Paired controlled FIREFLY experiment. Run from project root."""

import multiprocessing as mp
import os
import sys
import time
from functools import lru_cache
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

out = Path(__file__).resolve().parents[1] / "runs/scale-v1/ff_uv_ir"
src = out / "firefly"
sys.path.insert(0, str(src / "python"))
os.environ.update(
    FF_DIR=str(src),
    STELLARPOPMODELS_DIR=str(src / "stellar_population_models"),
    OPENBLAS_NUM_THREADS="1",
    VECLIB_MAXIMUM_THREADS="1",
)
import firefly_dust as dust
import firefly_fitter as ff
import firefly_library as fl
import firefly_models as fm
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

mock = import_module("49_sfh_mock")
wave = np.asarray(fm.airtovac(mock.wave.copy()))
law = dust.dust_calzetti_py


@lru_cache(2048)
def curve(e):
    return np.array(law(e, wave))


dust.dust_calzetti_py = lambda e, w: curve(e)


def setup(model, lib, full=False):
    s = fm.StellarPopulationModel(
        SimpleNamespace(vdisp=0),
        None,
        None,
        models=model,
        model_libs=[lib],
        age_limits=[0, 13.5],
        downgrade_models=False,
        write_results=False,
    )
    original = pd.read_table

    def read(*args, **kw):
        if kw.pop("delim_whitespace", False):
            kw["sep"] = r"\s+"
        return original(*args, **kw)

    try:
        pd.read_table = read
        w, x, a, z = s.get_model(
            lib, "kr", s.deltal_libs[0], 0, wave, wave * 0 + 2000, 0
        )
    finally:
        pd.read_table = original
    a, z = np.array(a), np.array(z)
    idx = np.unique(
        [
            np.argmin(np.log10(a / t) ** 2 + (np.log10(z) - m) ** 2)
            for t in mock.ages
            for m in [-0.7, 0, 0.25]
        ]
    )
    if full:
        idx = np.arange(len(a))
    print(lib, len(a), len(idx), flush=True)
    pd.DataFrame({"age": a[idx], "metal": z[idx]}).to_csv(
        out / (lib + ("_full" if full else "") + "_grid.csv"), index=False
    )
    return s, interp1d(w, np.array(x)[idx])(wave), a[idx], z[idx]


def fit(y, err, att, config):
    s, x, a, z = config
    e, free = dust.determine_attenuation(
        wave, y, err, fl.normalise_spec(y, x)[0], s, a, z
    )
    res = [e]
    for attenuation in (free, att):
        norm, fac = fl.normalise_spec(y, x * attenuation)
        weights, chi, _ = ff.fitter(wave, y, err, norm, s)
        mass = fl.light_weights_to_mass(weights[[np.argmin(chi)]], fac)[1]
        res.append(mass[0, (a > 0.1000001) & (a <= 1.000001)].sum())
    return res


def worker(task):
    i, j, name = task
    r = v.iloc[i]
    rng = np.random.default_rng(4741 + i)
    rows = []
    for k, side in enumerate(["inner", "outer"]):
        for cfg in configs:
            cfg[0].case = (r.mangaid, name, float(mock.contrasts[j]), side)
        e = r["ebv_" + side]
        sn = r["snr_" + side]
        att = curve(e)
        y = (spectra[name] @ mass[j, i, k]) * att
        y /= np.median(y)
        err = np.ones(len(y)) / sn
        y += err * rng.normal(size=len(y))
        rows.append(
            [r.mangaid, r.block, name, mock.contrasts[j], side, e, sn]
            + [value for c in configs for value in fit(y, err, att, c)]
        )
    return rows


if __name__ == "__main__":
    v = (
        pd.read_parquet(mock.out / "imaging.parquet")
        .query("all_fixed_flip")
        .sort_values("mangaid")
    )
    data = np.load(mock.out / "injections.npz")
    assert np.array_equal(v.mangaid, data["mangaid"])
    mass = data["mass"]
    spectra = {n: mock.templates(n) for n in mock.f.libs}
    mode = sys.argv[1] if len(sys.argv) > 1 else "paired"
    assert mode in ("paired", "full", "check", "reference", "expanded")
    if mode in ("full", "check", "expanded"):
        from ff_search import search

        ff.fitter = dust.fitter = search
    configs = [
        setup("m11", "MILES", mode in ("full", "reference", "expanded")),
        setup("MaStar", "gold", mode in ("full", "reference", "expanded")),
    ]
    t = time.time()
    tasks = [(i, j, name) for i in range(len(v)) for name in spectra for j in range(5)]
    # One prespecified case per galaxy for the full-grid sensitivity run.
    if mode in ("check", "full", "reference"):
        order = np.random.default_rng(8312).permutation(len(v))
        tasks = [(i, j % 5, mock.f.libs[j // 5 % 2]) for i, j in enumerate(order)]
        if mode == "reference":
            tasks = tasks[:3]
    rows = []
    with mp.get_context("fork").Pool(
        9 if mode == "expanded" else 6 if mode == "paired" else 3
    ) as pool:
        for i, pair in enumerate(pool.imap(worker, tasks)):
            rows.extend(pair)
            if (i + 1) % (
                100 if mode in ("paired", "expanded") else 10
            ) == 0 or i + 1 == len(tasks):
                print(i + 1, time.time() - t, flush=True)
                pd.DataFrame(
                    rows,
                    columns=["mangaid", "block", "source", "true", "side", "ebv", "snr"]
                    + [
                        l + "_" + k
                        for l in ("miles", "mastar")
                        for k in ("ebv", "free", "known")
                    ],
                ).to_csv(out / (mode + ".csv"), index=False)
