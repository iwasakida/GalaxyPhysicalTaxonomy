"""Within-library positive controls, matched noise, local and 3x S/N."""

from importlib import import_module

f = import_module("56_ff_recovery")
import multiprocessing as mp

import numpy as np
import pandas as pd
from ff_search import search


def remap(config):
    _, x, a, z = config

    def group(age):
        return (age > 0.1000001) * 1 + (age > 1.000001) * 1

    idx = [
        np.argmin(
            (np.log10(a / t)) ** 2
            + (np.log10(z) - m) ** 2
            + 100 * (group(a) != group(t))
        )
        for t in f.mock.ages
        for m in f.mock.metals
    ]
    np.testing.assert_array_equal(
        group(a[idx]), group(np.repeat(f.mock.ages, len(f.mock.metals)))
    )
    return x[idx].T


def run_task(task):
    i, j, fac = task
    f.v = base.copy()
    f.v[["snr_inner", "snr_outer"]] *= fac
    return [row + [fac] for n in f.spectra for row in f.worker((i, j, n))]


if __name__ == "__main__":
    base = (
        pd.read_parquet(f.mock.out / "imaging.parquet")
        .query("all_fixed_flip")
        .sort_values("mangaid")
    )
    f.mass = np.load(f.mock.out / "injections.npz")["mass"]
    f.ff.fitter = f.dust.fitter = search
    f.configs = [f.setup("m11", "MILES"), f.setup("MaStar", "gold")]
    f.spectra = {n: remap(c) for n, c in zip(["miles", "mastar"], f.configs)}
    tasks = [
        (i, j % 5, fac)
        for i, j in enumerate(np.random.default_rng(8312).permutation(len(base)))
        for fac in (1, 3)
    ]
    with mp.get_context("fork").Pool(2) as pool:
        rows = []
        for i, pair in enumerate(pool.imap(run_task, tasks)):
            rows.extend(pair)
            if i % 50 == 0:
                print(i, flush=True)
    pd.DataFrame(
        rows,
        columns=["mangaid", "block", "source", "true", "side", "ebv", "snr"]
        + [l + "_" + k for l in ("miles", "mastar") for k in ("ebv", "free", "known")]
        + ["factor"],
    ).to_csv(f.out / "control.csv", index=False)
