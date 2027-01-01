"""Paired removal of low-S/N bins against random thinning within each annulus."""

from importlib import import_module

import numpy as np
import pandas as pd

m = import_module("43_sfh_causes")
out = m.out
frac = import_module("38_sfh_compare").fractions


def mixed(g, w, n):
    means = np.array([np.bincount(g, weights=u, minlength=n) for u in w])
    means = means[::2] / np.maximum(means[1::2], 1e-30)
    diff = means[:, 1::2] - means[:, ::2]
    return (diff.min(axis=0) <= 0) & (diff.max(axis=0) >= 0)


def main():
    d = (
        pd.read_parquet(out / "diagnosis.parquet")
        .sort_values("index")
        .reset_index(drop=True)
    )
    a = np.load(m.diag.p.out / "paired.npz")
    b = np.load(out / "diagnostics.npz")
    for k in ("galaxy", "radius", "bin_id"):
        np.testing.assert_array_equal(a[k], b[k])
    keep = np.isin(a["galaxy"], d["index"])
    g = np.searchsorted(d["index"], a["galaxy"][keep]) * 2 + (a["radius"][keep] >= 1.2)
    order = np.argsort(g, kind="stable")
    g = g[order]
    sn = b["miles_snr"][keep][order]
    n = 2 * len(d)
    weights = []
    for j, model in enumerate(["miles", "mastar"]):
        y = frac(a[model])[keep, 1][order]
        for weight in (
            np.ones(len(g)),
            a["area"][keep][order].astype(float),
            10.0 ** a["logmass"][keep, j][order].astype(float),
        ):
            weights.extend([y * weight, weight])
    w = np.array(weights)
    base = mixed(g, w, n)
    np.testing.assert_array_equal(base, d.mixed.to_numpy())
    rng = np.random.default_rng(42)
    counts = np.bincount(g, minlength=n)
    start = np.cumsum(counts) - counts
    rows = []
    for cut in [5, 10]:
        good = sn >= cut
        left = np.bincount(g[good], minlength=n)
        eligible = left.reshape(-1, 2).min(1) >= 5
        clean = mixed(g[good], w[:, good], n)
        trial = []
        for _ in range(100):
            # Select exactly the retained count in each ring.
            perm = np.argsort(g + rng.random(len(g)))
            idx = perm[np.arange(len(g)) - start[g] < left[g]]
            sim = mixed(g[idx], w[:, idx], n)
            trial.append(sim)
        rand = np.mean(trial, axis=0)
        for name, mask in [
            ("all", eligible),
            ("mixed", eligible & base),
            ("agree", eligible & ~base),
        ]:
            delta = (clean.astype(float) - rand)[mask]
            rows.append(
                [
                    cut,
                    name,
                    mask.sum(),
                    base[mask].sum(),
                    clean[mask].sum(),
                    rand[mask].mean(),
                    delta.mean(),
                    *m.prev.interval(delta, d.block[mask]),
                ]
            )
        d[f"sn{cut}_eligible"] = eligible
        d[f"sn{cut}_mixed"] = np.where(eligible, clean, np.nan)
        d[f"sn{cut}_random_rate"] = np.where(eligible, rand, np.nan)
    d[["mangaid", "mixed", *[k for k in d if k.startswith(("sn5_", "sn10_"))]]].to_csv(
        out / "snr_cases.csv", index=False
    )
    tab = pd.DataFrame(
        rows,
        columns=[
            "cut",
            "group",
            "n",
            "original_mixed",
            "kept_mixed",
            "random_fraction",
            "diff",
            "lo",
            "hi",
        ],
    )
    tab.to_csv(out / "snr_check.csv", index=False)
    print(tab.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
