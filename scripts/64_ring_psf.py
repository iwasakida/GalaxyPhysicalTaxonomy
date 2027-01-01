"""Deliberately broaden the images, keeping the objects and apertures fixed."""

from importlib import import_module

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

stats = import_module("57_ff_results")
phot = import_module("55_crossmatch")
out = stats.out


def main():
    d = pd.read_csv(out / "diagnostics.csv")
    targets = ["delta_nuv_w1", "delta_w3_w1", "delta_w3_nuv"]
    u = (
        d.dropna(subset=targets + ["delta_ring_bd", "delta_ew"])
        .copy()
        .reset_index(drop=True)
    )
    rows = []
    for psf in [8, 10, 12]:
        flux = []
        for r in u.itertuples():
            row = {}
            for layer in phot.bands:
                path = out / "images" / f"{r.plateifu}_{layer}.fits"
                row.update(phot.measure(r, layer, path, psf))
            flux.append(row)
        f = pd.DataFrame(flux)
        for a, b in [("nuv", "w1"), ("w3", "w1"), ("w3", "nuv")]:
            key = "delta_" + a + "_" + b
            delta = stats.ratio(f, a + "_outer", b + "_outer", 3) - stats.ratio(
                f, a + "_inner", b + "_inner", 3
            )
            u[key + str(psf)] = delta
            if psf == 8:
                np.testing.assert_allclose(delta, u[key], atol=1e-10)
    all_keys = [k + str(psf) for k in targets for psf in (8, 10, 12)]
    g = u.dropna(subset=all_keys)
    for psf in [8, 10, 12]:
        for k in targets:
            for x, c in [("delta_ew", "delta_ring_bd"), ("delta_ring_bd", "delta_ew")]:
                rows.append(
                    [
                        psf,
                        k,
                        x,
                        len(g),
                        *stats.partial(g[[k + str(psf), x, c]].values, g.block),
                    ]
                )
    pd.DataFrame(rows, columns=["psf", "target", "predictor", "n", "rho", "lo", "hi", "p"]).to_csv(
        out / "psf_check.csv", index=False
    )
    u[["mangaid", "block"] + all_keys].to_csv(out / "psf_measurements.csv", index=False)


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
