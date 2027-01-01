"""Match FIREFLY stellar reddening and continuum S/N to the previous common bins."""

import hashlib
import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

p = import_module("37_pair_sfh")
out = p.run / "sfh_disagreement"


def extract(cache):
    out.mkdir(exist_ok=True)
    ids = pd.read_csv(p.out / "identifiers.csv")
    bins = np.load(p.out / "paired.npz")
    g = bins["galaxy"].astype(int)
    b = bins["bin_id"].astype(int)
    raw = {"galaxy": g, "bin_id": b, "radius": bins["radius"]}
    meta = {}
    for model in p.models:
        meta[model], parts = p.load(cache / model)
        info = parts[5760].reshape(-1, 138)[ids[model].to_numpy()]
        for j, key in enumerate(["mangaid", "plateifu"]):
            col = info[:, 20 * j : 20 * j + 20].copy().view("S20").ravel()
            np.testing.assert_array_equal(
                np.char.strip(col.astype(str)), ids[key].to_numpy()
            )
        lookup = ids.set_index("index")[model].to_dict()
        for name, start in [("ebv", 1703332800), ("snr", 6392401920)]:
            values = np.zeros(len(g))
            for i in np.unique(g):
                sl = slice(*np.searchsorted(g, [i, i + 1]))
                values[sl] = p.row(parts, start, lookup[i], (2800,))[b[sl]]
            ok = np.isfinite(values) & (values >= 0 if name == "ebv" else values > 0)
            meta[model][name + "_invalid"] = int((~ok).sum())
            raw[model + "_" + name] = np.where(ok, values, np.nan)
    meta["sha256"] = {
        f.name: hashlib.sha256(f.read_bytes()).hexdigest()
        for f in [
            p.out / "identifiers.csv",
            p.out / "paired.npz",
            p.out / "recent_by_galaxy.csv",
            p.src / "histories.parquet",
        ]
    }
    np.savez_compressed(out / "diagnostics.npz", **raw)
    (out / "sources.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    extract(Path(sys.argv[1]))
