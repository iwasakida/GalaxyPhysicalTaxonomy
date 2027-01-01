"""Re-evaluate exceptionally large branches serially with a larger memory budget."""

import ast
from importlib import import_module
from pathlib import Path

f = import_module("56_ff_recovery")
import sys

import numpy as np
import pandas as pd
from ff_search import search

if __name__ == "__main__":
    cases = set()
    for line in Path(sys.argv[1]).read_text().splitlines():
        if line.startswith("bounded "):
            cases.add(ast.literal_eval(line[8 : line.index(")") + 1])[:3])
    f.v = (
        pd.read_parquet(f.mock.out / "imaging.parquet")
        .query("all_fixed_flip")
        .sort_values("mangaid")
    )
    f.mass = np.load(f.mock.out / "injections.npz")["mass"]
    f.spectra = {n: f.mock.templates(n) for n in f.mock.f.libs}
    f.ff.fitter = f.dust.fitter = search
    f.configs = [f.setup("m11", "MILES", True), f.setup("MaStar", "gold", True)]
    for cfg in f.configs:
        cfg[0].branch_limit = 100000
    rows = []
    for gid, name, contrast in sorted(cases):
        (i,) = np.where(f.v.mangaid == gid)[0]
        (j,) = np.where(f.mock.contrasts == contrast)[0]
        rows.extend(f.worker((int(i), int(j), name)))
        print(gid, name, contrast, flush=True)
    pd.DataFrame(
        rows, columns=pd.read_csv(f.out / "expanded.csv", nrows=0).columns
    ).to_csv(f.out / "retry.csv", index=False)
