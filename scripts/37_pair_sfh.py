"""Pair DR17 FIREFLY bins and check total versus per-spaxel masses."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

run = Path(__file__).resolve().parents[1] / "runs/scale-v1"
src = run / "radial_sfh"
out = run / "sfh_models"
models = ["miles", "mastar"]


def load(cache):
    meta = json.loads((cache / "ranges.json").read_text())
    pieces = {}
    for start, end, sha in meta["parts"]:
        p = cache / str(start)
        assert (
            p.stat().st_size == end - start
            and hashlib.sha256(p.read_bytes()).hexdigest() == sha
        )
        pieces[start] = np.memmap(p, mode="r", dtype="u1")
    return meta, pieces


def row(parts, start, i, shape, dtype=">f4"):
    size = int(np.prod(shape)) * np.dtype(dtype).itemsize
    step = 64 * 1024**2
    n, offset = divmod(i * size, step)
    key = start + n * step
    data = parts[key][offset : offset + size]
    if len(data) < size:
        data = np.concatenate([data, parts[key + step][: size - len(data)]])
    return data.view(dtype).reshape(shape)


def check_mass(logs, area):
    valid = np.isfinite(logs).all(1) & (logs > -90).all(1) & (area > 0)
    error = np.abs(logs[valid, 1] - logs[valid, 0] - np.log10(area[valid]))
    return valid, error


def main(cache):
    out.mkdir(exist_ok=True)
    meta, parts = {}, {}
    d = pd.read_parquet(src / "matched.parquet")
    lookup = {}
    cross = d[["mangaid", "plateifu", "index"]].copy()
    for model in models:
        meta[model], parts[model] = load(cache / model)
        identifiers = parts[model][5760].reshape(-1, 138)
        cols = {}
        for j, name in enumerate(["mangaid", "plateifu"]):
            column = identifiers[:, 20 * j : 20 * j + 20].copy().view("S20").ravel()
            cols[name] = np.char.strip(column.astype(str))
        link = pd.DataFrame(cols).reset_index(names=model)
        cross = cross.merge(link, on=["mangaid", "plateifu"], validate="one_to_one")
        assert len(cross) == len(d)
        lookup[model] = dict(zip(cross["index"], cross[model], strict=True))
    assert cross["index"].eq(cross.miles).all()
    cross.to_csv(out / "identifiers.csv", index=False)
    old = np.load(src / "annuli.npz")
    galaxy = old["galaxy"]
    assert np.all(np.diff(galaxy) >= 0)
    n = len(galaxy)
    sfh = np.empty_like(old["ssp"])
    area = np.empty(n, dtype=int)
    logs = np.empty((n, 2, 2), dtype=float)
    for i in np.unique(galaxy).astype(int):
        sl = slice(*np.searchsorted(galaxy, [i, i + 1]))
        ids = old["bin_id"][sl]
        geo = row(parts["mastar"], 2880000, lookup["mastar"][i], (2800, 5))[ids]
        np.testing.assert_array_equal(geo[:, 0], ids)
        np.testing.assert_allclose(geo[:, 3], old["radius"][sl], atol=1e-6)
        sfh[sl] = row(parts["mastar"], 3506829120, lookup["mastar"][i], (2800, 8, 3))[
            ids
        ]
        maps = []
        for j, model in enumerate(models):
            maps.append(row(parts[model], 604045440, lookup[model][i], (6400,), ">i2"))
            logs[sl, j] = row(parts[model], 1823569920, lookup[model][i], (2800, 4))[
                ids
            ][:, [0, 2]]
        np.testing.assert_array_equal(*maps)
        area[sl] = np.bincount(maps[0][maps[0] >= 0], minlength=2800)[ids]
    w = sfh[:, :, 2]
    ok = (
        np.isfinite(sfh).all((1, 2))
        & (w >= 0).all(1)
        & np.isclose(w.sum(1), 1, atol=1e-4)
    )
    meta["matched_miles_bins"] = n
    meta["invalid_mastar_sfh"] = int((~ok).sum())
    for j, model in enumerate(models):
        valid, error = check_mass(logs[:, j], area)
        meta[model].update(
            invalid_mass=int((~valid).sum()), max_log_error=float(error.max())
        )
        assert error.max() < 1e-4
        ok &= valid
    meta["paired_bins"] = int(ok.sum())
    meta["input_sha256"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [src / "annuli.npz", src / "matched.parquet", src / "comparison.csv"]
    }
    np.savez_compressed(
        out / "paired.npz",
        galaxy=galaxy[ok],
        bin_id=old["bin_id"][ok],
        radius=old["radius"][ok],
        area=area[ok].astype("i2"),
        logmass=logs[ok, :, 1].astype("f4"),
        miles=old["ssp"][ok],
        mastar=sfh[ok],
    )
    (out / "audit.json").write_text(json.dumps(meta, indent=2))
    print(n, ok.sum(), meta["invalid_mastar_sfh"])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
