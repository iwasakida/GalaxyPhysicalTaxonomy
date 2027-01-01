"""Extract matched DR17 MILES SSP mixtures, retaining both annuli."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits

root = Path(__file__).resolve().parents[1]
run = root / "runs/scale-v1"
out = run / "radial_sfh"
out.mkdir(exist_ok=True)
cache = Path(sys.argv[1])
manifest = json.loads((cache / "ranges.json").read_text())
parts = {}
for start, end, sha in manifest["parts"]:
    path = cache / str(start)
    assert (
        path.stat().st_size == end - start
        and hashlib.sha256(path.read_bytes()).hexdigest() == sha
    )
    parts[start] = np.memmap(path, mode="r", dtype="u1")


def row(start, i, cols):
    size = 2800 * cols * 4
    pos = i * size
    step = 64 * 1024**2
    key = start + pos // step * step
    offset = pos % step
    data = parts[key][offset : offset + size]
    if len(data) < size:
        data = np.concatenate([data, parts[key + step][: size - len(data)]])
    return data.view(">f4").reshape(2800, cols)


with fits.open(root.parent / "MaNGA_GasStellarMetallicity/raw/miles.fits") as f:
    info = parts[5760].view(f[1].data.dtype)
    ids = {}
    for col in ["PLATEIFU", "MANGAID"]:
        ids[col.lower()] = np.char.strip(info[col].astype(str))
        assert np.array_equal(ids[col.lower()], np.char.strip(f[1].data[col]))
index = pd.DataFrame(ids).reset_index()
path = run / "axis_physics/coordinates.parquet"
digest = hashlib.sha256(path.read_bytes()).hexdigest()
assert (
    digest == json.loads((path.parent / "audit.json").read_text())["sha256"][path.name]
)
d = pd.read_parquet(path).merge(
    index, on=["plateifu", "mangaid"], validate="one_to_one"
)
assert len(d) == 3443 and d.mangaid.is_unique
bins = []
bad = 0
for i in sorted(d["index"]):
    geo = row(2880000, i, 5)
    radius = geo[:, 3]
    ring = ((radius >= 0.3) & (radius < 0.6)) | ((radius >= 1.2) & (radius < 1.5))
    ok = ring & (geo[:, 0] >= 0)
    a = row(3506829120, i, 24)[ok].reshape(-1, 8, 3)
    weight = a[:, :, 2]
    valid = (
        (weight >= 0).all(1)
        & np.isclose(weight.sum(1), 1, atol=1e-4)
        & np.isfinite(a).all((1, 2))
    )
    bad += int((~valid).sum())
    if valid.any():
        b = np.column_stack(
            [
                np.full(valid.sum(), i, dtype=np.float32),
                geo[ok][valid][:, [0, 3]],
                a[valid].reshape(-1, 24),
            ]
        )
        bins.append(b)
arr = np.vstack(bins)
assert np.unique(arr[:, :2], axis=0).shape[0] == len(arr)
np.savez_compressed(
    out / "annuli.npz",
    galaxy=arr[:, 0].astype("i2"),
    bin_id=arr[:, 1].astype("i2"),
    radius=arr[:, 2],
    ssp=arr[:, 3:].reshape(-1, 8, 3),
)
d.to_parquet(out / "matched.parquet", index=False)
manifest.update(
    coordinates_sha256=digest, invalid_bins=bad, valid_bins=len(arr), matched=len(d)
)
(out / "source.json").write_text(json.dumps(manifest, indent=2))
print(len(arr), bad)
