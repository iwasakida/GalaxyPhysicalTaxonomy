"""Verify the printed selection table and the primary denominators."""

import re
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
out = root / "runs/scale-v1/sfh_controls"
tex = (root / "paper/radial-histories/manuscript.tex").read_text()
d = pd.read_csv(out / "predictions.csv")
assert len(d) == 3860 and len(d.query("truth==0")) == 770
assert d.groupby("mangaid").source.nunique().eq(2).all()
assert d.groupby("mangaid").truth.nunique().eq(1).all()
rows = [line for line in tex.splitlines() if line.startswith(("Input &", "Fitted &"))]
assert len(rows) == 6
for line in rows:
    label, minimum, *numbers = (
        line.rstrip(chr(92)).replace(chr(92) + "%", "").replace(",", "").split(" & ")
    )
    mode = "free" if label == "Fitted" else "known"
    sign = np.sign(d["miles_" + mode])
    same = sign.eq(np.sign(d["mastar_" + mode])) & sign.ne(0)
    keep = (
        same
        & (abs(d["miles_" + mode]) >= int(minimum) / 100)
        & (abs(d["mastar_" + mode]) >= int(minimum) / 100)
    )
    good = keep & d.truth.ne(0)
    expected = [
        str(good.sum()),
        f"{100 * good.sum() / 3090:.1f}",
        f"{100 * (sign[good] == np.sign(d.truth[good])).mean():.1f}",
        f"{100 * keep[d.truth.eq(0)].mean():.1f}",
    ]
    assert numbers == expected, (numbers, expected)
v = pd.read_csv(out.parent / "sfh_models/recent_by_galaxy.csv")
cols = [m + "_" + q for m in ["miles", "mastar"] for q in ["equal", "area", "mass"]]
assert [(v[cols].min(axis=1) > x).sum() for x in [0, 0.01, 0.05]] == [1066, 708, 163]
assert (v[cols].max(axis=1) < 0).sum() == 96
used = set(re.findall(r"\\citep\{([^}]*)\}", tex))
refs = set(re.findall(r"\\bibitem\[.*?\]\{(.*?)\}", tex))
assert set(",".join(used).split(",")) == refs
print("Table 1, consensus counts, paired IDs and bibliography keys verified.")
