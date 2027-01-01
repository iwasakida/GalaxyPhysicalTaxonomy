from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pandas as pd
from ff_search import clip, search
from scipy.stats import sigmaclip

phot = import_module("55_crossmatch")
stats = import_module("57_ff_results")
cv = import_module("61_uv_validation")


def test_clipped_chis():
    r = np.random.default_rng(4).normal(size=(20, 300))
    r[:, 25:29] *= 11
    expected = [sigmaclip(x, 3, 3) for x in r]
    scores, mask = clip(r)
    np.testing.assert_allclose(scores, [np.dot(x, x) for x, _, _ in expected])
    for row, (_, lo, hi), ok in zip(r, expected, mask):
        np.testing.assert_array_equal(ok, (row > lo) & (row < hi))


def test_mixed_minimum():
    x = np.random.default_rng(4).normal(size=(7, 180))
    y = (x[1] + x[3]) / 2
    w, chi, _ = search(
        np.arange(len(y)), y, np.ones_like(y), x, SimpleNamespace(case="test")
    )
    np.testing.assert_allclose(w @ x, y[None, :], atol=1e-10)
    assert abs(chi[0]) < 1e-9


def test_aperture_and_upper_limits():
    a = np.full((96, 96), 5.0)
    a[48, 48] += 19
    mask = np.zeros_like(a)
    mask[45:51, 45:51] = 1
    assert np.isclose(phot.aperture(a, mask, 1.5)[0], 19)
    d = pd.DataFrame(
        {
            "a": [4.0, -3.0, 1.0],
            "a_sn": [4.0, -1.0, 2.0],
            "b": [2.0, 2.0, 1.0],
            "b_sn": [4.0, 4.0, 5.0],
        }
    )
    result = stats.ratio(d, "a", "b", 3)
    assert np.isclose(result[0], np.log10(2)) and result[1:].isna().all()


def test_block_exclusion():
    d = pd.DataFrame({"block": np.repeat(np.arange(6), 4), "x": np.arange(24)})
    d["y"] = 1 + 2 * d.x
    d.loc[d.block == 1, "y"] += 100
    np.testing.assert_allclose(cv.predict(d, "y", ["x"])[4:8], 1 + 2 * np.arange(4, 8))
