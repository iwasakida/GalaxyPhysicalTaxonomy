from importlib import import_module

import numpy as np
import pandas as pd
import pytest

sfh = import_module("33_sfh_test")


def write_example(tmp_path, monkeypatch, bad=False):
    monkeypatch.setattr(sfh, "out", tmp_path)
    pd.DataFrame({"index": [1, 2], "strict": [True, True]}).to_parquet(
        tmp_path / "matched.parquet"
    )
    mixtures = np.zeros((19, 8, 3), dtype=np.float32)
    mixtures[:, :4, 0] = np.log10([0.1, 1, 4, 8])
    mixtures[:, :4, 2] = [0.1, 0.2, 0.3, 0.4]
    mixtures[5:10, :4, 2] = [0.2, 0.4, 0.2, 0.2]
    if bad:
        mixtures[0, 0, 2] = 0.9
    np.savez(
        tmp_path / "annuli.npz",
        ssp=mixtures,
        galaxy=np.repeat([1, 2], [10, 9]),
        radius=np.repeat([0.4, 1.3, 0.4, 1.3], [5, 5, 5, 4]),
    )


def test_sfh_boundaries_direction_and_minimum_bins(tmp_path, monkeypatch):
    write_example(tmp_path, monkeypatch)
    data = sfh.assemble()
    assert data["index"].tolist() == [1]
    np.testing.assert_allclose(
        data[[f"{w}_delta" for w in sfh.windows]].values,
        [[0.1, 0.2, -0.1, -0.2]],
        atol=1e-6,
    )


def test_sfh_reject_invalid_mixture(tmp_path, monkeypatch):
    write_example(tmp_path, monkeypatch, bad=True)
    with pytest.raises(AssertionError):
        sfh.assemble()
