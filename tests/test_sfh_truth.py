from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pandas as pd

img = import_module("47_sfh_imaging")
mock = import_module("49_sfh_mock")
swap = import_module("51_sfh_swap")


def test_elliptical_aperture_and_colour():
    row = SimpleNamespace(
        cx=2, cy=2, pa=0, ba=0.5, pixel_scale_x=1, effective_radius_arcsec=2
    )
    r = img.radius(row, (5, 5))
    assert r[3, 2] == 0.5 and r[2, 3] == 1
    np.testing.assert_allclose(img.colour(np.array([10.0, 1.0, 0.1])), [-2.5, -2.5])


def test_injections_and_recovery():
    d = pd.DataFrame(
        {
            "young_inner": [0.01],
            "young_outer": [0.02],
            "metal": [-0.2],
            "metal_grad": [0.1],
        }
    )
    w = mock.truth(d)
    assert w.min() >= 0
    t = mock.templates("fsps")
    proj = (t.mean(0), *np.linalg.qr(t / t.mean(0)))
    est = mock.recover(w.reshape(-1, w.shape[-1]) @ t.T, proj).reshape(-1, 2)
    np.testing.assert_allclose(est[:, 1] - est[:, 0], mock.contrasts, atol=1e-6)


def test_component_replacement():
    young = np.array([[0.1, 0.2], [0.4, 0.2]])
    frac = np.array([0.1, 0.2])
    flux = young + np.array([[0.9, 0.9], [0.8, 0.8]])
    np.testing.assert_allclose(swap.replace(flux, young, frac, frac), flux)
    np.testing.assert_allclose(
        swap.replace(flux, young, frac, frac[::-1]), [[1.0, 1.2], [1.1, 1.0]]
    )
