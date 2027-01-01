from importlib import import_module

import numpy as np

pair = import_module("37_pair_sfh")
comp = import_module("38_sfh_compare")


def test_physical_weights_and_swapped_mass():
    ssp = np.zeros((4, 8, 3))
    ssp[:, 0, 0] = [0, 1, 0, 1]
    ssp[:, 0, 2] = 1
    data = {
        "galaxy": np.repeat(13, 4),
        "radius": np.array([0.4, 0.5, 1.3, 1.4]),
        "area": np.array([1, 3, 3, 1]),
        "logmass": np.log10([[1, 4], [4, 1], [4, 1], [1, 4]]),
        "miles": ssp,
        "mastar": ssp,
    }
    p = comp.profiles(data).set_index(["model", "method"])
    assert p["index"].eq(13).all()
    for key, expected in [
        ("equal", 0),
        ("area", 0.5),
        ("mass", 0.6),
        ("other_mass", -0.6),
    ]:
        np.testing.assert_allclose(p.loc[("miles", key), "recent_delta"], expected)
    np.testing.assert_allclose(p.loc[("mastar", "mass"), "recent_delta"], -0.6)


def test_mass_per_spaxel():
    valid, err = pair.check_mass(
        np.array([[8, 9], [7, -9999], [6, 6]]), np.array([10, 1, 0])
    )
    assert valid.tolist() == [True, False, False]
    np.testing.assert_allclose(err, 0)


def test_age_boundaries():
    ssp = np.zeros((1, 8, 3))
    ssp[0, :4, 0] = np.log10([0.1, 1, 4, 8])
    ssp[0, :4, 2] = [0.2, 0.3, 0.1, 0.4]
    np.testing.assert_allclose(comp.fractions(ssp), [[0.2, 0.3, 0.1, 0.4]])
