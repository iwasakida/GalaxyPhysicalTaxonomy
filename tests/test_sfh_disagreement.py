from importlib import import_module

import numpy as np
import pandas as pd

m = import_module("43_sfh_causes")
sn = import_module("44_sfh_snr")


def test_reversals_and_ties():
    x = np.array(
        [
            [1, 1, 1, 1, 1, 1],
            [1, 1, 1, -1, -1, -1],
            [1, -1, 1, 1, -1, 1],
            [1, -1, 1, 1, 1, 1],
            [0, 1, 1, 1, 1, 1],
        ],
        float,
    )
    d = pd.DataFrame(
        x,
        columns=[
            f"{model}_{key}"
            for model in ["miles", "mastar"]
            for key in ["equal", "area", "mass"]
        ],
    )
    d["six_min"] = x.min(1)
    d["six_max"] = x.max(1)
    d["miles_other_mass"] = d.miles_mass
    d["mastar_other_mass"] = d.mastar_mass
    t = m.classify(d)
    assert t.category.tolist() == ["agree", "model_only", "weight_only", "both", "tie"]
    assert t.fixed_flip.tolist() == [False, True, False, True, False]
    assert t.strong.tolist() == [False, True, True, True, False]


def test_recompute_weighting():
    g = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    y = np.array([0, 1, 0.4, 0.4, 0, 0, 0.5, 0.5])
    w = np.array([3, 1, 1, 1, 1, 1, 1, 1])
    assert sn.mixed(g, np.array([y, np.ones(len(g)), y * w, w]), 4).tolist() == [
        True,
        False,
    ]
