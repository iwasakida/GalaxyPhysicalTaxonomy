from importlib import import_module

import numpy as np
import pandas as pd

scores = import_module("68_sfh_scores")


def test_threshold_abstains_for_null_and_opposite_signs():
    a = np.array([0.0, 0.01, 0.1, -0.1])
    b = np.array([0.2, 0.01, -0.2, -0.2])
    np.testing.assert_array_equal(scores.policy(a, b, 0), [False, True, False, True])
    np.testing.assert_array_equal(
        scores.policy(a, b, 0.03), [False, False, False, True]
    )


def test_threshold_selects_first_admissible_and_handles_no_solution():
    d = pd.DataFrame(
        {"truth": [0.1] * 101 + [0.0] * 12, "miles_free": [0.12] * 101 + [0.03] * 12}
    )
    d["mastar_free"] = d.miles_free
    assert scores.choose(d, "free") == 0.04
    d["mastar_free"] *= -1
    assert np.isinf(scores.choose(d, "free"))


def test_resampling_preserves_repeated_pairs():
    g = pd.DataFrame({"block": [1, 1, 2, 2, 3, 3]})
    np.testing.assert_allclose(
        scores.interval(g, np.array([1, 0] * 3)), [0.5, 0.5, 0.5]
    )
