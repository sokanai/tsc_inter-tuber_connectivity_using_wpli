from __future__ import annotations

import numpy as np
import pandas as pd

from tsc_wpli.connectivity import distance_adjust_wpli
from tsc_wpli.primary_analysis import benjamini_hochberg, rank_biserial


def test_distance_adjustment_centres_and_scales_residuals() -> None:
    distances = np.linspace(10.0, 100.0, 30)
    wpli_values = 0.4 - 0.03 * np.log(distances) + np.linspace(-0.02, 0.02, 30)
    pairs = pd.DataFrame(
        {
            "Chan_A": [f"A{i}-A{i+1}" for i in range(30)],
            "Chan_B": [f"B{i}-B{i+1}" for i in range(30)],
            "wPLI": wpli_values,
            "Band": ["Beta"] * 30,
        }
    )
    distance_table = pairs[["Chan_A", "Chan_B"]].copy()
    distance_table["Distance"] = distances

    adjusted, r2 = distance_adjust_wpli(pairs, distance_table, min_valid_pairs=20)
    valid = adjusted["wPLI_adj_z"].dropna().to_numpy()
    assert valid.size == 30
    assert abs(float(np.mean(valid))) < 1e-10
    assert np.isclose(float(np.std(valid, ddof=1)), 1.0)
    assert "Beta" in r2


def test_rank_biserial_direction() -> None:
    target = np.array([4.0, 5.0, 6.0])
    reference = np.array([1.0, 2.0, 3.0])
    assert np.isclose(rank_biserial(target, reference), 1.0)


def test_bh_is_monotone_and_bounded() -> None:
    p = np.array([0.001, 0.01, 0.04, 0.2])
    q = benjamini_hochberg(p)
    assert np.all(np.isfinite(q))
    assert np.all((q >= 0) & (q <= 1))
    assert np.all(np.diff(q[np.argsort(p)]) >= -1e-12)
