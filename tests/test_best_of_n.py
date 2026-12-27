from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from rlhf_scratch.best_of_n import bon_curve, bon_kl, expected_best_of_n


def test_endpoints() -> None:
    proxy = [0.1, 0.9, 0.5, 0.3]
    gold = [1.0, 2.0, 3.0, 4.0]
    assert expected_best_of_n(proxy, gold, 1) == pytest.approx(np.mean(gold))
    assert expected_best_of_n(proxy, gold, 4) == pytest.approx(2.0)


def test_matches_monte_carlo() -> None:
    rng = np.random.default_rng(0)
    proxy = rng.normal(size=20)
    gold = rng.normal(size=20)
    exact = expected_best_of_n(proxy.tolist(), gold.tolist(), 5)
    picks = []
    for _ in range(40_000):
        idx = rng.choice(20, 5, replace=False)
        picks.append(gold[idx[np.argmax(proxy[idx])]])
    assert exact == pytest.approx(float(np.mean(picks)), abs=0.02)


@settings(max_examples=50, deadline=None)
@given(st.lists(st.floats(-5, 5), min_size=8, max_size=8, unique=True))
def test_oracle_curve_never_decreases(values: list[float]) -> None:
    curve = bon_curve([values], [values], (1, 2, 4, 8))
    means = [curve[n][0] for n in (1, 2, 4, 8)]
    assert all(b >= a - 1e-9 for a, b in itertools.pairwise(means))


def test_kl_formula() -> None:
    assert bon_kl(1) == 0.0
    assert bon_kl(64) == pytest.approx(math.log(64) - 63 / 64)
    with pytest.raises(ValueError, match="n must be"):
        expected_best_of_n([1.0], [1.0], 2)
