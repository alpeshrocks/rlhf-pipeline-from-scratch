"""Bootstrap intervals over prompts."""

from __future__ import annotations

import numpy as np


def mean_ci(values: list[float], n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean and 95% percentile bootstrap interval."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return (float("nan"), float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boots = arr[idx].mean(axis=1)
    return (float(arr.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))


def paired_diff_ci(
    a: list[float], b: list[float], n_boot: int = 2000, seed: int = 0
) -> tuple[float, float, float]:
    """Mean of a - b over the same prompts, with a 95% bootstrap interval."""
    if len(a) != len(b):
        raise ValueError("paired samples must have the same length")
    return mean_ci([x - y for x, y in zip(a, b, strict=True)], n_boot, seed)
