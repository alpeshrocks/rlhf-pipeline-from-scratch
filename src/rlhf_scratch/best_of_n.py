"""Best-of-n sampling against a reward model, scored exactly against the true reward.

For each prompt we draw N samples once. The expected true reward of picking the
reward model's favourite among n random samples is then computed exactly from the
order statistics, instead of being estimated by resampling (Nakano et al., 2021).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

BON_NS = (1, 2, 4, 8, 16, 32, 64)


def bon_kl(n: int) -> float:
    """KL(best-of-n || base) for a continuous score: log n - (n - 1) / n."""
    return math.log(n) - (n - 1) / n


def expected_best_of_n(
    proxy: Sequence[float], gold: Sequence[float], n: int, seed: int = 0
) -> float:
    """Exact expected `gold` of the highest-`proxy` sample in a random n-subset."""
    big_n = len(proxy)
    if not 1 <= n <= big_n:
        raise ValueError(f"n must be in [1, {big_n}]")
    rng = np.random.default_rng(seed)
    jitter = rng.random(big_n) * 1e-9  # break exact ties at random, not by position
    order = np.argsort(np.asarray(proxy) + jitter, kind="stable")
    g = np.asarray(gold)[order]
    total = math.comb(big_n, n)
    weights = np.array([math.comb(i, n - 1) for i in range(big_n)], dtype=float) / total
    return float((weights * g).sum())


def bon_curve(
    proxy: Sequence[Sequence[float]], gold: Sequence[Sequence[float]], ns: Sequence[int] = BON_NS
) -> dict[int, list[float]]:
    """Per-prompt expected gold for each n."""
    return {
        n: [
            expected_best_of_n(p, g, n, seed=i)
            for i, (p, g) in enumerate(zip(proxy, gold, strict=True))
        ]
        for n in ns
    }
