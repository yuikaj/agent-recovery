"""Bootstrap intervals that respect how the data is actually clustered.

Rollouts are not independent. Several replicates share a game, and a game that is
long or awkwardly laid out makes every replicate on it harder. Resampling
individual rollouts treats those repeats as if they were fresh evidence and
returns an interval far narrower than the data supports — narrow enough to turn
"this mechanism helped" into a claim the numbers cannot carry.

Resampling whole games, and taking each drawn game's replicates with it, keeps
the interval honest about the number of independent units, which is the count of
games rather than the count of rollouts.
"""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Callable, Sequence


def clustered_bootstrap(
    values: Sequence[float],
    clusters: Sequence,
    statistic: Callable[[list[float]], float] = lambda xs: sum(xs) / len(xs),
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Point estimate and percentile interval, resampling clusters with replacement.

    Returns (estimate, low, high).
    """
    if len(values) != len(clusters):
        raise ValueError("values and clusters must be the same length")
    if not values:
        raise ValueError("nothing to bootstrap")

    grouped: dict[object, list[float]] = defaultdict(list)
    for v, c in zip(values, clusters):
        grouped[c].append(float(v))
    # Sorted, not insertion-ordered. Callers that collect results with
    # `as_completed` hand them over in completion order, which varies run to run,
    # and the resampling sequence follows the key order — so the same data
    # produced intervals that differed in the third decimal between reruns. Caught
    # by the provenance audit when the README quoted 0.116 and the stored value
    # was 0.114.
    keys = sorted(grouped, key=repr)

    point = statistic([float(v) for v in values])
    rng = random.Random(seed)
    draws = []
    for _ in range(n_boot):
        sample: list[float] = []
        for _ in range(len(keys)):
            sample.extend(grouped[keys[rng.randrange(len(keys))]])
        draws.append(statistic(sample))
    draws.sort()
    lo = draws[int(alpha / 2 * n_boot)]
    hi = draws[int((1 - alpha / 2) * n_boot)]
    return point, lo, hi


def format_effect(estimate: float, low: float, high: float, digits: int = 3) -> str:
    """The one reporting format used everywhere, so nothing is quoted bare."""
    return f"{estimate:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"


def crosses_zero(low: float, high: float) -> bool:
    """Whether an interval permits no effect. If it does, do not claim one."""
    return low <= 0.0 <= high
