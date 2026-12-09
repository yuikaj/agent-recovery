"""Bootstrap intervals that respect how the data is actually clustered.

Rollouts are not independent. Several replicates share a game, and a game that is
long or awkwardly laid out makes every replicate on it harder. Resampling
individual rollouts treats those repeats as if they were fresh evidence and
returns an interval far narrower than the data supports — narrow enough to turn
"this mechanism helped" into a claim the numbers cannot carry.

Resampling whole games, and taking each drawn game's replicates with it, keeps
the interval honest about the number of independent units, which is the count of
games rather than the count of rollouts.

The resampling itself now comes from ``notproven``, shared with ``judge-audit``,
``rag-evidence`` and ``injection-defense``. This project's own implementation
drew with :mod:`random` and read the percentiles off sorted draws by index;
``notproven`` draws with numpy and interpolates. The two agree to within
resampling noise but not digit for digit: recomputed through the new path, four
published bounds move by at most 0.014 and no verdict changes
(``tests/test_backfill_notproven.py`` holds both facts). The stored reports and
the README still carry the old figures until the scripts are re-run. What stays here is the
project-specific part: grouping rollouts by game, and the ``(estimate, low,
high)`` tuple the scripts were written against.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Callable, Sequence

from notproven import Interval, bootstrap

__all__ = ["Interval", "clustered_interval", "clustered_bootstrap",
           "format_effect", "crosses_zero"]


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def clustered_interval(
    values: Sequence[float],
    clusters: Sequence,
    statistic: Callable[[list[float]], float] = _mean,
    n_boot: int = 10_000,
    ci: float = 95.0,
    seed: int = 0,
    reference: float = 0.0,
) -> Interval:
    """A ``notproven.Interval``, resampling clusters with replacement.

    Clusters are ordered by ``repr``, never by insertion. Callers that collect
    results with ``as_completed`` hand them over in completion order, which
    varies run to run, and the resampling sequence follows the cluster order —
    so the same data produced intervals that differed in the third decimal
    between reruns. Caught by the provenance audit when the README quoted 0.116
    and the stored value was 0.114.
    """
    if len(values) != len(clusters):
        raise ValueError("values and clusters must be the same length")
    if not values:
        raise ValueError("nothing to bootstrap")

    grouped: dict[object, list[float]] = defaultdict(list)
    for v, c in zip(values, clusters):
        grouped[c].append(float(v))
    units = [grouped[k] for k in sorted(grouped, key=repr)]

    return bootstrap(
        units,
        lambda sample: statistic([v for unit in sample for v in unit]),
        n_boot=n_boot, seed=seed, ci=ci, reference=reference,
        obs_count=len,
    )


def clustered_bootstrap(
    values: Sequence[float],
    clusters: Sequence,
    statistic: Callable[[list[float]], float] = _mean,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Point estimate and percentile interval, as ``(estimate, low, high)``.

    The tuple form the scripts and stored reports use. New code should prefer
    :func:`clustered_interval`, whose ``verdict()`` carries the claim rule.
    """
    iv = clustered_interval(values, clusters, statistic, n_boot=n_boot,
                            ci=100.0 * (1.0 - alpha), seed=seed)
    return iv.point, iv.ci_low, iv.ci_high


def format_effect(estimate: float, low: float, high: float, digits: int = 3) -> str:
    """The one reporting format used everywhere, so nothing is quoted bare."""
    return f"{estimate:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"


def crosses_zero(low: float, high: float) -> bool:
    """Whether an interval permits no effect. If it does, do not claim one."""
    return low <= 0.0 <= high
