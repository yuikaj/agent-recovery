"""Tests for the two pure-Python layers that fail without raising.

A bootstrap that resamples the wrong unit still returns an interval, and a
narrower one, which is the direction that manufactures findings. An action parser
that guesses still returns an action, and the guess lands on exactly the confused
steps the study is about. Neither would show up as an error.
"""

from __future__ import annotations

import pytest

from agentrecovery.policy import parse_action
from agentrecovery.stats import clustered_bootstrap, crosses_zero, format_effect


def test_clustering_widens_the_interval_versus_ignoring_it():
    """The whole reason `stats.py` exists.

    Five identical replicates per game carry no more information than one, but a
    bootstrap that resamples rows cannot tell the difference and reports an
    interval as if it had five times the evidence. Constructed so the two
    disagree: within-game variance is zero and between-game variance is large.
    """
    games = list(range(8))
    values = [1.0 if g < 4 else 0.0 for g in games for _ in range(5)]
    clusters = [g for g in games for _ in range(5)]

    _, lo, hi = clustered_bootstrap(values, clusters, seed=1)
    _, naive_lo, naive_hi = clustered_bootstrap(values, list(range(len(values))), seed=1)

    assert (hi - lo) > 2 * (naive_hi - naive_lo), (
        "clustering by game must be much wider than treating each rollout as "
        "independent; if it is not, the resampling unit is wrong"
    )


def test_estimate_is_the_plain_mean_and_interval_contains_it():
    values = [1.0, 0.0, 1.0, 1.0, 0.0, 0.0]
    clusters = [1, 1, 2, 2, 3, 3]
    est, lo, hi = clustered_bootstrap(values, clusters, seed=0)
    assert est == pytest.approx(0.5)
    assert lo <= est <= hi


def test_bootstrap_is_reproducible_and_converged():
    """Same seed reproduces exactly; a different seed lands in the same place.

    Two earlier versions of this test asserted that changing the seed changes the
    interval. That is testing the noise. Percentiles over ten thousand resamples
    are supposed to converge, so two seeds agreeing is the property working, not
    failing. What is worth pinning is that a rerun is byte-identical, and that the
    answer does not depend on which seed was picked.
    """
    clusters = [g for g in range(10) for _ in range(2)]
    values = [float(g % 3 == 0) for g in clusters]

    a = clustered_bootstrap(values, clusters, seed=7)
    assert a == clustered_bootstrap(values, clusters, seed=7)

    b = clustered_bootstrap(values, clusters, seed=8)
    assert a[0] == b[0]
    assert abs(a[1] - b[1]) <= 0.1 and abs(a[2] - b[2]) <= 0.1


def test_mismatched_lengths_raise_rather_than_zip_short():
    """`zip` would silently drop the tail and report on a subset of the data."""
    with pytest.raises(ValueError):
        clustered_bootstrap([1.0, 0.0, 1.0], [1, 1])


def test_crosses_zero_and_formatting():
    assert crosses_zero(-0.067, 0.233)
    assert not crosses_zero(0.02, 0.31)
    assert format_effect(0.7, 0.367, 0.967) == "0.700 [0.367, 0.967]"


@pytest.mark.parametrize("reply,expected", [
    ("thinking...\nACTION: go north", "go north"),
    ("ACTION: cook red potato with stove\n", "cook red potato with stove"),
    ("action: go east", "go east"),
    ("ACTION: `take knife from counter`", "take knife from counter"),
])
def test_parse_action_extracts_a_single_command(reply, expected):
    assert parse_action(reply) == expected


@pytest.mark.parametrize("reply", [
    "",
    "I would go north.",                       # no ACTION line at all
    "ACTION: go north\nACTION: go south",      # two candidates, no basis to choose
])
def test_parse_action_refuses_rather_than_guesses(reply):
    """Returning something here would fabricate a decision the model never made."""
    assert parse_action(reply) is None
