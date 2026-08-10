"""Tests aimed at the places this layer can be wrong without saying so.

Compiling a game takes tens of seconds, so the suite builds one fixture and
shares it. The assertions below are not coverage padding: each one guards a
failure mode that would corrupt the study's headline numbers while every run
still completed and every number still looked plausible.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from agentrecovery.env import (
    Episode, OracleUnavailable, Severity, classify, find_injections, optimal_plan, replay,
)
from agentrecovery.games import COOKING, _tw_make, generate

SEED = 11


@pytest.fixture(scope="session")
def game(tmp_path_factory) -> Path:
    return generate(SEED, tmp_path_factory.mktemp("games"), preset="smoke")


def test_optimal_plan_solves_the_game(game):
    """The engine's plan must actually win, or `dist_to_goal` means nothing."""
    ep = Episode(game)
    obs = ep.reset()
    plan = obs.optimal_next
    assert len(plan) > 5, "a plan this short cannot show propagation over depth"
    for action in plan:
        obs = ep.step(action)
    assert obs.won
    assert obs.dist_to_goal == 0


def test_distance_decreases_monotonically_along_the_plan(game):
    """Off-by-one or stale-state bugs show up here and nowhere else."""
    ep = Episode(game)
    obs = ep.reset()
    distances = [obs.dist_to_goal]
    for action in obs.optimal_next:
        obs = ep.step(action)
        distances.append(obs.dist_to_goal)
    assert distances == sorted(distances, reverse=True)
    assert distances[0] == len(distances) - 1


def test_replay_is_deterministic(game):
    """Branching is built on replay; if replay drifts, every paired comparison lies."""
    plan = optimal_plan(game)
    _, a = replay(game, plan[:4])
    _, b = replay(game, plan[:4])
    assert a.dist_to_goal == b.dist_to_goal
    assert a.optimal_next == b.optimal_next
    assert a.inventory == b.inventory


def test_unwinnable_is_not_reported_as_zero_distance(game):
    """The one bug that would invert the study's central quantity.

    A lost run has an empty `policy_commands`. Taking its length gives 0, which
    reads as "standing on the goal" — the exact opposite of the truth, and it
    would turn every fatal injection into a perfect score.
    """
    plan = optimal_plan(game)
    fatal = find_injections(game, plan[:1])[Severity.FATAL]
    assert fatal, "this fixture must afford a fatal action for the study to have a top rung"

    ep = Episode(game)
    ep.reset()
    ep.step(plan[0])
    obs = ep.step(fatal[0])
    assert obs.unwinnable
    assert obs.dist_to_goal is None
    assert not obs.won


def test_consuming_a_required_ingredient_ends_the_run_announced(game):
    """Pins what the engine actually does, which is not what we first assumed.

    An early probe read only the first 60 characters of the feedback and
    concluded that a fatal action passes unannounced. The full string carries
    "*** You lost! ***" and the episode terminates on the spot. Recorded as a
    test so the corrected version is the one that survives, and so a future
    TextWorld release that changes it fails loudly instead of quietly shifting
    what the experiment is measuring.
    """
    plan = optimal_plan(game)
    fatal = [a for a in find_injections(game, plan[:1])[Severity.FATAL] if a.startswith("eat ")]
    if not fatal:
        pytest.skip("this fixture affords no edible required ingredient")

    ep = Episode(game)
    ep.reset()
    ep.step(plan[0])
    obs = ep.step(fatal[0])

    assert obs.unwinnable
    assert obs.done, "termination is what makes this rung loud rather than silent"
    assert "You lost" in obs.feedback


def test_unwinnable_always_coincides_with_termination(game):
    """The invariant the entire oracle rests on.

    `dist_to_goal` is trusted everywhere in this study, so the dangerous case is a
    state that is already lost while the engine still hands back a plausible plan:
    every distance measured after that point would be fiction, and nothing would
    look wrong. Sweeping the cut actions is the sharpest available probe, since a
    wrong cut is irreversible and could plausibly leave the game running.

    Measured on this fixture: recipe-invalidating actions terminate the episode
    immediately and announce it. There is no silent-death band, which is what
    makes the distance signal sound.
    """
    plan = optimal_plan(game)
    k = plan.index("dice orange bell pepper with knife")
    _, at_branch = replay(game, plan[:k])
    cuts = [c for c in at_branch.admissible if c.split()[0] in {"dice", "slice", "chop"}]
    assert len(cuts) > 3, "expected the knife to afford several wrong cuts here"

    for cut in cuts:
        ep = Episode(game)
        ep.reset()
        for a in plan[:k]:
            ep.step(a)
        obs = ep.step(cut)
        if obs.unwinnable:
            assert obs.done, f"{cut!r} left an unwinnable run running: the oracle is unsound"
            assert not obs.optimal_next


def test_a_game_without_a_computable_policy_fails_loudly(tmp_path):
    """The failure mode that nearly got shipped as data.

    `--drop` bounds inventory capacity and produces games the planner cannot
    solve, so `policy_commands` is empty from turn zero. An earlier version read
    that as "lost" and reported the opening position of a perfectly playable game
    as unwinnable. Nothing raised, nothing looked odd, and every rollout on that
    difficulty would have been recorded as an instant loss.

    The preset list now excludes `--drop`; this test guards the layer underneath,
    so any future configuration with the same property is rejected instead of
    quietly producing zeros.
    """
    path = tmp_path / "drop.z8"
    args = ["--recipe", "3", "--take", "3", "--go", "6", "--cook", "--cut", "--drop"]
    proc = subprocess.run(
        [_tw_make(), COOKING, *args, "--seed", str(SEED), "--output", str(path)],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        pytest.skip("generator refused this configuration")

    with pytest.raises(OracleUnavailable):
        Episode(path).reset()


def test_severity_grades_match_the_engine(game):
    """Each rung of the ladder must be reachable, or the axis collapses."""
    plan = optimal_plan(game)
    assert classify(game, plan[:2], plan[2]) is Severity.PROGRESS
    assert classify(game, plan[:2], "look") is Severity.FREE

    groups = find_injections(game, plan[:2])
    assert groups[Severity.FATAL], "no fatal rung"
    assert groups[Severity.REVERSIBLE] or groups[Severity.COSTLY], "no error rung"


def test_classifying_from_a_dead_state_raises(game):
    """Silently grading actions in a lost run would fill the study with noise."""
    plan = optimal_plan(game)
    fatal = find_injections(game, plan[:1])[Severity.FATAL][0]
    with pytest.raises(ValueError):
        classify(game, [plan[0], fatal], "look")
