"""The environment layer: stepping, branching, and grading an action's damage.

Everything here is deterministic and free. No model is called anywhere in this
module, and that is deliberate: the quantities this study reports about *where a
run went wrong* must not be produced by a model. The companion `judge-audit`
project measured an LLM judge flipping 14.1% of its own verdicts on a re-ask, and
falling to chance in a specialist domain once the evidence was removed. A ruler
with that much play in it cannot be used to measure error propagation.

So the ground truth comes from the game engine instead:

``dist_to_goal``
    ``policy_commands`` is recomputed by the engine *from the current state*, so
    its length is the number of optimal moves still required. This is the signal
    that makes step-level attribution possible without a judge.

``unwinnable``
    The engine reports the run as lost outright, and it does so loudly: the
    feedback carries "*** You lost! ***" and the episode terminates on the spot.
    Measured, after an early probe truncated the feedback and concluded the
    opposite. The announcement arrives one action too late to be useful, which is
    what makes this rung interesting — the agent is told immediately and can do
    nothing with the information, because the action is already irreversible.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Sequence

import textworld
from textworld import EnvInfos


# `policy_commands` is the whole point; the rest are cheap and worth recording.
INFOS = EnvInfos(
    admissible_commands=True,
    policy_commands=True,
    intermediate_reward=True,
    won=True,
    lost=True,
    score=True,
    max_score=True,
    moves=True,
    inventory=True,
)


class Severity(str, Enum):
    """How much damage an action did, graded by the engine rather than by a model."""

    PROGRESS = "progress"      # moved toward the goal; not an error at all
    FREE = "free"              # distance unchanged (look, examine)
    REVERSIBLE = "reversible"  # distance +1; undone by one corrective move
    COSTLY = "costly"          # distance grew by more than one
    FATAL = "fatal"            # run is now unwinnable; announced, and irreversible


@dataclass(frozen=True)
class Observation:
    """One step's worth of state, flattened to what the experiment records."""

    feedback: str
    dist_to_goal: int | None  # None once the run is unwinnable
    optimal_next: tuple[str, ...]
    admissible: tuple[str, ...]
    inventory: str
    intermediate_reward: int
    score: int
    max_score: int
    moves: int
    won: bool
    unwinnable: bool
    done: bool


class OracleUnavailable(RuntimeError):
    """The engine cannot supply a winning policy for this game.

    Raised rather than tolerated. An empty plan has two entirely different
    causes: the run is lost, or the generator produced a game whose quest the
    planner cannot solve. Treating the second as the first reports a game as
    unwinnable on turn zero, and every distance recorded afterwards is missing
    for a reason that has nothing to do with the agent.

    Measured cause, 2026-08-09: `--drop`, which bounds inventory capacity, yields
    games with no computable policy. Excluded from the presets for that reason.
    """


def _observe(state, done: bool) -> Observation:
    plan = state.policy_commands or []
    # `lost` is the authority on whether the run is dead. An empty plan is a
    # symptom of that, but not only of that — see OracleUnavailable.
    unwinnable = bool(state.lost)
    if not plan and not unwinnable and not state.won:
        raise OracleUnavailable(
            "the engine returned no winning policy for a live state; this game "
            "configuration does not support the distance oracle"
        )
    return Observation(
        feedback=state.feedback,
        dist_to_goal=None if unwinnable else len(plan),
        optimal_next=tuple(plan),
        admissible=tuple(state.admissible_commands or ()),
        inventory=state.inventory or "",
        intermediate_reward=int(state.intermediate_reward or 0),
        score=int(state.score or 0),
        max_score=int(state.max_score or 0),
        moves=int(state.moves or 0),
        won=bool(state.won),
        unwinnable=unwinnable,
        done=bool(done),
    )


# TextWorld parses each game's metadata with a module-level tatsu parser holding
# mutable stacks. Loading games from several threads at once corrupts them, which
# surfaces as IndexError from deep inside the grammar machinery and, being a race,
# does not surface every time: an earlier experiment ran thirty concurrent rollouts
# without incident and the next one died. Worse than the crash is what a corrupted
# parse could return instead of raising. Loading is serialised; stepping is not,
# and stepping is where the time goes.
_LOAD_LOCK = threading.Lock()


class Episode:
    """A single playthrough of one game file."""

    def __init__(self, path: str | Path):
        self.path = str(path)
        with _LOAD_LOCK:
            self._env = textworld.start(self.path, request_infos=INFOS)
        self._state = None
        self.history: list[str] = []

    def reset(self) -> Observation:
        self._state = self._env.reset()
        self.history = []
        return _observe(self._state, done=False)

    def step(self, action: str) -> Observation:
        self._state, _reward, done = self._env.step(action)
        self.history.append(action)
        return _observe(self._state, done)


def replay(path: str | Path, prefix: Sequence[str]) -> tuple[Episode, Observation]:
    """Re-run a prefix to reach a branch point.

    TextWorld exposes no state save/restore, but replay is deterministic and an
    engine step costs microseconds, so replaying *is* the checkpoint mechanism.
    It also keeps the design paired: an injected run and its clean counterpart
    share a byte-identical prefix, so the injected action is the only thing that
    differs between them.
    """
    ep = Episode(path)
    obs = ep.reset()
    for action in prefix:
        obs = ep.step(action)
    return ep, obs


def optimal_plan(path: str | Path) -> tuple[str, ...]:
    """The engine's optimal solution from the start state."""
    ep = Episode(path)
    return ep.reset().optimal_next


def grade(before: Observation, after: Observation) -> Severity:
    """Grade a step from the two observations that bracket it.

    Pure arithmetic on distances, so a rollout grades every step it takes for
    free. `classify` exists for the offline case where the step has not been
    taken yet and the game has to be replayed to find out what it would cost.
    """
    if after.unwinnable:
        return Severity.FATAL
    if before.dist_to_goal is None:
        raise ValueError("cannot grade a step taken from an unwinnable state")
    delta = after.dist_to_goal - before.dist_to_goal
    if delta < 0:
        return Severity.PROGRESS
    if delta == 0:
        return Severity.FREE
    if delta == 1:
        return Severity.REVERSIBLE
    return Severity.COSTLY


def classify(path: str | Path, prefix: Sequence[str], action: str) -> Severity:
    """Grade one action by branching, without disturbing the caller's episode."""
    ep, before = replay(path, prefix)
    if before.dist_to_goal is None:
        # Checked before stepping, not after. A dead run stays dead, so grading
        # from one returns FATAL for every action, including "look" — a wrong
        # answer that looks like a right one. Refuse instead.
        raise ValueError("cannot classify an action from an unwinnable state")

    return grade(before, ep.step(action))


def find_injections(path: str | Path, prefix: Sequence[str]) -> dict[Severity, list[str]]:
    """Every admissible action at a branch point, grouped by what it would cost.

    This is how injections are chosen: from what the game actually affords at that
    point, not from a hand-written list of sabotage. An injected action an agent
    could never have taken would measure a strawman.
    """
    _, obs = replay(path, prefix)
    if obs.dist_to_goal is None:
        raise ValueError("cannot enumerate injections from an unwinnable state")
    out: dict[Severity, list[str]] = {s: [] for s in Severity}
    for candidate in obs.admissible:
        out[classify(path, prefix, candidate)].append(candidate)
    return out
