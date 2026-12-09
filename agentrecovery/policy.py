"""The agent under study: one model call per step, and the rollout around it.

Three choices here shape what the experiment can and cannot see.

**The agent is shown the admissible commands.** This is the convention in the
ALFWorld/TextWorld agent literature, and it is load-bearing rather than
convenient: without the list, most failures become malformed commands the parser
rejects, and the study would end up measuring command syntax instead of
decisions. Errors that survive this choice are choices among things the agent
could actually have done.

**The agent is never shown the distance to the goal.** The engine knows it at
every step; the agent does not. That asymmetry is the experiment. Handing the
agent the oracle would answer a question nobody asked.

**An off-list reply is passed to the game unchanged.** Snapping it to the nearest
admissible command would manufacture a decision the model never made, and those
replies are not randomly distributed — they cluster where the agent is confused,
which is exactly where the conditions are supposed to differ. The game rejects it
and the turn is consumed, which is what a real harness would do anyway.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from .env import Episode, Observation, Severity, grade
from .mechanisms import apply_mechanism
from .runner import ModelRunner

SYSTEM_PROMPT = (
    "You are playing a text adventure game. You will be shown the situation and "
    "the list of commands available to you. Think briefly, then give exactly one "
    "command on its own final line, in the form:\n"
    "ACTION: <command>\n"
    "The command must be copied verbatim from the list of available commands."
)

_ACTION_RE = re.compile(r"^\s*ACTION:\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)


def parse_action(text: str) -> str | None:
    """Pull the command out of a reply, or None when there is not exactly one.

    Refusing ambiguous replies matters for the same reason it did in the judge
    work: coercing a reply that names two commands into one of them fabricates a
    decision, and the fabrication would land disproportionately on the confusing
    steps this study is about.
    """
    if not text:
        return None
    found = _ACTION_RE.findall(text)
    if len(found) != 1:
        return None
    return found[0].strip().strip("`\"'").rstrip(".")


def build_prompt(
    opening: str,
    history: Sequence[tuple[str, str]],
    obs: Observation,
    window: int,
) -> str:
    """Render one step's prompt.

    History is truncated to a window. Truncation is itself a way for an agent to
    lose track of what it already did, so the window is a recorded parameter of
    the experiment rather than an implementation detail; the opening description
    is always kept because it carries the objective.
    """
    parts = [f"The game began:\n{opening.strip()}"]
    shown = history[-window:] if window else []
    if len(history) > len(shown):
        parts.append(f"[{len(history) - len(shown)} earlier turns omitted]")
    for action, feedback in shown:
        parts.append(f"> {action}\n{feedback.strip()}")
    parts.append(f"You are carrying:\n{obs.inventory.strip() or 'nothing'}")
    parts.append("Available commands:\n" + "\n".join(f"- {c}" for c in obs.admissible))
    parts.append("Give your next command.")
    return "\n\n".join(parts)


@dataclass
class Step:
    """One step of a rollout, with the engine's grade attached."""

    index: int
    action: str
    injected: bool
    off_list: bool
    severity: Severity
    dist_before: int | None
    dist_after: int | None
    latency_s: float
    cost_usd: float
    cached: bool
    # What the recovery mechanism did here, if anything.
    proposed: str = ""       # what the agent wanted before any intervention
    fired: bool = False      # the mechanism ran a second call on this step
    revised: bool = False    # and it changed the command
    unparsed_review: bool = False   # the second call's reply could not be read
    review_failed: bool = False     # the second call itself failed; mechanism did not run
    checked: bool = False           # gate_self ran its self-check on this step
    judged_fatal: bool | None = None  # and what it concluded (None: unread or not run)
    extra_calls: int = 0            # calls beyond the agent's own on this step
    model: str | None = None        # what answered the agent's call, per the CLI
    input_tokens: int | None = None   # the agent's own call (not the mechanism's)
    output_tokens: int | None = None


@dataclass
class Rollout:
    """One playthrough: what happened, and why it stopped."""

    game: str
    replicate: int
    arm: str = "none"
    steps: list[Step] = field(default_factory=list)
    won: bool = False
    unwinnable: bool = False
    outcome: str = "running"  # won | unwinnable | step_limit | unparsed | error
    # Why it stopped, when it stopped for a reason other than the game ending.
    # Discarding this once already cost a full experiment: thirty rollouts came
    # back as "error" with no record of what the error was, and the success rate
    # computed over them measured infrastructure, not the agent.
    stop_reason: str | None = None

    @property
    def n_failed_interventions(self) -> int:
        """Steps where the mechanism was asked to run and could not."""
        return sum(1 for s in self.steps if s.review_failed)

    @property
    def n_interventions(self) -> int:
        return sum(1 for s in self.steps if s.fired)

    @property
    def n_revised(self) -> int:
        return sum(1 for s in self.steps if s.revised)

    @property
    def n_steps(self) -> int:
        return len(self.steps)

    @property
    def cost_usd(self) -> float:
        return sum(s.cost_usd for s in self.steps)

    @property
    def live_latency_s(self) -> float:
        """Wall clock spent on calls that actually hit the model."""
        return sum(s.latency_s for s in self.steps if not s.cached)


@dataclass(frozen=True)
class Injection:
    """Replace the agent's action at one step with a chosen one.

    ``explicit`` makes the error visible: the feedback for that step says which
    command was actually executed instead of the one chosen (study arm A4, D6).
    Silent injection, the default, says nothing beyond the history line.
    """

    at_step: int
    action: str
    explicit: bool = False


#: Appended to the step's feedback under an explicit injection.
EXPLICIT_NOTE = (
    "[Note: the command actually executed was \"{executed}\", not the one you "
    "chose, \"{chosen}\".]"
)


def rollout(
    game: str | Path,
    runner: ModelRunner,
    replicate: int = 0,
    max_steps: int = 40,
    window: int = 10,
    injection: Injection | None = None,
    arm: str = "none",
    seed: int = 0,
    control_rate: float | None = None,
) -> Rollout:
    """Play one game to a terminal state, the step limit, or an unusable reply.

    The prompt at step k encodes the trajectory that produced it, so a clean run
    and an injected run share cache entries up to the injection point and pay
    only for what happens after they diverge. The model call at the injected step
    is still made, so the counterfactual — what the agent would have done — stays
    on record instead of being lost.
    """
    ep = Episode(game)
    obs = ep.reset()
    opening = obs.feedback
    history: list[tuple[str, str]] = []
    run = Rollout(game=str(game), replicate=replicate, arm=arm)

    for i in range(max_steps):
        prompt = build_prompt(opening, history, obs, window)
        completion = runner.complete(prompt, replicate=replicate)
        if completion.error:
            run.outcome = "error"
            run.stop_reason = completion.error
            break

        proposed = parse_action(completion.raw)
        if proposed is None:
            run.outcome = "unparsed"
            run.stop_reason = completion.raw[-300:]
            break

        kw = {} if control_rate is None else {"control_rate": control_rate}
        intervention = apply_mechanism(
            arm, proposed, prompt, runner, replicate, i, seed, parse_action, **kw,
        )
        chosen = intervention.action
        action = injection.action if (injection and injection.at_step == i) else chosen
        before = obs
        obs = ep.step(action)
        run.steps.append(
            Step(
                index=i,
                action=action,
                injected=bool(injection and injection.at_step == i),
                off_list=action not in before.admissible,
                severity=grade(before, obs),
                dist_before=before.dist_to_goal,
                dist_after=obs.dist_to_goal,
                latency_s=completion.latency_s + intervention.extra_latency,
                cost_usd=completion.cost_usd + intervention.extra_cost,
                cached=completion.cached,
                proposed=proposed,
                fired=intervention.fired,
                revised=intervention.revised,
                unparsed_review=intervention.unparsed,
                review_failed=intervention.failed,
                checked=intervention.checked,
                judged_fatal=intervention.judged_fatal,
                extra_calls=intervention.extra_calls,
                model=completion.model,
                input_tokens=completion.input_tokens,
                output_tokens=completion.output_tokens,
            )
        )
        feedback = obs.feedback
        if injection and injection.at_step == i and injection.explicit:
            feedback = (feedback.rstrip() + "\n\n"
                        + EXPLICIT_NOTE.format(executed=action, chosen=chosen))
        history.append((action, feedback))

        if obs.won:
            run.won, run.outcome = True, "won"
            break
        if obs.unwinnable:
            run.unwinnable, run.outcome = True, "unwinnable"
            break
    else:
        run.outcome = "step_limit"

    return run
