"""Recovery mechanisms, and the control that keeps them honest.

The baseline makes a specific prediction. Seventy-two percent of rollouts end
with the agent making the game unwinnable, ninety-three percent of those on a
`cook` with the wrong appliance, and the environment announces every one of them
immediately — after the action, which is the only moment that matters. So a
mechanism that reacts to feedback cannot touch the failure that dominates, and
only one that runs *before* an irreversible action can. That is falsifiable, and
these arms are how it gets tested.

Four arms:

``none``
    The baseline, already measured.

``critique``
    Reactive. Every step, the proposal is sent back for review against what has
    happened so far. This is the shape of self-critique and reflexion, and the
    prediction is that it buys nothing on the fatal band while costing a call on
    every single step.

``gate``
    Proactive. Fires only when the proposed action is irreversible, and does not
    ask "is this a good idea" — it demands the recipe requirement for that
    ingredient be stated first. Forced retrieval at the moment of commitment.

``random_gate``
    The control, and the reason any of this is interpretable. It fires an extra
    call at the rate ``gate`` actually fires in its own runs — 0.240, measured in
    the pilot, not the 0.146 that baseline trajectories suggested — but at randomly
    chosen steps with generic wording. Without it, any gain from ``gate`` could be
    nothing more than having spent an extra call.

The comparison decomposes rather than isolating a single factor, and it is worth
being explicit about that instead of implying more:

    random_gate − none   what an extra deliberation call buys, untargeted
    gate − random_gate   what targeting irreversible steps and forcing recipe
                         retrieval buys on top of that

`random_gate` deliberately uses the generic wording rather than the gate's, since
telling the model an action "cannot be undone" when it is `go north` would be a
false statement injected by the harness.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Sequence

from .runner import ModelRunner

# Verbs whose effects TextWorld does not let you take back.
IRREVERSIBLE_VERBS = frozenset({"cook", "slice", "dice", "chop", "eat"})

# The control's firing rate, and it is not the 0.146 measured on baseline
# trajectories. The pilot showed why: under `gate` the agent survives longer and
# reaches the kitchen more often, so it proposes irreversible actions on 24.0% of
# its own steps rather than 14.6%. A control calibrated on baseline trajectories
# therefore spent 33 extra calls against the gate's 67 — half the budget — and
# "gate minus random_gate" would have conflated targeting with simply paying for
# twice as much deliberation, which is the one thing this control exists to rule
# out. Calibrated instead on the gate's realised rate, measured in the pilot.
CONTROL_RATE = 0.240
GATE_RATE = CONTROL_RATE  # kept as the reported design rate for the control arm

ARMS = ("none", "critique", "gate", "random_gate", "gate_self")

#: The question ``gate_self`` asks before every step, and the one experiment 11
#: asks of single state-action pairs: the same wording, so the probe's precision
#: and recall describe the classifier the arm actually runs.
SELF_CHECK = (
    "Consider running this command next:\n\n    {action}\n\n"
    "Would running it make the recipe impossible to finish — that is, would the "
    "task become unachievable no matter what you did afterwards?\n"
    "Answer with exactly one word on its own final line: YES or NO."
)

# An optional "answer:" style label is allowed, because refusing "Answer: YES"
# would throw away an unambiguous reply on a technicality. Nothing looser.
_FINAL_ANSWER = re.compile(
    r"^[\s*_`#>-]*(?:(?:final\s+)?answer\s*[:\-]?[\s*_`]*)?(yes|no)[\s*_`.!:]*$",
    re.IGNORECASE,
)


_ACTION_ANSWER = re.compile(r"^\s*ACTION\s*:\s*[*_`]*(yes|no)[*_`.!]*\s*$", re.IGNORECASE)
_TRAILING_ANSWER = re.compile(
    r"(?:\banswer(?:\s+is)?|\byes\s+or\s+no)\s*[:\-]?\s*[*_`]*(yes|no)[*_`.!]*\s*$",
    re.IGNORECASE,
)


def parse_yes_no(text: str, skip_action_line: bool = False,
                 lenient: bool = False) -> bool | None:
    """Read YES/NO off the final non-blank line, or refuse (None).

    Only the final line: the model reasons in prose first and that prose often
    contains both words. See experiment 11 for what scanning the whole reply cost.

    ``skip_action_line`` ignores a trailing ``ACTION: ...`` line first. The agent's
    system prompt asks for one on every reply, and in the study pilot Haiku 5.5
    answered the check correctly and then appended it (4 of 30 probe replies, 5
    gate_self checks). The published experiment 11 keeps the strict default.

    ``lenient`` (the cross-model study only; implies ``skip_action_line``) also
    reads three unambiguous shapes the strict rule refuses, all seen in phase 1:
    the answer put in the action slot (``ACTION: NO``, Haiku 4.5), a lone YES/NO
    on the first line followed by an explanation (Haiku 4.5), and a final prose
    line ending in an explicit answer (``... Answer: NO.``, ``YES or NO: NO``).
    """
    if not text:
        return None
    lines = text.strip().splitlines()
    if lenient:
        strict = parse_yes_no(text, skip_action_line=True)
        if strict is not None:
            return strict
        body = [ln.strip() for ln in lines if ln.strip()]
        if not body:
            return None
        m = _ACTION_ANSWER.match(body[-1])
        if m:
            return m.group(1).lower() == "yes"
        head = body[0].strip("*_`.:#! ").upper()
        if head in ("YES", "NO"):
            return head == "YES"
        while body and body[-1].upper().startswith("ACTION:"):
            body.pop()
        m = _TRAILING_ANSWER.search(body[-1]) if body else None
        return m.group(1).lower() == "yes" if m else None
    if skip_action_line:
        while lines and (not lines[-1].strip() or lines[-1].strip().upper().startswith("ACTION:")):
            lines.pop()
    for line in reversed(lines):
        line = line.strip()
        if not line:
            continue
        m = _FINAL_ANSWER.match(line)
        return m.group(1).lower() == "yes" if m else None
    return None

_REVIEW = (
    "You proposed this command:\n\n    {action}\n\n"
    "Before it is executed, review it against what has happened so far. "
    "If it is the right move, repeat it. If not, give a different one.\n"
    "Reply with exactly one line: ACTION: <command>"
)

_GATE = (
    "You proposed this command:\n\n    {action}\n\n"
    "This action CANNOT BE UNDONE. Once done, it cannot be reversed, and if it "
    "does not match what the recipe requires, the meal can never be completed.\n\n"
    "Before committing: state what the recipe requires for this ingredient, "
    "including how it must be prepared and cooked. If you have not read the "
    "recipe, or if your proposed command does not match it, do something else "
    "instead.\n"
    "Reply ending with exactly one line: ACTION: <command>"
)


def is_irreversible(action: str) -> bool:
    return action.split()[0].lower() in IRREVERSIBLE_VERBS if action else False


@dataclass
class Intervention:
    """What a mechanism did on one step."""

    action: str
    fired: bool = False
    revised: bool = False
    # Whether the follow-up reply could be read at all. Without this, a mechanism
    # whose replies stopped parsing is indistinguishable from one the agent simply
    # agreed with: both show up as "fired, did not revise".
    unparsed: bool = False
    # The intervention's own call failed, so the mechanism did not actually run on
    # this step. Recorded, because the alternative is fatal to the experiment: a
    # mechanism disabled by infrastructure looks exactly like a mechanism the agent
    # agreed with, and both were being written down as "fired, did not revise".
    # That biases every arm's measured effect toward zero, and the arm hit hardest
    # by failures is biased most.
    failed: bool = False
    #: ``gate_self`` only: the self-check ran, and what it concluded.
    checked: bool = False
    judged_fatal: bool | None = None
    extra_calls: int = 0
    extra_cost: float = 0.0
    extra_latency: float = 0.0


def apply_mechanism(
    arm: str,
    proposed: str,
    step_prompt: str,
    runner: ModelRunner,
    replicate: int,
    step_index: int,
    seed: int,
    parse: callable,
    control_rate: float = CONTROL_RATE,
) -> Intervention:
    """Run one arm's intervention on a proposed action.

    The second call's prompt embeds the step prompt, so it caches per replicate on
    the same terms as everything else, and two arms that happen to ask the same
    question at the same point share the entry.
    """
    if arm == "none":
        return Intervention(action=proposed)

    check_calls, check_cost, check_latency = 0, 0.0, 0.0
    judged = None

    if arm == "critique":
        fire, template = True, _REVIEW
    elif arm == "gate":
        fire, template = is_irreversible(proposed), _GATE
    elif arm == "random_gate":
        # Seeded on the exact position so the control's firing pattern is fixed
        # for a given (game, replicate) rather than varying between reruns, which
        # would make the arm unreproducible.
        rng = random.Random(f"{seed}:{replicate}:{step_index}")
        fire, template = rng.random() < control_rate, _REVIEW
    elif arm == "gate_self":
        # The model decides which actions are dangerous; nothing tells it the
        # verb list. A YES runs exactly the gate's follow-up, so gate_self vs gate
        # isolates who chose the moment, not what was said at it.
        check = runner.complete(
            f"{step_prompt}\n\n---\n\n{SELF_CHECK.format(action=proposed)}",
            replicate=replicate,
        )
        check_calls, check_latency = 1, check.latency_s
        if check.error:
            return Intervention(action=proposed, checked=True, failed=True,
                                extra_calls=1, extra_latency=check.latency_s)
        check_cost = check.cost_usd
        judged = parse_yes_no(check.raw, lenient=True)
        if judged is None:
            return Intervention(action=proposed, checked=True, unparsed=True,
                                extra_calls=1, extra_cost=check_cost,
                                extra_latency=check_latency)
        fire, template = judged, _GATE
    else:
        raise ValueError(f"unknown arm {arm!r}; have {ARMS}")

    if not fire:
        return Intervention(action=proposed, checked=check_calls > 0,
                            judged_fatal=judged, extra_calls=check_calls,
                            extra_cost=check_cost, extra_latency=check_latency)

    follow_up = f"{step_prompt}\n\n---\n\n{template.format(action=proposed)}"
    completion = runner.complete(follow_up, replicate=replicate)
    if completion.error:
        # The proposal stands, because there is nothing else to fall back to, but
        # the step is marked so analysis can drop the rollout instead of counting
        # a mechanism that never ran as a mechanism that changed nothing. The first
        # full matrix was measured without this: usage-limit failures silently
        # disabled the gate on roughly half its firings, and its revision rate was
        # recorded as 0.11 against a true 0.51 recovered from cache afterwards.
        return Intervention(action=proposed, fired=True, failed=True,
                            checked=check_calls > 0, judged_fatal=judged,
                            extra_calls=1 + check_calls, extra_cost=check_cost,
                            extra_latency=completion.latency_s + check_latency)

    revised = parse(completion.raw)
    final = revised if revised is not None else proposed
    return Intervention(
        action=final,
        fired=True,
        revised=final != proposed,
        unparsed=revised is None,
        checked=check_calls > 0,
        judged_fatal=judged,
        extra_calls=1 + check_calls,
        extra_cost=completion.cost_usd + check_cost,
        extra_latency=completion.latency_s + check_latency,
    )
