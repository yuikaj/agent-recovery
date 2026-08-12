"""Build and validate the fixed suite the real experiments run on.

Six games was never enough. The baseline success interval on that suite was
[0.000, 0.433]: wide enough to contain both "the agent never wins" and "it wins
almost half the time", which no later comparison can be read against. Games are
the independent unit here — replicates on one game are not independent — so the
interval narrows with more games and not with more repeats.

Generation is slow and seeds are not all usable, so this runs once, validates
each candidate, and writes a manifest. Every later script reads the manifest
rather than regenerating, which also stops the population under measurement from
drifting between experiments.

Three checks, each rejecting a game for a reason that would otherwise show up as
a strange number later rather than as an error:

*The engine must supply a winning policy.* Without it there is no distance
oracle and every rollout on that game records nothing usable.

*The optimal solution must be long enough.* A short game gives an injected error
no room to propagate, which is the whole subject.

*The game must afford an irreversible action.* The severity ladder's top rung is
the failure that dominates the baseline; a game that cannot express it silently
changes what the suite is measuring.
"""

from __future__ import annotations

import json
from pathlib import Path

from agentrecovery.env import Episode, OracleUnavailable, optimal_plan
from agentrecovery.games import GameSpec, generate, write_manifest

ROOT = Path(__file__).resolve().parent.parent
TARGET_GAMES = 24
MIN_OPTIMAL = 14
IRREVERSIBLE_VERBS = {"cook", "slice", "dice", "chop"}
FIRST_SEED = 11
MAX_SEED = 200


def main() -> None:
    specs: list[GameSpec] = []
    rejected: dict[str, list[int]] = {"no_policy": [], "too_short": [], "no_irreversible": [],
                                      "generation_failed": []}
    seed = FIRST_SEED

    while len(specs) < TARGET_GAMES and seed < MAX_SEED:
        try:
            path = generate(seed, ROOT / "games", preset="main")
        except RuntimeError:
            rejected["generation_failed"].append(seed)
            seed += 1
            continue

        try:
            plan = optimal_plan(path)
        except OracleUnavailable:
            rejected["no_policy"].append(seed)
            seed += 1
            continue

        if len(plan) < MIN_OPTIMAL:
            rejected["too_short"].append(seed)
            seed += 1
            continue

        if not any(a.split()[0] in IRREVERSIBLE_VERBS for a in plan):
            rejected["no_irreversible"].append(seed)
            seed += 1
            continue

        obs = Episode(path).reset()
        specs.append(GameSpec(
            seed=seed, family="tw-cooking", path=str(path.relative_to(ROOT)),
            optimal_plan_len=len(plan), max_score=obs.max_score,
        ))
        print(f"  seed {seed:3}: optimal {len(plan):2} moves  [{len(specs)}/{TARGET_GAMES}]",
              flush=True)
        seed += 1

    write_manifest(specs, ROOT / "games" / "manifest.json")
    lengths = sorted(s.optimal_plan_len for s in specs)
    print(f"\nkept {len(specs)} games, seeds {specs[0].seed}-{specs[-1].seed}")
    print(f"optimal plan length: min {lengths[0]}  median {lengths[len(lengths)//2]}  max {lengths[-1]}")
    print("rejected:", {k: v for k, v in rejected.items() if v})
    print(f"wrote games/manifest.json")


if __name__ == "__main__":
    main()
