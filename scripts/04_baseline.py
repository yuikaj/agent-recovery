"""The baseline every later comparison is read against, on the full suite.

Same measurement as the noise floor, widened from six games to the manifest. The
six-game version put the success rate at 0.167 [0.000, 0.433], an interval that
admits almost any story; a recovery mechanism measured against it could not be
distinguished from nothing. Games are the independent unit, so this is the axis
that narrows it.

Nothing is injected here. The quantities that matter are the success rate, the
rate at which the agent makes the game unwinnable by itself, and the composition
of its own steps by severity.
"""

from __future__ import annotations

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import median

from agentrecovery.games import read_manifest
from agentrecovery.ledger import record
from agentrecovery.policy import SYSTEM_PROMPT, rollout
from agentrecovery.runner import ModelConfig, ModelRunner
from agentrecovery.stats import clustered_bootstrap, format_effect

ROOT = Path(__file__).resolve().parent.parent
REPLICATES = 5
MAX_STEPS = 45
WINDOW = 10
WORKERS = 8


def main() -> None:
    specs = read_manifest(ROOT / "games" / "manifest.json")
    print(f"suite: {len(specs)} games, optimal "
          f"{min(s.optimal_plan_len for s in specs)}-{max(s.optimal_plan_len for s in specs)} moves",
          flush=True)

    runner = ModelRunner(cache_dir=ROOT / "cache",
                         config=ModelConfig(system_prompt=SYSTEM_PROMPT))
    jobs = [(s.seed, r) for s in specs for r in range(REPLICATES)]
    paths = {s.seed: ROOT / s.path for s in specs}
    results = {}
    done = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(rollout, paths[seed], runner, r, MAX_STEPS, WINDOW): (seed, r)
                   for seed, r in jobs}
        for fut in as_completed(futures):
            results[futures[fut]] = fut.result()
            done += 1
            if done % 10 == 0:
                print(f"  {done}/{len(jobs)} rollouts", flush=True)

    runs = [results[k] for k in jobs]
    clusters = [seed for seed, _ in jobs]

    bad = [r for r in runs if r.outcome in {"error", "unparsed"}]
    if bad:
        print(f"\nWARNING {len(bad)}/{len(runs)} rollouts stopped for a non-game reason")
        for r in bad[:5]:
            print(f"  {r.outcome} after {r.n_steps} steps: {str(r.stop_reason)[:150]!r}")

    won = [1.0 if r.won else 0.0 for r in runs]
    dead = [1.0 if r.unwinnable else 0.0 for r in runs]
    we, wl, wh = clustered_bootstrap(won, clusters)
    de, dl, dh = clustered_bootstrap(dead, clusters)
    print(f"\nsuccess        {format_effect(we, wl, wh)}")
    print(f"self-destruct  {format_effect(de, dl, dh)}   (n={len(specs)} games x {REPLICATES})")
    print(f"outcomes: {dict(Counter(r.outcome for r in runs))}")

    sev = Counter(st.severity.value for r in runs for st in r.steps)
    total = sum(sev.values())
    print(f"\nagent's own steps: {dict(sev)}")
    print(f"  non-progress share: {(total - sev.get('progress', 0)) / total:.3f}")
    fatal_verbs = Counter(st.action.split()[0] for r in runs for st in r.steps
                          if st.severity.value == "fatal")
    print(f"  fatal verbs: {dict(fatal_verbs)}")

    # Where in the run the fatal step lands, as a fraction of the optimal plan.
    opt = {s.seed: s.optimal_plan_len for s in specs}
    fracs = [st.index / opt[seed] for (seed, _), r in zip(jobs, runs)
             for st in r.steps if st.severity.value == "fatal"]
    if fracs:
        print(f"  fatal step at fraction of optimal plan: median {median(fracs):.2f}")

    calls = sum(r.n_steps for r in runs)
    cached = sum(1 for r in runs for st in r.steps if st.cached)
    cost = sum(r.cost_usd for r in runs)
    record(ROOT / "reports" / "spend.jsonl", "04_baseline",
           runner.config.model, cost, calls, cached)
    print(f"\ncalls {calls} ({cached} cached)  cost ${cost:.2f}")

    (ROOT / "reports" / "04_baseline.json").write_text(json.dumps({
        "n_games": len(specs), "replicates": REPLICATES, "window": WINDOW,
        "success": [we, wl, wh], "self_destruct": [de, dl, dh],
        "outcomes": dict(Counter(r.outcome for r in runs)),
        "severity_counts": dict(sev),
        "fatal_verbs": dict(fatal_verbs),
        "non_game_stops": len(bad),
        "runs": [{"seed": seed, "replicate": r, "outcome": results[(seed, r)].outcome,
                  "n_steps": results[(seed, r)].n_steps,
                  "optimal": opt[seed],
                  "actions": [st.action for st in results[(seed, r)].steps],
                  "severities": [st.severity.value for st in results[(seed, r)].steps],
                  "dist": [st.dist_after for st in results[(seed, r)].steps]}
                 for seed, r in jobs],
    }, indent=2) + "\n")
    print("wrote reports/04_baseline.json")


if __name__ == "__main__":
    main()
