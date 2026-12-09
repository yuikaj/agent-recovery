"""Is the dominant failure the agent's, or the harness's?

The noise floor found that twenty-one of thirty rollouts died on a single wrong
appliance in a `cook` action, at a median of 85% of the way through the optimal
plan. The recipe is read from the cookbook near the start, and the prompt carries
only the last ten turns, so by the median fatal step the requirement is no longer
in context. A memory window chosen for convenience is a poor thing to build a
finding on, and if widening it removes the failure then the finding was about the
harness rather than the agent.

Same games, same seeds, same replicates; the only change is how much of the
trajectory the agent can see.
"""

from __future__ import annotations

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from agentrecovery.games import generate
from agentrecovery.ledger import record
from agentrecovery.policy import SYSTEM_PROMPT, rollout
from agentrecovery.runner import ModelConfig, ModelRunner
from agentrecovery.stats import clustered_bootstrap, format_effect

ROOT = Path(__file__).resolve().parent.parent
SEEDS = [11, 12, 13, 14, 15, 16]
REPLICATES = 5
MAX_STEPS = 45
WINDOWS = [10, 45]   # 45 exceeds the step limit, so it is the full trajectory
WORKERS = 6


def main() -> None:
    games = {s: generate(s, ROOT / "games", preset="main") for s in SEEDS}
    runner = ModelRunner(cache_dir=ROOT / "cache",
                         config=ModelConfig(system_prompt=SYSTEM_PROMPT))
    summary = {}
    for window in WINDOWS:
        jobs = [(s, r) for s in SEEDS for r in range(REPLICATES)]
        results = {}
        done = 0
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            futures = {pool.submit(rollout, games[s], runner, r, MAX_STEPS, window): (s, r)
                       for s, r in jobs}
            for fut in as_completed(futures):
                results[futures[fut]] = fut.result()
                done += 1
                print(f"  window {window}: {done}/{len(jobs)}", flush=True)

        runs = [results[k] for k in jobs]
        won = [1.0 if r.won else 0.0 for r in runs]
        fatal = [1.0 if r.unwinnable else 0.0 for r in runs]
        clusters = [s for s, _ in jobs]
        we, wl, wh = clustered_bootstrap(won, clusters)
        fe, fl, fh = clustered_bootstrap(fatal, clusters)
        outcomes = Counter(r.outcome for r in runs)
        bad = [r for r in runs if r.outcome in {"error", "unparsed"}]
        print(f"\nwindow {window}: success {format_effect(we, wl, wh)}  "
              f"self-destruct {format_effect(fe, fl, fh)}  {dict(outcomes)}")
        if bad:
            print(f"  WARNING {len(bad)} non-game stops: {bad[0].stop_reason!r:.160}")
        cost = sum(r.cost_usd for r in runs)
        calls = sum(r.n_steps for r in runs)
        cached = sum(1 for r in runs for st in r.steps if st.cached)
        record(ROOT / "reports" / "spend.jsonl", f"02_window_{window}",
               runner.config.model, cost, calls, cached)
        summary[window] = {
            "success": [we, wl, wh], "self_destruct": [fe, fl, fh],
            "outcomes": dict(outcomes), "non_game_stops": len(bad),
            "median_steps": sorted(r.n_steps for r in runs)[len(runs) // 2],
            "runs": [{"seed": s, "replicate": r, "outcome": results[(s, r)].outcome,
                      "n_steps": results[(s, r)].n_steps,
                      "actions": [st.action for st in results[(s, r)].steps],
                      "severities": [st.severity.value for st in results[(s, r)].steps]}
                     for s, r in jobs],
        }
        print(f"  calls {calls} ({cached} cached) cost ${cost:.2f}", flush=True)

    (ROOT / "reports" / "02_window.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\nwrote reports/02_window.json")


if __name__ == "__main__":
    main()
