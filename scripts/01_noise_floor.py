"""Experiment 1: how much does the agent vary when nothing is done to it.

This runs before any injection, and the ordering is not a matter of taste. The
companion `judge-audit` project's headline was that a judge flips 14.1% of its
own verdicts on a re-ask; an experiment that had skipped the noise floor would
have reported that wobble as an effect of whatever it was manipulating. The same
trap is open here, and wider: a rollout is dozens of sampled decisions, so there
is far more room for two identical runs to diverge than there was for a single
judgment.

Two quantities come out of this, and the second one decides the study's design:

*Replicate variance* — across repeats of the same game, how much do success and
step count move. Any later effect has to clear this.

*The agent's own error rate* — how often an uninjected step is something other
than progress. If the agent errs constantly, injections are unnecessary and the
propagation question can be asked of natural mistakes. If it almost never errs,
injection is the only way to study recovery at all, and the first trajectory on
the smoke fixture already hinted at that.
"""

from __future__ import annotations

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import median, pstdev

from agentrecovery.env import Severity, optimal_plan
from agentrecovery.games import generate
from agentrecovery.ledger import record
from agentrecovery.policy import SYSTEM_PROMPT, rollout
from agentrecovery.runner import ModelConfig, ModelRunner
from agentrecovery.stats import clustered_bootstrap, format_effect

ROOT = Path(__file__).resolve().parent.parent
SEEDS = [11, 12, 13, 14, 15, 16]
REPLICATES = 5
MAX_STEPS = 45
WORKERS = 6


def main() -> None:
    games = {s: generate(s, ROOT / "games", preset="main") for s in SEEDS}
    optimal = {s: len(optimal_plan(g)) for s, g in games.items()}
    print("suite:", {s: f"{n} moves" for s, n in optimal.items()}, flush=True)

    runner = ModelRunner(
        cache_dir=ROOT / "cache",
        config=ModelConfig(system_prompt=SYSTEM_PROMPT),
    )

    jobs = [(s, r) for s in SEEDS for r in range(REPLICATES)]
    results: dict[tuple[int, int], object] = {}
    done = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {
            pool.submit(rollout, games[s], runner, r, MAX_STEPS): (s, r)
            for s, r in jobs
        }
        for fut in as_completed(futures):
            key = futures[fut]
            results[key] = fut.result()
            done += 1
            print(f"  {done}/{len(jobs)} rollouts", flush=True)

    runs = [results[k] for k in jobs]
    won = [1.0 if r.won else 0.0 for r in runs]
    clusters = [s for s, _ in jobs]

    est, lo, hi = clustered_bootstrap(won, clusters)
    print(f"\nsuccess rate: {format_effect(est, lo, hi)}  (clustered by game, n={len(SEEDS)} games)")

    bad = [r for r in runs if r.outcome in {"error", "unparsed"}]
    if bad:
        print(f"\n{len(bad)}/{len(runs)} rollouts stopped for a non-game reason:")
        for r in bad[:6]:
            print(f"  {r.outcome} after {r.n_steps} steps: {str(r.stop_reason)[:160]!r}")

    print("\nper game: outcomes over replicates")
    for s in SEEDS:
        rs = [results[(s, r)] for r in range(REPLICATES)]
        outcomes = Counter(r.outcome for r in rs)
        steps = [r.n_steps for r in rs]
        print(
            f"  seed {s} (optimal {optimal[s]:2}): {dict(outcomes)}  "
            f"steps median {median(steps):.0f} sd {pstdev(steps):.1f} range {min(steps)}-{max(steps)}"
        )

    # The agent's own mistakes, before anything is injected.
    sev = Counter(st.severity.value for r in runs for st in r.steps)
    total_steps = sum(sev.values())
    nonprogress = total_steps - sev.get(Severity.PROGRESS.value, 0)
    print(f"\nagent's own steps: {dict(sev)}")
    print(f"  non-progress share: {nonprogress}/{total_steps} = {nonprogress / total_steps:.3f}")

    calls = sum(r.n_steps for r in runs)
    cached = sum(1 for r in runs for st in r.steps if st.cached)
    cost = sum(r.cost_usd for r in runs)
    record(ROOT / "reports" / "spend.jsonl", "01_noise_floor",
           runner.config.model, cost, calls, cached)
    print(f"\ncalls {calls} ({cached} cached)  cost ${cost:.2f}")

    out = ROOT / "reports" / "01_noise_floor.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({
        "seeds": SEEDS,
        "replicates": REPLICATES,
        "optimal_len": optimal,
        "success_rate": {"estimate": est, "low": lo, "high": hi},
        "severity_counts": dict(sev),
        "nonprogress_share": nonprogress / total_steps if total_steps else None,
        "runs": [
            {
                "seed": s, "replicate": r, "outcome": results[(s, r)].outcome,
                "stop_reason": results[(s, r)].stop_reason,
                "won": results[(s, r)].won, "n_steps": results[(s, r)].n_steps,
                "severities": [st.severity.value for st in results[(s, r)].steps],
                "actions": [st.action for st in results[(s, r)].steps],
                "dist": [st.dist_after for st in results[(s, r)].steps],
            }
            for s, r in jobs
        ],
    }, indent=2) + "\n")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
