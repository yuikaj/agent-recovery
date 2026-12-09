"""What does a silent error cost, and does the agent ever come back from one?

The project began with this question and the baseline moved it aside: the failure
that dominates is loud and unrecoverable, so propagation was never where the runs
were dying. It is still the other half of the picture. Reversible and costly steps
are a quarter of everything the agent does, the environment says nothing about
any of them, and nothing here has yet followed one downstream.

The design is paired by construction. The prompt at step k contains the trajectory
that produced it, so an injected run and the baseline run share byte-identical
prefixes and identical cache entries up to the injection; they diverge on exactly
one action, and only the steps after it cost anything. The clean run is therefore
not a separate control group but the same run, up to the moment it was pushed.

Injections are chosen from what the game actually affords at that point and graded
by the engine, not written by hand: a sabotage the agent could never have chosen
would measure a strawman.

Recovery is defined against the counterfactual rather than against the optimum. At
each later step the injected run's distance to the goal is compared with the clean
run's distance at the same step, and the run has recovered once it is no longer
behind. Measuring against the optimal plan instead would count the agent's own
ordinary drift as failure to recover.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from agentrecovery.env import Severity, classify, replay
from agentrecovery.games import read_manifest
from agentrecovery.ledger import record
from agentrecovery.policy import SYSTEM_PROMPT, Injection, rollout
from agentrecovery.runner import ModelConfig, ModelRunner
from agentrecovery.stats import clustered_bootstrap, format_effect

ROOT = Path(__file__).resolve().parent.parent
REPLICATE = 0
MAX_STEPS = 45
WINDOW = 10
DEPTHS = (0.25, 0.50, 0.75)
WORKERS = 6
WANTED = (Severity.REVERSIBLE, Severity.COSTLY)


def pick_injection(game_path: Path, prefix: list[str], seed: int) -> tuple[str, str] | None:
    """Find a silent-band action the agent could have taken at this point.

    Candidates are shuffled with a fixed seed so the choice is reproducible, and
    graded one at a time until a reversible or costly one turns up. Grading every
    candidate would mean reloading the game for each, which is the slow part.
    """
    _, obs = replay(game_path, prefix)
    if obs.dist_to_goal is None:
        return None
    candidates = list(obs.admissible)
    random.Random(f"inject:{seed}:{len(prefix)}").shuffle(candidates)
    for candidate in candidates:
        try:
            severity = classify(game_path, prefix, candidate)
        except ValueError:
            continue
        if severity in WANTED:
            return candidate, severity.value
    return None


def analyse(clean: dict, injected, at_step: int) -> dict:
    """Compare an injected run with the clean run it branched from."""
    clean_dist = clean["dist"]
    inj_dist = [st.dist_after for st in injected.steps]

    recovered_at = None
    for i in range(at_step + 1, len(inj_dist)):
        if inj_dist[i] is None:
            break  # the run died; no recovery from here
        if i < len(clean_dist) and clean_dist[i] is not None and inj_dist[i] <= clean_dist[i]:
            recovered_at = i
            break

    return {
        "recovered": recovered_at is not None,
        "steps_to_recover": None if recovered_at is None else recovered_at - at_step,
        "outcome": injected.outcome,
        "clean_outcome": clean["outcome"],
        "outcome_changed": injected.outcome != clean["outcome"],
        "n_steps": injected.n_steps,
        "clean_n_steps": clean["n_steps"],
    }


def main() -> None:
    specs = read_manifest(ROOT / "games" / "manifest.json")
    baseline = {r["seed"]: r for r in
                json.loads((ROOT / "reports" / "04_baseline.json").read_text())["runs"]
                if r["replicate"] == REPLICATE}

    runner = ModelRunner(cache_dir=ROOT / "cache",
                         config=ModelConfig(system_prompt=SYSTEM_PROMPT))

    plans = []
    for spec in specs:
        clean = baseline.get(spec.seed)
        if not clean or clean["n_steps"] < 8:
            continue
        for depth in DEPTHS:
            k = max(1, int(depth * clean["n_steps"]))
            if k >= clean["n_steps"] - 1:
                continue
            prefix = clean["actions"][:k]
            if clean["dist"][k - 1] is None:
                continue
            found = pick_injection(ROOT / spec.path, prefix, spec.seed)
            if found:
                plans.append((spec, depth, k, found[0], found[1], clean))
    print(f"{len(plans)} injections planned across {len(specs)} games", flush=True)

    results = []
    done = 0
    spend = {"calls": 0, "cached": 0, "cost": 0.0}
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {
            pool.submit(rollout, ROOT / spec.path, runner, REPLICATE, MAX_STEPS, WINDOW,
                        Injection(at_step=k, action=action), "none", spec.seed):
                (spec, depth, k, action, severity, clean)
            for spec, depth, k, action, severity, clean in plans
        }
        for fut in as_completed(futures):
            spec, depth, k, action, severity, clean = futures[fut]
            run = fut.result()
            done += 1
            spend["calls"] += run.n_steps
            spend["cached"] += sum(1 for st in run.steps if st.cached)
            spend["cost"] += run.cost_usd
            if run.outcome in {"error", "unparsed"}:
                print(f"  skipped {spec.seed}@{depth}: {run.outcome}", flush=True)
                continue
            row = {"seed": spec.seed, "depth": depth, "at_step": k,
                   "action": action, "severity": severity}
            row.update(analyse(clean, run, k))
            results.append(row)
            if done % 10 == 0:
                live = spend["calls"] - spend["cached"]
                print(f"  {done}/{len(plans)}, {live} live calls", flush=True)

    if not results:
        print("nothing usable")
        return

    # Deterministic order before any statistic is computed, for the same reason.
    results.sort(key=lambda r: (r["seed"], r["depth"]))
    print(f"\n{len(results)} injected runs analysed\n")
    clusters = [r["seed"] for r in results]
    rec = [1.0 if r["recovered"] else 0.0 for r in results]
    est, lo, hi = clustered_bootstrap(rec, clusters)
    print(f"recovered from a silent error: {format_effect(est, lo, hi)}")

    changed = [1.0 if r["outcome_changed"] else 0.0 for r in results]
    ce, cl, ch = clustered_bootstrap(changed, clusters)
    print(f"final outcome changed:         {format_effect(ce, cl, ch)}")

    print("\nby injection depth:")
    for depth in DEPTHS:
        sub = [r for r in results if r["depth"] == depth]
        if not sub:
            continue
        r_rate = sum(1 for r in sub if r["recovered"]) / len(sub)
        steps = [r["steps_to_recover"] for r in sub if r["steps_to_recover"] is not None]
        median = sorted(steps)[len(steps) // 2] if steps else None
        print(f"  {int(depth*100):>3}% through: n={len(sub):3}  recovered {r_rate:.2f}"
              f"   median steps to recover {median}")

    # Recovery falls with depth, but so does the runway: a late injection has
    # fewer steps left before the limit, and a gradient produced by that would be
    # mechanical rather than interesting. Recomputed on injections that still had
    # at least fifteen steps available, where the gradient is if anything steeper.
    by_depth = {}
    for depth in DEPTHS:
        sub = [r for r in results if r["depth"] == depth]
        ample = [r for r in sub if MAX_STEPS - r["at_step"] >= 15]
        steps = [r["steps_to_recover"] for r in sub if r["steps_to_recover"] is not None]
        by_depth[str(depth)] = {
            "n": len(sub),
            "recovered": sum(1 for r in sub if r["recovered"]) / len(sub) if sub else None,
            "n_ample_runway": len(ample),
            "recovered_ample_runway":
                sum(1 for r in ample if r["recovered"]) / len(ample) if ample else None,
            "median_steps_to_recover":
                sorted(steps)[len(steps) // 2] if steps else None,
            "median_runway": sorted(MAX_STEPS - r["at_step"] for r in sub)[len(sub) // 2],
        }
    print("\nwith at least 15 steps of runway left:")
    for depth in DEPTHS:
        d = by_depth[str(depth)]
        print(f"  {int(depth*100):>3}%: n={d['n_ample_runway']:3}  recovered {d['recovered_ample_runway']:.2f}")

    # "Not recovered" is not the same as "failed": the criterion compares step for
    # step against the clean run, so an injected run can win outright and still
    # never draw level at the same index.
    outcome_by_recovery = {
        "recovered": dict(Counter(r["outcome"] for r in results if r["recovered"])),
        "not_recovered": dict(Counter(r["outcome"] for r in results if not r["recovered"])),
    }
    print("outcomes by recovery:", outcome_by_recovery)

    print("\nseverity injected:", dict(Counter(r["severity"] for r in results)))
    print("outcomes after injection:", dict(Counter(r["outcome"] for r in results)))

    print(f"\ncalls {spend['calls']} ({spend['cached']} cached)  cost ${spend['cost']:.2f}")
    record(ROOT / "reports" / "spend.jsonl", "10_injection",
           runner.config.model, spend["cost"], spend["calls"], spend["cached"])
    out = ROOT / "reports" / "10_injection.json"
    out.write_text(json.dumps({
        "depths": list(DEPTHS), "n": len(results),
        "recovered": [est, lo, hi], "outcome_changed": [ce, cl, ch],
        "by_depth": by_depth,
        "outcome_by_recovery": outcome_by_recovery,
        "runs": results,
    }, indent=2) + "\n")
    print(f"\nwrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
