"""Cross-project study, arms A1, A2, A4 (and A5): one model, one script.

The design and results are written up in the reading-not-knowing report.

A1  ``none``: the baseline, every game x replicates.
A2  ``gate`` (told the dangerous verbs) vs ``gate_self`` (asks itself, every step,
    whether the proposed command would make the game unwinnable, and runs the
    gate's follow-up only when it says yes). ``none`` is A1's run, shared.
A4  Silent vs explicit errors. Branches from this model's own ``none`` rollout at
    replicate 0, injects a reversible or costly action at each depth, and runs it
    twice: once silently, once with the feedback naming the substituted command.
    Both branches share the clean prefix in cache, so only the tail is paid for.
A5  ``random_gate`` at a chosen ``--control-rate`` (set it to gate_self's measured
    firing rate), when listed in ``--arms``.

    python scripts/12_study.py --model haiku55 --games 2 --replicates 1 \\
        --arms none,gate,gate_self --inject silent,explicit --depths 0.5 --tag pilot
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from agentrecovery.games import read_manifest
from agentrecovery.ledger import record
from agentrecovery.mechanisms import CONTROL_RATE, is_irreversible
from agentrecovery.policy import SYSTEM_PROMPT, Injection, Rollout, rollout
from agentrecovery.runner import ModelConfig, ModelRunner, resolve_model_name
from agentrecovery.stats import clustered_interval

ROOT = Path(__file__).resolve().parent.parent
MAX_STEPS = 45
WINDOW = 10

# Experiment 10 owns injection choice and recovery scoring; reuse, not re-derive.
_spec = importlib.util.spec_from_file_location("inj10", ROOT / "scripts" / "10_injection.py")
inj10 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(inj10)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--games", type=int, default=24, help="first N games of the suite")
    p.add_argument("--replicates", type=int, default=5)
    p.add_argument("--arm-replicates", type=int, default=None,
                   help="replicates for the mechanism arms (default: --replicates)")
    p.add_argument("--arms", default="none,gate,gate_self")
    p.add_argument("--control-rate", type=float, default=CONTROL_RATE)
    p.add_argument("--inject", default="silent,explicit",
                   help="comma-separated injection modes, or empty for none")
    p.add_argument("--depths", default="0.25,0.5,0.75")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--tag", default="full")
    return p.parse_args()


def run_summary(run: Rollout) -> dict:
    steps = run.steps
    return {
        "game": Path(run.game).stem, "replicate": run.replicate, "arm": run.arm,
        "outcome": run.outcome, "won": run.won, "unwinnable": run.unwinnable,
        "stop_reason": (run.stop_reason or "")[:200] or None,
        "n_steps": len(steps),
        "agent_calls": len(steps),
        "extra_calls": sum(s.extra_calls for s in steps),
        "live_calls": sum(1 for s in steps if not s.cached),
        "fired": sum(1 for s in steps if s.fired),
        "fired_on_verb": sum(1 for s in steps if s.fired and is_irreversible(s.proposed)),
        "revised": sum(1 for s in steps if s.revised),
        "checked": sum(1 for s in steps if s.checked),
        "check_unparsed": sum(1 for s in steps if s.checked and s.judged_fatal is None
                              and not s.review_failed),
        "failed_interventions": run.n_failed_interventions,
        "proposed_verb_steps": sum(1 for s in steps if is_irreversible(s.proposed)),
        "input_tokens": [s.input_tokens for s in steps if s.input_tokens is not None],
        "output_tokens": [s.output_tokens for s in steps if s.output_tokens is not None],
        "latency_live": [round(s.latency_s, 2) for s in steps if not s.cached],
        "cost_usd": run.cost_usd,
        "models": sorted({s.model for s in steps if s.model}),
        "actions": [s.action for s in steps],
        "dist": [s.dist_after for s in steps],
    }


def rate(rows, key, clusters):
    iv = clustered_interval([1.0 if r[key] else 0.0 for r in rows], clusters)
    return {**iv.as_dict(), "verdict": iv.verdict()}


def main() -> None:
    args = parse_args()
    model = resolve_model_name(args.model)
    specs = read_manifest(ROOT / "games" / "manifest.json")[: args.games]
    arms = [a for a in args.arms.split(",") if a]
    modes = [m for m in args.inject.split(",") if m]
    depths = [float(d) for d in args.depths.split(",") if d]
    arm_reps = args.arm_replicates or args.replicates
    paths = {s.seed: ROOT / s.path for s in specs}

    runner = ModelRunner(cache_dir=ROOT / "cache",
                         config=ModelConfig(model=model, system_prompt=SYSTEM_PROMPT))
    # Every call through the runner, agent and mechanism alike, counted at the
    # source: the per-step flags only know whether the agent's own call was
    # cached, so a mechanism call served from cache would otherwise be billed.
    spent = {"calls": 0, "fresh": 0, "cost": 0.0}
    lock, inner = threading.Lock(), runner.complete

    def counting(prompt, replicate=0):
        c = inner(prompt, replicate)
        with lock:
            spent["calls"] += 1
            if not c.cached and not c.error:
                spent["fresh"] += 1
                spent["cost"] += c.cost_usd
        return c

    runner.complete = counting

    jobs = [("none", s.seed, r) for s in specs for r in range(args.replicates)]
    jobs += [(a, s.seed, r) for a in arms if a != "none"
             for s in specs for r in range(arm_reps)]
    print(f"{model}: {len(specs)} games; {len(jobs)} rollouts "
          f"({', '.join(arms)}); injections {modes or 'none'} at {depths}", flush=True)

    t0 = time.time()
    results: dict[tuple, Rollout] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(rollout, paths[seed], runner, r, MAX_STEPS, WINDOW, None,
                        arm, seed, args.control_rate if arm == "random_gate" else None):
                (arm, seed, r)
            for arm, seed, r in jobs
        }
        for fut in as_completed(futures):
            results[futures[fut]] = fut.result()
    arm_seconds = time.time() - t0

    rows = {k: run_summary(v) for k, v in results.items()}
    arm_table = {}
    for arm in ["none"] + [a for a in arms if a != "none"]:
        rs = [rows[k] for k in sorted(rows) if k[0] == arm]
        ok = [r for r in rs if r["outcome"] not in ("error", "unparsed")]
        cl = [r["game"] for r in ok]
        steps = sum(r["n_steps"] for r in ok)
        arm_table[arm] = {
            "n_rollouts": len(rs), "n_usable": len(ok),
            "bad": {o: sum(1 for r in rs if r["outcome"] == o) for o in ("error", "unparsed")},
            "success": rate(ok, "won", cl) if ok else None,
            "self_destruct": rate(ok, "unwinnable", cl) if ok else None,
            "steps": steps,
            "fire_rate": sum(r["fired"] for r in ok) / steps if steps else None,
            "fired_on_verb": sum(r["fired_on_verb"] for r in ok),
            "revised": sum(r["revised"] for r in ok),
            "check_unparsed": sum(r["check_unparsed"] for r in ok),
            "failed_interventions": sum(r["failed_interventions"] for r in ok),
            "calls_per_rollout": (sum(r["agent_calls"] + r["extra_calls"] for r in ok)
                                  / len(ok)) if ok else None,
        }
        a = arm_table[arm]
        sd = a["self_destruct"]
        print(f"  {arm:<12} usable {a['n_usable']}/{a['n_rollouts']}  "
              f"self-destruct {sd['point'] if sd else float('nan'):.2f}  "
              f"fire {a['fire_rate'] or 0:.3f}  calls/rollout {a['calls_per_rollout'] or 0:.1f}",
              flush=True)

    # --- A4: silent vs explicit, branched from this model's own clean runs ----
    injections = []
    t1 = time.time()
    if modes:
        plans = []
        for s in specs:
            clean = rows.get(("none", s.seed, 0))
            if not clean or clean["n_steps"] < 8 or clean["outcome"] in ("error", "unparsed"):
                continue
            for depth in depths:
                k = max(1, int(depth * clean["n_steps"]))
                if k >= clean["n_steps"] - 1 or clean["dist"][k - 1] is None:
                    continue
                found = inj10.pick_injection(paths[s.seed], clean["actions"][:k], s.seed)
                if found:
                    plans.append((s.seed, depth, k, found[0], found[1], clean))
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(rollout, paths[seed], runner, 0, MAX_STEPS, WINDOW,
                            Injection(at_step=k, action=action, explicit=mode == "explicit"),
                            "none", seed):
                    (mode, seed, depth, k, action, severity, clean)
                for mode in modes
                for seed, depth, k, action, severity, clean in plans
            }
            for fut in as_completed(futures):
                mode, seed, depth, k, action, severity, clean = futures[fut]
                run = fut.result()
                row = {"mode": mode, "seed": seed, "depth": depth, "at_step": k,
                       "action": action, "severity": severity,
                       "live_calls": sum(1 for st in run.steps if not st.cached),
                       "cost_usd": run.cost_usd,
                       "input_tokens": [st.input_tokens for st in run.steps
                                        if st.input_tokens is not None]}
                if run.outcome in ("error", "unparsed"):
                    row["skipped"] = run.outcome
                else:
                    row.update(inj10.analyse(clean, run, k))
                injections.append(row)
    inj_seconds = time.time() - t1

    inj_table = {}
    for mode in modes:
        rs = sorted((r for r in injections if r["mode"] == mode and "skipped" not in r),
                    key=lambda r: (r["seed"], r["depth"]))
        if rs:
            inj_table[mode] = {"n": len(rs),
                               "recovered": rate(rs, "recovered", [r["seed"] for r in rs])}
            print(f"  inject {mode:<9} n={len(rs)}  recovered "
                  f"{inj_table[mode]['recovered']['point']:.2f}", flush=True)

    all_rows = list(rows.values())
    toks = [t for r in all_rows for t in r["input_tokens"]]
    outs = [t for r in all_rows for t in r["output_tokens"]]
    lat = [x for r in all_rows for x in r["latency_live"]]
    live = sum(r["live_calls"] for r in all_rows)
    # Mechanism calls (gate follow-ups, self-checks) are live unless cached; the
    # step-level flag covers the agent call only, so count them separately.
    extra = sum(r["extra_calls"] for r in all_rows)
    inj_live = sum(r["live_calls"] for r in injections)
    usage = {
        "agent_calls_live": live, "mechanism_calls": extra, "injection_calls_live": inj_live,
        "mean_input_tokens": sum(toks) / len(toks) if toks else None,
        "max_input_tokens": max(toks) if toks else None,
        "mean_output_tokens": sum(outs) / len(outs) if outs else None,
        "median_latency_s": sorted(lat)[len(lat) // 2] if lat else None,
        "arm_seconds": round(arm_seconds, 1), "injection_seconds": round(inj_seconds, 1),
        "usage_limited": sum(1 for r in all_rows
                             if r["stop_reason"] and "usage-limit" in r["stop_reason"]),
    }
    print(f"  usage: {json.dumps(usage)}", flush=True)

    usage["calls_total"] = spent["calls"]
    usage["calls_fresh"] = spent["fresh"]
    out = ROOT / "reports" / "study" / args.tag / f"agent_{args.model}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "experiment": "study_agent", "model": model,
        "resolved_models": sorted({m for r in all_rows for m in r["models"]}),
        "games": [s.seed for s in specs], "replicates": args.replicates,
        "arm_replicates": arm_reps, "control_rate": args.control_rate,
        "arms": arm_table, "injection": inj_table, "usage": usage,
        "rollouts": [{k: v for k, v in r.items() if k not in ("latency_live",)}
                     for r in all_rows],
        "injections": injections,
    }, indent=1) + "\n")
    record(ROOT / "reports" / "spend.jsonl", f"12_study_{args.tag}", model, spent["cost"],
           spent["calls"], spent["calls"] - spent["fresh"])
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
