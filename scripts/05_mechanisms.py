"""Do any of these mechanisms move the failure that dominates?

The baseline predicts the answer for two of them. Seventy-two percent of rollouts
die on an irreversible action that the environment announces immediately and too
late, so a mechanism that reacts to feedback has nothing to work with, and one
that runs before the action does.

Run with `--pilot` first. The full matrix is hours of serial trajectories, and
the point of the pilot is not the effect — it is checking that each arm fires
where it claims to. A gate that never fires and a gate that fires everywhere both
produce a plausible-looking table.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from agentrecovery.games import read_manifest
from agentrecovery.ledger import record
from agentrecovery.mechanisms import ARMS, GATE_RATE, is_irreversible
from agentrecovery.policy import SYSTEM_PROMPT, rollout
from agentrecovery.runner import ModelConfig, ModelRunner
from agentrecovery.stats import clustered_bootstrap, crosses_zero, format_effect

ROOT = Path(__file__).resolve().parent.parent
MAX_STEPS = 45
WINDOW = 10
WORKERS = 8


CONTAMINATED = {"error", "unparsed"}


def paired_difference(runs_a, runs_b, keys, outcome_fn, seed=0):
    """Difference between two arms on the same games, clustered by game.

    Pairs where either side stopped for a non-game reason are dropped, and this is
    the correction that matters most here. A rollout cut short by a CLI failure has
    `unwinnable` False, so it reads as a run that did not self-destruct — meaning
    the arm that suffered the most infrastructure failures shows the largest
    apparent improvement. In the first full run that was exactly the shape of the
    result: the only interval excluding zero belonged to the control arm, which had
    eleven such stops against the gate's one.

    Dropping the pair rather than the single run keeps the comparison paired.
    """
    import random
    from collections import defaultdict

    def contaminated(run):
        # Either the rollout stopped for a non-game reason, or the mechanism was
        # asked to run and could not. The second is the subtler one: it leaves a
        # complete-looking trajectory in which the arm was partly switched off.
        return run.outcome in CONTAMINATED or run.n_failed_interventions > 0

    dropped = [k for k in keys if contaminated(runs_a[k]) or contaminated(runs_b[k])]
    keys = [k for k in keys if k not in set(dropped)]
    if not keys:
        raise ValueError("every pair was contaminated; nothing to compare")

    by_game = defaultdict(list)
    for k in keys:
        by_game[k[0]].append(outcome_fn(runs_b[k]) - outcome_fn(runs_a[k]))
    games = sorted(by_game)   # never insertion order; see stats.clustered_bootstrap
    flat = [v for g in games for v in by_game[g]]
    point = sum(flat) / len(flat)
    rng = random.Random(seed)
    draws = []
    for _ in range(10_000):
        sample = []
        for _ in range(len(games)):
            sample.extend(by_game[games[rng.randrange(len(games))]])
        draws.append(sum(sample) / len(sample))
    draws.sort()
    return point, draws[250], draws[9750], len(dropped)


def main() -> None:
    pilot = "--pilot" in sys.argv
    # Offline answers only from cache. Run it before spending anything to see how
    # much of the matrix is already paid for and what a completing run would cost.
    offline = "--offline" in sys.argv
    specs = read_manifest(ROOT / "games" / "manifest.json")
    if pilot:
        specs, replicates, arms = specs[:4], 2, ["gate", "critique", "random_gate"]
    else:
        specs, replicates, arms = specs, 3, list(ARMS)

    print(f"{'PILOT' if pilot else 'FULL'}: {len(specs)} games x {replicates} replicates "
          f"x {len(arms)} arms = {len(specs) * replicates * len(arms)} rollouts", flush=True)

    runner = ModelRunner(cache_dir=ROOT / "cache",
                         config=ModelConfig(system_prompt=SYSTEM_PROMPT),
                         offline=offline)
    paths = {s.seed: ROOT / s.path for s in specs}
    jobs = [(arm, s.seed, r) for arm in arms for s in specs for r in range(replicates)]
    results = {}
    done = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {
            pool.submit(rollout, paths[seed], runner, r, MAX_STEPS, WINDOW, None, arm, seed):
                (arm, seed, r)
            for arm, seed, r in jobs
        }
        for fut in as_completed(futures):
            run = fut.result()
            results[futures[fut]] = run
            done += 1
            if done % 10 == 0:
                # Live calls, not rollouts: the progress that matters is budget
                # burned, and most of a resumed run is cache replay that costs
                # nothing. Reporting rollouts alone hid this last time.
                live = sum(1 for r in results.values() for st in r.steps if not st.cached)
                limited = sum(1 for r in results.values()
                              if r.stop_reason and "usage-limit" in str(r.stop_reason))
                note = f"  USAGE-LIMITED {limited}" if limited else ""
                print(f"  {done}/{len(jobs)} rollouts, {live} live calls{note}", flush=True)

    print("\n--- did each arm fire where it claims to ---")
    firing = {}
    for arm in arms:
        runs = [results[(arm, s.seed, r)] for s in specs for r in range(replicates)]
        steps = [st for run in runs for st in run.steps]
        fired = [st for st in steps if st.fired]
        on_irrev = sum(1 for st in fired if is_irreversible(st.proposed))
        revised = sum(1 for st in fired if st.revised)
        unreadable = sum(1 for st in fired if st.unparsed_review)
        firing[arm] = {
            "steps": len(steps), "fired": len(fired),
            "fire_rate": len(fired) / len(steps) if steps else 0.0,
            "fired_on_irreversible": on_irrev,
            "revised": revised,
            "revision_rate": revised / len(fired) if fired else 0.0,
            "unreadable_reviews": unreadable,
            "unreadable_rate": unreadable / len(fired) if fired else 0.0,
        }
        print(f"  {arm:12} fired {len(fired):4}/{len(steps):4} = {firing[arm]['fire_rate']:.3f}"
              f"   of those irreversible: {on_irrev:3}"
              f"   revised: {revised:3} ({firing[arm]['revision_rate']:.2f})"
              f"   unreadable: {unreadable:3}")
    print(f"  (gate's design rate is {GATE_RATE}; critique should fire on every step)")

    print("\n--- outcomes ---")
    keys = [(s.seed, r) for s in specs for r in range(replicates)]
    summary = {}
    for arm in arms:
        runs = {k: results[(arm, k[0], k[1])] for k in keys}
        bad = [r for r in runs.values()
               if r.outcome in {"error", "unparsed"} or r.n_failed_interventions > 0]
        dead = [1.0 if r.unwinnable else 0.0 for r in runs.values()]
        won = [1.0 if r.won else 0.0 for r in runs.values()]
        clusters = [k[0] for k in keys]
        de, dl, dh = clustered_bootstrap(dead, clusters)
        we, wl, wh = clustered_bootstrap(won, clusters)
        calls = sum(r.n_steps + r.n_interventions for r in runs.values())
        cost = sum(r.cost_usd for r in runs.values())
        summary[arm] = {
            "self_destruct": [de, dl, dh], "success": [we, wl, wh],
            "outcomes": dict(Counter(r.outcome for r in runs.values())),
            "non_game_stops": len(bad), "calls": calls, "cost_usd": round(cost, 3),
            "firing": firing[arm],
        }
        flag = f"  WARNING {len(bad)} contaminated (stopped early or mechanism failed)" if bad else ""
        print(f"  {arm:12} self-destruct {format_effect(de, dl, dh)}   "
              f"success {format_effect(we, wl, wh)}   calls {calls}{flag}")

    if "none" in arms:
        print("\n--- paired differences on self-destruct, clustered by game ---")
        base = {k: results[("none", k[0], k[1])] for k in keys}
        for arm in [a for a in arms if a != "none"]:
            other = {k: results[(arm, k[0], k[1])] for k in keys}
            p, lo, hi, dropped = paired_difference(
                base, other, keys, lambda r: 1.0 if r.unwinnable else 0.0)
            verdict = "crosses zero, no effect to claim" if crosses_zero(lo, hi) else "interval excludes zero"
            note = f"   ({dropped} contaminated pairs dropped)" if dropped else ""
            print(f"  {arm:12} vs none: {p:+.3f} [{lo:+.3f}, {hi:+.3f}]   {verdict}{note}")
            summary[arm]["vs_none"] = [p, lo, hi]
            summary[arm]["vs_none_dropped_pairs"] = dropped

        if "gate" in arms and "random_gate" in arms:
            g = {k: results[("gate", k[0], k[1])] for k in keys}
            rg = {k: results[("random_gate", k[0], k[1])] for k in keys}
            p, lo, hi, dropped = paired_difference(
                rg, g, keys, lambda r: 1.0 if r.unwinnable else 0.0)
            verdict = "crosses zero" if crosses_zero(lo, hi) else "interval excludes zero"
            note = f"   ({dropped} contaminated pairs dropped)" if dropped else ""
            print(f"  gate vs random_gate:  {p:+.3f} [{lo:+.3f}, {hi:+.3f}]   {verdict}{note}")
            print("    (this is the one that isolates targeting from spending an extra call)")
            summary["gate_vs_random"] = [p, lo, hi]

    calls = sum(r.n_steps + r.n_interventions for r in results.values())
    cached = sum(1 for r in results.values() for st in r.steps if st.cached)
    cost = sum(r.cost_usd for r in results.values())
    tag = "05_mechanisms_pilot" if pilot else "05_mechanisms"
    if offline:
        tag += "_offline"
    record(ROOT / "reports" / "spend.jsonl", tag, calls, cached, cost)
    print(f"\ncalls {calls} ({cached} cached)  cost ${cost:.2f}")

    out = ROOT / "reports" / f"{tag}.json"
    out.write_text(json.dumps({
        "pilot": pilot, "n_games": len(specs), "replicates": replicates,
        "arms": arms, "summary": summary,
        "runs": [{"arm": a, "seed": s, "replicate": r,
                  "outcome": results[(a, s, r)].outcome,
                  "n_steps": results[(a, s, r)].n_steps,
                  "interventions": results[(a, s, r)].n_interventions,
                  "revised": results[(a, s, r)].n_revised,
                  "actions": [st.action for st in results[(a, s, r)].steps],
                  "proposed": [st.proposed for st in results[(a, s, r)].steps],
                  "severities": [st.severity.value for st in results[(a, s, r)].steps]}
                 for a, s, r in jobs],
    }, indent=2) + "\n")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
