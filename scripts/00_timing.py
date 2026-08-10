"""One rollout, measured, before anything is scaled up.

A trajectory is inherently serial: step k+1 cannot be prompted until step k has
been executed, so the only axis available for parallelism is across games. That
makes the per-step latency the number that decides what the full design costs in
wall clock, and it is worth knowing before committing to a matrix rather than
after.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from agentrecovery.games import generate
from agentrecovery.env import optimal_plan
from agentrecovery.policy import SYSTEM_PROMPT, rollout
from agentrecovery.runner import ModelConfig, ModelRunner

ROOT = Path(__file__).resolve().parent.parent
SEED = 11


def main() -> None:
    game = generate(SEED, ROOT / "games", preset="smoke")
    optimal = optimal_plan(game)
    print(f"game seed {SEED}: optimal plan is {len(optimal)} moves")

    runner = ModelRunner(
        cache_dir=ROOT / "cache",
        config=ModelConfig(system_prompt=SYSTEM_PROMPT),
    )
    run = rollout(game, runner, replicate=0, max_steps=40)

    live = [s.latency_s for s in run.steps if not s.cached]
    print(f"\noutcome: {run.outcome}  steps: {run.n_steps}  (optimal {len(optimal)})")
    print(f"cost: ${run.cost_usd:.4f}   live wall clock: {run.live_latency_s:.1f}s")
    if live:
        print(
            f"per-step latency: median {statistics.median(live):.1f}s  "
            f"min {min(live):.1f}s  max {max(live):.1f}s  n={len(live)}"
        )

    print("\nstep-by-step (the agent never sees these distances):")
    for s in run.steps:
        d = f"{s.dist_before}->{s.dist_after if s.dist_after is not None else 'DEAD'}"
        flags = "".join(["I" if s.injected else "", "X" if s.off_list else ""])
        print(f"  {s.index:2d} {d:>9}  {s.severity.value:<10} {flags:<2} {s.action}")

    out = ROOT / "reports" / "00_timing.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({
        "seed": SEED,
        "optimal_len": len(optimal),
        "outcome": run.outcome,
        "n_steps": run.n_steps,
        "cost_usd": round(run.cost_usd, 4),
        "live_latency_s": round(run.live_latency_s, 1),
        "median_step_latency_s": round(statistics.median(live), 1) if live else None,
        "steps": [
            {
                "index": s.index, "action": s.action, "severity": s.severity.value,
                "dist_before": s.dist_before, "dist_after": s.dist_after,
                "off_list": s.off_list, "latency_s": round(s.latency_s, 2),
            }
            for s in run.steps
        ],
    }, indent=2) + "\n")
    print(f"\nwrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
