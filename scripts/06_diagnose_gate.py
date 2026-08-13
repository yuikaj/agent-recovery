"""Why did the gate stop changing the agent's mind?

In the pilot the gate revised the proposed command 48% of the times it fired. In
the full matrix it revised 11%, and the absolute count barely moved — 32 to 33 —
across four and a half times as many firings. Outside the four pilot games the
gate essentially never revised anything. A behavioural difference that large,
appearing exactly at the boundary of the pilot, looks like a bug rather than a
property of the agent.

Two explanations produce identical rows in the data as it was recorded:

*The agent confirms.* It reads the gate, states the requirement, and repeats its
command because it believes the command is right.

*The reply cannot be read.* The gate asks it to state the recipe first and then
end with an ACTION line. If it does not end with one, the parser refuses — as it
should, since guessing would fabricate a decision — and the proposal stands. That
is recorded as "fired, did not revise", which is what confirmation looks like.

Those are entirely different findings and the distinction was not being stored.
It is now, and this replays the finished trajectories from cache to recover it.
No model call is made: the runner is offline, so anything not already paid for is
reported as missing rather than bought again.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from agentrecovery.games import read_manifest
from agentrecovery.policy import SYSTEM_PROMPT, rollout
from agentrecovery.runner import ModelConfig, ModelRunner

ROOT = Path(__file__).resolve().parent.parent
REPLICATES = 3
MAX_STEPS = 45
WINDOW = 10


def main() -> None:
    specs = read_manifest(ROOT / "games" / "manifest.json")
    runner = ModelRunner(cache_dir=ROOT / "cache",
                         config=ModelConfig(system_prompt=SYSTEM_PROMPT),
                         offline=True)

    pilot_seeds = {s.seed for s in specs[:4]}
    rows = []
    incomplete = 0
    for spec in specs:
        for r in range(REPLICATES):
            run = rollout(ROOT / spec.path, runner, r, MAX_STEPS, WINDOW, None, "gate", spec.seed)
            if run.outcome == "error":
                incomplete += 1
            for st in run.steps:
                if st.fired:
                    rows.append({
                        "seed": spec.seed, "replicate": r, "step": st.index,
                        "pilot_game": spec.seed in pilot_seeds,
                        "proposed": st.proposed, "final": st.action,
                        "revised": st.revised, "unreadable": st.unparsed_review,
                    })

    print(f"replayed from cache; {incomplete} rollouts hit an uncached step and stopped early\n")
    if not rows:
        print("no gate firings recovered from cache")
        return

    def report(label, subset):
        if not subset:
            print(f"{label:26} no firings")
            return
        rev = sum(1 for x in subset if x["revised"])
        unread = sum(1 for x in subset if x["unreadable"])
        print(f"{label:26} fired {len(subset):4}   revised {rev:4} ({rev/len(subset):.2f})"
              f"   unreadable {unread:4} ({unread/len(subset):.2f})")

    report("all gate firings", rows)
    report("  pilot games (first 4)", [x for x in rows if x["pilot_game"]])
    report("  the other 20 games", [x for x in rows if not x["pilot_game"]])

    readable = [x for x in rows if not x["unreadable"]]
    report("readable replies only", readable)

    print("\nwhat the gate was fired on:")
    print(" ", dict(Counter(x["proposed"].split()[0] for x in rows)))
    print("\nwhen it revised, what did it switch to:")
    print(" ", dict(Counter(x["final"].split()[0] for x in rows if x["revised"]).most_common(6)))

    out = ROOT / "reports" / "06_gate_diagnosis.json"
    out.write_text(json.dumps({
        "n_firings": len(rows),
        "incomplete_rollouts": incomplete,
        "overall": {"revised": sum(1 for x in rows if x["revised"]),
                    "unreadable": sum(1 for x in rows if x["unreadable"])},
        "pilot_games": {"n": sum(1 for x in rows if x["pilot_game"]),
                        "revised": sum(1 for x in rows if x["pilot_game"] and x["revised"]),
                        "unreadable": sum(1 for x in rows if x["pilot_game"] and x["unreadable"])},
        "other_games": {"n": sum(1 for x in rows if not x["pilot_game"]),
                        "revised": sum(1 for x in rows if not x["pilot_game"] and x["revised"]),
                        "unreadable": sum(1 for x in rows if not x["pilot_game"] and x["unreadable"])},
        "firings": rows,
    }, indent=2) + "\n")
    print(f"\nwrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
