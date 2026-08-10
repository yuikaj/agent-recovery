"""An append-only record of what was actually spent.

Storing spend as a field on the results file loses it. Re-running an experiment
against a warm cache legitimately costs nothing, so the field is rewritten to
zero and the real figure — the one that was paid the first time — is gone, with
no error and no gap to notice. This is not hypothetical; it happened in the
companion `rag-evidence` project.

An append-only log cannot be rewritten by a later run. The total is whatever the
log sums to.
"""

from __future__ import annotations

import json
from pathlib import Path


def record(path: str | Path, experiment: str, calls: int, cached: int, cost_usd: float) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a") as fh:
        fh.write(json.dumps({
            "experiment": experiment,
            "calls": calls,
            "cached": cached,
            "live": calls - cached,
            "cost_usd": round(cost_usd, 4),
        }) + "\n")


def total(path: str | Path) -> dict:
    p = Path(path)
    if not p.exists():
        return {"calls": 0, "live": 0, "cost_usd": 0.0}
    rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    return {
        "calls": sum(r["calls"] for r in rows),
        "live": sum(r["live"] for r in rows),
        "cost_usd": round(sum(r["cost_usd"] for r in rows), 4),
    }
