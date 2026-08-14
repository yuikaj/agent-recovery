"""Store the window comparison's paired difference instead of computing it ad hoc.

The README quotes +0.067 [-0.067, +0.233] for the effect of showing the agent its
entire trajectory rather than the last ten turns. That number was originally
produced by a throwaway script and never written anywhere, which the provenance
audit caught: a figure in the prose with nothing behind it is exactly what the
audit exists to find, and exempting it would have defeated the point.

Reads `02_window.json`, writes the difference back into it. No model calls.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def paired_clustered_difference(pairs, seed=0, n_boot=10_000):
    """pairs: list of (cluster, value_b - value_a)."""
    by_cluster = defaultdict(list)
    for cluster, delta in pairs:
        by_cluster[cluster].append(delta)
    clusters = sorted(by_cluster)   # never insertion order
    flat = [v for c in clusters for v in by_cluster[c]]
    point = sum(flat) / len(flat)
    rng = random.Random(seed)
    draws = []
    for _ in range(n_boot):
        sample = []
        for _ in range(len(clusters)):
            sample.extend(by_cluster[clusters[rng.randrange(len(clusters))]])
        draws.append(sum(sample) / len(sample))
    draws.sort()
    return point, draws[int(0.025 * n_boot)], draws[int(0.975 * n_boot)]


def main() -> None:
    path = ROOT / "reports" / "02_window.json"
    data = json.loads(path.read_text())

    short = {(r["seed"], r["replicate"]): r for r in data["10"]["runs"]}
    full = {(r["seed"], r["replicate"]): r for r in data["45"]["runs"]}
    keys = sorted(short)

    def dead(run):
        return 1.0 if run["outcome"] == "unwinnable" else 0.0

    pairs = [(k[0], dead(full[k]) - dead(short[k])) for k in keys]
    point, lo, hi = paired_clustered_difference(pairs)

    data["paired_difference_self_destruct"] = {
        "description": "full history minus 10-turn window, clustered by game",
        "estimate": point, "low": lo, "high": hi,
        "crosses_zero": lo <= 0.0 <= hi,
        "n_pairs": len(keys),
    }
    path.write_text(json.dumps(data, indent=2) + "\n")
    print(f"full history minus 10-turn window: {point:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    print(f"crosses zero: {lo <= 0.0 <= hi}")
    print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
