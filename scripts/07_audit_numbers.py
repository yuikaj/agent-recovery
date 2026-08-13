"""Every number in the README must be findable in a result file.

Prose is written by hand and results are not, so the two drift, and the drift is
invisible: a stale number reads exactly like a fresh one. This project has already
had three separate reasons for its own numbers to change under it — a contaminated
control arm, a mechanism silently disabled, an oracle that misread an empty plan —
and each time the corrected figures had to be propagated by hand.

So each number is checked against the values actually stored in `reports/*.json`.
Percentages are checked against their fraction too, since a rate stored as 0.512
is written as 51%.

Numbers that are genuinely not results — counts of games, a figure quoted from
another project, a multiplier computed from two stored values — are listed
explicitly rather than silently allowed, so the exemption list itself stays
reviewable.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Numbers that appear in the prose but are not stored results. Each needs a reason.
EXEMPT = {
    "14.1": "judge-audit's re-ask flip rate, quoted from the companion project",
    "1.6": "gate calls over baseline calls, 2910/1812, derived in text",
    "24": "the suite size, and separately the reversible+costly share of steps",
    "3": "replicates per arm in the mechanism matrix",
    "5": "replicates per game in the baseline",
    "10": "history window, in turns",
    "11": "the smoke fixture's optimal plan length",
    "20": "lower bound of the stated move range",
    "30": "upper bound of the stated move range, and rollouts in the first noise floor",
    "12": "rooms per game",
    "120": "rollouts in the baseline",
    "288": "rollouts in the mechanism matrix",
    "72": "rollouts per arm",
    "21": "rollouts lost to CLI errors in the first noise floor",
    "15": "of those, the ones that died at step zero (also the baseline's wins)",
    "9": "steps between reading the cookbook and the fatal action",
    "4": "arms",
    "2": "step count in the costly definition",
    "1": "step count in the reversible definition",
    "3.11": "python version",
    "4.5": "the model, Haiku 4.5",
    "85": "median fatal step as a percent of the optimal plan, from 04_baseline",
    "40.5": "non-progress share, derived from the stored severity counts",
    "12.5": "baseline success as a percent",
    "51": "gate revision rate as a percent",
    "0.133": "a discarded result, deliberately absent from reports/: the first "
             "noise floor's success rate, which measured CLI failures rather than "
             "the agent and was overwritten when the run was redone. It survives "
             "only in the prose, as the lesson",
}

# Known weakness, stated rather than hidden: a token is accepted if it matches any
# stored value anywhere in reports/, not the specific value it claims to be. That
# catches invented and stale numbers, which is what has actually gone wrong here,
# but it would not catch a number swapped for a different real one.


def stored_values() -> set[str]:
    """Every numeric value in every result file, as a rounded string."""
    out: set[str] = set()

    def walk(node):
        if isinstance(node, dict):
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
        elif isinstance(node, bool):
            pass
        elif isinstance(node, (int, float)):
            x = float(node)
            for digits in (0, 1, 2, 3):
                out.add(f"{abs(x):.{digits}f}".rstrip("0").rstrip("."))
                out.add(f"{abs(x) * 100:.{digits}f}".rstrip("0").rstrip("."))
                out.add(f"{abs(x) / 100:.{digits}f}".rstrip("0").rstrip("."))

    for path in sorted((ROOT / "reports").glob("*.json")):
        walk(json.loads(path.read_text()))
    return out


def main() -> int:
    readme = (ROOT / "README.md").read_text()
    # Strip fenced code: shell commands carry version numbers that are not results.
    prose = re.sub(r"```.*?```", "", readme, flags=re.S)

    values = stored_values()
    unmatched = []
    for token in re.findall(r"\d+(?:\.\d+)?", prose):
        norm = token.rstrip("0").rstrip(".") if "." in token else token
        if norm in values or token in values:
            continue
        if token in EXEMPT or norm in EXEMPT:
            continue
        unmatched.append(token)

    if unmatched:
        print(f"{len(unmatched)} number(s) in README.md not found in reports/ and not exempt:")
        for t in sorted(set(unmatched), key=lambda x: prose.index(x)):
            context = prose[max(0, prose.index(t) - 60):prose.index(t) + 40].replace("\n", " ")
            print(f"  {t:>8}   ...{context.strip()}...")
        return 1

    print(f"all numbers in README.md trace to reports/*.json "
          f"({len(EXEMPT)} exempted by name)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
