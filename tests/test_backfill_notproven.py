"""Every published interval, recomputed through notproven, keeps its verdict.

The move from this project's own bootstrap (``random`` + index percentiles) to
``notproven`` (numpy + interpolated percentiles) shifts some bounds in the third
decimal. That is resampling noise, not a finding, but it must never flip a
claim: an interval that excluded zero still has to, and one that crossed zero
still has to. Recomputed from the per-rollout records in ``reports/*.json``, so
no model calls and no cache are needed.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import pytest

from agentrecovery.stats import clustered_bootstrap, crosses_zero

REPORTS = Path(__file__).resolve().parent.parent / "reports"
TOL = 0.02   # largest shift seen when migrating was 0.014


def _load(name):
    path = REPORTS / f"{name}.json"
    if not path.exists():
        pytest.skip(f"{path.name} not present")
    return json.loads(path.read_text())


def _cases():
    out = []
    d = _load("04_baseline")
    runs = d["runs"]
    cl = [r["seed"] for r in runs]
    out.append(("04 success", d["success"], [r["outcome"] == "won" for r in runs], cl))
    out.append(("04 self_destruct", d["self_destruct"],
                [r["outcome"] == "unwinnable" for r in runs], cl))

    d = _load("05_mechanisms")
    by = defaultdict(dict)
    for r in d["runs"]:
        by[r["arm"]][(r["seed"], r["replicate"])] = r
    for arm in d["arms"]:
        ks = sorted(by[arm])
        for field, outcome in (("self_destruct", "unwinnable"), ("success", "won")):
            out.append((f"05 {arm} {field}", d["summary"][arm][field],
                        [by[arm][k]["outcome"] == outcome for k in ks], [k[0] for k in ks]))

    def diff(a, b):
        ks = [k for k in sorted(set(by[a]) & set(by[b]))
              if by[a][k]["outcome"] not in {"error", "unparsed"}
              and by[b][k]["outcome"] not in {"error", "unparsed"}]
        vals = [(by[b][k]["outcome"] == "unwinnable") - (by[a][k]["outcome"] == "unwinnable")
                for k in ks]
        return vals, [k[0] for k in ks]

    for arm in d["arms"]:
        if "vs_none" in d["summary"][arm]:
            out.append((f"05 {arm} vs none", d["summary"][arm]["vs_none"], *diff("none", arm)))
    out.append(("05 gate vs random_gate", d["summary"]["gate_vs_random"],
                *diff("random_gate", "gate")))
    return out


@pytest.mark.parametrize("label,stored,values,clusters", _cases(),
                         ids=lambda x: x if isinstance(x, str) else "")
def test_published_interval_keeps_its_verdict(label, stored, values, clusters):
    est, lo, hi = clustered_bootstrap(values, clusters)
    assert est == pytest.approx(stored[0], abs=1e-12)   # point estimates are exact
    assert abs(lo - stored[1]) <= TOL and abs(hi - stored[2]) <= TOL
    if label.endswith(("vs none", "vs random_gate")):
        assert crosses_zero(lo, hi) == crosses_zero(stored[1], stored[2])
