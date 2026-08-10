"""Generating the fixed suite of games the whole study runs on.

Games are generated once, from recorded seeds, and committed as a manifest rather
than regenerated on demand. Two reasons, both learned the hard way elsewhere in
this portfolio:

* A suite that is regenerated per run silently changes the population being
  measured. Any difference between two conditions then confounds "the recovery
  mechanism helped" with "this run drew easier games".
* Generation is the slow part (Inform 7 compiles each game). Caching it keeps the
  experiment loop fast enough to iterate on.

Only games that carry at least one *fatal* action are kept. The severity ladder
is the axis of the whole study, and a game whose worst outcome is "walk back two
rooms" cannot exercise its top rung.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from dataclasses import dataclass, asdict
from pathlib import Path


COOKING = "tw-cooking"

# Held fixed within a preset so seed is the only thing that varies. --cook and
# --cut are what introduce irreversible actions; without them every mistake in a
# generated game is a navigation mistake, which is the reversible rung only.
#
# Two presets, because they answer different questions and conflating them would
# make the test suite quietly depend on the experiment's difficulty setting:
#
# "smoke" is small and fast, and every assertion in the test suite was verified
# against it by hand. Tests pin it explicitly.
#
# "main" is what the experiments run on. The first measured trajectory on "smoke"
# finished in 13 steps against an optimal 11, which leaves almost no room for an
# injected error to propagate into: the agent was already close enough to optimal
# that its own behaviour could not be distinguished from recovery. A longer recipe
# and twice the rooms are what buy that room back, taking the optimal solution
# from 11 moves to 19.
#
# ``--drop`` is deliberately absent from both. Bounding inventory capacity yields
# games the planner cannot solve, so `policy_commands` comes back empty on turn
# zero and the distance oracle — which the entire study depends on — does not
# exist. Measured across the difficulty ladder on 2026-08-09:
#
#   recipe 2, take 1, go 6,  cook cut          optimal 11
#   recipe 3, take 3, go 6,  cook cut          optimal 15
#   recipe 3, take 3, go 6,  open cook cut     optimal 16
#   recipe 3, take 3, go 12, cook cut          optimal 19
#   recipe 3, take 3, go 6,  cook cut drop     no policy at all
PRESETS: dict[str, list[str]] = {
    "smoke": ["--recipe", "2", "--take", "1", "--go", "6", "--cook", "--cut"],
    "main": ["--recipe", "3", "--take", "3", "--go", "12", "--cook", "--cut"],
}


@dataclass(frozen=True)
class GameSpec:
    """One generated game, plus the facts about it that gate inclusion."""

    seed: int
    family: str
    path: str
    optimal_plan_len: int
    max_score: int

    def as_json(self) -> dict:
        return asdict(self)


def _tw_make() -> str:
    """Locate `tw-make` next to the running interpreter before trusting PATH.

    Under pytest, or any caller that did not activate the virtualenv, the venv's
    bin directory is absent from PATH and a bare "tw-make" raises FileNotFoundError
    from deep inside subprocess. Resolving it here keeps the failure legible and
    makes the package work regardless of how it was invoked.
    """
    local = Path(sys.executable).parent / "tw-make"
    if local.exists():
        return str(local)
    found = shutil.which("tw-make")
    if found:
        return found
    raise RuntimeError(
        "tw-make not found. Install textworld into this interpreter: "
        f"{sys.executable} -m pip install textworld"
    )


def generate(seed: int, out_dir: Path, preset: str = "main", family: str = COOKING) -> Path:
    """Compile one game and return its path, reusing the file if it exists.

    The preset is part of the filename: two games from the same seed at different
    difficulties are different games, and letting them collide on disk would mean
    silently running the experiment on whichever was compiled first.
    """
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}; have {sorted(PRESETS)}")
    args = PRESETS[preset]
    out_dir.mkdir(parents=True, exist_ok=True)
    # The filename carries a digest of the arguments, not just the preset's name.
    # Naming alone is not enough: editing a preset in place leaves games compiled
    # from the old arguments sitting on disk under the new name, and `generate`
    # hands them straight back. That happened here — dropping `--drop` from "main"
    # silently reused games that still had it — and it was caught only because the
    # oracle guard refuses to run without a policy.
    digest = hashlib.sha256(" ".join(args).encode()).hexdigest()[:8]
    path = out_dir / f"{family}-{preset}-{digest}-{seed}.z8"
    if path.exists():
        return path
    cmd = [_tw_make(), family, *args, "--seed", str(seed), "--output", str(path)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not path.exists():
        raise RuntimeError(f"tw-make failed for seed {seed}:\n{proc.stderr[-2000:]}")
    return path


def write_manifest(specs: list[GameSpec], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([s.as_json() for s in specs], indent=2) + "\n")


def read_manifest(path: Path) -> list[GameSpec]:
    return [GameSpec(**d) for d in json.loads(path.read_text())]
