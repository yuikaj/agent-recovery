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

import json
import shutil
import subprocess
import sys
from dataclasses import dataclass, asdict
from pathlib import Path


COOKING = "tw-cooking"

# Held fixed across the suite so seed is the only thing that varies. --cook and
# --cut are what introduce irreversible actions; without them every mistake in a
# generated game is a navigation mistake, which is the reversible rung only.
COOKING_ARGS = ["--recipe", "2", "--take", "1", "--go", "6", "--cook", "--cut"]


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


def generate(seed: int, out_dir: Path, family: str = COOKING) -> Path:
    """Compile one game and return its path, reusing the file if it exists."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{family}-{seed}.z8"
    if path.exists():
        return path
    cmd = [_tw_make(), family, *COOKING_ARGS, "--seed", str(seed), "--output", str(path)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not path.exists():
        raise RuntimeError(f"tw-make failed for seed {seed}:\n{proc.stderr[-2000:]}")
    return path


def write_manifest(specs: list[GameSpec], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([s.as_json() for s in specs], indent=2) + "\n")


def read_manifest(path: Path) -> list[GameSpec]:
    return [GameSpec(**d) for d in json.loads(path.read_text())]
