"""Calling a model, with caching that does not quietly destroy the experiment.

Adapted from the runner in the companion ``rag-evidence`` and ``judge-audit``
projects. Calls go through the Claude Code CLI in headless mode, which bills a
subscription rather than an API key.

Two things carry over unchanged because they were expensive to learn:

**The cache key includes a replicate index.** Every condition here is measured
over repeated rollouts, because a single rollout cannot separate "the injected
error changed the outcome" from "the agent was going to wobble anyway". A cache
keyed on the prompt alone hands back the first reply to every repeat and reports
a perfectly deterministic agent no matter how erratic it is, with nothing in the
output to suggest anything went wrong.

**The invocation is stripped down.** ``--tools`` with no arguments drops roughly
26k tokens of tool schema; ``--setting-sources ""`` and a neutral working
directory stop this repository's own notes from loading into the context of the
model being measured. An agent that has read the experiment's design documents is
not the agent under study.

One thing is specific to this project. The prompt for step *k* contains the
trajectory that led to it, so identical prefixes hash identically and share cache
entries. That is what makes branching affordable: a clean run and an injected run
pay only for the steps after they diverge.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
import time
from dataclasses import dataclass, asdict
from pathlib import Path

DEFAULT_MODEL = "claude-haiku-4-5-20251001"

_USAGE_LIMIT_MARKERS = ("usage limit", "rate limit", "429", "quota", "resets at",
                        "too many requests")


def _is_usage_limit(detail: str) -> bool:
    low = detail.lower()
    return any(m in low for m in _USAGE_LIMIT_MARKERS)


@dataclass(frozen=True)
class ModelConfig:
    """Everything that can change a reply, recorded so results stay auditable."""

    model: str = DEFAULT_MODEL
    system_prompt: str = ""
    max_turns: int = 1

    def fingerprint(self) -> str:
        return hashlib.sha256(
            json.dumps(asdict(self), sort_keys=True).encode()
        ).hexdigest()[:16]


@dataclass
class Completion:
    """One raw reply, before anything has been read out of it."""

    raw: str
    replicate: int
    cached: bool = False
    cost_usd: float = 0.0
    latency_s: float = 0.0
    error: str | None = None


class ModelRunner:
    """Runs prompts through the Claude Code CLI, caching per replicate."""

    def __init__(
        self,
        cache_dir: str | Path,
        config: ModelConfig | None = None,
        neutral_cwd: str | Path | None = None,
        timeout: int = 120,
        retries: int = 5,
        offline: bool = False,
    ):
        self.config = config or ModelConfig()
        self.cache_dir = Path(cache_dir) / self.config.fingerprint()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cwd = Path(neutral_cwd) if neutral_cwd else Path(tempfile.gettempdir())
        self.timeout = timeout
        self.retries = retries
        # Offline mode answers only from cache and never spawns the CLI. Analysis
        # gets re-run far more often than it gets run, and re-deriving a number
        # from trajectories already paid for should not cost anything.
        self.offline = offline

    def _cache_path(self, prompt: str, replicate: int) -> Path:
        key = hashlib.sha256(
            f"{self.config.fingerprint()}\x00{replicate}\x00{prompt}".encode()
        ).hexdigest()
        return self.cache_dir / f"{key}.json"

    def _invoke(self, prompt: str) -> tuple[str, float, float, str | None]:
        cmd = [
            "claude", "-p", prompt,
            "--model", self.config.model,
            "--tools",
            "--setting-sources", "",
            "--strict-mcp-config",
            "--exclude-dynamic-system-prompt-sections",
            "--max-turns", str(self.config.max_turns),
            "--output-format", "json",
        ]
        if self.config.system_prompt:
            cmd[5:5] = ["--system-prompt", self.config.system_prompt]

        started = time.monotonic()
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True,
                timeout=self.timeout, cwd=str(self.cwd),
            )
        except subprocess.TimeoutExpired:
            return "", 0.0, time.monotonic() - started, "timeout"
        elapsed = time.monotonic() - started

        if proc.returncode != 0:
            # Both streams, because the CLI does not reliably use stderr: the first
            # batch of failures here recorded "exit 1: " with nothing after it, and
            # the diagnosis had to come from *when* they happened rather than from
            # what they said.
            detail = (proc.stderr.strip() or proc.stdout.strip())[-300:]
            kind = "usage-limit" if _is_usage_limit(detail) else f"exit {proc.returncode}"
            return "", 0.0, elapsed, f"{kind}: {detail}"
        try:
            payload = json.loads(proc.stdout)
        except json.JSONDecodeError:
            return proc.stdout, 0.0, elapsed, "unparseable CLI output"
        if payload.get("is_error"):
            return "", 0.0, elapsed, "CLI reported error"
        return (
            payload.get("result", ""),
            float(payload.get("total_cost_usd", 0.0)),
            elapsed,
            None,
        )

    def complete(self, prompt: str, replicate: int = 0) -> Completion:
        """One raw reply, cached.

        The cache stores the reply text, not the parsed action. Parsing is a
        decision that tends to get revised, and a cache of parsed actions would
        freeze the old decision into every later run without saying so.
        """
        path = self._cache_path(prompt, replicate)
        if path.exists():
            data = json.loads(path.read_text())
            return Completion(raw=data["raw"], replicate=replicate, cached=True)

        if self.offline:
            return Completion(raw="", replicate=replicate, error="not cached (offline)")

        # Transient failures are retried rather than recorded as the agent's
        # behaviour. A rollout that stops because one call timed out is not a
        # rollout in which the agent gave up, and counting it as one would put
        # infrastructure noise straight into the outcome column.
        raw = ""
        cost = latency = 0.0
        err: str | None = None
        for attempt in range(self.retries):
            raw, cost, latency, err = self._invoke(prompt)
            if err is None:
                break
            if err.startswith("usage-limit"):
                # Retrying is pointless and actively harmful: the window resets in
                # hours, not seconds, so backoff spends the remaining budget on
                # calls that cannot succeed. The eight failures in the first
                # baseline and the eighteen in the first mechanism matrix were all
                # this, and they were misread as flakiness because the error text
                # was being discarded.
                break
            if attempt + 1 < self.retries:
                # Exponential, not linear. The failures this replaces arrived in a
                # burst at the tail of a long run and on consecutive games, which
                # is what a rate limit looks like rather than a flaky process; a
                # few seconds of backoff never outlives one.
                time.sleep(min(60.0, 4.0 * 2 ** attempt))
        # Errors are deliberately not cached: a timeout should be retried on the
        # next run, not frozen into the dataset as a permanent non-answer.
        if err is None:
            path.write_text(json.dumps({"raw": raw, "error": None}))
        return Completion(
            raw=raw, replicate=replicate, cached=False,
            cost_usd=cost, latency_s=latency, error=err,
        )
