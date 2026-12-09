"""An append-only record of what was actually spent.

Storing spend as a field on the results file loses it. Re-running an experiment
against a warm cache legitimately costs nothing, so the field is rewritten to
zero and the real figure — the one that was paid the first time — is gone, with
no error and no gap to notice. This is not hypothetical; it happened in the
companion `rag-evidence` project.

An append-only log cannot be rewritten by a later run. The total is whatever the
log sums to.

The implementation now comes from ``notproven``, shared with the sibling
projects, so every entry also records the model that was asked. The entries
this project wrote before the move used a shorter schema (``calls`` /
``cached`` / ``live``, no model); they were converted once, one row for one row
with the cost untouched, and the model filled in from ``DEFAULT_MODEL``, the
only model any script here had ever been run with.
"""

from __future__ import annotations

from notproven.ledger import by_experiment, format_total, read, record, total

__all__ = ["record", "total", "by_experiment", "format_total", "read"]
