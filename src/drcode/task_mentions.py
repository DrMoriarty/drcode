"""Task-mention pointers ("Points of interest") for the agent's first prompt.

When a task's pending input mentions other tasks by id (`#<8-hex>`, e.g.
"a similar problem was already fixed in #b63d2ad8"), the coding agent
would otherwise have to GUESS to run `search_task_history`, pick the
right keywords and follow up with `read_file` — three steps, three
chances to miss, and no direct pointers anywhere in its context. On
every activation the pipeline extracts the mentions from the pending
prompt and appends a compact pointer block AFTER the user text of the
FIRST prompt (the same seam the on_task_start workflow instructions
use — a tail injection inside the same user message, the system prompt
stays untouched for the prefix cache): per mentioned task — id, title,
LIVE status, mergedness (the
batched `TaskEnvironment.unmerged_ids`), the `drcode/<id>` branch name,
the top edited files and the metadata path (`.drcode/tasks/<id>.json`)
whose skeleton the agent reads itself.

Hard rules of the contract:

- The block is computed FRESH on every activation and NEVER persisted
  into the task — the status/mergedness it reports are always live.
- Pointers ONLY: no final responses, no diffs, no transcript content —
  the metadata (skeleton) path is named so the agent pulls the details
  itself, metadata-only reads, never the sidecar transcripts.
- An empty mention list produces NO block at all (zero regression on
  the prompt).

The regex is deliberately SHARED with the TUI (core.blocks.
TASK_MENTION_RE): a mention renders as a clickable link exactly when it
is extracted here.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .config import PROJECT_STATE_DIRNAME
from .core.blocks import TASK_MENTION_RE

#: Max mentioned tasks rendered in detail; the rest collapse into ONE
#: overflow line pointing at search_task_history (anti-noise cap).
MAX_POI_TASKS = 5
#: Max edited files listed per mentioned task.
MAX_POI_FILES = 5

POI_HEADING = "# Points of interest"

#: Heading of the on_task_start workflow-instructions block
#: (`core/pipeline_hooks.py` output). Shared with
#: `core/pipeline_agent_run.py` (which injects the block) and the TUI's
#: chat timeline (which splits the combined first prompt back into
#: visually separated blocks at render time) — one spelling everywhere.
WORKFLOW_HEADING = "# Project workflow instructions"

_POI_INTRO = (
    "The prompt above mentions other tasks by id. Live pointers, read from "
    "the task archive just now (NO transcript content included — open the "
    "'details' path yourself for the prompts / final responses):"
)

# Metadata status value → short live-state note. Non-final statuses say
# EXPLICITLY that no verified fix exists yet, so the agent never counts on
# a mentioned task's work being available.
_STATUS_NOTES: dict[str, str] = {
    "draft": "draft — not started, nothing was done",
    "queued": "queued — not started yet",
    "hold": "hold — parked, nothing was done, do NOT count on it",
    "active": "active — being worked on right now",
    "clarification": "awaiting clarification — no verified fix exists",
    "testing": "testing — development finished, tester verdict pending",
    "completed": "completed",
}


def extract_mention_ids(texts: Iterable[str], exclude: str | None = None) -> list[str]:
    """Task ids mentioned as `#<8-hex>` in the given texts.

    Deduplicates (first-occurrence order), lowercases and drops the
    task's OWN id — a self-mention is not a pointer. Reuses the TUI's
    TASK_MENTION_RE so a mention renders as a link exactly when it is
    extracted here.
    """
    ids: list[str] = []
    for text in texts:
        for match in TASK_MENTION_RE.finditer(text):
            task_id = match.group(1).lower()
            if task_id == exclude or task_id in ids:
                continue
            ids.append(task_id)
    return ids


def _read_metadata(path: Path) -> dict[str, Any] | None:
    """Cheap metadata-only read of `.drcode/tasks/<id>.json`.

    The sidecar transcripts (`<id>.transcript.json`) are NEVER touched —
    same discipline as task_search. Corrupted/unreadable → None (a
    vanished or foreign id degrades to a bare pointer line, never an
    error).
    """
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _status_note(data: dict[str, Any]) -> str:
    status = str(data.get("status") or "")
    return _STATUS_NOTES.get(status, f"status {status or 'unknown'}")


def build_points_of_interest(
    mentioned_ids: list[str],
    tasks_dir: Path,
    task_env: Any = None,
) -> str | None:
    """Build the compact "Points of interest" tail block.

    *mentioned_ids* — the pre-extracted mention ids (see
    `extract_mention_ids`); *tasks_dir* — the MAIN checkout's
    `.drcode/tasks/` (the pipeline's `manager.storage.tasks_dir` — under
    worktree isolation a task has no `.drcode/tasks/` of its own);
    *task_env* — the pipeline's `TaskEnvironment` (or any duck-typed
    stub with `.active` / `.branch(id)` / `.unmerged_ids(ids)`) for the
    live mergedness half; None/inactive → the branch clauses are
    omitted entirely (isolation off means no `drcode/<id>` branches
    exist and `unmerged_ids` degenerates to an empty set — reporting
    "merged" there would be a lie).

    Returns None when there is nothing to show (empty id list) — the
    caller must not append anything.
    """
    if not mentioned_ids:
        return None
    env_active = bool(getattr(task_env, "active", False))
    unmerged: set[str] = set()
    if env_active:
        unmerged = task_env.unmerged_ids(list(mentioned_ids)) or set()

    lines: list[str] = []
    shown = mentioned_ids[:MAX_POI_TASKS]
    for task_id in shown:
        data = _read_metadata(tasks_dir / f"{task_id}.json")
        if data is None:
            note = "task file not found (deleted or foreign id)"
        else:
            note = _status_note(data)
            files = [p for p in (data.get("edited_files") or []) if isinstance(p, str)][
                :MAX_POI_FILES
            ]
            if files:
                note += "; files: " + ", ".join(files)
            note += f"; details: {PROJECT_STATE_DIRNAME}/tasks/{task_id}.json"
        if env_active:
            branch = task_env.branch(task_id)
            if task_id in unmerged:
                note += f"; branch {branch} has UNMERGED commits"
            else:
                note += f"; branch {branch}, no unmerged commits"
        title = str((data or {}).get("title") or "").strip()
        label = f'"{title}" — ' if title else ""
        lines.append(f"- #{task_id} — {label}{note}")
    extra = len(mentioned_ids) - len(shown)
    if extra > 0:
        lines.append(
            f"- (+{extra} more mentioned task(s) not shown — use search_task_history)"
        )
    return f"{POI_HEADING}\n\n{_POI_INTRO}\n\n" + "\n".join(lines)
