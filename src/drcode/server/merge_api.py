"""REST surface of the task merge state (wave W7 reads + M2 mutations,
§6 of ``docs/serve-design.md``).

The web client's merge screen is the HTTP counterpart of what the TUI's
merge/unmerged screens already show (:mod:`drcode.tui.merge.screen`,
:mod:`drcode.tui.unmerged_screen`): the branch snapshot
(``TaskEnvironment.drcode_branch_state``), the triage report
(``merge_engine.load_report``) and the live conflict state
(``ConflictWorktree``). W7 opened the reads over HTTP; M2 adds the
mutating half — every mutation endpoint is an EXPLICIT human action
behind an HTTP POST (principle 04bee106 stands: no autonomous merge,
drcode still never merges on its own).

Read endpoints:

===================================  ======================================
`GET /tasks/{id}/merge`              the branch snapshot: branch/base names,
                                     the screen's mode (conflict / ff /
                                     staged / unmerged / nothing),
                                     merge-in-progress, is-fast-forward and
                                     the persisted triage report — the same
                                     `_collect_entry` decision tree as
                                     ``tui/unmerged_screen.py:_collect_entry``
`GET /tasks/{id}/merge/files`        the file list: `ConflictWorktree.
                                     file_states()` in the worktree modes,
                                     `git diff --numstat` rows in the
                                     ff/staged modes (screen.py's
                                     `_fetch_diff_stats`)
`GET /tasks/{id}/merge/files/{path}` one file: working-tree content +
                                     parsed hunks (`conflict.parse_hunks`)
                                     and/or the per-file unified diff
                                     (screen.py's `_fetch_file_diff`)
`PUT /tasks/{id}/merge/files/{path}` the manual-edit write (the web
                                     counterpart of the TUI's external
                                     editor / `git mergetool`,
                                     screen.py:1369–1397): body
                                     ``{"content": ...}`` replaces the
                                     working-tree file and stages it when
                                     marker-free (``ConflictWorktree.
                                     write_file`` — the `_write_and_stage`
                                     rule); content that still carries
                                     conflict markers is REFUSED (400,
                                     nothing written, the file stays
                                     unstaged/unmerged)
===================================  ======================================

Mutation endpoints (all under the per-task single-flight lock —
parallel mutations of one task are refused with 409 :class:`MergeBusy`,
the screen's ``_busy``-flag analog):

===================================  ======================================
`POST /tasks/{id}/merge/prepare`     deploy the worktree + triage
                                     (``merge_resolver.prepare`` →
                                     ``merge_base_into_worktree``); an
                                     already parked merge is re-triaged in
                                     place (the engine's resuming), a
                                     strictly ff-able branch with a removed
                                     worktree skips the deploy entirely
                                     (the screen's fast path, the 3f13160b
                                     untracked-pollution guard)
`POST /tasks/{id}/merge/resolve`     body ``{path, hunks|side, choice}``:
                                     hunk decisions → ``apply_hunk``
                                     (ours/theirs/both + stage when the
                                     file turns marker-free) or a
                                     whole-file side decision →
                                     ``take_side``
`POST /tasks/{id}/merge/checks`      the verification funnel
                                     compile/ruff/pyright/pytest (the
                                     screen's ``v``) + the persisted verify
                                     report
                                     ``.drcode/merge_reports/<id>-verify.txt``;
                                     `GET` on the same path serves that
                                     report
`POST /tasks/{id}/merge/commit`      ``merge_engine.finish`` (via
                                     ``ConflictWorktree.commit``) +
                                     ``needs_human=False`` +
                                     ``remove_report``
`POST /tasks/{id}/merge/abort`       ``merge_engine.abort`` +
                                     ``remove_report``
`POST /tasks/{id}/merge/ff`          re-check ``is_fast_forward`` +
                                     ``clear_identical_untracked_for_ff`` +
                                     ``env.ff_merge_branch`` (the screen's
                                     ``f``, the only main-checkout mutation)
`POST /tasks/{id}/merge/resolver`    the guard-wrapped automatic resolver
                                     trigger (the screen's ``A``): refusal
                                     reason → 409, started → 200
`GET /merge/candidates`              the unmerged-branches list (the web
                                     counterpart of the TUI's Ctrl+M sweep):
                                     one row per task whose ``drcode/<id>``
                                     branch still holds commits the base
                                     branch lacks (or whose merge is parked) —
                                     fresh from git on every request, rows
                                     dropping when there is nothing to merge
===================================  ======================================

Every successful mutation broadcasts a ``merge_state`` WS frame
(:func:`drcode.server.blocks.merge_state_frame`) with the FRESH
snapshot — a WS client follows the report / ``needs_human`` /
in-progress transitions without polling the read surface. The two LONG
ops — the prepare deploy and the verification funnel — additionally
stream one ``merge_progress`` WS frame
(:func:`drcode.server.blocks.merge_progress_frame`) at every stage
boundary: per-stage rows (key / label / status / duration / verdict)
plus the percent/ETA footer estimated from the persisted rolling
timings over the same built-in defaults the TUI's ConflictScreen panel
uses — the web client paints the same live progress the TUI does,
without polling.

Degradation, not failure: a task without isolation (no branch, already
merged, isolation off, no task environment at all over a bare-manager
``WebContext``) is a 200 snapshot with ``mode: null`` and a machine-
readable ``reason`` — the same "drop the row" semantics the unmerged
screen applies — while the file-level endpoints 404 when there is no
merge state to look into. Mutations gate with 409 whose message names
the way out. All git calls are sync (120 s timeout inside
:mod:`drcode.conflict` / :mod:`drcode.merge_engine`) and wrapped in
``asyncio.to_thread`` exactly like the TUI workers do.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from aiohttp import web

from .. import merge_engine, merge_resolver
from ..conflict import (
    BOTH,
    OURS,
    THEIRS,
    ConflictWorktree,
    DiffStat,
    FileState,
    Hunk,
    diff_output,
    numstat,
    parse_hunks,
)
from ..models import Task, TaskEvent
from ..task_env import TaskEnvironment, WorktreeUnavailable
from .blocks import merge_progress_frame, merge_state_frame
from .web import (
    CTX_KEY,
    MergeBusy,
    WebContext,
    _Denied,
    _json_body,
    _json_errors,
    _require_known,
)

__all__ = [
    "get_merge_candidates",
    "get_merge_checks",
    "get_merge_file",
    "get_merge_files",
    "get_merge_state",
    "post_merge_abort",
    "post_merge_checks",
    "post_merge_commit",
    "post_merge_ff",
    "post_merge_prepare",
    "post_merge_resolve",
    "post_merge_resolver",
    "put_merge_file",
    "register_merge_routes",
]

#: The worktree-backed modes: the file list/content reads go through a
#: :class:`ConflictWorktree` over the task's worktree directory.
_WORKTREE_MODES = ("conflict", "unmerged")
#: The diff-backed modes: the file list is numstat and the per-file view
#: is a unified diff (ff in the project root, staged in the worktree).
_DIFF_MODES = ("ff", "staged")


# -- the snapshot (sync, blocking — thread-offloaded by the handlers) ----------


@dataclass
class _Snapshot:
    """One task's merge state, fresh from git — the REST projection of
    ``tui/unmerged_screen.py:_collect_entry`` (verbatim decision tree,
    minus the row-dropping: every "no row" outcome becomes ``mode: null``
    plus the machine-readable ``reason`` instead)."""

    branch: str | None
    base_branch: str | None
    #: "conflict" | "ff" | "staged" | "unmerged" — or None: nothing to
    #: merge (see `reason`).
    mode: str | None
    reason: str | None
    in_progress: bool
    is_fast_forward: bool
    #: The persisted triage report of the last engine run, or None.
    report: dict[str, Any] | None


def _snapshot(ctx: WebContext, task: Task) -> _Snapshot:
    """Collect one task's merge state (sync + blocking git reads)."""
    env = ctx.task_env
    branch = env.branch(task.id) if env is not None else ""
    base = env.base_branch() if env is not None else ""
    nothing = _Snapshot(
        branch=branch or None,
        base_branch=base or None,
        mode=None,
        reason=None,
        in_progress=False,
        is_fast_forward=False,
        report=None,
    )
    if env is None:
        nothing.reason = "no_task_environment"
        return nothing
    if not env.active_for(task):
        nothing.reason = "isolation_off"
        return nothing
    project_root = env.project_root
    existing, unmerged = env.drcode_branch_state(pinned=task.isolation_pinned is True)
    if branch not in existing:
        nothing.reason = "no_branch"
        return nothing
    ff_possible = merge_engine.is_fast_forward(project_root, branch, base)
    if branch not in unmerged:
        nothing.reason = "merged"
        nothing.is_fast_forward = ff_possible
        return nothing
    report = merge_engine.load_report(project_root, task.id)
    worktree = env.worktree_path(task.id)
    in_progress = merge_engine.in_progress(worktree)
    if task.needs_human or in_progress:
        mode: str | None = "conflict"
    elif report is not None and report.ok and not report.conflicted:
        # The triage concluded: a ff-ready merge, a resolved-but-staged
        # one, or an up-to-date no-op (the screen drops the row).
        if report.fast_forward is True:
            mode = "ff"
        elif report.fast_forward is None:
            mode = "staged"
        else:
            mode = None
    elif ff_possible:
        mode = "ff"
    else:
        mode = "unmerged"
    return _Snapshot(
        branch=branch,
        base_branch=base,
        mode=mode,
        reason=None if mode else "up_to_date",
        in_progress=in_progress,
        is_fast_forward=ff_possible,
        report=report.to_dict() if report is not None else None,
    )


async def _task_and_snapshot(ctx: WebContext, task_id: str) -> tuple[Task, _Snapshot]:
    """The known task plus its thread-offloaded merge snapshot (the
    KeyError of an unknown id propagates to the 404 mapper)."""
    task = ctx.manager.get(task_id)
    env = ctx.task_env
    if env is None:
        return task, _snapshot(ctx, task)
    return task, await asyncio.to_thread(_snapshot, ctx, task)


def _snapshot_payload(task_id: str, snap: _Snapshot) -> dict[str, Any]:
    return {
        "task": task_id,
        "available": snap.mode is not None,
        "branch": snap.branch,
        "base_branch": snap.base_branch,
        "mode": snap.mode,
        "reason": snap.reason,
        "in_progress": snap.in_progress,
        "is_fast_forward": snap.is_fast_forward,
        "report": snap.report,
    }


# -- file-list / file-content helpers (sync, blocking) --------------------------


def _worktree(ctx: WebContext, task: Task) -> ConflictWorktree | None:
    """The task's :class:`ConflictWorktree`, or None when the worktree
    directory does not exist (never a crash — the caller degrades)."""
    env = ctx.task_env
    if env is None:
        return None
    worktree: Path = env.worktree_path(task.id)
    if not worktree.is_dir():
        return None
    return ConflictWorktree(env.project_root, task.id, worktree)


def _numstat_diff_revs(
    ctx: WebContext, task: Task, snap: _Snapshot
) -> tuple[str | None, str | None, ConflictWorktree | None]:
    """The `(base, branch, worktree)` triple the ff/staged diff views
    resolve their revs from — the report's recorded names when a triage
    report exists, the environment's otherwise (screen.py's
    `_fetch_diff_stats` rev resolution)."""
    wt = _worktree(ctx, task)
    if snap.report is not None:
        return (
            str(snap.report.get("base_branch") or snap.base_branch),
            str(snap.report.get("branch") or snap.branch),
            wt,
        )
    return snap.base_branch, snap.branch, wt


def _ff_numstat(project_root: Path, base: str, branch: str) -> list[DiffStat]:
    """The ff-mode numstat straight in the project root (the fast-path
    ff state has no worktree — the screen diffs exactly there)."""
    return numstat(project_root, f"{base}..{branch}")


def _file_states(ctx: WebContext, task: Task) -> list[FileState]:
    """The worktree file list of the conflict/unmerged modes (sync +
    blocking). An absent worktree degrades to an empty list."""
    wt = _worktree(ctx, task)
    if wt is None:
        return []
    return wt.file_states()


def _file_state_rows(states: list[FileState]) -> list[dict[str, Any]]:
    return [
        {
            "path": s.path,
            "kind": s.kind,
            "unmerged": s.unmerged,
            "has_markers": s.has_markers,
            "hunks": s.hunks,
            "resolved": s.resolved,
        }
        for s in states
    ]


def _numstat_rows(stats: list[DiffStat]) -> list[dict[str, Any]]:
    return [
        {
            "path": s.path,
            "added": s.added,
            "deleted": s.deleted,
            "binary": s.binary,
        }
        for s in stats
    ]


def _hunk_dict(hunk: Hunk) -> dict[str, Any]:
    return {
        "start": hunk.start,
        "end": hunk.end,
        "ours": hunk.ours,
        "base": hunk.base,
        "theirs": hunk.theirs,
        "head_label": hunk.head_label,
        "tail_label": hunk.tail_label,
    }


def _safe_rel_path(raw: str) -> str:
    """The requested file path, jailed to a worktree-relative posix
    shape: absolute paths and `..` climbs are refused (ValueError →
    400) — the same write-jailed discipline the tools layer applies,
    here on a read surface."""
    pure = PurePosixPath(raw)
    if pure.is_absolute() or ".." in pure.parts or not pure.parts:
        raise ValueError(f"invalid file path {raw!r}")
    return str(pure)


# -- mutation infrastructure (M2) -------------------------------------------------
#
# Shape of every mutating handler: parse/validate the body on the loop,
# take the task's single-flight lock (MergeBusy 409 on a second parallel
# mutation — the screen's `_busy` flag analog), run the sync git op in a
# thread (its exceptions propagate through asyncio.to_thread into the
# coarse _json_errors mapping), then broadcast a fresh `merge_state` WS
# frame so clients never poll. All ops are explicit human actions
# (principle 04bee106): nothing here fires on its own.


def _require_env(ctx: WebContext, task: Task) -> TaskEnvironment:
    """The task environment a mutation needs; a bare-manager shell has
    none (ValueError → 400, the honest "not available here")."""
    if ctx.task_env is None:
        raise ValueError(
            f"task #{task.id} has no task environment in this server shell — "
            "merge mutations are unavailable"
        )
    return ctx.task_env


def _require_worktree(ctx: WebContext, task: Task) -> ConflictWorktree:
    """The task's :class:`ConflictWorktree` (report auto-loaded from the
    persisted triage), or a 404 naming the way out."""
    wt = _worktree(ctx, task)
    if wt is None:
        raise KeyError(
            f"task #{task.id} has no merge worktree — "
            "POST /tasks/{id}/merge/prepare first"
        )
    return wt


def _require_in_progress(wt: ConflictWorktree, task: Task) -> None:
    """Gate the worktree mutations on a parked merge (409 otherwise)."""
    if not wt.in_progress():
        raise _Denied(
            task,
            "no merge is in progress in its worktree — "
            "POST /tasks/{id}/merge/prepare first",
        )


async def _broadcast_merge_state(ctx: WebContext, task_id: str) -> None:
    """One fresh ``merge_state`` frame after a mutation applied (the
    report / needs_human / in-progress transitions in a single frame).
    Never raises: a missing hub (bare-manager tests), a vanished task or
    a git hiccup degrade to a dropped frame (principle 717651f7)."""
    hub = ctx.stream_hub
    if hub is None:
        return
    try:
        task = ctx.manager.get(task_id)
        if ctx.task_env is None:
            snap = _snapshot(ctx, task)
        else:
            snap = await asyncio.to_thread(_snapshot, ctx, task)
        payload = _snapshot_payload(task_id, snap)
        payload["needs_human"] = task.needs_human
        hub.broadcast_frame(merge_state_frame(task_id, payload))
    except Exception:  # noqa: BLE001, S110 - the frame is best-effort
        pass


def _workflow_event(task: Task, text: str) -> None:
    """Append + persist one workflow service event (the TUI's
    ``_show_event(kind="workflow")`` counterpart — the mutation's story
    must survive in the task's event tail)."""
    task.events.append(TaskEvent(kind="workflow", text=text))
    task.touch()


# -- live stage progress (the merge_progress WS frames) ----------------------------
#
# The two long merge ops — the prepare deploy and the verification
# funnel — broadcast one ``merge_progress`` frame at every stage
# boundary: the TUI ConflictScreen's prepare/funnel progress panel,
# transported over WS instead of painted on a widget (the same rows —
# key/label/status/duration — plus the percent/ETA footer the screen
# estimates from the persisted rolling timings, the very
# ``<id>-prepare-timings.json`` / ``<id>-verify-timings.json`` files
# next to the verify report, over the same built-in defaults). Frames
# are best-effort: a missing hub (bare-manager tests) or a frame-
# building hiccup drops the frame, never the op (principle 717651f7).

#: The prepare phase's observable steps, in engine order (the screen's
#: ``_PREPARE_STAGES``; `merge` is by far the longest — the actual
#: reversed git merge).
_PREPARE_STAGES: tuple[tuple[str, str], ...] = (
    ("worktree", "worktree"),
    ("merge", "merge"),
    ("triage", "triage"),
    ("auto-resolve", "auto-resolve"),
)

#: Per-stage ETA defaults (seconds) with no persisted history yet —
#: deliberately conservative so the first-run ETA overestimates rather
#: than lies (the screen's ``_DEFAULT_PREPARE_ETAS``).
_DEFAULT_PREPARE_ETAS: dict[str, float] = {
    "worktree": 3.0,
    "merge": 30.0,
    "triage": 5.0,
    "auto-resolve": 10.0,
}

#: The funnel stages' human labels (the screen's third ``_CHECK_STAGES``
#: column — the frames speak the panel's words, not the function names).
_CHECK_STAGE_LABELS: dict[str, str] = {
    "compile": "compile",
    "ruff": "ruff check",
    "pyright": "pyright",
    "pytest": "test suite",
}

#: Per-stage ETA defaults of the funnel (the screen's
#: ``_DEFAULT_STAGE_ETAS``).
_DEFAULT_CHECK_ETAS: dict[str, float] = {
    "compile": 5.0,
    "ruff": 10.0,
    "pyright": 90.0,
    "pytest": 180.0,
}


@dataclass
class _StageRow:
    """One stage of a live ``merge_progress`` stream: `status` is
    pending / running / done; `started` is a ``time.monotonic()`` stamp
    (internal — never serialized into a frame)."""

    key: str
    label: str
    status: str = "pending"
    started: float | None = None
    duration: float | None = None
    ok: bool | None = None
    skipped: bool = False


def _stage_estimate(
    row: _StageRow, averages: dict[str, float], defaults: dict[str, float]
) -> float:
    """The historical duration of `row`: the persisted rolling average
    when there is one, else the built-in default."""
    return averages.get(row.key) or defaults.get(row.key, 30.0)


def _stages_eta(
    rows: list[_StageRow],
    averages: dict[str, float],
    defaults: dict[str, float],
    now: float,
) -> float:
    """ETA over the not-yet-done stages: each remaining stage's
    historical duration, the running one credited with
    `historical − elapsed` (floored at 10% of it) — the screen's
    ``_stages_eta`` arithmetic, widget-free."""
    total = 0.0
    for row in rows:
        if row.status == "done":
            continue
        estimate = _stage_estimate(row, averages, defaults)
        if row.status == "running" and row.started is not None:
            total += max(estimate - (now - row.started), estimate * 0.1)
        else:
            total += estimate
    return total


def _stages_percent(
    rows: list[_StageRow],
    averages: dict[str, float],
    defaults: dict[str, float],
    now: float,
) -> int:
    """Completed / total stages, the running one credited proportionally
    to its historical duration (capped at 95% — it never claims to be
    done while it is still running) — the screen's ``_stages_percent``."""
    if not rows:
        return 0
    done = 0.0
    for row in rows:
        if row.status == "done":
            done += 1
        elif row.status == "running" and row.started is not None:
            done += min(
                (now - row.started) / _stage_estimate(row, averages, defaults), 0.95
            )
    return int(done / len(rows) * 100)


class _StageTracker:
    """The per-stage progress state of one long merge op, mirrored into
    a ``merge_progress`` frame at every boundary. All methods run on the
    single worker thread that executes the op (the stage callbacks and
    the funnel loop arrive sequentially), so no locking is needed; the
    broadcast itself hops onto the hub's loop (the hub's threadsafe
    fan-out)."""

    def __init__(
        self,
        ctx: WebContext,
        task_id: str,
        phase: str,
        labels: tuple[tuple[str, str], ...],
        averages: dict[str, float],
        defaults: dict[str, float],
    ) -> None:
        self._ctx = ctx
        self._task_id = task_id
        self._phase = phase
        self._rows = [_StageRow(key, label) for key, label in labels]
        self._averages = averages
        self._defaults = defaults

    def start(self, key: str) -> None:
        """One progress-boundary transition: the running stage (if any)
        closes with its measured duration, the named one starts. The
        first boundary may name an already-running stage — idempotent
        (the prepare progress-callback shape)."""
        now = time.monotonic()
        for row in self._rows:
            if row.status == "running":
                row.status = "done"
                row.duration = now - (row.started or now)
        target = next((r for r in self._rows if r.key == key), None)
        if target is not None and target.status == "pending":
            target.status = "running"
            target.started = now
        self._broadcast(finished=False, ok=None)

    def complete(self, key: str, *, ok: bool, skipped: bool = False) -> None:
        """One funnel stage finished (with its verdict)."""
        now = time.monotonic()
        row = next((r for r in self._rows if r.key == key), None)
        if row is None:
            return
        row.status = "done"
        row.duration = now - (row.started or now)
        row.ok = ok
        row.skipped = skipped
        self._broadcast(finished=False, ok=None)

    def finish(self, ok: bool) -> None:
        """The op is over: close the running stage, drop the stages the
        run never reached (a clean prepare returns before triage) and
        freeze the final render (the screen's ``_finish_prepare_stages``
        rule)."""
        now = time.monotonic()
        for row in self._rows:
            if row.status == "running":
                row.status = "done"
                row.duration = now - (row.started or now)
        self._rows = [r for r in self._rows if r.status == "done"]
        self._broadcast(finished=True, ok=ok)

    def measured(self) -> dict[str, float]:
        """The completed stages' measured durations (the rolling-average
        update the screen's worker persists after a run)."""
        return {
            r.key: r.duration
            for r in self._rows
            if r.status == "done" and r.duration is not None and r.duration > 0
        }

    def _payload(self, *, finished: bool, ok: bool | None) -> dict[str, Any]:
        now = time.monotonic()
        current = next((r.key for r in self._rows if r.status == "running"), None)
        return {
            "phase": self._phase,
            "stages": [
                {
                    "key": r.key,
                    "label": r.label,
                    "status": r.status,
                    "duration": round(r.duration, 3)
                    if r.duration is not None
                    else None,
                    "ok": r.ok,
                    "skipped": r.skipped,
                }
                for r in self._rows
            ],
            "current": current,
            "percent": _stages_percent(self._rows, self._averages, self._defaults, now),
            "eta_seconds": round(
                _stages_eta(self._rows, self._averages, self._defaults, now), 1
            ),
            "finished": finished,
            "ok": ok,
        }

    def _broadcast(self, *, finished: bool, ok: bool | None) -> None:
        hub = self._ctx.stream_hub
        if hub is None:
            return
        try:
            hub.broadcast_frame(
                merge_progress_frame(
                    self._task_id, self._payload(finished=finished, ok=ok)
                )
            )
        except Exception:  # noqa: BLE001, S110 - the frame is best-effort
            pass


def _prepare_tracker(
    ctx: WebContext, env: TaskEnvironment, task: Task
) -> _StageTracker | None:
    """The prepare op's progress tracker, or None without a hub (the
    bare-manager tests): nothing to stream to, nothing to build."""
    if ctx.stream_hub is None:
        return None
    return _StageTracker(
        ctx,
        task.id,
        "prepare",
        _PREPARE_STAGES,
        merge_resolver.load_prepare_timings(env.project_root, task.id),
        _DEFAULT_PREPARE_ETAS,
    )


def _checks_tracker(
    ctx: WebContext, task: Task, project_root: Path
) -> _StageTracker | None:
    """The funnel's progress tracker (same None-without-a-hub rule)."""
    if ctx.stream_hub is None:
        return None
    return _StageTracker(
        ctx,
        task.id,
        "checks",
        tuple((key, _CHECK_STAGE_LABELS[key]) for key, _fn in _CHECK_STAGES),
        merge_resolver.load_check_timings(project_root, task.id),
        _DEFAULT_CHECK_ETAS,
    )


_CHOICES = (OURS, THEIRS, BOTH)


def _parse_resolve_body(body: dict[str, Any]) -> tuple[str, str, list[int] | None]:
    """The resolve body → (path, choice, hunk-indices-or-None-for-side).
    Either ``hunks`` (a list of 0-based hunk indices) or ``side: true``
    — never both, never neither (ValueError → 400)."""
    path = body.get("path")
    if not isinstance(path, str) or not path.strip():
        raise ValueError("path must be a non-empty worktree-relative string")
    choice = str(body.get("choice", ""))
    if choice not in _CHOICES:
        allowed = "/".join(_CHOICES)
        raise ValueError(f"unknown choice {choice!r}; expected one of: {allowed}")
    side = body.get("side", False)
    if "hunks" in body:
        if side:
            raise ValueError("pass either `hunks` or `side: true`, not both")
        raw = body["hunks"]
        if (
            not isinstance(raw, list)
            or not raw
            or not all(
                isinstance(i, int) and not isinstance(i, bool) and i >= 0 for i in raw
            )
        ):
            raise ValueError("hunks must be a non-empty list of 0-based hunk indices")
        return path, choice, list(dict.fromkeys(raw))
    if not side:
        raise ValueError("pass `hunks` (list of hunk indices) or `side: true`")
    return path, choice, None


# -- handlers ---------------------------------------------------------------------


@_json_errors
async def get_merge_state(request: web.Request) -> web.Response:
    """GET /tasks/{id}/merge — the branch snapshot (see the module
    docstring). Unknown task → 404; a task without merge machinery is a
    200 snapshot with ``mode: null`` + ``reason``."""
    ctx: WebContext = request.app[CTX_KEY]
    task_id = request.match_info["task_id"]
    _, snap = await _task_and_snapshot(ctx, task_id)
    return web.json_response(_snapshot_payload(task_id, snap))


def _candidate_row(ctx: WebContext, task: Task) -> dict[str, Any] | None:
    """One unmerged-candidate row (sync, blocking git reads — the
    callers run it in a thread): the unmerged screen's
    ``_collect_entry`` decision tree, rows dropping when there is
    nothing to merge anymore (no task environment, isolation off without
    the task's pin, no branch, already merged, up to date)."""
    env = ctx.task_env
    if env is None:
        return None
    # The isolation PIN overrides the live setting (a task frozen to its
    # worktree mode keeps its branch — and this list — after
    # `task_isolation` was turned off).
    if not env.active_for(task) and task.isolation_pinned is not True:
        return None
    snap = _snapshot(ctx, task)
    if snap.mode is None:
        return None
    return {
        "task": task.id,
        # Whitespace-normalized full title (the unmerged list's
        # `_full_title` — no `title_display` cap, control chars collapsed).
        "title": " ".join(task.title.split()),
        "branch": snap.branch,
        "base_branch": snap.base_branch,
        "mode": snap.mode,
        "in_progress": snap.in_progress,
        "is_fast_forward": snap.is_fast_forward,
    }


@_json_errors
async def get_merge_candidates(request: web.Request) -> web.Response:
    """GET /merge/candidates — the unmerged-branches list (the web
    counterpart of the TUI's Ctrl+M sweep, ``tui/unmerged_screen.py``):
    one row per task whose ``drcode/<id>`` branch still holds commits
    the base branch does not have (or whose merge is parked as a
    conflict). Rows are computed FRESH from git on every request — never
    from a cached snapshot (the user acts the moment the list paints).
    A bare-manager shell (no task environment) serves an empty list —
    the honest "nothing to merge here" instead of a 500."""
    ctx: WebContext = request.app[CTX_KEY]
    if ctx.task_env is None:
        return web.json_response({"candidates": []})

    def collect() -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for task in list(ctx.manager.tasks.values()):
            row = _candidate_row(ctx, task)
            if row is not None:
                rows.append(row)
        return rows

    rows = await asyncio.to_thread(collect)
    return web.json_response({"candidates": rows})


@_json_errors
async def get_merge_files(request: web.Request) -> web.Response:
    """GET /tasks/{id}/merge/files — the file list for the current
    merge mode: live `ConflictWorktree.file_states()` rows in the
    worktree modes, numstat rows in the ff/staged modes. No merge state
    (or no worktree behind it) → 404."""
    ctx: WebContext = request.app[CTX_KEY]
    task_id = request.match_info["task_id"]
    task, snap = await _task_and_snapshot(ctx, task_id)
    if snap.mode in _WORKTREE_MODES:
        env = ctx.task_env
        assert env is not None
        states = await asyncio.to_thread(_file_states, ctx, task)
        return web.json_response(
            {
                **_snapshot_payload(task_id, snap),
                "source": "worktree",
                "files": _file_state_rows(states),
            }
        )
    if snap.mode in _DIFF_MODES:
        env = ctx.task_env
        assert env is not None
        base, branch, wt = _numstat_diff_revs(ctx, task, snap)
        if snap.mode == "ff" and base and branch:
            stats = await asyncio.to_thread(_ff_numstat, env.project_root, base, branch)
        elif snap.mode == "staged" and wt is not None:
            stats = await asyncio.to_thread(wt.numstat, "--cached")
        else:
            raise KeyError(
                f"task #{task_id} has no merge worktree behind the staged state"
            )
        return web.json_response(
            {
                **_snapshot_payload(task_id, snap),
                "source": "numstat",
                "files": _numstat_rows(stats),
            }
        )
    raise KeyError(
        f"task #{task_id} has no merge state to list files for"
        + (f" ({snap.reason})" if snap.reason else "")
    )


@_json_errors
async def get_merge_file(request: web.Request) -> web.Response:
    """GET /tasks/{id}/merge/files/{path} — one file of the merge:
    working-tree content + parsed conflict hunks in the worktree modes,
    the per-file unified diff in the ff/staged modes (both when both
    apply). Missing file in the worktree → ``content: null``; a path
    escaping the worktree → 400."""
    ctx: WebContext = request.app[CTX_KEY]
    task_id = request.match_info["task_id"]
    rel = _safe_rel_path(request.match_info["path"])
    task, snap = await _task_and_snapshot(ctx, task_id)
    env = ctx.task_env
    assert env is not None
    if snap.mode not in _WORKTREE_MODES and snap.mode not in _DIFF_MODES:
        raise KeyError(
            f"task #{task_id} has no merge state to read files from"
            + (f" ({snap.reason})" if snap.reason else "")
        )
    payload: dict[str, Any] = _snapshot_payload(task_id, snap)
    payload.update({"path": rel, "content": None, "hunks": [], "diff": None})

    def read_content() -> tuple[str | None, list[Hunk]]:
        wt = _worktree(ctx, task)
        if wt is None:
            return None, []
        content = wt.read_file(rel)
        if content is None:
            return None, []
        return content, parse_hunks(content)

    if snap.mode in _WORKTREE_MODES or snap.mode in _DIFF_MODES:
        content, hunks = await asyncio.to_thread(read_content)
        payload["content"] = content
        payload["hunks"] = [_hunk_dict(h) for h in hunks]
    if snap.mode in _DIFF_MODES:
        base, branch, wt = _numstat_diff_revs(ctx, task, snap)

        def fetch_diff() -> str | None:
            if snap.mode == "ff":
                if not base or not branch:
                    return None
                return diff_output(env.project_root, f"{base}..{branch}", "--", rel)
            if wt is not None:
                return wt.diff_output("--cached", "--", rel)
            return None

        payload["diff"] = await asyncio.to_thread(fetch_diff)
    return web.json_response(payload)


# -- mutation handlers (M2) --------------------------------------------------------


@_json_errors
async def post_merge_prepare(request: web.Request) -> web.Response:
    """POST /tasks/{id}/merge/prepare — deploy (or re-detect) the
    conflicted merge in the task's worktree through the engine
    (``merge_resolver.prepare``): an already parked merge is re-triaged
    in place, a fresh one is attempted with the safe auto-resolvers on.
    A strictly ff-able branch whose worktree is GONE skips the deploy
    entirely (the screen's fast path — recreating a worktree there would
    only pollute the branch with the main checkout's untracked files,
    the 3f13160b incident). Isolation off (without the task's pin) →
    409; a failed `worktree add` → 200 refusal payload naming the git
    reason (never a silent fallback into the user's checkout)."""
    ctx: WebContext = request.app[CTX_KEY]
    task_id = request.match_info["task_id"]
    task = _require_known(ctx, task_id)
    env = _require_env(ctx, task)
    await _json_body(request)  # empty or ignored — the op takes no options
    lock = ctx.merge_locks.setdefault(task_id, asyncio.Lock())
    if lock.locked():
        raise MergeBusy(f"a merge mutation for task #{task_id} is already running")
    async with lock:
        result = await asyncio.to_thread(_prepare_op, ctx, env, task)
    await _broadcast_merge_state(ctx, task_id)
    return web.json_response({"task": task_id, **result})


def _prepare_op(ctx: WebContext, env: TaskEnvironment, task: Task) -> dict[str, Any]:
    """The sync prepare body (blocking git — thread-offloaded). The
    stage boundaries stream out as ``merge_progress`` frames while the
    op runs (the TUI prepare panel's WS counterpart); the measured
    durations land in the persisted rolling averages best-effort, the
    same parity the screen's worker keeps."""
    project_root = env.project_root
    if not env.active_for(task) and task.isolation_pinned is not True:
        raise _Denied(
            task,
            "worktree isolation is off — enable `task_isolation` or pin "
            "the task to its worktree first",
        )
    base = env.base_branch()
    branch = env.branch(task.id)
    worktree = env.worktree_path(task.id)
    if not worktree.is_dir() and merge_engine.strict_fast_forward(
        project_root, branch, base
    ):
        return {
            "prepared": True,
            "fast_path": True,
            "message": f"{base} is behind {branch}: nothing to resolve — "
            "the merge is a fast-forward",
        }
    try:
        root, note = env.ensure_root(task.id, task)
    except WorktreeUnavailable as e:
        return {"prepared": False, "message": f"worktree unavailable: {e}"}
    if note:
        return {"prepared": False, "message": f"worktree unavailable: {note}"}
    tracker = _prepare_tracker(ctx, env, task)
    report = merge_resolver.prepare(
        project_root,
        task.id,
        root,
        base,
        progress=tracker.start if tracker is not None else None,
    )
    if tracker is not None:
        tracker.finish(report.ok)
        measured = tracker.measured()
        if measured:
            try:
                merge_resolver.save_prepare_timings(project_root, task.id, measured)
            except OSError:
                pass  # the timings history is best-effort (the screen's rule)
    payload: dict[str, Any] = {
        "prepared": report.ok,
        "fast_path": False,
        "message": report.message,
        "report": report.to_dict(),
    }
    if not report.ok:
        task.events.append(TaskEvent(kind="workflow", text=report.message))
        task.touch()
    return payload


@_json_errors
async def post_merge_resolve(request: web.Request) -> web.Response:
    """POST /tasks/{id}/merge/resolve — one conflict decision: body
    ``{path, choice, hunks|side}``. ``hunks`` is a list of 0-based
    indices into the file's CURRENT hunks (``GET
    /tasks/{id}/merge/files/{path}`` serves them); they are applied in
    DESCENDING order so the lower indices stay valid against the
    shifting line numbers. ``side: true`` is the whole-file
    ours/theirs decision for the markerless kinds. Each applied hunk
    stages the file once it is marker-free (``apply_hunk``); a stale
    hunk (the file changed on disk) fails THAT hunk with a refresh
    hint, never the whole request."""
    ctx: WebContext = request.app[CTX_KEY]
    task_id = request.match_info["task_id"]
    task = _require_known(ctx, task_id)
    _require_env(ctx, task)
    body = await _json_body(request)
    path, choice, hunks = _parse_resolve_body(body)
    rel = _safe_rel_path(path)
    lock = ctx.merge_locks.setdefault(task_id, asyncio.Lock())
    if lock.locked():
        raise MergeBusy(f"a merge mutation for task #{task_id} is already running")
    async with lock:
        result = await asyncio.to_thread(_resolve_op, ctx, task, rel, choice, hunks)
    await _broadcast_merge_state(ctx, task_id)
    return web.json_response({"task": task_id, "path": rel, **result})


def _resolve_op(
    ctx: WebContext, task: Task, rel: str, choice: str, hunks: list[int] | None
) -> dict[str, Any]:
    """The sync resolve body (blocking git/file IO — thread-offloaded).
    `hunks is None` means the whole-file side decision."""
    wt = _require_worktree(ctx, task)
    _require_in_progress(wt, task)
    if hunks is None:
        ok, message = wt.take_side(rel, choice)
        return {
            "resolved": ok,
            "results": [{"hunk": None, "ok": ok, "message": message}],
        }
    content = wt.read_file(rel)
    if content is None:
        raise ValueError(f"file {rel!r} not found in the merge worktree")
    parsed = parse_hunks(content)
    if not parsed:
        raise ValueError(
            f"file {rel!r} has no conflict hunks left — "
            "POST /tasks/{id}/merge/checks or commit instead"
        )
    results: list[dict[str, Any]] = []
    # Descending order: an applied hunk only shifts the line numbers of
    # the hunks AFTER it, so the lower indices stay marker-verified.
    for index in sorted(hunks, reverse=True):
        if index >= len(parsed):
            results.append(
                {
                    "hunk": index,
                    "ok": False,
                    "message": f"hunk index {index} out of range — the file "
                    f"currently has {len(parsed)} hunk(s); refresh via GET "
                    "/tasks/{id}/merge/files/{path}",
                }
            )
            continue
        ok, message = wt.apply_hunk(rel, parsed[index], choice)
        results.append({"hunk": index, "ok": ok, "message": message})
    return {"resolved": all(r["ok"] for r in results), "results": results}


@_json_errors
async def put_merge_file(request: web.Request) -> web.Response:
    """PUT /tasks/{id}/merge/files/{path} — the manual-edit write (the
    web counterpart of the TUI's external editor / ``git mergetool``,
    ``tui/merge/screen.py``:1369–1397, which has no shape over HTTP):
    body ``{"content": ...}`` replaces the working-tree file in the
    merge worktree and stages it when the new text is marker-free
    (``ConflictWorktree.write_file`` — the `_write_and_stage` rule).
    Content that still carries conflict markers is REFUSED with a 400
    naming the hunk count: nothing is written, the file stays unstaged
    (and unmerged, i.e. in the file list) — a partially resolved file
    can never sneak into the merge commit. Gated like every worktree
    mutation: no worktree → 404, no parked merge → 409, a parallel
    mutation → 409 :class:`MergeBusy`."""
    ctx: WebContext = request.app[CTX_KEY]
    task_id = request.match_info["task_id"]
    task = _require_known(ctx, task_id)
    _require_env(ctx, task)
    body = await _json_body(request)
    content = body.get("content")
    if not isinstance(content, str):
        raise ValueError(  # noqa: TRY004 - ValueError → the 400 mapping
            'the body must carry the new file content as a string: {"content": "..."}'
        )
    rel = _safe_rel_path(request.match_info["path"])
    lock = ctx.merge_locks.setdefault(task_id, asyncio.Lock())
    if lock.locked():
        raise MergeBusy(f"a merge mutation for task #{task_id} is already running")
    async with lock:
        result = await asyncio.to_thread(_write_op, ctx, task, rel, content)
    await _broadcast_merge_state(ctx, task_id)
    return web.json_response({"task": task_id, "path": rel, **result})


def _write_op(ctx: WebContext, task: Task, rel: str, content: str) -> dict[str, Any]:
    """The sync manual-edit body (blocking file IO + git —
    thread-offloaded). The marker refusal happens BEFORE the write, so
    a refused request has no side effect at all."""
    wt = _require_worktree(ctx, task)
    _require_in_progress(wt, task)
    hunks = parse_hunks(content)
    if hunks:
        raise ValueError(
            f"the submitted content still contains {len(hunks)} conflict "
            "hunk(s) — remove the <<<<<<< / ======= / >>>>>>> markers first; "
            "nothing was written and the file stays unstaged"
        )
    ok, message = wt.write_file(rel, content)
    return {"saved": ok, "staged": ok, "message": message}


@_json_errors
async def post_merge_checks(request: web.Request) -> web.Response:
    """POST /tasks/{id}/merge/checks — run the verification funnel
    (compile → ruff → pyright → test suite, in that order: tree
    soundness before the expensive suite) over the merge worktree, the
    screen's ``v``. The full report is persisted to
    ``.drcode/merge_reports/<id>-verify.txt`` (served by the GET on
    this path) and the measured durations merge into the persisted
    rolling averages — both best-effort, exactly like the screen's."""
    ctx: WebContext = request.app[CTX_KEY]
    task_id = request.match_info["task_id"]
    task = _require_known(ctx, task_id)
    _require_env(ctx, task)
    await _json_body(request)
    lock = ctx.merge_locks.setdefault(task_id, asyncio.Lock())
    if lock.locked():
        raise MergeBusy(f"a merge mutation for task #{task_id} is already running")
    async with lock:
        result = await asyncio.to_thread(_checks_op, ctx, task)
    await _broadcast_merge_state(ctx, task_id)
    return web.json_response({"task": task_id, **result})


#: The funnel's four serial stages — `fn` resolved on the module at call
#: time (``getattr(merge_resolver, fn_name)``), so tests (and callers)
#: can monkeypatch per-stage functions, exactly like the screen's
#: `_CHECK_STAGES`.
_CHECK_STAGES: tuple[tuple[str, str], ...] = (
    ("compile", "compile_check"),
    ("ruff", "ruff_check"),
    ("pyright", "pyright_check"),
    ("pytest", "run_test_suite"),
)

#: Per-check output cap in the REST payload — the full captured output
#: lives in the persisted verify report, the response stays page-sized.
_OUTPUT_TAIL = 4000


def _checks_op(ctx: WebContext, task: Task) -> dict[str, Any]:
    """The sync checks body (blocking subprocesses — thread-offloaded;
    the test-suite stage may legitimately run for many minutes). Every
    stage start/finish broadcasts a ``merge_progress`` frame (the WS
    counterpart of the funnel panel — the client sees per-stage status
    while the stages still run, not only the final payload)."""
    assert ctx.task_env is not None
    wt = _require_worktree(ctx, task)
    _require_in_progress(wt, task)
    project_root = ctx.task_env.project_root
    tracker = _checks_tracker(ctx, task, project_root)
    results: list[merge_resolver.CheckResult] = []
    durations: dict[str, float] = {}
    for key, fn_name in _CHECK_STAGES:
        fn = getattr(merge_resolver, fn_name)
        if tracker is not None:
            tracker.start(key)
        started = time.monotonic()
        result = fn(wt.worktree)
        durations[key] = time.monotonic() - started
        results.append(result)
        if tracker is not None:
            tracker.complete(key, ok=result.ok, skipped=result.skipped)
    report_path = merge_resolver.save_verify_report(
        project_root, task.id, results[:-1], results[-1]
    )
    measured = {
        key: durations[key]
        for (key, _), result in zip(_CHECK_STAGES, results, strict=True)
        if durations[key] > 0 and not result.skipped
    }
    if measured:
        merge_resolver.save_check_timings(project_root, task.id, measured)
    if tracker is not None:
        tracker.finish(all(c.ok for c in results))
    return {
        "ok": all(c.ok for c in results),
        "failed": merge_resolver.failed_names(results),
        "report_path": str(report_path) if report_path is not None else None,
        "checks": [
            {
                "name": c.name,
                "ok": c.ok,
                "skipped": c.skipped,
                "failed_tests": list(c.failed_tests),
                "output": c.output[-_OUTPUT_TAIL:],
            }
            for c in results
        ],
    }


@_json_errors
async def get_merge_checks(request: web.Request) -> web.Response:
    """GET /tasks/{id}/merge/checks — the persisted verify report of the
    last funnel run (``.drcode/merge_reports/<id>-verify.txt``), served
    verbatim; no report yet → 404."""
    ctx: WebContext = request.app[CTX_KEY]
    task_id = request.match_info["task_id"]
    _require_known(ctx, task_id)
    if ctx.task_env is None:
        raise KeyError(f"task #{task_id} has no verify report")
    path = merge_resolver.verify_report_path(ctx.task_env.project_root, task_id)

    def read() -> str:
        try:
            return path.read_text(encoding="utf-8")
        except OSError as e:
            raise KeyError(
                f"task #{task_id} has no verify report yet — "
                "POST /tasks/{id}/merge/checks first"
            ) from e

    report = await asyncio.to_thread(read)
    return web.json_response({"task": task_id, "path": str(path), "report": report})


@_json_errors
async def post_merge_commit(request: web.Request) -> web.Response:
    """POST /tasks/{id}/merge/commit — commit the fully resolved merge
    on the task's branch (``merge_engine.finish`` via
    ``ConflictWorktree.commit`` — the engine refuses while unmerged
    paths remain, the last line of defense behind this endpoint's own
    gate). On success: ``needs_human=False``, the triage report is
    removed (a leftover would keep the merge row alive) and a workflow
    event lands in the task's tail. The merge into the base stays a
    fast-forward the USER (or their workflow hook) performs."""
    ctx: WebContext = request.app[CTX_KEY]
    task_id = request.match_info["task_id"]
    task = _require_known(ctx, task_id)
    env = _require_env(ctx, task)
    await _json_body(request)
    lock = ctx.merge_locks.setdefault(task_id, asyncio.Lock())
    if lock.locked():
        raise MergeBusy(f"a merge mutation for task #{task_id} is already running")
    async with lock:
        result = await asyncio.to_thread(_commit_op, ctx, env, task)
    await _broadcast_merge_state(ctx, task_id)
    return web.json_response({"task": task_id, **result})


def _commit_op(ctx: WebContext, env: TaskEnvironment, task: Task) -> dict[str, Any]:
    """The sync commit body (blocking git — thread-offloaded)."""
    wt = _require_worktree(ctx, task)
    _require_in_progress(wt, task)
    branch = (wt.report.branch if wt.report else None) or env.branch(task.id)
    base = (wt.report.base_branch if wt.report else None) or env.base_branch()
    message = (
        f"Merge {base} into {branch}: resolve conflicts "
        f"(manual, via the drcode web client)"
    )
    ok, out = wt.commit(message)
    if ok:
        task.needs_human = False
        _workflow_event(
            task,
            f"Conflict resolution committed on {branch} via the web client — "
            f"the merge into {base} is now a fast-forward "
            f"(`git merge --ff-only {branch}`).",
        )
        ctx.manager.storage.save(task)
        # The conflict is concluded — its triage report is obsolete (a
        # leftover would keep the merge row alive).
        merge_engine.remove_report(env.project_root, task.id)
    return {
        "committed": ok,
        "branch": branch,
        "base_branch": base,
        "output": out,
    }


@_json_errors
async def post_merge_abort(request: web.Request) -> web.Response:
    """POST /tasks/{id}/merge/abort — roll the worktree back to the
    pre-merge state (``merge_engine.abort``) and remove the triage
    report (it no longer vouches for anything — the merge row dies)."""
    ctx: WebContext = request.app[CTX_KEY]
    task_id = request.match_info["task_id"]
    task = _require_known(ctx, task_id)
    env = _require_env(ctx, task)
    await _json_body(request)
    lock = ctx.merge_locks.setdefault(task_id, asyncio.Lock())
    if lock.locked():
        raise MergeBusy(f"a merge mutation for task #{task_id} is already running")
    async with lock:
        result = await asyncio.to_thread(_abort_op, ctx, env, task)
    await _broadcast_merge_state(ctx, task_id)
    return web.json_response({"task": task_id, **result})


def _abort_op(ctx: WebContext, env: TaskEnvironment, task: Task) -> dict[str, Any]:
    """The sync abort body (blocking git — thread-offloaded)."""
    wt = _require_worktree(ctx, task)
    _require_in_progress(wt, task)
    ok, out = wt.abort()
    if ok:
        # The parked conflict is rolled back — the triage report no
        # longer vouches for anything (merge-row hygiene).
        merge_engine.remove_report(env.project_root, task.id)
    return {"aborted": ok, "output": out}


@_json_errors
async def post_merge_ff(request: web.Request) -> web.Response:
    """POST /tasks/{id}/merge/ff — fast-forward the MAIN checkout's base
    branch to the task's branch (the screen's ``f``, the only
    main-checkout mutation). The ff-possibility is RE-CHECKED at press
    time (the base may have moved since the prepare), the identical
    untracked collisions are cleared and differing ones refuse with
    their list; ``--ff-only`` makes refusal the only failure shape — a
    refusal leaves the main checkout untouched (principle 04bee106:
    explicit human action, refusal over auto-anything)."""
    ctx: WebContext = request.app[CTX_KEY]
    task_id = request.match_info["task_id"]
    task = _require_known(ctx, task_id)
    env = _require_env(ctx, task)
    await _json_body(request)
    lock = ctx.merge_locks.setdefault(task_id, asyncio.Lock())
    if lock.locked():
        raise MergeBusy(f"a merge mutation for task #{task_id} is already running")
    async with lock:
        result = await asyncio.to_thread(_ff_op, ctx, env, task)
    await _broadcast_merge_state(ctx, task_id)
    return web.json_response({"task": task_id, **result})


def _ff_op(ctx: WebContext, env: TaskEnvironment, task: Task) -> dict[str, Any]:
    """The sync ff body (blocking git — thread-offloaded)."""
    project_root = env.project_root
    report = merge_engine.load_report(project_root, task.id)
    branch = (report.branch if report else None) or env.branch(task.id)
    base = (report.base_branch if report else None) or env.base_branch()
    if not merge_engine.is_fast_forward(project_root, branch, base):
        raise _Denied(
            task,
            f"{base} is no longer an ancestor of {branch} (the base moved "
            "ahead) — POST /tasks/{id}/merge/prepare to re-run the merge "
            "there instead",
        )
    removed, differing = env.clear_identical_untracked_for_ff(task.id, task)
    if differing:
        return {
            "merged": False,
            "output": f"untracked file(s) differ from the branch version — "
            f"move or remove them manually: {', '.join(differing)}",
            "differing": differing,
        }
    ok, out = env.ff_merge_branch(task.id, task)
    if not ok:
        # --ff-only refuses instead of conflicting: the base moved ahead
        # (or the tree is dirty) — the user re-runs the reversed merge.
        return {"merged": False, "output": out, "differing": []}
    if task.needs_human:
        task.needs_human = False
    _workflow_event(task, f"merged {branch} into {base} (ff-only) via the web client")
    ctx.manager.storage.save(task)
    merge_engine.remove_report(project_root, task.id)
    return {
        "merged": True,
        "branch": branch,
        "base_branch": base,
        "removed_untracked": removed,
        "output": out,
    }


@_json_errors
async def post_merge_resolver(request: web.Request) -> web.Response:
    """POST /tasks/{id}/merge/resolver — start one automatic resolver
    round for the task (the screen's ``A``): the same guard as the
    automatic marker, but the refusal reason comes back as a 409 —
    a human pressed the button and must learn why nothing started."""
    ctx: WebContext = request.app[CTX_KEY]
    task_id = request.match_info["task_id"]
    task = _require_known(ctx, task_id)
    await _json_body(request)
    if ctx.resolver is None:
        raise _Denied(
            task, "the automatic resolver is not available in this server shell"
        )
    lock = ctx.merge_locks.setdefault(task_id, asyncio.Lock())
    if lock.locked():
        raise MergeBusy(f"a merge mutation for task #{task_id} is already running")
    async with lock:
        reason = ctx.resolver(task_id)
    if reason is not None:
        raise _Denied(task, f"cannot start the automatic resolver: {reason}")
    await _broadcast_merge_state(ctx, task_id)
    return web.json_response({"task": task_id, "started": True})


def register_merge_routes(app: web.Application) -> None:
    """The merge routes of the §6 surface: the three W7 reads plus the
    M2 mutations. Called from ``web.make_app`` (lazy import there keeps
    the module cycle away: this module imports the guards/context from
    web.py at load time)."""
    app.router.add_get("/tasks/{task_id}/merge", get_merge_state)
    app.router.add_get("/merge/candidates", get_merge_candidates)
    app.router.add_get("/tasks/{task_id}/merge/files", get_merge_files)
    app.router.add_get("/tasks/{task_id}/merge/files/{path:.+}", get_merge_file)
    app.router.add_put("/tasks/{task_id}/merge/files/{path:.+}", put_merge_file)
    app.router.add_get("/tasks/{task_id}/merge/checks", get_merge_checks)
    app.router.add_post("/tasks/{task_id}/merge/prepare", post_merge_prepare)
    app.router.add_post("/tasks/{task_id}/merge/resolve", post_merge_resolve)
    app.router.add_post("/tasks/{task_id}/merge/checks", post_merge_checks)
    app.router.add_post("/tasks/{task_id}/merge/commit", post_merge_commit)
    app.router.add_post("/tasks/{task_id}/merge/abort", post_merge_abort)
    app.router.add_post("/tasks/{task_id}/merge/ff", post_merge_ff)
    app.router.add_post("/tasks/{task_id}/merge/resolver", post_merge_resolver)
