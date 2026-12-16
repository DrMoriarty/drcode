"""Read-only REST surface of the task merge state (wave W7, §6 of
``docs/serve-design.md``).

The web client's merge screen is a pure observer of what the TUI's
merge/unmerged screens already show (:mod:`drcode.tui.merge.screen`,
:mod:`drcode.tui.unmerged_screen`): the branch snapshot
(``TaskEnvironment.drcode_branch_state``), the triage report
(``merge_engine.load_report``) and the live conflict state
(``ConflictWorktree``). This module opens exactly those reads over
HTTP — no mutation endpoint lives here (prepare/resolve/checks/commit/
abort/ff/resolver are the follow-up task M2), so every handler is a
thread-offloaded git read with the module's own 120 s timeouts.

Endpoints:

=================================  ==========================================
`GET /tasks/{id}/merge`            the branch snapshot: branch/base names,
                                   the screen's mode (conflict / ff / staged
                                   / unmerged / nothing), merge-in-progress,
                                   is-fast-forward and the persisted triage
                                   report — the same `_collect_entry`
                                   decision tree as
                                   ``tui/unmerged_screen.py:_collect_entry``
`GET /tasks/{id}/merge/files`      the file list: `ConflictWorktree.
                                   file_states()` in the worktree modes,
                                   `git diff --numstat` rows in the
                                   ff/staged modes (screen.py's
                                   `_fetch_diff_stats`)
`GET /tasks/{id}/merge/files/{path}`  one file: working-tree content +
                                   parsed hunks (`conflict.parse_hunks`)
                                   and/or the per-file unified diff
                                   (screen.py's `_fetch_file_diff`)
=================================  ==========================================

Degradation, not failure: a task without isolation (no branch, already
merged, isolation off, no task environment at all over a bare-manager
``WebContext``) is a 200 snapshot with ``mode: null`` and a machine-
readable ``reason`` — the same "drop the row" semantics the unmerged
screen applies — while the file-level endpoints 404 when there is no
merge state to look into. All git calls are sync (120 s timeout inside
:mod:`drcode.conflict` / :mod:`drcode.merge_engine`) and wrapped in
``asyncio.to_thread`` exactly like the TUI workers do.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from aiohttp import web

from .. import merge_engine
from ..conflict import (
    ConflictWorktree,
    DiffStat,
    FileState,
    Hunk,
    diff_output,
    numstat,
    parse_hunks,
)
from ..models import Task
from .web import CTX_KEY, WebContext, _json_errors

__all__ = [
    "get_merge_file",
    "get_merge_files",
    "get_merge_state",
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


def register_merge_routes(app: web.Application) -> None:
    """The three read-only merge routes of the §6 surface. Called from
    ``web.make_app`` (lazy import there keeps the module cycle away:
    this module imports the guards/context from web.py at load time)."""
    app.router.add_get("/tasks/{task_id}/merge", get_merge_state)
    app.router.add_get("/tasks/{task_id}/merge/files", get_merge_files)
    app.router.add_get("/tasks/{task_id}/merge/files/{path:.+}", get_merge_file)
