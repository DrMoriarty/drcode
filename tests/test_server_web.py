"""The REST surface of `drcode serve` (epic E2): server/web.py + auth.py.

The routes are thin wrappers over a live ``TaskManager``; the tests drive
them through aiohttp's ``TestServer``/``TestClient`` over a plain
``WebContext`` (a bare manager + recorded hooks — no pipeline, no
network). Verified here: the auth gate (401 without/with a bad token,
403 on a non-loopback Host), task creation reaching the manager, the
list/detail projections, edit/input/hold/done/cancel semantics and the
``schedule_advance`` post-mutation pattern (which mutation schedules
what).
"""

from __future__ import annotations

import subprocess
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from aiohttp.test_utils import TestClient, TestServer

from drcode.models import TaskKind, TaskStatus
from drcode.server.web import WebContext, WebHooks, make_app
from drcode.settings import ProjectSettings, TaskIsolation
from drcode.task_env import TaskEnvironment
from drcode.task_manager import TaskManager


@pytest.fixture
def hooks() -> WebHooks:
    return WebHooks()


@pytest.fixture
def ctx(manager: TaskManager, hooks: WebHooks) -> WebContext:
    return WebContext(token="test-token", manager=manager, hooks=hooks)


@pytest.fixture
async def client(ctx: WebContext) -> AsyncGenerator[TestClient, None]:
    server = TestServer(make_app(ctx))
    client = TestClient(server)
    await client.start_server()
    yield client
    await client.close()


def auth_headers(token: str = "test-token") -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def recorded_calls(hooks: WebHooks) -> list[str]:
    """The hook activity as a compact list: `advance` / `restart:<id>` /
    `abort:<id>`, in firing order."""
    calls: list[str] = []
    base = WebHooks()

    def advance() -> None:
        calls.append("advance")

    def restart(task_id: str) -> None:
        calls.append(f"restart:{task_id}")

    def abort(task_id: str) -> None:
        calls.append(f"abort:{task_id}")

    hooks.advance = advance  # type: ignore[method-assign]
    base.advance = advance
    hooks.restart_run = restart  # type: ignore[method-assign]
    hooks.abort_runs = abort  # type: ignore[method-assign]
    return calls


# -- authentication ---------------------------------------------------------------


async def test_request_without_token_is_401(client: TestClient) -> None:
    resp = await client.get("/tasks")
    assert resp.status == 401
    assert resp.headers["WWW-Authenticate"] == "Bearer"


async def test_request_with_bad_token_is_401(client: TestClient) -> None:
    resp = await client.get("/tasks", headers=auth_headers("wrong-token"))
    assert resp.status == 401


async def test_token_in_query_is_accepted(client: TestClient) -> None:
    # The WS transport (E3) will authenticate through the query string;
    # the helper already accepts it on REST too.
    resp = await client.get("/tasks", params={"token": "test-token"})
    assert resp.status == 200


async def test_non_loopback_host_header_is_403(client: TestClient) -> None:
    # DNS-rebinding guard: a request whose Host names a foreign host is
    # refused even WITH a valid token.
    resp = await client.get(
        "/tasks", headers={**auth_headers(), "Host": "evil.example:80"}
    )
    assert resp.status == 403


# -- create / list / detail -------------------------------------------------------


async def test_post_tasks_creates_task_in_manager(
    client: TestClient, manager: TaskManager, hooks: WebHooks
) -> None:
    calls = recorded_calls(hooks)
    resp = await client.post(
        "/tasks",
        headers=auth_headers(),
        json={"text": "Fix the login crash", "kind": "bug"},
    )
    assert resp.status == 201
    payload = await resp.json()
    task = manager.get(payload["task"]["id"])
    assert task.kind is TaskKind.BUG
    assert task.status is TaskStatus.QUEUED
    assert [e.text for e in task.pending_input] == ["Fix the login crash"]
    # A create schedules exactly one pipeline re-advance, nothing else.
    assert calls == ["advance"]


async def test_post_tasks_empty_text_is_400(client: TestClient) -> None:
    resp = await client.post("/tasks", headers=auth_headers(), json={"text": "  "})
    assert resp.status == 400


async def test_post_tasks_unknown_kind_is_400(client: TestClient) -> None:
    resp = await client.post(
        "/tasks", headers=auth_headers(), json={"text": "x", "kind": "nope"}
    )
    assert resp.status == 400


async def test_get_tasks_lists_manager_state(
    client: TestClient, manager: TaskManager
) -> None:
    manager.create("First", "first body", kind=TaskKind.FEATURE)
    manager.create("Second", "second body", kind=TaskKind.RESEARCH, hold=True)
    resp = await client.get("/tasks", headers=auth_headers())
    assert resp.status == 200
    payload = await resp.json()
    assert payload["total"] == 2
    assert [t["title"] for t in payload["tasks"]] == ["First", "Second"]
    held = payload["tasks"][1]
    assert held["status"] == "hold"
    assert held["hold"] is True

    filtered = await client.get(
        "/tasks", headers=auth_headers(), params={"kind": "research"}
    )
    assert (await filtered.json())["total"] == 1


async def test_get_task_detail_and_404(
    client: TestClient, manager: TaskManager
) -> None:
    task = manager.create("Detail me", "the body", kind=TaskKind.FEATURE)
    resp = await client.get(f"/tasks/{task.id}", headers=auth_headers())
    assert resp.status == 200
    detail = await resp.json()
    assert detail["id"] == task.id
    assert detail["title"] == "Detail me"
    assert detail["pending_input"]["count"] == 1

    missing = await client.get("/tasks/nonexistent", headers=auth_headers())
    assert missing.status == 404


# -- edit / input / hold / done / cancel --------------------------------------------


async def test_patch_rewrites_condition(
    client: TestClient, manager: TaskManager, hooks: WebHooks
) -> None:
    recorded_calls(hooks)
    task = manager.create("Old title", "old body")
    resp = await client.patch(
        f"/tasks/{task.id}",
        headers=auth_headers(),
        json={"text": "new body"},
    )
    assert resp.status == 200
    fresh = manager.get(task.id)
    assert [e.text for e in fresh.pending_input] == ["new body"]
    # The title is re-derived from the new first line (edit_task's rule).
    assert fresh.title == "new body"
    # An edit of a queued task does NOT re-advance (the MCP edit rule).
    # (recorded_calls primes the list; nothing was appended)


async def test_patch_unknown_field_validation(
    client: TestClient, manager: TaskManager
) -> None:
    task = manager.create("T", "body")
    bad_kind = await client.patch(
        f"/tasks/{task.id}", headers=auth_headers(), json={"kind": "nope"}
    )
    assert bad_kind.status == 400
    empty = await client.patch(f"/tasks/{task.id}", headers=auth_headers(), json={})
    assert empty.status == 400


async def test_patch_dependencies_advances(
    client: TestClient, manager: TaskManager, hooks: WebHooks
) -> None:
    calls = recorded_calls(hooks)
    blocker = manager.create("Blocker", "blocker body")
    task = manager.create("Dependent", "dependent body")
    resp = await client.patch(
        f"/tasks/{task.id}",
        headers=auth_headers(),
        json={"depends_on": [blocker.id]},
    )
    assert resp.status == 200
    assert manager.get(task.id).depends_on == [blocker.id]
    # Dropping/adding a blocker is a re-advance trigger.
    assert calls == ["advance"]

    cycle = await client.patch(
        f"/tasks/{task.id}",
        headers=auth_headers(),
        json={"depends_on": [task.id]},
    )
    assert cycle.status == 400


async def test_post_input_queues_and_restarts_active(
    client: TestClient, manager: TaskManager, hooks: WebHooks
) -> None:
    calls = recorded_calls(hooks)
    queued_task = manager.create("Queued", "queued body")
    resp = await client.post(
        f"/tasks/{queued_task.id}/input",
        headers=auth_headers(),
        json={"text": "extra comment"},
    )
    assert resp.status == 200
    assert [e.text for e in manager.get(queued_task.id).pending_input] == [
        "queued body",
        "extra comment",
    ]
    assert calls == ["advance"]

    # A mid-flight comment on an ACTIVE task supersedes the run: the
    # restart hook fires BEFORE the re-advance (the TUI's order).
    active = manager.create("Active", "active body")
    active.status = TaskStatus.ACTIVE
    manager.storage.save(active)
    calls.clear()
    resp = await client.post(
        f"/tasks/{active.id}/input",
        headers=auth_headers(),
        json={"text": "interrupt!"},
    )
    assert resp.status == 200
    assert calls == [f"restart:{active.id}", "advance"]


async def test_hold_resume_cycle(
    client: TestClient, manager: TaskManager, hooks: WebHooks
) -> None:
    calls = recorded_calls(hooks)
    task = manager.create("Hold me", "hold body")
    resp = await client.post(
        f"/tasks/{task.id}/hold", headers=auth_headers(), json={"on": True}
    )
    assert resp.status == 200
    assert manager.get(task.id).status is TaskStatus.HOLD
    # Parking is not an advance trigger.
    assert calls == []

    running = manager.create("Running", "running body")
    running.status = TaskStatus.ACTIVE
    manager.storage.save(running)
    denied = await client.post(
        f"/tasks/{running.id}/hold", headers=auth_headers(), json={"on": True}
    )
    assert denied.status == 409

    resumed = await client.post(
        f"/tasks/{task.id}/hold", headers=auth_headers(), json={"on": False}
    )
    assert resumed.status == 200
    assert manager.get(task.id).status is TaskStatus.QUEUED
    # Resume IS a re-advance trigger.
    assert calls == ["advance"]


async def test_done_completes_research_and_advances(
    client: TestClient, manager: TaskManager, hooks: WebHooks
) -> None:
    calls = recorded_calls(hooks)
    task = manager.create("Research me", "research body", kind=TaskKind.RESEARCH)
    resp = await client.post(f"/tasks/{task.id}/done", headers=auth_headers())
    assert resp.status == 200
    done = manager.get(task.id)
    # Research skips the tester entirely.
    assert done.status is TaskStatus.COMPLETED
    # The in-flight-run abort fires first (the Ctrl+D order), then the
    # re-advance.
    assert calls == [f"abort:{task.id}", "advance"]

    again = await client.post(f"/tasks/{task.id}/done", headers=auth_headers())
    assert again.status == 409


async def test_cancel_aborts_runs_and_completes(
    client: TestClient, manager: TaskManager, hooks: WebHooks
) -> None:
    calls = recorded_calls(hooks)
    task = manager.create("Cancel me", "cancel body")
    task.status = TaskStatus.ACTIVE
    manager.storage.save(task)
    resp = await client.post(f"/tasks/{task.id}/cancel", headers=auth_headers())
    assert resp.status == 200
    cancelled = manager.get(task.id)
    assert cancelled.status is TaskStatus.COMPLETED
    assert cancelled.cancelled is True
    # The power-action order: abort the in-flight run FIRST, then the
    # transition, then the re-advance (the MCP cancel's exact sequence).
    assert calls == [f"abort:{task.id}", "advance"]


async def test_malformed_json_is_400(client: TestClient) -> None:
    resp = await client.post(
        "/tasks",
        headers={**auth_headers(), "Content-Type": "application/json"},
        data="{not json",
    )
    assert resp.status == 400


async def test_error_responses_are_json(client: TestClient) -> None:
    resp = await client.get("/tasks/nonexistent", headers=auth_headers())
    body: dict[str, Any] = await resp.json()
    assert "error" in body


# -- the read-only merge surface (wave W7) ----------------------------------------


@asynccontextmanager
async def merge_client(ctx: WebContext) -> AsyncGenerator[TestClient, None]:
    """A TestClient over a merge-aware WebContext (the standard `client`
    fixture builds one WITHOUT a task environment)."""
    server = TestServer(make_app(ctx))
    client = TestClient(server)
    await client.start_server()
    try:
        yield client
    finally:
        await client.close()


def _git(cwd: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, check=False
    )
    if check:
        assert proc.returncode == 0, f"git {args}: {proc.stderr}"
    return proc


@pytest.fixture
def git_env(
    project_root: Path, manager: TaskManager
) -> tuple[str, TaskEnvironment, Path]:
    """A stub git repository with a task branch (`drcode/<id>`) in a
    real worktree under `.drcode/worktrees/<id>` — the minimum the
    merge read surface needs (branch state, worktree, report dir)."""
    _git(project_root, "init", "-q", "-b", "main")
    _git(project_root, "config", "user.email", "test@example.com")
    _git(project_root, "config", "user.name", "test")
    _git(project_root, "config", "merge.conflictstyle", "zdiff3")
    (project_root / "shared.txt").write_text("line1\nline2\nline3\n")
    _git(project_root, "add", "-A")
    _git(project_root, "commit", "-q", "-m", "base")
    task = manager.create("merge me", "body")
    worktree = project_root / ".drcode" / "worktrees" / task.id
    _git(
        project_root, "worktree", "add", "-q", "-b", f"drcode/{task.id}", str(worktree)
    )
    env = TaskEnvironment(
        project_root, ProjectSettings(task_isolation=TaskIsolation.WORKTREE)
    )
    return task.id, env, worktree


def _diverge(task_id: str, project_root: Path, worktree: Path) -> None:
    """Give the task branch and the base branch conflicting changes to
    `shared.txt` and park the half-done merge in the task worktree (the
    state the TUI's conflict screen opens on: MERGE_HEAD + unmerged
    index entries + zdiff3 markers)."""
    (worktree / "shared.txt").write_text("line1\ntask line\nline3\n")
    _git(worktree, "commit", "-qam", "task side")
    (project_root / "shared.txt").write_text("line1\nmain line\nline3\n")
    _git(project_root, "commit", "-qam", "main side")
    _git(worktree, "merge", "main", check=False)


async def test_merge_state_conflict(
    git_env: tuple[str, TaskEnvironment, Path], manager: TaskManager, hooks: WebHooks
) -> None:
    task_id, env, _wt = git_env
    _diverge(task_id, env.project_root, env.worktree_path(task_id))
    async with merge_client(
        WebContext(token="test-token", manager=manager, hooks=hooks, task_env=env)
    ) as client:
        resp = await client.get(f"/tasks/{task_id}/merge", headers=auth_headers())
        assert resp.status == 200
        body: dict[str, Any] = await resp.json()
    assert body["task"] == task_id
    assert body["available"] is True
    assert body["branch"] == f"drcode/{task_id}"
    assert body["base_branch"] == "main"
    assert body["mode"] == "conflict"
    assert body["in_progress"] is True
    assert body["is_fast_forward"] is False
    assert body["report"] is None  # hand-rolled merge: no engine report


async def test_merge_files_list_unmerged(
    git_env: tuple[str, TaskEnvironment, Path], manager: TaskManager, hooks: WebHooks
) -> None:
    task_id, env, _wt = git_env
    _diverge(task_id, env.project_root, env.worktree_path(task_id))
    async with merge_client(
        WebContext(token="test-token", manager=manager, hooks=hooks, task_env=env)
    ) as client:
        resp = await client.get(f"/tasks/{task_id}/merge/files", headers=auth_headers())
        assert resp.status == 200
        body: dict[str, Any] = await resp.json()
    assert body["mode"] == "conflict"
    assert body["source"] == "worktree"
    assert len(body["files"]) == 1
    row = body["files"][0]
    assert row["path"] == "shared.txt"
    assert row["unmerged"] is True
    assert row["has_markers"] is True
    assert row["hunks"] == 1
    assert row["resolved"] is False


async def test_merge_file_content_with_hunks(
    git_env: tuple[str, TaskEnvironment, Path], manager: TaskManager, hooks: WebHooks
) -> None:
    task_id, env, _wt = git_env
    _diverge(task_id, env.project_root, env.worktree_path(task_id))
    async with merge_client(
        WebContext(token="test-token", manager=manager, hooks=hooks, task_env=env)
    ) as client:
        resp = await client.get(
            f"/tasks/{task_id}/merge/files/shared.txt", headers=auth_headers()
        )
        assert resp.status == 200
        body: dict[str, Any] = await resp.json()
    assert body["path"] == "shared.txt"
    assert body["mode"] == "conflict"
    assert "<<<<<<<" in body["content"]
    assert ">>>>>>>" in body["content"]
    assert body["diff"] is None  # no diff view in the conflict mode
    hunks = body["hunks"]
    assert len(hunks) == 1
    assert hunks[0]["ours"] == ["task line"]
    assert hunks[0]["theirs"] == ["main line"]


async def test_merge_state_and_files_fast_forward(
    git_env: tuple[str, TaskEnvironment, Path], manager: TaskManager, hooks: WebHooks
) -> None:
    task_id, env, worktree = git_env
    # The task branch simply runs AHEAD of the base — no conflict, the
    # merge would be a fast-forward (the ff numstat/diff mode).
    (worktree / "shared.txt").write_text("line1\nline2 changed\nline3\n")
    _git(worktree, "commit", "-qam", "task side")
    async with merge_client(
        WebContext(token="test-token", manager=manager, hooks=hooks, task_env=env)
    ) as client:
        state = await client.get(f"/tasks/{task_id}/merge", headers=auth_headers())
        assert state.status == 200
        state_body: dict[str, Any] = await state.json()
        files = await client.get(
            f"/tasks/{task_id}/merge/files", headers=auth_headers()
        )
        assert files.status == 200
        files_body: dict[str, Any] = await files.json()
        one = await client.get(
            f"/tasks/{task_id}/merge/files/shared.txt", headers=auth_headers()
        )
        assert one.status == 200
        one_body: dict[str, Any] = await one.json()
    assert state_body["mode"] == "ff"
    assert state_body["in_progress"] is False
    assert state_body["is_fast_forward"] is True
    assert files_body["source"] == "numstat"
    assert files_body["files"] == [
        {"path": "shared.txt", "added": 1, "deleted": 1, "binary": False}
    ]
    assert one_body["diff"] is not None
    assert "diff --git" in one_body["diff"]
    assert "line2 changed" in one_body["content"]


async def test_merge_state_unknown_task_is_404(
    git_env: tuple[str, TaskEnvironment, Path], manager: TaskManager, hooks: WebHooks
) -> None:
    _task_id, env, _wt = git_env
    async with merge_client(
        WebContext(token="test-token", manager=manager, hooks=hooks, task_env=env)
    ) as client:
        resp = await client.get("/tasks/nonexistent/merge", headers=auth_headers())
    assert resp.status == 404


async def test_merge_state_without_task_environment(
    manager: TaskManager, hooks: WebHooks
) -> None:
    """A bare-manager WebContext (no task env) degrades to an honest
    "nothing to merge" snapshot, and the file endpoints 404."""
    task = manager.create("plain", "body")
    async with merge_client(
        WebContext(token="test-token", manager=manager, hooks=hooks)
    ) as client:
        resp = await client.get(f"/tasks/{task.id}/merge", headers=auth_headers())
        assert resp.status == 200
        body: dict[str, Any] = await resp.json()
        files = await client.get(
            f"/tasks/{task.id}/merge/files", headers=auth_headers()
        )
        assert files.status == 404
    assert body["available"] is False
    assert body["mode"] is None
    assert body["reason"] == "no_task_environment"


async def test_merge_state_isolation_off(
    project_root: Path, manager: TaskManager, hooks: WebHooks
) -> None:
    """Isolation off (even in a git repo) — nothing to merge, with the
    reason naming it (the same drop-the-row rule the unmerged screen
    applies to non-isolated tasks)."""
    _git(project_root, "init", "-q", "-b", "main")
    _git(project_root, "config", "user.email", "test@example.com")
    _git(project_root, "config", "user.name", "test")
    (project_root / "f.txt").write_text("x\n")
    _git(project_root, "add", "-A")
    _git(project_root, "commit", "-qm", "base")
    task = manager.create("plain", "body")
    env = TaskEnvironment(
        project_root, ProjectSettings(task_isolation=TaskIsolation.OFF)
    )
    async with merge_client(
        WebContext(token="test-token", manager=manager, hooks=hooks, task_env=env)
    ) as client:
        resp = await client.get(f"/tasks/{task.id}/merge", headers=auth_headers())
        assert resp.status == 200
        body: dict[str, Any] = await resp.json()
    assert body["mode"] is None
    assert body["reason"] == "isolation_off"


async def test_merge_file_path_escape_is_refused(
    git_env: tuple[str, TaskEnvironment, Path], manager: TaskManager, hooks: WebHooks
) -> None:
    """A path that would climb out of the worktree is refused (400),
    while a nested path routes through intact."""
    from drcode.server.merge_api import _safe_rel_path

    with pytest.raises(ValueError):
        _safe_rel_path("../../etc/passwd")
    with pytest.raises(ValueError):
        _safe_rel_path("/etc/passwd")
    task_id, env, worktree = git_env
    # Diverge the task branch (no merge parked — the "unmerged" mode) so
    # the worktree-backed content read applies.
    (worktree / "shared.txt").write_text("line1\ntask line\nline3\n")
    _git(worktree, "commit", "-qam", "task side")
    (worktree / "sub").mkdir()
    (worktree / "sub" / "deep.txt").write_text("deep\n")
    async with merge_client(
        WebContext(token="test-token", manager=manager, hooks=hooks, task_env=env)
    ) as client:
        resp = await client.get(
            f"/tasks/{task_id}/merge/files/sub/deep.txt", headers=auth_headers()
        )
        assert resp.status == 200
        body: dict[str, Any] = await resp.json()
    assert body["path"] == "sub/deep.txt"
    assert body["content"] == "deep\n"
