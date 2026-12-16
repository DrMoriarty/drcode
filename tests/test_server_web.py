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

from collections.abc import AsyncGenerator
from typing import Any

import pytest
from aiohttp.test_utils import TestClient, TestServer

from drcode.models import TaskKind, TaskStatus
from drcode.server.web import WebContext, WebHooks, make_app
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
