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

import asyncio
import base64
import json
import subprocess
import threading
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import aiohttp
import pytest
from aiohttp.test_utils import TestClient, TestServer

from drcode import merge_engine
from drcode.models import (
    GoalStatus,
    GoalType,
    PrincipleStatus,
    TaskEvent,
    TaskKind,
    TaskStatus,
)
from drcode.server import blocks
from drcode.server.web import WebContext, WebHooks, make_app
from drcode.settings import (
    GitPolicy,
    ProjectSettings,
    ProjectSettingsStore,
    TaskIsolation,
)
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
    `abort:<id>` / `nudge:<id>`, in firing order. The nudge stub always
    reports a scheduled restart (a test that needs the refusal path
    overrides ``hooks.nudge`` itself)."""
    calls: list[str] = []
    base = WebHooks()

    def advance() -> None:
        calls.append("advance")

    def restart(task_id: str) -> None:
        calls.append(f"restart:{task_id}")

    def abort(task_id: str) -> None:
        calls.append(f"abort:{task_id}")

    def nudge(task_id: str) -> bool:
        calls.append(f"nudge:{task_id}")
        return True

    hooks.advance = advance  # type: ignore[method-assign]
    base.advance = advance
    hooks.restart_run = restart  # type: ignore[method-assign]
    hooks.abort_runs = abort  # type: ignore[method-assign]
    hooks.nudge = nudge  # type: ignore[method-assign]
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
    # the nested MCP get_task shape the web editor's seed reads: the
    # condition text lives under `items`, NOT on pending_input itself
    assert detail["pending_input"]["items"][0]["text"] == "the body"

    missing = await client.get("/tasks/nonexistent", headers=auth_headers())
    assert missing.status == 404


async def test_get_task_messages_carries_task_events(
    client: TestClient, manager: TaskManager
) -> None:
    """The messages payload joins the serialized transcript with the
    task's recorded service/lifecycle events (``Task.events``): the
    webui history feed renders them as the muted system entries, the
    model context never sees them (they stay outside ``messages``)."""
    task = manager.create("Eventful", "the body", kind=TaskKind.FEATURE)
    task.messages = [
        {
            "kind": "request",
            "role": "user",
            "timestamp": "2026-12-16T10:00:00+00:00",
            "parts": [
                {
                    "part_kind": "user-prompt",
                    "content": "fix the bug",
                    "timestamp": "2026-12-16T10:00:00+00:00",
                }
            ],
        }
    ]
    task.events.append(TaskEvent(kind="system", text="run aborted"))
    task.events.append(TaskEvent(kind="workflow", text="merge prepared"))
    task.touch()
    manager.storage.save(task)

    resp = await client.get(f"/tasks/{task.id}/messages", headers=auth_headers())
    assert resp.status == 200
    payload = await resp.json()
    assert payload["task"] == task.id
    assert [m["parts"][0]["content"] for m in payload["messages"]] == ["fix the bug"]
    events = payload["events"]
    assert [e["kind"] for e in events] == ["system", "workflow"]
    assert [e["text"] for e in events] == ["run aborted", "merge prepared"]
    # ``at`` is a JSON-safe ISO stamp (model_dump(mode="json")), not a
    # bare datetime the JSON encoder would choke on.
    assert all(isinstance(e["at"], str) and "T" in e["at"] for e in events)

    missing = await client.get("/tasks/nonexistent/messages", headers=auth_headers())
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


async def test_patch_text_edits_a_hold_task(
    client: TestClient, manager: TaskManager, hooks: WebHooks
) -> None:
    # The web Edit button's scenario (the TUI Ctrl+E analog): the
    # condition of a HELD task is rewritten over PATCH text — the task
    # stays on hold, the title is re-derived from the new first line,
    # and parking is not an advance trigger.
    recorded_calls(hooks)
    task = manager.create("Old title", "old body")
    hold = await client.post(
        f"/tasks/{task.id}/hold", headers=auth_headers(), json={"on": True}
    )
    assert hold.status == 200
    resp = await client.patch(
        f"/tasks/{task.id}",
        headers=auth_headers(),
        json={"text": "rewritten body"},
    )
    assert resp.status == 200
    fresh = manager.get(task.id)
    assert fresh.status is TaskStatus.HOLD
    assert [e.text for e in fresh.pending_input] == ["rewritten body"]
    assert fresh.title == "rewritten body"
    assert recorded_calls(hooks) == []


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


# -- move (the manual queue reorder, the TUI Ctrl+Up/Down semantics) ----------------


async def test_move_up_down_reorders_queue_and_advances(
    client: TestClient, manager: TaskManager, hooks: WebHooks
) -> None:
    calls = recorded_calls(hooks)
    a = manager.create("a", "a")
    b = manager.create("b", "b")
    c = manager.create("c", "c")
    # queued(): [a, b, c] — index 0 = next to run (the TUI displays the
    # list reversed: top of the sidebar = farthest from execution).
    resp = await client.post(
        f"/tasks/{b.id}/move", headers=auth_headers(), params={"dir": "up"}
    )
    assert resp.status == 200
    payload = await resp.json()
    # up = one step AWAY from execution = toward the queued() tail.
    assert [t.title for t in manager.queued()] == ["a", "c", "b"]
    # The response carries the moved summary AND the authoritative queue
    # order (the client re-lays its queued category from it, no refetch).
    assert payload["task"]["id"] == b.id
    assert payload["queue"] == [a.id, c.id, b.id]
    # A queue reorder is a re-advance trigger (the next promotion must
    # see the new order).
    assert calls == ["advance"]

    calls.clear()
    down = await client.post(
        f"/tasks/{c.id}/move", headers=auth_headers(), params={"dir": "down"}
    )
    assert down.status == 200
    assert [t.title for t in manager.queued()] == ["c", "a", "b"]
    assert calls == ["advance"]


async def test_move_crossing_bug_block_is_refused_unchanged(
    client: TestClient, manager: TaskManager, hooks: WebHooks
) -> None:
    """The эталон guard: bug reports always run first — a swap crossing
    the bug block is a 409 whose body is the TUI toast's reason, and the
    queue order is untouched (a silent no-op would read as breakage)."""
    calls = recorded_calls(hooks)
    manager.create("bug", "bug", kind=TaskKind.BUG)
    a = manager.create("a", "a")
    manager.create("b", "b")
    # queued(): [bug, a, b] — moving `a` down would cross the bug block.
    resp = await client.post(
        f"/tasks/{a.id}/move", headers=auth_headers(), params={"dir": "down"}
    )
    assert resp.status == 409
    body = await resp.json()
    assert "bug" in body["error"]
    assert [t.title for t in manager.queued()] == ["bug", "a", "b"]
    assert calls == []  # refused — no re-advance either

    # The legal direction still moves.
    up = await client.post(
        f"/tasks/{a.id}/move", headers=auth_headers(), params={"dir": "up"}
    )
    assert up.status == 200
    assert [t.title for t in manager.queued()] == ["bug", "b", "a"]


async def test_move_blocked_tier_is_refused(
    client: TestClient, manager: TaskManager
) -> None:
    """A dependency-blocked task sinks below every runnable one — a swap
    across that boundary is refused (the stamps would snap straight
    back, looking like a no-op)."""
    dep = manager.create("dep", "dep")
    manager.create("a", "a")
    blocked = manager.create("blocked", "blocked")
    blocked.depends_on = [dep.id]
    manager.storage.save(blocked)
    # queued(): [dep, a, blocked] — the blocked tier sinks to the tail
    # (farthest from execution); moving it DOWN would cross the boundary.
    resp = await client.post(
        f"/tasks/{blocked.id}/move", headers=auth_headers(), params={"dir": "down"}
    )
    assert resp.status == 409
    body = await resp.json()
    assert "dependencies" in body["error"]
    assert [t.title for t in manager.queued()] == ["dep", "a", "blocked"]


async def test_move_queue_edge_is_refused(
    client: TestClient, manager: TaskManager
) -> None:
    a = manager.create("a", "a")
    resp = await client.post(
        f"/tasks/{a.id}/move", headers=auth_headers(), params={"dir": "down"}
    )
    assert resp.status == 409
    body = await resp.json()
    assert "next to run" in body["error"]


async def test_move_gates_status_id_and_dir(
    client: TestClient, manager: TaskManager
) -> None:
    task = manager.create("a", "a")
    # Only a queued task moves.
    task.status = TaskStatus.ACTIVE
    manager.storage.save(task)
    busy = await client.post(
        f"/tasks/{task.id}/move", headers=auth_headers(), params={"dir": "up"}
    )
    assert busy.status == 409
    # Unknown id → 404 (the shared _require_known hint).
    ghost = await client.post(
        "/tasks/ghost/move", headers=auth_headers(), params={"dir": "up"}
    )
    assert ghost.status == 404
    # Unknown / missing dir → 400.
    bad_dir = await client.post(
        f"/tasks/{task.id}/move", headers=auth_headers(), params={"dir": "sideways"}
    )
    assert bad_dir.status == 400
    no_dir = await client.post(f"/tasks/{task.id}/move", headers=auth_headers())
    assert no_dir.status == 400


async def test_list_tasks_carries_queue_order(
    client: TestClient, manager: TaskManager
) -> None:
    a = manager.create("a", "a")
    b = manager.create("b", "b")
    manager.create("bug", "bug", kind=TaskKind.BUG)
    resp = await client.get("/tasks", headers=auth_headers())
    assert resp.status == 200
    payload = await resp.json()
    # The manager's queued() sort — bug block first, then creation order.
    assert payload["queue"] == [b.id for b in manager.queued()]
    assert payload["queue"][0] == manager.queued()[0].id
    assert a.id in payload["queue"] and b.id in payload["queue"]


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


# -- delete (the Ctrl+Delete semantics) ---------------------------------------------


async def test_delete_removes_hold_draft_and_completed_tasks(
    client: TestClient, manager: TaskManager, hooks: WebHooks
) -> None:
    """The Ctrl+Delete semantics: hold / draft / completed are the
    deletable statuses (nothing runs for them, so no worker state is
    left behind; deletion is an early exit vs the retention purge).
    The removal is the manager's own delete — no abort, no re-advance,
    and the task is gone from memory AND disk."""
    calls = recorded_calls(hooks)
    held = manager.create("Hold me", "body")
    manager.set_hold(held.id, on=True)
    draft = manager.create("Draft", "body")
    draft.status = TaskStatus.DRAFT
    manager.storage.save(draft)
    done = manager.create("Done", "body")
    done.status = TaskStatus.COMPLETED
    manager.storage.save(done)

    for task in (held, draft, done):
        resp = await client.delete(f"/tasks/{task.id}", headers=auth_headers())
        assert resp.status == 200
        assert await resp.json() == {"deleted": task.id}
        with pytest.raises(KeyError):
            manager.get(task.id)
        # The storage sidecar is gone too (the disk half of the removal).
        assert not (manager.storage.tasks_dir / f"{task.id}.json").exists()

    listing = await client.get("/tasks", headers=auth_headers())
    assert [t["id"] for t in (await listing.json())["tasks"]] == []
    # A removal is silent to the pipeline: no abort and no re-advance
    # (the WS task_removed frame rides the manager's removal listener).
    assert calls == []


async def test_delete_refuses_running_and_not_started_statuses(
    client: TestClient, manager: TaskManager
) -> None:
    """Everything outside hold/draft/completed is a 409 naming the way
    out — queued/clarification still have pipeline work ahead, active/
    testing have workers to stop (cancel first, the TUI's rule)."""
    queued = manager.create("Queued", "body")
    resp = await client.delete(f"/tasks/{queued.id}", headers=auth_headers())
    assert resp.status == 409

    clarification = manager.create("Clarification", "body")
    clarification.status = TaskStatus.AWAITING_CLARIFICATION
    manager.storage.save(clarification)
    resp = await client.delete(
        f"/tasks/{clarification.id}", headers=auth_headers()
    )
    assert resp.status == 409

    active = manager.create("Active", "body")
    active.status = TaskStatus.ACTIVE
    manager.storage.save(active)
    resp = await client.delete(f"/tasks/{active.id}", headers=auth_headers())
    assert resp.status == 409

    testing = manager.create("Testing", "body")
    testing.status = TaskStatus.TESTING
    manager.storage.save(testing)
    resp = await client.delete(f"/tasks/{testing.id}", headers=auth_headers())
    assert resp.status == 409

    # Every refusal left the task in place.
    for task in (queued, clarification, active, testing):
        assert manager.get(task.id) is task


async def test_delete_completed_with_open_review_is_refused(
    client: TestClient, manager: TaskManager
) -> None:
    """A COMPLETED task still awaiting its external review verdict (an
    open PR) is NOT deletable — a verdict arriving later must not find
    the task gone (the TUI Ctrl+Delete gate and the retention purge's
    shared rule)."""
    task = manager.create("Awaiting review", "body")
    task.status = TaskStatus.COMPLETED
    task.review_pending = True
    manager.storage.save(task)
    resp = await client.delete(f"/tasks/{task.id}", headers=auth_headers())
    assert resp.status == 409
    body = await resp.json()
    assert "review" in body["error"]
    # The task survives.
    assert manager.get(task.id) is task
    # The header payload carries the gate input for the webui's button.
    header = await client.get(
        f"/tasks/{task.id}/header", headers=auth_headers()
    )
    assert (await header.json())["review_pending"] is True

    # After the verdict lands (review_pending cleared) deletion works.
    task.review_pending = False
    manager.storage.save(task)
    resp = await client.delete(f"/tasks/{task.id}", headers=auth_headers())
    assert resp.status == 200
    with pytest.raises(KeyError):
        manager.get(task.id)


async def test_delete_unknown_task_is_404(client: TestClient) -> None:
    resp = await client.delete("/tasks/nope", headers=auth_headers())
    assert resp.status == 404


# -- the soft stop and the nudge (the TUI's ESC / Ctrl+R) -------------------------


async def test_stop_keeps_the_active_task_state(
    client: TestClient, manager: TaskManager, hooks: WebHooks
) -> None:
    """The ESC semantics: the run is aborted, the task KEEPS its status
    (not a cancel, no re-advance) and the resume hint lands in its chat."""
    calls = recorded_calls(hooks)
    task = manager.create("Stop me", "stop body")
    task.status = TaskStatus.ACTIVE
    manager.storage.save(task)
    resp = await client.post(f"/tasks/{task.id}/stop", headers=auth_headers())
    assert resp.status == 200
    stopped = manager.get(task.id)
    # The state survives: active, not completed, not cancelled — the
    # whole point of the soft stop (vs /cancel).
    assert stopped.status is TaskStatus.ACTIVE
    assert stopped.cancelled is False
    assert stopped.unfinished is True  # the interrupted-attempt marker
    # The worker half fired, and — unlike done/cancel — the pipeline is
    # NOT re-advanced (the task waits for its resume, as in the TUI).
    assert calls == [f"abort:{task.id}"]
    # The stop is never silent: the "press Ctrl+R to resume" service
    # event is in the task's chat.
    assert any("Ctrl+R" in e.text for e in stopped.events)
    body: dict[str, Any] = await resp.json()
    assert body["task"]["unfinished"] is True


async def test_stop_works_for_testing_and_keeps_its_status(
    client: TestClient, manager: TaskManager, hooks: WebHooks
) -> None:
    calls = recorded_calls(hooks)
    task = manager.create("Stop testing", "body")
    task.status = TaskStatus.TESTING
    manager.storage.save(task)
    resp = await client.post(f"/tasks/{task.id}/stop", headers=auth_headers())
    assert resp.status == 200
    stopped = manager.get(task.id)
    assert stopped.status is TaskStatus.TESTING
    assert stopped.unfinished is True
    assert calls == [f"abort:{task.id}"]


async def test_stop_a_non_running_task_is_409(
    client: TestClient, manager: TaskManager
) -> None:
    queued = manager.create("Queued", "body")
    resp = await client.post(f"/tasks/{queued.id}/stop", headers=auth_headers())
    assert resp.status == 409
    completed = manager.create("Done", "body")
    completed.status = TaskStatus.COMPLETED
    manager.storage.save(completed)
    resp = await client.post(f"/tasks/{completed.id}/stop", headers=auth_headers())
    assert resp.status == 409


async def test_nudge_restarts_a_stalled_active_run(
    client: TestClient, manager: TaskManager, hooks: WebHooks
) -> None:
    """The Ctrl+R semantics: the restart is scheduled through the nudge
    hook (the pipeline state's `_nudge_run`), the status does not move."""
    calls = recorded_calls(hooks)
    task = manager.create("Stalled", "body")
    task.status = TaskStatus.ACTIVE
    manager.storage.save(task)
    resp = await client.post(f"/tasks/{task.id}/nudge", headers=auth_headers())
    assert resp.status == 200
    assert manager.get(task.id).status is TaskStatus.ACTIVE
    # The nudge hook only — no abort/advance on top (the restart order
    # is the hook's own business).
    assert calls == [f"nudge:{task.id}"]


async def test_nudge_restarts_a_testing_round(
    client: TestClient, manager: TaskManager, hooks: WebHooks
) -> None:
    calls = recorded_calls(hooks)
    task = manager.create("Hung tester", "body")
    task.status = TaskStatus.TESTING
    manager.storage.save(task)
    resp = await client.post(f"/tasks/{task.id}/nudge", headers=auth_headers())
    assert resp.status == 200
    assert manager.get(task.id).status is TaskStatus.TESTING
    assert calls == [f"nudge:{task.id}"]


async def test_nudge_a_non_running_task_is_409(
    client: TestClient, manager: TaskManager
) -> None:
    queued = manager.create("Queued", "body")
    resp = await client.post(f"/tasks/{queued.id}/nudge", headers=auth_headers())
    assert resp.status == 409


async def test_nudge_refused_when_no_restart_is_scheduled(
    client: TestClient, manager: TaskManager, hooks: WebHooks
) -> None:
    """A False from the hook (nothing the shell could restart) is an
    honest 409 — never a fake 200."""

    def refuse(task_id: str) -> bool:
        return False

    hooks.nudge = refuse  # type: ignore[method-assign]
    task = manager.create("Stalled", "body")
    task.status = TaskStatus.ACTIVE
    manager.storage.save(task)
    resp = await client.post(f"/tasks/{task.id}/nudge", headers=auth_headers())
    assert resp.status == 409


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


# -- the unmerged-branches list (the Ctrl+M sweep's REST face) ---------------------


async def test_merge_candidates_lists_unmerged_and_drops_the_rest(
    git_env: tuple[str, TaskEnvironment, Path], manager: TaskManager, hooks: WebHooks
) -> None:
    """The sweep: a task whose branch holds a commit beyond the base is
    a row (ff-ready); a task with no branch at all (already merged /
    never isolated) drops; the rows are computed fresh from git."""
    task_id, env, worktree = git_env
    (worktree / "shared.txt").write_text("line1\ntask line\nline3\n")
    _git(worktree, "commit", "-qam", "task side")
    # A second task that never grew a branch — not a candidate.
    manager.create("already merged", "body")
    async with merge_client(
        WebContext(token="test-token", manager=manager, hooks=hooks, task_env=env)
    ) as client:
        resp = await client.get("/merge/candidates", headers=auth_headers())
        assert resp.status == 200
        body: dict[str, Any] = await resp.json()
    (row,) = body["candidates"]
    assert row["task"] == task_id
    assert row["title"] == "merge me"
    assert row["branch"] == f"drcode/{task_id}"
    assert row["base_branch"] == "main"
    assert row["mode"] == "ff"
    assert row["in_progress"] is False
    assert row["is_fast_forward"] is True


async def test_merge_candidates_includes_parked_conflict(
    git_env: tuple[str, TaskEnvironment, Path], manager: TaskManager, hooks: WebHooks
) -> None:
    task_id, env, _wt = git_env
    _diverge(task_id, env.project_root, env.worktree_path(task_id))
    async with merge_client(
        WebContext(token="test-token", manager=manager, hooks=hooks, task_env=env)
    ) as client:
        resp = await client.get("/merge/candidates", headers=auth_headers())
        body: dict[str, Any] = await resp.json()
    (row,) = body["candidates"]
    assert row["mode"] == "conflict"
    assert row["in_progress"] is True


async def test_merge_candidates_without_isolation_is_empty(
    project_root: Path, manager: TaskManager, hooks: WebHooks
) -> None:
    _git(project_root, "init", "-q", "-b", "main")
    _git(project_root, "config", "user.email", "test@example.com")
    _git(project_root, "config", "user.name", "test")
    (project_root / "f.txt").write_text("x\n")
    _git(project_root, "add", "-A")
    _git(project_root, "commit", "-qm", "base")
    manager.create("plain", "body")
    env = TaskEnvironment(
        project_root, ProjectSettings(task_isolation=TaskIsolation.OFF)
    )
    async with merge_client(
        WebContext(token="test-token", manager=manager, hooks=hooks, task_env=env)
    ) as client:
        resp = await client.get("/merge/candidates", headers=auth_headers())
        assert resp.status == 200
        body: dict[str, Any] = await resp.json()
    assert body["candidates"] == []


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


# -- the merge mutation surface (M2) -------------------------------------------------


async def _post_merge(
    client: TestClient, task_id: str, action: str, body: dict[str, Any] | None = None
) -> tuple[int, dict[str, Any]]:
    resp = await client.post(
        f"/tasks/{task_id}/merge/{action}",
        headers=auth_headers(),
        json=body or {},
    )
    return resp.status, await resp.json()


async def test_merge_prepare_parks_conflict_and_retriages(
    git_env: tuple[str, TaskEnvironment, Path], manager: TaskManager, hooks: WebHooks
) -> None:
    """prepare deploys the conflicted merge into the worktree (the
    engine's reversed merge) and a second call re-triages in place."""
    task_id, env, worktree = git_env
    # Diverge WITHOUT parking a merge yet.
    (worktree / "shared.txt").write_text("line1\ntask line\nline3\n")
    _git(worktree, "commit", "-qam", "task side")
    (env.project_root / "shared.txt").write_text("line1\nmain line\nline3\n")
    _git(env.project_root, "commit", "-qam", "main side")
    async with merge_client(
        WebContext(token="test-token", manager=manager, hooks=hooks, task_env=env)
    ) as client:
        status, body = await _post_merge(client, task_id, "prepare")
        assert status == 200
        assert body["prepared"] is True
        assert body["fast_path"] is False
        assert body["report"] is not None
        assert body["report"]["conflicted"] is True
        state = await client.get(f"/tasks/{task_id}/merge", headers=auth_headers())
        state_body: dict[str, Any] = await state.json()
        # Second call: re-triage in place, still fine.
        status2, body2 = await _post_merge(client, task_id, "prepare")
    assert state_body["mode"] == "conflict"
    assert state_body["in_progress"] is True
    assert status2 == 200
    assert body2["prepared"] is True


async def test_merge_prepare_resolve_commit_roundtrip(
    git_env: tuple[str, TaskEnvironment, Path], manager: TaskManager, hooks: WebHooks
) -> None:
    """The full human path: prepare → hunk resolve (theirs) → commit —
    the merge lands on the branch, needs_human clears, the triage report
    is removed, a workflow event stays in the tail."""
    task_id, env, worktree = git_env
    _diverge(task_id, env.project_root, worktree)
    task = manager.get(task_id)
    task.needs_human = True
    manager.storage.save(task)
    async with merge_client(
        WebContext(token="test-token", manager=manager, hooks=hooks, task_env=env)
    ) as client:
        status, body = await _post_merge(client, task_id, "prepare")
        assert status == 200 and body["prepared"] is True
        status, body = await _post_merge(
            client,
            task_id,
            "resolve",
            {"path": "shared.txt", "hunks": [0], "choice": "theirs"},
        )
        assert status == 200
        assert body["resolved"] is True
        status, body = await _post_merge(client, task_id, "commit")
        assert status == 200
    assert body["committed"] is True
    assert body["branch"] == f"drcode/{task_id}"
    assert body["base_branch"] == "main"
    # The merge commit is on the branch, the branch is now ahead of main.
    log = _git(worktree, "log", "--oneline", "-1").stdout
    assert "resolve conflicts" in log
    assert merge_engine.is_fast_forward(env.project_root, f"drcode/{task_id}", "main")
    fresh = manager.get(task_id)
    assert fresh.needs_human is False
    assert any("committed on" in e.text for e in fresh.events)
    assert merge_engine.load_report(env.project_root, task_id) is None


async def test_merge_resolve_whole_file_side(
    git_env: tuple[str, TaskEnvironment, Path], manager: TaskManager, hooks: WebHooks
) -> None:
    """side: true takes the whole-file decision from the triage report's
    recorded blobs and stages it. ``theirs`` is the base's version — it
    differs from the branch HEAD, so the staged diff is real."""
    task_id, env, worktree = git_env
    _diverge(task_id, env.project_root, worktree)
    async with merge_client(
        WebContext(token="test-token", manager=manager, hooks=hooks, task_env=env)
    ) as client:
        status, _body = await _post_merge(client, task_id, "prepare")
        assert status == 200
        status, body = await _post_merge(
            client,
            task_id,
            "resolve",
            {"path": "shared.txt", "side": True, "choice": "theirs"},
        )
        assert status == 200
        files = await client.get(
            f"/tasks/{task_id}/merge/files", headers=auth_headers()
        )
        files_body: dict[str, Any] = await files.json()
    assert body["resolved"] is True
    assert files_body["files"][0]["resolved"] is True
    staged = _git(worktree, "diff", "--cached", "--name-only").stdout.strip()
    assert staged == "shared.txt"


async def test_merge_resolve_validation_errors(
    git_env: tuple[str, TaskEnvironment, Path], manager: TaskManager, hooks: WebHooks
) -> None:
    task_id, env, worktree = git_env
    _diverge(task_id, env.project_root, worktree)
    async with merge_client(
        WebContext(token="test-token", manager=manager, hooks=hooks, task_env=env)
    ) as client:
        status, _body = await _post_merge(
            client, task_id, "resolve", {"path": "shared.txt", "choice": "nope"}
        )
        assert status == 400
        status, _body = await _post_merge(
            client,
            task_id,
            "resolve",
            {"path": "shared.txt", "hunks": [0], "side": True, "choice": "ours"},
        )
        assert status == 400
        status, _body = await _post_merge(
            client, task_id, "resolve", {"path": "shared.txt", "choice": "ours"}
        )
        assert status == 400
        status, _body = await _post_merge(client, task_id, "resolve")
        assert status == 400


async def test_merge_abort_rolls_worktree_back(
    git_env: tuple[str, TaskEnvironment, Path], manager: TaskManager, hooks: WebHooks
) -> None:
    task_id, env, worktree = git_env
    _diverge(task_id, env.project_root, worktree)
    async with merge_client(
        WebContext(token="test-token", manager=manager, hooks=hooks, task_env=env)
    ) as client:
        status, _body = await _post_merge(client, task_id, "prepare")
        assert status == 200
        status, body = await _post_merge(client, task_id, "abort")
        assert status == 200
        state = await client.get(f"/tasks/{task_id}/merge", headers=auth_headers())
        state_body: dict[str, Any] = await state.json()
    assert body["aborted"] is True
    assert state_body["in_progress"] is False
    assert merge_engine.load_report(env.project_root, task_id) is None


async def test_merge_ff_lands_branch_in_base(
    git_env: tuple[str, TaskEnvironment, Path], manager: TaskManager, hooks: WebHooks
) -> None:
    """The ff endpoint re-checks is_fast_forward, lands the branch in the
    main checkout's base and clears needs_human + the report."""
    task_id, env, worktree = git_env
    (worktree / "shared.txt").write_text("line1\nline2 changed\nline3\n")
    _git(worktree, "commit", "-qam", "task side")
    task = manager.get(task_id)
    task.needs_human = True
    manager.storage.save(task)
    async with merge_client(
        WebContext(token="test-token", manager=manager, hooks=hooks, task_env=env)
    ) as client:
        status, body = await _post_merge(client, task_id, "ff")
        assert status == 200
    assert body["merged"] is True
    base_tip = _git(env.project_root, "rev-parse", "main").stdout.strip()
    branch_tip = _git(env.project_root, "rev-parse", f"drcode/{task_id}").stdout.strip()
    assert base_tip == branch_tip
    fresh = manager.get(task_id)
    assert fresh.needs_human is False
    assert any("ff-only" in e.text for e in fresh.events)


async def test_merge_ff_refused_when_base_moved(
    git_env: tuple[str, TaskEnvironment, Path], manager: TaskManager, hooks: WebHooks
) -> None:
    task_id, env, worktree = git_env
    (worktree / "shared.txt").write_text("line1\nline2 changed\nline3\n")
    _git(worktree, "commit", "-qam", "task side")
    # The base moves AHEAD of the branch: no longer a fast-forward.
    (env.project_root / "shared.txt").write_text("line1\nline2\nline3\nmain note\n")
    _git(env.project_root, "commit", "-qam", "main moves on")
    async with merge_client(
        WebContext(token="test-token", manager=manager, hooks=hooks, task_env=env)
    ) as client:
        status, body = await _post_merge(client, task_id, "ff")
    assert status == 409
    assert "no longer an ancestor" in body["error"]


async def test_merge_commit_without_merge_in_progress_is_409(
    git_env: tuple[str, TaskEnvironment, Path], manager: TaskManager, hooks: WebHooks
) -> None:
    task_id, env, _wt = git_env
    async with merge_client(
        WebContext(token="test-token", manager=manager, hooks=hooks, task_env=env)
    ) as client:
        status, body = await _post_merge(client, task_id, "commit")
    assert status == 409
    assert "no merge is in progress" in body["error"]


async def test_merge_prepare_isolation_off_is_409(
    project_root: Path, manager: TaskManager, hooks: WebHooks
) -> None:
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
        status, body = await _post_merge(client, task.id, "prepare")
    assert status == 409
    assert "isolation is off" in body["error"]


async def test_merge_mutations_unknown_task_are_404(
    git_env: tuple[str, TaskEnvironment, Path], manager: TaskManager, hooks: WebHooks
) -> None:
    _task_id, env, _wt = git_env
    async with merge_client(
        WebContext(token="test-token", manager=manager, hooks=hooks, task_env=env)
    ) as client:
        for action in (
            "prepare",
            "resolve",
            "checks",
            "commit",
            "abort",
            "ff",
            "resolver",
        ):
            resp = await client.post(
                f"/tasks/nonexistent/merge/{action}",
                headers=auth_headers(),
                json={},
            )
            assert resp.status == 404, action


async def test_merge_checks_funnel_and_report(
    git_env: tuple[str, TaskEnvironment, Path],
    manager: TaskManager,
    hooks: WebHooks,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The funnel runs the four stages over the worktree (stubbed here —
    no real toolchain), persists the verify report and the GET serves it
    verbatim."""
    from drcode import merge_resolver

    task_id, env, worktree = git_env
    _diverge(task_id, env.project_root, worktree)
    calls: list[str] = []

    def fake_check(name: str, ok: bool) -> Any:
        def run(worktree: Path) -> merge_resolver.CheckResult:
            calls.append(name)
            return merge_resolver.CheckResult(name=name, ok=ok, output=f"{name} out")

        return run

    monkeypatch.setattr(merge_resolver, "compile_check", fake_check("compile", True))
    monkeypatch.setattr(merge_resolver, "ruff_check", fake_check("ruff", True))
    monkeypatch.setattr(merge_resolver, "pyright_check", fake_check("pyright", True))
    monkeypatch.setattr(
        merge_resolver,
        "run_test_suite",
        fake_check("test suite", False),
    )
    async with merge_client(
        WebContext(token="test-token", manager=manager, hooks=hooks, task_env=env)
    ) as client:
        status, body = await _post_merge(client, task_id, "checks")
        assert status == 200
        got = await client.get(f"/tasks/{task_id}/merge/checks", headers=auth_headers())
        assert got.status == 200
        got_body: dict[str, Any] = await got.json()
    assert body["ok"] is False
    assert body["failed"] == ["test suite"]
    assert calls == ["compile", "ruff", "pyright", "test suite"]
    assert [c["name"] for c in body["checks"]] == [
        "compile",
        "ruff",
        "pyright",
        "test suite",
    ]
    assert body["checks"][0]["output"] == "compile out"
    assert body["report_path"] is not None and "verify.txt" in body["report_path"]
    assert "FAILED" in got_body["report"]
    assert "test suite: FAILED" in got_body["report"]


async def test_merge_checks_without_report_is_404(
    git_env: tuple[str, TaskEnvironment, Path], manager: TaskManager, hooks: WebHooks
) -> None:
    task_id, env, _wt = git_env
    async with merge_client(
        WebContext(token="test-token", manager=manager, hooks=hooks, task_env=env)
    ) as client:
        got = await client.get(f"/tasks/{task_id}/merge/checks", headers=auth_headers())
    assert got.status == 404


async def test_merge_single_flight_rejects_parallel_mutation(
    git_env: tuple[str, TaskEnvironment, Path],
    manager: TaskManager,
    hooks: WebHooks,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """While one merge mutation holds the task's single-flight lock, a
    second parallel one is refused with 409 (the screen's `_busy` flag
    analog)."""
    import asyncio as _asyncio

    from drcode import merge_resolver

    task_id, env, worktree = git_env
    (worktree / "shared.txt").write_text("line1\ntask line\nline3\n")
    _git(worktree, "commit", "-qam", "task side")
    (env.project_root / "shared.txt").write_text("line1\nmain line\nline3\n")
    _git(env.project_root, "commit", "-qam", "main side")
    entered = threading.Event()
    release = threading.Event()
    real_prepare = merge_resolver.prepare

    def slow_prepare(*args: Any, **kwargs: Any) -> Any:
        entered.set()
        release.wait(10)
        return real_prepare(*args, **kwargs)

    monkeypatch.setattr(merge_resolver, "prepare", slow_prepare)
    async with merge_client(
        WebContext(token="test-token", manager=manager, hooks=hooks, task_env=env)
    ) as client:
        first = _asyncio.create_task(_post_merge(client, task_id, "prepare"))
        await _asyncio.to_thread(entered.wait, 10)
        status, body = await _post_merge(client, task_id, "prepare")
        assert status == 409
        assert "already running" in body["error"]
        await _asyncio.to_thread(release.set)
        first_status, first_body = await first
    assert first_status == 200
    assert first_body["prepared"] is True


async def test_merge_resolver_endpoint_guard(
    manager: TaskManager, hooks: WebHooks
) -> None:
    """The resolver endpoint is the guard-wrapped `launch_resolver`: the
    hook records the start, a refusal reason comes back as 409, a shell
    without the resolver hook refuses too."""
    task = manager.create("resolve me", "body")
    started: list[str] = []
    refusals: list[str] = []

    def resolver(task_id: str) -> str | None:
        if refusals:
            return refusals[0]
        started.append(task_id)
        return None

    async with merge_client(
        WebContext(token="test-token", manager=manager, hooks=hooks, resolver=resolver)
    ) as client:
        status, body = await _post_merge(client, task.id, "resolver")
        assert status == 200
        assert body["started"] is True
        assert started == [task.id]
        refusals.append("an automatic resolution round is already running")
        status, body = await _post_merge(client, task.id, "resolver")
        assert status == 409
        assert "already running" in body["error"]

    async with merge_client(
        WebContext(token="test-token", manager=manager, hooks=hooks)
    ) as client:
        status, body = await _post_merge(client, task.id, "resolver")
    assert status == 409
    assert "not available in this server shell" in body["error"]


# -- the manual-edit write (M4: PUT over the file content) ----------------------------


async def _put_merge_file(
    client: TestClient, task_id: str, path: str, body: dict[str, Any]
) -> tuple[int, dict[str, Any]]:
    resp = await client.put(
        f"/tasks/{task_id}/merge/files/{path}",
        headers=auth_headers(),
        json=body,
    )
    return resp.status, await resp.json()


async def test_merge_file_put_stages_marker_free_content(
    git_env: tuple[str, TaskEnvironment, Path], manager: TaskManager, hooks: WebHooks
) -> None:
    """The manual edit: PUT of marker-free content replaces the
    working-tree file, stages it (the `_write_and_stage` rule) — the
    file leaves the unmerged list and its badge flips to resolved."""
    task_id, env, worktree = git_env
    _diverge(task_id, env.project_root, worktree)
    resolved = "line1\nmerged by hand\nline3\n"
    async with merge_client(
        WebContext(token="test-token", manager=manager, hooks=hooks, task_env=env)
    ) as client:
        status, body = await _put_merge_file(
            client, task_id, "shared.txt", {"content": resolved}
        )
        assert status == 200
        assert body["saved"] is True
        assert body["staged"] is True
        files = await client.get(
            f"/tasks/{task_id}/merge/files", headers=auth_headers()
        )
        files_body: dict[str, Any] = await files.json()
    assert body["path"] == "shared.txt"
    assert (worktree / "shared.txt").read_text(encoding="utf-8") == resolved
    staged = _git(worktree, "diff", "--cached", "--name-only").stdout.split()
    assert staged == ["shared.txt"]
    # Hand-rolled merge (no triage report): the staged file leaves the
    # unmerged list entirely — the row disappears (the "drop the row"
    # semantics the unmerged screen applies).
    assert files_body["files"] == []


async def test_merge_file_put_refuses_conflict_markers(
    git_env: tuple[str, TaskEnvironment, Path], manager: TaskManager, hooks: WebHooks
) -> None:
    """Content still carrying conflict markers is refused with a 400
    naming the hunk count: nothing is written (the working-tree file
    keeps its conflict state), the file stays unmerged/unstaged."""
    task_id, env, worktree = git_env
    _diverge(task_id, env.project_root, worktree)
    before = (worktree / "shared.txt").read_text(encoding="utf-8")
    async with merge_client(
        WebContext(token="test-token", manager=manager, hooks=hooks, task_env=env)
    ) as client:
        status, body = await _put_merge_file(
            client,
            task_id,
            "shared.txt",
            {"content": "<<<<<<< HEAD\ntask line\n=======\nmain line\n>>>>>>> main\n"},
        )
        assert status == 400
        assert "conflict hunk" in body["error"]
        assert "nothing was written" in body["error"]
        files = await client.get(
            f"/tasks/{task_id}/merge/files", headers=auth_headers()
        )
        files_body: dict[str, Any] = await files.json()
    assert (worktree / "shared.txt").read_text(encoding="utf-8") == before
    # The unmerged index entries are intact (the file never left the
    # conflict state).
    assert "shared.txt" in _git(worktree, "ls-files", "-u").stdout
    row = files_body["files"][0]
    assert row["unmerged"] is True
    assert row["resolved"] is False


async def test_merge_file_put_validation_and_gates(
    git_env: tuple[str, TaskEnvironment, Path], manager: TaskManager, hooks: WebHooks
) -> None:
    """The body must carry string content; path escapes are refused; the
    worktree mutations need a parked merge (409) and a known task (404)."""
    task_id, env, worktree = git_env
    _diverge(task_id, env.project_root, worktree)
    async with merge_client(
        WebContext(token="test-token", manager=manager, hooks=hooks, task_env=env)
    ) as client:
        status, body = await _put_merge_file(client, task_id, "shared.txt", {})
        assert status == 400
        assert "content" in body["error"]
        status, _body = await _put_merge_file(
            client, task_id, "shared.txt", {"content": 42}
        )
        assert status == 400
        # Path escapes are refused at the shape level (an HTTP `..`
        # segment is normalized away by the URL stack before the route
        # ever sees it — the same direct-call check the W7 read test
        # makes).
        from drcode.server.merge_api import _safe_rel_path

        with pytest.raises(ValueError, match="invalid file path"):
            _safe_rel_path("../escape.txt")
        status, body = await _put_merge_file(
            client, "nonexistent", "shared.txt", {"content": "x"}
        )
        assert status == 404
        # The parked merge rolled back → the worktree mutation gate 409s.
        status, _body = await _post_merge(client, task_id, "abort")
        assert status == 200
        status, body = await _put_merge_file(
            client, task_id, "shared.txt", {"content": "line1\nline2\nline3\n"}
        )
        assert status == 409
        assert "no merge is in progress" in body["error"]


# -- the project-settings surface (S1: GET/PATCH /settings) ---------------------------


def settings_ctx_with(
    manager: TaskManager,
    hooks: WebHooks,
    project_root: Path,
    **extra: Any,
) -> WebContext:
    """A WebContext wired the way ``run_serve`` wires the settings
    infrastructure: the live settings object + the atomic store over the
    project root."""
    store = ProjectSettingsStore(project_root)
    return WebContext(
        token="test-token",
        manager=manager,
        hooks=hooks,
        settings=store.load(),
        settings_store=store,
        **extra,
    )


@asynccontextmanager
async def settings_client(ctx: WebContext) -> AsyncGenerator[TestClient, None]:
    server = TestServer(make_app(ctx))
    client = TestClient(server)
    await client.start_server()
    yield client
    await client.close()


def seed_settings(project_root: Path, **fields: Any) -> ProjectSettings:
    """Write the given fields into the project's settings.json (the
    hand-edited-file path the store's load() reads)."""
    store = ProjectSettingsStore(project_root)
    settings = store.load()
    for key, value in fields.items():
        setattr(settings, key, value)
    store.save(settings)
    return settings


async def test_get_settings_masks_both_secrets(
    manager: TaskManager, hooks: WebHooks, project_root: Path
) -> None:
    seed_settings(project_root, github_token="gh-secret", voice_api_key="voice-secret")
    ctx = settings_ctx_with(manager, hooks, project_root)
    async with settings_client(ctx) as client:
        resp = await client.get("/settings", headers=auth_headers())
        assert resp.status == 200
        payload = await resp.json()
    assert payload["github_token"] == "***"
    assert payload["voice_api_key"] == "***"
    # The rest of the dump is untouched and complete (spot checks across
    # the dialog groups the surface covers).
    assert payload["task_isolation"] == "off"
    assert payload["github_enabled"] is False
    assert payload["notifications_enabled"] is False
    assert "git_policy" in payload and "tester" in payload["git_policy"]


async def test_get_settings_empty_secret_stays_empty(
    manager: TaskManager, hooks: WebHooks, project_root: Path
) -> None:
    ctx = settings_ctx_with(manager, hooks, project_root)
    async with settings_client(ctx) as client:
        payload = await (await client.get("/settings", headers=auth_headers())).json()
    assert payload["github_token"] == ""
    assert payload["voice_api_key"] == ""


def _seed_mcp_descriptor(project_root: Path, port: int = 8765) -> None:
    """Write a plausible `.drcode/mcp.json` (the shape the live server
    lifecycle publishes; the token content is irrelevant here)."""
    (project_root / ".drcode" / "mcp.json").write_text(
        json.dumps(
            {
                "port": port,
                "token": "a" * 64,
                "pid": 4711,
                "started_at": "2026-12-16T12:00:00+00:00",
            }
        )
    )


async def test_get_statusbar_reports_all_indicators(
    manager: TaskManager, hooks: WebHooks, project_root: Path
) -> None:
    """GET /statusbar — the one-row projection: the toggles come from
    the live ProjectSettings, the MCP address from the `.drcode/mcp.json`
    descriptor (host:port only, never the token) and the GitHub time
    from the sync-state sidecar."""
    seed_settings(
        project_root,
        github_enabled=True,
        mcp_enabled=True,
        notifications_enabled=True,
        voice_api_url="http://gateway/v1",
        voice_tts_completed=True,
    )
    _seed_mcp_descriptor(project_root)
    (project_root / ".drcode" / "github_state.json").write_text(
        json.dumps(
            {
                "last_sync": "2026-12-16T12:34:00+00:00",
                "imported": {"7": "t-ab12"},
            }
        )
    )
    ctx = settings_ctx_with(manager, hooks, project_root)
    async with settings_client(ctx) as client:
        resp = await client.get("/statusbar", headers=auth_headers())
        assert resp.status == 200
        payload = await resp.json()
    assert payload["tts"] == {"on": True}
    assert payload["notifications"] == {"on": True}
    assert payload["github"] == {
        "on": True,
        "last_sync": "2026-12-16T12:34:00+00:00",
    }
    assert payload["mcp"] == {"on": True, "addr": "127.0.0.1:8765"}


async def test_get_statusbar_defaults_off_and_hides_absent_parts(
    manager: TaskManager, hooks: WebHooks, project_root: Path
) -> None:
    """The default project: every indicator off, no sync time, no MCP
    address — even a STALE descriptor on disk publishes nothing while
    the setting is off (and the token never leaves the file anyway).
    TTS needs the audio endpoint AND an enabled announcement: a url
    alone announces nothing."""
    seed_settings(project_root, voice_api_url="http://gateway/v1")
    _seed_mcp_descriptor(project_root)
    ctx = settings_ctx_with(manager, hooks, project_root)
    async with settings_client(ctx) as client:
        payload = await (await client.get("/statusbar", headers=auth_headers())).json()
    assert payload["tts"] == {"on": False}
    assert payload["notifications"] == {"on": False}
    assert payload["github"] == {"on": False, "last_sync": None}
    assert payload["mcp"] == {"on": False, "addr": None}


async def test_get_statusbar_without_infrastructure_is_501(
    manager: TaskManager, hooks: WebHooks
) -> None:
    """The bare-shell refusal, same as the /settings surface."""
    async with settings_client(
        WebContext(token="test-token", manager=manager, hooks=hooks)
    ) as client:
        resp = await client.get("/statusbar", headers=auth_headers())
        assert resp.status == 501


async def test_patch_single_field_preserves_the_others(
    manager: TaskManager, hooks: WebHooks, project_root: Path
) -> None:
    seed_settings(
        project_root,
        task_isolation=TaskIsolation.WORKTREE,
        parallel_tasks=2,
        github_repo="owner/repo",
    )
    ctx = settings_ctx_with(manager, hooks, project_root)
    async with settings_client(ctx) as client:
        resp = await client.patch(
            "/settings",
            headers=auth_headers(),
            json={"parallel_tasks": 3},
        )
        assert resp.status == 200
        payload = await resp.json()
        # The patched field applied…
        assert payload["parallel_tasks"] == 3
        # …every other field kept its stored value.
        assert payload["task_isolation"] == "worktree"
        assert payload["github_repo"] == "owner/repo"
    # And the file itself carries the merge, not a fresh defaults dump.
    on_disk = json.loads((project_root / ".drcode" / "settings.json").read_text())
    assert on_disk["parallel_tasks"] == 3
    assert on_disk["task_isolation"] == "worktree"


async def test_patch_secret_round_trip(
    manager: TaskManager, hooks: WebHooks, project_root: Path
) -> None:
    """The GET→PATCH echo contract: the mask sentinel is ignored (does
    not clobber the secret), an explicit value is written, an explicit
    empty string clears it."""
    seed_settings(project_root, github_token="gh-secret")
    ctx = settings_ctx_with(manager, hooks, project_root)
    async with settings_client(ctx) as client:
        # The masked echo rides along a real edit — the secret survives.
        resp = await client.patch(
            "/settings",
            headers=auth_headers(),
            json={"github_token": "***", "github_enabled": True},
        )
        assert resp.status == 200
        assert (await resp.json())["github_token"] == "***"
        on_disk = json.loads((project_root / ".drcode" / "settings.json").read_text())
        assert on_disk["github_token"] == "gh-secret"
        assert on_disk["github_enabled"] is True
        # An explicit new value IS written.
        resp = await client.patch(
            "/settings", headers=auth_headers(), json={"github_token": "new-tok"}
        )
        assert resp.status == 200
        on_disk = json.loads((project_root / ".drcode" / "settings.json").read_text())
        assert on_disk["github_token"] == "new-tok"
        # An explicit empty string is a deliberate clear, also written.
        resp = await client.patch(
            "/settings", headers=auth_headers(), json={"github_token": ""}
        )
        assert resp.status == 200
        on_disk = json.loads((project_root / ".drcode" / "settings.json").read_text())
        assert on_disk["github_token"] == ""


async def test_patch_updates_the_live_object_in_place(
    manager: TaskManager, hooks: WebHooks, project_root: Path
) -> None:
    """The pipeline holds the very instance the PATCH mutates (the
    TaskEnvironment discipline of copy_task_settings), including a
    partial nested git_policy merge."""
    ctx = settings_ctx_with(manager, hooks, project_root)
    live = ctx.settings
    assert live is not None
    seed_settings(project_root, max_dev_rounds=3, github_repo="owner/repo")
    # Re-load the live object over the seeded file (the run_serve order:
    # the store is read once at startup).
    store = ProjectSettingsStore(project_root)
    ctx.settings = store.load()
    live = ctx.settings
    async with settings_client(ctx) as client:
        resp = await client.patch(
            "/settings",
            headers=auth_headers(),
            json={"git_policy": {"tester": "push"}, "max_dev_rounds": 5},
        )
        assert resp.status == 200
    assert ctx.settings is live  # the pipeline's reference still holds
    assert live.max_dev_rounds == 5
    assert live.github_repo == "owner/repo"  # untouched by the patch
    assert live.git_policy.tester is GitPolicy.PUSH
    assert live.git_policy.research is GitPolicy.LOCAL  # partial, not reset


async def test_patch_unknown_field_is_400(
    manager: TaskManager, hooks: WebHooks, project_root: Path
) -> None:
    ctx = settings_ctx_with(manager, hooks, project_root)
    async with settings_client(ctx) as client:
        resp = await client.patch(
            "/settings", headers=auth_headers(), json={"paralel_tasks": 3}
        )
        assert resp.status == 400
        body = await resp.json()
        assert "paralel_tasks" in body["error"]
    # Nothing was written.
    assert not (project_root / ".drcode" / "settings.json").exists()


async def test_patch_invalid_value_is_400_and_writes_nothing(
    manager: TaskManager, hooks: WebHooks, project_root: Path
) -> None:
    seed_settings(project_root, github_repo="owner/repo")
    ctx = settings_ctx_with(manager, hooks, project_root)
    async with settings_client(ctx) as client:
        resp = await client.patch(
            "/settings", headers=auth_headers(), json={"task_isolation": "nope"}
        )
        assert resp.status == 400
        assert "task_isolation" in (await resp.json())["error"]
    on_disk = json.loads((project_root / ".drcode" / "settings.json").read_text())
    assert on_disk["github_repo"] == "owner/repo"


async def test_patch_broadcasts_settings_changed(
    manager: TaskManager, hooks: WebHooks, project_root: Path
) -> None:
    hub = blocks.StreamHub()
    ctx = settings_ctx_with(manager, hooks, project_root, stream_hub=hub)
    async with settings_client(ctx) as client:
        ws = await client.ws_connect("/ws", params={"token": "test-token"})
        try:
            resp = await client.patch(
                "/settings",
                headers=auth_headers(),
                json={"notifications_enabled": True},
            )
            assert resp.status == 200
            frame = await asyncio.wait_for(ws.receive_json(), timeout=5)
        finally:
            await ws.close()
    assert frame["event"] == "settings_changed"
    assert frame["origin"] == "rest"
    # The frame carries the fresh masked dump — a second client
    # re-renders without a follow-up GET.
    assert frame["settings"]["notifications_enabled"] is True
    # …and the status-bar projection: the patched toggle is already on.
    assert frame["statusbar"]["notifications"] == {"on": True}


async def test_settings_without_infrastructure_is_501(
    manager: TaskManager, hooks: WebHooks
) -> None:
    """A bare WebContext (no settings store wired) refuses the surface
    instead of pretending it works."""
    async with settings_client(
        WebContext(token="test-token", manager=manager, hooks=hooks)
    ) as client:
        resp = await client.get("/settings", headers=auth_headers())
        assert resp.status == 501
        resp = await client.patch(
            "/settings", headers=auth_headers(), json={"keep_awake": False}
        )
        assert resp.status == 501


# -- the project model settings (S2: GET|PUT /settings/models) ------------------------


def project_config(project_root: Path) -> dict[str, Any]:
    """The raw `.drcode/drcode.json` (the file the model slots live in)."""
    path = project_root / ".drcode" / "drcode.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text())


async def test_models_get_initial_state_is_all_unset(
    manager: TaskManager, hooks: WebHooks, project_root: Path
) -> None:
    ctx = settings_ctx_with(manager, hooks, project_root)
    async with settings_client(ctx) as client:
        resp = await client.get("/settings/models", headers=auth_headers())
        assert resp.status == 200
        payload = await resp.json()
    # Every role present, every slot null (= user default), no customs,
    # no overrides — the full tri-state projection.
    assert set(payload["slots"]) == {
        "coding",
        "research",
        "tester",
        "compaction",
        "resolver",
        "subagent",
    }
    assert all(slot is None for slot in payload["slots"].values())
    assert payload["customs"] == {}
    assert payload["role_max_tokens"] == {}
    assert payload["role_request_timeout"] == {}
    assert payload["role_reasoning_effort"] == {}
    assert payload["split_giant_prompt"] is False


async def test_models_put_round_trip_slot_custom_custom_active(
    manager: TaskManager, hooks: WebHooks, project_root: Path
) -> None:
    """The tri-state cycle of one role through PUT: a named catalog
    slot → a custom model (stored AND activated) → back to a named
    slot → re-activation of the saved custom model — each step landing
    in `.drcode/drcode.json` exactly as the TUI dialog's Apply would."""
    ctx = settings_ctx_with(manager, hooks, project_root)
    async with settings_client(ctx) as client:
        # 1. A named catalog slot.
        resp = await client.put(
            "/settings/models",
            headers=auth_headers(),
            json={"slots": {"coding": {"provider": "acme", "model": "big-1"}}},
        )
        assert resp.status == 200
        assert (await resp.json())["slots"]["coding"] == {
            "provider": "acme",
            "model": "big-1",
        }
        assert project_config(project_root)["models"] == {"coding": "acme/big-1"}
        # 2. A custom model: the entry is stored and the slot flips to
        # "custom" in one apply (the set_project_custom_model semantics).
        resp = await client.put(
            "/settings/models",
            headers=auth_headers(),
            json={
                "customs": {
                    "coding": {
                        "model": "local-7b",
                        "base_url": "http://localhost:8080/v1",
                        "api_key": "sk-real-secret",
                        "max_context_tokens": 131072,
                    }
                }
            },
        )
        assert resp.status == 200
        assert (await resp.json())["slots"]["coding"] == "custom"
        disk = project_config(project_root)
        assert disk["models"]["coding"] == "custom"
        assert disk["custom_models"]["coding"]["model"] == "local-7b"
        # 3. Back to a named slot — the custom entry survives untouched.
        resp = await client.put(
            "/settings/models",
            headers=auth_headers(),
            json={"slots": {"coding": "acme/small-2"}},
        )
        assert resp.status == 200
        disk = project_config(project_root)
        assert disk["models"]["coding"] == "acme/small-2"
        assert disk["custom_models"]["coding"]["model"] == "local-7b"
        # 4. Custom-active: only the slot flips back ("custom"), no
        # re-entry of the connection details.
        resp = await client.put(
            "/settings/models",
            headers=auth_headers(),
            json={"slots": {"coding": "custom"}},
        )
        assert resp.status == 200
        disk = project_config(project_root)
        assert disk["models"]["coding"] == "custom"
        assert disk["custom_models"]["coding"]["model"] == "local-7b"


async def test_models_put_clear_slot_restores_user_default(
    manager: TaskManager, hooks: WebHooks, project_root: Path
) -> None:
    ctx = settings_ctx_with(manager, hooks, project_root)
    async with settings_client(ctx) as client:
        resp = await client.put(
            "/settings/models",
            headers=auth_headers(),
            json={"slots": {"tester": {"provider": "acme", "model": "t-1"}}},
        )
        assert resp.status == 200
        assert project_config(project_root)["models"]["tester"] == "acme/t-1"
        # null clears the project override…
        resp = await client.put(
            "/settings/models", headers=auth_headers(), json={"slots": {"tester": None}}
        )
        assert resp.status == 200
        # …and the "no non-null slots → drop the key" invariant holds.
        assert "models" not in project_config(project_root)


async def test_models_put_role_fields_survive_a_slot_only_put(
    manager: TaskManager, hooks: WebHooks, project_root: Path
) -> None:
    """The override fields are ordinary ProjectSettings fields: a PUT
    that does not carry them (a slot-only edit) must leave them alone;
    a PUT that DOES carry a map replaces it wholesale (the dialog's
    re-derivation semantics — a role missing from the map drops its
    override = inherit again)."""
    seed_settings(
        project_root,
        role_max_tokens={"tester": 16384, "coding": 8192},
        role_reasoning_effort={"coding": "high"},
        compaction_split_giant_prompt=True,
    )
    ctx = settings_ctx_with(manager, hooks, project_root)
    async with settings_client(ctx) as client:
        resp = await client.put(
            "/settings/models",
            headers=auth_headers(),
            json={"slots": {"coding": {"provider": "acme", "model": "big-1"}}},
        )
        assert resp.status == 200
        payload = await resp.json()
        assert payload["role_max_tokens"] == {"tester": 16384, "coding": 8192}
        assert payload["role_reasoning_effort"] == {"coding": "high"}
        assert payload["split_giant_prompt"] is True
        on_disk = json.loads((project_root / ".drcode" / "settings.json").read_text())
        assert on_disk["role_max_tokens"] == {"tester": 16384, "coding": 8192}
        # A map present in the body REPLACES the stored one wholesale.
        resp = await client.put(
            "/settings/models",
            headers=auth_headers(),
            json={"role_max_tokens": {"tester": 32768}},
        )
        assert resp.status == 200
        payload = await resp.json()
        assert payload["role_max_tokens"] == {"tester": 32768}
        assert payload["role_request_timeout"] == {}
        on_disk = json.loads((project_root / ".drcode" / "settings.json").read_text())
        assert on_disk["role_max_tokens"] == {"tester": 32768}
        assert on_disk["compaction_split_giant_prompt"] is True


async def test_models_put_role_fields_apply_live_and_round_trip(
    manager: TaskManager, hooks: WebHooks, project_root: Path
) -> None:
    """The full role-field PUT: tokens, compaction timeout, efforts and
    the split flag land in the LIVE settings object and persist; the
    GET dump echoes them back."""
    ctx = settings_ctx_with(manager, hooks, project_root)
    live = ctx.settings
    assert live is not None
    async with settings_client(ctx) as client:
        resp = await client.put(
            "/settings/models",
            headers=auth_headers(),
            json={
                "role_max_tokens": {"tester": 16384},
                "role_request_timeout": {"compaction": 900},
                "role_reasoning_effort": {"coding": "off", "tester": "low"},
                "split_giant_prompt": True,
            },
        )
        assert resp.status == 200
        payload = await resp.json()
        assert payload["role_max_tokens"] == {"tester": 16384}
        assert payload["role_request_timeout"] == {"compaction": 900}
        assert payload["role_reasoning_effort"] == {"coding": "off", "tester": "low"}
        assert payload["split_giant_prompt"] is True
    assert live.role_max_tokens == {"tester": 16384}
    assert live.role_request_timeout == {"compaction": 900}
    assert live.role_reasoning_effort == {"coding": "off", "tester": "low"}
    assert live.compaction_split_giant_prompt is True
    on_disk = json.loads((project_root / ".drcode" / "settings.json").read_text())
    assert on_disk["role_request_timeout"] == {"compaction": 900}


async def test_models_custom_api_key_mask_round_trip(
    manager: TaskManager, hooks: WebHooks, project_root: Path
) -> None:
    """The custom entry's api_key follows the settings-secret sentinel
    discipline: masked on GET, the mask ignored on PUT, an explicit
    value written, an explicit empty string a clear."""
    ctx = settings_ctx_with(manager, hooks, project_root)
    async with settings_client(ctx) as client:
        resp = await client.put(
            "/settings/models",
            headers=auth_headers(),
            json={
                "customs": {
                    "tester": {
                        "model": "local-t",
                        "base_url": "http://localhost:8080/v1",
                        "api_key": "sk-stored",
                    }
                }
            },
        )
        assert resp.status == 200
        assert (await resp.json())["customs"]["tester"]["api_key"] == "***"
        # The masked echo does not clobber the key…
        resp = await client.put(
            "/settings/models",
            headers=auth_headers(),
            json={
                "customs": {
                    "tester": {
                        "model": "local-t2",
                        "base_url": "http://localhost:8080/v1",
                        "api_key": "***",
                    }
                }
            },
        )
        assert resp.status == 200
        on_disk = project_config(project_root)
        assert on_disk["custom_models"]["tester"]["api_key"] == "sk-stored"
        assert on_disk["custom_models"]["tester"]["model"] == "local-t2"
        # …an explicit new value IS written, an empty string IS a clear.
        resp = await client.put(
            "/settings/models",
            headers=auth_headers(),
            json={
                "customs": {
                    "tester": {
                        "model": "local-t2",
                        "base_url": "http://localhost:8080/v1",
                        "api_key": "sk-new",
                    }
                }
            },
        )
        assert resp.status == 200
        assert (
            project_config(project_root)["custom_models"]["tester"]["api_key"]
            == "sk-new"
        )
        resp = await client.put(
            "/settings/models",
            headers=auth_headers(),
            json={
                "customs": {
                    "tester": {
                        "model": "local-t2",
                        "base_url": "http://localhost:8080/v1",
                        "api_key": "",
                    }
                }
            },
        )
        assert resp.status == 200
        assert project_config(project_root)["custom_models"]["tester"]["api_key"] == ""


async def test_models_put_invalid_body_is_400_and_writes_nothing(
    manager: TaskManager, hooks: WebHooks, project_root: Path
) -> None:
    ctx = settings_ctx_with(manager, hooks, project_root)
    bad_bodies: list[dict[str, Any]] = [
        {"unknown_key": True},
        {"slots": {"not-a-role": "acme/m"}},
        {"slots": {"coding": "no-slash"}},
        {"slots": {"coding": {"provider": "", "model": "m"}}},
        {"slots": {"coding": 42}},
        {"customs": {"coding": {"model": "m"}}},  # base_url missing
        {"role_max_tokens": {"coding": 0}},
        {"role_max_tokens": {"coding": True}},
        {"role_max_tokens": {"coding": "16384"}},
        {"role_request_timeout": {"tester": 900}},  # compaction only
        {"role_reasoning_effort": {"coding": "maximum"}},
        {"split_giant_prompt": "yes"},
    ]
    async with settings_client(ctx) as client:
        for body in bad_bodies:
            resp = await client.put(
                "/settings/models", headers=auth_headers(), json=body
            )
            assert resp.status == 400, body
    # Nothing was written by any of the refused bodies.
    assert not (project_root / ".drcode" / "drcode.json").exists()
    assert not (project_root / ".drcode" / "settings.json").exists()


async def test_models_put_broadcasts_settings_changed(
    manager: TaskManager, hooks: WebHooks, project_root: Path
) -> None:
    hub = blocks.StreamHub()
    ctx = settings_ctx_with(manager, hooks, project_root, stream_hub=hub)
    async with settings_client(ctx) as client:
        ws = await client.ws_connect("/ws", params={"token": "test-token"})
        try:
            resp = await client.put(
                "/settings/models",
                headers=auth_headers(),
                json={
                    "slots": {"coding": {"provider": "acme", "model": "big-1"}},
                    "role_max_tokens": {"tester": 16384},
                },
            )
            assert resp.status == 200
            frame = await asyncio.wait_for(ws.receive_json(), timeout=5)
        finally:
            await ws.close()
    assert frame["event"] == "settings_changed"
    assert frame["origin"] == "rest"
    # Both projections ride along: the masked settings dump (the role
    # override fields live there) and the models projection (the slots).
    assert frame["settings"]["role_max_tokens"] == {"tester": 16384}
    assert frame["models"]["slots"]["coding"] == {"provider": "acme", "model": "big-1"}
    # …and the status-bar projection rides the same frame.
    assert frame["statusbar"]["tts"] == {"on": False}


async def test_models_without_infrastructure_is_501(
    manager: TaskManager, hooks: WebHooks
) -> None:
    """A bare WebContext (no settings store wired) refuses the models
    surface like the /settings one."""
    async with settings_client(
        WebContext(token="test-token", manager=manager, hooks=hooks)
    ) as client:
        resp = await client.get("/settings/models", headers=auth_headers())
        assert resp.status == 501
        resp = await client.put(
            "/settings/models",
            headers=auth_headers(),
            json={"slots": {"coding": None}},
        )
        assert resp.status == 501


# -- the goals registry (S3: GET|POST /goals, PATCH /goals/{id}) ----------------------


async def test_goal_lifecycle_create_edit_reparent_archive(
    client: TestClient, manager: TaskManager
) -> None:
    """The full lifecycle on tmp stores: create → edit → reparent →
    archive — exactly the GoalScreen's N / E / M / A path over REST."""
    # create: a parent, then a sub-goal with type + notes.
    resp = await client.post(
        "/goals", headers=auth_headers(), json={"title": "Web client"}
    )
    assert resp.status == 201
    parent = await resp.json()
    resp = await client.post(
        "/goals",
        headers=auth_headers(),
        json={
            "title": "  Settings surface  ",
            "description": "REST for settings",
            "notes": "detailed notes",
            "type": "GOAL",
            "parent_id": parent["id"],
        },
    )
    assert resp.status == 201
    child = await resp.json()
    assert child["title"] == "Settings surface"
    assert child["type"] == "goal"
    assert child["notes"] == "detailed notes"
    assert child["parent_id"] == parent["id"]
    stored = manager.goals.get(child["id"])
    assert stored.status is GoalStatus.ACTIVE
    assert stored.description == "REST for settings"

    # edit: description/notes/title/type through the store.
    resp = await client.patch(
        f"/goals/{child['id']}",
        headers=auth_headers(),
        json={"description": "updated", "type": "milestone"},
    )
    assert resp.status == 200
    edited = await resp.json()
    assert edited["description"] == "updated"
    assert edited["type"] == "milestone"
    assert manager.goals.get(child["id"]).type is GoalType.MILESTONE

    # reparent: under a second top-level goal, then back to top-level.
    resp = await client.post(
        "/goals", headers=auth_headers(), json={"title": "Other root"}
    )
    other = await resp.json()
    resp = await client.patch(
        f"/goals/{child['id']}",
        headers=auth_headers(),
        json={"parent_id": other["id"]},
    )
    assert resp.status == 200
    assert manager.goals.get(child["id"]).parent_id == other["id"]
    resp = await client.patch(
        f"/goals/{child['id']}",
        headers=auth_headers(),
        json={"parent_id": None},
    )
    assert resp.status == 200
    assert manager.goals.get(child["id"]).parent_id is None

    # archive: the only way out — there is no DELETE route at all.
    resp = await client.patch(
        f"/goals/{child['id']}",
        headers=auth_headers(),
        json={"status": "archived"},
    )
    assert resp.status == 200
    assert manager.goals.get(child["id"]).status is GoalStatus.ARCHIVED
    resp = await client.delete(f"/goals/{child['id']}", headers=auth_headers())
    assert resp.status == 405
    assert child["id"] in manager.goals


async def test_get_goals_returns_display_tree(
    client: TestClient, manager: TaskManager
) -> None:
    """The listing mirrors top_level() + display_children(): display
    order everywhere, children nested, every status present."""
    first = manager.goals.create("first")
    second = manager.goals.create("second")
    nested = manager.goals.create("nested", parent_id=second.id)
    manager.goals.create("archived-root", parent_id=None)
    manager.goals.update(manager.goals.top_level()[-1].id, status=GoalStatus.ARCHIVED)
    manager.goals.move(second.id, up=True)

    resp = await client.get("/goals", headers=auth_headers())
    assert resp.status == 200
    payload = await resp.json()
    ids = [g["id"] for g in payload["goals"]]
    # move(second, up) put `second` ahead of `first`; the archived root
    # is listed too (the client filters, the transport does not).
    assert ids == [second.id, first.id, payload["goals"][2]["id"]]
    assert payload["goals"][0]["children"] == [
        {**manager.goals.get(nested.id).model_dump(mode="json"), "children": []}
    ]
    assert payload["goals"][2]["status"] == "archived"


async def test_goal_move_nudges_sibling_order(
    client: TestClient, manager: TaskManager
) -> None:
    a = manager.goals.create("a")
    b = manager.goals.create("b")
    resp = await client.patch(
        f"/goals/{b.id}", headers=auth_headers(), json={"move": "up"}
    )
    assert resp.status == 200
    top = [g.id for g in manager.goals.top_level()]
    assert top == [b.id, a.id]
    # Moving past the edge is a no-op, not an error.
    resp = await client.patch(
        f"/goals/{b.id}", headers=auth_headers(), json={"move": "up"}
    )
    assert resp.status == 200
    assert [g.id for g in manager.goals.top_level()] == [b.id, a.id]


async def test_goal_cycle_reparent_refused_400(
    client: TestClient, manager: TaskManager
) -> None:
    parent = manager.goals.create("parent")
    child = manager.goals.create("child", parent_id=parent.id)
    resp = await client.patch(
        f"/goals/{parent.id}",
        headers=auth_headers(),
        json={"parent_id": child.id},
    )
    assert resp.status == 400
    assert "descendant" in (await resp.json())["error"]
    assert manager.goals.get(parent.id).parent_id is None


async def test_goal_validation_errors(client: TestClient, manager: TaskManager) -> None:
    resp = await client.post("/goals", headers=auth_headers(), json={"title": "  "})
    assert resp.status == 400
    resp = await client.post(
        "/goals", headers=auth_headers(), json={"title": "x", "type": "nope"}
    )
    assert resp.status == 400
    resp = await client.post(
        "/goals", headers=auth_headers(), json={"title": "x", "parent_id": "ghost"}
    )
    assert resp.status == 400
    resp = await client.post(
        "/goals", headers=auth_headers(), json={"title": "x", "typo": 1}
    )
    assert resp.status == 400
    resp = await client.patch(
        "/goals/ghost", headers=auth_headers(), json={"notes": "x"}
    )
    assert resp.status == 404
    assert "unknown goal id" in (await resp.json())["error"]
    goal = manager.goals.create("real")
    resp = await client.patch(
        f"/goals/{goal.id}", headers=auth_headers(), json={"status": "nope"}
    )
    assert resp.status == 400
    resp = await client.patch(
        f"/goals/{goal.id}", headers=auth_headers(), json={"move": "sideways"}
    )
    assert resp.status == 400
    resp = await client.patch(
        f"/goals/{goal.id}",
        headers=auth_headers(),
        json={"move": "up", "parent_id": None},
    )
    assert resp.status == 400
    # Nothing above mutated the registry.
    assert len(manager.goals.goals) == 1


async def test_goal_mutations_broadcast_goals_changed(
    client: TestClient, manager: TaskManager
) -> None:
    hub = blocks.StreamHub()
    ctx = WebContext(
        token="test-token", manager=manager, hooks=WebHooks(), stream_hub=hub
    )
    server = TestServer(make_app(ctx))
    async with TestClient(server) as local:
        ws = await local.ws_connect("/ws", params={"token": "test-token"})
        try:
            resp = await local.post(
                "/goals", headers=auth_headers(), json={"title": "streamed"}
            )
            assert resp.status == 201
            frame = await asyncio.wait_for(ws.receive_json(), timeout=5)
            assert frame["event"] == "goals_changed"
            assert frame["origin"] == "rest"
            # The fresh tree rides along (one node so far).
            assert [g["title"] for g in frame["goals"]] == ["streamed"]
            # A refused mutation broadcasts nothing.
            resp = await local.post(
                "/goals", headers=auth_headers(), json={"title": "  "}
            )
            assert resp.status == 400
        finally:
            await ws.close()


# -- the principles registry (S3: GET /principles, PATCH /principles/{id}) ------------


async def test_principles_listing_includes_deprecated_by_default(
    client: TestClient, manager: TaskManager
) -> None:
    """The management listing shows retired principles too (a web
    client must see one to restore it); the param narrows to the rules
    in force."""
    kept = manager.principles.create("kept")
    retired = manager.principles.create("retired")
    manager.principles.update_status(retired.id, PrincipleStatus.DEPRECATED)

    resp = await client.get("/principles", headers=auth_headers())
    assert resp.status == 200
    payload = await resp.json()
    # Creation order, deprecated included, full dumps.
    assert [p["id"] for p in payload["principles"]] == [kept.id, retired.id]
    assert payload["principles"][1]["status"] == "deprecated"
    resp = await client.get(
        "/principles",
        headers=auth_headers(),
        params={"include_deprecated": "false"},
    )
    payload = await resp.json()
    assert [p["id"] for p in payload["principles"]] == [kept.id]


async def test_principle_body_and_status_edit(
    client: TestClient, manager: TaskManager, project_root: Path
) -> None:
    """The body edit goes through the tracked file, the status move
    through the gitignored sidecar only — the same split the TUI's
    principles screen performs (the save button / the status buttons)."""
    principle = manager.principles.create("parametrize", body="old body")
    resp = await client.patch(
        f"/principles/{principle.id}",
        headers=auth_headers(),
        json={"body": "new body", "status": "ACCEPTED"},
    )
    assert resp.status == 200
    payload = await resp.json()
    assert payload["body"] == "new body"
    assert payload["status"] == "accepted"
    stored = manager.principles.get(principle.id)
    assert stored.body == "new body"
    assert stored.status is PrincipleStatus.ACCEPTED
    # The tracked main file carries the content, the sidecar the status.
    main = json.loads(
        (project_root / ".drcode" / "architecture" / f"{principle.id}.json").read_text()
    )
    assert main["body"] == "new body"
    assert "status" not in main
    sidecar = json.loads(
        (
            project_root / ".drcode" / "architecture" / f"{principle.id}.state.json"
        ).read_text()
    )
    assert sidecar["status"] == "accepted"
    # A title edit works too.
    resp = await client.patch(
        f"/principles/{principle.id}",
        headers=auth_headers(),
        json={"title": "renamed"},
    )
    assert resp.status == 200
    assert manager.principles.get(principle.id).title == "renamed"


async def test_principle_validation_errors(
    client: TestClient, manager: TaskManager
) -> None:
    principle = manager.principles.create("real")
    resp = await client.patch(
        "/principles/ghost", headers=auth_headers(), json={"body": "x"}
    )
    assert resp.status == 404
    assert "unknown principle id" in (await resp.json())["error"]
    resp = await client.patch(
        f"/principles/{principle.id}",
        headers=auth_headers(),
        json={"status": "deleted"},
    )
    assert resp.status == 400
    assert "expected one of" in (await resp.json())["error"]
    resp = await client.patch(
        f"/principles/{principle.id}", headers=auth_headers(), json={"typo": 1}
    )
    assert resp.status == 400
    resp = await client.patch(
        f"/principles/{principle.id}", headers=auth_headers(), json={"body": 42}
    )
    assert resp.status == 400
    assert manager.principles.get(principle.id).body == ""


async def test_principle_mutation_broadcasts_principles_changed(
    client: TestClient, manager: TaskManager
) -> None:
    hub = blocks.StreamHub()
    ctx = WebContext(
        token="test-token", manager=manager, hooks=WebHooks(), stream_hub=hub
    )
    server = TestServer(make_app(ctx))
    async with TestClient(server) as local:
        ws = await local.ws_connect("/ws", params={"token": "test-token"})
        try:
            resp = await local.patch(
                f"/principles/{manager.principles.create('p').id}",
                headers=auth_headers(),
                json={"status": "accepted"},
            )
            assert resp.status == 200
            frame = await asyncio.wait_for(ws.receive_json(), timeout=5)
        finally:
            await ws.close()
    assert frame["event"] == "principles_changed"
    assert frame["origin"] == "rest"
    # The fresh listing rides along.
    assert [p["status"] for p in frame["principles"]] == ["accepted"]


# -- the clarification structure in the header + the WS frame ---------------------


async def test_task_header_carries_clarification_structure(
    client: TestClient, manager: TaskManager
) -> None:
    """GET /tasks/{id}/header carries the pending clarification package
    STRUCTURALLY (question / options / agent_proposals / multiple per
    item — the webui's interactive answer block renders it instead of a
    needs-input chip); a task without a pending package carries null."""
    from drcode.models import Clarification, ClarificationItem

    pending = manager.create("Ask me", "body")
    pending.clarification = Clarification(
        questions=[
            ClarificationItem(
                question="Which store?",
                options=["redis", "sqlite"],
                agent_proposals=["postgres"],
                multiple=False,
            ),
            ClarificationItem(
                question="Which extras?",
                options=["metrics"],
                multiple=True,
            ),
        ]
    )
    plain = manager.create("No questions", "body")

    resp = await client.get(f"/tasks/{pending.id}/header", headers=auth_headers())
    assert resp.status == 200
    payload = await resp.json()
    assert payload["clarification"] == {
        "questions": [
            {
                "question": "Which store?",
                "options": ["redis", "sqlite"],
                "agent_proposals": ["postgres"],
                "multiple": False,
            },
            {
                "question": "Which extras?",
                "options": ["metrics"],
                "agent_proposals": [],
                "multiple": True,
            },
        ]
    }
    resp = await client.get(f"/tasks/{plain.id}/header", headers=auth_headers())
    assert resp.status == 200
    assert (await resp.json())["clarification"] is None


async def test_clarification_jsonl_event_translates_to_ws_frame() -> None:
    """The pipeline shell's JSONL ``clarification`` event (the task-stamped
    structured dump of ``_write_clarification``) translates into the
    ``clarification`` WS frame — a subscribed client receives the package
    without any REST polling; a broken payload degrades (observe never
    raises)."""
    hub = blocks.StreamHub()
    sub = hub.subscribe()
    hub.observe(
        {
            "type": "clarification",
            "task_id": "t1",
            "clarification": {
                "questions": [{"question": "Q?", "options": ["a"], "multiple": False}]
            },
        }
    )
    frame = await asyncio.wait_for(sub.queue.get(), timeout=5)
    assert frame == {
        "event": "clarification",
        "task": "t1",
        "clarification": {
            "questions": [{"question": "Q?", "options": ["a"], "multiple": False}]
        },
    }
    # A malformed event (missing fields) is dropped, never raised.
    hub.observe({"type": "clarification"})
    assert sub.queue.empty()


# -- task-archive full-text search (GET /tasks/search) -----------------------------


async def test_tasks_search_finds_task_by_title_word(
    client: TestClient, manager: TaskManager
) -> None:
    """GET /tasks/search?q= delegates to task_search (the TUI Ctrl-F
    engine): a title word finds the task, with the full TUI row payload
    (id, [status/kind], markers, date, first prompt, snippet)."""
    manager.create("Alpha cache layer", "rewrite the eviction policy")
    manager.create("Beta router", "unrelated body")
    resp = await client.get(
        "/tasks/search", params={"q": "alpha"}, headers=auth_headers()
    )
    assert resp.status == 200
    data = await resp.json()
    assert data["total"] == 1
    (hit,) = data["hits"]
    assert hit["title"] == "Alpha cache layer"
    assert hit["status"] == TaskStatus.QUEUED.value
    assert hit["kind"] == TaskKind.FEATURE.value
    assert hit["first_prompt"] == "rewrite the eviction policy"
    # the snippet points at the matched field (the title — no provenance
    # prefix for the plain title/prompt matches)
    assert "Alpha" in hit["snippet"]


async def test_tasks_search_finds_task_by_prompt_body_word(
    client: TestClient, manager: TaskManager
) -> None:
    """A word from the task's prompt BODY finds it even when the title
    does not mention it (the deliverable's second verification case)."""
    manager.create("Router revamp", "migrate the session store to redis")
    manager.create("Unrelated", "nothing to see here")
    resp = await client.get(
        "/tasks/search", params={"q": "redis"}, headers=auth_headers()
    )
    assert resp.status == 200
    data = await resp.json()
    assert [h["title"] for h in data["hits"]] == ["Router revamp"]


async def test_tasks_search_empty_q_is_400(client: TestClient) -> None:
    """The task_search contract: at least one non-empty keyword — an
    empty/whitespace/missing q is a 400, not an empty 200."""
    for params in ({}, {"q": ""}, {"q": "   "}):
        resp = await client.get("/tasks/search", params=params, headers=auth_headers())
        assert resp.status == 400, params
        body = await resp.json()
        assert "keyword" in body["error"]


async def test_tasks_search_status_and_kind_filters(
    client: TestClient, manager: TaskManager
) -> None:
    """?status=/?kind= narrow the search (the web dialog's selects);
    an unknown value is a 400 like everywhere else on this server."""
    queued = manager.create("Alpha cache", "body one")
    done = manager.create("Alpha router", "body two")
    done.status = TaskStatus.COMPLETED
    manager.storage.save(done)
    resp = await client.get(
        "/tasks/search",
        params={"q": "alpha", "status": "completed"},
        headers=auth_headers(),
    )
    assert resp.status == 200
    data = await resp.json()
    assert [h["id"] for h in data["hits"]] == [done.id]

    resp = await client.get(
        "/tasks/search",
        params={"q": "alpha", "status": "completed", "kind": "bug"},
        headers=auth_headers(),
    )
    assert resp.status == 200
    assert (await resp.json())["hits"] == []

    resp = await client.get(
        "/tasks/search",
        params={"q": "alpha", "status": "nonsense"},
        headers=auth_headers(),
    )
    assert resp.status == 400
    assert queued.id  # the queued task is untouched


async def test_tasks_search_limit_caps_the_response(
    client: TestClient, manager: TaskManager
) -> None:
    """?limit= (1…MAX_RESULTS) caps the response; the server may return
    MORE than the web client's 30-row display page — the client keeps
    the cursor. Two matching tasks with ?limit=1 answer exactly one."""
    manager.create("Alpha one", "body")
    manager.create("Alpha two", "body")
    resp = await client.get(
        "/tasks/search", params={"q": "alpha", "limit": "1"}, headers=auth_headers()
    )
    assert resp.status == 200
    data = await resp.json()
    assert len(data["hits"]) == 1
    assert data["total"] == 1

    resp = await client.get(
        "/tasks/search",
        params={"q": "alpha", "limit": "not-a-number"},
        headers=auth_headers(),
    )
    assert resp.status == 400


# -- image attachments over REST ----------------------------------------------


def _png_bytes(size: int = 16) -> bytes:
    """A structurally-shaped PNG payload (magic + filler + IEND): the
    attachment contract validates the MEDIA TYPE, not the pixels."""
    return b"\x89PNG\r\n\x1a\n" + b"\x00" * size + b"IEND"


def _png_b64(size: int = 16) -> str:
    return base64.b64encode(_png_bytes(size)).decode()


async def test_create_with_attachments_rides_first_message(
    client: TestClient, manager: TaskManager, hooks: WebHooks
) -> None:
    """The creation form's staged images (inline base64 on POST /tasks)
    fold into the FIRST message's references — the TUI's _submit_new_form
    order: bytes saved, references attached, THEN the advance scheduled
    (no window where the run consumes the first message unattached)."""
    calls = recorded_calls(hooks)
    resp = await client.post(
        "/tasks",
        headers=auth_headers(),
        json={
            "text": "fix the bug",
            "attachments": [{"filename": "shot.png", "data_base64": _png_b64()}],
        },
    )
    assert resp.status == 201
    body = await resp.json()
    task_id = body["task"]["id"]
    task = manager.get(task_id)
    refs = task.pending_input[0].attachments
    assert len(refs) == 1
    assert refs[0].media_type == "image/png"
    assert refs[0].filename.endswith(".png")
    # The bytes are in the task's attachment directory — where the TUI writes.
    ref = refs[0]
    assert (manager.storage.attachment_root(task_id) / ref.filename).is_file()
    # The advance fires from the same single request (after the fold).
    assert calls == ["advance"]


async def test_create_with_attachment_paths_loads_server_side(
    client: TestClient, manager: TaskManager, tmp_path: Path
) -> None:
    """The pasted-path parity: `attachment_paths` are loaded by the SERVER
    (it owns the filesystem the TUI reads) and fold into the first
    message exactly like the base64 branch."""
    img = tmp_path / "shot.png"
    img.write_bytes(_png_bytes())
    resp = await client.post(
        "/tasks",
        headers=auth_headers(),
        json={"text": "fix", "attachment_paths": [str(img)]},
    )
    assert resp.status == 201
    task_id = (await resp.json())["task"]["id"]
    task = manager.get(task_id)
    refs = task.pending_input[0].attachments
    assert [a.media_type for a in refs] == ["image/png"]
    assert (manager.storage.attachment_root(task_id) / refs[0].filename).is_file()

    # A bad path is a plain 400 and creates nothing.
    resp = await client.post(
        "/tasks",
        headers=auth_headers(),
        json={"text": "fix", "attachment_paths": [str(tmp_path / "nope.png")]},
    )
    assert resp.status == 400


async def test_upload_multipart_refs_ride_next_input(
    client: TestClient, manager: TaskManager
) -> None:
    """The chat flow: multipart upload → references → the references ride
    the NEXT POST /tasks/{id}/input (the TUI's save_staged → send order)."""
    task = manager.create("Chat", "chat body")
    data = aiohttp.FormData()
    data.add_field("files", _png_bytes(), filename="clip.png", content_type="image/png")
    resp = await client.post(
        f"/tasks/{task.id}/attachments", headers=auth_headers(), data=data
    )
    assert resp.status == 201
    refs = (await resp.json())["attachments"]
    assert len(refs) == 1
    assert refs[0]["media_type"] == "image/png"
    assert (manager.storage.attachment_root(task.id) / refs[0]["filename"]).is_file()

    resp = await client.post(
        f"/tasks/{task.id}/input",
        headers=auth_headers(),
        json={"text": "look at this", "attachments": refs},
    )
    assert resp.status == 200
    fresh = manager.get(task.id)
    assert [e.text for e in fresh.pending_input] == ["chat body", "look at this"]
    assert fresh.pending_input[1].attachments[0].filename == refs[0]["filename"]


async def test_upload_target_first_is_fresh_creation_only(
    client: TestClient, manager: TaskManager
) -> None:
    """target=first folds into the task's FIRST message; once the first
    message is consumed (no pending input left to ride) the same request
    is a 409 — the fresh-creation-only contract of the TUI's form."""
    fresh = manager.create("Fresh", "fresh body")
    resp = await client.post(
        f"/tasks/{fresh.id}/attachments",
        headers=auth_headers(),
        json={
            "target": "first",
            "files": [{"filename": "a.png", "data_base64": _png_b64()}],
        },
    )
    assert resp.status == 201
    body = await resp.json()
    stored = manager.get(fresh.id).pending_input[0].attachments
    assert len(stored) == 1
    assert stored[0].media_type == "image/png"
    assert stored[0].filename.endswith(".png")
    assert "task" in body  # the merged summary rides the first-target reply

    consumed = manager.create("Old", "old body")
    consumed.pending_input = []
    manager.storage.save(consumed)
    resp = await client.post(
        f"/tasks/{consumed.id}/attachments",
        headers=auth_headers(),
        json={
            "target": "first",
            "files": [{"filename": "a.png", "data_base64": _png_b64()}],
        },
    )
    assert resp.status == 409
    # Nothing was written behind the refusal.
    consumed_root = manager.storage.attachment_root(consumed.id)
    assert not consumed_root.exists() or not any(consumed_root.iterdir())


async def test_upload_limits_refuse_and_write_nothing(
    client: TestClient, manager: TaskManager
) -> None:
    """The TUI's staging limits over REST: more than 6 per message, an
    image over 5 MB and an unsupported type are all plain 400s — and a
    refused request leaves the attachment directory untouched."""
    task = manager.create("Limited", "body")
    url = f"/tasks/{task.id}/attachments"
    headers = auth_headers()

    too_many = await client.post(
        url,
        headers=headers,
        json={
            "files": [
                {"filename": f"i{n}.png", "data_base64": _png_b64()} for n in range(7)
            ]
        },
    )
    assert too_many.status == 400

    big = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\x00" * (5 * 1024 * 1024)).decode()
    oversized = await client.post(
        url,
        headers=headers,
        json={"files": [{"filename": "big.png", "data_base64": big}]},
    )
    assert oversized.status == 400

    unsupported = await client.post(
        url,
        headers=headers,
        json={"files": [{"filename": "doc.pdf", "data_base64": _png_b64()}]},
    )
    assert unsupported.status == 400

    refused_root = manager.storage.attachment_root(task.id)
    assert not refused_root.exists() or not any(refused_root.iterdir())


async def test_input_attachment_refs_are_validated(
    client: TestClient, manager: TaskManager
) -> None:
    """A fabricated reference (a filename that was never uploaded to THIS
    task, or a traversal attempt) is a 400 — references are never
    accepted blind."""
    task = manager.create("Guarded", "body")
    headers = auth_headers()

    fabricated = await client.post(
        f"/tasks/{task.id}/input",
        headers=headers,
        json={
            "text": "hi",
            "attachments": [{"filename": "nope.png", "media_type": "image/png"}],
        },
    )
    assert fabricated.status == 400

    traversal = await client.post(
        f"/tasks/{task.id}/input",
        headers=headers,
        json={
            "text": "hi",
            "attachments": [{"filename": "../other.png", "media_type": "image/png"}],
        },
    )
    assert traversal.status == 400
