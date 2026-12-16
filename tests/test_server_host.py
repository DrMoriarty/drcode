"""The headless server shell (epic E1): ServerHost + ServerAppState.

Verifies that the core pipeline assembled WITHOUT Textual
(``ServerAppState`` over ``ServerHost`` + ``AsyncioWorkerRuntime``)
runs a real agent run and surfaces it entirely through a JSONL event
stream: streamed blocks (block_new/append/finish), service events,
notify/model_status publications and the run completion. The model is
the in-process scripted stub from ``tests/network_mocks.py`` — no
network anywhere.
"""

from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path
from typing import Any

import pytest

from drcode import agent_model
from drcode.models import TaskKind, TaskStatus
from drcode.server import ServerAppState, ServerHost
from tests.network_mocks import ScriptedState, text_response


@pytest.fixture
def configured_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DRCODE_MODEL", "mock-model")
    monkeypatch.setenv("DRCODE_API_KEY", "mock-key")
    monkeypatch.setenv("DRCODE_BASE_URL", "http://127.0.0.1:1/v1")


@pytest.fixture
def scripted(monkeypatch: pytest.MonkeyPatch) -> ScriptedState:
    state = ScriptedState()
    monkeypatch.setattr(
        agent_model, "build_model", lambda cfg, announce_wait=None: state.model()
    )
    return state


def make_app(project_root: Path) -> tuple[ServerAppState, io.StringIO]:
    buf = io.StringIO()
    app = ServerAppState(project_root, host=ServerHost(out=buf))
    return app, buf


def parse_events(buf: io.StringIO) -> list[dict[str, Any]]:
    return [json.loads(line) for line in buf.getvalue().splitlines() if line.strip()]


def event_types(events: list[dict[str, Any]]) -> list[str]:
    return [e["type"] for e in events]


# -- full headless run: JSONL mirrors the whole run -----------------------------


async def test_headless_run_streams_jsonl_events(
    project_root: Path,
    configured_env: None,
    scripted: ScriptedState,
) -> None:
    """A research task's agent run on the no-TUI pipeline produces the
    block lifecycle (new/append/finish), the service events and the
    run_finished event in the JSONL stream."""
    app, buf = make_app(project_root)
    task = app.manager.create("demo", "say hi", kind=TaskKind.RESEARCH)
    task.status = TaskStatus.ACTIVE
    app.manager.storage.save(task)
    scripted.steps = [text_response("server says hi")]

    app.start_task_run(task.id)
    await asyncio.wait_for(app.wait_task_run(task.id), 30)

    events = parse_events(buf)
    types = event_types(events)
    assert "run_finished" in types
    finished = next(e for e in events if e["type"] == "run_finished")
    assert finished["task_id"] == task.id
    assert finished["status"] == "completed"

    # The streamed assistant block: new → append(s) → finish with the
    # accumulated content.
    new_blocks = [e for e in events if e["type"] == "block_new"]
    assert any(e["kind"] == "assistant" for e in new_blocks)
    appends = [e for e in events if e["type"] == "block_append"]
    assert "server says hi" in "".join(e["text"] for e in appends)
    finish = [e for e in events if e["type"] == "block_finish"]
    assert any(
        e["kind"] == "assistant" and e["content"] == "server says hi" for e in finish
    )

    # Service events (the "Model: ..." run-start line) persist into the
    # task's event log AND mirror into the stream.
    assert any(e["type"] == "event" and "mock-model" in e["text"] for e in events)
    # The run consumed the pending prompt: nothing is left queued.
    assert not task.pending_input


async def test_headless_run_completion_matches_task_state(
    project_root: Path,
    configured_env: None,
    scripted: ScriptedState,
) -> None:
    """The run_finished event reflects the real task state machine
    outcome: a research task completes via mark_done (no tester)."""
    app, buf = make_app(project_root)
    task = app.manager.create("demo2", "do research", kind=TaskKind.RESEARCH)
    task.status = TaskStatus.ACTIVE
    app.manager.storage.save(task)
    scripted.steps = [text_response("research done")]

    app.start_task_run(task.id)
    await asyncio.wait_for(app.wait_task_run(task.id), 30)

    assert task.status is TaskStatus.COMPLETED
    finished = next(e for e in parse_events(buf) if e["type"] == "run_finished")
    assert finished["status"] == "completed"


# -- ServerHost surface: notify / model_status / log -----------------------------


def test_host_notify_model_status_and_log_are_jsonl() -> None:
    buf = io.StringIO()
    host = ServerHost(out=buf)

    host.host_notify("hello", title="t", severity="warning", timeout=5.0)
    host.host_publish_model_status("● mock-model", "ok")
    host.host_publish_model_status("✗ down", "error")
    assert host.host_model_status_is_error() is True
    host.host_log("diagnostic line")

    events = parse_events(buf)
    assert event_types(events) == [
        "notify",
        "model_status",
        "model_status",
        "log",
    ]
    assert events[0]["message"] == "hello"
    assert events[0]["severity"] == "warning"
    assert events[1]["state"] == "ok"
    assert events[2]["state"] == "error"
    assert events[3]["message"] == "diagnostic line"
    # Every event carries the UTC envelope stamp.
    assert all(e["ts"] for e in events)


# -- ServerHost surface: timers on asyncio primitives -----------------------------


async def test_host_timers_run_on_the_event_loop() -> None:
    buf = io.StringIO()
    host = ServerHost(out=buf)

    fired = asyncio.Event()
    host.host_set_timer(0.01, fired.set)
    await asyncio.wait_for(fired.wait(), 5)

    ran: list[int] = []
    host.host_call_after_refresh(ran.append, 42)
    await asyncio.sleep(0)
    assert ran == [42]


async def test_host_set_timer_without_a_loop_degrades() -> None:
    """Constructing and scheduling off any event loop must not crash:
    the timer is dropped with a log event (a degraded host, never a
    killed caller — principle 717651f7)."""
    buf = io.StringIO()
    result: dict[str, Any] = {}

    def off_loop() -> None:
        host = ServerHost(out=buf)
        result["handle"] = host.host_set_timer(0.01, lambda: None)

    await asyncio.get_running_loop().run_in_executor(None, off_loop)
    assert result["handle"] is None
    assert any(e["type"] == "log" for e in parse_events(buf))


# -- ServerHost surface: the worker runtime --------------------------------------


async def test_host_spawn_worker_exclusive_group_cancels_previous() -> None:
    buf = io.StringIO()
    host = ServerHost(out=buf)

    started = asyncio.Event()
    release = asyncio.Event()
    finished: list[int] = []

    async def first() -> None:
        started.set()
        await release.wait()
        finished.append(1)

    async def second() -> None:
        finished.append(2)

    t1 = host.host_spawn_worker(first, name="first", group="agent-t1")
    await asyncio.wait_for(started.wait(), 5)
    t2 = host.host_spawn_worker(second, name="second", group="agent-t1", exclusive=True)

    with pytest.raises(asyncio.CancelledError):
        await t1
    await asyncio.wait_for(t2, 5)
    assert finished == [2]

    # And the wait_group seam the run driver uses:
    release.set()
    await asyncio.wait_for(host.workers.wait_group("agent-t1"), 5)


async def test_shutdown_freezes_host_and_cancels_workers(
    project_root: Path,
) -> None:
    """close(): in-flight workers are cancelled, host_active flips and
    run_agent (the pipeline entry) becomes a no-op teardown race
    guard."""
    app, _buf = make_app(project_root)
    task = app.manager.create("demo3", "never runs", kind=TaskKind.RESEARCH)
    task.status = TaskStatus.ACTIVE
    app.manager.storage.save(task)

    hanging_started = asyncio.Event()

    async def hanging() -> None:
        hanging_started.set()
        await asyncio.Event().wait()

    worker = app.host.host_spawn_worker(hanging, group="agent-x")
    await asyncio.wait_for(hanging_started.wait(), 5)

    app.shutdown()
    assert app.host.host_active is False
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(worker, 5)

    app.start_task_run(task.id)
    await asyncio.sleep(0)
    # The teardown-race guard in run_agent: no worker was spawned, the
    # run was never registered.
    assert task.id not in app._agent_runs
