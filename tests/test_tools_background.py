"""Background shell jobs (`run_bash(background=true)` + `check_background`).

Covers the deliverable's five WHAT points:
(a) a background start returns a handle immediately for a minutes-long
    command;
(b) the job's completion wake delivers exit code + output tail into the
    task's pending_input and a parked task is re-queued for promote_next;
(c) check on a live job parks the task (unfinished marker), on a finished
    one returns the result and consumes the handle;
(d) a job left over from a previous app session is reported by the
    restart sweep (never resurrected);
(e) kill works — during and after the spawning run's lifetime.

The integration wake scenario runs the REAL pipeline (DrCodeApp + a
scripted FunctionModel, the tests/network_mocks.py pattern — no real LLM,
no fixed sleeps: the job waits for a flag file the test writes)."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo

from drcode import agent_model, background_jobs, tools
from drcode.agent_tools import _check_background
from drcode.core.pipeline_agent_run import PipelineAgentRunLayer
from drcode.models import PendingInput, TaskKind, TaskStatus
from drcode.tui.app import DrCodeApp
from tests.network_mocks import (
    function_model,
    text_response,
    tool_response,
    wait_until,
)


@pytest.fixture(autouse=True)
def _clean_registry():
    background_jobs.reset_registry()
    yield
    background_jobs.reset_registry()


@pytest.fixture
def deps(manager: Any, project_root: Path) -> SimpleNamespace:
    """A minimal deps stand for the tool bodies (the fields _check_background
    touches: task_id, manager, scratch)."""
    task = manager.create("bg job owner", "", kind=TaskKind.RESEARCH)
    task.status = TaskStatus.ACTIVE
    manager.storage.save(task)
    return SimpleNamespace(
        task_id=task.id,
        manager=manager,
        root=project_root,
        scratch=tools.scratch_dir(task.id),
    )


async def _spawn(
    root: Path,
    task_id: str,
    command: str,
    wake: Any = None,
) -> tuple[background_jobs.BackgroundJob, str]:
    from drcode.tools import _build_child_env

    return await background_jobs.spawn(
        task_id,
        command,
        _build_child_env(root, None, task_id),
        root,
        wake=wake,
        spawn_kwargs={},
    )


async def _wait_finished(job: background_jobs.BackgroundJob) -> None:
    await wait_until(lambda: job.finished, pilot=None, what="background job finished")


# -- (a) immediate handle -------------------------------------------------------


async def test_handle_returns_immediately_for_long_command(
    project_root: Path, deps: SimpleNamespace
) -> None:
    """A minutes-long command returns its handle at once: no waiting on the
    process, the output file and the restart manifest exist, the process
    runs."""
    loop = asyncio.get_running_loop()
    started = loop.time()
    job, text = await _spawn(project_root, deps.task_id, "sleep 30 && echo done")
    assert loop.time() - started < 5  # immediate, not after the command
    handle = re.search(r"handle (bg-[0-9a-f]+)", text)
    assert handle and handle.group(1) == job.id
    assert job.output_path.exists()
    assert job.manifest_path.exists()
    assert not job.finished
    assert background_jobs.active_job(deps.task_id) is job
    # the process is really alive (a 30s sleep cannot have exited)
    assert job.process.returncode is None
    background_jobs.kill(job)
    await _wait_finished(job)


async def test_one_active_job_per_task(
    project_root: Path, deps: SimpleNamespace
) -> None:
    """The user-approved constraint: a second background start while one is
    running is refused with a fixable (ModelRetry-bound) ValueError."""
    await _spawn(project_root, deps.task_id, "sleep 30")
    with pytest.raises(ValueError, match="already has a running background job"):
        await _spawn(project_root, deps.task_id, "echo nope")
    background_jobs.kill_task_jobs(deps.task_id)


async def test_new_spawn_replaces_finished_job(
    project_root: Path, deps: SimpleNamespace
) -> None:
    """A finished job does not block the next start: the one-per-task rule
    covers RUNNING jobs only."""
    job, _ = await _spawn(project_root, deps.task_id, "echo quick")
    await _wait_finished(job)
    job2, _ = await _spawn(project_root, deps.task_id, "echo quick 2")
    assert background_jobs.get_job(deps.task_id, job.id) is None
    assert background_jobs.get_job(deps.task_id, job2.id) is job2


# -- (b) completion wake --------------------------------------------------------


async def test_completion_wake_carries_exit_and_tail(
    project_root: Path, deps: SimpleNamespace
) -> None:
    """When the job's shell exits, the wake receives exit code + the output
    tail; the manifest is removed and the job stays consumable."""
    woken: list[tuple[str, str]] = []

    def wake(job: Any, summary: str) -> None:
        woken.append((job.id, summary))

    job, _ = await _spawn(
        project_root,
        deps.task_id,
        "echo hello-from-bg && echo more && exit 3",
        wake=wake,
    )
    await _wait_finished(job)
    await wait_until(lambda: bool(woken), pilot=None, what="wake fired")
    assert woken[0][0] == job.id
    summary = woken[0][1]
    assert "exit=3" in summary
    assert "hello-from-bg" in summary
    assert str(job.output_path) in summary  # pointer to the full output
    assert not job.manifest_path.exists()  # nothing left for the sweep
    # The handle is still readable until a check consumes it.
    assert background_jobs.get_job(deps.task_id, job.id) is job
    reply = background_jobs.result_reply(job)
    assert "exit=3" in reply and "hello-from-bg" in reply
    assert background_jobs.get_job(deps.task_id, job.id) is None


def _pipeline_layer(manager: Any, live_runs: dict[str, int] | None = None) -> Any:
    """A PipelineAgentRunLayer stand with the wake closure's collaborators
    stubbed (the pattern of tests/test_task_mentions.py)."""
    layer = PipelineAgentRunLayer.__new__(PipelineAgentRunLayer)
    layer.manager = manager
    layer._agent_runs = live_runs or {}
    advances: list[int] = []
    events: list[str] = []
    layer.refresh_sidebar = lambda: None
    layer._show_event = lambda task, text, **kw: events.append(text)
    layer._advance = lambda: advances.append(1)
    layer._advances = advances  # type: ignore[attr-defined]
    layer._events = events  # type: ignore[attr-defined]
    return layer


async def test_wake_appends_pending_input_and_requeues_parked_task(
    manager: Any,
) -> None:
    """The REAL pipeline wake closure: a parked task (ACTIVE + unfinished,
    no live run) gets the summary in pending_input, is re-queued at the
    head and the pipeline advance is scheduled — promote_next's exact
    preconditions."""
    task = manager.create("parked", "", kind=TaskKind.RESEARCH)
    task.status = TaskStatus.ACTIVE
    task.unfinished = True
    manager.storage.save(task)

    layer = _pipeline_layer(manager)
    wake = layer._background_wake()
    fake_job = SimpleNamespace(
        id="bg-test", task_id=task.id, output_path=Path("/tmp/x.log")
    )
    wake(fake_job, "background job bg-test finished: exit=0")
    await wait_until(
        lambda: task.status is TaskStatus.QUEUED and bool(task.pending_input),
        pilot=None,
        what="wake delivered the summary and re-queued the task",
    )
    assert task.queue_head
    assert task.unfinished  # the resumed run keeps the attempt marker
    assert "exit=0" in task.pending_input[0].text
    assert layer._advances  # the wake scheduled the pipeline advance
    assert fake_job.delivered


async def test_wake_into_live_run_only_delivers(manager: Any) -> None:
    """The race guard: with a live run registered (the run that will consume
    the summary at its next turn boundary), the wake must NOT re-queue or
    advance — starting a second run on top of a live one would kill it."""
    task = manager.create("live", "", kind=TaskKind.RESEARCH)
    task.status = TaskStatus.ACTIVE
    manager.storage.save(task)

    layer = _pipeline_layer(manager, live_runs={task.id: 1})
    wake = layer._background_wake()
    fake_job = SimpleNamespace(
        id="bg-test", task_id=task.id, output_path=Path("/tmp/x.log")
    )
    wake(fake_job, "background job bg-test finished: exit=0")
    await wait_until(
        lambda: bool(task.pending_input), pilot=None, what="summary delivered"
    )
    assert task.status is TaskStatus.ACTIVE  # not re-queued under the run
    assert not layer._advances
    assert not task.unfinished


async def test_wake_refuses_completed_task(manager: Any) -> None:
    """A task completed/cancelled while the job ran is never resurrected by
    the wake: no pending input, one explanatory service event instead."""
    task = manager.create("gone", "", kind=TaskKind.RESEARCH)
    task.status = TaskStatus.COMPLETED
    task.cancelled = True
    manager.storage.save(task)

    layer = _pipeline_layer(manager)
    wake = layer._background_wake()
    fake_job = SimpleNamespace(
        id="bg-test", task_id=task.id, output_path=Path("/tmp/x.log")
    )
    wake(fake_job, "summary")
    await wait_until(lambda: bool(layer._events), pilot=None, what="explanatory event")
    assert "cancelled" in layer._events[0]
    assert not task.pending_input


def test_requeue_background_result_guards(manager: Any) -> None:
    """The manager-level move mirrors requeue_answered_clarification: only
    an ACTIVE task with pending input re-queues (head), everything else is
    a no-op."""
    task = manager.create("queued-later", "", kind=TaskKind.RESEARCH)
    task.pending_input.append(PendingInput(text="bg result"))
    # QUEUED: not our shape.
    assert not manager.requeue_background_result(task.id)
    task.status = TaskStatus.ACTIVE
    assert manager.requeue_background_result(task.id)
    assert task.status is TaskStatus.QUEUED
    assert task.queue_head
    # Second call: the task is no longer ACTIVE.
    assert not manager.requeue_background_result(task.id)


# -- (c) check_background -------------------------------------------------------


async def test_check_on_running_job_parks(
    project_root: Path, deps: SimpleNamespace
) -> None:
    """check on a live job parks the task (the unfinished marker — the exact
    state the epilogue's park-guard keys off) and tells the model to end its
    turn instead of polling."""
    job, _ = await _spawn(project_root, deps.task_id, "sleep 30")
    reply = await asyncio.to_thread(_check_background, deps, job.id)
    assert "still running" in reply
    assert "END YOUR TURN" in reply
    task = deps.manager.get(deps.task_id)
    assert task.unfinished
    # the parking was persisted
    raw = json.loads(
        (project_root / ".drcode" / "tasks" / f"{task.id}.json").read_text()
    )
    assert raw["unfinished"] is True
    background_jobs.kill(job)
    await _wait_finished(job)


async def test_check_on_finished_job_returns_result(
    project_root: Path, deps: SimpleNamespace
) -> None:
    """check on an already-finished job returns exit code + output tail
    immediately (no parking) and consumes the handle."""
    job, _ = await _spawn(project_root, deps.task_id, "echo fin; exit 7")
    await _wait_finished(job)
    reply = await asyncio.to_thread(_check_background, deps, job.id)
    assert "exit=7" in reply
    assert "fin" in reply
    assert "still running" not in reply
    assert deps.manager.get(deps.task_id).unfinished is False
    assert background_jobs.get_job(deps.task_id, job.id) is None


async def test_check_unknown_handle_degrades(
    project_root: Path, deps: SimpleNamespace
) -> None:
    """An unknown/stale handle is a plain explanatory result — never a
    retry loop (there is no listing tool to recover the id with)."""
    reply = await asyncio.to_thread(_check_background, deps, "bg-missing")
    assert "unknown background job handle" in reply


async def test_check_after_wake_strips_duplicate(
    project_root: Path, manager: Any, deps: SimpleNamespace
) -> None:
    """The wake and a live run's check race: whichever arrives first wins,
    the summary must reach the model exactly once (the wake's queued copy is
    stripped when the check delivers the result itself, and a wake firing
    after a consumed check is muted)."""
    layer = _pipeline_layer(manager, live_runs={deps.task_id: 1})
    wake = layer._background_wake()

    job, _ = await _spawn(project_root, deps.task_id, "echo dup-check", wake=wake)
    await _wait_finished(job)
    await wait_until(
        lambda: bool(manager.get(deps.task_id).pending_input),
        pilot=None,
        what="wake queued the summary",
    )
    from drcode.agent_tools import _check_background

    reply = await asyncio.to_thread(_check_background, deps, job.id)
    assert "dup-check" in reply
    # the queued copy is gone: the model got the result through the check
    assert not manager.get(deps.task_id).pending_input
    assert job.consumed


# -- (e) kill -------------------------------------------------------------------


async def test_kill_during_and_after_run(
    project_root: Path, deps: SimpleNamespace
) -> None:
    """kill=true SIGKILLs the whole process group now; the completion path
    then marks the job finished with a killed-job summary — working both
    while the spawning run is live and after it ended (the handle is all
    that remains)."""
    job, _ = await _spawn(project_root, deps.task_id, "sleep 30")
    reply = await asyncio.to_thread(_check_background, deps, job.id, True)
    assert "kill signal sent" in reply
    await _wait_finished(job)
    assert job.killed
    assert "killed" in background_jobs.summary_text(job)

    # After the spawning run: a fresh job killed straight through the API.
    job2, _ = await _spawn(project_root, deps.task_id, "sleep 30")
    background_jobs.kill(job2)
    await _wait_finished(job2)
    assert job2.killed and job2.finished


async def test_task_completion_kills_running_job(
    project_root: Path, manager: Any
) -> None:
    """A task completing (or being cancelled) while its job runs takes the
    job's process group down — nobody will ever check the handle again."""
    task = manager.create("completing", "", kind=TaskKind.RESEARCH)
    job, _ = await _spawn(project_root, task.id, "sleep 30")
    manager.mark_done(task.id)
    await _wait_finished(job)
    assert job.killed
    assert background_jobs.get_job(task.id, job.id) is None


# -- (d) restart orphans --------------------------------------------------------


def test_restart_orphan_manifests_reported_once(
    project_root: Path, deps: SimpleNamespace
) -> None:
    """A manifest with no in-process watcher (the app restarted) is reported
    once and marked; jobs never resurrect — no watcher, no wake."""
    job_dir = background_jobs.jobs_dir(deps.task_id)
    job_dir.mkdir(parents=True, exist_ok=True)
    manifest = job_dir / "bg-deadbeef.json"
    manifest.write_text(
        json.dumps(
            {
                "id": "bg-deadbeef",
                "task_id": deps.task_id,
                "command": "sleep 400",
                "log": str(job_dir / "bg-deadbeef.log"),
                "pid": 999999,
                "started_at": 0,
            }
        )
    )
    (job_dir / "bg-deadbeef.log").write_text("partial output\n")

    reported = background_jobs.sweep_orphan_manifests(deps.task_id)
    assert len(reported) == 1
    assert "sleep 400" in reported[0]
    # reported once: the manifest is renamed, the second sweep is empty
    assert manifest.with_suffix(".json.reported").exists()
    assert background_jobs.sweep_orphan_manifests(deps.task_id) == []


# -- integration: the real pipeline wake ----------------------------------------


def _last_request_tool_result(messages: list[ModelMessage]) -> str:
    """The tool result of the request being answered (the LAST
    ModelRequest's ToolReturnPart) — routing by it must not look at the
    whole history: a resumed run's history carries the parked check's
    result from the previous run."""
    for msg in reversed(messages):
        if isinstance(msg, ModelRequest):
            for part in msg.parts:
                if isinstance(part, ToolReturnPart):
                    content = part.content
                    return content if isinstance(content, str) else str(content)
            return ""
    return ""


def _last_prompt(messages: list[ModelMessage]) -> str:
    """Only the FINAL user prompt (last_user_text concatenates the whole
    history — the resumed run's history still carries the original brief)."""
    for msg in reversed(messages):
        if isinstance(msg, ModelRequest):
            for part in reversed(msg.parts):
                if isinstance(part, UserPromptPart) and isinstance(part.content, str):
                    return part.content
    return ""


async def test_parked_run_resumes_with_job_result(
    project_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """End-to-end: the agent starts a background command, checks it, the
    task parks (zero further model requests while the job runs), the job
    completes and the wake re-queues the task — the resumed run consumes
    the summary (exit code + output tail) with the full history and
    completes the task."""
    monkeypatch.setenv("DRCODE_MODEL", "mock-model")
    monkeypatch.setenv("DRCODE_API_KEY", "mock-key")
    monkeypatch.setenv("DRCODE_BASE_URL", "http://127.0.0.1:1/v1")

    flag = tmp_path / "bg-flag"
    command = f"while [ ! -f {flag} ]; do sleep 0.05; done; echo bg-result; exit 0"
    responses: list[str] = []  # the model's answers that matter, in order

    def route(messages: list[ModelMessage], info: AgentInfo):
        prompt = _last_prompt(messages)
        tool_result = _last_request_tool_result(messages)
        if "background job started" in tool_result:
            handle = re.search(r"handle (bg-[0-9a-f]+)", tool_result)
            assert handle, tool_result
            return tool_response("check_background", {"job_id": handle.group(1)})
        if "still running" in tool_result:
            # parked: end the turn — the wake resumes the run
            responses.append("waiting for the job")
            return text_response("waiting for the job")
        if "start the job" in prompt:
            return tool_response("run_bash", {"command": command, "background": True})
        if "exit=0" in prompt and "bg-result" in prompt:
            # the resumed run's prompt IS the wake summary
            responses.append("resumed with the result")
            return text_response("resumed with the result")
        return text_response("done")

    monkeypatch.setattr(
        agent_model,
        "build_model",
        lambda cfg, announce_wait=None: function_model(route),
    )

    app = DrCodeApp(project_root)
    task = app.manager.create(
        "bg task", "start the job in the background", kind=TaskKind.RESEARCH
    )
    task.status = TaskStatus.ACTIVE
    app.manager.storage.save(task)
    async with app.run_test() as pilot:
        await pilot.pause()
        app.run_agent(task.id)
        try:
            await wait_until(
                lambda: (
                    not app.agent_running
                    and task.status is TaskStatus.ACTIVE
                    and task.unfinished
                ),
                pilot,
                what="run parked on the background job",
            )
        except AssertionError:
            print("\nDEBUG status:", task.status, "unfinished", task.unfinished)
            for e in task.events:
                print("DEBUG event:", e.kind, e.text[:200])
            raise
        # no model answer was spent after the park (park = silence)
        assert responses == ["waiting for the job"]

        # the job's completion: release the flag → wake → re-queue → the
        # resumed run consumes the summary and completes the task.
        flag.write_text("go")
        await wait_until(
            lambda: task.status is TaskStatus.COMPLETED and not app.agent_running,
            pilot,
            what="task completed after the wake resumed it",
        )
        assert responses[-1] == "resumed with the result"
        # the resumed run's prompt was the wake summary: exit code + tail
        user_prompts = [
            p.get("content")
            for m in task.messages
            for p in m.get("parts", [])
            if p.get("part_kind") in ("text", "user-prompt")
        ]
        assert any("bg-result" in str(c) for c in user_prompts)
        assert any("exit=0" in str(c) for c in user_prompts)
        assert not task.unfinished
