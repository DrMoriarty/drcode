"""The LLM task sizer (project setting ``task_sizer``).

Covered behaviour:

- flag off (the default) — no sizing request ever reaches the model, the
  task runs exactly as before;
- flag on + ``ok`` verdict — ONE sizing call on the first activation
  (before the main run's own request), the run continues normally, the
  verdict is cached on the task;
- a re-activation (new input on a completed task) does NOT re-size: the
  verdict stamp makes sizing exactly-once per task lifetime;
- a ``split`` verdict parks the task on awaiting-clarification BEFORE the
  main run: clickable options include the mandatory "accept as is", the
  deliverables ride as the clickable (star) proposals, and answering the
  accept option re-queues and completes the task WITHOUT a second sizing
  call;
- a ``clarify`` verdict parks the task the same way, with the sizer's
  formulated problems as the question text;
- a failed sizing call (model/network error) degrades to ok: the run
  completes, a service event tells the user, no verdict is cached (the
  next activation may retry).

All model traffic goes through the in-process ScriptedState stub — no
network anywhere.
"""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from drcode import agent_model, task_sizer
from drcode.models import TaskStatus
from drcode.prompts import load_sizer_prompt
from drcode.settings import ProjectSettings, ProjectSettingsStore, TaskSizerMode
from drcode.task_manager import TaskManager
from drcode.tui.app import DrCodeApp
from tests.network_mocks import (
    ScriptedState,
    api_error,
    text_response,
    tool_response,
    wait_until,
)

DESCRIPTION = "добавить миграцию схемы, эндпоинт API и форму в интерфейсе"
OK_VERDICT = {
    "recommendation": "ok",
    "deliverables": 1,
    "estimated_runs": 4,
    "verification_criterion": "все три части работают и проверяются одним сценарием",
    "notes": "",
}
SPLIT_VERDICT = {
    "recommendation": "split",
    "deliverables": 3,
    "estimated_runs": 40,
    "verification_criterion": "",
    "notes": "- миграция схемы базы\n- эндпоинт API\n- форма в интерфейсе",
}
CLARIFY_VERDICT = {
    "recommendation": "clarify",
    "deliverables": 1,
    "estimated_runs": 6,
    "verification_criterion": "",
    "notes": "Что считать успехом? Нет измеримого критерия приёмки.",
}

# The sizer request is distinguishable from every main-run request by its
# prompt marker (see drcode.task_sizer.build_sizer_prompt).
SIZER_MARKER = "<task-description>"

DEV_AND_TESTER_STEPS = [
    text_response("готово"),
    tool_response("set_verification", {"success": True}),
    text_response("Задача проверена."),
]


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


def enable_sizer(project_root: Path) -> None:
    ProjectSettingsStore(project_root).save(
        ProjectSettings(task_sizer=TaskSizerMode.ON)
    )


def sizer_calls(state: ScriptedState) -> list[str]:
    return [c for c in state.calls if SIZER_MARKER in c and "task-title" in c]


async def settle(pilot: Any) -> None:
    for _ in range(5):
        await pilot.pause()


def instant_timers(app: DrCodeApp, monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Fire the network-retry timers immediately (the real backoff would
    outlast the test), recording the requested delays (the same shim as
    test_network_app's fixture)."""
    delays: list[float] = []

    def fake_set_timer(
        delay: float, callback: Callable[..., Any], *args: Any, **kwargs: Any
    ) -> Any:
        delays.append(delay)
        return app.call_later(callback, *args, **kwargs)

    monkeypatch.setattr(app, "set_timer", fake_set_timer)
    return delays


def test_sizer_prompt_limits_questions_to_scope_shape() -> None:
    prompt = load_sizer_prompt()
    # The permission half: scope-shape questions ARE allowed — the section
    # exists and names the shape domain (goal, criterion, scope boundary).
    assert "Question scope" in prompt
    assert "SHAPE of the task" in prompt
    assert "ambiguous scope boundary" in prompt
    # The prohibition half: environment facts are off-limits because the
    # coding agent resolves them itself with its own tool calling.
    assert "Do NOT ask about environment facts" in prompt
    assert "coding agent" in prompt
    assert "tool calling" in prompt
    assert "could the coding agent answer it by reading" in prompt
    # The established prompt rules survive the addition untouched.
    assert "sizer, not a planner" in prompt
    assert "SAME language as the" in prompt
    assert '"recommendation": "ok" | "split" | "clarify"' in prompt


async def test_disabled_makes_no_calls(
    project_root: Path,
    configured_env: None,
    scripted: ScriptedState,
) -> None:
    task = TaskManager(project_root).create("", DESCRIPTION)
    scripted.steps = [*DEV_AND_TESTER_STEPS]
    app = DrCodeApp(project_root)
    async with app.run_test() as pilot:
        live = app.manager.get(task.id)
        await wait_until(
            lambda: live.status is TaskStatus.COMPLETED,
            pilot,
            what="task completed",
        )
        await settle(pilot)
        assert live.sizer_verdict is None
        assert sizer_calls(scripted) == []


async def test_ok_verdict_runs_once_then_caches(
    project_root: Path,
    configured_env: None,
    scripted: ScriptedState,
) -> None:
    enable_sizer(project_root)
    task = TaskManager(project_root).create("", DESCRIPTION)
    scripted.steps = [
        text_response(json.dumps(OK_VERDICT)),
        *DEV_AND_TESTER_STEPS,
    ]
    app = DrCodeApp(project_root)
    async with app.run_test() as pilot:
        live = app.manager.get(task.id)
        await wait_until(
            lambda: (
                live.status is TaskStatus.COMPLETED and live.sizer_verdict is not None
            ),
            pilot,
            what="task completed with a cached verdict",
        )
        await settle(pilot)
        # The sizing call came BEFORE the main run's own request.
        assert len(sizer_calls(scripted)) == 1
        assert SIZER_MARKER in scripted.calls[0]
        assert DESCRIPTION in scripted.calls[0]
        assert scripted.calls[1] == DESCRIPTION
        assert live.sizer_verdict is not None
        assert live.sizer_verdict.recommendation == "ok"
        assert live.sizer_verdict.deliverables == 1
        assert live.sizer_verdict.estimated_runs == 4
        # Persisted, not just in-memory.
        reloaded = TaskManager(project_root).get(task.id)
        assert reloaded.sizer_verdict is not None
        assert reloaded.sizer_verdict.recommendation == "ok"
        assert any("Task sizing" in e.text for e in live.events)


async def test_reactivation_never_re_sizes(
    project_root: Path,
    configured_env: None,
    scripted: ScriptedState,
) -> None:
    enable_sizer(project_root)
    task = TaskManager(project_root).create("", DESCRIPTION)
    scripted.steps = [
        text_response(json.dumps(OK_VERDICT)),
        *DEV_AND_TESTER_STEPS,
        *DEV_AND_TESTER_STEPS,
    ]
    app = DrCodeApp(project_root)
    async with app.run_test() as pilot:
        live = app.manager.get(task.id)
        await wait_until(
            lambda: (
                live.status is TaskStatus.COMPLETED and live.sizer_verdict is not None
            ),
            pilot,
            what="first activation done",
        )
        app.manager.send(task.id, "дополнительный комментарий")
        await wait_until(
            lambda: (
                live.status is TaskStatus.COMPLETED
                and any("комментарий" in c for c in scripted.calls)
            ),
            pilot,
            what="second activation done",
        )
        await settle(pilot)
        assert len(sizer_calls(scripted)) == 1


async def test_split_parks_on_clarification(
    project_root: Path,
    configured_env: None,
    scripted: ScriptedState,
) -> None:
    enable_sizer(project_root)
    task = TaskManager(project_root).create("", DESCRIPTION)
    scripted.steps = [
        text_response(json.dumps(SPLIT_VERDICT, ensure_ascii=False)),
        *DEV_AND_TESTER_STEPS,
    ]
    app = DrCodeApp(project_root)
    async with app.run_test() as pilot:
        live = app.manager.get(task.id)
        await wait_until(
            lambda: live.status is TaskStatus.AWAITING_CLARIFICATION,
            pilot,
            what="task parked on the split question",
        )
        await settle(pilot)
        assert live.sizer_verdict is not None
        assert live.sizer_verdict.recommendation == "split"
        # No main-run request before the answer: the sizer call is the
        # only model traffic so far.
        assert len(scripted.calls) == 1
        assert live.clarification is not None
        item = live.clarification.questions[0]
        assert task_sizer.SPLIT_ACCEPT_OPTION in item.options
        assert item.agent_proposals  # the clickable split suggestions
        assert any("миграция" in p for p in item.agent_proposals)
        # The service event names the verdict for the user.
        assert any("split" in e.text for e in live.events)
        # Accepting as is: re-queues the task; the main run starts WITHOUT
        # a second sizing call (the verdict is already cached).
        app.manager.send(task.id, task_sizer.SPLIT_ACCEPT_OPTION)
        app._advance()
        await wait_until(
            lambda: live.status is TaskStatus.COMPLETED,
            pilot,
            what="task completed after accept-as-is",
        )
        # set_verification completes the task MID-ROUND: the round's final
        # text request follows the verdict. A fixed settle() races it on a
        # loaded machine (a concurrent pytest starves the loop, the 4th
        # call lands after the assertion) — wait for the call itself.
        await wait_until(
            lambda: len(scripted.calls) >= 4,
            pilot,
            what="tester round's final text request after the verdict",
        )
        await settle(pilot)
        assert len(sizer_calls(scripted)) == 1
        assert len(scripted.calls) == 4  # sizer + dev + tester round


async def test_clarify_parks_with_the_problems(
    project_root: Path,
    configured_env: None,
    scripted: ScriptedState,
) -> None:
    enable_sizer(project_root)
    task = TaskManager(project_root).create("", DESCRIPTION)
    scripted.steps = [
        text_response(json.dumps(CLARIFY_VERDICT, ensure_ascii=False)),
    ]
    app = DrCodeApp(project_root)
    async with app.run_test() as pilot:
        live = app.manager.get(task.id)
        await wait_until(
            lambda: live.status is TaskStatus.AWAITING_CLARIFICATION,
            pilot,
            what="task parked on the clarify question",
        )
        await settle(pilot)
        assert live.clarification is not None
        item = live.clarification.questions[0]
        assert "Что считать успехом" in item.question
        assert live.sizer_verdict is not None
        assert live.sizer_verdict.recommendation == "clarify"
        assert len(scripted.calls) == 1  # only the sizing call was made
        assert SIZER_MARKER in scripted.calls[0]


async def test_failed_sizing_degrades_to_ok(
    project_root: Path,
    configured_env: None,
    scripted: ScriptedState,
) -> None:
    enable_sizer(project_root)
    task = TaskManager(project_root).create("", DESCRIPTION)
    # The sizing request fails (network/model error); the main run follows
    # and must complete regardless — and nothing is cached, so the NEXT
    # activation may retry.
    scripted.steps = [
        api_error("connection refused"),
        *DEV_AND_TESTER_STEPS,
    ]
    app = DrCodeApp(project_root)
    async with app.run_test() as pilot:
        live = app.manager.get(task.id)
        await wait_until(
            lambda: live.status is TaskStatus.COMPLETED,
            pilot,
            what="task completed despite sizing failure",
        )
        await settle(pilot)
        assert live.sizer_verdict is None
        assert live.status is TaskStatus.COMPLETED
        assert any("Task sizing failed" in e.text for e in live.events)


async def test_network_retry_resume_never_re_sizes(
    project_root: Path,
    configured_env: None,
    scripted: ScriptedState,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed sizing call must not retry on a re-entry into the SAME
    activation's run: the first activation sizes once (fails, degrades),
    the run starts; when its first request dies with a transient network
    error, the in-place retry resume goes through _maybe_size_task again —
    and must skip the sizing there (a verdict arriving mid-run would park
    a nearly-finished task, #19647421). The retry completes unsized."""
    enable_sizer(project_root)
    task = TaskManager(project_root).create("", DESCRIPTION)
    # Step 1: the sizer's request fails (degrades to unsized). Step 2: the
    # main run's first request fails too (network retry). Step 3+: the
    # retried run and the tester round succeed.
    scripted.steps = [
        api_error("connection refused"),
        api_error("connection refused"),
        *DEV_AND_TESTER_STEPS,
    ]
    app = DrCodeApp(project_root)
    instant_timers(app, monkeypatch)
    async with app.run_test() as pilot:
        live = app.manager.get(task.id)
        await wait_until(
            lambda: live.status is TaskStatus.COMPLETED,
            pilot,
            what="task completed after the network retry",
        )
        await settle(pilot)
        # Exactly ONE sizing attempt for the whole activation: the retry
        # resume did not re-run the sizer despite the unset verdict stamp.
        assert len(sizer_calls(scripted)) == 1
        assert live.sizer_verdict is None
        assert any("Task sizing failed" in e.text for e in live.events)


async def test_failed_sizing_retries_on_next_activation(
    project_root: Path,
    configured_env: None,
    scripted: ScriptedState,
) -> None:
    """The documented retry semantics stay intact: a sizing call that
    failed (no verdict cached) is attempted AGAIN on the task's next FRESH
    activation (the user re-queued the completed task with new input) —
    one attempt per activation, never within one."""
    enable_sizer(project_root)
    task = TaskManager(project_root).create("", DESCRIPTION)
    scripted.steps = [
        api_error("connection refused"),  # activation 1: sizing fails
        *DEV_AND_TESTER_STEPS,
        text_response(json.dumps(OK_VERDICT)),  # activation 2: sizing succeeds
        *DEV_AND_TESTER_STEPS,
    ]
    app = DrCodeApp(project_root)
    async with app.run_test() as pilot:
        live = app.manager.get(task.id)
        await wait_until(
            lambda: live.status is TaskStatus.COMPLETED,
            pilot,
            what="first activation completed unsized",
        )
        assert len(sizer_calls(scripted)) == 1
        assert live.sizer_verdict is None
        # A fresh activation: the completed task is re-queued with new
        # input, promoted (non-unfinished) — the sizer may try again.
        app.manager.send(task.id, "второй заход")
        app._advance()
        await wait_until(
            lambda: (
                live.status is TaskStatus.COMPLETED and live.sizer_verdict is not None
            ),
            pilot,
            what="second activation completed with a cached verdict",
        )
        await settle(pilot)
        assert len(sizer_calls(scripted)) == 2
        assert live.sizer_verdict is not None
        assert live.sizer_verdict.recommendation == "ok"
