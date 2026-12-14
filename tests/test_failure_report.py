"""Human-readable reports for non-network agent turn failures.

`core/usage.format_turn_failure` turns the known exception shapes into
(explanation, facts) — the incident #6c4b8bd3 wording for content-filter
blocks, HTTP-status hints for ModelHTTPError, one line per attempt for
FallbackExceptionGroup, a truncated headline for everything else. The
pipeline (`_agent_turn_failed`) logs the report as a kind="error" event
FOLLOWED BY the raw exception text (never dropped — bug-report material);
the deterministic specialized branches keep their dedicated events without
a generic report on top.
"""

from __future__ import annotations

import json
from datetime import UTC
from typing import Any

import pytest
from pydantic_ai.exceptions import (
    ContentFilterError,
    FallbackExceptionGroup,
    ModelHTTPError,
    UnexpectedModelBehavior,
)

from drcode.core.usage import format_turn_failure


# The ModelResponse body exactly as pydantic-ai serializes it into
# UnexpectedModelBehavior.body (a JSON list of messages, failed response
# first) — with the incident #6c4b8bd3's fact values.
def _incident_body() -> str:
    response = {
        "parts": [],
        "usage": {
            "input_tokens": 30652,
            "cache_write_tokens": 0,
            "cache_read_tokens": 0,
            "output_tokens": 0,
        },
        "model_name": "claude-sonnet-4",
        "provider_name": "openai",
        "provider_url": "https://vclaude.ru/v1/",
        "provider_details": {"finish_reason": "content_filter"},
        "provider_response_id": "resp_6c4b8bd3",
        "finish_reason": "content_filter",
    }
    return json.dumps([response])


def test_content_filter_incident_body_explains_and_extracts() -> None:
    error = ContentFilterError(
        "Content filter triggered. Finish reason: 'content_filter'",
        body=_incident_body(),
    )
    report = format_turn_failure(error, model_key="openai/claude-sonnet-4")
    assert report is not None
    explanation, facts = report
    assert "content filter" in explanation.lower()
    # Stochastic first-response refusals: no false "retrying is futile" claim.
    assert "same way" not in explanation.lower()
    assert "stochastic" in explanation.lower()
    assert "retried automatically" in explanation.lower()
    assert "30652" in explanation  # consumed input tokens, produced 0
    assert "openai/claude-sonnet-4" in explanation  # Task.last_model_key
    for fragment in (
        "provider: openai",
        "provider url: https://vclaude.ru/v1/",
        "model: claude-sonnet-4",
        "finish reason: content_filter",
        "input tokens: 30652",
        "output tokens: 0",
        "response id: resp_6c4b8bd3",
    ):
        assert fragment in facts, fragment


def test_unexpected_model_behavior_generic_explanation() -> None:
    error = UnexpectedModelBehavior(
        "Expected model response, got None", body=_incident_body()
    )
    report = format_turn_failure(error)
    assert report is not None
    explanation, facts = report
    assert "unexpected way" in explanation.lower()
    assert "content filter" not in explanation.lower()
    assert "input tokens: 30652" in facts
    assert "finish reason: content_filter" in facts


@pytest.mark.parametrize("body", [None, "not json at all", "[]", '["a string"]'])
def test_unparseable_body_falls_back_to_raw(body: Any) -> None:
    error = ContentFilterError("Content filter triggered.", body=body)
    assert format_turn_failure(error) is None


def test_model_http_error_404_suggests_model_id() -> None:
    error = ModelHTTPError(
        404,
        "gpt-5x",
        body={"error": "model not found"},
        suggested_model_id="gpt-5",
        hint="Check the model catalogue.",
    )
    report = format_turn_failure(error, model_key="openai/gpt-5x")
    assert report is not None
    explanation, facts = report
    assert "404" in explanation
    assert "not found" in explanation.lower()
    assert "gpt-5" in explanation
    assert "Check the model catalogue." in explanation
    assert "openai/gpt-5x" in explanation
    for fragment in (
        "http status: 404",
        "model: gpt-5x",
        "hint: Check the model catalogue.",
        "did you mean: gpt-5",
    ):
        assert fragment in facts, fragment


def test_model_http_error_5xx_is_transient_wording() -> None:
    error = ModelHTTPError(502, "gpt-5", body="bad gateway")
    report = format_turn_failure(error)
    assert report is not None
    explanation, facts = report
    assert "transient" in explanation.lower()
    assert "http status: 502" in facts
    # No hint / suggestion lines for absent attributes.
    assert "hint:" not in facts
    assert "did you mean:" not in facts


def test_fallback_group_one_line_per_attempt() -> None:
    from datetime import datetime, timedelta

    from pydantic_ai.messages import ModelRequestAttempt

    started = datetime.now(UTC)
    attempts = [
        ModelRequestAttempt(
            model_name="openai/gpt-5",
            provider_name="openai",
            outcome="error",
            error="ModelHTTPError: status_code: 503",
            timestamp=started,
            duration=timedelta(seconds=3),
        ),
        ModelRequestAttempt(
            model_name="anthropic/claude",
            outcome="error",
            error="ModelAPIError: connection refused",
            timestamp=started,
            duration=timedelta(seconds=1),
        ),
    ]
    error = FallbackExceptionGroup("All models failed", [ValueError("x")])
    error.attempts = attempts
    report = format_turn_failure(error)
    assert report is not None
    explanation, facts = report
    assert "fallback" in explanation.lower()
    lines = facts.splitlines()
    assert len(lines) == 2
    assert "openai/gpt-5 (openai): ModelHTTPError" in lines[0]
    assert "anthropic/claude: ModelAPIError" in lines[1]


def test_fallback_group_without_attempts_numbers_exceptions() -> None:
    error = FallbackExceptionGroup(
        "All models failed",
        [ValueError("primary down"), RuntimeError("fallback down too")],
    )
    report = format_turn_failure(error)
    assert report is not None
    explanation, facts = report
    lines = facts.splitlines()
    assert len(lines) == 2
    assert lines[0] == "1. ValueError: primary down"
    assert lines[1] == "2. RuntimeError: fallback down too"
    assert "All 2 fallback" in explanation


def test_unknown_exception_becomes_truncated_headline() -> None:
    long_message = "boom " * 400  # 2000 chars
    error = ValueError(long_message)
    report = format_turn_failure(error)
    assert report is not None
    explanation, facts = report
    assert explanation.startswith("ValueError: ")
    assert "boom" in explanation
    # The headline is the message truncated to ~500 chars, not the wall.
    assert len(explanation) < 600
    assert facts == ""


def test_model_key_note_only_when_known() -> None:
    error = ValueError("boom")
    without = format_turn_failure(error)
    assert without is not None
    assert "model" not in without[0].lower()
    with_key = format_turn_failure(error, model_key="openai/gpt-5")
    assert with_key is not None
    assert "openai/gpt-5" in with_key[0]


# -- _agent_turn_failed integration ----------------------------------------------


class _Notifier:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def task_context_overflow(self, title: str) -> None:
        self.calls.append(("overflow", title))  # type: ignore[arg-type]

    def task_request_rejected(self, title: str) -> None:
        self.calls.append(("rejected", title))  # type: ignore[arg-type]


def _turn_failed_shim(
    manager: Any, task: Any, error: Exception
) -> tuple[list[Any], Any]:
    """Call the real `_agent_turn_failed` with only the event-recording
    seam stubbed (the same _EpilogueShim pattern as tests/test_agent.py);
    returns (recorded TaskEvents, shim)."""
    from drcode.core.pipeline_agent_run import PipelineAgentRunLayer
    from drcode.models import TaskEvent

    events: list[TaskEvent] = []

    class _Shim:
        _agent_turn_failed = PipelineAgentRunLayer._agent_turn_failed

        def __init__(self) -> None:
            self.manager = manager
            self.notifier = _Notifier()
            self._agent_generations: dict[str, int] = {}
            self._agent_failed: set[str] = set()
            self._agent_dead: set[str] = set()

        def _show_event(self, task: Any, text: str, *, kind: str = "system") -> None:
            events.append(TaskEvent(kind=kind, text=text))

        def _drop_stream_preview(self, task_id: str, generation: int) -> None: ...

        def _backdate_consumed_prompt(self, *args: Any) -> None: ...

        def _persist_task_messages(self, *args: Any) -> None: ...

    shim = _Shim()
    shim._agent_turn_failed(  # type: ignore[arg-type]
        task,
        task.id,
        None,  # run
        [],  # consumed
        None,  # content
        0,  # generation (no preview to drop)
        error,
    )
    return events, shim


def test_turn_failed_writes_explanation_then_raw_event(project_root: Any) -> None:
    from drcode.models import TaskStatus
    from drcode.task_manager import TaskManager

    manager = TaskManager(project_root)
    task = manager.create("t", "the task")
    task.last_model_key = "openai/claude-sonnet-4"
    error = ContentFilterError(
        "Content filter triggered. Finish reason: 'content_filter'",
        body=_incident_body(),
    )
    events, shim = _turn_failed_shim(manager, task, error)
    assert len(events) == 2
    explanation_event, raw_event = events
    assert explanation_event.kind == "error"
    assert "content filter" in explanation_event.text.lower()
    assert "output tokens: 0" in explanation_event.text
    assert raw_event.kind == "system"
    assert raw_event.text.startswith("ContentFilterError:")
    assert "finish_reason" in raw_event.text  # the raw JSON dump
    # The failure bookkeeping is untouched: requeued, attempt unfinished,
    # session exclusion set (no dead mark — the failure is not
    # deterministic).
    assert task.unfinished is True
    assert task.status is TaskStatus.QUEUED
    assert task.id in shim._agent_failed
    assert task.id not in shim._agent_dead


def test_turn_failed_generic_error_still_reports_headline_and_raw(
    project_root: Any,
) -> None:
    from drcode.task_manager import TaskManager

    manager = TaskManager(project_root)
    task = manager.create("t", "the task")
    error = ValueError("something structurally weird")
    events, _shim = _turn_failed_shim(manager, task, error)
    assert len(events) == 2
    assert events[0].kind == "error"
    assert events[0].text.startswith("ValueError: something structurally weird")
    assert events[1].text.startswith("ValueError: ")


def test_turn_failed_context_overflow_keeps_specialized_branch_only(
    project_root: Any,
) -> None:
    from drcode.models import TaskStatus
    from drcode.task_manager import TaskManager

    manager = TaskManager(project_root)
    task = manager.create("t", "the task")
    error = ModelHTTPError(
        400, "gpt-5", body="maximum context length exceeded, 100 > 10"
    )
    events, shim = _turn_failed_shim(manager, task, error)
    # Raw event + the DEDICATED context-overflow event — no generic
    # HTTP-400 report duplicated on top.
    assert len(events) == 2
    assert events[0].text.startswith("ModelHTTPError:")
    assert "exceeds the model's context" in events[1].text
    assert task.id in shim._agent_dead
    assert task.status is TaskStatus.QUEUED


# -- first-request content-filter auto-retry ---------------------------------------


def _refusal() -> Any:
    """The ContentFilterError pydantic-ai raises for a refused response
    (finish_reason=content_filter), thrown from the scripted model."""
    return ContentFilterError(
        "Content filter triggered. Finish reason: 'refusal'",
        body=_incident_body(),
    )


@pytest.fixture
def filter_app(project_root: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    from drcode import agent_model
    from drcode.tui.app import DrCodeApp
    from tests.network_mocks import ScriptedState

    monkeypatch.setenv("DRCODE_MODEL", "mock-model")
    monkeypatch.setenv("DRCODE_API_KEY", "mock-key")
    monkeypatch.setenv("DRCODE_BASE_URL", "http://127.0.0.1:1/v1")
    state = ScriptedState()
    monkeypatch.setattr(
        agent_model, "build_model", lambda cfg, announce_wait=None: state.model()
    )
    app = DrCodeApp(project_root)
    delays: list[float] = []

    def fake_set_timer(delay: float, callback: Any, *a: Any, **kw: Any) -> None:
        delays.append(delay)
        app.call_later(callback, *a, **kw)

    monkeypatch.setattr(app, "set_timer", fake_set_timer)
    return app, state, delays


async def test_content_filter_first_request_is_retried_in_place(
    filter_app: Any,
) -> None:
    from drcode.models import TaskKind, TaskStatus
    from tests.network_mocks import event_texts, text_response, wait_until

    app, state, delays = filter_app
    task = app.manager.create("t", "do work", kind=TaskKind.RESEARCH)
    state.steps = [_refusal(), text_response("done")]
    async with app.run_test() as pilot:
        await pilot.pause()
        await wait_until(
            lambda: task.status is TaskStatus.COMPLETED,
            pilot,
            what="task completed on the second attempt",
        )
    texts = event_texts(task)
    assert any("stochastic" in t and "retry 1/1" in t for t in texts)
    # No failure path: no error event, no requeue exclusion.
    assert not any(t.startswith("ContentFilterError") for t in texts)
    assert task.id not in app._agent_failed
    assert state.calls == ["do work", "do work"]
    assert delays == [5.0]
    assert task.id not in app._agent_filter_retries


async def test_content_filter_retry_budget_exhausted_falls_through_to_failure(
    filter_app: Any,
) -> None:
    from drcode.models import TaskKind, TaskStatus
    from tests.network_mocks import event_texts, wait_until

    app, state, _delays = filter_app
    task = app.manager.create("t", "do work", kind=TaskKind.RESEARCH)
    state.steps = [_refusal(), _refusal()]
    async with app.run_test() as pilot:
        await pilot.pause()
        await wait_until(
            lambda: task.id in app._agent_failed,
            pilot,
            what="task failed after the retry budget ran out",
        )
    assert task.status is TaskStatus.QUEUED
    assert len(state.calls) >= 2
    texts = event_texts(task)
    # Exactly one automatic retry before the first failure (the failed-queue
    # rescue may re-run the task afterwards — that is a new run).
    first_failure = next(
        i for i, t in enumerate(texts) if t.startswith("ContentFilterError")
    )
    assert (
        sum(
            "retrying the same history automatically" in t
            for t in texts[:first_failure]
        )
        == 1
    )
    # The exhausted-retry explanation: no false "same way" prediction.
    explanation = [
        t for t in texts if "content filter" in t.lower() and "stochastic" in t
    ]
    assert any("same way" not in t.lower() for t in explanation)


async def test_content_filter_after_tool_calls_is_not_retried(
    filter_app: Any,
) -> None:
    from drcode.models import TaskKind, TaskStatus
    from tests.network_mocks import event_texts, tool_response, wait_until

    app, state, delays = filter_app
    task = app.manager.create("t", "do work", kind=TaskKind.RESEARCH)
    state.steps = [tool_response("read_file", {"path": "README.md"}), _refusal()]
    async with app.run_test() as pilot:
        await pilot.pause()
        await wait_until(
            lambda: task.id in app._agent_failed,
            pilot,
            what="mid-run refusal failed the turn",
        )
    assert task.status is TaskStatus.QUEUED
    assert len(state.calls) >= 2
    assert 5.0 not in delays  # no refusal-retry timer (60 s = failed-queue rescue)
    assert not any("retrying the same history" in t for t in event_texts(task))
