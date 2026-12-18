"""Pre-run forced compaction of a cold-resume transcript (project setting
`compaction_resume_min_tokens`, see core/pipeline_compaction.

When a task is re-activated after its previous run ended ≥ 5 minutes ago
(the provider's prefix cache has burnt out) and its dev/research
transcript fill exceeds the token threshold, the transcript is
force-compacted BEFORE the first turn. Every gate below asserts the
negative branches too: the ordinary threshold gate behavior must be
untouched when any condition fails."""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from drcode import agent_model
from drcode.agent import is_summary_message, serialize_messages
from drcode.core.pipeline_compaction import COMPACTION_RETRY_COOLDOWN_TURNS
from drcode.models import TaskKind, TaskStatus
from drcode.providers import AgentRole
from drcode.transcript import last_context_tokens
from drcode.tui.app import DrCodeApp
from tests.network_mocks import (
    ScriptedState,
    api_error,
    event_texts,
    function_model,
    last_user_text,
    text_response,
    wait_until,
)

# -- fixtures ---------------------------------------------------------------------


@pytest.fixture
def configured_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """A configured (but never contacted) model endpoint: the model layer
    is mocked — a real dial must never happen."""
    monkeypatch.setenv("DRCODE_MODEL", "mock-model")
    monkeypatch.setenv("DRCODE_API_KEY", "mock-key")
    monkeypatch.setenv("DRCODE_BASE_URL", "http://127.0.0.1:1/v1")


@pytest.fixture
def app(project_root: Path, configured_env: None) -> DrCodeApp:
    return DrCodeApp(project_root)


@pytest.fixture
def scripted(monkeypatch: pytest.MonkeyPatch) -> ScriptedState:
    """Every agent drcode builds (coding, research, compaction alike) is a
    FunctionModel consuming `state.steps`."""
    state = ScriptedState()
    monkeypatch.setattr(
        agent_model, "build_model", lambda cfg, announce_wait=None: state.model()
    )
    return state


@pytest.fixture
def wide_compaction(monkeypatch: pytest.MonkeyPatch) -> None:
    """The COMPACTION role resolves with a huge window: the rendered prompt
    fits, so these tests exercise the LLM summarizer path."""
    real = DrCodeApp.resolved_config

    def resolved(self: DrCodeApp, role: AgentRole):  # type: ignore[no-untyped-def]
        cfg = real(self, role)
        if role is AgentRole.COMPACTION:
            return cfg.model_copy(update={"max_context_tokens": 200_000})
        return cfg

    monkeypatch.setattr(DrCodeApp, "resolved_config", resolved)


def _seed_task(
    app: DrCodeApp, fill_tokens: int, kind: TaskKind = TaskKind.RESEARCH
) -> Any:
    """A task whose persisted transcript reports a context fill of
    `fill_tokens` (the usage numbers are arbitrary — the fill reading is
    taken from the last response's usage, no tokenizer involved)."""
    from pydantic_ai.messages import (
        ModelRequest,
        ModelResponse,
        TextPart,
        UserPromptPart,
    )
    from pydantic_ai.usage import RequestUsage

    task = app.manager.create("docs", "do research", kind=kind)
    response = ModelResponse(
        parts=[TextPart("partial work")],
        usage=RequestUsage(input_tokens=fill_tokens, output_tokens=8),
    )
    task.messages = serialize_messages(
        [ModelRequest(parts=[UserPromptPart("do research")]), response]
    )
    app.manager.storage.save(task)
    return task


def _idle(app: DrCodeApp, task: Any, seconds: float) -> None:
    """Backdate the previous run's end so the gate sees the idle gap."""
    task.last_run_end = datetime.now(UTC) - timedelta(seconds=seconds)
    app.manager.storage.save(task)


def _pre_run_fills(task: Any) -> tuple[int, int]:
    """The (before, after) fill figures of the pre-run compaction event.

    "after" must always be a real number: the compacted transcript carries
    no usable usage (the LLM summarizer writes none at all; the mechanical
    floor keeps the STALE responses whose usage describes the pre-compaction
    size), so a usage-based reading reports `None` or the old fill."""
    line = next(t for t in event_texts(task) if "pre-run compaction: ≈" in t)
    assert "≈None" not in line, line
    match = re.search(r"≈(\d+) → ≈(\d+) tokens", line)
    assert match, line
    return int(match.group(1)), int(match.group(2))


def _tiny_compaction_window(monkeypatch: pytest.MonkeyPatch) -> None:
    """The COMPACTION role resolves with a window too small for even one
    minimal map-reduce slice: `_ChunkingImpossible` forces the mechanical
    floor (no summarizer call)."""
    real = DrCodeApp.resolved_config

    def resolved(self: DrCodeApp, role: AgentRole):  # type: ignore[no-untyped-def]
        cfg = real(self, role)
        if role is AgentRole.COMPACTION:
            return cfg.model_copy(update={"max_context_tokens": 1000})
        return cfg

    monkeypatch.setattr(DrCodeApp, "resolved_config", resolved)


# -- the gate fires ----------------------------------------------------------------


async def test_resume_compaction_fires_before_first_turn(
    app: DrCodeApp, scripted: ScriptedState, wide_compaction: None
) -> None:
    """Fill above the threshold + idle ≥ 5 min: the summarizer runs BEFORE
    the agent's first turn, and the run then proceeds over the compacted
    transcript."""
    app.settings.compaction_resume_min_tokens = 25_000
    task = _seed_task(app, 30_000)
    _idle(app, task, 400)
    app.manager.send(task.id, "continue")
    scripted.steps = [
        text_response("THE SUMMARY BODY"),
        text_response("final answer"),
    ]
    async with app.run_test() as pilot:
        await pilot.pause()
        await wait_until(
            lambda: task.status is TaskStatus.COMPLETED,
            pilot,
            what="research task completed",
        )

    # First model call was the summarizer (never the agent turn), second
    # the agent's own prompt. `calls` records ALL user-prompt text of a
    # request (history + new prompt), so substring assertions.
    assert len(scripted.calls) == 2
    assert "continue" in scripted.calls[1]
    assert "continue" not in scripted.calls[0]
    assert "partial work" in scripted.calls[0]  # summarizer saw the transcript
    # The transcript the agent run resumed over contains the summary.
    assert any(is_summary_message(m) for m in task.messages)
    # Service events name the start and the outcome (with both fills).
    texts = event_texts(task)
    assert any("compacting history before the run" in t for t in texts)
    assert any("pre-run compaction: ≈" in t and "→" in t for t in texts)
    # The "after" fill is a real number and smaller than the "before" one:
    # the summarized transcript carries no usage at all (verbatim prompts +
    # one synthetic summary request), so a usage-based reading said `None`.
    before, after = _pre_run_fills(task)
    assert after < before
    # The run's own end re-stamped the transcript-write stamp.
    assert task.last_run_end is not None


async def test_mechanical_pre_run_compaction_reports_shrunk_fill(
    app: DrCodeApp, scripted: ScriptedState, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The mechanical floor keeps the OLD responses (and their usage) at the
    tail of the trimmed transcript: a usage-based "after" reported the fill
    from BEFORE the compaction. The reported "after" is the real size of the
    trimmed transcript."""
    _tiny_compaction_window(monkeypatch)
    app.settings.compaction_resume_min_tokens = 25_000
    task = _seed_task(app, 711_046)
    _idle(app, task, 400)

    async with app.run_test() as pilot:
        await pilot.pause()
        await app._maybe_compact_after_idle(task)
        await pilot.pause()

    texts = event_texts(task)
    assert any("Context compacted mechanically" in t for t in texts)
    before, after = _pre_run_fills(task)
    assert before == 711_046 + 8  # the seeded usage: input + output
    # The stale usage is still the trimmed transcript's last response —
    # exactly the value that used to be printed as the "after" fill.
    assert last_context_tokens(task.messages) == before
    assert after < before


# -- the gate stays silent ----------------------------------------------------------


@pytest.mark.parametrize("threshold", [0, 19_999])
async def test_disabled_below_minimum_tokens(
    app: DrCodeApp,
    scripted: ScriptedState,
    monkeypatch: pytest.MonkeyPatch,
    threshold: int,
) -> None:
    """0 (the default) and anything below 20000 keep the feature off —
    even with a huge fill and a long idle."""
    app.settings.compaction_resume_min_tokens = threshold
    task = _seed_task(app, 30_000)
    task.last_run_end = datetime.now(UTC) - timedelta(seconds=400)
    app.manager.storage.save(task)
    app.manager.send(task.id, "continue")
    scripted.steps = [text_response("done")]
    async with app.run_test() as pilot:
        await pilot.pause()
        await wait_until(
            lambda: task.status is TaskStatus.COMPLETED,
            pilot,
            what=f"task completed (threshold={threshold})",
        )
    # Exactly one model call — the agent's own turn; no summary.
    assert len(scripted.calls) == 1 and scripted.calls[0].endswith("continue"), (
        threshold
    )
    assert not any(is_summary_message(m) for m in task.messages)
    assert not any("pre-run compaction" in t for t in event_texts(task))


async def test_no_compaction_below_threshold_fill(
    app: DrCodeApp, scripted: ScriptedState, wide_compaction: None
) -> None:
    """Feature on, idle long — but the fill is at/below the threshold: no
    pre-run compaction."""
    app.settings.compaction_resume_min_tokens = 25_000
    task = _seed_task(app, 20_000)
    _idle(app, task, 400)
    app.manager.send(task.id, "continue")
    scripted.steps = [text_response("done")]
    async with app.run_test() as pilot:
        await pilot.pause()
        await wait_until(
            lambda: task.status is TaskStatus.COMPLETED, pilot, what="done"
        )
    assert len(scripted.calls) == 1 and scripted.calls[0].endswith("continue")
    assert not any(is_summary_message(m) for m in task.messages)


async def test_no_compaction_on_short_idle(
    app: DrCodeApp, scripted: ScriptedState, wide_compaction: None
) -> None:
    """The pause is under 5 minutes: the cache may still be warm — no
    pre-run compaction, even with a huge fill."""
    app.settings.compaction_resume_min_tokens = 25_000
    task = _seed_task(app, 30_000)
    _idle(app, task, 60)
    app.manager.send(task.id, "continue")
    scripted.steps = [text_response("done")]
    async with app.run_test() as pilot:
        await pilot.pause()
        await wait_until(
            lambda: task.status is TaskStatus.COMPLETED, pilot, what="done"
        )
    assert len(scripted.calls) == 1 and scripted.calls[0].endswith("continue")
    assert not any(is_summary_message(m) for m in task.messages)


async def test_no_compaction_on_first_activation(
    app: DrCodeApp, scripted: ScriptedState, wide_compaction: None
) -> None:
    """No previous run ever wrote the transcript (`last_run_end` None):
    nothing to warm up — no pre-run compaction."""
    app.settings.compaction_resume_min_tokens = 25_000
    task = _seed_task(app, 30_000)
    assert task.last_run_end is None
    app.manager.send(task.id, "continue")
    scripted.steps = [text_response("done")]
    async with app.run_test() as pilot:
        await pilot.pause()
        await wait_until(
            lambda: task.status is TaskStatus.COMPLETED, pilot, what="done"
        )
    assert len(scripted.calls) == 1 and scripted.calls[0].endswith("continue")
    assert not any(is_summary_message(m) for m in task.messages)


# -- failure handling -----------------------------------------------------------------


async def test_summarizer_failure_degrades_to_uncompressed_run(
    app: DrCodeApp, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A broken summarizer is never fatal: the gate logs an event and the
    transcript stays untouched. A TRANSIENT failure (plain ModelAPIError)
    arms the cooldown re-arm instead of the permanent latch — the gate
    stays closed (no futile retry on every activation) until the cooldown
    ticks down; the NEXT activation during the cooldown is a no-op."""

    def failing(messages: list, info: Any) -> Any:
        raise api_error("Connection error.")

    monkeypatch.setattr(
        agent_model,
        "build_model",
        lambda cfg, announce_wait=None: function_model(failing),
    )
    app.settings.compaction_resume_min_tokens = 25_000
    task = _seed_task(app, 30_000)
    _idle(app, task, 400)

    async with app.run_test() as pilot:
        await pilot.pause()
        await app._maybe_compact_after_idle(task)
        await pilot.pause()

        texts = event_texts(task)
        assert any("Pre-run compaction failed" in t for t in texts)
        assert not any(is_summary_message(m) for m in task.messages)
        # Transient classification: cooldown armed, gate closed, the
        # permanent latch NOT set.
        assert task.id in app._compaction_transient_cooldown
        assert task.id not in app._compaction_failed
        assert not app._compaction_gate_open(task)

        # The degraded latch: a second activation attempt is a no-op.
        events_before = len(task.events)
        await app._maybe_compact_after_idle(task)
        await pilot.pause()
        assert len(task.events) == events_before
        assert not any(is_summary_message(m) for m in task.messages)

        # The cooldown ticks down (the run's gates tick it); at zero the
        # gate re-arms and a later activation may retry the summarizer.
        for _ in range(COMPACTION_RETRY_COOLDOWN_TURNS):
            app._compaction_cooldown_tick(task)
        assert app._compaction_gate_open(task)
        assert any("re-armed after cooldown" in t for t in event_texts(task))


# -- summarizer context-overflow recovery (single-shot) -------------------------------


def _overflow_error(input_tokens: int | None) -> Exception:
    """The gateway's deterministic context-overflow 400 (the #927c97e0
    incident shape): a ModelRequestRejectedError whose message matches the
    overflow markers, with the `status_code` attached duck-typed the way
    `_http_status_of` reads it. `input_tokens` rides as the OpenAI-style
    counts when the body carries them."""
    from pydantic_ai.exceptions import ModelRequestRejectedError

    counts = (
        ""
        if input_tokens is None
        else f" However, you requested {input_tokens + 1000} tokens "
        f"({input_tokens} in the messages, 1000 in the completion)."
    )
    error = ModelRequestRejectedError(
        model_name="mock-model",
        message="Requested token count exceeds the model's maximum context "
        f"length of 10000 tokens.{counts}",
    )
    # `_http_status_of` reads the status duck-typed off the attribute (the
    # real gateway error carries it; pydantic-ai's class does not declare
    # it, hence the ignore).
    error.status_code = 400  # type: ignore[attr-defined]
    return error


def _transcript_task(app: DrCodeApp, prompt: str) -> Any:
    """A task whose transcript is the given prompt plus one small response
    (for direct _summarize_history calls; the fill figures are irrelevant
    here — the summarizer is invoked directly)."""
    from pydantic_ai.messages import (
        ModelRequest,
        ModelResponse,
        TextPart,
        UserPromptPart,
    )
    from pydantic_ai.usage import RequestUsage

    task = app.manager.create("docs", "", kind=TaskKind.RESEARCH)
    task.messages = serialize_messages(
        [
            ModelRequest(parts=[UserPromptPart(prompt)]),
            ModelResponse(
                parts=[TextPart("partial work")],
                usage=RequestUsage(input_tokens=500, output_tokens=8),
            ),
        ]
    )
    return task


async def test_summarizer_overflow_retries_single_shot_with_clamped_reserve(
    project_root: Path, configured_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A deterministic context-overflow 400 on the single-shot summarizer
    call with a SMALL actual input: the completion reserve is clamped to
    (window − actual input − safety margin) and the SAME single-shot prompt
    is retried with it — the #927c97e0 incident (179757 input + 100000
    reserve > the 262144 window) instead of map-reduce or the mechanical
    floor."""
    monkeypatch.setenv("DRCODE_MAX_CONTEXT_TOKENS", "10000")
    monkeypatch.setenv("DRCODE_MAX_TOKENS", "4000")

    seen: list[tuple[str, int | None]] = []

    def summarizer(messages: list, info: Any) -> Any:
        assert info.model_settings is not None
        seen.append((last_user_text(messages), info.model_settings.get("max_tokens")))
        if len(seen) == 1:
            raise _overflow_error(input_tokens=6000)
        return text_response("THE SUMMARY BODY")

    monkeypatch.setattr(
        agent_model,
        "build_model",
        lambda cfg, announce_wait=None: function_model(summarizer),
    )

    app = DrCodeApp(project_root)
    task = _transcript_task(app, "word " * 400)
    async with app.run_test() as pilot:
        await pilot.pause()
        summary = await app._summarize_history(task, task.messages)

    assert summary == "THE SUMMARY BODY"
    # Two calls of the SAME single-shot prompt (no map-reduce): the first
    # with the configured 4000, the retry with the clamped reserve.
    assert [prompt for prompt, _ in seen] == [seen[0][0], seen[0][0]]
    assert seen[0][1] == 4000
    assert seen[1][1] == 10_000 - 6000 - DrCodeApp._OVERFLOW_RETRY_MARGIN_TOKENS


async def test_summarizer_overflow_falls_through_to_map_reduce(
    project_root: Path, configured_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A context-overflow 400 whose actual input leaves NO sensible
    completion reserve (window − input − margin is under the minimum
    meaningful summary): the existing map-reduce branch takes over — no
    doomed single-shot retry, and the summary still lands."""
    monkeypatch.setenv("DRCODE_MAX_CONTEXT_TOKENS", "10000")
    monkeypatch.setenv("DRCODE_MAX_TOKENS", "4000")

    calls = {"single": 0, "map": 0, "reduce": 0}

    def summarizer(messages: list, info: Any) -> Any:
        prompt = last_user_text(messages)
        if "<partial-summaries>" in prompt:
            calls["reduce"] += 1
            return text_response("FINAL MERGED SUMMARY")
        if calls["map"] == 0 and calls["single"] == 0:
            calls["single"] += 1
            # 10000 − 9800 − margin < the minimum meaningful reserve.
            raise _overflow_error(input_tokens=9800)
        calls["map"] += 1
        return text_response(f"PARTIAL {calls['map']}")

    monkeypatch.setattr(
        agent_model,
        "build_model",
        lambda cfg, announce_wait=None: function_model(summarizer),
    )

    app = DrCodeApp(project_root)
    task = _transcript_task(app, "long task " * 800)
    async with app.run_test() as pilot:
        await pilot.pause()
        summary = await app._summarize_history(task, task.messages)

    assert summary == "FINAL MERGED SUMMARY"
    # One single-shot attempt (rejected), then the slice + the merge.
    assert calls == {"single": 1, "map": 1, "reduce": 1}
    assert any("map-reduce" in t for t in event_texts(task))


# -- role resolution --------------------------------------------------------------------


async def test_research_task_compacts_with_research_role(
    app: DrCodeApp,
    scripted: ScriptedState,
    wide_compaction: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A research task (out of awaiting-clarification — the same run_agent
    path) compacts against the RESEARCH role's resolved config."""
    captured: dict[str, AgentRole] = {}
    real = DrCodeApp._compact_transcript

    async def spy(
        self: DrCodeApp,
        messages: list,
        *,
        summary_role: AgentRole,
        task: Any,
        what: str,
        **kwargs: Any,
    ):
        captured["role"] = summary_role
        return await real(
            self, messages, summary_role=summary_role, task=task, what=what, **kwargs
        )

    monkeypatch.setattr(DrCodeApp, "_compact_transcript", spy)
    app.settings.compaction_resume_min_tokens = 25_000
    task = _seed_task(app, 30_000, kind=TaskKind.RESEARCH)
    _idle(app, task, 400)
    app.manager.send(task.id, "continue")
    scripted.steps = [text_response("SUMMARY"), text_response("done")]
    async with app.run_test() as pilot:
        await pilot.pause()
        await wait_until(
            lambda: task.status is TaskStatus.COMPLETED, pilot, what="done"
        )

    assert captured.get("role") is AgentRole.RESEARCH
    assert any(is_summary_message(m) for m in task.messages)


# -- the run-end stamp --------------------------------------------------------------------


async def test_run_stamps_last_run_end(app: DrCodeApp, scripted: ScriptedState) -> None:
    """Every run exit path stamps `Task.last_run_end` in the worker's
    finally (here: the normal end) — the value the next activation's gate
    measures the idle gap against."""
    task = _seed_task(app, 100)
    assert task.last_run_end is None
    app.manager.send(task.id, "continue")
    scripted.steps = [text_response("done")]
    async with app.run_test() as pilot:
        await pilot.pause()
        await wait_until(
            lambda: task.status is TaskStatus.COMPLETED, pilot, what="done"
        )
    assert task.last_run_end is not None
    assert (datetime.now(UTC) - task.last_run_end).total_seconds() < 120


# -- the mid-run persist stamp (the crash guard) -------------------------------------


def test_persist_stamp_guarded_by_generation(app: DrCodeApp) -> None:
    """Every node-boundary persist re-stamps `last_run_end` — but a
    SUPERSEDED run (its generation no longer the task's newest) must not
    re-stamp over a newer run, same guard the worker's finally uses."""
    task = _seed_task(app, 100)
    app._agent_generations[task.id] = 5
    stale = datetime.now(UTC) - timedelta(seconds=400)

    class _FakeRun:
        def all_messages(self) -> list[Any]:  # pragma: no cover - trivial
            return []

    task.last_run_end = stale
    app._persist_task_messages(task, _FakeRun(), 5)  # type: ignore[arg-type]
    fresh = task.last_run_end
    assert fresh is not None and fresh > stale
    # A superseded run persists its transcript but never re-stamps.
    app._persist_task_messages(task, _FakeRun(), 4)  # type: ignore[arg-type]
    assert task.last_run_end is fresh


async def test_crash_restart_gate_sees_fresh_idle(
    app: DrCodeApp,
    scripted: ScriptedState,
    wide_compaction: None,
    monkeypatch: pytest.MonkeyPatch,
    project_root: Path,
) -> None:
    """The process dies mid-run (kill/OOM): the worker's finally never
    executes and the pre-fix disk stamp stayed at the PREVIOUS run's end —
    the idle gate then "measured" a huge fake gap and force-compacted a
    still cache-warm transcript.

    Emulation: the first node-boundary persist lands (fresh disk stamp),
    then the run's generation is bumped so the finally's guarded stamp is
    suppressed — the exact disk state a killed process leaves. A
    restarted app must measure the idle from the persist stamp: under
    RESUME_COMPACTION_MIN_IDLE_SECONDS the gate stays silent despite the
    fill being far above the threshold."""
    # The previous life runs with the feature OFF (default threshold 0):
    # its pre-run gate must not interfere — the crash happens mid-run.
    task = _seed_task(app, 30_000)
    stale = datetime.now(UTC) - timedelta(seconds=400)
    task.last_run_end = stale
    app.manager.storage.save(task)

    real_persist = DrCodeApp._persist_task_messages
    persisted: list[datetime] = []

    def crash_after_first_persist(
        self: DrCodeApp,
        task: Any,
        run: Any,
        generation: int | None = None,
    ) -> None:
        real_persist(self, task, run, generation)
        if run is not None:
            persisted.append(task.last_run_end)
            # The crash: every later guarded stamp (the worker's
            # finally) is suppressed — as if the process died here.
            self._agent_generations[task.id] = (
                self._agent_generations.get(task.id, 0) + 1
            )

    monkeypatch.setattr(DrCodeApp, "_persist_task_messages", crash_after_first_persist)
    app.manager.send(task.id, "continue")
    scripted.steps = [text_response("partial work")]
    async with app.run_test() as pilot:
        await pilot.pause()
        await wait_until(lambda: bool(persisted), pilot, what="first node persist")
        await pilot.pause()

    assert persisted, "the run never reached a node-boundary persist"
    assert persisted[0] > stale

    # Restart: the feature is now on (persisted, so the fresh app reads
    # it from disk) and a fresh app over the same project root reads the
    # task metadata — the stamp must be the persist's, not the stale
    # pre-run one.
    app.settings.compaction_resume_min_tokens = 25_000
    app.settings_store.save(app.settings)
    app2 = DrCodeApp(project_root)
    task2 = app2.manager.tasks[task.id]
    assert task2.last_run_end is not None
    assert task2.last_run_end > stale
    assert (datetime.now(UTC) - task2.last_run_end).total_seconds() < 300

    calls_before = len(scripted.calls)
    scripted.steps = [text_response("SUMMARY")]
    async with app2.run_test() as pilot:
        await pilot.pause()
        await app2._maybe_compact_after_idle(task2)
        await pilot.pause()
    # Fresh idle → the gate never ran: no summarizer call, no summary,
    # no pre-run compaction event.
    assert len(scripted.calls) == calls_before
    assert not any(is_summary_message(m) for m in task2.messages)
    assert not any("pre-run compaction" in t for t in event_texts(task2))


# -- settings plumbing ---------------------------------------------------------------------


def test_settings_validator_clamps_junk() -> None:
    """Junk in settings.json degrades to the disabled default instead of
    invalidating the whole file; negatives clamp to 0."""
    from drcode.settings import ProjectSettings

    assert ProjectSettings.model_validate({}).compaction_resume_min_tokens == 0
    assert (
        ProjectSettings.model_validate(
            {"compaction_resume_min_tokens": 25_000}
        ).compaction_resume_min_tokens
        == 25_000
    )
    assert (
        ProjectSettings.model_validate(
            {"compaction_resume_min_tokens": -5}
        ).compaction_resume_min_tokens
        == 0
    )
    assert (
        ProjectSettings.model_validate(
            {"compaction_resume_min_tokens": "garbage"}
        ).compaction_resume_min_tokens
        == 0
    )
