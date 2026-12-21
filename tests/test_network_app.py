"""App-level network-interaction tests: the real TUI pipeline (run_agent /
run_tester workers, the _advance gate, retry bookkeeping) with the model
layer stubbed out.

Two failure surfaces are simulated:
- scripted model errors (FunctionModel raising ModelHTTPError/ModelAPIError
  on cue) — the model request path;
- a mocked httpx.AsyncClient for the connection-probe worker (_check_model).

Rate-limit and tester retry timers are fired immediately (the real backoff
delays are recorded instead of slept), so the tests stay fast while the
full retry bookkeeping runs for real. Outage-mode tests record the
probe-gated retry ticks instead of running the TCP-probe loop (the probe
itself gets dedicated tests).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any, cast

import httpx
import pytest

from drcode import agent_model
from drcode.agent import (
    ends_with_open_request,
    extract_display,
    is_summary_message,
    last_context_tokens,
    serialize_messages,
)
from drcode.core import pipeline as pipeline_module
from drcode.core import pipeline_agent_run, pipeline_deps, pipeline_net, pipeline_tester
from drcode.core.pipeline_compaction import (
    COMPACTION_RETRY_COOLDOWN_TURNS,
    COMPACTION_TRANSIENT_MAX_STREAK,
)
from drcode.core.usage import NETWORK_RETRIES
from drcode.models import TaskKind, TaskStatus, VerificationStatus
from drcode.providers import AgentRole
from drcode.tui.app import DrCodeApp
from tests.network_mocks import (
    ScriptedState,
    api_error,
    event_texts,
    function_model,
    http_error,
    mock_openai_model,
    status_handler,
    text_response,
    tool_response,
    wait_until,
)

# -- fixtures ---------------------------------------------------------------------


@pytest.fixture
def configured_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """A configured (but never contacted) model endpoint. The base URL
    points at a black-hole port: nothing must dial it — the model layer is
    mocked — but a real dial fails instantly instead of hanging."""
    monkeypatch.setenv("DRCODE_MODEL", "mock-model")
    monkeypatch.setenv("DRCODE_API_KEY", "mock-key")
    monkeypatch.setenv("DRCODE_BASE_URL", "http://127.0.0.1:1/v1")


@pytest.fixture
def net_app(project_root: Path, configured_env: None) -> DrCodeApp:
    return DrCodeApp(project_root)


@pytest.fixture
def net_app_small_ctx(
    project_root: Path, configured_env: None, monkeypatch: pytest.MonkeyPatch
) -> DrCodeApp:
    monkeypatch.setenv("DRCODE_MAX_CONTEXT_TOKENS", "1000")
    return DrCodeApp(project_root)


@pytest.fixture
def scripted(monkeypatch: pytest.MonkeyPatch) -> ScriptedState:
    """The model layer of every agent drcode builds (coding, tester and
    compaction alike) is a FunctionModel consuming `state.steps`."""
    state = ScriptedState()
    monkeypatch.setattr(
        agent_model, "build_model", lambda cfg, announce_wait=None: state.model()
    )
    return state


@pytest.fixture
def wide_compaction(monkeypatch: pytest.MonkeyPatch) -> None:
    """The COMPACTION role resolves with a huge window: the rendered prompt
    fits, so these tests exercise the LLM summarizer path. (With the
    small-ctx fixture's 1000-token window everywhere, the pre-flight check
    of the mechanical compaction floor would route every compaction through
    the LLM-free trim instead.)"""
    real = DrCodeApp.resolved_config

    def resolved(self: DrCodeApp, role: AgentRole):  # type: ignore[no-untyped-def]
        cfg = real(self, role)
        if role is AgentRole.COMPACTION:
            return cfg.model_copy(update={"max_context_tokens": 200_000})
        return cfg

    monkeypatch.setattr(DrCodeApp, "resolved_config", resolved)


@pytest.fixture
def instant_timers(net_app: DrCodeApp, monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Fire retry timers immediately, recording the requested backoff
    delays so tests can still assert on the backoff schedule."""
    delays: list[float] = []

    def fake_set_timer(
        delay: float, callback: Callable[[], Any], *args: Any, **kwargs: Any
    ) -> None:
        delays.append(delay)
        net_app.call_later(callback, *args, **kwargs)

    monkeypatch.setattr(net_app, "set_timer", cast(Any, fake_set_timer))
    return delays


# -- agent run: happy path ----------------------------------------------------------


async def test_queued_comments_merge_into_one_first_prompt(
    net_app: DrCodeApp, scripted: ScriptedState
) -> None:
    """The original brief plus comments typed before the run starts (while
    the task sat in the queue) reach the agent as ONE prompt, so it solves
    the task as a whole instead of one message per turn."""
    task = net_app.manager.create("t", "original brief", kind=TaskKind.RESEARCH)
    net_app.manager.send(task.id, "first comment")
    net_app.manager.send(task.id, "second comment")
    scripted.steps = [text_response("done")]
    async with net_app.run_test() as pilot:
        await pilot.pause()
        await wait_until(
            lambda: task.status is TaskStatus.COMPLETED,
            pilot,
            what="research task completed",
        )

    assert task.pending_input == []
    # Exactly one model round-trip, carrying the whole brief at once.
    assert len(scripted.calls) == 1
    assert scripted.calls[0] == "original brief\n\nfirst comment\n\nsecond comment"


async def test_agent_tool_roundtrip_completes_task(
    net_app: DrCodeApp, scripted: ScriptedState, project_root: Path
) -> None:
    (project_root / "README.md").write_text("hello readme")
    task = net_app.manager.create("docs", "summarize readme", kind=TaskKind.RESEARCH)
    scripted.steps = [
        tool_response("read_file", {"path": "README.md"}),
        text_response("readme says hello"),
    ]
    async with net_app.run_test() as pilot:
        await pilot.pause()
        await wait_until(
            lambda: task.status is TaskStatus.COMPLETED,
            pilot,
            what="research task completed",
        )

    assert task.pending_input == []
    assert scripted.calls == ["summarize readme", "summarize readme"]
    kinds = [p["part_kind"] for m in task.messages for p in m["parts"]]
    assert "tool-call" in kinds
    assert "tool-return" in kinds
    # No error events: the run was clean end to end.
    assert not [t for t in event_texts(task) if "failed" in t or "Error" in t]


async def test_research_task_builds_agent_with_research_role_config(
    project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run_agent resolves the role per task kind: a research task gets the
    RESEARCH role's resolved config (here a dedicated research custom
    model), so a project can serve research from a different endpoint than
    coding. No env override — the env layer would win for all roles."""
    from drcode.providers import AgentRole, CustomModelEntry, set_project_custom_model

    state = ScriptedState()
    monkeypatch.setattr(
        agent_model, "build_model", lambda cfg, announce_wait=None: state.model()
    )
    seen: list[tuple[str, str, str]] = []
    real_build_agent = pipeline_agent_run.build_agent

    def spy_build_agent(
        config: Any,
        *,
        kind: Any = TaskKind.FEATURE,
        root: Any = None,
        research_git: Any = None,
        subagent_limit: int = 0,
        subagent_gate: Any = None,
        task_id: Any = None,
        eviction_hint: bool = False,
        todo_supplier: Any = None,
        research_web_fetch: Any = None,
        code_index: bool = False,
        network_unrestricted: bool = False,
        local_network_allow: Any = None,
        announce_wait: Any = None,
        mcp_toolsets: Any = None,
        request_turns: Any = None,
        principles_digest: Any = None,
        skills_block: Any = None,
        tool_batch_limit: Any = None,
    ):
        seen.append((kind.value, config.model, config.base_url))
        kwargs = {"kind": kind, "root": root}
        if request_turns is not None:
            kwargs["request_turns"] = request_turns
        if mcp_toolsets is not None:
            kwargs["mcp_toolsets"] = mcp_toolsets
        if research_git is not None:
            kwargs["research_git"] = research_git
        if subagent_gate is not None:
            kwargs["subagent_gate"] = subagent_gate
        if task_id is not None:
            kwargs["task_id"] = task_id
        if eviction_hint:
            kwargs["eviction_hint"] = eviction_hint
        if todo_supplier is not None:
            kwargs["todo_supplier"] = todo_supplier
        if research_web_fetch is not None:
            kwargs["research_web_fetch"] = research_web_fetch
        if network_unrestricted:
            kwargs["network_unrestricted"] = network_unrestricted
        if announce_wait is not None:
            kwargs["announce_wait"] = announce_wait
        if principles_digest is not None:
            kwargs["principles_digest"] = principles_digest
        if skills_block is not None:
            kwargs["skills_block"] = skills_block
        if tool_batch_limit is not None:
            kwargs["tool_batch_limit"] = tool_batch_limit
        return real_build_agent(config, **kwargs)

    monkeypatch.setattr(pipeline_agent_run, "build_agent", spy_build_agent)
    set_project_custom_model(
        project_root,
        AgentRole.RESEARCH,
        CustomModelEntry(
            model="research-m",
            base_url="http://research/v1",
            max_context_tokens=12345,
        ),
    )
    set_project_custom_model(
        project_root,
        AgentRole.CODING,
        CustomModelEntry(model="coding-m", base_url="http://coding/v1"),
    )
    app = DrCodeApp(project_root)
    # Sanity: the two roles resolve independently.
    assert app.resolved_config(AgentRole.RESEARCH).model == "research-m"
    assert app.resolved_config(AgentRole.CODING).model == "coding-m"

    task = app.manager.create("r", "look around", kind=TaskKind.RESEARCH)
    state.steps = [text_response("analysis done")]
    async with app.run_test() as pilot:
        await pilot.pause()
        # The user catalog is empty — the first-start wizard is up even
        # though the project's own selection resolves; skip it (ESC): the
        # pipeline may start on the project's models.
        await pilot.press("escape")
        await pilot.pause()
        await wait_until(
            lambda: task.status is TaskStatus.COMPLETED,
            pilot,
            what="research task completed",
        )

    assert seen == [("research", "research-m", "http://research/v1")]


# -- agent run: rate limiting ---------------------------------------------------------


async def test_rate_limited_run_retries_then_waits_out_outage(
    net_app: DrCodeApp,
    scripted: ScriptedState,
    instant_timers: list[float],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """5 in-place retries within the budget (5s doubling to 60s), then the
    run enters outage mode instead of the old demote-and-exclude path: the
    task keeps its ACTIVE status and waits on the long outage backoff until
    the network recovers."""
    task = net_app.manager.create("limited", "do work", kind=TaskKind.RESEARCH)
    # 5 retries within the budget, then one more 429 that exhausts it.
    scripted.steps = [http_error(429) for _ in range(6)]
    # The outage tick is gated behind the TCP probe — record the scheduled
    # ticks instead of running the probe loop (the real tick is covered by
    # its own test below).
    ticks: list[tuple[str, Any]] = []

    def _record_tick(tid: str, role: AgentRole) -> None:
        ticks.append((tid, role))

    monkeypatch.setattr(net_app, "_outage_retry_tick", _record_tick)

    async with net_app.run_test() as pilot:
        await pilot.pause()
        await wait_until(
            lambda: net_app._agent_net_count.get(task.id, 0) == 6,
            pilot,
            what="retry budget exhausted, outage mode entered",
        )
        await pilot.pause()

        texts = event_texts(task)
        retries = [t for t in texts if t.startswith("Network error (ModelHTTPError)")]
        assert [f"retry {i}/5" in t for i, t in enumerate(retries, 1)] == [True] * 5
        # Backoff schedule 5s doubling capped at 60 within the budget, then
        # the outage schedule takes over (160s at attempt 6 — the cap is
        # NETWORK_OUTAGE_DELAY_MAX = 900 there).
        assert instant_timers == [5.0, 10.0, 20.0, 40.0, 60.0, 160.0]
        # Outage entry announced, no demotion, no session exclusion.
        assert any(
            t.startswith("Network outage: the model gateway has been unreachable")
            for t in texts
        )
        assert task.status is TaskStatus.ACTIVE
        assert task.id not in net_app._agent_failed
        assert net_app._outage_active()
        assert ticks == [(task.id, AgentRole.RESEARCH)]
        assert task.unfinished
        assert task.pending_input == []
        assert ends_with_open_request(task.messages)

        # Outage over: model answers now; the recovery wakes the waiting
        # task and the pipeline resumes the interrupted attempt.
        scripted.steps = [text_response("recovered answer")]
        net_app._recover_from_outage()
        await wait_until(
            lambda: task.status is TaskStatus.COMPLETED,
            pilot,
            what="task completed after outage recovery",
        )

    texts = event_texts(task)
    assert any("Network restored" in t for t in texts)
    assert not net_app._outage_active()
    assert net_app._agent_net_count.get(task.id) is None
    # Six failed attempts (each resumed without re-sending text) plus the
    # successful recovery call — no rescue round, no demotion.
    assert scripted.calls == ["do work"] * 7


async def test_network_retry_backdates_consumed_prompt_stamp(
    net_app: DrCodeApp,
    scripted: ScriptedState,
    instant_timers: list[float],
) -> None:
    """The FIRST request node died mid-flight: the consumed prompt is in
    the transcript with the CONSUMPTION stamp (the backdating lives in the
    node-completion bookkeeping, which the exception skipped) — the retry
    path must backdate it to the typing time before persisting, or the
    stamp is frozen wrong forever: the resumed attempt is a continuation
    turn with no consumed input, and the prompt renders below the service
    events that happened between typing and the first request
    (task e82147d2)."""
    task = net_app.manager.create("stamped", "do work", kind=TaskKind.RESEARCH)
    typed_at = task.pending_input[0].at
    # First attempt dies with a retryable transport error; the in-place
    # retry (instant timer) resumes the attempt and succeeds.
    scripted.steps = [api_error(), text_response("done")]
    async with net_app.run_test() as pilot:
        await pilot.pause()
        await wait_until(
            lambda: task.status is TaskStatus.COMPLETED,
            pilot,
            what="task completed after the network retry",
        )

    prompts = [
        part
        for msg in task.messages
        if msg.get("kind") == "request" or msg.get("role") == "request"
        for part in msg.get("parts", [])
        if part.get("part_kind") == "user-prompt" and part.get("content") == "do work"
    ]
    assert len(prompts) == 1
    # The part stamp (what the timeline sorts by) is the typing moment,
    # not the consumption/request-start moment.
    assert datetime.fromisoformat(prompts[0]["timestamp"]) == typed_at
    assert not task.unfinished


# -- agent run: connection outage -------------------------------------------------------


async def test_connection_outage_retried_then_outage_mode_and_recovery_resumes_it(
    net_app: DrCodeApp,
    scripted: ScriptedState,
    instant_timers: list[float],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task = net_app.manager.create("docs", "write the docs", kind=TaskKind.RESEARCH)
    # 5 in-place retries within the budget, then one more connection error
    # that exhausts it — the run enters outage mode instead of demoting.
    scripted.steps = [api_error("Connection error.") for _ in range(6)]

    def _noop_tick(tid: str, role: AgentRole) -> None:
        """The real tick (TCP probe + re-run) is covered by its own test —
        here the outage wait must simply hold."""

    monkeypatch.setattr(net_app, "_outage_retry_tick", _noop_tick)

    async with net_app.run_test() as pilot:
        await pilot.pause()
        await wait_until(
            lambda: (
                task.status is TaskStatus.ACTIVE
                and net_app._agent_net_count.get(task.id, 0) == 6
            ),
            pilot,
            what="task in outage mode after the retry budget ran out",
        )
        await pilot.pause()
        assert task.id not in net_app._agent_failed
        texts = event_texts(task)
        retries = [t for t in texts if t.startswith("Network error (ModelAPIError)")]
        assert [f"retry {i}/5" in t for i, t in enumerate(retries, 1)] == [True] * 5
        assert instant_timers == [5.0, 10.0, 20.0, 40.0, 60.0, 160.0]
        # The failure never fell through to the generic path (no bare
        # error event, no requeue, no rescue round).
        assert not any(t.startswith("ModelAPIError") for t in texts)
        assert net_app._failed_queue_rounds == 0
        # The consumed prompt lives in the sanitized transcript.
        assert len(task.messages) == 1
        assert ends_with_open_request(task.messages)

        # Outage over: model answers now; recovery un-blocks the task and
        # the pipeline resumes the interrupted attempt.
        scripted.steps = [text_response("recovered answer")]
        net_app._recover_from_outage()
        await wait_until(
            lambda: task.status is TaskStatus.COMPLETED,
            pilot,
            what="task completed after outage recovery",
        )

    assert [m["kind"] for m in task.messages] == ["request", "response"]
    assert [
        text for _, role, text in extract_display(task.messages) if role == "user"
    ] == ["write the docs"]
    # Six failed attempts (each resumed without re-sending text) and the
    # successful recovery call.
    assert scripted.calls == ["write the docs"] * 7


# -- tester run: network failure -------------------------------------------------------


async def test_tester_network_failure_retried_then_verification_passes(
    net_app: DrCodeApp, scripted: ScriptedState, instant_timers: list[float]
) -> None:
    task = net_app.manager.create("feature", "implement x", kind=TaskKind.FEATURE)
    scripted.steps = [
        text_response("work done"),  # development run
        api_error("Connection error."),  # tester round 1 dies
        tool_response("set_verification", {"success": True}),  # resumed round
        text_response("all checks passed"),
    ]

    async with net_app.run_test() as pilot:
        await pilot.pause()
        await wait_until(
            lambda: any("tester retry" in t for t in event_texts(task)),
            pilot,
            what="tester network retry logged",
        )
        assert task.status is TaskStatus.TESTING
        # The round is retried in place (like 429), not via the generic
        # failure backoff.
        assert task.id not in net_app._tester_fail_count

        # Fast-forward the retry window (the timer itself was recorded, not
        # slept) and let the pipeline resume the round.
        net_app._tester_retry_at[task.id] = time.monotonic() - 1
        net_app._advance()
        await wait_until(
            lambda: task.status is TaskStatus.COMPLETED,
            pilot,
            what="tester retry completed the task",
        )
        # The verification tool flips the status mid-run; the tester worker
        # keeps going (final summary request, re-render) — wait for it to
        # fully wind down before tearing the app down.
        await wait_until(
            lambda: not net_app.tester_running,
            pilot,
            what="tester worker fully finished",
        )

    assert task.verification is VerificationStatus.PASSED
    # The failed round was resumed in place — one testing round total.
    assert len(task.tester_messages) == 1
    retries = [
        t
        for t in event_texts(task)
        if t.startswith("Network error (ModelAPIError): tester retry")
    ]
    assert [f"retry {i}/5" in t for i, t in enumerate(retries, 1)] == [True]
    assert instant_timers == [5.0]
    assert task.id not in net_app._tester_fail_count
    assert task.id not in net_app._tester_retry_at


async def test_tester_network_outage_keeps_round_waiting_then_recovers(
    net_app: DrCodeApp,
    scripted: ScriptedState,
    instant_timers: list[float],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Six consecutive tester connection errors: the first five burn the
    in-budget retries, the sixth switches the round into outage mode — the
    task keeps TESTING (no generic-failure backoff, no round restart) until
    the recovery wakes it and the same round finishes."""
    task = net_app.manager.create("feature", "implement x", kind=TaskKind.FEATURE)
    scripted.steps = [
        text_response("work done"),  # development run
        *[api_error("Connection error.") for _ in range(6)],  # tester failures
        tool_response("set_verification", {"success": True}),  # resumed round
        text_response("all checks passed"),
    ]

    def _noop_tick(tid: str, role: AgentRole) -> None:
        """The real tick is covered by the probe-gate test below."""

    monkeypatch.setattr(net_app, "_outage_retry_tick", _noop_tick)

    async with net_app.run_test() as pilot:
        await pilot.pause()
        # The development run completes, the tester round starts and dies
        # on its first request (in-budget retry scheduled, timer recorded).
        await wait_until(
            lambda: net_app._tester_net_count.get(task.id, 0) == 1,
            pilot,
            what="first tester network failure",
        )
        # Drive the remaining retries manually: the recorded backoff
        # windows (5..60s) are expired by hand, then _advance re-dispatches
        # the tester — same pattern as the single-failure test above.
        for expected in range(2, 6):
            net_app._tester_retry_at[task.id] = time.monotonic() - 1
            net_app._advance()
            await wait_until(
                lambda expected=expected: (
                    net_app._tester_net_count.get(task.id, 0) == expected
                ),
                pilot,
                what=f"tester network retry {expected}",
            )
        # The sixth failure exhausts the budget → outage mode.
        net_app._tester_retry_at[task.id] = time.monotonic() - 1
        net_app._advance()
        await wait_until(
            lambda: net_app._tester_net_count.get(task.id, 0) == 6,
            pilot,
            what="tester retry budget exhausted, outage mode entered",
        )
        await pilot.pause()
        assert task.status is TaskStatus.TESTING
        assert net_app._outage_active()
        texts = event_texts(task)
        assert any(
            t.startswith("Network outage: the model gateway has been unreachable")
            for t in texts
        )
        # Outage schedule, not the generic tester-failure backoff (which
        # would cap at 300 and grow _tester_fail_count).
        assert instant_timers == [5.0, 10.0, 20.0, 40.0, 60.0, 160.0]
        assert task.id not in net_app._tester_fail_count

        # Network back: the recovery re-advances the pipeline and the SAME
        # round resumes as a continuation turn.
        net_app._recover_from_outage()
        await wait_until(
            lambda: task.status is TaskStatus.COMPLETED,
            pilot,
            what="testing round completed after outage recovery",
        )
        await wait_until(
            lambda: not net_app.tester_running,
            pilot,
            what="tester worker fully finished",
        )

    assert task.verification is VerificationStatus.PASSED
    # The outage never restarted the round: one testing round total.
    assert len(task.tester_messages) == 1
    assert any("Network restored" in t for t in event_texts(task))
    assert not net_app._outage_active()


# -- outage probe tick (TCP gate) ------------------------------------------------------


async def test_outage_probe_tick_gates_retry_on_connectivity(
    net_app: DrCodeApp,
    scripted: ScriptedState,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In outage mode the retry tick dials a cheap TCP connect first: while
    the gateway host is unreachable the tick only re-arms itself (no model
    request, no transcript churn); once the host answers, the run resumes
    and completes."""
    task = net_app.manager.create("docs", "write the docs", kind=TaskKind.RESEARCH)
    # Fast-forward into outage mode: pretend five failures already happened
    # (the counters are what the retry branch keys on) — the startup
    # promotion's run then fails once more and enters the outage branch.
    net_app._agent_net_count[task.id] = NETWORK_RETRIES
    scripted.steps = [api_error("Connection error.")]
    up = {"tcp": False}

    async def fake_reachable(base_url: str, timeout: float = 5.0) -> bool:
        return up["tcp"]

    monkeypatch.setattr(pipeline_net, "tcp_reachable", fake_reachable)

    async with net_app.run_test() as pilot:
        await pilot.pause()
        await wait_until(
            lambda: (
                net_app._agent_net_count.get(task.id, 0) == 6
                and any(t.startswith("Network outage") for t in event_texts(task))
            ),
            pilot,
            what="outage mode entered",
        )
        await pilot.pause()
        assert task.status is TaskStatus.ACTIVE
        calls_after_entry = len(scripted.calls)

        # Host still down: the tick re-arms the probe, nothing else happens.
        net_app._outage_retry_tick(task.id, AgentRole.RESEARCH)
        await pilot.pause()
        await pilot.pause()
        assert len(scripted.calls) == calls_after_entry
        assert task.status is TaskStatus.ACTIVE
        # The wait stays visible in the task status (retry_at moved forward).
        assert net_app._agent_net_retry_at.get(task.id, 0.0) > time.monotonic() - 1

        # Host back up: the tick resumes the run, which succeeds.
        up["tcp"] = True
        scripted.steps = [text_response("recovered answer")]
        net_app._outage_retry_tick(task.id, AgentRole.RESEARCH)
        await wait_until(
            lambda: task.status is TaskStatus.COMPLETED,
            pilot,
            what="task completed after the probe let the run through",
        )

    assert any("Network restored" in t for t in event_texts(task))
    assert net_app._agent_net_count.get(task.id) is None


async def test_failed_queue_rescue_waits_out_network_outage(
    net_app: DrCodeApp, scripted: ScriptedState
) -> None:
    """While an outage is in progress the failed-queue deadlock escape must
    not fire rescue rounds (they would only burn model requests against a
    gateway the probe knows is down); once the outage state clears, the
    rescue proceeds."""
    a = net_app.manager.create("a", "brief a", kind=TaskKind.RESEARCH)
    scripted.steps = [http_error(500)]
    # No instant timers: the immediate first rescue round runs (fails on
    # the empty script), the follow-up rounds stay behind their real backoff.
    async with net_app.run_test() as pilot:
        await pilot.pause()
        await wait_until(
            lambda: (
                a.status is TaskStatus.QUEUED
                and a.id in net_app._agent_failed
                and net_app._failed_queue_rounds == 1
            ),
            pilot,
            what="queue settled after the first rescue failed again",
        )
        await pilot.pause()

        # Outage in progress (some other task waits it out): the escape is
        # gated even with its backoff window expired.
        net_app._agent_net_count["ghost"] = NETWORK_RETRIES + 1
        net_app._failed_queue_retry_at = 0.0
        assert net_app._outage_active()
        assert net_app._promote_failed_queue() is None
        assert a.id in net_app._agent_failed  # not lifted

        # Outage over: the rescue lifts the exclusion and re-runs the task.
        net_app._agent_net_count.pop("ghost")
        scripted.steps = [text_response("done a")]
        net_app._advance()
        await wait_until(
            lambda: a.status is TaskStatus.COMPLETED,
            pilot,
            what="rescued task completed after the outage cleared",
        )


# -- outage helpers (unit) -------------------------------------------------------------


def test_network_retry_delay_outage_schedule() -> None:
    """In-budget schedule unchanged (5..60); the outage schedule keeps
    doubling past it, capped at NETWORK_OUTAGE_DELAY_MAX."""
    from drcode.core.usage import (
        NETWORK_OUTAGE_DELAY_MAX,
        _in_outage,
        _network_retry_delay,
    )

    assert [_network_retry_delay(i) for i in range(1, 6)] == [
        5.0,
        10.0,
        20.0,
        40.0,
        60.0,
    ]
    assert [_network_retry_delay(i, outage=True) for i in range(6, 10)] == [
        160.0,
        320.0,
        640.0,
        NETWORK_OUTAGE_DELAY_MAX,
    ]
    assert _network_retry_delay(20, outage=True) == NETWORK_OUTAGE_DELAY_MAX
    assert [_in_outage(i) for i in (1, 5)] == [False, False]
    assert [_in_outage(i) for i in (6, 20)] == [True, True]


async def test_tcp_reachable() -> None:
    """A listening port is reachable, a refused one is not, and an
    unparseable URL degrades to reachable (never block a working setup on
    a probe bug)."""
    import socket

    from drcode.core.usage import tcp_reachable

    # Refused: nothing listens on port 1.
    assert not await tcp_reachable("http://127.0.0.1:1/v1")
    # Unparseable / hostless: conservative True.
    assert await tcp_reachable("not a url")
    # A real listening socket.
    with socket.socket() as srv:
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]
        assert await tcp_reachable(f"http://127.0.0.1:{port}/v1")


# -- missing configuration ---------------------------------------------------------------


async def test_model_not_configured_keeps_prompt_pending(project_root: Path) -> None:
    """No model/key configured (conftest clears the env): the app opens the
    first-start setup dialog instead of starting the pipeline; skipping it
    (ESC) leaves the app usable, and the next advance stops at the guard —
    the prompt is kept for a later send."""
    from drcode.tui.setup_wizard import FirstSetupWizard

    app = DrCodeApp(project_root)
    task = app.manager.create("docs", "some prompt")
    async with app.run_test() as pilot:
        await pilot.pause()
        assert isinstance(app.screen, FirstSetupWizard)
        await pilot.press("escape")
        await pilot.pause()
        # The pipeline only advances once the dialog is saved/skipped and
        # the user creates/queues work: trigger it like submit_new_task does.
        app._advance()
        await wait_until(
            lambda: bool(event_texts(task)), pilot, what="guard event logged"
        )
        # The guard run's registry entry is released in the worker's
        # finally, right after the guard event — wait for it so the
        # assertions below are not racing the run's wind-down.
        await wait_until(
            lambda: not app.agent_running,
            pilot,
            what="the guard agent run winds down",
        )
        # Asserted INSIDE the app's lifetime: after run_test exits the
        # workers are being dismantled and the app state is no longer
        # stable under load.
        assert any("Model is not configured" in t for t in event_texts(task))
        assert task.status is TaskStatus.ACTIVE
        assert [e.text for e in task.pending_input] == ["some prompt"]
        assert not app.agent_running


async def test_preparation_failure_surfaces_and_requeues(
    net_app: DrCodeApp, scripted: ScriptedState, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failure BEFORE the turn loop (worktree setup incl. the bounded
    activation-lock waits, the agent build, …) must surface as a service
    event + honest requeue — not a dead worker leaving the task ACTIVE
    with no runner and no event (the mute "active, nothing happening"
    hang, task #a2dc8424)."""
    task = net_app.manager.create("docs", "do things", kind=TaskKind.RESEARCH)
    scripted.steps = [text_response("never reached")]

    async def boom(
        self: DrCodeApp,
        task: Any,
        task_id: str,
        role: Any,
        generation: int,
    ) -> Any:
        raise RuntimeError("worktree setup exploded")

    monkeypatch.setattr(DrCodeApp, "_prepare_agent_run", boom)
    async with net_app.run_test() as pilot:
        await pilot.pause()
        await wait_until(
            lambda: task.status is TaskStatus.QUEUED and task.unfinished,
            pilot,
            what="task demoted to the queue with the unfinished marker",
        )

    texts = event_texts(task)
    assert any("RuntimeError" in t and "worktree setup exploded" in t for t in texts), (
        texts
    )
    # Nothing was consumed before the failure: the prompt survives for the
    # next activation, and no agent run is left registered.
    assert [e.text for e in task.pending_input] == ["do things"]
    assert task.id not in net_app._agent_runs


# -- context compaction over the network -------------------------------------------------


def _seed_transcript(app: DrCodeApp, prompt: str) -> Any:
    """A persisted transcript whose last response reports a context fill of
    900 tokens — past the 80% compaction threshold of the small-ctx app but
    below its 97% hard limit (tests that exercise the hard limit script
    their own fills)."""
    from pydantic_ai.messages import (
        ModelRequest,
        ModelResponse,
        TextPart,
        UserPromptPart,
    )
    from pydantic_ai.usage import RequestUsage

    task = app.manager.create("docs", "", kind=TaskKind.RESEARCH)
    response = ModelResponse(
        parts=[TextPart("partial work")],
        usage=RequestUsage(input_tokens=900, output_tokens=8),
    )
    task.messages = serialize_messages(
        [ModelRequest(parts=[UserPromptPart(prompt)]), response]
    )
    app.manager.storage.save(task)
    return task


async def test_compaction_failure_is_not_fatal(
    net_app_small_ctx: DrCodeApp, wide_compaction: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failing(messages: list, info: Any) -> Any:
        raise api_error("Connection error.")

    monkeypatch.setattr(
        agent_model,
        "build_model",
        lambda cfg, announce_wait=None: function_model(failing),
    )
    task = _seed_transcript(net_app_small_ctx, "long task " * 200)

    async with net_app_small_ctx.run_test() as pilot:
        await pilot.pause()
        await net_app_small_ctx._maybe_compact(task)
        await pilot.pause()

    assert any(
        e.text.startswith("compaction failed: ModelAPIError") for e in task.events
    )
    # Uncompressed history: the run continues with what it has.
    assert not any(is_summary_message(m) for m in task.messages)
    assert last_context_tokens(task.messages) == 908  # 900 input + 8 output


async def test_transient_compaction_failure_rearms_after_cooldown(
    net_app_small_ctx: DrCodeApp, wide_compaction: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ONE-OFF transient summarizer failure (plain ModelAPIError — a
    transport error) must not disable the threshold gate for the whole
    session: the gate re-arms after the cooldown of gate ticks, and the
    next threshold breach compacts successfully (the latch is gone)."""
    app = net_app_small_ctx

    def failing(messages: list, info: Any) -> Any:
        raise api_error("Connection error.")

    monkeypatch.setattr(
        agent_model,
        "build_model",
        lambda cfg, announce_wait=None: function_model(failing),
    )
    task = _seed_transcript(net_app_small_ctx, "long task " * 200)

    async with app.run_test() as pilot:
        await pilot.pause()
        await app._maybe_compact(task)
        await pilot.pause()

        # Transient classification: the cooldown is armed, the gate is
        # closed, the permanent latch is NOT set.
        assert not app._compaction_gate_open(task)
        assert (
            app._compaction_transient_cooldown[task.id]
            == COMPACTION_RETRY_COOLDOWN_TURNS
        )
        assert task.id not in app._compaction_failed
        assert any(
            e.text.startswith("compaction failed: ModelAPIError") for e in task.events
        )
        assert not any(is_summary_message(m) for m in task.messages)

        # The gate ticks count the cooldown down; at zero it re-arms.
        for _ in range(COMPACTION_RETRY_COOLDOWN_TURNS):
            app._compaction_cooldown_tick(task)
        assert app._compaction_gate_open(task)
        assert not app._compaction_transient_cooldown
        assert any("compaction re-armed after cooldown" in e.text for e in task.events)

        # The summarizer recovered: the next threshold breach compacts
        # and clears the whole bookkeeping.
        state = ScriptedState()
        state.steps = [text_response("THE SUMMARY BODY")]
        monkeypatch.setattr(
            agent_model,
            "build_model",
            lambda cfg, announce_wait=None: function_model(state.fn),
        )
        await app._maybe_compact(task)
        await pilot.pause()

    assert any("Context compacted" in t for t in event_texts(task))
    assert any(is_summary_message(m) for m in task.messages)
    assert app._compaction_gate_open(task)
    assert not app._compaction_transient_cooldown
    assert not app._compaction_transient_streak


async def test_persistent_compaction_failure_latches_for_session(
    net_app_small_ctx: DrCodeApp, wide_compaction: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A persistent summarizer failure (HTTP 401 — authentication) keeps
    the old semantics: the threshold gate is latched off for the session,
    no cooldown is armed and the gate ticks never re-arm it."""
    app = net_app_small_ctx

    def failing(messages: list, info: Any) -> Any:
        raise http_error(401, "invalid api key")

    monkeypatch.setattr(
        agent_model,
        "build_model",
        lambda cfg, announce_wait=None: function_model(failing),
    )
    task = _seed_transcript(net_app_small_ctx, "long task " * 200)

    async with app.run_test() as pilot:
        await pilot.pause()
        await app._maybe_compact(task)
        await pilot.pause()

        assert task.id in app._compaction_failed
        assert not app._compaction_gate_open(task)
        assert not app._compaction_transient_cooldown
        assert not app._compaction_transient_streak

        # Ticks do not re-arm a permanent latch.
        for _ in range(COMPACTION_RETRY_COOLDOWN_TURNS + 1):
            app._compaction_cooldown_tick(task)
        assert not app._compaction_gate_open(task)

    assert any(
        e.text.startswith("compaction failed: ModelHTTPError") for e in task.events
    )
    assert not any("re-armed" in e.text for e in task.events)
    assert not any(is_summary_message(m) for m in task.messages)


async def test_transient_compaction_cap_turns_permanent(
    net_app_small_ctx: DrCodeApp, wide_compaction: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After COMPACTION_TRANSIENT_MAX_STREAK consecutive transient
    failures without an intervening success the cooldown is replaced by
    the permanent session latch (the anti-DDOS cap: a flapping summarizer
    provider must not be probed on every cooldown expiry) with a
    diagnostic event."""
    app = net_app_small_ctx

    def failing(messages: list, info: Any) -> Any:
        raise api_error("Connection error.")

    monkeypatch.setattr(
        agent_model,
        "build_model",
        lambda cfg, announce_wait=None: function_model(failing),
    )
    task = _seed_transcript(net_app_small_ctx, "long task " * 200)

    async with app.run_test() as pilot:
        await pilot.pause()
        for _ in range(COMPACTION_TRANSIENT_MAX_STREAK):
            await app._maybe_compact(task)
            await pilot.pause()

        assert task.id in app._compaction_failed
        assert not app._compaction_gate_open(task)
        assert not app._compaction_transient_cooldown
        assert not app._compaction_transient_streak

        # Ticks do not re-arm the permanent latch the cap installed.
        for _ in range(COMPACTION_RETRY_COOLDOWN_TURNS):
            app._compaction_cooldown_tick(task)
        assert not app._compaction_gate_open(task)

    texts = event_texts(task)
    assert len([t for t in texts if t.startswith("compaction failed: ")]) >= 3
    assert any("times in a row" in t for t in texts)
    assert not any("re-armed" in t for t in texts)


async def test_transient_streak_resets_on_success(
    net_app_small_ctx: DrCodeApp, wide_compaction: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A successful compaction clears the consecutive-transient-failure
    streak (and the cooldown with it): two failures, a success, then two
    more failures — still transient bookkeeping, no permanent latch."""
    app = net_app_small_ctx

    def failing(messages: list, info: Any) -> Any:
        raise api_error("Connection error.")

    prompt = "long task " * 200
    task = _seed_transcript(net_app_small_ctx, prompt)

    async with app.run_test() as pilot:
        await pilot.pause()
        monkeypatch.setattr(
            agent_model,
            "build_model",
            lambda cfg, announce_wait=None: function_model(failing),
        )
        for _ in range(2):
            await app._maybe_compact(task)
        assert app._compaction_transient_streak[task.id] == 2

        # A success proves the summarizer healthy: the streak starts over.
        state = ScriptedState()
        state.steps = [text_response("THE SUMMARY BODY")]
        monkeypatch.setattr(
            agent_model,
            "build_model",
            lambda cfg, announce_wait=None: function_model(state.fn),
        )
        await app._maybe_compact(task)
        assert any("Context compacted" in t for t in event_texts(task))
        assert not app._compaction_transient_streak
        assert not app._compaction_transient_cooldown
        assert app._compaction_gate_open(task)
        # The threshold-livelock counter is a separate guard (its real reset
        # is the under-threshold progress streak) — this test drove it to
        # its cap with the failing attempts; clear it so the second phase
        # can attempt compactions again.
        app._threshold_compactions.pop(task.id, None)

        # Two fresh transient failures afterwards: cooldown bookkeeping
        # again — still short of the cap, nothing permanent. The
        # successful compaction replaced the transcript (its fill now
        # reads under the threshold), so re-seed a fat one first.
        from pydantic_ai.messages import (
            ModelRequest,
            ModelResponse,
            TextPart,
            UserPromptPart,
        )
        from pydantic_ai.usage import RequestUsage

        task.messages = serialize_messages(
            [
                ModelRequest(parts=[UserPromptPart(prompt)]),
                ModelResponse(
                    parts=[TextPart("more work")],
                    usage=RequestUsage(input_tokens=900, output_tokens=8),
                ),
            ]
        )
        monkeypatch.setattr(
            agent_model,
            "build_model",
            lambda cfg, announce_wait=None: function_model(failing),
        )
        for _ in range(2):
            await app._maybe_compact(task)
        assert app._compaction_transient_streak[task.id] == 2
        assert task.id not in app._compaction_failed
        assert app._compaction_transient_cooldown[task.id]  # cooldown armed


async def test_compaction_success_replaces_history(
    net_app_small_ctx: DrCodeApp, wide_compaction: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = ScriptedState()
    state.steps = [text_response("THE SUMMARY BODY")]
    monkeypatch.setattr(
        agent_model,
        "build_model",
        lambda cfg, announce_wait=None: function_model(state.fn),
    )
    prompt = "long task " * 200
    task = _seed_transcript(net_app_small_ctx, prompt)

    async with net_app_small_ctx.run_test() as pilot:
        await pilot.pause()
        await net_app_small_ctx._maybe_compact(task)
        await pilot.pause()

    assert any("Context compacted" in t for t in event_texts(task))
    # Original prompt preserved verbatim + one synthetic summary request.
    assert len(task.messages) == 2
    assert not is_summary_message(task.messages[0])
    assert is_summary_message(task.messages[1])
    assert "THE SUMMARY BODY" in task.messages[1]["parts"][0]["content"]
    assert not state.steps  # exactly one summarizer request happened


def _sse_summarizer(
    bodies: list[dict[str, Any]], text: str, usage: tuple[int, int] = (700, 40)
) -> Any:
    """An httpx handler serving the compaction summarizer: records every
    request body and answers with an SSE (streamed) chat completion."""
    from tests.network_mocks import sse_text_stream

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(
            200,
            content=sse_text_stream(text, usage=usage),
            headers={"content-type": "text/event-stream"},
        )

    return handler


async def test_summarizer_always_streams(
    net_app_small_ctx: DrCodeApp, wide_compaction: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The summarizer call is STREAMED, not single-shot.

    A non-streaming request is measured by the OpenAI SDK's read-timeout
    (default 600s) as time-to-full-response, so a big prefill plus a long
    generation expires the call even while the model is actively producing
    tokens — and drcode's retry layer then redoes the full prefill. Streamed
    requests measure the timeout between chunks instead, so only the
    time-to-first-token is bounded. Asserted at the transport level (the real
    OpenAIChatModel over a mocked httpx transport): every compaction request
    must carry `stream: true`, and the streamed usage must still be recorded
    like the single-shot path's."""
    bodies: list[dict[str, Any]] = []
    monkeypatch.setattr(
        agent_model,
        "build_model",
        lambda cfg, announce_wait=None: mock_openai_model(
            _sse_summarizer(bodies, "THE SUMMARY BODY")
        ),
    )
    recorded: list[tuple[Any, AgentRole]] = []
    orig_record = DrCodeApp._record_session_usage
    monkeypatch.setattr(
        DrCodeApp,
        "_record_session_usage",
        lambda self, usage, role, model_id, task_id=None: (
            recorded.append((usage, role)),
            orig_record(self, usage, role, model_id, task_id=task_id),
        ),
    )
    task = _seed_transcript(net_app_small_ctx, "long task " * 200)

    async with net_app_small_ctx.run_test() as pilot:
        await pilot.pause()
        await net_app_small_ctx._maybe_compact(task)
        await pilot.pause()

    assert bodies, "the summarizer was never called"
    assert all(body.get("stream") is True for body in bodies)
    assert any("Context compacted" in t for t in event_texts(task))
    assert "THE SUMMARY BODY" in json.dumps(task.messages)
    # Usage of the streamed call is accounted exactly once, under COMPACTION.
    assert len(recorded) == len(bodies)
    assert all(role is AgentRole.COMPACTION for _, role in recorded)
    assert recorded[0][0].input_tokens == 700
    assert recorded[0][0].output_tokens == 40


async def test_summarizer_streamed_output_is_unwrapped(
    net_app_small_ctx: DrCodeApp, wide_compaction: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The envelope normalization survives the streaming switch: a model
    that ignores the markdown template and streams a JSON envelope still
    lands a clean summary in the transcript (an envelope would otherwise
    ride the <previous-summary> anchor chain forever)."""
    bodies: list[dict[str, Any]] = []
    envelope = json.dumps({"summary": "## Goal\n- streamed and unwrapped"})
    monkeypatch.setattr(
        agent_model,
        "build_model",
        lambda cfg, announce_wait=None: mock_openai_model(
            _sse_summarizer(bodies, envelope)
        ),
    )
    task = _seed_transcript(net_app_small_ctx, "long task " * 200)

    async with net_app_small_ctx.run_test() as pilot:
        await pilot.pause()
        await net_app_small_ctx._maybe_compact(task)
        await pilot.pause()

    assert any("Context compacted" in t for t in event_texts(task))
    summary = task.messages[-1]["parts"][0]["content"]
    assert "## Goal\n- streamed and unwrapped" in summary
    assert '{"summary"' not in summary


def _seed_giant_transcript(app: DrCodeApp) -> Any:
    """A transcript of three ~95k-token turns (~285k tokens in total):
    past GIANT_PROMPT_TOKENS (256k) but — with the wide compaction window —
    still inside the single-shot window, so only the giant-split setting
    decides between one call and the even map-reduce."""
    from pydantic_ai.messages import (
        ModelRequest,
        ModelResponse,
        TextPart,
        UserPromptPart,
    )
    from pydantic_ai.usage import RequestUsage

    task = app.manager.create("docs", "", kind=TaskKind.RESEARCH)
    messages = []
    for i in range(3):
        messages.append(
            ModelRequest(parts=[UserPromptPart(f"turn {i}: " + "x" * 380_000)])
        )
        messages.append(
            ModelResponse(
                parts=[TextPart("work")],
                usage=RequestUsage(input_tokens=900, output_tokens=8),
            )
        )
    task.messages = serialize_messages(messages)
    app.manager.storage.save(task)
    return task


def _giant_compaction_window(
    monkeypatch: pytest.MonkeyPatch, tokens: int = 500_000
) -> None:
    """wide_compaction with a 500k compaction window: the ~285k-token
    single-shot prompt fits, the serving window stays small (1000 tokens —
    the compaction gate of the small-ctx app still fires)."""
    real = DrCodeApp.resolved_config

    def resolved(self: DrCodeApp, role: AgentRole):  # type: ignore[no-untyped-def]
        cfg = real(self, role)
        if role is AgentRole.COMPACTION:
            return cfg.model_copy(update={"max_context_tokens": tokens})
        return cfg

    monkeypatch.setattr(DrCodeApp, "resolved_config", resolved)


async def test_giant_prompt_split_even_map_reduce(
    net_app_small_ctx: DrCodeApp,
    project_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The compaction_split_giant_prompt setting ON: a history past 256k
    tokens is PRE-COMPACTED into glosses even though a single-shot prompt
    would still fit the window. The original user prompt(s) stay verbatim;
    the glossable rest (the later turns) is chunked and each chunk is
    compressed by its own call on the precompact system prompt (no anchor,
    no output template); the final call then runs the regular compaction
    prompt (compaction template + anchor) over the glossed copy. Three
    ~95k-token turns → turn 0 preserved (≈95k) + rest ≈190k → ONE gloss
    call + the final call, and the final prompt is under the giant
    threshold."""
    _giant_compaction_window(monkeypatch)
    net_app_small_ctx.settings.compaction_split_giant_prompt = True
    bodies: list[dict[str, Any]] = []
    monkeypatch.setattr(
        agent_model,
        "build_model",
        lambda cfg, announce_wait=None: mock_openai_model(
            _sse_summarizer(bodies, "THE SUMMARY BODY")
        ),
    )
    task = _seed_giant_transcript(net_app_small_ctx)

    async with net_app_small_ctx.run_test() as pilot:
        await pilot.pause()
        await net_app_small_ctx._maybe_compact(task)
        await pilot.pause()

    texts = event_texts(task)
    assert any("Summarizer prompt is huge" in t and "glosses" in t for t in texts)
    assert not any("compaction failed" in t for t in texts)
    # 1 gloss call + the final call; no single request carries the whole
    # giant history any more.
    assert len(bodies) == 2
    assert all(
        len(json.dumps(body["messages"], ensure_ascii=False)) < 1_000_000
        for body in bodies
    )

    def system_of(body: dict[str, Any]) -> str:
        return "\n".join(
            m.get("content", "") for m in body["messages"] if m.get("role") == "system"
        )

    def user_of(body: dict[str, Any]) -> str:
        return "\n".join(
            m.get("content", "") for m in body["messages"] if m.get("role") == "user"
        )

    gloss_body, final_body = bodies
    # The gloss call: precompact system prompt, anchor-free slice user
    # prompt, no output template, and only the NON-original content in it.
    assert "pre-compaction glosser" in system_of(gloss_body)
    assert "<conversation-slice>" in user_of(gloss_body)
    assert "Produce the updated summary" not in user_of(gloss_body)
    assert "<previous-summary>" not in user_of(gloss_body)
    assert "turn 0:" not in user_of(gloss_body)
    assert "turn 1:" in user_of(gloss_body)
    # The final call: the real compaction template over the glossed copy,
    # with the original prompt(s) verbatim and the glosses in the history.
    assert "anchored context summarizer" in system_of(final_body)
    final_user = user_of(final_body)
    assert "Produce the updated summary" in final_user
    assert "## Goal" in final_user
    assert "turn 0:" in final_user
    assert "[gloss of earlier history]" in final_user
    assert any("Context compacted" in t for t in texts)
    assert "THE SUMMARY BODY" in json.dumps(task.messages)


async def test_giant_prompt_split_off_keeps_single_shot(
    net_app_small_ctx: DrCodeApp,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The setting OFF (the default) keeps the historical behavior: one
    summarizer call with the whole giant prompt as long as it fits the
    compaction model's window."""
    _giant_compaction_window(monkeypatch)
    bodies: list[dict[str, Any]] = []
    monkeypatch.setattr(
        agent_model,
        "build_model",
        lambda cfg, announce_wait=None: mock_openai_model(
            _sse_summarizer(bodies, "THE SUMMARY BODY")
        ),
    )
    task = _seed_giant_transcript(net_app_small_ctx)

    async with net_app_small_ctx.run_test() as pilot:
        await pilot.pause()
        await net_app_small_ctx._maybe_compact(task)
        await pilot.pause()

    texts = event_texts(task)
    assert not any("splitting it into" in t for t in texts)
    assert any("Context compacted" in t for t in texts)
    # Exactly ONE summarizer call, carrying the entire giant history.
    assert len(bodies) == 1
    assert len(json.dumps(bodies[0]["messages"], ensure_ascii=False)) > 1_000_000
    assert "THE SUMMARY BODY" in json.dumps(task.messages)


async def test_compaction_preflight_skips_llm_and_trims_mechanically(
    net_app_small_ctx: DrCodeApp, scripted: ScriptedState
) -> None:
    """The rendered prompt does not fit the compaction model's window (the
    chars/4 pre-flight estimate says the summarizer request would be
    rejected deterministically): the summarizer is never called and the
    transcript is trimmed mechanically — the guaranteed floor that cannot
    fail with a 400."""
    task = _seed_transcript(net_app_small_ctx, "long task " * 200)

    async with net_app_small_ctx.run_test() as pilot:
        await pilot.pause()
        await net_app_small_ctx._maybe_compact(task)
        await pilot.pause()

    texts = event_texts(task)
    assert any("Context compacted mechanically" in t for t in texts)
    assert not any("compaction failed" in t for t in texts)
    assert scripted.calls == []  # the summarizer was never invoked
    # Original prompt verbatim + the mechanical note request (nothing of the
    # tail fit the tiny budget); the note is the next previous summary and
    # the transcript stays resumable.
    assert [m["kind"] for m in task.messages] == ["request", "request"]
    assert not is_summary_message(task.messages[0])
    assert is_summary_message(task.messages[1])
    note = task.messages[1]["parts"][0]["content"]
    assert "dropped mechanically" in note
    assert ends_with_open_request(task.messages)


async def test_compaction_overflow_fallback_trims_mechanically(
    net_app_small_ctx: DrCodeApp,
    scripted: ScriptedState,
    wide_compaction: None,
) -> None:
    """The estimate said the prompt fits, but the gateway rejected EVERY
    summarizer request with a deterministic context-overflow 400 (the
    _is_context_overflow_error classification): after the clamped-reserve
    retry AND the map-reduce branch overflow too, compaction falls back to
    the mechanical floor instead of failing."""
    from drcode.compaction import extract_previous_summary

    task = _seed_transcript(net_app_small_ctx, "long task " * 200)
    overflow = http_error(400, "This model's maximum context length is 262144 tokens")
    scripted.steps = [
        overflow,  # single-shot summarizer
        overflow,  # the clamped-reserve retry (no counts in the body → the
        #             conservative fallback estimate still leaves a reserve
        #             against the widened 200k window)
        overflow,  # the map-reduce slice call
    ]

    async with net_app_small_ctx.run_test() as pilot:
        await pilot.pause()
        await net_app_small_ctx._maybe_compact(task)
        await pilot.pause()

    texts = event_texts(task)
    assert any("trimming mechanically" in t for t in texts)
    assert any("Context compacted mechanically" in t for t in texts)
    assert not any("compaction failed" in t for t in texts)
    assert "dropped mechanically" in (extract_previous_summary(task.messages) or "")


# -- compaction transcript archive ---------------------------------------------------


def _archive_lines(project_root: Path, task_id: str) -> list[dict[str, Any]]:
    """The parsed JSONL records of the task's compaction archive
    (`<id>.transcript.archive.jsonl`); [] when the file does not exist."""
    path = project_root / ".drcode" / "tasks" / f"{task_id}.transcript.archive.jsonl"
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


async def test_llm_compaction_appends_evicted_transcript_to_archive(
    net_app_small_ctx: DrCodeApp,
    wide_compaction: None,
    scripted: ScriptedState,
    project_root: Path,
) -> None:
    """The LLM summarizer path replaces `task.messages` in place: the full
    pre-compaction transcript is appended to the task's append-only
    archive with the gate metadata, so the chronology stays recoverable
    after the live transcript is rewritten."""
    task = _seed_transcript(net_app_small_ctx, "long task " * 200)
    old = list(task.messages)
    scripted.steps = [text_response("THE SUMMARY BODY")]

    async with net_app_small_ctx.run_test() as pilot:
        await pilot.pause()
        await net_app_small_ctx._maybe_compact(task)
        await pilot.pause()

    records = _archive_lines(project_root, task.id)
    assert len(records) == 1
    record = records[0]
    assert record["level"] == "threshold"
    assert record["compaction"] == "llm"
    assert record["role"] == "research"
    assert record["messages"] == old
    assert "partial work" in json.dumps(record["messages"])
    # The live transcript is compacted exactly as before — the archive
    # changed nothing about the chat window or the resume path.
    assert len(task.messages) == 2
    assert is_summary_message(task.messages[1])


async def test_mechanical_compaction_appends_evicted_transcript_to_archive(
    net_app_small_ctx: DrCodeApp, scripted: ScriptedState, project_root: Path
) -> None:
    """The mechanical floor drops the middle of the history with NO
    summary at all — the archive line is the only place the evicted
    content survives (the most important case: otherwise irreversible)."""
    task = _seed_transcript(net_app_small_ctx, "long task " * 200)
    old = list(task.messages)

    async with net_app_small_ctx.run_test() as pilot:
        await pilot.pause()
        await net_app_small_ctx._maybe_compact(task)
        await pilot.pause()

    assert any("Context compacted mechanically" in t for t in event_texts(task))
    records = _archive_lines(project_root, task.id)
    assert len(records) == 1
    record = records[0]
    assert record["level"] == "threshold"
    assert record["compaction"] == "mechanical"
    # The evicted response ("partial work") is gone from the live
    # transcript but preserved verbatim in the archive.
    assert "partial work" not in json.dumps(task.messages)
    assert record["messages"] == old


async def test_noop_replacement_does_not_grow_archive(
    net_app_small_ctx: DrCodeApp,
    monkeypatch: pytest.MonkeyPatch,
    project_root: Path,
) -> None:
    """An estimate-based no-op replacement (new == old) records nothing:
    the archive holds eviction acts, not gate firings."""
    task = _seed_transcript(net_app_small_ctx, "long task " * 200)

    async def noop_compact(
        messages: list[dict[str, Any]], **kwargs: Any
    ) -> tuple[list[dict[str, Any]], str, bool, bool]:
        return list(messages), "no-op event", False, False

    monkeypatch.setattr(net_app_small_ctx, "_compact_transcript", noop_compact)

    async with net_app_small_ctx.run_test() as pilot:
        await pilot.pause()
        await net_app_small_ctx._maybe_compact(task)
        await pilot.pause()

    assert _archive_lines(project_root, task.id) == []
    # The (no-op) replacement itself still happened, event and all.
    assert any("no-op event" in t for t in event_texts(task))


async def test_tester_round_compaction_does_not_touch_archive(
    net_app_small_ctx: DrCodeApp,
    wide_compaction: None,
    scripted: ScriptedState,
    project_root: Path,
) -> None:
    """The tester-round rewrite (`task.tester_messages[-1]`) is scoped OUT
    of the archive: after a main-transcript compaction archived one line,
    a tester-round compaction leaves the archive byte-for-byte the same."""
    from pydantic_ai.messages import (
        ModelRequest,
        ModelResponse,
        TextPart,
        UserPromptPart,
    )
    from pydantic_ai.usage import RequestUsage

    task = _seed_transcript(net_app_small_ctx, "long task " * 200)
    scripted.steps = [
        text_response("MAIN SUMMARY"),
        text_response("TESTER SUMMARY"),
    ]

    async with net_app_small_ctx.run_test() as pilot:
        await pilot.pause()
        await net_app_small_ctx._maybe_compact(task)
        task.tester_messages = [
            serialize_messages(
                [
                    ModelRequest(
                        parts=[UserPromptPart(content="Verify completed task #1")]
                    ),
                    ModelResponse(
                        parts=[TextPart("working")],
                        usage=RequestUsage(input_tokens=850, output_tokens=8),
                    ),
                ]
            )
        ]
        assert await net_app_small_ctx._maybe_compact_tester_round(task, 850)
        await pilot.pause()

    # The tester round WAS compacted…
    assert any(is_summary_message(m) for m in task.tester_messages[-1])
    # …but the archive still holds exactly the main-transcript record.
    records = _archive_lines(project_root, task.id)
    assert len(records) == 1
    assert records[0]["compaction"] == "llm"
    assert "partial work" in json.dumps(records[0]["messages"])


def _coding_window_app(
    project_root: Path, monkeypatch: pytest.MonkeyPatch, window: int
) -> DrCodeApp:
    """An app whose CODING role resolves to a custom model with `window`
    context tokens, while the COMPACTION role is pinned to a tiny window —
    so the summarizer path is deterministically impossible
    (`_ChunkingImpossible`) and compaction lands on the mechanical floor
    serving from the CODING role."""
    from drcode.providers import AgentRole, CustomModelEntry, set_project_custom_model

    set_project_custom_model(
        project_root,
        AgentRole.CODING,
        CustomModelEntry(
            model="coding-m",
            base_url="http://coding/v1",
            max_context_tokens=window,
        ),
    )
    real = DrCodeApp.resolved_config

    def resolved(self: DrCodeApp, role: AgentRole):  # type: ignore[no-untyped-def]
        cfg = real(self, role)
        if role is AgentRole.COMPACTION:
            return cfg.model_copy(update={"max_context_tokens": 1000})
        return cfg

    monkeypatch.setattr(DrCodeApp, "resolved_config", resolved)
    return DrCodeApp(project_root)


def _seed_big_transcript(app: DrCodeApp, prompt: str, fill: int) -> Any:
    """A FEATURE task whose persisted transcript reports a context fill of
    `fill` tokens and carries a fat tool-result as trim material."""
    from pydantic_ai.messages import (
        ModelRequest,
        ModelResponse,
        TextPart,
        ToolCallPart,
        ToolReturnPart,
        UserPromptPart,
    )
    from pydantic_ai.usage import RequestUsage

    task = app.manager.create("docs", prompt, kind=TaskKind.FEATURE)
    # The tests below drive `_maybe_compact` directly and their endpoint is
    # a black-hole host (nothing must dial it): drop the prompt `create`
    # parked in pending_input, or the mount-time `_advance()` promotes the
    # task and runs the real (unmocked) coding agent — its own compaction
    # gate and network-retry loop then race the test's direct call and
    # rewrite the transcript mid-assert (a load-dependent flake under
    # `-n auto`: two "compacted mechanically" rounds plus a re-sent
    # pending prompt that overflows the window the assert checks).</think><tool_call>read_file<arg_key>limit</arg_key><arg_value>30
    task.pending_input.clear()
    call_id = "call-1"
    task.messages = serialize_messages(
        [
            ModelRequest(parts=[UserPromptPart(prompt)]),
            ModelResponse(
                parts=[
                    ToolCallPart(tool_name="read_file", args={}, tool_call_id=call_id)
                ],
                usage=RequestUsage(input_tokens=fill // 2, output_tokens=8),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name="read_file",
                        content="x" * 80_000,
                        tool_call_id=call_id,
                    )
                ]
            ),
            ModelResponse(
                parts=[TextPart("partial work")],
                usage=RequestUsage(input_tokens=fill, output_tokens=8),
            ),
        ]
    )
    app.manager.storage.save(task)
    return task


async def test_mechanical_floor_measured_headroom_fits_window(
    project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The mechanical floor's headroom is MEASURED against the serving
    role's real wiring (system prompt + AGENTS.md + tool schemas + output
    reserve, chars/4): the trimmed transcript plus that framing fits the
    coding model's window — the flat 32k reserve capped at window//4 would
    structurally overflow a window this size."""
    from drcode.providers import AgentRole

    app = _coding_window_app(project_root, monkeypatch, 20_000)
    task = _seed_big_transcript(app, "long task " * 200, fill=17_000)

    async with app.run_test() as pilot:
        await pilot.pause()
        await app._maybe_compact(task)
        await pilot.pause()

    texts = event_texts(task)
    assert any("Context compacted mechanically" in t for t in texts)
    assert not any("compaction failed" in t for t in texts)
    assert not task.needs_human
    # The wire-level guarantee: measured framing + trimmed transcript +
    # output reserve fit the window (minus the safety margin).
    result = app._mechanical_framing(task, AgentRole.CODING)
    assert result is not None
    window, framing, output = result
    assert window == 20_000
    assert framing + app._messages_estimate(task.messages) + output <= window - max(
        window * 5 // 100, 1
    )
    # The trim actually happened (the fat tool result did not survive).
    assert app._messages_estimate(task.messages) < 17_000


async def test_mechanical_floor_small_capped_window_fits_via_measured_headroom(
    project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The small-capped-window scenario (threshold 80%, a modest project
    AGENTS.md): the old flat headroom (32k capped at window//4) left a
    message budget the framing alone overflows — the resumed request died
    deterministically. The MEASURED headroom (framing + output reserve)
    shrinks the message budget instead, the threshold-scaled trim is re-run
    against the full window when needed, and the result fits. The window
    (8k) tracks the real coding framing's growth (system prompt + tool
    schemas): when the framing grows past the scenario, raise the window —
    never the assertion."""
    from drcode.providers import AgentRole

    app = _coding_window_app(project_root, monkeypatch, 8_000)
    task = _seed_big_transcript(app, "long task " * 200, fill=7_300)

    # AGENTS.md sized from the MEASURED coding framing (system prompt + tool
    # schemas — several k tokens and growing) so the scenario keeps fitting
    # the window however much the framing grows: framing + the floor's
    # irreducible minimum (original prompt + note ≈ 700) plus the output
    # reserve plus a modest AGENTS.md must stay under the 7600-token limit
    # (8000 minus the 5% safety margin).
    measured = app._mechanical_framing(task, AgentRole.CODING)
    assert measured is not None
    base_window, base_framing, base_output = measured
    base_limit = base_window - max(base_window * 5 // 100, 1)
    slack = base_limit - base_framing - base_output - 750  # floor minimum + margin
    assert slack >= 150, (
        "coding framing grew past the small-capped-window scenario; "
        "raise the test window"
    )
    (project_root / "AGENTS.md").write_text(
        "# Project rules\n\n" + "rule " * (slack * 4 // 5)
    )

    async with app.run_test() as pilot:
        await pilot.pause()
        await app._maybe_compact(task)
        await pilot.pause()

    texts = event_texts(task)
    assert any("Context compacted mechanically" in t for t in texts)
    assert not any("compaction failed" in t for t in texts)
    assert not task.needs_human
    # The old flat headroom really did overflow this window…
    result = app._mechanical_framing(task, AgentRole.CODING)
    assert result is not None
    window, framing, output = result
    assert framing + window * 55 // 100 > window  # the old flat-budget trim overflows
    # …while the measured result fits the window (minus the margin).
    assert framing + app._messages_estimate(task.messages) + output <= window - max(
        window * 5 // 100, 1
    )


async def test_mechanical_floor_cannot_fit_marks_needs_human(
    project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When even the floor cannot fit — the preserved original prompt(s)
    plus the note plus the measured framing alone overflow the window —
    the task is marked needs_human with an honest service event instead of
    resuming into a deterministic context-overflow death."""
    from drcode.compaction import extract_previous_summary

    app = _coding_window_app(project_root, monkeypatch, 5_000)
    (project_root / "AGENTS.md").write_text("# Project rules\n\n" + "rule " * 50_000)
    task = _seed_big_transcript(app, "long task " * 200, fill=4_500)

    async with app.run_test() as pilot:
        await pilot.pause()
        await app._maybe_compact(task)
        await pilot.pause()

    texts = event_texts(task)
    assert any("Context compacted mechanically" in t for t in texts)
    assert not any("compaction failed" in t for t in texts)
    assert any("cannot fit" in t and "needing human" in t for t in texts)
    assert task.needs_human
    # Only the verbatim prompt and the note survive — the transcript itself
    # is as small as the floor can make it.
    assert [m["kind"] for m in task.messages] == ["request", "request"]
    assert "dropped mechanically" in (extract_previous_summary(task.messages) or "")


async def test_mechanical_floor_huge_agents_md_under_normal_window(
    project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A huge project AGENTS.md under a normal window: the flat 32k
    headroom is insufficient (framing ≈ 50k AGENTS.md tokens + system
    prompt + tools), the MEASURED headroom shrinks the message budget so
    the trimmed transcript plus framing still fits — no overflow, no
    needs_human."""
    from drcode.providers import AgentRole

    (project_root / "AGENTS.md").write_text("# Project rules\n\n" + "rule " * 50_000)
    app = _coding_window_app(project_root, monkeypatch, 100_000)
    task = _seed_big_transcript(app, "long task " * 200, fill=85_000)

    async with app.run_test() as pilot:
        await pilot.pause()
        await app._maybe_compact(task)
        await pilot.pause()

    texts = event_texts(task)
    assert any("Context compacted mechanically" in t for t in texts)
    assert not any("compaction failed" in t for t in texts)
    assert not task.needs_human
    result = app._mechanical_framing(task, AgentRole.CODING)
    assert result is not None
    window, framing, output = result
    # The AGENTS.md dominates the framing: far above the old flat 32k.
    assert framing > 40_000
    assert framing + app._messages_estimate(task.messages) + output <= window - max(
        window * 5 // 100, 1
    )


async def test_hard_limit_noop_marks_exhausted(
    net_app_small_ctx: DrCodeApp, scripted: ScriptedState
) -> None:
    """A transcript consisting only of the verbatim original prompt(s) and
    the previous summary cannot be shrunk by either compaction path (the
    mechanical floor keeps the prompts verbatim too): at the hard-limit
    level the task lands in `_hard_limit_exhausted`, so the gate bypass
    stops firing instead of looping pause→resume forever."""
    from pydantic_ai.messages import ModelRequest, UserPromptPart

    task = _seed_transcript(net_app_small_ctx, "only prompts")
    task.messages = serialize_messages(
        [
            ModelRequest(parts=[UserPromptPart("only prompts")]),
            ModelRequest(parts=[UserPromptPart("[context summary]\n\nprevious body")]),
        ]
    )
    net_app_small_ctx.manager.storage.save(task)

    async with net_app_small_ctx.run_test() as pilot:
        await pilot.pause()
        net_app_small_ctx._live_ctx_tokens[task.id] = 980  # past 97% of 1000
        await net_app_small_ctx._maybe_compact(task)
        await pilot.pause()

    assert task.id in net_app_small_ctx._hard_limit_exhausted
    assert not any("compaction failed" in t for t in event_texts(task))
    assert scripted.calls == []  # nothing was attempted: a no-op either way


async def test_tester_round_livelock_terminates_after_bounded_compactions(
    net_app_small_ctx: DrCodeApp,
    wide_compaction: None,
    scripted: ScriptedState,
) -> None:
    """A role whose cap sits BELOW the testing round's irreducible context
    floor (system prompt + tool schemas + the original prompt verbatim + a
    summary that cannot shrink further): every compaction succeeds — the
    estimate shrinks, so the no-op/estimate guards never fire — yet every
    resumed turn lands over the hard limit again (the wire-level fill
    includes the system prompt and tools the transcript estimate lacks).
    The gate must terminate after a bounded number of compactions with a
    diagnostic event naming the misconfigured cap, instead of cycling
    pause→compact→resume forever (the bench live-lock: 249 compactions,
    zero progress)."""
    from pydantic_ai.messages import (
        ModelRequest,
        ModelResponse,
        TextPart,
        UserPromptPart,
    )
    from pydantic_ai.usage import RequestUsage

    task = net_app_small_ctx.manager.create("feature", "implement x")
    # Hold the task so the pipeline does not promote it while the gate is
    # exercised directly.
    net_app_small_ctx.manager.set_hold(task.id, on=True)
    # A testing round whose every real request lands over the hard limit
    # (1050 of the 1000-token window): the cap is below the round's floor.
    task.tester_messages = [
        serialize_messages(
            [
                ModelRequest(
                    parts=[UserPromptPart(content="Verify completed task #1")]
                ),
                ModelResponse(
                    parts=[TextPart("working")],
                    usage=RequestUsage(input_tokens=1050, output_tokens=8),
                ),
            ]
        )
    ]
    net_app_small_ctx.manager.storage.save(task)
    # Far more summarizer steps than the livelock budget: an unguarded gate
    # would consume them all (and keep going).
    scripted.steps = [text_response("THE SUMMARY BODY") for _ in range(10)]

    async with net_app_small_ctx.run_test() as pilot:
        await pilot.pause()
        # The live-lock cycle, 10 times: the gate fires over the hard limit,
        # the compaction succeeds, the resumed turn adds fresh content again.
        for _ in range(10):
            await net_app_small_ctx._maybe_compact_tester_round(task, 1050)
            await pilot.pause()
            task.tester_messages[-1].append(
                serialize_messages(
                    [
                        ModelResponse(
                            parts=[TextPart("more work")],
                            usage=RequestUsage(input_tokens=1050, output_tokens=8),
                        )
                    ]
                )[0]
            )

    # Bounded: exactly the livelock budget of compactions ran, then the gate
    # stopped — the remaining summarizer steps were never consumed.
    assert len(scripted.calls) == 3
    assert any(is_summary_message(m) for m in task.tester_messages[-1])
    # The gate is disabled for the task on both levels: the mid-round pause
    # condition in run_tester can no longer fire (no pause→resume churn).
    # The ROUND's own sets — the agent transcript's gate stays untouched.
    assert task.id in net_app_small_ctx._tester_hard_limit_exhausted
    assert task.id in net_app_small_ctx._tester_compaction_failed
    assert task.id not in net_app_small_ctx._hard_limit_exhausted
    assert task.id not in net_app_small_ctx._compaction_failed
    texts = event_texts(task)
    diagnostics = [
        t for t in texts if "cannot bring the testing round below the hard limit" in t
    ]
    assert len(diagnostics) == 1
    assert "max_context_tokens" in diagnostics[0]


async def test_main_agent_livelock_terminates_after_bounded_compactions(
    net_app_small_ctx: DrCodeApp,
    wide_compaction: None,
    scripted: ScriptedState,
) -> None:
    """Same guard for the main-agent transcript gate: consecutive hard-limit
    compactions that never land a turn under the hard limit stop after the
    bounded budget with a diagnostic event, instead of looping
    pause→compact→resume forever."""
    from pydantic_ai.messages import ModelResponse, TextPart
    from pydantic_ai.usage import RequestUsage

    task = _seed_transcript(net_app_small_ctx, "long task " * 200)
    scripted.steps = [text_response("THE SUMMARY BODY") for _ in range(10)]

    async with net_app_small_ctx.run_test() as pilot:
        await pilot.pause()
        for _ in range(10):
            # Every resumed turn lands over the hard limit again (1050 of
            # the 1000-token window) and adds fresh content to summarize.
            net_app_small_ctx._live_ctx_tokens[task.id] = 1050
            await net_app_small_ctx._maybe_compact(task)
            await pilot.pause()
            task.messages.append(
                serialize_messages(
                    [
                        ModelResponse(
                            parts=[TextPart("more work")],
                            usage=RequestUsage(input_tokens=1050, output_tokens=8),
                        )
                    ]
                )[0]
            )

    assert len(scripted.calls) == 3
    assert any(is_summary_message(m) for m in task.messages)
    assert task.id in net_app_small_ctx._hard_limit_exhausted
    assert task.id in net_app_small_ctx._compaction_failed
    diagnostics = [
        t
        for t in event_texts(task)
        if "cannot bring the history below the hard limit" in t
    ]
    assert len(diagnostics) == 1


async def test_tester_round_threshold_livelock_terminates_after_bounded_compactions(
    net_app_small_ctx: DrCodeApp,
    wide_compaction: None,
    scripted: ScriptedState,
) -> None:
    """The threshold-level twin of the hard-limit livelock (the bench
    s4_compaction_tester run): per-turn growth outpaces the headroom the
    cap + threshold leave, so every compaction SUCCEEDS (summary written,
    no failure flag) yet every resumed turn re-crosses the threshold before
    its next tool boundary — pause→compact→resume forever, zero progress.
    The gate must terminate after a bounded number of compactions with a
    diagnostic event, instead of burning the API budget until an external
    timeout."""
    from pydantic_ai.messages import (
        ModelRequest,
        ModelResponse,
        TextPart,
        UserPromptPart,
    )
    from pydantic_ai.usage import RequestUsage

    task = net_app_small_ctx.manager.create("feature", "implement x")
    # Hold the task so the pipeline does not promote it while the gate is
    # exercised directly.
    net_app_small_ctx.manager.set_hold(task.id, on=True)
    # A testing round whose every boundary observation lands over the 80%
    # threshold (850 of the 1000-token window) but under the 97% hard
    # limit: the wire-level fill re-crosses the threshold after every
    # resumed turn, while each compaction still "succeeds".
    task.tester_messages = [
        serialize_messages(
            [
                ModelRequest(
                    parts=[UserPromptPart(content="Verify completed task #1")]
                ),
                ModelResponse(
                    parts=[TextPart("working")],
                    usage=RequestUsage(input_tokens=850, output_tokens=8),
                ),
            ]
        )
    ]
    net_app_small_ctx.manager.storage.save(task)
    # Far more summarizer steps than the livelock budget: an unguarded gate
    # would consume them all (and keep going).
    scripted.steps = [text_response("THE SUMMARY BODY") for _ in range(10)]

    async with net_app_small_ctx.run_test() as pilot:
        await pilot.pause()
        # The live-lock cycle, 10 times: the gate fires over the threshold,
        # the compaction succeeds, the resumed turn adds fresh content that
        # re-crosses the threshold again.
        for _ in range(10):
            await net_app_small_ctx._maybe_compact_tester_round(task, 850)
            await pilot.pause()
            task.tester_messages[-1].append(
                serialize_messages(
                    [
                        ModelResponse(
                            parts=[TextPart("more work")],
                            usage=RequestUsage(input_tokens=850, output_tokens=8),
                        )
                    ]
                )[0]
            )

    # Bounded: exactly the threshold-livelock budget of compactions ran,
    # then the gate stopped — the remaining summarizer steps were never
    # consumed.
    assert len(scripted.calls) == 3
    assert any(is_summary_message(m) for m in task.tester_messages[-1])
    # The gate is disabled for the task on both levels: the mid-round pause
    # condition in run_tester can no longer fire (no pause→resume churn).
    # The ROUND's own sets — the agent transcript's gate stays untouched.
    assert task.id in net_app_small_ctx._tester_hard_limit_exhausted
    assert task.id in net_app_small_ctx._tester_compaction_failed
    assert task.id not in net_app_small_ctx._hard_limit_exhausted
    assert task.id not in net_app_small_ctx._compaction_failed
    texts = event_texts(task)
    diagnostics = [
        t for t in texts if "cannot bring the testing round below the threshold" in t
    ]
    assert len(diagnostics) == 1
    assert "max_context_tokens" in diagnostics[0]
    assert "compaction threshold" in diagnostics[0]


async def test_main_agent_threshold_livelock_terminates_after_bounded_compactions(
    net_app_small_ctx: DrCodeApp,
    wide_compaction: None,
    scripted: ScriptedState,
) -> None:
    """Same guard for the main-agent transcript gate: consecutive
    threshold-level compactions that never land a turn under the threshold
    stop after the bounded budget with a diagnostic event, instead of
    looping pause→compact→resume forever."""
    from pydantic_ai.messages import ModelResponse, TextPart
    from pydantic_ai.usage import RequestUsage

    task = _seed_transcript(net_app_small_ctx, "long task " * 200)
    scripted.steps = [text_response("THE SUMMARY BODY") for _ in range(10)]

    async with net_app_small_ctx.run_test() as pilot:
        await pilot.pause()
        for _ in range(10):
            # Every resumed turn lands over the threshold again (850 of the
            # 1000-token window, under the 97% hard limit) and adds fresh
            # content to summarize.
            net_app_small_ctx._live_ctx_tokens[task.id] = 850
            await net_app_small_ctx._maybe_compact(task)
            await pilot.pause()
            task.messages.append(
                serialize_messages(
                    [
                        ModelResponse(
                            parts=[TextPart("more work")],
                            usage=RequestUsage(input_tokens=850, output_tokens=8),
                        )
                    ]
                )[0]
            )

    assert len(scripted.calls) == 3
    assert any(is_summary_message(m) for m in task.messages)
    assert task.id in net_app_small_ctx._hard_limit_exhausted
    assert task.id in net_app_small_ctx._compaction_failed
    diagnostics = [
        t
        for t in event_texts(task)
        if "cannot bring the history below the threshold" in t
    ]
    assert len(diagnostics) == 1


async def test_maybe_compact_nothing_to_summarize_disarms_threshold_gate(
    net_app_small_ctx: DrCodeApp,
    wide_compaction: None,
    scripted: ScriptedState,
) -> None:
    """A compaction that lands AT/above the gate's level leaves the
    transcript as the original prompt plus the summary carrier only (the
    bench s3 livelock): the «nothing to summarize» branch must disarm the
    threshold-level mid-run gate (`_compaction_failed`, mirroring
    _maybe_compact_tester_round) instead of returning silently — otherwise
    every tools-node boundary pauses the run again and the
    pause→resume→turn cycle repeats forever with one model request per
    cycle and no observable progress."""
    from pydantic_ai.messages import ModelRequest, UserPromptPart

    from drcode.compaction import COMPACTION_SUMMARY_PREFIX

    task = net_app_small_ctx.manager.create("docs", "", kind=TaskKind.RESEARCH)
    # The last compaction "succeeded" but landed over the line: the
    # transcript is exactly the merged prompt+summary carrier (n_history=1
    # in the bench evidence).
    task.messages = serialize_messages(
        [
            ModelRequest(
                parts=[
                    UserPromptPart("long task " * 200),
                    UserPromptPart(f"{COMPACTION_SUMMARY_PREFIX}\n\nthe summary body"),
                ]
            )
        ]
    )
    net_app_small_ctx.manager.storage.save(task)
    # 900 of the 1000-token window: past the 80% threshold, under the 97%
    # hard limit.
    net_app_small_ctx._live_ctx_tokens[task.id] = 900

    async with net_app_small_ctx.run_test() as pilot:
        await pilot.pause()
        await net_app_small_ctx._maybe_compact(task)
        await pilot.pause()

    # No summarizer call, no compaction/pause event — and the gate is
    # disarmed at the threshold level (the mid-run pause condition in
    # _agent_tools_node can no longer fire), with the hard-level bypass
    # state untouched.
    assert len(scripted.calls) == 0
    assert not any(
        "pausing the agent" in t or "Context compacted" in t for t in event_texts(task)
    )
    assert task.id in net_app_small_ctx._compaction_failed
    assert task.id not in net_app_small_ctx._hard_limit_exhausted


async def test_maybe_compact_nothing_to_summarize_hard_limit_exhausts_gate(
    net_app_small_ctx: DrCodeApp,
    wide_compaction: None,
    scripted: ScriptedState,
) -> None:
    """The same «nothing to summarize» branch at the HARD-limit level:
    besides the threshold-level disarm, the hard-level gate bypass must be
    exhausted — the mechanical floor keeps the original prompts verbatim,
    so pausing again could only loop."""
    from pydantic_ai.messages import ModelRequest, UserPromptPart

    from drcode.compaction import COMPACTION_SUMMARY_PREFIX

    task = net_app_small_ctx.manager.create("docs", "", kind=TaskKind.RESEARCH)
    task.messages = serialize_messages(
        [
            ModelRequest(
                parts=[
                    UserPromptPart("long task " * 200),
                    UserPromptPart(f"{COMPACTION_SUMMARY_PREFIX}\n\nthe summary body"),
                ]
            )
        ]
    )
    net_app_small_ctx.manager.storage.save(task)
    # 990 of the 1000-token window: past the 97% hard limit.
    net_app_small_ctx._live_ctx_tokens[task.id] = 990

    async with net_app_small_ctx.run_test() as pilot:
        await pilot.pause()
        await net_app_small_ctx._maybe_compact(task)
        await pilot.pause()

    assert len(scripted.calls) == 0
    assert task.id in net_app_small_ctx._compaction_failed
    assert task.id in net_app_small_ctx._hard_limit_exhausted


async def test_threshold_livelock_counter_resets_on_under_threshold_observation(
    net_app_small_ctx: DrCodeApp,
    wide_compaction: None,
    scripted: ScriptedState,
) -> None:
    """Healthy interleaving must not trip the threshold guard: a STREAK of
    gate observations under the threshold (a resumed turn that measurably
    progressed below it) resets the consecutive-compaction counter, so any
    number of spread-out compactions stays allowed. A single under-threshold
    observation does not reset it — the first one after a compaction is the
    resumed segment's lagging reading by construction (see
    _threshold_observation)."""
    from pydantic_ai.messages import (
        ModelRequest,
        ModelResponse,
        TextPart,
        UserPromptPart,
    )
    from pydantic_ai.usage import RequestUsage

    task = net_app_small_ctx.manager.create("feature", "implement x")
    net_app_small_ctx.manager.set_hold(task.id, on=True)
    task.tester_messages = [
        serialize_messages(
            [
                ModelRequest(
                    parts=[UserPromptPart(content="Verify completed task #1")]
                ),
                ModelResponse(
                    parts=[TextPart("working")],
                    usage=RequestUsage(input_tokens=850, output_tokens=8),
                ),
            ]
        )
    ]
    net_app_small_ctx.manager.storage.save(task)
    scripted.steps = [text_response("THE SUMMARY BODY") for _ in range(10)]

    async with net_app_small_ctx.run_test() as pilot:
        await pilot.pause()
        for _ in range(5):
            # One compaction, then two boundary observations under the
            # threshold: the streak proves the compaction durably landed
            # and the counter starts over every cycle.
            assert await net_app_small_ctx._maybe_compact_tester_round(task, 850)
            assert not await net_app_small_ctx._maybe_compact_tester_round(task, 500)
            assert not await net_app_small_ctx._maybe_compact_tester_round(task, 500)
            await pilot.pause()
            task.tester_messages[-1].append(
                serialize_messages(
                    [
                        ModelResponse(
                            parts=[TextPart("more work")],
                            usage=RequestUsage(input_tokens=850, output_tokens=8),
                        )
                    ]
                )[0]
            )

    # Every cycle compacted (5 calls) and the gate never disabled itself.
    assert len(scripted.calls) == 5
    assert task.id not in net_app_small_ctx._tester_hard_limit_exhausted
    assert task.id not in net_app_small_ctx._tester_compaction_failed
    assert not any("consecutive compactions" in t for t in event_texts(task))


async def test_threshold_livelock_ignores_lagging_under_reading_of_resumed_round(
    net_app_small_ctx: DrCodeApp,
    wide_compaction: None,
    scripted: ScriptedState,
) -> None:
    """The bench s4_compaction_tester regime: every compaction lands the
    fill under the threshold, but the very next tool call re-crosses it.
    The FIRST gate observation of every resumed round is under the threshold
    BY CONSTRUCTION — its live usage reading predates the tool result that
    re-crosses the threshold — so resetting the consecutive-compaction
    counter on it keeps the counter at 1 forever: the pause→compact→resume
    cycle repeats with zero progress until an external timeout kills the
    run (no guard ever fires, each cycle a "successful" compaction). The
    reset must be progress-gated: the counter accumulates over the cycles
    and the gate stops after its budget with the diagnostic event."""
    from pydantic_ai.messages import (
        ModelRequest,
        ModelResponse,
        TextPart,
        UserPromptPart,
    )
    from pydantic_ai.usage import RequestUsage

    task = net_app_small_ctx.manager.create("feature", "implement x")
    net_app_small_ctx.manager.set_hold(task.id, on=True)
    task.tester_messages = [
        serialize_messages(
            [
                ModelRequest(
                    parts=[UserPromptPart(content="Verify completed task #1")]
                ),
                ModelResponse(
                    parts=[TextPart("working")],
                    usage=RequestUsage(input_tokens=850, output_tokens=8),
                ),
            ]
        )
    ]
    net_app_small_ctx.manager.storage.save(task)
    # Far more summarizer steps than the livelock budget: an unguarded gate
    # would consume them all (and keep going).
    scripted.steps = [text_response("THE SUMMARY BODY") for _ in range(10)]

    async with net_app_small_ctx.run_test() as pilot:
        await pilot.pause()
        for cycle in range(10):
            # First tool boundary of the resumed round: the live usage
            # reading still belongs to the request that saw only the
            # compacted transcript — under the threshold. (The boundary
            # site in run_tester feeds the same helper.)
            net_app_small_ctx._threshold_observation(
                task, None, net_app_small_ctx._tester_threshold_compactions
            )
            # Second boundary: the tool result re-crossed the threshold —
            # the round pauses and the entry point compacts. The counter
            # must accumulate (no reset happened): after the budget the
            # gate stops compacting.
            compacted = await net_app_small_ctx._maybe_compact_tester_round(task, 850)
            assert compacted == (cycle < 3)
            await pilot.pause()
            task.tester_messages[-1].append(
                serialize_messages(
                    [
                        ModelResponse(
                            parts=[TextPart("more work")],
                            usage=RequestUsage(input_tokens=850, output_tokens=8),
                        )
                    ]
                )[0]
            )

    # Bounded: exactly the threshold-livelock budget of compactions ran,
    # then the gate stopped — the remaining summarizer steps were never
    # consumed.
    assert len(scripted.calls) == 3
    # The ROUND's own sets — the agent transcript's gate stays untouched.
    assert task.id in net_app_small_ctx._tester_hard_limit_exhausted
    assert task.id in net_app_small_ctx._tester_compaction_failed
    assert task.id not in net_app_small_ctx._hard_limit_exhausted
    assert task.id not in net_app_small_ctx._compaction_failed
    texts = event_texts(task)
    diagnostics = [
        t for t in texts if "cannot bring the testing round below the threshold" in t
    ]
    assert len(diagnostics) == 1
    assert "max_context_tokens" in diagnostics[0]


async def test_tester_round_compaction_mechanical_floor(
    net_app_small_ctx: DrCodeApp, scripted: ScriptedState
) -> None:
    """The tester round gate carries the same guarantee: when the
    summarizer cannot run, the round is trimmed mechanically and reported
    as compacted (the caller resumes it and drops the stale live tokens)
    instead of looping uncompressed through a guaranteed 400. With the
    1000-token window the tester's MEASURED framing (system prompt + tool
    schemas ≈ 2k tokens) alone overflows it, so the trim keeps only the
    verbatim prompt and the note — and the task is flagged needs_human
    instead of resuming into a deterministic 400."""
    from pydantic_ai.messages import (
        ModelRequest,
        ModelResponse,
        TextPart,
        UserPromptPart,
    )
    from pydantic_ai.usage import RequestUsage

    task = net_app_small_ctx.manager.create("feature", "implement x")
    # Hold the task so the pipeline does not promote it while the gate is
    # exercised directly (the round transcript below is seeded by hand).
    net_app_small_ctx.manager.set_hold(task.id, on=True)
    # A testing round whose fill (2k tokens) is past the 1000-token window's
    # 80% threshold — same shape as _seed_transcript, for the round.
    task.tester_messages = [
        serialize_messages(
            [
                ModelRequest(
                    parts=[UserPromptPart(content="Verify completed task #1")]
                ),
                ModelResponse(
                    parts=[TextPart("working")],
                    usage=RequestUsage(input_tokens=2000, output_tokens=8),
                ),
            ]
        )
    ]
    net_app_small_ctx.manager.storage.save(task)

    async with net_app_small_ctx.run_test() as pilot:
        await pilot.pause()
        assert await net_app_small_ctx._maybe_compact_tester_round(task, 900) is True

    texts = event_texts(task)
    assert any("Context compacted mechanically" in t for t in texts)
    assert not any("compaction failed" in t for t in texts)
    assert any("cannot fit" in t and "needing human" in t for t in texts)
    assert task.needs_human
    assert scripted.calls == []
    final_round = task.tester_messages[-1]
    # Nothing fits the window alongside the measured framing: only the
    # verbatim prompt and the mechanical note request survive.
    assert [m["kind"] for m in final_round] == ["request", "request"]
    assert not is_summary_message(final_round[0])
    assert is_summary_message(final_round[-1])
    # The developer transcript is untouched, as with the LLM path.
    assert not any(is_summary_message(m) for m in task.messages)


# -- map-reduce compaction (history larger than the summarizer's window) ----


def _routing_summarizer(
    map_prompts: list[str], calls: dict[str, Any]
) -> Callable[[list, Any], Any]:
    """A FunctionModel routing map vs reduce compaction calls: map prompts
    (carrying a <conversation>) answer with a numbered partial, reduce
    prompts (carrying <partial-summaries>) with the merged final summary."""
    from tests.network_mocks import last_user_text

    def fn(messages: list, info: Any) -> Any:
        prompt = last_user_text(messages)
        if "<partial-summaries>" in prompt:
            calls["reduce"] += 1
            calls["last_reduce_prompt"] = prompt
            return text_response("FINAL MERGED SUMMARY")
        calls["map"] += 1
        map_prompts.append(prompt)
        return text_response(f"PARTIAL {calls['map']}")

    return fn


async def test_map_reduce_compaction_over_window(
    project_root: Path, configured_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A transcript whose rendered history is several times the compaction
    role's window is still compacted into a proper structured summary: the
    history is chunked at conversation boundaries, each slice is summarized
    sequentially (each map call seeing the running partials as anchor), and
    a final reduce call merges the partials — with every extra model call
    recorded via _record_session_usage like the single-shot path."""
    monkeypatch.setenv("DRCODE_MAX_CONTEXT_TOKENS", "2000")

    map_prompts: list[str] = []
    calls: dict[str, Any] = {"map": 0, "reduce": 0}
    monkeypatch.setattr(
        agent_model,
        "build_model",
        lambda cfg, announce_wait=None: function_model(
            _routing_summarizer(map_prompts, calls)
        ),
    )

    recorded: list[Any] = []
    orig_record = DrCodeApp._record_session_usage
    monkeypatch.setattr(
        DrCodeApp,
        "_record_session_usage",
        lambda self, usage, role, model_id, task_id=None: (
            recorded.append(usage),
            orig_record(self, usage, role, model_id, task_id=task_id),
        ),
    )

    app = DrCodeApp(project_root)
    # Rendered history ~25k chars (~6k estimated tokens) vs a 2k-token
    # window: several times over. The seeded response reports a 900-token
    # fill (the shared seeding helper), so script a live fill past the 80%
    # threshold (1600 of 2000) but below the 97% hard limit to fire the gate.
    task = _seed_transcript(app, "word " * 5_000)
    app._live_ctx_tokens[task.id] = 1700

    async with app.run_test() as pilot:
        await pilot.pause()
        await app._maybe_compact(task)
        await pilot.pause()

    assert any("map-reduce" in t for t in event_texts(task))
    assert any("Context compacted" in t for t in event_texts(task))
    assert len(task.messages) == 2
    assert is_summary_message(task.messages[1])
    assert "FINAL MERGED SUMMARY" in task.messages[1]["parts"][0]["content"]
    # The map step really chunked: several slices, each well below the
    # rendered history, and the reduce call merged them.
    assert calls["map"] >= 2
    assert calls["reduce"] == 1
    rendered_len = len("word " * 5_000)
    assert all(len(p) < rendered_len for p in map_prompts)
    # Each map call sees the running partial summaries as its anchor
    # (mirroring the previous-summary anchoring).
    assert "PARTIAL 1" in map_prompts[1]
    # Total extra calls bounded and all recorded into the session usage.
    assert len(recorded) == calls["map"] + calls["reduce"]
    assert "<partial-summaries>" in calls["last_reduce_prompt"]


async def test_reduce_partials_hierarchical_on_overflow(
    project_root: Path, configured_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Partials whose accumulated prompt overflows the reduce call are
    batched and reduced hierarchically, then merged: bounded extra calls,
    still a structured summary."""
    monkeypatch.setenv("DRCODE_MAX_CONTEXT_TOKENS", "2000")

    calls: dict[str, Any] = {"map": 0, "reduce": 0}
    monkeypatch.setattr(
        agent_model,
        "build_model",
        lambda cfg, announce_wait=None: function_model(_routing_summarizer([], calls)),
    )
    app = DrCodeApp(project_root)
    partials = ["p" * 60_000 for _ in range(3)]
    async with app.run_test() as pilot:
        await pilot.pause()
        result = await app._reduce_partials(partials, "TEMPLATE", None)
    assert result == "FINAL MERGED SUMMARY"
    # 3 batch reduces (one gigantic partial per batch) + 1 final merge.
    assert calls["reduce"] == 4


async def test_reduce_partials_mechanical_trim_at_depth_cap(
    project_root: Path, configured_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Past the hierarchical-reduce depth cap the payload is mechanically
    trimmed per partial so the merge call always happens (the guaranteed
    floor)."""
    monkeypatch.setenv("DRCODE_MAX_CONTEXT_TOKENS", "2000")

    calls: dict[str, Any] = {"map": 0, "reduce": 0}
    monkeypatch.setattr(
        agent_model,
        "build_model",
        lambda cfg, announce_wait=None: function_model(_routing_summarizer([], calls)),
    )
    app = DrCodeApp(project_root)
    async with app.run_test() as pilot:
        await pilot.pause()
        result = await app._reduce_partials(
            ["p" * 60_000 for _ in range(2)], "TEMPLATE", None, depth=3
        )
    assert result == "FINAL MERGED SUMMARY"
    assert calls["reduce"] == 1
    assert "…[truncated]" in calls["last_reduce_prompt"]


# -- mid-run context compaction ------------------------------------------------------------


@pytest.fixture
def scripted_fills(monkeypatch: pytest.MonkeyPatch):
    """Script the context fill reported after each completed model request.

    The streamed FunctionModel mock recomputes usage from the message
    content (real usage never flows through it), so the fill the app reads
    live after every model request node is scripted instead: one value per
    model request, consumed in order."""

    def install(fills: list[int]) -> None:
        queue = iter(fills)
        # Both run loops read the helper from their own module namespace
        # (the agent worker and the tester worker each import it directly).
        for module in (pipeline_agent_run, pipeline_tester):
            monkeypatch.setattr(
                module, "run_context_tokens", lambda run: next(queue, None)
            )

    return install


async def test_mid_run_compaction_pauses_and_resumes(
    net_app_small_ctx: DrCodeApp,
    wide_compaction: None,
    scripted: ScriptedState,
    scripted_fills: Any,
    project_root: Path,
) -> None:
    """The fill crossing the threshold inside a single turn (one run makes
    many model requests) stops the run at the next tool boundary, compacts
    and resumes via a continuation turn — the work is not lost."""
    (project_root / "README.md").write_text("hello readme")
    task = net_app_small_ctx.manager.create("docs", "long task", kind=TaskKind.RESEARCH)
    scripted_fills([100, 900])
    scripted.steps = [
        # 100 of 1000 — below the 80% threshold, the run goes on.
        tool_response("read_file", {"path": "README.md"}, "c1"),
        # 900 of 1000 — past the threshold: the run must pause here.
        tool_response("read_file", {"path": "README.md"}, "c2"),
        text_response("THE SUMMARY BODY"),  # compaction summarizer
        text_response("final answer"),  # continuation turn
    ]

    async with net_app_small_ctx.run_test() as pilot:
        await pilot.pause()
        await wait_until(
            lambda: (
                task.status is TaskStatus.COMPLETED
                and not net_app_small_ctx.agent_running
            ),
            pilot,
            what="task completed after mid-run compaction",
        )

    texts = event_texts(task)
    assert any(t.startswith("Context fill 90% — pausing the run") for t in texts)
    assert any("Context compacted" in t for t in texts)
    # Transcript replaced: original prompt verbatim + one summary request
    # (+ the continuation's answer). pydantic-ai merges the two consecutive
    # requests of the compacted history into one, keeping both prompts.
    assert [m["kind"] for m in task.messages] == ["request", "response"]
    prompt_contents = [
        p["content"]
        for p in task.messages[0]["parts"]
        if p["part_kind"] == "user-prompt"
    ]
    assert prompt_contents[0] == "long task"
    assert any("[context summary]" in c for c in prompt_contents)
    assert any("THE SUMMARY BODY" in c for c in prompt_contents)
    # Four model round-trips: two development requests, the summarizer, the
    # continuation; the summarizer saw the rendered transcript, the
    # continuation started from the summary.
    assert len(scripted.calls) == 4
    assert "read_file" in scripted.calls[2]
    assert "[context summary]" in scripted.calls[3]
    assert not task.unfinished


async def test_mid_run_compaction_on_terminal_node_still_compacts(
    net_app_small_ctx: DrCodeApp,
    wide_compaction: None,
    scripted: ScriptedState,
    scripted_fills: Any,
    project_root: Path,
) -> None:
    """The fill crossing the threshold exactly at the LAST tool-node
    boundary of a turn — the empty call-tools node pydantic-ai emits
    after the final text response — pauses the run with the exchange
    already complete. The resume path sees no open request (nothing to
    continue), but the pause promised a compaction: the gate must run
    there, before the run ends — otherwise the task finishes over the
    threshold with no summarizer call at all."""
    (project_root / "README.md").write_text("hello readme")
    task = net_app_small_ctx.manager.create("docs", "long task", kind=TaskKind.RESEARCH)
    scripted_fills([100, 900])
    scripted.steps = [
        # 100 of 1000 — below the 80% threshold, the run goes on.
        tool_response("read_file", {"path": "README.md"}, "c1"),
        # 900 of 1000 — past the threshold, and this response is the
        # FINAL one (plain text): the gate fires on the terminal empty
        # tools node right after it and pauses.
        text_response("final answer"),
        text_response("THE SUMMARY BODY"),  # compaction summarizer
    ]

    async with net_app_small_ctx.run_test() as pilot:
        await pilot.pause()
        await wait_until(
            lambda: (
                task.status is TaskStatus.COMPLETED
                and not net_app_small_ctx.agent_running
            ),
            pilot,
            what="task completed with the promised compaction honored",
        )

    texts = event_texts(task)
    assert any(t.startswith("Context fill 90% — pausing the run") for t in texts)
    assert any("Context compacted" in t for t in texts)
    # Three model round-trips: the two development requests plus the
    # summarizer — the compaction really ran on resume.
    assert len(scripted.calls) == 3
    # Transcript replaced: original prompt verbatim + one summary request
    # (still two unmerged requests — no continuation turn ran after the
    # compaction to make pydantic-ai fold them together).
    assert [m["kind"] for m in task.messages] == ["request", "request"]
    prompt_contents = [
        p["content"]
        for m in task.messages
        for p in m["parts"]
        if p["part_kind"] == "user-prompt"
    ]
    assert prompt_contents[0] == "long task"
    assert any("[context summary]" in c for c in prompt_contents)
    assert any("THE SUMMARY BODY" in c for c in prompt_contents)
    assert not task.unfinished


async def test_mid_run_compaction_skipped_when_summarizer_keeps_failing(
    net_app_small_ctx: DrCodeApp,
    wide_compaction: None,
    scripted: ScriptedState,
    scripted_fills: Any,
    project_root: Path,
) -> None:
    """A failing summarizer must not turn the mid-run gate into a
    break→continuation loop: after one failure the mid-run pause stays
    silent and the run continues uncompressed — only the turn-boundary
    gate retries (once after the continuation turn, per the documented
    "compaction still retries next turn" semantics), still failing, and
    the task still finishes."""
    (project_root / "README.md").write_text("hello readme")
    task = net_app_small_ctx.manager.create("docs", "long task", kind=TaskKind.RESEARCH)
    scripted_fills([100, 900, 950])
    scripted.steps = [
        tool_response("read_file", {"path": "README.md"}, "c1"),
        tool_response("read_file", {"path": "README.md"}, "c2"),
        api_error("Connection error."),  # compaction summarizer dies
        # The continuation runs past the threshold again — the MID-RUN
        # gate must stay silent now (`_compaction_failed`), or the task
        # would never finish.
        tool_response("read_file", {"path": "README.md"}, "c3"),
        text_response("carried on"),
        # The turn-boundary gate retries once after the continuation turn
        # ends over the threshold — and fails again, non-fatally.
        api_error("Connection error."),
    ]

    async with net_app_small_ctx.run_test() as pilot:
        await pilot.pause()
        await wait_until(
            lambda: (
                task.status is TaskStatus.COMPLETED
                and not net_app_small_ctx.agent_running
            ),
            pilot,
            what="task completed despite failing compaction",
        )

    texts = event_texts(task)
    # Two threshold-level attempts (pre-continuation boundary + the retry
    # after the continuation turn), both failing, neither fatal.
    assert len([t for t in texts if t.startswith("compaction failed")]) == 2
    assert len([t for t in texts if "pausing the run" in t]) == 1
    assert not any("Context compacted" in t for t in texts)
    # Uncompressed history carried the run to the end.
    assert not any(is_summary_message(m) for m in task.messages)
    assert len(scripted.calls) == 6
    assert not task.unfinished


async def test_mid_run_hard_limit_escalates_to_mechanical(
    net_app_small_ctx: DrCodeApp,
    wide_compaction: None,
    scripted: ScriptedState,
    scripted_fills: Any,
    project_root: Path,
) -> None:
    """With a permanently broken summarizer the threshold-level gate goes
    quiet after one failure — but growth past the HARD limit (97% of the
    window) must never be allowed: the gate fires anyway and the failed
    compaction escalates to the mechanical trim instead of the run dying
    with a deterministic context-overflow 400."""
    (project_root / "README.md").write_text("hello readme")
    task = net_app_small_ctx.manager.create("docs", "long task", kind=TaskKind.RESEARCH)
    scripted_fills([100, 900, 970])
    scripted.steps = [
        tool_response("read_file", {"path": "README.md"}, "c1"),
        # 900 of 1000 — past the 80% threshold: the mid-run gate pauses…
        tool_response("read_file", {"path": "README.md"}, "c2"),
        api_error("Connection error."),  # …but the summarizer dies
        # The continuation runs on; 970 of 1000 is past the hard limit —
        # the gate must fire despite `_compaction_failed`.
        tool_response("read_file", {"path": "README.md"}, "c3"),
        api_error("Connection error."),  # the escalated attempt dies too…
        # …and the mechanical floor takes over; the run finishes.
        text_response("carried on"),
    ]

    async with net_app_small_ctx.run_test() as pilot:
        await pilot.pause()
        await wait_until(
            lambda: (
                task.status is TaskStatus.COMPLETED
                and not net_app_small_ctx.agent_running
            ),
            pilot,
            what="task completed after hard-limit mechanical escalation",
        )

    texts = event_texts(task)
    # The gate fired twice: once at the threshold, once at the hard limit.
    assert len([t for t in texts if "pausing the run to compact history" in t]) == 2
    # Exactly one plain threshold-level failure; the hard-level one is
    # reported as an escalation to the mechanical floor.
    assert len([t for t in texts if t.startswith("compaction failed: ")]) == 1
    assert any("with the fill at the hard limit" in t for t in texts)
    assert any("Context compacted mechanically" in t for t in texts)
    # The transcript carries the mechanical note: it was trimmed, not left
    # to grow uncompressed into a deterministic 400.
    assert any(is_summary_message(m) for m in task.messages)
    assert any(
        "dropped mechanically" in p["content"]
        for m in task.messages
        if is_summary_message(m)
        for p in m["parts"]
        if isinstance(p, dict) and "content" in p
    )
    # Six round-trips: three development requests, two dead summarizer
    # attempts, the final continuation.
    assert len(scripted.calls) == 6
    assert not task.unfinished


async def test_no_mid_run_pause_below_threshold(
    net_app_small_ctx: DrCodeApp,
    scripted: ScriptedState,
    scripted_fills: Any,
    project_root: Path,
) -> None:
    """A turn whose fill stays under the threshold runs to the end without
    a pause and without touching the summarizer."""
    (project_root / "README.md").write_text("hello readme")
    task = net_app_small_ctx.manager.create("docs", "long task", kind=TaskKind.RESEARCH)
    scripted_fills([500])
    scripted.steps = [
        tool_response("read_file", {"path": "README.md"}, "c1"),
        text_response("done"),
    ]

    async with net_app_small_ctx.run_test() as pilot:
        await pilot.pause()
        await wait_until(
            lambda: (
                task.status is TaskStatus.COMPLETED
                and not net_app_small_ctx.agent_running
            ),
            pilot,
            what="task completed without compaction",
        )

    texts = event_texts(task)
    assert not [t for t in texts if "Context fill" in t or "Context compacted" in t]
    assert not any(is_summary_message(m) for m in task.messages)
    assert len(scripted.calls) == 2
    assert not task.unfinished


# -- tester round context compaction --------------------------------------------------------


async def test_tester_round_compaction_replaces_round_transcript(
    net_app_small_ctx: DrCodeApp,
    wide_compaction: None,
    scripted: ScriptedState,
    scripted_fills: Any,
    project_root: Path,
) -> None:
    """A testing round whose fill crosses the threshold mid-round is paused
    at the tool boundary, compacted and resumed as a continuation turn —
    the round still reaches set_verification instead of looping in
    context-overflow retries."""
    (project_root / "README.md").write_text("hello readme")
    task = net_app_small_ctx.manager.create("feature", "implement x")
    scripted_fills([100, 900])
    scripted.steps = [
        text_response("work done"),  # development run
        # Tester request 1 reports 900 of 1000 — past the threshold:
        # the round must pause after this tool round.
        tool_response("read_file", {"path": "README.md"}),
        text_response("THE SUMMARY BODY"),  # compaction summarizer
        tool_response("set_verification", {"success": True}),  # continuation
        text_response("all checks passed"),
    ]

    async with net_app_small_ctx.run_test() as pilot:
        await pilot.pause()
        await wait_until(
            lambda: (
                task.status is TaskStatus.COMPLETED
                and not net_app_small_ctx.tester_running
            ),
            pilot,
            what="tester round completed after mid-round compaction",
        )

    texts = event_texts(task)
    assert any(
        t.startswith("Context fill 90% — pausing the tester round") for t in texts
    )
    assert any("Context compacted: testing round summarized" in t for t in texts)
    assert task.verification is VerificationStatus.PASSED
    # Five model round-trips: development, tester request, summarizer,
    # continuation (set_verification), final summary. The summarizer saw
    # the rendered ROUND transcript, the continuation started from the
    # summary (plus the original verify prompt).
    assert len(scripted.calls) == 5
    # The summarizer's transcript is the paused round: prompt, tool call,
    # (the just-executed round's result is uncommitted at the pause point —
    # same price the agent's mid-run gate pays) and nothing else.
    assert "[tool call] read_file" in scripted.calls[2]
    assert scripted.calls[2].count("[user]") == 1
    assert "[context summary]" in scripted.calls[3]
    assert "THE SUMMARY BODY" in scripted.calls[3]
    # The round transcript was replaced in place: original verify prompt
    # verbatim + the summary (merged by pydantic-ai into one request).
    final_round = task.tester_messages[-1]
    prompts = [
        p["content"]
        for m in final_round
        for p in m["parts"]
        if p["part_kind"] == "user-prompt"
    ]
    assert prompts[0].startswith("Verify completed task #")
    assert any("[context summary]" in c and "THE SUMMARY BODY" in c for c in prompts)


async def test_tester_round_compaction_records_issued_verdict_facts(
    net_app_small_ctx: DrCodeApp,
    wide_compaction: None,
    scripted: ScriptedState,
    project_root: Path,
) -> None:
    """A round compacted AFTER its set_verification verdict (the #490d5652
    class): the summary prompt carries an authoritative <task-facts> block —
    the verdict is ALREADY ISSUED and final, the fix a retry_here verdict
    sent back is QUEUED (never applied), and the fix-round counter comes
    from task.fix_rounds / max_dev_rounds, not from the conversation text —
    and the task is flagged so the resumed round's continuation turn gets
    the explicit "do not re-issue the verdict" warning."""
    from pydantic_ai.messages import (
        ModelRequest,
        ModelResponse,
        ToolCallPart,
        ToolReturnPart,
        UserPromptPart,
    )
    from pydantic_ai.usage import RequestUsage

    from drcode.core.pipeline_tester import (
        TESTER_COMPACTION_RESUME_PROMPT,
        tester_compaction_resume_prompt,
    )

    task = net_app_small_ctx.manager.create("feature", "implement x")
    net_app_small_ctx.manager.set_hold(task.id, on=True)
    task.fix_rounds = 1  # one failed fix round: round 2 of the default cap 3
    # A round whose verdict (retry_here=True) was issued and returned before
    # the compaction lands.
    task.tester_messages = [
        serialize_messages(
            [
                ModelRequest(
                    parts=[UserPromptPart(content="Verify completed task #1")]
                ),
                ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="set_verification",
                            args=(
                                '{"success": false, "retry_here": true, '
                                '"report": "regression"}'
                            ),
                            tool_call_id="c1",
                        )
                    ],
                    usage=RequestUsage(input_tokens=900, output_tokens=8),
                ),
                ModelRequest(
                    parts=[
                        ToolReturnPart(
                            tool_name="set_verification",
                            content=(
                                "Verification label set: failed. The task "
                                "returns to development (round 2/3 of its "
                                "fix loop)."
                            ),
                            tool_call_id="c1",
                        )
                    ]
                ),
            ]
        )
    ]
    net_app_small_ctx.manager.storage.save(task)
    scripted.steps = [text_response("THE SUMMARY BODY")]  # compaction summarizer

    async with net_app_small_ctx.run_test() as pilot:
        await pilot.pause()
        assert await net_app_small_ctx._maybe_compact_tester_round(task, 900) is True

    # The summarizer's prompt carries the authoritative facts anchor.
    assert "<task-facts>" in scripted.calls[0]
    assert "ALREADY ISSUED" in scripted.calls[0]
    assert "set_verification(success=False, retry_here=True)" in scripted.calls[0]
    assert "NOT applied yet" in scripted.calls[0]
    assert "cap 3" in scripted.calls[0]
    assert "the fix-round cap is NOT reached" in scripted.calls[0]
    assert "1 failed fix round(s) so far" in scripted.calls[0]
    # The task is flagged: the resumed continuation turn must warn against a
    # second set_verification in the same round.
    assert task.id in net_app_small_ctx._tester_compaction_verdict
    warned = tester_compaction_resume_prompt(True)
    assert TESTER_COMPACTION_RESUME_PROMPT in warned
    assert "Do NOT call set_verification again in this round" in warned
    # Without a pre-compaction verdict the plain resume note is unchanged.
    assert tester_compaction_resume_prompt(False) is TESTER_COMPACTION_RESUME_PROMPT


def test_tester_verdict_issued_scans_round_transcript() -> None:
    """tester_verdict_issued finds the round's set_verification call and its
    tool result (args parsed from the serialized form) — and returns None
    for a round that has not issued its verdict yet."""
    from pydantic_ai.messages import (
        ModelRequest,
        ModelResponse,
        ToolCallPart,
        ToolReturnPart,
        UserPromptPart,
    )

    from drcode.agent import tester_verdict_issued

    plain = serialize_messages(
        [
            ModelRequest(parts=[UserPromptPart(content="Verify completed task #1")]),
            ModelResponse(parts=[]),
        ]
    )
    assert tester_verdict_issued(plain) is None

    issued = serialize_messages(
        [
            ModelRequest(parts=[UserPromptPart(content="Verify completed task #1")]),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="set_verification",
                        args={"success": False, "retry_here": True},
                        tool_call_id="x1",
                    )
                ]
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name="set_verification",
                        content="returns to development",
                        tool_call_id="x1",
                    )
                ]
            ),
        ]
    )
    verdict = tester_verdict_issued(issued)
    assert verdict is not None
    assert verdict["args"] == {"success": False, "retry_here": True}
    assert verdict["result"] == "returns to development"


async def test_tester_round_compaction_without_verdict_facts_say_not_issued(
    net_app_small_ctx: DrCodeApp,
    wide_compaction: None,
    scripted: ScriptedState,
    project_root: Path,
) -> None:
    """A round compacted BEFORE its verdict: the facts anchor states the
    verdict is NOT issued yet — the resumed round still owns the decision —
    and no resume-warning flag is set."""
    from pydantic_ai.messages import (
        ModelRequest,
        ModelResponse,
        TextPart,
        UserPromptPart,
    )
    from pydantic_ai.usage import RequestUsage

    task = net_app_small_ctx.manager.create("feature", "implement x")
    net_app_small_ctx.manager.set_hold(task.id, on=True)
    task.tester_messages = [
        serialize_messages(
            [
                ModelRequest(
                    parts=[UserPromptPart(content="Verify completed task #1")]
                ),
                ModelResponse(
                    parts=[TextPart("collecting evidence")],
                    usage=RequestUsage(input_tokens=900, output_tokens=8),
                ),
            ]
        )
    ]
    net_app_small_ctx.manager.storage.save(task)
    scripted.steps = [text_response("THE SUMMARY BODY")]  # compaction summarizer

    async with net_app_small_ctx.run_test() as pilot:
        await pilot.pause()
        assert await net_app_small_ctx._maybe_compact_tester_round(task, 900) is True

    assert "<task-facts>" in scripted.calls[0]
    assert "NOT issued yet" in scripted.calls[0]
    assert "ALREADY ISSUED" not in scripted.calls[0]
    assert task.id not in net_app_small_ctx._tester_compaction_verdict


async def test_tester_round_compaction_failure_is_not_fatal(
    net_app_small_ctx: DrCodeApp,
    wide_compaction: None,
    scripted: ScriptedState,
    scripted_fills: Any,
    project_root: Path,
) -> None:
    """A failing summarizer must not kill the round: it resumes
    uncompressed as a continuation turn, the gate stays off for the task
    (no pause→resume loop) and the verification still lands."""
    (project_root / "README.md").write_text("hello readme")
    task = net_app_small_ctx.manager.create("feature", "implement x")
    scripted_fills([100, 900])
    scripted.steps = [
        text_response("work done"),
        tool_response("read_file", {"path": "README.md"}),  # fill 900 → pause
        api_error("Connection error."),  # compaction summarizer dies
        tool_response("set_verification", {"success": True}),
        text_response("all checks passed"),
    ]

    async with net_app_small_ctx.run_test() as pilot:
        await pilot.pause()
        await wait_until(
            lambda: (
                task.status is TaskStatus.COMPLETED
                and not net_app_small_ctx.tester_running
            ),
            pilot,
            what="tester round completed despite failing compaction",
        )

    texts = event_texts(task)
    assert len([t for t in texts if t.startswith("compaction failed")]) == 1
    assert len([t for t in texts if "pausing the tester round" in t]) == 1
    assert not any("Context compacted" in t for t in texts)
    assert task.verification is VerificationStatus.PASSED
    # The round went through uncompressed: no summary message anywhere.
    assert not any(is_summary_message(m) for m in task.messages)
    assert not any(is_summary_message(m) for rnd in task.tester_messages for m in rnd)
    assert len(scripted.calls) == 5


async def test_tester_round_hard_limit_escalates_to_mechanical(
    net_app_small_ctx: DrCodeApp,
    wide_compaction: None,
    scripted: ScriptedState,
    scripted_fills: Any,
    project_root: Path,
) -> None:
    """Same escalation for the testing round: with a broken summarizer the
    mid-round gate stays off at the threshold level, but a round that grows
    past the hard limit is paused anyway and trimmed mechanically — the
    verification still lands instead of the round dying with a 400."""
    (project_root / "README.md").write_text("hello readme")
    task = net_app_small_ctx.manager.create("feature", "implement x")
    scripted_fills([100, 900, 970])
    scripted.steps = [
        text_response("work done"),
        # 900 of 1000 — past the threshold: the round pauses, the
        # summarizer dies, the round resumes uncompressed.
        tool_response("read_file", {"path": "README.md"}, "c1"),
        api_error("Connection error."),
        # 970 of 1000 — past the hard limit: the gate fires despite the
        # failed summarizer, the escalated attempt dies too, the mechanical
        # floor trims the round.
        tool_response("read_file", {"path": "README.md"}, "c2"),
        api_error("Connection error."),
        tool_response("set_verification", {"success": True}),
        text_response("all checks passed"),
    ]

    async with net_app_small_ctx.run_test() as pilot:
        await pilot.pause()
        await wait_until(
            lambda: (
                task.status is TaskStatus.COMPLETED
                and not net_app_small_ctx.tester_running
            ),
            pilot,
            what="tester round completed after hard-limit mechanical escalation",
        )

    texts = event_texts(task)
    assert len([t for t in texts if "pausing the tester round" in t]) == 2
    assert len([t for t in texts if t.startswith("compaction failed: ")]) == 1
    assert any("with the fill at the hard limit" in t for t in texts)
    assert any("Context compacted mechanically" in t for t in texts)
    assert task.verification is VerificationStatus.PASSED
    # The round transcript carries the mechanical note (it was trimmed,
    # never left to grow past the limit); the agent transcript is untouched.
    final_round = task.tester_messages[-1]
    assert any(is_summary_message(m) for m in final_round)
    assert not any(is_summary_message(m) for m in task.messages)
    assert len(scripted.calls) == 7


async def test_tester_round_compaction_never_touches_agent_transcript(
    net_app_small_ctx: DrCodeApp,
    wide_compaction: None,
    scripted: ScriptedState,
    scripted_fills: Any,
    project_root: Path,
) -> None:
    """Compacting the testing round must leave task.messages — the coding
    agent's transcript — byte-for-byte intact (the two histories never
    mix)."""
    (project_root / "README.md").write_text("hello readme")
    task = net_app_small_ctx.manager.create("feature", "implement x")
    scripted_fills([100, 900])
    scripted.steps = [
        text_response("work done"),
        tool_response("read_file", {"path": "README.md"}),
        text_response("THE SUMMARY BODY"),
        tool_response("set_verification", {"success": True}),
        text_response("all checks passed"),
    ]

    async with net_app_small_ctx.run_test() as pilot:
        await pilot.pause()
        await wait_until(
            lambda: (
                task.status is TaskStatus.COMPLETED
                and not net_app_small_ctx.tester_running
            ),
            pilot,
            what="tester round completed after mid-round compaction",
        )

    assert any("Context compacted" in t for t in event_texts(task))
    # The agent transcript is exactly the development exchange (original
    # prompt + answer): no summary request, no tester tool calls leaked in.
    assert [m["kind"] for m in task.messages] == ["request", "response"]
    texts = [p["content"] for m in task.messages for p in m["parts"] if "content" in p]
    assert any(c == "implement x" for c in texts)
    assert any(c == "work done" for c in texts)
    assert not any("[context summary]" in c or "read_file" in c for c in texts)
    assert not any(is_summary_message(m) for m in task.messages)


async def test_second_mid_run_compaction_does_not_grow_summary(
    net_app_small_ctx: DrCodeApp,
    wide_compaction: None,
    scripted: ScriptedState,
    scripted_fills: Any,
    project_root: Path,
) -> None:
    """Regression: pydantic-ai merges the synthetic summary request into the
    adjacent original-prompt request on resume, so the next compaction saw
    the whole merged request as an "original prompt" and re-appended another
    summary — the transcript grew by one summary per pause→resume cycle and
    a long run could never compact its way below the threshold. Two
    consecutive compactions must leave exactly ONE summary part, holding
    the LATEST summary."""
    (project_root / "README.md").write_text("hello readme")
    task = net_app_small_ctx.manager.create("docs", "long task", kind=TaskKind.RESEARCH)
    # The pause sanitizes away the trailing unanswered tool call, so the
    # second compaction must find fresh committed activity in `rest`: the
    # continuation runs one below-threshold round (fill 500) before the
    # fill crosses again.
    scripted_fills([100, 900, 500, 900])
    scripted.steps = [
        tool_response("read_file", {"path": "README.md"}, "c1"),
        tool_response("read_file", {"path": "README.md"}, "c2"),  # 900 → compact
        text_response("SUMMARY ONE"),
        tool_response("read_file", {"path": "README.md"}, "c3"),  # 500 → carry on
        tool_response("read_file", {"path": "README.md"}, "c4"),  # 900 → compact again
        text_response("SUMMARY TWO"),
        text_response("final answer"),
    ]

    async with net_app_small_ctx.run_test() as pilot:
        await pilot.pause()
        await wait_until(
            lambda: (
                task.status is TaskStatus.COMPLETED
                and not net_app_small_ctx.agent_running
            ),
            pilot,
            what="task completed after two mid-run compactions",
        )

    texts = event_texts(task)
    assert len([t for t in texts if "Context compacted" in t]) == 2
    assert len(scripted.calls) == 7
    prompt_contents = [
        p["content"]
        for m in task.messages
        for p in m["parts"]
        if p["part_kind"] == "user-prompt" and isinstance(p["content"], str)
    ]
    summaries = [c for c in prompt_contents if c.startswith("[context summary]")]
    assert len(summaries) == 1
    assert "SUMMARY TWO" in summaries[0]
    assert "SUMMARY ONE" not in summaries[0]
    # The stale summary reaches the summarizer only as <previous-summary>
    # (the anchored chain), never as [user] conversation content.
    second_summary_prompt = scripted.calls[5]
    assert (
        "<previous-summary>\nSUMMARY ONE\n</previous-summary>" in second_summary_prompt
    )
    assert "[user]\nSUMMARY ONE" not in second_summary_prompt


async def test_second_tester_round_compaction_does_not_grow_summary(
    net_app_small_ctx: DrCodeApp,
    wide_compaction: None,
    scripted: ScriptedState,
    scripted_fills: Any,
    project_root: Path,
) -> None:
    """Regression mirror for the tester: two consecutive mid-round
    compactions of the SAME round must leave the round transcript with a
    single (latest) summary part, not an ever-growing chain — otherwise the
    round oscillates pause → compact → resume forever without a verdict."""
    (project_root / "README.md").write_text("hello readme")
    task = net_app_small_ctx.manager.create("feature", "implement x")
    scripted_fills([100, 900, 900])
    scripted.steps = [
        text_response("work done"),
        tool_response("read_file", {"path": "README.md"}),  # 900 → compact
        text_response("SUMMARY ONE"),
        tool_response("read_file", {"path": "README.md"}),  # 900 → compact again
        text_response("SUMMARY TWO"),
        tool_response("set_verification", {"success": True}),
        text_response("all checks passed"),
    ]

    async with net_app_small_ctx.run_test() as pilot:
        await pilot.pause()
        await wait_until(
            lambda: (
                task.status is TaskStatus.COMPLETED
                and not net_app_small_ctx.tester_running
            ),
            pilot,
            what="tester round completed after two mid-round compactions",
        )

    texts = event_texts(task)
    assert len([t for t in texts if "Context compacted: testing round" in t]) == 2
    assert task.verification is VerificationStatus.PASSED
    assert len(scripted.calls) == 7
    final_round = task.tester_messages[-1]
    prompt_contents = [
        p["content"]
        for m in final_round
        for p in m["parts"]
        if p["part_kind"] == "user-prompt" and isinstance(p["content"], str)
    ]
    summaries = [c for c in prompt_contents if c.startswith("[context summary]")]
    assert len(summaries) == 1
    assert "SUMMARY TWO" in summaries[0]
    assert "SUMMARY ONE" not in summaries[0]
    # Stale summary as <previous-summary> only, never as [user] content.
    assert "<previous-summary>\nSUMMARY ONE\n</previous-summary>" in scripted.calls[4]
    assert "[user]\nSUMMARY ONE" not in scripted.calls[4]


# -- header role priority (_active_header_role) -------------------------------------------


async def test_active_header_role_priority(net_app: DrCodeApp) -> None:
    """The header indicator follows the ACTIVE pipeline stage under the
    priority research > coder > tester > resolver; with nothing running
    it falls back to the coding model (the historical default)."""
    research = net_app.manager.create("r", "brief", kind=TaskKind.RESEARCH)
    feature = net_app.manager.create("f", "brief", kind=TaskKind.FEATURE)

    # Nothing runs: the coding model is shown.
    assert net_app._active_header_role() is AgentRole.CODING

    # A coding run → CODING.
    net_app._agent_runs[feature.id] = 1
    assert net_app._active_header_role() is AgentRole.CODING

    # A research run outranks the coding run.
    net_app._agent_runs[research.id] = 1
    assert net_app._active_header_role() is AgentRole.RESEARCH
    del net_app._agent_runs[research.id]

    # Tester runs (no dev runs) → TESTER, even over the resolver.
    del net_app._agent_runs[feature.id]
    net_app.tester_running = True
    net_app._resolver_running = True
    assert net_app._active_header_role() is AgentRole.TESTER
    net_app.tester_running = False

    # Resolver only → RESOLVER.
    assert net_app._active_header_role() is AgentRole.RESOLVER
    net_app._resolver_running = False
    assert net_app._active_header_role() is AgentRole.CODING


# -- connection probe (_check_model) ------------------------------------------------------


def _patch_probe_transport(
    monkeypatch: pytest.MonkeyPatch,
    handler: Callable[[httpx.Request], httpx.Response],
) -> None:
    class PatchedAsyncClient(httpx.AsyncClient):
        def __init__(self, **kwargs: Any) -> None:
            kwargs.pop("verify", None)
            kwargs["transport"] = httpx.MockTransport(handler)
            super().__init__(**kwargs)

    # The probe lives in drcode.agent_model.probe_model since the model
    # layer was split out of `agent` — patch its client, not the app's.
    monkeypatch.setattr("drcode.agent_model.httpx.AsyncClient", PatchedAsyncClient)


@pytest.mark.parametrize(
    "status,expected",
    [
        (200, "● mock-model"),
        (401, "auth failed (HTTP 401)"),
        (503, "unavailable (HTTP 503)"),
    ],
)
async def test_check_model_status_labels(
    net_app: DrCodeApp, monkeypatch: pytest.MonkeyPatch, status: int, expected: str
) -> None:
    _patch_probe_transport(monkeypatch, status_handler(status))
    async with net_app.run_test() as pilot:
        await pilot.pause()
        await net_app._check_model()
        await pilot.pause()
        label = str(net_app.model_status.render())
    assert expected in label


@pytest.mark.parametrize(
    "exc", [httpx.ConnectError("refused"), httpx.ReadTimeout("timed out")]
)
async def test_check_model_transport_error_shows_unavailable(
    net_app: DrCodeApp, monkeypatch: pytest.MonkeyPatch, exc: httpx.HTTPError
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise exc

    _patch_probe_transport(monkeypatch, handler)
    async with net_app.run_test() as pilot:
        await pilot.pause()
        await net_app._check_model()
        await pilot.pause()
        label = str(net_app.model_status.render())
    assert f"unavailable ({type(exc).__name__})" in label


async def test_check_model_ok_after_outage_triggers_recovery(
    net_app: DrCodeApp, monkeypatch: pytest.MonkeyPatch
) -> None:
    state: dict[str, int] = {"status": 503}

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(state["status"], json={}, request=request)

    _patch_probe_transport(monkeypatch, handler)
    recoveries: list[int] = []
    monkeypatch.setattr(net_app, "_recover_from_outage", lambda: recoveries.append(1))
    async with net_app.run_test() as pilot:
        await pilot.pause()
        await net_app._check_model()
        assert "unavailable" in str(net_app.model_status.render())
        # The outage is over — the recovery must un-block failed tasks.
        state["status"] = 200
        await net_app._check_model()
        await pilot.pause()
        assert "● mock-model" in str(net_app.model_status.render())
    assert recoveries == [1]


# -- failed-queue deadlock escape (_promote_failed_queue) --------------------------


async def test_all_failed_queue_is_rescued_and_redeveloped(
    net_app: DrCodeApp, scripted: ScriptedState, instant_timers: list[float]
) -> None:
    """When every queued task has failed this session and nothing is
    active, the error exclusion is lifted from all of them (with a
    notification) and development resumes by the ordinary priority rules
    — no restart needed."""
    a = net_app.manager.create("a", "brief a", kind=TaskKind.RESEARCH)
    b = net_app.manager.create("b", "brief b", kind=TaskKind.RESEARCH)
    # Both tasks fail instantly and non-retryably (HTTP 500), exhausting
    # the queue; then the rescue round re-runs them successfully.
    scripted.steps = [
        http_error(500),
        http_error(500),
        text_response("done a"),
        text_response("done b"),
    ]
    rescued: list[int] = []
    monkeypatch_ref = net_app.notifier
    monkeypatch_ref.failed_tasks_requeued = lambda count: rescued.append(count)  # type: ignore[method-assign]

    async with net_app.run_test() as pilot:
        await pilot.pause()
        await wait_until(
            lambda: (
                a.status is TaskStatus.COMPLETED and b.status is TaskStatus.COMPLETED
            ),
            pilot,
            what="both rescued tasks completed",
        )
        # The backoff state was reset by the successful model calls: a
        # later single failure must be rescued immediately again.
        assert net_app._failed_queue_rounds == 0

    assert rescued == [2]
    assert not {a.id, b.id} & net_app._agent_failed
    rescue_events = [
        t for t in event_texts(a) + event_texts(b) if "exclusion lifted" in t
    ]
    assert len(rescue_events) == 2
    # Each brief was sent exactly once (the failure never re-queues text).
    assert scripted.calls == ["brief a", "brief b", "brief a", "brief b"]


async def test_repeated_failed_queue_rescue_backs_off(
    net_app: DrCodeApp,
    scripted: ScriptedState,
    instant_timers: list[float],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After a rescue round whose tasks fail again, the next rescue waits
    out a doubled backoff (60s → 120s): a persistently broken model must
    not hot-loop the backlog."""
    a = net_app.manager.create("a", "brief a", kind=TaskKind.RESEARCH)
    b = net_app.manager.create("b", "brief b", kind=TaskKind.RESEARCH)
    # task1 fails, task2 fails, rescue round 1: both fail again — the
    # second rescue round must now wait out its backoff.
    scripted.steps = [http_error(500)] * 4
    rescued: list[int] = []
    net_app.notifier.failed_tasks_requeued = lambda count: rescued.append(count)  # type: ignore[method-assign]

    # Controllable clock for the pipeline's backoff windows (the stdlib
    # `time` module is replaced only in the pipeline's namespace, so real
    # timers and the test's own wait_until keep working).
    class _FakeTime:
        def __init__(self) -> None:
            self.now = 1000.0

        def monotonic(self) -> float:
            return self.now

    fake_time = _FakeTime()
    # The stdlib `time` module is replaced only in the pipeline layers'
    # namespaces (the core gate reads it too), so real timers and the
    # test's own wait_until keep working.
    for module in (pipeline_module, pipeline_agent_run, pipeline_tester, pipeline_deps):
        monkeypatch.setattr(module, "time", fake_time)

    async with net_app.run_test() as pilot:
        await pilot.pause()
        await wait_until(
            lambda: (
                a.status is TaskStatus.QUEUED
                and b.status is TaskStatus.QUEUED
                and {a.id, b.id} <= net_app._agent_failed
                # Rescue round 1 fired (immediately) and failed again.
                and net_app._failed_queue_rounds == 1
            ),
            pilot,
            what="queue settled after the first rescue failed again",
        )
        await pilot.pause()
        assert rescued == [2]
        assert instant_timers == [60.0]
        assert a.unfinished and b.unfinished

        # The 60s window expires: the re-advance fires rescue round 2,
        # which succeeds — the queue drains without a restart.
        fake_time.now += 130.0
        scripted.steps = [text_response("done a"), text_response("done b")]
        net_app._advance()
        await wait_until(
            lambda: (
                a.status is TaskStatus.COMPLETED and b.status is TaskStatus.COMPLETED
            ),
            pilot,
            what="both tasks completed by the second rescue round",
        )

    assert rescued == [2, 2]
    # The second round was scheduled behind the doubled delay.
    assert instant_timers == [60.0, 120.0]
    # Successful model calls reset the rescue backoff.
    assert net_app._failed_queue_rounds == 0


# -- deterministic context-overflow failures ----------------------------------------


def test_context_overflow_classifier() -> None:
    """HTTP 400 whose body says the request exceeds the model's context
    window is classified as deterministic; other statuses and other 400s
    are not."""
    from drcode.core.usage import _is_context_overflow_error

    assert _is_context_overflow_error(
        http_error(
            400,
            "This model's maximum context length is 16385 tokens, however "
            "you requested 20000 tokens in your input. Please reduce the "
            "length of the input.",
        )
    )
    assert _is_context_overflow_error(
        http_error(400, "prompt is too long: 210000 tokens > 200000 maximum")
    )
    # zveno.ai phrasing (#c1edeefe): neither the message nor the type
    # field matches any of the earlier markers, but both name the same
    # deterministic overflow — the request cannot shrink on retry.
    assert _is_context_overflow_error(
        http_error(
            400,
            "request (131186 tokens) exceeds the available context size "
            "(131072 tokens), try increasing it",
        )
    )
    assert _is_context_overflow_error(
        http_error(
            400,
            "{'code': 400, 'message': 'request (131186 tokens) exceeds the "
            "available context size (131072 tokens), try increasing it', "
            "'type': 'exceed_context_size_error', 'n_prompt_tokens': "
            "131186, 'n_ctx': 131072}",
        )
    )
    # Other 400s are ordinary failures, even non-400 overflow mentions.
    assert not _is_context_overflow_error(http_error(400, "invalid tool schema"))
    assert not _is_context_overflow_error(
        http_error(500, "maximum context length exceeded upstream")
    )
    assert not _is_context_overflow_error(api_error("Connection error."))


async def test_context_overflow_failure_is_never_rescued(
    net_app: DrCodeApp, scripted: ScriptedState, instant_timers: list[float]
) -> None:
    """A 400 context-overflow failure is deterministic: the task is marked
    dead (a separate set from the session-excluded ones), the failed-queue
    rescue escape never lifts it, and the user gets a service event plus a
    notification explaining that manual intervention is needed."""
    task = net_app.manager.create("big", "summarize the world", kind=TaskKind.RESEARCH)
    scripted.steps = [
        http_error(
            400,
            "This model's maximum context length is 16385 tokens, however "
            "you requested 20000 tokens in your input. Please reduce the "
            "length of the input.",
        )
    ]
    notified: list[str] = []
    net_app.notifier.task_context_overflow = notified.append  # type: ignore[method-assign]

    async with net_app.run_test() as pilot:
        await pilot.pause()
        await wait_until(
            lambda: (
                task.status is TaskStatus.QUEUED
                and task.id in net_app._agent_dead
                and task.id in net_app._agent_failed
            ),
            pilot,
            what="task demoted and marked dead",
        )
        await pilot.pause()
        # The deadlock escape must NOT fire for a dead-only queue: no
        # rescue round, no rescue timer, no re-run of the doomed task.
        assert net_app._failed_queue_rounds == 0
        assert instant_timers == []
        net_app._advance()
        await pilot.pause()
        assert len(scripted.calls) == 1

    assert notified == [task.title]
    texts = event_texts(task)
    assert any("exceeds the model's context window" in t for t in texts)
    assert any("manual intervention" in t for t in texts)


def test_context_overflow_classifier_matches_rejected_error_alias() -> None:
    """pydantic-ai releases surface the gateway's context-overflow 400
    under differently named exception classes (the #f425b421 log shows
    `ModelRequestRejectedError`, unknown to the isinstance-on-
    ModelHTTPError check): the classifier matches duck-typed on the
    `status_code` attribute — or the rendered "status_code: 400" message
    prefix when even the attribute is missing."""
    from drcode.core.usage import _is_context_overflow_error

    overflow = (
        "This model's maximum context length is 65536 tokens. However, "
        "your prompt contains at least 65537 input tokens, which exceeds "
        "this limit even without any output tokens."
    )

    class ModelRequestRejectedError(Exception):
        def __init__(self, status_code: int, body: str) -> None:
            super().__init__(body)
            self.status_code = status_code
            self.body = body

        def __str__(self) -> str:
            return f"status_code: {self.status_code}, body: {self.body}"

    class BareRejectedError(Exception):
        def __str__(self) -> str:
            return f"status_code: 400, body: {overflow}"

    assert _is_context_overflow_error(ModelRequestRejectedError(400, overflow))
    assert _is_context_overflow_error(BareRejectedError())
    # Other 400s and other statuses stay non-overflow under the alias too.
    assert not _is_context_overflow_error(
        ModelRequestRejectedError(400, "invalid tool schema")
    )
    assert not _is_context_overflow_error(ModelRequestRejectedError(500, overflow))


def test_deterministic_rejection_classifier() -> None:
    """HTTP 400 whose body matches a known deterministic-rejection marker
    (the #83431cb3 incident: 'System message must be at the beginning.')
    classifies as a deterministic request rejection; other bodies, other
    statuses and transport errors do not — and it stays separate from the
    context-overflow predicate (which gates the mechanical compaction)."""
    from drcode.core.usage import (
        _is_context_overflow_error,
        _is_deterministic_request_rejection,
    )

    class ModelRequestRejectedError(Exception):
        def __init__(self, status_code: int, body: str) -> None:
            super().__init__(body)
            self.status_code = status_code
            self.body = body

        def __str__(self) -> str:
            return f"status_code: {self.status_code}, body: {self.body}"

    assert _is_deterministic_request_rejection(
        http_error(400, "System message must be at the beginning.")
    )
    # Duck-typed alias classes match too.
    assert _is_deterministic_request_rejection(
        ModelRequestRejectedError(400, "system message must be at the beginning")
    )
    # Other 400 bodies, other statuses, transport errors: not rejections.
    assert not _is_deterministic_request_rejection(
        http_error(400, "invalid tool schema")
    )
    assert not _is_deterministic_request_rejection(
        http_error(500, "System message must be at the beginning.")
    )
    assert not _is_deterministic_request_rejection(
        http_error(429, "System message must be at the beginning.")
    )
    assert not _is_deterministic_request_rejection(api_error("Connection error."))
    # Non-context rejections never trip the overflow classifier either.
    assert not _is_context_overflow_error(
        http_error(400, "System message must be at the beginning.")
    )


async def test_deterministic_rejection_failure_is_never_rescued(
    net_app: DrCodeApp, scripted: ScriptedState, instant_timers: list[float]
) -> None:
    """A 400 'System message must be at the beginning.' is deterministic
    (the #83431cb3 carousel): the task is marked dead on the first
    failure, the failed-queue rescue escape never lifts it back (no more
    than one attempt per task), and the chat event names the real cause
    instead of claiming a context-window overflow."""
    task = net_app.manager.create("bad gateway", "do something", kind=TaskKind.RESEARCH)
    scripted.steps = [http_error(400, "System message must be at the beginning.")]
    overflow_notified: list[str] = []
    rejected_notified: list[str] = []
    net_app.notifier.task_context_overflow = overflow_notified.append  # type: ignore[method-assign]
    net_app.notifier.task_request_rejected = rejected_notified.append  # type: ignore[method-assign]

    async with net_app.run_test() as pilot:
        await pilot.pause()
        await wait_until(
            lambda: (
                task.status is TaskStatus.QUEUED
                and task.id in net_app._agent_dead
                and task.id in net_app._agent_failed
            ),
            pilot,
            what="task demoted and marked dead",
        )
        await pilot.pause()
        # The deadlock escape must NOT fire for a dead-only queue: the
        # old carousel (activate → 400 → rescue → activate, ~20 rounds)
        # is gone — one attempt, then nothing.
        assert net_app._failed_queue_rounds == 0
        assert instant_timers == []
        net_app._advance()
        await pilot.pause()
        assert len(scripted.calls) == 1

    assert rejected_notified == [task.title]
    assert overflow_notified == []
    texts = event_texts(task)
    assert any("deterministically rejects this request" in t for t in texts)
    assert any("manual intervention" in t for t in texts)
    # The context-overflow wording must not leak into the non-context case.
    assert not any("exceeds the model's context window" in t for t in texts)


def _tester_window_app(project_root: Path, window: int) -> DrCodeApp:
    """An app whose TESTER role resolves to a custom model with `window`
    context tokens (the coding role keeps the env default): the pre-flight
    and overflow handling of the tester rounds run against a known,
    small window while the development run is unaffected."""
    from drcode.providers import AgentRole, CustomModelEntry, set_project_custom_model

    set_project_custom_model(
        project_root,
        AgentRole.TESTER,
        CustomModelEntry(
            model="tester-m",
            base_url="http://tester/v1",
            max_context_tokens=window,
        ),
    )
    return DrCodeApp(project_root)


async def test_tester_start_prompt_preflight_trims_oversized_assignment(
    project_root: Path,
    configured_env: None,
    scripted: ScriptedState,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The original assignment alone exceeds the tester model's window:
    the start prompt is trimmed to head+tail (with an explicit note
    pointing at the full text) BEFORE the first request — the #f425b421
    class, where the round used to die on request one and loop the same
    oversized prompt on backoff forever."""
    net_app = _tester_window_app(project_root, window=30_000)
    # Deterministic framing (system prompt + tool schemas + output reserve):
    # reserve 3000 of the 30000-token window.
    monkeypatch.setattr(
        net_app, "_mechanical_framing", lambda task, role: (30_000, 2_000, 1_000)
    )
    task = net_app.manager.create("huge", "x" * 200_000, kind=TaskKind.FEATURE)
    scripted.steps = [
        text_response("work done"),  # development run
        tool_response("set_verification", {"success": True}),
        text_response("all checks passed"),
    ]

    async with net_app.run_test() as pilot:
        await pilot.pause()
        await wait_until(
            lambda: task.status is TaskStatus.COMPLETED,
            pilot,
            what="tester round completed on the trimmed prompt",
        )
        await wait_until(
            lambda: not net_app.tester_running,
            pilot,
            what="tester worker fully finished",
        )

    assert task.verification is VerificationStatus.PASSED
    texts = event_texts(task)
    assert any("start prompt was trimmed" in t for t in texts)
    # The round's user prompt carries the trim note and is far below the
    # (conservatively estimated) window.
    round_prompt = task.tester_messages[0][0]["parts"][0]["content"]
    assert "shortened to fit" in round_prompt
    assert len(round_prompt) < 30_000 * 3  # window * chars-per-token
    # No failure bookkeeping left behind.
    assert task.id not in net_app._tester_fail_count
    assert task.id not in net_app._tester_retry_at


async def test_tester_prompt_preflight_trims_oversized_dev_report(
    project_root: Path,
    configured_env: None,
    scripted: ScriptedState,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The developer's report alone pushes the start prompt over the
    tester model's window: the pre-flight trims the REPORT block to
    head+tail (the assignment stays verbatim — it is under the floor) and
    the round proceeds instead of dying on its first request."""
    net_app = _tester_window_app(project_root, window=3_000)
    # Deterministic framing: reserve 1650 of the 3000-token window.
    monkeypatch.setattr(
        net_app, "_mechanical_framing", lambda task, role: (3_000, 1_200, 450)
    )
    task = net_app.manager.create(
        "small", "Make the button blue", kind=TaskKind.FEATURE
    )
    # final_response_text caps at 4000 chars — stay under it so both
    # markers survive into the transcript.
    report = "REPORTHEAD-" + "x" * (4000 - 22) + "-REPORTTAIL"
    scripted.steps = [
        text_response(report),  # development run's final report
        tool_response("set_verification", {"success": True}),
        text_response("all checks passed"),
    ]

    async with net_app.run_test() as pilot:
        await pilot.pause()
        await wait_until(
            lambda: task.status is TaskStatus.COMPLETED,
            pilot,
            what="tester round completed on the trimmed report",
        )
        await wait_until(
            lambda: not net_app.tester_running,
            pilot,
            what="tester worker fully finished",
        )

    assert task.verification is VerificationStatus.PASSED
    texts = event_texts(task)
    assert any("start prompt was trimmed" in t for t in texts)
    round_prompt = task.tester_messages[0][0]["parts"][0]["content"]
    assert "Developer's report" in round_prompt
    assert "Make the button blue" in round_prompt  # the assignment, untouched
    assert "REPORTHEAD-" in round_prompt  # head kept
    assert "-REPORTTAIL" in round_prompt  # tail kept
    assert "shortened to fit" in round_prompt  # the trim note
    assert len(round_prompt) < 3_000 * 3  # window * chars-per-token


async def test_tester_start_prompt_hopeless_gives_up_without_request(
    project_root: Path,
    configured_env: None,
    scripted: ScriptedState,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Even a trimmed start prompt cannot fit the tester model's window
    (the framing alone leaves no usable budget): the request is never
    sent, the task completes FAILED with an actionable service event — no
    backoff carousel."""
    net_app = _tester_window_app(project_root, window=5_000)
    # Deterministic framing: reserve 4600 of the 5000-token window — less
    # than the minimum usable prompt budget remains, nothing fits.
    monkeypatch.setattr(
        net_app, "_mechanical_framing", lambda task, role: (5_000, 4_200, 400)
    )
    task = net_app.manager.create("huge", "y" * 100_000, kind=TaskKind.FEATURE)
    scripted.steps = [text_response("work done")]  # development run only
    notified: list[str] = []
    net_app.notifier.task_context_overflow = notified.append  # type: ignore[method-assign]

    async with net_app.run_test() as pilot:
        await pilot.pause()
        await wait_until(
            lambda: (
                task.status is TaskStatus.COMPLETED
                and task.verification is VerificationStatus.FAILED
            ),
            pilot,
            what="tester round given up without a request",
        )
        await pilot.pause()

    # Exactly one model call — the development run. The tester was never
    # invoked.
    assert len(scripted.calls) == 1
    texts = event_texts(task)
    assert any("testing round is given up" in t for t in texts)
    assert any("re-queue" in t for t in texts)
    assert notified == [task.title]
    assert task.id not in net_app._tester_retry_at


async def test_tester_round_overflow_compacts_once_then_passes(
    project_root: Path,
    configured_env: None,
    scripted: ScriptedState,
    instant_timers: list[float],
) -> None:
    """A context-overflow 400 mid-round is NOT a transient error: the round
    is compacted in place regardless of the threshold (forced — the round
    died before any tool boundary) and retried once as a continuation."""
    net_app = _tester_window_app(project_root, window=200_000)
    task = net_app.manager.create("feature", "implement x", kind=TaskKind.FEATURE)
    overflow_400 = (
        "This model's maximum context length is 65536 tokens. However, "
        "your prompt contains at least 65537 input tokens."
    )
    scripted.steps = [
        text_response("work done"),  # development run
        http_error(400, overflow_400),  # tester request 1 — overflow
        text_response("ROUND SUMMARY"),  # the forced compaction's summarizer
        tool_response("set_verification", {"success": True}),  # resumed round
        text_response("all checks passed"),
    ]

    async with net_app.run_test() as pilot:
        await pilot.pause()
        await wait_until(
            lambda: task.status is TaskStatus.COMPLETED,
            pilot,
            what="forced compaction recovered the round",
        )
        await wait_until(
            lambda: not net_app.tester_running,
            pilot,
            what="tester worker fully finished",
        )

    assert task.verification is VerificationStatus.PASSED
    texts = event_texts(task)
    assert any("compacting the testing round" in t for t in texts)
    assert not any("testing round is given up" in t for t in texts)
    # One testing round total (the retry continued it, no restart).
    assert len(task.tester_messages) == 1
    # The single retry budget was consumed and cleared on completion.
    assert task.id not in net_app._tester_overflow_retried
    assert task.id not in net_app._tester_fail_count


async def test_tester_round_second_overflow_gives_up(
    project_root: Path,
    configured_env: None,
    scripted: ScriptedState,
    instant_timers: list[float],
) -> None:
    """The forced-compaction recovery is a ONE-shot: a context overflow on
    the resumed round gives the testing round up — the task completes
    FAILED with an actionable event instead of looping 400s forever."""
    net_app = _tester_window_app(project_root, window=200_000)
    task = net_app.manager.create("feature", "implement x", kind=TaskKind.FEATURE)
    overflow_400 = (
        "This model's maximum context length is 65536 tokens. However, "
        "your prompt contains at least 65537 input tokens."
    )
    scripted.steps = [
        text_response("work done"),  # development run
        http_error(400, overflow_400),  # tester request 1 — first overflow
        text_response("ROUND SUMMARY"),  # forced compaction
        http_error(400, overflow_400),  # resumed round — second overflow
    ]
    notified: list[str] = []
    net_app.notifier.task_context_overflow = notified.append  # type: ignore[method-assign]

    async with net_app.run_test() as pilot:
        await pilot.pause()
        await wait_until(
            lambda: (
                task.status is TaskStatus.COMPLETED
                and task.verification is VerificationStatus.FAILED
            ),
            pilot,
            what="second overflow gave the round up",
        )
        await pilot.pause()

    texts = event_texts(task)
    assert any("testing round is given up" in t for t in texts)
    assert any("Pick a larger-window model" in t for t in texts)
    assert notified == [task.title]
    # No retry scheduled: the deterministic error must not loop.
    assert task.id not in net_app._tester_retry_at
    assert task.id not in net_app._tester_fail_count


# -- mid-round compaction: the continuation note -----------------------------------


async def test_compact_transcript_selects_template_by_summary_role(
    net_app_small_ctx: DrCodeApp,
    wide_compaction: None,
    scripted: ScriptedState,
) -> None:
    """The tester round's summary is built with the tester template (the
    "Verification evidence" section: checks + exact outcomes, reviewed
    files/diffs with verdicts); the main-agent transcript keeps the
    developer template without it. The reduce step receives the same
    role-specific template (its prompt is built from the same variable)."""
    from pydantic_ai.messages import ModelRequest, UserPromptPart

    task = net_app_small_ctx.manager.create("feature", "implement x")
    net_app_small_ctx.manager.set_hold(task.id, on=True)
    messages = serialize_messages(
        [
            ModelRequest(parts=[UserPromptPart(content="long task " * 200)]),
            ModelRequest(
                parts=[
                    UserPromptPart(content="[tool result for run_bash]\n" + "x" * 4000)
                ]
            ),
        ]
    )
    scripted.steps = [text_response("SUMMARY BODY") for _ in range(2)]
    async with net_app_small_ctx.run_test() as pilot:
        await pilot.pause()
        result_tester = await net_app_small_ctx._compact_transcript(
            messages, AgentRole.TESTER, task, "testing round"
        )
        failed_tester = result_tester[2]
        result_dev = await net_app_small_ctx._compact_transcript(
            messages, AgentRole.CODING, task, "history"
        )
        failed_dev = result_dev[2]
    assert not failed_tester and not failed_dev
    assert "Verification evidence" in scripted.calls[0]
    assert "Verification evidence" not in scripted.calls[1]


def _prompt_texts(round_messages: list[dict[str, Any]]) -> list[str]:
    return [
        p["content"]
        for m in round_messages
        if m.get("kind") == "request" or m.get("role") == "request"
        for p in m.get("parts", [])
        if p.get("part_kind") == "user-prompt" and isinstance(p.get("content"), str)
    ]


def _fake_tester_live_tokens(
    monkeypatch: pytest.MonkeyPatch, threshold_tokens: int
) -> None:
    """Make the tester's live context reading report `threshold_tokens`
    (of the 1000-token small-ctx window) while the round transcript is
    still uncompacted. The streamed FunctionModel carries no usage, so the
    real run_context_tokens returns None and the mid-round gate would never
    fire; the fake mirrors the real semantics — the reading exists only
    while the transcript it belongs to is on screen (a compacted round
    reads None, like the stale-reading drop in run_tester)."""
    from pydantic_ai.messages import ModelRequest, UserPromptPart

    from drcode.agent import COMPACTION_SUMMARY_PREFIX

    def fake(run: Any) -> int | None:
        try:
            msgs = run.all_messages()
        except Exception:  # noqa: BLE001 - mirrors run_context_tokens: state may be mid-teardown
            return None
        texts = [
            p.content
            for m in msgs
            if isinstance(m, ModelRequest)
            for p in m.parts
            if isinstance(p, UserPromptPart) and isinstance(p.content, str)
        ]
        if not any(t.startswith("Verify completed task") for t in texts):
            return None
        if any(t.startswith(COMPACTION_SUMMARY_PREFIX) for t in texts):
            return None
        return threshold_tokens

    monkeypatch.setattr(pipeline_tester, "run_context_tokens", fake)


async def test_tester_round_compaction_resumes_with_continuation_note(
    net_app_small_ctx: DrCodeApp,
    wide_compaction: None,
    scripted: ScriptedState,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A successful mid-round compaction resumes the round with the
    continuation note (the summary records the checks already run and their
    outcomes — the model must continue, not restart the verification). The
    note lands in the round transcript after the summary carrier, and the
    summarizer call used the tester template."""
    from pydantic_ai.messages import ModelResponse, ToolCallPart
    from pydantic_ai.usage import RequestUsage

    from drcode.agent import COMPACTION_RESUME_PREFIX, COMPACTION_SUMMARY_PREFIX

    _fake_tester_live_tokens(monkeypatch, 950)
    task = net_app_small_ctx.manager.create("feature", "implement x")
    scripted.steps = [
        text_response("work done"),  # development run
        ModelResponse(  # tester: a check to run, fill above the threshold
            parts=[
                ToolCallPart(
                    tool_name="run_bash", args={"command": "echo hi"}, tool_call_id="c1"
                )
            ],
            usage=RequestUsage(input_tokens=950, output_tokens=8),
        ),
        text_response("THE SUMMARY BODY"),  # the summarizer
        tool_response("set_verification", {"success": True}),  # resumed round
        text_response("all checks passed"),
    ]

    async with net_app_small_ctx.run_test() as pilot:
        await pilot.pause()
        await wait_until(
            lambda: task.status is TaskStatus.COMPLETED,
            pilot,
            what="testing round completed after the mid-round compaction",
        )
        await wait_until(
            lambda: not net_app_small_ctx.tester_running,
            pilot,
            what="tester worker fully finished",
        )

    assert task.verification is VerificationStatus.PASSED
    # One round, compacted in place: original prompt + summary carrier +
    # the continuation note.
    assert len(task.tester_messages) == 1
    texts = _prompt_texts(task.tester_messages[0])
    assert any(t.startswith(COMPACTION_SUMMARY_PREFIX) for t in texts)
    notes = [t for t in texts if t.startswith(COMPACTION_RESUME_PREFIX)]
    assert len(notes) == 1
    # The summarizer saw the tester template with the evidence section.
    assert any("Verification evidence" in c for c in scripted.calls)
    # The developer transcript is untouched.
    assert not any(is_summary_message(m) for m in task.messages)


async def test_tester_round_failed_compaction_resumes_without_note(
    net_app_small_ctx: DrCodeApp,
    wide_compaction: None,
    scripted: ScriptedState,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When the summarizer fails (the gate disarms for the task), the round
    resumes as a plain continuation: no continuation note is sent."""
    from pydantic_ai.messages import ModelResponse, ToolCallPart
    from pydantic_ai.usage import RequestUsage

    from drcode.agent import COMPACTION_RESUME_PREFIX

    _fake_tester_live_tokens(monkeypatch, 950)
    task = net_app_small_ctx.manager.create("feature", "implement x")
    scripted.steps = [
        text_response("work done"),  # development run
        ModelResponse(  # tester: a check to run, fill above the threshold
            parts=[
                ToolCallPart(
                    tool_name="run_bash", args={"command": "echo hi"}, tool_call_id="c1"
                )
            ],
            usage=RequestUsage(input_tokens=950, output_tokens=8),
        ),
        api_error("Connection error."),  # the summarizer fails
        tool_response("set_verification", {"success": True}),  # plain resume
        text_response("all checks passed"),
    ]

    async with net_app_small_ctx.run_test() as pilot:
        await pilot.pause()
        await wait_until(
            lambda: task.status is TaskStatus.COMPLETED,
            pilot,
            what="testing round completed after the failed compaction",
        )
        await wait_until(
            lambda: not net_app_small_ctx.tester_running,
            pilot,
            what="tester worker fully finished",
        )

    assert task.verification is VerificationStatus.PASSED
    assert task.id in net_app_small_ctx._tester_compaction_failed
    assert len(task.tester_messages) == 1
    assert not any(
        t.startswith(COMPACTION_RESUME_PREFIX)
        for t in _prompt_texts(task.tester_messages[0])
    )


async def test_agent_compaction_failure_does_not_disable_tester_round_gate(
    net_app_small_ctx: DrCodeApp,
    wide_compaction: None,
    scripted: ScriptedState,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The #c1edeefe poisoning: a compaction failure (or a livelock stop) of
    the AGENT transcript used to land in the sets the tester's mid-round
    gate also consulted — the round then crossed the model's whole window
    with the gate silently refusing to fire and died on a deterministic
    context overflow with no compaction attempt at all. The tester keeps
    its own bookkeeping now: an agent-transcript failure must leave the
    round's gate fully armed (including the hard-limit level, whose
    mechanical escalation does not depend on the summarizer)."""
    from pydantic_ai.messages import ModelResponse, ToolCallPart
    from pydantic_ai.usage import RequestUsage

    _fake_tester_live_tokens(monkeypatch, 950)
    task = net_app_small_ctx.manager.create("feature", "implement x")
    # Poison the AGENT transcript's gate bookkeeping (a broken summarizer /
    # livelock stop of a development round).
    net_app_small_ctx._compaction_failed.add(task.id)
    net_app_small_ctx._hard_limit_exhausted.add(task.id)
    scripted.steps = [
        text_response("work done"),  # development run
        ModelResponse(  # tester: a check to run, fill above the threshold
            parts=[
                ToolCallPart(
                    tool_name="run_bash", args={"command": "echo hi"}, tool_call_id="c1"
                )
            ],
            usage=RequestUsage(input_tokens=950, output_tokens=8),
        ),
        text_response("THE SUMMARY BODY"),  # the summarizer
        tool_response("set_verification", {"success": True}),  # resumed round
        text_response("all checks passed"),
    ]

    async with net_app_small_ctx.run_test() as pilot:
        await pilot.pause()
        await wait_until(
            lambda: task.status is TaskStatus.COMPLETED,
            pilot,
            what="testing round compacted despite the agent's poisoned gate",
        )
        await wait_until(
            lambda: not net_app_small_ctx.tester_running,
            pilot,
            what="tester worker fully finished",
        )

    assert task.verification is VerificationStatus.PASSED
    texts = event_texts(task)
    # The mid-round gate fired despite the agent-level latches.
    assert any("compacting the testing round" in t for t in texts)
    assert any(is_summary_message(m) for m in task.tester_messages[0])
    # The round's success touched only the tester's own sets.
    assert task.id not in net_app_small_ctx._tester_compaction_failed
    assert task.id not in net_app_small_ctx._tester_hard_limit_exhausted
    assert task.id in net_app_small_ctx._compaction_failed
    assert task.id in net_app_small_ctx._hard_limit_exhausted
