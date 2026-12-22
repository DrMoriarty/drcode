"""Incident #fbc805da: a run dying with pydantic-ai's
OutputTokenLimitExceeded (the response hit the model's `max_tokens` cap —
a thinking model burning the whole derived default before any usable
output).

The failure is deterministic UNTIL the model configuration changes: a
retry with the same settings is the same guaranteed cut-off and burns
another full-price request each round. So the task is demoted + parked
(`_agent_config_dead`) — the failed-queue rescue must NOT lift it back
into an unbounded retry loop — and a model-configuration change
(max_tokens / the model itself) must release it back into development
without an app restart.

The model layer is the REAL `OpenAIChatModel` behind a scripted SSE
endpoint: the cut-off response arrives as a streamed
`finish_reason='length'` chunk with no usable content, exactly the
production shape (a FunctionModel-raised exception skips pydantic-ai's
raise site and does not reproduce the flow)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import httpx
import pytest

from drcode import agent_model
from drcode.models import TaskKind, TaskStatus
from drcode.providers import AgentRole
from drcode.tui.app import DrCodeApp
from tests.network_mocks import (
    MOCK_BASE_URL,
    mock_openai_model,
    sse_body,
    sse_text_stream,
    wait_until,
)


def sse_length_stream() -> str:
    """A chat-completions SSE stream ending with finish_reason='length'
    and NO usable content: thinking only, then the length cut-off (the
    x5-airun thinking-model shape of the incident)."""
    role = {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "mock-model",
        "choices": [
            {"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}
        ],
    }
    thinking = {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "mock-model",
        "choices": [
            {
                "index": 0,
                "delta": {"reasoning_content": "long thinking..."},
                "finish_reason": None,
            }
        ],
    }
    last = {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "mock-model",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
        "usage": {
            "prompt_tokens": 22826,
            "completion_tokens": 16384,
            "total_tokens": 39210,
        },
    }
    return sse_body(role, thinking, last)


@pytest.fixture
def configured_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DRCODE_MODEL", "mock-model")
    monkeypatch.setenv("DRCODE_API_KEY", "mock-key")
    monkeypatch.setenv("DRCODE_BASE_URL", MOCK_BASE_URL)


@pytest.fixture
def sse_gateway(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The mock gateway: answers every request with the next body in the
    list; when the list is empty, repeats the LAST body (a stable
    cut-off — the retry with unchanged settings sees the same
    truncation, exactly like the real gateway)."""
    bodies: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if not bodies:
            raise AssertionError("gateway: no scripted body and no previous one")
        return httpx.Response(
            200,
            content=bodies[-1],
            headers={"content-type": "text/event-stream"},
            request=request,
        )

    monkeypatch.setattr(
        agent_model,
        "build_model",
        lambda cfg, announce_wait=None: mock_openai_model(handler),
    )
    return bodies


@pytest.fixture
def instant_timers(net_app: DrCodeApp, monkeypatch: pytest.MonkeyPatch) -> list[float]:
    delays: list[float] = []

    def fake_set_timer(
        delay: float, callback: Callable[[], Any], *args: Any, **kwargs: Any
    ) -> None:
        delays.append(delay)
        net_app.call_later(callback, *args, **kwargs)

    monkeypatch.setattr(net_app, "set_timer", cast(Any, fake_set_timer))
    return delays


@pytest.fixture
def net_app(project_root: Path, configured_env: None) -> DrCodeApp:
    return DrCodeApp(project_root)


async def test_output_token_limit_parks_until_config_change(
    net_app: DrCodeApp,
    sse_gateway: list[str],
    instant_timers: list[float],
) -> None:
    task = net_app.manager.create("t", "brief t", kind=TaskKind.RESEARCH)
    sse_gateway.append(sse_length_stream())

    async with net_app.run_test() as pilot:
        await pilot.pause()
        await wait_until(
            lambda: (
                task.status is TaskStatus.QUEUED
                and task.unfinished
                and task.id in net_app._agent_config_dead
                and task.id in net_app._agent_failed
            ),
            pilot,
            what="task demoted and parked as config-dead",
        )
        # The park notice explains the remedy, and the raw exception is
        # logged for the bug report.
        texts = [e.text for e in task.events]
        assert any("max_tokens cap" in t for t in texts)
        assert any(t.startswith("OutputTokenLimitExceeded:") for t in texts)

        # The rescue must NOT lift the parking: no second model request
        # fires, no rescue round runs, the task waits in the queue.
        await pilot.pause()
        assert len(sse_gateway) == 1  # exactly the failed request
        assert net_app._failed_queue_rounds == 0
        assert task.status is TaskStatus.QUEUED

        # The user raises the cap (the incident's remedy: the role's
        # max_tokens override in .drcode/settings.json — the same layer
        # _apply_role_overrides reads) — the effective coding
        # configuration changes and the parking is released; the next
        # pipeline advance promotes the task and it completes.
        sse_gateway.append(sse_text_stream("done t"))
        settings = net_app.settings_store.load()
        settings.role_max_tokens[AgentRole.RESEARCH.value] = 32000
        net_app.settings_store.save(settings)
        net_app.invalidate_resolved_configs()
        assert task.id not in net_app._agent_config_dead
        assert task.id not in net_app._agent_failed
        release_events = [
            e.text
            for e in task.events
            if "Model configuration" in e.text and "changed" in e.text
        ]
        assert release_events, "the release must be announced in the task chat"

        net_app._advance()
        await wait_until(
            lambda: task.status is TaskStatus.COMPLETED,
            pilot,
            what="released task completed",
        )
        # One failed request + one good one — no burn loop in between.
        assert len(sse_gateway) == 2

    assert task.id not in net_app._agent_config_dead
