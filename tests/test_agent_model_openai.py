"""The OpenAI wire-API branch of the model layer: `OpenAIResponsesModel`
vs `OpenAIChatModel` (tests/test_agent_model_openai.py).

Some OpenAI model families (gpt-5.4, gpt-5.6, the whole gpt-6 family —
gpt-6-luna included) reject function tools over Chat Completions while
reasoning is on: pydantic-ai raises a bare `ModelRequestRejectedError`
before anything is sent, which drcode's retry layer classified as a
transient network error (incident 2026-12-22: openai/gpt-6-luna in
~/pr/mAPEX2-quant, 5 retries + outage mode). The fix: `build_model`
constructs an `OpenAIResponsesModel` (same `AsyncOpenAI` client, POST
/v1/responses) when the model needs it — automatically by the pydantic-ai
model-name profile, or by the catalog entry's manual `api` choice.

All HTTP here goes through httpx.MockTransport — no real API.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from openai import AsyncOpenAI
from pydantic_ai import Agent
from pydantic_ai.exceptions import (
    ModelHTTPError,
    ModelRequestRejectedError,
)
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel

from drcode import agent_model
from drcode.config import Config
from tests.network_mocks import completion_payload, status_handler

RESTRICTED_MODEL = "gpt-6-luna"
PLAIN_MODEL = "mock-model"


def make_config(**overrides: object) -> Config:
    kwargs: dict[str, object] = {
        "project_root": Path.cwd(),
        "model": PLAIN_MODEL,
        "api_key": "sk-test",
        "base_url": "http://mock.local/v1",
    }
    kwargs.update(overrides)
    return Config(**kwargs)  # type: ignore[arg-type]


def _patch_client(monkeypatch, handler) -> dict[str, Any]:
    """Route every `agent_model.AsyncOpenAI` through `handler`, recording
    the seen request URL and body."""
    seen: dict[str, Any] = {}

    def handler_recording(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return handler(request)

    real_cls = agent_model.AsyncOpenAI

    def factory(**kwargs: object) -> AsyncOpenAI:
        kwargs["http_client"] = httpx.AsyncClient(
            transport=httpx.MockTransport(handler_recording)
        )
        kwargs["max_retries"] = 0
        return real_cls(**kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(agent_model, "AsyncOpenAI", factory)
    return seen


def _responses_payload(text: str = "ok") -> dict[str, Any]:
    """A minimal /v1/responses JSON body the openai SDK parses."""
    return {
        "id": "resp_1",
        "object": "response",
        "created_at": 1,
        "status": "completed",
        "model": RESTRICTED_MODEL,
        "output": [
            {
                "type": "message",
                "id": "msg_1",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        ],
        "usage": {"input_tokens": 3, "output_tokens": 1, "total_tokens": 4},
    }


async def _run_with_tool(model: Any) -> None:
    """One agent run declaring a function tool (the request kind the
    restricted models reject over Chat Completions)."""

    def double(x: int) -> int:
        """Double the number."""
        return x * 2

    ag = Agent(model, tools=[double])
    await ag.run("hi")


# -- auto choice -----------------------------------------------------------------


def test_auto_keeps_chat_completions_for_unflagged_models(monkeypatch) -> None:
    """A model pydantic-ai does not flag keeps the historical
    `OpenAIChatModel` / POST /chat/completions path — no behavior change
    for existing setups."""
    seen = _patch_client(
        monkeypatch, lambda request: httpx.Response(200, json=completion_payload("ok"))
    )
    model = agent_model.build_model(make_config())
    assert isinstance(model, OpenAIChatModel)
    asyncio.run(_run_with_tool(model))
    assert seen["url"].startswith("http://mock.local/v1/chat/completions")
    assert seen["body"]["tools"]


def test_auto_builds_responses_model_for_restricted_models(monkeypatch) -> None:
    """A model-name-flagged model (gpt-6-luna: chat rejects tools while
    reasoning is on) gets an `OpenAIResponsesModel` — the same AsyncOpenAI
    client, requests going to POST /v1/responses carrying the tools."""
    seen = _patch_client(
        monkeypatch, lambda request: httpx.Response(200, json=_responses_payload())
    )
    model = agent_model.build_model(make_config(model=RESTRICTED_MODEL))
    assert isinstance(agent_model.unwrap_model(model), OpenAIResponsesModel)
    asyncio.run(_run_with_tool(model))
    assert seen["url"].startswith("http://mock.local/v1/responses")
    assert seen["body"]["tools"]
    # The cache_prompt flag is a Chat Completions body field; strict
    # Responses endpoints reject unknown top-level fields.
    assert "cache_prompt" not in seen["body"]


def test_auto_uses_responses_for_the_whole_restricted_family() -> None:
    """The auto rule follows pydantic-ai's profile, so every flagged family
    (gpt-5.4*, gpt-5.6*, gpt-6*) routes to Responses."""
    for name in ("gpt-5.4", "gpt-5.6", "gpt-6-luna", "gpt-6-sol"):
        assert agent_model.uses_responses_api(make_config(model=name))
    for name in (PLAIN_MODEL, "gpt-4o", "gpt-5", "qwen3-coder-30b", ""):
        assert not agent_model.uses_responses_api(make_config(model=name))


def test_auto_degrades_junk_choice_by_profile() -> None:
    """Junk in the resolved `provider_api` degrades to the auto decision —
    never a validation failure, never a crash (principle 0c5910b6)."""
    assert agent_model.uses_responses_api(
        make_config(model=RESTRICTED_MODEL, provider_api="junk")
    )
    assert not agent_model.uses_responses_api(
        make_config(model=PLAIN_MODEL, provider_api="junk")
    )
    # Case-insensitive explicit values.
    assert agent_model.uses_responses_api(
        make_config(model=PLAIN_MODEL, provider_api="RESPONSES")
    )
    assert not agent_model.uses_responses_api(
        make_config(model=RESTRICTED_MODEL, provider_api=" Chat ")
    )


# -- manual choice ---------------------------------------------------------------


def test_explicit_chat_forces_chat_completions_even_for_restricted_models(
    monkeypatch,
) -> None:
    """`api: "chat"` pins the old path: a proxy that translates
    /chat/completions itself must keep receiving chat requests."""
    seen = _patch_client(
        monkeypatch, lambda request: httpx.Response(200, json=completion_payload("ok"))
    )
    model = agent_model.build_model(
        make_config(model=RESTRICTED_MODEL, provider_api="chat")
    )
    assert isinstance(model, OpenAIChatModel)
    # The chat model's client-side guard fires before anything is sent —
    # the exact bare ModelRequestRejectedError of the incident. Forcing
    # "chat" keeps that contract: the pin is for proxies that do their own
    # reasoning/tool translation and must keep receiving chat requests.
    with pytest.raises(ModelRequestRejectedError):
        asyncio.run(_run_with_tool(model))
    # Nothing left the process: no request was made at all.
    assert "url" not in seen


def test_explicit_responses_for_a_plain_model(monkeypatch) -> None:
    """`api: "responses"` sends an unflagged model to /v1/responses too —
    the manual escape hatch for gateways serving restricted models under
    names pydantic-ai does not know."""
    seen = _patch_client(
        monkeypatch, lambda request: httpx.Response(200, json=_responses_payload())
    )
    model = agent_model.build_model(
        make_config(model=PLAIN_MODEL, provider_api="responses")
    )
    assert isinstance(agent_model.unwrap_model(model), OpenAIResponsesModel)
    asyncio.run(_run_with_tool(model))
    assert seen["url"].startswith("http://mock.local/v1/responses")


# -- wrappers / introspection ------------------------------------------------------


def test_wrappers_and_client_introspection_work_for_responses_model() -> None:
    """ThrottledModel wraps a Responses model like a chat one, and
    `unwrap_model` / `openai_client_of` peel it off — the existing obwязки
    must be wire-API agnostic."""
    model = agent_model.build_model(
        make_config(model=RESTRICTED_MODEL, provider_max_parallel_requests=2)
    )
    assert isinstance(model, agent_model.ThrottledModel)
    inner = agent_model.unwrap_model(model)
    assert isinstance(inner, OpenAIResponsesModel)
    client = agent_model.openai_client_of(model)
    assert isinstance(client, AsyncOpenAI)
    assert client.max_retries == 0


# -- base_model_settings -----------------------------------------------------------


def test_base_model_settings_unchanged_for_chat_path() -> None:
    """The chat path keeps the exact historical settings shape."""
    settings = agent_model.base_model_settings(
        make_config(model=PLAIN_MODEL, reasoning_effort="high")
    )
    body = settings["extra_body"]
    assert body["cache_prompt"] is True
    assert body["reasoning_effort"] == "high"
    assert "openai_reasoning_effort" not in settings


def test_base_model_settings_converted_for_responses() -> None:
    """On the Responses path the chat-only fields are translated/dropped:
    reasoning_effort becomes `openai_reasoning_effort`, cache_prompt and
    the Anthropic-style thinking block vanish, provider extra-body fields
    and max_tokens survive."""
    settings = agent_model.base_model_settings(
        make_config(
            model=RESTRICTED_MODEL,
            reasoning_effort="high",
            thinking_budget=1024,
            provider_extra_body={"top_p": 0.5},
            max_tokens=16384,
        )
    )
    assert settings["openai_reasoning_effort"] == "high"
    body = settings["extra_body"]
    assert "cache_prompt" not in body
    assert "reasoning_effort" not in body
    assert "thinking" not in body
    # Provider routing knobs ride along on both wire APIs.
    assert body["top_p"] == 0.5
    assert settings["max_tokens"] == 16384


def test_base_model_settings_effort_off_disables_thinking_on_responses() -> None:
    """The "off" sentinel (never send the field) becomes the unified
    `thinking=False` on the Responses path — a thinking-by-default model
    (gpt-6-luna) can still be asked not to reason."""
    settings = agent_model.base_model_settings(
        make_config(model=RESTRICTED_MODEL, reasoning_effort="off")
    )
    assert settings["thinking"] is False
    assert "openai_reasoning_effort" not in settings
    assert "reasoning_effort" not in settings["extra_body"]


# -- degradation of endpoint failures ----------------------------------------------


async def test_responses_endpoint_error_surfaces_as_model_http_error(
    monkeypatch,
) -> None:
    """A provider without a /responses endpoint answers 404: the error must
    surface as the ordinary `ModelHTTPError` (the general degradation
    rules, principle 717651f7) — not kill the run machinery with an
    unexpected exception type."""
    _patch_client(monkeypatch, status_handler(404))
    model = agent_model.build_model(make_config(model=RESTRICTED_MODEL))
    ag = Agent(model)
    with pytest.raises(ModelHTTPError) as exc_info:
        await ag.run("hi")
    assert exc_info.value.status_code == 404
    assert exc_info.value.model_name == RESTRICTED_MODEL
