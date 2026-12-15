"""Transcript helpers: serialize/load messages, track usage, render for chat.

Serialization (`serialize_messages` / `load_messages`) round-trips the
pydantic-ai transcript; the API-valid truncation helpers (`sanitized_messages`,
`resumable_history`, `ends_with_open_request`) guard an interrupted tail; the
usage helpers (`_usage_context_tokens`, `last_context_tokens`,
`run_context_tokens`, `last_response_usage`) feed the TUI accumulator; and
`extract_display` renders the transcript into timestamped (role, text) lines
for the chat thread.
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    # Type-only: the runtime imports happen inside the functions below so
    # this module (on the TUI cold-start path via `task_manager`) never
    # pulls the pydantic_ai stack.
    from pydantic_ai.agent import AgentRun
    from pydantic_ai.messages import (
        ModelMessage,
    )
    from pydantic_ai.usage import RunUsage

# Marker prefix of the synthetic user message that carries the compaction
# summary inside the transcript. Lets us (a) feed the previous summary back
# to the summarizer as <previous-summary> on the next compaction and
# (b) render it in the chat as a "context compacted" block instead of a
# regular user message.
COMPACTION_SUMMARY_PREFIX = "[context summary]"

# Marker prefix of the synthetic user message a paused round is resumed
# with after a SUCCESSFUL compaction ("the summary above replaces the
# dropped tool results — continue from the remaining steps"). Marks the
# message as compaction machinery, like COMPACTION_SUMMARY_PREFIX: it is
# never preserved verbatim across compactions (it rides in `rest` and is
# summarized) and is not a user prompt for any user-side extraction.
COMPACTION_RESUME_PREFIX = "[compaction note]"

# Marker prefix of the synthetic user message appended to a transcript when
# the NEXT run starts on a DIFFERENT model than the previous one (see
# core/pipeline_compaction._prepare_model_switch_transcript): tells the
# incoming model it is taking the task over mid-way. Like
# COMPACTION_RESUME_PREFIX it is compaction machinery — never preserved
# verbatim across compactions and not a user prompt for any user-side
# extraction.
MODEL_SWITCH_NOTE_PREFIX = "[model switch note]"

# Marker prefix of the synthetic user message a LIVE background compaction
# parks in the transcript (see core/pipeline_compaction): it fixes the point
# up to which the history has been handed to the background summarizer —
# everything AFTER the mark stays out of the summary and is re-glued behind
# it when the summary arrives. Like COMPACTION_RESUME_PREFIX it is
# compaction machinery: never preserved verbatim across compactions, never
# a user prompt for any user-side extraction, never rendered as one.
BACKGROUND_COMPACTION_MARK_PREFIX = "[background compaction mark]"

# Conventional token-size assumption of the chars/4 estimate: ~4 characters
# per token. Used by `estimate_tokens` here and re-exported by
# `context_layout` (which labels every figure built from it with "≈").
CHARS_PER_TOKEN = 4


def estimate_tokens(text: str) -> int:
    """≈ tokens of `text` by the chars/4 heuristic (0 for empty text).

    Lives here (not in `context_layout`) because the compaction module needs
    it too and must not import `context_layout` — which pulls in `agent` and
    would close a circular import."""
    if not text:
        return 0
    return max(1, len(text) // CHARS_PER_TOKEN)


def serialize_messages(messages: list[ModelMessage]) -> list[dict[str, Any]]:
    from pydantic_ai.messages import ModelMessagesTypeAdapter

    return ModelMessagesTypeAdapter.dump_python(messages, mode="json")  # type: ignore[return-value]


def sanitized_messages(data: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Transcript truncated to its API-valid prefix (resumable_history rule).

    Applied when a run is interrupted: the invalid tail (a response with
    tool calls whose results never arrived, the empty interrupted request
    pydantic-ai appends) is dropped so the stored transcript stays valid no
    matter in which order later user messages get appended to it.
    """
    return serialize_messages(resumable_history(data))


def ends_with_open_request(data: list[dict[str, Any]]) -> bool:
    """True when the transcript ends with an unanswered user request —
    i.e. there is an interrupted attempt that a continuation turn can pick
    up (the transcript is expected to be sanitized at that point)."""
    if not data:
        return False
    last = data[-1]
    return last.get("kind") == "request" or last.get("role") == "request"


def ends_with_empty_response(data: list[dict[str, Any]]) -> bool:
    """True when the transcript ends with a model response that carries no
    usable content — no text part with text and no tool call.

    The same invalid tail `resumable_history` trims (an empty assistant
    message the gateway returned without any part arriving), but as a
    PREDICATE: a run that ends on such a response finished "cleanly" from
    the run loop's point of view while the model actually said nothing —
    the caller must not treat it as a completed answer."""
    if not data:
        return False
    last = data[-1]
    if last.get("kind") != "response" and last.get("role") != "response":
        return False
    for part in last.get("parts") or []:
        if not isinstance(part, dict):
            continue
        if part.get("part_kind") == "tool-call":
            return False
        if part.get("part_kind") == "text" and part.get("content"):
            return False
    return True


def ends_with_truncated_response(data: list[dict[str, Any]]) -> bool:
    """True when the transcript ends with a model response whose exchange
    is NOT closed: the response carries a tool call whose result never
    arrived (a tool result is a separate request message), or it has no
    usable content at all.

    The serialized-dict mirror of the tail rule `resumable_history` cuts
    by — a response is a safe stopping point only when it holds non-empty
    text and no tool call — so this is True exactly when
    `resumable_history(data)` would trim the tail. Deliberately a
    SUPERSET of `ends_with_empty_response`: a tail response with an
    unanswered tool call is just as unfinished as an empty one, and a run
    ending on it must not be treated as a completed answer (incident
    #46c6314d: a stale network-retry timer superseded the live run mid-
    tool, the tail still held the tool-call response, and the epilogue's
    empty-response-only guard let the task auto-complete)."""
    if not data:
        return False
    last = data[-1]
    if last.get("kind") != "response" and last.get("role") != "response":
        return False
    has_text = False
    for part in last.get("parts") or []:
        if not isinstance(part, dict):
            continue
        if part.get("part_kind") == "tool-call":
            return True
        if part.get("part_kind") == "text" and part.get("content"):
            has_text = True
    return not has_text


def _usage_context_tokens(input_tokens: int, output_tokens: int) -> int:
    """Tokens held by the model's context slot: prompt + generated output,
    matching llama.cpp's slot `n_tokens`. pydantic-ai normalizes usage from
    all providers, so `input_tokens` already INCLUDES cache reads/writes
    (cache fields must not be added on top)."""
    return input_tokens + output_tokens


def _context_status(
    tokens: int | None, max_tokens: int, compaction_threshold: int
) -> str:
    """Calm context-fill report for the model: how many tokens it already
    holds, what percent of the window that is, and how many tokens remain
    before the compaction threshold. Only states the numbers — never alarms —
    so the model can manage its own reading instead of guessing, or fretting
    over a leaky "nearly full" signal."""
    if not tokens:
        return "Context fill: empty (0 tokens loaded)."
    if max_tokens <= 0:
        return f"Context fill: {tokens} tokens loaded (no maximum configured)."
    pct = round(tokens * 100 / max_tokens)
    threshold_tokens = round(compaction_threshold * max_tokens / 100)
    headroom = threshold_tokens - tokens
    return (
        f"Context fill: {tokens} tokens loaded of {max_tokens} "
        f"({pct}% used). {headroom} tokens of headroom before the "
        f"{compaction_threshold}% compaction threshold ({threshold_tokens} tokens)."
    )


def last_context_tokens(data: list[dict[str, Any]]) -> int | None:
    """Context fill (tokens) at the end of a serialized transcript.

    Each ModelResponse carries the usage of the request that produced it,
    and its input + output tokens are the full context the model holds
    (history + tools + prompt + generated output). The last response with
    non-zero usage therefore gives the final context fill of the task — for
    finished tasks as well, since the transcript with usage is persisted in
    the task history.
    """
    for msg in reversed(data):
        if msg.get("kind") != "response" and msg.get("role") != "response":
            continue
        usage = msg.get("usage") or {}
        tokens = _usage_context_tokens(
            usage.get("input_tokens") or 0,
            usage.get("output_tokens") or 0,
        )
        if tokens:
            return tokens
    return None


def run_context_tokens(run: AgentRun[Any, Any]) -> int | None:
    """Context fill (tokens) after the latest completed model request of a
    live run (usage of the last ModelResponse in the run's transcript)."""
    from pydantic_ai.messages import ModelResponse

    try:
        messages = run.all_messages()
    except Exception:  # noqa: BLE001 - state may be mid-teardown after cancel
        return None
    for msg in reversed(messages):
        if isinstance(msg, ModelResponse):
            usage = msg.usage
            tokens = _usage_context_tokens(usage.input_tokens, usage.output_tokens)
            if tokens:
                return tokens
    return None


def ctx_context_tokens(ctx: Any) -> int | None:
    """Context fill (tokens) of the model's context slot for a live
    `RunContext` — same semantics as `run_context_tokens`, but read from
    the run transcript the context carries instead of the run object.

    `RunContext.usage` is a cumulative counter over the whole run (every
    model response adds to it), while the actual window fill is the
    input + output tokens of the *latest* request — so tools must not
    consult `ctx.usage` directly.
    """
    from pydantic_ai.messages import ModelResponse

    for msg in reversed(ctx.messages):
        if isinstance(msg, ModelResponse):
            usage = msg.usage
            tokens = _usage_context_tokens(usage.input_tokens, usage.output_tokens)
            if tokens:
                return tokens
    return None


def last_response_usage(run: AgentRun[Any, Any]) -> RunUsage | None:
    """Exact token usage of the latest completed model request of a live run.

    Each ModelResponse carries the usage of the request that produced it;
    the last response with non-zero usage therefore gives the per-request
    input/cache/output figures for the accumulator in the TUI (distinct
    from run_context_tokens, which only sums the input side). None when
    the run has no completed model request yet.
    """
    from pydantic_ai.messages import ModelResponse
    from pydantic_ai.usage import RunUsage

    try:
        messages = run.all_messages()
    except Exception:  # noqa: BLE001 - state may be mid-teardown after cancel
        return None
    for msg in reversed(messages):
        if isinstance(msg, ModelResponse):
            u = msg.usage
            if (
                u.input_tokens
                or u.output_tokens
                or u.cache_read_tokens
                or u.cache_write_tokens
            ):
                return RunUsage(
                    input_tokens=u.input_tokens,
                    cache_read_tokens=u.cache_read_tokens,
                    cache_write_tokens=u.cache_write_tokens,
                    output_tokens=u.output_tokens,
                )
    return None


def load_messages(data: list[dict[str, Any]]) -> list[ModelMessage]:
    from pydantic_ai.messages import ModelMessagesTypeAdapter

    return ModelMessagesTypeAdapter.validate_python(data)


def resumable_history(data: list[dict[str, Any]]) -> list[ModelMessage]:
    """Load persisted messages for resuming an interrupted/previous run.

    The only tail a model API cannot accept is a half-done exchange: a
    model response with tool calls whose results never arrived, or a
    response the stream cut off before any part arrived (an empty
    assistant message). The transcript is truncated right before such a
    response. Everything else — user prompts, tool returns, retry prompts,
    completed text answers — is a valid point to continue from and is
    kept, so a retried run resumes the attempt where it stopped instead of
    redoing it from scratch.
    """
    from pydantic_ai.messages import (
        ModelRequest,
        ModelResponse,
        TextPart,
        ToolCallPart,
    )

    messages = list(load_messages(data))
    cut = 0
    for i, msg in enumerate(messages):
        if isinstance(msg, ModelRequest) or (
            isinstance(msg, ModelResponse)
            and any(isinstance(p, TextPart) and p.content for p in msg.parts)
            and not any(isinstance(p, ToolCallPart) for p in msg.parts)
        ):
            cut = i + 1
    return messages[:cut]


def salvage_truncated_tool_calls(
    messages: list[ModelMessage],
) -> tuple[list[ModelMessage], list[Any]] | None:
    """Salvage plan for a model response truncated mid-tool-call.

    When a response hits the model's output-token limit in the middle of a
    PARALLEL tool-call batch, pydantic-ai raises `IncompleteToolCall` and
    none of the batch executes — including the calls whose arguments
    arrived complete and valid (incident #25996e4b: three write_file calls,
    the third with truncated JSON args, all three discarded). This helper
    builds the corrected history for a salvage continuation:

    - the truncated tail response keeps only its VALID tool calls (plus the
      text/thinking parts); the calls with unparseable (truncated) JSON
      arguments are dropped from it and finish_reason is restamped 'stop';
    - for every dropped call a synthetic ToolReturnPart is produced, telling
      the model the call was cut off by the output limit and was NOT
      executed (principle 717651f7: a degraded tool failure is reported as
      a tool result, never as a silent hole in the protocol).

    The caller resumes the agent with the corrected history and NO new
    prompt: pydantic-ai then routes straight into the tools node, executes
    the salvaged calls, and the synthetic returns are appended right after
    (see core/pipeline_agent_run). Returns None when there is nothing to
    salvage — no truncated tail response, or no single valid call in it —
    in which case the caller keeps today's behavior (the run fails with
    IncompleteToolCall and the attempt is resumed from the sanitized
    transcript).

    `messages` is a LIVE pydantic-ai history (run.all_messages()); the
    returned list is a new one — the input is never mutated.
    """
    from dataclasses import replace

    from pydantic_ai.messages import (
        SYNTHESIZED_TOOL_RETURN_METADATA_KEY,
        ModelRequest,
        ModelResponse,
        ToolCallPart,
        ToolReturnPart,
    )

    tail = list(messages)
    # The tools node whose stream died appends an 'interrupted' marker
    # request (empty — nothing had executed yet). It belongs to the aborted
    # round; the salvage continuation rebuilds it.
    if (
        tail
        and isinstance(tail[-1], ModelRequest)
        and getattr(tail[-1], "state", None) == "interrupted"
        and not tail[-1].parts
    ):
        tail.pop()
    response = tail[-1] if tail else None
    if not isinstance(response, ModelResponse):
        return None
    if response.finish_reason != "length":
        # Salvage is ONLY for generation truncation — ESC aborts, budget
        # stops and stream failures keep their own semantics.
        return None
    kept: list[Any] = []
    dropped: list[ToolCallPart] = []
    for part in response.parts:
        if isinstance(part, ToolCallPart):
            try:
                part.args_as_dict(raise_if_invalid=True)
            except Exception:  # noqa: BLE001 - truncated JSON args of any shape
                dropped.append(part)
                continue
        kept.append(part)
    # No valid call survived → nothing to execute: the whole response is
    # garbage and the old path (fail + resume from the sanitized transcript)
    # is the honest one.
    if not dropped or not any(isinstance(p, ToolCallPart) for p in kept):
        return None
    corrected = replace(response, parts=kept, finish_reason="stop")

    def _cut_off_report(call: ToolCallPart) -> str:
        return (
            f"Tool call '{call.tool_name}' was cut off by the model's "
            "output-token limit: its arguments arrived truncated "
            "(incomplete JSON) and the call was NOT executed. Continue "
            "from the results of the other calls; re-issue this call "
            "(smaller, or alone in its own response) if it is still "
            "needed."
        )

    returns = [
        ToolReturnPart(
            tool_name=call.tool_name,
            content=_cut_off_report(call),
            tool_call_id=call.tool_call_id,
        )
        for call in dropped
    ]
    # pydantic-ai >= 2.81 closes out the dangling calls of an earlier
    # (retried) truncated response in this very history with a generic
    # "The tool call was interrupted ..." placeholder return (marked with
    # SYNTHESIZED_TOOL_RETURN_METADATA_KEY). For a call that really was cut
    # off by the output limit that placeholder hides the honest reason, so
    # replace its content with the same report (the part is otherwise left
    # as pydantic-ai wrote it).
    reports = {call.tool_call_id: _cut_off_report(call) for call in dropped}
    history: list[ModelMessage] = []
    for message in tail[:-1]:
        if isinstance(message, ModelRequest):
            new_parts = [
                replace(part, content=reports[part.tool_call_id])
                if isinstance(part, ToolReturnPart)
                and part.tool_call_id in reports
                and isinstance(part.metadata, dict)
                and part.metadata.get(SYNTHESIZED_TOOL_RETURN_METADATA_KEY)
                else part
                for part in message.parts
            ]
            if any(a is not b for a, b in zip(new_parts, message.parts)):
                message = replace(message, parts=new_parts)
        history.append(message)
    return history + [corrected], returns


def strip_thinking_parts(
    messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Remove every thinking part from a serialized transcript (purely
    mechanical, no model call).

    A transcript written by model A carries A's reasoning as ThinkingParts
    (serialized `part_kind == "thinking"`). When the next run starts on a
    DIFFERENT model — a different provider especially — those parts are a
    liability, not context: pydantic-ai maps a history ThinkingPart into each
    provider's native reasoning field only when the part came from that same
    provider, and otherwise falls back to wrapping the foreign raw reasoning
    into the model's thinking tags (` thinking` … `</think>` by default, see
    `_map_response_thinking_part` in pydantic-ai's openai chat model) — the
    previous model's chain of thought then lands inside the assistant
    content of the new model's request. The reasoning of a model that is no
    longer serving the task has no value for the replacement anyway, so the
    parts are dropped outright.

    Returns (cleaned messages, number of parts removed). A response that
    held NOTHING but thinking is dropped entirely: a ModelResponse with an
    empty part list is not API-valid. Thinking-only responses carry no
    tool calls, so dropping them cannot orphan a later tool result.
    """
    cleaned: list[dict[str, Any]] = []
    removed = 0
    for msg in messages:
        parts = msg.get("parts") if isinstance(msg, dict) else None
        if not isinstance(parts, list):
            cleaned.append(msg)
            continue
        kept = [
            p
            for p in parts
            if not (isinstance(p, dict) and p.get("part_kind") == "thinking")
        ]
        removed += len(parts) - len(kept)
        if len(kept) == len(parts):
            cleaned.append(msg)
            continue
        if not kept and (
            msg.get("kind") == "response" or msg.get("role") == "response"
        ):
            # A thinking-only response: dropping the parts leaves an
            # API-invalid empty response — drop the message instead.
            continue
        cleaned.append({**msg, "parts": kept})
    return cleaned, removed


def _stale_thinking_response_indices(
    messages: list[dict[str, Any]],
    *,
    keep_recent_turns: int,
) -> list[int]:
    """Indices of the messages whose thinking parts lie OUTSIDE the
    freshness window: the last `keep_recent_turns` THINKING-BEARING model
    exchanges (`kind: "response"`) keep theirs, every older one is stale.

    The window counts thinking-bearing exchanges only — plain text turns
    between them do not consume freshness (they carry nothing to keep).
    Pure, one scan, no mutation. `keep_recent_turns <= 0` marks nothing.
    """
    if keep_recent_turns <= 0:
        return []
    fresh = 0
    stale: list[int] = []
    for index in range(len(messages) - 1, -1, -1):
        msg = messages[index]
        if not isinstance(msg, dict):
            continue
        kind = msg.get("kind") or msg.get("role")
        if kind != "response":
            continue
        if not any(
            isinstance(p, dict) and p.get("part_kind") == "thinking"
            for p in msg.get("parts") or []
        ):
            continue
        fresh += 1
        if fresh > keep_recent_turns:
            stale.append(index)
    stale.reverse()
    return stale


def _thinking_tokens_of(message: dict[str, Any]) -> int:
    """≈ tokens (chars/4) held by one message's thinking parts."""
    total = 0
    for part in message.get("parts") or []:
        if not (isinstance(part, dict) and part.get("part_kind") == "thinking"):
            continue
        content = part.get("content")
        total += estimate_tokens(content if isinstance(content, str) else str(content))
    return total


def stale_thinking_tokens(
    messages: list[dict[str, Any]],
    *,
    keep_recent_turns: int,
) -> int:
    """≈ tokens (chars/4) held by the thinking parts OUTSIDE the freshness
    window (see strip_stale_thinking) — the batch strip gate's threshold
    input. Pure, no mutation; 0 when the window disables the strip."""
    if keep_recent_turns <= 0:
        return 0
    return sum(
        _thinking_tokens_of(messages[index])
        for index in _stale_thinking_response_indices(
            messages, keep_recent_turns=keep_recent_turns
        )
    )


def strip_stale_thinking(
    messages: list[dict[str, Any]],
    *,
    keep_recent_turns: int,
) -> tuple[list[dict[str, Any]], int]:
    """Remove the thinking parts of the model responses OUTSIDE the
    freshness window (purely mechanical, no model call).

    The sliding-window half of the thinking discipline — strip_thinking_parts
    (the model-switch housekeeping) is the other half. The reasoning of the
    last `keep_recent_turns` THINKING-BEARING model exchanges stays verbatim:
    fresh reasoning is what the model is still working from, and providers
    that require thinking blocks around recent tool calls get them. The older
    exchanges' chain-of-thought is dead weight — every request of the run
    re-prefills it, thousands of tokens per turn on reasoning models — so it
    is dropped. Applied in BATCHES at the pipeline's eviction pause points
    (one prompt-cache invalidation per batch, riding any eviction batch that
    fires anyway), never per exchange — a per-exchange strip would invalidate
    the prompt cache more often than it saves.

    `keep_recent_turns <= 0` disables the strip entirely (messages pass
    through, 0 removed). Returns (cleaned messages, ≈tokens (chars/4)
    removed). A stripped response that held NOTHING but thinking is dropped
    entirely — the same rule strip_thinking_parts applies: a response with an
    empty part list is not API-valid, and thinking-only responses carry no
    tool calls, so dropping them cannot orphan a later tool result."""
    if keep_recent_turns <= 0:
        return messages, 0
    stale = set(
        _stale_thinking_response_indices(messages, keep_recent_turns=keep_recent_turns)
    )
    if not stale:
        return messages, 0
    cleaned: list[dict[str, Any]] = []
    removed = 0
    for index, msg in enumerate(messages):
        if index not in stale or not isinstance(msg, dict):
            cleaned.append(msg)
            continue
        parts = msg.get("parts")
        if not isinstance(parts, list):
            cleaned.append(msg)
            continue
        kept = [
            p
            for p in parts
            if not (isinstance(p, dict) and p.get("part_kind") == "thinking")
        ]
        removed += _thinking_tokens_of(msg)
        if not kept and (
            msg.get("kind") == "response" or msg.get("role") == "response"
        ):
            # A thinking-only stale response: dropping the parts leaves an
            # API-invalid empty response — drop the message instead.
            continue
        cleaned.append({**msg, "parts": kept} if len(kept) != len(parts) else msg)
    return cleaned, removed


def drop_model_switch_notes(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove every synthetic model-switch takeover note from a transcript.

    Called right before a NEW note is appended: pydantic-ai merges adjacent
    requests on resume, so notes of earlier switches can pile up in one
    request (a run aborted right after its note was written leaves it
    behind). All of them go stale with the next switch — the fresh note
    names the current pair of models and supersedes the old ones. Requests
    left without parts are dropped: an empty ModelRequest is not
    API-valid."""
    cleaned: list[dict[str, Any]] = []
    for msg in messages:
        parts = msg.get("parts") if isinstance(msg, dict) else None
        if not isinstance(parts, list):
            cleaned.append(msg)
            continue
        kept = [
            p
            for p in parts
            if not (
                isinstance(p, dict)
                and p.get("part_kind") == "user-prompt"
                and isinstance(p.get("content"), str)
                and p["content"].startswith(MODEL_SWITCH_NOTE_PREFIX)
            )
        ]
        if len(kept) == len(parts):
            cleaned.append(msg)
        elif kept:
            cleaned.append({**msg, "parts": kept})
    return cleaned


def prompt_text_element(content: Any) -> str | None:
    """The text element of a serialized user-prompt content (None when the
    content carries no text).

    A plain str is returned as is. A multimodal content — a list of strings
    and image items (serialized `BinaryContent` dicts: `{"kind": "binary",
    "media_type": ..., "data": "<base64>"}`; serialized `ImageUrl` dicts:
    `{"kind": "image-url", "url": ..., "media_type": ...}`) — contributes
    its string and `{"text": ...}` items joined with blank lines; the image
    items contribute nothing (they are rendered/stripped separately, see
    `prompt_image_placeholders`). None when nothing textual remains.
    """
    if isinstance(content, str):
        return content or None
    if isinstance(content, (list, tuple)):
        texts = [
            item
            if isinstance(item, str)
            else item.get("text")
            if isinstance(item, dict) and isinstance(item.get("text"), str)
            else ""
            for item in content
        ]
        joined = "\n\n".join(t for t in texts if t)
        return joined or None
    return None


def prompt_image_placeholders(content: Any) -> list[str]:
    """`[image <media_type>]` placeholder lines for the image items of a
    serialized user-prompt content (empty for a plain-text content).

    Used wherever a multimodal prompt must degrade to text: the chat
    render, the tester handover, the compaction summarizer (a model
    without vision must see the image was there, never a silent drop —
    and never the megabytes of base64 either)."""
    if not isinstance(content, (list, tuple)):
        return []
    out: list[str] = []
    for item in content:
        if isinstance(item, str) or (
            isinstance(item, dict) and isinstance(item.get("text"), str)
        ):
            continue
        if isinstance(item, dict):
            kind = item.get("kind")
            media = item.get("media_type") or "unknown"
            if kind == "image-url" or "url" in item:
                out.append(f"[image {media}: {item.get('url', '?')}]")
            else:
                out.append(f"[image {media}]")
    return out


def is_pending_retry(messages: list[dict[str, Any]], text: str) -> bool:
    """True when `text` is already the prompt of an unfinished attempt in the
    serialized transcript (possible only for legacy tasks whose interrupted
    prompt was re-queued into `pending_input` by older builds). The chat
    renders the prompt and the partial work from the transcript itself;
    showing the pending copy too would draw the same message twice.
    """
    idx: int | None = None
    for i, msg in enumerate(messages):
        if msg.get("kind") != "request" and msg.get("role") != "request":
            continue
        for part in msg.get("parts", []):
            if part.get("part_kind") != "user-prompt":
                continue
            # A multimodal prompt matches by its text element: the images
            # ride in the same part's content list but never identify it.
            if (
                part.get("content") == text
                or prompt_text_element(part.get("content")) == text
            ):
                idx = i
    if idx is None:
        return False
    for msg in reversed(messages[idx + 1 :]):
        if msg.get("kind") == "response" or msg.get("role") == "response":
            parts = msg.get("parts", [])
            has_text = any(
                p.get("part_kind") == "text" and p.get("content") for p in parts
            )
            has_tool_call = any(p.get("part_kind") == "tool-call" for p in parts)
            return not (has_text and not has_tool_call)
    return True


def backdate_user_prompt(
    messages: list[ModelMessage], text: str | list[Any], at: datetime
) -> None:
    """Stamp the user request carrying `text` with `at` — the moment the
    user typed the prompt — in place.

    `text` is what the pipeline sent as the prompt: a plain str, or a
    multimodal content list (text element + image items) — a multimodal
    prompt matches by its text element, the images never identify it.

    pydantic-ai timestamps the ModelRequest it builds from a consumed
    pending prompt with the consumption time, which can be minutes after
    the message was actually sent (the prompt may sit in pending_input
    while other work runs). The chat thread is ordered by these stamps, so
    the request is backdated to keep the transcript chronological.
    """
    from pydantic_ai.messages import ModelRequest, UserPromptPart

    for msg in reversed(messages):
        if not isinstance(msg, ModelRequest):
            continue
        for part in msg.parts:
            if isinstance(part, UserPromptPart) and (
                part.content == text
                or prompt_text_element(part.content) == prompt_text_element(text)
            ):
                part.timestamp = at
                msg.timestamp = at
                return


def first_user_prompt(messages: list[dict[str, Any]]) -> str:
    """First user prompt of a serialized transcript — the original task text.

    Used to hand the tester the task's initial assignment (the title alone is
    often too terse to paraphrase into a commit message). A multimodal
    prompt contributes its text element only — the tester may run on a
    model without vision, so the images degrade to placeholder lines.
    """
    for msg in messages:
        if msg.get("kind") != "request" and msg.get("role") != "request":
            continue
        for part in msg.get("parts", []):
            if part.get("part_kind") == "user-prompt":
                text = prompt_text_element(part.get("content"))
                if text and text.strip():
                    return text.strip()
    return ""


def all_user_prompts(messages: list[dict[str, Any]]) -> list[str]:
    """All user prompts of a serialized transcript, in chronological order.

    The original assignment plus every later clarification the user sent
    while the task was being worked on. Used to hand the tester the full
    user-side context (the first prompt alone can be stale once the task
    was refined mid-flight). Synthetic compaction-summary requests are not
    user prompts and are skipped — nor are compaction-continuation notes
    (COMPACTION_RESUME_PREFIX): they are pipeline machinery, not user input.
    """
    prompts: list[str] = []
    for msg in messages:
        if msg.get("kind") != "request" and msg.get("role") != "request":
            continue
        for part in msg.get("parts", []):
            if part.get("part_kind") == "user-prompt":
                content = part.get("content")
                # A multimodal prompt contributes its text element (plus the
                # image placeholders — the tester may run on a model without
                # vision; it must see the images existed, never a silent
                # drop, and never the base64 either).
                text = prompt_text_element(content)
                if text and text.strip():
                    text = text.strip()
                    if text.startswith(
                        (
                            COMPACTION_SUMMARY_PREFIX,
                            COMPACTION_RESUME_PREFIX,
                            MODEL_SWITCH_NOTE_PREFIX,
                            BACKGROUND_COMPACTION_MARK_PREFIX,
                        )
                    ):
                        continue
                    placeholders = prompt_image_placeholders(content)
                    prompts.append("\n\n".join([text, *placeholders]))
    return prompts


def _parse_stamp(raw: Any) -> datetime | None:
    """Parse a serialized timestamp (ISO string or datetime); None on junk."""
    if isinstance(raw, str):
        try:
            return datetime.fromisoformat(raw)
        except ValueError:
            return None
    if isinstance(raw, datetime):
        return raw
    return None


def _message_time(msg: dict[str, Any]) -> datetime | None:
    """Timestamp of a serialized ModelMessage (None when not recorded).

    pydantic-ai 2.x puts a top-level `timestamp` on both ModelRequest and
    ModelResponse; older transcripts only carried per-part timestamps on
    requests (UserPromptPart / ToolReturnPart), so those are used as a
    fallback (the latest part stamp).

    A request carrying a user prompt is ordered by the PROMPT's own part
    stamp, not the top-level one: pydantic-ai's resume path
    (_resumed_request → _prepare_request) rebuilds the tail ModelRequest
    with a fresh top-level timestamp (the moment the retried/resumed
    attempt actually runs) while leaving UserPromptPart.timestamp at the
    moment the prompt was typed. Trusting the top-level stamp would drop
    the user's message below service events that happened in between.

    When a request carries SEVERAL user-prompt parts (after a compaction
    pydantic-ai folds the summary part into the original-prompt request on
    resume), the EARLIEST prompt stamp wins: the message's chronological
    identity is the moment of the original prompt — the summary is a later
    appendage, and its stamp must not re-date the description below the
    service events that happened in between (task cca920d5)."""
    top = _parse_stamp(msg.get("timestamp"))
    is_request = msg.get("kind") == "request" or msg.get("role") == "request"
    stamps: list[datetime] = []
    prompt_stamps: list[datetime] = []
    for part in msg.get("parts", []):
        if not isinstance(part, dict):
            continue
        stamp = _parse_stamp(part.get("timestamp"))
        if stamp is None:
            continue
        stamps.append(stamp)
        if is_request and part.get("part_kind") == "user-prompt":
            prompt_stamps.append(stamp)
    if is_request and prompt_stamps:
        return min(prompt_stamps)
    if top is not None:
        return top
    return max(stamps) if stamps else None


def extract_display(
    messages: list[dict[str, Any]],
) -> list[tuple[datetime | None, str, str]]:
    """Turn serialized ModelMessages into (timestamp, role, text) triples
    for the chat UI.

    Roles: "user", "reasoning" (model thinking), "assistant" (text),
    "tool-call" (name(args) line; the TUI shows the name as the collapsed
    header and the args in the expandable body), rendered by the TUI in
    message order. The timestamp (message creation time, None when the
    transcript format didn't record one) lets the TUI interleave these
    entries with other timestamped streams (service events, tester rounds)
    into a single chronological timeline.
    """
    out: list[tuple[datetime | None, str, str]] = []
    reasoning: list[str] = []
    chunks: list[str] = []
    for msg in messages:
        # pydantic-ai 2.x serializes ModelRequest with "kind": "request"
        # (older versions used "role"); support both.
        at = _message_time(msg)
        if msg.get("kind") == "request" or msg.get("role") == "request":
            for part in msg.get("parts", []):
                if part.get("part_kind") == "user-prompt":
                    content = part.get("content")
                    if isinstance(content, str) and content:
                        # Each user-prompt part is stamped at its OWN moment,
                        # not the message time: a merged request (original
                        # prompt + compaction summary folded in by pydantic-ai
                        # on resume) must render the description at the task's
                        # creation time and the summary at the compaction time
                        # (task cca920d5). Legacy transcripts without part
                        # stamps fall back to the message time.
                        part_at = _parse_stamp(part.get("timestamp")) or at
                        if content.startswith(COMPACTION_SUMMARY_PREFIX):
                            # Synthetic compaction summary, not a user message:
                            # rendered as its own "context compacted" block.
                            out.append(
                                (
                                    part_at,
                                    "summary",
                                    content[len(COMPACTION_SUMMARY_PREFIX) :].strip(),
                                )
                            )
                        elif content.startswith(MODEL_SWITCH_NOTE_PREFIX):
                            # Synthetic model-switch note (compaction
                            # machinery): rendered as its own separator
                            # block, never as a user message. The briefing
                            # body itself is long model-facing prose — the
                            # chat shows only the fact, with no text.
                            out.append((part_at, "note", ""))
                        elif content.startswith(BACKGROUND_COMPACTION_MARK_PREFIX):
                            # Held-summary bookkeeping line of a live
                            # background compaction (compaction machinery):
                            # pure bookkeeping, never a user message — the
                            # chat shows only the fact.
                            out.append((part_at, "note", ""))
                        else:
                            out.append((part_at, "user", content))
                    elif isinstance(content, list) and content:
                        # Multimodal user prompt (text element + image items):
                        # render the text and a `[image <media_type>]`
                        # placeholder per image — the megabytes of base64 in
                        # the serialized content must never reach the chat,
                        # but a silent drop would hide the attachment from
                        # the human too. Machinery prefixes are str-only, so
                        # a list content is always a real user message.
                        part_at = _parse_stamp(part.get("timestamp")) or at
                        text = prompt_text_element(content) or ""
                        lines = [text, *prompt_image_placeholders(content)]
                        display = "\n\n".join(line for line in lines if line)
                        if display:
                            out.append((part_at, "user", display))
            continue
        for part in msg.get("parts", []):
            kind = part.get("part_kind")
            if kind == "thinking":
                content = part.get("content", "")
                if content:
                    if chunks:
                        out.append((at, "assistant", "\n".join(chunks)))
                        chunks = []
                    reasoning.append(content)
            elif kind == "text":
                content = part.get("content", "")
                if content:
                    if reasoning:
                        out.append((at, "reasoning", "\n\n".join(reasoning)))
                        reasoning = []
                    chunks.append(content)
            elif kind == "tool-call":
                args = part.get("args")
                args_str = (
                    args
                    if isinstance(args, str)
                    else json.dumps(args or {}, ensure_ascii=False)
                )
                if reasoning:
                    out.append((at, "reasoning", "\n\n".join(reasoning)))
                    reasoning = []
                if chunks:
                    out.append((at, "assistant", "\n".join(chunks)))
                    chunks = []
                out.append(
                    (at, "tool-call", f"{part.get('tool_name', '?')}({args_str})")
                )
        if reasoning:
            out.append((at, "reasoning", "\n\n".join(reasoning)))
            reasoning = []
        if chunks:
            out.append((at, "assistant", "\n".join(chunks)))
            chunks = []
    return out


# -- search skeleton -----------------------------------------------------------
#
# The metadata file of a task (`<id>.json`) carries a cheap projection of the
# dev transcript — every user prompt verbatim plus the agent's final text
# response — that the archive search (drcode.task_search) indexes WITHOUT
# reading the megabyte sidecar (`<id>.transcript.json`). Built by Storage on
# every transcript flush; the bulk of model responses and tool results stays
# out of it (noise and volume, not signal).

# Cap of the final agent response kept in the skeleton (and indexed by the
# archive search): the closing summary is often bilingual, bridging a
# Russian prompt and an English title, but it must stay bounded.
SKELETON_FINAL_RESPONSE_CAP = 4000


def user_prompt_texts(messages: list[dict[str, Any]]) -> list[str]:
    """The user-authored texts of a serialized transcript.

    Serialized `ModelRequest`s carry `parts`, and only the parts with
    `part_kind == "user-prompt"` are taken. Content is usually a plain
    string; multimodal requests carry a list of content items (strings or
    {"text": ...} dicts) — their text is joined. Model responses, tool
    calls and tool results are ignored. Used by the archive search and the
    skeleton builder. The synthetic model-switch takeover note is skipped
    (pipeline machinery, not user input — indexing its boilerplate would
    pollute the search index with the same text on every task).
    """
    texts: list[str] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        for part in message.get("parts") or []:
            if not isinstance(part, dict):
                continue
            if part.get("part_kind") != "user-prompt":
                continue
            content = part.get("content")
            if isinstance(content, str):
                if content.startswith(
                    (MODEL_SWITCH_NOTE_PREFIX, BACKGROUND_COMPACTION_MARK_PREFIX)
                ):
                    continue
                texts.append(content)
            elif isinstance(content, list):
                for item in content:
                    if isinstance(item, str):
                        texts.append(item)
                    elif isinstance(item, dict) and isinstance(item.get("text"), str):
                        texts.append(item["text"])
    return texts


def final_response_text(
    messages: list[dict[str, Any]],
    cap: int = SKELETON_FINAL_RESPONSE_CAP,
) -> str:
    """The agent's closing summary: the LAST text part of the LAST model
    response in the transcript (the final answer, not the tool chatter).

    Serialized `ModelResponse`s carry `parts` with `part_kind == "text"`;
    tool calls / tool returns use other part kinds and are skipped. Returns
    "" when the transcript has no response text at all.
    """
    for message in reversed(messages):
        if not isinstance(message, dict):
            continue
        text_parts = [
            part.get("content")
            for part in message.get("parts") or []
            if isinstance(part, dict) and part.get("part_kind") == "text"
        ]
        if not text_parts:
            continue
        content = text_parts[-1]
        if isinstance(content, str):
            return content[:cap]
        if isinstance(content, list):
            chunks = []
            for item in content:
                if isinstance(item, dict) and isinstance(item.get("text"), str):
                    chunks.append(item["text"])
            if chunks:
                return " ".join(chunks)[:cap]
    return ""


def build_skeleton(messages: list[dict[str, Any]]) -> dict[str, Any]:
    """The search skeleton of a dev transcript (see the section comment):
    `{"prompts": [...], "final_response": "..."}`. Cheap enough to rebuild
    on every transcript flush."""
    return {
        "prompts": user_prompt_texts(messages),
        "final_response": final_response_text(messages),
    }
