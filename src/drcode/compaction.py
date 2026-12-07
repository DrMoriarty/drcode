"""Context compaction: summarise a task's history into an anchored summary.

Turns the serialized transcript into readable text, feeds it to a tool-less
summarizer (system prompt + output template from the bundled `compaction.txt` /
`compaction.md` templates) and rebuilds the transcript as the original user
prompts verbatim plus one synthetic request carrying the new summary. Kept
apart from the coding/tester agents: the summarizer only reads the rendered
history and returns a summary string.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pydantic_ai import Agent

from . import agent_model
from .config import Config
from .prompts import load_compaction_prompts
from .providers import utility_effort_config
from .transcript import (
    BACKGROUND_COMPACTION_MARK_PREFIX,
    COMPACTION_RESUME_PREFIX,
    COMPACTION_SUMMARY_PREFIX,
    MODEL_SWITCH_NOTE_PREFIX,
    estimate_tokens,
    prompt_image_placeholders,
    prompt_text_element,
    sanitized_messages,
    serialize_messages,
)

# Tool results carry most of the working context (file reads, command
# output), but a single pathological result must not blow up the
# summarizer's own request — everything above the cap is cut.
_COMPACTION_TOOL_RESULT_CAP = 20_000

# Headroom (tokens) the mechanical compaction floor reserves in the serving
# model's window for everything the transcript does not carry: the system
# prompt, the tool schemas and the next turn's output. Capped at a quarter
# of the window so small local models keep a usable budget.
MECHANICAL_HEADROOM_TOKENS = 32_000

# Tokens reserved on top of the measured prompt pieces (system prompt,
# template, anchors) for the <conversation>/<previous-summary> scaffolding
# and rounding slack of the chars/4 heuristic.
_PROMPT_SCAFFOLD_ALLOWANCE = 512

# Tokens the summarizer may spend on its own output: it must fit into the
# window alongside the prompt (input + output share the context), and the
# reduce call's output is the final summary.
_OUTPUT_ALLOWANCE = 4_096

# Safety margin applied to the computed slice budget: the chars/4 estimate
# is a heuristic, and gateways count system messages and chat framing too.
_SLICE_SAFETY_MARGIN = 0.9

# Floor for the slice budget when the window is tiny (tests, exotic
# gateways): below this the chunker would degenerate into per-block slices.
_MIN_SLICE_BUDGET = 2_000

# Depth cap of the hierarchical reduce: each level merges already-summarized
# text, so it converges long before this; past the cap the remaining
# partials are mechanically trimmed to fit (the guaranteed floor).
_MAX_REDUCE_DEPTH = 3

# The chars/4 token-size heuristic — same convention as context_layout
# (duplicated rather than imported: context_layout → agent → compaction is
# a circular import).
CHARS_PER_TOKEN = 4


def _estimate_tokens(text: str) -> int:
    """≈ tokens of `text` by the chars/4 heuristic (0 for empty text)."""
    if not text:
        return 0
    return max(1, len(text) // CHARS_PER_TOKEN)


def build_compaction_agent(
    config: Config,
    announce_wait: Callable[[int, int], None] | None = None,
    system_prompt: str | None = None,
) -> Agent[None, str]:
    """Tool-less summarizer agent used to compact a task's history.

    System prompt and output structure come from the bundled compaction.txt
    / compaction.md templates; the conversation itself is passed as a
    plain-text user prompt (see build_compaction_prompt). No tools, no deps:
    the agent only reads the rendered transcript and returns the summary.

    `system_prompt` overrides the bundled compaction.txt — the pre-compaction
    gloss pass runs the same tool-less streaming agent with the precompact
    system prompt instead (see drcode.core.pipeline_compaction).

    `announce_wait` (the pipeline's per-task slot-wait announcer) is
    forwarded to `agent_model.build_model`, so a summarizer call queued
    behind the provider's `max_parallel_requests` cap says so in the task's
    chat instead of looking like a hung compaction.

    The summarizer is a TOOL-LESS utility pass: it runs at "low"
    reasoning effort unless the resolved connection carries an explicit
    one (see `providers.utility_effort_config`) — deep reasoning buys a
    summary nothing, and on reasoning models the thinking tokens are the
    most expensive kind.
    """
    from pydantic_ai import Agent

    config = utility_effort_config(config)
    if system_prompt is None:
        system_prompt, _ = load_compaction_prompts()
    return Agent(
        agent_model.build_model(config, announce_wait),
        instructions=system_prompt,
        model_settings=agent_model.base_model_settings(config),
    )


def _is_request(msg: dict[str, Any]) -> bool:
    return msg.get("kind") == "request" or msg.get("role") == "request"


def _user_prompt_parts(msg: dict[str, Any]) -> list[dict[str, Any]]:
    """User-prompt parts of a serialized request, in order.

    Both content shapes count: a plain str and a multimodal list (text
    element + image items) — a leading multimodal original prompt must be
    recognized and preserved like a text one, not silently dropped into
    the summary. The compaction-machinery parts (summary / resume note /
    background mark) are always plain strs, so a list content is by
    definition real user content."""
    return [
        part
        for part in msg.get("parts", [])
        if isinstance(part, dict)
        and part.get("part_kind") == "user-prompt"
        and (
            (isinstance(part.get("content"), str) and part["content"])
            or (isinstance(part.get("content"), list) and part["content"])
        )
    ]


def _is_summary_part(part: dict[str, Any]) -> bool:
    content = part.get("content")
    return isinstance(content, str) and content.startswith(COMPACTION_SUMMARY_PREFIX)


def _is_resume_part(part: dict[str, Any]) -> bool:
    """Compaction-continuation note (a round resumed after a successful
    compaction was nudged with this instruction, see
    drcode.core.pipeline_tester.TESTER_COMPACTION_RESUME_PROMPT), a
    model-switch note (the takeover briefing appended when the next run
    starts on a different model, see
    drcode.core.pipeline_compaction._prepare_model_switch_transcript) or
    a background-compaction mark (the held-summary boundary a live
    background summarizer parked in the transcript, see
    drcode.core.pipeline_compaction._maybe_start_background_compaction).
    All are pipeline machinery: never preserved verbatim across
    compactions, never counted as user prompts."""
    content = part.get("content")
    return isinstance(content, str) and content.startswith(
        (
            COMPACTION_RESUME_PREFIX,
            MODEL_SWITCH_NOTE_PREFIX,
            BACKGROUND_COMPACTION_MARK_PREFIX,
        )
    )


def _user_prompt_content(msg: dict[str, Any]) -> str | None:
    """First string user-prompt content of a serialized request, if any."""
    parts = _user_prompt_parts(msg)
    return parts[0]["content"] if parts else None


def is_summary_message(msg: dict[str, Any]) -> bool:
    """True for a request carrying the compaction summary.

    pydantic-ai merges the synthetic summary request with the adjacent
    original-prompt request on resume (_merge_consecutive_messages), so a
    merged request holds the original prompt AND the summary as adjacent
    user-prompt parts — any summary part makes it a summary carrier.
    """
    if not _is_request(msg):
        return False
    return any(_is_summary_part(p) for p in _user_prompt_parts(msg))


def _without_summary_parts(msg: dict[str, Any]) -> dict[str, Any] | None:
    """Copy of a serialized request with its summary AND continuation-note
    user-prompt parts dropped; None when nothing but compaction-machinery
    parts remains."""
    parts = [
        p
        for p in msg.get("parts", [])
        if not (
            isinstance(p, dict)
            and p.get("part_kind") == "user-prompt"
            and (_is_summary_part(p) or _is_resume_part(p) or _is_gloss_part(p))
        )
    ]
    if len(parts) == len(msg.get("parts", [])):
        return msg
    return {**msg, "parts": parts} if parts else None


def _strip_prompt_images(msg: dict[str, Any]) -> dict[str, Any]:
    """Copy of a serialized request with the image items stripped from its
    multimodal user-prompt parts (the text element survives verbatim; a
    part left with an EMPTY list — an image-only prompt — is dropped, and
    a request left without parts is dropped whole: an empty ModelRequest
    is not API-valid). Plain messages come back untouched (same object —
    the common path, no copying)."""
    if not _is_request(msg):
        return msg
    changed = False
    kept_parts: list[Any] = []
    for part in msg.get("parts", []):
        if (
            isinstance(part, dict)
            and part.get("part_kind") == "user-prompt"
            and isinstance(part.get("content"), list)
        ):
            filtered = [
                item
                for item in part["content"]
                if isinstance(item, str)
                or (isinstance(item, dict) and isinstance(item.get("text"), str))
            ]
            changed = True
            if filtered:
                kept_parts.append({**part, "content": filtered})
            continue
        kept_parts.append(part)
    if not changed:
        return msg
    if not kept_parts:
        return {}
    return {**msg, "parts": kept_parts}


def split_original_prompts(
    messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split the transcript into (original user prompts, rest).

    The leading consecutive user requests are the task's original
    assignment(s) — they are kept verbatim across compactions (the summary
    message, if a previous compaction left one, ends this prefix: it lives
    in `rest` so the summarizer sees it as <previous-summary>).

    Part-aware: a leading request that pydantic-ai merged with a summary
    (adjacent user-prompt parts after a resume) contributes only its
    non-summary parts to `preserved` — stale summaries must not survive
    into the next compaction, or the transcript grows on every cycle.
    Compaction-continuation notes (COMPACTION_RESUME_PREFIX, the message a
    resumed round was nudged with) are compaction machinery too: when such
    a note is merged into the leading request, it is dropped from
    `preserved` and stays in `rest`, where the summarizer sees it as part
    of the conversation history — it must not be re-preserved verbatim on
    every compaction cycle.

    Multimodal original prompts (a list-content user-prompt part with
    image items) are preserved with the image items STRIPPED — only the
    text element survives. DELIBERATE choice: the images were already
    seen by the model that worked on the round being summarized, and the
    summary describes what was done about them; re-preserving the base64
    payloads would keep megabytes riding in every subsequent request of
    the compacted transcript for no informational gain (and a fresh
    compaction would never shrink them again, since `preserved` bypasses
    the summarizer). The text element — the actual user words — stays
    verbatim.
    """
    i = 0
    preserved: list[dict[str, Any]] = []
    while i < len(messages):
        msg = messages[i]
        parts = _user_prompt_parts(msg) if _is_request(msg) else []
        if not parts:
            break
        if any(
            _is_summary_part(p) or _is_resume_part(p) or _is_gloss_part(p)
            for p in parts
        ):
            trimmed = _without_summary_parts(msg)
            if trimmed is not None:
                preserved.append(trimmed)
            break
        stripped = _strip_prompt_images(msg)
        if stripped:
            # An image-only original prompt (no text element) leaves
            # nothing to preserve — it is dropped whole, not carried as an
            # API-invalid empty request.
            preserved.append(stripped)
        i += 1
    return preserved, messages[i:]


def extract_previous_summary(messages: list[dict[str, Any]]) -> str | None:
    """Body of the latest compaction summary in the transcript (None if the
    history was never compacted)."""
    found: str | None = None
    for msg in messages:
        if not _is_request(msg):
            continue
        for part in _user_prompt_parts(msg):
            if _is_summary_part(part):
                found = part["content"][len(COMPACTION_SUMMARY_PREFIX) :].strip()
    return found


def background_compaction_mark() -> str:
    """Text of the held-summary boundary mark a live background compaction
    parks in the transcript (see
    drcode.core.pipeline_compaction._maybe_start_background_compaction).

    Pure bookkeeping for the machinery — but it rides in a user-prompt
    part, so the serving agent sees it too until the stitch lands: the
    body says explicitly that it is not an instruction, so a model that
    reads it keeps working instead of reacting to it."""
    return (
        f"{BACKGROUND_COMPACTION_MARK_PREFIX} The context summary of the "
        "history above is being prepared in the background and will "
        "replace the older history when it arrives; this line is "
        "bookkeeping, not an instruction — keep working as usual."
    )


def _is_mark_part(part: dict[str, Any]) -> bool:
    content = part.get("content")
    return isinstance(content, str) and content.startswith(
        BACKGROUND_COMPACTION_MARK_PREFIX
    )


def find_background_mark(messages: list[dict[str, Any]]) -> int | None:
    """Index of the serialized message carrying the background-compaction
    mark part (None when no held-summary mark is parked). pydantic-ai
    merges adjacent requests on resume, so the mark may share a message
    with later prompt parts — any mark part makes the message the mark
    carrier."""
    for i, msg in enumerate(messages):
        if not _is_request(msg):
            continue
        if any(_is_mark_part(p) for p in _user_prompt_parts(msg)):
            return i
    return None


def _without_mark_parts(msg: dict[str, Any]) -> dict[str, Any] | None:
    """Copy of a serialized request with its background-compaction mark
    parts dropped; None when nothing but the mark remains."""
    parts = [
        p
        for p in msg.get("parts", [])
        if not (
            isinstance(p, dict)
            and p.get("part_kind") == "user-prompt"
            and _is_mark_part(p)
        )
    ]
    if len(parts) == len(msg.get("parts", [])):
        return msg
    return {**msg, "parts": parts} if parts else None


def split_at_background_mark(
    messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]] | None:
    """Split the transcript at the held-summary mark into
    (summarized prefix, re-glued suffix); None when no mark is parked.

    The summary was built from everything up to the mark, so the stitched
    transcript is (compacted prefix) + (everything after it) — the mark
    itself never survives. pydantic-ai merges adjacent requests on resume,
    so the mark can share a message with the next turn's prompt: the
    stripped copy then closes the prefix AND opens the suffix (the prompt
    text stays verbatim in the suffix, and is also inside the summarized
    prefix — exactly how regular compaction treats the original prompts).
    The cut is a turn boundary by construction (the mark is appended only
    between turns), so the suffix always starts with a request and
    `sanitized_messages` on the concatenation keeps it API-valid."""
    idx = find_background_mark(messages)
    if idx is None:
        return None
    stripped = _without_mark_parts(messages[idx])
    before = list(messages[:idx])
    after = list(messages[idx + 1 :])
    if stripped is not None:
        before.append(stripped)
        after.insert(0, stripped)
    return before, after


def drop_background_marks(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove every background-compaction mark from a transcript (a new
    list; requests left without parts are dropped — an empty ModelRequest
    is not API-valid). Used when held state is discarded: a stale mark
    must never outlive the background job it belonged to."""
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
                and _is_mark_part(p)
            )
        ]
        if len(kept) == len(parts):
            cleaned.append(msg)
        elif kept:
            cleaned.append({**msg, "parts": kept})
    return cleaned


def tester_verdict_issued(messages: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Facts about a set_verification verdict already issued inside a tester
    round transcript (None while the round has not called the tool yet).

    Returns the parsed tool-call arguments (success / retry_here / report)
    and the tool-result text the model received. Read from the SERIALIZED
    transcript — the same factual source the compaction summarizer sees —
    so the summary anchor and the resume warning rest on actual data, never
    on the model's own rendering of the round.
    """
    call_id: str | None = None
    args: dict[str, Any] = {}
    result_text: str | None = None
    for msg in messages:
        for part in msg.get("parts", []):
            if not isinstance(part, dict):
                continue
            kind = part.get("part_kind")
            if call_id is None:
                if kind == "tool-call" and part.get("tool_name") == "set_verification":
                    raw = part.get("args")
                    if isinstance(raw, str):
                        try:
                            raw = json.loads(raw)
                        except ValueError:
                            raw = {}
                    if isinstance(raw, dict):
                        args = raw
                    call_id = part.get("tool_call_id")
            elif (
                kind == "tool-return"
                and part.get("tool_call_id") == call_id
                and result_text is None
            ):
                content = part.get("content")
                result_text = content if isinstance(content, str) else str(content)
    if call_id is None:
        return None
    return {"args": args, "result": result_text}


def render_history_blocks(messages: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """Render the serialized transcript as a list of (kind, text) blocks for
    the summarizer — the chunkable unit structure behind
    render_history_for_summary.

    Kinds: "user", "assistant", "tool-call", "tool-result". User prompts,
    assistant text, tool calls and tool results are kept (tool results are
    the bulk of the working context — file contents and command output the
    summary must capture); thinking parts are dropped; compaction-summary
    user-prompt parts are skipped (they are passed separately as
    <previous-summary>) — including the merged ones pydantic-ai folds into
    the original-prompt request after a resume.
    """
    blocks: list[tuple[str, str]] = []
    for msg in messages:
        is_request = _is_request(msg)
        for part in msg.get("parts", []):
            if not isinstance(part, dict):
                continue
            kind = part.get("part_kind")
            if kind == "user-prompt":
                content = part.get("content")
                if isinstance(content, str) and content.startswith(
                    PRECOMPACT_GLOSS_PREFIX
                ):
                    # A pre-compaction gloss: rendered as its own block kind
                    # (not a user prompt — it is compaction machinery), so
                    # the final summarizer call reads it as history.
                    body = content[len(PRECOMPACT_GLOSS_PREFIX) :].strip()
                    if body:
                        blocks.append(("gloss", f"[gloss of earlier history]\n{body}"))
                elif (
                    isinstance(content, str)
                    and content
                    and not content.startswith(COMPACTION_SUMMARY_PREFIX)
                    and not content.startswith(BACKGROUND_COMPACTION_MARK_PREFIX)
                ):
                    blocks.append(("user", f"[user]\n{content}"))
                elif isinstance(content, list) and content:
                    # Multimodal user prompt: the text element verbatim plus
                    # one placeholder line per image. The summarizer may run
                    # on a model WITHOUT vision — and even a vision model
                    # must not be handed the megabytes of base64 inside a
                    # plain-text render. The images degrade to placeholders,
                    # never a silent drop, never an error.
                    text = prompt_text_element(content)
                    if text and text.startswith(
                        (COMPACTION_SUMMARY_PREFIX, BACKGROUND_COMPACTION_MARK_PREFIX)
                    ):
                        continue
                    lines = [text or "", *prompt_image_placeholders(content)]
                    rendered = "\n".join(line for line in lines if line)
                    if rendered:
                        blocks.append(("user", f"[user]\n{rendered}"))
            elif kind == "tool-return":
                # Tool returns live in request messages (ModelRequest with a
                # ToolReturnPart) — they must be rendered BEFORE the generic
                # "skip everything else in a request" branch below, or the
                # summarizer loses the bulk of the working context.
                content = part.get("content")
                if isinstance(content, str):
                    text = content
                else:
                    try:
                        text = json.dumps(content, ensure_ascii=False, indent=2)
                    except (TypeError, ValueError):
                        text = str(content)
                if len(text) > _COMPACTION_TOOL_RESULT_CAP:
                    text = text[:_COMPACTION_TOOL_RESULT_CAP] + "\n…[truncated]"
                blocks.append(
                    (
                        "tool-result",
                        f"[tool result for {part.get('tool_name', '?')}]\n{text}",
                    )
                )
            elif is_request:
                continue
            elif kind == "text":
                content = part.get("content", "")
                if content:
                    blocks.append(("assistant", f"[assistant]\n{content}"))
            elif kind == "tool-call":
                args = part.get("args")
                args_str = (
                    args
                    if isinstance(args, str)
                    else json.dumps(args or {}, ensure_ascii=False)
                )
                blocks.append(
                    (
                        "tool-call",
                        f"[tool call] {part.get('tool_name', '?')}({args_str})",
                    )
                )
    return blocks


def render_history_for_summary(messages: list[dict[str, Any]]) -> str:
    """Render the serialized transcript as readable text for the summarizer
    (the blocks of render_history_blocks joined by blank lines)."""
    return "\n\n".join(text for _, text in render_history_blocks(messages))


def build_compaction_prompt(
    previous_summary: str | None,
    transcript: str,
    template: str,
    checklist: str | None = None,
    facts: str | None = None,
) -> str:
    """User prompt for the summarizer: the conversation, the anchored
    previous summary (if any), the task's authoritative facts (when
    provided — e.g. the tester round's verdict status and fix-round
    counter, taken from task state rather than the conversation text), the
    task's current todo checklist (when it has one) and the required
    output structure."""
    parts = [
        "Below is the conversation history of a coding session.",
        "",
        "<conversation>",
        transcript,
        "</conversation>",
        "",
        "<previous-summary>",
        previous_summary or "(none)",
        "</previous-summary>",
    ]
    if facts:
        parts.extend(
            [
                "",
                "<task-facts>",
                facts,
                "</task-facts>",
            ]
        )
    if checklist:
        # The checklist lives in `task.todos`, outside the transcript — the
        # summarizer cannot see it in the conversation text. Passed (and
        # rendered) explicitly so the "## Task checklist" section of the
        # output template carries the true current state into the summary
        # (belt-and-suspenders alongside the structured task field).
        parts.extend(
            [
                "",
                "<task-checklist>",
                checklist,
                "</task-checklist>",
            ]
        )
    parts.extend(
        [
            "",
            "Produce the updated summary following exactly this structure:",
            "",
            template,
        ]
    )
    return "\n".join(parts)


def build_reduce_prompt(
    partials: list[str],
    template: str,
    checklist: str | None = None,
    facts: str | None = None,
) -> str:
    """User prompt for the reduce step: merge the sequential partial
    summaries (one per map slice) into the single structured summary."""
    rendered = "\n\n".join(
        f"<partial index={i}>\n{p.strip()}\n</partial>"
        for i, p in enumerate(partials, 1)
        if p.strip()
    )
    parts = [
        (
            "Below are sequential partial summaries of one coding session, "
            "produced while reading its conversation in order."
        ),
        "",
        "<partial-summaries>",
        rendered,
        "</partial-summaries>",
    ]
    if facts:
        parts.extend(
            [
                "",
                "<task-facts>",
                facts,
                "</task-facts>",
            ]
        )
    if checklist:
        parts.extend(
            [
                "",
                "<task-checklist>",
                checklist,
                "</task-checklist>",
            ]
        )
    parts.extend(
        [
            "",
            (
                "Merge them into a single summary of the whole session: keep "
                "still-true details, drop stale ones, resolve contradictions in "
                "favor of the latest partial. Do not lose file paths, identifiers "
                "or decisions mentioned in any partial."
            ),
            "",
            "Produce the merged summary following exactly this structure:",
            "",
            template,
        ]
    )
    return "\n".join(parts)


def _output_allowance(config: Config) -> int:
    """Room reserved for the summarizer's own output: capped by the model's
    max_tokens and the output allowance, and clamped to a quarter of the
    window so a small window (tests, exotic gateways) still leaves room for
    a prompt at all."""
    base = min(config.max_tokens, _OUTPUT_ALLOWANCE)
    if config.max_context_tokens <= 0:
        return base
    return min(base, max(config.max_context_tokens // 4, 128))


def slice_budget_tokens(
    config: Config,
    anchor: str | None = None,
    checklist: str | None = None,
    *,
    system_prompt: str | None = None,
    template: str | None = None,
    facts: str | None = None,
) -> int:
    """Token budget for one history slice (or one reduce partials payload):
    the COMPACTION role's context window minus headroom for the system
    prompt, the output template, the anchors riding along on every call
    (previous summary, task facts, todo checklist), the model's own output
    and the chars/4 heuristic's slack. The system prompt/template overrides
    let a role-specific compaction template (the tester variant) be
    accounted for instead of the default one."""
    default_system, default_template = load_compaction_prompts()
    system_prompt = system_prompt if system_prompt is not None else default_system
    template = template if template is not None else default_template
    reserve = (
        _estimate_tokens(system_prompt)
        + _estimate_tokens(template)
        + _estimate_tokens(anchor or "")
        + _estimate_tokens(facts or "")
        + _estimate_tokens(checklist or "")
        + _PROMPT_SCAFFOLD_ALLOWANCE
        + _output_allowance(config)
    )
    budget = int(max(config.max_context_tokens - reserve, 0) * _SLICE_SAFETY_MARGIN)
    return max(budget, _MIN_SLICE_BUDGET)


def prompt_fits_window(prompt: str, config: Config) -> bool:
    """True when `prompt` (plus room for the summarizer's output) fits the
    COMPACTION role's window — the single-shot pre-flight check. An unknown
    window (max_context_tokens <= 0) is assumed to fit, preserving the
    pre-map-reduce behavior."""
    if config.max_context_tokens <= 0:
        return True
    return _estimate_tokens(prompt) + _output_allowance(config) <= (
        config.max_context_tokens
    )


# -- map-reduce chunking ------------------------------------------------------


def _atomic_groups(
    blocks: list[tuple[str, str]],
) -> list[list[tuple[str, str]]]:
    """Smallest block groups that must never be separated: a tool call stays
    glued to its tool return, and a user prompt stays glued to (at least the
    first group of) its answer."""
    groups: list[list[tuple[str, str]]] = []
    i = 0
    while i < len(blocks):
        kind, text = blocks[i]
        if (
            kind == "tool-call"
            and i + 1 < len(blocks)
            and blocks[i + 1][0] == "tool-result"
        ):
            groups.append([blocks[i], blocks[i + 1]])
            i += 2
        else:
            groups.append([(kind, text)])
            i += 1
    merged: list[list[tuple[str, str]]] = []
    j = 0
    while j < len(groups):
        group = groups[j]
        if (
            len(group) == 1
            and group[0][0] == "user"
            and j + 1 < len(groups)
            and groups[j + 1][0][0] != "user"
        ):
            merged.append(group + groups[j + 1])
            j += 2
        else:
            merged.append(group)
            j += 1
    return merged


def _hard_split(text: str, budget_chars: int) -> list[str]:
    """Last-resort char-level split of an oversized single block (a huge
    user prompt or a capped-but-still-huge tool result)."""
    return [text[i : i + budget_chars] for i in range(0, len(text), budget_chars)]


def _pack_groups(
    groups: list[list[tuple[str, str]]],
    budget_chars: int,
) -> list[str]:
    """Greedy packing of atomic groups into slice texts within the char
    budget; a single oversized group is hard-split."""
    slices: list[str] = []
    current: list[str] = []
    current_size = 0
    for group in groups:
        texts = [text for _, text in group]
        group_text = "\n\n".join(texts)
        group_size = _estimate_tokens(group_text) * CHARS_PER_TOKEN
        if group_size > budget_chars:
            # Flush what we have, then emit the oversized group as its own
            # hard-split slices.
            if current:
                slices.append("\n\n".join(current))
                current, current_size = [], 0
            joined = "\n\n".join(texts)
            parts = (
                _hard_split(joined, budget_chars)
                if len(texts) == 1
                else _pack_groups([[block] for block in group], budget_chars)
            )
            slices.extend(parts)
            continue
        if current and current_size + group_size > budget_chars:
            slices.append("\n\n".join(current))
            current, current_size = [], 0
        current.append(group_text)
        current_size += group_size
    if current:
        slices.append("\n\n".join(current))
    return slices


def chunk_history_for_summary(
    messages: list[dict[str, Any]],
    budget_tokens: int,
) -> list[str]:
    """Split the rendered history into slices each within ~budget_tokens
    (chars/4 heuristic), cutting only at conversation boundaries.

    Boundaries: a turn (one [user] block up to the next) is never broken
    while it fits the budget; inside an oversized turn the cut falls only
    between atomic groups — a tool call is never separated from its tool
    return, a user prompt never from the first group of its answer. A single
    group larger than the whole budget (a giant prompt under the tool-result
    cap is impossible, but a huge user prompt is not) is hard-split at char
    boundaries so the chunker always terminates with slices <= budget.
    """
    blocks = render_history_blocks(messages)
    if not blocks:
        return []
    groups = _atomic_groups(blocks)
    # Turns: cut before every group that STARTS with a user block.
    turns: list[list[list[tuple[str, str]]]] = [[]]
    for group in groups:
        if group[0][0] == "user" and turns[-1]:
            turns.append([])
        turns[-1].append(group)
    budget_chars = max(budget_tokens, 1) * CHARS_PER_TOKEN

    def join_groups(groups: list[list[tuple[str, str]]]) -> str:
        return "\n\n".join(text for group in groups for _, text in group)

    slices: list[str] = []
    current: list[list[tuple[str, str]]] = []
    current_size = 0
    for turn in turns:
        turn_size = sum(
            _estimate_tokens(text) * CHARS_PER_TOKEN
            for group in turn
            for _, text in group
        )
        if turn_size > budget_chars:
            if current:
                slices.append(join_groups(current))
                current, current_size = [], 0
            slices.extend(_pack_groups(turn, budget_chars))
            continue
        if current and current_size + turn_size > budget_chars:
            slices.append(join_groups(current))
            current, current_size = [], 0
        current.extend(turn)
        current_size += turn_size
    if current:
        slices.append(join_groups(current))
    return slices


# -- pre-compaction glosses (giant-prompt split) -------------------------------


# Marker prefix of a synthetic user-prompt part carrying one pre-compaction
# gloss. Glosses exist ONLY inside the summarizer's working copy of the
# history (the live transcript is rewritten solely by compacted_messages,
# which never carries them); inside the copy they render as history blocks
# and are treated as compaction machinery — never preserved verbatim, never
# counted as user prompts.
PRECOMPACT_GLOSS_PREFIX = "PRECOMPACT GLOSS of an earlier history slice"


def _is_gloss_part(part: dict[str, Any]) -> bool:
    content = part.get("content")
    return isinstance(content, str) and content.startswith(PRECOMPACT_GLOSS_PREFIX)


def gloss_messages(glosses: list[str]) -> list[dict[str, Any]]:
    """Serialize the glosses of one pre-compaction pass as synthetic requests
    (one user-prompt part per gloss, PRECOMPACT_GLOSS_PREFIX-marked)."""
    from pydantic_ai.messages import ModelRequest, UserPromptPart

    return serialize_messages(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content=f"{PRECOMPACT_GLOSS_PREFIX}\n\n{gloss.strip()}"
                    )
                ]
            )
            for gloss in glosses
            if gloss.strip()
        ]
    )


def build_precompact_prompt(slice_text: str) -> str:
    """User prompt of one pre-compaction gloss call: the rendered slice plus
    the pointer to the system prompt's rules. Deliberately ANCHOR-FREE — a
    gloss is an independent chronological retelling of its slice, never an
    update of the neighbouring gloss (the final summary call does the
    merging, with the real compaction template)."""
    return f"""Below is one slice of the conversation history of a long coding session, cut at conversation boundaries.

<conversation-slice>
{slice_text}
</conversation-slice>

Compress this slice as your system prompt instructs."""


def trim_precompacted_messages(
    messages: list[dict[str, Any]], token_budget: int
) -> list[dict[str, Any]]:
    """Mechanical floor of the pre-compaction loop (the style of
    mechanical_compaction_messages): the original user prompts verbatim and
    as many of the LAST glosses as fit `token_budget` — a bounded history
    beats an unbounded one when the depth cap is exhausted.

    A pre-compacted transcript is `preserved + gloss requests` only, so the
    trim never cuts a tool call from its result; the original prompts are
    never trimmed (they ARE the task assignment). When glosses were
    actually dropped, a marker gloss at the cut point tells the final
    summarizer call what happened."""
    preserved, rest = split_original_prompts(messages)
    used = sum(_message_tokens(m) for m in preserved)
    cut = len(rest)
    while cut > 0:
        tokens = _message_tokens(rest[cut - 1])
        if used + tokens > token_budget:
            break
        cut -= 1
        used += tokens
    if cut == 0:
        return sanitized_messages(preserved + rest)
    note = gloss_messages(
        [
            (
                "[The glosses of the older history were dropped mechanically to "
                "fit the context window; everything before the preserved user "
                "prompt(s) below is gone without summarization.]"
            )
        ]
    )
    return sanitized_messages(preserved + note + rest[cut:])


# Threshold (tokens, chars/4) of the "giant single-shot prompt" split: when
# the project setting `compaction_split_giant_prompt` is on and the rendered
# summarizer prompt exceeds this, the prompt is chunked into map-reduce
# slices even though it might still fit the model's window. The number is
# the map-reduce convention of the summarizer: a single prompt this large is
# a prefill-and-pray call (minutes of prefill, one giant output budget).
GIANT_PROMPT_TOKENS = 256_000


def even_slice_budget(history_tokens: int) -> int:
    """Slice budget of the even split: `ceil(total / GIANT_PROMPT_TOKENS)`
    parts of ~equal size, i.e. `ceil(total / n)` tokens each.

    The point is NOT to cut the oversized tail off at the cap (that would
    leave one 256k slice plus one tiny remainder): 300k tokens become TWO
    slices of ~150k, so every map call is equally sized and the sequence of
    partial summaries is balanced. At or below the threshold a single slice
    covering the whole history is returned (the single-shot behavior).
    """
    if history_tokens <= GIANT_PROMPT_TOKENS:
        return max(history_tokens, 1)
    parts = -(-history_tokens // GIANT_PROMPT_TOKENS)  # ceil division
    return max(-(-history_tokens // parts), 1)


def compacted_messages(
    messages: list[dict[str, Any]], summary: str
) -> list[dict[str, Any]]:
    """New transcript after compaction: the original user prompts verbatim
    plus one synthetic request carrying the summary."""
    from pydantic_ai.messages import ModelRequest, UserPromptPart

    preserved, _ = split_original_prompts(messages)
    request = ModelRequest(
        parts=[
            UserPromptPart(content=f"{COMPACTION_SUMMARY_PREFIX}\n\n{summary.strip()}")
        ]
    )
    return preserved + serialize_messages([request])


# Shape of a {"summary": "<text>"} envelope whose value is not strict JSON
# (e.g. unescaped double quotes inside the string): match the value up to the
# LAST quote before the closing brace instead of failing on the first one.
_BROKEN_SUMMARY_ENVELOPE_RE = re.compile(
    r'^\{\s*"summary"\s*:\s*"(.*)"\s*\}\s*$', re.DOTALL
)

_STANDARD_JSON_ESCAPES = {
    '"': '"',
    "\\": "\\",
    "/": "/",
    "n": "\n",
    "t": "\t",
    "r": "\r",
    "b": "\b",
    "f": "\f",
}

_JSON_ESCAPE_RE = re.compile(r"\\(u[0-9a-fA-F]{4}|.)", re.DOTALL)


def _decode_json_escapes(raw: str) -> str:
    """Decode the standard JSON escapes the model actually emits in a
    string value (\\n, \\", \\\\, plus \\uXXXX and friends). Unknown or lone
    sequences are kept verbatim — a soft fallback must never destroy data."""

    def _sub(match: re.Match[str]) -> str:
        seq = match.group(1)
        if seq[0] == "u":
            return chr(int(seq[1:], 16))
        return _STANDARD_JSON_ESCAPES.get(seq, "\\" + seq)

    return _JSON_ESCAPE_RE.sub(_sub, raw)


def _recover_broken_summary_envelope(text: str) -> str | None:
    """Soft fallback for a {"summary": "<text>"} envelope that strict JSON
    parsing rejected (unescaped quotes inside the value): extract the value
    between the opening quote and the LAST quote before the closing brace
    and decode its standard escapes. None when the text is not that shape."""

    match = _BROKEN_SUMMARY_ENVELOPE_RE.match(text)
    if match is None:
        return None
    value = _decode_json_escapes(match.group(1)).strip()
    if not value:
        return None
    return value


def unwrap_summary_envelope(text: str) -> str:
    """Normalize a summarizer output: undo the formatting envelope when the
    model ignored the markdown template.

    The summarizer is instructed to answer with plain markdown, but some
    models wrap the summary into a JSON object ({"summary": "## Goal\\n..."})
    or into a ```json fence. Left as-is, the envelope poisons everything
    downstream: the summary is shown to the user as raw JSON, becomes the
    <previous-summary> anchor of the next compaction (the envelope then
    travels along the whole anchor chain), and bloats every resumed round.

    Undo, in order: strip a leading markdown fence line (``` or ```json/
    ```markdown) — the closing fence too when present, but a truncated
    output with the opening fence alone is stripped as well; if what remains
    parses as a JSON object, return its "summary" field when it is a string,
    else its single string-valued field. Strict parsing fails on envelopes
    the model emitted with unescaped quotes inside the "summary" value
    (invalid JSON by construction); those are recovered by a soft shape
    match ({"summary": "<text>"}) with the standard JSON escapes decoded.
    Anything else — plain markdown, non-dict JSON, an object with several
    string fields and no "summary" — passes through unchanged.
    """
    stripped = text.strip()
    if not stripped:
        return text
    fenced = False
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 2:
            # Opening fence (``` or ```json/```markdown); the closing fence
            # only when present — a truncated envelope is still fenced.
            if lines[-1].strip().startswith("```"):
                stripped = "\n".join(lines[1:-1]).strip()
            else:
                stripped = "\n".join(lines[1:]).strip()
            fenced = True
    try:
        data = json.loads(stripped)
    except ValueError:
        recovered = _recover_broken_summary_envelope(stripped)
        if recovered is not None:
            return recovered
        # Not JSON: keep the fence-stripped text when a fence was removed,
        # otherwise pass the output through unchanged.
        return stripped if fenced else text
    if not isinstance(data, dict):
        return text
    summary = data.get("summary")
    if isinstance(summary, str):
        return summary
    string_fields = [v for v in data.values() if isinstance(v, str)]
    if len(string_fields) == 1:
        return string_fields[0]
    return text


# -- mechanical compaction floor (no LLM call) --------------------------------


def prompt_fits_context(prompt: str, system_prompt: str, config: Config) -> bool:
    """Whether the summarizer request plausibly fits the compaction model's
    context window: the chars/4 estimate of the rendered prompt plus the
    system prompt plus the configured output reserve (`max_tokens`).

    A window ≤ 0 (unknown) counts as fitting — the LLM path is simply tried,
    and a deterministic rejection is handled by the caller."""
    if config.max_context_tokens <= 0:
        return True
    needed = (
        estimate_tokens(prompt)
        + estimate_tokens(system_prompt)
        + max(config.max_tokens, 0)
    )
    return needed <= config.max_context_tokens


_MECHANICAL_NOTE = (
    "The middle of the conversation history was dropped mechanically to fit "
    "the context window: the summarizer model could not process the full "
    "transcript, so everything between the original task prompt(s) at the "
    "top and the recent messages right above this note was removed without "
    "summarization."
)


def _message_tokens(msg: dict[str, Any]) -> int:
    """≈ wire size of one serialized message in tokens (json + chars/4 —
    json escaping makes this deliberately conservative: overestimating only
    trims more)."""
    return estimate_tokens(json.dumps(msg, ensure_ascii=False))


def _has_tool_returns(msg: dict[str, Any]) -> bool:
    return any(
        isinstance(part, dict) and part.get("part_kind") == "tool-return"
        for part in msg.get("parts", [])
    )


def mechanical_compaction_messages(
    messages: list[dict[str, Any]], token_budget: int
) -> list[dict[str, Any]]:
    """LLM-free compaction floor: the original user prompts verbatim, the
    previous summary verbatim (embedded in the note), and as many of the
    LAST messages as fit `token_budget`.

    Used when the summarizer itself cannot be run — the rendered prompt does
    not fit the compaction model's window, or the gateway rejected the
    summary request with a deterministic context-overflow error — because a
    summary call would be guaranteed to fail. The transcript is trimmed at
    message boundaries instead.

    The note rides in a COMPACTION_SUMMARY_PREFIX request, so the next
    compaction (LLM or mechanical) extracts it as the previous summary; the
    last real summary is embedded in it, so the anchored chain never loses
    the condensed history.

    An orphan tool-return request whose tool-call response was trimmed is
    dropped (a tool call is never separated from its result), and the result
    goes through `sanitized_messages` — the transcript stays API-valid no
    matter where the cut lands. Note that `preserved` cannot be trimmed (it
    IS the task assignment): when the original prompts alone exceed the
    budget, the result keeps them anyway."""
    preserved, rest = split_original_prompts(messages)
    previous = extract_previous_summary(messages)
    note = _MECHANICAL_NOTE
    if previous:
        note = f"{note}\n\n<previous-summary>\n{previous}\n</previous-summary>"
    from pydantic_ai.messages import ModelRequest, UserPromptPart

    stub = serialize_messages(
        [
            ModelRequest(
                parts=[UserPromptPart(content=f"{COMPACTION_SUMMARY_PREFIX}\n\n{note}")]
            )
        ]
    )
    used = sum(_message_tokens(m) for m in preserved)
    used += sum(_message_tokens(m) for m in stub)
    cut = len(rest)
    while cut > 0:
        tokens = _message_tokens(rest[cut - 1])
        if used + tokens > token_budget:
            break
        cut -= 1
        used += tokens
    # Never separate a tool call from its result: when the cut lands right
    # before a request carrying tool returns (their calls were trimmed),
    # drop the orphan results too.
    while cut < len(rest) and _has_tool_returns(rest[cut]):
        cut += 1
    return sanitized_messages(preserved + rest[cut:] + stub)
