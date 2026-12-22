from __future__ import annotations

import asyncio
import json
import re
import urllib.parse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    # Type-only: the runtime imports happen inside the functions below so
    # the TUI cold-start path never pays for the pydantic_ai stack.
    from pydantic_ai.usage import RunUsage

from ..usage_store import hit_rate

# Transient network-failure handling for every agent's model calls (coding
# agent and tester alike): a run that dies with a transport error
# (ModelAPIError — connection refused, timeout, DNS failure) or HTTP 429
# rate limiting is retried in place (the task keeps its status) after a
# backoff delay, at most NETWORK_RETRIES times — only when the budget is
# exhausted does the run fall back to the ordinary failure path (requeue +
# session exclusion). The retry budget resets after any successful model
# call (see the per-request counter resets in run_agent/run_tester).
NETWORK_RETRIES = 5
# Backoff: 5s doubling per failure, capped here (5, 10, 20, 40, 60).
NETWORK_DELAY_MAX = 60.0
# Outage mode: when the in-place retry budget is exhausted (consecutive
# retryable failures exceed NETWORK_RETRIES with no successful model call
# in between — a sustained outage, e.g. the machine slept through the
# gateway's downtime), the run stops heading for the ordinary failure
# path (requeue + session exclusion) and switches to outage mode: the
# task KEEPS its status and keeps retrying in place on a longer backoff —
# the same 5s doubling schedule, capped here (15 min) instead of 60s —
# until a model request succeeds again. Any success clears the outage
# (and the per-task counters with it).
NETWORK_OUTAGE_DELAY_MAX = 900.0
# Before an outage-mode retry re-dials the model, a cheap TCP connect to
# the gateway host gates the attempt: while the host is unreachable the
# tick only re-probes at this interval instead of firing full model
# requests (which would pile junk transcript entries onto a dead run).
NETWORK_OUTAGE_PROBE_INTERVAL = 60.0


def _is_retryable_network_error(e: BaseException) -> bool:
    """Transient network failures the in-place retry branch handles:
    transport-level errors (any plain ModelAPIError: connection refused,
    timeouts, DNS failures) and HTTP 429 rate limiting. ModelHTTPError
    subclasses ModelAPIError, so the HTTP branch is checked first — every
    other HTTP status (400/401/500/…) is not a network error and falls
    through to the generic failure path."""
    from pydantic_ai.exceptions import ModelAPIError, ModelHTTPError

    if isinstance(e, ModelHTTPError):
        return e.status_code == 429
    return isinstance(e, ModelAPIError)


# Body/message fragments identifying a deterministic context-window
# overflow: ModelHTTPError 400s whose text matches are NOT transient —
# the same transcript will be rejected on every retry, so requeueing and
# rescuing the task would only loop it through the error forever.
# Matched case-insensitively against str(error) (which embeds the
# response body) — the list covers the phrasings of the common gateways
# (OpenAI "maximum context length" / "context_length_exceeded",
# Anthropic "prompt is too long", generic "context too long" / "too many
# tokens" / "reduce the length of the input", zveno "request ... exceeds
# the available context size ... try increasing it" with the
# "exceed_context_size_error" type field).
_CONTEXT_OVERFLOW_MARKERS = (
    "context length",
    "context_length",
    "context too long",
    "context window",
    "prompt is too long",
    "input is too long",
    "input too long",
    "too many tokens",
    "reduce the length of the input",
    "longer than the model's context",
    "exceeds the available context size",
    "exceed_context_size_error",
)


def _http_status_of(e: BaseException) -> int | None:
    """Duck-typed HTTP status of a model-call exception: the ``status_code``
    attribute, with the "status_code: N" prefix of the rendered message as
    the fallback. pydantic-ai releases surface the same gateway error under
    differently named classes (e.g. ``ModelRequestRejectedError`` — the
    #f425b421 carousel slipped past an isinstance-on-ModelHTTPError check
    for exactly that reason), all of them carrying ``status_code``."""
    text = str(e)
    status = getattr(e, "status_code", None)
    if status is None:
        match = re.search(r"status_code:\s*(\d+)", text)
        status = int(match.group(1)) if match else None
    return status


def _is_context_overflow_error(e: BaseException) -> bool:
    """Deterministic model failure: HTTP 400 whose body says the request
    exceeds the model's context window. Unlike transport errors and 429s
    this cannot succeed on retry — the transcript must shrink (mechanical
    compaction) or the task must be handled manually.

    The 400 is matched via :func:`_http_status_of`; the overflow markers
    decide the rest. Gates ONLY the context machinery (mechanical
    compaction in the agent/tester/resolver rounds and in the summarizer)
    — do not extend it with non-overflow 400s, they belong to
    :func:`_is_deterministic_request_rejection` instead."""
    text = str(e)
    if not any(marker in text.lower() for marker in _CONTEXT_OVERFLOW_MARKERS):
        return False
    return _http_status_of(e) == 400


# Body/message fragments identifying OTHER deterministic request
# rejections: HTTP 400s the gateway is guaranteed to repeat for the same
# request no matter how often it is retried — the request itself is
# structurally unacceptable to that model/gateway (e.g. system-message
# placement rules, the #83431cb3 carousel: 20 rescue rounds of the same
# guaranteed "System message must be at the beginning."). Matched
# case-insensitively against str(error); extend only with failures that
# are deterministic by nature and never with other status codes (429/5xx
# stay transient).
_DETERMINISTIC_REJECTION_MARKERS = ("system message must be at the beginning",)


def _is_output_token_limit_error(e: BaseException) -> bool:
    """Deterministic-until-reconfiguration failure: pydantic-ai raised the
    PLAIN `OutputTokenLimitExceeded` — the response hit the model's
    `max_tokens` cap before producing ANY usable output (a thinking/answer
    cut-off with no tool calls to salvage). NOT an HTTP-level error: a
    retry with the same settings is guaranteed the same cut-off (another
    full-price request burned), so the task must wait for the model
    configuration (max_tokens / the model itself) to change instead of
    being rescued back into development.

    The `IncompleteToolCall` SUBCLASS is deliberately excluded: a truncated
    tool-call batch has its own bounded salvage path (valid calls execute,
    the truncated one gets an honest tool result), and its exhaustion hands
    over to the ordinary failure path on purpose — that contract must keep
    working.

    Deliberately checked BEFORE the HTTP classifiers: this error carries
    no status code and must never fall through to the transient path."""
    from pydantic_ai.exceptions import (
        IncompleteToolCall,
        OutputTokenLimitExceeded,
    )

    return isinstance(e, OutputTokenLimitExceeded) and not isinstance(
        e, IncompleteToolCall
    )


def _is_deterministic_request_rejection(e: BaseException) -> bool:
    """Deterministic model failure other than a context overflow: an
    HTTP 400 whose body matches a known deterministic-rejection marker
    (see ``_DETERMINISTIC_REJECTION_MARKERS``). The same request is
    rejected on every attempt — requeueing and rescuing the task would
    only loop it through the error. Deliberately narrow (exact-400 +
    known markers): any other 400 keeps the ordinary transient-failure
    path."""
    if _http_status_of(e) != 400:
        return False
    text = str(e).lower()
    return any(marker in text for marker in _DETERMINISTIC_REJECTION_MARKERS)


# -- human-readable run-failure reports ------------------------------------------
#
# A non-network turn failure (pipeline_agent_run._agent_turn_failed) used to
# surface only `"{type}: {error}"` — for a ContentFilterError that meant ~50
# lines of raw provider JSON with not a single word about what happened or
# what to do (incident #6c4b8bd3: the same research task died twice on the
# same content filter, the user had to decode the JSON by hand). The
# formatter below turns the known exception shapes into a short human
# explanation plus the structured facts extracted from the error body; the
# raw exception text is still logged as a SEPARATE second event — it is the
# material for bug reports and must never be thrown away.


def _first_response_dict(parsed: object) -> dict[str, Any] | None:
    """First dict of a parsed body: a serialized ModelResponse body is a
    JSON LIST of messages with the failed response first; some shapes put
    a single object instead."""
    if isinstance(parsed, Sequence) and not isinstance(parsed, (str, bytes, bytearray)):
        for item in parsed:
            if isinstance(item, dict):
                return item
        return None
    if isinstance(parsed, dict):
        return parsed
    return None


def _extract_response_facts(body: object) -> dict[str, Any]:
    """Defensively extract the structured facts of a failed model response
    from a normalized pydantic-ai error body.

    ``UnexpectedModelBehavior.body`` carries the serialized ModelResponse
    (a JSON string — a list of messages, the failed response first) with
    provider_name/provider_url/model_name/finish_reason/usage/
    provider_response_id. The shape is NOT contract-guaranteed across
    providers and pydantic-ai versions: anything that does not parse or
    match returns {} and the caller falls back to the raw exception text.
    """
    if isinstance(body, (bytes, bytearray)):
        try:
            body = body.decode()
        except UnicodeDecodeError:
            return {}
    if isinstance(body, str):
        try:
            parsed: object = json.loads(body)
        except (ValueError, TypeError):
            return {}
    elif isinstance(body, (dict, list)):
        parsed = body
    else:
        return {}
    response = _first_response_dict(parsed)
    if response is None:
        return {}
    facts: dict[str, Any] = {}
    for key, name in (
        ("provider_name", "provider"),
        ("provider_url", "provider_url"),
        ("model_name", "model"),
        ("finish_reason", "finish_reason"),
        ("provider_response_id", "response_id"),
    ):
        value = response.get(key)
        if isinstance(value, (str, int, float)) and value != "":
            facts[name] = value
    if "finish_reason" not in facts:
        # Some providers do not fill the top-level finish_reason but do
        # put the block reason into provider_details.
        details = response.get("provider_details")
        if isinstance(details, dict):
            for key in ("finish_reason", "block_reason"):
                if isinstance(details.get(key), str) and details[key]:
                    facts["finish_reason"] = details[key]
                    break
    usage = response.get("usage")
    if isinstance(usage, dict):
        for key in ("input_tokens", "output_tokens"):
            value = usage.get(key)
            if isinstance(value, int):
                facts[key] = value
    return facts


_FACT_LABELS: Mapping[str, str] = {
    "provider": "provider",
    "provider_url": "provider url",
    "model": "model",
    "finish_reason": "finish reason",
    "response_id": "response id",
    "status_code": "http status",
    "hint": "hint",
    "suggested_model_id": "did you mean",
    "input_tokens": "input tokens",
    "output_tokens": "output tokens",
}


def _render_facts(facts: Mapping[str, Any]) -> str:
    """Structured facts as one `label: value` per line."""
    return "\n".join(
        f"{_FACT_LABELS[key]}: {facts[key]}" for key in _FACT_LABELS if key in facts
    )


def _model_key_note(model_key: str | None) -> str:
    return f" The failing run used the model {model_key}." if model_key else ""


def _fallback_attempt_line(attempt: Any) -> str:
    from datetime import timedelta

    model = getattr(attempt, "model_name", "?")
    provider = getattr(attempt, "provider_name", None)
    where = model + (f" ({provider})" if provider else "")
    detail = getattr(attempt, "error", None)
    if not detail:
        duration = getattr(attempt, "duration", None)
        seconds = duration.total_seconds() if isinstance(duration, timedelta) else None
        detail = "response rejected" + (f" after {seconds:.0f}s" if seconds else "")
    return f"{where}: {detail}".replace("\n", " ")


def format_turn_failure(
    error: Exception, model_key: str | None = None
) -> tuple[str, str] | None:
    """Human-readable report of a non-network agent turn failure.

    Returns ``(explanation, facts)``: `explanation` is one human paragraph
    of what happened and what to do next, `facts` — the structured facts
    extracted from the exception (already multi-line or empty). ``None``
    means there is nothing beyond the raw exception (unknown shape, or the
    body did not parse) — the caller keeps the old behavior and logs the
    raw text only. Every extraction is defensive on purpose: the body
    format between providers is not guaranteed.
    """
    from pydantic_ai.exceptions import (
        ContentFilterError,
        FallbackExceptionGroup,
        ModelHTTPError,
        UnexpectedModelBehavior,
    )

    if isinstance(error, UnexpectedModelBehavior):
        # ContentFilterError subclasses UnexpectedModelBehavior; both carry
        # the serialized response in `body`.
        facts = _extract_response_facts(getattr(error, "body", None))
        if not facts:
            # Body missing or unparseable: the report would be speculation
            # on top of nothing — fall back to the raw text.
            return None
        if isinstance(error, ContentFilterError):
            explanation = (
                "The provider blocked the response with its content filter "
                "— the request reached the model, but the answer was "
                "refused before any text was generated. Provider refusals "
                "at the very first response of a session are often "
                "stochastic (a flapping proxy) and are retried "
                "automatically when they hit the first request of a run; "
                "if this one persists after the automatic retry, retry "
                "the task manually, check the last tool call right before "
                "the failure, or switch the model/provider for this role."
            )
        else:
            explanation = (
                "The model responded in an unexpected way (a missing or "
                "malformed answer). Retrying the same history will most "
                "likely fail the same way: check the last tool call right "
                "before the failure, or switch the model/provider for "
                "this role."
            )
        output_tokens = facts.get("output_tokens")
        if output_tokens == 0 and "input_tokens" in facts:
            explanation += (
                f" The request consumed {facts['input_tokens']} input "
                f"tokens and produced 0 output tokens."
            )
        return explanation + _model_key_note(model_key), _render_facts(facts)

    if isinstance(error, ModelHTTPError):
        status = error.status_code
        if status in (401, 403):
            explanation = (
                f"The model provider rejected the request with HTTP {status} "
                "(authentication/authorization): check the API key and its "
                "permissions for this provider in the model settings."
            )
        elif status == 402:
            explanation = (
                f"The model provider refused the request with HTTP {status} "
                "(payment required): the account is out of credit or over "
                "its quota — top it up or switch the model/provider for "
                "this role."
            )
        elif status == 404:
            explanation = (
                f"The model provider returned HTTP {status}: the requested "
                "model was not found — check the model id for this role "
                "in the model settings."
            )
            if error.suggested_model_id:
                explanation += (
                    f" The provider suggests the model id '{error.suggested_model_id}'."
                )
        elif 500 <= status <= 599:
            explanation = (
                f"The model provider failed with HTTP {status} (server-side "
                "error): this is usually transient — retrying or switching "
                "the model/provider for this role are both reasonable."
            )
        else:
            explanation = (
                f"The model provider returned HTTP {status} for this "
                "request. Check the error details below; if it is about "
                "the request itself, fix the model/provider configuration "
                "for this role."
            )
        if error.hint:
            explanation += f" {error.hint}"
        facts: dict[str, Any] = {"status_code": status}
        if error.model_name:
            facts["model"] = error.model_name
        if error.hint:
            facts["hint"] = error.hint
        if error.suggested_model_id:
            facts["suggested_model_id"] = error.suggested_model_id
        return explanation + _model_key_note(model_key), _render_facts(facts)

    if isinstance(error, FallbackExceptionGroup):
        subs = list(getattr(error, "exceptions", None) or [])
        attempts = list(getattr(error, "attempts", None) or [])
        lines: list[str] = []
        if attempts:
            # One line per FallbackModel attempt, in order — with the
            # recorded error text when the attempt raised.
            lines = [_fallback_attempt_line(attempt) for attempt in attempts]
        else:
            for i, sub in enumerate(subs, 1):
                text = " ".join(str(sub).split())[:500]
                lines.append(f"{i}. {type(sub).__name__}: {text}")
        if not lines:
            return None
        explanation = (
            f"All {len(lines)} fallback model(s) failed — no provider "
            "produced an acceptable response for this request. Each "
            "attempt is listed below; fixing the first (primary) model "
            "usually suffices."
        )
        return explanation + _model_key_note(model_key), "\n".join(lines)

    # Unknown exception shape: still split the raw wall of text into a
    # (truncated) headline event and the full raw dump event.
    headline = " ".join(str(error).split())[:500]
    explanation = f"{type(error).__name__}: {headline}"
    return explanation + _model_key_note(model_key), ""


# Automatic in-place retries of a content-filter refusal that hits the FIRST
# model request of a run (see _is_first_request_content_filter): such
# refusals are stochastic on flapping proxies — an immediate retry of the
# same clean history succeeds. One extra attempt is enough.
CONTENT_FILTER_FIRST_REQUEST_RETRIES = 1


def _is_first_request_content_filter(error: BaseException, run: Any) -> bool:
    """True for a `ContentFilterError` that fired on the run's FIRST model
    request: the run's own messages hold no model response besides the
    refused one (no successful response, hence no tool call yet). A
    refusal after tool calls / successful responses is mid-run and is
    never auto-retried (no silent history scrubbing). Defensive: any
    doubt (no run, unreadable messages) means False."""
    from pydantic_ai.exceptions import ContentFilterError
    from pydantic_ai.messages import ModelResponse

    if not isinstance(error, ContentFilterError) or run is None:
        return False
    try:
        new_messages = run.new_messages()
    except Exception:  # noqa: BLE001 - state may be mid-teardown
        return False
    responses = [m for m in new_messages if isinstance(m, ModelResponse)]
    return len(responses) <= 1


def _in_outage(attempt: int) -> bool:
    """True when retry `attempt` (1-based, consecutive retryable failures
    since the last successful model call) is past the ordinary retry
    budget — i.e. the run is in outage mode."""
    return attempt > NETWORK_RETRIES


def _network_retry_delay(attempt: int, outage: bool = False) -> float:
    """Backoff before retry `attempt` (1-based): 5s doubling, capped —
    at NETWORK_DELAY_MAX inside the ordinary budget, at the (much higher)
    NETWORK_OUTAGE_DELAY_MAX in outage mode (the schedule just keeps
    doubling past 60s: 160, 320, 640, 900, 900, …)."""
    cap = NETWORK_OUTAGE_DELAY_MAX if outage else NETWORK_DELAY_MAX
    return min(5 * 2 ** (attempt - 1), cap)


async def tcp_reachable(base_url: str, timeout: float = 5.0) -> bool:
    """Cheap outage gate: can we open a TCP connection to `base_url`'s
    host at all? No HTTP, no model request — a single connect with a
    short timeout, so an outage-mode tick can tell "the laptop just
    woke up, the network is still down" from "worth a real attempt"
    without burning full model requests (and the transcript entries
    they would leave behind).

    Conservative on purpose: an URL that cannot be parsed (no host) or
    a scheme without a default port counts as reachable, degrading to
    the ordinary retry path instead of blocking a working setup on a
    probe bug."""
    try:
        parsed = urllib.parse.urlparse(base_url)
        host = parsed.hostname
        if not host:
            return True
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
    except ValueError:
        return True
    try:
        _, writer = await asyncio.wait_for(asyncio.open_connection(host, port), timeout)
    except (OSError, TimeoutError):
        # Connection refused, DNS failure, timeouts — host unreachable.
        # (asyncio.TimeoutError is an alias of TimeoutError on 3.11+.)
        return False
    writer.close()
    try:
        await writer.wait_closed()
    except OSError:
        pass
    return True


@dataclass
class SessionTokenUsage:
    """Cumulative exact token usage of every model call this session.

    Fed from the four per-response usage fields pydantic-ai reports on
    each ModelResponse (main agent, tester and the compaction summarizer
    alike) — billing-grade numbers, unlike the char/4 approximation the
    live tok/s figure uses. Session-scoped only: resets on restart, never
    backfilled from persisted transcripts.
    """

    input_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0

    def add(self, usage: RunUsage | None) -> None:
        """Fold one request's (or run's) usage in; None is a no-op."""
        if usage is None:
            return
        self.input_tokens += usage.input_tokens or 0
        self.cache_read_tokens += usage.cache_read_tokens or 0
        self.cache_write_tokens += usage.cache_write_tokens or 0
        self.output_tokens += usage.output_tokens or 0


# -- runtime cache hit-rate alert ------------------------------------------------
#
# Cached prompt tokens are many times cheaper than uncached ones, and a
# prefix-cache invalidation is otherwise invisible: the run keeps working,
# only the bill grows (incident #a0a55d3d — ~65% of a run's cost came from
# per-request mutations of the system zone). The monitor watches the
# per-request hit-rate (cache_read / input, pydantic-ai's input already
# includes cache reads/writes) of every completed model request of an
# active run and raises ONE alert per "episode" of consecutive low-hit
# requests on the same task + model key — the throttle-announcer pattern
# (agent_model.WaitAnnouncer): visibility in the task's chat, never in the
# model context, deduplicated.

# A request counts as a cache miss below this hit-rate.
CACHE_ALERT_RATE = 0.30
# …and the alert fires after this many consecutive misses.
CACHE_ALERT_STREAK = 5
# Requests with a smaller prompt than this never count: providers do not
# cache below their minimum cacheable prefix (~1024 tokens on the majors),
# so small tool-loop requests would poison the streak without meaning
# anything about the big prefix's health.
CACHE_ALERT_MIN_INPUT = 1024


@dataclass
class _HitStreak:
    """One episode of consecutive low-hit requests: length plus the summed
    counters over it (the alert reports the VOLUME-WEIGHTED rate of the
    episode, not the noisiest single request)."""

    count: int = 0
    input_tokens: int = 0
    cache_read: int = 0


class CacheHitRateMonitor:
    """Per-(task, model key) consecutive-miss tracker over live runs.

    Fed from the per-request usage funnel of the coding run
    (`core/pipeline_agent_run._agent_model_request_done`); `on_alert`
    (wired to the pipeline's deduplicated service-event emitter) fires
    once per episode — the streak resets on the first healthy request
    (rate ≥ `CACHE_ALERT_RATE`), which re-arms the alert. Requests below
    `CACHE_ALERT_MIN_INPUT` input tokens are skipped entirely (they count
    neither for nor against the streak)."""

    def __init__(self, on_alert: Callable[[str, str, float], None]) -> None:
        self._on_alert = on_alert
        # (task_id, "<role>/<model>") → current low-hit episode.
        self._streaks: dict[tuple[str, str], _HitStreak] = {}

    def record(self, task_id: str, key: str, usage: RunUsage | None) -> None:
        """Fold one completed request in; None usage is a no-op."""
        if usage is None:
            return
        input_tokens = usage.input_tokens or 0
        if input_tokens < CACHE_ALERT_MIN_INPUT:
            return
        streak_key = (task_id, key)
        rate = (usage.cache_read_tokens or 0) / input_tokens
        if rate >= CACHE_ALERT_RATE:
            # A healthy request ends the episode and re-arms the alert.
            self._streaks.pop(streak_key, None)
            return
        streak = self._streaks.get(streak_key)
        if streak is None:
            streak = self._streaks[streak_key] = _HitStreak()
        streak.count += 1
        streak.input_tokens += input_tokens
        streak.cache_read += usage.cache_read_tokens or 0
        if streak.count == CACHE_ALERT_STREAK:
            episode_rate = hit_rate(streak.cache_read, streak.input_tokens) or 0.0
            self._on_alert(task_id, key, episode_rate)
        # Past the first alert the streak keeps counting silently: the
        # episode is already announced, and re-alerting per request would
        # flood the chat with what is one diagnosis.

    def forget(self, task_id: str) -> None:
        """Drop the episode state of a task (called on delete; the dict is
        session-scoped and tiny, this only keeps finished ids from piling
        up over a long session)."""
        self._streaks = {k: v for k, v in self._streaks.items() if k[0] != task_id}
