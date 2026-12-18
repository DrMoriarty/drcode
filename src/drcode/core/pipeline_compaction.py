"""Context compaction: threshold gates, LLM summarizer, mechanical floor.

Split out of the former monolithic `tui/pipeline.py`: the fill
measurement against the serving role's resolved config, the
single-shot / map-reduce summarizer and the LLM-free mechanical
trim — for both the main agent transcript and a testing round.
"""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from ..compaction import (
    _MAX_REDUCE_DEPTH,
    _MIN_SLICE_BUDGET,
    CHARS_PER_TOKEN,
    GIANT_PROMPT_TOKENS,
    MECHANICAL_HEADROOM_TOKENS,
    background_compaction_mark,
    build_compaction_agent,
    build_compaction_prompt,
    build_precompact_prompt,
    build_reduce_prompt,
    chunk_history_for_summary,
    compacted_messages,
    drop_background_marks,
    even_slice_budget,
    extract_previous_summary,
    find_background_mark,
    gloss_messages,
    is_summary_message,
    mechanical_compaction_messages,
    prompt_fits_context,
    prompt_fits_window,
    render_history_for_summary,
    slice_budget_tokens,
    split_at_background_mark,
    split_original_prompts,
    tester_verdict_issued,
    trim_precompacted_messages,
    unwrap_summary_envelope,
)
from ..config import Config
from ..context_layout import (
    coding_tool_schemas,
    system_components_coding,
    system_components_tester,
    tester_tool_schemas,
    tool_schemas,
)
from ..core.usage import _is_context_overflow_error
from ..eviction import (
    AUTO_EVICTION_PAUSE_FRACTION,
    EVICTION_WINDOW_FRACTION,
    THINKING_PAUSE_FRACTION,
    auto_evictable_ids,
    evict_marked,
    marked_tokens,
)
from ..local_network import LocalNetworkAllow
from ..models import Task, TaskKind, render_todos
from ..prompts import (
    load_compaction_prompts,
    load_precompact_prompt,
    load_resolver_prompt,
)
from ..providers import AgentRole
from ..settings import WebFetchMode
from ..transcript import (
    MODEL_SWITCH_NOTE_PREFIX,
    drop_model_switch_notes,
    ends_with_open_request,
    estimate_tokens,
    last_context_tokens,
    sanitized_messages,
    serialize_messages,
    stale_thinking_tokens,
    strip_stale_thinking,
    strip_thinking_parts,
)
from ..web_fetch import web_fetch_policy_for
from .state import CoreState

# Hard-limit compaction level (percent of max_context_tokens): the last
# safe line before the serving model deterministically rejects the next
# request with a context-overflow error (HTTP 400). The THRESHOLD level
# pauses and compacts via the LLM summarizer (and backs off when the
# summarizer is broken); the HARD-LIMIT level fires even when a previous
# compaction failed — growth past it must never be allowed, so a failing
# summarizer there escalates to the mechanical trim instead.
_HARD_LIMIT_PCT = 97

# Livelock guard: the maximum number of CONSECUTIVE hard-limit compactions
# (no gate observation under the hard limit in between — every resumed turn
# lands over the hard limit again) before the gate gives up. Past it the
# role's cap is below the transcript's irreducible floor (system prompt +
# tool schemas + original prompts verbatim + a summary that cannot shrink
# further) and compacting again can only burn the API budget: the gate is
# disabled for the task and the diagnostic event tells the user what to fix.
_HARD_LIMIT_COMPACTION_LIMIT = 3

# Depth cap of the pre-compaction gloss loop (the giant-prompt split): each
# pass re-glosses the previous pass's glosses, so it converges long before
# this; past the cap the working copy is mechanically trimmed to the
# GIANT_PROMPT_TOKENS floor (the guaranteed floor — see
# compaction.trim_precompacted_messages).
_MAX_PRECOMPACT_DEPTH = 3

# Threshold-level livelock guard: the maximum number of CONSECUTIVE
# threshold-level compactions (no reset in between — every resumed segment
# re-crosses the threshold before it progressed under it again, see
# _threshold_observation) before the gate gives up. Unlike the hard-limit regime this one
# does not die deterministically (the fill stays under the hard limit), so
# each cycle burns summarizer calls and model requests with zero progress
# (the bench live-lock: 35 compactions, ~667k input tokens, no work done) —
# per-turn growth outpaces the headroom the cap + threshold leave. Past the
# limit the gate is disabled for the task (both levels, like the hard guard)
# and the diagnostic event names the knob to fix.
_THRESHOLD_COMPACTION_LIMIT = 3

# How many consecutive gate observations under the threshold it takes to
# prove that the last compaction DURABLY landed (and reset the threshold
# livelock counter, see _threshold_observation). One is not enough: the
# first observation of a resumed segment is under the threshold by
# construction (the compaction just landed it there — and its live usage
# reading predates the tool result that re-crosses the threshold), so
# resetting on it lets the pause→compact→resume cycle repeat forever when
# every turn's growth re-crosses the threshold (the bench s4 livelock:
# every cycle a "successful" compaction, the counter never exceeds 1).
_THRESHOLD_PROGRESS_OBS = 2

# Safety margin (percent of the serving window) applied when verifying the
# mechanical floor's result: the chars/4 estimate cannot see chat-template
# glue and per-message framing, so the trim aims a little below the window.
_MECHANICAL_MARGIN_PCT = 5

# Pre-run forced compaction (`compaction_resume_min_tokens`): the smallest
# threshold in tokens the setting may have for the feature to be on at all
# — anything below (including the 0 default) keeps it off. A threshold low
# enough to fire on healthy sessions would compact transcripts the
# ordinary threshold gate never touches, trading cache warmth for
# summarizer calls for nothing.
RESUME_COMPACTION_MIN_TOKENS = 20_000

# Pre-run forced compaction: the minimum idle gap (seconds) since the
# previous run stopped writing to the transcript before the gate may fire.
# A provider's prompt cache survives minutes of idle at best — past this
# (5 minutes) the next request re-reads the whole transcript cold anyway,
# so paying the summarizer to shrink it first cannot make anything worse.
# A constant, deliberately not a setting: below it the cache is possibly
# still warm and the ordinary threshold gate keeps working as before.
RESUME_COMPACTION_MIN_IDLE_SECONDS = 300.0

# Model-switch housekeeping (`_prepare_model_switch_transcript`): a dev
# transcript is force-compacted on a model change only above this token
# fill. On a small one the mechanical thinking-strip is enough — an LLM
# summary there would only lose detail (and burn a call).
MODEL_SWITCH_COMPACTION_MIN_TOKENS = RESUME_COMPACTION_MIN_TOKENS

# The Task field each agent's run-start model key is stamped into
# (`stamp_run_model_key`): the dev roles share `last_model_key` (stamped
# inside `_prepare_model_switch_transcript`, which also does the transcript
# housekeeping), the tester and resolver get their own fields. A role
# missing here (COMPACTION — it never owns a task transcript) is not stamped.
_RUN_MODEL_KEY_FIELDS: dict[AgentRole, str] = {
    AgentRole.CODING: "last_model_key",
    AgentRole.RESEARCH: "last_model_key",
    AgentRole.TESTER: "last_tester_model_key",
    AgentRole.RESOLVER: "last_resolver_model_key",
}

# The hysteresis of the "spare the summarizer" branch of the threshold gate
# (_maybe_compact): the forced pre-compaction eviction may cancel the
# summarizer only when the credit-corrected post-eviction fill dropped at
# least this many percentage points of the window BELOW the threshold. A
# smaller freeing re-crosses the threshold within a few turns, and the
# evict→re-cross→evict cycle then repeats — each pass a forced eviction
# that invalidates the prompt cache (the next request re-reads most of the
# window at uncached-input price) to spare a few percent of carried tokens;
# compacting right away on the lightened history is strictly cheaper. A
# margin, not an absolute floor: it scales with a per-model
# compaction_threshold from the catalog.
_EVICTION_SPARE_MARGIN_PCT = 20

# Background compaction (`background_compaction` setting, the OpenCode v2
# `experimental.background_compaction` pattern): the trigger point sits
# this many percentage points of the window BELOW the compaction
# threshold — the summary is prepared while the agent keeps working, so it
# has the whole band to ripen before the blocking threshold gate would
# fire. A margin too small risks the summary arriving after the threshold
# is crossed (the gate is suppressed while it matures — the fill would
# keep growing toward the hard limit); 10 points of a typical window is
# several turns of headroom.
_BACKGROUND_TRIGGER_MARGIN_PCT = 10

# Transient summarizer failures (transport-level plain ModelAPIError and
# HTTP 408/429/5xx — the same classes the retry layer in core.usage treats
# as retryable) do not latch the THRESHOLD-level gate off for the session:
# the gate re-arms after this many gate ticks (the mid-run gate counts one
# per tools node, the turn-boundary `_maybe_compact` one per turn
# boundary). A one-off network blip must not disable threshold compaction
# until the app restarts.
COMPACTION_RETRY_COOLDOWN_TURNS = 10

# Anti-DDOS cap of the transient re-arm: after this many CONSECUTIVE
# transient summarizer failures without an intervening successful
# compaction, the cooldown is replaced by the permanent session latch — a
# flapping (half-dead) summarizer provider must not be probed on every
# cooldown expiry for the rest of the session.
COMPACTION_TRANSIENT_MAX_STREAK = 3


def _is_transient_compaction_error(e: BaseException) -> bool:
    """Whether a summarizer failure is TRANSIENT: transport-level (any
    plain ModelAPIError — connection refused, timeout, DNS) or an HTTP
    status the retry layer in core.usage also retries (408 request
    timeout, 429 rate limiting, 5xx server errors). Such a failure arms
    the cooldown re-arm instead of the permanent session latch.
    ModelHTTPError subclasses ModelAPIError, so the HTTP branch is
    checked first; the deterministic context-overflow 400s never reach
    this classification at all (the mechanical floor handles them — see
    `_is_context_overflow_error`), every other 4xx and anything unknown
    is persistent."""
    from pydantic_ai.exceptions import ModelAPIError, ModelHTTPError

    if isinstance(e, ModelHTTPError):
        return e.status_code in (408, 429) or e.status_code >= 500
    return isinstance(e, ModelAPIError)


@dataclass
class BackgroundCompaction:
    """Held state of one background compaction (per task, session-only —
    a restart discards it by design, see the survey §2.1 "held summaries
    are lost on restart").

    `handle` is the asyncio task running the summarizer (cancelled on
    invalidation); `ready` the finished summary while it waits for the
    next turn boundary — the run is live, and rewriting the dev
    transcript mid-turn would race the run's own persist syncs, so the
    stitch happens only at turn boundaries (or in the run epilogue, when
    no turn boundary comes anymore)."""

    handle: asyncio.Task[None] | None = None
    ready: str | None = None


# The synthetic user message appended to a transcript when the next run
# starts on a DIFFERENT model (see _prepare_model_switch_transcript): the
# takeover briefing for the incoming model.
def model_switch_note(old_key: str, new_key: str) -> str:
    """The takeover briefing appended on a model switch.

    Names both models factually: the incoming model must know it inherited
    the task mid-way, not that the work above is its own. Rides behind
    MODEL_SWITCH_NOTE_PREFIX (compaction machinery — summarized away on
    the next compaction, never a user prompt for any user-side
    extraction)."""
    return (
        f"{MODEL_SWITCH_NOTE_PREFIX} This task was worked on by another "
        f"model ({old_key}) and you ({new_key}) are taking it over mid-way. "
        "That model's reasoning traces were removed from this history; the "
        "user prompts, tool calls and their results above are the factual "
        "record of the work done so far. Treat them as the task's current "
        "state and continue from there — do not redo steps that are already "
        "recorded as done."
    )


class _ChunkingImpossible(Exception):
    """The history cannot be chunked into map-reduce slices that fit the
    COMPACTION role's context window (a tiny window the slice budget's
    floor exceeds, or no summarizable slices at all): every map call would
    deterministically overflow — the deterministic signal for the caller
    to apply the mechanical floor instead of calling the model."""


class PipelineCompactionLayer(CoreState):
    def _fill_over_threshold(
        self,
        live_tokens: int | None,
        messages: list[dict[str, Any]],
        role: AgentRole = AgentRole.CODING,
    ) -> int | None:
        """Context fill (tokens) when the compaction threshold is reached
        (percent of max_context_tokens), None otherwise. Prefers the live
        reading of the running turn over the persisted transcript, whose
        usage lags behind by the not-yet-persisted requests.

        Both the context size and the threshold come from the resolved
        config of `role` — the model actually serving the transcript — so
        a per-model compaction limit from the catalog (models.json) is
        honored instead of the flat config's value."""
        tokens = self._fill_tokens(live_tokens, messages, role)
        if not tokens:
            return None
        config = self.resolved_config(role)
        max_tokens = config.max_context_tokens
        threshold = min(max(config.compaction_threshold, 1), 100)
        if tokens * 100 < threshold * max_tokens:
            return None
        return tokens

    def _fill_tokens(
        self,
        live_tokens: int | None,
        messages: list[dict[str, Any]],
        role: AgentRole = AgentRole.CODING,
    ) -> int | None:
        """Current context fill (tokens) of a transcript measured against
        `role`'s resolved config — the threshold-independent reading the
        background-compaction trigger measures its band against. None
        when the window is unknown or nothing was measured. Prefers the
        live reading of the running turn over the persisted transcript,
        whose usage lags behind by the not-yet-persisted requests."""
        config = self.resolved_config(role)
        if config.max_context_tokens <= 0:
            return None
        tokens = live_tokens
        if tokens is None:
            tokens = last_context_tokens(messages)
        return tokens or None

    def _compaction_due(self, task: Task) -> int | None:
        """Compaction threshold check for the main agent transcript,
        measured against the model actually serving it (research tasks use
        the research role's resolved config, everything else the coding
        one). Corrected by the batch-eviction credit — the readings
        predate the eviction of the agent-marked tool results (see
        _maybe_evict_marked)."""
        return self._apply_eviction_credit(
            task.id,
            self._fill_over_threshold(
                self._live_ctx_tokens.get(task.id),
                task.messages,
                self._task_role(task),
            ),
        )

    def _eviction_spare_or_due(self, task: Task) -> int | None:
        """The re-measure after the forced pre-compaction eviction — the
        credit-corrected post-eviction fill judged against the HYSTERESIS
        floor, not the bare threshold (`_EVICTION_SPARE_MARGIN_PCT` below
        it). The summarizer is spared only when the eviction freed ENOUGH:
        the post-eviction fill dropped below the floor. A fill at or above
        the floor is returned instead, so the gate compacts right away on
        the lightened history: the forced pass already invalidated the
        prompt cache, and a fill this close to the threshold re-crosses it
        within a few turns — sparing the summarizer there would start the
        evict→re-cross→evict cycle the hysteresis exists to prevent. None
        (spare) when the credit emptied the reading entirely or the window
        is unknown.

        This replaces the plain `_compaction_due` re-measure: that one
        applies the threshold check to the RAW reading and the credit
        afterwards, so it can hand back a sub-threshold fill (e.g. a fill
        at 58% of the window) and defeat the floor."""
        role = self._task_role(task)
        role_config = self.resolved_config(role)
        if role_config.max_context_tokens <= 0:
            return None
        fill = self._apply_eviction_credit(
            task.id,
            self._fill_tokens(self._live_ctx_tokens.get(task.id), task.messages, role),
        )
        if not fill:
            return None
        threshold = min(max(role_config.compaction_threshold, 1), 100)
        floor_pct = max(threshold - _EVICTION_SPARE_MARGIN_PCT, 1)
        if fill * 100 >= floor_pct * role_config.max_context_tokens:
            return fill
        return None

    def _fill_over_hard_limit(
        self,
        live_tokens: int | None,
        messages: list[dict[str, Any]],
        role: AgentRole = AgentRole.CODING,
    ) -> int | None:
        """Context fill (tokens) when the HARD-LIMIT level is reached
        (_HARD_LIMIT_PCT percent of max_context_tokens), None otherwise.

        Unlike the threshold level, the hard limit is measured
        independently of `_compaction_failed`: past it the next model
        request is rejected deterministically, so a broken summarizer must
        never disable this check — it can only downgrade the compaction
        itself to the mechanical floor (see `_compact_transcript`)."""
        tokens = self._fill_tokens(live_tokens, messages, role)
        if not tokens:
            return None
        max_tokens = self.resolved_config(role).max_context_tokens
        if tokens * 100 < _HARD_LIMIT_PCT * max_tokens:
            return None
        return tokens

    def _hard_limit_due(self, task: Task) -> bool:
        """Hard-limit check for the main agent transcript (same role
        resolution as `_compaction_due`, same eviction-credit
        correction)."""
        return (
            self._apply_eviction_credit(
                task.id,
                self._fill_over_hard_limit(
                    self._live_ctx_tokens.get(task.id),
                    task.messages,
                    self._task_role(task),
                ),
            )
            is not None
        )

    def _threshold_observation(
        self,
        task: Task,
        tokens: int | None,
        counter: dict[str, int],
    ) -> None:
        """Bookkeeping of one threshold-level gate observation (the
        mid-round tool-boundary gates and the compact entry points; the
        layer's own consecutive-compaction counter is passed in).

        An over-threshold observation breaks the under-threshold streak of
        the task (the compaction it triggers starts a new one). An
        under-threshold observation credits progress toward resetting the
        livelock counter — but a SINGLE one never resets it: the first
        observation of a resumed segment is under the threshold by
        construction (the compaction just landed it there, and its live
        usage reading predates the tool result whose size re-crosses the
        threshold one boundary later), so treating it as proof that the
        previous compaction durably landed lets the pause→compact→resume
        cycle repeat forever when every turn's growth re-crosses the
        threshold. The counter starts over only after
        _THRESHOLD_PROGRESS_OBS under-threshold observations in a row —
        the segment has then measurably progressed under the threshold."""
        if tokens is not None:
            self._threshold_under_obs.pop(task.id, None)
            return
        progress = self._threshold_under_obs.get(task.id, 0) + 1
        if progress < _THRESHOLD_PROGRESS_OBS:
            self._threshold_under_obs[task.id] = progress
            return
        # The segment demonstrably progressed under the threshold: the
        # last compaction (if any) durably landed — the counter starts
        # over (and the streak with it).
        counter.pop(task.id, None)
        self._threshold_under_obs.pop(task.id, None)

    def _livelock_stop(
        self,
        task: Task,
        counter: dict[str, int],
        exhausted: set[str],
        gate_failed: set[str],
        role: AgentRole,
        pct: int,
        what: str,
        hard: bool = True,
    ) -> bool:
        """Livelock guard of the compaction gates — call at gate entry when
        the fill is over the gate's level (`hard` selects the hard-limit or
        the threshold level), right before compacting.

        Counts the CONSECUTIVE compactions of the task at the gate's level
        (the caller resets the threshold-level counter once the resumed
        segment has demonstrably progressed under that level — see
        _threshold_observation; the hard-level counter is reset by any
        observation under the hard limit). Past the level's
        limit every resumed turn re-crosses it again and the
        pause→compact→resume cycle would repeat forever (each cycle a
        successful compaction — the estimate-based no-op guards never fire,
        the wire-level fill re-crosses the level): at the hard limit the
        cap is below the transcript's irreducible floor; at the threshold
        level one turn's growth outpaces the headroom the cap + threshold
        leave. The gate is then disabled for the task (both the hard-level
        bypass flag and the threshold-level failed set, so the mid-round
        pauses stop too) and a diagnostic service event names the knob to
        fix. Returns True when the caller must NOT compact: the round is
        resumed as-is — at the hard limit the next model request dies with
        the deterministic context overflow, whose ordinary error handling
        (agent: `_agent_dead`; tester/resolver: backoff) takes over."""
        count = counter.get(task.id, 0) + 1
        counter[task.id] = count
        if hard:
            limit = _HARD_LIMIT_COMPACTION_LIMIT
            level = "hard limit"
        else:
            limit = _THRESHOLD_COMPACTION_LIMIT
            level = "threshold"
        if count <= limit:
            return False
        if task.id in exhausted:
            # Already stopped for this task: a later fire (e.g. a direct
            # gate call in a test) must not repeat the diagnostic.
            return True
        exhausted.add(task.id)
        gate_failed.add(task.id)
        config = self.resolved_config(role)
        cap = config.max_context_tokens
        if hard:
            detail = (
                f"the {role.value} model's context cap ({cap} tokens) is at "
                "or below its irreducible floor (system prompt, tool schemas "
                "and the original prompt(s) kept verbatim)"
            )
            tail = (
                "Compaction stopped; the next model request will fail with "
                "a context overflow. Raise the model's max_context_tokens "
                "in the provider catalog (Settings → Provider catalog)."
            )
        else:
            threshold = min(max(config.compaction_threshold, 1), 100)
            detail = (
                f"every turn's growth re-crosses it (the {role.value} "
                f"model's context cap ({cap} tokens) at a {threshold}% "
                "compaction threshold leaves less headroom than one turn's "
                "growth)"
            )
            tail = (
                f"Compaction stopped for this task's {what}: it runs "
                "without mid-round compaction and a request past the hard "
                "limit will fail with a context overflow. Raise the "
                "model's max_context_tokens or lower the compaction "
                "threshold in the provider catalog (Settings → Provider "
                "catalog)."
            )
        self._show_event(
            task,
            f"Context fill {pct}% is still over the {level} after "
            f"{limit} consecutive compactions — compaction cannot bring "
            f"the {what} below the {level}: {detail}. {tail}",
        )
        return True

    def _messages_estimate(self, messages: list[dict[str, Any]]) -> int:
        """≈ wire size of a serialized transcript in tokens (chars/4 on the
        json dump — same deliberately conservative estimate the mechanical
        floor uses). Used to detect that a hard-limit compaction failed to
        shrink the transcript at all (no-op → the gate must stop firing)."""
        return estimate_tokens(json.dumps(messages, ensure_ascii=False))

    def _mechanical_framing(
        self, task: Task, role: AgentRole
    ) -> tuple[int, int, int] | None:
        """Measured request framing of the role actually serving the
        transcript: (window, framing, output) where `framing` is the ≈
        chars/4 size of everything a model request carries besides the
        transcript — the system prompt (base template + AGENTS.md + git
        workflow, the `.drcode/prompts/` overrides honored) and the
        serialized tool schemas of the role/kind's real `build_agent`
        wiring — and `output` the role's `max_tokens` output reserve
        (clamped to an eighth of the window). None when the window is
        unknown (≤ 0) or the wiring cannot be reconstructed."""
        cfg = self.resolved_config(role)
        window = cfg.max_context_tokens
        if window <= 0:
            return None
        root = self.project_root
        # Deferred heavy imports (pydantic_ai via agent_build / agent_tools /
        # subagents): this module loads on the TUI cold-start path.
        from ..agent import (
            build_resolver_agent,
            code_index_tools_for,
            load_agents_md,
            subagent_limit_for,
        )

        try:
            if role is AgentRole.TESTER:
                policy = self.settings.git_policy.tester
                components = system_components_tester(
                    policy.commits, root, policy.pushes
                )
                tools = tester_tool_schemas(
                    cfg,
                    allow_commit=policy.commits,
                    allow_push=policy.pushes,
                    root=root,
                    # Mirror rule (§8.2): the tool schemas counted here
                    # must match the real wiring — the tester carries the
                    # code-index tools when the mode is ON, and the
                    # run_bash network description follows the project's
                    # `unrestricted` web-fetch mode.
                    code_index=code_index_tools_for(self.settings, AgentRole.TESTER),
                    network_unrestricted=(
                        self.settings.web_fetch_mode is WebFetchMode.UNRESTRICTED
                    ),
                    local_network_allow=LocalNetworkAllow.from_entries(
                        self.settings.local_network_allow
                    ),
                )
            elif role is AgentRole.RESOLVER:
                instructions = load_resolver_prompt(root)
                agents_md = load_agents_md(root) if root is not None else ""
                components = [
                    ("resolver prompt", instructions),
                    ("AGENTS.md", agents_md.strip() or None),
                ]
                tools = tool_schemas(
                    build_resolver_agent(
                        cfg,
                        root=root,
                        code_index=code_index_tools_for(
                            self.settings, AgentRole.RESOLVER
                        ),
                        network_unrestricted=(
                            self.settings.web_fetch_mode is WebFetchMode.UNRESTRICTED
                        ),
                        local_network_allow=LocalNetworkAllow.from_entries(
                            self.settings.local_network_allow
                        ),
                    )
                )
            else:
                research_git = self.settings.git_policy.research
                components = system_components_coding(task.kind, root, research_git)
                tools = coding_tool_schemas(
                    cfg,
                    kind=task.kind,
                    root=root,
                    research_git=research_git,
                    subagent_limit=subagent_limit_for(self.settings, role),
                    # The research agent's web_fetch schema is part of the
                    # framing whenever the tool is registered for this role.
                    research_web_fetch=web_fetch_policy_for(self.settings, role),
                    # Same mirror rule for the code-index tools (None
                    # effect at the OFF default) and the run_bash network
                    # description (the project's `unrestricted` mode).
                    code_index=code_index_tools_for(self.settings, role),
                    network_unrestricted=(
                        self.settings.web_fetch_mode is WebFetchMode.UNRESTRICTED
                    ),
                    local_network_allow=LocalNetworkAllow.from_entries(
                        self.settings.local_network_allow
                    ),
                )
        except Exception:  # noqa: BLE001 - a measurement gap must not kill compaction
            return None
        framing = sum(estimate_tokens(t) for _, t in components if t) + sum(
            estimate_tokens(t) for _, t in tools
        )
        # Reserve capped at an EIGHTH of the window: a quarter is only
        # binding below ~32k windows (the 8192 max_tokens default binds
        # above), and there it starves the transcript below the mechanical
        # floor's own irreducible minimum (original prompt(s) + note) —
        # the 6000-token bench window needs ≤1441 for the floor, a quarter
        # (1500) already overflows it.
        output = min(max(cfg.max_tokens, 0), max(window // 8, 128))
        return window, framing, output

    def _mechanical_token_budget(
        self,
        task: Task,
        role: AgentRole,
        measured: tuple[int, int, int] | None = None,
    ) -> int:
        """Token budget of the mechanical compaction floor for `role`: the
        serving model's window under its compaction threshold, minus a
        headroom reserve MEASURED against the role's real wiring (system
        prompt incl. AGENTS.md + git workflow, tool schemas, the output
        reserve — `_mechanical_framing`). An unmeasurable wiring falls back
        to the flat MECHANICAL_HEADROOM_TOKENS reserve (capped at a quarter
        of the window). An unknown serving window falls back to the
        compaction model's (smaller) one; both unknown → 0 (only the
        original prompts and the note survive)."""
        cfg = self.resolved_config(role)
        window = cfg.max_context_tokens
        if window <= 0:
            window = self.resolved_config(AgentRole.COMPACTION).max_context_tokens
        if window <= 0:
            return 0
        threshold = min(max(cfg.compaction_threshold, 1), 100)
        if measured is None:
            measured = self._mechanical_framing(task, role)
        if measured is None:
            headroom = min(MECHANICAL_HEADROOM_TOKENS, window // 4)
        else:
            _, framing, output = measured
            headroom = framing + output
        return max(window * threshold // 100 - headroom, 0)

    def _mechanical_compact(
        self,
        task: Task,
        messages: list[dict[str, Any]],
        summary_role: AgentRole,
        what: str,
    ) -> tuple[list[dict[str, Any]], str]:
        """The LLM-free floor: trim `messages` at message boundaries into a
        transcript that fits `summary_role`'s window, plus the event text
        announcing it.

        The trim budget is computed from the MEASURED request framing of the
        serving role (`_mechanical_token_budget`), and the result is
        verified against the serving window (framing + trimmed transcript +
        output reserve ≤ window − margin). When the threshold-scaled budget
        leaves too little room, the trim is repeated against the FULL window
        (dropping the threshold scaling); when even that cannot fit — the
        preserved original prompt(s) plus the note plus the framing alone
        overflow the window — the trim result is kept, `task.needs_human`
        is set and the event says so honestly instead of resuming into a
        deterministic context-overflow death of the next request."""
        measured = self._mechanical_framing(task, summary_role)
        trimmed = mechanical_compaction_messages(
            messages, self._mechanical_token_budget(task, summary_role, measured)
        )
        event = (
            "Context compacted mechanically: the transcript did not fit the "
            f"summarizer model's context window, {what} was trimmed at "
            "message boundaries without a summarizer call (original task "
            "prompt(s), the previous summary and the most recent messages "
            "kept)."
        )
        if measured is None:
            return trimmed, event
        window, framing, output = measured
        limit = window - max(window * _MECHANICAL_MARGIN_PCT // 100, 1)

        def fits(cand: list[dict[str, Any]]) -> bool:
            return framing + self._messages_estimate(cand) + output <= limit

        if fits(trimmed):
            return trimmed, event
        # The threshold-scaled budget does not leave room for the framing:
        # re-trim against the full window (the floor's guarantee is "fits
        # the window", not "lands under the threshold").
        retrimmed = mechanical_compaction_messages(
            messages,
            max(
                window
                - framing
                - output
                - max(window * _MECHANICAL_MARGIN_PCT // 100, 1),
                0,
            ),
        )
        if fits(retrimmed):
            return retrimmed, event
        task.needs_human = True
        event = (
            "Context compacted mechanically, but even the trimmed "
            f"{what} cannot fit the {summary_role.value} model's "
            f"{window}-token window: the request framing alone (system "
            f"prompt and tool schemas ≈{framing} tokens, output reserve "
            f"≈{output} tokens) plus the original prompt(s) kept verbatim "
            "already overflow it. Raise the model's max_context_tokens in "
            "the provider catalog (Settings → Provider catalog) or shorten "
            "the task's "
            "original prompt — the task is marked as needing human "
            "attention."
        )
        return trimmed, event

    async def _compact_transcript(
        self,
        messages: list[dict[str, Any]],
        summary_role: AgentRole,
        task: Task,
        what: str,
        checklist: str | None = None,
        hard: bool = False,
        facts: str | None = None,
    ) -> tuple[list[dict[str, Any]], str, bool, bool]:
        """Summarize `messages` into a compacted transcript; returns it,
        the success event text, whether the LLM summarizer path failed
        (`llm_failed` — callers keep `_compaction_failed` set for such
        tasks, meaning "the summarizer is unavailable", and clear it when
        the summarizer ran fine) and whether the result was produced by
        the mechanical floor rather than the summarizer (`mechanical` —
        note `llm_failed` alone does NOT identify the mechanical path: the
        `_ChunkingImpossible` escalation trims mechanically with
        `llm_failed=False`).

        The LLM path goes through `_summarize_history`, which owns the
        single-shot pre-flight (the rendered prompt must fit the COMPACTION
        role's context window) and falls back to a chunked map-reduce
        summarization when the history does not fit — so an oversized
        history is still summarized, never skipped. Two deterministic
        outcomes bypass the LLM and land on the mechanical floor
        (`mechanical_compaction_messages`): the window is too small for
        even one minimal map-reduce slice (`_ChunkingImpossible`), or the
        gateway rejects the summary request anyway with a deterministic
        context-overflow error (see `_is_context_overflow_error`) — the
        chars/4 estimate can under-shoot.

        Any OTHER summarizer failure is re-raised — a transient outage
        should retry later, not throw away history — EXCEPT at the
        hard-limit level (`hard=True`): there the fill is at/near the hard
        limit, growth past it means a deterministic death of the run, so
        the failure escalates to the mechanical trim instead. In other
        words `_compaction_failed` may mean "the summarizer is
        unavailable", never "growth past the limit is allowed".
        """
        self._last_compaction_llm_transient = False
        try:
            summary = await self._summarize_history(
                task,
                messages,
                checklist=checklist,
                tester=summary_role is AgentRole.TESTER,
                facts=facts,
            )
        except asyncio.CancelledError:
            raise
        except _ChunkingImpossible:
            # Chunking cannot produce a slice that fits the window: the
            # mechanical floor is the only path that never overflows.
            trimmed, event = self._mechanical_compact(
                task, messages, summary_role, what
            )
            return trimmed, event, False, True
        except Exception as e:
            if _is_context_overflow_error(e):
                # The estimate under-shot and the gateway rejected the
                # summary request: fall back to the mechanical floor
                # instead of failing the whole compaction.
                self._show_event(
                    task,
                    "The summarizer model rejected the transcript "
                    f"({type(e).__name__}: context overflow) — trimming "
                    "mechanically instead.",
                )
                trimmed, event = self._mechanical_compact(
                    task, messages, summary_role, what
                )
                return trimmed, event, True, True
            if not hard:
                raise
            # The fill is at the hard-limit level: retrying later is not an
            # option (the run would die deterministically before it), so a
            # broken summarizer here escalates to the mechanical trim.
            # Remember the classification: the callers latch from the
            # `llm_failed` flag alone and must not turn a transient error
            # into the permanent session latch.
            self._last_compaction_llm_transient = _is_transient_compaction_error(e)
            self._show_event(
                task,
                f"The summarizer failed ({type(e).__name__}: {e}) with the "
                "fill at the hard limit — trimming mechanically instead.",
            )
            trimmed, event = self._mechanical_compact(
                task, messages, summary_role, what
            )
            return trimmed, event, True, True
        event = (
            f"Context compacted: {what} summarized, original prompt(s) kept verbatim."
        )
        return compacted_messages(messages, summary), event, False, False

    async def _run_summarizer(
        self,
        prompt: str,
        task_id: str | None = None,
        role: AgentRole = AgentRole.COMPACTION,
        system_prompt: str | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """One compaction model call: run the tool-less summarizer and
        record its usage into the session totals and the persistent
        per-day usage store like every other model call (under the
        COMPACTION role — the summarizer always runs on the compaction
        model, whatever transcript it shrinks). Raises on failure — the
        callers turn that into a non-fatal compaction-failed event.

        `system_prompt` overrides the bundled compaction.txt — the
        pre-compaction gloss pass runs the same streaming agent on the
        precompact system prompt.

        `max_tokens` overrides the COMPACTION role's configured per-response
        output cap — the single-shot overflow retry clamps it to what the
        window still affords (see _overflow_retry_max_tokens); None keeps
        the configured value.

        The single funnel for every summarizer call (map, reduce and plain
        rounds alike), so the format normalization happens exactly once:
        models that ignore the markdown template and answer with a JSON
        envelope or a ```json fence are unwrapped here (see
        `unwrap_summary_envelope`) — an envelope that slipped through would
        ride the <previous-summary> anchor chain forever.

        The call is STREAMED (`run_stream` + `get_output`): the transport's
        read-timeout then applies between chunks instead of to the whole
        response, so a long prefill plus a long summary no longer expires a
        call that is actively generating (see the inline note).

        `task_id` is only there for the slot-wait visibility: a summarizer
        call queued behind the provider's max_parallel_requests cap reports
        the wait as a service event in that task's chat (the compaction
        rounds reuse the caller's role for the wording, hence `role`)."""
        config = self.resolved_config(AgentRole.COMPACTION)
        if max_tokens is not None:
            config = config.model_copy(update={"max_tokens": max_tokens})
        agent = build_compaction_agent(
            config,
            announce_wait=self._wait_announcer(task_id, role),
            system_prompt=system_prompt,
        )
        # Streaming on purpose: the OpenAI SDK read-timeout (default 600s)
        # measures time-to-full-response on a non-streaming call — prefill
        # of a multi-hundred-k-token transcript plus generation can exceed
        # it (a real case: 714k tokens of prefill, the summary died at
        # token ~2900 after exactly 600s, and drcode's retry layer then
        # repeated the whole prefill five more times). With a streaming
        # call the read-timeout applies BETWEEN chunks, so it only bounds
        # the time to the first token; the generation itself can run as
        # long as it keeps producing. `get_output()` drains the stream and
        # the usage is final once the context exits (the run completed).
        async with agent.run_stream(prompt) as streamed:
            output = await streamed.get_output()
            usage = streamed.usage
        # The summarizer's model calls count toward the session usage too.
        self._record_session_usage(
            usage,
            AgentRole.COMPACTION,
            self.resolved_model_key(AgentRole.COMPACTION),
            task_id=task_id,
        )
        return unwrap_summary_envelope(output)

    async def _reduce_partials(
        self,
        partials: list[str],
        template: str,
        checklist: str | None,
        depth: int = 0,
        facts: str | None = None,
        task_id: str | None = None,
        role: AgentRole = AgentRole.COMPACTION,
    ) -> str:
        """Merge the map step's partial summaries into the final structured
        summary. When the accumulated partials overflow the merge call, the
        partials are grouped into fitting batches and each batch is reduced
        first (hierarchical reduce, depth-capped); past the cap the payload
        is mechanically trimmed per partial so the merge call always
        happens (the guaranteed floor — a bounded summary beats none).

        `task_id` / `role` only feed the slot-wait announcement (see
        `_run_summarizer`) and are passed down to every nested call."""
        prompt = build_reduce_prompt(partials, template, checklist, facts)
        compaction_cfg = self.resolved_config(AgentRole.COMPACTION)
        if prompt_fits_window(prompt, compaction_cfg) or not partials:
            return await self._run_summarizer(prompt, task_id, role)
        if depth >= _MAX_REDUCE_DEPTH:
            trimmed = self._mechanically_trim_partials(
                partials, compaction_cfg, checklist
            )
            return await self._run_summarizer(
                build_reduce_prompt(trimmed, template, checklist, facts),
                task_id,
                role,
            )
        # Hierarchical reduce: batch the partials so each batch's prompt
        # fits, reduce every batch, then merge the intermediates.
        batch_budget = slice_budget_tokens(
            compaction_cfg, checklist=checklist, template=template, facts=facts
        )
        batches: list[list[str]] = []
        current: list[str] = []
        current_tokens = 0
        for p in partials:
            size = len(p) // CHARS_PER_TOKEN + 1
            if current and current_tokens + size > batch_budget:
                batches.append(current)
                current, current_tokens = [], 0
            current.append(p)
            current_tokens += size
        if current:
            batches.append(current)
        if len(batches) == 1 and len(batches[0]) == len(partials):
            # Single batch covering everything and still overflowing (one
            # gigantic partial): trim mechanically instead of recursing on
            # an unchanged payload.
            trimmed = self._mechanically_trim_partials(
                partials, compaction_cfg, checklist
            )
            return await self._run_summarizer(
                build_reduce_prompt(trimmed, template, checklist), task_id, role
            )
        intermediates = [
            await self._reduce_partials(
                batch,
                template,
                checklist,
                depth + 1,
                facts=facts,
                task_id=task_id,
                role=role,
            )
            for batch in batches
        ]
        return await self._reduce_partials(
            intermediates,
            template,
            checklist,
            depth + 1,
            facts=facts,
            task_id=task_id,
            role=role,
        )

    @staticmethod
    def _mechanically_trim_partials(
        partials: list[str],
        compaction_cfg: Config,
        checklist: str | None,
    ) -> list[str]:
        """Guaranteed-floor fallback: trim each partial to an equal char
        share of the reduce budget so the merge call always happens (a
        bounded, degraded summary beats no compaction at all)."""
        budget_chars = (
            max(slice_budget_tokens(compaction_cfg, checklist=checklist), 1)
            * CHARS_PER_TOKEN
        )
        per_partial = max(budget_chars // max(len(partials), 1), 200)
        return [
            p[:per_partial] + ("\n…[truncated]" if len(p) > per_partial else "")
            for p in partials
        ]

    # Overflow recovery of the single-shot summarizer (see
    # _summarize_history): a fixed safety margin discounted from the window
    # alongside the actual input (chars/4 slack, chat framing the gateway
    # counts but the estimate does not), the smallest output reserve still
    # worth a single-shot retry (below it a summary of a near-window
    # history would be uselessly cramped — map-reduce summarizes in fitting
    # slices instead), and the inflation applied to the chars/4 fallback
    # estimate when the error body carries no counts (the heuristic
    # systematically under-estimates code/JSON by ~10%; the retry must not
    # land on the same overflow again).
    _OVERFLOW_RETRY_MARGIN_TOKENS = 1024
    _MIN_OVERFLOW_SUMMARY_TOKENS = 2048
    _OVERFLOW_ESTIMATE_INFLATION = 1.25

    # Body fragments of a context-overflow 400 carrying the ACTUAL input
    # size — the very reason the chars/4 pre-flight is not trusted here.
    # OpenAI-style: "... you requested 279757 tokens (179757 in the
    # messages, 100000 in the completion)"; Anthropic-style: "... prompt
    # contains at least 65537 input tokens".
    _OVERFLOW_INPUT_PATTERNS = (
        re.compile(r"(\d[\d,]*)\s+in the messages", re.IGNORECASE),
        re.compile(r"(\d[\d,]*)\s+input tokens", re.IGNORECASE),
    )

    @classmethod
    def _overflow_retry_max_tokens(
        cls,
        error_text: str,
        prompt: str,
        system_prompt: str,
        config: Config,
    ) -> int | None:
        """The clamped completion reserve for the single-shot overflow
        retry, or None when no sensible reserve fits (→ map-reduce).

        The actual input size is parsed from the error body when it carries
        the counts, else estimated conservatively (chars/4 inflated by
        _OVERFLOW_ESTIMATE_INFLATION); the reserve is the window minus that
        input minus the fixed safety margin, never ABOVE the configured
        max_tokens (clamping only shrinks the reserve, never raises it)."""
        window = config.max_context_tokens
        if window <= 0:
            return None
        input_tokens = None
        for pattern in cls._OVERFLOW_INPUT_PATTERNS:
            match = pattern.search(error_text)
            if match:
                input_tokens = int(match.group(1).replace(",", ""))
                break
        if input_tokens is None:
            input_tokens = int(
                (estimate_tokens(prompt) + estimate_tokens(system_prompt))
                * cls._OVERFLOW_ESTIMATE_INFLATION
            )
        reserve = min(
            window - input_tokens - cls._OVERFLOW_RETRY_MARGIN_TOKENS, config.max_tokens
        )
        if reserve < cls._MIN_OVERFLOW_SUMMARY_TOKENS:
            return None
        return reserve

    async def _summarize_history(
        self,
        task: Task,
        messages: list[dict[str, Any]],
        *,
        checklist: str | None = None,
        tester: bool = False,
        facts: str | None = None,
    ) -> str:
        """LLM summarization of `messages` for compaction, shared by the
        main-agent and tester-round gates (both via _compact_transcript).
        ``tester=True`` selects the tester output template
        (compaction_tester.md, with the "Verification evidence" section the
        resumed round relies on) for the single-shot, map and reduce calls
        alike. ``facts`` rides along on every call as the authoritative
        <task-facts> anchor (tester rounds: the verdict status and the
        fix-round counter, taken from task state — the summarizer must not
        derive them from the conversation text).

        Single-shot when the rendered history fits the COMPACTION role's
        window (the chars/4 pre-flight, `prompt_fits_context`); otherwise a
        map-reduce: the history is chunked at conversation boundaries into
        slices that fit (with headroom for the system prompt, output
        template, anchors and the reduce step), the slices are summarized
        sequentially — each map call sees the running partial summaries as
        its <previous-summary> anchor, mirroring the previous-summary
        anchoring of the single-shot path — and a final reduce call merges
        the partials into the structured summary (hierarchical reduce, then
        a mechanical per-partial trim, when the partials themselves
        overflow the merge call). When even one minimal slice cannot fit
        the window (a tiny window the slice budget's floor exceeds), raises
        `_ChunkingImpossible` — the deterministic signal for the caller to
        apply the mechanical floor instead of calling the model.

        A single-shot call the gateway rejected with a deterministic
        context-overflow 400 (the chars/4 pre-flight systematically
        under-estimates code/JSON by ~10%) does NOT give up on LLM
        summarization: the actual input size is taken from the error body
        (or estimated conservatively) and the call is retried with the
        completion reserve clamped to what the window still affords; when
        even the clamped reserve is too small for a meaningful summary (or
        the retry overflows again), the existing map-reduce branch takes
        over — for BOTH consumers of this method (the background worker
        and the blocking gate; the gate's mechanical floor stays the last
        line for a map-reduce that overflows too).

        The project setting `compaction_split_giant_prompt` forces the
        pre-compaction route for a history past `GIANT_PROMPT_TOKENS`
        (256k, chars/4), even when the single-shot prompt would still fit
        the window: the history's working copy (never the live transcript)
        is reduced with independent chronological glosses — the non-user
        content is chunked (chunk_history_for_summary) and each slice is
        compressed by its own call on the precompact system prompt
        (prompts/precompact.txt, no anchor to the neighbouring slices,
        target ≤40% of the slice's volume) — and the loop repeats on the
        glossed copy until it fits under GIANT_PROMPT_TOKENS (depth-capped;
        past the cap a mechanical trim keeps the original prompts verbatim
        and as many of the last glosses as fit). The ORIGINAL user prompts
        (split_original_prompts) are never glossed: they ride every
        iteration and the final call verbatim, and the checklist and
        <task-facts> are likewise fed to the FINAL call only. The final
        summary is then built by the UNCHANGED existing mechanism —
        build_compaction_prompt with the current compaction.md /
        compaction_tester.md template, single-shot when it fits the
        window, else the regular map-reduce over the pre-compacted copy.

        Every model call's usage is recorded via _record_session_usage, so
        total extra calls stay visible exactly like the single-shot path.
        Returns the summary text; a summarizer failure propagates to the
        caller (_compact_transcript), which keeps the mechanical-floor /
        retry-later / hard-limit-escalation semantics (compaction must not
        kill the run)."""
        system_prompt, template = load_compaction_prompts(tester)
        anchor = extract_previous_summary(messages)
        history = render_history_for_summary(messages)
        history_tokens = estimate_tokens(history)
        prompt = build_compaction_prompt(
            anchor,
            history,
            template,
            checklist=checklist,
            facts=facts,
        )
        compaction_cfg = self.resolved_config(AgentRole.COMPACTION)
        # Giant-prompt split (project setting, off by default): a history
        # past GIANT_PROMPT_TOKENS is pre-compacted into glosses before the
        # final summary call — a multi-hundred-k prefill is a
        # prefill-and-pray call, and the gloss loop shrinks it to a
        # fraction with bounded, equally sized calls.
        giant_split = (
            self.settings.compaction_split_giant_prompt
            and history_tokens > GIANT_PROMPT_TOKENS
        )
        if giant_split:
            messages = await self._precompact_giant_history(
                task, messages, checklist=checklist, facts=facts
            )
            # The glossed working copy: re-render it for the final call —
            # the anchor (the real previous summary) stays the one
            # extracted from the ORIGINAL transcript above, since the
            # summary part is skipped by the history renderer and the
            # gloss pass must not swallow it.
            history = render_history_for_summary(messages)
            history_tokens = estimate_tokens(history)
            prompt = build_compaction_prompt(
                anchor,
                history,
                template,
                checklist=checklist,
                facts=facts,
            )
        if prompt_fits_context(prompt, system_prompt, compaction_cfg):
            try:
                return await self._run_summarizer(
                    prompt, task.id, self._task_role(task)
                )
            except Exception as e:
                if not _is_context_overflow_error(e):
                    raise
                # The chars/4 pre-flight under-shot and the gateway
                # rejected the summary request deterministically. Recover
                # without abandoning LLM summarization: retry single-shot
                # with the completion reserve clamped to what the window
                # still affords (see _overflow_retry_max_tokens); when no
                # sensible reserve fits — or the retry overflowed again —
                # fall through to the map-reduce branch below, whose
                # slices are budgeted against the same window. Any
                # remaining failure keeps the callers' existing
                # degradation semantics (mechanical floor / retry-later /
                # background latch).
                clamped = self._overflow_retry_max_tokens(
                    str(e), prompt, system_prompt, compaction_cfg
                )
                if clamped is not None:
                    self._show_event(
                        task,
                        "The summarizer request overflowed the model's "
                        f"window — retrying single-shot with the output "
                        f"reserve clamped to {clamped} tokens…",
                    )
                    try:
                        return await self._run_summarizer(
                            prompt,
                            task.id,
                            self._task_role(task),
                            max_tokens=clamped,
                        )
                    except Exception as retry_error:
                        if not _is_context_overflow_error(retry_error):
                            raise
        window_budget = slice_budget_tokens(
            compaction_cfg,
            anchor,
            checklist,
            system_prompt=system_prompt,
            template=template,
            facts=facts,
        )
        budget = window_budget
        if budget > compaction_cfg.max_context_tokens:
            raise _ChunkingImpossible(
                f"the {compaction_cfg.max_context_tokens}-token window is "
                f"smaller than one minimal {budget}-token slice"
            )
        slices = chunk_history_for_summary(messages, budget)
        if not slices:
            raise _ChunkingImpossible("no summarizable slices")
        self._show_event(
            task,
            f"History too large for one summarizer call — map-reduce "
            f"over {len(slices)} slice(s)…",
        )
        partials: list[str] = []
        for chunk in slices:
            running = "\n\n".join(partials) if partials else anchor
            partials.append(
                await self._run_summarizer(
                    build_compaction_prompt(
                        running, chunk, template, checklist=checklist, facts=facts
                    ),
                    task.id,
                    self._task_role(task),
                )
            )
        return await self._reduce_partials(
            partials,
            template,
            checklist,
            facts=facts,
            task_id=task.id,
            role=self._task_role(task),
        )

    async def _precompact_giant_history(
        self,
        task: Task,
        messages: list[dict[str, Any]],
        *,
        checklist: str | None,
        facts: str | None,
    ) -> list[dict[str, Any]]:
        """Reduce a giant history's WORKING COPY to under GIANT_PROMPT_TOKENS
        with independent glosses, before the final summary call.

        Each pass: the original user prompts (split_original_prompts) are
        set aside verbatim — they are never glossed; the rest is rendered,
        chunked at conversation boundaries (chunk_history_for_summary, even
        split capped by the gloss-fitting window budget) and each chunk is
        compressed by its own streaming summarizer call on the precompact
        system prompt (no anchor, checklist/facts withheld — they belong to
        the final call). The glosses replace the chunks in a fresh synthetic
        transcript (preserved prompts + PRECOMPACT_GLOSS_PREFIX requests)
        and the pass repeats while the copy stays over the threshold.

        Depth-capped (_MAX_PRECOMPACT_DEPTH); past the cap — or when
        nothing glossable remains — the mechanical floor
        (trim_precompacted_messages) keeps the original prompts verbatim
        and as many of the last glosses as fit. Every call's usage rides
        _record_session_usage under the COMPACTION role (see
        _run_summarizer); any failure propagates to _compact_transcript —
        compaction must not kill the run."""
        compaction_cfg = self.resolved_config(AgentRole.COMPACTION)
        role = self._task_role(task)
        precompact_system = load_precompact_prompt(self.project_root)
        # A gloss may legitimately take up to ~40% of its slice's volume,
        # so the slice budget is the window budget shrunk to 2/3 — input
        # plus a 40% output then still fits the window.
        budget_cap = max(
            slice_budget_tokens(
                compaction_cfg, system_prompt=precompact_system, template=""
            )
            * 2
            // 3,
            _MIN_SLICE_BUDGET,
        )
        announced = False
        depth = 0
        while True:
            preserved, rest = split_original_prompts(messages)
            preserved_tokens = estimate_tokens(render_history_for_summary(preserved))
            rest_tokens = estimate_tokens(render_history_for_summary(rest))
            total = preserved_tokens + rest_tokens
            if total <= GIANT_PROMPT_TOKENS:
                return messages
            if depth >= _MAX_PRECOMPACT_DEPTH or rest_tokens <= 0:
                return trim_precompacted_messages(messages, GIANT_PROMPT_TOKENS)
            if not announced:
                announced = True
                self._show_event(
                    task,
                    f"Summarizer prompt is huge (≈{total} tokens) — "
                    f"pre-compacting the history into glosses "
                    f"(original prompt(s) kept verbatim)…",
                )
            depth += 1
            budget = min(even_slice_budget(rest_tokens), budget_cap)
            slices = chunk_history_for_summary(rest, budget)
            if not slices:
                return trim_precompacted_messages(messages, GIANT_PROMPT_TOKENS)
            glosses = [
                await self._run_summarizer(
                    build_precompact_prompt(slice_text),
                    task.id,
                    role,
                    system_prompt=precompact_system,
                )
                for slice_text in slices
            ]
            messages = preserved + gloss_messages(glosses)

    def _auto_eviction_ids(self, task: Task) -> set[str]:
        """The tool-call ids the AUTOMATIC clearing (tool result clearing,
        drcode.eviction's age criterion) would collapse right now: results
        older than AUTO_EVICTION_MIN_AGE_TURNS model exchanges, minus the
        last AUTO_EVICTION_KEEP_RECENT live results. Pure and cheap — one
        scan of the serialized transcript, no mutation."""
        return auto_evictable_ids(task.messages)

    def _auto_eviction_due(self, task: Task) -> bool:
        """Whether the auto-evictable old tool results are worth pausing a
        LIVE run for: their ≈size (chars/4) reached
        AUTO_EVICTION_PAUSE_FRACTION-th of the serving role's window.

        Gated by the `auto_context_unloading` project setting (default
        off): with the auto layer disabled this is always False and the
        mid-run pause fires only on the agent's marks (_eviction_due).

        Between turns the pass fires on any auto-evictable result at all
        (see _maybe_evict_marked); mid-run it must earn the pause — the
        auto-evictable volume renews itself every turn once past the age
        horizon, and a pause/resume per turn would be churn."""
        if not self.settings.auto_context_unloading:
            return False
        ids = self._auto_eviction_ids(task)
        if not ids:
            return False
        window = self.resolved_config(self._task_role(task)).max_context_tokens
        if window <= 0:
            return False
        return (
            marked_tokens(task.messages, ids) * AUTO_EVICTION_PAUSE_FRACTION >= window
        )

    def _stale_thinking_tokens(self, task: Task) -> int:
        """≈ tokens (chars/4) of the dev transcript's thinking parts
        OUTSIDE the freshness window (the `thinking_keep_recent_turns`
        project setting) — the sliding-window strip's threshold input. 0
        when the setting disables the strip (0) or nothing is stale."""
        keep = self.settings.thinking_keep_recent_turns
        if keep <= 0:
            return 0
        return stale_thinking_tokens(task.messages, keep_recent_turns=keep)

    def _stale_thinking_due(self, task: Task) -> bool:
        """Whether stale thinking (the sliding-window strip's selection)
        has piled up enough to be worth its OWN batch strip (its own
        prompt-cache invalidation): its ≈volume (chars/4) reached 2/3
        (66.6%) of the serving role's window (THINKING_PAUSE_FRACTION as
        the shared gate's divisor). Below the threshold the strip still
        rides every eviction batch that fires anyway — there the
        invalidation is already paid for."""
        tokens = self._stale_thinking_tokens(task)
        if tokens <= 0:
            return False
        window = self.resolved_config(self._task_role(task)).max_context_tokens
        if window <= 0:
            return False
        return tokens * THINKING_PAUSE_FRACTION >= window

    def _eviction_due(self, task: Task) -> bool:
        """Whether the agent-marked tool results have piled up enough to be
        worth one batch eviction: their ≈size (chars/4, the same estimate
        every other gate uses) reached a third of the serving role's
        context window (see drcode.eviction). False when nothing is marked
        or the window is unknown — the marks then just ride along until a
        compaction takes them.

        The gated quantity is a SUBSET of the transcript (the marked tool
        results), and the API's usage counters are aggregate per-request
        figures — no exact per-part token count exists, so unlike the fill
        gates this one cannot prefer a usage reading: the chars/4
        estimate is the deliberate choice here, not a stopgap."""
        if not task.marked_unneeded:
            return False
        window = self.resolved_config(self._task_role(task)).max_context_tokens
        if window <= 0:
            return False
        pending = marked_tokens(task.messages, task.marked_unneeded)
        return pending * EVICTION_WINDOW_FRACTION >= window

    def _maybe_evict_marked(self, task: Task, force: bool = False) -> int:
        """Batch eviction of the agent-marked tool results (the deferred
        half of the mark_unneeded tool) PLUS the automatic tool result
        clearing (the age criterion, `auto_evictable_ids`) PLUS the
        sliding-window thinking strip (`thinking_keep_recent_turns`):
        collapse ALL selected tool-return contents into short stubs and
        drop ALL stale thinking parts in ONE pass (one prompt-cache
        invalidation per batch, never per mark or per exchange). The
        tool-call/tool-return pairs survive; the stub names the tool and
        its arguments so the model can re-run it. Marked ids are pruned
        (stubbed ones and stale ones left over from a full compaction that
        rewrote the history around them); the automatic ids need no
        bookkeeping — the criterion recomputes from the transcript, whose
        collapsed contents are stubs it never selects again; the thinking
        window recomputes the same way (stripped parts cannot be selected
        again, the freshest `keep_recent_turns` thinking-bearing exchanges
        stay verbatim).

        Without ``force`` the pass fires when (a) the pending marks'
        ≈size (chars/4) reached a third of the serving role's window (the
        marks batch gate: below it the marks ride along cheaply), or (b)
        ANY auto-evictable old result exists and the `auto_context_unloading`
        project setting is on — between turns the automatic clearing is
        unconditional once opted in (the lightest-touch compaction: stubs
        cost nothing, fresh results stay verbatim behind the
        AUTO_EVICTION_KEEP_RECENT anchor; the per-batch cache
        invalidation is the accepted tradeoff, exactly as in Claude
        Code), or (c) the stale thinking's ≈volume reached 2/3 of the
        window — a standalone strip must earn its own invalidation. Below (c) the stale thinking STILL
        rides every batch that fires for (a)/(b)/force: there the
        invalidation is already paid for. With all the gates quiet the
        pass does not fire. ``force=True`` is the PRE-COMPACTION eviction
        from _maybe_compact: before the summarizer runs, every mark is
        honored, every old result collapsed and every stale thinking
        dropped — the unloading alone may spare the summarizer (when the
        post-eviction fill dropped below the hysteresis floor, see
        _eviction_spare_or_due), and a still-needed summarizer works on
        the lightened history either way.

        The collapsed/stripped ≈size is deposited as an eviction credit
        (`_evicted_ctx_tokens`): every fill reading the dev-transcript
        gates take afterwards predates the eviction, so it is corrected by
        the credit until the next real usage reading lands.

        Called only between turns (from _maybe_compact and the mid-run
        pause path), so the history is never mutated mid-stream. Returns
        the ≈number of tokens the pass collapsed/stripped (0 = nothing)."""
        marked_ids = set(task.marked_unneeded)
        auto_ids = self._auto_eviction_ids(task)
        thinking_tokens = self._stale_thinking_tokens(task)
        ids = marked_ids | auto_ids
        if not ids and thinking_tokens <= 0:
            return 0
        role = self._task_role(task)
        window = self.resolved_config(role).max_context_tokens
        # The standalone thinking-strip gate (see _stale_thinking_due).
        thinking_due = (
            thinking_tokens > 0
            and window > 0
            and thinking_tokens * THINKING_PAUSE_FRACTION >= window
        )
        if not (
            force
            or thinking_due
            or (bool(marked_ids) and self._eviction_due(task))
            # The automatic clearing branch (the unconditional between-turns
            # pass) — gated by the `auto_context_unloading` project setting
            # (default off). The `force` branch above is NOT gated: the
            # pre-compaction eviction still collapses everything selectable,
            # whatever the flag says.
            or (self.settings.auto_context_unloading and auto_ids)
        ):
            return 0
        pending = marked_tokens(task.messages, ids)
        result = evict_marked(task.messages, ids)
        task.messages = result.new_messages
        evicted_set = set(result.evicted)
        task.marked_unneeded = [
            mark
            for mark in task.marked_unneeded
            if mark not in evicted_set and mark not in set(result.missing)
        ]
        # The thinking strip rides the SAME batch pass whenever anything is
        # stale outside the freshness window — one invalidation covers both
        # halves (the gate above only decides whether a batch fires at all;
        # once it does, the strip is free).
        stripped_tokens = 0
        if thinking_tokens > 0:
            task.messages, stripped_tokens = strip_stale_thinking(
                task.messages,
                keep_recent_turns=self.settings.thinking_keep_recent_turns,
            )
        task.touch()
        self.manager.storage.save(task)
        # The live token reading belongs to the pre-eviction transcript;
        # drop it until the next model request reports real usage, and
        # credit the collapsed ≈size so the next fill measurements (which
        # all predate the eviction) do not over-report.
        self._live_ctx_tokens.pop(task.id, None)
        self._evicted_ctx_tokens[task.id] = (
            self._evicted_ctx_tokens.get(task.id, 0) + pending + stripped_tokens
        )
        marked_evicted = len(evicted_set & marked_ids)
        auto_evicted = len(evicted_set) - marked_evicted
        if marked_evicted and auto_evicted:
            head = (
                f"collapsed {marked_evicted} marked and {auto_evicted} old "
                "tool result(s)"
            )
        elif auto_evicted:
            head = f"auto-cleared {auto_evicted} old tool result(s)"
        elif marked_evicted:
            head = f"collapsed {marked_evicted} marked tool result(s)"
        else:
            head = ""
        if stripped_tokens and head:
            head = f"{head} and stripped stale thinking (≈{stripped_tokens} tokens)"
        elif stripped_tokens:
            head = f"stripped stale thinking (≈{stripped_tokens} tokens)"
        total = pending + stripped_tokens
        if evicted_set:
            tail = " — re-run a tool if you need its result again."
        else:
            tail = ""
        self._show_event(
            task,
            f"Context unloading: {head} "
            f"(≈{total} tokens of a {window}-token window)"
            f"{tail}",
        )
        if self.viewed_id == task.id:
            self.view_task(task.id)
        return total

    def _apply_eviction_credit(self, task_id: str, tokens: int | None) -> int | None:
        """A fill reading corrected by the batch-eviction credit (≈0 when
        the correction empties it): every reading available after an
        eviction — the live one from the run in flight and the persisted
        usage in the transcript alike — was taken BEFORE the marked
        contents were collapsed, so it over-reports by exactly what the
        eviction dropped. DEV-transcript gates only: the tester/resolver
        rounds never evict, their gates must not see a dev credit."""
        credit = self._evicted_ctx_tokens.get(task_id, 0)
        if not credit or not tokens:
            return tokens
        return max(tokens - credit, 0) or None

    def _pre_run_fill_tokens(self, task: Task) -> int | None:
        """Exact context fill (tokens) of the dev transcript BEFORE a
        run's first turn — the measurement input of the two pre-run gates
        (`_maybe_compact_after_idle`, and the model-switch housekeeping
        via `_force_pre_run_compaction`).

        Prefers the live usage reading of the task's LAST run
        (`_live_ctx_tokens`, the status-bar counter that survives the run
        end): on an interrupted attempt the trailing response it measured
        can be sanitized away from the persisted transcript, whose own
        last-response usage then lags behind that reading. Falls back to
        the persisted transcript's last-response usage
        (`last_context_tokens`) — after a drcode restart no live reading
        exists. BOTH are exact API figures (input + output of the last
        model request); the chars/4 estimate is not involved here.
        Corrected by the batch-eviction credit like every other
        dev-transcript reading."""
        live = self._live_ctx_tokens.get(task.id)
        return self._apply_eviction_credit(
            task.id,
            live if live else last_context_tokens(task.messages),
        )

    def _compaction_gate_open(self, task: Task) -> bool:
        """Whether the THRESHOLD-level dev/research transcript gate may
        fire (the HARD-LIMIT level bypasses the latch by design — growth
        past the hard limit is never allowed). False under a permanent
        latch — a persistent summarizer error (4xx, anything unknown),
        the consecutive-transient-failures cap, the no-op guard, the
        livelock stop — and under a TRANSIENT latch whose re-arm
        cooldown is still counting down. The permanent latch clears only
        on a successful compaction (`_note_compaction_success`); the
        transient one re-arms itself after COMPACTION_RETRY_COOLDOWN_TURNS
        gate ticks (`_compaction_cooldown_tick`)."""
        if task.id in self._compaction_failed:
            return False
        return task.id not in self._compaction_transient_cooldown

    def _note_compaction_failure(self, task: Task, error: BaseException) -> bool:
        """Latch a summarizer failure of the dev/research transcript
        gate, classified: a TRANSIENT error (transport / 408 / 429 /
        5xx) arms the cooldown re-arm, everything else latches the gate
        off for the session as before. Returns True when the failure was
        classified transient (the cooldown was armed)."""
        if not _is_transient_compaction_error(error):
            self._compaction_failed.add(task.id)
            return False
        return self._arm_transient_cooldown(task)

    def _arm_transient_cooldown(self, task: Task) -> bool:
        """Arm (or re-arm) the transient-failure cooldown of the
        dev/research gate. After COMPACTION_TRANSIENT_MAX_STREAK
        consecutive transient failures without an intervening success
        the latch becomes permanent instead (the anti-DDOS cap: a
        flapping summarizer provider must not be probed on every
        cooldown expiry) with a diagnostic service event. Returns True
        when the cooldown was armed."""
        streak = self._compaction_transient_streak.get(task.id, 0) + 1
        if streak >= COMPACTION_TRANSIENT_MAX_STREAK:
            self._compaction_transient_streak.pop(task.id, None)
            self._compaction_transient_cooldown.pop(task.id, None)
            self._compaction_failed.add(task.id)
            self._show_event(
                task,
                f"compaction failed {streak} times in a row (transient "
                "errors) — threshold compaction stays off for the session.",
            )
            return False
        self._compaction_transient_streak[task.id] = streak
        self._compaction_transient_cooldown[task.id] = COMPACTION_RETRY_COOLDOWN_TURNS
        return True

    def _note_compaction_success(self, task: Task) -> None:
        """A compaction landed: clear every latch/bookkeeping of the
        dev/research gate (permanent latch, transient cooldown, the
        consecutive-failure streak — a success proves the summarizer
        healthy again)."""
        self._compaction_failed.discard(task.id)
        self._compaction_transient_cooldown.pop(task.id, None)
        self._compaction_transient_streak.pop(task.id, None)

    def _compaction_cooldown_tick(self, task: Task) -> None:
        """One gate tick of the transient-compaction cooldown: the
        mid-run gate runs it on every tools node, the turn-boundary
        `_maybe_compact` on every turn boundary. Decrements the
        remaining counter; at zero the gate re-arms (the next threshold
        breach retries the summarizer) with a service event — the event
        fires exactly once per cooldown cycle, so it never spams."""
        remaining = self._compaction_transient_cooldown.get(task.id)
        if not remaining:
            return
        remaining -= 1
        if remaining > 0:
            self._compaction_transient_cooldown[task.id] = remaining
            return
        self._compaction_transient_cooldown.pop(task.id, None)
        self._show_event(
            task,
            "compaction re-armed after cooldown — the summarizer will be "
            "retried when the fill next crosses the threshold.",
        )

    async def _maybe_compact(self, task: Task) -> None:
        """Context compaction gate, called between agent turns (a turn
        boundary is the only safe point: the transcript never ends with
        unanswered tool calls there).

        When the context fill reaches the configured threshold (percent of
        max_context_tokens), the main agent's work is paused and the
        transcript is compacted: a tool-less summarizer agent rewrites it
        into a structured summary (anchored to the previous one, if any) —
        single-shot when it fits the compaction model's window, else a
        chunked map-reduce — or, when the summarizer itself cannot be run
        (the gateway rejects the summary request with a deterministic
        context-overflow error), the transcript is trimmed mechanically
        without any LLM call. Either
        way the transcript is replaced by the original user prompt(s) plus
        the summary/note, so compaction always terminates with a history
        that fits the serving model's context. When the transcript is
        ALREADY only the original prompt(s) plus a previous summary (the
        last compaction landed at/above the gate's level — nothing left to
        summarize), the gate disarms itself for the task at the threshold
        level (`_compaction_failed`; at the hard limit `_hard_limit_exhausted`)
        instead of looping pause→resume over a guaranteed no-op. A compaction failure is
        never fatal: it is logged into the service events and the run
        continues with the uncompressed history — except at the hard-limit
        level, where a failed summarizer escalates to the mechanical trim
        (growth past the hard limit must never be allowed). When even
        successful compactions cannot bring the fill under the gate's level
        (the cap below the transcript's irreducible floor, or every turn's
        growth re-crossing the threshold), `_livelock_stop` bounds the
        pause→compact→resume cycle: after the level's limit of consecutive
        compactions with no durable landing under it in between (see
        _threshold_observation), the gate disables itself
        for the task with a diagnostic event and the run continues (at the
        hard limit the next request dies with the deterministic context
        overflow).

        The gate also owns the selective-eviction gates (drcode.eviction):
        at entry the batch gate collapses the agent-marked tool results
        when they reached a third of the window, and the AUTOMATIC tool
        result clearing whenever any old-enough result exists (the age
        criterion, fresh results anchored); when the threshold measurement
        then comes out OVER the threshold, a forced eviction of everything
        still selectable (remaining marks AND remaining old results) runs
        BEFORE the summarizer is considered — the fill is re-measured with
        the eviction credit applied, and the unloading spares the
        summarizer only when it freed ENOUGH: the post-eviction fill must
        drop below the hysteresis floor (the threshold minus
        _EVICTION_SPARE_MARGIN_PCT points of the window). A fill between
        the floor and the threshold compacts right away, on the already
        lightened history — the forced pass costs its own prompt-cache
        invalidation, so a mere dip under the threshold (re-crossed within
        a few turns) would cost more than the summarizer call it spares.
        """
        # A turn boundary is one of the two tick sources of the
        # transient-compaction cooldown (the mid-run gate is the other):
        # count one down, re-arm the gate at zero.
        self._compaction_cooldown_tick(task)
        self._maybe_evict_marked(task)
        # Background compaction (project setting `background_compaction`):
        # land a ready summary, clean a stale mark, maybe start a new
        # preparatory summarization — all at this turn boundary, BEFORE
        # the threshold gate measures the fill (a landing drops the fill
        # massively; the gate then sees the post-stitch transcript).
        self._background_compaction_tick(task)
        tokens = self._compaction_due(task)
        if tokens is not None and (
            task.marked_unneeded or self._auto_eviction_ids(task)
        ):
            # Pre-compaction eviction: honor every remaining mark and
            # collapse every remaining old result before the summarizer
            # is even considered, then re-measure. The forced pass costs
            # its own prompt-cache invalidation, so it may cancel the
            # summarizer only when it freed ENOUGH (the hysteresis floor,
            # _EVICTION_SPARE_MARGIN_PCT): a fill that merely dipped under
            # the threshold re-crosses it within a few turns, and the
            # evict→re-cross→evict cycle would repeat — each pass
            # re-reading most of the window at uncached-input price to
            # spare a few percent of carried tokens. A fill at or above
            # the floor compacts right away, on the lightened history.
            self._maybe_evict_marked(task, force=True)
            # The re-measure IS the hysteresis decision: the credit-
            # corrected post-eviction fill either sits at/above the floor
            # (returned — compact right away on the lightened history) or
            # dropped below it (None — the unloading alone did the job,
            # the summarizer is spared).
            tokens = self._eviction_spare_or_due(task)
        hard = self._hard_limit_due(task)
        # An under-threshold observation credits progress toward the
        # progress-gated reset of the threshold-livelock counter; an
        # over-threshold one breaks the streak (a single under-threshold
        # observation proves nothing — see _threshold_observation).
        self._threshold_observation(task, tokens, self._threshold_compactions)
        if tokens is not None and (
            task.id in self._background_compactions and not hard
        ):
            # A background summary is maturing (or is ready to land at the
            # next stitch point): the ordinary THRESHOLD compaction is
            # suppressed — it would burn the very summarizer call the
            # background one is already paying for. The HARD-LIMIT level
            # deliberately stays active: it is the crash-guard (the fill
            # is at the deterministic overflow line), not an ordinary
            # compaction — a background summary may not ripen before the
            # window is gone.
            return
        if tokens is None:
            return
        if not hard:
            # A reading under the hard limit: the previous compaction (if
            # any) landed — the consecutive hard-compaction counter of the
            # livelock guard starts over.
            self._hard_limit_compactions.pop(task.id, None)
        role_config = self.resolved_config(self._task_role(task))
        pct = round(tokens * 100 / role_config.max_context_tokens)
        _, rest = split_original_prompts(task.messages)
        if not any(not is_summary_message(m) for m in rest):
            # Nothing to summarize (only the original prompt(s), possibly
            # plus a previous summary): compacting again would be a no-op.
            # Disarm the threshold-level mid-run gate too (mirrors
            # _maybe_compact_tester_round): resuming the run as-is would
            # hit the gate again and loop pause→resume with one model
            # request per cycle and no progress — the gate stays off until
            # a later compaction succeeds (which also re-arms it).
            self._compaction_failed.add(task.id)
            if hard:
                # At the hard-limit level this no-op must also stop the
                # gate from firing again: the mechanical floor keeps the
                # original prompts verbatim, so nothing can shrink this
                # transcript and pause→resume would loop forever.
                self._hard_limit_exhausted.add(task.id)
            return
        if self._livelock_stop(
            task,
            self._hard_limit_compactions if hard else self._threshold_compactions,
            self._hard_limit_exhausted,
            self._compaction_failed,
            self._task_role(task),
            pct,
            "history",
            hard=hard,
        ):
            return
        self._show_event(
            task,
            f"Context fill {pct}% — pausing the agent and compacting history…",
        )
        # The threshold/hard-limit compaction rewrites the whole history:
        # whatever a background summarizer was building off the old anchor
        # is stale the moment it lands — discard it (cancel the worker,
        # drop the held mark) before the replacement is written.
        self._invalidate_background_compaction(
            task,
            "an ordinary compaction took over"
            if not hard
            else "the fill reached the hard limit",
        )
        old_messages = task.messages
        transient_failure = False
        try:
            compacted = await self._compact_transcript(
                old_messages,
                summary_role=self._task_role(task),
                task=task,
                what="history",
                checklist=(
                    render_todos(task.todos)
                    if task.kind is TaskKind.FEATURE and task.todos
                    else None
                ),
                hard=hard,
            )
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 - compaction must not kill the run
            transient_failure = _is_transient_compaction_error(e)
            if not hard:
                self._note_compaction_failure(task, e)
                self._show_event(
                    task,
                    f"compaction failed: {type(e).__name__}: {e}"
                    + (" — will retry after a cooldown." if transient_failure else ""),
                )
                return
            # Hard-limit escalation: the run must not continue
            # uncompressed past the hard limit — trim mechanically.
            self._show_event(
                task,
                f"compaction failed ({type(e).__name__}: {e}) with the fill "
                "at the hard limit — trimming mechanically instead.",
            )
            new_messages, event = self._mechanical_compact(
                task, old_messages, self._task_role(task), "history"
            )
            llm_failed = True
            mechanical = True
        else:
            new_messages, event, llm_failed, mechanical = compacted
        if llm_failed:
            if transient_failure or self._last_compaction_llm_transient:
                # A TRANSIENT summarizer failure: the cooldown is already
                # armed (`_note_compaction_failure` in the except above, or
                # the hard-level escalation caught the error inside
                # `_compact_transcript` — see
                # `_last_compaction_llm_transient`). The mechanical trim (at
                # the hard limit) still landed, so only the cooldown
                # applies: the threshold gate re-arms instead of staying
                # off for the session.
                self._arm_transient_cooldown(task)
            else:
                self._compaction_failed.add(task.id)
            self._hard_limit_exhausted.discard(task.id)
        else:
            self._note_compaction_success(task)
            self._hard_limit_exhausted.discard(task.id)
        if hard and self._messages_estimate(new_messages) >= self._messages_estimate(
            task.messages
        ):
            # The hard-level compaction could not shrink the transcript
            # (only the verbatim original prompts are left): disable the
            # hard-level gate bypass for this task — firing it again would
            # loop pause→resume with no effect.
            self._hard_limit_exhausted.add(task.id)
        self._archive_transcript_replacement(
            task,
            old_messages,
            new_messages,
            hard=hard,
            mechanical=mechanical,
        )
        task.messages = new_messages
        task.touch()
        self.manager.storage.save(task)
        # The live token reading is stale now (it belongs to the old
        # transcript); drop it so the counter falls back to the compacted
        # transcript until the next model request reports real usage. The
        # eviction credit goes with it: the summary was built from the
        # already-lightened history, the old correction no longer applies.
        self._live_ctx_tokens.pop(task.id, None)
        self._evicted_ctx_tokens.pop(task.id, None)
        self._show_event(task, event)
        if self.viewed_id == task.id:
            self.view_task(task.id)

    # -- background compaction (the OpenCode v2 pattern) ----------------------

    def _background_compaction_tick(self, task: Task) -> None:
        """The background-compaction bookkeeping of one turn boundary:
        land a ready summary, clean a stale held mark, maybe start a new
        preparatory summarization. Called from `_maybe_compact` BEFORE the
        threshold gate measures the fill — a landing rewrites the
        transcript, and the gate must see the post-stitch state."""
        self._stitch_ready_background(task)
        self._cleanup_stale_mark(task)
        self._maybe_start_background_compaction(task)

    def _maybe_start_background_compaction(self, task: Task) -> None:
        """Start a background summarization of the dev transcript when
        EVERY condition holds: the setting is on, the resolved COMPACTION
        model differs from the model serving this task (same model = the
        summarizer call would contend with the run itself for nothing —
        the feature stays off, announced once per task), no attempt is in
        flight or latched failed, the fill is inside the trigger band
        (above the trigger point, below the threshold — the threshold is
        the regular gate's territory) and there is something to summarize.

        The launch parks a held-summary mark in the transcript (fixing the
        point up to which the history is handed to the summarizer) and
        spawns the summarizer as a plain asyncio task — it occupies NO
        development slot, touches neither `_agent_runs` nor the run
        generations, and its model request goes through the provider's
        throttling pool like every other call."""
        if not self.settings.background_compaction:
            return
        if task.id in self._background_compactions:
            return
        role = self._task_role(task)
        serve_key = self.resolved_model_key(role)
        comp_key = self.resolved_model_key(AgentRole.COMPACTION)
        if not serve_key or not comp_key:
            return
        if comp_key == serve_key:
            self._show_event_once(
                task,
                "Background compaction is on but inactive: the compaction "
                "model equals this task's model — the ordinary threshold "
                "compaction stays in charge.",
            )
            return
        if task.id in self._background_compaction_failed:
            return
        config = self.resolved_config(role)
        window = config.max_context_tokens
        if window <= 0:
            return
        threshold_pct = min(max(config.compaction_threshold, 1), 100)
        tokens = self._apply_eviction_credit(
            task.id,
            self._fill_tokens(self._live_ctx_tokens.get(task.id), task.messages, role),
        )
        if not tokens:
            return
        threshold_tokens = window * threshold_pct // 100
        trigger_tokens = (
            window * max(threshold_pct - _BACKGROUND_TRIGGER_MARGIN_PCT, 1) // 100
        )
        if tokens >= threshold_tokens:
            # The threshold gate's territory this turn.
            return
        if tokens < trigger_tokens:
            # Below the trigger band: a past failure latch re-arms here —
            # the fill demonstrably dropped (a compaction or a landing
            # happened), so a later band entry may try again.
            self._background_compaction_failed.discard(task.id)
            return
        _, rest = split_original_prompts(task.messages)
        if not any(not is_summary_message(m) for m in rest):
            return
        if find_background_mark(task.messages) is not None:
            return
        mark_text = background_compaction_mark()
        from pydantic_ai.messages import ModelRequest, UserPromptPart

        task.messages = task.messages + serialize_messages(
            [ModelRequest(parts=[UserPromptPart(content=mark_text)])]
        )
        # The summarizer works on everything up to the mark (the mark part
        # itself is machinery and never rendered into the summary prompt).
        # The list holds the live message dicts; a mid-flight eviction
        # collapsing their contents only lightens what the summarizer
        # renders — never corrupts it.
        prefix = task.messages[:-1]
        state = BackgroundCompaction()
        self._background_compactions[task.id] = state
        job = asyncio.create_task(
            self._run_background_compaction(task.id, role, prefix, state),
            name=f"background-compaction-{task.id}",
        )
        state.handle = job
        # Strong reference: a bare create_task result can be
        # garbage-collected mid-flight.
        self._background_compaction_jobs.add(job)
        job.add_done_callback(self._background_compaction_jobs.discard)
        task.touch()
        self.manager.storage.save(task)
        pct = round(tokens * 100 / window)
        self._show_event(
            task,
            f"Context fill {pct}% — preparing a background summary; the run continues.",
        )

    async def _run_background_compaction(
        self,
        task_id: str,
        role: AgentRole,
        prefix: list[dict[str, Any]],
        state: BackgroundCompaction,
    ) -> None:
        """The background summarizer worker: one `_summarize_history` call
        (single-shot or map-reduce — the same funnel the blocking gate
        uses, usage recorded under the COMPACTION role, throttled by the
        provider pool) over the history up to the held mark.

        Failure is never fatal: the held mark is dropped, the attempt is
        latched until the fill drops back under the trigger point, and the
        ordinary threshold compaction stays in charge. Success with a LIVE
        run only records readiness — the stitch waits for the next turn
        boundary; without a live run the stitch lands immediately."""
        try:
            task = self.manager.get(task_id)
        except KeyError:
            self._background_compactions.pop(task_id, None)
            return
        try:
            summary = await self._summarize_history(
                task,
                prefix,
                checklist=(
                    render_todos(task.todos)
                    if task.kind is TaskKind.FEATURE and task.todos
                    else None
                ),
            )
        except asyncio.CancelledError:
            # Invalidated (model switch / a real compaction took over) or
            # app shutdown: the invalidation path popped the state and
            # dropped the mark already — never re-add anything here.
            if self._background_compactions.get(task_id) is state:
                self._background_compactions.pop(task_id, None)
            raise
        except Exception as e:  # noqa: BLE001 - a background failure degrades
            if self._background_compactions.get(task_id) is state:
                self._background_compactions.pop(task_id, None)
                self._background_compaction_failed.add(task_id)
                try:
                    failed = self.manager.get(task_id)
                except KeyError:
                    failed = None
                if failed is not None:
                    self._discard_held_mark(
                        failed,
                        f"Background summarization failed "
                        f"({type(e).__name__}: {e}) — the held mark was "
                        "dropped; the ordinary compaction stays in charge.",
                    )
            return
        if self._background_compactions.get(task_id) is not state:
            # Invalidated while the call was in flight: the summary is
            # stale (its anchor moved) — discard silently, the
            # invalidation already announced itself.
            return
        if task_id in self._agent_runs:
            state.ready = summary
            self._show_event(
                task,
                "Background summary ready — it replaces the older history "
                "at the next turn boundary.",
            )
            return
        self._background_compactions.pop(task_id, None)
        self._apply_background_summary(task, summary)

    def _stitch_ready_background(self, task: Task) -> None:
        """Land a READY background summary — called at the turn boundary,
        the only point where rewriting the dev transcript cannot interleave
        with a live run's own persist syncs."""
        state = self._background_compactions.get(task.id)
        if state is None or state.ready is None:
            return
        self._background_compactions.pop(task.id, None)
        self._apply_background_summary(task, state.ready)

    def _finish_background_compaction(self, task: Task) -> None:
        """Land a READY background summary when a run ends without another
        turn boundary (the run loop breaks before the gate ticks again).
        An IN-FLIGHT one is left alone: the worker stitches on completion —
        the transcript is stable once the run is over."""
        state = self._background_compactions.get(task.id)
        if state is None or state.ready is None or task.id in self._agent_runs:
            return
        self._background_compactions.pop(task.id, None)
        self._apply_background_summary(task, state.ready)

    def _apply_background_summary(self, task: Task, summary: str) -> bool:
        """The stitch: [original prompts verbatim + summary] + EVERYTHING
        after the held mark becomes the new transcript — the same shape a
        blocking compaction produces (anchored previous-summary chain,
        original prompts preserved inside the summary), with the newer
        messages kept verbatim behind it. The call/return pairs are never
        separated (the cut is a turn boundary by construction) and
        `sanitized_messages` keeps the concatenation API-valid. Returns
        False when the mark is no longer in the transcript (defensive —
        invalidation pops the held state first)."""
        split = split_at_background_mark(task.messages)
        if split is None:
            return False
        before, after = split
        old_messages = task.messages
        new_messages = sanitized_messages(compacted_messages(before, summary) + after)
        self._archive_transcript_replacement(
            task,
            old_messages,
            new_messages,
            hard=False,
            mechanical=False,
            level="background",
        )
        task.messages = new_messages
        task.touch()
        self.manager.storage.save(task)
        # The live token reading belongs to the pre-stitch transcript; drop
        # it (and the eviction credit with it) exactly like a full
        # compaction does, until the next model request reports real usage.
        self._live_ctx_tokens.pop(task.id, None)
        self._evicted_ctx_tokens.pop(task.id, None)
        self._show_event(
            task,
            "Background summary landed: the history up to the held mark "
            f"was replaced (≈{self._messages_estimate(old_messages)} → "
            f"≈{self._messages_estimate(new_messages)} tokens); the newer "
            "messages are kept verbatim.",
        )
        if self.viewed_id == task.id:
            self.view_task(task.id)
        return True

    def _invalidate_background_compaction(self, task: Task, reason: str) -> None:
        """Discard the held background summary: the anchor it was built on
        moved (an ordinary compaction, the hard-limit guard, a model
        switch, a pre-run compaction) — a maturing summary is stale the
        moment that happens, and so is a ready-but-unlanded one. Cancels
        the worker, drops the held mark, announces once."""
        state = self._background_compactions.pop(task.id, None)
        if state is None:
            return
        if state.handle is not None and not state.handle.done():
            state.handle.cancel()
        self._discard_held_mark(task, f"Background summary discarded: {reason}.")

    def _cleanup_stale_mark(self, task: Task) -> None:
        """A held-summary mark with no background job behind it (drcode was
        restarted, or the worker died without a failure path): held state
        is session-only by design — drop the mark and say so once."""
        if self._background_compactions.get(task.id) is not None:
            return
        if find_background_mark(task.messages) is None:
            return
        self._discard_held_mark(
            task,
            "A held background summary was lost (restart or cancelled "
            "worker) — its mark was dropped; the ordinary compaction "
            "stays in charge.",
        )

    def _discard_held_mark(self, task: Task, reason: str) -> None:
        """Mechanically remove the held-summary mark from the transcript
        and announce `reason` (the state pop is the caller's job)."""
        if find_background_mark(task.messages) is None:
            return
        task.messages = drop_background_marks(task.messages)
        task.touch()
        self.manager.storage.save(task)
        self._show_event(task, reason)
        if self.viewed_id == task.id:
            self.view_task(task.id)

    async def _maybe_compact_after_idle(self, task: Task) -> None:
        """Pre-run forced compaction of a cold-resume transcript (project
        setting `compaction_resume_min_tokens`).

        When a task is re-activated after its previous run ended ≥
        RESUME_COMPACTION_MIN_IDLE_SECONDS ago (a retry_here fix round
        after the tester, out of awaiting-clarification, an unfinished
        resume — any path where the provider's prefix cache has long
        burned out) and the estimated context fill of its dev/research
        transcript EXCEEDS the configured token threshold, the transcript
        is force-compacted BEFORE the first turn: the cold re-read then
        happens over a compact history instead of the full one. Applied
        to both roles alike — the fill is measured against the role
        actually serving the transcript (`_task_role`) from EXACT usage
        figures (`_pre_run_fill_tokens`: the last run's live reading,
        else the persisted last-response usage — never the chars/4
        estimate).

        One-shot, deliberately NOT the mid-run gate machinery: the
        livelock counters (`_threshold_compactions` /
        `_hard_limit_compactions`) are never touched and there is no
        pause→compact→resume — the compaction runs inline before the
        first turn, and the ordinary `_maybe_compact` gate continues to
        guard the run from there. Never fatal: a summarizer failure is
        logged and the run proceeds uncompressed; a failed summarizer is
        not retried on every subsequent activation either (`_compaction_failed`
        latches the degradation into "run without pre-run compaction"
        until some later compaction succeeds).

        Fired only when EVERY condition holds — a setting below
        RESUME_COMPACTION_MIN_TOKENS, a shorter idle gap, a first-ever
        activation (no previous run to have written the transcript) or a
        fill at/below the threshold all skip the gate silently (the
        cache may still be warm — the run starts as before)."""
        threshold = self.settings.compaction_resume_min_tokens
        if threshold < RESUME_COMPACTION_MIN_TOKENS:
            return
        if task.last_run_end is None:
            # First activation: no previous run ever wrote this
            # transcript — there is nothing a compaction could warm up.
            return
        idle = (datetime.now(UTC) - task.last_run_end).total_seconds()
        if idle < RESUME_COMPACTION_MIN_IDLE_SECONDS:
            return
        if not self._compaction_gate_open(task):
            # The summarizer failed before (a persistent error, or a
            # transient one whose re-arm cooldown is still running):
            # degrade to running without the pre-run compaction instead
            # of repeating a futile (and delaying) attempt on every
            # activation.
            return
        role = self._task_role(task)
        tokens = self._pre_run_fill_tokens(task)
        if not tokens or tokens <= threshold:
            return
        _, rest = split_original_prompts(task.messages)
        if not any(not is_summary_message(m) for m in rest):
            # Only the original prompt(s) plus a previous summary are
            # left — compacting again would be a no-op.
            return
        # Honor the agent's remaining mark_unneeded marks, re-measure and
        # run the summarizer — the shared execution tail (also used by the
        # model-switch housekeeping below).
        minutes = int(idle // 60)
        await self._force_pre_run_compaction(
            task,
            role,
            threshold,
            f"Idle {minutes} min: the prompt cache has expired",
        )

    async def _force_pre_run_compaction(
        self,
        task: Task,
        role: AgentRole,
        threshold: int,
        reason: str,
    ) -> bool:
        """Force-compact the dev transcript BEFORE a run's first turn — the
        shared execution tail of the two pre-run gates (`_maybe_compact_after_idle`
        and the model-switch housekeeping, `_prepare_model_switch_transcript`).

        Honors the agent's remaining mark_unneeded marks first (one unloading
        can pull the fill back under the threshold and spare the summarizer
        entirely), re-measures with the eviction credit, announces with
        `reason` naming the trigger and runs the LLM summarizer. A
        summarizer failure latches `_compaction_failed` and degrades to an
        uncompressed run — never fatal. Returns True when the transcript
        was actually compacted."""
        _, rest = split_original_prompts(task.messages)
        if not any(not is_summary_message(m) for m in rest):
            # Only the original prompt(s) plus a previous summary are
            # left — compacting again would be a no-op.
            return False
        # The pre-run compaction rewrites the history: whatever a
        # background summarizer was building off the old anchor goes stale
        # with it — discard before the replacement is written.
        self._invalidate_background_compaction(
            task, "the transcript is compacted before the run"
        )
        self._maybe_evict_marked(task, force=True)
        tokens = self._pre_run_fill_tokens(task)
        if not tokens or tokens <= threshold:
            return False
        self._show_event(
            task,
            f"{reason} — compacting history before the run (fill ≈{tokens} tokens)…",
        )
        old_messages = task.messages
        try:
            compacted = await self._compact_transcript(
                old_messages,
                summary_role=role,
                task=task,
                what="history",
                checklist=(
                    render_todos(task.todos)
                    if task.kind is TaskKind.FEATURE and task.todos
                    else None
                ),
            )
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 - compaction must not kill the run
            transient = self._note_compaction_failure(task, e)
            self._show_event(
                task,
                f"Pre-run compaction failed: {type(e).__name__}: {e} — "
                "continuing with the uncompressed history."
                + (" Will retry after a cooldown." if transient else ""),
            )
            return False
        new_messages, event, llm_failed, mechanical = compacted
        if llm_failed:
            # `hard` defaults to False in this pre-run call, so an
            # llm_failed=True here is always the deterministic
            # context-overflow path — a permanent latch, as before.
            self._compaction_failed.add(task.id)
        else:
            self._note_compaction_success(task)
        self._archive_transcript_replacement(
            task,
            old_messages,
            new_messages,
            hard=False,
            mechanical=mechanical,
        )
        task.messages = new_messages
        task.touch()
        self.manager.storage.save(task)
        # The BEFORE figure is exact API usage (`_pre_run_fill_tokens`:
        # the last run's live reading, else the persisted last response's
        # usage); `after` is deliberately a chars/4 estimate of the
        # compacted transcript — the summarizer's output carries no usage
        # at all (a transcript of verbatim prompts + one synthetic summary
        # request), and the mechanical floor keeps the STALE responses,
        # whose usage describes the pre-compaction size. The two scales
        # are never mixed into one comparison: the event text marks the
        # estimate with "≈".
        # The credit belongs to the old transcript — the summary was built
        # from the lightened history, so drop it with the stale live
        # reading.
        self._live_ctx_tokens.pop(task.id, None)
        self._evicted_ctx_tokens.pop(task.id, None)
        after = self._messages_estimate(task.messages)
        self._show_event(
            task,
            f"{event} (pre-run compaction: ≈{tokens} → ≈{after} tokens).",
        )
        if self.viewed_id == task.id:
            self.view_task(task.id)
        return True

    async def _prepare_model_switch_transcript(
        self, task: Task, role: AgentRole
    ) -> None:
        """Housekeeping for a model change BETWEEN this task's runs —
        including a change across a drcode restart (the comparison key is
        the PERSISTED `task.last_model_key`, stamped on every run start).

        A transcript written by model A is a liability for model B: the
        biggest source of damage is A's reasoning — pydantic-ai maps a
        history ThinkingPart into each provider's native reasoning field
        only for parts that came from that provider, and otherwise wraps
        the foreign raw reasoning into the model's thinking tags
        (` thinking` … `</think>`) inside the assistant content of the new
        model's request. On every key mismatch:

        1. the previous model's thinking parts are stripped MECHANICALLY
           (no model call, `strip_thinking_parts`) — always;
        2. a sufficiently large transcript (over
           `MODEL_SWITCH_COMPACTION_MIN_TOKENS`) is additionally
           force-compacted (the summarizer drops thinking parts by
           construction and squeezes the rest) — a small one keeps its
           detail: compacting it would only lose context and burn a call;
        3. a synthetic takeover note (MODEL_SWITCH_NOTE_PREFIX) is added
           when the run will actually make a model call, so the incoming
           model knows it took the task over mid-way.

        Stamps `task.last_model_key` with the new key and saves. Never
        fatal: the compaction half degrades exactly like the idle gate."""
        new_key = self.resolved_model_key(role)
        if not new_key or task.last_model_key == new_key:
            return
        old_key = task.last_model_key
        if not old_key or not task.messages:
            # First run of the task / first run since the field existed /
            # an empty transcript: nothing to clean — just stamp the key.
            task.last_model_key = new_key
            self.manager.storage.save(task)
            return
        # A held background summary is built on the OLD model's anchor
        # chain: the switch (and the takeover housekeeping below) invalidates
        # it — a maturing or ready-but-unlanded summary is discarded with
        # its mark.
        self._invalidate_background_compaction(
            task, f"the model switched ({old_key} → {new_key})"
        )
        cleaned, removed = strip_thinking_parts(task.messages)
        if removed:
            task.messages = cleaned
        # Will this activation actually make a model call? Read BEFORE the
        # compaction below: a compaction leaves the transcript ending with
        # the synthetic summary request, and appending the takeover note to
        # a run that had nothing to do would turn it into a spurious
        # continuation turn (one wasted model call on an already-finished
        # exchange). The strip above is already applied — it matches what
        # the run will actually receive.
        will_call = bool(task.pending_input) or ends_with_open_request(task.messages)
        compacted = False
        if self._compaction_gate_open(task):
            compacted = await self._force_pre_run_compaction(
                task,
                role,
                MODEL_SWITCH_COMPACTION_MIN_TOKENS,
                f"Model switch ({old_key} → {new_key})",
            )
        note_added = False
        if will_call:
            # The run will make a model call: brief the incoming model on
            # the takeover. The note rides behind MODEL_SWITCH_NOTE_PREFIX
            # (compaction machinery — summarized away, never a user
            # prompt); as a trailing request it merges with the following
            # prompt request or completes the open interrupted attempt.
            # Notes of EARLIER switches (a run aborted right after one was
            # written) are dropped first: they name a pair of models that
            # no longer applies and would pile up in the merged request.
            from pydantic_ai.messages import ModelRequest, UserPromptPart

            task.messages = drop_model_switch_notes(task.messages)
            note = ModelRequest(
                parts=[UserPromptPart(content=model_switch_note(old_key, new_key))]
            )
            task.messages = task.messages + serialize_messages([note])
            note_added = True
        task.last_model_key = new_key
        task.touch()
        self.manager.storage.save(task)
        actions: list[str] = []
        if removed:
            actions.append(f"{removed} thinking part(s) removed")
        if compacted:
            actions.append("history compacted")
        if note_added:
            actions.append("takeover note added")
        if actions:
            self._show_event(
                task,
                f"Model-switch housekeeping: {'; '.join(actions)}.",
            )
            if not compacted and self.viewed_id == task.id:
                self.view_task(task.id)

    def stamp_run_model_key(self, task: Task, role: AgentRole) -> None:
        """Persist the factual model key THIS run starts on, per agent —
        the dialog counterpart of the dev-only stamp inside
        `_prepare_model_switch_transcript`.

        The dev transcript's key is `task.last_model_key` (already stamped
        above on the dev run path); the tester and resolver transcripts are
        separate contexts served by their own runs, so their keys live in
        `task.last_tester_model_key` / `task.last_resolver_model_key` (see
        models.py). The context dialog shows these per-agent keys ("model
        (at run)") so a later model change never rewrites what an OLD
        task's detail window reports. No transcript housekeeping here —
        the tester/resolver rounds are rebuilt from scratch every round,
        there is no cross-model resume to clean. Never fatal: a stamp
        failure degrades to a service event."""
        field = _RUN_MODEL_KEY_FIELDS.get(role)
        if field is None:
            return
        key = self.resolved_model_key(role)
        if not key or getattr(task, field) == key:
            return
        setattr(task, field, key)
        try:
            self.manager.storage.save(task)
        except (OSError, TypeError, ValueError) as e:
            self._show_event(
                task,
                f"Run model stamp failed ({type(e).__name__}: {e}) — "
                "the run itself is unaffected.",
            )

    def _archive_transcript_replacement(
        self,
        task: Task,
        old_messages: list[dict[str, Any]],
        new_messages: list[dict[str, Any]],
        *,
        hard: bool,
        mechanical: bool,
        level: str | None = None,
    ) -> None:
        """Forensic archive of ONE main-transcript compaction: the full
        pre-compaction transcript is appended as a JSON line to the task's
        append-only `<id>.transcript.archive.jsonl` (see storage.py).

        Compaction rewrites `task.messages` in place and the mechanical
        floor drops the middle of the history with no summary at all —
        after which the full chronology is unrecoverable from the task
        files. This archive is the only record; it is never read back by
        the app (the chat window, resume and the sidecar format are
        untouched) and never loaded at startup. Identical replacement (the
        estimate-based no-op guards can let a compaction produce the same
        transcript) is not recorded — the archive holds eviction acts, not
        gate firings. A write failure must never kill the compaction ("the
        run must go on"): it degrades to a service event. The tester- and
        resolver-round rewrites are deliberately NOT archived here (scoped
        out — a separate decision)."""
        if new_messages == old_messages:
            return
        record = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": level or ("hard" if hard else "threshold"),
            "compaction": "mechanical" if mechanical else "llm",
            "role": self._task_role(task).value,
            "messages": old_messages,
        }
        try:
            self.manager.storage.append_transcript_archive(task.id, record)
        except (OSError, TypeError, ValueError) as e:
            self._show_event(
                task,
                f"transcript archive write failed ({type(e).__name__}: {e}) — "
                "the compaction itself is unaffected.",
            )

    def _tester_round_facts(
        self, task: Task, round_messages: list[dict[str, Any]], verdict_issued: bool
    ) -> str:
        """Authoritative task facts for the tester-round summary anchor (the
        <task-facts> block of the summarizer prompt; the #490d5652 class).

        A mid-round compaction can land right AFTER the tester issued its
        set_verification verdict — the conversation's own last turns are
        then summarized away, and a model that derives the state from the
        summary alone has historically invented false facts: a queued fix
        reported as applied, a wrong fix-round count read as an exhausted
        cap. The counter and the verdict status here come from the task
        state and the serialized transcript, never from the conversation
        text, so the resumed round starts from the truth:
        - the fix-round counter is `task.fix_rounds` (failed fix rounds so
          far) against the project's `max_dev_rounds` cap;
        - the verdict status is read from the round transcript itself
          (tester_verdict_issued): ALREADY ISSUED — final for this round —
          or NOT issued yet, and a retry_here verdict's fix is explicitly
          marked QUEUED, not applied.
        """
        max_rounds = max(1, self.settings.max_dev_rounds)
        fix_rounds = task.fix_rounds
        cap = (
            "REACHED — a further retry_here verdict completes the task as failed"
            if fix_rounds >= max_rounds
            else "NOT reached"
        )
        verdict = tester_verdict_issued(round_messages) if verdict_issued else None
        lines = [
            (
                "TASK FACTS — authoritative task state at compaction time "
                "(recorded outside the conversation); where the conversation "
                "text seems to contradict them, the facts win. Copy the "
                "verdict status and the fix-round counter into the summary "
                "VERBATIM:"
            ),
            (
                f"- Fix-round counter (from task state, not from the "
                f"conversation): {fix_rounds} failed fix round(s) so far, cap "
                f"{max_rounds} — the fix-round cap is {cap}."
            ),
        ]
        if not verdict_issued:
            lines.append(
                "- Verification verdict in this round: NOT issued yet — "
                "issuing it (set_verification) is this round's remaining "
                "decision."
            )
        else:
            lines.append(
                "- Verification verdict in this round: ALREADY ISSUED"
                + (
                    ""
                    if verdict is None
                    else (
                        " — set_verification("
                        f"success={verdict['args'].get('success')}, "
                        f"retry_here={verdict['args'].get('retry_here')})"
                        " was called earlier in this round"
                    )
                )
                + " and its outcome is final; a second set_verification in "
                "the same round is forbidden."
            )
            if verdict is not None and (verdict["result"] or "").strip():
                lines.append(
                    f"  Tool result the verdict produced: {verdict['result'].strip()}"
                )
            if verdict is not None and verdict["args"].get("retry_here"):
                lines.append(
                    "- The verdict sent a fix request back to the developer: "
                    "the fix is QUEUED as the developer's next input and is "
                    "NOT applied yet — the developer has not run since. "
                    "Never describe a queued or planned fix as applied; it "
                    "belongs under Next Steps, not Done."
                )
        return "\n".join(lines)

    async def _maybe_compact_tester_round(
        self, task: Task, live_tokens: int | None, *, force: bool = False
    ) -> bool:
        """Compaction gate for the current testing round, called after
        run_tester paused the round at a tool boundary.

        Mirrors _maybe_compact for the tester, with one crucial difference:
        the summarizer rewrites the ROUND transcript
        (`task.tester_messages[-1]`) in place — `task.messages` (the
        developer transcript) is never touched, the two histories must not
        mix (tester rounds are persisted separately precisely so they never
        leak into the coding agent's model history). The same summarizer /
        mechanical-floor guarantees apply: when the summarizer cannot be
        run, the round is trimmed mechanically instead of looping through a
        guaranteed failure.

        With ``force=True`` the threshold gate is bypassed: the call
        recovers a round the model has ALREADY rejected with a
        deterministic context overflow (the round died on its request, so
        no tool boundary — the only point the ordinary gate fires at — was
        ever reached; the #f425b421 class). A forced pass always compacts
        at the hard-limit level (a failing summarizer escalates to the
        mechanical trim), skips the livelock bookkeeping (the CALLER bounds
        a forced recovery to a single retry) and measures the fill from the
        persisted round when no live reading exists.

        Returns True when the round was compacted: run_tester must resume
        it as a continuation turn from the compacted transcript (and drop
        the stale live token reading). Returns False when compaction was
        not possible — the threshold is not reached, there is nothing to
        summarize (a no-op), or the summarizer failed with a non-overflow
        error below the hard limit — in which case the round is resumed
        uncompressed and the caller adds the task to
        `_tester_compaction_failed`, so the mid-round gate stays off at the
        threshold level (a persistently broken summarizer must not loop
        pause→resume forever); turn-boundary compaction of the main agent
        still retries on later turns. At the hard-limit level a failed
        summarizer escalates to the mechanical trim instead of giving up
        (growth past the hard limit is never allowed) — unless even the
        mechanical floor cannot shrink the round (nothing to summarize), in
        which case the task lands in `_tester_hard_limit_exhausted` and the
        hard-level gate bypass stops firing. The `_livelock_stop` guard
        bounds the cycle itself on both levels: past the level's limit of
        consecutive compactions without a durable landing under it (hard
        limit: the cap is below the round's irreducible context floor;
        threshold: every turn's growth re-crosses the threshold — the
        counter is reset only by demonstrated progress, see
        _threshold_observation) the gate stops compacting, disables
        itself for the task (both sets) and emits a diagnostic event
        instead of burning the API budget forever. The bookkeeping uses the
        tester's own sets (`_tester_compaction_failed` /
        `_tester_hard_limit_exhausted`) and its own hard-livelock counter —
        a compaction failure or livelock of the agent's transcript must
        never disable the testing round's gate (and vice versa).
        """
        round_messages = task.tester_messages[-1] if task.tester_messages else []
        # Was the round's set_verification verdict already issued — by this
        # transcript (the call is still visible) or by an EARLIER compaction
        # of the same round (the call was summarized away, but the sticky
        # flag remembers)? Recorded before anything is rewritten; on a
        # successful compaction it seeds the resume warning (see
        # tester_compaction_resume_prompt in pipeline_tester).
        verdict_issued = (
            tester_verdict_issued(round_messages) is not None
            or task.id in self._tester_compaction_verdict
        )
        tokens = self._fill_over_threshold(
            live_tokens, round_messages, AgentRole.TESTER
        )
        if not force:
            # Under the threshold: credit progress toward the progress-gated
            # reset of the threshold-livelock counter (a single observation
            # proves nothing — see _threshold_observation); over it: break
            # the streak.
            self._threshold_observation(
                task, tokens, self._tester_threshold_compactions
            )
            if tokens is None:
                return False
        hard = force or (
            self._fill_over_hard_limit(live_tokens, round_messages, AgentRole.TESTER)
            is not None
        )
        if not hard:
            # A reading under the hard limit: the previous compaction (if
            # any) landed — the consecutive hard-compaction counter of the
            # livelock guard starts over.
            self._tester_hard_limit_compactions.pop(task.id, None)
        if tokens is None:
            # Forced pass: the threshold gate did not fire (the live
            # reading is stale or absent — the request died before it) —
            # measure the fill from the persisted round itself.
            tokens = self._messages_estimate(round_messages) or 1
        pct = round(
            tokens * 100 / self.resolved_config(AgentRole.TESTER).max_context_tokens
        )
        _, rest = split_original_prompts(round_messages)
        if not any(not is_summary_message(m) for m in rest):
            # Nothing to summarize (only the original prompt(s), possibly
            # plus a previous summary): compacting again would be a no-op —
            # resuming the round as-is would hit the gate again.
            self._tester_compaction_failed.add(task.id)
            if hard:
                # The mechanical floor keeps the original prompts verbatim
                # too: nothing can shrink this round — stop the hard-level
                # gate bypass or pause→resume would loop forever.
                self._tester_hard_limit_exhausted.add(task.id)
            return False
        if not force and self._livelock_stop(
            task,
            self._tester_hard_limit_compactions
            if hard
            else self._tester_threshold_compactions,
            self._tester_hard_limit_exhausted,
            self._tester_compaction_failed,
            AgentRole.TESTER,
            pct,
            "testing round",
            hard=hard,
        ):
            return False
        self._show_event(
            task,
            f"Context fill {pct}% — compacting the testing round…",
        )
        try:
            compacted = await self._compact_transcript(
                round_messages,
                summary_role=AgentRole.TESTER,
                task=task,
                what="testing round",
                hard=hard,
                facts=self._tester_round_facts(task, round_messages, verdict_issued),
            )
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 - compaction must not kill the round
            self._tester_compaction_failed.add(task.id)
            if not hard:
                self._show_event(task, f"compaction failed: {type(e).__name__}: {e}")
                return False
            # Hard-limit escalation: the round must not continue
            # uncompressed past the hard limit — trim mechanically.
            self._show_event(
                task,
                f"compaction failed ({type(e).__name__}: {e}) with the fill "
                "at the hard limit — trimming mechanically instead.",
            )
            new_messages, event = self._mechanical_compact(
                task, round_messages, AgentRole.TESTER, "testing round"
            )
            llm_failed = True
        else:
            new_messages, event, llm_failed, _mechanical = compacted
        if llm_failed:
            self._tester_compaction_failed.add(task.id)
            self._tester_hard_limit_exhausted.discard(task.id)
        else:
            self._tester_compaction_failed.discard(task.id)
            self._tester_hard_limit_exhausted.discard(task.id)
        if hard and self._messages_estimate(new_messages) >= self._messages_estimate(
            round_messages
        ):
            # The hard-level compaction could not shrink the round:
            # disable the hard-level gate bypass for this task.
            self._tester_hard_limit_exhausted.add(task.id)
        task.tester_messages[-1] = new_messages
        task.touch()
        self.manager.storage.save(task)
        self._show_event(task, event)
        if verdict_issued:
            # The verdict call may have been summarized away by THIS
            # compaction: the sticky flag keeps the "already issued" fact
            # alive for any further compaction of the same round (and for
            # the resumed round's warning).
            self._tester_compaction_verdict.add(task.id)
        if self.viewed_id == task.id:
            self.view_task(task.id)
        return True

    async def _maybe_compact_resolver_round(
        self, task: Task, live_tokens: int | None
    ) -> bool:
        """Compaction gate for the current conflict-resolver round, called
        after run_resolver paused the round at a tool boundary.

        Mirrors _maybe_compact_tester_round exactly, but rewrites
        `task.resolver_messages[-1]` in place and measures the fill
        against the RESOLVER role's resolved config. The round failure
        bookkeeping uses the resolver's own sets
        (`_resolver_compaction_failed` / `_resolver_hard_limit_exhausted`)
        so a broken summarizer seen by the agent or the tester never
        disables the resolver's gate (and vice versa).
        """
        round_messages = task.resolver_messages[-1] if task.resolver_messages else []
        tokens = self._fill_over_threshold(
            live_tokens, round_messages, AgentRole.RESOLVER
        )
        # Same progress-gated reset as the tester round (see
        # _threshold_observation).
        self._threshold_observation(task, tokens, self._resolver_threshold_compactions)
        if tokens is None:
            return False
        hard = (
            self._fill_over_hard_limit(live_tokens, round_messages, AgentRole.RESOLVER)
            is not None
        )
        if not hard:
            # A reading under the hard limit: the previous compaction (if
            # any) landed — the consecutive hard-compaction counter of the
            # livelock guard starts over.
            self._resolver_hard_limit_compactions.pop(task.id, None)
        pct = round(
            tokens * 100 / self.resolved_config(AgentRole.RESOLVER).max_context_tokens
        )
        _, rest = split_original_prompts(round_messages)
        if not any(not is_summary_message(m) for m in rest):
            self._resolver_compaction_failed.add(task.id)
            if hard:
                self._resolver_hard_limit_exhausted.add(task.id)
            return False
        if self._livelock_stop(
            task,
            self._resolver_hard_limit_compactions
            if hard
            else self._resolver_threshold_compactions,
            self._resolver_hard_limit_exhausted,
            self._resolver_compaction_failed,
            AgentRole.RESOLVER,
            pct,
            "conflict-resolution round",
            hard=hard,
        ):
            return False
        self._show_event(
            task,
            f"Context fill {pct}% — compacting the conflict-resolution round…",
        )
        try:
            compacted = await self._compact_transcript(
                round_messages,
                summary_role=AgentRole.RESOLVER,
                task=task,
                what="conflict-resolution round",
                hard=hard,
            )
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 - compaction must not kill the round
            self._resolver_compaction_failed.add(task.id)
            if not hard:
                self._show_event(task, f"compaction failed: {type(e).__name__}: {e}")
                return False
            self._show_event(
                task,
                f"compaction failed ({type(e).__name__}: {e}) with the fill "
                "at the hard limit — trimming mechanically instead.",
            )
            new_messages, event = self._mechanical_compact(
                task, round_messages, AgentRole.RESOLVER, "conflict-resolution round"
            )
            llm_failed = True
        else:
            new_messages, event, llm_failed, _mechanical = compacted
        if llm_failed:
            self._resolver_compaction_failed.add(task.id)
            self._resolver_hard_limit_exhausted.discard(task.id)
        else:
            self._resolver_compaction_failed.discard(task.id)
            self._resolver_hard_limit_exhausted.discard(task.id)
        if hard and self._messages_estimate(new_messages) >= self._messages_estimate(
            round_messages
        ):
            self._resolver_hard_limit_exhausted.add(task.id)
        task.resolver_messages[-1] = new_messages
        task.touch()
        self.manager.storage.save(task)
        self._show_event(task, event)
        if self.viewed_id == task.id:
            self.view_task(task.id)
        return True
