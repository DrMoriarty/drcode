"""REST transport of the `drcode serve` headless server (epic E2).

aiohttp routes over :class:`drcode.task_manager.TaskManager` — a thin
wrapper, exactly like the §5 table of ``docs/serve-design.md``: every
operation already exists and is called by the TUI; the server only opens
it over HTTP. The live pipeline (runs, tester, promotion) stays in the
assembled :class:`~drcode.server.app_state.ServerAppState`; REST
mutations never start or stop runs DIRECTLY — after each successful
mutation they schedule the pipeline's single ``_advance()`` gate through
the same ``schedule_advance`` pattern the MCP mutation layer uses
(:mod:`drcode.mcp.mutations`): a never-raising post-step, deferred onto
the application event loop, because a mutation that already applied must
not be failed by its post-step.

Endpoint map (§5):

==========================  ============================================
`GET /tasks`                list (compact summaries), `?status= ?kind=`
`GET /tasks/search`         full-text search over the task archive
                            (`?q=` — the task_search engine, the TUI
                            Ctrl-F dialog's; `?status= ?kind= ?limit=`)
`GET /tasks/{id}`           one task, full metadata (the MCP `get_task`
                            payload — reused, not reimplemented)
`POST /tasks`               create (`{"text", "title?", "kind?",
                            "hold?", "depends_on?", "goal_id?"}`)
`PATCH /tasks/{id}`         edit condition (`text`), re-type (`kind`),
                            replace dependencies (`depends_on`)
`POST /tasks/{id}/input`    queue user input (the TUI's Enter semantics)
`POST /tasks/{id}/attachments`
                            stage image attachments (the TUI staging
                            parity: multipart file parts or JSON base64 /
                            project paths; `target=first` rides the task's
                            first message — fresh creation only, `target=next`
                            returns the references for the next input)
`POST /tasks/{id}/hold`     park / resume (`{"on": true|false}`)
`POST /tasks/{id}/move`     the manual queue reorder (`?dir=up|down`) —
                            the TUI's Ctrl+Up/Down over the same
                            ``move_in_queue`` (bug-block guard included);
                            the response carries the full queue order
`POST /tasks/{id}/done`     finish by hand (the Ctrl+D semantics)
`POST /tasks/{id}/cancel`   cancel (the Ctrl+X power-action semantics)
`DELETE /tasks/{id}`        remove the task entirely (the Ctrl+Delete
                            semantics: hold / draft / completed only — a
                            completed task with an open review is
                            refused)
`POST /tasks/{id}/merge/*`  the merge mutation surface (M2, wave W7's
                            follow-up — prepare / resolve / checks + GET /
                            commit / abort / ff / resolver; all explicit
                            human actions, registered in
                            :mod:`drcode.server.merge_api`)
`GET /tasks/{id}/messages`  the persistent dev transcript
                            (`Task.messages` — serialized ModelMessage
                            dicts; the live-run counterpart is the /ws
                            channel's replay)
`GET /tasks/{id}/header`    the task-header payload of the web client
                            (title/kind/status + the creation and
                            status-change stamps, the USD cost, the
                            dev/testing rounds, the linked goal, the
                            worktree-isolation branch and the context
                            counter of the active/last agent — one read
                            per selection, kept live by task_status
                            frames)
`GET /tasks/{id}/context`   the per-agent ≈ context breakdown (dev /
                            tester / resolver tabs of the web client's
                            context modal): the transcript's part-kind
                            token layout from
                            `context_layout.analyze_transcript`, the
                            reconstructed system-prompt pieces when the
                            live settings are wired, the exact API usage
                            and the per-agent run model key
`GET|PATCH /settings`       the project settings surface (S1,
                            :mod:`drcode.server.settings_api`): the
                            full masked dump / a partial in-place
                            update through the atomic settings store
`GET|PUT /settings/models` the project MODEL settings surface (S2,
                            also :mod:`drcode.server.settings_api`):
                            the per-role slots of
                            `.drcode/drcode.json` (catalog ref /
                            "custom" / null) plus the per-role
                            override fields, applied through the
                            same function the TUI dialog applies
`GET /statusbar`            the status-bar projection (also
                            :mod:`drcode.server.settings_api`): the
                            one-row tts / notifications / github /
                            mcp state — the boot seed, the live
                            updates ride the settings_changed frames
`GET|POST /goals`           the goals registry (S3): the display tree
                            (`top_level()` + `display_children()`) /
                            a create (the web capture analog)
`PATCH /goals/{id}`         edit (title/description/notes/type),
                            archive via `status`, reparent
                            (`parent_id`) / reorder (`move`) —
                            deliberately NO delete
`GET /principles`           the architecture-principles listing
                            (`PrincipleStore.listing`)
`GET /stats`                the statistics modal's payload (`?days=14|30`
                            — the project window): the per-day task
                            funnel over `StatsStore.snapshot` (created /
                            completed / cancelled / failed + the average
                            dev / testing / resolver dwell) and the
                            per-day, per-model token usage over
                            `UsageStore` (counters + hit-rate + the
                            cost per CURRENT catalog prices, the
                            period totals, and the per-day average
                            cost of one agent session over the FROZEN
                            costs) — the same reads the TUI Ctrl+G
                            dialog renders
`PATCH /principles/{id}`    body/title edit + a lifecycle status move
`/ws?token=…`               the live WS stream (epic E3,
                            :mod:`drcode.server.stream_ws`): §3 block
                            frames + view_reset + task-status events,
                            replay of the current run on connect
`/`, `/app.js`, `/style.css`  the bundled read-only web client
                            plus `/merge.js`, `/settings.js` and
                            `/tabs.js`
                            (:mod:`drcode.webui` — the wave-W1 static
                            assets, served verbatim, no toolchain)
==========================  ============================================

All responses are JSON. Errors are JSON too and coarse: 401 (no/bad
token), 403 (non-loopback peer or a non-loopback `Host` — see
:mod:`drcode.server.auth`), 404 (unknown task), 400 (malformed body /
unknown kind or status / dependency validation), 409 (the mutation does
not apply to the task's current status — the body names the way out,
like the MCP gating matrix does).

Out of scope here: the WS stream channel itself lives in
:mod:`drcode.server.stream_ws` — this module only registers the route
and wires the TaskManager status listeners into the hub.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import sys
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from aiohttp import web
from aiohttp.multipart import BodyPartReader

from ..context_layout import (
    AGENT_DEV,
    AGENT_RESOLVER,
    AGENT_TESTER,
    agent_transcript,
    analyze_transcript,
    last_agent,
)
from ..cost import price_index, row_cost
from ..mcp.reads import ProjectView, _clarification_payload
from ..mcp.reads import get_task as _get_task_json
from ..models import ImageAttachment, Task, TaskEvent, TaskKind, TaskStatus
from ..settings import ProjectSettings, ProjectSettingsStore
from ..stats import DayStats, StatsStore
from ..task_env import TaskEnvironment
from ..task_manager import TaskManager
from ..task_overlap import (
    build_overlap_event_text,
    build_overlap_warning,
    find_file_overlaps,
)
from ..task_search import MAX_RESULTS as _SEARCH_MAX_RESULTS
from ..task_search import TaskHit
from ..task_search import _unmerged_ids as _probe_unmerged_ids
from ..task_search import annotate_unmerged as _annotate_search_unmerged
from ..task_search import search_tasks as _archive_search
from ..transcript import last_context_tokens
from ..tui.attachments import (
    MAX_IMAGE_BYTES,
    MAX_STAGED_IMAGES,
    SUPPORTED_EXTENSIONS,
    SUPPORTED_MEDIA_TYPES,
    load_staged_file,
)
from ..usage_store import FIELDS, UsageStore, hit_rate, usage_file
from . import auth
from .blocks import StreamHub
from .stream_ws import make_ws_handler


@dataclass
class WebHooks:
    """The post-mutation callbacks, in the `schedule_advance` shape of
    :class:`drcode.mcp.mutations.MutationHooks` / :class:`drcode.agent_tools.
    InputDeliveryHooks`: the mutation applies through the manager, THEN the
    pipeline is nudged from the outside — deferred onto the app's event
    loop by the caller (see ``run_serve``), never inline in the sync
    mutation body. All three are optional; `None` degrades to a no-op
    (tests inject only what they assert on). A failing hook is logged,
    never raised: the mutation has already been applied when it runs."""

    advance: Callable[[], None] | None = None
    restart_run: Callable[[str], None] | None = None
    abort_runs: Callable[[str], None] | None = None
    nudge: Callable[[str], bool] | None = None

    def schedule_advance(self) -> None:
        """Plan the pipeline re-advance after a successful mutation.
        Never raises."""
        if self.advance is not None:
            try:
                self.advance()
            except Exception as e:  # noqa: BLE001 - post-step, never fatal
                _hook_failed("advance", e)

    def restart_task_run(self, task_id: str) -> None:
        """Supersede an ACTIVE task's in-flight run (a mid-flight comment).
        Never raises."""
        if self.restart_run is not None:
            try:
                self.restart_run(task_id)
            except Exception as e:  # noqa: BLE001 - post-step, never fatal
                _hook_failed("restart_run", e)

    def abort_task_runs(self, task_id: str) -> None:
        """Stop the task's in-flight workers (done/cancel's worker half —
        the same worker-group cancellation the TUI performs). Never
        raises."""
        if self.abort_runs is not None:
            try:
                self.abort_runs(task_id)
            except Exception as e:  # noqa: BLE001 - post-step, never fatal
                _hook_failed("abort_runs", e)

    def nudge_task_run(self, task_id: str) -> bool:
        """Abort and restart the task's hung/stalled run (the Ctrl+R
        semantics: the agent resumes as a continuation turn, the tester
        gets a fresh round). Returns whether a restart was scheduled —
        ``False`` (no hook, or the shell cannot restart it) lets the
        route answer 409 instead of pretending. The hook runs on the
        loop (the handlers already do), so the bool comes back
        synchronously. Never raises."""
        if self.nudge is None:
            return False
        try:
            return bool(self.nudge(task_id))
        except Exception as e:  # noqa: BLE001 - post-step, never fatal
            _hook_failed("nudge", e)
            return False


def _hook_failed(name: str, e: Exception) -> None:
    print(
        f"drcode: server mutation hook {name} failed: {type(e).__name__}: {e}",
        file=sys.stderr,
    )


@dataclass
class WebContext:
    """Everything the routes need: the per-run token, the live manager
    and the post-mutation hooks. Deliberately a tiny holder, not a
    service — the tests build one over a plain ``TaskManager``."""

    token: str
    manager: TaskManager
    hooks: WebHooks = field(default_factory=WebHooks)
    #: The origin stamp of tasks created through the REST surface.
    origin: str = "rest"
    #: The WS stream hub (epic E3) — normally the live
    #: ``ServerHost.stream_hub``; `None` (tests over a bare manager)
    #: serves /ws with an empty, silent hub.
    stream_hub: StreamHub | None = None
    #: The worktree-isolation environment (wave-W7 merge API) — normally
    #: the live ``ServerAppState.task_env``; `None` (tests over a bare
    #: manager) makes the merge read-only surface answer ``available:
    #: false`` instead of touching git.
    task_env: TaskEnvironment | None = None
    #: Per-task single-flight locks of the merge mutation surface (M2):
    #: parallel mutations of one task are refused with 409 (MergeBusy)
    #: instead of racing git calls in the same worktree. Created lazily
    #: per task id, one asyncio.Lock each — all handlers run on the
    #: server's single event loop, so the registry needs no extra guard.
    merge_locks: dict[str, asyncio.Lock] = field(default_factory=dict)
    #: The guard-wrapped automatic-resolver trigger (M2 — the screen's
    #: ``A`` key): called with a task id, returns the refusal reason or
    #: None when the round was started. Normally wired from the live
    #: pipeline's ``launch_resolver`` guard (see ``run_serve``); `None`
    #: (tests over a bare manager) makes the resolver endpoint refuse
    #: with "not available in this shell".
    resolver: Callable[[str], str | None] | None = None
    #: The LIVE project settings object (S1) — the very instance the
    #: pipeline holds (``ServerAppState.settings``, shared with the
    #: ``TaskEnvironment`` and the ``Notifier``): the /settings PATCH
    #: mutates it IN PLACE. `None` (tests over a bare manager) makes
    #: both /settings endpoints refuse with 501.
    settings: ProjectSettings | None = None
    #: The atomic store behind the live settings
    #: (``<project>/.drcode/settings.json``) — the persistence half of
    #: the /settings PATCH. `None` together with `settings` = the 501
    #: refusal above.
    settings_store: ProjectSettingsStore | None = None


#: The application key under which the :class:`WebContext` is stored.
CTX_KEY: web.AppKey[WebContext] = web.AppKey("ctx", WebContext)


class _Denied(Exception):
    """The mutation does not apply to the task's current status — the
    MCP gating-matrix discipline: the message names the way out, never a
    bare no. Transport-mapped to 409."""

    def __init__(self, task: Task, advice: str) -> None:
        super().__init__(f"task #{task.id} is {task.status.value} — {advice}")
        self.task = task
        self.advice = advice


class MergeBusy(Exception):
    """Another merge mutation for the same task is already in flight —
    the single-flight gate of the merge surface (the screen's ``_busy``
    flag analog, ``tui/merge/screen.py``): a git mutation must not race
    a second one in the same worktree. Transport-mapped to 409."""


class ShellUnavailable(Exception):
    """The endpoint's backing infrastructure is not wired in this server
    shell (tests over a bare ``WebContext``, a shell without the settings
    store): the surface exists, the backing state does not.
    Transport-mapped to 501 — the client learns the surface is not
    served here, not that it made a mistake."""


# -- guards --------------------------------------------------------------------


@web.middleware
async def guard_middleware(
    request: web.Request,
    handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
) -> web.StreamResponse:
    """Bearer token + loopback peer + loopback Host, all requests, no
    exceptions (there is no unauthenticated endpoint on this server)."""
    reason = auth.check_request(
        expected_token=request.app[CTX_KEY].token,
        presented_token=auth.token_from_headers(
            headers=dict(request.headers),
            query_token=request.query.get(auth.TOKEN_QUERY_PARAM),
        ),
        remote=request.remote,
        host_header=request.host,
    )
    if reason in ("loopback", "host"):
        # Same coarse refusal discipline as the MCP guard: the body must
        # not help a guesser.
        return web.json_response({"error": "forbidden"}, status=403)
    if reason == "token":
        return web.json_response(
            {"error": "unauthorized"},
            status=401,
            headers={"WWW-Authenticate": "Bearer"},
        )
    return await handler(request)


def _json_errors(
    fn: Callable[[web.Request], Awaitable[web.Response]],
) -> Callable[[web.Request], Awaitable[web.Response]]:
    """Map the manager-level failures onto the coarse REST statuses:
    KeyError → 404 (unknown task), ValueError → 400 (validation),
    _Denied → 409 (status gate). Everything else stays a 500."""

    async def handler(request: web.Request) -> web.Response:
        try:
            return await fn(request)
        except KeyError as e:
            return web.json_response({"error": _unknown_task_message(e)}, status=404)
        except _Denied as e:
            return web.json_response({"error": str(e)}, status=409)
        except MergeBusy as e:
            return web.json_response({"error": str(e)}, status=409)
        except ShellUnavailable as e:
            return web.json_response({"error": str(e)}, status=501)
        except ValueError as e:
            return web.json_response({"error": str(e)}, status=400)

    return handler


def _unknown_task_message(e: KeyError) -> str:
    # `manager.get` raises bare KeyError(id); reads.get_task's message is
    # already phrased — and so are the registry surfaces' ("unknown goal
    # id …", "unknown principle id …"): use any already-phrased message
    # verbatim, wrap only the bare ids.
    text = str(e.args[0]) if e.args else ""
    if "unknown task id" in text or text.startswith("unknown "):
        return text
    return f"unknown task id {text!r}" if text else "unknown task id"


async def _json_body(request: web.Request) -> dict[str, Any]:
    """The request body as a JSON object. An empty body is `{}` (several
    endpoints take no payload); anything else malformed is a 400."""
    raw = await request.text()
    if not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"invalid JSON body: {e}") from None
    if not isinstance(parsed, dict):
        # ValueError on purpose: _json_errors maps it onto the 400 response
        # (a TypeError would fall through to a bare 500).
        raise ValueError("the request body must be a JSON object")  # noqa: TRY004
    return parsed


# -- serialization ---------------------------------------------------------------


def _iso(value: Any) -> str | None:
    return value.isoformat() if value is not None else None


#: The first-prompt snippet cap of the task-search row (the same ~200
#: chars the TUI Ctrl-F dialog shows, see tui/search_dialog._PROMPT_CAP).
_FIRST_PROMPT_CAP = 200
#: The error-marker cap (tui/search_dialog._ERROR_CAP).
_LAST_ERROR_CAP = 50
#: The coarse keyword filter over service-event texts that marks one as
#: error-looking (shared semantics with task_search._ERROR_EVENT_HINTS).
_ERROR_EVENT_HINTS = (
    "fail",
    "error",
    "ошибк",
    "прерван",
    "не удал",
    "aborted",
)


def _first_prompt_summary(task: Task) -> str:
    """The flattened, hard-capped beginning of the task's initial user
    input (the search-dialog snippet). The cheap source is the metadata
    skeleton's stored prompts (never the megabyte transcript); a task
    never run falls back to its first queued pending_input text."""
    skeleton = task.skeleton if isinstance(task.skeleton, dict) else {}
    prompts = skeleton.get("prompts")
    text = ""
    if isinstance(prompts, list) and prompts:
        text = str(prompts[0])
    else:
        for entry in task.pending_input or []:
            candidate = getattr(entry, "text", None)
            if isinstance(candidate, str) and candidate.strip():
                text = candidate
                break
    flat = " ".join(text.split())
    if len(flat) > _FIRST_PROMPT_CAP:
        flat = flat[:_FIRST_PROMPT_CAP] + "…"
    return flat


def _last_error_summary(task: Task) -> str:
    """The flattened, capped text of the LAST error-looking service
    event, or "" when the log holds none (the search-dialog error
    marker; the same coarse keyword filter as task_search)."""
    for event in reversed(task.events or []):
        text = getattr(event, "text", None)
        if not isinstance(text, str):
            continue
        low = text.lower()
        if any(hint in low for hint in _ERROR_EVENT_HINTS):
            flat = " ".join(text.split())
            if len(flat) > _LAST_ERROR_CAP:
                flat = flat[:_LAST_ERROR_CAP] + "…"
            return flat
    return ""


def task_summary(task: Task, manager: TaskManager) -> dict[str, Any]:
    """The compact JSON projection of one task (the list surface). The
    detail surface reuses the MCP `get_task` payload wholesale."""
    return {
        "id": task.id,
        "title": task.title,
        "kind": task.kind.value,
        "status": task.status.value,
        "hold": task.status is TaskStatus.HOLD,
        "verification": task.verification.value if task.verification else None,
        "unfinished": task.unfinished,
        "needs_human": task.needs_human,
        "cancelled": task.cancelled,
        "review_pending": task.review_pending,
        "github_issue": task.github_issue,
        "goal_id": task.goal_id,
        "depends_on": list(task.depends_on),
        "blocking_dependencies": manager.blocking_dependencies(task.id),
        "queue_seq": task.queue_seq,
        "queue_head": task.queue_head,
        "created_at": _iso(task.created_at),
        "updated_at": _iso(task.updated_at),
        # The task-header fields (the web client renders them from the
        # list summaries too, before the per-task header fetch lands):
        # when the current status was entered (the ticking timer's
        # anchor), the cumulative USD cost, the failed-round counter and
        # the isolation pin. Plain additive keys — older clients ignore
        # them, so no current consumer breaks.
        "status_changed_at": _iso(task.status_changed_at),
        "cost_usd": task.cost_usd,
        "fix_rounds": task.fix_rounds,
        "model_request_count": task.model_request_count,
        "isolation_pinned": task.isolation_pinned,
        "pending_input_count": len(task.pending_input),
        "has_clarification": task.clarification is not None,
        # The task-search-dialog fields (the web client's Ctrl-F-like
        # modal renders the same per-row info as the TUI search dialog):
        # the completion stamp (the row's date prefers it over the
        # creation one), the first-prompt snippet, the hook-merge-failed
        # marker and the last error-looking service event. Plain additive
        # keys — older clients ignore them, so no current consumer breaks.
        # `unmerged` stays None here: the mergedness probe is a BLOCKING
        # git call, so the list surface (list_tasks) fills it in for the
        # completed rows in one batched, thread-offloaded pass; single-task
        # responses leave it None and the client keeps its last value.
        "completed_at": _iso(task.completed_at),
        "first_prompt": _first_prompt_summary(task),
        "hook_merge_failed": task.hook_merge_failed,
        "last_error": _last_error_summary(task),
        "unmerged": None,
    }


# -- the task header (the web client's header strip + context modal) --------------


#: Human labels of the three per-task agents (the context modal's tabs).
_AGENT_LABELS = {
    AGENT_DEV: "development",
    AGENT_TESTER: "testing",
    AGENT_RESOLVER: "resolver",
}


def _usage_payload(usage: Any) -> dict[str, int]:
    """The exact API usage counters of a transcript (or their zero sums)
    as a plain JSON body — only the four token fields a client renders."""
    return {
        "input_tokens": getattr(usage, "input_tokens", 0) or 0,
        "output_tokens": getattr(usage, "output_tokens", 0) or 0,
        "cache_read_tokens": getattr(usage, "cache_read_tokens", 0) or 0,
        "cache_write_tokens": getattr(usage, "cache_write_tokens", 0) or 0,
    }


def _run_model_key(task: Task, agent: str) -> str | None:
    """The model key the given agent's LAST run factually started with
    (stamped at run start — models.py); None = never ran / old task file."""
    if agent == AGENT_TESTER:
        return task.last_tester_model_key
    if agent == AGENT_RESOLVER:
        return task.last_resolver_model_key
    return task.last_model_key


def _system_prompt_report(
    ctx: WebContext, task: Task, agent: str
) -> dict[str, Any] | None:
    """The reconstructed system-prompt pieces of one agent's run, ≈-token
    counted — the same wiring the TUI context dialog mirrors. `None` when
    the live settings are not wired (tests over a bare manager): the modal
    then shows the transcript breakdown only, never a wrong figure."""
    if ctx.settings is None:
        return None
    root = ctx.manager.storage.root
    from ..context_layout import (
        system_components_coding,
        system_components_resolver,
        system_components_tester,
    )

    if agent == AGENT_TESTER:
        components = system_components_tester(
            allow_commit=ctx.settings.git_policy.tester.commits,
            project_root=root,
            allow_push=ctx.settings.git_policy.tester.pushes,
        )
    elif agent == AGENT_RESOLVER:
        components = system_components_resolver(root)
    else:
        components = system_components_coding(
            task.kind,
            root,
            research_git=ctx.settings.git_policy.research,
        )
    from ..transcript import estimate_tokens

    pieces = [
        {"label": label, "tokens": estimate_tokens(text or "")}
        for label, text in components
        if text
    ]
    return {
        "pieces": pieces,
        "total": sum(piece["tokens"] for piece in pieces),
    }


def _agent_context_report(ctx: WebContext, task: Task, agent: str) -> dict[str, Any]:
    """One agent's tab of the context modal: the ≈ token layout of its
    transcript by part kind (`context_layout.analyze_transcript` — the
    same analysis the TUI dialog builds its report from), the exact API
    usage, the run model key and the reconstructed system prompt when the
    settings are wired."""
    transcript = agent_transcript(task, agent)
    stats = analyze_transcript(transcript)
    return {
        "agent": agent,
        "label": _AGENT_LABELS[agent],
        "model_key": _run_model_key(task, agent),
        "message_count": stats.message_count,
        "tool_calls": stats.tool_calls,
        "compacted": stats.compacted,
        "requests": stats.requests,
        "usage": _usage_payload(stats.usage),
        "last_cache_read": stats.last_cache_read,
        "last_cache_write": stats.last_cache_write,
        "system": _system_prompt_report(ctx, task, agent),
        "components": [
            {
                "label": "user prompts",
                "tokens": stats.user_prompts,
                "count": stats.user_prompt_count,
            },
            {
                "label": "retry prompts",
                "tokens": stats.retry_prompts,
                "count": stats.retry_prompt_count,
            },
            {
                "label": "compaction summary",
                "tokens": stats.summary,
                "count": 1 if stats.summary else 0,
            },
            {"label": "generation", "tokens": stats.generation, "count": None},
            {
                "label": "tool results",
                "tokens": stats.tool_results,
                "count": stats.tool_result_count,
            },
        ],
        "heaviest": [
            {"tool_name": r.tool_name, "label": r.label, "tokens": r.tokens}
            for r in stats.heaviest
        ],
    }


def task_header(ctx: WebContext, task: Task) -> dict[str, Any]:
    """The JSON payload of GET /tasks/{id}/header — everything the web
    client's task-header strip renders for one task. Cheap metadata plus
    the per-agent context counter (the TUI's `last_agent` +
    `last_context_tokens` heuristic without the live-run maps — the web
    client refreshes the reading on every task_status frame)."""
    goal: dict[str, Any] | None = None
    if task.goal_id:
        try:
            linked = ctx.manager.goals.get(task.goal_id)
        except KeyError:
            goal = None  # a deleted goal degrades to "no goal", never a 404
        else:
            goal = {"id": linked.id, "title": linked.title, "type": linked.type.value}
    branch: dict[str, Any] | None = None
    if ctx.task_env is not None:
        info = ctx.task_env.worktree_info(task.id, task)
        if info:
            branch = {"name": info["branch"], "worktree": "path" in info}
    counter_agent = last_agent(task)
    counter_tokens = last_context_tokens(agent_transcript(task, counter_agent)) or 0
    return {
        "task": task.id,
        "kind": task.kind.value,
        "title": task.title,
        "status": task.status.value,
        "verification": task.verification.value if task.verification else None,
        "created_at": _iso(task.created_at),
        "status_changed_at": _iso(task.status_changed_at),
        "cost_usd": task.cost_usd,
        "model_request_count": task.model_request_count,
        "rounds": {
            "tester": len(task.tester_messages),
            "resolver": len(task.resolver_messages),
            "fix": task.fix_rounds,
        },
        "goal": goal,
        "branch": branch,
        # The toolbar's visibility inputs beyond the status: the held
        # marker (status stays queued) and the cancel marker (a
        # cancelled task is a completed status + this flag). Plain
        # additive keys — older clients ignore them.
        "hold": task.status is TaskStatus.HOLD,
        "cancelled": task.cancelled,
        # The delete button's gate input: a COMPLETED task still awaiting
        # its external review verdict (an open PR) is not deletable (the
        # TUI Ctrl+Delete rule). Plain additive key — older clients
        # ignore it.
        "review_pending": task.review_pending,
        "context": {"agent": counter_agent, "tokens": counter_tokens}
        if counter_tokens
        else None,
        # The pending clarification package, structurally (the webui's
        # interactive answer block renders it instead of the needs-input
        # chip; null = nothing pending). Same projection the MCP get_task
        # payload carries — read-only over the existing task state.
        "clarification": _clarification_payload(task),
    }


def _parse_kind(value: Any) -> TaskKind:

    try:
        return TaskKind(str(value))
    except ValueError:
        allowed = ", ".join(member.value for member in TaskKind)
        raise ValueError(
            f"unknown kind {value!r}; expected one of: {allowed}"
        ) from None


def _parse_status(value: Any) -> TaskStatus:
    try:
        return TaskStatus(str(value))
    except ValueError:
        allowed = ", ".join(member.value for member in TaskStatus)
        raise ValueError(
            f"unknown status {value!r}; expected one of: {allowed}"
        ) from None


def _require_known(ctx: WebContext, task_id: str) -> Task:
    try:
        return ctx.manager.get(task_id)
    except KeyError:
        known = ", ".join(f"#{t.id}" for t in ctx.manager.all_tasks()[-5:])
        hint = f" Known task ids include: {known}." if known else ""
        raise KeyError(f"unknown task id {task_id!r}.{hint}") from None


def _require_not_started(task: Task) -> None:
    """The shared not-started gate of the edit/kind/deps/hold(on) surface
    (the MCP matrix's `queued/draft/hold` row)."""
    if task.status in (TaskStatus.QUEUED, TaskStatus.DRAFT, TaskStatus.HOLD):
        return
    if task.status in (TaskStatus.ACTIVE, TaskStatus.TESTING):
        raise _Denied(task, "cancel it first (cancel) or wait for it to finish")
    if task.status is TaskStatus.AWAITING_CLARIFICATION:
        raise _Denied(
            task,
            "answer the pending clarification first (POST /tasks/{id}/input)",
        )
    raise _Denied(
        task,
        "a completed task cannot be changed — "
        "POST /tasks/{id}/input takes it back into development",
    )


# -- handlers --------------------------------------------------------------------


async def _annotate_unmerged(ctx: WebContext, summaries: list[dict[str, Any]]) -> None:
    """Fill the `unmerged` flag of the COMPLETED summaries in place — the
    search-dialog marker the TUI computes via task_search.annotate_unmerged.
    One batched blocking git probe for the whole list, run off the event
    loop; any git failure degrades to "no markers" (the flags stay None) —
    the marker is cosmetic, never fatal."""
    completed = [
        s["id"] for s in summaries if s["status"] == TaskStatus.COMPLETED.value
    ]
    if not completed:
        return
    unmerged = await asyncio.to_thread(
        _probe_unmerged_ids, ctx.manager.storage.root, completed
    )
    for s in summaries:
        if s["status"] == TaskStatus.COMPLETED.value:
            s["unmerged"] = s["id"] in unmerged


@_json_errors
async def list_tasks(request: web.Request) -> web.Response:
    """GET /tasks — every task as a compact summary, `?status=`/`?kind=`
    filtered (creation order, the manager's own stable order). The list
    also feeds the task-search dialog's rows, so the completed tasks get
    their `unmerged` mergedness flag filled in (one batched probe)."""
    ctx: WebContext = request.app[CTX_KEY]
    status_filter = (
        _parse_status(request.query["status"]) if "status" in request.query else None
    )
    kind_filter = (
        _parse_kind(request.query["kind"]) if "kind" in request.query else None
    )
    tasks = [
        task_summary(t, ctx.manager)
        for t in ctx.manager.all_tasks()
        if (status_filter is None or t.status is status_filter)
        and (kind_filter is None or t.kind is kind_filter)
    ]
    await _annotate_unmerged(ctx, tasks)
    # The live queue order (the manager's queued() sort — the same list
    # the TUI sidebar's queue section and the pipeline's promotion walk):
    # the client sorts its queued category by it, so a manual move made
    # through the endpoint below is visible without reimplementing the
    # queue key (bug block / rework / blocked tiers) in JavaScript.
    queue = [t.id for t in ctx.manager.queued()]
    return web.json_response({"tasks": tasks, "total": len(tasks), "queue": queue})


def _hit_payload(hit: TaskHit) -> dict[str, Any]:
    """One task_search hit as JSON — the row the web search dialog
    renders (the TUI Ctrl-F dialog's fields; the renderTaskSearch row
    shape, whose client-side fallback rows come from `task_summary`)."""
    return {
        "id": hit.task_id,
        "title": hit.title,
        "status": hit.status,
        "kind": hit.kind,
        "verification": hit.verification,
        "unfinished": hit.unfinished,
        "hook_merge_failed": hit.hook_merge_failed,
        "unmerged": bool(hit.unmerged),
        "last_error": hit.last_error_event,
        "date": hit.date,
        "first_prompt": hit.first_prompt,
        "snippet": hit.snippet,
        "score": hit.score,
    }


@_json_errors
async def search_task_archive(request: web.Request) -> web.Response:
    """GET /tasks/search?q=… — the full-text search over the task archive
    (:mod:`drcode.task_search`, the same engine the TUI Ctrl-F dialog
    speaks): a match over the task's title, its user-prompt texts and
    pending input, the edited file paths, the agent's FINAL summary and
    the event texts — AND-semantics first, an explicit OR fallback when
    nothing matches all keywords, ranked by occurrences then
    newest-first. `?status=`/`?kind=` narrow the query (the web dialog's
    selects); `?limit=` caps the response (1…MAX_RESULTS, the default —
    the server may return MORE than the TUI's 30-row display cap: the
    client paginates with its own cursor). An empty/whitespace `q` is a
    400 — the task_search contract demands at least one keyword.

    The archive load and the mergedness git probes are blocking — the
    whole search runs in a worker thread, off the event loop."""
    ctx: WebContext = request.app[CTX_KEY]
    keywords = request.query.get("q", "").split()
    if not keywords:
        raise ValueError(
            "the `q` query parameter must hold at least one keyword — "
            "the words you expect in a task's title, prompt, edited "
            "files or final summary"
        )
    status = (
        _parse_status(request.query["status"]) if "status" in request.query else None
    )
    kind = _parse_kind(request.query["kind"]) if "kind" in request.query else None
    if "limit" in request.query:
        try:
            limit = int(request.query["limit"])
        except ValueError:
            raise ValueError("the `limit` query parameter must be an integer") from None
        limit = max(1, min(limit, _SEARCH_MAX_RESULTS))
    else:
        limit = _SEARCH_MAX_RESULTS
    root = ctx.manager.storage.root

    def run() -> list[TaskHit]:
        # Blocking file I/O (the archive cache) + blocking git probes
        # (annotate_unmerged degrades to "no markers" on any git
        # failure) — one off-loop step, the TUI dialog's _search_sync.
        hits = _archive_search(
            root,
            keywords,
            status=status.value if status else None,
            kind=kind.value if kind else None,
            limit=limit,
        )
        _annotate_search_unmerged(root, hits)
        return hits

    hits = await asyncio.to_thread(run)
    return web.json_response(
        {"hits": [_hit_payload(h) for h in hits], "total": len(hits)}
    )


@_json_errors
async def get_task(request: web.Request) -> web.Response:
    """GET /tasks/{id} — the full MCP `get_task` payload (metadata +
    skeleton + the service-event tail; never the megabyte transcripts).
    `?events=N` caps the event tail."""
    ctx: WebContext = request.app[CTX_KEY]
    task_id = request.match_info["task_id"]
    _require_known(ctx, task_id)
    try:
        events = int(request.query.get("events", "10"))
    except ValueError:
        raise ValueError("the `events` query parameter must be an integer") from None
    payload = json.loads(_get_task_json(ProjectView(ctx.manager), task_id, events))
    return web.json_response(payload)


@_json_errors
async def create_task(request: web.Request) -> web.Response:
    """POST /tasks — file a new task (the MCP `create_task` semantics:
    overlap pre-flight lands as a service event + a warning, never a
    block; `depends_on` at creation is the real prevention)."""
    ctx: WebContext = request.app[CTX_KEY]
    body = await _json_body(request)
    text = str(body.get("text", "")).strip()
    if not text:
        raise ValueError("text must not be empty — it is the task's condition")
    kind = _parse_kind(body["kind"]) if "kind" in body else TaskKind.FEATURE
    depends_on = body.get("depends_on")
    if depends_on is not None and not isinstance(depends_on, list):
        raise ValueError("depends_on must be a list of task ids")
    goal_id = body.get("goal_id")
    if goal_id is not None and not isinstance(goal_id, str):
        raise ValueError("goal_id must be a task-goal id string")
    title = body.get("title")
    if title is not None and not isinstance(title, str):
        raise ValueError("title must be a string")
    # The creation-form attachments (the TUI's _submit_new_form parity):
    # inline base64 files and/or project paths, validated BEFORE anything
    # is created — a bad payload is a plain 400 with no task left behind.
    staged: list[_StagedUpload] = []
    if "attachments" in body:
        staged = _staged_from_json_files(body["attachments"])
    if "attachment_paths" in body:
        staged = staged + _staged_from_paths(body["attachment_paths"])
    _check_staged(staged)
    try:
        task = ctx.manager.create(
            title or "",
            text,
            kind=kind,
            depends_on=[str(d) for d in depends_on or []],
            goal_id=goal_id,
            hold=bool(body.get("hold", False)),
            origin=ctx.origin,
        )
    except ValueError as e:
        # Dependency/goal validation happens BEFORE anything is stored —
        # surface the message as a plain 400.
        raise ValueError(str(e)) from None
    # The bytes are written and the references folded into the FIRST
    # message BEFORE the advance is scheduled — the pipeline cannot
    # consume the first message unattached (the race the TUI avoids by
    # the same create→save→fold order inside one synchronous submit).
    if staged and task.pending_input:
        refs = [
            ctx.manager.storage.save_attachment(task.id, s.data, s.media_type)
            for s in staged
        ]
        task.pending_input[0].attachments.extend(refs)
        ctx.manager.storage.save(task)
    ctx.hooks.schedule_advance()
    warning: str | None = None
    overlaps = find_file_overlaps(
        ctx.manager.tasks, text, exclude_id=task.id, depends_on=task.depends_on
    )
    if overlaps:
        task.events.append(
            TaskEvent(kind="system", text=build_overlap_event_text(overlaps))
        )
        ctx.manager.storage.save(task)
        warning = build_overlap_warning(overlaps)
    payload: dict[str, Any] = {"task": task_summary(task, ctx.manager)}
    if warning:
        payload["warning"] = warning
    return web.json_response(payload, status=201)


@_json_errors
async def patch_task(request: web.Request) -> web.Response:
    """PATCH /tasks/{id} — the "правка" surface: rewrite the condition
    (`text`), re-type (`kind`), replace dependencies (`depends_on`),
    link/unlink the product goal (`goal_id`: an id string or null).
    Fields compose; only not-yet-started tasks are editable for
    text/kind/deps (the MCP gating matrix's rule, `editable_condition`
    decides the rest) — the goal link is bookkeeping, valid in every
    status."""
    ctx: WebContext = request.app[CTX_KEY]
    body = await _json_body(request)
    task_id = request.match_info["task_id"]
    if not body:
        raise ValueError(
            "nothing to change — pass text, kind, depends_on and/or goal_id"
        )
    kind = _parse_kind(body["kind"]) if "kind" in body else None
    depends_on = body.get("depends_on")
    if depends_on is not None and not isinstance(depends_on, list):
        raise ValueError("depends_on must be a list of task ids")
    text = body.get("text")
    if text is not None and not str(text).strip():
        raise ValueError("text must not be empty — it replaces the whole condition")

    if "text" in body:
        task = _require_known(ctx, task_id)
        _require_not_started(task)
        if not ctx.manager.editable_condition(task_id):
            raise _Denied(
                task,
                "it has nothing editable left — every queued text was already "
                "consumed into the transcript; POST /tasks/{id}/input a comment "
                "instead",
            )
        ctx.manager.edit_task(task_id, str(text).strip(), kind=kind)
    elif kind is not None:
        # Re-type only (the MCP set_kind rule: no re-advance — the task
        # only changes its queue position).
        task = _require_known(ctx, task_id)
        _require_not_started(task)
        ctx.manager.set_kind(task_id, kind)

    if depends_on is not None:
        task = _require_known(ctx, task_id)
        _require_not_started(task)
        try:
            ctx.manager.set_dependencies(task_id, [str(d) for d in depends_on])
        except ValueError as e:
            raise ValueError(str(e)) from None
        # Dropping a blocker is the TUI's force-start; adding one makes
        # the advance a harmless no-op.
        ctx.hooks.schedule_advance()

    if "goal_id" in body:
        # The task-header's assign/change-goal button (the webui goal
        # picker): the same link/unlink the TUI palette commands run.
        # NOT status-gated — linking is bookkeeping on the task side,
        # meaningful in every status (the goal auto-lifecycle listens to
        # the transitions themselves).
        goal_id = body["goal_id"]
        if goal_id is not None and not isinstance(goal_id, str):
            raise ValueError("goal_id must be a goal id string or null")
        if goal_id:
            try:
                ctx.manager.link_goal(task_id, str(goal_id))
            except ValueError as e:
                raise ValueError(str(e)) from None
        else:
            ctx.manager.unlink_goal(task_id)

    fresh = ctx.manager.get(task_id)
    return web.json_response({"task": task_summary(fresh, ctx.manager)})


@_json_errors
async def send_input(request: web.Request) -> web.Response:
    """POST /tasks/{id}/input — queue user input in EVERY status (the
    TUI's Enter semantics: a mid-flight comment supersedes the run, an
    answer re-queues at the head, a completed task re-enters the queue).
    `attachments` carries the image references returned by
    POST /tasks/{id}/attachments (the two-step chat flow: upload → send,
    the TUI's save_staged → manager.send order) — they ride the message
    being queued here."""
    ctx: WebContext = request.app[CTX_KEY]
    body = await _json_body(request)
    task_id = request.match_info["task_id"]
    text = str(body.get("text", "")).strip()
    if not text:
        raise ValueError("text must not be empty")
    task = _require_known(ctx, task_id)
    refs = (
        _attachment_refs(ctx, task_id, body["attachments"])
        if "attachments" in body
        else []
    )
    was_active = task.status is TaskStatus.ACTIVE
    ctx.manager.send(task_id, text, attachments=refs or None)
    if was_active:
        # The comment interrupts the run: supersede it (the TUI's
        # run_agent on the exclusive per-task group), then re-advance.
        ctx.hooks.restart_task_run(task_id)
    ctx.hooks.schedule_advance()
    fresh = ctx.manager.get(task_id)
    return web.json_response({"task": task_summary(fresh, ctx.manager)})


# -- image attachments (the TUI staging contract over REST) -----------------------
#
# The FR #407e1959 shape: the image BYTES are written to the task's
# attachment directory through ``Storage.save_attachment`` and only the
# references ride into the task metadata (``PendingInput.attachments``).
# The staging limits are the TUI's own (MAX_IMAGE_BYTES / MAX_STAGED_IMAGES
# in ``tui/attachments.py``, the mirrors of the pipeline's per-prompt caps),
# so an oversized upload is refused at the door with the same message shape.

#: The JSON-body headroom of the whole application: six 5 MB images ride
#: base64 (~6.8 MB each) plus the metadata — far above aiohttp's 1 MB default.
ATTACH_CLIENT_MAX_SIZE = 64 * 1024 * 1024


@dataclass
class _StagedUpload:
    """One uploaded image between validation and ``save_attachment`` —
    the REST counterpart of the TUI's ``StagedImage``."""

    filename: str
    media_type: str
    data: bytes


def _attachment_media_type(filename: str, content_type: str | None) -> str | None:
    """The stored media type of an uploaded image: an explicitly declared
    supported content type wins, otherwise the filename's extension decides
    (browsers label drag-dropped files ``octet-stream`` freely)."""
    if content_type and content_type in SUPPORTED_MEDIA_TYPES:
        return content_type
    return SUPPORTED_EXTENSIONS.get(Path(filename).suffix.lower())


def _unsupported_type_error(filename: str) -> ValueError:
    supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
    suffix = Path(filename).suffix or "?"
    return ValueError(f"Unsupported image type '{suffix}' — supported: {supported}")


def _check_staged(staged: list[_StagedUpload], *, already: int = 0) -> None:
    """The TUI's ``stage_attachment`` limits: at most MAX_STAGED_IMAGES per
    message (counting the references already on the target entry) and
    MAX_IMAGE_BYTES per image."""
    if len(staged) + already > MAX_STAGED_IMAGES:
        raise ValueError(f"At most {MAX_STAGED_IMAGES} images per message")
    for image in staged:
        if len(image.data) > MAX_IMAGE_BYTES:
            raise ValueError(
                f"Image '{image.filename}' is too large ({len(image.data)} bytes)"
                f" — the limit is {MAX_IMAGE_BYTES} bytes (5 MB)"
            )


def _staged_from_json_files(files: Any) -> list[_StagedUpload]:
    """The base64 branch of a JSON upload body: ``files`` = a list of
    ``{filename, media_type?, data_base64}`` objects (the web client's
    FileReader output). The media type falls back to the filename's
    extension — same rule as the multipart branch."""
    if not isinstance(files, list) or not files:
        raise ValueError(
            "files must be a non-empty list of {filename, media_type, data_base64}"
        )
    staged: list[_StagedUpload] = []
    for item in files:
        if not isinstance(item, dict):
            raise ValueError(  # noqa: TRY004 — REST contract: bad shape = 400
                "each file must be an object {filename, media_type, data_base64}"
            )
        filename = str(item.get("filename") or "image").strip() or "image"
        raw = item.get("data_base64")
        if not isinstance(raw, str) or not raw:
            raise ValueError(
                f"file {filename!r}: data_base64 must be a non-empty string"
            )
        try:
            data = base64.b64decode(raw, validate=True)
        except (binascii.Error, ValueError):
            raise ValueError(
                f"file {filename!r}: data_base64 is not valid base64"
            ) from None
        declared = str(item.get("media_type") or "").strip() or None
        media = (
            declared
            if declared in SUPPORTED_MEDIA_TYPES
            else _attachment_media_type(filename, declared)
        )
        if media is None:
            raise _unsupported_type_error(filename)
        staged.append(_StagedUpload(filename=filename, media_type=media, data=data))
    return staged


def _staged_from_paths(paths: Any) -> list[_StagedUpload]:
    """The project-path branch (the TUI AttachPathScreen parity): the
    SERVER loads the image files itself — the requester is the same trusted
    loopback user the TUI serves. A bad path is a plain 400, nothing is
    staged (``load_staged_file`` carries the user-facing message)."""
    if not isinstance(paths, list) or not paths:
        raise ValueError("paths must be a non-empty list of image file paths")
    staged: list[_StagedUpload] = []
    for raw in paths:
        try:
            image = load_staged_file(str(raw))
        except ValueError as e:
            raise ValueError(str(e)) from None
        staged.append(_StagedUpload(image.filename, image.media_type, image.data))
    return staged


async def _staged_from_multipart(
    request: web.Request,
) -> tuple[list[_StagedUpload], str]:
    """The multipart branch: every FILE part is staged (the field name is
    not enforced — browsers send ``files``, curl anything); regular form
    fields carry ``target``. Each file is read capped at MAX_IMAGE_BYTES so
    an oversized upload never buffers past the limit."""
    staged: list[_StagedUpload] = []
    target = "next"
    reader = await request.multipart()
    assert reader is not None  # guarded by the multipart/ content-type check
    async for part in reader:
        if not isinstance(part, BodyPartReader):
            continue
        if part.filename is None:
            if part.name == "target":
                target = (await part.text()).strip() or "next"
            continue
        data = bytearray()
        while True:
            chunk = await part.read_chunk(1 << 16)
            if not chunk:
                break
            data.extend(chunk)
            if len(data) > MAX_IMAGE_BYTES:
                raise ValueError(
                    f"Image '{part.filename}' is too large — the limit is 5 MB"
                )
        media = _attachment_media_type(part.filename, part.headers.get("Content-Type"))
        if media is None:
            raise _unsupported_type_error(part.filename)
        staged.append(_StagedUpload(part.filename, media, bytes(data)))
    return staged, target


def _attachment_refs(ctx: WebContext, task_id: str, raw: Any) -> list[ImageAttachment]:
    """The ``attachments`` field of POST /tasks/{id}/input: references to
    files ALREADY uploaded through POST /tasks/{id}/attachments (the
    two-step chat flow: upload → send, the TUI's save_staged → manager.send
    order). A reference naming a file that is not in the task's own
    attachment directory is a 400 — references are never fabricated; the
    filename is basename-normalized so a traversal attempt cannot name a
    file outside the task's attachment directory."""
    if not isinstance(raw, list) or not raw:
        raise ValueError(
            "attachments must be a non-empty list of {filename, media_type} references"
        )
    if len(raw) > MAX_STAGED_IMAGES:
        raise ValueError(f"At most {MAX_STAGED_IMAGES} images per message")
    root = ctx.manager.storage.attachment_root(task_id)
    refs: list[ImageAttachment] = []
    for item in raw:
        if not isinstance(item, dict) or not str(item.get("filename", "")).strip():
            raise ValueError("each attachment reference needs a filename")
        wanted = str(item["filename"])
        filename = Path(wanted).name
        if filename != wanted or filename.startswith("."):
            raise ValueError(f"invalid attachment filename: {wanted!r}")
        media = str(item.get("media_type") or "").strip() or SUPPORTED_EXTENSIONS.get(
            Path(filename).suffix.lower()
        )
        if media not in SUPPORTED_MEDIA_TYPES:
            raise ValueError(
                f"attachment {filename!r}: unsupported media type {media!r}"
            )
        if not (root / filename).is_file():
            raise ValueError(
                f"attachment {filename!r} was not uploaded yet — "
                f"POST /tasks/{task_id}/attachments first"
            )
        refs.append(ImageAttachment(filename=filename, media_type=media))
    return refs


@_json_errors
async def upload_attachments(request: web.Request) -> web.Response:
    """POST /tasks/{id}/attachments — stage image attachments on a task.
    The body is multipart/form-data with file parts (the button /
    drag-n-drop flow) or JSON (``files`` base64 / ``paths`` project paths —
    the paste-a-path parity). The bytes go where the TUI writes them (the
    task's attachment directory), the response carries the references.

    ``target`` decides where the references ride:
    - ``next`` (default): nowhere yet — the client attaches them to its
      next POST /tasks/{id}/input (``attachments``).
    - ``first``: the task's FIRST message — the fresh-creation-only
      contract of the TUI's new-task form; refused (409) when the first
      message is already consumed (no pending input left to ride)."""
    ctx: WebContext = request.app[CTX_KEY]
    task_id = request.match_info["task_id"]
    task = _require_known(ctx, task_id)
    if request.content_type.startswith("multipart/"):
        staged, target = await _staged_from_multipart(request)
    else:
        body = await _json_body(request)
        target = str(body.get("target", "next"))
        if "files" in body:
            staged = _staged_from_json_files(body["files"])
        elif "paths" in body:
            staged = _staged_from_paths(body["paths"])
        else:
            raise ValueError("pass image files (multipart, or JSON files/paths)")
    if target not in ("first", "next"):
        raise ValueError("target must be 'first' or 'next'")
    first_entry = task.pending_input[0] if task.pending_input else None
    if target == "first" and first_entry is None:
        raise _Denied(
            task,
            "attachments ride the FIRST message only (fresh creation) — it is "
            "already consumed; attach to your next POST /tasks/{id}/input instead",
        )
    if not staged:
        raise ValueError("no image files staged — attach at least one")
    already = len(first_entry.attachments) if first_entry is not None else 0
    _check_staged(staged, already=already)
    refs = [
        ctx.manager.storage.save_attachment(task_id, s.data, s.media_type)
        for s in staged
    ]
    payload: dict[str, Any] = {
        "attachments": [
            {"filename": r.filename, "media_type": r.media_type} for r in refs
        ],
    }
    if target == "first":
        assert first_entry is not None  # the target=first gate above
        first_entry.attachments.extend(refs)
        ctx.manager.storage.save(task)
        payload["task"] = task_summary(ctx.manager.get(task_id), ctx.manager)
    return web.json_response(payload, status=201)


@_json_errors
async def set_hold(request: web.Request) -> web.Response:
    """POST /tasks/{id}/hold — park (`{"on": true}`) or resume
    (`{"on": false}`). Resume is a re-advance trigger; parking is not."""
    ctx: WebContext = request.app[CTX_KEY]
    body = await _json_body(request)
    task_id = request.match_info["task_id"]
    on = bool(body.get("on", True))
    task = _require_known(ctx, task_id)
    if on:
        if task.status in (TaskStatus.ACTIVE, TaskStatus.TESTING):
            raise _Denied(
                task, "a running task cannot be held — cancel it first or wait"
            )
        if task.status is TaskStatus.COMPLETED:
            raise _Denied(task, "it is already completed")
        task = ctx.manager.set_hold(task_id, on=True)
        if task.status is not TaskStatus.HOLD:
            raise _Denied(task, "it cannot be parked from its current status")
    else:
        if task.status is not TaskStatus.HOLD:
            raise _Denied(task, "it is not on hold")
        task = ctx.manager.set_hold(task_id, on=False)
        ctx.hooks.schedule_advance()
    return web.json_response({"task": task_summary(task, ctx.manager)})


def _move_refusal_reason(manager: TaskManager, task_id: str, *, up: bool) -> str:
    """Why ``move_in_queue`` returned None — the TUI toast's three reasons
    verbatim (``tui/actions_lifecycle._move_viewed_task``): an impossible
    move must explain itself, a silent 409 body would read as breakage."""
    order = manager.queued()
    task = manager.get(task_id)
    i = order.index(task) if task in order else -1
    j = i + 1 if up else i - 1
    if i == -1 or not 0 <= j < len(order):
        return (
            "the task is already farthest from execution"
            if up
            else "the task is already next to run"
        )
    if (order[j].kind is TaskKind.BUG) != (task.kind is TaskKind.BUG):
        return (
            "bug reports always run first — the swap would cross the bug "
            "block (hold the bug with POST /tasks/{id}/hold to postpone it)"
        )
    return (
        "the task waits for its dependencies — blocked tasks run only "
        "after every runnable one"
    )


@_json_errors
async def move_task(request: web.Request) -> web.Response:
    """POST /tasks/{id}/move?dir=up|down — the manual queue reordering of
    the TUI's Ctrl+Up/Ctrl+Down (``actions_lifecycle._move_viewed_task``):
    a QUEUED task steps one position in the backlog (``up`` = away from
    execution, ``down`` = closer to it — the sidebar runs top = farthest,
    bottom = next to run) through the SAME manager move the TUI calls
    (``move_in_queue``), so the persisted stamps and every guard are
    shared, never reimplemented.

    Guards (the TUI/MCP matrix): unknown id → 404, not queued → 409,
    unknown/missing ``dir`` → 400, and an impossible move — the queue
    edge, the bug block (a swap crossing the bug/feature boundary; bug
    reports always run first, hold the bug to postpone it) or the
    blocked/rework tiers — → 409 with the TUI toast's reason text; the
    order is untouched. A legal move re-stamps the whole queue and is a
    re-advance trigger (the next promotion sees the new order).

    The response carries the moved task's summary plus ``queue`` — the
    full queued() id order after the move — so the web client can lay
    out its queued category without a refetch."""
    ctx: WebContext = request.app[CTX_KEY]
    task_id = request.match_info["task_id"]
    raw_dir = request.query.get("dir", "")
    if raw_dir not in ("up", "down"):
        raise ValueError("dir must be 'up' or 'down'")
    up = raw_dir == "up"
    task = _require_known(ctx, task_id)
    if task.status is not TaskStatus.QUEUED:
        raise _Denied(task, "only a queued task can be moved in the queue")
    moved = ctx.manager.move_in_queue(task_id, up=up)
    if moved is None:
        raise _Denied(task, _move_refusal_reason(ctx.manager, task_id, up=up))
    ctx.hooks.schedule_advance()
    return web.json_response(
        {
            "task": task_summary(moved, ctx.manager),
            "queue": [t.id for t in ctx.manager.queued()],
        }
    )


@_json_errors
async def mark_done(request: web.Request) -> web.Response:
    """POST /tasks/{id}/done — finish by hand (the Ctrl+D semantics):
    the in-flight run is stopped, the task goes to TESTING (research
    tasks complete right away); only the tester promotes it further."""
    ctx: WebContext = request.app[CTX_KEY]
    task_id = request.match_info["task_id"]
    task = _require_known(ctx, task_id)
    if task.status in (TaskStatus.COMPLETED, TaskStatus.DRAFT):
        raise _Denied(
            task,
            "a draft is finished in the editor, a completed task is already done",
        )
    # The worker half first (the in-flight run must not persist over the
    # transition), like the TUI's action_done_task.
    ctx.hooks.abort_task_runs(task_id)
    task = ctx.manager.mark_done(task_id, origin="user")
    ctx.hooks.schedule_advance()
    return web.json_response({"task": task_summary(task, ctx.manager)})


@_json_errors
async def cancel_task(request: web.Request) -> web.Response:
    """POST /tasks/{id}/cancel — the Ctrl+X power-action: abort any
    in-flight run, drop all queued input, complete WITHOUT testing. No
    undo."""
    ctx: WebContext = request.app[CTX_KEY]
    task_id = request.match_info["task_id"]
    task = _require_known(ctx, task_id)
    if task.status is TaskStatus.COMPLETED:
        raise _Denied(task, "it is already completed")
    # The worker half first, then the transition, then the re-advance —
    # the MCP cancel's exact order.
    ctx.hooks.abort_task_runs(task_id)
    task = ctx.manager.cancel(task_id)
    ctx.hooks.schedule_advance()
    return web.json_response({"task": task_summary(task, ctx.manager)})


@_json_errors
async def delete_task(request: web.Request) -> web.Response:
    """DELETE /tasks/{task_id} — remove the task entirely (from the list
    and from disk), the Ctrl+Delete semantics of
    ``tui/actions_lifecycle.action_delete_task``: only a parked (HOLD),
    an unfinished draft or a COMPLETED task is deletable — nothing runs
    for them, so no worker state is left behind; for COMPLETED it is
    just an early exit vs the retention purge. A COMPLETED task still
    awaiting its external review verdict (`review_pending` — an open PR)
    is REFUSED: a verdict arriving later must not find the task gone
    (the same rule `purge_expired_completed` runs by). Everything else
    (queued/active/testing/awaiting-clarification) is a 409. Deletion is
    a bare manager call (the MCP/TUI path) — no re-advance and no
    branch deletion (the drcode/<id> branch stays for the lifecycle
    mechanics, principle 04bee106)."""
    ctx: WebContext = request.app[CTX_KEY]
    task_id = request.match_info["task_id"]
    task = _require_known(ctx, task_id)
    if task.status not in (
        TaskStatus.HOLD,
        TaskStatus.DRAFT,
        TaskStatus.COMPLETED,
    ):
        raise _Denied(
            task,
            "only a held, draft or completed task can be deleted — "
            "cancel it first (POST /tasks/{id}/cancel) or wait for it "
            "to finish",
        )
    if task.status is TaskStatus.COMPLETED and task.review_pending:
        raise _Denied(
            task,
            "it still awaits an external review verdict (an open PR) — "
            "delete it after the verdict arrives (or cancel the review)",
        )
    ctx.manager.delete(task_id)
    return web.json_response({"deleted": task_id})


#: The service event the soft stop leaves in the task's chat — the same
#: wording the TUI's ESC stop shows (`action_abort_run`), so the stop is
#: never silent and the resume path (nudge / input) is discoverable.
_STOP_EVENT_TEXT = "Run aborted by user (ESC) — press Ctrl+R to resume."


@_json_errors
async def stop_task(request: web.Request) -> web.Response:
    """POST /tasks/{id}/stop — the soft ESC stop: abort every in-flight
    run of the task (agent and tester groups), mark the interrupted
    attempt (`unfinished` — the resume marker) and leave the "press
    Ctrl+R to resume" service event. The status is NOT touched: a stop
    is not a cancel, the task keeps its active/testing state and its
    place in the pipeline (the TUI's `_abort_active_runs` minus the
    viewed-task scope — a REST call always names its one task)."""
    ctx: WebContext = request.app[CTX_KEY]
    task_id = request.match_info["task_id"]
    task = _require_known(ctx, task_id)
    if task.status not in (TaskStatus.ACTIVE, TaskStatus.TESTING):
        raise _Denied(
            task, "nothing is running — a stop applies to an active or testing task"
        )
    # The worker half first (the TUI's order: the run must not persist
    # over the bookkeeping), then the manager-level markers.
    ctx.hooks.abort_task_runs(task_id)
    if not task.unfinished:
        # Idempotent with the run's own CancelledError marking (the
        # worker may be cancelled before its first step — see the TUI's
        # nudge comment for why the marker is set HERE too).
        task.unfinished = True
        task.touch()
        ctx.manager.storage.save(task)
    task.events.append(TaskEvent(kind="system", text=_STOP_EVENT_TEXT))
    task.touch()
    ctx.manager.storage.save(task)
    # No re-advance: like the TUI's ESC stop, the task stays where it is
    # (active, nothing running) until the user resumes it.
    fresh = ctx.manager.get(task_id)
    return web.json_response({"task": task_summary(fresh, ctx.manager)})


@_json_errors
async def nudge_task(request: web.Request) -> web.Response:
    """POST /tasks/{id}/nudge — the Ctrl+R semantics: abort the hung or
    stalled run and restart it in place (the agent resumes from where it
    stopped via a continuation turn, the tester gets a fresh round). The
    restart itself lives on the pipeline state (`_nudge_run`, the same
    move the stall watchdog makes) — the route only gates the status and
    refuses honestly when no restart could be scheduled."""
    ctx: WebContext = request.app[CTX_KEY]
    task_id = request.match_info["task_id"]
    task = _require_known(ctx, task_id)
    if task.status not in (TaskStatus.ACTIVE, TaskStatus.TESTING):
        raise _Denied(
            task, "a nudge restarts a running task — this one is not active/testing"
        )
    if not ctx.hooks.nudge_task_run(task_id):
        raise _Denied(task, "its run cannot be restarted right now")
    fresh = ctx.manager.get(task_id)
    return web.json_response({"task": task_summary(fresh, ctx.manager)})


# -- the bundled web client (static webui assets, wave W1) -----------------------


#: The static assets of the read-only web client live NEXT to the server
#: package (`src/drcode/webui/`), located the same way ``prompts.py``
#: locates its templates — ``Path(__file__)`` survives the frozen bundle
#: (the spec ships the directory as ``drcode/webui`` data).
_WEBUI_DIR = Path(__file__).resolve().parent.parent / "webui"

#: url path → (file name, content type). The guard middleware applies to
#: them UNCHANGED — the token rides in the query string (`/?token=…`; the
#: auth helper accepts a query token on every route), and the boot shim
#: of index.html carries it over to the referenced assets — so the
#: module invariant "no unauthenticated endpoint" survives the client.
#: ``merge.js`` (M3) is loaded BEFORE ``app.js`` (the shim sets
#: ``async=false`` to keep the order — app.js resolves the merge screen
#: through ``window.DRMerge`` at evaluation time).
_STATIC_ASSETS: dict[str, tuple[str, str]] = {
    "/": ("index.html", "text/html"),
    "/index.html": ("index.html", "text/html"),
    "/app.js": ("app.js", "text/javascript"),
    "/merge.js": ("merge.js", "text/javascript"),
    "/settings.js": ("settings.js", "text/javascript"),
    "/tabs.js": ("tabs.js", "text/javascript"),
    "/style.css": ("style.css", "text/css"),
}


async def static_asset(request: web.Request) -> web.Response:
    """Serve one file of the bundled webui (the wave-W1 read-only
    client: connect to /ws, render the §3 block stream, nothing else).
    Read from disk on every request — a few KB, a local single-user
    server — and served with ``Cache-Control: no-store`` so an editing
    session is visible on reload. A missing/broken asset degrades to a
    plain 404, never an exception into the server (principle 717651f7)."""
    entry = _STATIC_ASSETS.get(request.path)
    if entry is None:  # pragma: no cover - the router only routes the map
        return web.json_response({"error": "not found"}, status=404)
    name, content_type = entry
    try:
        body = (_WEBUI_DIR / name).read_bytes()
    except OSError:
        return web.json_response({"error": "webui asset unavailable"}, status=404)
    return web.Response(
        body=body,
        content_type=content_type,
        charset="utf-8",
        headers={"Cache-Control": "no-store"},
    )


# -- assembly --------------------------------------------------------------------


@_json_errors
async def get_task_messages(request: web.Request) -> web.Response:
    """GET /tasks/{id}/messages — the task's persistent dev transcript
    (``Task.messages``: the serialized ModelMessage dicts exactly as the
    ``<id>.transcript.json`` sidecar stores them) PLUS the task's
    recorded service/lifecycle events (``Task.events``, the TaskEvent
    log the TUI renders as the muted system lines; kept OUT of
    ``messages`` so resuming an agent never sees them). This is the
    WS channel's complement: the live stream covers the CURRENT run
    only, the recorded history of past nodes is fetched here."""
    ctx: WebContext = request.app[CTX_KEY]
    task = _require_known(ctx, request.match_info["task_id"])
    return web.json_response(
        {
            "task": task.id,
            "messages": task.messages,
            "events": [event.model_dump(mode="json") for event in task.events],
        }
    )


@_json_errors
async def get_task_header(request: web.Request) -> web.Response:
    """GET /tasks/{id}/header — the task-header strip's payload (see
    :func:`task_header`). One read per selection; the client keeps it
    live from the task_status frames, which re-anchor the ticking
    status-duration timer."""
    ctx: WebContext = request.app[CTX_KEY]
    task = _require_known(ctx, request.match_info["task_id"])
    return web.json_response(task_header(ctx, task))


@_json_errors
async def get_task_context(request: web.Request) -> web.Response:
    """GET /tasks/{id}/context — the context modal's per-agent breakdown
    (a dev / tester / resolver tab each; an agent that never ran for the
    task still gets a tab — its transcript is simply empty). The heavy
    part is the sidecar transcript parse, the same cost
    /tasks/{id}/messages already carries."""
    ctx: WebContext = request.app[CTX_KEY]
    task = _require_known(ctx, request.match_info["task_id"])
    agents = [
        _agent_context_report(ctx, task, agent)
        for agent in (AGENT_DEV, AGENT_TESTER, AGENT_RESOLVER)
    ]
    return web.json_response(
        {
            "task": task.id,
            "agents": agents,
            "cost_usd": task.cost_usd,
        }
    )


# -- statistics (the TUI Ctrl+G dialog's web counterpart) -------------------------

#: The two window sizes `?days=` accepts (the TUI dialog's "p" toggle
#: flips between exactly these; other periods are out of scope).
STATS_PERIODS: tuple[int, ...] = (14, 30)


def _day_stats_payload(day: DayStats) -> dict[str, Any]:
    """One day's funnel row: the four counters plus the on-the-fly
    averages (seconds / finished rounds — ``null`` when nothing of that
    kind finished that day, never a fake zero). The raw seconds travel,
    the human formatting stays the client's."""
    return {
        "created": day.created,
        "completed": day.completed,
        "cancelled": day.cancelled,
        "failed": day.failed,
        "avg_dev_seconds": day.dev_seconds / day.dev_rounds
        if day.dev_rounds > 0
        else None,
        "avg_testing_seconds": day.testing_seconds / day.testing_rounds
        if day.testing_rounds > 0
        else None,
        "avg_resolver_seconds": day.resolver_seconds / day.resolver_rounds
        if day.resolver_rounds > 0
        else None,
    }


def _project_stats_payload(project_root: Path, days: int) -> dict[str, Any]:
    """The project half of GET /stats: the zero-filled day window,
    oldest first — exactly the ``StatsStore.snapshot`` shape the TUI
    dialog renders its table and sparklines from."""
    return {
        "days": [
            {"date": day_key, **_day_stats_payload(day)}
            for day_key, day in StatsStore(project_root).snapshot(days)
        ],
    }


def _usage_stats_payload() -> dict[str, Any]:
    """The tokens half of GET /stats, over the SAME reads the TUI
    dialog's usage tab does: the persistent per-day/per-model store,
    the price index (CURRENT catalog prices — the recomputed column,
    not the frozen one) and the frozen-cost ledger.

    - ``days`` — newest day first, each day's model rows keyed sorted;
      an empty day is absent. Per row: the four rendered counters
      (cache_write is accounted but rendered by nobody — the TUI
      table's discipline), the day hit-rate (``null`` = no input, an
      undefined ratio must not read as 0%) and the USD cost per current
      prices (``null`` = unpriced — never 0).
    - ``totals`` — the period totals, hit-rate volume-weighted, the
      cost summed over the computable rows only (``null`` = none).
    - ``agents`` — the FROZEN-cost averages: one row per (day, role)
      with priced sessions, aggregated ACROSS the role's models ("the
      average cost of one session of an agent"), newest day first.
    """
    store = UsageStore(path=usage_file())
    days_map = store.load()
    costs_map = store.load_costs()
    prices = price_index()
    out_days: list[dict[str, Any]] = []
    totals = dict.fromkeys(FIELDS, 0)
    total_cost = 0.0
    priced_rows = 0
    for day in sorted(days_map, reverse=True):
        entry = days_map[day]
        if not entry:
            continue
        models: list[dict[str, Any]] = []
        for key in sorted(entry):
            counters = entry[key]
            for counter_field in FIELDS:
                totals[counter_field] += counters.get(counter_field, 0)
            # The usage key is "<role>/<model>"; the price index is keyed
            # by the model part (first-slash strip — the model id itself
            # may contain slashes).
            _role, _, model = key.partition("/")
            row_prices = prices.get(model)
            cost = row_cost(counters, row_prices) if row_prices else None
            if cost is not None:
                total_cost += cost
                priced_rows += 1
            models.append(
                {
                    "key": key,
                    **{f: counters.get(f, 0) for f in FIELDS},
                    "hit_rate": hit_rate(
                        counters.get("cache_read", 0), counters.get("input", 0)
                    ),
                    "cost_usd": cost,
                }
            )
        out_days.append({"date": day, "models": models})
    aggregated: dict[tuple[str, str], list[float]] = {}
    for day, entry in costs_map.items():
        for key, cell in entry.items():
            role = key.partition("/")[0]
            acc = aggregated.setdefault((day, role), [0.0, 0.0])
            acc[0] += float(cell.get("sessions", 0))
            acc[1] += float(cell.get("cost", 0.0))
    agents = [
        {
            "date": day,
            "role": role,
            "sessions": int(sessions),
            "avg_cost_usd": total / sessions,
            "total_cost_usd": total,
        }
        for (day, role), (sessions, total) in sorted(aggregated.items(), reverse=True)
        if sessions > 0
    ]
    return {
        "days": out_days,
        "totals": {
            **totals,
            "hit_rate": hit_rate(totals["cache_read"], totals["input"]),
            "cost_usd": total_cost if priced_rows else None,
        },
        "agents": agents,
    }


def _stats_payload(project_root: Path, days: int) -> dict[str, Any]:
    """Both halves in one payload — the blocking reads (stats.json, the
    usage file, the catalog behind the price index) run in a worker
    thread (:func:`get_stats` hops off the event loop for the whole
    body, the same discipline as the archive search)."""
    return {
        "project": _project_stats_payload(project_root, days),
        "usage": _usage_stats_payload(),
    }


@_json_errors
async def get_stats(request: web.Request) -> web.Response:
    """GET /stats — the statistics modal's payload (see the endpoint map).
    ``?days=`` selects the project window (14 or 30, default 14 — the
    TUI dialog's "p" toggle; anything else is a 400). The usage half is
    window-independent: it always covers the whole usage history, the
    same way the TUI's tokens tab does."""
    ctx: WebContext = request.app[CTX_KEY]
    raw = request.query.get("days", str(STATS_PERIODS[0]))
    try:
        days = int(raw)
    except ValueError:
        raise ValueError(
            f"days must be one of {', '.join(map(str, STATS_PERIODS))}"
        ) from None
    if days not in STATS_PERIODS:
        raise ValueError(f"days must be one of {', '.join(map(str, STATS_PERIODS))}")
    project_root = ctx.manager.storage.root
    payload = await asyncio.to_thread(_stats_payload, project_root, days)
    return web.json_response(payload)


def _wire_task_status_listeners(manager: TaskManager, hub: StreamHub) -> None:
    """Broadcast the task-lifecycle transitions to the WS subscribers
    (the listeners of ``task_manager.py:367-387``). The listener
    contract is sync + fast + non-raising — the hub's broadcast is all
    three (and hops onto the WS loop itself when a listener fires from
    a worker thread). The COMPLETED transition funnels through the
    STATUS listener too, so no separate completion wiring is needed."""

    def on_status(task: Task, old: TaskStatus, new: TaskStatus, origin: str) -> None:
        hub.broadcast_frame(
            {
                "event": "task_status",
                "task": task.id,
                "status": new.value,
                "old": old.value,
                "origin": origin,
            }
        )

    def on_creation(task: Task, origin: str) -> None:
        hub.broadcast_frame(
            {
                "event": "task_created",
                "task": task.id,
                "title": task.title,
                "kind": task.kind.value,
                "origin": origin,
            }
        )

    def on_removal(task_id: str) -> None:
        hub.broadcast_frame({"event": "task_removed", "task": task_id})

    manager.add_status_listener(on_status)
    manager.add_creation_listener(on_creation)
    manager.add_removal_listener(on_removal)


def make_app(ctx: WebContext) -> web.Application:
    """The aiohttp application: the guard middleware + the §5 routes +
    the /ws stream channel."""
    app = web.Application(
        middlewares=[guard_middleware], client_max_size=ATTACH_CLIENT_MAX_SIZE
    )
    app[CTX_KEY] = ctx  # type: ignore[assignment]
    app.router.add_get("/tasks", list_tasks)
    app.router.add_post("/tasks", create_task)
    # BEFORE /tasks/{task_id}: aiohttp resolves resources in registration
    # order and the dynamic /tasks/{id} would swallow the literal one.
    app.router.add_get("/tasks/search", search_task_archive)
    app.router.add_get("/stats", get_stats)
    app.router.add_get("/", static_asset)
    app.router.add_get("/index.html", static_asset)
    app.router.add_get("/app.js", static_asset)
    app.router.add_get("/merge.js", static_asset)
    app.router.add_get("/settings.js", static_asset)
    app.router.add_get("/tabs.js", static_asset)
    app.router.add_get("/style.css", static_asset)
    app.router.add_get("/tasks/{task_id}", get_task)
    app.router.add_get("/tasks/{task_id}/messages", get_task_messages)
    app.router.add_get("/tasks/{task_id}/header", get_task_header)
    app.router.add_get("/tasks/{task_id}/context", get_task_context)
    app.router.add_patch("/tasks/{task_id}", patch_task)
    app.router.add_post("/tasks/{task_id}/input", send_input)
    app.router.add_post("/tasks/{task_id}/attachments", upload_attachments)
    app.router.add_post("/tasks/{task_id}/hold", set_hold)
    app.router.add_post("/tasks/{task_id}/move", move_task)
    app.router.add_post("/tasks/{task_id}/done", mark_done)
    app.router.add_post("/tasks/{task_id}/cancel", cancel_task)
    app.router.add_delete("/tasks/{task_id}", delete_task)
    app.router.add_post("/tasks/{task_id}/stop", stop_task)
    app.router.add_post("/tasks/{task_id}/nudge", nudge_task)
    # The merge surface (wave W7 reads + M2 mutations) — handlers live
    # in merge_api.py; the lazy import keeps the merge_api → web import
    # of the guards/context away from the module-load cycle.
    from . import merge_api

    merge_api.register_merge_routes(app)
    # The project-settings surface (S1) — handlers live in
    # settings_api.py; the lazy import keeps the settings_api → web
    # import of the guards/context away from the module-load cycle.
    from . import settings_api

    settings_api.register_settings_routes(app)
    # The goals & principles registry surface (S3) — same module; the
    # stores need no wiring (manager.goals / manager.principles).
    settings_api.register_registry_routes(app)
    app.router.add_get("/ws", make_ws_handler(ctx.stream_hub or StreamHub()))
    if ctx.stream_hub is not None:
        # The task-status broadcast needs the live hub; without one
        # (tests over a bare manager) the listeners would fire into the
        # void — skip the registration instead.
        _wire_task_status_listeners(ctx.manager, ctx.stream_hub)
    return app
