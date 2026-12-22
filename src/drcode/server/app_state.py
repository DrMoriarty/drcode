"""The headless assembly of the core pipeline layers (no Textual).

The server-side counterpart of ``tui.app.DrCodeApp``'s class line —
``DrCodeApp(ChatViewLayer, ActionsLayer, PipelineLayer, App[None])`` —
with ONLY the core layers kept: :class:`ServerAppState` composes the
UI-neutral :class:`~drcode.core.pipeline.PipelineLayer` (deps, hooks,
tester, resolver, agent-run, compaction, net and core layers over
:class:`~drcode.core.state.CoreState`) and supplies the UI-layer half
of the ``CoreState`` protocol (service events, activity bookkeeping,
refresh no-ops, the chat-write surface) itself.

Everything the pipeline needs from the frontend flows through the
:class:`~drcode.server.host.ServerHost` seam (JSONL events, asyncio
timers, :class:`~drcode.core.worker_runtime.AsyncioWorkerRuntime`
workers, server-side stream blocks). There is no compositor, no
sidebar, no screens: the refresh methods are deliberate no-ops and the
chat writes are mirrored into the host's JSONL sink instead of mounted
widgets.

Deliberately NOT carried over from ``DrCodeApp.__init__`` (out of
scope for the headless shell): the worktree snapshot/removal listener
quartet and the MCP service (no MCP surface without an HTTP shell —
epic E2), the TTS speaker (voice is a UI affordance), the terminal
workarounds and every widget-typed attribute.

Typical use (see ``tests/test_server_host.py``)::

    app = ServerAppState(project_root)
    task = app.manager.create("do it", kind=TaskKind.RESEARCH)
    app.manager.storage.save(task)
    task.status = TaskStatus.ACTIVE
    app.run_agent(task.id)
    await app.wait_task_run(task.id)   # emits the "run_finished" event
"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from collections.abc import Callable
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from ..config import Config
from ..core.pipeline import PipelineLayer
from ..core.usage import CacheHitRateMonitor, SessionTokenUsage
from ..core.voice_input import VoiceInputController
from ..cost import prices_for, row_cost
from ..github import GitHubSyncState, GitHubSyncStateStore
from ..keepawake import KeepAwake
from ..models import (
    Clarification,
    PendingInput,
    Task,
    TaskEvent,
    TaskKind,
    TaskStatus,
)
from ..notifications import Notifier
from ..providers import (
    AgentRole,
    migrate_project_config,
    migrate_user_config,
)
from ..settings import ProjectSettings, ProjectSettingsStore
from ..task_env import TaskEnvironment
from ..task_manager import TaskManager
from ..usage_store import UsageStore, usage_file
from ..workflow import load_hooks
from .host import ServerHost

if TYPE_CHECKING:
    from pydantic_ai.usage import RunUsage


class ServerVoiceHost:
    """The no-dictation ``VoiceDictationHost`` of the server shell:
    voice input is a UI affordance — the controller exists (the state
    protocol requires it) but never becomes configured."""

    def __init__(self, app: ServerAppState) -> None:
        self._app = app

    def voice_settings(self) -> ProjectSettings:
        return self._app.settings

    def voice_notify(self, message: str, *, error: bool = False) -> None:
        self._app.host.host_notify(
            message, title="voice", severity="error" if error else "information"
        )

    def voice_sync_indicator(self) -> None: ...

    def voice_on_ui_thread(self, fn: Any, *args: Any, **kwargs: Any) -> None:
        # The server shell has no separate UI thread: workers already
        # run on the event loop.
        fn(*args, **kwargs)

    def voice_context_of(self, target: Any) -> tuple[str, Any]:
        return ("server", None)

    def voice_context_valid(self, target: Any, context: tuple[str, Any]) -> bool:
        return False

    def voice_insert_text(self, target: Any, text: str) -> None:
        raise RuntimeError("no text inputs on the server shell")


class ServerAppState(PipelineLayer):
    """The core pipeline assembled over a JSONL host — the headless
    single-task runner of the server shell (epic E1)."""

    @property
    def server_host(self) -> ServerHost:
        """The concrete ``ServerHost``: the pipeline layers see only the
        ``PipelineHost`` protocol (core/state.py), the server shell
        itself also drives the server-specific extensions (``emit`` /
        ``workers`` / ``close``)."""
        return cast(ServerHost, self.host)

    def __init__(
        self,
        project_root: Path,
        *,
        host: ServerHost | None = None,
    ) -> None:
        # The UI seam of the core pipeline (JSONL events, asyncio timers,
        # AsyncioWorkerRuntime workers, server-side stream blocks).
        self.host = host if host is not None else ServerHost()
        # Resolve once: a relative or symlinked root would leak into
        # storage, git and the tool sandbox (tools compare resolved
        # paths against it).
        project_root = Path(project_root).resolve()
        self.project_root = project_root
        # One-time config migrations BEFORE the config is built (both
        # idempotent, never fatal) — same order as the TUI.
        migrate_user_config()
        migrate_project_config(project_root)
        # Layered config: env > project (.env / drcode.json) >
        # ~/.config/drcode/drcode.json > defaults.
        self.config = Config(project_root=project_root)
        # Task storage: eager load (the headless shell has no "first
        # frame" to defer the archive past).
        self.manager = TaskManager(project_root)
        self._archive_load_deferred = False
        # Project-scoped preferences (<project>/.drcode/settings.json).
        self.settings_store = ProjectSettingsStore(project_root)
        self.settings: ProjectSettings = self.settings_store.load()
        # Per-task worktree isolation (project setting `task_isolation`).
        self.task_env = TaskEnvironment(project_root, self.settings)
        self._unmerged_tracking_registered = False
        # Worktree service events surface through the task's event
        # history — or a toast when the task is already gone.
        self.task_env.event_log = self._task_env_event
        # NOTE (server scope): the TUI also registers the worktree
        # snapshot/removal listeners (manager.add_*_listener) here —
        # they are UI-shell teardown affordances and stay unregistered
        # until the server shell owns task lifecycle management.
        # GitHub Issues sync bookkeeping (the sync cycles themselves
        # are driven by the TUI's periodic ticks; the headless shell
        # carries the state the pipeline's settled notification reads).
        self._github_state_store = GitHubSyncStateStore(project_root)
        self._github_state: GitHubSyncState = self._github_state_store.load()
        self._github_next_sync = time.monotonic() + 15.0
        self._github_syncing = False
        self._github_last_error: str | None = None
        # ntfy/pipeline notifications; delivery failures surface as
        # host toasts (JSONL notify events), no TTS speaker here.
        self.notifier = Notifier(
            lambda: self.settings,
            project=project_root.name,
            project_root=project_root,
            on_error=self._notify_error,
        )
        # Push-to-talk dictation: present (the protocol member is
        # non-optional) but never configured — voice is a UI affordance.
        self.voice_input = VoiceInputController(ServerVoiceHost(self))
        # Keep-awake assertion, recomputed on every pipeline transition.
        self.keepawake = KeepAwake()
        # The "queue empty" / "pipeline blocked" notifications fire on
        # state transitions only; the first evaluation just primes.
        self._notifications_primed = False
        self._purged_tasks = self.manager.purge_expired_completed(
            self.settings.completed_retention.days
        )
        # Custom team workflow (opt-in by file presence); the assignment
        # goes through CoreState.workflow's setter (the initial load
        # stays silent, like the TUI's).
        self.workflow = load_hooks(project_root)
        # External-review bookkeeping (session-scoped).
        self._review_running = False
        self._review_task_id: str | None = None
        self._review_retry_at: dict[str, float] = {}
        self._review_fail_count: dict[str, int] = {}
        self._review_poll_at = 0.0
        self._dev_done_notes: dict[str, str] = {}
        # Serializes the accept hooks (parallel slots).
        self._accept_hook_lock = asyncio.Lock()
        # Self-heal audit cache (see _hook_merge_still_owns).
        self._hook_merge_audit_ok: dict[str, datetime] = {}
        # Per-task mergedness of COMPLETED tasks' branches (refreshed by
        # the TUI's off-loop poll; the server shell leaves it empty —
        # the plain marker).
        self._merge_state: dict[str, str] = {}
        self._merge_state_epoch = 0
        self._post_merge_removal_done: set[str] = set()
        self._merge_binding_visible: bool | None = None
        self._merge_poll_done = False
        self._install_rerun_ids: list[str] = []
        self._install_rerun_running = False
        self.viewed_id: str | None = None
        # Counted run state (parallel development slots).
        self._agent_runs: dict[str, int] = {}
        self._tester_runs: dict[str, int] = {}
        # Armed-ESC confirmation bookkeeping (the pipeline reads the
        # fields; the server shell has no ESC to arm them with).
        self._esc_armed_signature: tuple | None = None
        self._esc_armed_at: float = 0.0
        self._esc_last_press: float = 0.0
        self.new_task_kind: TaskKind = TaskKind.RESEARCH
        # Per task: incremented on every run_agent() start.
        self._agent_generations: dict[str, int] = {}
        # Pending messages already drawn in the current chat view.
        self._pending_rendered: list[str] = []
        # Prompts consumed by a run but not yet transcribed.
        self._consumed_prompts: dict[str, tuple[str, list[PendingInput]]] = {}
        self._chat_has_content = False
        # Per-task tester failure/retry bookkeeping (the tester round
        # machinery reads these even when no tester ever runs).
        self._tester_fail_count: dict[str, int] = {}
        self._tester_retry_at: dict[str, float] = {}
        self._tester_net_count: dict[str, int] = {}
        self._tester_resume_round: set[str] = set()
        self._tester_overflow_retried: set[str] = set()
        self._tester_compaction_resumed: set[str] = set()
        self._tester_compaction_verdict: set[str] = set()
        # Merge-conflict resolver bookkeeping (single-slot worker).
        self._resolver_running = False
        self._resolver_task_id: str | None = None
        self._resolver_generation = 0
        self._resolver_fail_count: dict[str, int] = {}
        self._resolver_retry_at: dict[str, float] = {}
        self._resolver_net_count: dict[str, int] = {}
        self._resolver_resume_round: set[str] = set()
        self._resolver_round_baseline: dict[str, set[str]] = {}
        self._resolver_repair_round: dict[str, str] = {}
        self._resolver_repair_count: dict[str, int] = {}
        self._resolver_compaction_failed: set[str] = set()
        self._resolver_hard_limit_exhausted: set[str] = set()
        self._resolver_hard_limit_compactions: dict[str, int] = {}
        self._resolver_threshold_compactions: dict[str, int] = {}
        # Agent failure bookkeeping (session-scoped).
        self._agent_failed: set[str] = set()
        self._agent_dead: set[str] = set()
        # Deterministic-until-reconfiguration subset (max_tokens cut-off):
        # never rescued, released by a model-configuration change (see
        # invalidate_resolved_configs). Session-only.
        self._agent_config_dead: set[str] = set()
        self._failed_queue_rounds = 0
        self._failed_queue_retry_at = 0.0
        # Dependency gate.
        self._dep_gate: dict[str, dict[str, str]] = {}
        self._dep_block_notified: set[str] = set()
        # Network-retry bookkeeping for agent runs.
        self._agent_net_count: dict[str, int] = {}
        self._agent_net_retry_at: dict[str, float] = {}
        self._agent_retry_resumes: set[str] = set()
        self._agent_filter_retries: dict[str, int] = {}
        self._agent_sizer_attempted: set[str] = set()
        self._net_retries_total = 0
        # Per-role resolved model connections (see drcode.providers.resolve),
        # cached and invalidated together with the run-start pins.
        self._resolved_configs: dict[AgentRole, Config] = {}
        self._resolved_model_keys: dict[AgentRole, str] = {}
        self._pinned_resolutions: dict[AgentRole, tuple[Config, str]] = {}
        self._last_agent_model_keys: dict[str, str] = {}
        # Token usage: session totals + the persistent per-day store +
        # the cache hit-rate watchdog.
        self._session_usage = SessionTokenUsage()
        self._usage_store = UsageStore(path=usage_file())
        self._cache_hit_monitor = CacheHitRateMonitor(self._cache_hit_alert)
        # New-task form / goal-capture bookkeeping (read by the run
        # loop's pending-input handling).
        self._new_task_mode = False
        self._new_task_prev_id: str | None = None
        self._editing_task_id: str | None = None
        self._new_task_goal_id: str | None = None
        self._goal_capture_context: tuple[str | None, str | None] = (None, None)
        # Sidebar/todo-panel render snapshots (the server never renders;
        # the fingerprints stay empty so the pollers are no-ops).
        self._sidebar_snapshot: tuple = ()
        self._todo_snapshot: tuple = ()
        self._collapsed_sections: set[str] = set()
        self._expanded_sections: set[str] = set()
        self._completed_limit: int | None = None
        self._tasks_dir_snapshot: tuple[int, int] | None = None
        self._startup_finished = True
        self._start_pipeline_after_load = False
        # Per-run activity bookkeeping (parallel slots).
        self._last_activity: dict[str, float] = {}
        self._current_tool: dict[str, str | None] = {}
        self._tps_samples: dict[str, deque[tuple[float, int]]] = {}
        # Header connection indicator base state (the core probe writes
        # it; _render_model_status is a no-op here).
        self._conn_label = "○ checking…"
        self._conn_role: AgentRole | None = None
        self._last_probe_ms: int | None = None
        self._probe_fail_streak = 0
        self._tester_generation = 0
        # Live context-fill readings per task.
        self._live_ctx_tokens: dict[str, int] = {}
        self._evicted_ctx_tokens: dict[str, int] = {}
        self._live_ctx_tester: dict[str, int] = {}
        self._live_ctx_resolver: dict[str, int] = {}
        # Compaction gate bookkeeping (dev transcript).
        self._compaction_failed: set[str] = set()
        self._compaction_transient_cooldown: dict[str, int] = {}
        self._compaction_transient_streak: dict[str, int] = {}
        self._last_compaction_llm_transient = False
        self._hard_limit_exhausted: set[str] = set()
        self._hard_limit_compactions: dict[str, int] = {}
        self._threshold_compactions: dict[str, int] = {}
        self._threshold_under_obs: dict[str, int] = {}
        # The same for the tester ROUND gate.
        self._tester_compaction_failed: set[str] = set()
        self._tester_hard_limit_exhausted: set[str] = set()
        self._tester_hard_limit_compactions: dict[str, int] = {}
        self._tester_threshold_compactions: dict[str, int] = {}
        # Background compaction (session-only held state).
        self._background_compactions: dict[str, Any] = {}
        self._background_compaction_jobs: set[asyncio.Task[None]] = set()
        self._background_compaction_failed: set[str] = set()
        # Chat-view epoch: bumped by view_task(); the streaming loop
        # compares it with each block's stream_epoch.
        self._chat_epoch = 0
        # The host stamps every new stream block with the CURRENT epoch
        # (the pipeline re-assigns the same value right after; the hub's
        # block_new WS frame must not carry a stale 0).
        self.server_host.chat_epoch_provider = lambda: self._chat_epoch
        # Chat batch drain (the server mounts nothing — the fields stay
        # in their neutral state so the drain bookkeeping never fires).
        self._chat_batching = False
        self._chat_drain_at = 0.0
        self._chat_drain_rekicks = 0
        self._chat_drain_diag_at = 0.0
        # Delta re-render bookkeeping (the server has no delta view).
        self._rendered_count: int | None = None
        self._rendered_prefix: tuple[tuple[str, ...], ...] = ()
        # Clarification rendering bookkeeping.
        self._rendered_clarification: Clarification | None = None
        self._clarification_picks: dict[int, str] = {}
        self._clarification_multi: dict[int, set[int]] = {}
        self._footer_bindings_fp: tuple | None = None
        # Tool-call registry of the live runs (the server's plain-dict
        # counterpart of the TUI's _active_tools; values hold the same
        # (task_id, call_text, block) shape with an Any-typed block).
        self._active_tools: dict[
            tuple[str, str, int], dict[str, tuple[str, str, Any]]
        ] = {}

    # -- headless run driver ---------------------------------------------------

    def start_task_run(self, task_id: str) -> None:
        """Dispatch the task's development agent run (the run_agent
        worker goes through the host's AsyncioWorkerRuntime)."""
        self.run_agent(task_id)

    async def wait_task_run(self, task_id: str) -> None:
        """Await the task's agent-run worker group and emit the
        ``run_finished`` JSONL event with the task's final status."""
        await self.server_host.workers.wait_group(f"agent-{task_id}")
        task = self.manager.get(task_id)
        self.server_host.emit(
            "run_finished",
            task_id=task_id,
            status=task.status.value,
            pending_input=bool(task.pending_input),
        )

    def shutdown(self) -> None:
        """Teardown: release the keep-awake assertion, cancel every
        in-flight worker and close the JSONL sink."""
        self.keepawake.stop()
        self.server_host.close()

    # -- host glue (the small UI callbacks the TUI wires up) -------------------

    def _notify_error(self, text: str) -> None:
        self.host.host_notify(text, title="error", severity="error")

    def _task_env_event(self, task_id: str, text: str) -> None:
        try:
            task = self.manager.get(task_id)
        except KeyError:  # task deleted while its worktree reported
            self.host.host_notify(text, title="worktree")
            return
        self._show_event(task, text, kind="worktree")

    # -- service events (the ChatTimelineLayer counterpart) --------------------

    def _log_event(self, task: Task, text: str, *, kind: str = "system") -> None:
        """Persist a service event into the task's event log (never the
        model context) and mirror it into the JSONL sink."""
        task.events.append(TaskEvent(kind=kind, text=text))
        task.touch()
        self.manager.storage.save(task)
        self.server_host.emit(
            "event",
            task_id=task.id,
            kind=kind,
            text=text,
        )

    def _show_event(self, task: Task, text: str, *, kind: str = "system") -> None:
        self._log_event(task, text, kind=kind)

    def _show_event_once(self, task: Task, text: str, *, kind: str = "system") -> None:
        """`_show_event` deduplicated per task and wording."""
        if not any(e.text == text for e in task.events):
            self._show_event(task, text, kind=kind)

    def _isolation_pin_note(self, task: Task, *, save: bool) -> None:
        """Run-boundary bookkeeping for the isolation pin (the
        ChatTimelineLayer logic, minus the chat rendering)."""
        pin = task.isolation_pinned
        if pin is None:
            return
        if pin != self.task_env.active:
            text = (
                "Task pinned to worktree isolation (the setting is now off)."
                if pin
                else "Task pinned to the project directory (worktree "
                "isolation is now on)."
            )
            if not any(e.text == text for e in task.events):
                self._show_event(task, text)
            return
        if save:
            task.touch()
            self.manager.storage.save(task)

    # -- chat surface (the ChatViewLayer counterpart, JSONL-mirrored) ----------

    def view_task(self, task_id: str) -> None:
        """Switch the "open" chat view: on the server this only moves
        the bookkeeping (viewed_id, chat epoch) and emits a ``view``
        event — there is no DOM to rebuild. The event carries the new
        epoch so the WS layer can translate it into ``view_reset``."""
        self.viewed_id = task_id
        self._chat_epoch += 1
        self._invalidate_chat_delta()
        self.server_host.emit("view", task_id=task_id, epoch=self._chat_epoch)

    def _write_chat(
        self,
        content: Any,
        *,
        expand: bool = False,
        note: Any = None,
    ) -> None:
        """Mount a chat block / write a line. Streamed blocks mirror
        their own events (block_*), so only plain-text writes are
        mirrored here."""
        self._chat_has_content = True
        if isinstance(content, str):
            self.server_host.emit("chat_write", text=content)

    def _write_history_line(self, role: str, text: str, at: Any = None) -> Any:
        self.server_host.emit("history_line", role=role, text=text)
        return None

    def _write_clarification(self, clarification: Clarification) -> None:
        self._rendered_clarification = clarification
        try:
            payload: Any = clarification.model_dump(mode="json")
        except Exception:  # noqa: BLE001 - visibility never fatal
            payload = str(clarification)
        # The task stamp lets the WS hub address the frame (the JSONL
        # envelope itself is task-agnostic); the open chat view IS the
        # task here — the pipeline writes the package only when the
        # viewed task is the one that asked.
        self.server_host.emit(
            "clarification", task_id=self.viewed_id, clarification=payload
        )

    def _try_delta_view(self, task_id: str) -> bool:
        return False

    def _invalidate_chat_delta(self) -> None:
        self._rendered_count = None
        self._rendered_prefix = ()

    def _drop_stream_preview(self, task_id: str, generation: int) -> None:
        self._clear_stream_label()

    def _clear_stream_label(self) -> None:
        self.server_host.emit("stream_label_cleared")

    # -- tool-call registry (the ActivityView counterpart, plain dict) ---------

    def _tool_call_started(
        self,
        run_key: tuple[str, str, int],
        task_id: str,
        call_id: str,
        call_text: str,
        block: Any,
    ) -> None:
        self._active_tools.setdefault(run_key, {})[call_id] = (
            task_id,
            call_text,
            block,
        )

    def _tool_call_finished(self, call_id: str) -> None:
        for tools in self._active_tools.values():
            entry = tools.pop(call_id, None)
            if entry is not None:
                return

    def _stop_run_tools(self, run_key: tuple[str, str, int]) -> None:
        self._active_tools.pop(run_key, None)

    def _abort_task_runs(self, task_id: str) -> None:
        """Stop every in-flight run of ONE task (agent and tester
        groups; the tester/resolver bookkeeping mirrors the TUI's
        cancel action minus the status transition — the caller owns
        it)."""
        if task_id in self._agent_runs:
            self.server_host.workers.cancel_group(f"agent-{task_id}")
            self._agent_runs.pop(task_id, None)
            self._current_tool[task_id] = None
        if task_id in self._tester_runs:
            self.server_host.workers.cancel_group(f"tester-{task_id}")
            self._tester_runs.pop(task_id, None)
            self._current_tool[task_id] = None
        self._tester_fail_count.pop(task_id, None)
        self._tester_retry_at.pop(task_id, None)
        self._tester_net_count.pop(task_id, None)
        self._tester_resume_round.discard(task_id)
        self._tester_compaction_resumed.discard(task_id)
        self._tester_compaction_verdict.discard(task_id)

    #: The delay between the nudge's abort and the restart (the TUI's
    #: `_NUDGE_RESTART_DELAY`: the cancelled worker must unwind first).
    _NUDGE_RESTART_DELAY = 1.0

    def _nudge_run(self, task: Task, *, source: str = "watchdog") -> bool:
        """The Ctrl+R / stall-watchdog move, the TUI's `activity_view.
        _nudge_run` counterpart: abort the hung or stalled run for
        `task` (if one is in flight) and schedule its restart — the agent
        resumes via a continuation turn (no text is re-sent; the
        `unfinished` marker set HERE survives a worker cancelled before
        its first step), the tester gets a fresh round via the pipeline
        gate. Only this task's run is touched — parallel slots keep the
        other tasks' runs alive. `source` only picks the service event's
        wording. Returns whether a restart was scheduled."""
        scheduled = False
        if task.status is TaskStatus.ACTIVE:
            if task.id in self._agent_runs:
                self.server_host.workers.cancel_group(f"agent-{task.id}")
                self._agent_runs.pop(task.id, None)
                self._current_tool[task.id] = None
                self._clear_stream_label()
            if not task.unfinished:
                # Mark the interrupted attempt HERE, not only in the run's
                # CancelledError handler: the worker may be cancelled
                # before its first step or inside its setup window — the
                # handler then never runs and the restarted run finds no
                # resume marker. Idempotent with the handler's own marking.
                task.unfinished = True
                task.touch()
                self.manager.storage.save(task)
            # A nudge restart is an explicit RESTART of the run: the
            # delegate_research budget starts over (a nudged task stays
            # ACTIVE, so the promote_next reset never fires for it).
            task.subagent_slots_used = 0
            task.subagent_slot_refunds = 0
            task.web_fetch_used = 0
            # A fresh start drops the previous run's network-retry state
            # AND defuses an already-armed retry timer (incident
            # #46c6314d: the stale timer killed the fresh run mid-tool).
            self._agent_net_retry_at.pop(task.id, None)
            self._agent_net_count.pop(task.id, None)
            self._agent_retry_resumes.discard(task.id)
            self._agent_filter_retries.pop(task.id, None)
            task.touch()
            self.manager.storage.save(task)
            self._schedule_pipeline_timer(
                self._NUDGE_RESTART_DELAY,
                partial(self.run_agent, task.id),
            )
            scheduled = True
        elif task.status is TaskStatus.TESTING:
            if task.id in self._tester_runs:
                self.server_host.workers.cancel_group(f"tester-{task.id}")
                self._tester_runs.pop(task.id, None)
                self._current_tool[task.id] = None
            self._schedule_pipeline_timer(self._NUDGE_RESTART_DELAY, self._advance)
            scheduled = True
        elif task.id in self._tester_runs:
            # The run hung AFTER its useful work: set_verification already
            # flipped the task to COMPLETED mid-run. Nothing to restart —
            # but the hung worker keeps its tester registration, which
            # blocks the whole pipeline (_advance is a no-op while testing
            # runs), so it must be aborted and the pipeline re-advanced.
            self.server_host.workers.cancel_group(f"tester-{task.id}")
            self._tester_runs.pop(task.id, None)
            self._current_tool[task.id] = None
            self._schedule_pipeline_timer(self._NUDGE_RESTART_DELAY, self._advance)
            scheduled = True
        if scheduled:
            self._show_event(
                task,
                "run aborted after stall — restarting (it resumes from where it "
                "stopped)"
                if source == "watchdog"
                else "run restarted by Ctrl+R (it resumes from where it stopped)",
            )
        return scheduled

    def _poll_stall(self) -> None:
        """No periodic watchdog on the server shell yet (the TUI's 1 s
        poll owns it)."""

    # -- header / activity rendering (no-ops: the JSONL events ARE the view) ---

    def refresh_sidebar(self) -> None: ...

    def _show_all_section_rows(self, section: str) -> None: ...

    def refresh_status(self) -> None: ...

    def refresh_task_status(self) -> None: ...

    def refresh_todo_panel(self) -> None: ...

    def _todo_fingerprint(self) -> tuple: ...

    def _poll_activity(self) -> None: ...

    def _render_activity(
        self, status: str, detail: str, state: str | None = None
    ) -> None: ...

    def _render_model_status(self) -> None: ...

    def _active_header_role(self) -> AgentRole:
        """The role whose model connection the indicator shows (the
        header_view logic: research > coder > tester > resolver)."""
        for run_task_id in self._agent_runs:
            try:
                run_task = self.manager.get(run_task_id)
            except KeyError:
                continue
            if run_task.kind is TaskKind.RESEARCH:
                return AgentRole.RESEARCH
        if self._agent_runs:
            return AgentRole.CODING
        if self.tester_running:
            return AgentRole.TESTER
        if self._resolver_running:
            return AgentRole.RESOLVER
        return AgentRole.CODING

    def _touch_activity(
        self,
        task_id: str,
        tool: str | None = None,
        *,
        done: bool = False,
        bookkeeping: bool = False,
    ) -> None:
        """Record a sign of life from the run of `task_id` (the
        activity_view logic verbatim, minus the rendering)."""
        now = time.monotonic()
        if bookkeeping:
            limit = self.settings.stall_nudge.minutes
            stamped = self._last_activity.get(task_id)
            if stamped is not None and (limit is None or now - stamped < limit * 60):
                return
        self._last_activity[task_id] = now
        if done:
            self._current_tool[task_id] = None
        elif tool is not None:
            self._current_tool[task_id] = tool

    # -- usage accounting (the header_view logic, minus the rendering) ----------

    def _record_session_usage(
        self,
        usage: RunUsage | None,
        role: AgentRole,
        model_id: str,
        task_id: str | None = None,
    ) -> None:
        if usage is None:
            return
        self._session_usage.add(usage)
        cost: float | None = None
        try:
            prices = prices_for(model_id)
            if prices is not None:
                cost = row_cost(
                    {
                        "input": usage.input_tokens or 0,
                        "output": usage.output_tokens or 0,
                        "cache_read": usage.cache_read_tokens or 0,
                    },
                    prices,
                )
            self._usage_store.record(role, model_id, usage, cost=cost, task_id=task_id)
        except Exception:  # noqa: BLE001, S110 - statistics never fatal
            pass
        if cost is not None and task_id:
            try:
                cost_task = self.manager.get(task_id)
                cost_task.cost_usd += cost
                self.manager.storage.save_metadata(cost_task)
            except Exception:  # noqa: BLE001, S110 - statistics never fatal
                pass


# -- `drcode serve`: the E1 pipeline inside a server process (epic E2) ----------

#: The periodic pipeline tick of the server process (the TUI's 1 s poll
#: drives the same `_advance()` gate; the REST mutations only SCHEDULE an
#: advance — the tick is what keeps retry backoffs, the failed-queue
#: rescue and the queue promotion moving without any UI event).
_SERVE_TICK_SECONDS = 1.0


async def run_serve(project_root: Path) -> None:
    """Run the assembled headless pipeline (E1) inside the server process
    and open the REST surface over it.

    Builds a :class:`ServerAppState` (the full core pipeline over a JSONL
    host), wraps its manager + post-mutation triggers into a
    :class:`~drcode.server.web.WebContext` and serves the aiohttp app on
    ``127.0.0.1:<ephemeral>``. The port and the per-run token are printed
    to stdout — the spawning process reads exactly those two lines.

    The REST mutations schedule their re-advance onto THIS loop via
    ``loop.call_soon`` (the `schedule_advance` pattern): a mutation
    applies on the loop thread (aiohttp handlers run there), the
    pipeline gate fires right after the handler returns. A 1 s tick
    re-enters ``_advance()`` unconditionally — retry backoffs and queue
    promotion must move without any request arriving. SIGTERM (and
    SIGINT, via ``asyncio.run``) cancels the loop: the runner is closed
    and every in-flight worker is torn down through
    :meth:`ServerAppState.shutdown`.
    """
    import signal

    from aiohttp import web

    from .auth import generate_token
    from .web import WebContext, WebHooks, make_app

    state = ServerAppState(project_root)
    loop = asyncio.get_running_loop()

    # The schedule_advance seam: hop onto the pipeline's loop (the aiohttp
    # handlers already run there; call_soon is the deferred nudge, and the
    # never-raise discipline lives in WebHooks itself).
    def on_loop(fn: Callable[[], None]) -> None:
        loop.call_soon(fn)

    def on_loop_task(fn: Callable[[str], None], task_id: str) -> None:
        loop.call_soon(fn, task_id)

    def on_resolver(task_id: str) -> str | None:
        """The guard-wrapped resolver trigger for the merge surface's
        POST /tasks/{id}/merge/resolver: the same refusal guard as the
        automatic marker, the reason returned to the HTTP caller (the
        TUI's `launch_resolver` announces it as a toast instead). Runs
        on the loop — `run_resolver` is a worker spawn, not a blocking
        call."""
        reason = state._resolver_start_refusal(task_id)
        if reason is None:
            state.run_resolver(task_id)
        return reason

    ctx = WebContext(
        token=generate_token(),
        manager=state.manager,
        stream_hub=state.server_host.stream_hub,
        task_env=state.task_env,
        resolver=on_resolver,
        settings=state.settings,
        settings_store=state.settings_store,
        hooks=WebHooks(
            advance=lambda: on_loop(state._advance),
            restart_run=lambda task_id: on_loop_task(state.run_agent, task_id),
            abort_runs=lambda task_id: on_loop_task(state._abort_task_runs, task_id),
            # The nudge hook runs INLINE (not call_soon): the route needs
            # the bool answer, and the handlers already run on this loop —
            # `_nudge_run` only cancels worker groups and schedules the
            # restart via host_set_timer, nothing blocks.
            nudge=lambda task_id: state._nudge_run(
                state.manager.get(task_id), source="manual"
            ),
        ),
    )

    runner = web.AppRunner(make_app(ctx), access_log=None)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = runner.addresses[0][1]
    # The stdout contract: the spawning process reads the URL and the
    # token from exactly these two lines.
    print(f"drcode serve: http://127.0.0.1:{port}", flush=True)
    print(f"drcode serve: token {ctx.token}", flush=True)

    main_task = asyncio.current_task()
    try:
        loop.add_signal_handler(signal.SIGTERM, main_task.cancel)  # type: ignore[arg-type]
    except NotImplementedError:  # pragma: no cover - Windows
        pass
    try:
        while True:
            await asyncio.sleep(_SERVE_TICK_SECONDS)
            if not state.host.host_active:
                break
            # The unconditional pipeline tick: promotion, tester rounds,
            # retry backoffs, keep-awake — everything `_advance` owns.
            state._advance()
            state._poll_stall()
    finally:
        await runner.cleanup()
        state.shutdown()


def serve_from_cli(project_root: Path) -> int:
    """The `drcode serve` entry point: block on the server until the
    process is interrupted; returns the process exit code."""
    try:
        asyncio.run(run_serve(project_root))
    except (KeyboardInterrupt, asyncio.CancelledError):
        # The graceful-stop path (SIGINT via asyncio.run, SIGTERM via the
        # handler in run_serve): the runner and the workers are already
        # torn down by run_serve's finally block — exit cleanly, no
        # CancelledError traceback on stderr.
        pass
    return 0
