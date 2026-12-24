"""Task state machine: creation, queue, activation, re-activation."""

from __future__ import annotations

import asyncio
import sys
import threading
from collections.abc import Callable, Iterable, Mapping
from datetime import timedelta
from pathlib import Path
from typing import ClassVar

from .description_linter import verification_section_of
from .goals import GoalStore
from .models import (
    Clarification,
    DeadEndReport,
    Goal,
    GoalStatus,
    GoalType,
    ImageAttachment,
    PendingInput,
    Task,
    TaskEvent,
    TaskKind,
    TaskStatus,
    VerificationStatus,
    _now,
    ensure_aware,
)
from .principles import PrincipleStore
from .redact import scrub_jsonl_file, scrub_task
from .settings import ProjectSettingsStore
from .stats import StatsStore
from .storage import Storage
from .tools import remove_scratch
from .transcript import (
    all_user_prompts,
    backdate_user_prompt,
    is_pending_retry,
    serialize_messages,
)
from .workflow import ensure_workflow_examples

# Status-change observer: (task, old status, new status, origin). Origin is
# "user" when the transition was directly initiated by the user sitting at
# the computer (typing a message, cancelling, holding, pressing Done) and
# "system" when the pipeline changed it on its own (auto-completion,
# promotion, the tester's verdict, an agent error). Listeners must never
# raise: a broken observer must not break the state machine.
StatusListener = Callable[[Task, TaskStatus, TaskStatus, str], None]

# Removal observer: (task id) — fired AFTER the task is gone (cancelled or
# deleted, including the retention auto-cleanup), so per-task resources
# (the optional worktree, see drcode.task_env) can be torn down. Sync,
# like the status listeners: must be fast and non-raising.
RemovalListener = Callable[[str], None]

# Completion observer: (task, old status, origin) — fired on every
# transition INTO COMPLETED (research done, the tester's verdict, a
# no-tester or review-accept finalization; a cancel completes too and may
# fire both a removal and a completion observer). Sync, like the other
# observers: must be fast and non-raising.
CompletionListener = Callable[[Task, TaskStatus, str], None]


def _kill_task_background_jobs(task_id: str) -> None:
    """Kill the task's running background shell job, if any (deferred
    import: keeps background_jobs off the TUI cold-start path).

    Called at every completion transition (mark_done, the no-verification
    completion, cancel): the run that owned the handle is gone — nobody
    will ever check it again, and the detached process (with its whole
    group) must not outlive the task. Best-effort and non-raising, like
    every cleanup here."""
    try:
        from .background_jobs import kill_task_jobs

        kill_task_jobs(task_id)
    except Exception:  # noqa: BLE001, S110 - a cleanup job must never crash anything
        pass


def _remove_scratch_background(task: Task, storage: Storage | None = None) -> None:
    """remove_scratch off the UI thread when one is under us: the
    completion paths run on the Textual event loop, and deleting a large
    /tmp/drcode/<id> tree synchronously froze the whole UI for the
    deletion's duration. Called without a running loop (plain sync
    callers, worker threads like the tester's set_verification tool) the
    removal runs inline — it is off the UI thread there already.

    With `storage` passed, the task's attachment directory (the image
    files behind `PendingInput.attachments`) is removed with the scratch.

    Re-queue race guard: a task that was re-queued (new input on the
    completed task) while the deletion was pending may already use a
    freshly created scratch directory — a non-COMPLETED status skips the
    removal (the task's own completion/cleanup removes it later)."""

    def _run() -> None:
        try:
            if task.status is not TaskStatus.COMPLETED:
                return
            remove_scratch(task.id)
            if storage is not None:
                # The attached images live in the task's own directory and
                # are never needed again once the task is completed: their
                # (consumed) copies are inside the transcript or were
                # dropped at the compaction.
                storage.delete_attachments(task.id)
        except Exception:  # noqa: BLE001, S110 - a cleanup job must never crash anything
            pass

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        _run()
        return
    threading.Thread(
        target=_run, name=f"drcode-scratch-remove-{task.id}", daemon=True
    ).start()


def validate_dependencies(
    tasks: Mapping[str, Task], task_id: str | None, deps: Iterable[str]
) -> list[str]:
    """Normalize and validate a `depends_on` list for `task_id`.

    Strips whitespace and leading '#' markers, drops empties and
    duplicates; every id must exist in `tasks`, and the task must not
    depend on itself. When `task_id` is not None (i.e. the task already
    exists — creation-time validation passes None, self-reference is
    impossible then), the new edges are also checked for cycles over the
    full depends_on graph.

    Returns the cleaned id list; raises ValueError on any violation —
    callers (the new-task form, the command palette) surface the message.
    Deliberately tolerant at LOAD time: a bad id in a stored task file must
    never break reading it, validation happens on write only.
    """
    cleaned: list[str] = []
    for raw in deps:
        # A leading '#' is accepted: users paste ids copied from the UI or
        # from task text, where they are written as "#<id>" so the link
        # renders. Ids themselves never contain '#'.
        dep = raw.strip().lstrip("#").strip()
        if not dep:
            continue
        if dep == task_id:
            raise ValueError("a task cannot depend on itself")
        if dep not in tasks:
            raise ValueError(f"unknown task id: {dep}")
        if dep not in cleaned:
            cleaned.append(dep)
    if task_id is not None and cleaned:
        graph = {tid: list(t.depends_on) for tid, t in tasks.items()}
        graph[task_id] = cleaned
        # A cycle can only involve the edge(s) just added (existing lists
        # were validated the same way on write): the new dependency chain
        # must not lead back to the task itself.
        seen: set[str] = set()
        stack = list(cleaned)
        while stack:
            node = stack.pop()
            if node == task_id:
                raise ValueError("dependency cycle detected")
            if node in seen:
                continue
            seen.add(node)
            stack.extend(graph.get(node, ()))
    return cleaned


class TaskManager:
    def __init__(self, project_root: Path, *, defer_load: bool = False) -> None:
        self.storage = Storage(project_root)
        # Sidecar-transcript LRU eviction (see Storage.transcript_cache_limit):
        # the storage detects the overage, the manager owns the Task objects
        # and only an idle COMPLETED task's transcripts may be dropped.
        self.storage.set_evict_hook(self._evict_transcript)
        # Long-lived product goals (<project>/.drcode/goals/<id>.json): the
        # passive roadmap registry the research agent plans against. Lives
        # on the manager so both the agent tools and the TUI reach the same
        # in-memory state through `manager.goals`.
        self.goals = GoalStore(project_root)
        # Architecture principles (<project>/.drcode/architecture/<id>.json):
        # the team-shared rules registry the research agent reads via
        # list_principles/read_principle. Same story as the goals: lives on
        # the manager so the agent tools and any future UI share one
        # in-memory state.
        self.principles = PrincipleStore(project_root)
        # Project statistics (<project>/.drcode/stats.json): the day
        # buckets are folded at event time (creation, a transition into
        # COMPLETED, a finished ACTIVE/TESTING stay) — never recomputed
        # from the archive, so the retention cleanup cannot disturb them.
        # Built BEFORE the tasks load: the startup demotion of a stale
        # ACTIVE task closes out its last development stay into the store.
        self.stats = StatsStore(project_root)
        # Scaffold the workflow templates (.drcode/workflow.py.example,
        # .drcode/git-workflow.md.example) — idempotent, never overwrites.
        ensure_workflow_examples(project_root)
        self._status_listeners: list[StatusListener] = []
        # Observers of task removal (cancel/delete/purge): the optional
        # worktree environment cleans its per-task resources here.
        self._removal_listeners: list[RemovalListener] = []
        # Observers of the transition into COMPLETED (see
        # CompletionListener): the optional worktree environment removes
        # the task's worktree directory here under `worktree_removal:
        # on_completion`.
        self._completion_listeners: list[CompletionListener] = []
        # Observers of task creation (create()) — e.g. the voice
        # announcements hook for tester-created bug reports.
        self._creation_listeners: list[Callable[[Task, str], None]] = []
        # Frozen eviction-hint texts (agent_tools.eviction_dynamic_instructions),
        # keyed by task id: a dynamic-instructions block lives in the SYSTEM
        # zone of the prompt, so its text must stay byte-identical between
        # the requests of an activation — any divergence invalidates the
        # server-side prefix cache from the very top (on a local llama.cpp
        # slot that is a full prompt reprocess per request). Cleared by the
        # hint itself when the conditions stop holding.
        self._eviction_hints: dict[str, str] = {}
        # Serializes reload_new_tasks() and the deferred archive load: both
        # run on the app thread and on worker threads — two concurrent
        # scans must not load the same new file twice.
        self._disk_lock = threading.Lock()
        # Whether the archive has been read (see load / _load_archive).
        self._loaded = False
        self.tasks: dict[str, Task]
        # Monotonic queue-position counter: bumped when a task is explicitly
        # re-positioned in the queue (kind change to bug → head, to feature
        # → tail). Older tasks without a stamp get one in created_at order,
        # so the stamp reproduces the historical ordering exactly.
        self._queue_seq = 0
        if defer_load and (
            self.storage.archive_file_count() > self.LARGE_ARCHIVE_FILE_THRESHOLD
        ):
            # Large archive: leave it unread for now — the TUI paints its
            # first frame and calls load() from a worker thread afterwards
            # (see DrCodeApp._finish_startup). The dict stays empty until
            # then; every consumer is either gated on `loaded` or safe on
            # an empty dict.
            self.tasks = {}
        else:
            self._load_archive()
        # Goal-progress loop closure: every transition INTO COMPLETED of a
        # task with a goal reference appends the "цель Y: n/m задач
        # завершено" service event to the task's own chat log (registered
        # FIRST so a caller-registered listener that raises cannot suppress
        # it — listeners are individually guarded anyway).
        self.add_completion_listener(self._goal_progress_event)
        # Auto-lifecycle of the goal itself (registered AFTER the progress
        # event, so the "n/m" line lands in the chat before the auto-done
        # line): when the LAST linked task honestly completes, the goal
        # moves to DONE on its own.
        self.add_completion_listener(self._goal_auto_done)
        # Dead-end cascade (deterministic, LLM-free): a task completed with
        # a recorded dead-end report parks its DIRECT dependents (1st level
        # only — grandchildren stay put and remain blocked by the ordinary
        # depends_on gate) in AWAITING_CLARIFICATION with a single "Да,
        # выполнить задачу" option, so the human decides whether the
        # incomplete dependency is acceptable. Registered after the goal
        # listeners (their bookkeeping concerns the completed task itself),
        # before the irreversible secret scrub.
        self.add_completion_listener(self._dead_end_dependents_clarification)
        # Secret scrubbing (drcode.redact): the ONE-WAY redaction of the
        # agreed deterministic secret patterns on every entry into
        # COMPLETED — transcripts, metadata copies, the compaction
        # archive and the search index. Registered after the goal
        # listeners (human-facing bookkeeping first, the irreversible
        # scrub last).
        self.add_completion_listener(self._redact_secrets_on_completion)
        # Statistics: every creation (user, agent bug report, GitHub
        # import — it all funnels through create()) bumps the day's
        # "created" counter.
        self.add_creation_listener(self._stats_created)

    # Archives above this many metadata files load DEFERRED when the
    # caller asks for it (defer_load): reading ~900 task files costs
    # seconds (and tens on a cold file-system cache) — too long for the
    # pre-paint path. Below the threshold the load is milliseconds and
    # every consumer keeps the synchronous contract.
    LARGE_ARCHIVE_FILE_THRESHOLD: ClassVar[int] = 200

    @property
    def loaded(self) -> bool:
        """Whether the task archive has been read (False only between a
        deferred construction and the load() call)."""
        return self._loaded

    def load(self) -> None:
        """Read the task archive (deferred construction only).

        Idempotent, thread-safe: the TUI calls it from a worker thread
        after the first frame; whatever tasks were created in-memory in
        the meantime (the user managed to submit a new task during the
        load window) survive the wholesale replace and are re-stamped to
        the queue tail — they are the newest tasks. All startup
        bookkeeping (queue_seq backfill, stale-ACTIVE demotion, legacy
        migrations) runs here exactly as in the eager path, so the first
        promotion still sees a fully normalized archive."""
        if self._loaded:
            return
        with self._disk_lock:
            if self._loaded:
                return
            created_in_window = self.tasks
            self._load_archive()
            for task_id, task in created_in_window.items():
                # The in-memory object wins (the reload_new_tasks contract:
                # in-memory state is never overwritten from disk) and is
                # re-stamped to the queue tail: its stamp was counted from
                # the zero pre-load counter and would collide with (and
                # sort above) the loaded archive's stamps. The window
                # tasks ARE the newest tasks; the tail is theirs.
                task.queue_seq = self._next_queue_seq()
                self.tasks[task_id] = task
                self.storage.save(task)
            self.storage.bump_metadata_epoch()

    def _load_archive(self) -> None:
        """Read the whole archive and run the startup bookkeeping that must
        land before the first promotion. Not for direct external use —
        use load() (or the eager __init__ path)."""
        self.tasks = {t.id: t for t in self.storage.load_all()}
        self._queue_seq = max(
            self._queue_seq,
            max(
                (t.queue_seq for t in self.tasks.values() if t.queue_seq is not None),
                default=0,
            ),
        )
        for t in sorted(self.tasks.values(), key=lambda t: ensure_aware(t.created_at)):
            if t.queue_seq is None:
                t.queue_seq = self._next_queue_seq()
                self.storage.save(t)
        # On startup at most one task may have been active when the app
        # closed. The demotion also stamps task.unfinished: the process
        # died mid-run, so nothing could set the interrupted-attempt
        # marker — without it the task sits in the queue forever
        # (promote_next only activates tasks with pending_input or
        # unfinished) instead of auto-resuming.
        for t in self.tasks.values():
            if t.status is TaskStatus.ACTIVE:
                self._close_out_stale_active(t)
                t.unfinished = True
                t.status = TaskStatus.QUEUED
                self.storage.save(t)
        self._loaded = True

    def _next_queue_seq(self) -> int:
        self._queue_seq += 1
        return self._queue_seq

    def _stats_created(self, task: Task, origin: str) -> None:
        """Creation listener folding the "created" counter into the
        project statistics (see drcode.stats)."""
        self.stats.record_created()

    def _close_out_stale_active(self, task: Task) -> None:
        """Fold the interrupted ACTIVE stay of a task found ACTIVE at
        startup into the statistics (the demotion loop bypasses
        fire_status_change — it must stay silent: no notifications for a
        restart artifact). Same dwell attribution as a live transition:
        the whole chunk goes to the day it is closed out on."""
        now = _now()
        if task.status_changed_at is not None:
            dwell = (now - task.status_changed_at).total_seconds()
            if dwell > 0:
                task.time_in_status["active"] = (
                    task.time_in_status.get("active", 0.0) + dwell
                )
                self.stats.add_time("dev", dwell, rounds=1)
        task.status_changed_at = now

    def _evict_transcript(self, task_id: str) -> bool:
        """Storage sidecar-LRU callback (see Storage.transcript_cache_limit):
        flush + drop the in-memory transcripts of an idle COMPLETED task so
        a long session does not accumulate every transcript it ever viewed.
        Returns True when the id may be forgotten (evicted / unknown task),
        False when the task must keep its transcripts (still in the
        pipeline — the LRU limit is then soft)."""
        task = self.tasks.get(task_id)
        if task is None:
            return True
        if task.status is not TaskStatus.COMPLETED:
            return False
        if not task.transcripts_loaded:
            return True
        self.storage.save(task)
        task.unload_transcripts()
        return True

    # -- status-change observers ---------------------------------------------

    def add_status_listener(self, listener: StatusListener) -> None:
        """Register an observer of status transitions (used by the
        notifications feature). Listeners are called synchronously — possibly
        from a worker thread (the tester's tools run via asyncio.to_thread) —
        and must be fast and non-raising."""
        self._status_listeners.append(listener)

    def add_removal_listener(self, listener: RemovalListener) -> None:
        """Register an observer of task removal (cancel/delete/purge) —
        the worktree environment tears the task's branch and tree down
        here. Same contract as the status listeners: sync, fast,
        non-raising."""
        self._removal_listeners.append(listener)

    def add_completion_listener(self, listener: CompletionListener) -> None:
        """Register an observer of the transition into COMPLETED
        (CompletionListener docstring). Same contract as the status
        listeners: sync, fast, non-raising."""
        self._completion_listeners.append(listener)

    def add_creation_listener(self, listener: Callable[[Task, str], None]) -> None:
        """Register an observer of task creation (create()): the listener
        gets the new task and the origin ("user" — typed by the person at
        the computer, "system" — created by an agent tool, e.g. the
        tester's bug report). Same contract as the status listeners: sync,
        fast, non-raising."""
        self._creation_listeners.append(listener)

    def _fire_removed(self, task_id: str) -> None:
        for listener in list(self._removal_listeners):
            try:
                listener(task_id)
            except Exception as e:  # noqa: BLE001 - an observer must not break the pipeline
                print(
                    f"drcode: removal listener failed: {type(e).__name__}: {e}",
                    file=sys.stderr,
                )

    def _fire_completed(self, task: Task, old: TaskStatus, origin: str) -> None:
        for listener in list(self._completion_listeners):
            try:
                listener(task, old, origin)
            except Exception as e:  # noqa: BLE001 - an observer must not break the pipeline
                print(
                    f"drcode: completion listener failed: {type(e).__name__}: {e}",
                    file=sys.stderr,
                )

    def fire_status_change(self, task: Task, old: TaskStatus, origin: str) -> None:
        """Public hook for status mutations that happen outside the manager
        (e.g. the pipeline demoting a failed run's task directly). Call it
        AFTER the new status has been assigned to `task`."""
        if task.status is old:
            return
        # Stamp the moment of entry into the new status BEFORE notifying the
        # listeners: this is the single funnel for every transition (both
        # _save_changed and direct pipeline mutations call it), so the
        # statusbar's duration counter always measures the current stay.
        # Persisting is the caller's job (_save_changed / the pipeline's own
        # save right after).
        now = _now()
        # Project statistics: close out the finished stay in the OLD status
        # (dwell = now − the stamp about to be refreshed) — dev = time in
        # ACTIVE across all rounds, testing = time in TESTING; the whole
        # chunk is attributed to the day the stay ended (a midnight-
        # crossing chunk is deliberately not split). The round counts ride
        # on the same event so the seconds/rounds pair stays consistent
        # within one day bucket.
        if task.status_changed_at is not None:
            dwell = (now - task.status_changed_at).total_seconds()
            if dwell > 0:
                task.time_in_status[old.value] = (
                    task.time_in_status.get(old.value, 0.0) + dwell
                )
                if old is TaskStatus.ACTIVE:
                    self.stats.add_time("dev", dwell, rounds=1)
                elif old is TaskStatus.TESTING:
                    self.stats.add_time("testing", dwell, rounds=1)
        task.status_changed_at = now
        for listener in list(self._status_listeners):
            try:
                listener(task, old, task.status, origin)
            except Exception as e:  # noqa: BLE001 - an observer must not break the pipeline
                print(
                    f"drcode: status listener failed: {type(e).__name__}: {e}",
                    file=sys.stderr,
                )
        # Every path into COMPLETED (mark_done for research, the tester's
        # set_verification, complete_without_verification,
        # finalize_verified, cancel) funnels here — the single hook point
        # for completion-side side effects (worktree_removal:
        # on_completion).
        if task.status is TaskStatus.COMPLETED and old is not TaskStatus.COMPLETED:
            # Statistics: every completion counts again ("how many
            # completions that day", not "how many unique tasks"), split
            # by cancel / failed verdict / honest completion. Folded here,
            # in the single funnel — the GitHub-imported task counted
            # itself at create().
            self.stats.record_completion(
                cancelled=task.cancelled,
                failed=task.verification is VerificationStatus.FAILED,
            )
            self._fire_completed(task, old, origin)

    def _save_changed(self, task: Task, old: TaskStatus, origin: str) -> None:
        """Persist a status mutation and notify the observers. fire first:
        it stamps `status_changed_at`, and the save right after must land
        that stamp on disk (an app death right after the transition must
        not reset the statusbar's duration counter). fire_status_change
        never raises (listeners are individually guarded), so the save
        always runs."""
        self.fire_status_change(task, old, origin)
        self.storage.save(task)

    def _redact_secrets_on_completion(
        self, task: Task, _old: TaskStatus, _origin: str
    ) -> None:
        """Completion listener: one-way secret redaction at the entry
        into COMPLETED (drcode.redact — the module docstring carries the
        full contract). Reads the project settings on every fire, so the
        `redact_secrets_on_completion` toggle applies immediately. Never
        raises (the funnel guards its listeners individually anyway):
        a scrubbing failure must not break the completion, the task
        simply stays unscrubbed."""
        try:
            settings = ProjectSettingsStore(self.storage.root).load()
            if not settings.redact_secrets_on_completion:
                return
            report = scrub_task(task)
            # The append-only compaction archive (pre-compaction
            # transcripts) and the persistent search index hold copies
            # of the same texts — scrub them with the same patterns
            # EVEN when the live transcripts had no hits: after a
            # compaction an original prompt with the secret may exist
            # ONLY in the archive.
            archive_report = scrub_jsonl_file(self.storage.archive_path(task.id))
            if not report.changed and not archive_report.changed:
                return
            # The chat-visible note fires only for REAL credentials: the
            # GUID trade-off masks UUIDs in practically every task's
            # logs — a noise event per completed task would be chatter.
            if report.credentials_masked or archive_report.credentials_masked:
                task.events.append(
                    TaskEvent(
                        kind="system",
                        text=(
                            "secret redaction: credential-like strings were "
                            "masked in the task transcripts and metadata "
                            "(compaction archive and search index scrubbed "
                            "too) — irreversible, paste the token anew if "
                            "you re-open this task"
                        ),
                    )
                )
            # One save flushes the scrubbed sidecar AND rebuilds the
            # search skeleton from the scrubbed messages.
            self.storage.save(task)
            from . import task_search

            task_search.invalidate_task_entry(self.storage.root, task.id)
        except Exception as e:  # noqa: BLE001 - an observer must not break the pipeline
            print(
                f"drcode: secret scrubber failed: {type(e).__name__}: {e}",
                file=sys.stderr,
            )

    def _goal_progress_event(self, task: Task, _old: TaskStatus, _origin: str) -> None:
        """Completion listener closing the goal-planning loop: a task with a
        goal reference appends the "цель Y: n/m задач завершено" service
        event to ITS OWN chat log (human-facing, never fed to the model).
        n = completed tasks linked to the goal, m = all LIVE tasks linked
        (scanned over `task.goal_id` — a deleted task drops out of both
        numbers). When every linked task is done but the goal is NOT
        finished (goal_complete also requires no ACTIVE subgoal and no
        cancelled task), the event names that honestly instead of the
        "n/m" wording, which would read as "goal closed". The goal may
        have been deleted while its tasks lived: then the link is
        dangling and the event is skipped — the deletion was a
        deliberate user act, not a data problem."""
        goal = self.goals.goals.get(task.goal_id) if task.goal_id else None
        if goal is None:
            return
        linked = [t for t in self.tasks.values() if t.goal_id == goal.id]
        total = len(linked)
        done = sum(1 for t in linked if t.status is TaskStatus.COMPLETED)
        if done == total and not self.goal_complete(goal):
            # All linked tasks are done, but the goal is NOT finished
            # (an ACTIVE subgoal somewhere in the subtree, or a cancelled
            # task — cancel is an opt-out, not a completion). The bare
            # "n/m задач завершено" would read as "goal closed", so it
            # says honestly why the goal stays open: subgoals by name
            # when they are the reason, the generic wording otherwise.
            active_subs = any(
                (desc := self.goals.goals.get(d)) is not None
                and desc.status is GoalStatus.ACTIVE
                for d in self.goals.descendant_ids(goal.id)
            )
            reason = " из-за незавершённых подцелей" if active_subs else ""
            text = (
                f"цель {goal.title_display} ({goal.id}): {done}/{total} "
                f"привязанных задач завершено, но цель остаётся "
                f"active{reason}"
            )
        else:
            text = (
                f"цель {goal.title_display} ({goal.id}): {done}/{total} задач завершено"
            )
        task.events.append(TaskEvent(kind="goals", text=text))
        task.touch()
        self.storage.save(task)

    def _dead_end_dependents_clarification(
        self, task: Task, _old: TaskStatus, _origin: str
    ) -> None:
        """Completion listener closing the dead-end loop: when a task with
        a recorded `dead_end_report` honestly completes (the coder
        reported the goal unreachable as posed, the run still ended in a
        verdict), every DIRECT dependent (a live task listing this one in
        `depends_on`) is parked in AWAITING_CLARIFICATION with a single
        question and one option — "Да, выполнить задачу". Clicking the
        option is the ordinary send() clarification answer (the task
        returns to QUEUED at the queue head); the user may instead cancel
        the task, hold it, or type a corrective comment — every штатный
        AWAITING_CLARIFICATION mechanism keeps working. NOT transitive:
        grandchildren keep their status and stay blocked by the ordinary
        depends_on promotion gate while their direct dependency sits in
        AWAITING_CLARIFICATION. A cancelled completion is a user opt-out
        (the human already decided) — no cascade. No dead-end report —
        no-op. The dependents' transitions go through _save_changed, so
        fire_status_change (and with it the ntfy HIGH-priority
        "clarification" notification) fires for each of them."""
        if task.dead_end_report is None or task.cancelled:
            return
        question = (
            f"Выполнить задачу, несмотря на то, что зависимость "
            f"{task.id} «{task.title_display}» выполнена не полностью?"
        )
        for dep in list(self.tasks.values()):
            if task.id not in dep.depends_on:
                continue
            # Final statuses stay final: a dependent already completed
            # (or cancelled — also COMPLETED, but opted out) or in
            # testing is not dragged into a clarification it cannot
            # honestly answer.
            if dep.status not in (
                TaskStatus.QUEUED,
                TaskStatus.ACTIVE,
                TaskStatus.HOLD,
                TaskStatus.AWAITING_CLARIFICATION,
            ):
                continue
            old = dep.status
            dep.status = TaskStatus.AWAITING_CLARIFICATION
            dep.clarification = Clarification.single(
                question, options=["Да, выполнить задачу"]
            )
            dep.touch()
            self._save_changed(dep, old, "system")

    def _goal_auto_done(self, task: Task, _old: TaskStatus, _origin: str) -> None:
        """Completion listener closing the goal LIFECYCLE loop: when the
        goal is finished (goal_complete — all its live linked tasks
        honestly COMPLETED and no ACTIVE subgoal anywhere in its
        subtree), the goal itself flips to DONE — the "✓ done" mark
        stops being a manual chore — and the check cascades UP the
        parent chain: an ACTIVE parent whose decomposition just got
        finished closes too. Scope: only the goal's own live links
        (task.goal_id mirror, the same set goal_progress counts) — a
        goal without any linked task AND without subgoals is never
        touched (ideas are naturally out of scope), an ARCHIVED goal is
        never resurrected/re-stamped, and an already-DONE goal is left
        as is. Cancelled tasks do not count as done: cancel is a user
        opt-out, not a completion (the goal then simply stays active
        until its remaining tasks finish). Goes through goals.update
        like every other status mutation."""
        goal = self.goals.goals.get(task.goal_id) if task.goal_id else None
        if goal is None or goal.status is not GoalStatus.ACTIVE:
            return
        linked = [t for t in self.tasks.values() if t.goal_id == goal.id]
        if not linked and not self.goals.children(goal.id):
            return
        if not self.goal_complete(goal):
            return
        self._goal_close_auto(goal, task)

    def _goal_close_auto(self, goal: Goal, task: Task) -> None:
        """Flip `goal` to DONE, announce it in `task`'s chat log (the
        message names both the linked tasks and the subgoals that made
        the goal finished), then re-check the parent: an ACTIVE parent
        that now satisfies goal_complete closes by the same token (the
        just-closed subgoal no longer blocks it). Ancestors that are
        DONE/ARCHIVED are left as is."""
        linked = sum(1 for t in self.tasks.values() if t.goal_id == goal.id)
        subs = len(self.goals.descendant_ids(goal.id))
        # Auto-transition: the volatile lifecycle state goes to the
        # gitignored sidecar only — the tracked goal file stays untouched.
        self.goals.update_status(goal.id, GoalStatus.DONE)
        if linked and subs:
            detail = f"все {linked} связанных задач и все {subs} суб-целей завершено"
        elif subs:
            detail = f"все {subs} суб-целей завершено"
        else:
            detail = f"все {linked} связанных задач завершено"
        task.events.append(
            TaskEvent(
                kind="goals",
                text=f"цель {goal.title_display} ({goal.id}) переведена "
                f"в done — {detail}",
            )
        )
        task.touch()
        self.storage.save(task)
        parent = self.goals.goals.get(goal.parent_id) if goal.parent_id else None
        if (
            parent is not None
            and parent.status is GoalStatus.ACTIVE
            and self.goal_complete(parent)
        ):
            self._goal_close_auto(parent, task)

    # -- queries ------------------------------------------------------------

    def all_tasks(self) -> list[Task]:
        return sorted(self.tasks.values(), key=lambda t: t.created_at)

    def get(self, task_id: str) -> Task:
        return self.tasks[task_id]

    @property
    def active(self) -> Task | None:
        for t in self.tasks.values():
            if t.status is TaskStatus.ACTIVE:
                return t
        return None

    def active_tasks(self) -> list[Task]:
        """ALL currently ACTIVE tasks (parallel development: under
        worktree isolation with `parallel_tasks > 1` more than one task
        can be in development at once). Creation order, like all_tasks."""
        return [t for t in self.all_tasks() if t.status is TaskStatus.ACTIVE]

    def queued(self) -> list[Task]:
        tasks = [t for t in self.all_tasks() if t.status is TaskStatus.QUEUED]

        # Bug reports always come first — newest at the very head, so a bug
        # report the tester has just created is picked up immediately after
        # the testing round finishes. Everything else follows: answered
        # clarifications (queue_head) before the rest, then the explicit
        # queue stamp (creation order, bumped when a task is re-positioned,
        # e.g. by a kind change). A manual move (move_in_queue) re-stamps
        # the whole queue so this same key reproduces the user's order.
        # Top tier: tasks blocked by dependencies (STATUS part only — a dep
        # that exists and is not COMPLETED yet) sink below every runnable
        # one; the git mergedness half of the gate is checked by the
        # pipeline's promotion worker, not here (no git calls in a sort).
        # Above the bug block sits the REWORK tier: a task the tester or the
        # external review has sent back for another development round
        # (fix_rounds / review_rejections > 0) with input actually waiting
        # for that round. Rework always outranks fresh work regardless of
        # kind — a returned fix-round task is usually older than the bug
        # reports a failed testing round just spawned, and must not lose
        # the race to the next free slot. The pending_input guard keeps the
        # tier active only while the round is still queued: the counters
        # reset on success (set_verification / finalize_verified), so
        # completed tasks never re-enter the queue anyway.
        def _queue_key(t: Task) -> tuple:
            blocked = 1 if self._status_blocked(t) else 0
            # 0 = rework task (top tier), 1 = ordinary work — like `blocked`,
            # the flag SINKS its holder, so rework sorts before everything.
            rework = 0 if self._in_rework_tier(t) else 1
            if t.kind is TaskKind.BUG:
                return (
                    blocked,
                    rework,
                    0,
                    0,
                    -(t.queue_seq if t.queue_seq is not None else 0),
                )
            return (
                blocked,
                rework,
                1,
                not t.queue_head,
                t.queue_seq if t.queue_seq is not None else 0,
            )

        tasks.sort(key=_queue_key)
        return tasks

    def _in_rework_tier(self, task: Task) -> bool:
        """The REWORK tier of the queue sort: the task was sent back for
        another development round (by the tester's retry_here verdict or an
        external review rejection) and its round input is still waiting.
        Such a task outranks all fresh work (bug block included). The
        pending_input guard keeps the tier active only while the round is
        actually queued; the counters themselves reset on success, so a
        completed task can never re-enter the queue in this state."""
        return bool(task.pending_input) and (
            task.fix_rounds > 0 or task.review_rejections > 0
        )

    def _status_blocked(self, task: Task) -> bool:
        """The STATUS half of the dependency gate: some dependency exists
        and is not COMPLETED yet. Pure in-memory check (no git): the
        mergedness half lives in drcode.task_env / the pipeline."""
        return any(
            (dep_task := self.tasks.get(dep)) is not None
            and dep_task.status is not TaskStatus.COMPLETED
            for dep in task.depends_on
        )

    def reload_new_tasks(self) -> list[Task]:
        """Pick up task files that appeared on disk since the last check.

        Another process (`drcode --feature-request DESC` in a second
        terminal, a one-shot GitHub sync) writes tasks straight into
        `<project>/.drcode/tasks/` — the running app used to notice them
        only after a restart. Called whenever the pipeline searches the
        queue for the next task to promote (promote_next) and by the
        app's periodic disk poll, so external tasks join the backlog
        without a restart.

        Loaded tasks are stamped into the queue like fresh creations
        (queue_seq in created_at order) and a stale ACTIVE status — left
        by an instance that died or a crashed peer — is demoted to QUEUED,
        mirroring the startup rule (a local idle pipeline must not wait
        for a foreign active task that will never finish). Files already
        known are not re-read, so in-memory state (transcripts consumed
        mid-run) is never overwritten from disk. Returns the tasks that
        were added.
        """
        if not self._loaded:
            # Deferred archive load still in flight: load() picks these
            # files up itself (its glob covers anything written before it
            # runs), and a concurrent scan would only fight it for the
            # disk lock.
            return []
        with self._disk_lock:
            known = set(self.tasks)
            new: list[Task] = []
            for path in self.storage.task_file_paths():
                if path.stem in known:
                    continue
                task = self.storage.load_one(path)
                if task is None:
                    continue
                known.add(task.id)
                new.append(task)
            ordered = sorted(new, key=lambda t: t.created_at)
            for t in ordered:
                changed = False
                if t.queue_seq is None:
                    t.queue_seq = self._next_queue_seq()
                    changed = True
                if t.status is TaskStatus.ACTIVE:
                    # Mirror the startup demotion: the peer died mid-run, so
                    # nobody stamped the interrupted-attempt marker — without
                    # it promote_next would skip this task forever.
                    t.unfinished = True
                    t.status = TaskStatus.QUEUED
                    changed = True
                self.tasks[t.id] = t
                if changed:
                    self.storage.save(t)
            if ordered:
                # Externally created task files land on disk without a
                # save() from this process — bump the change counter the
                # sidebar's fingerprint reads.
                self.storage.bump_metadata_epoch()
            return ordered

    # -- mutations ------------------------------------------------------------

    def create(
        self,
        title: str,
        first_message: str,
        kind: TaskKind = TaskKind.FEATURE,
        *,
        hold: bool = False,
        draft: bool = False,
        origin: str = "user",
        depends_on: list[str] | None = None,
        goal_id: str | None = None,
        attachments: list[ImageAttachment] | None = None,
    ) -> Task:
        # Creation-time validation passes task_id=None (self-reference is
        # impossible — the id does not exist yet, so a dep naming it comes
        # back as "unknown task id"), only the existence of the ids needs
        # checking. Raises ValueError BEFORE anything is stored or any
        # listener fires — the caller surfaces the message.
        cleaned_deps = validate_dependencies(self.tasks, None, depends_on or [])
        # The goal reference is validated the same way: an unknown id aborts
        # the creation before the task (or the goal's linked list) is
        # touched — the TUI form and the agent tools surface the message.
        if goal_id is not None and goal_id not in self.goals:
            raise ValueError(f"unknown goal id: {goal_id}")
        first_line = (
            first_message.splitlines()[0][:60] if first_message.splitlines() else ""
        )
        # A non-empty title argument is an EXPLICIT author title (the
        # agents' report tools, the GitHub import, a goal's title): it is
        # never overwritten by the title generator. The first-line fallback
        # is derived — still eligible for generation.
        title_explicit = bool(title.strip())
        task = Task(
            title=title or first_line or "New task",
            title_explicit=title_explicit,
            kind=kind,
            queue_seq=self._next_queue_seq(),
        )
        task.depends_on = cleaned_deps
        if goal_id is not None:
            task.goal_id = goal_id
            # The link lives ONLY on the task side (task.goal_id) — the
            # goal's counters derive it dynamically, nothing to append.
            goal = self.goals.get(goal_id)
            # A freshly created task is by definition not COMPLETED yet:
            # assigning it to a done goal re-opens the goal — but a DRAFT
            # does not: it is parked, not picked up by the pipeline, so
            # the done goal keeps its status until the draft is actually
            # finished (finish_draft re-runs the reactivation then).
            if not draft:
                self._goal_reactivate_if_done(goal, task)
        if first_message.strip():
            task.pending_input.append(
                PendingInput(
                    text=first_message.strip(),
                    attachments=list(attachments or []),
                )
            )
        # The bounded acceptance criterion for the tester: the description's
        # Verification section, extracted mechanically from whatever text
        # the task is created with (any kind — bug reports and research
        # tasks rarely carry the heading, and then the field simply stays
        # None and the tester works as before).
        task.verification_section = verification_section_of(first_message)
        if draft:
            # An agent-created draft (project setting "agent creates
            # drafts"): the prompt stays in pending_input exactly like on
            # a queued task, but the pipeline never promotes the task —
            # the user opens it in the new-task editor and finishes it
            # (finish_draft → QUEUED/HOLD). Assigned directly, like the
            # hold branch: no observers yet.
            task.status = TaskStatus.DRAFT
        elif hold:
            # Parked right away: the prompt stays in pending_input (the same
            # state a queued-then-held task is in) and the pipeline never
            # picks the task up until it is resumed. The status is assigned
            # directly — no observers yet, and a "created → held" toast
            # would only be noise.
            task.status = TaskStatus.HOLD
        self.tasks[task.id] = task
        self.storage.save(task)
        for listener in list(self._creation_listeners):
            try:
                listener(task, origin)
            except Exception as e:  # noqa: BLE001 - an observer must not break the pipeline
                print(
                    f"drcode: creation listener failed: {type(e).__name__}: {e}",
                    file=sys.stderr,
                )
        return task

    def editable_condition(self, task_id: str) -> str:
        """The task's editable condition: every user text still queued in
        `pending_input` (the original prompt plus each additional comment)
        merged into one block, separated by blank lines.

        Texts already consumed into the transcript (a started attempt) are
        not part of it — they cannot be edited without breaking the message
        history."""
        task = self.get(task_id)
        return "\n\n".join(entry.text for entry in task.pending_input).strip()

    def edit_task(self, task_id: str, text: str, kind: TaskKind | None = None) -> Task:
        """Rewrite the condition of a held task or a draft.

        The merged editable text (see editable_condition) is replaced by a
        single new pending input — the previously separate additional
        comments are gone, their content now lives in the main text. The
        title is re-derived from the first line, and the kind can be changed
        like on creation (bug → head of the queue, feature → tail). An open
        clarifying question is dropped together with the texts it belonged
        to: the rewritten condition supersedes it.

        Empty text is a no-op (the caller keeps the form open instead).
        The status is not touched here: a held task stays held; a draft
        stays a draft until the caller finishes it (finish_draft).
        """
        task = self.get(task_id)
        stripped = text.strip()
        if not stripped:
            return task
        task.pending_input.clear()
        task.pending_input.append(PendingInput(text=stripped))
        task.clarification = None
        # The description was replaced — re-extract its Verification
        # section (the old criterion must not survive a rewrite that may
        # have dropped or reworded it).
        task.verification_section = verification_section_of(stripped)
        # edit_task always re-derives the title from the first line (it has
        # no separate title input): the title becomes derived again, so the
        # generator may name the rewritten condition.
        task.title = stripped.splitlines()[0][:60]
        task.title_explicit = False
        # Reuses the queue repositioning rules of set_kind (which does
        # not check the status: held tasks are not started either).
        if kind is not None and task.kind is not kind:
            self.set_kind(task_id, kind)
        task.touch()
        self.storage.save(task)
        return task

    def finish_draft(self, task_id: str, *, hold: bool = False) -> Task:
        """The user finished an agent-created draft: the new-task editor
        was submitted, the condition has already been rewritten by
        edit_task — this moves the task out of DRAFT into the pipeline
        (QUEUED, picked up on the next _advance()) or parks it on hold
        (the "create on hold" key of the editor). A no-op for a task that
        is no longer a draft (cancelled/deleted while the form was open)."""
        task = self.get(task_id)
        if task.status is not TaskStatus.DRAFT:
            return task
        old = task.status
        task.status = TaskStatus.HOLD if hold else TaskStatus.QUEUED
        task.touch()
        self._save_changed(task, old, "user")
        # The draft enters the pipeline now: a DONE goal it is linked to
        # is not done anymore (create deliberately skipped the
        # reactivation for drafts — see the goal branch there).
        if task.goal_id is not None:
            goal = self.goals.goals.get(task.goal_id)
            if goal is not None:
                self._goal_reactivate_if_done(goal, task)
        return task

    def send(
        self,
        task_id: str,
        text: str,
        attachments: list[ImageAttachment] | None = None,
    ) -> Task:
        """Add user input to a task (appended chronologically). A completed
        (or being-tested) task re-enters the pipeline; an answered
        clarification goes to the head of the queue. Promotion (activation)
        is up to the caller: the app advances the pipeline through
        _advance(), which never starts new development while any testing is
        incomplete.

        `attachments` carries the image references (see `ImageAttachment`)
        that were already saved to the task's attachment directory by the
        caller — the file bytes never ride through this API. Empty/None =
        a plain text-only message.

        A re-send of a text that is still queued in `pending_input` — or
        already sitting in the transcript as the prompt of an unfinished
        attempt — is not duplicated: the user re-typing a comment that the
        busy pipeline has not visibly reacted to yet must not show it twice
        or reach the model twice. The duplicate check matches TEXT equality
        only; a same-text hit WITH image references is not a pure re-send —
        the new references are merged into the still-queued entry (the UI
        staged and saved the bytes to the attachment directory before
        calling). A same-text hit with NO attachments can only be a re-send
        of the very same (already queued) package and is dropped, and a
        hit on the unfinished-attempt prompt cannot merge at all (the text
        is already a consumed prompt in the transcript) — those attachments
        are dropped with it."""
        task = self.get(task_id)
        stripped = text.strip()
        matching = [e for e in task.pending_input if e.text == stripped]
        if matching or is_pending_retry(task.messages, stripped):
            if matching:
                # Merge NEW references (by filename) into the queued entry;
                # the bytes are already on disk (see the docstring).
                known = {a.filename for a in matching[0].attachments}
                merged = [a for a in (attachments or []) if a.filename not in known]
                if merged:
                    matching[0].attachments.extend(merged)
            task.touch()
            self.storage.save(task)
            return task
        task.pending_input.append(
            PendingInput(text=stripped, attachments=list(attachments or []))
        )
        if task.status in (TaskStatus.COMPLETED, TaskStatus.TESTING):
            old = task.status
            task.status = TaskStatus.QUEUED
            # Old verification label no longer applies: the task will be
            # tested again after its next development round.
            task.verification = None
            # Fresh pipeline run: the completion timestamp (auto-cleanup
            # anchor) restarts with the eventual new completion.
            task.completed_at = None
            # Any pending asynchronous review verdict is moot now: the user
            # took the task back into development by hand. The consecutive
            # rejection count restarts too — human intervention breaks the
            # review ping-pong loop.
            task.review_pending = False
            task.review_rejections = 0
            # Human intervention breaks the fix loop too: the consecutive
            # failed development rounds restart.
            task.fix_rounds = 0
            # Full new run: the delegation notice's decay window
            # (`model_request_count`) restarts — the user explicitly took
            # the completed/testing task back into development, so the
            # next run gets the full-text window again. Every other
            # re-entry into the run of the same task (clarification
            # answer, unfinished resume, nudge restart, automatic
            # fix-round re-queue) CONTINUES the count.
            task.model_request_count = 0
            # The task is honest work again: a stale cancel marker (the
            # goal auto-lifecycle skips cancelled "completions") is
            # cleared — the next completion will be a real one.
            task.cancelled = False
            task.touch()
            self._save_changed(task, old, "user")
        elif task.status is TaskStatus.AWAITING_CLARIFICATION:
            task.status = TaskStatus.QUEUED
            task.queue_head = True
            task.clarification = None
            task.touch()
            self._save_changed(task, TaskStatus.AWAITING_CLARIFICATION, "user")
        else:
            # QUEUED/ACTIVE: just accumulate input (also when the model is not
            # configured — the agent picks it up on the next activation).
            task.touch()
            self.storage.save(task)
        return task

    def set_kind(self, task_id: str, kind: TaskKind) -> Task:
        """Change the kind of a not-yet-started (QUEUED, HOLD or DRAFT)
        task and re-position it in the queue: bug → head of the queue,
        feature → tail. Other kinds (research) keep the current position.
        The caller is responsible for only calling this on tasks that have
        not started yet."""
        task = self.get(task_id)
        if task.kind is kind:
            return task
        task.kind = kind
        if kind is TaskKind.BUG:
            task.queue_head = True
        elif kind is TaskKind.FEATURE:
            task.queue_head = False
            task.queue_seq = self._next_queue_seq()
        task.touch()
        self.storage.save(task)
        return task

    def set_dependencies(self, task_id: str, deps: list[str]) -> Task:
        """Replace the task's `depends_on` list (the promotion gate "all
        dependencies COMPLETED and merged into the base branch").

        Validation (see validate_dependencies): no self-reference, every id
        must exist, no cycles — a violation raises ValueError for the
        caller to show. Git-agnostic on purpose: mergedness is checked
        dynamically by the pipeline (task_env.unmerged_ids) at every
        promotion attempt, never stored."""
        task = self.get(task_id)
        task.depends_on = validate_dependencies(self.tasks, task_id, deps)
        task.touch()
        self.storage.save(task)
        return task

    def blocking_dependencies(self, task_id: str) -> list[str]:
        """Dependency ids whose STATUS still blocks the task: the dep task
        exists and is not COMPLETED yet. Missing dep ids (deleted task /
        retention purge) are NOT reported here — their gate is the git
        branch, checked by the pipeline via task_env.unmerged_ids."""
        task = self.get(task_id)
        return [
            dep
            for dep in task.depends_on
            if (dep_task := self.tasks.get(dep)) is not None
            and dep_task.status is not TaskStatus.COMPLETED
        ]

    # -- goals ------------------------------------------------------------------

    def goal_progress(self, goal: Goal) -> tuple[int, int]:
        """(done, total) of the tasks linked to `goal` — the sidebar's and
        the GoalScreen's "n/m" counter. Counted over the LIVE tasks whose
        `goal_id` mirrors the link (a deleted task drops out of both
        numbers, unlike the completion event's append-only total). For a
        MILESTONE the counter sums the whole subtree: its own linked tasks
        plus every descendant goal's, recursively — a milestone is done
        when its decomposition is, not when tasks point at it directly.
        IDEAs/GOALs without any linked task report (0, 0) — the UI shows
        "—" for them."""
        total = done = 0
        for task in self.tasks.values():
            if task.goal_id != goal.id:
                continue
            total += 1
            if task.status is TaskStatus.COMPLETED:
                done += 1
        if goal.type is GoalType.MILESTONE:
            for child_id in self.goals.descendant_ids(goal.id):
                child = self.goals.goals.get(child_id)
                if child is not None:
                    c_done, c_total = self.goal_progress(child)
                    done += c_done
                    total += c_total
        return done, total

    def goal_complete(self, goal: Goal) -> bool:
        """The auto-done predicate ("is this goal finished?"): every task
        linked to `goal` has honestly COMPLETED (an empty link set passes —
        cancel is a deliberate opt-out, not a completion), AND no goal in
        its whole subtree (parent_id descendants, any depth) is still
        ACTIVE — done/archived subgoals are out of the lifecycle and don't
        block. The subgoals' own linked tasks are deliberately NOT checked
        here: they close the subgoal via _goal_auto_done, whose upward
        cascade re-checks the parent through this same predicate — so the
        UI and the auto-done always agree."""
        for t in self.tasks.values():
            if t.goal_id == goal.id and not (
                t.status is TaskStatus.COMPLETED and not t.cancelled
            ):
                return False
        for desc_id in self.goals.descendant_ids(goal.id):
            desc = self.goals.goals.get(desc_id)
            if desc is not None and desc.status is GoalStatus.ACTIVE:
                return False
        return True

    def _goal_reactivate_if_done(self, goal: Goal, task: Task) -> None:
        """Auto-return from done: assigning a NOT-yet-completed task to a
        DONE goal flips the goal back to ACTIVE — a done goal that has
        just picked up fresh work is not done anymore. The reactivation
        cascades UP: a DONE ancestor standing only because this subgoal
        was done returns to ACTIVE too (each step announced in the
        task's chat log); the walk stops at the first ancestor that is
        not DONE (an ACTIVE one has nothing to re-open, an ARCHIVED one
        must never be resurrected). An ARCHIVED goal itself is left alone
        (its status is not DONE, so the guard below already excludes it —
        stated explicitly in the docstring because the auto-mechanics
        must never resurrect the archive), and a COMPLETED task keeps the
        goal where it is (nothing new to do)."""
        if goal.status is not GoalStatus.DONE:
            return
        if task.status is TaskStatus.COMPLETED:
            return
        # Auto-transition: sidecar only (the tracked goal file stays put).
        self.goals.update_status(goal.id, GoalStatus.ACTIVE)
        task.events.append(
            TaskEvent(
                kind="goals",
                text=f"цель {goal.title_display} ({goal.id}) возвращена "
                "в active — к ней привязана незавершённая задача",
            )
        )
        task.touch()
        self.storage.save(task)
        parent = self.goals.goals.get(goal.parent_id) if goal.parent_id else None
        while parent is not None and parent.status is GoalStatus.DONE:
            self.goals.update_status(parent.id, GoalStatus.ACTIVE)
            task.events.append(
                TaskEvent(
                    kind="goals",
                    text=f"цель {parent.title_display} ({parent.id}) возвращена "
                    f"в active — её суб-цель {goal.title_display} "
                    f"({goal.id}) снова активна",
                )
            )
            task.touch()
            self.storage.save(task)
            goal = parent
            parent = self.goals.goals.get(goal.parent_id) if goal.parent_id else None

    def link_goal(self, task_id: str, goal_id: str) -> Task:
        """Attach a task to a goal (the header's "+ assign"/"✏"
        links). An unknown goal id raises ValueError (the caller
        surfaces it); a previous link is replaced, an identical link is
        a no-op. The link lives ONLY on the task side (`task.goal_id`) —
        the goal's counters scan it dynamically, so nothing is written
        to the goal file here."""
        task = self.get(task_id)
        if goal_id not in self.goals:
            raise ValueError(f"unknown goal id: {goal_id}")
        if task.goal_id == goal_id:
            return task
        task.goal_id = goal_id
        task.touch()
        self.storage.save(task)
        goal = self.goals.get(goal_id)
        self._goal_reactivate_if_done(goal, task)
        return task

    def unlink_goal(self, task_id: str) -> Task:
        """Detach the task from its goal (the header's "✕"
        fragment): the link is cleared; unlinking a task without a goal
        is a no-op."""
        task = self.get(task_id)
        if not task.goal_id:
            return task
        task.goal_id = None
        task.touch()
        self.storage.save(task)
        return task

    def _apply_manual_order(self, order: list[Task]) -> None:
        """Persist a manually adjusted queue order (index 0 = next to run)
        into the queue stamps, so the standard sort key in queued()
        reproduces it — including after an app restart.

        The stamps are reassigned above the current counter (no collisions
        with stamps held by non-queued tasks): non-bug tasks ascending along
        the order (tasks created later still append at the tail), bugs
        descending (a freshly created bug still lands at the very head of
        the bug block). The queue_head markers are folded into the stamps —
        after a manual move the explicit positions are the source of truth,
        while a future answered clarification (queue_head=True + a fresh
        stamp) still jumps ahead of the non-bug block.
        """
        bugs = [t for t in order if t.kind is TaskKind.BUG]
        rest = [t for t in order if t.kind is not TaskKind.BUG]
        base = self._queue_seq
        for i, t in enumerate(bugs):
            # Descending: the closer to execution, the larger the stamp.
            t.queue_seq = base + len(bugs) - i
        seq = base + len(bugs)
        for t in rest:
            seq += 1
            t.queue_seq = seq
            t.queue_head = False
        for t in bugs:
            t.queue_head = False
        self._queue_seq = seq
        for t in order:
            self.storage.save(t)

    def move_in_queue(self, task_id: str, *, up: bool) -> Task | None:
        """Manually move a QUEUED task one step in the backlog.

        The sidebar runs top → bottom from the farthest task to the one the
        pipeline picks next; `up=True` moves the task one step away from
        execution (up the list), `up=False` — one step closer (down the
        list). The new position is persisted (see _apply_manual_order) and
        survives restarts; tasks created afterwards still enter by the
        default algorithms (bugs at the very head, the rest at the tail).

        Returns the moved task, or None when the move is impossible: the
        task is not queued, it is already at the corresponding edge of the
        queue, the swap would cross the bug block (bug reports always run
        first — hold a bug with set_hold if it must wait), the rework tier
        (a task returned for a fix/review round always outranks fresh work)
        or the dependency-blocked tier (a blocked task sinks below every
        runnable one no matter the stamps — a swap across any of those
        boundaries cannot be reproduced by the queued() sort and would snap
        right back, looking like a no-op).
        """
        task = self.tasks.get(task_id)
        j = self._move_target(task_id, up=up)
        if task is None or j is None:
            return None
        order = self.queued()
        i = order.index(task)
        order[i], order[j] = order[j], order[i]
        task.touch()
        self._apply_manual_order(order)
        return task

    def can_move_in_queue(self, task_id: str, *, up: bool) -> bool:
        """Whether move_in_queue would actually move the task (the same
        gates, nothing mutated) — the footer's check_action twin."""
        return self._move_target(task_id, up=up) is not None

    def _move_target(self, task_id: str, *, up: bool) -> int | None:
        """Index in queued() the task would move to, or None when the move
        is impossible (see move_in_queue). Shared by move_in_queue and
        can_move_in_queue so the footer's visibility gates can never drift
        from the action's refusals."""
        task = self.tasks.get(task_id)
        if task is None or task.status is not TaskStatus.QUEUED:
            return None
        order = self.queued()
        i = order.index(task)
        j = i + 1 if up else i - 1
        if not 0 <= j < len(order):
            return None
        if (order[j].kind is TaskKind.BUG) != (task.kind is TaskKind.BUG):
            return None
        # A blocked task always sinks below every runnable one (the first
        # key element), so a swap across the blocked/unblocked boundary is
        # unreproducible: the stamps would be re-sorted straight back.
        if self._status_blocked(order[j]) != self._status_blocked(task):
            return None
        # Same for the rework tier (the second key element): a returned
        # fix-round/review-rejection task always outranks fresh work no
        # matter the stamps.
        if self._in_rework_tier(order[j]) != self._in_rework_tier(task):
            return None
        return j

    def delete(self, task_id: str) -> None:
        """Remove the task entirely: from memory and from disk storage.
        Intended for parked (held) tasks; the caller decides which statuses
        may be deleted."""
        self.tasks.pop(task_id, None)
        self.storage.delete(task_id)
        remove_scratch(task_id)
        self._fire_removed(task_id)

    def purge_expired_completed(self, retention_days: int | None) -> list[Task]:
        """Delete COMPLETED tasks older than the retention period.

        Runs once at app startup. `retention_days` None (setting "never")
        disables the cleanup. Age anchor: `completed_at` (set on every
        transition to COMPLETED); for tasks completed by an older build
        without the timestamp, `updated_at` is used as a fallback. Tasks
        still awaiting an asynchronous external review verdict
        (`review_pending` — a COMPLETED task with an open PR) are skipped:
        a verdict arriving after N days must not resurrect a deleted task.
        Returns the removed tasks so the caller can report the cleanup.
        """
        if retention_days is None:
            return []
        cutoff = _now() - timedelta(days=retention_days)
        expired = [
            t
            for t in self.tasks.values()
            if t.status is TaskStatus.COMPLETED
            and not t.review_pending
            and (t.completed_at or t.updated_at) < cutoff
        ]
        for task in expired:
            self.delete(task.id)
        return expired

    def set_hold(self, task_id: str, *, on: bool) -> Task:
        """Park a not-yet-started task out of the backlog (hold) or return it
        to where it was. Held tasks keep their pending input, queue stamp and
        the pending clarifying question, but are never promoted while held —
        queued() skips them, so promote_next() can't pick them up.

        Holdable statuses: QUEUED and AWAITING_CLARIFICATION (a question the
        user is not ready to answer can be shelved without losing it). On
        resume the task returns to AWAITING_CLARIFICATION if its question is
        still unanswered, otherwise to the queue — and if the user answered
        while the task was held, the answer counts as an answered
        clarification (head of the queue), mirroring send()'s transition."""
        task = self.get(task_id)
        old = task.status
        if on and task.status in (
            TaskStatus.QUEUED,
            TaskStatus.AWAITING_CLARIFICATION,
        ):
            task.status = TaskStatus.HOLD
        elif not on and task.status is TaskStatus.HOLD:
            if task.clarification is not None:
                if task.pending_input:
                    # Answered while held: re-queue at the head, like an
                    # ordinary answered clarification.
                    task.status = TaskStatus.QUEUED
                    task.queue_head = True
                    task.clarification = None
                else:
                    # The question is still open: back to awaiting an answer.
                    task.status = TaskStatus.AWAITING_CLARIFICATION
            else:
                task.status = TaskStatus.QUEUED
        task.touch()
        self._save_changed(task, old, "user")
        return task

    def mark_done(self, task_id: str, origin: str = "system") -> Task:
        """Development is finished: move the task to TESTING. Only the tester
        promotes it to COMPLETED (via set_verification). Promotion of the next
        task is up to the caller (the app runs the tester first, then
        promotes). If the app dies while TESTING, the task is re-tested on
        the next startup before any queued task starts.

        Research tasks skip the tester entirely: they are completed
        right away.

        `origin` tells observers who initiated the transition: "user"
        (the Ctrl+D shortcut) or "system" (the automatic end-of-run
        completion in the pipeline)."""
        task = self.get(task_id)
        old = task.status
        task.status = (
            TaskStatus.COMPLETED
            if task.kind is TaskKind.RESEARCH
            else TaskStatus.TESTING
        )
        if task.status is TaskStatus.COMPLETED:
            task.completed_at = _now()
            _kill_task_background_jobs(task.id)
            _remove_scratch_background(task, self.storage)
        task.touch()
        self._save_changed(task, old, origin)
        return task

    def record_dead_end(self, task_id: str, report: str) -> TaskEvent | None:
        """Record the coder's report_dead_end: the task's goal is unreachable
        as posed. Writes BOTH records in ONE atomic save:

        - `task.dead_end_report` (DeadEndReport: text + timestamp) — the
          metadata field the tester of a follow-up task reads;
        - a human-readable `dead-end` TaskEvent — the task's history entry
          the chat timeline renders as its own red-barred block (never fed
          into the model context, like every TaskEvent).

        No status logic here: the run ends the ordinary way and the task
        goes to TESTING through mark_done as usual.

        Returns the appended history event, or None when a report is
        already recorded (one shot per task lifetime — the tool turns None
        into a ModelRetry instead of overwriting the first report)."""
        task = self.get(task_id)
        if task.dead_end_report is not None:
            return None
        text = report.strip()
        if not text:
            raise ValueError("dead-end report must not be empty")
        task.dead_end_report = DeadEndReport(report=text)
        event = TaskEvent(kind="dead-end", text=text)
        task.events.append(event)
        task.touch()
        self.storage.save(task)
        return event

    def promote_next(
        self,
        exclude: set[str] | None = None,
        blocked: set[str] | None = None,
        *,
        max_active: int = 1,
    ) -> Task | None:
        """If a development slot is free (fewer than `max_active` tasks
        are ACTIVE — parallelism lives with the pipeline's promotion loop,
        this check only keeps the count honest), activate the first queued
        task that has pending input or an interrupted attempt to resume.
        `exclude` skips tasks that already failed this session (bounded
        retries: a failing task must not stall the whole queue in a loop).
        `blocked` skips tasks whose dependencies are not satisfied yet
        (the pipeline's dynamic gate: not COMPLETED, or work not merged
        into the base branch — re-evaluated by the caller at every
        attempt, exactly like the hold skip: a manual merge unblocks the
        dependents without any drcode action).

        The STATUS half of the gate (a dependency task exists and is not
        COMPLETED) is additionally re-checked here at the activation
        moment, independent of `blocked`: the caller's set is a snapshot
        that may predate tasks which entered the queue while the gate's
        off-loop git check was in flight (a draft converted by
        finish_draft, an externally dropped task picked up by
        reload_new_tasks) — the sort-only sinking in queued() must not be
        the last word on blockedness (the stale-snapshot race)."""
        # New tasks may have appeared on disk since the last look (created
        # by another process, e.g. drcode --feature-request): pick them up
        # before searching the queue, so the promotion acts on the full
        # backlog, not just on what this instance loaded earlier.
        self.reload_new_tasks()
        if len(self.active_tasks()) >= max_active:
            return None
        for t in self.queued():
            if (
                (t.pending_input or t.unfinished)
                and (exclude is None or t.id not in exclude)
                and (blocked is None or t.id not in blocked)
                and not self._status_blocked(t)
            ):
                t.status = TaskStatus.ACTIVE
                t.queue_head = False
                # Activation boundary for the delegate_research budget: a
                # task resumed from an interrupted attempt (unfinished=True —
                # network retry, demote-on-failure, app restart) KEEPS the
                # slots it spent (the budget is per activation, not per
                # run); a fresh activation (new queue pickup, or a
                # clarification answer — the user explicitly continued the
                # task) starts with a full budget again.
                if not t.unfinished:
                    t.subagent_slots_used = 0
                    t.subagent_slot_refunds = 0
                    t.web_fetch_used = 0
                # Stamp the activation moment: the expanded-header session
                # statistics measure activation → completion from it.
                t.activated_at = _now()
                t.touch()
                self._save_changed(t, TaskStatus.QUEUED, "system")
                return t
        return None

    def complete_without_verification(self, task_id: str) -> Task:
        """Finish the task without a tester round (project setting
        "Verification: none"): a task that reached TESTING is completed
        right away, with no verification label."""
        task = self.get(task_id)
        old = task.status
        task.status = TaskStatus.COMPLETED
        task.completed_at = _now()
        task.unfinished = False
        _kill_task_background_jobs(task.id)
        _remove_scratch_background(task, self.storage)
        task.touch()
        self._save_changed(task, old, "system")
        return task

    def cancel(self, task_id: str) -> Task:
        """User cancelled the task (not relevant anymore): drop all queued
        input, clear the resume flag and complete it immediately — the
        tester is skipped everywhere a finished task would run it.

        Unlike an ordinary completion, the task's worktree environment is
        torn down here (a cancelled task's work is not wanted): the
        removal listeners run after the transition."""
        task = self.get(task_id)
        old = task.status
        # A never-run task's pending_input is the ONLY record of its brief
        # (the prompt lands in the transcript only when a run consumes it).
        # Clearing it here would erase the brief from the chat history and
        # the search skeleton. Persist every queued text into the transcript
        # first — the same shape the run-start consumption produces
        # (ModelRequest + UserPromptPart), backdated to the moment the user
        # typed the text so the chat thread stays chronological.
        existing = all_user_prompts(task.messages)
        # Deferred import: keeps the pydantic_ai stack off the TUI cold
        # start (this module loads before the first frame).
        from pydantic_ai.messages import ModelRequest, UserPromptPart

        for entry in task.pending_input:
            if entry.text in existing:
                # A re-queued task may already carry this exact prompt in
                # its transcript — don't duplicate it.
                continue
            request = ModelRequest(parts=[UserPromptPart(content=entry.text)])
            backdate_user_prompt([request], entry.text, entry.at)
            task.messages.extend(serialize_messages([request]))
        task.pending_input.clear()
        task.unfinished = False
        # The cancel marker: the status lands on COMPLETED like an honest
        # finish, but the goal auto-lifecycle must not count this task as
        # done (cancelled work is opted-out work, not completed work).
        task.cancelled = True
        task.clarification = None
        task.queue_head = False
        # Cancelling from TESTING (or a re-queued round): a stale passed/
        # failed label from an earlier testing round no longer applies —
        # the task completes without verification.
        task.verification = None
        task.status = TaskStatus.COMPLETED
        task.completed_at = _now()
        task.review_pending = False
        task.review_rejections = 0
        _kill_task_background_jobs(task.id)
        _remove_scratch_background(task, self.storage)
        self._fire_removed(task_id)
        task.touch()
        self._save_changed(task, old, "user")
        return task

    def set_verification(
        self, task_id: str, success: bool, *, review_gate: bool = False
    ) -> Task:
        """The tester's verdict: stamp the verification label and complete
        the task. Used by the tester's `set_verification` tool (which runs
        in a worker thread — see tool_runtime) so the transition goes
        through the same observer mechanism as every other status change.

        With ``review_gate=True`` (the project defines an external review
        in `.drcode/workflow.py`) a PASSED verdict does NOT complete the
        task: "the tester is done" and "the task is finally accepted" are
        split, and the task stays TESTING until the external review's
        verdict arrives (accept → finalize_verified, reject →
        requeue_review_rejection). A FAILED verdict behaves as without the
        gate: the task completes with the failure label.

        A no-op when the task is no longer TESTING: while the tool call was
        in flight the user may have cancelled the task (Ctrl+X) or sent new
        input to it (which re-queues it) — a stale verdict must neither
        complete the cancelled task nor swallow the re-queued one."""
        task = self.get(task_id)
        if task.status is not TaskStatus.TESTING:
            return task
        old = task.status
        task.verification = (
            VerificationStatus.PASSED if success else VerificationStatus.FAILED
        )
        if success:
            # A passed testing round ends the fix loop: the consecutive
            # failed-development-rounds counter starts over.
            task.fix_rounds = 0
        if success and review_gate:
            # Passed, but the final completion waits for the external
            # review: the TESTING status keeps the pipeline blocked (no new
            # development starts while a verdict is outstanding), exactly
            # like an in-flight tester round.
            task.touch()
            self.storage.save(task)
            return task
        task.status = TaskStatus.COMPLETED
        task.completed_at = _now()
        _remove_scratch_background(task, self.storage)
        task.touch()
        self._save_changed(task, old, "system")
        return task

    def finalize_verified(self, task_id: str, origin: str = "system") -> Task:
        """The external review accepted the task (accept verdict): finish
        what set_verification(review_gate=True) held back — the task leaves
        TESTING as COMPLETED with its PASSED label intact. The consecutive
        review-rejection count resets: the loop is over."""
        task = self.get(task_id)
        if task.status is not TaskStatus.TESTING:
            return task
        old = task.status
        task.status = TaskStatus.COMPLETED
        task.completed_at = _now()
        task.unfinished = False
        task.review_rejections = 0
        task.fix_rounds = 0
        _kill_task_background_jobs(task_id)
        _remove_scratch_background(task, self.storage)
        task.touch()
        self._save_changed(task, old, origin)
        return task

    def requeue_failed_fix(self, task_id: str, report: str, *, max_rounds: int) -> Task:
        """The tester failed the task but attributed the failure to the
        task's OWN changes (the ``retry_here=True`` verdict of its
        `set_verification` tool): instead of completing the task with a bug
        report, send it back to development — the tester's failure report
        becomes the task's next input and the coding agent fixes the bug in
        the same transcript and the same (worktree) environment where the
        work happened. With per-task worktree isolation `ensure_root`
        reuses the existing worktree untouched, so the fix round sees the
        full context of its previous work (a foreign bug report, in
        contrast, branches from clean HEAD).

        Mirrors requeue_review_rejection. The consecutive fix-round count
        grows (`task.fix_rounds`); once `max_rounds` development rounds have
        failed in a row (project setting `max_dev_rounds`), the failure
        completes the task as FAILED instead of re-queueing it — the bug
        survived its dedicated fix rounds, so the tester's bug report
        legitimately branches from clean HEAD. A no-op when the task is no
        longer TESTING (the user re-queued or cancelled it while the verdict
        was in flight)."""
        task = self.get(task_id)
        if task.status is not TaskStatus.TESTING:
            return task
        rounds_limit = max(1, max_rounds)
        if task.fix_rounds + 1 >= rounds_limit:
            # Cap reached: an ordinary FAILED completion — the tester
            # creates the bug report separately.
            completed = self.set_verification(task_id, False)
            completed.events.append(
                TaskEvent(
                    kind="testing",
                    text=(
                        f"testing failed {task.fix_rounds + 1} development "
                        f"rounds in a row — the fix-round cap "
                        f"({rounds_limit}) is reached; the task completed "
                        "as FAILED."
                    ),
                )
            )
            completed.touch()
            self.storage.save(completed)
            return completed
        stripped = report.strip()
        if not stripped:
            # An empty report must never reach the queue without input:
            # promote_next activates a QUEUED task only when it has
            # pending_input or an unfinished attempt, so a bare requeue
            # would strand it forever (nothing else picks it up).
            stripped = (
                "Testing failed — the tester returned the task for another "
                "development round without a failure report; fix the "
                "problems found during testing and resubmit."
            )
        task.pending_input.append(PendingInput(text=stripped))
        old = task.status
        task.status = TaskStatus.QUEUED
        task.verification = None
        task.completed_at = None
        task.fix_rounds += 1
        task.events.append(
            TaskEvent(
                kind="testing",
                text=(
                    "testing failed — returned for another development "
                    f"round (round {task.fix_rounds + 1}/{rounds_limit})"
                ),
            )
        )
        task.touch()
        self._save_changed(task, old, "system")
        return task

    def requeue_review_rejection(self, task_id: str, comment: str) -> Task:
        """The external review rejected the task: send the reviewer's
        comment to it as new user input and send it back to development —
        the same path an ordinary user message to a TESTING/COMPLETED task
        takes (send()'s re-queue branch), so the coding agent receives the
        remarks in its existing transcript on the next promotion.

        The consecutive rejection count grows (the pipeline parks the task
        on hold after MAX_REVIEW_REJECTIONS in a row); a no-op when the
        task is no longer TESTING/COMPLETED (the user got there first)."""
        task = self.get(task_id)
        if task.status not in (TaskStatus.TESTING, TaskStatus.COMPLETED):
            return task
        stripped = comment.strip()
        if stripped:
            task.pending_input.append(PendingInput(text=stripped))
        old = task.status
        task.status = TaskStatus.QUEUED
        task.verification = None
        task.completed_at = None
        task.review_pending = False
        task.review_rejections += 1
        task.touch()
        self._save_changed(task, old, "system")
        return task

    def requeue_answered_clarification(self, task_id: str) -> None:
        """A clarifying question was asked, but the user's answer already sits
        in pending_input (it was typed while the agent run was still finishing,
        so send()'s clarification transition never fired). Re-queue the task at
        the head instead of waiting forever for an answer that has arrived."""
        task = self.get(task_id)
        if task.status is not TaskStatus.AWAITING_CLARIFICATION:
            return
        if not task.pending_input:
            return
        task.status = TaskStatus.QUEUED
        task.queue_head = True
        task.clarification = None
        task.touch()
        self._save_changed(task, TaskStatus.AWAITING_CLARIFICATION, "system")

    def requeue_background_result(self, task_id: str) -> bool:
        """A background job delivered its result into pending_input while no
        live run owns the task (its run ended — it parked on the job via
        check_background, or was winding down when the wake fired): re-queue
        the task at the head so promote_next lifts the run with the full
        history — the same move requeue_answered_clarification makes for an
        answer that arrived while its run was finishing. Returns whether the
        re-queue happened.

        The caller owns the no-live-run guarantee (the wake checks the
        pipeline's run registry; the epilogue runs after its own run's
        release): re-queueing an ACTIVE task WITH a live run would start a
        second run on top of it."""
        task = self.get(task_id)
        if task.status is not TaskStatus.ACTIVE:
            return False
        if not task.pending_input:
            return False
        task.status = TaskStatus.QUEUED
        task.queue_head = True
        task.touch()
        self._save_changed(task, TaskStatus.ACTIVE, "system")
        return True
