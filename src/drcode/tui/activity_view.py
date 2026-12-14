"""Activity/watchdog layer of the chat view mixin stack.

The sidebar-bottom run-activity indicator (fresh/stale, current tool,
stall countdown), the git unmerged-work header indicator and the stall
watchdog with its nudge (abort + restart of a single hung run). Split
out of :mod:`drcode.tui.chat_view` — see the composition in
``ChatViewLayer``.
"""

from __future__ import annotations

import asyncio
import time
from functools import partial

from rich.cells import cell_len
from textual.css.query import NoMatches

from ..core.usage import NETWORK_RETRIES
from ..models import Task, TaskStatus
from ..version import APP_VERSION
from .header import HeaderGitIndicator
from .state import DrCodeState, update_static_if_changed


class ActivityLayer(DrCodeState):
    # Delay between aborting a nudged run and starting its replacement: the
    # cancelled worker's handlers (persist + sanitize the transcript) must
    # finish before the resume run reads the task state.
    _NUDGE_RESTART_DELAY = 1.0

    def _touch_activity(
        self,
        task_id: str,
        tool: str | None = None,
        *,
        done: bool = False,
        bookkeeping: bool = False,
    ) -> None:
        """Record a sign of life from the run of `task_id` (parallel
        slots: every running run keeps its own activity stamp). `tool`
        marks a tool call start; `done` clears the current-tool marker
        (result arrived).

        `bookkeeping` marks a boundary touch (run registration,
        retry/outage re-entry): NOT real activity — it must neither
        reset the "last event" age in the status line nor mask a
        genuinely silent run (a network-outage retry loop re-enters the
        run every few seconds). The stamp is refreshed only when it is
        missing (first registration) or already beyond the stall limit
        — the anti-false-abort reset a fresh registration needs (a
        stale predecessor stamp would otherwise make the watchdog abort
        the run on its very next tick)."""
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

    @staticmethod
    def _fmt_age(seconds: int) -> str:
        if seconds < 60:
            return f"{seconds}s"
        if seconds < 3600:
            return f"{seconds // 60}m{seconds % 60:02d}s"
        # Hours and up: drop the seconds — nobody reads them there.
        return f"{seconds // 3600}h{(seconds % 3600) // 60:02d}m"

    def _poll_activity(self) -> None:
        """Every second, show in the sidebar whether the run(s) make
        progress or have gone silent (hung model request, long tool,
        deadlock). One live run keeps the detailed rendering; several
        (parallel development slots) collapse into a compact summary."""
        try:
            self._render_model_status()
            # Expanded header: refresh the two tall-only lines (no-op
            # while the header is collapsed).
            self._render_header_tall()
            # Live duration counter in the task-statusbar: only ticks when
            # the viewed task is ACTIVE/TESTING (otherwise the header has
            # no timer and the refresh is a no-op re-render anyway).
            self.refresh_task_status()
            # Touch the widget so the teardown race (the 1s timer ticking
            # while the app is being dismantled) raises NoMatches here.
            _ = self.activity_status
        except NoMatches:
            # Teardown race: the 1s timer can tick while the app is being
            # dismantled and its status widgets are already gone.
            return
        agent_ids = list(self._agent_runs)
        tester_id = self._tester_task_id if self.tester_running else None
        if not (agent_ids or tester_id):
            for active in self.manager.active_tasks():
                # Network-retried run waiting for its delayed retry: the
                # task is fine, the re-run timer just has not fired yet.
                retry_at = self._agent_net_retry_at.get(active.id)
                if retry_at is not None and retry_at > time.monotonic():
                    left = max(1, int(retry_at - time.monotonic()))
                    attempt = self._agent_net_count.get(active.id, 0)
                    if attempt > NETWORK_RETRIES:
                        # Outage mode: the budget is spent, the task waits
                        # for the network (probe-gated) — say so instead of
                        # a nonsensical "attempt 7/5".
                        self._render_activity(
                            "⏳ agent: network outage",
                            f"#{active.id} offline — waiting {left}s",
                        )
                    else:
                        self._render_activity(
                            "⏳ agent: network retry",
                            f"#{active.id} attempt {attempt}/{NETWORK_RETRIES} in {left}s",
                        )
                    return
            active_tasks = self.manager.active_tasks()
            if active_tasks:
                # A task claims to be active but no worker owns it (e.g.
                # the user aborted the run, or an older build stranded it):
                # surface the inconsistency instead of a fake idle.
                first = active_tasks[0]
                more = (
                    f" (+{len(active_tasks) - 1} more)" if len(active_tasks) > 1 else ""
                )
                self._render_activity(
                    "⚠ agent: idle",
                    f"#{first.id}{more} active, nothing running — "
                    "send a message or ctrl+r to (re)start",
                    "stale",
                )
                return
            self._render_activity("○ idle", "")
            return
        if len(agent_ids) + (1 if tester_id else 0) == 1:
            # Single live run: the detailed rendering as before.
            if agent_ids:
                task_id, who = agent_ids[0], "agent"
            else:
                task_id, who = tester_id or "", "tester"
            self._render_single_run_activity(task_id, who)
            return
        # Several runs at once (parallel slots): a compact summary line —
        # the count plus the age of the most silent run, so a hung one
        # still surfaces without a per-run detail wall.
        n_agents = len(agent_ids)
        parts = [f"{n_agents} agent" + ("s" if n_agents != 1 else "")]
        if tester_id is not None:
            parts.append("1 tester")
        all_running = agent_ids + ([tester_id] if tester_id else [])
        oldest = min(
            (self._last_activity.get(t, time.monotonic()) for t in all_running),
            default=time.monotonic(),
        )
        age = int(time.monotonic() - oldest)
        detail = " + ".join(parts) + " working"
        if age < 30:
            self._render_activity(
                f"▶ {len(all_running)} runs: working",
                f"{detail} · oldest event {self._fmt_age(age)} ago",
                "fresh",
            )
        else:
            limit = self.settings.stall_nudge.minutes
            if limit is not None:
                left = max(1, limit * 60 - age)
                detail += f" · auto-nudge in {self._fmt_age(int(left))}"
            else:
                detail += " (ctrl+r nudges the viewed task)"
            self._render_activity(
                f"⚠ {len(all_running)} runs: stalled",
                f"{detail} · oldest event {self._fmt_age(age)} ago",
                "stale",
            )

    def _render_single_run_activity(self, task_id: str, who: str) -> None:
        """Detailed single-run rendering of the activity line (the
        historical one-run view): current tool, age, stall countdown."""
        stamped = self._last_activity.get(task_id)
        if stamped is None:
            stamped = time.monotonic()
        age = int(time.monotonic() - stamped)
        tool = self._current_tool.get(task_id)
        if tool:
            detail = f"tool {tool} running {self._fmt_age(age)}"
        else:
            detail = f"last event {self._fmt_age(age)} ago"
        if age < 30:
            self._render_activity(f"▶ {who}: working", detail, "fresh")
        else:
            limit = self.settings.stall_nudge.minutes
            if limit is not None:
                left = max(1, limit * 60 - age)
                detail += f" · auto-nudge in {self._fmt_age(int(left))}"
            else:
                detail += " (esc to stop, ctrl+r to nudge)"
            self._render_activity(f"⚠ {who}: stalled", detail, "stale")

    # -- unmerged-work header indicator -----------------------------------

    async def _poll_git_indicator(self) -> None:
        """Refresh the header's unmerged-work counter: `⎇ N` next to the
        clock while N completed tasks still sit unmerged on their
        `drcode/<id>` branches (same criteria as the startup reminder —
        see _unmerged_completed_ids), hidden entirely once every task's
        work is merged. A manual `git merge drcode/<id>` clears it on the
        next tick, no restart needed. The git calls are blocking — run
        them in a worker thread so a slow repo never stalls the UI."""
        ids = await asyncio.to_thread(self._unmerged_completed_ids)
        # The same pass collects deferred installs whose blocker is gone
        # (task.install_pending) — fire the re-run worker (a no-op when
        # the list is empty; see _maybe_rerun_pending_installs).
        self._maybe_rerun_pending_installs()
        # The fill refreshed _merge_state: a COMPLETED task whose branch
        # just turned merged gets its (possibly resolver-recreated)
        # worktree removed under `worktree_removal: on_completion` —
        # see _remove_merged_completed_worktrees.
        self._remove_merged_completed_worktrees()
        # The footer's Merge… entry reads the same state (needs_human /
        # _merge_state / persisted conflict reports) in its synchronous
        # check_action — refresh the bindings so it appears/disappears
        # with this poll instead of waiting for an unrelated focus
        # change. The report stat mirrors check_action "open_merge".
        from ..merge_engine import report_path

        merge_visible = bool(ids) or any(
            t.needs_human or report_path(self.project_root, t.id).exists()
            for t in self.manager.all_tasks()
        )
        if merge_visible != self._merge_binding_visible:
            self._merge_binding_visible = merge_visible
            self.refresh_bindings()
        count = len(ids)
        try:
            widget = self.query_one("#header-git", HeaderGitIndicator)
        except NoMatches:
            return  # teardown race: the app is being dismantled
        if count > 0:
            plural = "" if count == 1 else "s"
            failed = sum(
                1 for task_id in ids if self.manager.get(task_id).hook_merge_failed
            )
            widget.update(f"⎇ {count}")
            tooltip = (
                f"{count} completed task{plural} not merged into the "
                "base branch yet (git merge drcode/<id>)"
            )
            if failed:
                failed_plural = "" if failed == 1 else "es"
                tooltip += (
                    f" — {failed} hook merge{failed_plural} failed "
                    "(conflict: resolve it in the checkout)"
                )
            widget.tooltip = tooltip
            widget.add_class("-unmerged")
        else:
            widget.remove_class("-unmerged")

    def _render_activity(
        self, status: str, detail: str, state: str | None = None
    ) -> None:
        """Sidebar bottom: agent/tester status on the left of one line, the
        app name and version on the right; the live detail (current tool,
        retry countdown, …) sits on the line below with no blank line in
        between. `state` ("fresh"/"stale"/None) picks the status color.
        """
        label = self.activity_status
        label.remove_class("fresh", "stale")
        if state is not None:
            label.add_class(state)
        version = f"DrCode {APP_VERSION}"
        # Content width (the widget's padding is already excluded); falls
        # back to the composed sidebar width minus padding.
        width = label.container_size.width or 34
        pad = max(1, width - cell_len(status) - cell_len(version))
        update_static_if_changed(
            label,
            f"{status}{' ' * pad}[bold $accent]DrCode[/] [white]{APP_VERSION}[/]\n"
            f"{detail}",
        )

    # -- stall watchdog ---------------------------------------------------------

    def _poll_stall(self) -> None:
        """Watchdog: when a running agent/tester has emitted nothing (no
        stream deltas, no tool events) for the configured stall limit,
        abort the hung run and restart it — ONLY that run: with parallel
        development slots every run gets its own stall deadline and its
        own nudge, and the healthy siblings keep running. A stalled run
        blocks its own task — and through the pipeline gate, the whole
        backlog — so this keeps an overnight run going without human
        intervention."""
        if self._exit or not self.is_running:
            # Teardown race: the 1s interval can tick while the app is
            # being dismantled. With live runs still registered the tick
            # reaches _show_event → _write_history_line → chat_log on an
            # already-parsed-away DOM — NoMatches. Skip the tick (same
            # entry guard as _advance, see 32abee3).
            return
        limit = self.settings.stall_nudge.minutes
        if limit is None:
            return
        now = time.monotonic()
        running: list[tuple[str, str]] = [
            (task_id, "agent") for task_id in list(self._agent_runs)
        ]
        if self.tester_running and self._tester_task_id:
            running.append((self._tester_task_id, "tester"))
        if self._resolver_running and self._resolver_task_id:
            running.append((self._resolver_task_id, "resolver"))
        for task_id, who in running:
            stamped = self._last_activity.get(task_id)
            if stamped is None:
                continue  # the run has not started emitting yet
            stalled_for = now - stamped
            if stalled_for < limit * 60:
                continue
            task = self.manager.tasks.get(task_id)
            if task is None:
                continue
            self._show_event(
                task,
                f"{who} stalled for {self._fmt_age(int(stalled_for))} without any "
                f"activity — aborting the run (stall limit: "
                f"{self.settings.stall_nudge.label})",
            )
            self._nudge_run(task)
            # Push the stall clock forward (mirror of the zombie sweep
            # below): the restart is scheduled (the nudge timer
            # re-registers the run within seconds) — without this a
            # slow-starting worker (model probe, agent build before its
            # first _touch_activity) leaves the stale stamp in place and
            # the next tick re-aborts the freshly registered run.
            self._last_activity[task_id] = now
        # Zombie sweep: an ACTIVE task nobody runs and nothing legitimately
        # pauses (see _zombie_active_ids) — the silent-worker-exit state
        # (incident #a2dc8424): the worker vanished without a trace, the
        # run registry is empty for it, promote_next never re-activates a
        # non-queued task and the watchdog's live-run pass above never
        # sees it. Same treatment as a hung run: after the stall limit,
        # nudge it (restart the run — it resumes via pending input or the
        # unfinished marker, or completes cleanly when there is nothing
        # left to do).
        for task_id in self._zombie_active_ids():
            stamped = self._last_activity.get(task_id)
            if stamped is None:
                # First sight of it: start its stall clock (a run that
                # died before its first activity stamp has no age of its
                # own).
                self._last_activity[task_id] = now
                continue
            stalled_for = now - stamped
            if stalled_for < limit * 60:
                continue
            task = self.manager.tasks.get(task_id)
            if task is None:
                continue
            self._show_event(
                task,
                f"Task active but no run owns it for "
                f"{self._fmt_age(int(stalled_for))} — the worker must "
                f"have exited without a trace; restarting it "
                f"(stall limit: {self.settings.stall_nudge.label})",
            )
            self._nudge_run(task)
            # Push the stall clock forward: the restart is scheduled (the
            # nudge timer re-registers the run within seconds) — without
            # this the sweep would re-nudge every tick until it fires.
            self._last_activity[task_id] = now

    def _abort_task_runs(self, task_id: str) -> None:
        """Stop every in-flight run of ONE task — agent and, when it is
        this task's, the tester — leaving all other tasks' runs untouched
        (parallel slots). The per-task worker half of the Ctrl+X cancel:
        `action_cancel_task` and the MCP `cancel` mutation both need
        exactly this (the mutation reaches it from a foreign thread
        through `call_from_thread`). Order matters and mirrors the cancel
        action: the worker groups are cancelled first (the in-flight run
        must not persist over the transition that follows), the run
        bookkeeping is dropped, and the consumed-but-not-yet-transcribed
        prompt is flushed so the user's brief cannot vanish from the chat
        history. No status is touched here — the caller decides what the
        task becomes."""
        if task_id in self._agent_runs:
            self.workers.cancel_group(self, f"agent-{task_id}")
            self._agent_runs.pop(task_id, None)
            self._current_tool[task_id] = None
        if self.tester_running and self._tester_task_id == task_id:
            self.workers.cancel_group(self, "tester")
            self.tester_running = False
            self._current_tool[task_id] = None
        # A cancelled task's tester pipeline state must not linger: with a
        # live tester run the cancelled worker's `finally` clears it, but
        # without one (retry backoff, failed round) nobody else would —
        # the stale entries would block restarts until the app restarts.
        self._tester_fail_count.pop(task_id, None)
        self._tester_retry_at.pop(task_id, None)
        self._tester_net_count.pop(task_id, None)
        self._tester_resume_round.discard(task_id)
        self._tester_compaction_resumed.discard(task_id)
        self._tester_compaction_verdict.discard(task_id)
        if self._tester_task_id == task_id and not self.tester_running:
            self._tester_task_id = None
        task = self.manager.tasks.get(task_id)
        if task is not None:
            self._flush_in_flight_prompt(task)

    def _nudge_run(self, task: Task, *, source: str = "watchdog") -> bool:
        """Abort the hung/stalled run for `task` (if one is in flight) and
        schedule its restart: the agent resumes via a continuation turn (no
        text is re-sent — `task.unfinished` marks the interrupted attempt),
        the tester gets a fresh verification round via the pipeline gate
        (`_advance` re-tests the still-TESTING task). Only this task's run
        is touched — parallel slots keep the other tasks' runs alive.
        `source` distinguishes the automatic watchdog nudge from the manual
        Ctrl+R — the restart leaves a service event in the task's chat so
        the resume is never silent (the incident this guards against: a
        watchdog restart that only rebuilt the venv looked like "the task
        does not resume"). Returns whether a restart was scheduled."""
        scheduled = False
        if task.status is TaskStatus.ACTIVE:
            if task.id in self._agent_runs:
                self.workers.cancel_group(self, f"agent-{task.id}")
                self._agent_runs.pop(task.id, None)
                self._current_tool[task.id] = None
                self._clear_stream_label()
                self.refresh_status()
            if not task.unfinished:
                # Mark the interrupted attempt HERE, not only in the run's
                # CancelledError handler: the worker may be cancelled
                # before its first step (a just-dispatched run under load)
                # or inside its setup window (worktree git, the task-start
                # hook) — the handler then never runs, the marker is lost,
                # and the restarted run finds no resume marker (the
                # epilogue may even auto-complete the task with zero work).
                # Idempotent with the handler's own marking. (Same
                # mitigation as the ESC stop, action_abort_run.)
                task.unfinished = True
                task.touch()
                self.manager.storage.save(task)
            # A nudge restart (manual Ctrl+R or the stall watchdog) is an
            # explicit RESTART of the run: the delegate_research budget
            # starts over (the promote_next reset only fires for re-queued
            # tasks — a nudged task stays ACTIVE, so the reset must happen
            # here, OUTSIDE the unfinished guard: a re-nudge of an already
            # unfinished task restarts the run just the same). The
            # transcript resumes, the budget does not.
            task.subagent_slots_used = 0
            task.subagent_slot_refunds = 0
            task.web_fetch_used = 0
            # A nudge is a fresh start of the run: drop the network-retry
            # state of the previous one AND defuse an already-armed retry
            # timer — its callback is guarded by the `_agent_net_retry_at`
            # stamp (see _schedule_net_retry) and must not fire minutes
            # later only to supersede the restarted run mid-tool (incident
            # #46c6314d: Ctrl+R during the "retry 5/5 in 60 s" wait, the
            # stale timer killed the fresh run exactly 60 s later). The
            # retry counter resets too: an explicit restart starts a fresh
            # network-retry budget.
            self._agent_net_retry_at.pop(task.id, None)
            self._agent_net_count.pop(task.id, None)
            self._agent_retry_resumes.discard(task.id)
            self._agent_filter_retries.pop(task.id, None)
            # Persist (the guard above saved only its own flag change —
            # before this reset).
            task.touch()
            self.manager.storage.save(task)
            self._schedule_pipeline_timer(
                self._NUDGE_RESTART_DELAY, partial(self.run_agent, task.id)
            )
            scheduled = True
        elif task.status is TaskStatus.TESTING:
            if self.tester_running:
                self.workers.cancel_group(self, "tester")
                self.tester_running = False
                self._current_tool[task.id] = None
                self.refresh_status()
            self._schedule_pipeline_timer(self._NUDGE_RESTART_DELAY, self._advance)
            scheduled = True
        elif self.tester_running and self._tester_task_id == task.id:
            # The run hung AFTER its useful work: set_verification already
            # flipped the task to COMPLETED mid-run. Nothing to restart —
            # but the hung worker keeps tester_running True, which blocks
            # the whole pipeline (_advance is a no-op while testing runs),
            # so it must be aborted and the pipeline re-advanced.
            self.workers.cancel_group(self, "tester")
            self.tester_running = False
            self._current_tool[task.id] = None
            self.refresh_status()
            self._schedule_pipeline_timer(self._NUDGE_RESTART_DELAY, self._advance)
            scheduled = True
        elif self._resolver_running and self._resolver_task_id == task.id:
            # A hung conflict-resolver round: abort it and restart the
            # round (the transcript is kept; the round resumes as a
            # continuation turn).
            self.workers.cancel_group(self, "resolver")
            self._resolver_running = False
            self._resolver_task_id = None
            self._current_tool[task.id] = None
            self.refresh_status()
            self._schedule_pipeline_timer(
                self._NUDGE_RESTART_DELAY, partial(self.run_resolver, task.id)
            )
            scheduled = True
        if scheduled:
            if source == "watchdog":
                self._show_event(
                    task,
                    "run aborted after stall — restarting (it resumes from "
                    "where it stopped)",
                )
            else:
                self._show_event(
                    task,
                    "run restarted by Ctrl+R (it resumes from where it stopped)",
                )
        return scheduled
