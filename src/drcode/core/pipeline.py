"""The pipeline core: the single `_advance` gate and its satellites.

The role-specific layers live in the sibling `pipeline_*.py`
modules and are composed into `PipelineLayer` below — the one name
`drcode.tui.pipeline` has always exported (the app's MRO plugs it in
between `ActionsLayer` and `App`).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pydantic_ai.agent import AgentRun

    from ..agent import AgentDeps, TesterDeps

from ..agent import (
    all_user_prompts,
    backdate_user_prompt,
    serialize_messages,
)
from ..config import Config
from ..keepawake import statuses_hold_awake
from ..models import Task, TaskKind, TaskStatus, VerificationStatus
from ..providers import AgentRole
from ..settings import TaskIsolation, Verification
from .pipeline_agent_run import PipelineAgentRunLayer
from .pipeline_compaction import PipelineCompactionLayer
from .pipeline_deps import PipelineDepsLayer
from .pipeline_hooks import PipelineHooksLayer
from .pipeline_net import PipelineNetLayer
from .pipeline_resolver import PipelineResolverLayer
from .pipeline_tester import PipelineTesterLayer
from .state import CoreState
from .usage import CACHE_ALERT_RATE, CACHE_ALERT_STREAK


class PipelineCoreLayer(CoreState):
    @property
    def parallel_limit(self) -> int:
        """Effective number of parallel development slots: the

        `parallel_tasks` project setting, but only under worktree

        isolation — each parallel task needs its own worktree, so

        anything else behaves as 1 (the persisted value stays, warned

        about at startup)."""

        if (
            self.settings.task_isolation is TaskIsolation.WORKTREE
            and self.task_env.active
        ):
            return max(1, self.settings.parallel_tasks)

        return 1

    @property
    def tester_limit(self) -> int:
        """Effective number of parallel tester rounds: the
        `parallel_testers` project setting, but only under worktree
        isolation (each concurrently tested task needs its own tree) —
        anything else behaves as 1 (the persisted value stays, warned
        about at startup). Testers never occupy a development slot."""

        if (
            self.settings.task_isolation is TaskIsolation.WORKTREE
            and self.task_env.active
        ):
            return max(1, self.settings.parallel_testers)

        return 1

    @property
    def tester_running(self) -> bool:
        """Whether ANY tester round is in flight (one flag over the
        per-task `_tester_runs` registry). The setter is a compatibility
        seam: True registers an anonymous placeholder run when the
        registry is empty, False drops every entry."""

        return bool(self._tester_runs)

    @tester_running.setter
    def tester_running(self, value: bool) -> None:
        if value:
            if not self._tester_runs:
                self._tester_runs[""] = 0
        else:
            self._tester_runs.clear()

    @property
    def tester_slots_free(self) -> bool:
        """Whether another tester round may start right now."""

        return len(self._tester_runs) < self.tester_limit

    @property
    def _tester_task_ids(self) -> list[str]:
        """Ids of the tasks with a tester round in flight (registration
        order; anonymous placeholders excluded)."""

        return [tid for tid in self._tester_runs if tid]

    @property
    def agent_running(self) -> bool:
        """Whether ANY development agent run is in flight (parallel

        slots: one flag over the per-task run registry — the testers

        have their own registry, `_tester_runs`)."""

        return bool(self._agent_runs)

    def _coding_config(self) -> Config:
        """Effective model connection of the coding agent (resolved against

        the project's per-role selection and the user-level catalog)."""

        return self.resolved_config(AgentRole.CODING)

    @staticmethod
    def _task_role(task: Task) -> AgentRole:
        """The agent role serving the task's main transcript: research

        tasks run on the research role (which falls back to the coding

        model when nothing is selected for it — see

        `providers.resolve_effective`), everything else on the coding role."""

        return (
            AgentRole.RESEARCH if task.kind is TaskKind.RESEARCH else AgentRole.CODING
        )

    @staticmethod
    def _todo_instructions(task: Task) -> str | None:
        """Delegating alias for `agent.todo_instructions` — the checklist

        block injected into the model context.



        The injection point is the TAIL of every model request now (a

        synthetic last message via `agent_model.TailInjectionModel`, wired by

        `_prepare_agent_run` through `build_agent(todo_supplier=...)`):

        pydantic-ai recomputes the supplier from the task's current state

        for EVERY request, so a checklist created (or updated) mid-activation

        is visible to the remaining requests of that run — the liveness the

        old leading dynamic-instructions hook provided, minus the prefix-cache

        invalidation it caused (#a0a55d3d). The alias stays for tests and

        the state protocol."""

        from ..agent import todo_instructions

        return todo_instructions(task)

    def _todo_tail_block(self, task_id: str) -> str | None:
        """The live supplier handed to `build_agent(todo_supplier=...)` at
        activation: re-reads the task from the manager for EVERY model
        request, so the tail block always mirrors the CURRENT checklist
        state. None for non-feature tasks and empty lists (the wrapper
        then passes the request through untouched); a fully closed
        unchanged checklist degrades to the one-line complete stub
        (agent_tools.todo_instructions)."""
        from ..agent import todo_instructions

        return todo_instructions(self.manager.get(task_id))

    def _principles_digest(self, task: Task, *, tester: bool) -> str | None:
        """The accepted-principles digest block handed to
        `build_agent`/`build_tester_agent(principles_digest=...)` at
        activation (stage 2 of the principles feature — see
        `drcode.principles_digest`).

        Gated by the project's `principles_mode`: auto (the default) is
        off while the registry holds no principle files and on as soon as
        it does; explicit on/off override it. The digest is built from the
        ACCEPTED + UNDER_REVIEW principles only; no active principles —
        nothing is injected (an empty rules block would be pure noise).
        The tester flag swaps in the enforcement preamble (a violation is
        a retry_here failure carrying `violated_principle`).

        An overflow (the digest exceeded its size cap and whole principles
        were omitted) is surfaced to the user as a service event — a
        silently unenforced accepted principle is the exact failure this
        feature exists to prevent. Read at activation, so a settings
        toggle and every registry change reach the next run/round.
        """
        from ..principles_digest import build_principles_digest, digest_block

        mode = self.settings.principles_mode
        if not mode.effective(bool(self.manager.principles.principles)):
            return None
        build = build_principles_digest(self.manager.principles)
        if build is None:
            return None
        if build.omitted:
            self._show_event(
                task,
                f"Principles digest truncated: {build.omitted} of "
                f"{build.active} accepted principle(s) omitted (digest "
                "size cap) — they are still readable via read_principle.",
            )
        return digest_block(build, tester=tester)

    def _skills_block(self, task: Task, role: AgentRole) -> str | None:
        """The "Available skills" prompt block for a role, handed to
        `build_agent`/`build_tester_agent(skills_block=...)` at activation
        (stage 1 of the skills feature — see `drcode.skills`).

        Gated by `ProjectSettings.skills_enabled`: the role's enabled
        names are resolved against the DISCOVERED skills of the MAIN
        checkout (`manager.storage.root` — the project's .drcode/skills,
        not the task worktree's, mirroring the principles registry), the
        global user-config skills and the project-shadows-global rule are
        all `drcode.skills.discover_skills`'s business. NOTHING is read
        from disk until the role has at least one enabled name — the
        default (everything off) costs zero discovery and zero prompt
        bytes. Discovery failures and invalid skills degrade to service
        events (deduplicated per task via _show_event_once), never an
        exception (principles 0c5910b6 / 717651f7). Subagents are never
        given skills (fixed in drcode.skills); the resolver and utility
        agents have no role key here and always get None.
        """
        from ..prompts import skills_prompt_block
        from ..skills import discover_skills, enabled_skills

        role_key = {
            AgentRole.RESEARCH: "research",
            AgentRole.CODING: "coder",
            AgentRole.TESTER: "tester",
        }.get(role)
        if role_key is None:
            return None
        if not self.settings.skills_enabled.get(role_key):
            return None
        discovered = discover_skills(
            self.manager.storage.root,
            on_event=lambda text: self._show_event_once(task, text, kind="skills"),
        )
        block = skills_prompt_block(enabled_skills(role_key, self.settings, discovered))
        return block or None

    def _wait_announcer(
        self, task_id: str | None, role: AgentRole
    ) -> Callable[[int, int], None] | None:
        """The slot-wait announcer handed to `build_agent(announce_wait=...)`
        at activation (and by every other model builder that serves a task).

        Returned callable is invoked by `agent_model.ThrottledModel` while a
        request has been queued for a provider slot for longer than
        `THROTTLE_WAIT_ANNOUNCE_SECONDS`: without it a throttled request is
        indistinguishable from a hung run — the "active, nothing happening"
        confusion of incident #a2dc8424. It drops a service event into the
        task's chat (never the model context), deduplicated per task and wait
        so a long queue does not flood the log with identical lines.

        None (no task, e.g. the title generator or the catalog probe) means
        the wait stays silent — there is no chat to explain it in.
        """
        if task_id is None:
            return None

        def announce(limit: int, busy: int) -> None:
            try:
                task = self.manager.get(task_id)
            except KeyError:  # deleted while its request was queued
                return
            self._show_event_once(
                task,
                f"Waiting for a free {role.value} provider slot "
                f"({busy}/{limit} busy) — the provider's "
                "max_parallel_requests cap is saturated; the request is "
                "queued, not stuck.",
            )

        return announce

    def _cache_hit_alert(self, task_id: str, key: str, rate: float) -> None:
        """The alert callback of `core.usage.CacheHitRateMonitor`: a
        "cache hit-rate упал до X%" service event in the task's chat —
        the same visibility pattern as the throttle wait announcement
        above, deduplicated per task and wording by `_show_event_once`
        (the monitor fires once per low-hit episode on top of that, so a
        long invalidation is one line, not a flood). Cached prompt tokens
        cost a fraction of uncached ones, and a collapsing hit-rate is
        otherwise invisible until the bill arrives (#a0a55d3d)."""
        try:
            task = self.manager.get(task_id)
        except KeyError:  # deleted while the streak accumulated
            return
        self._show_event_once(
            task,
            f"Cache hit-rate упал до {round(rate * 100)}% "
            f"({key}; {CACHE_ALERT_STREAK} запрос(ов) подряд ниже "
            f"{round(CACHE_ALERT_RATE * 100)}% — возможна инвалидация "
            "префикса кэша).",
        )

    def _mcp_toolsets(self, task: Task, role: AgentRole) -> list:
        """External MCP toolsets of one role (docs/mcp-client-design.md
        §1.3/§2), resolved at activation like every other role-keyed
        decision. Fresh toolset instances every call; an empty roles
        matrix — the safe default — yields [] for every role.

        Config warnings (a corrupted layer, a disabled/unknown server, a
        prefix collision) land in the task's service events (kind "mcp"):
        chat-only, never the model context.
        """

        def notify(text: str) -> None:
            try:
                self._show_event_once(task, text, kind="mcp")
            except Exception:  # noqa: BLE001, S110 - visibility never fatal
                pass

        # Deferred: the MCP client stack (pydantic_ai toolsets) must not
        # load on the TUI cold start.
        from ..mcp.client_toolsets import mcp_toolsets_for

        return mcp_toolsets_for(role, project_root=self.project_root, notify=notify)

    def _todo_completion_warning(self, task: Task) -> None:
        """Completion soft gate: when a task leaves development with

        unchecked checklist items, the human sees a service event listing

        them (never fatal — the agent may have consciously skipped items,

        or the user pressed Done by hand). The checklist state is also

        re-injected on the next activation, so a re-queued task's agent

        sees what is still open."""

        unchecked = task.unchecked_todos

        if not unchecked:
            return

        items = "; ".join(f"({i}) {t.text}" for i, t in enumerate(unchecked, 1))

        self._show_event(
            task,
            f"Task completed with {len(unchecked)} unchecked todo item(s): {items}",
        )

    def _next_testing(self) -> Task | None:
        """Oldest task in TESTING (crash/abort mid-test) whose retry backoff
        has expired. Tasks whose tester run failed recently are skipped
        until their scheduled retry time. A TESTING task the tester already
        PASSED is not "testing" — it awaits the external review verdict
        (see _next_review) and is never re-tested. Bug reports have
        priority: when several tasks of different kinds are waiting for
        the tester, bug tasks are picked before everything else (within
        each kind — oldest first)."""
        now = time.monotonic()
        candidates = [
            t
            for t in self.manager.all_tasks()
            if t.status is TaskStatus.TESTING
            and t.verification is not VerificationStatus.PASSED
            and self._tester_retry_at.get(t.id, 0.0) <= now
            and t.id not in self._tester_runs
        ]
        if not candidates:
            return None
        candidates.sort(key=lambda t: (t.kind is not TaskKind.BUG, t.created_at))
        return candidates[0]

    def _schedule_pipeline_timer(
        self, delay: float, callback: Callable[[], Any]
    ) -> None:
        """Schedule a deferred pipeline tick (retry backoffs, the
        failed-queue rescue, the nudge restart) — unless the app is being
        dismantled. Every deferred tick eventually re-enters the pipeline
        (`_advance` / `run_agent`): scheduling one into a closing event
        loop either raises outright (`create_task` → `call_soon` on a
        closed loop) or fires the callback into a dead DOM — the same
        teardown race the `_advance`/`run_agent` entry guards (see
        32abee3) catch one step later, at the source here."""
        if not self.host.host_active:
            return
        self.host.host_set_timer(delay, callback)

    def _next_review(self) -> Task | None:
        """A task the tester passed (TESTING + PASSED) whose external
        review may run now: the sync verdict call after a tester round, or
        the retry of a failed/unfinished one. Only meaningful when the
        project defines on_review in `.drcode/workflow.py`."""
        if self.workflow is None or not self.workflow.has("on_review"):
            return None
        now = time.monotonic()
        return next(
            (
                t
                for t in self.manager.all_tasks()
                if t.status is TaskStatus.TESTING
                and t.verification is VerificationStatus.PASSED
                and self._review_retry_at.get(t.id, 0.0) <= now
            ),
            None,
        )

    def _advance(self) -> None:
        """The single pipeline gate: every state change re-enters here.
        Thin wrapper so the keep-awake assertion is re-evaluated on EVERY
        path — including the early returns of the gate itself (a tester
        dispatch, an external review) that would otherwise skip a tail
        hook. See _update_keepawake below."""
        self._advance_gate()
        self._update_keepawake()

    def _keepawake_busy(self) -> bool:
        """Whether the machine must be kept awake right now: a run in
        flight (agent, tester, external review) or any task in a status
        the pipeline may still act on (QUEUED/ACTIVE/TESTING — see
        drcode.keepawake.BUSY_STATUSES; dependency-blocked QUEUED counts,
        a manual `git merge drcode/<dep>` can unblock it at any time).
        HOLD, AWAITING_CLARIFICATION and COMPLETED do not hold it."""
        if (
            self.agent_running
            or self.tester_running
            or self._review_running
            or self._resolver_running
        ):
            return True
        return statuses_hold_awake(t.status for t in self.manager.all_tasks())

    def _update_keepawake(self) -> None:
        """Recompute the sleep assertion from the busy state and the
        project setting. Called from the _advance wrapper (every pipeline
        transition) and the periodic tick in on_mount (which doubles as
        the caffeinate respawn check). Teardown always releases. When the
        held/unheld state flips, the header status is re-rendered so the
        `· no-sleep` marker never goes stale."""
        was_active = self.keepawake.active
        if not self.host.host_active:
            self.keepawake.stop()
            return
        if not self.settings.keep_awake or not self._keepawake_busy():
            self.keepawake.stop()
        else:
            self.keepawake.start("drcode: task in flight")
        if self.keepawake.active != was_active:
            self.refresh_status()

    def _advance_gate(self) -> None:
        """The single pipeline gate: a test that can start right now has
        absolute priority over development.

        Every path that used to promote the queue goes through here. The
        historical rule "a new development run can never start while any
        task is awaiting verification" holds in full for a single
        development slot (parallel_limit == 1). With parallel slots the
        block is narrowed: development is held back only while the tester
        is FREE and a TESTING task is ready to be tested right now (that
        test is dispatched first and the gate returns). A tester run
        already in flight — or a TESTING task waiting for the busy
        tester's single slot or sitting in its retry backoff — does not
        stop free development slots from being filled; the tester reaches
        the queued TESTING tasks as each of its rounds ends (bug reports
        land at the queue head, so `_dispatch_promotions` picks them up
        first). The same holds for the external review
        (`.drcode/workflow.py` on_review): a task the tester passed but
        the reviewer has not judged yet keeps the pipeline in the
        "development finished, verdict outstanding" state (it stays
        TESTING), and the review worker advances the pipeline on its own
        completion — under parallel slots an in-flight review also leaves
        the free development slots to the queue (on a single slot it
        still owns the pipeline outright).
        """
        if not self.host.host_active:
            # Teardown race: deferred set_timer callbacks (retry backoffs,
            # the failed-queue rescue, the dependency poll tick) can fire
            # while the app is being dismantled — the DOM is already gone,
            # so anything below (chat_log access via refresh paths) would
            # raise NoMatches. Skip the tick (same pattern as _poll_activity).
            return
        if self.tester_slots_free:
            # Tester-side duties — any of them firing returns: while a
            # test can start right now, no development is promoted.
            if self.settings.verification is Verification.NONE:
                # No tester at all: every task that reached TESTING (this
                # tick or left over from a run started under another
                # setting) is completed straight away, and the queue
                # continues below.
                finalized = [
                    t
                    for t in self.manager.all_tasks()
                    if t.status is TaskStatus.TESTING
                ]
                for t in finalized:
                    self.manager.complete_without_verification(t.id)
                if finalized:
                    self.refresh_sidebar()
            if self._review_running:
                # A review worker is in flight; its completion path advances
                # the pipeline (a second dispatch here would cancel it —
                # hence no re-dispatch below either). Single slot: nothing
                # else may run meanwhile. Parallel slots: the in-flight
                # review is unrelated to the queued dependents and does not
                # keep free development slots idle (same narrowing as a
                # tester run in flight) — fall through to the promotion
                # tail.
                if self.parallel_limit == 1:
                    return
            else:
                review = self._next_review()
                if review is not None:
                    # Set synchronously: two _advance() calls within one tick must
                    # not start two review workers (mirrors the tester_running flag).
                    self._review_running = True
                    self._review_task_id = review.id
                    self.refresh_status()
                    self.run_external_review(review.id)
                    return
            if not (self.workflow is not None and self.workflow.has("on_review")):
                # No external review hook: a TESTING task the tester already
                # passed (left over when the workflow file was removed
                # mid-flight) would block the pipeline forever — finalize it
                # the way the review's accept would have.
                stale = next(
                    (
                        t
                        for t in self.manager.all_tasks()
                        if t.status is TaskStatus.TESTING
                        and t.verification is VerificationStatus.PASSED
                    ),
                    None,
                )
                if stale is not None:
                    self.manager.finalize_verified(stale.id)
                    self.refresh_sidebar()
            testing = self._next_testing()
            if testing is not None:
                # Registered synchronously: two _advance() calls within one
                # event-loop tick must neither exceed the tester limit nor
                # pick the same task twice (_next_testing skips registered
                # tasks). Fill every free tester slot in this pass.
                while testing is not None:
                    self._tester_runs[testing.id] = 0
                    self.run_tester(testing.id)
                    if not self.tester_slots_free:
                        break
                    testing = self._next_testing()
                return
        # -- promotion tail (reached with the tester busy, too) ------------
        if self.parallel_limit == 1 and (
            self.tester_running
            or any(t.status is TaskStatus.TESTING for t in self.manager.all_tasks())
        ):
            # Single development slot: testing keeps its absolute priority —
            # no development starts while a tester run is in flight or any
            # task awaits verification (also covers a TESTING task inside
            # its retry backoff window — the retry timer will call
            # _advance() again — and the window where a comment re-queued
            # the tested task while its tester round is still running).
            return
        if any(t.depends_on for t in self.manager.queued()):
            # The dependency gate is active: mergedness of the depends_on
            # branches must be checked with git OFF the event loop — hand
            # the whole promotion tail to the worker (exclusive group: a
            # re-entrant _advance() cancels the pending one instead of
            # promoting twice).
            self._promote_with_dependencies()
            return
        if self._dispatch_promotions(blocked=None):
            self.refresh_status()
        else:
            self._notify_pipeline_settled()
            self.refresh_status()

    def _dispatch_promotions(self, blocked: set[str] | None) -> bool:
        """Fill the free development slots from the queue: promote tasks
        one by one (promote_next) while slots remain, dispatching each
        promoted task's run_agent in its own worker group. `blocked` is
        the dependency gate's set (None when there is no gate), computed
        ONCE per pass by the caller — promotion itself never changes the
        mergedness of a dependency branch.

        The failed-queue deadlock escape (see _promote_failed_queue) runs
        inside the loop: a queue where every remaining task failed this
        session gets rescued into the free slots.

        Returns True when at least one task was promoted (the caller
        skips the settled notification then)."""
        if not self.host.host_active:
            # Teardown race: the dependency-gate worker calls this directly
            # (not through _advance's guard) after its off-loop git check —
            # the app can be dismantled while that check runs.
            return False
        promoted_any = False
        while (
            len(self.manager.active_tasks()) - len(self._zombie_active_ids())
            < self.parallel_limit
        ):
            promoted = self.manager.promote_next(
                exclude=self._agent_failed,
                blocked=blocked,
                # promote_next counts raw ACTIVE tasks against its cap;
                # the zombie discount widens the cap accordingly (a
                # zombie must not eat a slot — see _zombie_active_ids).
                max_active=self.parallel_limit + len(self._zombie_active_ids()),
            )
            if promoted is None:
                # Deadlock escape: the queue is not empty, but every
                # promotable task in it failed earlier this session.
                promoted = self._promote_failed_queue(blocked=blocked)
            if promoted is None:
                break
            if not promoted.unfinished:
                # A FRESH activation (new queue pickup or a clarification
                # answer — the same boundary that resets the delegation
                # budget): the LLM task sizer may attempt again here. A
                # failed sizing retries on the next activation only, never
                # on a re-entry into the same activation's run (see
                # _maybe_size_task).
                self._agent_sizer_attempted.discard(promoted.id)
            self.notifier.pipeline_busy()
            self.run_agent(promoted.id)
            promoted_any = True
        return promoted_any

    # Backoff schedule of the failed-queue deadlock escape (see
    # _promote_failed_queue): rescue rounds of a queue that keeps failing
    # grow from this base up to the cap, so a persistently broken model
    # cannot hot-loop the whole backlog (an instantly failing task would
    # otherwise cycle error → promote next → error forever).
    _FAILED_QUEUE_RETRY_BASE = 60.0
    _FAILED_QUEUE_RETRY_CAP = 600.0

    def _promote_failed_queue(self, blocked: set[str] | None = None) -> Task | None:
        """Deadlock escape for a queue of session-failed tasks.

        A task whose run crashed (network outage, model error) is demoted
        back to the queue and excluded from promotion via _agent_failed for
        the rest of the session, so one broken task can't loop the queue.
        That exclusion is session-only (not persisted), which used to make
        the situation where EVERY queued task is failed a dead end: nothing
        can be promoted until the app is restarted (or the connection probe
        recovers and _recover_from_outage fires).

        Now, when no development slot is free (nothing is active under
        parallelism 1; all slots taken otherwise) and every queued task
        carries the error flag, the flag is forcibly lifted from all of
        them and the next task is promoted by the ordinary priority rules
        — the queue keeps working instead of stalling. A notification
        reports how many tasks were rescued this way.

        The lift applies only to plausibly-transient failures: tasks whose
        failure is deterministic (`_agent_dead` — e.g. a transcript over
        the model's context window, rejected with the same 400 on every
        attempt; or `_agent_config_dead` — the response cut off by the
        model's max_tokens cap, the same guaranteed truncation on every
        attempt until the setting changes, incident #fbc805da) are never
        lifted, otherwise they would loop error → rescue → error forever.
        When every failed task is dead, the escape does not fire — the
        settled-pipeline notification reports those tasks as needing
        manual intervention (a config-dead task resumes on its own once
        the model configuration changes — see invalidate_resolved_configs).

        `blocked` (the dependency gate's set, when the caller computed one)
        counts as "cannot be rescued": dependency-blocked tasks are neither
        lifted nor promoted, and they don't keep the rescue from firing for
        the genuinely failed ones.

        Returns the promoted task, or None when the escape does not apply
        (no free slot, the queue holds a non-failed task, or the next
        rescue round is still within its backoff window — a timer
        re-enters _advance() when the window expires).
        """
        if (
            len(self.manager.active_tasks()) - len(self._zombie_active_ids())
            >= self.parallel_limit
        ):
            return None
        if self._outage_active():
            # A network outage is in progress (some task sits in the
            # outage-mode wait): rescue rounds would only fire full model
            # requests at a gateway the outage probe just proved
            # unreachable. The outage ticks re-advance the pipeline, and
            # the first successful model call resets this escape's backoff
            # — so the rescue happens right after the recovery, not
            # against the dead network.
            return None
        queued = self.manager.queued()
        # Only plausibly-transient failures are rescuable: a deterministically
        # dead task (_agent_dead — e.g. a transcript over the model's context
        # window) or a config-deterministic one (_agent_config_dead — the
        # response cut off by the max_tokens cap, incident #fbc805da) keeps
        # its exclusion; lifting it would just re-run the same guaranteed
        # error (a full-price request each round).
        rescuable = [
            t
            for t in queued
            if t.id in self._agent_failed
            and t.id not in self._agent_dead
            and t.id not in self._agent_config_dead
            and (blocked is None or t.id not in blocked)
        ]
        if not rescuable or any(
            t.id not in self._agent_failed and (blocked is None or t.id not in blocked)
            for t in queued
        ):
            return None
        now = time.monotonic()
        if now < self._failed_queue_retry_at:
            # This rescue round must still wait out its backoff: settle for
            # now — the timer scheduled below re-calls _advance() in time.
            return None
        self._failed_queue_rounds += 1
        delay = min(
            self._FAILED_QUEUE_RETRY_BASE * 2 ** (self._failed_queue_rounds - 1),
            self._FAILED_QUEUE_RETRY_CAP,
        )
        self._failed_queue_retry_at = now + delay
        self._schedule_pipeline_timer(delay, self._advance)
        rescued = rescuable
        for t in rescued:
            self._agent_failed.discard(t.id)
            self._show_event(
                t,
                "Task failed and was excluded from development "
                "for the rest of the session; no error-free tasks remain "
                "in the queue — exclusion lifted, task back in development.",
            )
        self.notifier.failed_tasks_requeued(len(rescued))
        return self.manager.promote_next(
            blocked=blocked,
            max_active=self.parallel_limit + len(self._zombie_active_ids()),
        )

    def _notify_pipeline_settled(self) -> None:
        """Notifications: the gate settled without starting anything.

        Only meaningful when the pipeline is really idle — nothing is being
        developed or tested and no task is active. Then either the queue is
        empty (everything processed) or tasks remain that cannot be taken
        into development right now (all held / awaiting clarification /
        failed this session / queued without any input). Both states are
        reported once per transition — the notifier deduplicates; the very
        first evaluation after app startup only primes the state (a cold
        start on an empty queue must not announce "queue is empty").
        """
        if self.tester_running or self.agent_running:
            return
        if self.manager.active_tasks():
            return
        if any(t.status is TaskStatus.TESTING for t in self.manager.all_tasks()):
            return
        remaining = [
            t for t in self.manager.all_tasks() if t.status is not TaskStatus.COMPLETED
        ]
        if not remaining:
            self.notifier.pipeline_idle(
                blocked=False,
                detail="",
                prime=not self._notifications_primed,
            )
            self._notifications_primed = True
            return
        # Tasks remain, but promote_next() found nothing to activate:
        # explain why none of them can be taken into development.
        reasons: list[str] = []
        held = sum(1 for t in remaining if t.status is TaskStatus.HOLD)
        if held:
            reasons.append(f"on hold: {held}")
        awaiting = sum(
            1 for t in remaining if t.status is TaskStatus.AWAITING_CLARIFICATION
        )
        if awaiting:
            reasons.append(f"awaiting a clarifying question: {awaiting}")
        dead = sum(1 for t in remaining if t.id in self._agent_dead)
        if dead:
            reasons.append(
                f"transcript over the model's context window "
                f"(needs manual intervention): {dead}"
            )
        config_dead = sum(1 for t in remaining if t.id in self._agent_config_dead)
        if config_dead:
            reasons.append(
                "responses over the model's max_tokens cap "
                "(raise role_max_tokens; returns to development "
                f"automatically on a model-settings change): {config_dead}"
            )
        failed = sum(
            1
            for t in remaining
            if t.id in self._agent_failed
            and t.id not in self._agent_dead
            and t.id not in self._agent_config_dead
        )
        if failed:
            reasons.append(f"failed this session: {failed}")
        idle = sum(
            1
            for t in remaining
            if t.status is TaskStatus.QUEUED
            and t.id not in self._agent_failed
            and not t.pending_input
            and not t.unfinished
        )
        if idle:
            reasons.append(f"queued without task text: {idle}")
        # Tasks waiting on the dependency gate (last computed set — the
        # git check runs only in the promote worker): reported separately
        # from the "queue empty" idle state, so a backlog of chained tasks
        # never reads as "everything processed".
        dep_blocked = sum(
            1
            for t in remaining
            if t.status is TaskStatus.QUEUED and t.id in self._dep_gate
        )
        if dep_blocked:
            reasons.append(f"blocked by dependencies: {dep_blocked}")
        self.notifier.pipeline_idle(
            blocked=True,
            detail=("Reasons: " + ", ".join(reasons) + ".") if reasons else "",
            prime=not self._notifications_primed,
        )
        self._notifications_primed = True

    def _persist_task_messages(
        self,
        task: Task,
        run: AgentRun[AgentDeps, str] | None,
        generation: int | None = None,
    ) -> None:
        """Snapshot the transcript produced so far into the task.

        One agent turn can run for minutes (many model requests and tool
        calls). Saving only on turn completion leaves the stored history
        stale while the agent works: switching to the task then shows
        nothing new (for a fresh task — nothing at all), and an interrupted
        turn (abort, a follow-up comment cancelling the exclusive worker)
        lost everything it had done. Persisting after every completed node
        keeps both the on-disk history and `view_task` current.

        The snapshot may end with an incomplete exchange (tool calls
        without results), which the model API would reject on resume —
        `resumable_history()` trims that tail when the transcript is next
        loaded as history.

        `run` is None when the failure happened before the run context was
        entered (e.g. `agent.iter()` or `resumable_history()` raised); there
        is nothing new to persist then — the pending input is re-queued by
        the caller and retried on the next activation.

        Each persist also re-stamps `task.last_run_end` (guarded by the
        run's `generation`: a superseded run must not re-stamp over a
        newer run). The stamp then means "the moment the run last wrote
        to the transcript" — which is exactly the semantics the pre-run
        idle gate documents — and a crash (kill/OOM) that skips the
        worker's finally-block stamp leaves the DISK stamp at the last
        node boundary instead of the previous run's end: after a restart
        the idle gate measures the honest gap.
        """
        if run is None:
            return
        try:
            messages = run.all_messages()
        except Exception:  # noqa: BLE001 - state may be mid-teardown after cancel
            return
        task.messages = serialize_messages(messages)
        if (
            generation is not None
            and self._agent_generations.get(task.id) == generation
        ):
            task.last_run_end = datetime.now(UTC)
        self.manager.storage.save(task)

    def _flush_in_flight_prompt(self, task: Task) -> None:
        """Persist a consumed-but-not-yet-transcribed prompt of `task`.

        run_agent pops the queued prompts from pending_input as soon as the
        run starts and records them in `_consumed_prompts`; the transcript
        picks them up only at the first node boundary. A cancel arriving in
        between drops the pending_input copy AND skips the run's own persist
        (its CancelledError handler only acts on an ACTIVE task) — without
        this flush the user's brief would vanish from the chat history and
        only the "cancelled" service event would remain.
        """
        in_flight = self._consumed_prompts.pop(task.id, None)
        if in_flight is None or in_flight[0] in all_user_prompts(task.messages):
            return
        from pydantic_ai.messages import ModelRequest, UserPromptPart

        request = ModelRequest(parts=[UserPromptPart(content=in_flight[0])])
        # The prompt was typed when it was queued, not when this run
        # consumed it — keep the chat thread chronological (same backdating
        # the node-boundary persist path does).
        backdate_user_prompt([request], in_flight[0], in_flight[1][0].at)
        task.messages.extend(serialize_messages([request]))

    def _persist_tester_messages(
        self, task: Task, run: AgentRun[TesterDeps, str] | None
    ) -> None:
        """Snapshot the tester transcript into the task's last testing round.

        Mirrors _persist_task_messages for the tester run: without it the
        tester's reasoning, tool calls and answer would exist only in the
        chat widgets and vanish from the history on the next view_task().
        The round entry is created up front by run_tester; `run` is None
        when the failure happened before the run context was entered.
        """
        if run is None:
            return
        try:
            messages = run.all_messages()
        except Exception:  # noqa: BLE001 - state may be mid-teardown after cancel
            return
        if not task.tester_messages:
            task.tester_messages.append([])
        task.tester_messages[-1] = serialize_messages(messages)
        self.manager.storage.save(task)


class PipelineLayer(
    PipelineDepsLayer,
    PipelineHooksLayer,
    PipelineTesterLayer,
    PipelineResolverLayer,
    PipelineAgentRunLayer,
    PipelineCompactionLayer,
    PipelineNetLayer,
    PipelineCoreLayer,
):
    """The full pipeline: every sub-layer composed over `DrCodeState`.

    The split keeps the app's class line (`DrCodeApp(ChatViewLayer,
    ActionsLayer, PipelineLayer, App[None])`) and the test import
    (`from drcode.tui.pipeline import PipelineLayer`) untouched — this
    class resolves every method the monolith used to define.
    """
