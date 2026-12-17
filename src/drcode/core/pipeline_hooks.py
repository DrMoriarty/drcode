"""Custom workflow hooks (`.drcode/workflow.py`).

Split out of the former monolithic `tui/pipeline.py`: the lifecycle
hooks around a task's run (on_task_start, on_development_done,
on_tester_passed, on_accepted / on_research_accepted) plus the
unmerged-work reminder and the research completion finalization.
"""

from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path
from typing import Any

from ..merge_engine import in_progress as merge_in_progress
from ..models import Task, TaskKind, TaskStatus
from ..task_env import branch_for
from .state import CoreState
from .worker_runtime import work


class PipelineHooksLayer(CoreState):
    # -- external review (.drcode/workflow.py hooks) -----------------------------------

    def _hook_env(self, task: Task) -> tuple[Path, dict[str, str] | None]:
        """Where a workflow hook for `task` runs: with per-task worktree
        isolation on — inside the task's worktree (the payload describes
        that tree in `git.*` and carries the `worktree` path/branch entry);
        without it — the project directory as before. The isolation mode
        is the task's PIN (`active_for`): a task first activated under
        isolation keeps its worktree payload — and thus its merge hook —
        even after the setting was turned off mid-task. A branch-only
        `worktree` entry (the directory is already removed under
        `worktree_removal: on_completion`, the branch with the task's
        work survives) also runs the hook from the project root — the
        accept-merge hooks only need `worktree.branch`."""
        info = self.task_env.worktree_info(task.id, task)
        if info is not None and "path" in info:
            return Path(info["path"]), info
        return self.project_root, info

    async def _run_task_start_hook(self, task: Task) -> str | None:
        """`on_task_start` before the first activation: branch checkout and
        friends. Returns the hook's "instructions" text (injected into the
        coding agent's first prompt), None when there is nothing to inject.
        Never fatal: a failing hook is logged and the run proceeds. Fires
        only when the transcript is still empty — the hook must not run
        again on every resume; it is the script's job to be idempotent
        beyond that."""
        workflow = self.workflow
        if workflow is None or not workflow.has("on_task_start"):
            return None
        if task.messages:
            return None  # not the first activation
        cwd, wt = self._hook_env(task)
        result = await workflow.call("on_task_start", task, cwd=cwd, worktree=wt)
        if not result.ok:
            self._show_event(
                task,
                f"Workflow on_task_start failed (continuing without it): "
                f"{result.error}",
                kind="workflow",
            )
            return None
        instructions = str(result.output.get("instructions") or "").strip()
        if instructions:
            self._show_event(
                task,
                "Workflow on_task_start: project instructions injected "
                "into the task prompt.",
                kind="workflow",
            )
            return instructions
        return None

    async def _run_development_done_hook(self, task: Task) -> None:
        """`on_development_done` when a development round finishes (push,
        open a PR, …) and before the tester round starts. The returned text
        is kept for the tester's prompt; without a synchronous on_review
        hook this switches the task into the ASYNC review mode — it will
        complete normally and await the verdict via the review poll."""
        workflow = self.workflow
        if workflow is None or not workflow.has("on_development_done"):
            return
        if task.kind is TaskKind.RESEARCH:
            return  # research tasks never go through testing/finalization
        cwd, wt = self._hook_env(task)
        result = await workflow.call("on_development_done", task, cwd=cwd, worktree=wt)
        if not result.ok:
            self._show_event(
                task,
                f"Workflow on_development_done failed (continuing without "
                f"it): {result.error}",
                kind="workflow",
            )
            return
        text = str(result.output.get("text") or "").strip()
        if text:
            self._dev_done_notes[task.id] = text

    async def _run_tester_passed_hook(self, task: Task) -> None:
        """`on_tester_passed` right after the tester stamped the task PASSED
        and the task is finalized (install, deploy, …). Fires on every path
        to COMPLETED-after-PASSED: without an external review directly from
        the tester round's completion, and on a review-mode task when the
        review finally accepts it — after `on_accepted` there (the merge
        must land first, so the install/deploy builds the merged checkout).
        An install step must run no matter which path accepted the task.
        Fail-open like `on_accepted` (an
        install step must not park the task the way the fail-closed
        `on_review` does); its text goes to the service-event log.

        Guard (the pipeline's own invariant — never the script's job):
        an install hook reads "whatever lies in the checkout right now",
        and the main checkout is a mutating shared resource whose state
        after `on_accepted` is not guaranteed. With MERGE_HEAD set (a
        half-done hook merge, e.g. the accept hook failed mid-conflict)
        building the checkout would ship conflict markers — the hook is
        SKIPPED, `task.install_pending` is stamped and the unmerged-work
        tracking re-runs the deferred hook exactly once after the conflict
        is resolved (see _install_rerun_candidates). The hook payload
        additionally pins `git.commit` — the verified commit (the task
        branch tip with isolation, the shared checkout's HEAD without) —
        so a well-written hook never needed the cwd at all."""
        workflow = self.workflow
        if workflow is None or not workflow.has("on_tester_passed"):
            return
        # See _run_accepted_hook: the background completion removal must
        # have finished before a hook reads the worktree state.
        await asyncio.to_thread(self.task_env.wait_removal, task.id)
        if task.kind is TaskKind.RESEARCH:
            return  # research tasks never go through testing/finalization
        if await asyncio.to_thread(merge_in_progress, self.project_root):
            # Half-done merge in the MAIN checkout: skip the hook, defer
            # the install. Loud on purpose — this is the guard that keeps
            # conflict markers out of installed artifacts.
            branch = (
                f"drcode/{task.id}"
                if (self.task_env.active or task.isolation_pinned is True)
                else None
            )
            where = (
                f"merge of {branch} not resolved"
                if branch
                else "unresolved merge in the main checkout"
            )
            self._show_event(
                task,
                f"on_tester_passed SKIPPED: {where} — installing would "
                "ship conflict markers; it will re-run after the conflict "
                "is resolved.",
                kind="workflow",
            )
            if not task.install_pending:
                task.install_pending = True
                task.touch()
                self.manager.storage.save(task)
            return
        commit = await self._pinned_commit(task)
        cwd, wt = self._hook_env(task)
        result = await workflow.call(
            "on_tester_passed", task, cwd=cwd, worktree=wt, commit=commit
        )
        # The hook actually executed (any outcome — fail-open, like the
        # normal path): the deferral is over.
        if task.install_pending:
            task.install_pending = False
            task.touch()
            self.manager.storage.save(task)
        if not result.ok:
            self._show_event(
                task,
                f"Workflow on_tester_passed failed (non-fatal): {result.error}",
                kind="workflow",
            )
            return
        text = str(result.output.get("text") or "").strip()
        if text:
            self._show_event(task, f"on_tester_passed:\n{text}", kind="workflow")

    async def _pinned_commit(self, task: Task) -> str | None:
        """The commit SHA the PASSED verdict was stamped on, for the hook
        payload's `git.commit`: the task branch's tip with isolation (the
        branch survives the worktree removal — the only task state
        guaranteed after `on_accepted`), the shared checkout's HEAD
        without it. None outside a repository. Blocking git — off the
        event loop."""
        env = self.task_env
        if env.active or task.isolation_pinned is True:
            # A pinned task's verdict is stamped on its branch tip even
            # after the setting was turned off (the work still lives
            # there — `branch_tip` honors the pin too).
            return await asyncio.to_thread(env.branch_tip, task.id, task)
        return await asyncio.to_thread(env.head_commit)

    @work(group="install-rerun")
    async def _maybe_rerun_pending_installs(self) -> None:
        """Run the deferred `on_tester_passed` hooks whose blocker is gone
        (`_install_rerun_ids`, collected by _install_rerun_candidates on
        the unmerged-tracking poll / the startup scan). The hook's own
        MERGE_HEAD guard is re-checked on the way: if a merge went
        half-done again, the run just re-stamps install_pending and the
        next poll re-collects the task."""
        if self._install_rerun_running or not self._install_rerun_ids:
            return
        self._install_rerun_running = True
        ids, self._install_rerun_ids = self._install_rerun_ids, []
        try:
            for task_id in ids:
                task = self.manager.get(task_id)
                if task is None or not task.install_pending:
                    continue
                await self._run_tester_passed_hook(task)
        finally:
            self._install_rerun_running = False

    async def _poll_pending_installs(self) -> None:
        """The 10 s poll for deferred installs (the on_tester_passed
        MERGE_HEAD guard stamped `install_pending`): collect re-runnable
        ids off the event loop, then fire the re-run worker. A no-op
        unless some task carries the flag (see _install_rerun_candidates —
        no git before the first candidate). Runs with and without
        isolation: the guard covers both, but the git-indicator poll (the
        isolation-only consumer of the same tracking pass) does not."""
        await asyncio.to_thread(self._unmerged_completed_ids)
        self._maybe_rerun_pending_installs()

    # Hook-merge failure markers: the workflow template's hooks report a
    # failed `git merge` as free text ("merge of drcode/<id> into main
    # FAILED — CONFLICT …", "NOT merged — the checkout has uncommitted
    # changes"). A crashed/nonzero-exit hook arrives as `not result.ok`
    # instead — covered separately in _record_hook_merge_outcome.
    _HOOK_MERGE_FAILURE_MARKERS = ("FAILED", "NOT merged")

    def _record_hook_merge_outcome(self, task: Task, result: Any) -> None:
        """Stamp `task.hook_merge_failed` with the accept hook's merge
        outcome and persist it. The accept hooks are fail-open (the task
        stays COMPLETED), but a FAILED/NOT merged merge must not vanish:
        the flag re-admits the task into the unmerged-work tracking (the
        header's `⎇ N` counter and the startup reminder) so a human
        resolves it — see DrCodeApp._unmerged_completed_ids. A successful
        merge (or a later successful re-run) clears the flag again."""
        failed = not result.ok or any(
            marker in str(result.output.get("text") or "")
            for marker in self._HOOK_MERGE_FAILURE_MARKERS
        )
        if task.hook_merge_failed is failed:
            return
        task.hook_merge_failed = failed
        task.touch()
        self.manager.storage.save(task)
        if failed:
            # A conflicted merge (likely parked in the task's worktree by
            # the merge engine's reversed merge): hand it to the automatic
            # conflict resolver (no-op when isolation is off, no model is
            # configured for the resolver role, or a round is running).
            self._maybe_start_resolver(task.id)

    async def _guard_wrong_fork_merge(self, task: Task, hook: str) -> bool:
        """The git-cherry guard before an accept-hook merge: when the
        task's branch contains commits whose PATCH-IDS are already on the
        base branch (`git cherry` `-` lines), the branch was forked from
        a wrong start point (a detached HEAD stranded mid-rebase — the
        51f2efc8 incident: 3 of 4 branch commits were duplicates of
        already-merged work) and an automatic merge would only drag the
        duplicates through a conflict. The merge is NOT run: a service
        event explains the situation, `task.hook_merge_failed` parks the
        branch for manual analysis (the unmerged-work tracking — the
        header counter and the startup reminder — picks it up; the
        conflict resolver is deliberately NOT started: there is no parked
        conflict to resolve, only a wrong fork point a human must judge).

        Returns True when the merge was blocked (the caller skips the
        hook). A fully-merged branch (`cherry` prints nothing — commits
        reachable from the base are not listed at all) and the normal
        one-task-commit-ahead case produce no duplicates and pass. The
        check degrades to pass-through whenever git cannot answer. A task
        PINNED to isolation is guarded even after the setting was turned
        off — its branch still carries the work the hook would merge."""
        env = self.task_env
        if not env.active and task.isolation_pinned is not True:
            return False
        check = await asyncio.to_thread(env.duplicate_commits, task.id)
        if check is None or not (check[0] > 0 and check[1] > 0):
            # No duplicates, nothing to merge (fully merged), or git
            # could not tell — the historical behavior applies.
            return False
        duplicates, ahead = check
        branch = branch_for(task.id)
        base = await asyncio.to_thread(env.base_branch)
        text = (
            f"{hook} SKIPPED: branch {branch} contains {duplicates} "
            f"commit(s) whose changes are already present in {base} "
            f"({ahead} other commit(s) ahead) — likely forked from a "
            "wrong HEAD (e.g. a detached checkout mid-rebase). Automatic "
            "merge blocked; rebase the branch onto the current tip or "
            "cherry-pick the real work by hand."
        )
        self._show_event(task, text, kind="workflow")
        if not task.hook_merge_failed:
            task.hook_merge_failed = True
            task.touch()
            self.manager.storage.save(task)
        # The chat may be open on another task — also raise a toast.
        self.host.host_notify(
            text, title="Suspicious task branch", severity="warning", timeout=12
        )
        return True

    # The service commit clearing `.drcode/`-only dirt before an accept
    # hook's merge (see _commit_drcode_state). The hook scripts typically
    # `git merge drcode/<id>` into the main checkout — a dirty checkout
    # (goal files and friends mutated by the lifecycle) would abort the
    # merge and park the task with hook_merge_failed.
    _DRCODE_STATE_COMMIT_MESSAGE = "chore(drcode): project state update"

    @staticmethod
    def _porcelain_path(line: str) -> str:
        """The path part of a `git status --porcelain` line (XY + space +
        path), unquoted when git escaped it."""
        path = line[3:]
        if path.startswith('"') and path.endswith('"'):
            path = path[1:-1].replace('\\"', '"').replace("\\\\", "\\")
        # A rename entry reads "old -> new": the new path is what matters.
        return path.split(" -> ", 1)[-1]

    def _commit_drcode_state(self, task: Task) -> str | None:
        """Clear the project checkout's `.drcode/`-only dirt with one
        service commit before an accept hook runs (the guard for team
        projects that track `.drcode/goals/*.json` in git: a lifecycle
        mutation there would otherwise abort the hook's `git merge` and
        park the task with `hook_merge_failed`).

        Rules — deliberately narrow:
        - ONLY when every dirty path lies under `.drcode/`; any dirt
          outside it is the user's work — nothing is committed and the
          hook proceeds (or fails) exactly as before;
        - only ALREADY-TRACKED paths are staged (`git diff --name-only
          HEAD -- .drcode/`); untracked files are left for the user to
          commit deliberately;
        - commit under the caller's `_accept_hook_lock` (mutual
          exclusivity of finalizations), skipped while a merge is in
          progress;
        - fail-open: any git failure yields a warning announcement, never
          an exception — the hook then behaves as it always did.

        Returns the service-event text (None when there was nothing to
        do) — the CALLER shows it: this method runs in a worker thread
        and must not touch the Textual UI. Blocking git — call through
        asyncio.to_thread."""
        root = self.project_root
        if not (root / ".git").exists() or merge_in_progress(root):
            return None

        def git(*args: str) -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                ["git", "-C", str(root), *args],
                check=False,
                capture_output=True,
                text=True,
                timeout=60,
            )

        try:
            status = git("status", "--porcelain")
            if status.returncode != 0 or not status.stdout.strip():
                return None
            dirty = [self._porcelain_path(line) for line in status.stdout.splitlines()]
            if any(not path.startswith(".drcode/") for path in dirty):
                return None
            # Tracked modifications under .drcode/ (staged or not);
            # untracked files never appear here — they stay untouched.
            tracked = git(
                "diff", "--name-only", "HEAD", "--", ".drcode/"
            ).stdout.splitlines()
            if not tracked:
                return None
            staged = git("add", "--", *tracked)
            if staged.returncode != 0:
                return (
                    "Could not stage .drcode/ state before the hook merge "
                    f"(continuing as is): {staged.stderr.strip()}"
                )
            committed = git(
                "commit",
                "-m",
                self._DRCODE_STATE_COMMIT_MESSAGE,
                "--",
                *tracked,
            )
            if committed.returncode == 0:
                return (
                    ".drcode/-only dirt committed before the hook merge "
                    f"({self._DRCODE_STATE_COMMIT_MESSAGE}): "
                    f"{', '.join(tracked)}"
                )
            return (
                "Could not commit .drcode/ state before the hook merge "
                f"(continuing as is): {committed.stderr.strip()}"
            )
        except (OSError, subprocess.SubprocessError) as e:
            return (
                "Could not commit .drcode/ state before the hook merge "
                f"(continuing as is): {e}"
            )

    async def _autocommit_drcode_state(self, task: Task) -> None:
        """The event-loop half of _commit_drcode_state: run the blocking
        git in a worker thread, then announce the outcome as a service
        event (UI work belongs on the event loop)."""
        text = await asyncio.to_thread(self._commit_drcode_state, task)
        if text:
            self._show_event(task, text, kind="workflow")

    async def _run_accepted_hook(self, task: Task) -> None:
        """`on_accepted` after an accept verdict (merge the PR, delete the
        branch, …). Its text goes to the service-event log. Never fatal.

        Serialized through `_accept_hook_lock`: with parallel slots two
        tasks can be accepted around the same moment, and both hooks
        (typically `git merge` into the shared main checkout) must not
        interleave — git's index.lock and conflicting merges would break
        one of them. Fail-open semantics unchanged: a failed hook-merge
        only stamps `task.hook_merge_failed` (unmerged-work tracking picks
        the task up), the task itself stays COMPLETED."""
        workflow = self.workflow
        if workflow is None or not workflow.has("on_accepted"):
            return
        # The completion removal (worktree_removal: on_completion) runs in
        # a background thread — the hook must observe the post-removal
        # state (branch-only worktree payload, directory really gone).
        await asyncio.to_thread(self.task_env.wait_removal, task.id)
        if await self._guard_wrong_fork_merge(task, "on_accepted"):
            return
        async with self._accept_hook_lock:
            # The .drcode/-only dirt (goal lifecycle mutations and friends)
            # must not abort the hook's merge into the shared checkout.
            await self._autocommit_drcode_state(task)
            cwd, wt = self._hook_env(task)
            result = await workflow.call("on_accepted", task, cwd=cwd, worktree=wt)
            self._record_hook_merge_outcome(task, result)
            if not result.ok:
                self._show_event(
                    task,
                    f"Workflow on_accepted failed (non-fatal): {result.error}",
                    kind="workflow",
                )
                return
            text = str(result.output.get("text") or "").strip()
            if text:
                self._show_event(task, f"on_accepted:\n{text}", kind="workflow")

    async def _run_research_accepted_hook(self, task: Task) -> None:
        """`on_research_accepted` right after a RESEARCH task completes —
        the research counterpart of `on_accepted` (research skips testing,
        so the review-accept path never runs for it): the team's script
        merges the docs branch `drcode/<task-id>` back, pushes, opens a
        PR, … Its text goes to the service-event log. Never fatal. The
        payload carries `project` (the user's checkout path and base
        branch) so a hook running inside the task's worktree can still
        merge into the main tree (`git -C <project.path> merge <branch>`).

        Serialized through `_accept_hook_lock`, like `on_accepted` (see
        there): parallel finalizations merge one at a time. A failed
        hook-merge stamps `task.hook_merge_failed` (unmerged-work tracking
        picks the task up) — fail-open, the task stays COMPLETED."""
        workflow = self.workflow
        if workflow is None or not workflow.has("on_research_accepted"):
            return
        # The completion removal (worktree_removal: on_completion) runs in
        # a background thread — the hook must observe the post-removal
        # state (branch-only worktree payload, directory really gone).
        await asyncio.to_thread(self.task_env.wait_removal, task.id)
        if await self._guard_wrong_fork_merge(task, "on_research_accepted"):
            return
        async with self._accept_hook_lock:
            # The .drcode/-only dirt (goal lifecycle mutations and friends)
            # must not abort the hook's merge into the shared checkout.
            await self._autocommit_drcode_state(task)
            project: dict[str, Any] = {"path": str(self.project_root)}
            if self.task_env.available:
                project["base_branch"] = await asyncio.to_thread(
                    self.task_env.base_branch
                )
            cwd, wt = self._hook_env(task)
            result = await workflow.call(
                "on_research_accepted",
                task,
                cwd=cwd,
                worktree=wt,
                extra={"project": project},
            )
            self._record_hook_merge_outcome(task, result)
            if not result.ok:
                self._show_event(
                    task,
                    f"Workflow on_research_accepted failed (non-fatal): {result.error}",
                    kind="workflow",
                )
                return
            text = str(result.output.get("text") or "").strip()
            if text:
                self._show_event(
                    task, f"on_research_accepted:\n{text}", kind="workflow"
                )

    async def _anchor_research_snapshot(self, task: Task) -> None:
        """Make sure the completion snapshot has landed on the task's
        branch before the research hook (or the reminder) looks at it:
        `_snapshot_on_settled` commits the worktree in a background job —
        a hook firing concurrently could merge a branch still being
        written to. Waits for the pending snapshot jobs, then snapshots
        once more synchronously (a no-op when the listener already
        committed everything)."""
        if not (self.task_env.active or task.isolation_pinned is True):
            return
        if self._snapshot_jobs:
            await asyncio.gather(*list(self._snapshot_jobs), return_exceptions=True)
        msg = await asyncio.to_thread(
            self.task_env.snapshot, task.id, "research completed"
        )
        if msg is not None and msg.startswith("snapshot committed"):
            self._show_event(task, msg)

    async def _finalize_research_completion(self, task: Task) -> None:
        """Post-completion steps of a RESEARCH task (research skips
        testing, so none of the PASSED-finalization steps run for it):
        anchor the completion snapshot on the branch, then the
        on_research_accepted hook (merge the docs branch) — or, without
        the hook, the unmerged-work reminder. Every step is non-fatal:
        a git failure (the binary missing from a broken PATH, a spawn
        error) degrades to a service event, the task stays COMPLETED."""
        for step in (
            self._anchor_research_snapshot,
            self._run_research_accepted_hook,
            self._remind_unmerged_work,
        ):
            try:
                await step(task)
            except (OSError, subprocess.SubprocessError) as e:
                self._show_event(
                    task,
                    f"research finalization step failed (non-fatal): "
                    f"{type(e).__name__}: {e}",
                    kind="workflow",
                )

    async def _remind_unmerged_work(self, task: Task) -> None:
        """After a finalization (PASSED for development tasks, plain
        completion for research): with per-task worktree isolation
        the task's work lives on its own branch `drcode/<task-id>` —
        drcode deliberately never merges it back (merging is a team
        decision, see `drcode.task_env`); it is left to the project's
        `on_accepted` hook or to the user. When the branch still holds
        commits the base branch does not have, say so
        explicitly — into the task's service-event log and as a toast —
        instead of leaving a PASSED label imply that the user's checkout
        already has the fix (for a research task, that its docs commit
        reached the checkout; without isolation the work is in the shared
        tree already).

        The isolation mode is the task's PIN (`active_for`): a task first
        activated under isolation keeps its branch — and thus the
        reminder — even after `task_isolation` was turned off mid-task.

        With the task kind's accept hook defined (`on_accepted` for
        development tasks, `on_research_accepted` for research) the merge
        is (supposed to be) automated by that hook, so the toast is
        skipped there — unless the hook-merge itself failed
        (`task.hook_merge_failed`): then the branch is stuck on a conflict
        and the user must hear about it. The service event above is kept
        either way, as the durable record."""
        env = self.task_env
        if not env.active and task.isolation_pinned is not True:
            return  # not isolated (for this task) — nothing lives on a task branch
        if env.git_missing():
            # The environment is broken (no git binary on PATH — e.g. a
            # corrupted user PATH): `available` (a .git-on-disk check)
            # cannot see it, so without this branch the check below would
            # silently answer "merged". Say so explicitly, do not crash
            # the finalization (principle 717651f7).
            self._git_unavailable_notice(task)
            return
        # The background completion removal must have finished before the
        # mergedness of the branch is judged (and before a hook payload
        # would be built from it — see _run_accepted_hook).
        await asyncio.to_thread(env.wait_removal, task.id)
        try:
            unmerged = await asyncio.to_thread(env.unmerged_commits, task.id)
        except (OSError, subprocess.SubprocessError) as e:
            self._git_unavailable_notice(task, f"{type(e).__name__}: {e}")
            return
        if unmerged <= 0:
            return  # merged (or never committed) — nothing to remind about
        branch = branch_for(task.id)
        base = await asyncio.to_thread(env.base_branch)
        plural = "" if unmerged == 1 else "s"
        research = task.kind is TaskKind.RESEARCH
        if research:
            text = (
                f"Documentation committed on branch {branch} and not "
                f"merged into {base} yet ({unmerged} commit{plural}). "
                f"Merging is up to you (or the on_research_accepted "
                f"hook): git merge {branch}"
            )
        else:
            text = (
                f"Work finished on branch {branch} and not merged into "
                f"{base} yet ({unmerged} commit{plural}). Merging is up to "
                f"you (or the on_accepted hook): git merge {branch}"
            )
        self._show_event(task, text, kind="workflow")
        hook = "on_research_accepted" if research else "on_accepted"
        if not (
            self.workflow is not None
            and self.workflow.has(hook)
            and not task.hook_merge_failed
        ):
            # The chat may be open on another task — also raise a toast.
            self.host.host_notify(
                text, title="Unmerged work", severity="warning", timeout=12
            )

    def _git_unavailable_notice(self, task: Task, detail: str = "") -> None:
        """Degradation for "git is not runnable at all" (not found in
        PATH, spawn failure — principle 717651f7): the unmerged-work
        check cannot run, so the reminder says so explicitly — service
        event + toast — instead of a silent "nothing unmerged" and
        instead of killing the finalization."""
        text = (
            f"git is not available (not found in PATH): could not check "
            f"unmerged commits on branch {branch_for(task.id)}"
        )
        if detail:
            text += f" ({detail})"
        self._show_event(task, text, kind="workflow")
        # The chat may be open on another task — also raise a toast.
        self.host.host_notify(
            text, title="Unmerged work", severity="warning", timeout=12
        )

    def _apply_review_accept(self, task: Task) -> None:
        """Finish the task after an accept verdict: a sync-mode task is
        still TESTING (finalize_verified completes it with the PASSED
        label); an async-mode task is already COMPLETED (just clear the
        review-awaiting marker and the rejection count). A task the user
        re-queued while the review ran (QUEUED/HOLD) is left alone."""
        if task.status is TaskStatus.TESTING:
            self.manager.finalize_verified(task.id)
        elif task.status is TaskStatus.COMPLETED:
            task.review_pending = False
            task.review_rejections = 0
            task.touch()
            self.manager.storage.save(task)
