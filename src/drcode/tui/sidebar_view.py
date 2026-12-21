"""Sidebar layer of the chat view mixin stack.

Everything that renders (and keeps fresh) the left column of the main
screen: the project-info line, the task sections, the todo checklist
panel and the pollers that watch the task directory for external
changes. Split out of :mod:`drcode.tui.chat_view` — see the composition
in ``ChatViewLayer``.
"""

from __future__ import annotations

from pathlib import Path

from textual.css.query import NoMatches
from textual.widgets import ListView

from ..models import (
    Goal,
    GoalStatus,
    GoalType,
    Principle,
    PrincipleStatus,
    Task,
    TaskKind,
    TaskStatus,
    VerificationStatus,
)
from ..providers import AgentRole
from ..settings import PrinciplesMode
from ._markup_safe import literal
from .sidebar import TaskItem
from .state import DrCodeState

# A COMPLETED section larger than this is collapsed BY DEFAULT (and its
# expanded rendering is capped — see SIDEBAR_COMPLETED_VISIBLE): mounting
# ~900 task rows costs seconds of widget creation and layout on every
# refresh. A small archive stays expanded — no behavior change there.
COMPLETED_COLLAPSE_THRESHOLD = 50
# When the COMPLETED section IS expanded, at most this many rows mount,
# followed by a "… N more — show all" row (click drops the cap for the
# session). The section DATA (queue order, the startup view pick) always
# covers every task — only the widget creation is lazy.
SIDEBAR_COMPLETED_VISIBLE = 50


class SidebarLayer(DrCodeState):
    def refresh_project_info(self) -> None:
        """Top of the sidebar, above the model status: working directory
        with the git branch (`~/pr/drcode:main`), then a blank line. The
        app name/version moved onto the activity-status line below.

        Inside a git repository the whole label is a click target
        (`@click` action, the todo-panel-header mechanism — Textual
        underlines link spans on hover): clicking opens the branch-switch
        dialog. Without git (no `.git` → no branch) the label stays
        plain — there is nothing to switch."""
        branch = self._git_branch()
        dir_text = literal(self._display_dir())
        where = f"{dir_text}:{literal(branch)}" if branch else dir_text
        if branch:
            where = f"[@click=app.action_switch_branch]{where}[/]"
        self.project_info.update(f"[dim]{where}[/]\n")

    def _poll_git_branch(self) -> None:
        """Light poll (5 s interval, registered in on_mount): watch
        `.git/HEAD` for a branch switch made OUTSIDE this session
        (`git switch` in a terminal or the IDE) and re-render the
        project-info line when it changed.

        The comparison is by CONTENT — the branch parsed on the previous
        poll vs now — so with no change the widget is not redrawn at all.
        A missing `.git` or an unreadable HEAD just yields `None` (the
        branch-less label, same as at startup) and never raises: the
        poller must survive a repository that appears or disappears
        under a live session.
        """
        branch = self._git_branch()
        if branch == self._git_branch_snapshot:
            return
        self._git_branch_snapshot = branch
        self.refresh_project_info()

    def _display_dir(self) -> str:
        """Working directory with the home prefix collapsed to `~`."""
        path = self.project_root
        try:
            rel = path.relative_to(Path.home())
        except ValueError:
            return str(path)
        if str(rel) == ".":
            return "~"
        return f"~/{rel}"

    def _git_branch(self) -> str | None:
        """Current branch of the git repo in the working directory.

        Parsed straight from `.git` (also handles worktrees, where `.git`
        is a file with a `gitdir:` pointer) so no `git` binary is needed.
        """
        dot_git = self.project_root / ".git"
        try:
            if dot_git.is_dir():
                git_dir: Path | None = dot_git
            elif dot_git.is_file():
                line = dot_git.read_text(encoding="utf-8").strip()
                if not line.startswith("gitdir:"):
                    return None
                git_dir = Path(line.split(":", 1)[1].strip())
                if not git_dir.is_absolute():
                    git_dir = self.project_root / git_dir
            else:
                git_dir = None
        except OSError:
            return None
        if git_dir is None:
            return None
        try:
            content = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
        except OSError:
            return None
        if content.startswith("ref: refs/heads/"):
            return content[len("ref: refs/heads/") :]
        if content.startswith("ref: "):
            return content[len("ref: ") :]
        return content[:7]  # detached HEAD

    def _sidebar_fingerprint(self) -> tuple:
        """Cheap change detector for the 1 s sidebar poll — O(1) plus the
        (small) GOALS tuple, instead of a sweep over every task's pydantic
        attributes (a 900-task archive made the old per-task tuple cost
        milliseconds EVERY second, a constant UI jitter).

        Everything a task row renders falls into two buckets:

        - persisted state (status, kind, verification, title, queue
          stamps, needs_human, goal link): every mutation saves the task
          file, which bumps ``Storage.metadata_epoch`` — one integer
          compare catches it all;
        - session state, carried explicitly: the viewed marker, the
          tester's section-order pick, the resolver's ⚙ marker, the
          merge-state ✓ colors (epoch bumped only on a content change by
          the 10 s git poll) and the dependency gate.

        The task count additionally covers the wholesale dict replace of
        the deferred startup load. The GOALS rows stay a real tuple: the
        goal registry is small, and its display is a tree sensitive to
        order and parent. The PRINCIPLES half mirrors the GOALS tuple
        plus one directory stat of the principles store: a principle
        file deleted/rewritten OUTSIDE this session (a hand edit, a git
        checkout) changes only the directory, so the stat is what makes
        the sidebar pick external registry changes up; in-process store
        mutations are caught by the tuple alone.
        """
        try:
            principle_dir = self.manager.principles.principles_dir.stat()
            principles_dir_fp = (principle_dir.st_mtime_ns, principle_dir.st_size)
        except OSError:
            principles_dir_fp = None
        return (
            self.manager.storage.metadata_epoch,
            len(self.manager.tasks),
            self.viewed_id,
            tuple(self._tester_task_ids),
            self._resolver_running,
            self._resolver_task_id,
            self._merge_state_epoch,
            tuple(
                (task_id, tuple(sorted(gate)))
                for task_id, gate in self._dep_gate.items()
            ),
            tuple(
                (
                    g.id,
                    g.status.value,
                    g.type.value,
                    g.title_display,
                    g.parent_id,
                    g.order,
                )
                for g in self.manager.goals.goals.values()
            ),
            tuple(
                (p.id, p.status.value, p.title_display)
                for p in self.manager.principles.principles.values()
            ),
            principles_dir_fp,
        )

    def _poll_sidebar(self) -> None:
        """Redraw the sidebar only when the underlying task state changed
        since the last render (status transitions, new bug reports from the
        tester, promote_next() activations, …). Also keeps the todo panel
        in sync (fallback path — todo tool calls refresh it instantly)."""
        todo_fp = self._todo_fingerprint()
        if todo_fp != self._todo_snapshot:
            self._todo_snapshot = todo_fp
            self.refresh_todo_panel()
        self._poll_chat_drain()
        if self._sidebar_fingerprint() != self._sidebar_snapshot:
            self.refresh_sidebar()
            # The task status header (and the bottom statusbar) have no
            # poller of their own: they are refreshed explicitly, and mid-run
            # state changes (set_verification flips the viewed task to
            # COMPLETED while its tester run is still finishing) would leave
            # them stale until the run ends — or a view switch.
            self.refresh_status()

    def _todo_fingerprint(self) -> tuple:
        """Everything the todo panel renders: new-task mode, the viewed
        task's id and its checklist items (text + done flag)."""
        if self._new_task_mode:
            return ("new-task",)
        task = self.viewed
        if task is None:
            return ()
        return (task.id, tuple((t.text, t.done) for t in task.todos))

    def refresh_todo_panel(self) -> None:
        """Re-render the todo panel from the viewed task's checklist.

        Visible (auto-sized) only when the task has a non-empty `todos`;
        hidden otherwise. The default collapse state matches the historic
        behavior: a fully completed checklist collapses to the single
        `todos N/N` counter line, anything else shows all items. Clicking
        the header toggles the state manually (session-only override on
        the panel, reset when another task is viewed). Done items render
        struck-through-dim (rich does
        not strike through reliably across terminals — dim is the portable
        equivalent); unchecked ones in the normal text color. Read-only:
        the agent owns the list."""
        try:
            panel = self.todo_panel
        except NoMatches:
            return
        task = self.viewed
        if task is None or not task.todos:
            panel.add_class("hidden")
            return
        # A manual collapse override lives only within one task's view:
        # switching tasks falls back to the default auto behavior.
        if panel.task_id != task.id:
            panel.task_id = task.id
            panel.user_collapsed = None
        done = len(task.todos) - len(task.unchecked_todos)
        collapsed = (
            panel.user_collapsed
            if panel.user_collapsed is not None
            else done == len(task.todos)
        )
        # The whole header line is the click target (`@click` action, same
        # mechanism as the task-id mention links); Textual underlines link
        # spans on hover, which doubles as the affordance hint.
        lines = [
            (
                f"[@click=app.toggle_todo_panel][bold $accent]todos[/] "
                f"[dim]{done}/{len(task.todos)}[/dim][/]"
            ),
        ]
        if collapsed:
            # Collapsed: the counter line alone — either the default (a
            # fully completed checklist carries no useful item signal
            # anymore) or a user override.
            panel.update("\n".join(lines))
            panel.remove_class("hidden")
            return
        for i, item in enumerate(task.todos, 1):
            text = literal(item.text)
            # The [x]/[ ] markers are escaped (\[) so rich keeps them
            # literal instead of eating [x] as a markup tag.
            if item.done:
                lines.append(f"[dim]  \\[x] {i}. {text}[/]")
            else:
                lines.append(f"  \\[ ] {i}. {text}")
        panel.update("\n".join(lines))
        panel.remove_class("hidden")

    def action_toggle_todo_panel(self) -> None:
        """`@click` target of the todo panel's header line: flip the
        checklist between collapsed and expanded.

        The first click on an untouched panel inverts its DEFAULT state
        (a fully-completed checklist auto-collapses, anything else is
        expanded); further clicks simply toggle. The override is
        session-only — `refresh_todo_panel` resets it on a task switch."""
        try:
            panel = self.todo_panel
        except NoMatches:
            return
        task = self.viewed
        if task is None or not task.todos:
            return
        done = len(task.todos) - len(task.unchecked_todos)
        if panel.user_collapsed is None:
            # Invert the auto state: default-collapsed → expand, and
            # vice versa.
            panel.user_collapsed = done != len(task.todos)
        else:
            panel.user_collapsed = not panel.user_collapsed
        self.refresh_todo_panel()

    def _poll_new_tasks(self) -> None:
        """Watch `<project>/.drcode/tasks/` for tasks created by other
        processes while the app is running (`drcode --feature-request DESC`
        in a second terminal, a one-shot GitHub sync).

        promote_next() reloads new files itself, but only when the pipeline
        actively searches the queue — a settled idle pipeline has nothing
        left to trigger it. This poller closes that gap: external tasks
        appear in the sidebar and, when the pipeline is idle, are promoted
        right away instead of idling until a restart. The reload itself is
        gated on a ONE-STAT snapshot of the tasks directory: with no disk
        event since the last tick (the common case — writes land only when
        a task is saved) not even the known-file scan runs, so the poll is
        a single stat per second regardless of archive size. A failed scan
        just waits for the next tick.
        """
        if not self.manager.loaded:
            # Deferred startup load still in flight — load() picks up
            # everything written so far; scanning now would only fight it
            # for the disk lock.
            return
        snapshot = self.manager.storage.tasks_dir_stat()
        if snapshot is not None and snapshot == self._tasks_dir_snapshot:
            return
        self._tasks_dir_snapshot = snapshot
        try:
            new = self.manager.reload_new_tasks()
        except Exception:  # noqa: BLE001 - a broken scan must not kill the poller
            return
        if not new:
            return
        for task in new:
            self._show_event(
                task,
                "Task created outside this session "
                "(e.g. `drcode --feature-request`) — loaded from the "
                "project directory.",
            )
        self.refresh_sidebar()
        self.refresh_status()
        # Same gate as the startup advance (on_mount): without a configured
        # model the queue stays parked — the tasks remain visible in the
        # sidebar and are promoted once a model is picked. Advancing into
        # run_agent anyway would promote a task to ACTIVE and strand it
        # there (run_agent's not-configured branch leaves it be).
        if self.resolved_config(AgentRole.CODING).is_ready:
            self._advance()

    def _sidebar_sections(self) -> list[tuple[str, list[Task]]]:
        """Sidebar content: pipeline sections top to bottom, empty ones
        dropped (the sidebar shows only the stages that have tasks).

        Shared by the sidebar rendering and the startup view pick (the
        opened task must be the one at the top of the sidebar).
        """
        # Group tasks by status; each group keeps the created_at order of
        # all_tasks() unless sorted explicitly below.
        by_status: dict[TaskStatus, list[Task]] = {}
        for t in self.manager.all_tasks():
            by_status.setdefault(t.status, []).append(t)

        queue = list(reversed(self.manager.queued()))
        clarification = sorted(
            by_status.get(TaskStatus.AWAITING_CLARIFICATION, []),
            key=lambda t: t.updated_at,
            reverse=True,
        )
        active = by_status.get(TaskStatus.ACTIVE, [])
        testing = by_status.get(TaskStatus.TESTING, [])
        # Mirror the tester's pick order (`_next_testing`): bugs first,
        # within each kind oldest `created_at` first — then reverse so the
        # section reads as a queue like QUEUE: the next-to-be-tested task
        # sits just above the currently tested one, the queue tail at the
        # top. The task the tester is working on goes to the bottom of
        # the section (closest to the pipeline's exit into COMPLETED).
        testing.sort(key=lambda t: (t.kind is not TaskKind.BUG, t.created_at))
        testing.reverse()
        testing_active_ids = set(self._tester_task_ids)
        testing = [t for t in testing if t.id not in testing_active_ids] + [
            t for t in testing if t.id in testing_active_ids
        ]
        completed = sorted(
            by_status.get(TaskStatus.COMPLETED, []),
            key=lambda t: t.updated_at,
            reverse=True,
        )
        hold = by_status.get(TaskStatus.HOLD, [])
        # Agent-created drafts (project setting "agent creates drafts"):
        # they demand the user's attention (finish them in the editor) —
        # the section sits on top, newest first.
        drafts = sorted(
            by_status.get(TaskStatus.DRAFT, []),
            key=lambda t: t.created_at,
            reverse=True,
        )

        sections: list[tuple[str, list[Task]]] = [
            ("DRAFTS", drafts),
            ("QUEUE", queue),
            ("NEEDS CLARIFICATION", clarification),
            ("ACTIVE", active),
            ("TESTING", testing),
            ("COMPLETED", completed),
            ("ON HOLD", hold),
        ]
        return [(name, tasks) for name, tasks in sections if tasks]

    def _sidebar_top_task(self, *, skip_drafts: bool = False) -> Task | None:
        """First task of the first non-empty sidebar section — what the
        chat pane opens on startup. `skip_drafts` (the form-cancel path)
        jumps over DRAFTS: viewing a draft re-opens its editor, which
        would trap the ESC that closed the form."""
        for _name, tasks in self._sidebar_sections():
            if skip_drafts:
                non_draft = next(
                    (t for t in tasks if t.status is not TaskStatus.DRAFT), None
                )
                if non_draft is not None:
                    return non_draft
                continue
            return tasks[0]
        return None

    def _task_row_text(self, t: Task) -> str:
        """Rendered label of a task row (the incremental refresh compares
        it against the mounted row to skip unchanged labels)."""
        # The automatic conflict resolver is working on this task right
        # now — its ⚙ replaces the regular marker (the resolver is
        # single, so the symbol is never ambiguous). Plain U+2699
        # WITHOUT VS16: terminals render it narrow (1 cell), consistent
        # with the rest of the row; the emoji presentation (⚙️) would
        # be double-width and shift the rest of the line.
        # Dependency gate suffix (computed first — a blocked task shows
        # the lock INSTEAD of its status symbol, see below).
        deps_suffix = self._dependency_marker(t)
        if self._resolver_running and self._resolver_task_id == t.id:
            marker = "⚙"
        elif t.status.value == "completed":
            # The ✓ color tracks the mergedness of the task's
            # `drcode/<id>` branch (refreshed by the 10 s git poll):
            # orange while the work sits unmerged, green once merged,
            # plain when no branch exists (isolation off, no repo, or
            # the merged branch was cleaned up) — the accepted
            # "temporary green" limitation: the cleanup deletes a merged
            # branch, turning the task white again.
            color = {
                "unmerged": "orange",
                "merged": "green",
            }.get(self._merge_state.get(t.id, "none"))
            marker = f"[{color}]✓[/]" if color else "✓"
        elif deps_suffix:
            # Blocked by dependencies: the "no entry" symbol replaces
            # the status symbol — the tail "⊘ ⇢ ids" after the 40-char
            # title was clipped off narrow panels entirely, so the
            # symbol had to move to the front where it is always
            # visible. Plain U+2298 (⊘), NOT the 🔒 emoji: the emoji
            # presentation renders double-width and shifts the rest of
            # the line.
            marker = "[red]⊘[/]"
        else:
            marker = {
                "queued": "◷",
                "draft": "✎",
                "hold": "⏸",
                "active": "▶",
                "testing": "⚑",
                "completed": "✓",
                "clarification": "❓",
            }.get(t.status.value, "⏳")
        kind_letter = {
            TaskKind.BUG: "[red]B[/]",
            TaskKind.RESEARCH: "[yellow]R[/]",
        }.get(t.kind, "[green]F[/]")
        if t.verification is VerificationStatus.PASSED:
            suffix = " ✅"
        elif t.verification is VerificationStatus.FAILED:
            suffix = " ❌"
        else:
            suffix = ""
        # The goal link (◆<goal-id>) next to the task, same pattern.
        goal_suffix = self._goal_marker(t)
        # The failed-conflict-fallback marker: the agent resolver gave up
        # on this task's parked merge — a human must take over (Ctrl+M).
        human_suffix = " [bold red]✋[/]" if t.needs_human else ""
        viewed = " ●" if t.id == self.viewed_id else ""
        return (
            f"{marker} {kind_letter} #{t.id} "
            f"{literal(t.title_display)}{suffix}{deps_suffix}{goal_suffix}"
            f"{human_suffix}{viewed}"
        )

    def _sidebar_row(
        self,
        key: tuple[str, str],
        text: str,
        *,
        task_id: str | None = None,
        header: bool = False,
        section: str | None = None,
        viewed: bool = False,
        goal_id: str | None = None,
        goal_add: bool = False,
        goal_open: bool = False,
        principle_id: str | None = None,
        principles_open: bool = False,
        more_section: str | None = None,
    ) -> TaskItem:
        """Reuse (or create) the mounted row for *key* and sync it to the
        desired *text*/`viewed` class.

        Rows are tracked in `_sidebar_items` so a refresh only creates the
        rows that appeared and rewrites the labels that changed — the
        full rebuild of ~2 widgets per row (ListItem + Label) with mount
        messages and layout passes is what made the sidebar redraw take
        over a second at a few hundred completed tasks."""
        item = self._sidebar_items.get(key)
        if item is None:
            item = TaskItem(
                text,
                task_id,
                header=header,
                section=section,
                goal_id=goal_id,
                goal_add=goal_add,
                goal_open=goal_open,
                principle_id=principle_id,
                principles_open=principles_open,
                more_section=more_section,
            )
            if viewed:
                item.add_class("viewed")
            self._sidebar_items[key] = item
            return item
        if item.text != text:
            item.set_text(text)
        if viewed != item.has_class("viewed"):
            if viewed:
                item.add_class("viewed")
            else:
                item.remove_class("viewed")
        return item

    def _reconcile_sidebar(
        self, sidebar: ListView, desired: list[TaskItem], tracked: set[TaskItem]
    ) -> None:
        """Bring the sidebar's row order to *desired*, reusing widgets.

        Rows already mounted keep their place while they match the desired
        order; new rows are mounted (before the first following row that
        is already in place, or appended at the end); tracked rows sitting
        at a wrong position are moved with `move_child` — an in-place
        reorder of the node list, since textual has no mount-time
        reparenting and re-creating a row would defeat the reuse. Rows
        that were removed from the tracking dict (pending their async
        prune) are invisible to this: they never match a desired row and
        are skipped as placement anchors.
        """
        # Mirror of the tracked rows' DOM order, updated after every
        # mount/move below. Each row is placed at its absolute desired
        # position: if live[:i] is already correct, the row now occupying
        # position i is exactly what must follow the row being placed —
        # anchoring against anything else let a moved row jump over a
        # freshly mounted header (two tasks promoted at once could land
        # ABOVE their "ACTIVE (2)" header).
        live = [child for child in sidebar._nodes if child in tracked]
        for i, item in enumerate(desired):
            if i < len(live) and live[i] is item:
                continue
            following = live[i] if i < len(live) else None
            if item in live:
                live.remove(item)
            if following is not None:
                if item in tracked:
                    if item in sidebar._nodes:
                        sidebar.move_child(item, before=following)
                    # else: the row's mount (or its position among the
                    # desired rows) is still an in-flight async round-trip
                    # — moving it now would raise WidgetError (not a child
                    # YET); the next refresh reconciles its position.
                else:
                    # A row created by THIS refresh (never mounted yet).
                    sidebar.mount(item, before=following)
                live.insert(i, item)
            else:
                if item in tracked:
                    if live and item in sidebar._nodes:
                        sidebar.move_child(item, after=live[-1])
                    # else: no tracked row left to anchor against, or the
                    # row's mount is still in flight — its position among
                    # the pending-prune rows is irrelevant either way.
                else:
                    sidebar.mount(item)
                live.append(item)

    def refresh_sidebar(self) -> None:
        # Called from worker finally-blocks too — it can fire while the
        # app is shutting down and the screen (with the sidebar) is
        # already gone; a NoMatches there would panic the whole app.
        try:
            sidebar = self.sidebar
        except NoMatches:
            return
        mounted_before = set(self._sidebar_items.values())
        # Incremental reconcile instead of clear()+append-everything: the
        # typical update (a status flip, a new bug report at the queue
        # head) touches a handful of rows instead of recreating them all.
        # The highlighted row is detected via the ListItem.highlighted
        # reactive, not highlighted_child: the latter is index-based and
        # desyncs when an async prune has already shrunk the node list
        # under an unchanged index (see the tail of this method).
        highlighted = next(
            (w for w in sidebar._nodes if isinstance(w, TaskItem) and w.highlighted),
            None,
        )
        # The cursor counts as legitimate only when the user is actively
        # navigating the sidebar (it has focus) or it sits on the viewed
        # task's row. A cursor parked anywhere else — left behind by a
        # click or a task switch — is stale: kept, it would paint that row
        # in the cursor colour while the chat pane shows a different task,
        # or nothing at all while the new-task form is open.
        keep_cursor = highlighted is not None and (
            sidebar.has_focus
            or (
                isinstance(highlighted, TaskItem)
                and highlighted.task_id == self.viewed_id
            )
        )
        items: list[TaskItem] = []
        keys: set[tuple[str, str]] = set()

        # -- PRINCIPLES section ---------------------------------------------------
        # Built BEFORE the GOALS block: the principles sit at the very top
        # of the sidebar, above the goals. Visibility follows the project's
        # `principles_mode` (not merely the registry's contents): ON keeps
        # the block visible ALWAYS — even over an empty registry the
        # header `PRINCIPLES (0)` plus the `→ all principles…` row render,
        # so the management screen stays reachable while principles are
        # enabled (mirroring the never-hidden GOALS block); AUTO is the
        # historical behaviour — the block appears only once the registry
        # is non-empty; OFF hides it entirely. The block starts COLLAPSED
        # ("PRINCIPLES" is seeded into `_collapsed_sections` at app init):
        # by default only its header line renders, the details live on
        # the PrinciplesScreen. Only the principles IN
        # FORCE are listed: accepted ("активные") and under_review ("на
        # рассмотрении"), visually distinct; proposed and deprecated ones
        # live on the PrinciplesScreen only. The resync from disk first is
        # the never-fatal point: a principle file deleted or corrupted by
        # hand simply drops out (a corrupted file is parked as .json.bak
        # by the store) — the sidebar never crashes on the registry.
        self.manager.principles.load_all()
        from .app import DrCodeApp  # lazy: mixin→app edge, avoids a cycle

        app = self.app
        assert isinstance(app, DrCodeApp)
        mode = app.settings.principles_mode
        show_principles = mode is PrinciplesMode.ON or (
            mode is PrinciplesMode.AUTO and self.manager.principles.principles
        )
        if show_principles:
            principles_rows = self._principles_section_rows()
            keys.add(("header", "PRINCIPLES"))
            items.append(
                self._sidebar_row(
                    ("header", "PRINCIPLES"),
                    f"{'+' if 'PRINCIPLES' in self._collapsed_sections else '-'} "
                    f"PRINCIPLES ({len(principles_rows)})",
                    header=True,
                    section="PRINCIPLES",
                )
            )
            if "PRINCIPLES" not in self._collapsed_sections:
                # The principle rows come from the registry alone: over an
                # empty registry (possible in ON mode) only the header and
                # the open-row render.
                for principle in principles_rows:
                    keys.add(("principle", principle.id))
                    items.append(
                        self._sidebar_row(
                            ("principle", principle.id),
                            self._principle_row_text(principle),
                            principle_id=principle.id,
                        )
                    )
                # The screen entry row (the GOALS "→ all goals…" pattern):
                # lists EVERY status on the PrinciplesScreen, so it stays
                # reachable even while nothing is in force.
                keys.add(("principles-open", ""))
                items.append(
                    self._sidebar_row(
                        ("principles-open", ""),
                        "[dim]→ all principles…[/]",
                        principles_open=True,
                    )
                )

        # -- GOALS section -----------------------------------------------------
        # Built FIRST so the block sits at the very top of the sidebar,
        # above the pipeline sections. Unlike those (which vanish when
        # empty and hide their rows when collapsed), the goals block is
        # never fully hidden: the counters stay visible even collapsed —
        # A collapsed GOALS keeps only its header line, same as every
        # other section (the "+" marker announces the hidden rows). The
        # expanded section's trailing rows are its utility entries:
        # "→ all goals…" opens the GoalScreen (the only entry when every
        # goal is done/archived — the tree lists ACTIVE goals only),
        # "+ add goal" is the capture shortcut (the same dialog as
        # Ctrl+Y). The open-row is shown whenever ANY goal exists (any
        # status), the add-row always.
        goals_rows = self._goals_section_rows()
        goals_header = self._sidebar_row(
            ("header", "GOALS"),
            f"{'+' if 'GOALS' in self._collapsed_sections else '-'} "
            f"GOALS ({len(goals_rows)})",
            header=True,
            section="GOALS",
        )
        keys.add(("header", "GOALS"))
        items.append(goals_header)
        collapsed_goals = "GOALS" in self._collapsed_sections
        if not collapsed_goals:
            for goal, depth in goals_rows:
                keys.add(("goal", goal.id))
                items.append(
                    self._sidebar_row(
                        ("goal", goal.id),
                        self._goal_row_text(
                            goal, depth, self.manager.goal_progress(goal)
                        ),
                        goal_id=goal.id,
                    )
                )
        # The utility rows belong to the expanded section only: a
        # collapsed GOALS shows just its header. "→ all goals…" is
        # rendered under the goal tree and stays visible whenever the
        # tree itself is empty (all goals done/archived) — otherwise the
        # GoalScreen would be unreachable from the sidebar.
        if not collapsed_goals:
            if self.manager.goals.goals:
                keys.add(("goal-open", ""))
                items.append(
                    self._sidebar_row(
                        ("goal-open", ""),
                        "[dim]→ all goals…[/]",
                        goal_open=True,
                    )
                )
            keys.add(("goal-add", ""))
            items.append(
                self._sidebar_row(
                    ("goal-add", ""),
                    "[dim]+ add goal[/]",
                    goal_add=True,
                )
            )

        for name, tasks in self._sidebar_sections():
            keys.add(("header", name))
            # A collapsed section keeps only its header line: the "+" shows
            # there is content hidden underneath, "-" means fully expanded.
            # A large COMPLETED section is collapsed by default (see
            # _section_collapsed) — the explicit toggle overrides it.
            collapsed = self._section_collapsed(name, len(tasks))
            marker = "+" if collapsed else "-"
            items.append(
                self._sidebar_row(
                    ("header", name),
                    f"{marker} {name} ({len(tasks)})",
                    header=True,
                    section=name,
                )
            )
            if collapsed:
                continue
            # Lazy mounting of a huge expanded COMPLETED section: only the
            # newest slice mounts, a trailing row offers the rest (the
            # section DATA — queue order, the startup view pick — is
            # unaffected; only widget creation is capped).
            visible = tasks
            hidden_count = 0
            if (
                name == "COMPLETED"
                and self._completed_limit is not None
                and len(tasks) > self._completed_limit
            ):
                visible = tasks[: self._completed_limit]
                hidden_count = len(tasks) - self._completed_limit
            for t in visible:
                keys.add(("task", t.id))
                items.append(
                    self._sidebar_row(
                        ("task", t.id),
                        self._task_row_text(t),
                        task_id=t.id,
                        viewed=t.id == self.viewed_id,
                    )
                )
            if hidden_count:
                keys.add(("completed-more", name))
                items.append(
                    self._sidebar_row(
                        ("completed-more", name),
                        f"[dim]… {hidden_count} more — show all[/]",
                        more_section=name,
                    )
                )

        # Rows whose key disappeared: drop from the tracking dict and
        # remove. The removal is async (a Prune round-trip), so a row can
        # linger in the DOM for a moment — the sidebar's click handler
        # already ignores items that are no longer ListView children, and
        # the reconcile below treats only tracked rows as anchors.
        for key in [*self._sidebar_items]:
            if key not in keys:
                item = self._sidebar_items.pop(key)
                mounted_before.discard(item)
                if item is highlighted:
                    keep_cursor = False
                item.remove()
        self._reconcile_sidebar(sidebar, items, mounted_before)
        # The reconcile is position-based and mount/move do not shift the
        # reactive index: put the cursor back onto the row it was on (a
        # full rebuild used to drop it entirely; callers restore it via
        # _refocus_sidebar_task / toggle_sidebar_section when they need a
        # specific row highlighted).
        if not keep_cursor:
            if highlighted is not None:
                sidebar.index = None
        else:
            assert highlighted is not None
            sidebar.index = sidebar._nodes.index(highlighted)
        # ListView.watch_index clears the old highlight by *position*
        # (_nodes[old_index]), not by widget. When rows moved under the
        # reconcile or an async prune shrank the node list between two
        # refreshes, the widget at the old index is not the one that was
        # painted — the painted row keeps its -highlight class forever,
        # and every such mismatch adds another stuck highlighted row
        # (several rows lit in the cursor colour, none of them the viewed
        # task). Clear the stale highlight reactives directly; only the
        # widget the index actually points at may stay lit.
        cursor = sidebar.highlighted_child
        for item in sidebar._nodes:
            if isinstance(item, TaskItem) and item.highlighted and item is not cursor:
                item.highlighted = False
        self._sidebar_snapshot = self._sidebar_fingerprint()

    def _principles_section_rows(self) -> list[Principle]:
        """The sidebar PRINCIPLES rows: only the principles in force —
        accepted and under_review, creation order. Proposed ones are not
        agreed yet and deprecated ones are retired: both live on the
        PrinciplesScreen only."""
        return [
            p
            for p in self.manager.principles.listing()
            if p.status in (PrincipleStatus.ACCEPTED, PrincipleStatus.UNDER_REVIEW)
        ]

    @staticmethod
    def _principle_row_text(principle: Principle) -> str:
        """Rendered label of a principle row: "§ <title>" — green for an
        accepted (in force) principle, yellow with a "· review" suffix
        for one being reconsidered: the two sidebar-visible states must
        be visually distinct at a glance."""
        if principle.status is PrincipleStatus.UNDER_REVIEW:
            return (
                f"[yellow]§[/] {literal(principle.title_display)}  [yellow]· review[/]"
            )
        return f"[green]§[/] {literal(principle.title_display)}"

    def _goal_marker(self, task: Task) -> str:
        """Sidebar suffix of the goal link (by analogy with the dependency
        marker): " ◆<goal-id>" for a task attached to a goal, "" when the
        task has none — or only a dangling one (the goal was deleted; the
        stale id on the task is tolerated, just not shown)."""
        if not task.goal_id or task.goal_id not in self.manager.goals:
            return ""
        return f" [magenta]◆[/]{task.goal_id}"

    def _goals_section_rows(self) -> list[tuple[Goal, int]]:
        """The sidebar GOALS tree: ACTIVE goals only (archived and done
        goals live on the GoalScreen's filters), as (goal, depth) pairs in
        display order — top-level first, each with its sub-goals indented
        beneath it."""
        rows: list[tuple[Goal, int]] = []

        def walk(parent_id: str | None, depth: int) -> None:
            goals = (
                self.manager.goals.top_level()
                if parent_id is None
                else self.manager.goals.display_children(parent_id)
            )
            for goal in goals:
                if goal.status is not GoalStatus.ACTIVE:
                    continue
                rows.append((goal, depth))
                walk(goal.id, depth + 1)

        walk(None, 0)
        return rows

    @staticmethod
    def _goal_row_text(goal: Goal, depth: int, progress: tuple[int, int]) -> str:
        """Rendered label of a goal row: "◆ <title>  n/m" — the closed/
        total counter over the goal's linked tasks (a milestone sums its
        whole subtree; a goal without tasks shows "—"). The type marker:
        ◆ for a goal/milestone (bold for a milestone), the hollow ◇ for a
        raw idea. Sub-goals are indented by depth."""
        indent = "  " * depth
        if goal.type is GoalType.IDEA:
            marker = "[dim]◇[/]"
        elif goal.type is GoalType.MILESTONE:
            marker = "[bold magenta]◆[/]"
        else:
            marker = "[magenta]◆[/]"
        done, total = progress
        counter = "[dim]—[/]" if total == 0 else f"{done}/{total}"
        return f"{indent}{marker} {literal(goal.title_display)}  [dim]{counter}[/]"

    def _dependency_marker(self, task: Task) -> str:
        """Sidebar suffix of the dependency gate: " ⇢ <id1>,<id2>" for a
        task whose dependencies are not satisfied yet, "" otherwise. The
        lock itself is NOT part of the suffix — it renders as the row's
        LEADING marker (replacing the status symbol), so a narrow panel
        cannot clip it away; this tail only names whom we wait for.

        Status half from the manager (a dep exists and is not COMPLETED);
        the mergedness half from the promote worker's last computed gate
        (covers deps whose task file is gone but whose branch still holds
        unmerged work)."""
        if not task.depends_on:
            return ""
        gate = self._dep_gate.get(task.id)
        if gate:
            waiting = list(gate)
        elif self.manager.blocking_dependencies(task.id):
            waiting = list(task.depends_on)
        else:
            return ""
        return f" ⇢ {','.join(waiting)}"

    def _section_collapsed(self, name: str, count: int) -> bool:
        """Effective collapse state of a sidebar section: the explicit
        user toggle wins; a COMPLETED section over the auto-collapse
        threshold starts collapsed (mounting hundreds of rows costs
        seconds) until the user explicitly expands it."""
        if name in self._collapsed_sections:
            return True
        return (
            name == "COMPLETED"
            and "COMPLETED" not in self._expanded_sections
            and count > COMPLETED_COLLAPSE_THRESHOLD
        )

    def toggle_sidebar_section(self, section: str) -> None:
        """Collapse/expand one sidebar category (its header row).

        The cursor is put back onto the toggled header — the next
        space/enter keeps working on it. The toggle also records the
        explicit choice against the COMPLETED auto-collapse: expanding a
        default-collapsed section keeps it expanded for the session.
        """
        count = next(
            (len(tasks) for name, tasks in self._sidebar_sections() if name == section),
            0,
        )
        if self._section_collapsed(section, count):
            self._collapsed_sections.discard(section)
            self._expanded_sections.add(section)
        else:
            self._expanded_sections.discard(section)
            self._collapsed_sections.add(section)
        self.refresh_sidebar()
        sidebar = self.sidebar
        for index, item in enumerate(sidebar.children):
            if isinstance(item, TaskItem) and item.section == section:
                sidebar.index = index
                break

    def _show_all_section_rows(self, section: str) -> None:
        """Click on the "… N more — show all" row of a lazily mounted
        section: drop the visibility cap for the rest of the session."""
        self._completed_limit = None
        self.refresh_sidebar()

    def _refocus_sidebar_task(self, task_id: str) -> None:
        """Put the ListView cursor onto a task's row, so a series of
        reorder/hold keys keeps working on the same task without
        re-selecting it."""
        sidebar = self.sidebar
        for index, item in enumerate(sidebar.children):
            if isinstance(item, TaskItem) and item.task_id == task_id:
                sidebar.index = index
                break

    def _sync_sidebar_cursor(self, task_id: str | None) -> None:
        """Align the ListView cursor with the viewed task: onto its row, or
        dropped entirely when nothing is viewed (new-task form / empty
        backlog).

        With a task viewed the sync is skipped while the sidebar has
        focus — the user's arrow-key position wins there (browsing must
        not be yanked back by a background view_task of the running
        task). Clearing is unconditional: with nothing viewed there is no
        position to protect, and the next arrow key re-establishes the
        cursor."""
        try:
            sidebar = self.sidebar
        except NoMatches:
            return
        if task_id is None:
            sidebar.index = None
            for item in sidebar._nodes:
                if isinstance(item, TaskItem) and item.highlighted:
                    item.highlighted = False
            return
        if sidebar.has_focus:
            return
        self._refocus_sidebar_task(task_id)
