"""The depends_on promotion gate end-to-end: the pipeline's promote worker
(dispatched by _advance when any queued task carries dependencies), its
service events and the TUI surfaces (form field, sidebar marker).

No model is configured in tests: a promoted task stops at run_agent's
"model not configured" guard and stays ACTIVE with its prompt kept — which
is exactly the observable "was promoted" signal used here.
"""

from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest
from pydantic_ai import capture_run_messages
from pydantic_ai.models.test import TestModel
from textual.widgets import Button, Input, ListView, Static, TextArea

from drcode.models import Task, TaskStatus
from drcode.tui.app import DrCodeApp
from drcode.tui.confirm_dialog import ConfirmDialog
from drcode.tui.inputs import DepsInput
from drcode.tui.sidebar import TaskItem
from tests.conftest import _git
from tests.network_mocks import wait_until


def _complete(app: DrCodeApp, task: Task) -> None:
    app.manager.mark_done(task.id)
    app.manager.set_verification(task.id, True)


# -- pipeline: the promotion gate --------------------------------------------------


async def test_blocked_task_is_not_promoted_until_dependency_completes(
    app: DrCodeApp,
) -> None:
    async with app.run_test() as pilot:
        await pilot.press("escape")  # skip the first-start setup dialog
        a = app.manager.create("first", "do a")
        b = app.manager.create("second", "do b")
        app.manager.set_dependencies(b.id, [a.id])
        app._advance()
        await wait_until(
            lambda: a.status is TaskStatus.ACTIVE,
            pilot=pilot,
            what="runnable task must be promoted",
        )
        assert b.status is TaskStatus.QUEUED
        assert b.id in app._dep_gate, "the gate must record why b waits"

        _complete(app, a)
        app._advance()
        await wait_until(
            lambda: b.status is TaskStatus.ACTIVE,
            pilot=pilot,
            what="completing the dependency must unblock b",
        )
        assert "Dependencies satisfied" in " ".join(e.text for e in b.events)


async def test_block_service_event_emitted_once(app: DrCodeApp) -> None:
    async with app.run_test() as pilot:
        await pilot.press("escape")
        a = app.manager.create("first", "do a")
        b = app.manager.create("second", "do b")
        app.manager.set_dependencies(b.id, [a.id])
        for _ in range(3):
            app._advance()
            await pilot.pause(0.1)
        await wait_until(
            lambda: a.status is TaskStatus.ACTIVE,
            pilot=pilot,
            what="runnable task becomes active",
        )
        texts = [e.text for e in b.events]
        assert sum("Task waits" in t for t in texts) == 1
        assert any("#" + a.id in t and "not completed" in t for t in texts)


async def test_advance_keeps_testing_priority_over_dependency_queue(
    app: DrCodeApp,
) -> None:
    async with app.run_test() as pilot:
        await pilot.press("escape")
        t = app.manager.create("being tested", "x")
        app.manager.mark_done(t.id)  # TESTING
        a = app.manager.create("runnable", "do a")
        b = app.manager.create("chained", "do b")
        app.manager.set_dependencies(b.id, [a.id])
        app._advance()
        await pilot.pause(0.2)
        # No new development while any testing is incomplete — even with
        # runnable dependency-chained tasks in the queue.
        assert a.status is TaskStatus.QUEUED
        assert b.status is TaskStatus.QUEUED
        assert t.status is TaskStatus.TESTING


async def test_settled_notification_reports_blocked_queue(
    app: DrCodeApp, monkeypatch: pytest.MonkeyPatch
) -> None:
    details: list[tuple[bool, str]] = []
    monkeypatch.setattr(
        type(app.notifier),
        "pipeline_idle",
        lambda self, *, blocked, detail, prime: details.append((blocked, detail)),
    )
    async with app.run_test() as pilot:
        await pilot.press("escape")
        a = app.manager.create("first", "do a")
        b = app.manager.create("second", "do b")
        app.manager.set_dependencies(b.id, [a.id])
        # Make a un-promotable too (no pending input, no unfinished
        # attempt): the queue settles with both tasks waiting.
        a.pending_input.clear()
        app._advance()
        await wait_until(
            lambda: b.id in app._dep_gate,
            pilot=pilot,
            what="the task enters the dependency gate",
        )
        app._notifications_primed = True
        app._advance()
        await pilot.pause(0.2)
        assert any("blocked by dependencies: 1" in d for _, d in details)


async def test_promote_failed_queue_respects_blocked(app: DrCodeApp) -> None:
    async with app.run_test() as pilot:
        await pilot.press("escape")
        a = app.manager.create("failed", "do a")
        dep = app.manager.create("dep", "x")
        b = app.manager.create("also failed", "do b")
        app.manager.set_dependencies(b.id, [dep.id])
        # dep is parked on hold: the queue holds exactly the failed a and
        # the failed-and-blocked b — the deadlock-escape situation.
        app.manager.set_hold(dep.id, on=True)
        app._agent_failed.update({a.id, b.id})
        promoted = app._promote_failed_queue(blocked={b.id})
        # Only the genuinely failed task is rescued; the dependency-blocked
        # one is neither lifted nor promoted.
        assert promoted is not None and promoted.id == a.id
        assert b.status is TaskStatus.QUEUED
        assert b.id in app._agent_failed


async def test_gate_catches_dependent_entering_queue_mid_git_check(
    app: DrCodeApp, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The stale-snapshot race, end to end: a draft with depends_on is
    converted by finish_draft (brief already waiting in pending_input)
    while the gate's off-loop git check is in flight — it is absent from
    the worker's `queued` snapshot, so the pre-fix promote_next match
    activated it despite its unfinished dependency. The re-checked gate
    must keep it queued."""
    async with app.run_test() as pilot:
        await pilot.press("escape")
        dep = app.manager.create("dep", "do dep")
        c = app.manager.create("chained first", "do c")
        b = app.manager.create("chained second", "do b", draft=True)
        app.manager.set_dependencies(c.id, [dep.id])
        app.manager.set_dependencies(b.id, [dep.id])
        app._advance()
        await wait_until(
            lambda: dep.status is TaskStatus.ACTIVE,
            pilot=pilot,
            what="the dependency task itself must be promoted",
        )
        assert c.status is TaskStatus.QUEUED
        assert b.status is TaskStatus.DRAFT
        real = app._dep_gate_sync

        def gate_while_draft_finishes(dep_ids: list[str]):
            # Runs inside the worker's to_thread: the draft leaves DRAFT
            # for QUEUED after the snapshot above was taken.
            app.manager.finish_draft(b.id)
            return real(dep_ids)

        monkeypatch.setattr(app, "_dep_gate_sync", gate_while_draft_finishes)
        app._advance()
        await wait_until(
            lambda: b.id in app._dep_gate,
            pilot=pilot,
            what="the gate must notice the newcomer and record why it waits",
        )
        assert b.status is TaskStatus.QUEUED, (
            "a dependent that entered the queue mid-check must not be promoted"
        )
        assert c.status is TaskStatus.QUEUED


# -- TUI: the new-task form field ---------------------------------------------------


async def test_form_creates_task_with_dependencies(app: DrCodeApp) -> None:
    async with app.run_test() as pilot:
        await pilot.press("escape")
        existing = app.manager.create("other", "x")
        app.action_new_task()
        await pilot.pause()
        app.query_one("#nt-input", TextArea).text = "chained task"
        app.query_one("#nt-deps", DepsInput).value = f" {existing.id} , "
        await pilot.press("ctrl+enter")
        await pilot.pause()
        tasks = app.manager.all_tasks()
        assert len(tasks) == 2
        assert tasks[1].depends_on == [existing.id]
        assert not app._new_task_mode


async def test_form_rejects_unknown_dependency_and_stays_open(
    app: DrCodeApp,
) -> None:
    async with app.run_test() as pilot:
        await pilot.press("escape")
        app.action_new_task()
        await pilot.pause()
        app.query_one("#nt-input", TextArea).text = "chained task"
        app.query_one("#nt-deps", DepsInput).value = "ffffffff"
        await pilot.press("ctrl+enter")
        await pilot.pause()
        # Nothing created, the form stays open with the error shown.
        assert len(app.manager.all_tasks()) == 0
        assert app._new_task_mode
        assert "unknown task id" in str(app.query_one("#nt-deps-note", Static).render())


async def test_form_rejects_dependency_cycle(app: DrCodeApp) -> None:
    async with app.run_test() as pilot:
        await pilot.press("escape")
        a = app.manager.create("a", "x")
        b = app.manager.create("b", "x")
        app.manager.set_dependencies(a.id, [b.id])
        # Edit the held copy of b... b is queued; hold it to edit deps.
        app.manager.set_hold(b.id, on=True)
        app.view_task(b.id)
        app.action_edit_task()
        await pilot.pause()
        app.query_one("#nt-input", TextArea).text = "b text"
        app.query_one("#nt-deps", DepsInput).value = a.id
        await pilot.press("ctrl+enter")
        await pilot.pause()
        assert app._new_task_mode, "the cycle error must keep the form open"
        assert "cycle" in str(app.query_one("#nt-deps-note", Static).render())
        assert b.depends_on == []


async def test_edit_held_task_loads_and_saves_dependencies(app: DrCodeApp) -> None:
    async with app.run_test() as pilot:
        await pilot.press("escape")
        a = app.manager.create("a", "x")
        b = app.manager.create("b", "x")
        app.manager.set_dependencies(b.id, [a.id])
        app.manager.set_hold(b.id, on=True)
        app.view_task(b.id)
        app.action_edit_task()
        await pilot.pause()
        assert app.query_one("#nt-deps", DepsInput).value == a.id
        app.query_one("#nt-input", TextArea).text = "rewritten b"
        await pilot.press("ctrl+enter")
        await pilot.pause()
        assert not app._new_task_mode
        assert app.manager.get(b.id).depends_on == [a.id]


# -- TUI: sidebar lock marker ---------------------------------------------------------


async def test_sidebar_shows_lock_marker_on_blocked_task(app: DrCodeApp) -> None:
    async with app.run_test() as pilot:
        await pilot.press("escape")
        a = app.manager.create("first", "do a")
        b = app.manager.create("second", "do b")
        app.manager.set_dependencies(b.id, [a.id])
        app.refresh_sidebar()
        items = cast(
            list[TaskItem],
            [w for w in app.sidebar.children if isinstance(w, TaskItem)],
        )
        b_items = [i for i in items if i.task_id == b.id]
        assert b_items and "⊘" in b_items[0].text and a.id in b_items[0].text
        a_items = [i for i in items if i.task_id == a.id]
        assert a_items and "⊘" not in a_items[0].text


# -- integration: mergedness under worktree isolation -------------------------------


async def test_mergedness_gate_with_real_git(project_root: Path) -> None:
    """Under worktree isolation a COMPLETED dependency with unmerged
    commits still blocks; a manual `git merge drcode/<dep>` unblocks the
    dependent without any drcode action (the dynamic gate)."""
    _git(project_root, "init", "-q")
    _git(project_root, "config", "user.email", "test@example.com")
    _git(project_root, "config", "user.name", "Test")
    (project_root / ".gitignore").write_text(".drcode/tasks/\n.drcode/worktrees/\n")
    (project_root / "README.md").write_text("hello")
    _git(project_root, "add", "-A")
    _git(project_root, "commit", "-q", "-m", "init")

    app = DrCodeApp(project_root)
    from drcode.settings import TaskIsolation

    app.settings.task_isolation = TaskIsolation.WORKTREE
    async with app.run_test() as pilot:
        await pilot.press("escape")
        a = app.manager.create("first", "do a")
        b = app.manager.create("second", "do b")
        app.manager.set_dependencies(b.id, [a.id])
        _complete(app, a)
        # The dependency is COMPLETED, but its work sits unmerged on the
        # task branch: b must stay queued.
        _git(project_root, "checkout", "-q", "-b", f"drcode/{a.id}")
        (project_root / "work.txt").write_text("work")
        _git(project_root, "add", "-A")
        _git(project_root, "commit", "-q", "-m", "work")
        _git(project_root, "checkout", "-")
        app._advance()
        await wait_until(
            lambda: b.id in app._dep_gate,
            pilot=pilot,
            what="unmerged dependency work must block b",
        )
        assert b.status is TaskStatus.QUEUED
        assert any("not merged" in e.text for e in b.events), [e.text for e in b.events]

        # The user merges by hand: the next promotion attempt unblocks b.
        _git(project_root, "merge", "-q", "--no-ff", f"drcode/{a.id}")
        app._advance()
        await wait_until(
            lambda: b.status is TaskStatus.ACTIVE,
            pilot=pilot,
            what="manual merge must unblock the dependent",
        )


# -- research agent: task creation / dependency tools --------------------------------


class _CreateChainedModel(TestModel):
    """TestModel variant simulating the research agent: ONE
    create_feature_request call with depends_on, then a final answer."""

    def __init__(self, dep_id: str) -> None:
        super().__init__()
        self.dep_id = dep_id

    def _get_tool_calls(self, model_request_parameters):  # type: ignore[no-untyped-def]
        if not getattr(self, "_created", False):
            self._created = True
            defs = {t.name: t for t in model_request_parameters.function_tools}
            return [("create_feature_request", defs["create_feature_request"])]
        return []

    def gen_tool_args(self, tool_def):  # type: ignore[no-untyped-def]
        if tool_def.name == "create_feature_request":
            return {
                "title": "chained follow-up",
                "description": "do b",
                "depends_on": [self.dep_id],
            }
        return super().gen_tool_args(tool_def)


async def test_agent_created_task_with_depends_on_stays_blocked(
    app: DrCodeApp, project_root: Path
) -> None:
    """The research agent's create_feature_request(depends_on=…) path: the
    created task carries the dependency and is promoted only after the
    dependency completes."""
    from drcode.agent import AgentDeps, build_agent
    from drcode.config import Config
    from drcode.models import TaskKind
    from drcode.tools import scratch_dir

    config = Config(project_root=project_root, model="test-model", api_key="sk-test")
    async with app.run_test() as pilot:
        await pilot.press("escape")
        a = app.manager.create("first", "do a")
        research_task = app.manager.create(
            "research", "file the follow-up", kind=TaskKind.RESEARCH
        )
        agent = build_agent(config, kind=TaskKind.RESEARCH, root=project_root)
        deps = AgentDeps(
            root=project_root,
            manager=app.manager,
            task_id=research_task.id,
            scratch=scratch_dir(research_task.id),
        )
        with capture_run_messages():
            async with agent.iter(
                "file the follow-up", model=_CreateChainedModel(a.id), deps=deps
            ) as run:
                async for _node in run:
                    pass

        created = [
            t for t in app.manager.all_tasks() if t.id not in {a.id, research_task.id}
        ]
        assert len(created) == 1, "the tool must have created exactly one task"
        b = created[0]
        assert b.depends_on == [a.id]

        # The research run was driven directly (not through the pipeline):
        # park its task so it does not compete with b for the free slot.
        app.manager.set_hold(research_task.id, on=True)

        app._advance()
        await wait_until(
            lambda: a.status is TaskStatus.ACTIVE,
            pilot=pilot,
            what="runnable dependency must be promoted",
        )
        assert b.status is TaskStatus.QUEUED
        assert b.id in app._dep_gate, "the gate must record why b waits"

        _complete(app, a)
        app._advance()
        await wait_until(
            lambda: b.status is TaskStatus.ACTIVE,
            pilot=pilot,
            what="completing the dependency must unblock the agent-created task",
        )


def test_set_task_dependencies_replaces_and_restricts(
    app: DrCodeApp, project_root: Path
) -> None:
    """The set_task_dependencies helper (research tool backend): replaces
    the whole list on a queued task; refuses tasks under way and unknown
    ids with ValueError (→ ModelRetry via _run_tool)."""
    from drcode.agent import AgentDeps, _set_task_dependencies
    from drcode.models import TaskKind
    from drcode.tools import scratch_dir

    a = app.manager.create("a", "x")
    b = app.manager.create("b", "x")
    c = app.manager.create("c", "x")
    agent_task = app.manager.create("research", "x", kind=TaskKind.RESEARCH)
    deps = AgentDeps(
        root=project_root,
        manager=app.manager,
        task_id=agent_task.id,
        scratch=scratch_dir(agent_task.id),
    )

    result = _set_task_dependencies(deps, b.id, [a.id])
    assert app.manager.get(b.id).depends_on == [a.id]
    assert a.id in result

    # Replaces, not merges: a second call with a new list drops the old edge.
    _set_task_dependencies(deps, b.id, [c.id])
    assert app.manager.get(b.id).depends_on == [c.id]

    # The agent's own (active) task and completed tasks are not editable.
    app.manager.mark_done(a.id)
    with pytest.raises(ValueError, match="queued, held or draft"):
        _set_task_dependencies(deps, a.id, [b.id])
    assert app.manager.get(a.id).depends_on == []

    with pytest.raises(ValueError, match="unknown task id"):
        _set_task_dependencies(deps, "ffffffff", [])


# -- TUI: Settings palette composition ----------------------------------------------


async def test_palette_has_no_dependency_provider(app: DrCodeApp) -> None:
    """Dependency management lives entirely on the task header: attaching
    via the "+" picker / the form (`ctrl+g`), removal via the red ✕ with
    its confirmation (the force-start). The Settings palette carries no
    dependency provider at all."""
    async with app.run_test() as pilot:
        await pilot.press("escape")
        viewed = app.manager.create("viewed", "x")
        dep = app.manager.create("candidate", "x")
        app.manager.set_dependencies(viewed.id, [dep.id])
        app.view_task(viewed.id)
        await pilot.pause()

        providers = {getattr(p, "__name__", "") for p in app.COMMANDS}
        assert "DependencyCommandsProvider" not in providers

        # Both header-driven actions are kept (the header "+" and ✕ reuse
        # them) — only the palette entries are gone.
        assert callable(app.action_add_dependency)
        assert callable(app.action_remove_dependency)


async def test_header_dependency_link_opens_picker_and_links(
    app: DrCodeApp,
) -> None:
    """The second header row carries a cyan "+" for queued/held tasks: it
    opens the picker over the non-COMPLETED tasks (minus the viewed one
    and the existing deps), and picking a row adds the depends_on edge
    through manager.set_dependencies + logs the service event."""
    from drcode.models import TaskKind
    from drcode.tui.deps_picker import DependencyPicker

    async with app.run_test() as pilot:
        await pilot.press("escape")
        viewed = app.manager.create("viewed", "x")
        # A COMPLETED task must never be a candidate: it can't block
        # anything, so offering it would be a dead entry.
        done = app.manager.create("done", "x", kind=TaskKind.RESEARCH)
        app.manager.mark_done(done.id)
        assert done.status is TaskStatus.COMPLETED
        live = app.manager.create("live", "x")
        app.view_task(viewed.id)
        await pilot.pause()

        extra = str(app.query_one("#task-status-extra", Static).content)
        assert "app.pick_dependency" in extra
        assert "+" in extra

        app.action_pick_dependency()
        await pilot.pause()
        screen = app.screen
        assert isinstance(screen, DependencyPicker)
        listing = screen.query_one("#deps-picker-list", ListView)
        rows = [w for w in listing.children if isinstance(w, TaskItem)]
        ids = {w.task_id for w in rows}
        assert ids == {live.id}, "only the unfinished non-dep task is offered"
        assert done.id not in ids and viewed.id not in ids

        # Enter in the filter takes the first row (the type-then-enter path).
        screen.query_one("#deps-picker-input", Input).focus()
        await pilot.press("enter")
        await pilot.pause()

        assert not isinstance(app.screen, DependencyPicker)
        assert app.manager.get(viewed.id).depends_on == [live.id]
        assert any(
            f"#{live.id}" in e.text and "Dependency" in e.text
            for e in app.manager.get(viewed.id).events
        ), [e.text for e in app.manager.get(viewed.id).events]
        # The row now lists the dependency AND keeps the "+" (add another).
        extra = str(app.query_one("#task-status-extra", Static).content)
        assert "depends on:" in extra and f"#{live.id}" in extra
        assert "app.pick_dependency" in extra


async def test_dep_picker_excludes_hold_and_cancelled_tasks(
    app: DrCodeApp,
) -> None:
    """The picker's candidate list excludes held and cancelled tasks too
    (not only completed ones): a dep on a held or cancelled task would
    stall the chain forever. Cancelled tasks are completed + the
    cancelled marker, so they are covered by the completed filter —
    the explicit `not other.cancelled` clause keeps the invariant even
    if the status mapping ever changes."""
    from drcode.tui.deps_picker import DependencyPicker

    async with app.run_test() as pilot:
        await pilot.press("escape")
        viewed = app.manager.create("viewed", "x")
        held = app.manager.create("held", "x")
        app.manager.set_hold(held.id, on=True)
        cancelled = app.manager.create("cancelled", "x")
        app.manager.cancel(cancelled.id)
        live = app.manager.create("live", "x")
        app.view_task(viewed.id)
        await pilot.pause()

        app.action_pick_dependency()
        await pilot.pause()
        screen = app.screen
        assert isinstance(screen, DependencyPicker)
        listing = screen.query_one("#deps-picker-list", ListView)
        ids = {w.task_id for w in listing.children if isinstance(w, TaskItem)}
        assert ids == {live.id}, "held and cancelled tasks are not offered"
        assert held.id not in ids and cancelled.id not in ids


async def test_dependency_picker_click_does_not_view_picked_task(
    app: DrCodeApp,
) -> None:
    """Regression: a CLICK on a candidate row bubbled ListView.Selected
    up to the app's on_list_view_selected, which routed the task_id row
    to view_task — the picker added the dependency but the app switched
    the chat pane to the picked candidate (the GoalAssignPicker leak,
    fixed by event.stop() in the picker's _picked)."""
    from drcode.tui.deps_picker import DependencyPicker

    async with app.run_test() as pilot:
        await pilot.press("escape")
        viewed = app.manager.create("viewed", "x")
        dep = app.manager.create("candidate", "x")
        app.view_task(viewed.id)
        await pilot.pause()

        app.action_pick_dependency()
        await pilot.pause()
        screen = app.screen
        assert isinstance(screen, DependencyPicker)
        listing = screen.query_one("#deps-picker-list", ListView)
        row = next(w for w in listing.children if isinstance(w, TaskItem))

        await pilot.click(row)
        await pilot.pause()

        # The pick landed (edge added, picker closed)…
        assert not isinstance(app.screen, DependencyPicker)
        assert app.manager.get(viewed.id).depends_on == [dep.id]
        # …but the viewed task did NOT switch to the clicked candidate.
        assert app.viewed_id == viewed.id


async def test_header_dependency_link_only_for_editable_statuses(
    app: DrCodeApp,
) -> None:
    """The "+" obeys the _can_edit_dependencies gate: QUEUED and HOLD
    show it, every other status (here TESTING, i.e. "already under way")
    renders no dependency fragment at all."""
    async with app.run_test() as pilot:
        await pilot.press("escape")
        task = app.manager.create("viewed", "x")
        app.manager.create("other", "x")
        app.view_task(task.id)
        await pilot.pause()
        assert "app.pick_dependency" in str(
            app.query_one("#task-status-extra", Static).content
        )

        app.manager.set_hold(task.id, on=True)
        app.refresh_task_status()
        await pilot.pause()
        assert "app.pick_dependency" in str(
            app.query_one("#task-status-extra", Static).content
        )
        assert task.status is TaskStatus.HOLD

        app.manager.set_hold(task.id, on=False)
        app.manager.mark_done(task.id)  # → TESTING (a feature task)
        assert task.status is TaskStatus.TESTING
        app.refresh_task_status()
        await pilot.pause()
        assert "app.pick_dependency" not in str(
            app.query_one("#task-status-extra", Static).content
        )


# -- TUI: the per-dependency ✕ of the task header ------------------------------------


async def test_header_dependency_remove_link_confirmed_force_start(
    app: DrCodeApp,
) -> None:
    """Every listed dependency of a queued task carries its own red ✕
    (the `app.remove_viewed_dependency('<id>')` link), next to that
    dependency's `#id`. The click never acts directly: it opens a yes/no
    confirmation, a decline changes nothing, and only an explicit "yes"
    drops exactly that id from `depends_on` and logs the manual override
    (the force-start)."""
    async with app.run_test() as pilot:
        await pilot.press("escape")
        a = app.manager.create("first", "do a")
        b = app.manager.create("second", "do b")
        viewed = app.manager.create("viewed", "x")
        app.manager.set_dependencies(viewed.id, [a.id, b.id])
        app.view_task(viewed.id)
        await pilot.pause()

        extra = str(app.query_one("#task-status-extra", Static).content)
        # One ✕ per dependency, each carrying the id it belongs to...
        for dep in (a.id, b.id):
            assert f"app.remove_viewed_dependency('{dep}')" in extra, extra
        assert extra.count("✕") == 2
        # ...and each drawn right after its own #id, before the next one
        # (so the ✕ the user aims at belongs to that dependency).
        open_a = extra.index(f"app.open_task('{a.id}')")
        remove_a = extra.index(f"app.remove_viewed_dependency('{a.id}')")
        open_b = extra.index(f"app.open_task('{b.id}')")
        remove_b = extra.index(f"app.remove_viewed_dependency('{b.id}')")
        assert open_a < remove_a < open_b < remove_b

        # The click opens the confirmation — nothing is changed yet.
        app.action_remove_viewed_dependency(a.id)
        await pilot.pause()
        dialog = app.screen
        assert isinstance(dialog, ConfirmDialog)
        assert app.manager.get(viewed.id).depends_on == [a.id, b.id]

        # Decline: the task keeps both dependencies and no event is logged.
        dialog.query_one("#cf-no", Button).press()
        await pilot.pause()
        assert not isinstance(app.screen, ConfirmDialog)
        assert app.manager.get(viewed.id).depends_on == [a.id, b.id]
        assert not any("Manual override" in e.text for e in viewed.events)

        # Accept: exactly the clicked id is dropped, the override is
        # logged and the pipeline re-advances (the task is eligible).
        app.action_remove_viewed_dependency(a.id)
        await pilot.pause()
        assert isinstance(app.screen, ConfirmDialog)
        app.screen.query_one("#cf-yes", Button).press()
        await pilot.pause()
        assert app.manager.get(viewed.id).depends_on == [b.id]
        assert any(
            f"Manual override: dependency #{a.id} removed" in e.text
            for e in app.manager.get(viewed.id).events
        ), [e.text for e in app.manager.get(viewed.id).events]
        # The header no longer offers the removed dependency's ✕.
        extra = str(app.query_one("#task-status-extra", Static).content)
        assert f"app.remove_viewed_dependency('{a.id}')" not in extra
        assert f"app.remove_viewed_dependency('{b.id}')" in extra


async def test_header_dependency_remove_link_only_for_editable_statuses(
    app: DrCodeApp,
) -> None:
    """The ✕ obeys the _can_edit_dependencies gate: a queued and a held
    task show it, an ACTIVE/TESTING/COMPLETED task renders the dependency
    list read-only (the ids stay clickable, no removal link)."""
    async with app.run_test() as pilot:
        await pilot.press("escape")
        dep = app.manager.create("dep", "x")
        task = app.manager.create("viewed", "x")
        app.manager.set_dependencies(task.id, [dep.id])
        app.view_task(task.id)
        await pilot.pause()
        link = f"app.remove_viewed_dependency('{dep.id}')"
        extra = str(app.query_one("#task-status-extra", Static).content)
        assert link in extra

        app.manager.set_hold(task.id, on=True)
        app.refresh_task_status()
        await pilot.pause()
        assert task.status is TaskStatus.HOLD
        assert link in str(app.query_one("#task-status-extra", Static).content)

        app.manager.set_hold(task.id, on=False)
        task.status = TaskStatus.ACTIVE
        app.manager.storage.save(task)
        app.refresh_task_status()
        await pilot.pause()
        extra = str(app.query_one("#task-status-extra", Static).content)
        assert f"#{dep.id}" in extra, "the list stays visible, read-only"
        assert link not in extra
        assert "✕" not in extra

        # The action itself is gated too: even fired by hand on a started
        # task it neither mutates nor opens the confirmation.
        app.action_remove_viewed_dependency(dep.id)
        await pilot.pause()
        assert not isinstance(app.screen, ConfirmDialog)
        assert app.manager.get(task.id).depends_on == [dep.id]
