"""The goals interface layer: sidebar GOALS section, the full-screen
GoalScreen and the app-level goal actions.

Covers: the sidebar's ◆ title n/m rows (top-level counters survive a
collapsed section, a milestone sums its subtree, the + add goal row),
the ◆<goal-id> link marker on task rows, the GoalScreen tree (filter,
Enter-expandable details, link marker of the viewed task, the ←/→
subtree-collapse and cursor-to-parent controls) and its R/T
actions, the Ctrl+Y capture context (parent preset + task link), the
header assign/change/unlink links and the GoalStore ordering
primitives (move/reparent).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from textual.widgets import Button, Checkbox, Input, ListView, Static, TextArea

from drcode.models import GoalStatus, GoalType, TaskKind, TaskStatus
from drcode.tui.app import DrCodeApp
from drcode.tui.goal_screen import (
    FILTERS,
    GoalAssignPicker,
    GoalCaptureResult,
    GoalEditScreen,
    GoalScreen,
)
from drcode.tui.inputs import ChatInput, NewTaskInput
from drcode.tui.sidebar import TaskItem
from tests.network_mocks import wait_until


async def _started(app: DrCodeApp, pilot) -> None:
    # Skip the first-start setup dialog (no model configured in tests).
    await pilot.press("escape")
    await pilot.pause()


def goal_rows(app: DrCodeApp) -> dict[str, TaskItem]:
    """Live goal rows of the sidebar by goal id (headers/add-row excluded)."""
    return {
        w.goal_id: w
        for w in app.sidebar.children
        if isinstance(w, TaskItem) and w.goal_id and not w.goal_add
    }


def task_row(app: DrCodeApp, task_id: str) -> TaskItem:
    return next(
        w
        for w in app.sidebar.children
        if isinstance(w, TaskItem) and w.task_id == task_id
    )


def add_goal_row(app: DrCodeApp) -> TaskItem:
    return next(
        w for w in app.sidebar.children if isinstance(w, TaskItem) and w.goal_add
    )


# -- sidebar GOALS section ------------------------------------------------------


async def test_sidebar_goals_section_rows_and_counters(app: DrCodeApp) -> None:
    async with app.run_test() as pilot:
        await _started(app, pilot)
        milestone = app.manager.goals.create("Release 1.0")
        app.manager.goals.update(milestone.id, type="milestone")
        child = app.manager.goals.create("Async core", parent_id=milestone.id)
        idea = app.manager.goals.create("wild idea")
        # One research task linked to the sub-goal, still unfinished: the
        # child is ACTIVE and both counters read 0/1.
        task = app.manager.create(
            "migrate", "x", kind=TaskKind.RESEARCH, goal_id=child.id
        )
        app.refresh_sidebar()
        rows = goal_rows(app)
        assert set(rows) == {milestone.id, child.id, idea.id}
        # The milestone sums its subtree: the sub-goal's task is pending → 0/1.
        assert "0/1" in rows[milestone.id].text
        assert "0/1" in rows[child.id].text
        # An idea without tasks shows the "—" placeholder.
        assert "—" in rows[idea.id].text
        # The sub-goal row is indented under its parent.
        assert rows[child.id].text.startswith("  ")
        # The capture shortcut row is always there.
        assert add_goal_row(app) is not None

        # Completing the child's only task auto-dones the child goal
        # (task_manager._goal_auto_done) and the closure cascades UP
        # (_goal_close_auto): the milestone has no direct tasks, its only
        # subgoal is now DONE → goal_complete(milestone) is True and it
        # auto-dones too. Both rows leave the sidebar's ACTIVE-only
        # section; the task's chat log carries an auto-done line each.
        app.manager.mark_done(task.id)
        app.refresh_sidebar()
        # The child's row removal is async (a ListView prune round-trip):
        # let it land before asserting the row is gone.
        await pilot.pause()
        rows = goal_rows(app)
        assert set(rows) == {idea.id}
        assert app.manager.goals.get(child.id).status is GoalStatus.DONE
        assert app.manager.goals.get(milestone.id).status is GoalStatus.DONE
        events = [e.text for e in task.events if e.kind == "goals"]
        auto_done = [e for e in events if "переведена" in e and "done" in e]
        assert len(auto_done) == 2
        assert child.id in auto_done[0]
        assert milestone.id in auto_done[1]


async def test_sidebar_goal_marker_on_task_row(app: DrCodeApp) -> None:
    async with app.run_test() as pilot:
        await _started(app, pilot)
        goal = app.manager.goals.create("Async core")
        task = app.manager.create(
            "migrate", "x", kind=TaskKind.RESEARCH, goal_id=goal.id
        )
        orphan = app.manager.create("no goal", "y", kind=TaskKind.RESEARCH)
        app.refresh_sidebar()
        linked = task_row(app, task.id)
        assert "◆" in linked.text and goal.id in linked.text
        plain = task_row(app, orphan.id)
        assert "◆" not in plain.text


async def test_sidebar_collapsed_goals_shows_header_only(app: DrCodeApp) -> None:
    async with app.run_test() as pilot:
        await _started(app, pilot)
        milestone = app.manager.goals.create("Release 1.0")
        child = app.manager.goals.create("Async core", parent_id=milestone.id)
        app.refresh_sidebar()
        app.toggle_sidebar_section("GOALS")
        await pilot.pause()  # the removed row's prune is an async round-trip
        rows = goal_rows(app)
        # Collapsed folds the whole goal tree away — only the header
        # (with the "+" marker and the counter) stays visible.
        assert milestone.id not in rows
        assert child.id not in rows
        app.toggle_sidebar_section("GOALS")
        await pilot.pause()
        assert set(goal_rows(app)) == {milestone.id, child.id}


async def test_sidebar_marker_tracks_link_changes(app: DrCodeApp) -> None:
    async with app.run_test() as pilot:
        await _started(app, pilot)
        goal = app.manager.goals.create("Async core")
        task = app.manager.create("migrate", "x", kind=TaskKind.RESEARCH)
        app.refresh_sidebar()
        assert "◆" not in task_row(app, task.id).text
        app.view_task(task.id)
        app.link_viewed_goal(goal.id)
        app.refresh_sidebar()
        assert goal.id in task_row(app, task.id).text
        app.action_unlink_viewed_goal()
        app.refresh_sidebar()
        assert "◆" not in task_row(app, task.id).text


# -- GoalScreen -------------------------------------------------------------------


def _open_screen(app: DrCodeApp) -> GoalScreen:
    app.action_open_goals()
    screen = app.screen
    assert isinstance(screen, GoalScreen)
    return screen


def _tree_cursor_landed(screen: GoalScreen) -> bool:
    """True once the goal tree has composed AND its cursor sits on a
    goal row (both ride call_after_refresh — a bare pause() can lose
    that race under load)."""
    tree = screen.query("#goal-tree")
    first = tree.first() if tree else None
    return isinstance(first, ListView) and isinstance(first.highlighted_child, TaskItem)


_FILTER_COLORS: dict[str, str] = {
    "active": "green",
    "ideas": "cyan",
    "done": "yellow",
    "archived": "magenta",
}


def _top_label_spans(screen: GoalScreen) -> list:
    """The style spans of the rendered #goal-screen-top-label content."""
    from textual.content import Content

    rendered = screen.query_one("#goal-screen-top-label", Static).render()
    assert isinstance(rendered, Content)
    return list(rendered.spans)


async def test_goal_screen_top_label_filter_markup(app: DrCodeApp) -> None:
    """The header's filter value is colored per status and never shows
    literal markup tags: the label is built with markup enabled (the
    colored value rides rich markup — a markup=False Static would print
    the [green]…[/] tags verbatim). "all" stays plain."""
    async with app.run_test() as pilot:
        await _started(app, pilot)
        screen = _open_screen(app)
        await pilot.pause()
        assert screen._filter == "active"
        for _ in range(len(FILTERS)):
            value = screen._filter
            plain = screen.query_one("#goal-screen-top-label", Static).render().plain  # type: ignore[union-attr]
            # No markup tag ever leaks as literal text.
            assert "[" not in plain and "]" not in plain
            color = _FILTER_COLORS.get(value)
            spans = _top_label_spans(screen)
            if color is None:  # "all" — deliberately uncolored
                assert not spans, f"filter={value!r}: unexpected spans {spans}"
            else:
                assert value in plain, f"filter={value!r} missing from {plain!r}"
                assert any(s.style == color for s in spans), (
                    f"filter={value!r}: no {color} span in {spans}"
                )
            await pilot.press("f")
            await pilot.pause()


def _screen_ready(app: DrCodeApp, screen_type, selector: str) -> bool:
    """True once `screen_type` is the active screen AND its `selector`
    widget has composed (push_screen installs the screen synchronously;
    its compose lands a frame later)."""
    screen = app.screen
    return isinstance(screen, screen_type) and bool(screen.query(selector))


async def test_goal_screen_tree_and_panel_sync(app: DrCodeApp) -> None:
    async with app.run_test() as pilot:
        await _started(app, pilot)
        parent = app.manager.goals.create(
            "Release 1.0", description="the release umbrella"
        )
        child = app.manager.goals.create(
            "Async core", parent_id=parent.id, description="async direction"
        )
        app.manager.goals.update(
            parent.id,
            notes="deep context the agent reads via read_goal only",
        )
        task = app.manager.create(
            "migrate", "x", kind=TaskKind.RESEARCH, goal_id=child.id
        )
        app.view_task(task.id)
        screen = _open_screen(app)
        await pilot.pause()  # compose lands a frame after the push
        listing = screen.query_one("#goal-tree", ListView)
        # The first render rides call_after_refresh — wait for the cursor.
        await wait_until(lambda: _tree_cursor_landed(screen), pilot, what="tree rows")
        texts = [w.text for w in listing.children if isinstance(w, TaskItem)]
        # The tree shows both goals with counters and the viewed task's link.
        joined = "\n".join(texts)
        assert "Release 1.0" in joined and "Async core" in joined
        assert f"#{task.id}" in joined and "◆" in joined
        # The inline detail rows are gone: the full description/notes live
        # in the right panel, never as preview rows under the goal line.
        assert "notes:" not in joined
        assert "read_goal" not in joined
        assert not any("no description" in t for t in texts)
        # The right panel shows the content of the goal under the cursor
        # (row 0: the parent).
        desc = screen.query_one("#goal-detail-desc", TextArea)
        notes = screen.query_one("#goal-detail-notes", TextArea)
        assert desc.text == "the release umbrella"
        assert notes.text == "deep context the agent reads via read_goal only"
        # Cursor down to the child: the panel follows the cursor.
        await pilot.press("down")
        await wait_until(
            lambda: desc.text == "async direction",
            pilot,
            what="panel follows the cursor",
        )
        assert screen.focused is listing  # reading never steals the focus


async def test_goal_screen_enter_loads_panel_and_focuses_it(app: DrCodeApp) -> None:
    """Enter on a goal row shows the goal in the right panel and moves
    the focus into its first field; Esc then closes the screen WITHOUT
    saving."""
    async with app.run_test() as pilot:
        await _started(app, pilot)
        parent = app.manager.goals.create("Release 1.0", description="umbrella")
        child = app.manager.goals.create(
            "Async core", parent_id=parent.id, description="child text"
        )
        screen = _open_screen(app)
        await pilot.pause()  # compose lands a frame after the push
        listing = screen.query_one("#goal-tree", ListView)
        await wait_until(lambda: _tree_cursor_landed(screen), pilot, what="tree rows")
        listing.index = next(
            i
            for i, w in enumerate(listing.children)
            if isinstance(w, TaskItem) and w.goal_id == child.id
        )
        await pilot.pause()
        await pilot.press("enter")
        desc = screen.query_one("#goal-detail-desc", TextArea)
        await wait_until(
            lambda: screen.focused is desc,
            pilot,
            what="focus moved into the panel",
        )
        assert desc.text == "child text"
        # Esc closes the screen; nothing was written back.
        await pilot.press("escape")
        await wait_until(
            lambda: not isinstance(app.screen, GoalScreen),
            pilot,
            what="GoalScreen closed",
        )
        assert app.manager.goals.get(child.id).description == "child text"


async def test_goal_screen_tab_cycles_focus(app: DrCodeApp) -> None:
    async with app.run_test() as pilot:
        await _started(app, pilot)
        app.manager.goals.create("Async core", description="d")
        screen = _open_screen(app)
        await pilot.pause()  # compose lands a frame after the push
        listing = screen.query_one("#goal-tree", ListView)
        await wait_until(lambda: _tree_cursor_landed(screen), pilot, what="tree rows")
        desc = screen.query_one("#goal-detail-desc", TextArea)
        notes = screen.query_one("#goal-detail-notes", TextArea)
        # Tab cycles list → description → notes → list.
        assert screen.focused is listing
        await pilot.press("tab")
        await pilot.pause()
        assert screen.focused is desc
        await pilot.press("tab")
        await pilot.pause()
        assert screen.focused is notes
        await pilot.press("tab")
        await pilot.pause()
        assert screen.focused is listing
        # Shift+Tab walks the ring backwards.
        await pilot.press("shift+tab")
        await pilot.pause()
        assert screen.focused is notes
        await pilot.press("shift+tab")
        await pilot.pause()
        assert screen.focused is desc


async def test_goal_panel_save_dirty_tracking_and_persist(app: DrCodeApp) -> None:
    """Save stays disabled until the text differs from the loaded goal —
    ANY difference counts, including a space added and removed again —
    and after saving it disables again with the changes in the store."""
    async with app.run_test() as pilot:
        await _started(app, pilot)
        goal = app.manager.goals.create("Async core", description="old desc")
        app.manager.goals.update(goal.id, notes="old notes")
        screen = _open_screen(app)
        await wait_until(lambda: _tree_cursor_landed(screen), pilot, what="tree rows")
        save = screen.query_one("#goal-detail-save", Button)
        desc = screen.query_one("#goal-detail-desc", TextArea)
        notes = screen.query_one("#goal-detail-notes", TextArea)
        assert save.disabled is True  # nothing changed yet
        # Adding a space makes it dirty; removing it is again identical.
        desc.text = desc.text + " "
        await wait_until(lambda: not save.disabled, pilot, what="space marks dirty")
        desc.text = "old desc"
        await wait_until(lambda: save.disabled, pilot, what="restored text is clean")
        # A real change in either field enables the button.
        notes.text = "changed notes"
        await wait_until(lambda: not save.disabled, pilot, what="notes change is dirty")
        notes.text = "old notes"
        desc.text = "new desc"
        await wait_until(lambda: not save.disabled, pilot, what="desc change is dirty")
        # The Save button click persists through the goals store.
        save.press()
        await wait_until(
            lambda: app.manager.goals.get(goal.id).description == "new desc",
            pilot,
            what="edited description saved",
        )
        stored = app.manager.goals.get(goal.id)
        assert stored.notes == "old notes"
        assert save.disabled is True  # back to the clean baseline


async def test_goal_screen_linked_task_rows(app: DrCodeApp) -> None:
    """An expanded goal lists EVERY linked task below its whole subtree
    (all statuses, draft/hold/completed included), one row per task,
    indented deeper than the sub-goal rows, carrying task_id."""
    async with app.run_test() as pilot:
        await _started(app, pilot)
        parent = app.manager.goals.create("Release 1.0")
        child = app.manager.goals.create("Async core", parent_id=parent.id)
        active = app.manager.create("running now", "x", goal_id=parent.id)
        draft = app.manager.create(
            "a draft", "x", draft=True, goal_id=parent.id
        )  # stays DRAFT
        held = app.manager.create("parked", "x", goal_id=child.id)
        app.manager.set_hold(held.id, on=True)
        done = app.manager.create("shipped", "x", goal_id=child.id)
        done_task = app.manager.get(done.id)
        done_task.status = TaskStatus.COMPLETED
        unrelated = app.manager.create("no goal", "x")
        screen = _open_screen(app)
        await pilot.pause()
        listing = screen.query_one("#goal-tree", ListView)
        # The first render rides call_after_refresh — wait for it.
        await wait_until(lambda: len(listing.children) > 0, pilot, what="tree rows")
        # Expand the parent via the Right key: the first press folds the
        # (already open) subtree, the second opens it again — now with
        # the linked-task rows.
        listing.index = 0
        await pilot.press("right")
        await pilot.press("right")
        await pilot.pause()
        await pilot.pause()
        # Expand the sub-goal too (a leaf: one press opens its tasks).
        listing.index = next(
            i
            for i, w in enumerate(listing.children)
            if isinstance(w, TaskItem) and w.goal_id == child.id
        )
        await pilot.press("right")
        await pilot.pause()
        await pilot.pause()
        items = [w for w in listing.children if isinstance(w, TaskItem)]
        by_task = {w.task_id: w for w in items if w.task_id}
        # Every linked task of the goal AND of the sub-goal is rendered
        # (all statuses); the unrelated task is not.
        assert set(by_task) == {active.id, draft.id, held.id, done.id}
        assert unrelated.id not in by_task
        # The task rows sit below the whole subtree, innermost first:
        # the sub-goal's tasks right after its detail rows, the parent's
        # tasks only after the sub-goal's rows — each with a deeper
        # indent than the sub-goal rows.
        order = [w.task_id for w in items if w.task_id]
        child_row_pos = next(i for i, w in enumerate(items) if w.goal_id == child.id)
        # The sub-goal's tasks open its block (right under its row — the
        # inline detail rows are gone).
        assert order[:2] and set(order[:2]) == {held.id, done.id}
        assert all(items.index(by_task[t]) > child_row_pos for t in (held.id, done.id))
        # The parent's tasks close the block — after ALL sub-goal rows.
        assert set(order[2:]) == {active.id, draft.id}
        for tid in (active.id, draft.id, held.id, done.id):
            row = by_task[tid]
            assert f"#{tid}" in row.text
            assert "  " in row.text  # indented
            assert row.goal_id is None  # cursor helpers see no goal here
        # All statuses visible in the labels (marker or status word).
        joined = "\n".join(w.text for w in items if w.task_id)
        assert "draft" in joined and "hold" in joined and "completed" in joined


async def test_goal_screen_task_row_navigation(app: DrCodeApp) -> None:
    """Enter or a click on a linked-task row opens the task and closes
    the GoalScreen (the SearchDialog flow: view_task + chat focus)."""
    async with app.run_test() as pilot:
        await _started(app, pilot)
        goal = app.manager.goals.create("Async core")
        task = app.manager.create("migrate", "x", goal_id=goal.id)
        screen = _open_screen(app)
        await pilot.pause()
        listing = screen.query_one("#goal-tree", ListView)
        await wait_until(lambda: len(listing.children) > 0, pilot, what="tree rows")
        listing.index = 0
        await pilot.press("right")  # a leaf goal: one press opens its task rows
        await pilot.pause()
        await pilot.pause()
        items = [w for w in listing.children if isinstance(w, TaskItem)]
        task_items = [w for w in items if w.task_id]
        assert [w.task_id for w in task_items] == [task.id]
        # Enter on the task row navigates.
        listing.index = listing.children.index(task_items[0])
        await pilot.press("enter")
        await wait_until(
            lambda: not isinstance(app.screen, GoalScreen),
            pilot,
            what="GoalScreen closed",
        )
        assert app.viewed is not None and app.viewed.id == task.id
        assert not app._new_task_mode
        # Re-open: a CLICK on the task row navigates too.
        app.action_open_goals()
        await pilot.pause()
        screen = app.screen
        assert isinstance(screen, GoalScreen)
        listing = screen.query_one("#goal-tree", ListView)
        listing.index = 0
        await pilot.press("right")
        await pilot.pause()
        task_item = next(
            w
            for w in listing.children
            if isinstance(w, TaskItem) and w.task_id == task.id
        )
        await pilot.click(task_item)
        await wait_until(
            lambda: not any(isinstance(s, GoalScreen) for s in app.screen_stack),
            pilot,
            what="GoalScreen closed after click",
        )
        assert app.viewed is not None and app.viewed.id == task.id


async def test_goal_screen_task_row_cursor_survives_rebuild(app: DrCodeApp) -> None:
    """The cursor restore matches task rows by task_id: a rebuild (e.g.
    a filter cycle or a done-toggle elsewhere) keeps the highlight on
    the linked-task row."""
    async with app.run_test() as pilot:
        await _started(app, pilot)
        goal = app.manager.goals.create("Async core")
        task = app.manager.create("migrate", "x", goal_id=goal.id)
        screen = _open_screen(app)
        await pilot.pause()
        listing = screen.query_one("#goal-tree", ListView)
        await wait_until(lambda: len(listing.children) > 0, pilot, what="tree rows")
        listing.index = 0
        await pilot.press("right")  # a leaf goal: one press opens its task rows
        await pilot.pause()
        await pilot.pause()
        task_item = next(
            w
            for w in listing.children
            if isinstance(w, TaskItem) and w.task_id == task.id
        )
        listing.index = listing.children.index(task_item)
        # A rebuild with no structural change keeps the task row cursor
        # (restored by task_id — the rebuild mounts fresh widgets).
        screen._rebuild()
        await pilot.pause()
        await pilot.pause()
        child = listing.highlighted_child
        assert isinstance(child, TaskItem) and child.task_id == task.id


async def test_goal_screen_done_toggle(app: DrCodeApp) -> None:
    async with app.run_test() as pilot:
        await _started(app, pilot)
        goal = app.manager.goals.create("Async core")
        other = app.manager.goals.create("unrelated")
        screen = _open_screen(app)
        await pilot.pause()
        listing = screen.query_one("#goal-tree", ListView)

        def shown() -> set[str]:
            return {
                w.goal_id
                for w in listing.children
                if isinstance(w, TaskItem) and w.goal_id
            }

        # Default filter "active": the fresh goal is visible, `d` marks
        # it done — the row leaves the active filter immediately.
        assert shown() == {goal.id, other.id}
        await pilot.press("d")
        await pilot.pause()
        assert app.manager.goals.get(goal.id).status == "done"
        assert shown() == {other.id}
        # The "done" filter (f f from active) now selects the goal.
        await pilot.press("f")
        await pilot.press("f")
        await pilot.pause()
        assert shown() == {goal.id}
        # `d` again undoes it: back to active, the done filter empties.
        await pilot.press("d")
        await pilot.pause()
        assert app.manager.goals.get(goal.id).status == "active"
        assert shown() == set()


async def test_goal_screen_filter_cycle(app: DrCodeApp) -> None:
    async with app.run_test() as pilot:
        await _started(app, pilot)
        active = app.manager.goals.create("live goal")
        done = app.manager.goals.create("old goal")
        app.manager.goals.update(done.id, status="done")
        archived = app.manager.goals.create("buried")
        app.manager.goals.update(archived.id, status="archived")
        screen = _open_screen(app)
        await pilot.pause()
        listing = screen.query_one("#goal-tree", ListView)

        def shown() -> set[str]:
            return {
                w.goal_id
                for w in listing.children
                if isinstance(w, TaskItem) and w.goal_id
            }

        # Default filter "active": only the live goal.
        assert shown() == {active.id}
        await pilot.press("f")  # active → ideas: every unclosed IDEA
        # (all three goals here were created with the default IDEA type).
        assert shown() == {active.id, done.id}
        await pilot.press("f")  # ideas → done
        assert shown() == {done.id}
        await pilot.press("f")  # done → archived
        assert shown() == {archived.id}
        await pilot.press("f")  # archived → all
        assert shown() == {active.id, done.id, archived.id}
        await pilot.press("f")  # all → active (cycle wraps)
        assert shown() == {active.id}


async def test_goal_screen_subtree_toggle(app: DrCodeApp) -> None:
    async with app.run_test() as pilot:
        await _started(app, pilot)
        parent = app.manager.goals.create("Release 1.0", description="umbrella text")
        child = app.manager.goals.create("Async core", parent_id=parent.id)
        grandchild = app.manager.goals.create("Transport", parent_id=child.id)
        leaf = app.manager.goals.create("loose idea", description="a loose one")
        screen = _open_screen(app)
        await pilot.pause()
        listing = screen.query_one("#goal-tree", ListView)

        def shown() -> set[str]:
            return {
                w.goal_id
                for w in listing.children
                if isinstance(w, TaskItem) and w.goal_id
            }

        assert shown() == {parent.id, child.id, grandchild.id, leaf.id}
        # Cursor on the parent, Right collapses its whole subtree.
        listing.index = 0
        await pilot.press("right")
        await pilot.pause()
        assert shown() == {parent.id, leaf.id}
        # Right again expands it back (sub-goals AND the detail rows).
        await pilot.press("right")
        await pilot.pause()
        assert shown() == {parent.id, child.id, grandchild.id, leaf.id}
        assert screen._expanded == {parent.id}
        assert screen._collapsed == set()

        def row_count() -> int:
            return len(listing.children)

        # A leaf goal with no linked tasks: → toggles only the (invisible)
        # task-row expansion — the tree rows don't change, but the right
        # panel now shows the leaf's content.
        listing.index = next(
            i
            for i, w in enumerate(listing.children)
            if isinstance(w, TaskItem) and w.goal_id == leaf.id
        )
        before = row_count()
        await pilot.press("right")
        await pilot.pause()
        assert leaf.id in screen._expanded
        assert row_count() == before
        assert screen.query_one("#goal-detail-desc", TextArea).text == "a loose one"
        # Right hides the leaf's task rows again (nothing visible changes).
        await pilot.press("right")
        await pilot.pause()
        assert leaf.id not in screen._expanded
        assert row_count() == before
        # The → button does the same as the key.
        listing.index = 0
        await pilot.pause()
        # The panel already shows the parent: the toggle must not clobber
        # its (possibly unsaved) text — the same-goal reload is a no-op.
        screen.query_one("#goal-detail-desc", TextArea).text = "unsaved edit"
        await pilot.pause()
        screen.query_one("#goal-tree-expand", Button).press()
        await pilot.pause()
        await pilot.pause()
        assert shown() == {parent.id, leaf.id}
        # Focus (and thus the arrow keys) returns to the tree.
        assert app.focused is listing
        assert screen.query_one("#goal-detail-desc", TextArea).text == "unsaved edit"
        # A CLICK on a goal row toggles the subtree too (the → behaviour).
        await pilot.click(listing.children[0])
        await pilot.pause()
        await pilot.pause()
        assert shown() == {parent.id, child.id, grandchild.id, leaf.id}


async def test_goal_screen_cursor_parent(app: DrCodeApp) -> None:
    async with app.run_test() as pilot:
        await _started(app, pilot)
        parent = app.manager.goals.create("Release 1.0")
        child = app.manager.goals.create("Async core", parent_id=parent.id)
        app.manager.goals.create("Transport", parent_id=child.id)
        screen = _open_screen(app)
        await pilot.pause()
        listing = screen.query_one("#goal-tree", ListView)

        def cursor_goal() -> str | None:
            item = listing.highlighted_child
            return item.goal_id if isinstance(item, TaskItem) else None

        # The first render rides call_after_refresh — wait for it (under
        # load a single pause() can race the frame; without the tree the
        # cursor is None and every Left press is a no-op).
        await wait_until(
            lambda: cursor_goal() == parent.id,
            pilot,
            what="first open lands on row 0",
        )
        # Cursor on the grandchild, Left lifts it to the child, again to
        # the top-level parent. The cursor moves through a ListView
        # refresh round-trip — poll instead of a bare pause().
        listing.index = 2
        await pilot.press("left")
        await wait_until(
            lambda: cursor_goal() == child.id, pilot, what="cursor on child"
        )
        await pilot.press("left")
        await wait_until(
            lambda: cursor_goal() == parent.id, pilot, what="cursor on parent"
        )
        # Left on a top-level goal stays put.
        await pilot.press("left")
        await pilot.pause()
        assert cursor_goal() == parent.id
        # The ← button lifts from the grandchild too.
        listing.index = 2
        screen.query_one("#goal-tree-parent", Button).press()
        await wait_until(
            lambda: cursor_goal() == child.id, pilot, what="cursor on child (button)"
        )
        assert app.focused is listing


async def test_goal_screen_research_task(app: DrCodeApp) -> None:
    async with app.run_test() as pilot:
        await _started(app, pilot)
        goal = app.manager.goals.create("Async core", description="the direction")
        screen = _open_screen(app)
        await pilot.pause()
        listing = screen.query_one("#goal-tree", ListView)
        # The first render rides call_after_refresh — without the tree
        # the cursor is None and R is a silent no-op (the screen never
        # closes). Wait for the cursor before pressing R.
        await wait_until(
            lambda: isinstance(listing.highlighted_child, TaskItem),
            pilot,
            what="goal tree cursor",
        )
        screen.action_research_task()
        # The screen close is an async round-trip — under xdist load a
        # single pause() can race the switch; poll instead of asserting.
        await wait_until(
            lambda: not isinstance(app.screen, GoalScreen),
            pilot,
            what="GoalScreen closed",
        )
        research = [
            t for t in app.manager.tasks.values() if t.kind is TaskKind.RESEARCH
        ]
        assert len(research) == 1
        assert research[0].goal_id == goal.id
        assert research[0].status is TaskStatus.QUEUED
        assert app.chat_input.text.startswith("Цель: Async core")
        assert "the direction" in app.chat_input.text
        assert app.chat_input.text.rstrip().endswith("Задание:")
        # Created WITHOUT pending input: the pipeline must not start it
        # before the user finishes and sends the «Задание:» text.
        assert not research[0].pending_input


async def test_goal_screen_task_from_goal(app: DrCodeApp) -> None:
    async with app.run_test() as pilot:
        await _started(app, pilot)
        goal = app.manager.goals.create("Async core")
        screen = _open_screen(app)
        # The first render rides call_after_refresh — without the tree
        # the cursor is None and T is a silent no-op. Wait for the
        # cursor before pressing T.
        await wait_until(
            lambda: _tree_cursor_landed(screen),
            pilot,
            what="goal tree cursor",
        )
        screen.action_task_from_goal()
        # The screen dismiss + the form's goal-line preset ride an async
        # round-trip — under load a single pause() can race them; poll
        # instead of asserting.
        await wait_until(
            lambda: "Async core" in str(app.query_one("#nt-goal", Static).content),
            pilot,
            what="goal line preset in the new-task form",
        )
        # The standard new-task form is open with the goal line preset.
        assert app._new_task_mode
        label = str(app.query_one("#nt-goal", Static).content)
        assert "Async core" in label
        app.new_task_input.load_text("migrate the storage layer")
        app._submit_new_form(hold=False)
        created = [
            t
            for t in app.manager.tasks.values()
            if t.title == "migrate the storage layer"
        ]
        assert len(created) == 1
        assert created[0].goal_id == goal.id
        # The link is consumed with the form.
        assert app._new_task_goal_id is None
        assert app.query_one("#nt-goal", Static).content == ""


async def test_new_task_form_goal_picker(app: DrCodeApp) -> None:
    async with app.run_test() as pilot:
        await _started(app, pilot)
        active = app.manager.goals.create("Active goal")
        done = app.manager.goals.create("Done goal")
        app.manager.goals.update_status(done.id, GoalStatus.DONE)
        archived = app.manager.goals.create("Archived goal")
        app.manager.goals.update(archived.id, status=GoalStatus.ARCHIVED)

        # Ctrl+L in the fresh new-task form opens the same picker the
        # task header's "+ assign" link uses.
        app.action_new_task()
        await pilot.pause()
        app.action_assign_new_task_goal()
        # The picker push is an async round-trip — poll instead of
        # asserting after a bare pause().
        await wait_until(
            lambda: _screen_ready(app, GoalAssignPicker, "#goal-assign-list"),
            pilot,
            what="GoalAssignPicker pushed",
        )
        picker = app.screen
        assert isinstance(picker, GoalAssignPicker)
        listing = picker.query_one("#goal-assign-list", ListView)
        ids = [i.goal_id for i in listing.children if isinstance(i, TaskItem)]
        # The archive is never a candidate; a DONE goal is.
        assert ids == [active.id, done.id]

        # Enter on the done goal presets the link into the form.
        listing.index = 1
        listing.focus()
        await pilot.pause()
        await pilot.press("enter")
        # The selection rides an async round-trip — poll instead of
        # asserting after a bare pause().
        await wait_until(
            lambda: app._new_task_goal_id == done.id,
            pilot,
            what="goal link preset from the picker",
        )
        assert app._new_task_goal_id == done.id
        assert "Done goal" in str(app.query_one("#nt-goal", Static).content)

        # Submitting the form links the task; the done goal re-opens.
        app.new_task_input.load_text("migrate the storage layer")
        app._submit_new_form(hold=False)
        await pilot.pause()
        created = [t for t in app.manager.tasks.values() if t.goal_id == done.id]
        assert len(created) == 1
        assert app.manager.goals.get(done.id).status is GoalStatus.ACTIVE
        assert app._new_task_goal_id is None


async def test_new_task_goal_picker_indents_sub_goals(app: DrCodeApp) -> None:
    """Sub-goals render indented under their parents in the picker's
    flat list: the store's display tree is flattened to (goal, depth)
    pairs, so a child follows its parent and its row carries the
    two-space depth indent a top-level goal lacks."""
    async with app.run_test() as pilot:
        await _started(app, pilot)
        parent = app.manager.goals.create("Parent goal")
        child = app.manager.goals.create("Child goal", parent_id=parent.id)
        grandchild = app.manager.goals.create("Grandchild goal", parent_id=child.id)
        other = app.manager.goals.create("Other goal")

        app.action_new_task()
        await pilot.pause()
        app.action_assign_new_task_goal()
        # The picker push is an async round-trip — poll instead of
        # asserting after a bare pause().
        await wait_until(
            lambda: _screen_ready(app, GoalAssignPicker, "#goal-assign-list"),
            pilot,
            what="GoalAssignPicker pushed",
        )
        picker = app.screen
        assert isinstance(picker, GoalAssignPicker)
        listing = picker.query_one("#goal-assign-list", ListView)
        items = [i for i in listing.children if isinstance(i, TaskItem)]
        # Depth-first: each goal right before its subtree.
        assert [i.goal_id for i in items] == [
            parent.id,
            child.id,
            grandchild.id,
            other.id,
        ]
        assert not items[0].text.startswith(" ")
        assert items[1].text.startswith("  ") and "Child goal" in items[1].text
        assert items[2].text.startswith("    ") and "Grandchild goal" in items[2].text
        assert not items[3].text.startswith(" ")


async def test_new_task_goal_picker_not_offered_while_editing(
    app: DrCodeApp,
) -> None:
    async with app.run_test() as pilot:
        await _started(app, pilot)
        goal = app.manager.goals.create("Active goal")
        task = app.manager.create("held", "x")
        app.manager.set_hold(task.id, on=True)

        # Fresh creation offers the picker (the check_action gate).
        app.action_new_task()
        await pilot.pause()
        assert app.check_action("assign_new_task_goal", ()) is True

        # The edit/draft modes never re-link: the key is gated off and
        # the action is a no-op.
        app.view_task(task.id)
        app.action_edit_task()
        await pilot.pause()
        assert app.check_action("assign_new_task_goal", ()) is False
        app.action_assign_new_task_goal()
        await pilot.pause()
        assert not isinstance(app.screen, GoalAssignPicker)
        assert app._new_task_goal_id is None
        assert task.goal_id is None
        assert goal.id  # the goal is untouched


async def test_goal_capture_with_parent_and_link(app: DrCodeApp) -> None:
    async with app.run_test() as pilot:
        await _started(app, pilot)
        parent = app.manager.goals.create("Release 1.0")
        task = app.manager.create("migrate", "x", kind=TaskKind.RESEARCH)
        app.view_task(task.id)
        app.open_new_goal_dialog(parent_id=parent.id, link_task_id=task.id)
        # Simulate the dialog result (the form itself is covered by the
        # capture tests of the plain path).
        app._goal_captured(
            GoalCaptureResult(
                title="Async core",
                description="short",
                notes="",
                goal_type=GoalType.GOAL,
                link_task=True,
            )
        )
        await pilot.pause()
        goal = next(
            g for g in app.manager.goals.goals.values() if g.title == "Async core"
        )
        assert goal.parent_id == parent.id
        assert task.goal_id == goal.id
        assert goal.type.value == "goal"


async def test_goal_capture_not_in_palette_and_header_links(app: DrCodeApp) -> None:
    async with app.run_test() as pilot:
        await _started(app, pilot)
        goal = app.manager.goals.create("Async core")
        task = app.manager.create("migrate", "x", kind=TaskKind.RESEARCH)
        app.view_task(task.id)
        await pilot.pause()
        # The Settings palette no longer offers goal capture: the sidebar's
        # "+ add goal" row (and Ctrl+Y) is the single capture entry point.
        providers = {getattr(p, "__name__", "") for p in app.COMMANDS}
        assert "GoalCommandsProvider" not in providers
        assert any(item.goal_add for item in app.sidebar.query(TaskItem))
        # Unlinked task: the header extra row shows only "+ assign".
        extra = str(app.query_one("#task-status-extra", Static).content)
        assert "+ assign" in extra
        assert "unlink" not in extra
        app.link_viewed_goal(goal.id)
        await pilot.pause()
        # Linked: the goal group gains the ✏/✕ icon buttons and the
        # goal fragment — the icons sit left of the goal title.
        extra = str(app.query_one("#task-status-extra", Static).content)
        assert "goal:" in extra
        assert "✏" in extra
        assert "✕" in extra
        assert extra.index("✏") < extra.index("goal:")
        assert extra.index("✕") < extra.index("goal:")
        assert "[blue]change" not in extra
        # The ✕ of the goal group sits at the head of the row and must not
        # be confused with the per-dependency ✕ links — no dependencies
        # here, so exactly one cross.
        assert extra.count("✕") == 1
        # "unlink" survives only inside the click-action tag
        # (app.unlink_viewed_goal), never as the rendered label.
        assert "[red]unlink" not in extra
        # Fire the unlink header link.
        app.action_unlink_viewed_goal()
        await pilot.pause()
        assert task.goal_id is None
        extra = str(app.query_one("#task-status-extra", Static).content)
        assert "+ assign" in extra
        assert "unlink" not in extra


# -- the unified GoalEditScreen (create mode: the dialog itself) ------------------


def _find_goal(app: DrCodeApp, title: str):
    return next(g for g in app.manager.goals.goals.values() if g.title == title)


async def test_goal_create_dialog_links_viewed_task(app: DrCodeApp) -> None:
    async with app.run_test() as pilot:
        await _started(app, pilot)
        task = app.manager.create("migrate", "x", kind=TaskKind.RESEARCH)
        app.view_task(task.id)
        app.open_new_goal_dialog(link_task_id=task.id)
        # The dialog push is an async round-trip — poll instead of
        # asserting after a bare pause().
        await wait_until(
            lambda: _screen_ready(app, GoalEditScreen, "#goal-edit-dialog"),
            pilot,
            what="GoalEditScreen pushed",
        )
        screen = app.screen
        assert isinstance(screen, GoalEditScreen)
        # The link checkbox exists over an open task and is pre-enabled.
        checkbox = screen.query_one("#goal-link-task", Checkbox)
        assert checkbox.value is True
        screen.query_one("#goal-title", Input).value = "Async core"
        screen.query_one("#goal-edit-desc", TextArea).text = "short"
        screen.query_one("#goal-edit-notes", TextArea).text = "n1"
        screen._save()
        await pilot.pause()
        goal = _find_goal(app, "Async core")
        assert task.goal_id == goal.id
        assert goal.description == "short"
        assert goal.notes == "n1"
        assert goal.type.value == "idea"  # the create-mode default


async def test_goal_create_dialog_link_can_be_declined(app: DrCodeApp) -> None:
    async with app.run_test() as pilot:
        await _started(app, pilot)
        task = app.manager.create("migrate", "x", kind=TaskKind.RESEARCH)
        app.view_task(task.id)
        app.open_new_goal_dialog(link_task_id=task.id)
        # The dialog push is an async round-trip — poll instead of
        # asserting after a bare pause().
        await wait_until(
            lambda: _screen_ready(app, GoalEditScreen, "#goal-edit-dialog"),
            pilot,
            what="GoalEditScreen pushed",
        )
        screen = app.screen
        assert isinstance(screen, GoalEditScreen)
        screen.query_one("#goal-link-task", Checkbox).value = False
        screen.query_one("#goal-title", Input).value = "Loose goal"
        screen._save()
        await pilot.pause()
        assert _find_goal(app, "Loose goal") is not None
        assert task.goal_id is None
        # The plain Ctrl+Y path carries no task id: no checkbox at all.
        app.action_new_goal()
        await wait_until(
            lambda: _screen_ready(app, GoalEditScreen, "#goal-edit-dialog"),
            pilot,
            what="GoalEditScreen pushed",
        )
        screen = app.screen
        assert isinstance(screen, GoalEditScreen)
        assert not screen.query("#goal-link-task")
        screen.action_cancel()
        await pilot.pause()


async def test_goal_create_dialog_requires_title(app: DrCodeApp) -> None:
    async with app.run_test() as pilot:
        await _started(app, pilot)
        app.action_new_goal()
        await wait_until(
            lambda: _screen_ready(app, GoalEditScreen, "#goal-edit-dialog"),
            pilot,
            what="GoalEditScreen pushed",
        )
        screen = app.screen
        assert isinstance(screen, GoalEditScreen)
        screen._save()
        await pilot.pause()
        # Still open: the empty title was rejected with the error line.
        assert isinstance(app.screen, GoalEditScreen)
        assert "required" in str(screen.query_one("#goal-error", Static).content)
        screen.action_cancel()


async def test_ctrl_y_opens_goal_capture_from_focused_editors(app: DrCodeApp) -> None:
    """Ctrl+Y must open the goal-capture dialog while a TextArea editor
    holds focus: the stock TextArea owns ctrl+y (Redo) and stops
    unhandled keys before the app-level binding, so NewTaskInput and
    ChatInput re-declare it on the `app` namespace (the new-task editor
    is the default focus at startup — the global binding was dead
    there)."""
    async with app.run_test() as pilot:
        await _started(app, pilot)
        editor = app.query_one("#nt-input", NewTaskInput)
        editor.focus()
        await pilot.pause()
        await pilot.press("ctrl+y")
        # The dialog push is an async round-trip — poll instead of
        # asserting after a bare pause().
        await wait_until(
            lambda: _screen_ready(app, GoalEditScreen, "#goal-edit-dialog"),
            pilot,
            what="GoalEditScreen pushed (ctrl+y)",
        )
        assert isinstance(app.screen, GoalEditScreen)
        app.screen.action_cancel()
        await pilot.pause()
        chat = app.query_one("#chat-input", ChatInput)
        chat.focus()
        await pilot.pause()
        await pilot.press("ctrl+y")
        await wait_until(
            lambda: _screen_ready(app, GoalEditScreen, "#goal-edit-dialog"),
            pilot,
            what="GoalEditScreen pushed (ctrl+y)",
        )
        assert isinstance(app.screen, GoalEditScreen)


async def test_goal_screen_subgoal_capture(app: DrCodeApp) -> None:
    async with app.run_test() as pilot:
        await _started(app, pilot)
        parent = app.manager.goals.create("Release 1.0")
        screen = _open_screen(app)
        # The first render rides call_after_refresh — wait for the
        # cursor so the new goal is captured under it (under load a
        # single pause() can race the frame).
        await wait_until(
            lambda: _tree_cursor_landed(screen),
            pilot,
            what="goal tree cursor",
        )
        screen.action_new_goal()
        await wait_until(
            lambda: _screen_ready(app, GoalEditScreen, "#goal-edit-dialog"),
            pilot,
            what="GoalEditScreen pushed",
        )
        dialog = app.screen
        assert isinstance(dialog, GoalEditScreen)
        dialog.query_one("#goal-title", Input).value = "Async core"
        dialog._save()

        def child_saved() -> bool:
            child = next(
                (
                    g
                    for g in app.manager.goals.goals.values()
                    if g.title == "Async core"
                ),
                None,
            )
            return child is not None and child.parent_id == parent.id

        # The save dismisses the dialog and the goal is created in the
        # dismiss callback — an async round-trip a bare pause() can
        # lose; poll for the reparent instead.
        await wait_until(child_saved, pilot, what="sub-goal saved under its parent")
        child = _find_goal(app, "Async core")
        assert child.parent_id == parent.id


# -- the dialog fits the terminal (regression: clipped buttons) --------------------


async def test_goal_create_dialog_buttons_visible_on_small_terminal(
    app: DrCodeApp,
) -> None:
    """Regression: the unified create dialog grew taller than its
    max-height 90% and the plain container clipped the bottom — the
    buttons row and the hint vanished. The field area scrolls instead;
    the buttons and the hint must stay fully on screen even at ~30 rows."""
    async with app.run_test(size=(100, 30)) as pilot:
        await _started(app, pilot)
        app.action_new_goal()
        # The dialog push is an async round-trip — poll instead of
        # asserting after bare pauses.
        await wait_until(
            lambda: _screen_ready(app, GoalEditScreen, "#goal-edit-dialog"),
            pilot,
            what="GoalEditScreen pushed",
        )
        screen = app.screen
        assert isinstance(screen, GoalEditScreen)
        dialog = screen.query_one("#goal-edit-dialog").region
        fields = screen.query_one("#goal-edit-fields").region
        buttons = screen.query_one("#goal-edit-buttons").region
        hint = screen.query_one("#goal-edit-hint").region
        # Everything fits the terminal and the dialog's own bottom edge.
        assert buttons.y + buttons.height <= 30
        assert hint.y + hint.height <= 30
        assert buttons.y + buttons.height <= dialog.y + dialog.height
        assert hint.y + hint.height <= dialog.y + dialog.height
        # The field area is the squeezed, scrollable middle.
        assert fields.y + fields.height <= buttons.y
        # Saving still works from the clipped-away-but-visible controls.
        screen.query_one("#goal-title", Input).value = "Fits"
        screen._save()
        await pilot.pause()
        assert _find_goal(app, "Fits") is not None


# -- footer button standard (#mc-btn-col: vertical, right-aligned) ------------------


async def test_goal_edit_footer_buttons_vertical_right(app: DrCodeApp) -> None:
    """The edit dialog's actions follow the #mc-btn-col standard
    (model_setup_app): the buttons stack in a vertical column at the
    footer's right edge — Cancel above the primary Save/Create goal,
    one blank line between them, the primary button's bottom flush with
    the dialog's bottom edge, the hint stretching on the left."""
    async with app.run_test(size=(100, 40)) as pilot:
        await _started(app, pilot)
        app.action_new_goal()
        await wait_until(
            lambda: _screen_ready(app, GoalEditScreen, "#goal-edit-dialog"),
            pilot,
            what="GoalEditScreen pushed",
        )
        await pilot.pause()
        screen = app.screen
        assert isinstance(screen, GoalEditScreen)
        # The column stacks Cancel UNDER nothing and the primary LAST.
        col = screen.query_one("#goal-edit-btn-col")
        buttons = list(col.query(Button))
        assert [b.id for b in buttons] == ["goal-cancel", "goal-save"]
        dialog = screen.query_one("#goal-edit-dialog").region
        cancel, save = buttons[0].region, buttons[1].region
        # Vertical column with exactly one blank line between the buttons.
        assert cancel.y < save.y
        assert save.y - (cancel.y + cancel.height) == 1
        assert cancel.x == save.x
        # The dialog's content box (thick border 1 + padding 1 2).
        content_right = dialog.x + dialog.width - 3
        content_bottom = dialog.y + dialog.height - 2
        content_left = dialog.x + 3
        # The column hugs the right edge; the primary button's bottom is
        # flush with the dialog's bottom edge.
        assert save.x + save.width == content_right
        assert save.y + save.height == content_bottom
        # The hint occupies the rest of the footer row, on the left.
        hint = screen.query_one("#goal-edit-hint").region
        assert hint.x == content_left
        assert hint.x + hint.width == cancel.x


async def test_goal_panel_save_docked_bottom_right(app: DrCodeApp) -> None:
    """The GoalScreen's Save stays docked at the detail pane's bottom
    edge and is additionally right-aligned within it (same footer
    standard as the GoalEditScreen)."""
    async with app.run_test(size=(100, 40)) as pilot:
        await _started(app, pilot)
        app.manager.goals.create("Release 1.0")
        screen = _open_screen(app)
        await wait_until(lambda: _tree_cursor_landed(screen), pilot, what="tree rows")
        await pilot.pause()
        save = screen.query_one("#goal-detail-save", Button)
        row = screen.query_one("#goal-detail-save-row")
        pane = screen.query_one("#goal-detail-pane").region
        s, r = save.region, row.region
        # Docked flush with the pane's bottom edge (pane padding 0 1 0 1).
        assert s.y + s.height == pane.y + pane.height
        # Right-aligned: button and its row end at the pane's content edge.
        assert r.x + r.width == pane.x + pane.width - 1
        assert s.x + s.width == pane.x + pane.width - 1
        assert s.x > pane.x


# -- GoalStore ordering (the GoalScreen's Ctrl+Up/Down and M) ---------------------


def test_goal_move_swaps_sibling_order(project_root: Path) -> None:
    from drcode.task_manager import TaskManager

    manager = TaskManager(project_root)
    a = manager.goals.create("a")
    b = manager.goals.create("b")
    c = manager.goals.create("c")
    manager.goals.move(b.id, up=True)
    assert [g.id for g in manager.goals.top_level()] == [b.id, a.id, c.id]
    manager.goals.move(a.id, up=False)
    assert [g.id for g in manager.goals.top_level()] == [b.id, c.id, a.id]
    # Moving past the end is a no-op.
    manager.goals.move(a.id, up=False)
    assert [g.id for g in manager.goals.top_level()] == [b.id, c.id, a.id]


def test_goal_reparent_validates_and_orders(project_root: Path) -> None:
    from drcode.task_manager import TaskManager

    manager = TaskManager(project_root)
    a = manager.goals.create("a")
    b = manager.goals.create("b")
    child = manager.goals.create("child", parent_id=a.id)
    # Moving under an existing parent re-stamps the order at the end of
    # the new sibling group.
    manager.goals.reparent(child.id, b.id)
    assert child.parent_id == b.id
    assert [g.id for g in manager.goals.display_children(b.id)] == [child.id]
    # A goal cannot move under its own descendant (tree, not cycle).
    manager.goals.reparent(b.id, a.id)
    with pytest.raises(ValueError):
        manager.goals.reparent(a.id, b.id)
    with pytest.raises(ValueError):
        manager.goals.reparent(child.id, "nope1234")
    # Make top-level works.
    manager.goals.reparent(child.id, None)
    assert child.parent_id is None


async def test_goal_assign_picker_keyboard_and_click(app: DrCodeApp) -> None:
    """Regression: the Ctrl+L goal picker was keyboard-dead — the filter
    input kept the focus and the arrows moved nothing (no cursor ever
    appeared) — and a click on a row bubbled ListView.Selected up to the
    app's on_list_view_selected, which routes goal_id rows to the
    full-screen GoalScreen (the picker assigned the goal correctly but
    popped the roadmap view open on top)."""
    async with app.run_test() as pilot:
        await _started(app, pilot)
        first = app.manager.goals.create("First goal")
        second = app.manager.goals.create("Second goal")

        app.action_new_task()
        await pilot.pause()
        app.action_assign_new_task_goal()
        # The picker push is an async round-trip — poll instead of
        # asserting after a bare pause().
        await wait_until(
            lambda: _screen_ready(app, GoalAssignPicker, "#goal-assign-list"),
            pilot,
            what="GoalAssignPicker pushed",
        )
        picker = app.screen
        assert isinstance(picker, GoalAssignPicker)
        listing = picker.query_one("#goal-assign-list", ListView)
        ids = [i.goal_id for i in listing.children if isinstance(i, TaskItem)]
        assert ids == [first.id, second.id]

        # Arrows move the list cursor while the filter input keeps the
        # focus (typing must keep landing there). The index starts None
        # — no highlight at all, which is why the cursor "never
        # appeared" — the first down highlights row 0.
        goal_input = picker.query_one("#goal-assign-input", Input)
        assert picker.focused is goal_input
        assert listing.index is None
        await pilot.press("down")
        await pilot.pause()
        assert listing.index == 0
        assert picker.focused is goal_input
        await pilot.press("down")
        await pilot.pause()
        assert listing.index == 1
        await pilot.press("up")
        await pilot.pause()
        assert listing.index == 0

        # Enter in the filter picks the highlighted row.
        await pilot.press("down")
        await pilot.press("down")
        await pilot.press("enter")
        # The selection rides an async round-trip — poll instead of
        # asserting after a bare pause().
        await wait_until(
            lambda: app._new_task_goal_id == second.id,
            pilot,
            what="goal link preset from the picker",
        )
        assert app._new_task_goal_id == second.id

        # A fresh picker: clicking a row assigns it WITHOUT opening the
        # full-screen GoalScreen.
        app._new_task_goal_id = None
        app.query_one("#nt-goal", Static).update("")
        app.action_assign_new_task_goal()
        await wait_until(
            lambda: _screen_ready(app, GoalAssignPicker, "#goal-assign-list"),
            pilot,
            what="GoalAssignPicker pushed",
        )
        picker = app.screen
        assert isinstance(picker, GoalAssignPicker)
        listing = picker.query_one("#goal-assign-list", ListView)
        row = listing.children[1]
        assert isinstance(row, TaskItem)
        await pilot.click(row)
        await wait_until(
            lambda: app._new_task_goal_id == second.id,
            pilot,
            what="goal link preset from the picker click",
        )
        assert app._new_task_goal_id == second.id
        assert not any(isinstance(s, GoalScreen) for s in app.screen_stack)


@pytest.mark.parametrize("title", ["[DEBUG] x", "foo[1]", "[", "bar\\", "[1] a\\"])
def test_literal_survives_textual_markup(title: str) -> None:
    """rich's escape() leaves `[1]` / `[DEBUG]` / a trailing `[` raw and the
    Textual parser then orphans the structural `[/]`; `literal` is the full
    escape every TUI view uses for dynamic text."""
    from textual.content import Content

    from drcode.tui._markup_safe import literal

    content = Content.from_markup(f"[bold]{literal(title)}[/] [dim]tail[/]")
    assert content.plain.startswith(title.replace("\\\\", "\\"))


async def test_goal_screen_rows_with_bracket_titles(app: DrCodeApp) -> None:
    """Goal and linked-task titles with raw brackets render in the goal tree
    without a MarkupError and show the title text verbatim."""
    from textual.content import Content

    async with app.run_test() as pilot:
        await _started(app, pilot)
        titles = ["[DEBUG] crash", "foo[1]", "["]
        goal = app.manager.goals.create(titles[0])
        app.manager.create(titles[1], "x", goal_id=goal.id)
        app.manager.create(titles[2], "x", goal_id=goal.id)
        screen = _open_screen(app)
        await pilot.pause()
        listing = screen.query_one("#goal-tree", ListView)
        await wait_until(lambda: len(listing.children) > 0, pilot, what="tree rows")
        listing.index = 0
        await pilot.press("right")
        await pilot.pause()
        await pilot.pause()
        texts = [w.text for w in listing.children if isinstance(w, TaskItem)]
        plains = [Content.from_markup(t).plain for t in texts]
        for title in titles:
            assert any(title in p for p in plains), (title, plains)
