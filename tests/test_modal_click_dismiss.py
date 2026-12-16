"""Click-outside-to-dismiss for the pure pickers / confirmations / viewers
(``tui.modal_click.DismissOnClickMixin``).

Every screen is hosted by a bare Textual app: a click on the dimmed
background (outside the centered root container) must dismiss with the same
result ESC gives; a click inside the dialog must not. The unmerged list is
additionally held shut by its busy gate."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from textual.app import App
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widget import Widget
from textual.widgets import Button

from drcode.models import Goal, Task
from drcode.tui.agents_dialog import AgentsMdDialog
from drcode.tui.confirm_dialog import ConfirmDialog
from drcode.tui.ctx_dialog import ContextDialog
from drcode.tui.deps_picker import DependencyPicker
from drcode.tui.goal_screen import GoalAssignPicker, GoalParentPicker
from drcode.tui.merge.check_details import CheckDetailsScreen
from drcode.tui.search_dialog import SearchDialog
from drcode.tui.stats_dialog import StatsDialog
from drcode.tui.unmerged_screen import UnmergedListScreen, _Entry
from drcode.usage_store import UsageStore
from tests.network_mocks import wait_until


class _StubUnmerged(UnmergedListScreen):
    """One fixed row: an empty list would make the screen close itself."""

    def _collect_entries(self, task_ids: list[str]) -> list[_Entry]:
        return [_Entry("t1", "title", "drcode/t1", "ff", "main")]


class _Host(App[None]):
    def __init__(self, make: Callable[[], ModalScreen[Any]]) -> None:
        super().__init__()
        self._make = make
        self.results: list[Any] = []
        self.screen_ref: ModalScreen[Any] | None = None

    def on_mount(self) -> None:
        self.screen_ref = self._make()
        self.push_screen(self.screen_ref, self.results.append)


def _factories(tmp_path: Path) -> dict[str, tuple[Callable[[], Any], Any]]:
    from pydantic_ai.usage import RunUsage

    from drcode.merge_resolver import CheckResult

    goal = Goal(title="g")
    task = Task(title="t")
    other = Task(title="other")
    return {
        "confirm": (lambda: ConfirmDialog("Title", "Body"), False),
        "agents_md": (lambda: AgentsMdDialog(), False),
        "context": (lambda: ContextDialog([], RunUsage(), 0), None),
        "check_details": (
            lambda: CheckDetailsScreen([CheckResult(name="ruff", ok=True)]),
            None,
        ),
        "stats": (
            lambda: StatsDialog(tmp_path, UsageStore(path=tmp_path / "usage.json")),
            None,
        ),
        "unmerged": (lambda: _StubUnmerged(["t1"]), None),
        "deps": (lambda: DependencyPicker(task, [other]), None),
        "goal_parent": (lambda: GoalParentPicker(goal, []), None),
        "goal_assign": (lambda: GoalAssignPicker([]), None),
        "search": (lambda: SearchDialog(tmp_path), None),
    }


_NAMES = [
    "confirm",
    "agents_md",
    "context",
    "check_details",
    "stats",
    "unmerged",
    "deps",
    "goal_parent",
    "goal_assign",
    "search",
]


def _root(host: _Host) -> Widget:
    screen = host.screen_ref
    assert screen is not None
    return screen.children[0]


@pytest.mark.parametrize("name", _NAMES)
async def test_click_outside_dismisses_like_escape(name: str, tmp_path: Path) -> None:
    make, expected = _factories(tmp_path)[name]
    host = _Host(make)
    async with host.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        assert host.screen is host.screen_ref
        region = _root(host).region
        assert region.x > 0 and region.y > 0, "root must be centered"
        await pilot.click(offset=(0, 0))
        await wait_until(lambda: bool(host.results), pilot, what=f"{name} dismiss")
        assert host.results == [expected]


@pytest.mark.parametrize("name", _NAMES)
async def test_click_inside_does_not_dismiss(name: str, tmp_path: Path) -> None:
    make, _ = _factories(tmp_path)[name]
    host = _Host(make)
    async with host.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        region = _root(host).region
        # The border's top-left cell is part of the root, not a button.
        await pilot.click(offset=(region.x, region.y))
        await pilot.pause()
        assert host.results == []
        assert host.screen is host.screen_ref


async def test_confirm_footer_is_right_aligned_column_with_no_focused() -> None:
    """The confirm footer follows the #mc-btn-col standard: a vertical
    right-aligned column, Yes lowest — but the DEFAULT focus stays on the
    safe "No" button, so a stray Enter cannot confirm."""
    from textual.containers import Vertical
    from textual.widgets import Button

    host = _Host(lambda: ConfirmDialog("Title", "Body"))
    async with host.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = host.screen_ref
        assert isinstance(screen, ConfirmDialog)
        col = screen.query_one("#cf-buttons", Vertical)
        assert isinstance(col, Vertical)
        # Vertical stacking: No above, Yes below, one blank line apart.
        no_btn = screen.query_one("#cf-no", Button)
        yes_btn = screen.query_one("#cf-yes", Button)
        assert no_btn.region.y < yes_btn.region.y
        assert yes_btn.region.y - no_btn.region.y - no_btn.region.height == 1
        # The column hugs the dialog's right edge: same content right edge
        # as the body text above (same content area of the dialog).
        body = screen.query_one("#cf-body", Widget)
        assert col.region.right == body.region.right
        # Yes pressed to the bottom: only the dialog's 1-row bottom padding
        # plus the border sit below the column (dialog height is auto, so
        # the column defines the bottom edge).
        root = _root(host)
        assert col.region.bottom == root.region.bottom - 1 - 1
        # Focus semantics unchanged: No holds the default focus.
        assert screen.focused is no_btn


async def test_agents_md_footer_vertical_right_aligned() -> None:
    """The AGENTS.md dialog footer follows the #mc-btn-col standard:
    a vertical button column hugging the right edge, "No, not now" on top,
    the primary "Yes, create" at the bottom with one blank row between;
    Enter on the focused button still yields its own result."""
    host = _Host(lambda: AgentsMdDialog())
    async with host.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = host.screen_ref
        assert isinstance(screen, AgentsMdDialog)
        col = screen.query_one("#ag-buttons", Vertical)
        no = screen.query_one("#ag-no", Button)
        yes = screen.query_one("#ag-yes", Button)
        # Vertical stack: "No, not now" above, "Yes, create" below.
        assert list(col.children) == [no, yes]
        assert no.region.y < yes.region.y
        # Exactly one blank row between the two buttons.
        assert yes.region.y - (no.region.y + no.region.height) == 1
        # Both buttons hug the right edge of the dialog content area.
        root = _root(host)
        content_right = root.region.x + root.region.width - 3  # border + padding
        assert no.region.x + no.region.width == content_right
        assert yes.region.x + yes.region.width == content_right
        # "Yes, create" is pressed against the dialog's bottom border.
        assert (
            yes.region.y + yes.region.height == root.region.y + root.region.height - 2
        )
        # Focus/Enter semantics unchanged: Enter on the primary dismisses True.
        yes.focus()
        await pilot.pause()
        await pilot.press("enter")
        await wait_until(lambda: bool(host.results), pilot, what="agents yes enter")
        assert host.results == [True]


async def test_unmerged_busy_gate_blocks_click_dismiss() -> None:
    host = _Host(lambda: _StubUnmerged(["t1"]))
    async with host.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = host.screen_ref
        assert isinstance(screen, UnmergedListScreen)
        screen._busy = True
        await pilot.click(offset=(0, 0))
        await pilot.pause()
        assert host.results == []
        assert host.screen is screen
        screen._busy = False
        await pilot.click(offset=(0, 0))
        await wait_until(lambda: bool(host.results), pilot, what="unmerged dismiss")
        assert host.results == [None]
