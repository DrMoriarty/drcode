"""Branch-switch dialog: the pre-flight blocking guards and the git
plumbing it drives.

The dialog (`drcode.tui.branch_switch_dialog`) refuses a `git switch` in
the user's checkout when the main tree is dirty or a mid-work task runs
WITHOUT worktree isolation directly in it — both checks are the plain
functions of `drcode.task_env.branch_guard`, tested here on a real tmp
repository with a stub manager (no Textual app needed for the guards;
the label/dialog wiring is covered by test_sidebar_branch_poll and the
headless dialog tests at the bottom).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from drcode.models import Task, TaskStatus
from drcode.settings import ProjectSettings, TaskIsolation
from drcode.task_env import TaskEnvironment
from drcode.task_env.branch_guard import (
    blocking_switch_reason,
    mid_work_in_main_checkout,
    unisolated_mid_work_tasks,
)
from tests.conftest import _git
from tests.network_mocks import wait_until


@pytest.fixture
def git_root(project_root: Path) -> Path:
    """A project root that is a real git repository with one commit. The
    `.gitignore` pre-carries EVERY drcode entry: the app's startup
    `ensure_drcode_gitignored` then finds nothing to append — the tracked
    file stays unmodified and the tree stays clean for the switch tests."""
    _git(project_root, "init", "-q")
    _git(project_root, "config", "user.email", "test@example.com")
    _git(project_root, "config", "user.name", "Test")
    from drcode.gitignore import GITIGNORE_ENTRIES

    (project_root / ".gitignore").write_text("\n".join(GITIGNORE_ENTRIES) + "\n")
    (project_root / "README.md").write_text("hello")
    _git(project_root, "add", "-A")
    _git(project_root, "commit", "-q", "-m", "init")
    return project_root


class _StubManager:
    """The `all_tasks` surface of TaskManager the guard reads."""

    def __init__(self, tasks: list[Task]) -> None:
        self._tasks = tasks

    def all_tasks(self) -> list[Task]:
        return list(self._tasks)


def run_git(root: Path, *args: str) -> tuple[int, str, str]:
    import subprocess

    proc = subprocess.run(
        ["git", *args], cwd=root, capture_output=True, text=True, check=False
    )
    return proc.returncode, proc.stdout, proc.stderr


# -- guard: statuses ---------------------------------------------------------


def test_mid_work_statuses() -> None:
    assert mid_work_in_main_checkout(Task(title="t", status=TaskStatus.ACTIVE))
    assert mid_work_in_main_checkout(Task(title="t", status=TaskStatus.TESTING))
    assert mid_work_in_main_checkout(
        Task(title="t", status=TaskStatus.QUEUED, unfinished=True)
    )
    # A plain queued task never started — nothing lives in the checkout.
    assert not mid_work_in_main_checkout(Task(title="t"))
    assert not mid_work_in_main_checkout(Task(title="t", status=TaskStatus.COMPLETED))


# -- guard: dirty tree -------------------------------------------------------


def test_dirty_checkout_blocks_switch(git_root: Path) -> None:
    env = TaskEnvironment(git_root, ProjectSettings())
    assert not env.main_checkout_dirty()
    assert blocking_switch_reason(env, _StubManager([])) is None

    (git_root / "README.md").write_text("changed\n")
    assert env.main_checkout_dirty()
    reason = blocking_switch_reason(env, _StubManager([]))
    assert reason is not None and "uncommitted" in reason


def test_clean_checkout_switch_allowed(git_root: Path) -> None:
    env = TaskEnvironment(git_root, ProjectSettings())
    (git_root / "untracked.txt").write_text("x")
    # Untracked files do not block a switch — git carries them over.
    assert blocking_switch_reason(env, _StubManager([])) is None


# -- guard: unisolated mid-work tasks ----------------------------------------


def test_active_task_without_isolation_blocks_switch(git_root: Path) -> None:
    # isolation off (the default settings): the active task edits the
    # shared checkout directly.
    env = TaskEnvironment(git_root, ProjectSettings())
    task = Task(title="t", status=TaskStatus.ACTIVE)
    reason = blocking_switch_reason(env, _StubManager([task]))
    assert reason is not None and f"#{task.id}" in reason
    assert unisolated_mid_work_tasks(env, _StubManager([task])) == [task]


def test_active_task_with_isolation_allows_switch(git_root: Path) -> None:
    env = TaskEnvironment(
        git_root, ProjectSettings(task_isolation=TaskIsolation.WORKTREE)
    )
    task = Task(title="t", status=TaskStatus.ACTIVE)
    # Isolated task works in its own worktree — the main checkout may move.
    assert blocking_switch_reason(env, _StubManager([task])) is None


def test_isolation_pin_honored(git_root: Path) -> None:
    """A task pinned to its worktree keeps it even with the setting off
    (active_for contract) — the guard judges by the pin, not the moment."""
    env = TaskEnvironment(git_root, ProjectSettings())
    pinned = Task(title="t", status=TaskStatus.TESTING, isolation_pinned=True)
    assert blocking_switch_reason(env, _StubManager([pinned])) is None
    # Pinned to the shared tree (started before isolation was on) — blocked.
    shared = Task(title="u", status=TaskStatus.TESTING, isolation_pinned=False)
    reason = blocking_switch_reason(env, _StubManager([shared]))
    assert reason is not None and f"#{shared.id}" in reason


def test_completed_tasks_never_block(git_root: Path) -> None:
    env = TaskEnvironment(git_root, ProjectSettings())
    done = Task(title="t", status=TaskStatus.COMPLETED)
    held = Task(title="u", status=TaskStatus.HOLD)
    assert blocking_switch_reason(env, _StubManager([done, held])) is None


def test_isolation_block_wins_over_dirty(git_root: Path) -> None:
    env = TaskEnvironment(git_root, ProjectSettings())
    (git_root / "README.md").write_text("dirty\n")
    task = Task(title="t", status=TaskStatus.ACTIVE)
    reason = blocking_switch_reason(env, _StubManager([task]))
    assert reason is not None and f"#{task.id}" in reason


# -- git plumbing: switch / switch -c -----------------------------------------


def test_switch_branch_to_existing(git_root: Path) -> None:
    env = TaskEnvironment(git_root, ProjectSettings())
    _git(git_root, "branch", "feature")
    ok, out = env.switch_branch("feature")
    assert ok, out
    assert env.current_branch() == "feature"


def test_switch_branch_create(git_root: Path) -> None:
    env = TaskEnvironment(git_root, ProjectSettings())
    ok, out = env.switch_branch("fresh", create=True)
    assert ok, out
    assert env.current_branch() == "fresh"
    # `switch -c` really created the branch, not just moved HEAD.
    code, _, _ = run_git(git_root, "rev-parse", "--verify", "--quiet", "fresh")
    assert code == 0


def test_switch_branch_failure_returns_output(git_root: Path) -> None:
    env = TaskEnvironment(git_root, ProjectSettings())
    ok, out = env.switch_branch("no-such-branch")
    assert not ok
    assert "no-such-branch" in out
    assert env.current_branch() != "no-such-branch"


# -- headless dialog wiring -----------------------------------------------------


@pytest.fixture
def git_app(git_root: Path):
    from drcode.tui.app import DrCodeApp

    return DrCodeApp(git_root)


async def _open_dialog(git_app, pilot):  # type: ignore[no-untyped-def]
    from drcode.tui.branch_switch_dialog import BranchSwitchDialog

    git_app.push_screen(BranchSwitchDialog(), git_app._branch_switched)
    await pilot.pause()
    screen = git_app.screen
    assert isinstance(screen, BranchSwitchDialog)
    return screen


async def _wait_branches_loaded(screen, pilot):  # type: ignore[no-untyped-def]
    from textual.widgets import RadioButton, RadioSet

    radio_set = screen.query_one("#bs-branches", RadioSet)
    await wait_until(
        lambda: len(list(radio_set.query(RadioButton))) > 0,
        pilot=pilot,
        what="branch options loaded",
    )
    return radio_set


def _select_branch(radio_set, name: str) -> None:  # type: ignore[no-untyped-def]
    from textual.widgets import RadioButton

    for button in radio_set.query(RadioButton):
        if str(button.label) == name:
            button.value = True
            return
    raise AssertionError(f"branch {name} not offered")


async def test_dialog_switches_branch(git_app, git_root) -> None:  # type: ignore[no-untyped-def]
    from textual.widgets import Button

    from drcode.tui.branch_switch_dialog import BranchSwitchDialog

    _git(git_root, "branch", "feature")
    async with git_app.run_test() as pilot:
        await pilot.press("escape")  # skip the first-start wizard
        await pilot.pause()
        screen = await _open_dialog(git_app, pilot)
        radio_set = await _wait_branches_loaded(screen, pilot)
        _select_branch(radio_set, "feature")
        await pilot.pause()
        screen.query_one("#bs-switch", Button).press()
        await wait_until(
            lambda: not isinstance(git_app.screen, BranchSwitchDialog),
            pilot=pilot,
            what="dialog dismissed after the switch",
        )
        assert git_app._git_branch() == "feature"
        # The label repaints via the dialog callback, not on the next 5 s
        # poll tick — under parallel load the repaint callback's message
        # may still be in flight at this point, so wait for it.
        await wait_until(
            lambda: "feature" in str(git_app.project_info.render().plain),
            pilot=pilot,
            what="label repainted after switch",
        )


async def test_dialog_blocks_on_dirty_tree(git_app, git_root) -> None:  # type: ignore[no-untyped-def]
    from textual.widgets import Button, Static

    from drcode.tui.branch_switch_dialog import BranchSwitchDialog

    _git(git_root, "branch", "feature")
    (git_root / "README.md").write_text("dirty\n")
    async with git_app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        screen = await _open_dialog(git_app, pilot)
        radio_set = await _wait_branches_loaded(screen, pilot)
        _select_branch(radio_set, "feature")
        await pilot.pause()
        screen.query_one("#bs-switch", Button).press()
        await pilot.pause()
        # The dialog STAYS open, shows the reason inline, and the branch
        # did not change.
        assert isinstance(screen, BranchSwitchDialog) and screen.is_mounted
        status = screen.query_one("#bs-status", Static)
        assert "uncommitted" in str(status.render())
        assert git_app._git_branch() != "feature"


async def test_dialog_cancel_changes_nothing(git_app, git_root) -> None:  # type: ignore[no-untyped-def]
    from drcode.tui.branch_switch_dialog import BranchSwitchDialog

    _git(git_root, "branch", "feature")
    before = git_app._git_branch()
    async with git_app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        screen = await _open_dialog(git_app, pilot)
        await _wait_branches_loaded(screen, pilot)
        await pilot.press("escape")
        await pilot.pause()
        assert not isinstance(git_app.screen, BranchSwitchDialog)
        assert git_app._git_branch() == before


async def test_label_click_opens_dialog(git_app, git_root) -> None:  # type: ignore[no-untyped-def]
    from drcode.tui.branch_switch_dialog import BranchSwitchDialog

    async with git_app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        git_app.action_switch_branch()
        await pilot.pause()
        assert isinstance(git_app.screen, BranchSwitchDialog)
        await pilot.press("escape")
        await pilot.pause()
        assert not isinstance(git_app.screen, BranchSwitchDialog)


async def test_rendered_click_link_dispatches(git_app, git_root) -> None:  # type: ignore[no-untyped-def]
    """The rendered project-info label carries an `@click` link, and that
    link's action must be a real dispatch target: Textual adds the
    `action_` prefix itself, so a link written as `app.action_switch_branch`
    looks for `action_action_switch_branch`, finds nothing and the click
    silently no-ops. Read the action out of the rendered span meta and run
    it exactly the way Textual dispatches a link click."""
    from textual.content import Content

    from drcode.tui.branch_switch_dialog import BranchSwitchDialog

    async with git_app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        rendered = git_app.project_info.render()
        assert isinstance(rendered, Content)
        clicks: list[str] = []
        for span in rendered.spans:
            style = span.style
            if isinstance(style, str):
                # Raw markup word (`@click=app.…`) — no color part yet.
                if "@click=" in style:
                    clicks.append(style.split("@click=", 1)[1].split()[0])
                continue
            if "@click" in style.meta:
                clicks.append(str(style.meta["@click"]))
        assert clicks, "the project-info label renders no @click link"
        assert await git_app.run_action(clicks[0]) is True
        await pilot.pause()
        assert isinstance(git_app.screen, BranchSwitchDialog)
