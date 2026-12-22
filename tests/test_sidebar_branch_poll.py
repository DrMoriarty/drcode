"""External git branch switch shows in the sidebar project-info label.

`_poll_git_branch` (the 5 s `.git/HEAD` poll) re-renders the
`~/pr/drcode:branch` line only when the parsed branch changed since the
previous poll: a branch switched OUTSIDE the session (terminal / IDE)
appears within one interval, no change means no redraw at all, and a
missing `.git` degrades to the branch-less label instead of killing
the poller.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from drcode.tui.app import DrCodeApp
from tests.conftest import _git


@pytest.fixture
def git_app(git_root: Path) -> DrCodeApp:
    """The TUI app on a real one-commit git repository."""
    return DrCodeApp(git_root)


def _label(app: DrCodeApp) -> str:
    """Plain text currently painted into the project-info widget."""
    return str(app.project_info.render())


def _current_branch(root: Path) -> str:
    out = subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    return out.stdout.strip()


# -- _git_branch parsing (no live app needed) ----------------------------------


def test_git_branch_reads_head(git_app: DrCodeApp, git_root: Path) -> None:
    _git(git_root, "switch", "-c", "feature")
    assert git_app._git_branch() == "feature"
    _git(git_root, "switch", "-")
    assert git_app._git_branch() == _current_branch(git_root)


def test_git_branch_without_repo(app: DrCodeApp) -> None:
    """No `.git` at all — None, not an exception."""
    assert app._git_branch() is None


def test_git_branch_detached_head(git_app: DrCodeApp, git_root: Path) -> None:
    _git(git_root, "switch", "--detach", "HEAD")
    sha = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=git_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert git_app._git_branch() == sha[:7]


def test_git_branch_worktree_dot_git_file(git_root: Path, tmp_path: Path) -> None:
    """A linked worktree has `.git` as a FILE with a gitdir pointer —
    the branch still resolves (the label is per-checkout)."""
    wt = tmp_path / "wt"
    _git(git_root, "worktree", "add", "-b", "wt-branch", str(wt))
    assert DrCodeApp(wt)._git_branch() == "wt-branch"


# -- poll behaviour (live app) --------------------------------------------------


async def test_poll_updates_label_on_external_switch(
    git_app: DrCodeApp, git_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _git(git_root, "switch", "-c", "topic-a")
    async with git_app.run_test() as pilot:
        await pilot.press("escape")  # skip the first-start wizard
        await pilot.pause()
        assert "topic-a" in _label(git_app)

        calls = 0
        original = git_app.refresh_project_info

        def counting() -> None:
            nonlocal calls
            calls += 1
            original()

        monkeypatch.setattr(git_app, "refresh_project_info", counting)

        # No change since the on_mount prime: no redraw at all.
        git_app._poll_git_branch()
        assert calls == 0

        # External `git switch`: the next poll repaints the label.
        _git(git_root, "switch", "-c", "topic-b")
        git_app._poll_git_branch()
        assert calls == 1
        assert "topic-b" in _label(git_app)

        # And back: same one-redraw contract.
        _git(git_root, "switch", "topic-a")
        git_app._poll_git_branch()
        assert calls == 2
        assert "topic-a" in _label(git_app)


async def test_poll_survives_missing_git(app: DrCodeApp) -> None:
    """A project without `.git`: the poll is a no-op, the label stays
    branch-less and the poller never raises."""
    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        assert app._git_branch() is None
        app._poll_git_branch()
        await pilot.pause()
        assert ":" not in _label(app).rstrip()


# -- clickability (the branch-switch dialog entry) --------------------------------


def _click_actions(app: DrCodeApp) -> list[str]:
    """The @click actions carried by the project-info line's styled
    spans (the span-meta technique of test_blocks.py, on Textual's
    Content)."""
    from textual.content import Content

    rendered = app.project_info.render()
    assert isinstance(rendered, Content)
    actions: list[str] = []
    for span in rendered.spans:
        style = span.style
        if isinstance(style, str):
            # The raw markup word ("@click=app.action…") — no color part.
            if "@click=" in style:
                actions.append(style.split("@click=", 1)[1].split()[0])
            continue
        if "@click" in style.meta:
            actions.append(str(style.meta["@click"]))
    return actions


async def test_label_clickable_in_git_repo(git_app: DrCodeApp) -> None:
    async with git_app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        # Textual adds the `action_` prefix itself on dispatch — the
        # link must NOT carry it (`action_action_switch_branch` does
        # not exist, the click would silently no-op).
        assert "app.switch_branch" in _click_actions(git_app)


async def test_label_not_clickable_without_git(app: DrCodeApp) -> None:
    """No `.git` — no branch, no click target (nothing to switch)."""
    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        assert _click_actions(app) == []
