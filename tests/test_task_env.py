"""Tests for drcode.task_env: the optional per-task git-worktree isolation.

Lifecycle contract under test: worktree created on activation, preserved
across unfinished/re-queue, removed on cancel/delete, orphans swept at
startup — and the "worktree without a git repo" refusal (the setting is
still saved, the mode stays dormant). Plus the two no-loss rules:

1. a verdict never leaves the task with a dirty tree (`snapshot`);
2. a branch with unmerged commits is never deleted automatically.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from drcode.models import TaskKind, TaskStatus
from drcode.settings import (
    ISOLATION_OPTIONS,
    ProjectSettings,
    ProjectSettingsStore,
    TaskIsolation,
    WorktreeRemoval,
    WorktreeSnapshot,
)
from drcode.task_env import TaskEnvironment, WorktreeUnavailable
from drcode.task_manager import TaskManager

# -- fixtures --------------------------------------------------------------------
from tests.conftest import _git


@pytest.fixture
def git_root(project_root: Path) -> Path:
    """A project root that is a real git repository with one commit."""
    _git(project_root, "init", "-q")
    _git(project_root, "config", "user.email", "test@example.com")
    _git(project_root, "config", "user.name", "Test")
    # drcode's private state is gitignored (as ensure_drcode_gitignored
    # would arrange); the README gives the repo its initial commit.
    (project_root / ".gitignore").write_text(
        ".drcode/tasks/\n.drcode/worktrees/\n.env\n"
    )
    (project_root / "README.md").write_text("hello")
    _git(project_root, "add", "-A")
    _git(project_root, "commit", "-q", "-m", "init")
    return project_root


@pytest.fixture
def isolated_settings() -> ProjectSettings:
    return ProjectSettings(task_isolation=TaskIsolation.WORKTREE)


@pytest.fixture
def env(git_root: Path, isolated_settings: ProjectSettings) -> TaskEnvironment:
    return TaskEnvironment(git_root, isolated_settings)


def branch_exists(root: Path, branch: str) -> bool:
    return (
        subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", branch],
            cwd=root,
            capture_output=True,
            check=False,
        ).returncode
        == 0
    )


def unmerged_count(root: Path, branch: str) -> int:
    """Commits of `branch` not reachable from the main checkout's HEAD
    (the tests' base branch — the repo was committed on it)."""
    out = subprocess.run(
        ["git", "rev-list", "--count", f"HEAD..{branch}"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return int(out)


def last_commit_subject(root: Path, branch: str) -> str:
    return subprocess.run(
        ["git", "log", "-1", "--format=%s", branch],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


# -- setting persistence ----------------------------------------------------------


def test_isolation_off_by_default() -> None:
    assert ProjectSettings().task_isolation is TaskIsolation.OFF


def test_isolation_roundtrip(project_root: Path) -> None:
    store = ProjectSettingsStore(project_root)
    store.save(ProjectSettings(task_isolation=TaskIsolation.WORKTREE))
    assert store.load().task_isolation is TaskIsolation.WORKTREE


def test_isolation_values_stable() -> None:
    # Persisted in settings.json — must not change silently.
    assert TaskIsolation.OFF.value == "off"
    assert TaskIsolation.WORKTREE.value == "worktree"
    assert ISOLATION_OPTIONS == (TaskIsolation.OFF, TaskIsolation.WORKTREE)


# -- enabling without git: saved, but dormant -------------------------------------


def test_enabled_without_git_stays_dormant(
    project_root: Path, isolated_settings: ProjectSettings
) -> None:
    env = TaskEnvironment(project_root, isolated_settings)
    # The user's choice is kept (the app warns at startup instead of
    # silently rewriting it), but nothing is isolated without a repo.
    assert env.enabled
    assert not env.available
    assert not env.active
    root, note = env.ensure_root("t1")
    assert root == project_root
    assert note
    assert not (project_root / ".drcode" / "worktrees" / "t1").exists()


# -- isolation off: no worktree, even in a git repo ----------------------------------


def test_isolation_off_never_creates_or_reuses_worktree(git_root: Path) -> None:
    """Default (off) in a git repo: every activation returns the project
    root — the worktree path is neither created nor silently reused as the
    task's root when a leftover worktree exists."""
    env = TaskEnvironment(git_root, ProjectSettings())
    assert not env.enabled
    assert env.available  # a repo, but the setting says off
    root, note = env.ensure_root("t1")
    assert root == git_root
    assert note == ""
    assert not (git_root / ".drcode" / "worktrees" / "t1").exists()
    assert not branch_exists(git_root, "drcode/t1")
    # A worktree left over from a session where the setting was on stays
    # out of the way: the task keeps working in the project directory.
    leftover = git_root / ".drcode" / "worktrees" / "t1"
    leftover.mkdir(parents=True)
    (leftover / "README.md").write_text("stale")
    root2, _ = env.ensure_root("t1")
    assert root2 == git_root
    assert (git_root / "README.md").read_text() == "hello"


# -- creation and reuse -------------------------------------------------------------


def test_worktree_created_on_activation(env: TaskEnvironment, git_root: Path) -> None:
    root, note = env.ensure_root("t1")
    assert note == ""
    wt = git_root / ".drcode" / "worktrees" / "t1"
    assert root == wt
    assert wt.is_dir()
    assert (wt / "README.md").is_file()  # checked out from HEAD
    assert branch_exists(git_root, "drcode/t1")
    # The main tree stays clean: worktrees are ignored, nothing else moved.
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=git_root,
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    assert status.strip() == ""


def test_worktree_reused_not_recreated(env: TaskEnvironment, git_root: Path) -> None:
    root, _ = env.ensure_root("t1")
    (root / "README.md").write_text("changed in the worktree")
    root2, _ = env.ensure_root("t1")
    assert root2 == root
    assert (root2 / "README.md").read_text() == "changed in the worktree"


def test_husk_directory_is_cleaned_before_add(
    env: TaskEnvironment, git_root: Path
) -> None:
    """A directory that is no longer a registered worktree and holds only
    stale ignored files must not be reused as the task's root: it is cleared
    and the worktree is checked out properly."""
    wt = git_root / ".drcode" / "worktrees" / "t1"
    (wt / "dist-desktop").mkdir(parents=True)
    (wt / "dist-desktop" / "old.bin").write_text("stale")
    (wt / ".env").write_text("OLD=1")
    root, _ = env.ensure_root("t1")
    assert root == wt
    assert (wt / "README.md").is_file()
    assert not (wt / "dist-desktop").exists()
    assert not (wt / ".env").exists()
    assert (wt / ".git").exists()


def test_unfinished_task_keeps_its_worktree(
    env: TaskEnvironment, manager: TaskManager
) -> None:
    """The point of the feature: a re-queued (unfinished) task keeps its
    snapshot; the worktree survives until the task is finished for good."""
    task = manager.create("t", "do it")
    root, _ = env.ensure_root(task.id)
    (root / "uncommitted.txt").write_text("work in progress")
    # Simulate the pipeline's interrupt path: unfinished + back to queue.
    task.unfinished = True
    task.status = TaskStatus.QUEUED
    manager.storage.save(task)
    # Next activation — same task: its own dirty tree comes back.
    root2, _ = env.ensure_root(task.id)
    assert root2 == root
    assert (root2 / "uncommitted.txt").is_file()


def test_next_task_gets_clean_tree(env: TaskEnvironment, manager: TaskManager) -> None:
    dirty = manager.create("dirty", "x")
    root, _ = env.ensure_root(dirty.id)
    (root / "README.md").write_text("half-done work")
    fresh = manager.create("fresh", "y")
    root2, _ = env.ensure_root(fresh.id)
    assert root2 != root
    assert (root2 / "README.md").read_text() == "hello"


# -- untracked/ignored files ---------------------------------------------------------


def test_ignored_files_copied_into_worktree(
    env: TaskEnvironment, git_root: Path
) -> None:
    (git_root / ".env").write_text("SECRET=1")
    root, _ = env.ensure_root("t1")
    assert (root / ".env").read_text() == "SECRET=1"


def test_copy_survives_source_vanishing_after_enumeration(
    env: TaskEnvironment, git_root: Path, tmp_path: Path
) -> None:
    """A file listed by the enumeration pass but gone by its copy turn is
    skipped; the rest is still seeded and no "stopped early" note appears."""
    (git_root / "a.txt").write_text("a")
    (git_root / "b.txt").write_text("b")
    (git_root / "c.txt").write_text("c")
    files = env._collect_untracked()
    (git_root / "b.txt").unlink()
    wt = tmp_path / "wt"
    wt.mkdir()
    env._collect_untracked = lambda: files  # type: ignore[method-assign]
    note = env._copy_untracked_files(wt)
    assert "stopped early" not in note
    assert (wt / "a.txt").read_text() == "a"
    assert (wt / "c.txt").read_text() == "c"
    assert not (wt / "b.txt").exists()


def test_copy_skips_dependency_dirs(env: TaskEnvironment, git_root: Path) -> None:
    heavy = git_root / "node_modules" / "pkg"
    heavy.mkdir(parents=True)
    (heavy / "lib.js").write_text("x")
    root, _ = env.ensure_root("t1")
    assert not (root / "node_modules").exists()


def test_copy_skips_nested_cache_dirs_at_any_depth(
    env: TaskEnvironment, git_root: Path
) -> None:
    """The skip filter matches ANY path component, not just the first:
    a nested __pycache__ (first component is src/), a node_modules buried
    in another tool's state directory and a bare .pyc must not reach the
    fresh worktree — while the plain untracked file next to them does."""
    (git_root / "src" / "pkg" / "__pycache__").mkdir(parents=True)
    (git_root / "src" / "pkg" / "__pycache__" / "mod.cpython-312.pyc").write_text("b")
    (git_root / "src" / "top.pyc").write_text("b")
    (git_root / "src" / "real.py").write_text("real code")
    buried = git_root / ".toolstate" / "node_modules" / "dep"
    buried.mkdir(parents=True)
    (buried / "lib.js").write_text("x")
    root, _ = env.ensure_root("t1")
    assert (root / "src" / "real.py").read_text() == "real code"
    assert not (root / "src" / "pkg" / "__pycache__").exists()
    assert not (root / "src" / "top.pyc").exists()
    assert not (root / ".toolstate").exists()


def test_copy_ignores_nested_repositories(env: TaskEnvironment, git_root: Path) -> None:
    """A nested git repository (its own .git entry) is that repository's
    business: git never listed its files as "others", and the walk-based
    enumeration prunes it instead of dragging the whole tree across."""
    nested = git_root / "vendor" / "tool"
    nested.mkdir(parents=True)
    _git(nested, "init", "-q")
    (nested / "inner.txt").write_text("belongs to the nested repo")
    root, _ = env.ensure_root("t1")
    assert not (root / "vendor" / "tool" / "inner.txt").exists()


# -- workflow hook payload -----------------------------------------------------------


def test_worktree_info_present_when_isolated(env: TaskEnvironment) -> None:
    env.ensure_root("t1")
    info = env.worktree_info("t1")
    assert info is not None
    assert info["branch"] == "drcode/t1"
    assert info["path"] == str(env.worktree_path("t1"))


def test_worktree_info_none_when_off(
    git_root: Path, isolated_settings: ProjectSettings
) -> None:
    off = TaskEnvironment(git_root, ProjectSettings())
    assert off.worktree_info("t1") is None


# -- RULE 1: snapshot -----------------------------------------------------------------


def test_snapshot_commits_dirty_worktree(env: TaskEnvironment, git_root: Path) -> None:
    root, _ = env.ensure_root("t1")
    (root / "work.txt").write_text("precious uncommitted work")
    result = env.snapshot("t1", "tester verdict: Verification failed")
    assert result is not None
    assert result.startswith("snapshot committed on drcode/t1 @ ")
    sha = result.rsplit("@ ", 1)[1]
    # The tree is clean now (private .drcode state excluded).
    status = subprocess.run(
        ["git", "status", "--porcelain", "--", ".", ":(exclude).drcode"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    assert status.strip() == ""
    # The commit landed on the task's branch, with the documented message.
    assert unmerged_count(git_root, "drcode/t1") >= 1
    assert last_commit_subject(git_root, "drcode/t1") == (
        "drcode: snapshot of t1 (tester verdict: Verification failed)"
    )
    assert len(sha) > 0
    # The work is reachable: the file content is on the branch.
    content = subprocess.run(
        ["git", "show", "drcode/t1:work.txt"],
        cwd=git_root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert content == "precious uncommitted work"


def test_snapshot_clean_tree_is_reported_not_committed(
    env: TaskEnvironment, git_root: Path
) -> None:
    env.ensure_root("t1")
    before = unmerged_count(git_root, "drcode/t1")
    assert env.snapshot("t1", "verdict") == "worktree clean, nothing to snapshot"
    assert unmerged_count(git_root, "drcode/t1") == before


def test_snapshot_noop_without_isolation(
    git_root: Path, isolated_settings: ProjectSettings
) -> None:
    off = TaskEnvironment(git_root, ProjectSettings())  # task_isolation: off
    (git_root / "README.md").write_text("dirty in the main tree")
    assert off.snapshot("t1", "verdict") is None


def test_snapshot_noop_without_git(
    project_root: Path, isolated_settings: ProjectSettings
) -> None:
    env = TaskEnvironment(project_root, isolated_settings)  # not a git repo
    assert env.snapshot("t1", "verdict") is None


def test_snapshot_noop_without_worktree(env: TaskEnvironment) -> None:
    assert env.snapshot("never-activated", "verdict") is None


def test_snapshot_excludes_private_drcode_state(
    env: TaskEnvironment, git_root: Path
) -> None:
    root, _ = env.ensure_root("t1")
    (root / "code.py").write_text("real work")
    (root / ".drcode").mkdir()
    (root / ".drcode" / "scratch.txt").write_text("private state")
    result = env.snapshot("t1", "before removal")
    assert result is not None and result.startswith("snapshot committed")
    names = subprocess.run(
        ["git", "show", "--name-only", "--format=", "drcode/t1"],
        cwd=git_root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert "code.py" in names
    # The private state was NOT committed — it stays untracked in the tree.
    assert not any(name.startswith(".drcode") for name in names)
    assert (root / ".drcode" / "scratch.txt").is_file()


# -- worktree_snapshot modes (the smart gate) --------------------------------------
#
# The snapshot is insurance, not a history garbage collector: when the run
# already made its own commits on the branch, a remaining dirty tail is
# presumed deliberate and the mechanical "drcode: snapshot of …" commit is
# skipped — with the worktree directory KEPT on any removal path, because
# deleting it would destroy the unanchored tail.


def _run_commit(root: Path, message: str) -> None:
    """A commit the RUN could have authored in its worktree."""
    subprocess.run(
        ["git", "add", "-A", "--", ".", ":(exclude).drcode"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["git", "commit", "-q", "-m", message],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )


def test_snapshot_skipped_after_run_commits(
    env: TaskEnvironment, git_root: Path
) -> None:
    """only-if-no-commits (the default): the run committed its work, so
    the leftover dirty tail is NOT mechanically committed — and the
    worktree directory is left alone."""
    root, _ = env.ensure_root("t1")
    (root / "feature.py").write_text("committed work")
    _run_commit(root, "feat: the actual feature")
    (root / "wip.txt").write_text("deliberate draft")
    before = unmerged_count(git_root, "drcode/t1")
    result = env.snapshot("t1", "tester verdict: Verified successfully")
    assert result is not None
    assert result.startswith("auto-snapshot skipped:")
    assert "the run made its own commits" in result
    # The mechanical commit did not land on the branch.
    assert unmerged_count(git_root, "drcode/t1") == before
    assert last_commit_subject(git_root, "drcode/t1") == ("feat: the actual feature")
    # The tail is still there, uncommitted, in the surviving worktree.
    assert env.worktree_path("t1").is_dir()
    assert (env.worktree_path("t1") / "wip.txt").read_text() == "deliberate draft"


def test_snapshot_runs_without_run_commits(env: TaskEnvironment) -> None:
    """only-if-no-commits with a silent branch (tip == the activation
    stamp): the snapshot is the only anchoring of the work and runs as
    before — the historic insurance behavior."""
    root, _ = env.ensure_root("t1")
    (root / "work.txt").write_text("never committed by the run")
    result = env.snapshot("t1", "verdict")
    assert result is not None and result.startswith("snapshot committed")


def test_snapshot_always_mode_commits_despite_run_commits(
    git_root: Path,
) -> None:
    """worktree_snapshot: always — the unconditional insurance, run-made
    commits or not."""
    env = TaskEnvironment(
        git_root,
        ProjectSettings(
            task_isolation=TaskIsolation.WORKTREE,
            worktree_snapshot=WorktreeSnapshot.ALWAYS,
        ),
    )
    root, _ = env.ensure_root("t1")
    (root / "a.py").write_text("committed")
    _run_commit(root, "feat: mine")
    (root / "b.py").write_text("tail")
    result = env.snapshot("t1", "verdict")
    assert result is not None and result.startswith("snapshot committed")
    assert last_commit_subject(git_root, "drcode/t1") == (
        "drcode: snapshot of t1 (verdict)"
    )


def test_snapshot_never_mode_skips(git_root: Path) -> None:
    """worktree_snapshot: never — the automatic commit is off; the dirty
    tail stays in the worktree, nothing lands on the branch."""
    env = TaskEnvironment(
        git_root,
        ProjectSettings(
            task_isolation=TaskIsolation.WORKTREE,
            worktree_snapshot=WorktreeSnapshot.NEVER,
        ),
    )
    root, _ = env.ensure_root("t1")
    (root / "work.txt").write_text("uncommitted on purpose")
    result = env.snapshot("t1", "verdict")
    assert result is not None
    assert result.startswith("auto-snapshot skipped:")
    assert "worktree_snapshot: never" in result
    assert (
        not branch_exists(git_root, "drcode/t1")
        or unmerged_count(git_root, "drcode/t1") == 0
    )
    assert (env.worktree_path("t1") / "work.txt").is_file()


def test_snapshot_never_mode_still_reports_clean_tree(git_root: Path) -> None:
    """never only skips the COMMIT: a clean tree is still reported (and
    the setting never becomes an error)."""
    env = TaskEnvironment(
        git_root,
        ProjectSettings(
            task_isolation=TaskIsolation.WORKTREE,
            worktree_snapshot=WorktreeSnapshot.NEVER,
        ),
    )
    env.ensure_root("t1")
    assert env.snapshot("t1", "verdict") == "worktree clean, nothing to snapshot"


def test_removal_keeps_worktree_when_snapshot_skipped(git_root: Path) -> None:
    """A removal whose snapshot the smart gate skipped keeps the worktree
    directory (deleting it would destroy the unanchored tail) and warns
    loudly through the event log."""
    notices: list[tuple[str, str]] = []
    env = TaskEnvironment(
        git_root,
        ProjectSettings(task_isolation=TaskIsolation.WORKTREE),
    )
    env.event_log = lambda task_id, text: notices.append((task_id, text))
    root, _ = env.ensure_root("t1")
    (root / "feature.py").write_text("committed work")
    _run_commit(root, "feat: the actual feature")
    (root / "wip.txt").write_text("deliberate draft")
    env.remove("t1")
    # The directory survived, the tail is intact, the run's commit is on
    # the branch.
    assert env.worktree_path("t1").is_dir()
    assert (env.worktree_path("t1") / "wip.txt").is_file()
    assert last_commit_subject(git_root, "drcode/t1") == "feat: the actual feature"
    assert branch_exists(git_root, "drcode/t1")
    (warning,) = [t for _, t in notices if "Warning: worktree kept" in t]
    assert "auto-snapshot skipped" in warning


def test_removal_never_snapshot_mode_keeps_dirty_worktree(git_root: Path) -> None:
    """worktree_snapshot: never + worktree_removal: on_delete — a dirty
    tree cannot be committed and must not be destroyed: the worktree
    stays, with the warning."""
    notices: list[tuple[str, str]] = []
    env = TaskEnvironment(
        git_root,
        ProjectSettings(
            task_isolation=TaskIsolation.WORKTREE,
            worktree_snapshot=WorktreeSnapshot.NEVER,
        ),
    )
    env.event_log = lambda task_id, text: notices.append((task_id, text))
    root, _ = env.ensure_root("t1")
    (root / "keep.txt").write_text("would be lost")
    env.remove("t1")
    assert env.worktree_path("t1").is_dir()
    assert (env.worktree_path("t1") / "keep.txt").is_file()
    assert any("Warning: worktree kept" in t for _, t in notices)


def test_removal_still_proceeds_when_snapshot_committed(git_root: Path) -> None:
    """The smart gate only bites when a tail actually remains: a clean
    removal under only-if-no-commits tears the worktree down as before."""
    env = TaskEnvironment(
        git_root,
        ProjectSettings(task_isolation=TaskIsolation.WORKTREE),
    )
    env.ensure_root("t1")
    (env.worktree_path("t1") / "late.txt").write_text("anchored")
    env.remove("t1")
    assert not env.worktree_path("t1").exists()
    assert branch_exists(git_root, "drcode/t1")
    assert last_commit_subject(git_root, "drcode/t1") == (
        "drcode: snapshot of t1 (before removal)"
    )


def test_cleanup_orphans_forces_snapshot_despite_never(
    manager: TaskManager, git_root: Path
) -> None:
    """The startup sweep is the last chance to keep a dead task's tree at
    all: it bypasses worktree_snapshot (like it ignores worktree_removal)
    and anchors the dirty tree before the directory goes."""
    env = TaskEnvironment(
        git_root,
        ProjectSettings(
            task_isolation=TaskIsolation.WORKTREE,
            worktree_snapshot=WorktreeSnapshot.NEVER,
        ),
    )
    dead = manager.create("dead", "x")
    root, _ = env.ensure_root(dead.id)
    (root / "orphan.txt").write_text("dead task's work")
    manager.tasks.pop(dead.id)
    manager.storage.delete(dead.id)
    removed = env.cleanup_orphans(set(manager.tasks))
    assert dead.id in removed
    assert not env.worktree_path(dead.id).exists()
    assert branch_exists(git_root, f"drcode/{dead.id}")
    assert last_commit_subject(git_root, f"drcode/{dead.id}") == (
        f"drcode: snapshot of {dead.id} (before orphan cleanup)"
    )


def test_snapshot_skip_base_resets_on_fresh_worktree(env: TaskEnvironment) -> None:
    """The stamp is taken when the worktree is (re)created, not when an
    existing directory is reused: after a removal + re-activation
    (worktree recreated from the surviving branch) the new run starts
    from the branch tip and its own commits are detected again — while a
    mere tester-round reuse of an existing worktree does NOT re-base the
    gate."""
    root, _ = env.ensure_root("t1")
    (root / "one.txt").write_text("run one")
    _run_commit(root, "feat: run one")
    (root / "wip.txt").write_text("the dirty tail the gate judges")
    first = env.snapshot("t1", "verdict")
    assert first is not None and first.startswith("auto-snapshot skipped:")
    # The tester round reuses the worktree: no re-stamp, the gate still
    # sees run-one's commits.
    env.ensure_root("t1")
    second = env.snapshot("t1", "verdict")
    assert second is not None and second.startswith("auto-snapshot skipped:")
    # A fresh worktree (after removal) re-stamps at the branch tip: the
    # new run has made no commits yet → the snapshot runs.
    env.remove("t1")
    assert env.worktree_path("t1").exists()  # kept: the tail is dirty
    # Simulate the user cleaning up: commit the tail by hand, remove by
    # hand, re-activate.
    root2 = env.worktree_path("t1")
    _run_commit(root2, "chore: tail anchored by hand")
    shutil.rmtree(root2)
    env._git("worktree", "prune")
    root3, _ = env.ensure_root("t1")
    assert root3.is_dir()
    assert env.snapshot("t1", "verdict") == "worktree clean, nothing to snapshot"


# -- removal (cancel / delete) --------------------------------------------------------


def test_remove_deletes_worktree_and_branch(
    env: TaskEnvironment, git_root: Path
) -> None:
    env.ensure_root("t1")
    assert env.worktree_path("t1").is_dir()
    env.remove("t1")
    assert not env.worktree_path("t1").exists()
    assert not branch_exists(git_root, "drcode/t1")


def test_cancel_tears_worktree_down(
    env: TaskEnvironment, manager: TaskManager, git_root: Path
) -> None:
    manager.add_removal_listener(env.remove)
    task = manager.create("t", "x")
    env.ensure_root(task.id)
    manager.cancel(task.id)
    assert not env.worktree_path(task.id).exists()
    assert not branch_exists(git_root, f"drcode/{task.id}")


def test_delete_tears_worktree_down(
    env: TaskEnvironment, manager: TaskManager, git_root: Path
) -> None:
    manager.add_removal_listener(env.remove)
    task = manager.create("t", "x")
    env.ensure_root(task.id)
    manager.set_hold(task.id, on=True)
    manager.delete(task.id)
    assert not env.worktree_path(task.id).exists()
    assert not branch_exists(git_root, f"drcode/{task.id}")


def test_completion_keeps_worktree(
    env: TaskEnvironment, manager: TaskManager, git_root: Path
) -> None:
    """An ordinary completion does NOT remove the worktree: the verified
    work stays on the branch drcode/<id> (merging is the team's
    on_accepted decision, see drcode.workflow)."""
    manager.add_removal_listener(env.remove)
    task = manager.create("t", "x")
    env.ensure_root(task.id)
    # A completion transition (tester PASSED / research done) never fires
    # the removal listeners — only cancel/delete do.
    task.status = TaskStatus.COMPLETED
    task.completed_at = task.updated_at
    manager.storage.save(task)
    assert env.worktree_path(task.id).is_dir()
    assert branch_exists(git_root, f"drcode/{task.id}")


def test_remove_keeps_branch_with_unmerged_commits(
    env: TaskEnvironment, git_root: Path
) -> None:
    """RULE 2: a branch holding the task's work is never deleted — only
    the (disposable) worktree directory goes."""
    notices: list[tuple[str, str]] = []
    env.event_log = lambda task_id, text: notices.append((task_id, text))
    env.ensure_root("t1")
    root = env.worktree_path("t1")
    (root / "work.txt").write_text("the actual work")
    assert env.snapshot("t1", "before removal") is not None
    env.remove("t1")
    assert not env.worktree_path("t1").exists()
    assert branch_exists(git_root, "drcode/t1")
    assert unmerged_count(git_root, "drcode/t1") >= 1
    assert ("t1", "branch drcode/t1 kept (1 unmerged commits)") in notices


def test_remove_snapshots_dirty_tree_before_removal(
    env: TaskEnvironment, git_root: Path
) -> None:
    """Belt-and-suspenders: even a removal that never passed through a
    verdict transition (delete / retention purge) first anchors a dirty
    tree on the branch."""
    notices: list[tuple[str, str]] = []
    env.event_log = lambda task_id, text: notices.append((task_id, text))
    env.ensure_root("t1")
    (env.worktree_path("t1") / "late.txt").write_text("never got a verdict")
    env.remove("t1")
    assert not env.worktree_path("t1").exists()
    assert branch_exists(git_root, "drcode/t1")
    assert last_commit_subject(git_root, "drcode/t1") == (
        "drcode: snapshot of t1 (before removal)"
    )
    assert any("snapshot committed on drcode/t1" in t for _, t in notices)


def test_remove_snapshots_are_not_logged_when_not_taken(
    env: TaskEnvironment, git_root: Path
) -> None:
    """A clean tree produces no snapshot noise in the event log."""
    notices: list[tuple[str, str]] = []
    env.event_log = lambda task_id, text: notices.append((task_id, text))
    env.ensure_root("t1")
    env.remove("t1")
    assert not any("snapshot committed" in t for _, t in notices)
    assert not branch_exists(git_root, "drcode/t1")  # deleted as today


def test_cancel_preserves_dirty_work_on_branch(
    env: TaskEnvironment, manager: TaskManager, git_root: Path
) -> None:
    """Cancel of a dirty task: the work is snapshotted and kept on the
    branch, only the worktree directory is torn down."""
    notices: list[tuple[str, str]] = []
    env.event_log = lambda task_id, text: notices.append((task_id, text))
    manager.add_removal_listener(env.remove)
    task = manager.create("t", "x")
    root, _ = env.ensure_root(task.id)
    (root / "work.txt").write_text("cancelled mid-flight")
    manager.cancel(task.id)
    assert not env.worktree_path(task.id).exists()
    assert branch_exists(git_root, f"drcode/{task.id}")
    assert unmerged_count(git_root, f"drcode/{task.id}") >= 1
    assert any("snapshot committed" in t for _, t in notices)
    assert any("kept" in t for _, t in notices)


def test_retention_purge_keeps_unmerged_branch(
    env: TaskEnvironment, manager: TaskManager, git_root: Path
) -> None:
    """The startup retention cleanup goes through delete → removal
    listener: worktree removed, branch with unmerged commits kept."""
    notices: list[tuple[str, str]] = []
    env.event_log = lambda task_id, text: notices.append((task_id, text))
    manager.add_removal_listener(env.remove)
    task = manager.create("old", "x")
    root, _ = env.ensure_root(task.id)
    (root / "feature.txt").write_text("accepted-looking work")
    assert env.snapshot(task.id, "tester verdict: Verified successfully")
    task.status = TaskStatus.COMPLETED
    task.completed_at = datetime.now(UTC) - timedelta(days=10)
    manager.storage.save(task)
    purged = manager.purge_expired_completed(retention_days=7)
    assert [t.id for t in purged] == [task.id]
    assert not env.worktree_path(task.id).exists()
    assert branch_exists(git_root, f"drcode/{task.id}")
    assert any("kept" in t for _, t in notices)


# -- background removal (the completion path) ----------------------------------------
#
# The worktree teardown moved off the UI thread: a real-world worktree
# (venvs, caches) takes tens of seconds to snapshot and delete, and a
# synchronous remove on the completion path froze the whole Textual UI.
# These tests pin the two race guards that replaced the old "synchronous
# by contract" rule: the per-task lock (ensure_root waits out an in-flight
# removal) and the re-check (a re-queued task keeps its worktree).


def test_scheduled_removal_does_not_block_the_caller(git_root: Path) -> None:
    """schedule_removal returns while the removal is still running;
    wait_removal joins it (the pipeline's await point before the accept
    hooks)."""
    env = _removal_env(git_root, WorktreeRemoval.ON_COMPLETION)
    env.ensure_root("t1")
    (env.worktree_path("t1") / "docs.md").write_text("docs")
    env.snapshot("t1", "test")
    started = threading.Event()
    release = threading.Event()
    original = env._remove_locked

    def slow(task_id: str) -> None:
        started.set()
        release.wait(10)
        original(task_id)

    env._remove_locked = slow  # type: ignore[method-assign]
    env.schedule_removal("t1")
    assert started.wait(10)
    # The caller is back while the removal is still parked in its body…
    assert env.worktree_path("t1").is_dir()
    release.set()
    env.wait_removal("t1")
    # …and wait_removal returns only when it has really finished.
    assert not env.worktree_path("t1").exists()


def test_ensure_root_waits_for_in_flight_removal(git_root: Path) -> None:
    """A re-activation during a background removal does not race it:
    ensure_root blocks until the removal has finished, then recreates the
    worktree from the surviving branch."""
    env = _removal_env(git_root, WorktreeRemoval.ON_COMPLETION)
    root, _ = env.ensure_root("t1")
    (root / "docs.md").write_text("the work")
    env.snapshot("t1", "test")
    started = threading.Event()
    release = threading.Event()
    original = env._remove_locked

    def slow(task_id: str) -> None:
        started.set()
        release.wait(10)
        original(task_id)

    env._remove_locked = slow  # type: ignore[method-assign]
    env.schedule_removal("t1")
    assert started.wait(10)
    results: list[tuple[Path, str]] = []

    def activate() -> None:
        results.append(env.ensure_root("t1"))

    activator = threading.Thread(target=activate)
    activator.start()
    time.sleep(0.1)
    assert activator.is_alive()  # still waiting for the removal
    release.set()
    activator.join(10)
    new_root, note = results[0]
    assert note == ""
    assert new_root == env.worktree_path("t1")
    assert (new_root / "docs.md").read_text() == "the work"


def test_scheduled_removal_skips_requeued_task(
    manager: TaskManager, git_root: Path
) -> None:
    """A task re-queued while its removal job was pending keeps its
    worktree: the job's re-check (under the per-task lock, i.e. ordered
    against ensure_root) sees the non-COMPLETED status and skips."""
    env = _removal_env(git_root, WorktreeRemoval.ON_COMPLETION)
    task = manager.create("research", "x", kind=TaskKind.RESEARCH)
    root, _ = env.ensure_root(task.id)
    (root / "docs.md").write_text("the research result")
    env.snapshot(task.id, "test")
    # Hold the per-task lock: the scheduled job must park in front of it,
    # so the re-check happens only after the re-queue below.
    lock = env._task_lock(task.id)
    acquired = threading.Event()
    release_hold = threading.Event()

    def hold() -> None:
        with lock:
            acquired.set()
            release_hold.wait(10)

    holder = threading.Thread(target=hold)
    holder.start()
    assert acquired.wait(10)
    env.schedule_removal(task.id, task)
    # The user re-queues the completed task while the job is pending…
    task.status = TaskStatus.QUEUED
    release_hold.set()
    holder.join(10)
    env.wait_removal(task.id)
    # …so the worktree survives (the work is still on disk).
    assert env.worktree_path(task.id).is_dir()
    assert (env.worktree_path(task.id) / "docs.md").read_text() == (
        "the research result"
    )
    assert branch_exists(git_root, f"drcode/{task.id}")


def test_wait_removal_without_scheduled_job_is_instant(git_root: Path) -> None:
    """No removal scheduled: wait_removal is a cheap no-op."""
    env = _removal_env(git_root, WorktreeRemoval.ON_COMPLETION)
    env.wait_removal("never-scheduled")


# -- startup orphan sweep --------------------------------------------------------------


def test_cleanup_orphans_removes_dead_tasks_resources(
    env: TaskEnvironment, manager: TaskManager, git_root: Path
) -> None:
    live = manager.create("live", "x")
    dead = manager.create("dead", "x")
    env.ensure_root(live.id)
    env.ensure_root(dead.id)
    # The task vanished (retention cleanup ran in a previous session and
    # the worktree sweep never did).
    manager.tasks.pop(dead.id)
    manager.storage.delete(dead.id)
    removed = env.cleanup_orphans(set(manager.tasks))
    assert dead.id in removed
    assert live.id not in removed
    assert not env.worktree_path(dead.id).exists()
    assert not branch_exists(git_root, f"drcode/{dead.id}")
    assert env.worktree_path(live.id).is_dir()
    assert branch_exists(git_root, f"drcode/{live.id}")


def test_cleanup_orphans_snapshots_and_keeps_unmerged_branch(
    env: TaskEnvironment, manager: TaskManager, git_root: Path
) -> None:
    """RULE 1 + RULE 2 at startup: a dead task's dirty tree is snapshotted
    onto its branch, and a branch with unmerged commits survives the
    sweep (only the worktree directory goes)."""
    notices: list[tuple[str, str]] = []
    env.event_log = lambda task_id, text: notices.append((task_id, text))
    dead = manager.create("dead", "x")
    env.ensure_root(dead.id)
    (env.worktree_path(dead.id) / "crashed.txt").write_text("lost session work")
    assert env.snapshot(dead.id, "before orphan cleanup") is not None
    # Now make MORE dirt (the sweep itself must snapshot it) and drop the task.
    (env.worktree_path(dead.id) / "more.txt").write_text("even more work")
    manager.tasks.pop(dead.id)
    manager.storage.delete(dead.id)
    removed = env.cleanup_orphans(set(manager.tasks))
    assert dead.id in removed  # the worktree directory went away
    assert not env.worktree_path(dead.id).exists()
    assert branch_exists(git_root, f"drcode/{dead.id}")
    assert unmerged_count(git_root, f"drcode/{dead.id}") >= 2
    assert any("snapshot committed" in t for _, t in notices)
    assert any("kept" in t for _, t in notices)


def test_cleanup_orphans_skipped_when_never_used(
    project_root: Path, isolated_settings: ProjectSettings
) -> None:
    # Not a git repo at all: the sweep must not spawn git or touch anything.
    env = TaskEnvironment(project_root, isolated_settings)
    assert env.cleanup_orphans({"t1"}) == []


# -- settings roundtrip through the dormant-warning path ---------------------------------


def test_dormant_setting_survives_restart_without_git(
    project_root: Path,
) -> None:
    """Chosen behaviour: worktree without git is SAVED and re-warned at
    every startup — the value must survive a store roundtrip untouched."""
    store = ProjectSettingsStore(project_root)
    store.save(ProjectSettings(task_isolation=TaskIsolation.WORKTREE))
    loaded = store.load()
    assert loaded.task_isolation is TaskIsolation.WORKTREE
    env = TaskEnvironment(project_root, loaded)
    assert not env.active  # the startup warning path fires, mode dormant


# -- unmerged_ids (dependency-gate mergedness) ------------------------------------


def test_unmerged_ids_mixed(env: TaskEnvironment, git_root: Path) -> None:
    # Merged: a branch sitting exactly at the base HEAD.
    _git(git_root, "branch", "drcode/merged")
    # Unmerged: a branch with one extra commit, main checkout left behind.
    _git(git_root, "checkout", "-q", "-b", "drcode/work")
    (git_root / "work.txt").write_text("work")
    _git(git_root, "add", "-A")
    _git(git_root, "commit", "-q", "-m", "work")
    _git(
        git_root,
        "checkout",
        "-",
    )
    assert env.unmerged_ids(["merged", "work", "absent"]) == {"work"}


def test_unmerged_ids_isolation_off_or_no_repo(git_root: Path) -> None:
    # Setting off: there is nothing to merge — the gate degenerates to the
    # dependency's status, the git half always reports "satisfied".
    env = TaskEnvironment(git_root, ProjectSettings())
    _git(git_root, "checkout", "-q", "-B", "drcode/x")
    (git_root / "x.txt").write_text("x")
    _git(git_root, "add", "-A")
    _git(git_root, "commit", "-q", "-m", "x")
    _git(git_root, "checkout", "-")
    assert env.unmerged_ids(["x"]) == set()


def test_unmerged_ids_branch_outlives_task_file(
    env: TaskEnvironment, git_root: Path
) -> None:
    """RULE 2: a deleted dependency's branch survives when it holds
    unmerged commits — and still blocks its dependents (the gate checks
    git, not the task store)."""
    _git(git_root, "checkout", "-q", "-b", "drcode/gone")
    (git_root / "gone.txt").write_text("gone")
    _git(git_root, "add", "-A")
    _git(git_root, "commit", "-q", "-m", "gone")
    _git(git_root, "checkout", "-")
    # No task with id "gone" exists anywhere — the branch alone decides.
    assert env.unmerged_ids(["gone"]) == {"gone"}


def test_unmerged_ids_empty_branch_not_blocking(env: TaskEnvironment) -> None:
    # A branch that exists but adds nothing (created and never committed
    # onto) counts as merged.
    _git(env.project_root, "branch", "drcode/empty")
    assert env.unmerged_ids(["empty"]) == set()


# -- unmerged_ids batching + cache dynamics ---------------------------------------


def _commit_on_branch(root: Path, branch: str, name: str) -> None:
    """A commit on `branch` made in the main checkout; the tests' base
    branch (the one the repo was committed on) is restored afterwards."""
    _git(root, "checkout", "-q", "-B", branch)
    (root / f"{name}.txt").write_text(name)
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", name)
    _git(root, "checkout", "-q", "-")


def test_unmerged_ids_batch_matches_per_branch_answers(
    env: TaskEnvironment, git_root: Path
) -> None:
    _commit_on_branch(git_root, "drcode/a", "a")
    _commit_on_branch(git_root, "drcode/b", "b")
    _git(git_root, "branch", "drcode/merged")
    ids = ["a", "b", "merged", "absent"]
    assert env.unmerged_ids(ids) == {"a", "b"}
    # The batched answer must equal the reference per-branch loop.
    assert env.unmerged_ids(ids) == env._unmerged_ids_slow(ids)


def test_unmerged_ids_repeated_calls_reuse_cache(
    env: TaskEnvironment, git_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Steady state (refs unchanged): a poll is one cheap `show-ref`
    snapshot — no batch re-computation, the cached answers are reused."""
    _commit_on_branch(git_root, "drcode/work", "work")
    _git(git_root, "branch", "drcode/merged")
    ids = ["work", "merged", "absent"]
    assert env.unmerged_ids(ids) == {"work"}
    calls: list[tuple[str, ...]] = []
    original = env._git

    def spy(*args: str, **kwargs: object) -> tuple[int, str]:
        calls.append(args)
        return original(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(env, "_git", spy)
    assert env.unmerged_ids(ids) == {"work"}
    assert calls == [("show-ref", "--head")]


def test_unmerged_ids_reflects_manual_merge_dynamically(
    env: TaskEnvironment, git_root: Path
) -> None:
    """A manual `git merge drcode/<id>` must unblock dependents on the
    next call — the fingerprint cache may not keep a stale 'unmerged'."""
    _commit_on_branch(git_root, "drcode/work", "work")
    assert env.unmerged_ids(["work"]) == {"work"}
    _git(git_root, "merge", "-q", "--no-ff", "drcode/work", "-m", "merge work")
    assert env.unmerged_ids(["work"]) == set()
    # ... and stays merged on the now-cached follow-up calls.
    assert env.unmerged_ids(["work"]) == set()


def test_unmerged_ids_reflects_new_commits_dynamically(
    env: TaskEnvironment, git_root: Path
) -> None:
    _git(git_root, "branch", "drcode/work")  # at the base tip: merged
    assert env.unmerged_ids(["work"]) == set()
    # New work landed on the branch (the tester committed, say) — the
    # moved branch tip must flip the answer.
    _commit_on_branch(git_root, "drcode/work", "work")
    assert env.unmerged_ids(["work"]) == {"work"}


def test_unmerged_ids_reflects_branch_removal_dynamically(
    env: TaskEnvironment, git_root: Path
) -> None:
    _commit_on_branch(git_root, "drcode/work", "work")
    assert env.unmerged_ids(["work"]) == {"work"}
    _git(git_root, "branch", "-D", "drcode/work")
    assert env.unmerged_ids(["work"]) == set()


def test_unmerged_ids_new_branch_appears_dynamically(
    env: TaskEnvironment, git_root: Path
) -> None:
    """A branch created after the first poll (fresh fingerprint) is
    picked up by the batch — no stale 'absent' from the first pass."""
    assert env.unmerged_ids(["work"]) == set()
    _commit_on_branch(git_root, "drcode/work", "work")
    assert env.unmerged_ids(["work"]) == {"work"}


# -- drcode_branch_state (existence + mergedness, one snapshot) --------------------


def test_drcode_branch_state_batches_existence_and_mergedness(
    env: TaskEnvironment, git_root: Path
) -> None:
    _commit_on_branch(git_root, "drcode/a", "a")
    _commit_on_branch(git_root, "drcode/b", "b")
    _git(git_root, "branch", "drcode/merged")
    existing, unmerged = env.drcode_branch_state()
    assert existing == {"drcode/a", "drcode/b", "drcode/merged"}
    assert unmerged == {"drcode/a", "drcode/b"}
    # The shorthand is exactly the unmerged half of the same snapshot.
    assert env.unmerged_drcode_branches() == unmerged


def test_drcode_branch_state_isolation_off(git_root: Path) -> None:
    env = TaskEnvironment(git_root, ProjectSettings())
    assert not env.active
    assert env.drcode_branch_state() == (set(), set())


def test_drcode_branch_state_reflects_merge_and_removal_dynamically(
    env: TaskEnvironment, git_root: Path
) -> None:
    """Same fingerprint cache as unmerged_ids: a manual merge and a
    later branch cleanup must both flip the answer on the next call."""
    _commit_on_branch(git_root, "drcode/work", "work")
    _git(git_root, "branch", "drcode/idle")
    existing, unmerged = env.drcode_branch_state()
    assert unmerged == {"drcode/work"}
    _git(git_root, "merge", "-q", "--no-ff", "drcode/work", "-m", "merge work")
    existing, unmerged = env.drcode_branch_state()
    assert existing == {"drcode/work", "drcode/idle"}
    assert unmerged == set()
    # The accepted-worktree-removal path deletes a merged branch — the
    # task must fall back to "no branch" (white ✓), not stay green.
    _git(git_root, "branch", "-D", "drcode/work")
    existing, unmerged = env.drcode_branch_state()
    assert "drcode/work" not in existing
    assert unmerged == set()


def test_drcode_branch_state_repeated_calls_reuse_cache(
    env: TaskEnvironment, git_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Steady state (refs unchanged): a poll is one cheap `show-ref`
    snapshot — the warm cache answers both halves, no extra glob."""
    _commit_on_branch(git_root, "drcode/work", "work")
    _git(git_root, "branch", "drcode/merged")
    assert env.drcode_branch_state() == (
        {"drcode/work", "drcode/merged"},
        {"drcode/work"},
    )
    calls: list[tuple[str, ...]] = []
    original = env._git

    def spy(*args: str, **kwargs: object) -> tuple[int, str]:
        calls.append(args)
        return original(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(env, "_git", spy)
    assert env.drcode_branch_state() == (
        {"drcode/work", "drcode/merged"},
        {"drcode/work"},
    )
    assert calls == [("show-ref", "--head")]


# -- worktree_removal: on_completion / never ---------------------------------------


def _removal_env(git_root: Path, removal: WorktreeRemoval) -> TaskEnvironment:
    return TaskEnvironment(
        git_root,
        ProjectSettings(
            task_isolation=TaskIsolation.WORKTREE,
            worktree_removal=removal,
        ),
    )


def test_completion_removal_research_tears_worktree_down(
    manager: TaskManager, git_root: Path
) -> None:
    """worktree_removal: on_completion — a research task is completed
    right in mark_done, and its worktree directory goes with it. The
    branch of a commit-less task is deleted (nothing unmerged)."""
    env = _removal_env(git_root, WorktreeRemoval.ON_COMPLETION)
    manager.add_completion_listener(env.on_completed)
    manager.add_removal_listener(env.remove)
    task = manager.create("research", "x", kind=TaskKind.RESEARCH)
    env.ensure_root(task.id)
    assert env.worktree_path(task.id).is_dir()
    manager.mark_done(task.id)
    assert task.status is TaskStatus.COMPLETED
    assert not env.worktree_path(task.id).exists()
    assert not branch_exists(git_root, f"drcode/{task.id}")


def test_completion_removal_dev_tears_worktree_down_on_verdict(
    manager: TaskManager, git_root: Path
) -> None:
    """worktree_removal: on_completion — a dev task's directory goes at
    the tester's verdict. RULE 1: the dirty tree is snapshotted first;
    RULE 2: the branch with the work survives."""
    env = _removal_env(git_root, WorktreeRemoval.ON_COMPLETION)
    manager.add_completion_listener(env.on_completed)
    manager.add_removal_listener(env.remove)
    task = manager.create("dev", "x")
    root, _ = env.ensure_root(task.id)
    (root / "feature.txt").write_text("the work")
    manager.mark_done(task.id)  # → TESTING, no removal yet
    assert env.worktree_path(task.id).is_dir()
    manager.set_verification(task.id, True)
    assert task.status is TaskStatus.COMPLETED
    assert not env.worktree_path(task.id).exists()
    assert branch_exists(git_root, f"drcode/{task.id}")
    assert unmerged_count(git_root, f"drcode/{task.id}") >= 1
    assert last_commit_subject(git_root, f"drcode/{task.id}") == (
        f"drcode: snapshot of {task.id} (before removal)"
    )


def test_completion_removal_then_requeue_recreates_worktree(
    manager: TaskManager, git_root: Path
) -> None:
    """Sending input to a COMPLETED task re-queues it — ensure_root
    recreates the removed worktree from the surviving branch, so the
    earlier committed work is back on disk."""
    env = _removal_env(git_root, WorktreeRemoval.ON_COMPLETION)
    manager.add_completion_listener(env.on_completed)
    task = manager.create("research", "x", kind=TaskKind.RESEARCH)
    root, _ = env.ensure_root(task.id)
    (root / "docs.md").write_text("the research result")
    manager.mark_done(task.id)
    assert not env.worktree_path(task.id).exists()
    # Re-queue: the user sent new input to the completed task.
    root2, _ = env.ensure_root(task.id)
    assert env.worktree_path(task.id).is_dir()
    assert (root2 / "docs.md").read_text() == "the research result"


def test_worktree_info_branch_only_after_completion_removal(
    git_root: Path,
) -> None:
    """worktree_removal: on_completion — after the completion removal the
    hook payload entry degrades to the branch (no `path`): the accept
    hooks run AFTER the removal and only need `worktree.branch` to merge
    the surviving branch into the main checkout."""
    env = _removal_env(git_root, WorktreeRemoval.ON_COMPLETION)
    env.ensure_root("t1")
    (env.worktree_path("t1") / "docs.md").write_text("docs")
    env.snapshot("t1", "test")
    env.remove("t1")
    assert not env.worktree_path("t1").exists()
    assert unmerged_count(git_root, "drcode/t1") >= 1
    assert env.worktree_info("t1") == {"branch": "drcode/t1"}


def test_worktree_info_none_when_completion_removal_deletes_branch(
    git_root: Path,
) -> None:
    """worktree_removal: on_completion — a task with nothing unmerged has
    its branch deleted along with the worktree; without a branch there is
    nothing to merge and the payload entry is absent (as before)."""
    env = _removal_env(git_root, WorktreeRemoval.ON_COMPLETION)
    env.ensure_root("t1")
    env.remove("t1")
    assert not branch_exists(git_root, "drcode/t1")
    assert env.worktree_info("t1") is None


def test_completion_removal_off_by_default(
    manager: TaskManager, git_root: Path
) -> None:
    """The default (on_delete): a completion never touches the worktree —
    the historical lifecycle is untouched."""
    env = _removal_env(git_root, WorktreeRemoval.ON_DELETE)
    manager.add_completion_listener(env.on_completed)
    task = manager.create("research", "x", kind=TaskKind.RESEARCH)
    env.ensure_root(task.id)
    manager.mark_done(task.id)
    assert env.worktree_path(task.id).is_dir()
    assert branch_exists(git_root, f"drcode/{task.id}")


def test_removal_never_keeps_worktree_directory(git_root: Path) -> None:
    """worktree_removal: never — remove() only anchors the dirty tree on
    the branch (RULE 1) and keeps the directory AND the branch."""
    notices: list[tuple[str, str]] = []
    env = _removal_env(git_root, WorktreeRemoval.NEVER)
    env.event_log = lambda task_id, text: notices.append((task_id, text))
    env.ensure_root("t1")
    (env.worktree_path("t1") / "keep.txt").write_text("still wanted")
    env.remove("t1")
    assert env.worktree_path("t1").is_dir()
    assert branch_exists(git_root, "drcode/t1")
    assert last_commit_subject(git_root, "drcode/t1") == (
        "drcode: snapshot of t1 (before removal)"
    )


def test_removal_never_cancel_keeps_worktree(
    manager: TaskManager, git_root: Path
) -> None:
    """worktree_removal: never — even a cancel (Ctrl+X) leaves the
    directory in place; the dirty work is still committed to the branch."""
    env = _removal_env(git_root, WorktreeRemoval.NEVER)
    manager.add_removal_listener(env.remove)
    task = manager.create("t", "x")
    root, _ = env.ensure_root(task.id)
    (root / "wip.txt").write_text("cancelled, but kept")
    manager.cancel(task.id)
    assert env.worktree_path(task.id).is_dir()
    assert unmerged_count(git_root, f"drcode/{task.id}") >= 1


def test_cleanup_orphans_ignores_removal_never(
    manager: TaskManager, git_root: Path
) -> None:
    """The startup sweep ignores worktree_removal: a dead task's
    directory is garbage from a deleted task, not state to preserve —
    otherwise `never` would grow .drcode/worktrees/ without bound. Live
    tasks (including their dirty trees) are never touched."""
    env = _removal_env(git_root, WorktreeRemoval.NEVER)
    live = manager.create("live", "x")
    dead = manager.create("dead", "x")
    env.ensure_root(live.id)
    env.ensure_root(dead.id)
    manager.tasks.pop(dead.id)
    manager.storage.delete(dead.id)
    removed = env.cleanup_orphans(set(manager.tasks))
    assert dead.id in removed
    assert not env.worktree_path(dead.id).exists()
    assert env.worktree_path(live.id).is_dir()


# -- branch start point (the 51f2efc8 incident) --------------------------------------
#
# A task branch must never fork from whatever commit the main checkout's
# HEAD happens to point at: a detached HEAD stranded mid-rebase silently
# forked task branches from foreign commits (3 of 4 branch commits were
# duplicates of already-merged work). New branches are forked from a NAMED
# branch only, the creation is recorded as a service event, and a detached
# HEAD refuses the isolation instead of forking blindly.


def _capture_events(env: TaskEnvironment) -> list[tuple[str, str]]:
    events: list[tuple[str, str]] = []
    env.event_log = lambda task_id, text: events.append((task_id, text))
    return events


def test_branch_created_from_head_branch(env: TaskEnvironment) -> None:
    events = _capture_events(env)
    root, note = env.ensure_root("t1")
    assert root == env.worktree_path("t1")
    assert note == ""
    assert branch_exists(env.project_root, "drcode/t1")
    (created,) = [text for tid, text in events if tid == "t1"]
    assert "branch drcode/t1 created from" in created
    assert env.base_branch() in created  # the start branch is named
    assert "Warning" not in created


def test_detached_head_refuses_isolation(env: TaskEnvironment, git_root: Path) -> None:
    _git(git_root, "checkout", "-q", "--detach", "HEAD")
    events = _capture_events(env)
    with pytest.raises(WorktreeUnavailable, match="detached HEAD"):
        env.ensure_root("t1")
    assert not branch_exists(git_root, "drcode/t1")
    assert not env.worktree_path("t1").exists()
    assert events == []  # nothing was created — nothing to record


def test_worktree_add_failure_never_falls_back_to_project_root(
    env: TaskEnvironment, git_root: Path
) -> None:
    """The cb4937bb/540a500d incident: a failed `git worktree add` used to
    hand the task into the user's checkout — the fallback round edited the
    main tree directly, its uncommitted changes blocked every later
    accept-hook merge and no snapshot ever reconciled them. The failure
    must RAISE instead, with git's full output (the real `fatal:` reason,
    not just the "Preparing worktree" preamble) in the message."""
    # A plain FILE at the worktree path blocks `worktree add` ("already
    # exists") and survives the rmtree retry — both attempts fail.
    wt = env.worktree_path("t1")
    wt.parent.mkdir(parents=True, exist_ok=True)
    wt.write_text("not a directory")
    with pytest.raises(WorktreeUnavailable) as exc_info:
        env.ensure_root("t1")
    message = str(exc_info.value)
    assert "git worktree add failed for drcode/t1" in message
    # The REAL git reason is preserved, not truncated to the preamble.
    assert "fatal:" in message
    assert "already exists" in message
    # The user's checkout was never handed over and stays untouched.
    assert not env.worktree_path("t1").is_dir()


def test_worktree_add_failure_detail_keeps_both_attempts(
    env: TaskEnvironment,
    git_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When the two `worktree add` attempts fail DIFFERENTLY, both outputs
    survive in the raised message (deduplicated, none dropped)."""
    calls: list[tuple[int, str, str | None]] = [
        (
            128,
            "Preparing worktree (checking out 'drcode/t1')\nfatal: attempt one",
            None,
        ),
        (
            128,
            "Preparing worktree (checking out 'drcode/t1')\nfatal: attempt two",
            None,
        ),
    ]

    def fake_add(wt: Path, branch: str) -> tuple[int, str, str | None]:
        return calls.pop(0)

    monkeypatch.setattr(env, "_worktree_add", fake_add)
    with pytest.raises(WorktreeUnavailable) as exc_info:
        env.ensure_root("t1")
    message = str(exc_info.value)
    assert "fatal: attempt one" in message
    assert "fatal: attempt two" in message


def test_ensure_root_activation_lock_wait_is_bounded(
    env: TaskEnvironment, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A wedged holder of the activation lock must surface as a
    TimeoutError after LOCK_WAIT_TIMEOUT (the caller's failure path shows
    it as a service event and requeues the task), not block the
    asyncio.to_thread worker — and a default-executor thread with it —
    forever (the mute "active, nothing happening" hang)."""
    from drcode.task_env import lifecycle as lifecycle_module

    monkeypatch.setattr(lifecycle_module, "LOCK_WAIT_TIMEOUT", 0.2)
    assert env._activation_lock.acquire(timeout=5)
    try:
        with pytest.raises(TimeoutError, match="activation lock"):
            env.ensure_root("t1")
    finally:
        env._activation_lock.release()
    # The wedged holder is gone: a normal activation works again.
    root, _ = env.ensure_root("t1")
    assert root == env.worktree_path("t1")
    assert branch_exists(env.project_root, "drcode/t1")


def test_configured_start_branch_wins_even_detached(
    env: TaskEnvironment, git_root: Path
) -> None:
    """The user pinned the start branch explicitly: the task branch is
    forked from ITS tip even when the main checkout sits in a detached
    HEAD (mid-rebase) — the worktree is still created correctly."""
    # Move the base forward, then strand the checkout on an older commit.
    base = env.base_branch()
    (git_root / "second.txt").write_text("second")
    _git(git_root, "add", "-A")
    _git(git_root, "commit", "-q", "-m", "second")
    tip = subprocess.run(
        ["git", "rev-parse", base],
        cwd=git_root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    _git(git_root, "checkout", "-q", "--detach", "HEAD~1")
    pinned = TaskEnvironment(
        git_root,
        ProjectSettings(
            task_isolation=TaskIsolation.WORKTREE, isolation_start_branch=base
        ),
    )
    events = _capture_events(pinned)
    root, note = pinned.ensure_root("t1")
    assert root == pinned.worktree_path("t1")
    assert note == ""
    branch_sha = subprocess.run(
        ["git", "rev-parse", "drcode/t1"],
        cwd=git_root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert branch_sha == tip  # forked from the PINNED tip, not from HEAD
    (created,) = [text for tid, text in events if tid == "t1"]
    assert "Warning" not in created


def test_missing_configured_start_branch_falls_back_with_warning(
    env: TaskEnvironment, git_root: Path
) -> None:
    """A configured branch that does not exist is never fatal: the auto
    mode (the main checkout's current branch) takes over and the service
    event says so as a Warning."""
    env.settings.isolation_start_branch = "no-such-branch"
    events = _capture_events(env)
    root, note = env.ensure_root("t1")
    assert root == env.worktree_path("t1")  # still isolated, via the fallback
    assert note == ""
    (created,) = [text for tid, text in events if tid == "t1"]
    assert created.startswith("Warning:")
    assert "no-such-branch" in created


# -- duplicate_commits (git-cherry wrong-fork detector) -------------------------------


def test_duplicate_commits_clean_for_normal_branch(env: TaskEnvironment) -> None:
    """The legitimate case must keep passing the accept-hook guard: a
    task branch one real commit ahead of the base has no duplicates."""
    wt, _ = env.ensure_root("t1")
    # The branch drcode/t1 is checked out in the task's worktree — git
    # refuses `checkout -B` on it in the main checkout, so commit there.
    (wt / "fix.txt").write_text("fix.txt")
    _git(wt, "add", "-A")
    _git(wt, "commit", "-q", "-m", "fix.txt")
    assert env.duplicate_commits("t1") == (0, 1)


def test_duplicate_commits_zero_after_real_merge(env: TaskEnvironment) -> None:
    """A branch merged the normal way is fully reachable from the base —
    `git cherry` prints nothing (no duplicates, nothing ahead)."""
    wt, _ = env.ensure_root("t1")
    (wt / "fix.txt").write_text("fix.txt")
    _git(wt, "add", "-A")
    _git(wt, "commit", "-q", "-m", "fix.txt")
    _git(
        env.project_root,
        "merge",
        "-q",
        "--no-ff",
        "drcode/t1",
        "-m",
        "merge t1",
    )
    assert env.duplicate_commits("t1") == (0, 0)


def test_duplicate_commits_flags_patch_id_twins(env: TaskEnvironment) -> None:
    """The incident shape: the branch carries a commit whose PATCH-ID is
    already on the base (rebase/cherry-pick twin — different SHA, same
    change) plus real work. Exactly the merge the guard must block.

    The two "add x" commits get distinct timestamps on purpose: git
    commits made in the same second with the same parent/tree/message
    collapse into ONE object (identical SHA), which would turn the twin
    into the base commit itself and hide the very shape under test."""
    root = env.project_root
    wt, _ = env.ensure_root("t1")
    dates = {
        "GIT_AUTHOR_DATE": "2024-01-01T00:00:00 +0000",
        "GIT_COMMITTER_DATE": "2024-01-01T00:00:00 +0000",
    }
    twin_dates = {
        "GIT_AUTHOR_DATE": "2024-01-02T00:00:00 +0000",
        "GIT_COMMITTER_DATE": "2024-01-02T00:00:00 +0000",
    }

    def commit(cwd: Path, message: str, when: dict[str, str]) -> None:
        subprocess.run(
            ["git", "commit", "-q", "-m", message],
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
            env={**os.environ, **when},
        )

    # The base moves on with a real commit...
    (root / "x.txt").write_text("x")
    _git(root, "add", "-A")
    commit(root, "add x", dates)
    # ...and the task branch (forked BEFORE that commit) re-applies the
    # same change — a twin git cherry recognizes by patch-id.
    (wt / "x.txt").write_text("x")
    _git(wt, "add", "-A")
    commit(wt, "add x (task side)", twin_dates)
    (wt / "y.txt").write_text("y")
    _git(wt, "add", "-A")
    commit(wt, "real task work", twin_dates)
    assert env.duplicate_commits("t1") == (1, 1)


def test_duplicate_commits_none_without_branch_or_repo(
    env: TaskEnvironment, project_root: Path
) -> None:
    # No branch yet.
    assert env.duplicate_commits("t9") is None
    # Isolation off (degenerates to pass-through at the call site).
    off = TaskEnvironment(project_root, ProjectSettings())
    assert off.duplicate_commits("t1") is None


# -- submodules in a fresh worktree --------------------------------------------------


@pytest.fixture
def submodule_repo(tmp_path: Path) -> Path:
    """A standalone repository used as the submodule's source."""
    sub = tmp_path / "subrepo"
    sub.mkdir()
    _git(sub, "init", "-q")
    _git(sub, "config", "user.email", "test@example.com")
    _git(sub, "config", "user.name", "Test")
    (sub / "lib.txt").write_text("submodule content")
    _git(sub, "add", "-A")
    _git(sub, "commit", "-q", "-m", "sub init")
    return sub


@pytest.fixture
def file_protocol_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    """Modern git blocks the file transport for submodule clones by default
    (CVE-2022-39253). Enable it through the environment: unlike a repo-local
    `git config` (which the `git clone` children spawned by `git submodule
    update` never see), the env reaches EVERY git process in the tree —
    the test's `submodule add` and the production init inside the worktree
    alike. Production code keeps git's strict default: a local-path
    submodule then degrades to the `Warning:` service event."""
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "protocol.file.allow")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "always")


def _add_submodule(git_root: Path, submodule_repo: Path) -> None:
    _git(git_root, "submodule", "add", "-q", str(submodule_repo), "libs/sub")
    _git(git_root, "commit", "-q", "-m", "add submodule")


def test_ensure_root_initializes_submodules(
    git_root: Path,
    isolated_settings: ProjectSettings,
    submodule_repo: Path,
    file_protocol_ok: None,
) -> None:
    """A fresh worktree in a project with a submodule gets the module
    populated automatically — no manual `git submodule update --init`."""
    events: list[tuple[str, str]] = []
    env = TaskEnvironment(git_root, isolated_settings)
    env.event_log = lambda task_id, text: events.append((task_id, text))
    _add_submodule(git_root, submodule_repo)

    wt, note = env.ensure_root("t1")

    assert note == ""
    assert wt == git_root / ".drcode" / "worktrees" / "t1"
    # The module directory in the worktree is NOT empty: the file from the
    # submodule's HEAD is checked out there.
    assert (wt / "libs" / "sub" / "lib.txt").read_text() == "submodule content"
    # The init event is there (the branch-creation event is the other one).
    submodule_events = [text for _, text in events if "submodule" in text]
    assert submodule_events == ["submodules initialized (1 modules)"]


def test_ensure_root_without_gitmodules_no_submodule_event(
    git_root: Path, isolated_settings: ProjectSettings
) -> None:
    """A project without submodules: no extra event, behavior unchanged."""
    events: list[tuple[str, str]] = []
    env = TaskEnvironment(git_root, isolated_settings)
    env.event_log = lambda task_id, text: events.append((task_id, text))

    wt, note = env.ensure_root("t1")

    assert note == ""
    # No submodule init event, not even a failed one (the branch-creation
    # event of a fresh worktree is the only entry).
    assert not any("submodule" in text for _, text in events)
    assert wt.is_dir()


def test_ensure_root_survives_submodule_init_failure(
    git_root: Path,
    isolated_settings: ProjectSettings,
    submodule_repo: Path,
    file_protocol_ok: None,
) -> None:
    """A failing submodule init never fails the activation: the task keeps
    its worktree, and the chat gets a `Warning:` service event."""
    events: list[tuple[str, str]] = []
    env = TaskEnvironment(git_root, isolated_settings)
    env.event_log = lambda task_id, text: events.append((task_id, text))
    # A gitlink + a `.gitmodules` whose URL cannot be cloned, registered
    # WITHOUT `git submodule add` (that would pin a WORKING url in the
    # repo config, and worktrees share the repo config — the update could
    # then clone from it instead of failing): the init in the fresh
    # worktree must clone and cannot — it fails; the activation must not.
    sha = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=submodule_repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    (git_root / ".gitmodules").write_text(
        '[submodule "libs/sub"]\n'
        "\tpath = libs/sub\n"
        "\turl = /nonexistent/drcode-test-missing-repo\n"
    )
    _git(git_root, "add", ".gitmodules")
    _git(git_root, "update-index", "--add", "--cacheinfo", f"160000,{sha},libs/sub")
    _git(git_root, "commit", "-q", "-m", "add broken submodule")

    wt, note = env.ensure_root("t1")

    assert note == ""
    assert wt == git_root / ".drcode" / "worktrees" / "t1"
    assert wt.is_dir()
    assert events and events[0][0] == "t1"
    assert events[0][1].startswith("Warning: submodule init failed:")


def test_ensure_root_submodule_init_without_event_log(
    git_root: Path,
    isolated_settings: ProjectSettings,
    submodule_repo: Path,
    file_protocol_ok: None,
) -> None:
    """event_log is a best-effort sink: submodule init runs (and succeeds)
    even with no sink wired."""
    env = TaskEnvironment(git_root, isolated_settings)
    _add_submodule(git_root, submodule_repo)

    wt, note = env.ensure_root("t1")

    assert note == ""
    assert (wt / "libs" / "sub" / "lib.txt").is_file()


# -- node_modules provisioning in a fresh worktree -----------------------------------

_PACKAGE_JSON = '{"name":"testproj","version":"0.0.0"}'
_LOCK_BYTES = b'{"lockfileVersion":3,"packages":{}}'

_PM_NAMES = {"npm", "pnpm", "yarn", "bun"}


def _commit_package_files(
    git_root: Path,
    *,
    package_json: bool = True,
    lockfile: str | None = "package-lock.json",
    lock_bytes: bytes = _LOCK_BYTES,
) -> None:
    """Track (and commit) the JS project files so a fresh worktree gets
    them checked out — the provisioning step only sees tracked content.
    node_modules stays gitignored (as in any real JS project) so a
    pre-created one is never committed into the worktree."""
    ignore = git_root / ".gitignore"
    ignore.write_text(ignore.read_text() + "node_modules/\n")
    if package_json:
        (git_root / "package.json").write_text(_PACKAGE_JSON)
    if lockfile is not None:
        (git_root / lockfile).write_bytes(lock_bytes)
    _git(git_root, "add", "-A")
    _git(git_root, "commit", "-q", "-m", "js project files")


def _patch_pm_run(
    monkeypatch: pytest.MonkeyPatch,
    *,
    returncode: int = 0,
    stderr: str = "",
    side_effect=None,
) -> list[tuple[list[str], Path | None]]:
    """Intercept the package-manager launch inside
    `_provision_node_modules` while letting every other subprocess.run
    (the git plumbing of ensure_root itself) through to the real one.
    Returns the recorded (cmd, cwd) calls."""
    calls: list[tuple[list[str], Path | None]] = []
    real_run = subprocess.run
    module = subprocess

    def fake_run(cmd, *args, **kwargs):
        if cmd and cmd[0] in _PM_NAMES:
            calls.append((list(cmd), kwargs.get("cwd")))
            if side_effect is not None:
                return side_effect(cmd, *args, **kwargs)
            return subprocess.CompletedProcess(cmd, returncode, "", stderr)
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(module, "run", fake_run)
    return calls


def test_ensure_root_without_package_json_skips_provisioning(
    git_root: Path,
    isolated_settings: ProjectSettings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Not a JS project: the step is a silent no-op — no node_modules
    appears in the worktree, no event is emitted (even though the main
    checkout happens to carry a node_modules directory)."""
    (git_root / "node_modules").mkdir()
    (git_root / "node_modules" / "lib.js").write_text("x")
    events: list[tuple[str, str]] = []
    env = TaskEnvironment(git_root, isolated_settings)
    env.event_log = lambda task_id, text: events.append((task_id, text))
    calls = _patch_pm_run(monkeypatch)

    wt, note = env.ensure_root("t1")

    assert note == ""
    assert not (wt / "node_modules").exists()
    assert calls == []
    assert not any("node_modules" in text for _, text in events)


def test_ensure_root_node_modules_symlink_on_matching_lockfile(
    git_root: Path,
    isolated_settings: ProjectSettings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fast path: the main checkout's node_modules was built from the
    SAME lockfile bytes — the fresh worktree gets a directory symlink to
    it (never a copy), and no package manager is launched."""
    (git_root / "node_modules").mkdir()
    (git_root / "node_modules" / "lib.js").write_text("dep")
    _commit_package_files(git_root)
    events: list[tuple[str, str]] = []
    env = TaskEnvironment(git_root, isolated_settings)
    env.event_log = lambda task_id, text: events.append((task_id, text))
    calls = _patch_pm_run(monkeypatch)

    wt, note = env.ensure_root("t1")

    assert note == ""
    nm = wt / "node_modules"
    assert nm.is_symlink() and nm.is_dir()
    assert (nm / "lib.js").read_text() == "dep"
    assert nm.resolve() == (git_root / "node_modules").resolve()
    assert calls == []  # no install ran
    node_events = [text for _, text in events if "node_modules" in text]
    assert len(node_events) == 1
    assert "symlink" in node_events[0]


def test_ensure_root_installs_when_lockfile_differs(
    git_root: Path,
    isolated_settings: ProjectSettings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lockfile mismatch: the main checkout's tree is stale — the
    dependencies are installed in the worktree itself via the package
    manager pinned to the lockfile, never symlinked."""
    (git_root / "node_modules").mkdir()
    (git_root / "node_modules" / "lib.js").write_text("dep")
    _commit_package_files(git_root)
    # The user's checkout drifted ahead: a modified (uncommitted)
    # lockfile whose tree no longer matches the committed one the
    # worktree was checked out from.
    (git_root / "package-lock.json").write_bytes(
        b'{"lockfileVersion":3,"drifted":true}'
    )
    events: list[tuple[str, str]] = []
    env = TaskEnvironment(git_root, isolated_settings)
    env.event_log = lambda task_id, text: events.append((task_id, text))
    calls = _patch_pm_run(monkeypatch)

    wt, note = env.ensure_root("t1")

    assert note == ""
    assert wt.is_dir()
    # The worktree's node_modules was NOT symlinked to the stale tree —
    # the (simulated) install ran there instead.
    assert not (wt / "node_modules").is_symlink()
    assert len(calls) == 1
    cmd, cwd = calls[0]
    assert cmd == ["npm", "ci"]
    assert cwd == wt
    node_events = [text for _, text in events if "node_modules" in text]
    assert node_events == ["node_modules installed via npm ci"]


def test_ensure_root_selects_package_manager_by_lockfile(
    git_root: Path,
    isolated_settings: ProjectSettings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pnpm project (pnpm-lock.yaml) installs via
    `pnpm install --frozen-lockfile` — the npm lockfile command never
    fires even though package.json is present."""
    _commit_package_files(
        git_root, lockfile="pnpm-lock.yaml", lock_bytes=b"lockfileVersion: '9.0'\n"
    )
    env = TaskEnvironment(git_root, isolated_settings)
    calls = _patch_pm_run(monkeypatch)

    wt, note = env.ensure_root("t1")

    assert note == ""
    cmd, cwd = calls[0]
    assert cmd == ["pnpm", "install", "--frozen-lockfile"]
    assert cwd == wt
    assert not (wt / "node_modules").is_symlink()


def test_ensure_root_install_failure_is_never_fatal(
    git_root: Path,
    isolated_settings: ProjectSettings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failing install never fails the activation: the worktree stays
    alive and the chat gets a `Warning:` service event with the return
    code and the tail of stderr."""
    _commit_package_files(git_root)
    events: list[tuple[str, str]] = []
    env = TaskEnvironment(git_root, isolated_settings)
    env.event_log = lambda task_id, text: events.append((task_id, text))
    calls = _patch_pm_run(
        monkeypatch, returncode=1, stderr="npm ERR! code E404\nnpm ERR! not found"
    )

    wt, note = env.ensure_root("t1")

    assert note == ""
    assert wt.is_dir()
    assert len(calls) == 1
    node_events = [text for _, text in events if "node_modules" in text]
    assert len(node_events) == 1
    assert node_events[0].startswith("Warning: node_modules install failed")
    assert "exited with code 1" in node_events[0]
    assert "npm ERR! not found" in node_events[0]


def test_ensure_root_install_timeout_is_never_fatal(
    git_root: Path,
    isolated_settings: ProjectSettings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A hung install surfaces as a `Warning:` service event after the
    timeout cap — the activation itself must not fail or hang."""
    _commit_package_files(git_root)
    events: list[tuple[str, str]] = []
    env = TaskEnvironment(git_root, isolated_settings)
    env.event_log = lambda task_id, text: events.append((task_id, text))

    def raise_timeout(cmd, *a, **kw):
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=600)

    calls = _patch_pm_run(monkeypatch, side_effect=raise_timeout)

    wt, note = env.ensure_root("t1")

    assert note == ""
    assert wt.is_dir()
    assert len(calls) == 1
    node_events = [text for _, text in events if "node_modules" in text]
    assert len(node_events) == 1
    assert node_events[0].startswith("Warning: node_modules install (npm) timed out")


def test_ensure_root_without_lockfile_skips_install(
    git_root: Path,
    isolated_settings: ProjectSettings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """package.json without any lockfile: nothing to pin an install to —
    the step skips with a service-event note (a bare `npm install` is
    deliberately never run)."""
    _commit_package_files(git_root, lockfile=None)
    events: list[tuple[str, str]] = []
    env = TaskEnvironment(git_root, isolated_settings)
    env.event_log = lambda task_id, text: events.append((task_id, text))
    calls = _patch_pm_run(monkeypatch)

    wt, note = env.ensure_root("t1")

    assert note == ""
    assert calls == []  # no bare install
    node_events = [text for _, text in events if "node_modules" in text]
    assert len(node_events) == 1
    assert "no package-manager lockfile" in node_events[0]
    assert not (wt / "node_modules").exists()


def test_ensure_root_existing_node_modules_not_overwritten(
    git_root: Path,
    isolated_settings: ProjectSettings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A worktree that already HAS node_modules (e.g. committed by the
    project) is never touched — no symlink, no install, no event."""
    (git_root / "node_modules").mkdir()
    (git_root / "node_modules" / "keep.txt").write_text("local state")
    (git_root / "package.json").write_text(_PACKAGE_JSON)
    (git_root / "package-lock.json").write_bytes(_LOCK_BYTES)
    _git(git_root, "add", "-A")
    _git(git_root, "commit", "-q", "-m", "js project with committed node_modules")
    events: list[tuple[str, str]] = []
    env = TaskEnvironment(git_root, isolated_settings)
    env.event_log = lambda task_id, text: events.append((task_id, text))
    calls = _patch_pm_run(monkeypatch)

    wt, note = env.ensure_root("t1")

    assert note == ""
    nm = wt / "node_modules"
    # The checked-out real directory survived as-is.
    assert nm.is_dir() and not nm.is_symlink()
    assert (nm / "keep.txt").read_text() == "local state"
    assert calls == []
    assert not any("node_modules" in text for _, text in events)
