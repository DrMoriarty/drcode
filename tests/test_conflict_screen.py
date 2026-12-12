"""Tests for the manual conflict-resolution layer: the zdiff3 hunk model
(`drcode.conflict` — parsing, per-hunk ours/theirs/both, whole-file side
taking for the markerless kinds, the engine-backed commit/abort) and the
TUI ConflictScreen flow (Ctrl+M entry, hunk resolution, armed commit,
refusals, the needs_human fallback markers).

Everything runs against real throwaway git repositories — no network,
no models (the conflict layer is deliberately LLM-free)."""

from __future__ import annotations

import subprocess
import threading
from pathlib import Path

import pytest
from rich.cells import cell_len
from textual.content import Content
from textual.widgets import Label, Static

from drcode import merge_engine as me
from drcode import merge_resolver
from drcode.conflict import (
    ConflictWorktree,
    DiffStat,
    diff_output,
    parse_hunks,
)
from drcode.merge_resolver import CheckResult
from drcode.models import TaskStatus, VerificationStatus
from drcode.settings import ProjectSettings, ProjectSettingsStore, TaskIsolation
from drcode.task_env import TaskEnvironment, branch_for
from drcode.task_manager import TaskManager
from drcode.tui.app import DrCodeApp
from drcode.tui.merge_screen import (
    CheckDetailsScreen,
    ConflictScreen,
    DiffStatItem,
    _diffstat_row_text,
    _elide_middle,
)
from tests.network_mocks import wait_until

# -- shared fixtures (mirroring tests/test_merge_engine.py / test_unmerged_reminder.py)


def _git(root: Path, *args: str, check: bool = True) -> str:
    proc = subprocess.run(
        ["git", *args], cwd=root, capture_output=True, text=True, check=False
    )
    if check:
        assert proc.returncode == 0, f"git {args}: {proc.stderr}"
    return proc.stdout


@pytest.fixture
def repo(project_root: Path) -> Path:
    """A git repository on `main` with one commit (the merge base)."""
    _git(project_root, "init", "-q", "-b", "main")
    _git(project_root, "config", "user.email", "test@example.com")
    _git(project_root, "config", "user.name", "Test")
    (project_root / "app.py").write_text("a\nb\nc\n")
    # An AGENTS.md on disk suppresses the startup offer dialog (it would
    # sit on top of the screen stack and eat the key presses).
    (project_root / "AGENTS.md").write_text("# AGENTS\n")
    _git(project_root, "add", "-A")
    _git(project_root, "commit", "-qm", "base")
    return project_root


def _parked_content_conflict(repo: Path, task_id: str) -> tuple[TaskEnvironment, Path]:
    """A real conflicted merge parked in the task's worktree the way the
    engine leaves it (zdiff3 markers, rerere/identical resolvers on)."""
    env = TaskEnvironment(repo, ProjectSettings(task_isolation=TaskIsolation.WORKTREE))
    wt = repo / ".drcode" / "worktrees" / task_id
    _git(repo, "worktree", "add", str(wt), "-b", branch_for(task_id), "HEAD")
    (wt / "app.py").write_text("a\nTASK\nc\n")
    _git(wt, "commit", "-qam", "task edit")
    (repo / "app.py").write_text("a\nMAIN\nc\n")
    _git(repo, "commit", "-qam", "main edit")
    report = me.merge_base_into_worktree(repo, task_id, wt, "main", save=True)
    assert report.ok and report.conflicted
    return env, wt


# -- the hunk model ---------------------------------------------------------------


def test_parse_hunks_zdiff3_sections() -> None:
    text = (
        "before\n"
        "<<<<<<< ours: app.py\n"
        "TASK\n"
        "||||||| merge base: app.py\n"
        "OLD\n"
        "=======\n"
        "MAIN\n"
        ">>>>>>> main\n"
        "after\n"
    )
    hunks = parse_hunks(text)
    assert len(hunks) == 1
    hunk = hunks[0]
    assert hunk.ours == ["TASK"]
    assert hunk.base == ["OLD"]
    assert hunk.theirs == ["MAIN"]
    assert hunk.head_label == "ours: app.py"
    assert hunk.tail_label == "main"
    assert hunk.start == 1 and hunk.end == 8  # the full marker block


def test_parse_hunks_plain_style_and_unterminated_tail() -> None:
    text = "<<<<<<< ours\nA\n=======\nB\n>>>>>>> theirs\n<<<<<<< dangling"
    hunks = parse_hunks(text)
    assert len(hunks) == 1  # the unterminated tail is garbage, not a hunk
    assert hunks[0].ours == ["A"]
    assert hunks[0].base == []
    assert hunks[0].theirs == ["B"]


def test_parse_hunks_no_markers() -> None:
    assert parse_hunks("just\ncode\n") == []


# -- ConflictWorktree: hunk ops -----------------------------------------------------


def test_apply_hunk_choices_stage_when_marker_free(repo: Path) -> None:
    _env, wt = _parked_content_conflict(repo, "t1")
    w = ConflictWorktree(repo, "t1", wt)
    states = w.file_states()
    assert [s.path for s in states] == ["app.py"]
    state = states[0]
    assert state.unmerged and state.hunks == 1

    content = w.read_file("app.py")
    assert content is not None
    hunk = parse_hunks(content)[0]

    ok, _ = w.apply_hunk("app.py", hunk, "ours")
    assert ok
    assert (wt / "app.py").read_text() == "a\nTASK\nc\n"
    # Marker-free: staged — the index holds no unmerged entry anymore.
    assert _git(wt, "ls-files", "-u").strip() == ""

    # Start over for theirs/both: re-apply on a fresh parse each time.
    for choice, expected in (
        ("theirs", "a\nMAIN\nc\n"),
        ("both", "a\nTASK\nMAIN\nc\n"),
    ):
        me.abort(wt)
        me.merge_base_into_worktree(repo, "t1", wt, "main")
        content = w.read_file("app.py")
        assert content is not None
        ok, _ = w.apply_hunk("app.py", parse_hunks(content)[0], choice)
        assert ok
        assert (wt / "app.py").read_text() == expected


def test_apply_hunk_refuses_stale_hunk(repo: Path) -> None:
    _env, wt = _parked_content_conflict(repo, "t1")
    w = ConflictWorktree(repo, "t1", wt)
    # A hunk parsed from the WRONG file content must not hit wrong lines.
    bogus = parse_hunks("<<<<<<< x\nA\n=======\nB\n>>>>>>> y\n")[0]
    ok, message = w.apply_hunk("app.py", bogus, "ours")
    assert not ok
    assert "changed on disk" in message


def test_take_side_materializes_stages_for_modify_delete(repo: Path) -> None:
    """A modify-delete conflict (no markers): the side is materialized
    from the triage report's stage blobs — or recorded as a deletion."""
    wt = repo / ".drcode" / "worktrees" / "t2"
    _git(repo, "worktree", "add", str(wt), "-b", branch_for("t2"), "HEAD")
    (wt / "app.py").write_text("a\nTASK\nc\n")
    _git(wt, "commit", "-qam", "task edit")
    (repo / "app.py").write_text("a\nMAIN\nc\n")
    _git(repo, "commit", "-qam", "main edits app.py")
    _git(wt, "rm", "app.py")
    _git(wt, "commit", "-qam", "task deletes app.py")
    report = me.merge_base_into_worktree(repo, "t2", wt, "main")
    assert report.ok and report.conflicted
    entry = report.remaining[0]
    assert entry.kind == me.MODIFY_DELETE

    w = ConflictWorktree(repo, "t2", wt, report=report)
    # take theirs (the base side kept the file): materialized from the blob.
    ok, _ = w.take_side("app.py", "theirs")
    assert ok
    assert (wt / "app.py").read_text() == "a\nMAIN\nc\n"
    assert _git(wt, "ls-files", "-u").strip() == ""
    assert all(s.resolved for s in w.file_states())

    # And the delete side: `git rm` records it, the path resolves too.
    me.abort(wt)
    report2 = me.merge_base_into_worktree(repo, "t2", wt, "main")
    assert report2.conflicted
    w.report = report2
    ok, _ = w.take_side("app.py", "ours")
    assert ok
    assert not (wt / "app.py").exists()
    assert all(s.resolved for s in w.file_states())

    with pytest.raises(ValueError):
        w.take_side("app.py", "both")


def test_commit_refuses_then_succeeds(repo: Path) -> None:
    _env, wt = _parked_content_conflict(repo, "t3")
    w = ConflictWorktree(repo, "t3", wt)
    # The engine guard: nothing commits while unmerged paths remain.
    ok, message = w.commit("should not land")
    assert not ok
    assert "remain" in message
    assert me.in_progress(wt)

    content = w.read_file("app.py")
    assert content is not None
    ok, _ = w.apply_hunk("app.py", parse_hunks(content)[0], "theirs")
    assert ok
    ok, _ = w.commit("Merge main into drcode/t3: resolve conflicts (manual)")
    assert ok
    assert not me.in_progress(wt)
    # The resolution landed on the task branch and the merge into the
    # base is a fast-forward — the contract holds.
    assert me.is_fast_forward(repo, branch_for("t3"), "main")
    assert "MAIN" in _git(wt, "show", "HEAD:app.py")


def test_abort_rolls_back(repo: Path) -> None:
    _env, wt = _parked_content_conflict(repo, "t4")
    w = ConflictWorktree(repo, "t4", wt)
    ok, _ = w.abort()
    assert ok
    assert not me.in_progress(wt)
    assert (wt / "app.py").read_text() == "a\nTASK\nc\n"


def test_numstat_parses_counts_and_binary(repo: Path) -> None:
    """`git diff --numstat` parsing: text files carry their ±line counts,
    binary files (git reports `-\\t-\\t<path>`) flag as binary, and a
    failed git call (an unknown rev) yields an empty list."""
    _env, wt = _branch_with_work(repo, "t9")
    (wt / "code.py").write_text("x\ny\n")
    (wt / "logo.bin").write_bytes(b"\x00\x01\x02")
    _git(wt, "add", "-A")
    _git(wt, "commit", "-qm", "mixed edit")
    w = ConflictWorktree(repo, "t9", wt)
    stats = w.numstat("main", branch_for("t9"), cwd=repo)
    by = {s.path: s for s in stats}
    assert by["fix.txt"].added == 1 and by["fix.txt"].deleted == 0
    assert by["code.py"].added == 2 and by["code.py"].deleted == 0
    assert by["logo.bin"].binary
    # A failing git call (unknown rev) is an empty list, not a crash.
    assert w.numstat("main", "no-such-branch", cwd=repo) == []


def test_diff_output_returns_unified_diff_and_none_on_failure(repo: Path) -> None:
    """`diff_output`: the full unified diff behind a numstat row (+/- lines
    present), and None — not a crash — when git fails (an unknown rev)."""
    _env, _wt = _branch_with_work(repo, "t-diff")
    text = diff_output(repo, "main", branch_for("t-diff"), "--", "fix.txt")
    assert text is not None
    lines = text.splitlines()
    assert any(line.startswith("@@") for line in lines)
    assert "+fixed" in lines
    assert diff_output(repo, "main", "no-such-branch", "--", "fix.txt") is None


# -- TaskEnvironment.ff_merge_branch (the user-triggered ff-merge) -------------------


def _branch_with_work(repo: Path, task_id: str) -> tuple[TaskEnvironment, Path]:
    """A task worktree on `drcode/<id>` holding one commit the main
    checkout lacks (no conflict — the branch is simply ahead)."""
    env = TaskEnvironment(repo, ProjectSettings(task_isolation=TaskIsolation.WORKTREE))
    wt, _note = env.ensure_root(task_id)
    (wt / "fix.txt").write_text("fixed\n")
    _git(wt, "add", "-A")
    _git(wt, "commit", "-qm", f"fix for {task_id}")
    return env, wt


def test_ff_merge_branch_fast_forwards_main_checkout(repo: Path) -> None:
    env, _wt = _branch_with_work(repo, "t5")
    assert env.unmerged_commits("t5") == 1
    ok, _out = env.ff_merge_branch("t5")
    assert ok
    assert (repo / "fix.txt").read_text() == "fixed\n"
    assert env.unmerged_commits("t5") == 0


def test_ff_merge_branch_refuses_when_base_moved(repo: Path) -> None:
    env, _wt = _branch_with_work(repo, "t5")
    # The base moves ahead while the task branch sits unmerged: a ff is
    # no longer possible — the refusal must leave the checkout untouched
    # (no merge commit, no conflict to resolve in the user's tree).
    (repo / "app.py").write_text("a\nMAIN NEWER\nc\n")
    _git(repo, "commit", "-qam", "main moves on")
    main_head = _git(repo, "rev-parse", "HEAD").strip()
    ok, out = env.ff_merge_branch("t5")
    assert not ok
    assert out  # git names the refusal for the error toast
    assert not (repo / "fix.txt").exists()
    assert _git(repo, "rev-parse", "HEAD").strip() == main_head
    assert env.unmerged_commits("t5") == 1


def test_ff_merge_branch_without_branch_or_isolation(repo: Path) -> None:
    env = TaskEnvironment(repo, ProjectSettings(task_isolation=TaskIsolation.WORKTREE))
    ok, out = env.ff_merge_branch("ghost")
    assert not ok
    assert "does not exist" in out
    off = TaskEnvironment(repo, ProjectSettings(task_isolation=TaskIsolation.OFF))
    ok, out = off.ff_merge_branch("t5")
    assert not ok
    assert "isolation" in out


# -- untracked-collision pre-processing before the ff-merge --------------------------


def test_ff_merge_clears_identical_untracked_collision(repo: Path) -> None:
    env, wt = _branch_with_work(repo, "t6")
    # The "file conflicts with itself" case: a copy of a file the branch
    # commits exists in the main checkout as untracked (it was copied
    # into the worktree and committed there) — the raw merge refuses.
    artifact = repo / "output" / "playwright"
    artifact.mkdir(parents=True)
    (artifact / "ctx-stats.png").write_bytes(b"png-bytes")
    (wt / "output" / "playwright").mkdir(parents=True)
    (wt / "output" / "playwright" / "ctx-stats.png").write_bytes(b"png-bytes")
    _git(wt, "add", "-A")
    _git(wt, "commit", "-qm", "add artifacts")
    ok, raw = env.ff_merge_branch("t6")
    assert not ok
    assert "untracked working tree files" in raw
    # The pre-processing clears exactly the identical copy and the ff
    # then succeeds — git restores the same bytes from the repository.
    removed, differing = env.clear_identical_untracked_for_ff("t6")
    assert removed == ["output/playwright/ctx-stats.png"]
    assert differing == []
    ok, _out = env.ff_merge_branch("t6")
    assert ok
    assert (artifact / "ctx-stats.png").read_bytes() == b"png-bytes"


def test_ff_merge_refuses_on_differing_untracked(repo: Path) -> None:
    env, wt = _branch_with_work(repo, "t7")
    # An untracked file whose content DIFFERS from the branch version:
    # never removed, the merge must not run — the caller refuses and
    # asks for a manual move/remove.
    out = repo / "output"
    out.mkdir()
    (out / "report.txt").write_text("user's own version\n")
    (wt / "output").mkdir()
    (wt / "output" / "report.txt").write_text("branch version\n")
    _git(wt, "add", "-A")
    _git(wt, "commit", "-qm", "add report")
    removed, differing = env.clear_identical_untracked_for_ff("t7")
    assert removed == []
    assert differing == ["output/report.txt"]
    assert (out / "report.txt").read_text() == "user's own version\n"


def test_ff_merge_collision_helper_skips_tracked_files(repo: Path) -> None:
    env, wt = _branch_with_work(repo, "t8")
    # A file TRACKED in the main checkout with local modifications, also
    # changed on the branch: not the helper's business — untouched.
    (repo / "app.py").write_text("a\nDIRTY\nc\n")
    (wt / "app.py").write_text("a\nBRANCH\nc\n")
    _git(wt, "commit", "-qam", "branch edit")
    removed, differing = env.clear_identical_untracked_for_ff("t8")
    assert removed == []
    assert differing == []
    assert (repo / "app.py").read_text() == "a\nDIRTY\nc\n"


def test_ff_merge_collision_helper_without_branch_or_isolation(repo: Path) -> None:
    env = TaskEnvironment(repo, ProjectSettings(task_isolation=TaskIsolation.WORKTREE))
    assert env.clear_identical_untracked_for_ff("ghost") == ([], [])
    off = TaskEnvironment(repo, ProjectSettings(task_isolation=TaskIsolation.OFF))
    assert off.clear_identical_untracked_for_ff("t5") == ([], [])


# -- the TUI screen -----------------------------------------------------------------


@pytest.fixture
def configured_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """A configured (but never contacted) model endpoint — suppresses the
    first-start ModelSetupDialog so the app mounts straight into the
    pipeline state under test."""
    monkeypatch.setenv("DRCODE_MODEL", "mock-model")
    monkeypatch.setenv("DRCODE_API_KEY", "mock-key")
    monkeypatch.setenv("DRCODE_BASE_URL", "http://127.0.0.1:1/v1")


@pytest.fixture
def isolated(repo: Path) -> Path:
    """The git repo with worktree isolation persisted (an app picks it up)."""
    ProjectSettingsStore(repo).save(
        ProjectSettings(task_isolation=TaskIsolation.WORKTREE)
    )
    return repo


async def test_screen_resolves_hunk_and_commits(
    isolated: Path, configured_env: None
) -> None:
    """Ctrl+M on the viewed task opens the screen on the parked conflict;
    `o` resolves the hunk (staged, marker-free), and the double-press
    `s` commits the resolution on the task branch — after which the
    merge into the base is a fast-forward."""
    manager = TaskManager(isolated)
    task = manager.create("Fix app", "fix the app")
    # Hold: the pipeline must never develop this task during the test
    # (a fresh task carries its prompt as pending input).
    manager.set_hold(task.id, on=True)
    _env, wt = _parked_content_conflict(isolated, task.id)
    app = DrCodeApp(isolated)
    async with app.run_test() as pilot:
        await pilot.pause()
        app.view_task(task.id)
        await pilot.pause()

        await pilot.press("ctrl+m")
        await wait_until(
            lambda: isinstance(app.screen, ConflictScreen),
            pilot=pilot,
            what="conflict screen open",
        )
        screen = app.screen
        assert isinstance(screen, ConflictScreen)
        await wait_until(
            lambda: (
                screen.wt is not None
                and bool(screen.files_list.children)
                and screen.view.current_hunk() is not None
            ),
            pilot=pilot,
            what="conflict screen prepared",
        )
        assert screen.view.current_hunk() is not None
        # The conflict mode's list shows conflict states, not numstat —
        # the summary line stays empty there.
        assert str(screen.files_summary.content) == ""

        await pilot.press("o")
        await wait_until(
            lambda: _git(wt, "ls-files", "-u").strip() == "",
            pilot=pilot,
            what="hunk resolved and staged",
        )
        assert (wt / "app.py").read_text() == "a\nTASK\nc\n"

        # Armed commit: the first press only arms, the second commits.
        await pilot.press("s")
        await pilot.pause()
        assert me.in_progress(wt)
        await pilot.press("s")
        await wait_until(
            lambda: not me.in_progress(wt),
            pilot=pilot,
            what="resolution committed",
        )
        assert "Merge branch" in _git(wt, "log", "--oneline", "-1") or "Merge main" in (
            _git(wt, "log", "--oneline", "-1")
        )
        assert me.is_fast_forward(isolated, branch_for(task.id), "main")
        reloaded = TaskManager(isolated).get(task.id)
        assert reloaded.needs_human is False


async def test_commit_refused_while_conflicts_remain(
    isolated: Path, configured_env: None
) -> None:
    """The engine guard holds through the UI: with an untouched hunk the
    armed commit is refused and the merge stays parked."""
    manager = TaskManager(isolated)
    task = manager.create("Fix app", "fix the app")
    manager.set_hold(task.id, on=True)
    _env, wt = _parked_content_conflict(isolated, task.id)
    app = DrCodeApp(isolated)
    async with app.run_test() as pilot:
        await pilot.pause()
        app.view_task(task.id)
        await pilot.press("ctrl+m")
        await wait_until(
            lambda: isinstance(app.screen, ConflictScreen),
            pilot=pilot,
            what="conflict screen open",
        )
        screen = app.screen
        assert isinstance(screen, ConflictScreen)
        await wait_until(
            lambda: screen.wt is not None and bool(screen.files_list.children),
            pilot=pilot,
            what="conflict screen prepared",
        )
        await pilot.press("s")
        await pilot.press("s")
        await pilot.pause()
        await pilot.pause()
        assert me.in_progress(wt)
        # The file is untouched — nothing was committed behind the
        # user's back.
        assert "<<<<<<<" in (wt / "app.py").read_text()


async def test_dirty_worktree_refusal_is_visible_and_recoverable(
    isolated: Path, configured_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The c3b17718 incident class: a dirty task worktree refuses the
    prepare — the reason must be visible in the files pane, in the s
    toast and in the task's chat (a service event that outlives the
    screen), the merge keys must go dead, and committing the dirty file
    plus `r` must recover the screen into the parked-conflict state."""
    manager = TaskManager(isolated)
    task = manager.create("Fix app", "fix the app")
    manager.set_hold(task.id, on=True)
    wt = isolated / ".drcode" / "worktrees" / task.id
    _git(isolated, "worktree", "add", str(wt), "-b", branch_for(task.id), "HEAD")
    (wt / "app.py").write_text("a\nTASK\nc\n")
    _git(wt, "commit", "-qam", "task edit")
    (isolated / "app.py").write_text("a\nMAIN\nc\n")
    _git(isolated, "commit", "-qam", "main edit")
    # The blocker itself: an UNCOMMITTED tracked change in the worktree.
    (wt / "app.py").write_text("a\nTASK\nuncommitted\nc\n")

    app = DrCodeApp(isolated)
    async with app.run_test() as pilot:
        await pilot.pause()
        app.view_task(task.id)
        # The incident's entry path: an unmerged task opens the screen
        # (the Ctrl+M candidate gate reads the 10 s poll's cached
        # mergedness — open_merge_for is what that gate funnels into).
        app.open_merge_for(task.id)
        await wait_until(
            lambda: isinstance(app.screen, ConflictScreen),
            pilot=pilot,
            what="conflict screen open",
        )
        screen = app.screen
        assert isinstance(screen, ConflictScreen)
        await wait_until(
            lambda: screen._refusal is not None,
            pilot=pilot,
            what="prepare refused with a reason",
        )
        refusal = screen._refusal or ""
        assert "uncommitted changes" in refusal
        assert "app.py" in refusal
        assert "git restore" in refusal
        # The pane carries the reason, visible and marker-free; the file
        # list makes way for it.
        panel = screen.refusal_panel
        assert "visible" in panel.classes
        assert "app.py" in str(panel.content)
        assert not screen.files_list.children
        # Every merge key is dead; s (it names the reason), the re-check
        # and esc stay live.
        assert screen.check_action("resolve", ()) is False
        assert screen.check_action("verify", ()) is False
        assert screen.check_action("auto_resolve", ()) is False
        assert screen.check_action("ff_merge", ()) is False
        assert screen.check_action("abort_merge", ()) is False
        assert screen.check_action("commit", ()) is True
        assert screen.check_action("refresh_state", ()) is True
        assert screen.check_action("close", ()) is True

        # The service event persists on the task — readable in the chat
        # without ever opening the screen again.
        reloaded = TaskManager(isolated).get(task.id)
        assert any(
            "Merge refused" in e.text and "uncommitted changes" in e.text
            for e in reloaded.events
        )

        # The s toast names the reason instead of a bare "no merge".
        toasts: list[str] = []
        monkeypatch.setattr(
            screen, "notify", lambda message, **_: toasts.append(str(message))
        )
        await pilot.press("s")
        await pilot.pause()
        assert any(
            t.startswith("No merge is in progress") and "uncommitted" in t
            for t in toasts
        ), toasts
        assert not me.in_progress(wt)

        # The way out: commit the dirty change, press r — the prepare
        # re-runs and parks the conflict as usual.
        _git(wt, "commit", "-qam", "task dirty edit")
        await pilot.press("r")
        await wait_until(
            lambda: (
                screen._refusal is None
                and screen.wt is not None
                and me.in_progress(screen.wt.worktree)
            ),
            pilot=pilot,
            what="prepare recovered into the parked conflict",
        )
        assert "<<<<<<<" in (wt / "app.py").read_text()


async def test_needs_human_task_opens_screen_without_parked_merge(
    isolated: Path, configured_env: None
) -> None:
    """The fallback flag is an entry of its own: a `needs_human` task
    whose merge is not parked (a crash after the resolver gave up)
    still opens the screen — the prepare worker deploys the conflict."""
    manager = TaskManager(isolated)
    task = manager.create("Fix app", "fix the app")
    manager.set_hold(task.id, on=True)
    env = TaskEnvironment(
        isolated, ProjectSettings(task_isolation=TaskIsolation.WORKTREE)
    )
    wt, _note = env.ensure_root(task.id)
    (wt / "app.py").write_text("a\nTASK\nc\n")
    _git(wt, "commit", "-qam", "task edit")
    (isolated / "app.py").write_text("a\nMAIN\nc\n")
    _git(isolated, "commit", "-qam", "main edit")
    task.needs_human = True
    task.touch()
    manager.storage.save(task)

    app = DrCodeApp(isolated)
    async with app.run_test() as pilot:
        await pilot.pause()
        # The sidebar carries the persistent ✋ fallback marker.
        assert "✋" in app._task_row_text(manager.get(task.id))
        app.view_task(task.id)
        await pilot.press("ctrl+m")
        await wait_until(
            lambda: isinstance(app.screen, ConflictScreen),
            pilot=pilot,
            what="conflict screen open",
        )
        screen = app.screen
        assert isinstance(screen, ConflictScreen)
        await wait_until(
            lambda: screen.wt is not None and me.in_progress(screen.wt.worktree),
            pilot=pilot,
            what="conflict deployed by prepare",
        )


async def test_ctrl_m_without_conflicts_is_a_noop_toast(
    isolated: Path, configured_env: None
) -> None:
    """A healthy task: Ctrl+M does not open the screen (nothing to
    resolve) — the app stays on the main screen."""
    manager = TaskManager(isolated)
    task = manager.create("Nothing to merge", "plain task")
    manager.set_hold(task.id, on=True)
    app = DrCodeApp(isolated)
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("ctrl+m")
        await pilot.pause()
        assert not isinstance(app.screen, ConflictScreen)


async def test_screen_close(isolated: Path, configured_env: None) -> None:
    """ESC closes the screen; the parked merge stays exactly as it was."""
    manager = TaskManager(isolated)
    task = manager.create("Fix app", "fix the app")
    manager.set_hold(task.id, on=True)
    _env, wt = _parked_content_conflict(isolated, task.id)
    app = DrCodeApp(isolated)
    async with app.run_test() as pilot:
        await pilot.pause()
        app.view_task(task.id)
        await pilot.press("ctrl+m")
        await wait_until(
            lambda: isinstance(app.screen, ConflictScreen),
            pilot=pilot,
            what="conflict screen open",
        )
        screen = app.screen
        assert isinstance(screen, ConflictScreen)
        await wait_until(
            lambda: screen.wt is not None, pilot=pilot, what="screen prepared"
        )
        await pilot.press("escape")
        await pilot.pause()
        assert not isinstance(app.screen, ConflictScreen)
        assert me.in_progress(wt)
        assert task.status is TaskStatus.HOLD  # the screen touches no status


# -- the verification report (merge_resolver helpers) --------------------------------


def _canned_results() -> tuple[list[CheckResult], CheckResult]:
    """One funnel run: compile ok, ruff FAILED, pyright skipped (with
    its explanatory output), the test suite FAILED."""
    checks = [
        CheckResult(
            name="compile (py_compile of tracked .py files)", ok=True, output=""
        ),
        CheckResult(name="ruff check", ok=False, output="app.py:1:1: F401 unused"),
        CheckResult(name="pyright", ok=True, skipped=True, output="no node / npx"),
    ]
    tests = CheckResult(
        name="test suite (pytest -q -x)",
        ok=False,
        output="FAILED tests/test_app.py::test_x - assert False",
    )
    return checks, tests


def test_failed_names_lists_real_failures_only() -> None:
    checks, tests = _canned_results()
    assert merge_resolver.failed_names([*checks, tests]) == [
        "ruff check",
        "test suite (pytest -q -x)",
    ]


def test_format_verify_report_carries_full_output() -> None:
    checks, tests = _canned_results()
    text = merge_resolver.format_verify_report(checks, tests)
    assert "Conflict resolution verification: FAILED" in text
    assert "failed checks: ruff check, test suite (pytest -q -x)" in text
    assert "app.py:1:1: F401 unused" in text  # the full ruff output
    assert "assert False" in text  # the full pytest output
    assert "no node / npx" in text  # skipped checks keep their explanation
    # A clean (or fully skipped) run reads PASSED and names nothing.
    ok_text = merge_resolver.format_verify_report(
        [CheckResult(name="ruff check", ok=True, skipped=True, output="ruff missing")],
        CheckResult(name="test suite (pytest -q -x)", ok=True),
    )
    assert "PASSED" in ok_text
    assert "failed checks" not in ok_text


def test_save_verify_report_overwrites_per_run(tmp_path: Path) -> None:
    checks, tests = _canned_results()
    path = merge_resolver.save_verify_report(tmp_path, "t1", checks, tests)
    assert path == tmp_path / ".drcode" / "merge_reports" / "t1-verify.txt"
    assert path is not None
    assert "F401" in path.read_text()
    # The next `v` run rewrites the report in place — with a clean run.
    merge_resolver.save_verify_report(
        tmp_path,
        "t1",
        [
            CheckResult(
                name="compile (py_compile of tracked .py files)", ok=True, output=""
            ),
            CheckResult(name="ruff check", ok=True),
        ],
        CheckResult(name="test suite (pytest -q -x)", ok=True),
    )
    rewritten = path.read_text()
    assert "assert False" not in rewritten
    assert "PASSED" in rewritten


def test_check_timings_persist_and_roll(tmp_path: Path) -> None:
    """The per-check rolling averages persist next to the verify report:
    the first save plants them, the next merges at 0.7 old / 0.3 new, a
    corrupted file is skipped (empty history, never fatal)."""
    assert merge_resolver.load_check_timings(tmp_path, "t1") == {}
    merge_resolver.save_check_timings(tmp_path, "t1", {"pytest": 100.0, "ruff": 2.0})
    assert merge_resolver.load_check_timings(tmp_path, "t1") == {
        "pytest": 100.0,
        "ruff": 2.0,
    }
    merge_resolver.save_check_timings(tmp_path, "t1", {"pytest": 200.0})
    timings = merge_resolver.load_check_timings(tmp_path, "t1")
    assert timings["pytest"] == pytest.approx(0.7 * 100.0 + 0.3 * 200.0)
    assert timings["ruff"] == 2.0
    path = merge_resolver.check_timings_path(tmp_path, "t1")
    assert path.name == "t1-verify-timings.json"
    path.write_text("{not json", encoding="utf-8")
    assert merge_resolver.load_check_timings(tmp_path, "t1") == {}


# -- the screen: failure toast, report file, details viewer ---------------------------


async def test_verify_failure_names_checks_writes_report_and_opens_details(
    isolated: Path, configured_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`v` with failing checks: the toast names them, the full funnel
    report is persisted next to the triage report, and `d` opens the
    details viewer on the first FAILED check — esc returns to the
    resolution state untouched."""
    manager = TaskManager(isolated)
    task = manager.create("Fix app", "fix the app")
    manager.set_hold(task.id, on=True)
    _env, wt = _parked_content_conflict(isolated, task.id)
    checks, tests = _canned_results()
    compile_c, ruff_c, pyright_c = checks
    monkeypatch.setattr(merge_resolver, "compile_check", lambda _wt: compile_c)
    monkeypatch.setattr(merge_resolver, "ruff_check", lambda _wt: ruff_c)
    monkeypatch.setattr(merge_resolver, "pyright_check", lambda _wt: pyright_c)
    monkeypatch.setattr(merge_resolver, "run_test_suite", lambda _wt: tests)
    app = DrCodeApp(isolated)

    def toasts() -> list[str]:
        return [n.message for n in app._notifications._notifications.values()]

    async with app.run_test() as pilot:
        await pilot.pause()
        app.view_task(task.id)
        await pilot.press("ctrl+m")
        await wait_until(
            lambda: isinstance(app.screen, ConflictScreen),
            pilot=pilot,
            what="conflict screen open",
        )
        screen = app.screen
        assert isinstance(screen, ConflictScreen)
        await wait_until(
            lambda: screen.wt is not None and bool(screen.files_list.children),
            pilot=pilot,
            what="conflict screen prepared",
        )

        await pilot.press("v")
        report = merge_resolver.verify_report_path(isolated, task.id)
        await wait_until(
            lambda: report.exists(), pilot=pilot, what="verify report written"
        )
        assert "F401" in report.read_text()
        assert "assert False" in report.read_text()
        # The toast names the failing checks by name (plus the report path).
        await wait_until(
            lambda: any(
                "Checks FAILED: ruff check, test suite (pytest -q -x)" in message
                and f"{task.id}-verify.txt" in message
                for message in toasts()
            ),
            pilot=pilot,
            what="named-failure toast",
        )
        # The panel stays a compact status list, but mentions the report.
        panel_text = str(screen.query_one("#merge-checks", Static).content)
        assert "ruff check: FAILED" in panel_text
        assert f"Full report: {report}" in panel_text

        # d opens the details viewer, defaulting to the first FAILED check.
        await pilot.press("d")
        await wait_until(
            lambda: isinstance(app.screen, CheckDetailsScreen),
            pilot=pilot,
            what="details viewer open",
        )
        details = app.screen
        assert isinstance(details, CheckDetailsScreen)
        assert details._checks[details._index].name == "ruff check"
        # [ / ] step through ALL checks, skipped included.
        await pilot.press("]")
        assert details._checks[details._index].name == "pyright"
        await pilot.press("]")
        assert details._checks[details._index].name == "test suite (pytest -q -x)"
        await pilot.press("]")
        assert details._checks[details._index].name.startswith("compile")
        # esc returns to the conflict screen — resolution state intact.
        await pilot.press("escape")
        await pilot.pause()
        assert app.screen is screen
        assert me.in_progress(wt)
        assert "<<<<<<<" in (wt / "app.py").read_text()


async def test_verify_shows_live_progress_and_persists_timings(
    isolated: Path, configured_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """While the funnel runs the #merge-checks panel shows the four
    stages live — a spinner line for the running check, pending markers
    for the rest, a percent/ETA footer — and after the run the measured
    durations are persisted as the rolling-average history (skipped
    checks excluded)."""
    manager = TaskManager(isolated)
    task = manager.create("Fix app", "fix the app")
    manager.set_hold(task.id, on=True)
    _env, _wt = _parked_content_conflict(isolated, task.id)
    checks, tests = _canned_results()
    compile_c, ruff_c, pyright_c = checks
    started = threading.Event()
    release = threading.Event()

    def slow_compile(_wt: Path) -> CheckResult:
        started.set()
        release.wait(10)
        return compile_c

    monkeypatch.setattr(merge_resolver, "compile_check", slow_compile)
    monkeypatch.setattr(merge_resolver, "ruff_check", lambda _wt: ruff_c)
    monkeypatch.setattr(merge_resolver, "pyright_check", lambda _wt: pyright_c)
    monkeypatch.setattr(merge_resolver, "run_test_suite", lambda _wt: tests)
    app = DrCodeApp(isolated)
    async with app.run_test() as pilot:
        await pilot.pause()
        app.view_task(task.id)
        await pilot.press("ctrl+m")
        await wait_until(
            lambda: isinstance(app.screen, ConflictScreen),
            pilot=pilot,
            what="conflict screen open",
        )
        screen = app.screen
        assert isinstance(screen, ConflictScreen)
        await wait_until(
            lambda: screen.wt is not None,
            pilot=pilot,
            what="screen prepared",
        )

        await pilot.press("v")
        # Mid-run: compile is blocked inside its thread, everything else
        # pending — the panel animates independently of the worker.
        await wait_until(
            lambda: started.is_set(), pilot=pilot, what="compile check running"
        )
        await pilot.pause()
        panel_text = str(screen.query_one("#merge-checks", Static).content)
        assert "Verification funnel:" in panel_text
        assert "] compile…" in panel_text  # the spinner line (any frame)
        assert "[ ] ruff check" in panel_text
        assert "[ ] pyright" in panel_text
        assert "[ ] test suite" in panel_text
        assert "ETA ~" in panel_text
        assert "%" in panel_text
        assert screen._checks_timer is not None  # the animation timer runs

        release.set()
        report = merge_resolver.verify_report_path(isolated, task.id)
        await wait_until(
            lambda: report.exists(), pilot=pilot, what="verify report written"
        )
        await wait_until(
            lambda: screen._checks_timer is None, pilot=pilot, what="timer stopped"
        )
        # The final panel is the static status list again…
        final_text = str(screen.query_one("#merge-checks", Static).content)
        assert "ruff check: FAILED" in final_text
        # …and the measured durations (skipped pyright excluded) landed
        # in the persisted rolling averages.
        timings = merge_resolver.load_check_timings(isolated, task.id)
        assert set(timings) == {"compile", "ruff", "pytest"}
        assert all(value > 0 for value in timings.values())


async def test_details_key_without_checks_and_report_key_without_file(
    isolated: Path, configured_env: None
) -> None:
    """`d` before any `v` run and `E` without a persisted report are
    polite no-op toasts — never crashes, never a half-open viewer."""
    manager = TaskManager(isolated)
    task = manager.create("Fix app", "fix the app")
    manager.set_hold(task.id, on=True)
    _env, _wt = _parked_content_conflict(isolated, task.id)
    app = DrCodeApp(isolated)
    async with app.run_test() as pilot:
        await pilot.pause()
        app.view_task(task.id)
        await pilot.press("ctrl+m")
        await wait_until(
            lambda: isinstance(app.screen, ConflictScreen),
            pilot=pilot,
            what="conflict screen open",
        )
        screen = app.screen
        assert isinstance(screen, ConflictScreen)
        await wait_until(
            lambda: screen.wt is not None, pilot=pilot, what="screen prepared"
        )
        await pilot.press("d")
        await pilot.pause()
        assert isinstance(app.screen, ConflictScreen)
        assert any(
            "No checks yet" in m
            for m in (n.message for n in app._notifications._notifications.values())
        )
        await pilot.press("E")
        await pilot.pause()
        assert isinstance(app.screen, ConflictScreen)
        assert any(
            "No report yet" in m
            for m in (n.message for n in app._notifications._notifications.values())
        )
        assert not isinstance(app.screen, CheckDetailsScreen)


# -- the ff-ready mode (nothing to resolve; f merges into the base) -------------------


def _finished_task_with_branch(repo: Path) -> tuple[str, Path]:
    """A completed PASSED task whose `drcode/<id>` branch holds one clean
    commit the main checkout lacks — the ff-ready screen scenario."""
    manager = TaskManager(repo)
    # TaskManager scaffolds an untracked .gitignore — track it BEFORE the
    # task branch diverges, or the ff-merge below refuses over it (in a
    # real repo the file is already committed).
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "gitignore")
    task = manager.create("Fix app", "fix the app")
    task.status = TaskStatus.COMPLETED
    task.verification = VerificationStatus.PASSED
    task.touch()
    manager.storage.save(task)
    env = TaskEnvironment(repo, ProjectSettings(task_isolation=TaskIsolation.WORKTREE))
    wt, _note = env.ensure_root(task.id)
    (wt / "fix.txt").write_text("fixed\n")
    _git(wt, "add", "-A")
    _git(wt, "commit", "-qm", "fix app")
    return task.id, wt


def _toasts(app: DrCodeApp) -> list[str]:
    return [n.message for n in app._notifications._notifications.values()]


def _numstat_rows(screen: ConflictScreen) -> dict[str, str]:
    """The DiffStatItem rows as path -> rendered text. Tolerates the
    one-frame window where a row is in the ListView but its Label child
    has not mounted yet (skipped — the caller waits for full rows)."""
    rows: dict[str, str] = {}
    for item in screen.files_list.children:
        if not (isinstance(item, DiffStatItem) and item.children):
            continue
        child = item.children[0]
        if isinstance(child, Label):
            rows[item.path] = str(child.content)
    return rows


async def test_ff_ready_screen_merges_into_base_and_clears_counter(
    isolated: Path, configured_env: None
) -> None:
    """The bug-example scenario: an unmerged task branch with nothing to
    resolve opens the screen in ff-ready mode; `f` fast-forwards the
    MAIN checkout to the task branch, the mergedness snapshot flips to
    "merged" (the header's ⎇ counter drains) and a further `f` is a
    no-op (check_action gates it off)."""
    task_id, _wt = _finished_task_with_branch(isolated)
    app = DrCodeApp(isolated)
    async with app.run_test() as pilot:
        await pilot.pause()
        app.view_task(task_id)
        await pilot.pause()
        await pilot.press("ctrl+m")
        await wait_until(
            lambda: isinstance(app.screen, ConflictScreen),
            pilot=pilot,
            what="conflict screen open",
        )
        screen = app.screen
        assert isinstance(screen, ConflictScreen)
        await wait_until(
            lambda: screen.wt is not None and screen._ff_ready,
            pilot=pilot,
            what="ff-ready state reached",
        )
        # Nothing to resolve: the resolution keys are gated off, the f
        # key is live, the footer names both facts.
        assert screen.check_action("resolve", ("ours",)) is False
        assert screen.check_action("commit", ()) is False
        assert screen.check_action("abort_merge", ()) is False
        assert screen.check_action("ff_merge", ()) is True
        footer = str(screen.query_one("#merge-footer", Static).content)
        assert "f merge into main (ff-only)" in footer
        assert "disabled — nothing to resolve" in footer

        await pilot.press("f")
        await wait_until(
            lambda: screen._ff_done,
            pilot=pilot,
            what="main checkout fast-forwarded",
        )
        assert (isolated / "fix.txt").exists()
        assert screen.check_action("ff_merge", ()) is False
        # A successful merge is the logical end of work: the screen
        # closes itself (the outcome toast outlives it).
        await wait_until(
            lambda: not isinstance(app.screen, ConflictScreen),
            pilot=pilot,
            what="merge screen auto-closed",
        )
        # Mergedness snapshot + header counter refreshed by the same pass.
        await wait_until(
            lambda: app._merge_state.get(task_id) == "merged",
            pilot=pilot,
            what="mergedness snapshot refreshed",
        )
        assert app._unmerged_completed_ids() == []
        # The service event records the merge.
        assert any(
            "ff-only" in event.text
            for event in TaskManager(isolated).get(task_id).events
        )


async def test_ff_ready_screen_lists_numstat_rows(
    isolated: Path, configured_env: None
) -> None:
    """The ff-ready screen shows WHAT the fast-forward would land in the
    base: one row per changed path with its ±line counts (binary files
    as `bin`) under the git-style summary line — the picture of the
    change size at the moment the f decision is made."""
    task_id, wt = _finished_task_with_branch(isolated)
    # Widen the branch's diff beyond the helper's single text file: a
    # tracked edit and a binary file.
    (wt / "app.py").write_text("a\nBRANCH\nc\nd\n")
    (wt / "logo.bin").write_bytes(b"\x00\x01\x02")
    _git(wt, "add", "-A")
    _git(wt, "commit", "-qm", "more work")

    app = DrCodeApp(isolated)
    async with app.run_test() as pilot:
        await pilot.pause()
        app.view_task(task_id)
        await pilot.pause()
        await pilot.press("ctrl+m")
        await wait_until(
            lambda: isinstance(app.screen, ConflictScreen),
            pilot=pilot,
            what="conflict screen open",
        )
        screen = app.screen
        assert isinstance(screen, ConflictScreen)
        await wait_until(
            lambda: (
                screen.wt is not None
                and screen._ff_ready
                and set(_numstat_rows(screen)) == {"fix.txt", "app.py", "logo.bin"}
            ),
            pilot=pilot,
            what="ff-ready numstat list filled",
        )
        rows = _numstat_rows(screen)
        assert set(rows) == {"fix.txt", "app.py", "logo.bin"}
        assert "+1" in rows["fix.txt"] and "−0" in rows["fix.txt"]
        assert "+2" in rows["app.py"] and "−1" in rows["app.py"]
        assert "bin" in rows["logo.bin"]
        summary = str(screen.files_summary.content)
        assert "3 files changed" in summary
        assert "3 (+)" in summary
        assert "1 (-)" in summary

        # Every rendered row fits the list's width — counts INCLUDED
        # (the regression this pins: eliding only to `width - padding`
        # pushed `  +N −M` fully past the right edge for every elided
        # row). Long paths are middle-elided, the counts stay visible.
        (wt / "very").mkdir()
        (wt / "very" / "deep").mkdir()
        (wt / "very" / "deep" / "nested").mkdir()
        long_name = "very/deep/nested/some_module_name_that_is_pretty_long_indeed.txt"
        (wt / long_name).write_text("x\n")
        _git(wt, "add", "-A")
        _git(wt, "commit", "-qm", "long path")
        await pilot.press("r")
        await wait_until(
            lambda: (
                screen._busy is None
                and not screen._preparing
                and long_name in _numstat_rows(screen)
            ),
            pilot=pilot,
            what="refreshed numstat list with the long path",
        )
        available = screen.files_list.size.width - 2  # ListItem padding 0 1
        for item in screen.files_list.children:
            if not (isinstance(item, DiffStatItem) and item.children):
                continue
            child = item.children[0]
            if not isinstance(child, Static):
                continue
            rendered = Content.from_markup(str(child.content))
            assert rendered.cell_length <= available, f"row clipped: {rendered.plain!r}"
        long_row = _numstat_rows(screen)[long_name]
        assert "…" in long_row  # the long path was actually elided
        assert "+1" in long_row and "−0" in long_row  # counts survive


def test_numstat_row_elides_long_path_middle() -> None:
    """A long path in the numstat list is middle-elided so the WHOLE row
    (path + separator + counts) fits the given cell budget: the counts
    stay intact, the file name's END (what distinguishes look-alike
    paths) stays visible."""
    long = "src/drcode/very/deep/nested/directory/structure/module_impl.py"
    max_row = 40
    row = _diffstat_row_text(DiffStat(path=long, added=1044, deleted=330), max_row)
    # The counts always fit and the visible tail is the file name.
    assert "+1044" in row and "−330" in row
    visible = Content.from_markup(row).plain
    path_part = visible.split("  +")[0]
    assert path_part.endswith("module_impl.py")
    # The path is cut in the MIDDLE, not cropped at the end.
    assert "…" in path_part
    assert path_part.startswith("src")
    # The whole visible row honors the budget (counts included — this
    # is what keeps `+N −M` from being clipped off the pane).
    assert Content.from_markup(row).cell_length <= max_row
    # A wide counts block eats into the PATH budget, never overflows:
    # 5-digit counts leave a 4-cell path minimum and the row still fits.
    wide = _diffstat_row_text(DiffStat(path=long, added=12345, deleted=67890), 24)
    assert "+12345" in wide and "−67890" in wide
    assert Content.from_markup(wide).cell_length <= 24
    # Short paths are shown verbatim.
    assert (
        _diffstat_row_text(DiffStat(path="fix.txt", added=1, deleted=0), 24)
        == "fix.txt  [$success]+1[/] [$error]−0[/]"
    )
    # Binary rows keep the `bin` marker.
    assert "bin" in _diffstat_row_text(
        DiffStat(path="logo.bin", added=None, deleted=None), 24
    )


def test_elide_middle_bounds_and_edges() -> None:
    """The elision helper honors the budget and degenerates safely for
    tiny budgets / short inputs."""
    assert _elide_middle("short.py", 30) == "short.py"
    out = _elide_middle("x" * 100, 20)
    assert len(out) <= 20
    assert out.endswith("x" * 10)  # the tail half is kept
    # A too-tiny budget leaves the text alone (no degenerate "…" rows).
    assert _elide_middle("anything", 3) == "anything"


async def test_numstat_long_path_elision_keeps_tail_and_counts(
    isolated: Path, configured_env: None
) -> None:
    """A deep path wider than the file pane is middle-elided so BOTH the
    file-name tail and the +/− counts stay visible: the full row's cell
    width (markup stripped) never exceeds the label content area — the
    count block must not be pushed past the right edge and clipped."""
    manager = TaskManager(isolated)
    _git(isolated, "add", "-A")
    _git(isolated, "commit", "-qm", "gitignore")
    long_rel = (
        Path("very")
        / "deep"
        / "nested"
        / "directory"
        / "structure"
        / "_is_pretty_long.txt"
    )
    (isolated / long_rel).parent.mkdir(parents=True)
    (isolated / long_rel).write_text("old\n" * 1044)
    _git(isolated, "add", "-A")
    _git(isolated, "commit", "-qm", "long file")
    task = manager.create("Fix app", "fix the app")
    task.status = TaskStatus.COMPLETED
    task.verification = VerificationStatus.PASSED
    task.touch()
    manager.storage.save(task)
    env = TaskEnvironment(
        isolated, ProjectSettings(task_isolation=TaskIsolation.WORKTREE)
    )
    wt, _note = env.ensure_root(task.id)
    (wt / "fix.txt").write_text("fixed\n")
    (wt / long_rel).write_text("".join(f"new {i}\n" for i in range(330)))
    _git(wt, "add", "-A")
    _git(wt, "commit", "-qm", "rewrite long file")

    app = DrCodeApp(isolated)
    async with app.run_test() as pilot:
        await pilot.pause()
        app.view_task(task.id)
        await pilot.pause()
        await pilot.press("ctrl+m")
        await wait_until(
            lambda: isinstance(app.screen, ConflictScreen),
            pilot=pilot,
            what="conflict screen open",
        )
        screen = app.screen
        assert isinstance(screen, ConflictScreen)
        await wait_until(
            lambda: (
                screen.wt is not None
                and screen._ff_ready
                and set(_numstat_rows(screen)) == {str(long_rel), "fix.txt"}
            ),
            pilot=pilot,
            what="ff-ready numstat list filled",
        )
        rows = _numstat_rows(screen)
        long_row = rows[str(long_rel)]
        # The counts and the file-name tail survive the elision.
        assert "+330" in long_row
        assert "−1044" in long_row
        assert "is_pretty_long.txt" in long_row
        # Every row fits the label content area (ListItem padding "0 1").
        content_width = screen.files_list.size.width - 2
        for row in rows.values():
            assert cell_len(Content.from_markup(row).plain) <= content_width


async def test_ff_ready_r_refresh_rereads_numstat(
    isolated: Path, configured_env: None
) -> None:
    """`r` in the ff-ready mode re-reads the numstat list (the spec's
    "список перечитается"): the conflict-mode reload would wipe the
    panel — no merge is parked in the worktree to re-triage."""
    task_id, wt = _finished_task_with_branch(isolated)
    (wt / "app.py").write_text("a\nBRANCH\nc\nd\n")
    _git(wt, "add", "-A")
    _git(wt, "commit", "-qm", "more work")

    app = DrCodeApp(isolated)
    async with app.run_test() as pilot:
        await pilot.pause()
        app.view_task(task_id)
        await pilot.pause()
        await pilot.press("ctrl+m")
        await wait_until(
            lambda: isinstance(app.screen, ConflictScreen),
            pilot=pilot,
            what="conflict screen open",
        )
        screen = app.screen
        assert isinstance(screen, ConflictScreen)
        await wait_until(
            lambda: screen.wt is not None and screen._ff_ready,
            pilot=pilot,
            what="ff-ready state reached",
        )
        await wait_until(
            lambda: set(_numstat_rows(screen)) == {"fix.txt", "app.py"},
            pilot=pilot,
            what="ff-ready numstat list filled",
        )

        await pilot.press("r")
        await pilot.pause()
        await pilot.pause()
        await wait_until(
            lambda: screen._busy is None and not screen._preparing,
            pilot=pilot,
            what="refresh done",
        )
        await wait_until(
            lambda: set(_numstat_rows(screen)) == {"fix.txt", "app.py"},
            pilot=pilot,
            what="r re-read the numstat list",
        )
        summary = str(screen.files_summary.content)
        assert "2 files changed" in summary


# -- the fast-path ff mode (worktree removed; no recreation, no pollution) ------


def _finished_task_removed_worktree(repo: Path) -> tuple[str, Path]:
    """The 3f13160b incident shape: a completed PASSED task whose branch
    holds one clean commit beyond main, whose worktree was REMOVED on
    completion (the `worktree_removal: on_completion` removal), and with
    an untracked file left in the main checkout's root. Returns
    (task_id, the removed worktree path)."""
    manager = TaskManager(repo)
    # Track the scaffolded .gitignore BEFORE the task branch diverges
    # (same reasoning as _finished_task_with_branch above).
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "gitignore")
    task = manager.create("Fix app", "fix the app")
    task.status = TaskStatus.COMPLETED
    task.verification = VerificationStatus.PASSED
    task.touch()
    manager.storage.save(task)
    env = TaskEnvironment(repo, ProjectSettings(task_isolation=TaskIsolation.WORKTREE))
    wt, _note = env.ensure_root(task.id)
    (wt / "fix.txt").write_text("fixed\n")
    _git(wt, "add", "-A")
    _git(wt, "commit", "-qm", "fix app")
    env.remove(task.id)
    assert not wt.exists()
    # An untracked file in the MAIN checkout — the file a recreated
    # worktree would re-copy into itself (_copy_untracked_files) and a
    # removal snapshot would then commit onto the branch.
    (repo / "notes.txt").write_text("local notes\n")
    return task.id, wt


def _branch_has_file(repo: Path, task_id: str, path: str) -> bool:
    proc = subprocess.run(
        ["git", "ls-tree", "--", branch_for(task_id), path],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0 and bool(proc.stdout.strip())


async def test_ff_fast_path_opens_without_recreating_worktree(
    isolated: Path, configured_env: None
) -> None:
    """The removed worktree is NOT recreated for a strictly ff-able
    branch: the screen opens ff-ready straight from the branch/base
    probe (`wt` stays None — no prepare, no untracked re-copy, no
    removal-snapshot pollution of the finished branch), the numstat
    shows the branch diff computed in the project root, and the ff keys
    behave exactly like the worktree-backed ff-ready mode."""
    task_id, wt = _finished_task_removed_worktree(isolated)
    app = DrCodeApp(isolated)
    async with app.run_test() as pilot:
        await pilot.pause()
        app.view_task(task_id)
        await pilot.pause()
        await pilot.press("ctrl+m")
        await wait_until(
            lambda: isinstance(app.screen, ConflictScreen),
            pilot=pilot,
            what="conflict screen open",
        )
        screen = app.screen
        assert isinstance(screen, ConflictScreen)
        await wait_until(
            lambda: screen._ff_ready and screen.wt is None,
            pilot=pilot,
            what="fast-path ff-ready state (no worktree)",
        )
        assert screen._ff_branch == branch_for(task_id)
        assert screen._ff_base == "main"
        assert not wt.exists()  # never recreated
        assert not _branch_has_file(isolated, task_id, "notes.txt")
        await wait_until(
            lambda: set(_numstat_rows(screen)) == {"fix.txt"},
            pilot=pilot,
            what="ff numstat computed in the project root",
        )
        assert screen.check_action("ff_merge", ()) is True
        assert screen.check_action("resolve", ("ours",)) is False
        assert screen.check_action("abort_merge", ()) is False
        footer = str(screen.query_one("#merge-footer", Static).content)
        assert "f merge into main (ff-only)" in footer
        assert "disabled — nothing to resolve" in footer


async def test_ff_fast_path_merge_lands_without_touching_worktree_or_untracked(
    isolated: Path, configured_env: None
) -> None:
    """`f` in the fast-path state fast-forwards the main checkout's base
    to the branch — the untracked file in the root is untouched, no
    worktree is ever (re)created and the branch stays free of it."""
    task_id, wt = _finished_task_removed_worktree(isolated)
    app = DrCodeApp(isolated)
    async with app.run_test() as pilot:
        await pilot.pause()
        app.view_task(task_id)
        await pilot.pause()
        await pilot.press("ctrl+m")
        await wait_until(
            lambda: isinstance(app.screen, ConflictScreen),
            pilot=pilot,
            what="conflict screen open",
        )
        screen = app.screen
        assert isinstance(screen, ConflictScreen)
        await wait_until(
            lambda: screen._ff_ready and screen.wt is None,
            pilot=pilot,
            what="fast-path ff-ready state",
        )
        await pilot.press("f")
        await wait_until(
            lambda: screen._ff_done,
            pilot=pilot,
            what="main checkout fast-forwarded",
        )
        await wait_until(
            lambda: not isinstance(app.screen, ConflictScreen),
            pilot=pilot,
            what="merge screen auto-closed",
        )
        assert (isolated / "fix.txt").read_text() == "fixed\n"
        # The untracked file: untouched in the root, never committed to
        # the branch, the worktree still gone.
        assert (isolated / "notes.txt").read_text() == "local notes\n"
        assert not _branch_has_file(isolated, task_id, "notes.txt")
        assert not wt.exists()
        tips = _git(isolated, "rev-parse", "main", branch_for(task_id)).split()
        assert tips[0] == tips[1]  # main IS the branch tip now


def test_strict_fast_forward_excludes_up_to_date(repo: Path) -> None:
    """strict_fast_forward = the base is an ancestor of the branch tip
    AND the two tips differ: a branch already contained in the base
    (`merge --ff-only` would say "already up to date") is NOT a
    fast-forward to offer — the fast path must not claim it."""
    from drcode.merge_engine import is_fast_forward, strict_fast_forward

    _git(repo, "checkout", "-qb", "drcode/t-strict")
    # Tips equal: is_fast_forward is True (trivial ancestor), the strict
    # probe refuses.
    assert is_fast_forward(repo, "drcode/t-strict", "main")
    assert not strict_fast_forward(repo, "drcode/t-strict", "main")
    # One commit beyond the base: strictly ff-able.
    (repo / "x.txt").write_text("x\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "ahead")
    assert strict_fast_forward(repo, "drcode/t-strict", "main")
    # Diverged (the base moved ahead): not ff-able at all.
    _git(repo, "checkout", "-q", "main")
    (repo / "app.py").write_text("a\nMAIN\nc\n")
    _git(repo, "commit", "-qam", "main edit")
    assert not is_fast_forward(repo, "drcode/t-strict", "main")
    assert not strict_fast_forward(repo, "drcode/t-strict", "main")
    # A ghost branch: False, never an exception.
    assert not strict_fast_forward(repo, "drcode/ghost", "main")


async def test_ff_merge_refused_when_base_moved(
    isolated: Path, configured_env: None
) -> None:
    """`f` when the base moved ahead: --ff-only refuses, the error toast
    names it, the main checkout stays untouched and the screen stays in
    the (still ff-ready) pre-merge state."""
    task_id, _wt = _finished_task_with_branch(isolated)
    app = DrCodeApp(isolated)
    async with app.run_test() as pilot:
        await pilot.pause()
        app.view_task(task_id)
        await pilot.press("ctrl+m")
        await wait_until(
            lambda: isinstance(app.screen, ConflictScreen),
            pilot=pilot,
            what="conflict screen open",
        )
        screen = app.screen
        assert isinstance(screen, ConflictScreen)
        await wait_until(
            lambda: screen.wt is not None and screen._ff_ready,
            pilot=pilot,
            what="ff-ready state reached",
        )
        # The base moves on while the screen is open.
        (isolated / "app.py").write_text("a\nMAIN NEWER\nc\n")
        _git(isolated, "commit", "-qam", "main moves on")
        main_head = _git(isolated, "rev-parse", "HEAD").strip()

        await pilot.press("f")
        await pilot.pause()
        await pilot.pause()
        await wait_until(
            lambda: any("refused" in m for m in _toasts(app)),
            pilot=pilot,
            what="refusal toast",
        )
        # No merge happened in the user's checkout, no ff-done state.
        assert not (isolated / "fix.txt").exists()
        assert _git(isolated, "rev-parse", "HEAD").strip() == main_head
        assert not screen._ff_done


async def test_staged_unconcluded_merge_is_not_ff_ready(
    isolated: Path, configured_env: None
) -> None:
    """A merge resolved and staged but never committed (the screen was
    closed mid-resolution) reopens WITHOUT the ff-ready mode: f is gated
    off — no merge commit exists yet, --ff-only would refuse — and the
    honest title points at `s`, which then concludes the merge."""
    manager = TaskManager(isolated)
    task = manager.create("Fix app", "fix the app")
    manager.set_hold(task.id, on=True)
    _env, wt = _parked_content_conflict(isolated, task.id)
    # Resolve and stage by hand, do NOT commit — the resuming scenario.
    (wt / "app.py").write_text("resolved\nb\n")
    _git(wt, "add", "app.py")
    head_before = _git(wt, "rev-parse", "HEAD").strip()

    app = DrCodeApp(isolated)
    async with app.run_test() as pilot:
        await pilot.pause()
        app.view_task(task.id)
        await pilot.pause()
        await pilot.press("ctrl+m")
        await wait_until(
            lambda: isinstance(app.screen, ConflictScreen),
            pilot=pilot,
            what="conflict screen open",
        )
        screen = app.screen
        assert isinstance(screen, ConflictScreen)
        await wait_until(
            lambda: screen.wt is not None,
            pilot=pilot,
            what="screen prepared",
        )
        await pilot.pause()
        # Not ff-ready: f is inert, the resolution set (s among it) stays.
        assert screen._ff_ready is False
        assert screen.check_action("ff_merge", ()) is False
        assert screen.check_action("commit", ()) is True
        title = str(screen.query_one("#merge-title", Static).content)
        assert "NOT committed" in title and "s to commit" in title

        # The offered next step actually works: armed s commits the merge.
        await pilot.press("s")
        await pilot.pause()
        await pilot.press("s")
        await wait_until(
            lambda: not me.in_progress(wt),
            pilot=pilot,
            what="resolution committed",
        )
        # A successful commit is the logical end of work: the screen
        # closes itself (the outcome toast outlives it).
        await wait_until(
            lambda: not isinstance(app.screen, ConflictScreen),
            pilot=pilot,
            what="merge screen auto-closed",
        )
        # The toast is posted app-level and pumped separately from the
        # screen dismissal — wait for it instead of asserting directly.
        await wait_until(
            lambda: any("Committed on" in m for m in _toasts(app)),
            pilot=pilot,
            what="commit toast shown",
        )
        assert _git(wt, "rev-parse", "HEAD").strip() != head_before
        assert me.is_fast_forward(isolated, branch_for(task.id), "main")


async def test_staged_mode_shows_numstat_of_future_commit(
    isolated: Path, configured_env: None
) -> None:
    """The "resolved but NOT committed (press s)" mode lists the future
    merge commit's content: the staged diff against the branch tip as
    numstat rows + the git-style summary line."""
    manager = TaskManager(isolated)
    task = manager.create("Fix app", "fix the app")
    manager.set_hold(task.id, on=True)
    _env, wt = _parked_content_conflict(isolated, task.id)
    # Resolve and stage by hand, do NOT commit — the resuming scenario.
    # Staged "resolved\nb\n" against the branch tip "a\nTASK\nc\n":
    # +2 −3.
    (wt / "app.py").write_text("resolved\nb\n")
    _git(wt, "add", "app.py")

    app = DrCodeApp(isolated)
    async with app.run_test() as pilot:
        await pilot.pause()
        app.view_task(task.id)
        await pilot.pause()
        await pilot.press("ctrl+m")
        await wait_until(
            lambda: isinstance(app.screen, ConflictScreen),
            pilot=pilot,
            what="conflict screen open",
        )
        screen = app.screen
        assert isinstance(screen, ConflictScreen)
        await wait_until(
            lambda: (
                screen.wt is not None
                and screen._ff_ready is False
                and set(_numstat_rows(screen)) == {"app.py"}
            ),
            pilot=pilot,
            what="staged numstat list filled",
        )
        rows = _numstat_rows(screen)
        assert set(rows) == {"app.py"}
        assert "+2" in rows["app.py"] and "−3" in rows["app.py"]
        summary = str(screen.files_summary.content)
        assert "1 file changed" in summary
        assert "2 (+)" in summary
        assert "3 (-)" in summary
        # The merge stays uncommitted: the list is a preview, s still
        # the next step.
        assert me.in_progress(wt)

        # And `r` re-reads the staged numstat list instead of swapping
        # it for the conflict-state view.
        await pilot.press("r")
        await pilot.pause()
        await pilot.pause()
        await wait_until(
            lambda: screen._busy is None and not screen._preparing,
            pilot=pilot,
            what="refresh done",
        )
        await wait_until(
            lambda: set(_numstat_rows(screen)) == {"app.py"},
            pilot=pilot,
            what="r re-read the staged numstat list",
        )
        summary = str(screen.files_summary.content)
        assert "1 file changed" in summary and "2 (+)" in summary


# -- the colored diff view of the ff/staged modes (the right panel) -------------------


def test_conflict_view_diff_line_styles() -> None:
    """The unified-diff coloring rules of ConflictView: added green
    ($success), removed red ($error), file/hunk headers dim, context
    plain — the same color language as diff_text in core/blocks."""
    from drcode.tui.merge.views import ConflictView

    lines = (
        "diff --git a/app.py b/app.py",
        "index 0000000..1111111 100644",
        "--- a/app.py",
        "+++ b/app.py",
        "@@ -1,3 +1,3 @@",
        " a",
        "-b",
        "+BRANCH",
        " c",
        "\\ No newline at end of file",
        "",
    )
    style_of = {line: ConflictView._diff_line_style(line) for line in lines}
    assert style_of["+BRANCH"] == "$success"
    assert style_of["-b"] == "$error"
    for header in (
        "diff --git a/app.py b/app.py",
        "index 0000000..1111111 100644",
        "--- a/app.py",
        "+++ b/app.py",
        "@@ -1,3 +1,3 @@",
        "\\ No newline at end of file",
    ):
        assert style_of[header] == "dim"
    assert style_of[" a"] is None
    assert style_of[" c"] is None
    assert style_of[""] is None


async def test_ff_mode_view_shows_colored_diff(
    isolated: Path, configured_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In the ff-ready mode the right panel renders the colored diff of
    the selected path (base..branch): added lines $success, removed
    $error, context unstyled — not the plain file content; with no diff
    available (a failed git call) it falls back to the plain content."""
    task_id, wt = _finished_task_with_branch(isolated)
    (wt / "app.py").write_text("a\nBRANCH\nc\n")
    _git(wt, "add", "-A")
    _git(wt, "commit", "-qm", "edit app")

    app = DrCodeApp(isolated)
    async with app.run_test() as pilot:
        await pilot.pause()
        app.view_task(task_id)
        await pilot.pause()
        await pilot.press("ctrl+m")
        await wait_until(
            lambda: isinstance(app.screen, ConflictScreen),
            pilot=pilot,
            what="conflict screen open",
        )
        screen = app.screen
        assert isinstance(screen, ConflictScreen)
        await wait_until(
            lambda: (
                screen.wt is not None
                and screen._ff_ready
                and "app.py" in _numstat_rows(screen)
            ),
            pilot=pilot,
            what="ff-ready numstat list filled",
        )
        # Select app.py; the highlight reload loads the diff into the view.
        index = next(
            i
            for i, item in enumerate(screen.files_list.children)
            if getattr(item, "path", None) == "app.py"
        )
        screen.files_list.index = index
        await wait_until(
            lambda: any(text == "+BRANCH" for text, _ in screen.view._lines),
            pilot=pilot,
            what="ff diff rendered in the view",
        )
        styles = dict(screen.view._lines)
        assert styles["+BRANCH"] == "$success"
        assert styles["-b"] == "$error"
        assert styles[" a"] is None  # context: no diff coloring
        assert styles[" c"] is None
        assert any(
            style == "dim"
            for text, style in screen.view._lines
            if text.startswith("@@")
        )
        # No hunk cursor in the diff modes: there is nothing to resolve.
        assert screen.view.cursor == -1
        assert screen.view._hunks == []

        # The fallback: no diff available (a failed git call) — the plain
        # content of the file, every line unstyled. The ff mode fetches
        # the diff through the module-level `diff_output` (the
        # project-root git call, like the numstat).
        import drcode.tui.merge.screen as merge_screen

        monkeypatch.setattr(merge_screen, "diff_output", lambda *a, **k: None)
        await pilot.press("r")
        await wait_until(
            lambda: (
                screen._busy is None
                and not screen._preparing
                and screen.view._lines[:3]
                == [("a", None), ("BRANCH", None), ("c", None)]
            ),
            pilot=pilot,
            what="plain content fallback after the diff vanished",
        )


async def test_staged_mode_view_shows_colored_diff(
    isolated: Path, configured_env: None
) -> None:
    """The staged (resolved-but-uncommitted) mode renders the colored
    `--cached` diff of the selected path against the future merge
    commit: staged lines $success, removed ones $error."""
    manager = TaskManager(isolated)
    task = manager.create("Fix app", "fix the app")
    manager.set_hold(task.id, on=True)
    _env, wt = _parked_content_conflict(isolated, task.id)
    # Staged "resolved\nb\n" against the branch tip "a\nTASK\nc\n":
    # -a -TASK -c, +resolved +b.
    (wt / "app.py").write_text("resolved\nb\n")
    _git(wt, "add", "app.py")

    app = DrCodeApp(isolated)
    async with app.run_test() as pilot:
        await pilot.pause()
        app.view_task(task.id)
        await pilot.pause()
        await pilot.press("ctrl+m")
        await wait_until(
            lambda: isinstance(app.screen, ConflictScreen),
            pilot=pilot,
            what="conflict screen open",
        )
        screen = app.screen
        assert isinstance(screen, ConflictScreen)
        await wait_until(
            lambda: screen.wt is not None and set(_numstat_rows(screen)) == {"app.py"},
            pilot=pilot,
            what="staged numstat list filled",
        )
        await wait_until(
            lambda: any(text == "+resolved" for text, _ in screen.view._lines),
            pilot=pilot,
            what="staged diff rendered in the view",
        )
        styles = dict(screen.view._lines)
        assert styles["+resolved"] == "$success"
        assert styles["+b"] == "$success"
        assert styles["-a"] == "$error"
        assert styles["-TASK"] == "$error"
        assert styles["-c"] == "$error"
        assert screen.view.cursor == -1


# -- the title's merge description (commit subject / task-title fallback) --------


async def test_title_carries_commit_subject_when_ff_ready(
    isolated: Path, configured_env: None
) -> None:
    """The title names WHAT is being resolved — the task branch's last
    commit subject — and it survives prepare's final title rewrite (the
    ff-ready state)."""
    task_id, _wt = _finished_task_with_branch(isolated)
    app = DrCodeApp(isolated)
    async with app.run_test() as pilot:
        await pilot.pause()
        app.view_task(task_id)
        await pilot.press("ctrl+m")
        await wait_until(
            lambda: isinstance(app.screen, ConflictScreen),
            pilot=pilot,
            what="conflict screen open",
        )
        screen = app.screen
        assert isinstance(screen, ConflictScreen)
        await wait_until(
            lambda: screen.wt is not None and screen._ff_ready,
            pilot=pilot,
            what="ff-ready state reached",
        )
        assert screen._merge_desc == "fix app"
        # The commit subject lives on its own second line of the header.
        desc = str(screen.query_one("#merge-desc", Static).content)
        assert "«fix app»" in desc


async def test_title_carries_commit_subject_on_conflict(
    isolated: Path, configured_env: None
) -> None:
    """Same for the conflicted state: the parked merge's title carries
    the task branch's commit subject."""
    manager = TaskManager(isolated)
    task = manager.create("Fix app", "fix the app")
    manager.set_hold(task.id, on=True)
    _env, _wt = _parked_content_conflict(isolated, task.id)
    app = DrCodeApp(isolated)
    async with app.run_test() as pilot:
        await pilot.pause()
        app.view_task(task.id)
        await pilot.press("ctrl+m")
        await wait_until(
            lambda: isinstance(app.screen, ConflictScreen),
            pilot=pilot,
            what="conflict screen open",
        )
        screen = app.screen
        assert isinstance(screen, ConflictScreen)
        await wait_until(
            lambda: (
                screen.wt is not None
                and bool(screen.files_list.children)
                and screen.view.current_hunk() is not None
            ),
            pilot=pilot,
            what="conflict screen prepared",
        )
        assert screen._merge_desc == "task edit"
        desc = str(screen.query_one("#merge-desc", Static).content)
        assert "«task edit»" in desc


async def test_title_falls_back_to_task_title_without_branch(
    isolated: Path, configured_env: None
) -> None:
    """No commit on the task branch when the screen prepares (the
    worktree does not even exist yet): the description falls back to the
    task's title — and the title rewrite of the final (ff-ready) state
    keeps it."""
    manager = TaskManager(isolated)
    task = manager.create("Fallback title", "fix the app")
    manager.set_hold(task.id, on=True)
    task.needs_human = True  # the conservative entry gate's open flag
    task.touch()
    manager.storage.save(task)
    app = DrCodeApp(isolated)
    async with app.run_test() as pilot:
        await pilot.pause()
        app.view_task(task.id)
        await pilot.press("ctrl+m")
        await wait_until(
            lambda: isinstance(app.screen, ConflictScreen),
            pilot=pilot,
            what="conflict screen open",
        )
        screen = app.screen
        assert isinstance(screen, ConflictScreen)
        await wait_until(
            lambda: screen.wt is not None,
            pilot=pilot,
            what="screen prepared",
        )
        assert screen._merge_desc == "Fallback title"
        desc = str(screen.query_one("#merge-desc", Static).content)
        assert "«Fallback title»" in desc


async def test_conflicted_mode_keeps_ff_out_and_resolution_in(
    isolated: Path, configured_env: None
) -> None:
    """Regression: a genuinely conflicted merge keeps the classic key
    set — f is gated OFF, the resolution keys stay live, and the footer
    documents the working set (s/commit still completes the parked
    merge as before)."""
    manager = TaskManager(isolated)
    task = manager.create("Fix app", "fix the app")
    manager.set_hold(task.id, on=True)
    _env, wt = _parked_content_conflict(isolated, task.id)
    app = DrCodeApp(isolated)
    async with app.run_test() as pilot:
        await pilot.pause()
        app.view_task(task.id)
        await pilot.press("ctrl+m")
        await wait_until(
            lambda: isinstance(app.screen, ConflictScreen),
            pilot=pilot,
            what="conflict screen open",
        )
        screen = app.screen
        assert isinstance(screen, ConflictScreen)
        await wait_until(
            lambda: (
                screen.wt is not None
                and bool(screen.files_list.children)
                and screen.view.current_hunk() is not None
            ),
            pilot=pilot,
            what="conflict screen prepared",
        )
        assert not screen._ff_ready
        assert screen.check_action("ff_merge", ()) is False
        assert screen.check_action("resolve", ("ours",)) is True
        assert screen.check_action("commit", ()) is True
        footer = str(screen.query_one("#merge-footer", Static).content)
        assert "s commit" in footer and "f merge" not in footer

        # The classic flow still works end to end: resolve, armed commit.
        await pilot.press("o")
        await wait_until(
            lambda: _git(wt, "ls-files", "-u").strip() == "",
            pilot=pilot,
            what="hunk resolved and staged",
        )
        await pilot.press("s")
        await pilot.press("s")
        await wait_until(
            lambda: not me.in_progress(wt),
            pilot=pilot,
            what="resolution committed",
        )
        # Auto-close on a successful commit here as well.
        await wait_until(
            lambda: not isinstance(app.screen, ConflictScreen),
            pilot=pilot,
            what="merge screen auto-closed",
        )
        assert me.is_fast_forward(isolated, branch_for(task.id), "main")


# -- prepare progress (engine callback + the screen's panel) --------------------------


def test_prepare_and_engine_progress_boundaries(repo: Path) -> None:
    """`prepare` (and the engine's reversed merge under it) report the
    step boundaries in engine order — the screen's prepare panel keys
    its stages on exactly these strings."""
    _env, wt = _parked_content_conflict(repo, "t-prog")
    me.abort(wt)  # back to the pre-merge state for a fresh, full run
    events: list[str] = []
    report = merge_resolver.prepare(repo, "t-prog", wt, "main", progress=events.append)
    assert events == ["worktree", "merge", "triage", "auto-resolve"]
    assert report.ok and report.conflicted


def test_prepare_timings_persist_and_roll(tmp_path: Path) -> None:
    """The per-step prepare durations persist next to the triage report
    in the same format as the check timings: first save plants them,
    the next merges at 0.7 old / 0.3 new, a corrupted file is skipped."""
    assert merge_resolver.load_prepare_timings(tmp_path, "t1") == {}
    merge_resolver.save_prepare_timings(tmp_path, "t1", {"merge": 20.0})
    assert merge_resolver.load_prepare_timings(tmp_path, "t1") == {"merge": 20.0}
    merge_resolver.save_prepare_timings(tmp_path, "t1", {"merge": 40.0})
    timings = merge_resolver.load_prepare_timings(tmp_path, "t1")
    assert timings["merge"] == pytest.approx(0.7 * 20.0 + 0.3 * 40.0)
    path = merge_resolver.prepare_timings_path(tmp_path, "t1")
    assert path.name == "t1-prepare-timings.json"
    path.write_text("{not json", encoding="utf-8")
    assert merge_resolver.load_prepare_timings(tmp_path, "t1") == {}


async def test_prepare_shows_live_progress_and_hides_after(
    isolated: Path, configured_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """While the reversed merge runs, the #merge-checks panel shows the
    prepare steps live (spinner line for the running step, pending
    markers, a percent/ETA footer); when prepare is done and the file
    list has loaded, the panel disappears — and the measured step
    durations landed in the persisted rolling averages."""
    manager = TaskManager(isolated)
    task = manager.create("Fix app", "fix the app")
    manager.set_hold(task.id, on=True)
    _env, _wt = _parked_content_conflict(isolated, task.id)
    real_prepare = merge_resolver.prepare
    started = threading.Event()
    release = threading.Event()

    def slow_prepare(root, tid, wt, base, progress=None):
        if progress is not None:
            progress("merge")  # past "worktree", into the long git merge
        started.set()
        release.wait(10)
        return real_prepare(root, tid, wt, base, progress=progress)

    monkeypatch.setattr(merge_resolver, "prepare", slow_prepare)
    app = DrCodeApp(isolated)
    async with app.run_test() as pilot:
        await pilot.pause()
        app.view_task(task.id)
        await pilot.press("ctrl+m")
        await wait_until(
            lambda: isinstance(app.screen, ConflictScreen),
            pilot=pilot,
            what="conflict screen open",
        )
        screen = app.screen
        assert isinstance(screen, ConflictScreen)
        await wait_until(
            lambda: started.is_set(), pilot=pilot, what="prepare merge running"
        )
        await pilot.pause()
        panel_text = str(screen.query_one("#merge-checks", Static).content)
        assert "Preparing merge:" in panel_text
        assert "[ok] worktree" in panel_text
        assert "] merge…" in panel_text  # the spinner line (any frame)
        assert "[ ] triage" in panel_text
        assert "[ ] auto-resolve" in panel_text
        assert "Preparing: 1/4" in panel_text
        assert "ETA ~" in panel_text and "%" in panel_text
        assert screen._prepare_timer is not None  # the animation timer runs

        release.set()
        await wait_until(
            lambda: screen.wt is not None and bool(screen.files_list.children),
            pilot=pilot,
            what="conflict screen prepared",
        )
        await wait_until(
            lambda: screen._prepare_timer is None, pilot=pilot, what="timer stopped"
        )
        # The panel disappeared once the outcome was in and the files loaded.
        await wait_until(
            lambda: not screen.query_one("#merge-checks", Static).has_class("visible"),
            pilot=pilot,
            what="prepare panel hidden",
        )
        # The measured durations (all four steps ran) are persisted.
        timings = merge_resolver.load_prepare_timings(isolated, task.id)
        assert "merge" in timings
        assert set(timings) <= {"worktree", "merge", "triage", "auto-resolve"}
        assert all(value > 0 for value in timings.values())


async def test_busy_op_locks_keys_and_restores_panel(
    isolated: Path, configured_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A short blocking op (r) shows a single busy spinner line, locks
    every key but esc for its duration, and restores the panel content
    it temporarily replaced (a finished funnel's summary)."""
    manager = TaskManager(isolated)
    task = manager.create("Fix app", "fix the app")
    manager.set_hold(task.id, on=True)
    _env, _wt = _parked_content_conflict(isolated, task.id)
    checks, tests = _canned_results()
    compile_c, ruff_c, pyright_c = checks
    monkeypatch.setattr(merge_resolver, "compile_check", lambda _wt: compile_c)
    monkeypatch.setattr(merge_resolver, "ruff_check", lambda _wt: ruff_c)
    monkeypatch.setattr(merge_resolver, "pyright_check", lambda _wt: pyright_c)
    monkeypatch.setattr(merge_resolver, "run_test_suite", lambda _wt: tests)

    started = threading.Event()
    release = threading.Event()
    orig_refresh = ConflictWorktree.refresh

    def slow_refresh(self: ConflictWorktree) -> None:
        started.set()
        release.wait(10)
        return orig_refresh(self)

    monkeypatch.setattr(ConflictWorktree, "refresh", slow_refresh)
    app = DrCodeApp(isolated)
    async with app.run_test() as pilot:
        await pilot.pause()
        app.view_task(task.id)
        await pilot.press("ctrl+m")
        await wait_until(
            lambda: isinstance(app.screen, ConflictScreen),
            pilot=pilot,
            what="conflict screen open",
        )
        screen = app.screen
        assert isinstance(screen, ConflictScreen)
        await wait_until(
            lambda: screen.wt is not None and bool(screen.files_list.children),
            pilot=pilot,
            what="conflict screen prepared",
        )

        # A finished funnel run leaves its summary in the panel…
        await pilot.press("v")
        report = merge_resolver.verify_report_path(isolated, task.id)
        await wait_until(
            lambda: report.exists(), pilot=pilot, what="verify report written"
        )
        await wait_until(
            lambda: screen._checks_timer is None, pilot=pilot, what="timer stopped"
        )
        assert "ruff check: FAILED" in str(
            screen.query_one("#merge-checks", Static).content
        )

        # …then a slow refresh replaces it with the busy line and locks
        # the key set (esc stays live).
        await pilot.press("r")
        await wait_until(
            lambda: started.is_set(), pilot=pilot, what="refresh worker running"
        )
        await pilot.pause()
        assert screen._busy is not None
        busy_text = str(screen.query_one("#merge-checks", Static).content)
        assert "] refreshing…" in busy_text
        assert "ETA" not in busy_text  # one line, no funnel machinery
        assert screen.check_action("commit", ()) is False
        assert screen.check_action("abort_merge", ()) is False
        assert screen.check_action("refresh_state", ()) is False
        assert screen.check_action("verify", ()) is False
        assert screen.check_action("close", ()) is True

        release.set()
        await wait_until(lambda: screen._busy is None, pilot=pilot, what="busy over")
        await pilot.pause()
        # The funnel summary the busy line had replaced is back.
        restored = str(screen.query_one("#merge-checks", Static).content)
        assert "ruff check: FAILED" in restored
        assert screen.check_action("commit", ()) is True


# -- the resolver-watch mode (a round running while the screen is open) -------------


async def test_watch_mode_on_mount_shows_line_and_disables_keys(
    isolated: Path, configured_env: None
) -> None:
    """Primary scenario: the resolver round is ALREADY running for the
    task when Ctrl+M opens the screen. The screen skips its own prepare
    (it would race the round's git calls) and, once the mount settles,
    shows the persistent spinner line in the progress panel, swaps the
    footer to the disabled-keys variant and gates every key but esc —
    a press of A must be an inert no-op, not the guard's toast.

    Regression: the Mount event is dispatched BEFORE `is_mounted` is
    set, so the first visual application has to survive that window
    (call_after_refresh + the poll's re-assert)."""
    manager = TaskManager(isolated)
    task = manager.create("Fix app", "fix the app")
    manager.set_hold(task.id, on=True)
    _env, _wt = _parked_content_conflict(isolated, task.id)
    app = DrCodeApp(isolated)
    async with app.run_test() as pilot:
        await pilot.pause()
        app.view_task(task.id)
        # The round is "running" before the screen ever opens.
        app._resolver_running = True
        app._resolver_task_id = task.id
        await pilot.press("ctrl+m")
        await wait_until(
            lambda: isinstance(app.screen, ConflictScreen),
            pilot=pilot,
            what="conflict screen open",
        )
        screen = app.screen
        assert isinstance(screen, ConflictScreen)
        # app.screen flips before the Mount event's dispatch runs
        # on_mount (async) — the watch engagement is the thing to wait
        # for, never an immediate assert.
        await wait_until(
            lambda: (
                screen._resolver_round
                and screen.query_one("#merge-checks", Static).has_class("visible")
            ),
            pilot=pilot,
            what="watch line visible in the progress panel",
        )
        panel = str(screen.query_one("#merge-checks", Static).content)
        assert "automatic resolver running" in panel
        footer = str(screen.query_one("#merge-footer", Static).content)
        assert "automatic resolver running" in footer
        assert "A auto resolve" not in footer
        # The whole key set but esc is inert (A first of all — a press
        # must not reach the launch_resolver guard's toast).
        assert screen.check_action("auto_resolve", ()) is False
        assert screen.check_action("resolve", ("ours",)) is False
        assert screen.check_action("commit", ()) is False
        assert screen.check_action("close", ()) is True
        # The prepare was skipped: no worktree state loaded while the
        # round owns it.
        assert screen.wt is None
        await pilot.press("A")
        await pilot.pause()
        assert isinstance(app.screen, ConflictScreen)
        assert app._resolver_task_id == task.id


async def test_watch_mode_ends_when_round_ends(
    isolated: Path, configured_env: None
) -> None:
    """The watch is not static: when the round ends while the screen is
    open (flags cleared — success, rollback, the poll cannot tell), the
    spinner line disappears and the engine's prepare re-runs, so the
    parked conflict comes back with A live again."""
    manager = TaskManager(isolated)
    task = manager.create("Fix app", "fix the app")
    manager.set_hold(task.id, on=True)
    _env, _wt = _parked_content_conflict(isolated, task.id)
    app = DrCodeApp(isolated)
    async with app.run_test() as pilot:
        await pilot.pause()
        app.view_task(task.id)
        app._resolver_running = True
        app._resolver_task_id = task.id
        await pilot.press("ctrl+m")
        await wait_until(
            lambda: isinstance(app.screen, ConflictScreen),
            pilot=pilot,
            what="conflict screen open",
        )
        screen = app.screen
        assert isinstance(screen, ConflictScreen)
        await wait_until(
            lambda: (
                screen._resolver_round
                and screen.query_one("#merge-checks", Static).has_class("visible")
            ),
            pilot=pilot,
            what="watch line visible",
        )
        # The round ends — the next poll tick (1 s) must end the watch,
        # re-run the prepare and restore the resolution keys.
        app._resolver_running = False
        app._resolver_task_id = None
        await wait_until(
            lambda: screen._resolver_round is False,
            pilot=pilot,
            what="watch mode ended",
        )
        await wait_until(
            lambda: (
                screen.wt is not None
                and screen._conflicted
                and not screen.query_one("#merge-checks", Static).has_class("visible")
            ),
            pilot=pilot,
            what="prepare re-ran on the parked conflict",
        )
        footer = str(screen.query_one("#merge-footer", Static).content)
        assert "A auto resolve" in footer
        assert screen.check_action("auto_resolve", ()) is True


async def test_watch_mode_engages_mid_session(
    isolated: Path, configured_env: None
) -> None:
    """A round starting while the screen is already open and prepared
    (the hook-failure marker / startup scan trigger) engages the watch
    within a poll tick: the line and the footer swap over, the keys
    lock; the round ending restores the conflict and A."""
    manager = TaskManager(isolated)
    task = manager.create("Fix app", "fix the app")
    manager.set_hold(task.id, on=True)
    _env, _wt = _parked_content_conflict(isolated, task.id)
    app = DrCodeApp(isolated)
    async with app.run_test() as pilot:
        await pilot.pause()
        app.view_task(task.id)
        await pilot.press("ctrl+m")
        await wait_until(
            lambda: isinstance(app.screen, ConflictScreen),
            pilot=pilot,
            what="conflict screen open",
        )
        screen = app.screen
        assert isinstance(screen, ConflictScreen)
        await wait_until(
            lambda: screen.wt is not None and screen._conflicted,
            pilot=pilot,
            what="conflict screen prepared",
        )
        assert screen.check_action("auto_resolve", ()) is True
        app._resolver_running = True
        app._resolver_task_id = task.id
        await wait_until(
            lambda: (
                screen._resolver_round
                and "automatic resolver running"
                in str(screen.query_one("#merge-footer", Static).content)
            ),
            pilot=pilot,
            what="watch mode engaged",
        )
        assert screen.query_one("#merge-checks", Static).has_class("visible")
        assert screen.check_action("auto_resolve", ()) is False
        # And back off again.
        app._resolver_running = False
        app._resolver_task_id = None
        await wait_until(
            lambda: (
                screen._resolver_round is False
                and screen.check_action("auto_resolve", ()) is True
            ),
            pilot=pilot,
            what="watch mode ended, A live again",
        )
