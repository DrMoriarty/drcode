"""The duplicate-launch guard: dialog, kill, claim/release lifecycle."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import drcode
from drcode import instance_lock
from drcode.instance_lock import (
    InstanceInfo,
    claim,
    find_live_instance,
    instance_path,
    local_hostname,
)
from drcode.tui import duplicate_launch_dialog as dld
from drcode.tui.duplicate_launch_dialog import (
    DuplicateLaunchApp,
    DuplicateLaunchDialog,
    LaunchChoice,
    run_guarded,
    terminate_instance,
)


def _write(root: Path, pid: int, **fields: object) -> None:
    data = {
        "pid": pid,
        "started_at": "2025-01-01T00:00:00+00:00",
        "hostname": local_hostname(),
        "version": "1.0.0",
    }
    data.update(fields)
    path = instance_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _owner_pid(root: Path) -> int | None:
    info = instance_lock.load_instance(root)
    return None if info is None else info.pid


@pytest.fixture
def sleeper():
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        yield proc
    finally:
        proc.kill()
        proc.wait()


def _dead_pid() -> int:
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


class _Recorder:
    """A `run` stand-in that records the descriptor owner seen at start."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.calls = 0
        self.owner_at_start: int | None = None

    def __call__(self) -> None:
        self.calls += 1
        self.owner_at_start = _owner_pid(self.root)


def _never_ask(info: InstanceInfo) -> LaunchChoice:  # pragma: no cover
    raise AssertionError("dialog must not be shown")


# -- run_guarded lifecycle ----------------------------------------------------


def test_exit_choice_skips_start_and_leaves_descriptor(
    project_root: Path, sleeper
) -> None:
    _write(project_root, sleeper.pid)
    before = instance_path(project_root).read_text()
    run = _Recorder(project_root)
    asked: list[InstanceInfo] = []

    def ask(info: InstanceInfo) -> LaunchChoice:
        asked.append(info)
        return LaunchChoice.EXIT

    assert run_guarded(project_root, run, ask=ask) is False
    assert run.calls == 0
    assert len(asked) == 1 and asked[0].pid == sleeper.pid
    assert instance_path(project_root).read_text() == before
    assert sleeper.poll() is None


def test_start_anyway_keeps_foreign_descriptor(project_root: Path, sleeper) -> None:
    _write(project_root, sleeper.pid)
    before = instance_path(project_root).read_text()
    run = _Recorder(project_root)

    ok = run_guarded(project_root, run, ask=lambda i: LaunchChoice.START_ANYWAY)

    assert ok is True and run.calls == 1
    assert run.owner_at_start == sleeper.pid
    # Not overwritten at start, not removed at exit (it is not ours).
    assert instance_path(project_root).read_text() == before
    assert sleeper.poll() is None


@pytest.mark.skipif(os.name == "nt", reason="kill is unavailable on Windows")
def test_kill_choice_terminates_owner_and_claims(project_root: Path, sleeper) -> None:
    _write(project_root, sleeper.pid)
    run = _Recorder(project_root)

    ok = run_guarded(project_root, run, ask=lambda i: LaunchChoice.KILL_AND_START)

    assert ok is True and run.calls == 1
    assert sleeper.wait(timeout=5) is not None  # the owner is gone
    assert run.owner_at_start == os.getpid()  # re-claimed before the start
    assert not instance_path(project_root).exists()  # released on exit


def test_kill_failure_aborts_start(project_root: Path, sleeper) -> None:
    _write(project_root, sleeper.pid)
    run = _Recorder(project_root)
    with pytest.raises(SystemExit) as exc:
        run_guarded(
            project_root,
            run,
            ask=lambda i: LaunchChoice.KILL_AND_START,
            terminate=lambda pid: False,
        )
    assert exc.value.code == 1
    assert run.calls == 0
    assert _owner_pid(project_root) == sleeper.pid


def test_dead_pid_no_dialog_claims_immediately(project_root: Path) -> None:
    _write(project_root, _dead_pid())
    run = _Recorder(project_root)

    assert run_guarded(project_root, run, ask=_never_ask) is True

    assert run.calls == 1
    assert run.owner_at_start == os.getpid()
    assert not instance_path(project_root).exists()


def test_no_descriptor_claims_and_releases(project_root: Path) -> None:
    run = _Recorder(project_root)
    assert run_guarded(project_root, run, ask=_never_ask) is True
    assert run.owner_at_start == os.getpid()
    assert not instance_path(project_root).exists()


def test_release_on_exception(project_root: Path) -> None:
    def boom() -> None:
        assert _owner_pid(project_root) == os.getpid()
        raise RuntimeError("crash")

    with pytest.raises(RuntimeError):
        run_guarded(project_root, boom, ask=_never_ask)
    assert not instance_path(project_root).exists()


def test_release_removes_only_own_descriptor(project_root: Path, sleeper) -> None:
    def hijack() -> None:
        # Another copy takes the descriptor while we run.
        _write(project_root, sleeper.pid)

    run_guarded(project_root, hijack, ask=_never_ask)
    assert _owner_pid(project_root) == sleeper.pid


def test_claim_failure_does_not_block_start(
    project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(root: Path) -> InstanceInfo:
        raise OSError("read-only")

    monkeypatch.setattr(instance_lock, "claim", fail)
    run = _Recorder(project_root)
    assert run_guarded(project_root, run, ask=_never_ask) is True
    assert run.calls == 1


def test_foreign_host_is_not_a_conflict(project_root: Path, sleeper) -> None:
    _write(project_root, sleeper.pid, hostname="some-other-host-xyz")
    run = _Recorder(project_root)
    assert run_guarded(project_root, run, ask=_never_ask) is True
    assert run.calls == 1


# -- terminate_instance -------------------------------------------------------


@pytest.mark.skipif(os.name == "nt", reason="POSIX signals")
def test_terminate_escalates_to_sigkill(tmp_path: Path) -> None:
    ready = tmp_path / "ready"
    code = (
        "import signal, time, pathlib;"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN);"
        f"pathlib.Path({str(ready)!r}).write_text('x');"
        "time.sleep(60)"
    )
    proc = subprocess.Popen([sys.executable, "-c", code])
    try:
        import time

        deadline = time.monotonic() + 10
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert ready.exists()
        assert terminate_instance(proc.pid, timeout=0.5, grace=5.0) is True
        proc.wait(timeout=5)  # gone (status already reaped by the helper)
    finally:
        proc.kill()
        proc.wait()


def test_terminate_refuses_own_pid() -> None:
    assert terminate_instance(os.getpid()) is False


def test_terminate_dead_pid_is_success() -> None:
    if os.name == "nt":
        pytest.skip("POSIX signals")
    assert terminate_instance(_dead_pid()) is True


def test_terminate_unsupported_on_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dld.os, "name", "nt")
    assert dld.kill_supported() is False
    assert terminate_instance(123456) is False


# -- the dialog (headless Textual harness) ------------------------------------


def _info(pid: int = 4711) -> InstanceInfo:
    return InstanceInfo(pid=pid, hostname=local_hostname(), version="1")


async def _press(button_id: str) -> LaunchChoice | None:
    app = DuplicateLaunchApp(_info())
    async with app.run_test() as pilot:
        await pilot.pause()
        assert isinstance(app.screen, DuplicateLaunchDialog)
        await pilot.click(f"#{button_id}")
        await pilot.pause()
    return app.return_value


async def test_dialog_content_and_buttons() -> None:
    from textual.widgets import Static

    app = DuplicateLaunchApp(_info(4711))
    async with app.run_test() as pilot:
        await pilot.pause()
        screen = app.screen
        assert isinstance(screen, DuplicateLaunchDialog)
        title = str(screen.query_one("#dl-title", Static).render())
        assert "already open" in title and "pid 4711" in title
        assert "started" in title
        warning = str(screen.query_one("#dl-warning", Static).render())
        assert "interrupts" in warning and "tasks" in warning
        assert len(screen.query("#dl-exit")) == 1
        assert len(screen.query("#dl-anyway")) == 1
        assert len(screen.query("#dl-kill")) == 1


@pytest.mark.parametrize(
    ("button", "expected"),
    [
        ("dl-exit", LaunchChoice.EXIT),
        ("dl-anyway", LaunchChoice.START_ANYWAY),
        ("dl-kill", LaunchChoice.KILL_AND_START),
    ],
)
async def test_dialog_buttons_return_choice(
    button: str, expected: LaunchChoice
) -> None:
    assert await _press(button) is expected


async def test_dialog_footer_is_vertical_column_on_the_right() -> None:
    from textual.containers import Horizontal, Vertical
    from textual.widgets import Button

    app = DuplicateLaunchApp(_info())
    async with app.run_test() as pilot:
        await pilot.pause()
        screen = app.screen
        assert isinstance(screen, DuplicateLaunchDialog)
        footer = screen.query_one("#dl-buttons", Horizontal)
        column = screen.query_one("#dl-btn-col", Vertical)
        buttons = list(column.query(Button))
        # Top to bottom: Kill, Start anyway, Exit — the primary is lowest.
        assert [b.id for b in buttons] == ["dl-kill", "dl-anyway", "dl-exit"]
        kill, anyway, exit_ = buttons
        assert kill.region.y < anyway.region.y < exit_.region.y
        assert anyway.region.y - kill.region.bottom >= 1  # one blank line apart
        # The column is flush right inside the footer, Exit flush bottom.
        assert column.region.right == footer.region.right
        assert exit_.region.bottom == column.region.bottom
        # Kill sits above the message rows: the column hugs the right edge,
        # with free space to its left (nothing else in the footer row).
        assert column.region.x > footer.region.x
        # Focus stays on Exit.
        assert screen.focused is screen.query_one("#dl-exit", Button)


async def test_dialog_footer_without_kill_starts_with_anyway() -> None:
    from textual.containers import Vertical
    from textual.widgets import Button

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(dld, "kill_supported", lambda: False)
    try:
        app = DuplicateLaunchApp(_info())
        async with app.run_test() as pilot:
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, DuplicateLaunchDialog)
            column = screen.query_one("#dl-btn-col", Vertical)
            buttons = list(column.query(Button))
            assert [b.id for b in buttons] == ["dl-anyway", "dl-exit"]
            # No stray blank line above the top button.
            assert buttons[0].region.y == column.region.y
    finally:
        monkeypatch.undo()


async def test_dialog_escape_means_exit() -> None:
    app = DuplicateLaunchApp(_info())
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()
    assert app.return_value is LaunchChoice.EXIT


async def test_kill_button_hidden_without_kill_support(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(dld, "kill_supported", lambda: False)
    app = DuplicateLaunchApp(_info())
    async with app.run_test() as pilot:
        await pilot.pause()
        assert len(app.screen.query("#dl-kill")) == 0
        assert len(app.screen.query("#dl-warning")) == 0
        assert len(app.screen.query("#dl-anyway")) == 1


# -- wiring: run_app and the headless entry points -----------------------------


def test_run_app_goes_through_guard(
    project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import drcode.tui.app as app_mod

    started: list[Path] = []

    class FakeApp:
        def __init__(self, root: Path) -> None:
            started.append(root)

        def run(self) -> None:
            assert _owner_pid(project_root) == os.getpid()

    monkeypatch.setattr(app_mod, "DrCodeApp", FakeApp)
    monkeypatch.setattr(app_mod, "install_crash_hooks", lambda *a, **k: None)
    monkeypatch.setattr(app_mod, "install_termination_handlers", lambda *a, **k: None)
    monkeypatch.setattr(app_mod, "discard_empty_faulthandler_log", lambda *a, **k: None)

    app_mod.run_app(project_root)

    assert started == [project_root]
    assert not instance_path(project_root).exists()


def test_run_app_exit_choice_does_not_start(
    project_root: Path, sleeper, monkeypatch: pytest.MonkeyPatch
) -> None:
    import drcode.tui.app as app_mod

    _write(project_root, sleeper.pid)
    monkeypatch.setattr(dld, "ask_duplicate_launch", lambda info: LaunchChoice.EXIT)

    def no_app(root: Path) -> None:  # pragma: no cover
        raise AssertionError("must not start")

    monkeypatch.setattr(app_mod, "DrCodeApp", no_app)
    monkeypatch.setattr(app_mod, "install_crash_hooks", lambda *a, **k: None)
    monkeypatch.setattr(app_mod, "install_termination_handlers", lambda *a, **k: None)
    monkeypatch.setattr(app_mod, "discard_empty_faulthandler_log", lambda *a, **k: None)

    app_mod.run_app(project_root)  # returns normally: exit code 0
    assert _owner_pid(project_root) == sleeper.pid


@pytest.mark.parametrize(
    "argv",
    [
        ["--bug-report", "x"],
        ["--feature-request", "x"],
        ["--git-hub-sync"],
        ["--install-skill", "http://example.invalid/s"],
        ["--version"],
        ["--help"],
    ],
)
def test_headless_flags_do_not_touch_guard(
    argv: list[str], project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from drcode import cli

    def forbidden(*a: object, **k: object) -> object:  # pragma: no cover
        raise AssertionError("the guard must not run on headless paths")

    monkeypatch.setattr(dld, "run_guarded", forbidden)
    monkeypatch.setattr(instance_lock, "claim", forbidden)
    monkeypatch.setattr(instance_lock, "find_live_instance", forbidden)
    monkeypatch.setattr(cli, "create_task_from_cli", lambda *a, **k: 0)
    monkeypatch.setattr(cli, "run_github_sync", lambda *a, **k: 0)
    monkeypatch.setattr(cli, "install_skill_from_cli", lambda *a, **k: 0)
    monkeypatch.setattr(sys, "argv", ["drcode", *argv])
    monkeypatch.chdir(project_root)

    try:
        drcode.main()
    except SystemExit as e:
        assert e.code in (0, None)
    assert not instance_path(project_root).exists()
    assert find_live_instance is not None  # (imported name stays referenced)
    assert claim is not None
