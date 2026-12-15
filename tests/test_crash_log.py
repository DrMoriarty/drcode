"""Crash logging (src/drcode/crash_log.py): files land under
``<state>/drcode/crash/``, rotation keeps the newest MAX_CRASH_LOGS,
a clean exit leaves no faulthandler file behind.

Every test redirects the state root into its own tmp directory
(monkeypatched ``DRCODE_STATE_DIR``, the crash-side analogue of the
``DRCODE_USER_CONFIG_DIR`` sandbox) — nothing may touch the real
``~/.local/state`` (incident ebe6ba15).
"""

import os
import sys
import threading
from pathlib import Path

import pytest

from drcode import crash_log

# Pristine sys hook, captured before any test can replace it.
_ORIG_EXCEPTHOOK = sys.excepthook


@pytest.fixture(autouse=True)
def sandbox_state_root(monkeypatch, tmp_path: Path) -> Path:
    """Redirect the crash directory into tmp for every test."""
    monkeypatch.setenv("DRCODE_STATE_DIR", str(tmp_path))
    return tmp_path


@pytest.fixture(autouse=True)
def restore_hooks(monkeypatch, sandbox_state_root: Path):
    """Give each test the pristine hooks so install_crash_hooks always
    proceeds (its idempotency marker rides on sys.excepthook), and drop
    the empty faulthandler file (plus its open handle) afterwards."""
    monkeypatch.setattr(sys, "excepthook", _ORIG_EXCEPTHOOK)
    monkeypatch.setattr(threading, "excepthook", threading.__excepthook__)
    yield
    crash_log.discard_empty_faulthandler_log(state_root=sandbox_state_root)


def crash_dir(tmp_path: Path) -> Path:
    return tmp_path / "drcode" / "crash"


def test_crash_log_dir_xdg_state_home(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("DRCODE_STATE_DIR")
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    assert crash_log.crash_log_dir() == tmp_path / "drcode" / "crash"
    # No explicit XDG → the ~/.local/state default, the stable path the
    # desktop restart dialog quotes.
    monkeypatch.delenv("XDG_STATE_HOME")
    assert (
        crash_log.crash_log_dir()
        == Path.home() / ".local" / "state" / "drcode" / "crash"
    )


def test_unhandled_exception_writes_log_with_traceback(tmp_path: Path) -> None:
    crash_log.install_crash_hooks(state_root=tmp_path)
    try:
        raise ValueError("boom — context counter")
    except ValueError:
        exc_type, exc_value, exc_tb = sys.exc_info()
        assert exc_type is not None and exc_value is not None
    sys.excepthook(exc_type, exc_value, exc_tb)
    logs = list(crash_dir(tmp_path).glob("crash-*.log"))
    assert len(logs) == 1
    text = logs[0].read_text(encoding="utf-8")
    assert "ValueError: boom — context counter" in text
    assert "unhandled exception in main thread" in text
    assert "drcode crash log" in text
    # The empty faulthandler file of a Python-level crash is cleaned up
    # together with the real log write.
    assert not list(crash_dir(tmp_path).glob("faulthandler-*.log"))


def test_thread_exception_writes_log(tmp_path: Path) -> None:
    crash_log.install_crash_hooks(state_root=tmp_path)

    def victim() -> None:
        try:
            raise RuntimeError("thread went sideways")
        except RuntimeError:
            captured = sys.exc_info()
            args = threading.ExceptHookArgs(
                (captured[0], captured[1], captured[2], threading.current_thread())
            )
            threading.excepthook(args)

    t = threading.Thread(target=victim)
    t.start()
    t.join()
    logs = list(crash_dir(tmp_path).glob("crash-*.log"))
    assert len(logs) == 1
    text = logs[0].read_text(encoding="utf-8")
    assert "RuntimeError: thread went sideways" in text
    assert "unhandled exception in thread" in text


def test_rotation_keeps_at_most_ten(tmp_path: Path) -> None:
    for i in range(crash_log.MAX_CRASH_LOGS + 4):
        path = crash_log.write_crash_log(
            "test", f"traceback number {i}", state_root=tmp_path
        )
        assert path is not None
        # Distinct mtimes: the oldest files must be the rotation victims.
        os.utime(path, (1000 + i, 1000 + i))
    logs = sorted(
        crash_dir(tmp_path).glob("crash-*.log"), key=lambda p: p.stat().st_mtime
    )
    assert len(logs) == crash_log.MAX_CRASH_LOGS
    # Newest (highest mtime / last written) survives, oldest are gone.
    assert "traceback number 13" in logs[-1].read_text(encoding="utf-8")
    texts = "\n".join(p.read_text(encoding="utf-8") for p in logs)
    assert "traceback number 0" not in texts


def test_clean_exit_removes_empty_faulthandler_file(tmp_path: Path) -> None:
    crash_log.install_crash_hooks(state_root=tmp_path)
    fault = crash_dir(tmp_path) / f"faulthandler-{os.getpid()}.log"
    assert fault.is_file()  # created (empty) when the hooks are armed
    crash_log.discard_empty_faulthandler_log(state_root=tmp_path)
    assert not fault.exists()
    # A file faulthandler actually dumped into survives the cleanup…
    fault.write_text(
        "Current thread 0x00007f… (most recent call first)", encoding="utf-8"
    )
    crash_log.discard_empty_faulthandler_log(state_root=tmp_path)
    assert fault.exists()
    # …and rotation does not drop the still-open fault file of this run.
    for i in range(crash_log.MAX_CRASH_LOGS + 2):
        p = crash_log.write_crash_log("test", f"tb {i}", state_root=tmp_path)
        assert p is not None
        os.utime(p, (2000 + i, 2000 + i))
    assert fault.exists()


def test_write_never_raises_on_unusable_dir(tmp_path: Path) -> None:
    # A file where the crash directory should be: mkdir fails, the
    # writer degrades to None instead of worsening the crash.
    (tmp_path / "drcode").write_text("not a directory", encoding="utf-8")
    assert crash_log.write_crash_log("test", "tb", state_root=tmp_path) is None


def test_install_sweeps_empty_fault_logs_of_dead_pids(tmp_path: Path) -> None:
    d = crash_dir(tmp_path)
    d.mkdir(parents=True)
    dead_empty = d / "faulthandler-999999999.log"
    dead_empty.write_text("")
    dead_dump = d / "faulthandler-999999998.log"
    dead_dump.write_text("Fatal Python error")
    crash_log.install_crash_hooks(state_root=tmp_path)
    assert not dead_empty.exists()
    assert dead_dump.exists()
    assert (d / f"faulthandler-{os.getpid()}.log").exists()


def test_install_rotates_old_logs(tmp_path: Path) -> None:
    d = crash_dir(tmp_path)
    d.mkdir(parents=True)
    for i in range(crash_log.MAX_CRASH_LOGS + 5):
        (d / f"crash-old-{i}.log").write_text("x")
    crash_log.install_crash_hooks(state_root=tmp_path)
    assert len(list(d.glob("*.log"))) <= crash_log.MAX_CRASH_LOGS


def test_headless_main_exit_discards_fault_file(tmp_path: Path, monkeypatch) -> None:
    import drcode

    crash_log.install_crash_hooks(state_root=tmp_path)
    fault = crash_dir(tmp_path) / f"faulthandler-{os.getpid()}.log"
    assert fault.exists()
    monkeypatch.setattr(sys, "argv", ["drcode", "--version"])
    drcode.main()
    assert not fault.exists()
