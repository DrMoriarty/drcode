"""Crash logging for the drcode TUI process.

When the TUI dies unexpectedly, whatever it printed is hard to retrieve:
stderr goes straight into the PTY of the hosting tab
(``desktop/pty_session.py``), the desktop shell drops the output the
moment its websocket detaches, and the Textual crash screen paints into
the same terminal — none of it survives the process. This module is the
disk-side witness: on the crash paths drcode itself writes a traceback
into a timestamped file under ``<state>/drcode/crash/`` so the file can
be opened after the tab (and the process) is gone.

Covered crash paths (installed by ``install_crash_hooks``):

- unhandled exception in the main thread → ``sys.excepthook``;
- unhandled exception inside the Textual app → Textual SWALLOWS it
  (``App._handle_exception`` paints the crash screen and ``App.run``
  returns normally), so ``DrCodeApp._handle_exception`` calls
  ``write_crash_log`` itself;
- unhandled exception in a worker thread → ``threading.excepthook``;
- fatal signals / hard faults (SIGSEGV, SIGBUS, …) → ``faulthandler``
  with a file opened at TUI start — a signal never reaches an
  excepthook, so the file must exist before the fault; it is created
  empty and removed again on the clean exit path
  (``discard_empty_faulthandler_log``), which is why a normal run
  leaves no crash files behind.

File layout: ``crash-<YYYYmmdd-HHMMSS>-<pid>[<n>].log`` written by the
Python-level hooks and ``faulthandler-<pid>.log`` held open for
faulthandler; rotation keeps at most ``MAX_CRASH_LOGS`` newest files.

State root resolution (at call time, never at import, so tests and
sandboxes can redirect it the same way ``DRCODE_USER_CONFIG_DIR``
redirects the config tree):

1. ``DRCODE_STATE_DIR`` — drcode-specific override (tests, sandboxes);
2. ``$XDG_STATE_HOME`` — the XDG convention;
3. ``~/.local/state`` — the XDG default (used verbatim on macOS too,
   which keeps the crash-dir path a stable cross-platform convention
   the desktop restart dialog can quote).

Nothing here may ever raise: the crash writer is among the last code a
dying process runs, and a failure inside it must not mask or worsen the
original crash (same spirit as principle 717651f7) — every public
function degrades to a no-op (``None``) on any error.
"""

from __future__ import annotations

import faulthandler
import os
import sys
import threading
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType

from .version import APP_VERSION

#: How many newest crash files the directory may hold; older ones are
#: deleted after every write.
MAX_CRASH_LOGS = 10

FAULT_LOG_PREFIX = "faulthandler"

__all__ = [
    "MAX_CRASH_LOGS",
    "crash_log_dir",
    "discard_empty_faulthandler_log",
    "install_crash_hooks",
    "install_termination_handlers",
    "write_crash_log",
]


def crash_log_dir(state_root: Path | None = None) -> Path:
    """Resolve (not create) the crash-log directory.

    ``state_root`` is the state directory itself (e.g. a test's tmp
    path); when None it is resolved from the environment — see the
    module docstring for the priority. The result is always
    ``<state_root>/drcode/crash``.
    """
    if state_root is None:
        override = os.environ.get("DRCODE_STATE_DIR")
        if override:
            state_root = Path(override)
        else:
            default = Path.home() / ".local" / "state"
            state_root = Path(os.environ.get("XDG_STATE_HOME", default))
    return Path(state_root) / "drcode" / "crash"


def write_crash_log(
    kind: str,
    detail: str,
    *,
    state_root: Path | None = None,
) -> Path | None:
    """Write one crash log and rotate; return its path or None.

    ``kind`` is a one-line crash classification (e.g. "unhandled
    exception in thread 'MainThread'"), ``detail`` the traceback text.
    Never raises: any filesystem failure degrades to None — a crash log
    must not turn a crash into a different crash.
    """
    try:
        log_dir = crash_log_dir(state_root)
        log_dir.mkdir(parents=True, exist_ok=True)
        path = _unique_path(log_dir, time.strftime("%Y%m%d-%H%M%S"))
        header = "\n".join(
            (
                "drcode crash log",
                f"time: {datetime.now(UTC).isoformat(timespec='seconds')}",
                f"version: {APP_VERSION}",
                f"platform: {sys.platform}",
                f"pid: {os.getpid()}",
                f"kind: {kind}",
                "-" * 60,
            )
        )
        path.write_text(header + "\n" + detail, encoding="utf-8")
        _rotate(log_dir)
        # An empty faulthandler file next to a real (Python-level) crash
        # log is pure noise: the fault file only earns its keep when a
        # fatal signal actually dumped into it.
        discard_empty_faulthandler_log(state_root=state_root)
        return path
    except Exception:  # noqa: BLE001 — never worsen the crash we are logging
        return None


def discard_empty_faulthandler_log(state_root: Path | None = None) -> None:
    """Remove THIS process's faulthandler file if it is still empty.

    Called on the clean exit path (``tui.app.run_app``) so a normal run
    leaves no crash files behind; a file that faulthandler actually
    dumped into (non-empty) is kept. Never raises.
    """
    try:
        log_dir = crash_log_dir(state_root)
        path = log_dir / f"{FAULT_LOG_PREFIX}-{os.getpid()}.log"
        if not path.is_file():
            return
        if path.stat().st_size > 0:
            return
        path.unlink()
        _close_fault_file()
    except OSError:
        pass


# The faulthandler file of the current process, if hooks are installed.
# Rotation must never delete the still-open file, and discard() closes
# the handle it unlinks.
_fault_file_path: Path | None = None
_fault_file_handle = None


def install_termination_handlers(state_root: Path | None = None) -> None:
    """On SIGTERM/SIGHUP drop the empty faulthandler file, then die by the
    same signal (default disposition restored and re-sent), so the exit
    status is unchanged. Main thread only; never raises."""
    import signal

    def _handler(signum: int, frame: object) -> None:
        discard_empty_faulthandler_log(state_root=state_root)
        signal.signal(signum, signal.SIG_DFL)
        os.kill(os.getpid(), signum)

    for name in ("SIGTERM", "SIGHUP"):
        sig = getattr(signal, name, None)
        if sig is None:
            continue
        try:
            signal.signal(sig, _handler)
        except (ValueError, OSError):
            pass


def _close_fault_file() -> None:
    global _fault_file_path, _fault_file_handle
    if _fault_file_handle is not None:
        try:
            _fault_file_handle.close()
        except OSError:
            pass
    _fault_file_handle = None
    _fault_file_path = None


def _unique_path(log_dir: Path, stamp: str) -> Path:
    """``crash-<stamp>-<pid>.log``, suffixed on a same-second collision."""
    path = log_dir / f"crash-{stamp}-{os.getpid()}.log"
    n = 1
    while path.exists():
        path = log_dir / f"crash-{stamp}-{os.getpid()}-{n}.log"
        n += 1
    return path


def _fault_file_pid(path: Path) -> int | None:
    """The pid encoded in ``faulthandler-<pid>.log``, else None."""
    prefix = f"{FAULT_LOG_PREFIX}-"
    if not path.name.startswith(prefix):
        return None
    try:
        return int(path.stem[len(prefix) :])
    except ValueError:
        return None


def _pid_alive(pid: int) -> bool:
    """Best effort; when unsure (non-POSIX, odd errors) report alive."""
    if sys.platform == "win32":
        return True  # os.kill(pid, 0) would TERMINATE the process there
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OverflowError:
        return False  # not a valid pid at all
    except OSError:
        return True
    return True


def _sweep_dead_fault_logs(log_dir: Path) -> None:
    """Delete EMPTY faulthandler files left by processes that are gone
    (SIGTERM / headless runs / tab closes die without Python cleanup).
    Non-empty files hold a real fault dump and are kept for rotation."""
    try:
        candidates = list(log_dir.glob(f"{FAULT_LOG_PREFIX}-*.log"))
    except OSError:
        return
    for path in candidates:
        pid = _fault_file_pid(path)
        if pid is None or pid == os.getpid() or _pid_alive(pid):
            continue
        try:
            if path.stat().st_size == 0:
                path.unlink()
        except OSError:
            pass


def _rotate(log_dir: Path) -> None:
    """Keep only the ``MAX_CRASH_LOGS`` newest ``*.log`` files."""
    try:
        logs = sorted(log_dir.glob("*.log"), key=lambda p: p.stat().st_mtime)
    except OSError:
        return
    excess = logs[:-MAX_CRASH_LOGS] if len(logs) > MAX_CRASH_LOGS else []
    for old in excess:
        if _fault_file_path is not None and old == _fault_file_path:
            continue  # still open for faulthandler in this process
        pid = _fault_file_pid(old)
        if pid is not None and _pid_alive(pid):
            continue  # another live drcode process still holds it open
        try:
            old.unlink()
        except OSError:
            pass


def install_crash_hooks(state_root: Path | None = None) -> None:
    """Route unhandled-exception and fatal-signal tracebacks to disk.

    Installs ``sys.excepthook``, ``threading.excepthook`` and
    ``faulthandler.enable(file=…)``. Idempotent (a second call with the
    hooks already in place is a no-op); the previous hooks are chained,
    so stderr still gets the traceback it always got. If the crash
    directory cannot be created, degrades to the default hooks — a
    missing crash log must never block the TUI from starting.
    """
    global _fault_file_path, _fault_file_handle
    if getattr(sys.excepthook, "_drcode_crash_hook", False):
        return
    try:
        log_dir = crash_log_dir(state_root)
        log_dir.mkdir(parents=True, exist_ok=True)
        fault_path = log_dir / f"{FAULT_LOG_PREFIX}-{os.getpid()}.log"
        fault_handle = fault_path.open("w", encoding="utf-8")
    except OSError:
        return
    _fault_file_path = fault_path
    _fault_file_handle = fault_handle
    faulthandler.enable(file=fault_handle)
    # Housekeeping at start, not only on write: processes killed by
    # SIGTERM leave empty files and no crash is ever written to rotate.
    _sweep_dead_fault_logs(log_dir)
    _rotate(log_dir)

    def _excepthook(
        exc_type: type[BaseException],
        exc_value: BaseException,
        exc_tb: TracebackType | None,
    ) -> None:
        write_crash_log(
            "unhandled exception in main thread",
            "".join(traceback.format_exception(exc_type, exc_value, exc_tb)),
            state_root=state_root,
        )
        prev_exc_hook(exc_type, exc_value, exc_tb)

    _excepthook._drcode_crash_hook = True  # type: ignore[attr-defined]

    def _thread_excepthook(args: threading.ExceptHookArgs) -> None:
        thread_name = args.thread.name if args.thread is not None else "?"
        write_crash_log(
            f"unhandled exception in thread '{thread_name}'",
            "".join(
                traceback.format_exception(
                    args.exc_type, args.exc_value, args.exc_traceback
                )
            ),
            state_root=state_root,
        )
        # Chain to the PRISTINE default, not to whatever threading.excepthook
        # holds now: embedding wrappers (pytest's thread-exception plugin)
        # would otherwise re-report the already-logged crash as their own.
        threading.__excepthook__(args)  # type: ignore[union-attr]

    prev_exc_hook = sys.excepthook
    sys.excepthook = _excepthook  # type: ignore[assignment]
    threading.excepthook = _thread_excepthook
