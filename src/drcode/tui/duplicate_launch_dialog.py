"""The "project already open in another drcode" start-up dialog and its glue.

Consumes the detector of :mod:`drcode.instance_lock` (the `.drcode/tui.json`
descriptor): when `find_live_instance` reports a live local owner, the
interactive start asks the user what to do — exactly once, before the heavy
`DrCodeApp` is even constructed.

The dialog (:class:`DuplicateLaunchDialog`) offers three outcomes
(:class:`LaunchChoice`):

- **Exit** — the start is abandoned, exit code 0; the descriptor is not
  touched. (Escape and closing the host app mean the same.)
- **Start anyway** — the normal start. The descriptor stays with its
  previous owner: nothing is claimed (so nothing is overwritten) and
  nothing is released on exit (`release` only removes our own descriptor).
- **Kill the previous copy and open here** — :func:`terminate_instance`
  sends SIGTERM to the previous pid, waits up to `KILL_TIMEOUT` seconds,
  then SIGKILLs it; after that the descriptor is claimed and the start is
  normal. The dialog says that this interrupts the previous instance's
  running tasks. **Windows:** there is no portable, safe SIGTERM there
  (`os.kill` would terminate at once, without the grace period), so the
  kill button is hidden (`kill_supported()`) and `terminate_instance`
  refuses.

Because the dialog runs before `DrCodeApp` exists, it lives on a tiny host
app (:class:`DuplicateLaunchApp`) that does nothing but show the modal and
return its result — no tasks, MCP server, models or widgets are loaded.

Known limit: the descriptor carries only a pid, so a stale descriptor whose
pid was recycled by an unrelated process is indistinguishable from a live
drcode; the dialog names the pid so the user can judge before killing.

The best-effort `claim` (an unwritable `.drcode/` must not prevent the
start) and the release on every exit path are in :func:`run_guarded`, which
`tui.app.run_app` wraps around the app run.
"""

from __future__ import annotations

import os
import signal
import sys
import time
from collections.abc import Callable
from enum import StrEnum
from pathlib import Path
from typing import ClassVar, Final

from textual import on
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Static

from .. import instance_lock
from ..instance_lock import InstanceInfo
from ..mcp.endpoint import pid_alive
from ._markup_safe import literal

#: Seconds to wait for the previous copy to exit on SIGTERM before SIGKILL.
KILL_TIMEOUT: Final = 10.0
#: Extra seconds to wait for the process to disappear after SIGKILL.
KILL_GRACE: Final = 3.0
_POLL_INTERVAL: Final = 0.1


class LaunchChoice(StrEnum):
    """What the user decided in the duplicate-launch dialog."""

    EXIT = "exit"
    START_ANYWAY = "start_anyway"
    KILL_AND_START = "kill_and_start"


def kill_supported() -> bool:
    """Whether the "kill the previous copy" action exists on this platform."""
    return os.name != "nt"


def describe_instance(info: InstanceInfo) -> str:
    """`pid N, started YYYY-MM-DD HH:MM:SS` (local time)."""
    started = info.started_at.astimezone().strftime("%Y-%m-%d %H:%M:%S")
    return f"pid {info.pid}, started {started}"


class DuplicateLaunchDialog(ModalScreen[LaunchChoice]):
    """Modal "Project already open in another drcode" — three buttons."""

    BINDINGS: ClassVar = [
        Binding("escape", "exit_app", "Exit", priority=True),
    ]

    DEFAULT_CSS = """
    DuplicateLaunchDialog {
        align: center middle;
    }
    #dl-dialog {
        width: 76;
        max-width: 95%;
        height: auto;
        padding: 0 2 1 2;
        background: $panel;
        border: thick $warning;
    }
    #dl-title { text-style: bold; margin-bottom: 1; }
    #dl-body { height: auto; margin-bottom: 1; }
    #dl-warning { height: auto; color: $warning; margin-bottom: 1; }
    # The action footer, in the standard layout (cf. #mc-btn-col in
    # model_setup_app.py): a vertical button column pushed to the right,
    # one blank line between the buttons — Kill on top, then Start anyway,
    # and the primary Exit at the very bottom.
    #dl-buttons { height: auto; align-horizontal: right; }
    #dl-btn-col { width: auto; height: auto; margin-left: 1; }
    #dl-btn-col Button { width: auto; min-width: 0; margin: 0; }
    #dl-btn-col #dl-anyway, #dl-btn-col #dl-exit { margin-top: 1; }
    #dl-btn-col.no-kill #dl-anyway { margin-top: 0; }
    """

    def __init__(self, info: InstanceInfo, *, allow_kill: bool | None = None) -> None:
        super().__init__()
        self._info = info
        self._allow_kill = kill_supported() if allow_kill is None else allow_kill

    def compose(self) -> ComposeResult:
        with Vertical(id="dl-dialog"):
            yield Static(
                literal(
                    f"Project already open in another drcode "
                    f"({describe_instance(self._info)})"
                ),
                id="dl-title",
            )
            yield Static(
                "Two drcode copies over one project fight over the same task "
                "files, worktrees and the built-in MCP server.",
                id="dl-body",
            )
            if self._allow_kill:
                yield Static(
                    "Killing the previous copy interrupts the tasks it is "
                    "currently running.",
                    id="dl-warning",
                )
            with (
                Horizontal(id="dl-buttons"),
                Vertical(
                    id="dl-btn-col", classes="" if self._allow_kill else "no-kill"
                ),
            ):
                if self._allow_kill:
                    yield Button(
                        "Kill the previous copy and open here",
                        variant="error",
                        id="dl-kill",
                    )
                yield Button("Start anyway", id="dl-anyway")
                yield Button("Exit", variant="primary", id="dl-exit")

    def on_mount(self) -> None:
        self.query_one("#dl-exit", Button).focus()

    def action_exit_app(self) -> None:
        self.dismiss(LaunchChoice.EXIT)

    @on(Button.Pressed, "#dl-exit")
    def _exit_pressed(self) -> None:
        self.dismiss(LaunchChoice.EXIT)

    @on(Button.Pressed, "#dl-anyway")
    def _anyway_pressed(self) -> None:
        self.dismiss(LaunchChoice.START_ANYWAY)

    @on(Button.Pressed, "#dl-kill")
    def _kill_pressed(self) -> None:
        self.dismiss(LaunchChoice.KILL_AND_START)


class DuplicateLaunchApp(App[LaunchChoice]):
    """A minimal host: shows the dialog, exits with the chosen action."""

    def __init__(self, info: InstanceInfo) -> None:
        super().__init__()
        self._info = info

    def on_mount(self) -> None:
        self.push_screen(DuplicateLaunchDialog(self._info), self._chosen)

    def _chosen(self, choice: LaunchChoice | None) -> None:
        self.exit(choice or LaunchChoice.EXIT)


def ask_duplicate_launch(info: InstanceInfo) -> LaunchChoice:
    """Run the dialog on its own light app; anything but a clear answer
    (Ctrl+C, a crash of the host) means EXIT — the conservative choice."""
    try:
        result = DuplicateLaunchApp(info).run()
    except Exception:  # noqa: BLE001 — never turn a guard glitch into a kill
        return LaunchChoice.EXIT
    return result or LaunchChoice.EXIT


def _reap(pid: int) -> None:
    """Collect the exit status when the pid is our own child (a zombie
    still passes `pid_alive`); a no-op for everybody else's process."""
    waitpid = getattr(os, "waitpid", None)
    if waitpid is None:
        return
    try:
        waitpid(pid, getattr(os, "WNOHANG", 1))
    except (ChildProcessError, OSError):
        pass


def _wait_gone(pid: int, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while True:
        _reap(pid)
        if not pid_alive(pid):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(_POLL_INTERVAL)


def terminate_instance(
    pid: int, *, timeout: float = KILL_TIMEOUT, grace: float = KILL_GRACE
) -> bool:
    """SIGTERM `pid`, wait `timeout` s, then SIGKILL it; True when it is gone.

    POSIX only — returns False on Windows (see the module docstring) and
    for a pid that is our own. Blocking; call it before the app starts.
    """
    if not kill_supported() or pid <= 0 or pid == os.getpid():
        return False
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return True
    except OSError:
        return False
    if _wait_gone(pid, timeout):
        return True
    try:
        os.kill(pid, getattr(signal, "SIGKILL", signal.SIGTERM))
    except ProcessLookupError:
        return True
    except OSError:
        return False
    return _wait_gone(pid, grace)


def run_guarded(
    project_root: Path,
    run: Callable[[], object],
    *,
    ask: Callable[[InstanceInfo], LaunchChoice] | None = None,
    terminate: Callable[[int], bool] | None = None,
) -> bool:
    """Run `run` (the TUI) under the single-instance guard.

    Returns False when the user chose to exit (`run` was not called).

    1. `find_live_instance` → None: claim, run.
    2. A live owner: show the dialog once. EXIT → return False, nothing
       touched. START_ANYWAY → run without claiming. KILL_AND_START →
       `terminate` the owner (re-checking first that the descriptor still
       names a live process), then claim and run; a kill that does not
       take effect aborts the start with a message and `SystemExit(1)`.
    3. Whatever happened, `release` runs on the way out — it deletes only
       a descriptor that carries our own pid, so a foreign one survives.

    A failing `claim` (read-only `.drcode/`) is ignored: the guard is
    best-effort and must not stop drcode from starting.
    """
    ask = ask or ask_duplicate_launch
    terminate = terminate or terminate_instance
    claim_it = True
    info = instance_lock.find_live_instance(project_root)
    if info is not None:
        choice = ask(info)
        if choice is LaunchChoice.EXIT:
            return False
        if choice is LaunchChoice.START_ANYWAY:
            claim_it = False
        elif choice is LaunchChoice.KILL_AND_START:
            current = instance_lock.find_live_instance(project_root)
            if current is not None and not terminate(current.pid):
                print(
                    f"error: could not stop the previous drcode "
                    f"(pid {current.pid}); not starting.",
                    file=sys.stderr,
                )
                raise SystemExit(1)
        else:  # defensive: an unknown answer is a refusal
            return False
    try:
        if claim_it:
            try:
                instance_lock.claim(project_root)
            except OSError:
                pass
        run()
    finally:
        instance_lock.release(project_root)
    return True
