"""Serve session: spawn the drcode payload as ``drcode serve``.

The desktop shell's default launch mode (the OpenCode pattern): the
payload runs as a headless REST+WS server over the project (the E1
pipeline inside a server process — :func:`drcode.server.app_state.
serve_from_cli`), and the webview loads the bundled webui straight from
that server. The shell is a thin client: zero drcode logic, it only
spawns the process, reads the connection details from its stdout, and
tears the process down on exit.

The stdout contract of ``drcode serve`` (``run_serve`` in
``src/drcode/server/app_state.py``) is exactly two flushed lines::

    drcode serve: http://127.0.0.1:<port>
    drcode serve: token <token>

:class:`ServeSession` parses those (via :func:`parse_serve_url` /
:func:`parse_serve_token`), fires ``on_ready(base_url, token)`` once both
are seen, and ``on_exit(code)`` exactly once when the process is reaped.
The project is passed as the child's ``cwd`` — ``drcode serve`` operates
on the working directory, so ``--project`` reaches the server this way,
not through the old ws/pty bridge.
"""

from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path

from spawn_env import child_environment

# The stdout contract of `drcode serve` (see module docstring).
SERVE_URL_RE = re.compile(r"^drcode serve: (https?://\S+)$")
SERVE_TOKEN_RE = re.compile(r"^drcode serve: token (\S+)$")

# How long the shell waits for the two stdout lines after the spawn. The
# first run builds the full headless pipeline (task storage, MCP, …), so
# this must be generous; DRCODE_DESKTOP_SERVE_TIMEOUT overrides it.
READY_TIMEOUT_SECONDS = 30.0

# How many trailing stderr bytes are kept for the failure report.
_STDERR_TAIL_BYTES = 4000


def parse_serve_url(line: str) -> str | None:
    """The base URL from one stdout line, or None if it is not one."""
    m = SERVE_URL_RE.match(line.strip())
    return m.group(1) if m else None


def parse_serve_token(line: str) -> str | None:
    """The per-run token from one stdout line, or None if it is not one."""
    m = SERVE_TOKEN_RE.match(line.strip())
    return m.group(1) if m else None


class ServeSession:
    """One ``drcode serve`` process behind one project.

    ``on_ready(base_url, token)`` fires (from the stdout reader thread)
    once both contract lines have been parsed; ``on_exit(code)`` exactly
    once when the child is reaped. Both callbacks must be fast and
    thread-safe — the shell routes anything UI-facing through its own
    synchronization.
    """

    def __init__(
        self,
        payload: str,
        project: str | Path,
        *,
        on_ready: Callable[[str, str], None] | None = None,
        on_exit: Callable[[int], None] | None = None,
    ) -> None:
        self.payload = payload
        self.project = str(project)
        self._on_ready = on_ready
        self._on_exit = on_exit
        self._env = child_environment()

        self.base_url: str | None = None
        self.token: str | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._exit_code: int | None = None
        self._ready_fired = False
        self._exit_fired = False
        self._reaped = threading.Event()
        self._ready_ev = threading.Event()
        self._stderr_tail = bytearray()

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> None:
        """Spawn the payload with ``serve``; the reader threads take over."""
        self._proc = subprocess.Popen(
            [self.payload, "serve"],
            cwd=self.project,
            env=self._env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        threading.Thread(
            target=self._read_stdout, name="drcode-serve-stdout", daemon=True
        ).start()
        threading.Thread(
            target=self._read_stderr, name="drcode-serve-stderr", daemon=True
        ).start()
        threading.Thread(
            target=self._reap, name="drcode-serve-reaper", daemon=True
        ).start()

    def _read_stdout(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        for raw in iter(self._proc.stdout.readline, b""):
            line = raw.decode("utf-8", "replace")
            url = parse_serve_url(line)
            if url is not None:
                self.base_url = url
            token = parse_serve_token(line)
            if token is not None:
                self.token = token
            if (
                not self._ready_fired
                and self.base_url is not None
                and self.token is not None
            ):
                self._ready_fired = True
                self._ready_ev.set()
                if self._on_ready is not None:
                    self._on_ready(self.base_url, self.token)

    def _read_stderr(self) -> None:
        assert self._proc is not None and self._proc.stderr is not None
        for raw in iter(self._proc.stderr.readline, b""):
            self._stderr_tail.extend(raw)
            del self._stderr_tail[:-_STDERR_TAIL_BYTES]

    def _reap(self) -> None:
        assert self._proc is not None
        code = self._proc.wait()
        self._exit_code = code
        self._reaped.set()
        if not self._exit_fired:
            self._exit_fired = True
            if self._on_exit is not None:
                self._on_exit(code)

    # -- readiness / status --------------------------------------------------

    def wait_ready(self, timeout: float | None = None) -> tuple[str, str] | None:
        """Block until both contract lines arrived; (base_url, token) or None.

        The timeout defaults to READY_TIMEOUT_SECONDS (overridable via the
        DRCODE_DESKTOP_SERVE_TIMEOUT env var). On timeout the session is
        NOT terminated — the caller decides (main() terminates and reports
        the stderr tail).
        """
        if timeout is None:
            raw = os.environ.get("DRCODE_DESKTOP_SERVE_TIMEOUT")
            try:
                timeout = float(raw) if raw else READY_TIMEOUT_SECONDS
            except ValueError:
                timeout = READY_TIMEOUT_SECONDS
        if not self._ready_ev.wait(timeout):
            return None
        if self.base_url is None or self.token is None:
            return None
        return self.base_url, self.token

    def live_project(self) -> str | None:
        """The project this serve session runs over (informational)."""
        return self.project

    @property
    def exit_code(self) -> int | None:
        return self._exit_code

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def stderr_tail(self) -> str:
        """The stderr bytes collected so far (tail), decoded lossily."""
        return self._stderr_tail.decode("utf-8", "replace")

    # -- control -----------------------------------------------------------

    def terminate(self, *, grace: float = 3.0) -> None:
        """Ask the server to quit (SIGTERM); force-kill after ``grace``.

        ``drcode serve`` handles SIGTERM as its graceful-stop path (the
        runner and workers are torn down inside ``run_serve``). Non-
        blocking: the escalation runs on a daemon thread.
        """
        proc = self._proc
        if proc is None or proc.poll() is not None:
            return
        try:
            # The spawn used start_new_session=True: signal the whole
            # group so no orphaned grandchild keeps the pipes open.
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                proc.terminate()
            except ProcessLookupError:
                return

        def _escalate() -> None:
            try:
                proc.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except (ProcessLookupError, PermissionError, OSError):
                    try:
                        proc.kill()
                    except ProcessLookupError:
                        pass

        threading.Thread(
            target=_escalate, name="drcode-serve-stop", daemon=True
        ).start()

    def wait_exit(self, timeout: float | None = None) -> int | None:
        """Block for the exit code (None on timeout)."""
        if not self._reaped.wait(timeout):
            return None
        return self._exit_code


def payload_argv(payload: str) -> list[str]:
    """argv to run the payload as the headless serve server."""
    return [payload, "serve"]


def resolve_payload() -> Path:
    """Locate the bundled drcode payload.

    Frozen app: <_MEIPASS>/resources/drcode/drcode (datas entry in
    desktop.spec). Dev mode: desktop/resources/drcode/drcode, then
    dist/drcode/drcode at the repo root. Shared with the legacy PTY
    path — the resolution rules are identical; the function also exists
    in ``pty_session.py`` for the historical import path.
    """
    exe = "drcode.exe" if sys.platform == "win32" else "drcode"
    candidates: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / "resources" / "drcode" / exe)
    here = Path(__file__).resolve().parent
    candidates.extend(
        [
            here / "resources" / "drcode" / exe,
            here.parent / "dist" / "drcode" / exe,
        ]
    )
    for path in candidates:
        if path.is_file():
            return path
    tried = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        "drcode payload not found (build it with `bash scripts/build-binary.sh`); "
        f"looked in: {tried}"
    )
