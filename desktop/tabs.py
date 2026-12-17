"""Tab pool: one ``drcode serve`` session per open project tab.

The DrCodeDesktop shell hosts SEVERAL projects in one window: every tab
spawns its own headless ``drcode serve`` over the picked project folder
(the same spawn path an explicit ``--project`` takes —
:class:`serve_session.ServeSession`), and the webview navigates between
the tabs by loading each session's webui URL (token included — every
page load is a fresh boot of the bundled web client, which renders the
tab strip from :meth:`TabManager.state`).

Zero drcode logic lives here: the pool only spawns processes, reads the
stdout contract, tears sessions down and keeps the tab bookkeeping. All
UI-facing side effects (native folder dialog, ``load_url``, window
title, state pushes) go through the :class:`TabUI` adapter the shell
implements (``DesktopApi`` in ``desktop/app.py``) — the pool itself
never touches webview.

Decision (tabs in the title bar): on macOS the shell keeps the NATIVE
titled window and blends the page under the titlebar (transparent
titlebar + full-size content view — see ``_enable_macos_titlebar_blend``
in ``desktop/app.py``), so the tab strip renders in the system title
bar area with the native traffic lights intact and drags via
``.pywebview-drag-region``. Where that blend is unavailable (Linux
WebKitGTK), the strip falls back to a row UNDER the system title bar —
the window keeps its native frame. Neither path uses
``frameless=True``: pywebview 5.4 hides the traffic lights with it.
"""

from __future__ import annotations

import sys
import threading
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

try:  # package import (tests, `python -m desktop`) or script import (frozen)
    from . import projects as projects_mod
    from .serve_session import ServeSession
except ImportError:  # pragma: no cover - script/frozen entry
    import projects as projects_mod  # type: ignore[no-redef]
    from serve_session import ServeSession  # type: ignore[no-redef]

#: A launch is a full headless pipeline per project — keep a sane cap so
#: a click-happy user cannot pile up dozens of serve processes.
MAX_TABS = 12


class TabUI(Protocol):
    """What the tab pool needs from the shell's UI layer (structural).

    Implemented by ``DesktopApi`` (desktop/app.py, through
    ``_TabUiAdapter``). Every method is called from the pool's own
    threads (js_api threads, session reapers) and must be tolerant of a
    missing/destroyed window.
    """

    def choose_project(self) -> str | None: ...

    def load_url(self, url: str) -> None: ...

    def set_title(self, title: str) -> None: ...

    def notify_state(self, state: dict) -> None: ...

    def close_window(self) -> None: ...


class Tab:
    """One open project tab: its project folder and its serve session."""

    __slots__ = ("id", "project", "session", "title", "url")

    def __init__(self, tab_id: str, project: str, title: str) -> None:
        self.id = tab_id
        self.project = project
        self.title = title
        self.session: ServeSession | None = None
        self.url: str | None = None


class TabManager:
    """Owns the open tabs and their serve processes.

    ``session_factory`` is the constructor used to spawn a session —
    a parameter so tests (and monkeypatches on the shell module's name)
    can substitute a stub without touching this module's import.
    """

    def __init__(
        self,
        payload: str | Path,
        *,
        app_title: str = "DrCodeDesktop",
        session_factory: Callable[..., ServeSession] = ServeSession,
    ) -> None:
        self.payload = str(payload)
        self.app_title = app_title
        self._session_factory = session_factory
        self.ui: TabUI | None = None  # attached by the shell after setup
        self._tabs: list[Tab] = []
        self._active_id: str | None = None
        self._lock = threading.RLock()
        self._shutting_down = False
        #: The exit code of the last session that died ON ITS OWN with a
        #: non-zero code (a crash) — the shell mirrors it as its own
        #: exit code when the window goes away.
        self.last_own_exit_code: int | None = None

    # -- queries ------------------------------------------------------------

    def state(self) -> dict:
        """The full tab state for the page's tab strip (JSON-able).

        ``titlebar`` is the shell's per-platform placement decision (see
        the module docstring): ``custom`` — the strip renders in the
        system title bar area (macOS full-size content view), ``system``
        — a strip row under the native frame.
        """
        with self._lock:
            return {
                "supported": True,
                "active": self._active_id,
                "titlebar": "custom" if sys.platform == "darwin" else "system",
                "tabs": [
                    {
                        "id": t.id,
                        "title": t.title,
                        "project": t.project,
                        "active": t.id == self._active_id,
                    }
                    for t in self._tabs
                ],
            }

    def live_project(self) -> str | None:
        """The active tab's project (the DesktopApi._ctx contract)."""
        with self._lock:
            tab = self._active_tab()
            return tab.project if tab is not None else None

    def active_url(self) -> str | None:
        with self._lock:
            tab = self._active_tab()
            return tab.url if tab is not None else None

    def active_title(self) -> str | None:
        with self._lock:
            tab = self._active_tab()
            return self._window_title(tab) if tab is not None else None

    # -- lifecycle ------------------------------------------------------------

    def open_tab(self) -> dict:
        """'+' in the strip: the native folder dialog picks the project,
        then :meth:`launch_tab` spawns its session."""
        if self.ui is None:
            return {"ok": False, "error": "tab UI is not attached"}
        project = self.ui.choose_project()
        if not project:
            return {"ok": False, "error": "cancelled"}
        return self.launch_tab(project)

    def launch_tab(self, project: str, *, navigate: bool = True) -> dict:
        """Spawn a serve session over ``project`` and open a tab for it.

        Blocks until the stdout contract arrives (the readiness wait of
        ``ServeSession`` — generous on purpose, the first run builds the
        whole headless pipeline). Called from a js_api thread, so the
        block is fine; the page keeps the strip in its busy state.
        Returns ``{"ok": True, "state": …}`` or ``{"ok": False, "error": …}``.
        """
        project = str(Path(project).expanduser().resolve())
        if not Path(project).is_dir():
            return {
                "ok": False,
                "error": f"not a directory: {project}",
                "state": self.state(),
            }
        with self._lock:
            if len(self._tabs) >= MAX_TABS:
                return {
                    "ok": False,
                    "error": f"tab limit reached ({MAX_TABS})",
                    "state": self.state(),
                }
            tab = Tab(
                uuid.uuid4().hex[:12], project, projects_mod.project_title(project)
            )
            self._tabs.append(tab)
        tab.session = self._session_factory(
            self.payload, project, on_exit=lambda code: self._on_tab_exit(tab, code)
        )
        tab.session.start()
        ready = tab.session.wait_ready()
        if ready is None:
            # Discard BEFORE terminating: the reaper's exit callback
            # must never see the tab in the pool, or the SIGTERM we
            # initiate here would be misread as the shell's crash code.
            self._discard(tab.id)
            tab.session.terminate()
            message = "drcode serve did not report ready"
            tail = tab.session.stderr_tail().strip()
            if tail:
                message += f"; serve stderr tail:\n{tail[-2000:]}"
            return {"ok": False, "error": message, "state": self.state()}
        base_url, token = ready
        tab.url = f"{base_url}/?token={token}"
        # One successful launch per tab (the same record the single-
        # project shell made on every launch).
        projects_mod.add_recent(project, title=tab.title)
        with self._lock:
            self._active_id = tab.id
        if navigate:
            if self.ui is not None:
                self.ui.set_title(self._window_title(tab))
                self.ui.load_url(tab.url)
            self._notify()
        return {"ok": True, "state": self.state()}

    def close_tab(self, tab_id: str) -> dict:
        """Close one tab: its serve session is terminated.

        Closing the ACTIVE tab navigates to a neighbor; closing the LAST
        tab closes the window (the app's exit path — same as the
        single-project shell, where a window close terminated the serve
        process).
        """
        with self._lock:
            tab = self._find(tab_id)
            if tab is None:
                return {"ok": False, "error": "unknown tab"}
            was_active = tab.id == self._active_id
            index = self._tabs.index(tab)
            self._tabs.remove(tab)
        if tab.session is not None:
            tab.session.terminate()
        navigated = False
        if was_active:
            navigated = self._activate_neighbor(index)
        if not navigated:
            self._notify()
        return {"ok": True, "state": self.state()}

    def activate_tab(self, tab_id: str) -> dict:
        """Switch the window to another tab's session (a page reload of
        that session's webui URL — the full content swap)."""
        with self._lock:
            tab = self._find(tab_id)
            if tab is None:
                return {"ok": False, "error": "unknown tab"}
            if tab.id != self._active_id:
                self._active_id = tab.id
        if self.ui is not None and tab.url is not None:
            self.ui.set_title(self._window_title(tab))
            self.ui.load_url(tab.url)
        return {"ok": True, "state": self.state()}

    def shutdown(self) -> None:
        """Terminate every live session (window gone / app exiting).

        The tab bookkeeping is kept (not cleared): the shell reads the
        active project for its exit report after the GUI loop is gone,
        and late exit callbacks of the terminated sessions are ignored
        via the shutting-down flag — a SIGTERM we initiated is not a
        crash and must not become the shell's exit code.
        """
        self._shutting_down = True
        with self._lock:
            tabs = list(self._tabs)
        for tab in tabs:
            if tab.session is not None:
                tab.session.terminate()
        for tab in tabs:
            if tab.session is not None:
                tab.session.wait_exit(timeout=3)

    # -- internals ------------------------------------------------------------

    def _find(self, tab_id: str) -> Tab | None:
        for tab in self._tabs:
            if tab.id == tab_id:
                return tab
        return None

    def _active_tab(self) -> Tab | None:
        if self._active_id is None:
            return None
        return self._find(self._active_id)

    def _discard(self, tab_id: str) -> None:
        with self._lock:
            tab = self._find(tab_id)
            if tab is not None:
                self._tabs.remove(tab)

    def _window_title(self, tab: Tab) -> str:
        return f"{tab.title} — {self.app_title}"

    def _activate_neighbor(self, index: int) -> bool:
        """Make the removed active tab's neighbor active and navigate to
        it. No tabs left → close the window (the app exits) and return
        False so the caller skips a pointless state push."""
        with self._lock:
            if self._tabs:
                neighbor = self._tabs[min(index, len(self._tabs) - 1)]
                self._active_id = neighbor.id
            else:
                neighbor = None
                self._active_id = None
        if neighbor is None:
            if self.ui is not None:
                self.ui.close_window()
            return False
        if self.ui is not None and neighbor.url is not None:
            self.ui.set_title(self._window_title(neighbor))
            self.ui.load_url(neighbor.url)
        return True

    def _on_tab_exit(self, tab: Tab, code: int) -> None:
        """A session died on its own (crash or clean stop): its tab is
        gone with it — the thin client has nothing to show for a dead
        core. A non-zero exit is remembered as the shell's exit code."""
        if self._shutting_down:
            return  # the shell's own SIGTERM teardown, not a crash
        with self._lock:
            if self._find(tab.id) is None:
                return  # already closed explicitly (or torn down)
            was_active = tab.id == self._active_id
            index = self._tabs.index(tab)
            self._tabs.remove(tab)
        if code != 0:
            self.last_own_exit_code = code
        if was_active:
            # Navigates to a neighbor — or closes the window when the
            # last session is gone (the single-project behavior).
            self._activate_neighbor(index)
        else:
            self._notify()

    def _notify(self) -> None:
        if self.ui is None:
            return
        try:
            self.ui.notify_state(self.state())
        except Exception:  # noqa: BLE001, S110 - UI push is best-effort
            pass
