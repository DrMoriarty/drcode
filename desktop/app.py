"""DrCodeDesktop — thin native client around the drcode serve core.

pywebview window + the ``drcode serve`` lifecycle (the OpenCode
pattern): the shell spawns the unmodified onedir bundle
(``scripts/build-binary.sh`` → ``dist/drcode/drcode``) as a headless
``drcode serve`` server over the user's chosen project, reads the
base URL and the per-run token from its stdout (two flushed lines —
the contract in :mod:`serve_session`), and loads the bundled web
client straight from that server. Zero drcode logic lives here.

TABS: the window hosts several projects at once — one serve process
per tab (the pool in :mod:`tabs`); the page's tab strip (webui
``tabs.js``) drives the pool through the ``desktop_*`` bridge methods
below, and switching tabs navigates the window to the other session's
webui URL. On macOS the page blends under the system title bar (the
native traffic lights stay); elsewhere the strip is a row under the
native frame.

LEGACY: the previous launch mode — a PTY bridge (``desktop/server.py`` +
``desktop/pty_session.py``) relaying terminal bytes to an xterm.js page
served by the shell's own aiohttp server — lives on as the launch mode
of the separate legacy build (``DrCodeApp``, ``desktop/packaging.py
--legacy``); in the DrCodeDesktop shell it stays reachable through the
explicit ``--legacy-pty`` flag (or the DRCODE_DESKTOP_LEGACY=1
environment the legacy bundle's runtime hook sets).

Run from the repo root (dev mode)::

    uv run --group desktop python desktop/app.py --dev --project /path/to/project
    uv run --group desktop python desktop/app.py --dev --legacy-pty --project /path

Launching without ``--project`` (double-click in Finder, ``open -a``)
shows a native folder dialog first; cancelling it exits cleanly.

Frozen builds are produced by ``desktop/packaging.py`` (see that module).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn, Protocol

try:  # package import (tests) or script import (PyInstaller / dev run)
    from . import fonts as fonts_mod
    from . import projects as projects_mod
    from .serve_session import ServeSession, resolve_payload
    from .tabs import TabManager
except ImportError:  # pragma: no cover - script/frozen entry
    import fonts as fonts_mod  # type: ignore[no-redef]
    import projects as projects_mod  # type: ignore[no-redef]
    from serve_session import ServeSession, resolve_payload  # type: ignore[no-redef]
    from tabs import TabManager  # type: ignore[no-redef]

if TYPE_CHECKING:  # pragma: no cover - typing only (legacy PTY mode)
    from server import ShellContext

try:
    import webview
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "pywebview is required: run with `uv run --group desktop ...` "
        f"(desktop dependency group in pyproject.toml). Import error: {exc}"
    ) from exc

APP_TITLE = "DrCodeDesktop"
APP_TITLE_LEGACY = "DrCodeApp"
WINDOW_DEFAULTS = {"width": 1100, "height": 760, "min_size": (480, 320)}


class _TabUiAdapter:
    """Adapt DesktopApi to the tab pool's TabUI protocol (the bridge
    methods return status bools; the pool expects plain side effects)."""

    def __init__(self, api: DesktopApi) -> None:
        self._api = api

    def choose_project(self) -> str | None:
        return self._api.choose_project()

    def load_url(self, url: str) -> None:
        self._api.load_url(url)

    def set_title(self, title: str) -> None:
        self._api.set_title(title)

    def notify_state(self, state: dict) -> None:
        self._api.notify_state(state)

    def close_window(self) -> None:
        self._api.close_window()


def _exit_process(code: int) -> NoReturn:
    """End the process without waiting for pywebview's stuck threads.

    pywebview runs every js_api call on a plain — NON-daemon — thread
    (``webview/util.py:js_bridge_call``) and, once the method returns,
    answers the page from that same thread with a blocking
    ``Window.evaluate_js`` (a semaphore with no timeout). Closing the
    window while exactly such a round trip is in flight means the
    destroyed webview never invokes the completion handler, so those
    threads wait forever — and interpreter shutdown JOINS non-daemon
    threads. The GUI loop returns and the app keeps living as a
    window-less process: it sits in the Dock/tray, ignores the OS quit
    request and needs a force kill.

    Everything the shell owns (the serve process, or the legacy PTY
    sessions and server loop) is already torn down by ``main`` before
    this runs, so the leftover threads have nothing left to do — leave
    hard instead of joining them.
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except Exception:  # noqa: BLE001, S110 - flushing must never block exit
            pass
    os._exit(code)


def _frozen_js_dir_candidates() -> list[str]:
    """Where desktop.spec may have placed the webview_js data directory.

    PyInstaller's data placement differs per layout: onedir (Linux
    AppImage/.deb, Windows) puts datas under ``sys._MEIPASS``; the macOS
    .app bundle puts data-only directories in ``Contents/Resources``
    while ``sys._MEIPASS`` points at ``Contents/Frameworks``.
    """
    meipass = getattr(sys, "_MEIPASS", "")
    exe_dir = os.path.dirname(sys.executable)
    candidates = []
    if meipass:
        candidates.append(os.path.join(meipass, "webview_js"))
    candidates.append(os.path.join(exe_dir, "..", "Resources", "webview_js"))
    candidates.append(os.path.join(exe_dir, "webview_js"))
    return candidates


def _fix_frozen_pywebview_js() -> None:
    """Point pywebview's get_js_dir at the bundled JS assets when frozen.

    In a PyInstaller bundle pywebview's pure modules live in the PYZ and
    ``webview.util.get_js_dir`` looks for a ``webview/js`` directory next
    to a ``__file__`` that does not exist on disk; its only fallback is
    the py2app layout, so it raises FileNotFoundError. The cocoa/gtk
    backends swallow that exception inside ``inject_pywebview`` and the
    ``window.pywebview`` bridge is never injected (no native dialogs,
    recents, clipboard fallback, fullscreen, set_title). desktop.spec
    ships the assets to ``webview_js``; ``load_js_files`` resolves
    ``get_js_dir`` through the module globals at call time, so replacing
    the attribute is enough. Dev mode is untouched.
    """
    if not getattr(sys, "frozen", False):
        return
    import webview.util

    original = webview.util.get_js_dir
    bundled = next(
        (os.path.abspath(c) for c in _frozen_js_dir_candidates() if os.path.isdir(c)),
        None,
    )

    def _get_js_dir() -> str:
        if bundled is not None:
            return bundled
        return original()

    webview.util.get_js_dir = _get_js_dir


def _fix_cocoa_cmd_w() -> None:
    """Stop pywebview's cocoa host from closing the WINDOW on Cmd-W.

    ``webview.platforms.cocoa.WebKitHost.keyDown_`` intercepts Cmd-W and
    calls ``window.performClose_``, so the keydown never reaches the page
    and the page cannot give Cmd-W its own meaning (close the active
    item, not the whole window — the macOS convention). The wrapper
    routes a plain Cmd-W through ``super().keyDown_`` — the same path
    every unintercepted combo takes — so the page's own keydown handling
    decides what Cmd-W means. Every other combination, Cmd-Q included,
    is handed to the original method untouched.

    Works in dev mode and in frozen builds alike: in a PyInstaller bundle
    the pure-python pywebview modules (including this one) live in the
    PYZ and import normally; the method is looked up per class at call
    time, so patching before ``webview.start()`` is enough.
    """
    if sys.platform != "darwin":
        return
    try:
        from webview.platforms import cocoa
    except ImportError:  # pragma: no cover - non-cocoa backend
        return
    host = getattr(cocoa.BrowserView, "WebKitHost", None)
    if host is None or not hasattr(host, "keyDown_"):  # pragma: no cover
        return
    original = host.keyDown_
    # cocoa.py imports AppKit itself; resolve the mask through getattr so
    # both pyright and the frozen build stay happy (1 << 20 = SDK value).
    cmd_mask = int(getattr(getattr(cocoa, "AppKit", None), "NSCommandKeyMask", 1 << 20))

    def keyDown_(self, event):
        if event.modifierFlags() & cmd_mask and event.characters() == "w":
            # Forward to the WKWebView responder chain — what every
            # unintercepted combo (Cmd-T, Cmd+{) already does — so the
            # page sees the keydown and decides what Cmd-W means.
            super(host, self).keyDown_(event)
            return
        original(self, event)

    host.keyDown_ = keyDown_


def _payload_version(payload: Path) -> str | None:
    """App version for the welcome badge, read WITHOUT importing drcode.

    The shell must contain zero drcode logic, so the version comes from
    the same file drcode itself uses (``src/drcode/version.py`` reads the
    repo-root ``version``; PyInstaller copies it into the bundle,
    ``drcode.spec``). Frozen payload: the file sits in the payload root —
    next to the bundle executable (PyInstaller < 6 onedir) or under its
    ``_internal`` data dir (PyInstaller 6 onedir; the old onefile
    layout unpacks into a temp dir nobody outside can see — the badge
    simply degrades to absent there). Dev run: the repo root, one level
    above ``desktop/app.py``. Anything unreadable -> None; the UI just
    omits the badge, never a fatal condition.
    """
    candidates = [
        payload.parent / "_internal" / "version",
        payload.parent / "version",
        Path(__file__).resolve().parent.parent / "version",
    ]
    for candidate in candidates:
        try:
            text = candidate.read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if text:
            return text
    return None


class _LiveProjectHost(Protocol):
    """What DesktopApi needs from the serve session's state holder."""

    def live_project(self) -> str | None: ...


class DesktopApi:
    """Methods exposed to the web page as ``window.pywebview.api.*``.

    All methods return JSON-serializable values and are called from
    pywebview's own threads.
    """

    def __init__(
        self,
        window_holder: dict,
        ctx: _LiveProjectHost | None,
        payload: Path,
        *,
        tabs: TabManager | None = None,
    ) -> None:
        # ctx is the tab pool (exposes live_project()) or the legacy
        # PTY ShellContext; None in some direct-bridge unit tests that
        # never touch it. tabs is the pool behind the desktop_* tab
        # bridge — None in the legacy mode and in those unit tests,
        # where every desktop_* call degrades to "unsupported".
        self._window_holder = window_holder
        self._ctx = ctx
        self._tabs = tabs
        self._payload = payload

    # -- project selection -------------------------------------------------

    def choose_project(self) -> str | None:
        """Native folder dialog; returns the picked path or None."""
        window = self._window_holder.get("window")
        if window is None:
            return None
        result = window.create_file_dialog(webview.FOLDER_DIALOG)
        if not result:
            return None
        if isinstance(result, str):
            path = result
        else:
            path = result[0]
        return path or None

    def get_info(self) -> dict:
        return {
            "recents": projects_mod.load_recents(),
            "payload": str(self._payload),
            "project": self._ctx.live_project() if self._ctx is not None else None,
            "version": _payload_version(self._payload),
        }

    # -- terminal font settings --------------------------------------------

    def get_settings(self) -> dict:
        """Persisted shell settings (terminal font), nulls = defaults."""
        return projects_mod.load_font_settings()

    def set_font_settings(self, font_family: str | None, font_size: object) -> dict:
        """Validate (size clamped to 6–40), persist and confirm."""
        return projects_mod.save_font_settings(font_family, font_size)

    def get_available_fonts(self) -> list[str] | None:
        """Font families the OS/webview can actually render, sorted.

        ``None`` means "unknown" (the platform probe failed) — the JS
        side then shows the full curated list instead of filtering
        (fail-open). Cached per process: enumerating is cheap but not
        free (fc-list subprocess / CoreText walk), and the set does not
        change during a session.
        """
        fonts = fonts_mod.available_font_families()
        return sorted(fonts) if fonts is not None else None

    def open_recent(self, project: str) -> str | None:
        """Record-free convenience for the welcome screen (kept for parity)."""
        return project if Path(project).is_dir() else None

    def remove_recent(self, project: str) -> list:
        """Delete one entry from the recents; returns the updated list."""
        return projects_mod.remove_recent(project or "")

    # -- tabs (one `drcode serve` session per open project) -----------------

    def desktop_state(self) -> dict:
        """The tab-strip state for the page's boot: tabs + titlebar mode.

        ``supported: False`` in shells without the tab pool (legacy PTY
        mode, direct-bridge tests) — the page then renders no strip.
        ``titlebar`` tells the page where the strip lives: ``custom``
        (the page blends under the system title bar, macOS full-size
        content view) or ``system`` (a strip row under the native frame).
        """
        if self._tabs is None:
            return {"supported": False}
        return self._tabs.state()

    def desktop_open_tab(self) -> dict:
        """'+' in the strip: native folder dialog → new serve session."""
        if self._tabs is None:
            return {"ok": False, "error": "tabs are not available in this shell"}
        return self._tabs.open_tab()

    def desktop_close_tab(self, tab_id: str) -> dict:
        """'×' on a tab: its serve session is terminated; the window
        lives while at least one tab remains."""
        if self._tabs is None:
            return {"ok": False, "error": "tabs are not available in this shell"}
        return self._tabs.close_tab(tab_id or "")

    def desktop_activate_tab(self, tab_id: str) -> dict:
        """Switch the window to another tab (a page load of that
        session's webui URL)."""
        if self._tabs is None:
            return {"ok": False, "error": "tabs are not available in this shell"}
        return self._tabs.activate_tab(tab_id or "")

    # -- the TabUI adapter (what desktop/tabs.py drives) --------------------

    def load_url(self, url: str) -> None:
        """Navigate the window to another tab's webui URL.

        Deferred by a beat: pywebview answers every js_api call from the
        SAME thread with a blocking evaluate_js round trip (see
        ``_exit_process``); navigating INSIDE the call would aim that
        round trip at a page that is already being torn down.
        """
        window = self._window_holder.get("window")
        if window is None:
            return

        def _go() -> None:
            time.sleep(0.05)
            try:
                window.load_url(url)
            except Exception:  # noqa: BLE001, S110 - window may already be gone
                pass

        threading.Thread(
            target=_go, daemon=True, name="drcode-desktop-load-url"
        ).start()

    def notify_state(self, state: dict) -> None:
        """Push the tab state to the live page (background tab changes:
        a session died, a tab was closed from another surface)."""
        window = self._window_holder.get("window")
        if window is None:
            return
        try:
            payload_json = json.dumps(state)
            window.evaluate_js(
                "window.__drcodeDesktop && "
                f"window.__drcodeDesktop.onTabs({payload_json})"
            )
        except Exception:  # noqa: BLE001, S110 - window may already be gone
            pass

    # -- window controls ---------------------------------------------------

    def toggle_fullscreen(self) -> bool:
        window = self._window_holder.get("window")
        if window is None:
            return False
        window.toggle_fullscreen()
        return True

    def set_title(self, title: str) -> bool:
        window = self._window_holder.get("window")
        if window is None:
            return False
        setter = getattr(window, "set_title", None)
        if setter is None:  # stub windows in headless tests
            return False
        setter(title or APP_TITLE)
        return True

    def close_window(self) -> bool:
        window = self._window_holder.get("window")
        if window is None:
            return False
        window.destroy()
        return True

    # -- clipboard fallback -------------------------------------------------

    def set_clipboard(self, text: str) -> bool:
        """System clipboard from the Python side.

        The JS side prefers navigator.clipboard; this bridge covers
        WKWebView gesture restrictions and WebKitGTK quirks.
        """
        return set_system_clipboard(text)


def set_system_clipboard(text: str) -> bool:
    if not text:
        return False
    if sys.platform == "darwin":
        try:
            from AppKit import NSPasteboard  # type: ignore[import-not-found]  # pyobjc ships with pywebview on macOS

            pb = NSPasteboard.generalPasteboard()
            pb.clearContents()
            return bool(pb.setString_forType_(text, "public.utf8-plain-text"))
        except Exception:  # noqa: BLE001, S110 - best-effort clipboard, next fallback tried
            pass
    # Linux/other: try the usual CLI clipboard utilities.
    for cmd in (
        ["wl-copy"],
        ["xclip", "-selection", "clipboard"],
        ["xsel", "--clipboard", "--input"],
    ):
        try:
            proc = subprocess.run(
                cmd,
                input=text.encode("utf-8"),
                capture_output=True,
                timeout=3,
                check=False,
            )
            if proc.returncode == 0:
                return True
        except (OSError, subprocess.SubprocessError):
            continue
    return False


def _choose_project_macos() -> str | None:
    """Standalone NSOpenPanel — used BEFORE the pywebview loop exists.

    ``DesktopApi.choose_project`` needs a live window and therefore a
    running GUI loop; a Finder/Dock launch has neither yet. AppKit is
    already a runtime dependency (pywebview's cocoa backend imports it,
    and ``set_system_clipboard`` uses it directly).
    """
    try:
        # pyobjc ships with pywebview on macOS; pyright's pyobjc stubs
        # lack these names, hence the dual suppression.
        from AppKit import (
            NSApplication,  # type: ignore[import-not-found,reportAttributeAccessIssue]
            NSOpenPanel,  # type: ignore[import-not-found,reportAttributeAccessIssue]
        )

        # A modal panel needs an NSApplication even though no window
        # exists yet; sharedApplication() creates it lazily.
        NSApplication.sharedApplication()
        panel = NSOpenPanel.openPanel()
        panel.setCanChooseDirectories_(True)
        panel.setCanChooseFiles_(False)
        panel.setAllowsMultipleSelection_(False)
        panel.setMessage_("Choose a project folder for DrCodeDesktop")
        # NSModalResponseOK == 1 (resolved as a literal so the frozen
        # build never depends on the constant's availability).
        if panel.runModal() != 1:
            return None
        urls = panel.URLs()
        if not urls:
            return None
        return str(urls[0].path()) or None
    except Exception:  # noqa: BLE001 - no console under console=False: degrade, never traceback
        return None


def _choose_project_linux_gtk() -> str | None:
    """Standalone GTK3 folder dialog — used BEFORE the pywebview loop
    exists (the gtk backend is already a hidden import; GTK3 matches
    the WebKitGTK libs the shell bundles)."""
    try:
        import gi  # type: ignore[import-not-found]

        gi.require_version("Gtk", "3.0")
        from gi.repository import Gtk  # type: ignore[import-not-found]

        dialog = Gtk.FileChooserDialog(
            title="Choose a project folder for DrCodeDesktop",
            action=Gtk.FileChooserAction.SELECT_FOLDER,
        )
        dialog.add_buttons(
            "_Cancel", Gtk.ResponseType.CANCEL, "_Open", Gtk.ResponseType.OK
        )
        dialog.set_default_response(Gtk.ResponseType.OK)
        try:
            # run() runs its own nested main loop — no gtk.main() needed.
            if dialog.run() != Gtk.ResponseType.OK:
                return None
            return dialog.get_filename() or None
        finally:
            dialog.destroy()
    except Exception:  # noqa: BLE001 - no console under console=False: degrade, never traceback
        return None


def choose_project_standalone() -> str | None:
    """Native folder picker for a launch WITHOUT ``--project``.

    A double-click in Finder / ``open -a`` carries no project, but
    ``drcode serve`` needs one (its cwd) before it can start. The
    pywebview GUI loop is not running yet, so this cannot go through
    ``DesktopApi.choose_project`` (that needs a live window) — each
    platform gets a direct native modal call instead. Cancel, or a
    failed platform dialog, returns None: the caller exits quietly
    with code 0 (the frozen shell is built with console=False, so any
    traceback would be invisible anyway).
    """
    if sys.platform == "darwin":
        return _choose_project_macos()
    if sys.platform.startswith("linux"):
        return _choose_project_linux_gtk()
    return None


def _serve(ctx: ShellContext, ready: threading.Event) -> None:
    """Background thread: aiohttp server on its own loop, runs until app exit."""
    try:  # package-relative import (tests, `python -m desktop`)
        from .server import run_server
    except ImportError:  # pragma: no cover - script/frozen entry
        from server import run_server  # type: ignore[no-redef]
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    ctx.loop = loop

    async def _start() -> str:
        _runner, base_url = await run_server(ctx)
        return base_url

    try:
        base_url = loop.run_until_complete(_start())
        ctx.base_url = base_url
    except Exception as exc:  # pragma: no cover  # noqa: BLE001 - report any server failure
        ctx.startup_error = f"shell server failed to start: {exc}"
        ready.set()
        return
    ready.set()
    try:
        loop.run_forever()
    finally:
        loop.close()


def _enable_macos_titlebar_blend(window_holder: dict) -> None:
    """Blend the page UNDER the system title bar, traffic lights intact.

    This is the macOS half of the tabs-in-the-title-bar decision (see
    ``desktop/tabs.py``): NOT ``frameless=True`` — pywebview 5.4's
    frameless branch HIDES the standard window buttons (the traffic
    lights), which we must keep. Instead the titled window gets the
    full-size content view style mask plus a transparent, text-less
    title bar: the webview covers the whole window, the native traffic
    lights stay visible on top of it, and the page's tab strip renders
    in the title bar area (dragging via ``.pywebview-drag-region`` —
    pywebview routes it through ``pywebviewMoveWindow`` in every
    backend, frameless or not). Best-effort: any failure leaves the
    stock titled window and the page's strip simply sits under it.
    """
    if sys.platform != "darwin":
        return

    def _patch() -> None:
        window = window_holder.get("window")
        if window is None:
            return
        try:
            # The native handle exists once the GUI loop has shown the
            # window; shown.wait() is pywebview's own thread-safe gate.
            if not window.events.shown.wait(15):
                return
            native = getattr(window, "native", None)
            nswindow = getattr(native, "window", None)
            if nswindow is None:
                return
            import AppKit  # pyobjc ships with pywebview on macOS

            nswindow.setTitlebarAppearsTransparent_(True)
            hidden = int(getattr(AppKit, "NSWindowTitleHidden", 1))
            nswindow.setTitleVisibility_(hidden)
            full_size = int(
                getattr(AppKit, "NSWindowStyleMaskFullSizeContentView", 1 << 15)
            )
            nswindow.setStyleMask_(nswindow.styleMask() | full_size)
        except Exception:  # noqa: BLE001, S110 - cosmetic blend; degrade to stock title bar
            pass

    threading.Thread(target=_patch, daemon=True, name="drcode-desktop-titlebar").start()


def _main_serve(args: argparse.Namespace, payload: Path) -> int:
    """The default launch mode: the payload as ``drcode serve``, the
    webview on the bundled webui served by it.

    Tabs: the shell hosts SEVERAL projects — one ``drcode serve``
    process per tab (see :mod:`tabs`). ``--project`` opens the first
    tab; a launch WITHOUT ``--project`` (Finder double-click, ``open
    -a``) gets a native folder dialog before anything spawns; cancelling
    it exits cleanly with code 0. Further tabs are opened from the
    page's tab strip ('+'). The window lives while at least one tab is
    open; the last tab closing (or the last session exiting) destroys
    the window, and the shell mirrors a crashed session's non-zero exit
    code.
    """
    picked: str | None = None
    if not args.project:
        # GUI launch without --project: ask for the project folder with
        # a native modal dialog BEFORE the webview loop exists (the
        # pywebview-based DesktopApi.choose_project needs a live
        # window, which does not exist yet).
        picked = choose_project_standalone()
        if not picked:
            # Cancel (or a failed platform dialog): a clean, quiet exit
            # — the frozen shell has console=False, so neither the
            # user nor anyone else would see a traceback.
            return 0
        args.project = picked
    project = str(Path(args.project).resolve())
    if not Path(project).is_dir():
        if picked is not None:
            # A native folder dialog should never return a
            # non-directory; degrade quietly rather than die with a
            # message no console-less bundle can show.
            return 0
        raise SystemExit(f"not a directory: {project}")

    window_holder: dict = {}
    pool = TabManager(payload, app_title=APP_TITLE, session_factory=ServeSession)
    api = DesktopApi(window_holder, pool, payload, tabs=pool)
    pool.ui = _TabUiAdapter(api)  # the pool drives the window through DesktopApi

    result = pool.launch_tab(project, navigate=False)
    if not result.get("ok"):
        raise SystemExit(result.get("error", "drcode serve failed to start"))
    first_url = pool.active_url()
    if first_url is None:  # pragma: no cover - launch_tab guarantees it
        raise SystemExit("drcode serve did not report a webui URL")
    # The webui's auth rides in the query string on every asset (the
    # boot shim carries it over to /ws and the fetches).
    print(f"[desktop] serving on {project}, window url ready", flush=True)

    _fix_frozen_pywebview_js()
    _fix_cocoa_cmd_w()

    window = webview.create_window(
        pool.active_title() or APP_TITLE,
        url=first_url,
        js_api=api,
        width=WINDOW_DEFAULTS["width"],
        height=WINDOW_DEFAULTS["height"],
        min_size=WINDOW_DEFAULTS["min_size"],
        text_select=False,
    )
    window_holder["window"] = window
    print("[desktop] window created, starting GUI loop", flush=True)
    # The initial title goes straight into webview.create_window:
    # calling DesktopApi.set_title here (between create_window and
    # webview.start) blocks in pywebview's @_shown_call wrapper until
    # the `shown` event fires — which only happens inside the GUI loop
    # — and crashes the launch after a ~20 s timeout. Later title
    # changes (tab switches and openings) re-set it through the pool
    # via the JS bridge, after the GUI loop is running.
    _enable_macos_titlebar_blend(window_holder)

    try:
        webview.start(debug=os.environ.get("DRCODE_DESKTOP_DEBUG") == "1")
    except Exception as exc:
        print(f"[desktop] GUI loop crashed: {exc!r}", flush=True)
        raise
    finally:
        # Whether the window was closed by the user or by the last
        # serve session exiting: no headless core may outlive the
        # shell. A session that died ON ITS OWN with a non-zero code is
        # the shell's error; a SIGTERM we initiated is not.
        pool.shutdown()
    return pool.last_own_exit_code or 0


def _main_legacy_pty(args: argparse.Namespace, payload: Path) -> int:
    """The legacy launch mode: the PTY bridge + the shell's own aiohttp
    server + xterm.js (see desktop/server.py, desktop/pty_session.py).

    This is the launch mode of the separate legacy bundle (DrCodeApp,
    built with ``desktop/packaging.py --legacy`` — its runtime hook sets
    DRCODE_DESKTOP_LEGACY=1 so the mode is the default there); in the
    DrCodeDesktop shell it stays reachable behind --legacy-pty.
    """
    try:  # package-relative import (tests, `python -m desktop`)
        from .server import ShellContext
    except ImportError:  # pragma: no cover - script/frozen entry
        from server import ShellContext  # type: ignore[no-redef]

    ctx = ShellContext(str(payload))

    ready = threading.Event()
    server_thread = threading.Thread(
        target=_serve, args=(ctx, ready), daemon=True, name="drcode-desktop-server"
    )
    server_thread.start()
    if not ready.wait(timeout=10) or getattr(ctx, "startup_error", None):
        raise SystemExit(getattr(ctx, "startup_error", "shell server did not start"))

    url = f"{ctx.base_url}/?token={ctx.token}"
    if args.project:
        url += f"&project={args.project}"
    print(f"[desktop] serving on {ctx.base_url}, window url ready", flush=True)

    _fix_frozen_pywebview_js()
    _fix_cocoa_cmd_w()

    window_holder: dict = {}
    api = DesktopApi(window_holder, ctx, payload)

    # Recents: record on every successful launch (called in the server loop).
    def _record(project: str) -> None:
        projects_mod.add_recent(project, title=projects_mod.project_title(project))

    ctx.on_project_launched = _record

    window = webview.create_window(
        APP_TITLE_LEGACY,
        url=url,
        js_api=api,
        width=WINDOW_DEFAULTS["width"],
        height=WINDOW_DEFAULTS["height"],
        min_size=WINDOW_DEFAULTS["min_size"],
        text_select=False,
    )
    window_holder["window"] = window
    print("[desktop] window created, starting GUI loop", flush=True)

    # Clean exit of drcode (code 0) closes ITS tab, not the window; the
    # window goes away when the last tab is closed (driven from term.js).
    # The exited event usually reaches the client over its ws — this
    # evaluate_js hook covers the cases where it does not (reloading page,
    # detached tab) and is idempotent with the ws path.
    def _close_tab(tab_id: str) -> None:
        try:
            window.evaluate_js(
                f"window.__drcodeDesktop && window.__drcodeDesktop.closeTab({json.dumps(tab_id)})"
            )
        except Exception:  # noqa: BLE001, S110 - window may already be gone
            pass

    ctx.on_clean_exit = _close_tab

    try:
        webview.start(debug=os.environ.get("DRCODE_DESKTOP_DEBUG") == "1")
    except Exception as exc:
        print(f"[desktop] GUI loop crashed: {exc!r}", flush=True)
        raise
    finally:
        loop = ctx.loop
        if loop is not None and loop.is_running():
            try:
                stop = asyncio.run_coroutine_threadsafe(ctx.stop_all(), loop)
                stop.result(timeout=3)
            except Exception:  # noqa: BLE001, S110 - shutdown must not raise
                pass
            loop.call_soon_threadsafe(loop.stop)
        server_thread.join(timeout=3)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DrCodeDesktop shell")
    parser.add_argument(
        "--payload",
        help="path to the drcode onedir bundle executable (default: auto-resolve)",
    )
    parser.add_argument(
        "--project",
        help=(
            "open this project directory immediately; when omitted, a "
            "native folder dialog asks for it (cancel exits cleanly)"
        ),
    )
    parser.add_argument(
        "--dev",
        action="store_true",
        help="dev mode: resolve the payload from the repo (dist/ or desktop/resources/)",
    )
    parser.add_argument(
        "--legacy-pty",
        action="store_true",
        help=(
            "LEGACY launch mode: the PTY bridge + the shell's own xterm.js page "
            "instead of `drcode serve` + the bundled webui (the default mode of "
            "the DrCodeApp legacy bundle)"
        ),
    )
    args = parser.parse_args(argv)

    try:
        payload = Path(args.payload) if args.payload else resolve_payload()
    except FileNotFoundError as exc:
        raise SystemExit(str(exc))
    if not payload.is_file():
        raise SystemExit(f"payload not found: {payload}")

    if args.legacy_pty or os.environ.get("DRCODE_DESKTOP_LEGACY") == "1":
        return _main_legacy_pty(args, payload)
    return _main_serve(args, payload)


if __name__ == "__main__":
    _exit_process(main())
