"""The desktop shell's serve mode (task W3): the payload as ``drcode serve``.

Headless smoke checks of what the shell owns in the new launch mode:
the stdout contract parsing, the serve session lifecycle, and the
main() wiring — the webview receives the webui URL with the per-run
token, and the serve process never outlives the shell. The pywebview
window is mocked (a GUI session is needed only for a manual smoke run,
see desktop/README.md).
"""

from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import pytest

# The desktop shell's modules live in desktop/ and are written as plain
# top-level modules (they are also loaded as scripts by PyInstaller), so
# put that directory on sys.path for the import. APPEND, never prepend:
# desktop/packaging.py would otherwise shadow the PyPI `packaging`
# package (packaging.requirements) for the whole pytest process and
# break collection of unrelated test modules.
DESKTOP_DIR = Path(__file__).resolve().parent.parent / "desktop"
if str(DESKTOP_DIR) not in sys.path:
    sys.path.append(str(DESKTOP_DIR))

import projects  # type: ignore[import-not-found]
from serve_session import (  # type: ignore[import-not-found]
    ServeSession,
    parse_serve_token,
    parse_serve_url,
)


@pytest.fixture(autouse=True)
def config_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolate the desktop's own config file (recents) from the real
    ~/.config — main() records a recent on every successful launch."""
    d = tmp_path / "config"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(d))
    return d


# ---------------------------------------------------------------------------
# The `drcode serve` stdout contract
# ---------------------------------------------------------------------------


def test_parse_serve_url() -> None:
    assert (
        parse_serve_url("drcode serve: http://127.0.0.1:51234")
        == "http://127.0.0.1:51234"
    )
    assert parse_serve_url("  drcode serve: http://127.0.0.1:1  ") == (
        "http://127.0.0.1:1"
    )
    assert parse_serve_url("something else") is None
    assert parse_serve_url("drcode serve: token abc") is None


def test_parse_serve_token() -> None:
    assert parse_serve_token("drcode serve: token s3cr3t_") == "s3cr3t_"
    assert parse_serve_token("drcode serve: http://127.0.0.1:1") is None
    assert parse_serve_token("") is None


# ---------------------------------------------------------------------------
# A stand-in payload speaking the real stdout contract
# ---------------------------------------------------------------------------


def _make_payload(tmp_path: Path, *, exit_after: float | None = None) -> Path:
    """A fake onedir payload: prints the two contract lines, then stays
    up (or exits on its own after `exit_after` seconds)."""
    body = 'echo "drcode serve: http://127.0.0.1:8123"\n'
    body += 'echo "drcode serve: token smoke-token"\n'
    if exit_after is None:
        body += "sleep 60\n"
    else:
        body += f"sleep {exit_after}\n"
    script = tmp_path / "payload.sh"
    script.write_text(f"#!/bin/sh\n{body}", encoding="utf-8")
    script.chmod(0o755)
    return script


# ---------------------------------------------------------------------------
# ServeSession lifecycle
# ---------------------------------------------------------------------------


def test_serve_session_ready_and_terminate(tmp_path: Path) -> None:
    payload = _make_payload(tmp_path)
    session = ServeSession(str(payload), tmp_path)
    session.start()
    try:
        ready = session.wait_ready(timeout=10)
        assert ready is not None
        base_url, token = ready
        assert base_url == "http://127.0.0.1:8123"
        assert token == "smoke-token"
        assert session.alive
        assert session.live_project() == str(tmp_path)
    finally:
        session.terminate()
    code = session.wait_exit(timeout=10)
    assert code is not None  # terminated, not hung
    assert not session.alive


def test_serve_session_exit_callback_fires(tmp_path: Path) -> None:
    payload = _make_payload(tmp_path, exit_after=0.2)
    exits: list[int] = []
    session = ServeSession(str(payload), tmp_path, on_exit=exits.append)
    session.start()
    code = session.wait_exit(timeout=10)
    assert code == 0
    assert exits == [0]
    assert session.exit_code == 0


def test_serve_session_not_ready_without_contract(tmp_path: Path) -> None:
    """A payload that never prints the contract lines never becomes
    ready — wait_ready returns None on timeout (the shell then reports
    the stderr tail and terminates the process)."""
    script = tmp_path / "silent.sh"
    script.write_text("#!/bin/sh\nsleep 60\n", encoding="utf-8")
    script.chmod(0o755)
    session = ServeSession(str(script), tmp_path)
    session.start()
    try:
        assert session.wait_ready(timeout=1.5) is None
    finally:
        session.terminate()
    session.wait_exit(timeout=10)


# ---------------------------------------------------------------------------
# main() wiring — the webview receives the webui URL with the token
# ---------------------------------------------------------------------------


def _install_webview_mock(monkeypatch: pytest.MonkeyPatch) -> dict:
    """Replace pywebview's create_window/start with a recording stub."""
    import app as app_mod  # type: ignore[import-not-found]

    created: dict = {}

    class _StubWindow:
        def __init__(self) -> None:
            self.destroyed = False

        def destroy(self) -> None:
            self.destroyed = True

    def fake_create_window(title: str, url: str = "", **kwargs: object) -> _StubWindow:
        created["title"] = title
        created["url"] = url
        created["kwargs"] = kwargs
        window = _StubWindow()
        created["window"] = window
        return window

    def fake_start(debug: bool = False) -> None:
        # The GUI loop returns immediately: the smoke run ends here, and
        # main()'s finally block must tear the serve process down.
        created["started"] = True

    monkeypatch.setattr(app_mod.webview, "create_window", fake_create_window)
    monkeypatch.setattr(app_mod.webview, "start", fake_start)
    return created


def test_main_serve_mode_loads_webui_url_with_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The default launch mode: the webview is created on the webui URL
    served by the spawned serve process, token in the query string —
    and the serve process is terminated when the GUI loop ends."""
    import app as app_mod  # type: ignore[import-not-found]

    payload = _make_payload(tmp_path)
    project = tmp_path / "proj"
    project.mkdir()
    created = _install_webview_mock(monkeypatch)

    rc = app_mod.main(["--payload", str(payload), "--project", str(project)])

    assert rc == 0
    assert created["started"] is True
    # The initial title is passed straight into webview.create_window:
    # the active tab's project-derived title, not the bare app name.
    assert created["title"] == "proj — " + app_mod.APP_TITLE
    url = created["url"]
    assert url is not None
    base, query = url.split("?", 1)
    assert base == "http://127.0.0.1:8123/"
    assert query.startswith("token=")
    assert query.removeprefix("token=") == "smoke-token"
    # The webui's js_api bridge is wired (window controls, recents...).
    assert created["kwargs"]["js_api"] is not None
    assert created["kwargs"]["js_api"]._ctx.live_project() == str(project)


def test_main_serve_process_does_not_outlive_shell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = _make_payload(tmp_path)
    project = tmp_path / "proj"
    project.mkdir()
    _install_webview_mock(monkeypatch)
    import app as app_mod  # type: ignore[import-not-found]

    started: list[ServeSession] = []
    original_init = ServeSession.__init__

    def _spy_init(self: ServeSession, *args: object, **kwargs: object) -> None:
        original_init(self, *args, **kwargs)  # type: ignore[arg-type]
        started.append(self)

    monkeypatch.setattr(app_mod.ServeSession, "__init__", _spy_init)
    rc = app_mod.main(["--payload", str(payload), "--project", str(project)])
    assert rc == 0
    assert len(started) == 1
    session = started[0]
    assert session.wait_exit(timeout=10) is not None
    assert not session.alive


def test_main_serve_exit_closes_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A serve process that exits on its own destroys the webview window
    (the thin client has nothing left to show)."""
    import app as app_mod  # type: ignore[import-not-found]

    payload = _make_payload(tmp_path, exit_after=0.3)
    project = tmp_path / "proj"
    project.mkdir()
    created: dict = {}

    # A GUI loop that waits for the (mock) window to be destroyed — the
    # serve process's exit must drive the destroy() call.
    def fake_create_window(title: str, url: str = "", **kwargs: object) -> object:
        created["url"] = url
        window = _RecordingWindow()
        created["window"] = window
        return window

    class _RecordingWindow:
        def __init__(self) -> None:
            self.destroyed = False

        def destroy(self) -> None:
            self.destroyed = True

    def fake_start(debug: bool = False) -> None:
        import time

        deadline = time.monotonic() + 10
        window = created["window"]
        while not window.destroyed and time.monotonic() < deadline:
            time.sleep(0.05)
        assert window.destroyed, "serve exit did not destroy the window"

    monkeypatch.setattr(app_mod.webview, "create_window", fake_create_window)
    monkeypatch.setattr(app_mod.webview, "start", fake_start)

    rc = app_mod.main(["--payload", str(payload), "--project", str(project)])
    assert rc == 0
    assert created["window"].destroyed is True


def test_main_serve_without_project_opens_dialog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A GUI launch without --project (Finder double-click, open -a):
    a standalone native folder dialog runs BEFORE the webview loop, and
    the picked folder becomes the serve process's cwd — the same path
    an explicit --project takes."""
    import app as app_mod  # type: ignore[import-not-found]

    payload = _make_payload(tmp_path)
    picked = tmp_path / "picked"
    picked.mkdir()
    dialog_calls: list[bool] = []

    def fake_dialog() -> str:
        dialog_calls.append(True)
        return str(picked)

    monkeypatch.setattr(app_mod, "choose_project_standalone", fake_dialog)
    created = _install_webview_mock(monkeypatch)

    rc = app_mod.main(["--payload", str(payload)])

    assert rc == 0
    assert dialog_calls == [True]
    assert created["started"] is True
    url = created["url"]
    assert url is not None
    assert url.startswith("http://127.0.0.1:8123/?token=")
    # The picked folder reaches ServeSession as the project (cwd).
    assert created["kwargs"]["js_api"]._ctx.live_project() == str(picked)
    # ... and is recorded as a recent, like an explicit --project.
    assert [r["project"] for r in projects.load_recents()] == [str(picked)]


def test_main_serve_dialog_cancel_exits_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Cancelling the folder dialog is a clean exit 0 — no window, no
    serve process, no error output (console=False would hide any)."""
    import app as app_mod  # type: ignore[import-not-found]

    payload = _make_payload(tmp_path)
    dialog_calls: list[bool] = []
    monkeypatch.setattr(
        app_mod,
        "choose_project_standalone",
        lambda: dialog_calls.append(True) or None,
    )
    created = _install_webview_mock(monkeypatch)

    rc = app_mod.main(["--payload", str(payload)])

    assert rc == 0
    assert dialog_calls == [True]
    # Nothing was launched: no window, no webui URL, no recent entry.
    assert "started" not in created
    assert "window" not in created
    assert projects.load_recents() == []
    captured = capsys.readouterr()
    assert "Traceback" not in captured.err
    assert captured.err == ""


def test_main_serve_dialog_non_directory_degrades_quietly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A native folder dialog should never return a non-directory; if
    one somehow does, the shell exits quietly instead of raising a
    SystemExit the console-less bundle cannot show."""
    import app as app_mod  # type: ignore[import-not-found]

    payload = _make_payload(tmp_path)
    ghost = tmp_path / "gone"  # never created
    monkeypatch.setattr(app_mod, "choose_project_standalone", lambda: str(ghost))
    created = _install_webview_mock(monkeypatch)

    rc = app_mod.main(["--payload", str(payload)])

    assert rc == 0
    assert "started" not in created


def test_main_serve_requires_existing_project_dir(tmp_path: Path) -> None:
    import app as app_mod  # type: ignore[import-not-found]

    payload = _make_payload(tmp_path)
    with pytest.raises(SystemExit, match="not a directory"):
        app_mod.main(["--payload", str(payload), "--project", str(tmp_path / "nope")])


def test_main_serve_reports_stderr_when_never_ready(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A payload that dies without the contract lines produces a clear
    SystemExit carrying the stderr tail."""
    import app as app_mod  # type: ignore[import-not-found]

    payload = tmp_path / "broken.sh"
    payload.write_text(
        textwrap.dedent(
            """
            #!/bin/sh
            echo "boom: bad project state" >&2
            exit 1
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )
    payload.chmod(0o755)
    project = tmp_path / "proj"
    project.mkdir()
    monkeypatch.setenv("DRCODE_DESKTOP_SERVE_TIMEOUT", "5")
    with pytest.raises(SystemExit, match="did not report ready") as excinfo:
        app_mod.main(["--payload", str(payload), "--project", str(project)])
    assert "boom: bad project state" in str(excinfo.value)
    capsys.readouterr()  # drain, if any


# ---------------------------------------------------------------------------
# choose_project_standalone — the native dialog BEFORE the webview loop
# ---------------------------------------------------------------------------
#
# The real native calls need a GUI session (see the module docstring);
# headless tests exercise the dispatch with fake platform modules.


def _fake_appkit(monkeypatch: pytest.MonkeyPatch, response: int, path: str) -> dict:
    """A stand-in AppKit module recording the NSOpenPanel configuration."""
    import types

    calls: dict = {}

    class FakeURL:
        def path(self) -> str:
            return path

    class FakePanel:
        def setCanChooseDirectories_(self, value: object) -> None:
            calls["dirs"] = value

        def setCanChooseFiles_(self, value: object) -> None:
            calls["files"] = value

        def setAllowsMultipleSelection_(self, value: object) -> None:
            calls["multi"] = value

        def setMessage_(self, message: str) -> None:
            calls["message"] = message

        def runModal(self) -> int:
            calls["run"] = True
            return response

        def URLs(self) -> list:
            return [FakeURL()] if response == 1 else []

    fake = types.ModuleType("AppKit")
    fake.NSApplication = types.SimpleNamespace(  # type: ignore[attr-defined]
        sharedApplication=lambda: object()
    )
    fake.NSOpenPanel = types.SimpleNamespace(  # type: ignore[attr-defined]
        openPanel=lambda: FakePanel()
    )
    monkeypatch.setitem(sys.modules, "AppKit", fake)
    return calls


def test_standalone_dialog_macos_uses_open_panel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On darwin the standalone dialog is a direct NSOpenPanel: folders
    only, no multi-select, the picked path is returned."""
    import app as app_mod  # type: ignore[import-not-found]

    calls = _fake_appkit(monkeypatch, response=1, path="/tmp/chosen")
    monkeypatch.setattr(sys, "platform", "darwin")

    assert app_mod.choose_project_standalone() == "/tmp/chosen"
    assert calls["dirs"] is True
    assert calls["files"] is False
    assert calls["multi"] is False
    assert calls["run"] is True


def test_standalone_dialog_macos_cancel_returns_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app as app_mod  # type: ignore[import-not-found]

    _fake_appkit(monkeypatch, response=0, path="/tmp/chosen")  # NSModalResponseCancel
    monkeypatch.setattr(sys, "platform", "darwin")

    assert app_mod.choose_project_standalone() is None


def test_standalone_dialog_macos_broken_backend_returns_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failing platform backend degrades to None (clean exit), never
    a traceback — console=False would hide it anyway."""
    import types

    import app as app_mod  # type: ignore[import-not-found]

    broken = types.ModuleType("AppKit")
    broken.NSApplication = object  # type: ignore[attr-defined]  # sharedApplication missing
    monkeypatch.setitem(sys.modules, "AppKit", broken)
    monkeypatch.setattr(sys, "platform", "darwin")

    assert app_mod.choose_project_standalone() is None


def _fake_gtk(monkeypatch: pytest.MonkeyPatch, response: int) -> dict:
    """A stand-in gi.repository.Gtk recording the FileChooserDialog use."""
    import types

    calls: dict = {}

    class FakeDialog:
        def add_buttons(self, *args: object) -> None:
            calls["buttons"] = args

        def set_default_response(self, response: int) -> None:
            calls["default"] = response

        def run(self) -> int:
            calls["run"] = True
            return response

        def get_filename(self) -> str:
            return "/tmp/chosen"

        def destroy(self) -> None:
            calls["destroyed"] = True

    gtk = types.SimpleNamespace(
        FileChooserDialog=lambda title, action: FakeDialog(),
        FileChooserAction=types.SimpleNamespace(SELECT_FOLDER="select-folder"),
        ResponseType=types.SimpleNamespace(CANCEL=-6, OK=-3),
    )
    fake_repository = types.ModuleType("gi.repository")
    fake_repository.Gtk = gtk  # type: ignore[attr-defined]
    fake_gi = types.ModuleType("gi")
    fake_gi.require_version = lambda *a: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "gi", fake_gi)
    monkeypatch.setitem(sys.modules, "gi.repository", fake_repository)
    return calls


def test_standalone_dialog_linux_uses_gtk_folder_chooser(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On linux the standalone dialog is a GTK3 FileChooserDialog in
    SELECT_FOLDER mode, destroyed even after a successful pick."""
    import app as app_mod  # type: ignore[import-not-found]

    calls = _fake_gtk(monkeypatch, response=-3)  # Gtk.ResponseType.OK
    monkeypatch.setattr(sys, "platform", "linux")

    assert app_mod.choose_project_standalone() == "/tmp/chosen"
    assert calls["run"] is True
    assert calls["destroyed"] is True
    assert calls["default"] == -3


def test_standalone_dialog_linux_cancel_returns_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app as app_mod  # type: ignore[import-not-found]

    calls = _fake_gtk(monkeypatch, response=-6)  # Gtk.ResponseType.CANCEL
    monkeypatch.setattr(sys, "platform", "linux")

    assert app_mod.choose_project_standalone() is None
    # The dialog is destroyed on the cancel path too.
    assert calls["destroyed"] is True


def test_standalone_dialog_unknown_platform_returns_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app as app_mod  # type: ignore[import-not-found]

    monkeypatch.setattr(sys, "platform", "win32")
    assert app_mod.choose_project_standalone() is None
