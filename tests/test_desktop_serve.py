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
    assert created["title"] == app_mod.APP_TITLE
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


def test_main_serve_requires_project(tmp_path: Path) -> None:
    """Serve mode has no welcome screen: without --project it refuses
    to launch (the project reaches the server as its cwd)."""
    import app as app_mod  # type: ignore[import-not-found]

    payload = _make_payload(tmp_path)
    with pytest.raises(SystemExit, match="requires --project"):
        app_mod.main(["--payload", str(payload)])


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
