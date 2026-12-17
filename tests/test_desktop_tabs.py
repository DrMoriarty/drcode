"""The desktop shell's tab pool (desktop/tabs.py) and its app.py bridge.

The multi-project lifecycle of DrCodeDesktop: every tab spawns its own
``drcode serve`` over its project (a stub session factory stands in for
the real process — the spawn mechanics themselves are covered by
tests/test_desktop_serve.py), tab switches navigate the window between
the sessions' webui URLs, closing a tab terminates its session, and the
window lives while at least one tab is open.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

# The desktop shell's modules live in desktop/ and are written as plain
# top-level modules (they are also loaded as scripts by PyInstaller), so
# put that directory on sys.path for the import. APPEND, never prepend:
# desktop/packaging.py would otherwise shadow the PyPI `packaging`
# package for the whole pytest process.
DESKTOP_DIR = Path(__file__).resolve().parent.parent / "desktop"
if str(DESKTOP_DIR) not in sys.path:
    sys.path.append(str(DESKTOP_DIR))

import projects  # type: ignore[import-not-found]


class _StubSession:
    """Stand-in for ServeSession: the contract without the process."""

    def __init__(
        self,
        payload: str,
        project: str,
        *,
        on_ready: object = None,
        on_exit: object = None,
        ready: bool = True,
        token: str = "tok",
        stderr: str = "",
    ) -> None:
        self.payload = payload
        self.project = project
        self._on_exit = on_exit
        self.ready = ready
        self.token = token
        self.stderr = stderr
        self.terminated = False
        self.spawned: list[_StubSession] = _REGISTRY.setdefault(project, [])
        self.spawned.append(self)

    def start(self) -> None:
        pass

    def wait_ready(self, timeout: float | None = None) -> tuple[str, str] | None:
        if not self.ready:
            return None
        return (f"http://127.0.0.1:9000/{abs(hash(self.project)) % 1000}", self.token)

    def stderr_tail(self) -> str:
        return self.stderr

    def terminate(self) -> None:
        self.terminated = True

    def wait_exit(self, timeout: float | None = None) -> int | None:
        return 0

    @property
    def alive(self) -> bool:
        return not self.terminated

    def fire_exit(self, code: int) -> None:
        assert self._on_exit is not None
        self._on_exit(code)  # type: ignore[misc]


_REGISTRY: dict[str, list[_StubSession]] = {}


class _StubUI:
    """Recording stand-in for DesktopApi's TabUI surface."""

    def __init__(self, picks: list[str | None] | None = None) -> None:
        self.picks = list(picks or [])
        self.urls: list[str] = []
        self.titles: list[str] = []
        self.states: list[dict] = []
        self.closed = 0

    def choose_project(self) -> str | None:
        return self.picks.pop(0) if self.picks else None

    def load_url(self, url: str) -> None:
        self.urls.append(url)

    def set_title(self, title: str) -> None:
        self.titles.append(title)

    def notify_state(self, state: dict) -> None:
        self.states.append(state)

    def close_window(self) -> None:
        self.closed += 1


@pytest.fixture(autouse=True)
def config_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Isolate the desktop's own config file (recents)."""
    d = tmp_path / "config"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(d))
    _REGISTRY.clear()
    yield d
    _REGISTRY.clear()


def _make_pool(tmp_path: Path, ui: _StubUI, *, ready: bool = True):
    import tabs as tabs_mod  # type: ignore[import-not-found]

    pool = tabs_mod.TabManager(
        tmp_path / "payload",
        app_title="DrCodeDesktop",
        session_factory=_stub_factory(ready),
    )
    pool.ui = ui
    return pool


def _stub_factory(ready: bool = True):
    def factory(
        payload: str, project: str, *, on_exit=None, on_ready=None
    ) -> _StubSession:
        return _StubSession(
            payload, project, on_exit=on_exit, on_ready=on_ready, ready=ready
        )

    return factory


def _make_project(tmp_path: Path, name: str) -> str:
    p = tmp_path / name
    p.mkdir()
    return str(p)


# ---------------------------------------------------------------------------
# launching tabs
# ---------------------------------------------------------------------------


def test_launch_tab_spawns_session_and_activates(tmp_path: Path) -> None:
    ui = _StubUI()
    pool = _make_pool(tmp_path, ui)
    project = _make_project(tmp_path, "alpha")

    result = pool.launch_tab(project, navigate=False)

    assert result["ok"] is True
    assert result["state"]["active"] == result["state"]["tabs"][0]["id"]
    tab = result["state"]["tabs"][0]
    assert tab["title"] == "alpha"
    assert tab["project"] == project
    assert tab["active"] is True
    assert pool.active_url() is not None and "token=" in pool.active_url()
    assert pool.live_project() == project
    # The spawn went through the factory with the project as cwd target.
    sessions = _REGISTRY[project]
    assert len(sessions) == 1
    assert not sessions[0].terminated
    # A successful launch is recorded as a recent (the shell's own config).
    assert [r["project"] for r in projects.load_recents()] == [project]


def test_launch_tab_navigates_and_sets_title(tmp_path: Path) -> None:
    ui = _StubUI()
    pool = _make_pool(tmp_path, ui)
    project = _make_project(tmp_path, "beta")

    result = pool.launch_tab(project)

    assert result["ok"] is True
    assert ui.urls == [pool.active_url()]
    assert ui.titles == ["beta — DrCodeDesktop"]


def test_launch_tab_rejects_non_directory(tmp_path: Path) -> None:
    ui = _StubUI()
    pool = _make_pool(tmp_path, ui)

    result = pool.launch_tab(str(tmp_path / "missing"))

    assert result["ok"] is False
    assert "not a directory" in result["error"]
    assert result["state"]["tabs"] == []


def test_launch_tab_failure_discards_tab_and_reports_stderr(tmp_path: Path) -> None:
    ui = _StubUI()
    pool = _make_pool(tmp_path, ui, ready=False)
    project = _make_project(tmp_path, "gamma")

    result = pool.launch_tab(project)

    assert result["ok"] is False
    assert "did not report ready" in result["error"]
    assert result["state"]["tabs"] == []
    assert pool.active_url() is None
    # The dead spawn was asked to terminate.
    assert _REGISTRY[project][0].terminated
    assert projects.load_recents() == []


def test_open_tab_uses_dialog_pick_and_cancel(tmp_path: Path) -> None:
    ui = _StubUI()
    pool = _make_pool(tmp_path, ui)
    project = _make_project(tmp_path, "picked")
    ui.picks = [project, None]

    ok = pool.open_tab()
    assert ok["ok"] is True
    assert pool.state()["tabs"][0]["project"] == project

    cancelled = pool.open_tab()
    assert cancelled == {"ok": False, "error": "cancelled"}
    assert len(pool.state()["tabs"]) == 1


# ---------------------------------------------------------------------------
# switching / closing
# ---------------------------------------------------------------------------


def test_activate_tab_switches_active_and_navigates(tmp_path: Path) -> None:
    ui = _StubUI()
    pool = _make_pool(tmp_path, ui)
    alpha = _make_project(tmp_path, "alpha")
    beta = _make_project(tmp_path, "beta")
    first = pool.launch_tab(alpha, navigate=False)
    second = pool.launch_tab(beta, navigate=False)

    first_id = first["state"]["active"]
    second_id = second["state"]["active"]
    assert first_id != second_id

    result = pool.activate_tab(first_id)

    assert result["ok"] is True
    assert result["state"]["active"] == first_id
    assert pool.live_project() == alpha
    # Navigating to the first tab's URL (the second was still active).
    assert ui.urls == [pool.active_url()]


def test_close_background_tab_terminates_session_keeps_window(tmp_path: Path) -> None:
    ui = _StubUI()
    pool = _make_pool(tmp_path, ui)
    alpha = _make_project(tmp_path, "alpha")
    beta = _make_project(tmp_path, "beta")
    first = pool.launch_tab(alpha, navigate=False)
    second = pool.launch_tab(beta, navigate=False)
    first_id = first["state"]["active"]
    second_id = second["state"]["active"]

    result = pool.close_tab(first_id)

    assert result["ok"] is True
    assert [t["id"] for t in result["state"]["tabs"]] == [second_id]
    # The closed tab's session was terminated; the window stays.
    assert _REGISTRY[alpha][0].terminated
    assert ui.closed == 0
    # The active tab was untouched: no navigation, a state push instead.
    assert result["state"]["active"] == second_id
    assert len(ui.states) >= 1


def test_close_active_tab_switches_to_neighbor(tmp_path: Path) -> None:
    ui = _StubUI()
    pool = _make_pool(tmp_path, ui)
    alpha = _make_project(tmp_path, "alpha")
    beta = _make_project(tmp_path, "beta")
    gamma = _make_project(tmp_path, "gamma")
    pool.launch_tab(alpha, navigate=False)
    pool.launch_tab(beta, navigate=False)
    third = pool.launch_tab(gamma, navigate=False)
    third_id = third["state"]["active"]  # the last launched tab is active

    result = pool.close_tab(third_id)

    assert result["ok"] is True
    # The neighbor to the left (beta) took over and the window navigated.
    assert result["state"]["active"] != third_id
    assert pool.live_project() == beta
    assert ui.urls == [pool.active_url()]
    assert _REGISTRY[gamma][0].terminated
    assert ui.closed == 0


def test_close_last_tab_closes_window(tmp_path: Path) -> None:
    ui = _StubUI()
    pool = _make_pool(tmp_path, ui)
    project = _make_project(tmp_path, "alpha")
    first = pool.launch_tab(project, navigate=False)

    result = pool.close_tab(first["state"]["active"])

    assert result["ok"] is True
    assert result["state"]["tabs"] == []
    assert _REGISTRY[project][0].terminated
    assert ui.closed == 1
    assert pool.live_project() is None


def test_activate_unknown_tab_degrades(tmp_path: Path) -> None:
    ui = _StubUI()
    pool = _make_pool(tmp_path, ui)
    pool.launch_tab(_make_project(tmp_path, "alpha"), navigate=False)

    assert pool.activate_tab("nope") == {"ok": False, "error": "unknown tab"}
    assert pool.close_tab("nope") == {"ok": False, "error": "unknown tab"}


def test_tab_limit(tmp_path: Path) -> None:
    import tabs as tabs_mod  # type: ignore[import-not-found]

    ui = _StubUI()
    pool = tabs_mod.TabManager(
        tmp_path / "payload", app_title="T", session_factory=_stub_factory(True)
    )
    pool.ui = ui
    for i in range(tabs_mod.MAX_TABS):
        assert pool.launch_tab(_make_project(tmp_path, f"p{i}"), navigate=False)["ok"]
    extra = pool.launch_tab(_make_project(tmp_path, "extra"), navigate=False)
    assert extra["ok"] is False
    assert "tab limit" in extra["error"]


# ---------------------------------------------------------------------------
# sessions dying on their own
# ---------------------------------------------------------------------------


def test_background_session_exit_removes_tab_and_pushes_state(tmp_path: Path) -> None:
    ui = _StubUI()
    pool = _make_pool(tmp_path, ui)
    alpha = _make_project(tmp_path, "alpha")
    beta = _make_project(tmp_path, "beta")
    first = pool.launch_tab(alpha, navigate=False)
    pool.launch_tab(beta, navigate=False)
    alpha_session = _REGISTRY[alpha][0]

    alpha_session.fire_exit(1)

    # The dead tab is gone, the other is still active, the page was
    # told (a state push — no navigation), and the crash is remembered
    # as the shell's exit code.
    assert [t["project"] for t in pool.state()["tabs"]] == [beta]
    assert pool.state()["active"] != first["state"]["active"]
    assert ui.urls == []
    assert len(ui.states) == 1
    assert pool.last_own_exit_code == 1


def test_active_session_exit_switches_to_neighbor(tmp_path: Path) -> None:
    ui = _StubUI()
    pool = _make_pool(tmp_path, ui)
    alpha = _make_project(tmp_path, "alpha")
    beta = _make_project(tmp_path, "beta")
    pool.launch_tab(alpha, navigate=False)
    pool.launch_tab(beta, navigate=False)
    beta_session = _REGISTRY[beta][0]

    beta_session.fire_exit(0)

    assert [t["project"] for t in pool.state()["tabs"]] == [alpha]
    assert pool.live_project() == alpha
    assert ui.urls == [pool.active_url()]
    assert ui.closed == 0
    # A clean exit (code 0) is not a shell error.
    assert pool.last_own_exit_code is None


def test_last_session_exit_closes_window(tmp_path: Path) -> None:
    ui = _StubUI()
    pool = _make_pool(tmp_path, ui)
    project = _make_project(tmp_path, "alpha")
    pool.launch_tab(project, navigate=False)

    _REGISTRY[project][0].fire_exit(3)

    assert pool.state()["tabs"] == []
    assert ui.closed == 1
    assert pool.last_own_exit_code == 3


def test_shutdown_terminates_every_live_session(tmp_path: Path) -> None:
    ui = _StubUI()
    pool = _make_pool(tmp_path, ui)
    alpha = _make_project(tmp_path, "alpha")
    beta = _make_project(tmp_path, "beta")
    pool.launch_tab(alpha, navigate=False)
    pool.launch_tab(beta, navigate=False)

    pool.shutdown()

    assert _REGISTRY[alpha][0].terminated
    assert _REGISTRY[beta][0].terminated
    # The bookkeeping survives the shutdown: the shell still reads the
    # active project afterwards (the exit report), and the terminated
    # sessions' own exit callbacks are ignored (a SIGTERM we initiated
    # is not a crash — last_own_exit_code stays untouched).
    assert pool.live_project() is not None
    assert pool.last_own_exit_code is None
    _REGISTRY[beta][0].fire_exit(-15)
    assert pool.last_own_exit_code is None


# ---------------------------------------------------------------------------
# the DesktopApi bridge
# ---------------------------------------------------------------------------


def _api(tmp_path: Path, pool):
    import app as app_mod  # type: ignore[import-not-found]

    return app_mod.DesktopApi({}, pool, tmp_path / "payload", tabs=pool)


def test_desktop_api_requires_tab_pool(tmp_path: Path) -> None:
    import app as app_mod  # type: ignore[import-not-found]

    api = app_mod.DesktopApi({}, None, tmp_path / "payload")
    assert api.desktop_state() == {"supported": False}
    assert api.desktop_open_tab()["ok"] is False
    assert api.desktop_close_tab("x")["ok"] is False
    assert api.desktop_activate_tab("x")["ok"] is False


def test_desktop_api_state_and_tab_ops(tmp_path: Path) -> None:
    try:
        import app as app_mod  # type: ignore[import-not-found]  # noqa: F401
        import webview  # noqa: F401
    except Exception:  # noqa: BLE001 - webview missing / no GUI libs
        pytest.skip("pywebview desktop group not installed")

    pool = _make_pool(tmp_path, _StubUI())
    api = _api(tmp_path, pool)
    project = _make_project(tmp_path, "alpha")
    pool.launch_tab(project, navigate=False)

    state = api.desktop_state()
    assert state["supported"] is True
    assert state["tabs"][0]["project"] == project
    assert state["active"] == state["tabs"][0]["id"]

    # The pool and the api agree on the live project (get_info's source).
    assert api.get_info()["project"] == project

    # The push channel targets the page hook; without a window it is a
    # no-op (never a crash).
    api.notify_state(pool.state())


def test_desktop_api_open_tab_routes_through_pool(tmp_path: Path) -> None:
    try:
        import app as app_mod  # type: ignore[import-not-found]  # noqa: F401
        import webview  # noqa: F401
    except Exception:  # noqa: BLE001 - webview missing / no GUI libs
        pytest.skip("pywebview desktop group not installed")

    project = _make_project(tmp_path, "opened")
    ui = _StubUI(picks=[project])
    pool = _make_pool(tmp_path, ui)
    api = _api(tmp_path, pool)

    result = api.desktop_open_tab()

    assert result["ok"] is True
    assert result["state"]["tabs"][0]["project"] == project


def test_main_serve_boot_starts_tab_pool_with_first_tab(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """main() wiring: the first tab comes from --project, the window is
    created on ITS webui URL, the api carries the tab bridge, and the
    window title reflects the project."""
    import app as app_mod  # type: ignore[import-not-found]

    # A fake payload speaking the real stdout contract (one serve
    # process per tab: both tabs of this run use the same script).
    payload = tmp_path / "payload"
    payload.write_text(
        "#!/bin/sh\n"
        'echo "drcode serve: http://127.0.0.1:8123"\n'
        'echo "drcode serve: token smoke-token"\n'
        "sleep 60\n",
        encoding="utf-8",
    )
    payload.chmod(0o755)
    project = tmp_path / "proj"
    project.mkdir()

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
        created["window"] = _StubWindow()
        return created["window"]

    def fake_start(debug: bool = False) -> None:
        created["started"] = True

    monkeypatch.setattr(app_mod.webview, "create_window", fake_create_window)
    monkeypatch.setattr(app_mod.webview, "start", fake_start)

    rc = app_mod.main(["--payload", str(payload), "--project", str(project)])

    assert rc == 0
    assert created["started"] is True
    # The initial title is passed straight into webview.create_window:
    # the active tab's project-derived title, not the bare app name.
    assert created["title"] == "proj — " + app_mod.APP_TITLE
    url = created["url"]
    assert url == "http://127.0.0.1:8123/?token=smoke-token"
    api = created["kwargs"]["js_api"]
    assert api._tabs is not None
    assert api.desktop_state()["supported"] is True
    assert api._ctx.live_project() == str(project)
    # The first tab's session is torn down with the shell.
    assert api._tabs.state()["tabs"][0]["project"] == str(project)
