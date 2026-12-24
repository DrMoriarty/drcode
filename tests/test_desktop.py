"""Tests for the DrCodeDesktop shell (desktop/).

Headless checks of the pieces the shell owns: recent-projects storage,
font settings/enumeration, the child environment for the serve payload,
and the app-level bridges (pywebview JS-asset shim, process exit, cocoa
Cmd-W). The pywebview window and the served webui are exercised manually
(see desktop/README.md — smoke run) since they need a GUI session.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from drcode.tui.app import DrCodeApp

# The desktop shell's modules live in desktop/ and are written as plain
# top-level modules (they are also loaded as scripts by PyInstaller), so
# put that directory on sys.path for the import. APPEND, never prepend:
# desktop/packaging.py would otherwise shadow the PyPI `packaging`
# package (packaging.requirements) for the whole pytest process and
# break collection of unrelated test modules.
DESKTOP_DIR = Path(__file__).resolve().parent.parent / "desktop"
if str(DESKTOP_DIR) not in sys.path:
    sys.path.append(str(DESKTOP_DIR))

import fonts  # type: ignore[import-not-found]
import projects  # type: ignore[import-not-found]
from serve_session import payload_argv  # type: ignore[import-not-found]
from spawn_env import child_environment  # type: ignore[import-not-found]

# ---------------------------------------------------------------------------
# projects.py — recents storage
# ---------------------------------------------------------------------------


@pytest.fixture
def config_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    d = tmp_path / "config"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(d))
    return d


def test_recents_roundtrip(config_dir: Path) -> None:
    assert projects.load_recents() == []
    recents = projects.add_recent("/tmp/alpha")
    assert recents[0]["project"] == "/tmp/alpha"
    assert (config_dir / "drcode-desktop.json").is_file()

    projects.add_recent("/tmp/beta")
    projects.add_recent("/tmp/alpha")  # moves to front, deduped
    recents = projects.load_recents()
    assert [r["project"] for r in recents] == ["/tmp/alpha", "/tmp/beta"]


def test_recents_remove(config_dir: Path) -> None:
    projects.add_recent("/tmp/alpha", title="alpha")
    projects.add_recent("/tmp/beta")
    recents = projects.remove_recent("/tmp/alpha")
    assert [r["project"] for r in recents] == ["/tmp/beta"]
    assert [r["project"] for r in projects.load_recents()] == ["/tmp/beta"]
    # Removing an unknown path is a no-op; removing everything empties.
    assert [r["project"] for r in projects.remove_recent("/nope")] == ["/tmp/beta"]
    assert projects.remove_recent("/tmp/beta") == []
    assert projects.load_recents() == []
    # The other config keys survive the removal write.
    projects.save_font_settings("Fira Code", 14)
    projects.add_recent("/tmp/alpha")
    projects.remove_recent("/tmp/alpha")
    assert projects.load_font_settings() == {
        "font_family": "Fira Code",
        "font_size": 14,
    }


def test_desktop_api_remove_recent_bridge(
    config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DesktopApi.remove_recent delegates to projects.remove_recent."""
    try:
        import app as app_mod  # type: ignore[import-not-found]
        import webview  # noqa: F401
    except Exception:  # noqa: BLE001 - webview missing / no GUI libs
        pytest.skip("pywebview desktop group not installed")

    projects.add_recent("/tmp/alpha")
    projects.add_recent("/tmp/beta")
    api = app_mod.DesktopApi({}, None, Path("/dev/null"))
    recents = api.remove_recent("/tmp/alpha")
    assert [r["project"] for r in recents] == ["/tmp/beta"]
    monkeypatch.setattr(
        app_mod.projects_mod, "remove_recent", lambda project: [{"project": "stub"}]
    )
    assert api.remove_recent("whatever") == [{"project": "stub"}]


def test_desktop_api_get_info_version(
    config_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """get_info exposes the app version from the payload's `version` file.

    The shell reads the file WITHOUT importing drcode: next to the bundle
    executable (PyInstaller < 6 onedir), under its `_internal` data dir
    (PyInstaller 6 onedir), else relative to desktop/app.py (dev run).
    """
    try:
        import app as app_mod  # type: ignore[import-not-found]
        import webview  # noqa: F401
    except Exception:  # noqa: BLE001 - webview missing / no GUI libs
        pytest.skip("pywebview desktop group not installed")

    class _StubCtx:
        def live_project(self) -> None:
            return None

    # PyInstaller < 6 onedir: `version` sits next to the executable.
    payload = tmp_path / "bundle" / "drcode"
    payload.parent.mkdir(parents=True)
    payload.write_text("", encoding="utf-8")
    (payload.parent / "version").write_text("1.2.3\n", encoding="utf-8")
    api = app_mod.DesktopApi({}, _StubCtx(), payload)
    assert api.get_info()["version"] == "1.2.3"

    # PyInstaller 6 onedir: `version` lives under `_internal`.
    payload2 = tmp_path / "bundle6" / "drcode"
    payload2.parent.mkdir(parents=True)
    payload2.write_text("", encoding="utf-8")
    internal = payload2.parent / "_internal"
    internal.mkdir()
    (internal / "version").write_text("2.0.0", encoding="utf-8")
    api2 = app_mod.DesktopApi({}, _StubCtx(), payload2)
    assert api2.get_info()["version"] == "2.0.0"

    # Nothing readable anywhere -> None (the UI omits the badge, never fatal).
    payload3 = tmp_path / "bundle-none" / "drcode"
    payload3.parent.mkdir(parents=True)
    payload3.write_text("", encoding="utf-8")
    monkeypatch.setattr(app_mod, "__file__", str(payload3.parent / "app.py"))
    api3 = app_mod.DesktopApi({}, _StubCtx(), payload3)
    assert api3.get_info()["version"] is None


def test_recents_capped(config_dir: Path) -> None:
    for i in range(20):
        projects.add_recent(f"/tmp/p{i}")
    recents = projects.load_recents()
    assert len(recents) == projects.MAX_RECENTS
    assert recents[0]["project"] == "/tmp/p19"


def test_recents_corrupt_file(config_dir: Path) -> None:
    config_dir.mkdir(parents=True, exist_ok=True)
    (config_dir / "drcode-desktop.json").write_text("{not json", encoding="utf-8")
    assert projects.load_recents() == []


def test_recents_drops_bad_entries(config_dir: Path) -> None:
    config_dir.mkdir(parents=True, exist_ok=True)
    (config_dir / "drcode-desktop.json").write_text(
        json.dumps(
            {"recents": [{"project": ""}, {"nope": 1}, "str", {"project": "/ok"}]}
        ),
        encoding="utf-8",
    )
    recents = projects.load_recents()
    assert [r["project"] for r in recents] == ["/ok"]


# ---------------------------------------------------------------------------
# packaging.py — seed lib alternatives (WebKitGTK 4.0 vs 4.1)
# ---------------------------------------------------------------------------


def _load_packaging(monkeypatch: pytest.MonkeyPatch, lib_dir: Path):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "drcode_desktop_packaging",
        Path(__file__).resolve().parent.parent / "desktop" / "packaging.py",
    )
    assert spec is not None and spec.loader is not None
    packaging = importlib.util.module_from_spec(spec)
    # dataclasses (AppFlavor) resolve the module through sys.modules at
    # class-creation time — register before exec.
    sys.modules[spec.name] = packaging
    spec.loader.exec_module(packaging)
    monkeypatch.setattr(packaging, "SEED_SEARCH_DIRS", [lib_dir])
    return packaging


def _make_seed_dir(tmp_path: Path, webkit: str, jsc: str) -> Path:
    lib_dir = tmp_path / "libs"
    lib_dir.mkdir()
    for name in (
        webkit,
        jsc,
        "libgtk-3.so.0",
        "libsoup-3.0.so.0",
        "libgirepository-1.0.so.1",
    ):
        (lib_dir / name).touch()
    return lib_dir


def test_seed_libs_accept_webkit41(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    packaging = _load_packaging(
        monkeypatch,
        _make_seed_dir(
            tmp_path, "libwebkit2gtk-4.1.so.0", "libjavascriptcoregtk-4.1.so.0"
        ),
    )
    names = {p.name for p in packaging.find_seed_libs()}
    assert "libwebkit2gtk-4.1.so.0" in names


def test_seed_libs_accept_webkit40(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    packaging = _load_packaging(
        monkeypatch,
        _make_seed_dir(
            tmp_path, "libwebkit2gtk-4.0.so.0", "libjavascriptcoregtk-4.0.so.0"
        ),
    )
    names = {p.name for p in packaging.find_seed_libs()}
    assert "libwebkit2gtk-4.0.so.0" in names


def test_seed_libs_missing_all_variants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    packaging = _load_packaging(monkeypatch, tmp_path)  # empty dir
    with pytest.raises(SystemExit, match="WebKitGTK seed libs not found"):
        packaging.find_seed_libs()


# ---------------------------------------------------------------------------
# projects.py — font settings storage
# ---------------------------------------------------------------------------


def test_font_settings_defaults_when_missing(config_dir: Path) -> None:
    assert projects.load_font_settings() == {"font_family": None, "font_size": None}


def test_font_settings_roundtrip(config_dir: Path) -> None:
    saved = projects.save_font_settings('"Fira Code"', 17)
    assert saved == {"font_family": '"Fira Code"', "font_size": 17}
    assert projects.load_font_settings() == saved
    assert (config_dir / "drcode-desktop.json").is_file()


def test_font_settings_none_resets_to_defaults(config_dir: Path) -> None:
    projects.save_font_settings('"Fira Code"', 17)
    saved = projects.save_font_settings(None, None)
    assert saved == {"font_family": None, "font_size": None}
    assert projects.load_font_settings() == saved


def test_font_settings_size_clamped(config_dir: Path) -> None:
    assert projects.save_font_settings("X", 100)["font_size"] == projects.MAX_FONT_SIZE
    assert projects.load_font_settings()["font_size"] == projects.MAX_FONT_SIZE
    assert projects.save_font_settings("X", 1)["font_size"] == projects.MIN_FONT_SIZE
    # Junk strings / bools / NaN-ish garbage → null, never a crash.
    assert projects.save_font_settings("X", "big")["font_size"] is None
    assert projects.save_font_settings("X", True)["font_size"] is None
    assert projects.save_font_settings("X", None)["font_size"] is None


def test_font_settings_blank_family_becomes_null(config_dir: Path) -> None:
    assert projects.save_font_settings("   ", 13)["font_family"] is None
    assert projects.load_font_settings()["font_family"] is None


def test_font_settings_invalid_stored_values_dropped(config_dir: Path) -> None:
    config_dir.mkdir(parents=True, exist_ok=True)
    (config_dir / "drcode-desktop.json").write_text(
        json.dumps(
            {
                "font_family": 42,
                "font_size": "13",
                "recents": [{"project": "/tmp/alpha", "last_used": 1}],
            }
        ),
        encoding="utf-8",
    )
    assert projects.load_font_settings() == {"font_family": None, "font_size": None}


def test_font_settings_survive_recents_write_and_vice_versa(config_dir: Path) -> None:
    """The two halves of the desktop config coexist: writing one never
    clobbers the other."""
    projects.save_font_settings('"SF Mono"', 15)
    projects.add_recent("/tmp/alpha")
    settings = projects.load_font_settings()
    assert settings == {"font_family": '"SF Mono"', "font_size": 15}
    assert [r["project"] for r in projects.load_recents()] == ["/tmp/alpha"]

    projects.save_font_settings("Consolas", 9)
    recents = projects.load_recents()
    assert [r["project"] for r in recents] == ["/tmp/alpha"]


# ---------------------------------------------------------------------------
# fonts.py — system font enumeration for the font dialog
# ---------------------------------------------------------------------------


@pytest.fixture
def fonts_fresh():
    """Isolate the module-level font cache between tests."""
    fonts.refresh_cache()
    yield fonts
    fonts.refresh_cache()


def test_linux_font_list_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    """fc-list output: one font per line, family aliases comma-separated."""

    class FakeProc:
        returncode = 0
        stdout = b"Fira Code\nUbuntu Mono,Ubuntu Sans Mono\nLiberation Mono\n"

    monkeypatch.setattr(fonts.subprocess, "run", lambda *a, **kw: FakeProc())
    names = fonts._linux_family_names()
    assert names is not None
    for family in ("Fira Code", "Ubuntu Mono", "Ubuntu Sans Mono", "Liberation Mono"):
        assert family in names


def test_linux_missing_fc_list_returns_none(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(*args: object, **kwargs: object) -> object:
        raise FileNotFoundError("fc-list")

    monkeypatch.setattr(fonts.subprocess, "run", fake_run)
    assert fonts._linux_family_names() is None


def test_available_fonts_fail_open_on_probe_error(
    monkeypatch: pytest.MonkeyPatch, fonts_fresh
) -> None:
    """A broken platform probe must yield None (unknown), never an empty
    set — the JS side treats unknown as 'no filtering' (fail-open)."""
    monkeypatch.setattr(fonts.sys, "platform", "linux")

    def boom() -> list[str]:
        raise RuntimeError("no fonts for you")

    monkeypatch.setattr(fonts, "_linux_family_names", boom)
    assert fonts.available_font_families() is None
    # The failed probe is cached too: no re-running on every dialog open.
    calls: list[int] = []
    monkeypatch.setattr(fonts, "_linux_family_names", lambda: calls.append(1) or ["X"])
    assert fonts.available_font_families() is None
    assert calls == []


def test_available_fonts_success_is_cached(
    monkeypatch: pytest.MonkeyPatch, fonts_fresh
) -> None:
    monkeypatch.setattr(fonts.sys, "platform", "linux")
    calls: list[int] = []

    def probe() -> list[str]:
        calls.append(1)
        return ["Menlo", "Menlo ", ""]  # blanks/empties are stripped

    monkeypatch.setattr(fonts, "_linux_family_names", probe)
    assert fonts.available_font_families() == frozenset({"Menlo"})
    assert fonts.available_font_families() == frozenset({"Menlo"})
    assert calls == [1]  # computed once per process


def test_desktop_api_available_fonts_bridge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DesktopApi.get_available_fonts sorts the set and passes 'unknown'
    (None) through untouched. Needs the desktop dependency group."""
    try:
        import app as app_mod  # type: ignore[import-not-found]
        import webview  # noqa: F401
    except Exception:  # noqa: BLE001 - webview missing / no GUI libs
        pytest.skip("pywebview desktop group not installed")

    api = app_mod.DesktopApi({}, None, Path("/dev/null"))
    monkeypatch.setattr(
        app_mod.fonts_mod, "available_font_families", lambda: frozenset({"B", "A"})
    )
    assert api.get_available_fonts() == ["A", "B"]
    monkeypatch.setattr(app_mod.fonts_mod, "available_font_families", lambda: None)
    assert api.get_available_fonts() is None


# ---------------------------------------------------------------------------
# spawn_env.py / serve_session.py — child environment, payload argv
# ---------------------------------------------------------------------------


def test_child_environment_forces_terminal_caps() -> None:
    env = child_environment({"EXTRA": "1"})
    assert env["TERM"] == "xterm-256color"
    assert env["COLORTERM"] == "truecolor"
    assert env["EXTRA"] == "1"
    assert "COLUMNS" not in env and "LINES" not in env


def test_child_environment_augments_gui_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GUI launches (Finder/Dock) give the process the bare OS PATH with
    no shell profile sourced; child_environment() must append the standard
    tool directories without reordering or duplicating what's there."""
    monkeypatch.setenv("PATH", "/usr/bin:/bin:/usr/sbin:/sbin")
    env = child_environment()
    entries = env["PATH"].split(os.pathsep)
    # The user's entries survive, in order, at the front.
    assert entries[:4] == ["/usr/bin", "/bin", "/usr/sbin", "/sbin"]
    # Standard directories that were missing are appended.
    assert "/opt/homebrew/bin" in entries
    assert "/usr/local/bin" in entries
    # No entry appears twice.
    assert len(entries) == len(set(entries))


def test_child_environment_path_idempotent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Already-present directories are never duplicated."""
    monkeypatch.setenv("HOME", "/home/tester")
    rich = os.pathsep.join(
        [
            "/opt/homebrew/bin",
            "/usr/local/bin",
            "/home/tester/.local/bin",
            "/usr/bin",
            "/bin",
        ]
    )
    monkeypatch.setenv("PATH", rich)
    env = child_environment()
    entries = env["PATH"].split(os.pathsep)
    # Existing entries keep their order and their head position.
    assert entries[:5] == rich.split(os.pathsep)
    # No entry appears twice.
    assert len(entries) == len(set(entries))


def test_child_environment_path_expands_home(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.setenv("HOME", "/home/tester")
    env = child_environment()
    entries = env["PATH"].split(os.pathsep)
    assert entries[:2] == ["/usr/bin", "/bin"]
    assert "/home/tester/.local/bin" in entries
    assert "/home/tester/.cargo/bin" in entries


def test_payload_argv() -> None:
    assert payload_argv("/bin/drcode") == ["/bin/drcode", "serve"]


def test_app_py_exposes_available_fonts_bridge() -> None:
    """The bridge method must exist and delegate to the fonts module —
    app.py is not importable without the desktop group, so this stays a
    source-level check (the behavioral test skips without webview)."""
    src = (DESKTOP_DIR / "app.py").read_text(encoding="utf-8")
    assert "def get_available_fonts(self)" in src
    assert "fonts_mod.available_font_families()" in src
    # The bridge returns None (unknown) rather than an empty list on a
    # failed probe — the JS side fail-opens only on None.
    assert "return sorted(fonts) if fonts is not None else None" in src


# ---------------------------------------------------------------------------
# app.py — frozen pywebview JS-asset shim (get_js_dir)
# ---------------------------------------------------------------------------


def test_frozen_js_dir_shim_prefers_meipass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Frozen onedir layout: webview_js under sys._MEIPASS is picked."""
    import app as app_mod  # type: ignore[import-not-found]
    import webview.util

    bundled = tmp_path / "webview_js"
    bundled.mkdir()
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    original = webview.util.get_js_dir
    try:
        app_mod._fix_frozen_pywebview_js()
        assert webview.util.get_js_dir() == str(bundled)
    finally:
        webview.util.get_js_dir = original


def test_frozen_js_dir_shim_finds_macos_resources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """macOS .app layout: datas live in Contents/Resources, _MEIPASS in
    Contents/Frameworks — the shim must find them via the executable path."""
    import app as app_mod  # type: ignore[import-not-found]
    import webview.util

    fake_app = tmp_path / "DrCodeDesktop.app" / "Contents"
    (fake_app / "MacOS").mkdir(parents=True)
    resources_js = fake_app / "Resources" / "webview_js"
    resources_js.mkdir(parents=True)
    fake_exe = fake_app / "MacOS" / "DrCodeDesktop"
    fake_exe.write_text("")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(fake_app / "Frameworks"), raising=False)
    monkeypatch.setattr(sys, "executable", str(fake_exe))
    original = webview.util.get_js_dir
    try:
        app_mod._fix_frozen_pywebview_js()
        assert webview.util.get_js_dir() == str(resources_js)
    finally:
        webview.util.get_js_dir = original


def test_frozen_js_dir_shim_falls_back_without_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Frozen but webview_js missing everywhere: fall back to original logic."""
    import app as app_mod  # type: ignore[import-not-found]
    import webview.util

    empty = tmp_path / "nowhere"
    empty.mkdir()
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(empty), raising=False)
    original = webview.util.get_js_dir
    try:
        app_mod._fix_frozen_pywebview_js()
        # In the test venv the original logic resolves the real webview/js.
        assert webview.util.get_js_dir() == original()
    finally:
        webview.util.get_js_dir = original


def test_js_dir_shim_noop_when_not_frozen(monkeypatch: pytest.MonkeyPatch) -> None:
    """Dev mode: the shim must not touch webview.util.get_js_dir."""
    import app as app_mod  # type: ignore[import-not-found]
    import webview.util

    original = webview.util.get_js_dir
    monkeypatch.delattr(sys, "frozen", raising=False)
    app_mod._fix_frozen_pywebview_js()
    assert webview.util.get_js_dir is original


# ---------------------------------------------------------------------------
# app.py — process exit (last tab closed → the app must really terminate)
# ---------------------------------------------------------------------------
#
# Closing the last tab destroys the window while pywebview is still
# answering that very js_api call with a blocking evaluate_js. The window's
# completion handler never fires, so the (NON-daemon) bridge thread waits
# forever and interpreter shutdown — which joins non-daemon threads — hung:
# the GUI loop ended but the process stayed alive, window-less, ignoring the
# OS quit request until force-killed. Both entry points therefore end
# through _exit_process, which must not depend on those threads.


def test_exit_process_does_not_join_blocked_threads() -> None:
    """_exit_process leaves immediately even with a non-daemon thread
    parked forever (the pywebview bridge-thread situation)."""
    import textwrap

    script = textwrap.dedent(
        """
        import sys, threading, time
        sys.path.insert(0, {desktop!r})
        import app as app_mod

        stuck = threading.Event()
        def block():
            stuck.wait()          # never set: a thread shutdown would join
        threading.Thread(target=block, name="stuck-bridge", daemon=False).start()
        time.sleep(0.2)

        app_mod._exit_process(7)
        print("UNREACHABLE", flush=True)
        """
    ).format(desktop=str(DESKTOP_DIR))

    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        check=False,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 7, proc.stderr
    assert "UNREACHABLE" not in proc.stdout


def test_entry_points_exit_hard() -> None:
    """Both entry points go through _exit_process — a plain
    `SystemExit(main())` returns into interpreter shutdown, which joins the
    blocked pywebview threads and hangs the app."""
    app_src = (DESKTOP_DIR / "app.py").read_text(encoding="utf-8")
    assert "def _exit_process(code: int) -> NoReturn:" in app_src
    assert "os._exit(code)" in app_src
    tail = app_src[app_src.index('if __name__ == "__main__":') :]
    assert "_exit_process(main())" in tail

    main_src = (DESKTOP_DIR / "__main__.py").read_text(encoding="utf-8")
    assert "from .app import _exit_process, main" in main_src
    assert "_exit_process(main())" in main_src
    # The hanging construct must be gone from this entry point.
    assert "raise SystemExit(main())" not in main_src


def test_exit_process_flushes_streams(monkeypatch: pytest.MonkeyPatch) -> None:
    """Output written right before the close must reach the terminal."""
    import io

    import app as app_mod  # type: ignore[import-not-found]

    fake_out, fake_err = io.StringIO(), io.StringIO()
    fake_out.write("last words")
    fake_err.write("last warning")
    calls: list[int] = []
    monkeypatch.setattr(sys, "stdout", fake_out)
    monkeypatch.setattr(sys, "stderr", fake_err)
    monkeypatch.setattr(app_mod.os, "_exit", lambda code: calls.append(code))

    app_mod._exit_process(3)  # os._exit stubbed: no interpreter teardown here
    assert calls == [3]
    assert fake_out.getvalue() == "last words"
    assert fake_err.getvalue() == "last warning"


# ---------------------------------------------------------------------------


def _fake_cocoa_module(monkeypatch: pytest.MonkeyPatch) -> tuple:
    """Stand-in for webview.platforms.cocoa with a patchable WebKitHost.

    The real class would need a live NSView instance; the fake mirrors
    the shape _fix_cocoa_cmd_w relies on: a BrowserView.WebKitHost class
    whose keyDown_ consumes some combos itself, a base class playing the
    super() responder chain, and an AppKit namespace with the mask.
    """
    import types

    super_events: list[object] = []
    original_events: list[object] = []

    class _FakeResponder:
        def keyDown_(self, event: object) -> None:
            super_events.append(event)

    class _FakeWebKitHost(_FakeResponder):
        def keyDown_(self, event: object) -> None:
            original_events.append(event)

    class _FakeBrowserView:
        WebKitHost = _FakeWebKitHost

    fake = types.ModuleType("webview.platforms.cocoa")
    fake.BrowserView = _FakeBrowserView  # type: ignore[attr-defined]
    fake.AppKit = types.SimpleNamespace(NSCommandKeyMask=1 << 20)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "webview.platforms.cocoa", fake)
    # `from webview.platforms import cocoa` prefers the PACKAGE attribute
    # over sys.modules — if an earlier test imported the real backend
    # (any main()-wiring test calls _fix_cocoa_cmd_w), the fake must be
    # installed there too, or the patch silently lands on the real class.
    try:
        import webview.platforms as platforms_pkg

        monkeypatch.setattr(platforms_pkg, "cocoa", fake, raising=False)
    except ImportError:  # pragma: no cover - webview missing entirely
        pass
    return fake, original_events, super_events


class _SimpleEvent:
    def __init__(self, char: str | None, cmd: bool) -> None:
        self._char = char
        self._cmd = cmd

    def modifierFlags(self) -> int:
        return (1 << 20) if self._cmd else 0

    def characters(self) -> str | None:
        return self._char


def test_cocoa_cmd_w_reaches_the_page(monkeypatch: pytest.MonkeyPatch) -> None:
    """A plain Cmd-W must NOT hit the original handler (native
    performClose_) — it goes through super() to the WKWebView responder
    chain, exactly what the unintercepted Cmd-T path does."""
    import app as app_mod  # type: ignore[import-not-found]

    fake, original_events, super_events = _fake_cocoa_module(monkeypatch)
    app_mod._fix_cocoa_cmd_w()

    event = _SimpleEvent("w", cmd=True)
    fake.BrowserView.WebKitHost.keyDown_(
        object.__new__(fake.BrowserView.WebKitHost), event
    )
    assert not original_events
    assert super_events == [event]


# ---------------------------------------------------------------------------
# dead-end report block (drcode.tui.blocks) — headless render
#
# The desktop shell displays the same task chats as the TUI, so the
# dead-end block the coder's report_dead_end tool produces must render
# with its distinct RED left bar. Checked headless (textual run_test).
# ---------------------------------------------------------------------------


def test_dead_end_block_renders_header_and_body() -> None:
    """Without an app (no layout yet) the render falls back to the 80-col
    width and still carries the bold-red header plus the report body."""
    from rich.text import Text

    from drcode.tui.blocks import DeadEndBlock

    block = DeadEndBlock("The goal needs root SSH access.")
    content = block.render()
    assert isinstance(content, Text)
    assert "dead end" in content.plain
    assert "root SSH access" in content.plain


def test_dead_end_block_body_does_not_inherit_header_style() -> None:
    """The "dead end" header carries the "bold red" style; the report body
    must NOT inherit it (a base style on the whole Text would paint the
    whole multi-line report red). Checked on the RENDERED segments: the
    base style lives on Text.style, invisible in Text.spans."""
    from io import StringIO

    from rich.console import Console
    from rich.text import Text

    from drcode.tui.blocks import DeadEndBlock

    block = DeadEndBlock("The goal needs root SSH access.\nsecond body line")
    content = block.render()
    assert isinstance(content, Text)
    console = Console(file=StringIO(), width=80, legacy_windows=False)
    segments = list(console.render(content, console.options.update(width=80)))
    body = [
        (seg.text, str(seg.style))
        for seg in segments
        if "root SSH access" in seg.text or "second body line" in seg.text
    ]
    assert body, "body segments not found in the render"
    for text, style in body:
        assert "bold red" not in style, (
            f"header style leaked into the body segment {text!r} style={style!r}"
        )


async def test_dead_end_block_red_left_bar() -> None:
    """The dead-end block carries `border-left: thick $error` — a RED bar,
    visibly different from the accent bar of the neighbouring user block."""
    from textual.app import App, ComposeResult
    from textual.color import Color

    from drcode.tui.blocks import DeadEndBlock, UserBlock

    class _Host(App[None]):
        def compose(self) -> ComposeResult:
            yield UserBlock("regular user message")
            yield DeadEndBlock("blocked forever")

    async with _Host().run_test() as pilot:
        dead = pilot.app.query_one(DeadEndBlock)
        user = pilot.app.query_one(UserBlock)
        variables = pilot.app.get_css_variables()
        error = Color.parse(variables["error"])
        accent = Color.parse(variables["accent"])
        assert dead.styles.border_left is not None
        assert dead.styles.border_left[0] == "thick"
        assert dead.styles.border_left[1] == error
        # Distinctness is the point: red is NOT the accent bar the user
        # messages wear, and the neighbour keeps its own accent bar.
        assert error != accent
        assert user.styles.border_left is not None
        assert user.styles.border_left[1] == accent
        rendered = dead.render()
        assert "blocked forever" in rendered.plain


def test_input_delivered_block_renders_header_and_body() -> None:
    """The send_task_input audit block: without an app (no layout yet) the
    render falls back to the 80-col width and still carries the
    identifying header plus the FULL delivered text."""
    from rich.text import Text

    from drcode.tui.blocks import InputDeliveredBlock

    block = InputDeliveredBlock(
        "Additional input delivered by the agent of task #abcd (send_task_input)",
        "the FULL delivered text",
    )
    content = block.render()
    assert isinstance(content, Text)
    assert "task #abcd" in content.plain
    assert "the FULL delivered text" in content.plain


def test_input_delivered_block_body_does_not_inherit_header_style() -> None:
    """The header carries the "bold yellow" style; the delivered body must
    NOT inherit it (a base style on the whole Text used to paint the whole
    multi-line deliverable yellow). Checked on the RENDERED segments: the
    base style lives on Text.style, invisible in Text.spans."""
    from io import StringIO

    from rich.console import Console
    from rich.text import Text

    from drcode.tui.blocks import InputDeliveredBlock

    block = InputDeliveredBlock(
        "Additional input delivered by the agent of task #abcd (send_task_input)",
        "the FULL delivered text\nsecond body line",
    )
    content = block.render()
    assert isinstance(content, Text)
    console = Console(file=StringIO(), width=80, legacy_windows=False)
    segments = list(console.render(content, console.options.update(width=80)))
    body = [
        (seg.text, str(seg.style))
        for seg in segments
        if "delivered text" in seg.text or "second body line" in seg.text
    ]
    assert body, "body segments not found in the render"
    for text, style in body:
        assert "bold yellow" not in style, (
            f"header style leaked into the body segment {text!r} style={style!r}"
        )


def test_input_delivered_block_header_only_renders_bare_header() -> None:
    """The receiver-side audit record stores the header with NO body (the
    delivered text renders as the neighbouring user prompt): an empty body
    must render the bare header line — no dangling blank line after it."""
    from rich.text import Text

    from drcode.tui.blocks import InputDeliveredBlock

    block = InputDeliveredBlock(
        "Additional input delivered by the agent of task #abcd (send_task_input)",
        "",
    )
    content = block.render()
    assert isinstance(content, Text)
    assert content.plain == (
        "Additional input delivered by the agent of task #abcd (send_task_input)"
    )


async def test_input_delivered_block_accent_left_bar() -> None:
    """The delivery audit block wears the USER style: `border-left: thick
    $accent`, same as UserBlock — visibly different from the red-barred
    dead-end block and the "event ›" lines."""
    from textual.app import App, ComposeResult
    from textual.color import Color

    from drcode.tui.blocks import InputDeliveredBlock

    class _Host(App[None]):
        def compose(self) -> ComposeResult:
            yield InputDeliveredBlock("header: who sent it", "delivered body")

    async with _Host().run_test() as pilot:
        block = pilot.app.query_one(InputDeliveredBlock)
        variables = pilot.app.get_css_variables()
        accent = Color.parse(variables["accent"])
        assert block.styles.border_left is not None
        assert block.styles.border_left[0] == "thick"
        assert block.styles.border_left[1] == accent
        rendered = block.render()
        assert "header: who sent it" in rendered.plain
        assert "delivered body" in rendered.plain


# ---------------------------------------------------------------------------
# task header: COMPLETED + dead_end_report (drcode.tui.task_status_view)
#
# Same rationale as the block above: the desktop shell shows the same task
# chat header, and a task completed with a DOWNGRADED acceptance (the
# coder's report_dead_end) must look different from a clean completion —
# the status fragment reads "completed · dead end" in orange instead of
# the green "completed". The sidebar is deliberately out of scope.
# ---------------------------------------------------------------------------


async def test_task_header_completed_dead_end_marker(app: DrCodeApp) -> None:
    """A COMPLETED task with a dead-end report shows "completed · dead end"
    in the header's status fragment, in a color distinct from green."""
    from textual.content import Content
    from textual.widgets import Static

    from drcode.models import TaskStatus

    async with app.run_test(size=(200, 40)) as pilot:
        await pilot.pause()
        task = app.manager.create("do it", "do it")
        app.manager.record_dead_end(task.id, "The goal needs root SSH access.")
        task.status = TaskStatus.COMPLETED
        app.view_task(task.id)
        await pilot.pause()
        app.refresh_task_status()
        mid = app.query_one("#task-status-mid", Static)
        markup = str(mid.content)
        assert "completed · dead end" in markup
        assert "[orange1]completed · dead end[/]" in markup
        # The rendered fragment really carries the orange style.
        content = mid.render()
        assert isinstance(content, Content)
        plain = content.plain
        start = plain.index("completed · dead end")
        styles = {
            word
            for span in content.spans
            if span.start <= start < span.end
            for word in str(span.style).split()
        }
        assert "orange1" in styles
        assert "green" not in styles


async def test_task_header_clean_completed_stays_green(app: DrCodeApp) -> None:
    """Without a dead-end report the header of a COMPLETED task keeps the
    ordinary green "completed" — no dead-end marker anywhere."""
    from textual.widgets import Static

    from drcode.models import TaskStatus

    async with app.run_test(size=(200, 40)) as pilot:
        await pilot.pause()
        task = app.manager.create("do it", "do it")
        task.status = TaskStatus.COMPLETED
        app.view_task(task.id)
        await pilot.pause()
        app.refresh_task_status()
        markup = str(app.query_one("#task-status-mid", Static).content)
        assert "[green]completed[/]" in markup
        assert "dead end" not in markup


def test_cocoa_cmd_q_stays_native(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cmd-Q (and every other intercepted combo) is handed to the
    original keyDown_ untouched — app quit keeps its native behavior."""
    import app as app_mod  # type: ignore[import-not-found]

    fake, original_events, super_events = _fake_cocoa_module(monkeypatch)
    app_mod._fix_cocoa_cmd_w()

    event = _SimpleEvent("q", cmd=True)
    fake.BrowserView.WebKitHost.keyDown_(
        object.__new__(fake.BrowserView.WebKitHost), event
    )
    assert original_events == [event]
    assert not super_events


def test_cocoa_cmd_w_only_without_other_modifiers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The wrapper matches exactly the branch the original would have
    closed the window on (CommandKeyMask + 'w'); anything else — e.g. a
    non-command key event — falls through to the original."""
    import app as app_mod  # type: ignore[import-not-found]

    fake, original_events, super_events = _fake_cocoa_module(monkeypatch)
    app_mod._fix_cocoa_cmd_w()

    host = fake.BrowserView.WebKitHost
    self_ = object.__new__(host)
    plain = _SimpleEvent("w", cmd=False)
    host.keyDown_(self_, plain)
    assert original_events == [plain]
    assert not super_events


def test_cocoa_cmd_w_noop_off_macos(monkeypatch: pytest.MonkeyPatch) -> None:
    """Off macOS the patch must not touch anything (the cocoa import
    would fail there anyway — the guard comes first)."""
    import app as app_mod  # type: ignore[import-not-found]

    monkeypatch.setattr(sys, "platform", "linux")
    fake, original_events, super_events = _fake_cocoa_module(monkeypatch)
    app_mod._fix_cocoa_cmd_w()

    event = _SimpleEvent("w", cmd=True)
    fake.BrowserView.WebKitHost.keyDown_(
        object.__new__(fake.BrowserView.WebKitHost), event
    )
    # Unpatched: the original handler consumed it, super never sees it.
    assert original_events == [event]
    assert not super_events
