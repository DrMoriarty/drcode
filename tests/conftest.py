"""Shared fixtures: isolated project roots and a sandboxed user-config dir.

Every test works in a temporary directory; the user-level drcode config dir
(`~/.config/drcode` by default) is redirected to a tmp path so tests never
touch the developer's real configuration, and the repo's own `.env` /
`DRCODE_*` environment are neutralized so layering tests are deterministic.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

import drcode.config as config_module
import drcode.tools as tools_module
from drcode.config import Config

if TYPE_CHECKING:
    from drcode.tui.app import DrCodeApp

# Per-test timeout override for slow machines, mapped BEFORE any plugin's
# pytest_configure runs (conftest is imported during option parsing, before
# the configure hooks fire). pytest-timeout's precedence is CLI --timeout >
# PYTEST_TIMEOUT env > ini timeout, so the mapped env beats the 120 s ini
# default from pyproject.toml. Style follows DRCODE_TEST_WAIT_TIMEOUT: an
# env an operator can raise without touching the code.
_DRCODE_TEST_TIMEOUT = os.environ.get("DRCODE_TEST_TIMEOUT")
if _DRCODE_TEST_TIMEOUT and not os.environ.get("PYTEST_TIMEOUT"):
    os.environ["PYTEST_TIMEOUT"] = _DRCODE_TEST_TIMEOUT


@pytest.fixture(autouse=True)
def _sandbox_user_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Redirect the user config dir (computed at import time) to tmp."""
    # Redirect the /tmp/drcode scratch base too: app-mounting tests run the
    # startup orphan sweep, which must never touch real /tmp/drcode (another
    # live drcode instance's active task may have its scratch there).
    monkeypatch.setattr(tools_module, "SCRATCH_ROOT", tmp_path / "drcode-scratch")
    config_dir = tmp_path / "xdg" / "drcode"
    monkeypatch.setattr(config_module, "_USER_CONFIG_DIR", config_dir)
    monkeypatch.setattr(config_module, "USER_CONFIG_FILE", config_dir / "drcode.json")
    monkeypatch.setattr(
        config_module, "USER_CONFIG_EXAMPLE_FILE", config_dir / "drcode.json.example"
    )
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    # Keep-awake off for the whole suite: a keep-awake hook active under
    # pytest would spawn a real `caffeinate` child per run on a macOS dev
    # machine (the module also guards on PYTEST_CURRENT_TEST — this is the
    # belt-and-suspenders second layer, and it covers pytest runs nested
    # via run_bash / dogfooding where the var may be sanitized).
    monkeypatch.setenv("DRCODE_NO_KEEPAWAKE", "1")
    # Disable the dotenv source: the repository's own .env (and any .env in
    # cwd) must not leak values into configuration tests.
    monkeypatch.setitem(Config.model_config, "env_file", ())
    # Keep the developer's real environment from leaking into assertions.
    for name in (
        "DRCODE_MODEL",
        "DRCODE_BASE_URL",
        "DRCODE_API_KEY",
        "DRCODE_MAX_CONTEXT_TOKENS",
        "DRCODE_MAX_TOKENS",
        "DRCODE_COMPACTION_THRESHOLD",
        # Task-identity variables exported by run_bash(task_id=...) when drcode
        # dogfoods itself (the agent runs `uv run pytest` via run_bash) — the
        # child pytest must not inherit the parent task's id/worktree. The
        # user-config redirect (run_bash points task children at the per-task
        # sandbox) is stripped for the same reason: layering tests must see
        # this suite's own sandboxed resolution, not the parent task's.
        "DRCODE_TASK_ID",
        "DRCODE_WORKTREE",
        "DRCODE_USER_CONFIG_DIR",
        # The fd2 malloc-noise filter marker (_install_stderr_filter in
        # __init__.py): every child of a live TUI inherits it, and
        # _stderr_filter_needed() must decide "filter installed?" from the
        # test's own setup, not from the dogfooding parent's filter chain.
        "DRCODE_MSL_STDERR_FILTER",
        # The DEC 2026 synchronized-output switches (tui/sync_output.py): a
        # child pytest of a live TUI inherits them (iTerm2 sessions carry
        # the disable by default), which would flip the app-mounting tests'
        # startup diagnostics toast between branches. Stripped here, the
        # probe branch is the only behavior app-mounting tests must
        # tolerate (its ~1 s no-answer toast is filtered at the toast
        # capture helpers).
        "DRCODE_DISABLE_SYNC_OUTPUT",
        "DRCODE_ENABLE_SYNC_OUTPUT",
        # The legacy desktop-bundle markers (desktop/app.py routes every run
        # through _main_legacy_pty when DRCODE_DESKTOP_LEGACY=1): a pytest
        # launched via run_bash inside drcode running in DrCodeApp.app
        # inherits them, and the serve/tabs tests then hit the legacy branch
        # instead of the serve path they mock webview for (task #927c97e0
        # misfiled that as pre-existing failures). _PYI_ARCHIVE_FILE and
        # DRCODE_TS_PACK_CACHE are the same class of bundle leak — currently
        # inert, stripped so the suite stays hermetic against the launcher.
        "DRCODE_DESKTOP_LEGACY",
        "DRCODE_TS_PACK_CACHE",
        "_PYI_ARCHIVE_FILE",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def user_config_dir(tmp_path: Path) -> Path:
    """The redirected user config dir (created on demand)."""
    return config_module._USER_CONFIG_DIR


@pytest.fixture
def project_root(tmp_path: Path) -> Path:
    """A fresh temporary project directory (the agent's writable root)."""
    root = tmp_path / "project"
    root.mkdir()
    return root


@pytest.fixture
def manager(project_root: Path):
    from drcode.task_manager import TaskManager

    return TaskManager(project_root)


# -- shared helpers (consolidated verbatim copies) -----------------------------------
#
# These used to be copied word-for-word across dozens of test files; the
# single instances live here (fixtures resolve automatically, plain helpers
# are imported via `from tests.conftest import ...`). Carriers with a
# genuinely different body (extra fixture dependencies, another .gitignore
# set, stdout-returning git runners) keep their local variants.


def _git(root: Path, *args: str) -> None:
    """Run a git command in `root`; a non-zero exit fails the calling test."""
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True)


@pytest.fixture
def git_root(project_root: Path) -> Path:
    """A project root that is a real git repository with one commit."""
    _git(project_root, "init", "-q")
    _git(project_root, "config", "user.email", "test@example.com")
    _git(project_root, "config", "user.name", "Test")
    (project_root / ".gitignore").write_text(".drcode/tasks/\n.drcode/worktrees/\n")
    (project_root / "README.md").write_text("hello")
    _git(project_root, "add", "-A")
    _git(project_root, "commit", "-q", "-m", "init")
    return project_root


def _tool_names(ag) -> set[str]:
    """Names of the tools registered on a built agent (private wiring)."""
    return {t.name for t in ag._function_toolset.tools.values()}


@pytest.fixture
def fake_config() -> Config:
    """A minimal no-network agent config pointing at the repo cwd."""
    return Config(project_root=Path.cwd(), model="test-model", api_key="sk-test")


@pytest.fixture
def app(project_root: Path) -> DrCodeApp:
    """The TUI app on a fresh project root (textual imported lazily)."""
    from drcode.tui.app import DrCodeApp

    return DrCodeApp(project_root)
