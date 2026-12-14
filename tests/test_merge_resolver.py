"""Tests for the automatic conflict-resolution layer (`drcode.merge_resolver`)
and its agent wiring (`build_resolver_agent` / `build_resolver_reviewer_agent`).

Like `test_merge_engine.py`, everything runs against real throwaway git
repositories — the module under test is deliberately LLM-free. The verdict
TOOLS are exercised directly through RunContext (no model calls).
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import pytest
from pydantic_ai import RunContext
from pydantic_ai.exceptions import ModelRetry
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage

from drcode import merge_engine as me
from drcode import merge_resolver as mr
from drcode.agent import (
    ResolverDeps,
    build_resolver_agent,
    build_resolver_reviewer_agent,
)
from drcode.config import Config
from drcode.models import Task
from drcode.task_manager import TaskManager

# -- helpers --------------------------------------------------------------------


def _run(root: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    proc = subprocess.run(
        ["git", *args], cwd=root, capture_output=True, text=True, check=False
    )
    if check:
        assert proc.returncode == 0, f"git {args}: {proc.stderr}"
    return proc


@pytest.fixture
def repo(project_root: Path) -> Path:
    """A git repository on `main` with one commit (the merge base)."""
    _run(project_root, "init", "-q", "-b", "main")
    _run(project_root, "config", "user.email", "test@example.com")
    _run(project_root, "config", "user.name", "Test")
    (project_root / "app.py").write_text("a\nb\n")
    _run(project_root, "add", ".")
    _run(project_root, "commit", "-qm", "base")
    return project_root


def _task_worktree(repo: Path, task_id: str) -> Path:
    wt = repo / ".drcode" / "worktrees" / task_id
    _run(repo, "worktree", "add", str(wt), "-b", f"drcode/{task_id}", "HEAD")
    return wt


def _conflicted_repo(repo: Path, task_id: str) -> tuple[Path, me.MergeReport]:
    """A task branch and main both editing app.py → a content conflict
    parked in the task's worktree by the reversed merge."""
    wt = _task_worktree(repo, task_id)
    (wt / "app.py").write_text("task\nb\n")
    _run(wt, "commit", "-qam", "task edit")
    (repo / "app.py").write_text("main\nb\n")
    _run(repo, "commit", "-qam", "main edit")
    report = mr.prepare(repo, task_id, wt, "main")
    assert report.ok and report.conflicted
    return wt, report


@pytest.fixture
def manager(project_root: Path) -> TaskManager:
    return TaskManager(project_root)


# -- prepare + agent context --------------------------------------------------------


def test_prepare_parks_conflict_and_context_describes_both_sides(
    repo: Path, manager: TaskManager
) -> None:
    wt, report = _conflicted_repo(repo, "t1")
    task = manager.create("Wire the feature", "map-reduce wiring detail")
    context = mr.build_agent_context(repo, task.title, task.title, report, wt)
    assert "app.py" in context
    assert "drcode/t1" in context and "main" in context
    assert "Wire the feature" in context
    # Both sides' commits are named.
    assert "task edit" in context and "main edit" in context
    # The triage report path is pointed at.
    assert str(me.report_path(repo, "t1")) in context


def test_prepare_reruns_on_already_parked_merge(repo: Path) -> None:
    # Calling prepare twice must not fail: the second call re-triages the
    # half-done merge in place.
    wt, report = _conflicted_repo(repo, "t1")
    report2 = mr.prepare(repo, "t1", wt, "main")
    assert report2.ok and report2.conflicted
    assert [f.path for f in report.remaining] == [f.path for f in report2.remaining]


def test_prepare_dry_run_never_merges(repo: Path) -> None:
    """A diagnostic prepare answers from pure reads: the would-be merge
    is reported, but the worktree's graph and status stay untouched."""
    wt = _task_worktree(repo, "t1")
    (wt / "task.txt").write_text("task work\n")
    _run(wt, "add", ".")
    _run(wt, "commit", "-qm", "task work")
    (repo / "main.txt").write_text("main work\n")
    _run(repo, "add", ".")
    _run(repo, "commit", "-qm", "main work")
    log_before = _run(wt, "log", "--oneline").stdout
    status_before = _run(wt, "status", "--porcelain").stdout

    report = mr.prepare(repo, "t1", wt, "main", dry_run=True)

    assert report.ok and report.dry_run
    assert "would merge" in report.message
    assert _run(wt, "log", "--oneline").stdout == log_before
    assert _run(wt, "status", "--porcelain").stdout == status_before
    assert me.load_report(repo, "t1") is None


# -- verification funnel: mechanics -------------------------------------------------


def test_mechanical_checks_compile_ok_and_failure(repo: Path) -> None:
    results = mr.mechanical_checks(repo)
    compile_check = next(c for c in results if c.name.startswith("compile"))
    assert compile_check.ok and not compile_check.skipped

    (repo / "broken.py").write_text("def f(:\n")
    _run(repo, "add", ".")
    _run(repo, "commit", "-qm", "broken")
    results = mr.mechanical_checks(repo)
    compile_check = next(c for c in results if c.name.startswith("compile"))
    assert not compile_check.ok
    assert "broken.py" in compile_check.output


def test_run_test_suite_skipped_without_tests(repo: Path) -> None:
    result = mr.run_test_suite(repo)
    assert result.skipped and result.ok


def test_run_test_suite_pass_and_fail(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Force the sys.executable pytest path (deterministic: no uv project
    # environment provisioning inside the test).
    monkeypatch.setattr(mr.shutil, "which", lambda name: None)
    _no_xdist(monkeypatch)
    (repo / "tests").mkdir()
    (repo / "tests" / "__init__.py").write_text("")
    (repo / "tests" / "test_ok.py").write_text("def test_ok():\n    assert True\n")
    result = mr.run_test_suite(repo)
    assert result.ok and not result.skipped

    (repo / "tests" / "test_ok.py").write_text("def test_ok():\n    assert False\n")
    result = mr.run_test_suite(repo)
    assert not result.ok and "assert" in result.output


def test_run_test_suite_skipped_when_pytest_unavailable(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mr.shutil, "which", lambda name: None)
    monkeypatch.setattr(mr, "_pytest_importable", lambda: False)
    (repo / "tests").mkdir()
    result = mr.run_test_suite(repo)
    assert result.skipped and result.ok


# -- the funnel runs the PROJECT'S environment, never a PATH tool -------


def _fake_worktree_venv(repo: Path) -> Path:
    """A .venv whose python is a shim around the running interpreter that
    logs every invocation — lets the tests observe WHICH python the
    funnel picked (the project's own env, never a PATH lookup)."""
    log = repo / ".venv" / "invocations.log"
    shim = repo / ".venv" / "bin" / "python"
    shim.parent.mkdir(parents=True)
    shim.write_text(
        "#!/bin/sh\n"
        f"printf '%s\\n' \"$@\" >> {shlex.quote(str(log))}\n"
        f'exec {shlex.quote(sys.executable)} "$@"\n'
    )
    shim.chmod(0o755)
    return log


def _no_xdist(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the suite runs single-process: the xdist probe reports
    absent, so the funnel never appends `-n 4`."""
    real = mr._module_importable
    monkeypatch.setattr(
        mr,
        "_module_importable",
        lambda cmd, module, cwd: real(cmd, module, cwd) if module != "xdist" else False,
    )


def test_module_importable_runs_uv_offline(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The 005c564a failure class: on a host without a direct route to the
    # package index a plain `uv run` probe burns minutes on fetch retries
    # (and leaves a skeleton .venv behind). The probe must pin uv to its
    # cache with UV_OFFLINE=1 in the child env; non-uv probes stay as-is.
    shim = repo / "uv"
    log = repo / "uv_env.log"
    shim.write_text(
        "#!/bin/sh\n"
        f"printf '%s\\n' \"${{UV_OFFLINE:-}}\" >> {shlex.quote(str(log))}\n"
        'if [ "$UV_OFFLINE" = "1" ]; then exit 0; else exit 1; fi\n'
    )
    shim.chmod(0o755)
    monkeypatch.delenv("UV_OFFLINE", raising=False)
    monkeypatch.setenv("PATH", f"{repo}{os.pathsep}{os.environ.get('PATH', '')}")
    assert mr._module_importable(["uv", "run", "python"], "ruff", repo)
    assert not mr._module_importable([str(shim)], "ruff", repo)
    assert log.read_text().splitlines() == ["1", ""]


def test_subprocesses_never_inherit_parent_stdin(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The desktop keyboard-input incident: a verification-funnel probe
    # spawned without `stdin=` inherits the parent TUI's TTY — two
    # processes then race for the same terminal, and a frozen child
    # (`-c` in a onedir bundle) that never exits steals the input for
    # good. Every subprocess in this module must pin
    # `stdin=subprocess.DEVNULL`: the probe children read stdin never.
    captured: list[dict[str, object]] = []

    def spy(cmd: Any, *args: Any, **kwargs: Any) -> subprocess.CompletedProcess:
        captured.append(kwargs)
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(mr.subprocess, "run", spy)

    py_files = [str(tmp_path / "mod.py")]
    assert mr._module_importable([sys.executable], "os", tmp_path)
    assert mr._git("status", cwd=tmp_path) == (0, "")
    result = mr._run_checked("probe", [sys.executable, "-c", "pass"], cwd=tmp_path)
    assert result.ok
    assert mr._compile_chunks(tmp_path, py_files, [sys.executable]).ok
    assert len(captured) == 4
    assert all(kwargs.get("stdin") is subprocess.DEVNULL for kwargs in captured), (
        "every spawned child must get stdin=DEVNULL, not the parent's TTY"
    )


def test_run_test_suite_uses_worktree_venv(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = _fake_worktree_venv(repo)
    monkeypatch.setattr(mr.shutil, "which", lambda name: None)  # no uv on PATH
    _no_xdist(monkeypatch)
    (repo / "tests").mkdir()
    (repo / "tests" / "test_ok.py").write_text("def test_ok():\n    assert True\n")
    result = mr.run_test_suite(repo)
    assert result.ok and not result.skipped
    lines = log.read_text().splitlines()
    # The pytest probe ran through the venv python, and the suite itself
    # too (`-m pytest`, no bare `pytest` from PATH).
    assert ["-c", "import pytest"] == lines[:2]
    assert lines[-3:] == ["-m", "pytest", "-q"]


def test_run_test_suite_caps_xdist_fanout(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_worktree_venv(repo)
    monkeypatch.setattr(mr.shutil, "which", lambda name: None)
    captured: dict[str, list[str]] = {}

    def spy(
        name: str, cmd: list[str], *args: object, **kwargs: object
    ) -> mr.CheckResult:
        captured["cmd"] = cmd
        return mr.CheckResult(name=name, ok=True)

    monkeypatch.setattr(mr, "_run_checked", spy)
    (repo / "tests").mkdir()
    (repo / "tests" / "test_ok.py").write_text("def test_ok():\n    assert True\n")
    result = mr.run_test_suite(repo)
    assert result.ok
    # The project's xdist is available → its addopts `-n auto` would pin
    # every core; the funnel caps the fan-out explicitly.
    assert "-m" in captured["cmd"] and "pytest" in captured["cmd"]
    assert ["-n", "4"] == captured["cmd"][-2:]


def test_run_test_suite_falls_through_skeleton_venv(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The 9d29e63d failure class: a .venv exists but holds nothing (a
    # `--no-sync` skeleton) — the funnel must not end up running a random
    # PATH pytest that cannot import the project.
    shim = repo / ".venv" / "bin" / "python"
    shim.parent.mkdir(parents=True)
    shim.write_text("#!/bin/sh\nexit 1\n")  # every import probe fails
    shim.chmod(0o755)
    monkeypatch.setattr(
        mr.shutil, "which", lambda name: "/usr/local/bin/uv" if name == "uv" else None
    )
    _no_xdist(monkeypatch)
    (repo / "tests").mkdir()
    (repo / "tests" / "test_ok.py").write_text("def test_ok():\n    assert True\n")
    result = mr.run_test_suite(repo)
    # Falls back to the interpreter drcode runs under (pytest available,
    # worktree on the path) — and since the worktree is no uv project, uv
    # is never allowed to discover an ANCESTOR project's environment.
    assert result.ok and not result.skipped


def test_run_test_suite_skips_with_skeleton_venv_and_no_pytest(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shim = repo / ".venv" / "bin" / "python"
    shim.parent.mkdir(parents=True)
    shim.write_text("#!/bin/sh\nexit 1\n")
    shim.chmod(0o755)
    monkeypatch.setattr(mr.shutil, "which", lambda name: None)
    monkeypatch.setattr(mr, "_pytest_importable", lambda: False)
    (repo / "tests").mkdir()
    result = mr.run_test_suite(repo)
    assert result.skipped and result.ok


def test_mechanical_checks_ruff_from_worktree_venv(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = _fake_worktree_venv(repo)
    monkeypatch.setattr(mr.shutil, "which", lambda name: None)  # no PATH ruff
    _no_xdist(monkeypatch)
    (repo / "app.py").write_text("value = 1\n")  # lint-clean content
    results = mr.mechanical_checks(repo)
    ruff = next(c for c in results if c.name == "ruff check")
    assert ruff.ok and not ruff.skipped
    lines = log.read_text().splitlines()
    # ruff was invoked through the venv python (`-m ruff`), never a
    # random PATH binary with a different default ruleset. (pyright may
    # follow it in the log — it resolves through the same env.)
    assert ["-c", "import ruff"] == lines[:2]
    n = len(mr.RUFF_CHECK_ARGS)
    windows = [lines[i : i + n] for i in range(len(lines) - n + 1)]
    assert mr.RUFF_CHECK_ARGS in windows


def test_ruff_check_ignores_drcode_service_files(repo: Path) -> None:
    # The 569b6a8a class: a pre-existing lint violation in the user's
    # .drcode/workflow.py (only SUBPATHS of .drcode/ are gitignored, so
    # ruff's respect-gitignore does not hide the file) rolled back a
    # correct resolution. The funnel's ruff run excludes .drcode — it
    # judges the merge result, not service-file lint debt. A violation in
    # a real project file must still fail (proves ruff actually ran).
    (repo / ".drcode").mkdir()
    (repo / ".drcode" / "workflow.py").write_text(
        "import subprocess\n\n"
        "proc = subprocess.run(['git', 'status'], capture_output=True)\n"
    )
    (repo / "app.py").write_text("value = 1\n")  # lint-clean project file
    result = mr.ruff_check(repo)
    assert result.ok and not result.skipped
    (repo / "app.py").write_text("import os\n")  # F401 — must still be caught
    result = mr.ruff_check(repo)
    assert not result.ok


def test_mechanical_checks_skips_ruff_when_project_env_lacks_it(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_worktree_venv(repo)
    # ruff is importable in THIS process but NOT via the worktree venv
    # shim? The shim execs this interpreter… force the probe negative.
    monkeypatch.setattr(
        mr,
        "_module_importable",
        lambda cmd, module, cwd: module != "ruff" and module != "pyright",
    )
    results = mr.mechanical_checks(repo)
    for name in ("ruff check", "pyright"):
        check = next(c for c in results if c.name == name)
        assert check.ok and check.skipped


def test_pyright_check_pins_the_venv_environment(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The 9d29e63d failure class: pip pyright is a node wrapper — node
    # pyright does its own environment discovery (VIRTUAL_ENV / PATH) and
    # must not land on a foreign interpreter. The funnel pins the plan's
    # venv into the subprocess env explicitly.
    _fake_worktree_venv(repo)
    (repo / ".venv" / "pyvenv.cfg").write_text("home = /fake\n")
    captured: dict[str, dict[str, str] | None] = {}

    def spy(
        name: str, cmd: list[str], *args: object, **kwargs: object
    ) -> mr.CheckResult:
        if name == "pyright":
            captured["env"] = cast("dict[str, str] | None", kwargs.get("env"))
        return mr.CheckResult(name=name, ok=True)

    monkeypatch.setattr(mr, "_run_checked", spy)
    (repo / "app.py").write_text("value = 1\n")
    mr.mechanical_checks(repo)
    env = captured["env"]
    assert env is not None
    assert env["VIRTUAL_ENV"] == str(repo / ".venv")
    assert env["PATH"].startswith(str(repo / ".venv" / "bin") + os.pathsep)


def test_standalone_pyright_check_pins_the_venv_environment(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The 9d29e63d class hit the STANDALONE pyright_check too (the manual
    # merge screen calls it directly): node pyright does its own
    # VIRTUAL_ENV/PATH discovery, so the pin must not live only inside
    # mechanical_checks.
    _fake_worktree_venv(repo)
    (repo / ".venv" / "pyvenv.cfg").write_text("home = /fake\n")
    monkeypatch.setattr(mr.shutil, "which", lambda name: None)  # no uv on PATH
    monkeypatch.setattr(
        mr, "_module_importable", lambda cmd, module, cwd: module == "pyright"
    )
    captured: dict[str, dict[str, str] | None] = {}

    def spy(
        name: str, cmd: list[str], *args: object, **kwargs: object
    ) -> mr.CheckResult:
        if name == "pyright":
            captured["env"] = cast("dict[str, str] | None", kwargs.get("env"))
        return mr.CheckResult(name=name, ok=True)

    monkeypatch.setattr(mr, "_run_checked", spy)
    result = mr.pyright_check(repo)
    assert not result.skipped
    env = captured["env"]
    assert env is not None
    assert env["VIRTUAL_ENV"] == str(repo / ".venv")
    assert env["PATH"].startswith(str(repo / ".venv" / "bin") + os.pathsep)


def test_standalone_ruff_check_pins_the_venv_environment(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Symmetry with pyright: the standalone ruff_check (manual merge
    # screen) pins the plan's venv defensively too.
    _fake_worktree_venv(repo)
    (repo / ".venv" / "pyvenv.cfg").write_text("home = /fake\n")
    monkeypatch.setattr(mr.shutil, "which", lambda name: None)  # no uv on PATH
    monkeypatch.setattr(
        mr, "_module_importable", lambda cmd, module, cwd: module == "ruff"
    )
    captured: dict[str, dict[str, str] | None] = {}

    def spy(
        name: str, cmd: list[str], *args: object, **kwargs: object
    ) -> mr.CheckResult:
        if name == "ruff check":
            captured["env"] = cast("dict[str, str] | None", kwargs.get("env"))
        return mr.CheckResult(name=name, ok=True)

    monkeypatch.setattr(mr, "_run_checked", spy)
    result = mr.ruff_check(repo)
    assert not result.skipped
    env = captured["env"]
    assert env is not None
    assert env["VIRTUAL_ENV"] == str(repo / ".venv")
    assert env["PATH"].startswith(str(repo / ".venv" / "bin") + os.pathsep)


def test_pyright_check_leaves_uv_run_env_alone(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # `uv run` already exports VIRTUAL_ENV and prepends the venv bin to
    # the child's PATH — the funnel must not clobber that.
    (repo / "pyproject.toml").write_text("[project]\nname = 'x'\n")
    captured: dict[str, dict[str, str] | None] = {}

    def spy(
        name: str, cmd: list[str], *args: object, **kwargs: object
    ) -> mr.CheckResult:
        if name == "pyright":
            captured["env"] = cast("dict[str, str] | None", kwargs.get("env"))
        return mr.CheckResult(name=name, ok=True)

    monkeypatch.setattr(mr, "_run_checked", spy)
    monkeypatch.setattr(
        mr.shutil, "which", lambda name: "/usr/bin/uv" if name == "uv" else None
    )
    monkeypatch.setattr(mr, "_module_importable", lambda cmd, module, cwd: True)
    mr.mechanical_checks(repo)
    env = captured["env"]
    assert env is not None
    assert "VIRTUAL_ENV" not in env or env["VIRTUAL_ENV"] != str(repo / ".venv")


# -- isolated worktree: fallback to the MAIN checkout's .venv -----------------------
# The 005c564a case: the task worktree's own .venv is a useless skeleton, `uv run`
# cannot sync it (no pypi), and drcode's own interpreter carries no pytest/ruff —
# the project's native venv in the main checkout does. The worktree's code must
# still be what the checks import (PYTHONPATH fix), never the main checkout's
# editable install.


def test_project_python_falls_back_to_main_checkout_venv(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wt = _task_worktree(repo, "t1")
    log = _fake_worktree_venv(repo)  # the MAIN checkout's .venv; the wt has none
    monkeypatch.setattr(mr.shutil, "which", lambda name: None)  # no uv on PATH
    plan = mr._project_python(wt, "pytest")
    assert plan == ([str(repo / ".venv" / "bin" / "python")], True)
    # The probe really went through the main checkout's venv python…
    assert log.read_text().splitlines() == ["-c", "import pytest"]
    # …from inside the worktree.
    assert mr._main_checkout_root(wt) == repo.resolve()


def test_main_checkout_root_is_none_outside_an_isolated_worktree(
    repo: Path, tmp_path: Path
) -> None:
    # From the main checkout itself the common git dir resolves to its
    # own .git — there is no separate environment one level up. And a
    # non-git directory has none to find at all.
    assert mr._main_checkout_root(repo) is None
    assert mr._main_checkout_root(tmp_path) is None


def test_run_test_suite_in_worktree_uses_main_checkout_venv(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wt = _task_worktree(repo, "t1")
    log = _fake_worktree_venv(repo)
    monkeypatch.setattr(mr.shutil, "which", lambda name: None)
    _no_xdist(monkeypatch)
    (wt / "tests").mkdir()
    (wt / "tests" / "test_ok.py").write_text("def test_ok():\n    assert True\n")
    result = mr.run_test_suite(wt)
    assert result.ok and not result.skipped
    lines = log.read_text().splitlines()
    # The pytest probe ran through the main checkout's venv python, and
    # the suite itself too (`-m pytest`, never a PATH binary).
    assert ["-c", "import pytest"] == lines[:2]
    assert lines[-3:] == ["-m", "pytest", "-q"]


def test_run_test_suite_in_worktree_pins_worktree_pythonpath(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # fix_path=True: the WORKTREE's code leads PYTHONPATH, so the main
    # checkout's editable install cannot shadow the resolved tree.
    wt = _task_worktree(repo, "t1")
    _fake_worktree_venv(repo)
    monkeypatch.setattr(mr.shutil, "which", lambda name: None)
    _no_xdist(monkeypatch)
    (wt / "src").mkdir()
    (wt / "tests").mkdir()
    (wt / "tests" / "test_ok.py").write_text("def test_ok():\n    assert True\n")
    captured: dict[str, dict[str, str] | None] = {}

    def spy(
        name: str, cmd: list[str], *args: object, **kwargs: object
    ) -> mr.CheckResult:
        captured["env"] = cast("dict[str, str] | None", kwargs.get("env"))
        return mr.CheckResult(name=name, ok=True)

    monkeypatch.setattr(mr, "_run_checked", spy)
    assert mr.run_test_suite(wt).ok
    env = captured["env"]
    assert env is not None
    assert env["PYTHONPATH"].split(os.pathsep)[0] == str(wt / "src")


def test_run_test_suite_in_worktree_falls_through_dead_main_venv(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A main-checkout .venv that cannot import the module (a skeleton)
    # falls through to the interpreter drcode runs under — same trust
    # level, still no PATH binary.
    wt = _task_worktree(repo, "t1")
    shim = repo / ".venv" / "bin" / "python"
    shim.parent.mkdir(parents=True)
    shim.write_text("#!/bin/sh\nexit 1\n")  # every import probe fails
    shim.chmod(0o755)
    monkeypatch.setattr(mr.shutil, "which", lambda name: None)
    _no_xdist(monkeypatch)
    (wt / "tests").mkdir()
    (wt / "tests" / "test_ok.py").write_text("def test_ok():\n    assert True\n")
    result = mr.run_test_suite(wt)
    assert result.ok and not result.skipped


def test_run_test_suite_in_worktree_skips_when_no_environment_at_all(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wt = _task_worktree(repo, "t1")
    shim = repo / ".venv" / "bin" / "python"
    shim.parent.mkdir(parents=True)
    shim.write_text("#!/bin/sh\nexit 1\n")
    shim.chmod(0o755)
    monkeypatch.setattr(mr.shutil, "which", lambda name: None)
    monkeypatch.setattr(mr, "_pytest_importable", lambda: False)
    (wt / "tests").mkdir()
    result = mr.run_test_suite(wt)
    assert result.skipped and result.ok


# -- conflict-marker scan (the a6a6df25 prose-only resolution class) ---------------


def test_conflict_marker_hits(repo: Path) -> None:
    (repo / "conflicted.py").write_text(
        "x = 1\n<<<<<<< HEAD\n"
        "task\n||||||| 57cb0d9\nbase\n=======\nmain\n>>>>>>> main\n"
    )
    hits = mr.conflict_marker_hits(repo, ["conflicted.py"])
    lines = [h.split(": ", 1)[1] for h in hits]
    # All four zdiff3 marker forms are found, with line numbers.
    assert lines == ["<<<<<<< HEAD", "||||||| 57cb0d9", "=======", ">>>>>>> main"]
    assert hits[0].startswith("conflicted.py:2:")


def test_conflict_marker_hits_ignores_lookalikes(repo: Path) -> None:
    # Eight-plus marker chars (headings, banners) are NOT conflict markers,
    # and clean files yield nothing.
    (repo / "clean.py").write_text(
        "# ========\nx = 1\nheading =======\nseparator =======\n"
    )
    assert mr.conflict_marker_hits(repo, ["clean.py"]) == []
    assert mr.conflict_marker_hits(repo, ["missing.py"]) == []


def test_mechanical_checks_catches_prose_only_resolution(repo: Path) -> None:
    wt, report = _conflicted_repo(repo, "t1")
    # The agent never touched the file — the funnel's FIRST check must
    # fail on the markers, naming file and line.
    results = mr.mechanical_checks(wt, [f.path for f in report.files])
    markers = results[0]
    assert markers.name == "conflict markers"
    assert not markers.ok and not markers.skipped
    assert "app.py" in markers.output and "<<<<<<<" in markers.output

    # An actually written resolution passes the scan.
    (wt / "app.py").write_text("task\nmain\nb\n")
    results = mr.mechanical_checks(wt, [f.path for f in report.files])
    assert results[0].ok


def test_mechanical_checks_marker_scan_defaults_to_unmerged(repo: Path) -> None:
    # Without explicit paths the scan runs over the unmerged index entries;
    # with no merge in progress it is skipped (nothing to scan).
    results = mr.mechanical_checks(repo)
    assert results[0].name == "conflict markers"
    assert results[0].ok and results[0].skipped

    wt, _report = _conflicted_repo(repo, "t1")
    results = mr.mechanical_checks(wt)
    assert results[0].name == "conflict markers"
    assert not results[0].ok


def test_unresolved_conflict_paths_triage_and_fallback(repo: Path) -> None:
    wt, _report = _conflicted_repo(repo, "t1")
    # The triage report's `remaining` set drives the scan…
    assert mr.unresolved_conflict_paths(repo, "t1", wt) == ["app.py"]
    # …with the unmerged index entries as the fallback when the report is
    # missing (task id without a triage report).
    assert mr.unresolved_conflict_paths(repo, "no-report", wt) == ["app.py"]
    # A clean tree has nothing to scan.
    assert mr.unresolved_conflict_paths(repo, "no-report", repo) == []


def test_set_resolution_rejects_markers_with_model_retry(
    repo: Path, manager: TaskManager, fake_config: Config
) -> None:
    wt, _report = _conflicted_repo(repo, "t1")
    # The verdict is keyed to the task id the triage report was saved
    # under — exactly how the pipeline wires ResolverDeps.
    deps = ResolverDeps(root=wt, manager=manager, task_id="t1", scratch=wt / ".s")
    agent = build_resolver_agent(fake_config, root=wt)
    set_resolution = _tool(agent, "set_resolution")

    # The prose-only resolution: resolved=True without the edits — the
    # tool refuses IN ROUND (ModelRetry) and records nothing, so the
    # agent can apply the edits and call again.
    with pytest.raises(ModelRetry) as exc:
        set_resolution(_ctx(deps), resolved=True, report="both sides woven")
    text = str(exc.value)
    assert "app.py" in text and "<<<<<<<" in text
    assert deps.verdicts == []

    # After the file is actually written, the verdict goes through.
    (wt / "app.py").write_text("task\nmain\nb\n")
    out = set_resolution(_ctx(deps), resolved=True, report="both sides woven")
    assert "verification" in out.lower()
    assert deps.verdicts[-1].resolved and deps.verdicts[-1].label == "resolved"


def test_resolver_outcome_summary_couples_rejected_claim(repo: Path) -> None:
    # The funnel rejected the attempt: the agent's "resolved" claim must
    # not read as success in the logged report (a6a6df25: an optimistic
    # weave description right above the FAILED line).
    outcome = mr.ResolverOutcome(verdict="needs-human")
    outcome.agent_resolved = True
    outcome.agent_report = "progress-callback threaded through the cache"
    outcome.checks = [mr.CheckResult(name="conflict markers", ok=False)]
    text = outcome.summary()
    assert "claim REJECTED" in text
    assert "resolver agent: resolved (claim REJECTED" in text

    # A passing round (or a refusal) carries no annotation.
    ok_outcome = mr.ResolverOutcome(verdict="resolved")
    ok_outcome.agent_resolved = True
    assert "claim REJECTED" not in ok_outcome.summary()
    refused = mr.ResolverOutcome(verdict="needs-human")
    refused.agent_resolved = False
    assert "claim REJECTED" not in refused.summary()


# -- review diffs, restore, conclude --------------------------------------------------


def test_review_diffs_show_both_sides(repo: Path) -> None:
    wt, report = _conflicted_repo(repo, "t1")
    # "Resolve" by hand: keep both sides' lines.
    (wt / "app.py").write_text("task\nmain\nb\n")
    ours, theirs = mr.review_diffs(wt, [f.path for f in report.files])
    # Relative to the task branch (ours) the resolution ADDS the base
    # side's line; relative to the base branch (theirs) — the task's.
    assert "+main" in ours
    assert "+task" in theirs
    # The cap truncates with an explicit marker.
    ours_capped, _ = mr.review_diffs(wt, [f.path for f in report.files], cap=10)
    assert "truncated" in ours_capped


# -- window-aware review chunking -----------------------------------------------------


def test_review_char_budget_scales_with_window() -> None:
    # A known window: the budget leaves room for the non-diff overhead
    # (system prompt, resolver report, verdict output) plus a safety
    # margin, and grows with the window.
    small = mr.review_char_budget(32_000)
    large = mr.review_char_budget(128_000)
    assert 0 < small < large
    # The estimated prompt (diff chars / 4 + overhead) stays inside the window.
    assert small // 4 + mr._REVIEW_OVERHEAD_TOKENS <= 32_000
    assert large // 4 + mr._REVIEW_OVERHEAD_TOKENS <= 128_000
    # An unknown/zero window falls back to the legacy per-side cap.
    assert mr.review_char_budget(0) == mr.REVIEW_DIFF_CHAR_CAP * 2
    assert mr.review_char_budget(-5) == mr.REVIEW_DIFF_CHAR_CAP * 2


def test_plan_review_chunks_groups_and_isolates_oversized() -> None:
    # Greedy packing keeps the given order; a path whose diffs alone
    # overflow the budget gets a chunk of its own.
    sizes = {"a": 10, "b": 10, "big": 100, "c": 5}
    assert mr.plan_review_chunks(sizes, budget=25) == [["a", "b"], ["big"], ["c"]]
    # A non-positive budget degenerates to the legacy fallback, not to
    # empty chunks.
    assert mr.plan_review_chunks({"a": 10}, budget=0) == [["a"]]


def _multi_conflicted_repo(
    repo: Path, task_id: str, names: list[str]
) -> tuple[Path, me.MergeReport]:
    """A conflict parked in several files at once — the review-chunking
    scenario (a 28-file C++ conflict cannot fit one reviewer prompt)."""
    wt = _task_worktree(repo, task_id)
    for name in names:
        (wt / name).write_text("task side of " + name + "\nshared\n")
    _run(wt, "add", "-A")
    _run(wt, "commit", "-qm", "task edits")
    for name in names:
        (repo / name).write_text("main side of " + name + "\nshared\n")
    _run(repo, "add", "-A")
    _run(repo, "commit", "-qm", "main edits")
    report = mr.prepare(repo, task_id, wt, "main")
    assert report.ok and report.conflicted
    return wt, report


def test_review_diff_chunks_fit_budget(repo: Path) -> None:
    wt, report = _multi_conflicted_repo(repo, "t1", ["a.py", "b.py", "c.py"])
    # "Resolve" by hand: union of both sides — every diff is non-empty.
    for name in ("a.py", "b.py", "c.py"):
        (wt / name).write_text("task side\nmain side\nshared\n")
    paths = [f.path for f in report.files]
    # A generous budget: everything in ONE chunk, nothing truncated.
    chunks = mr.review_diff_chunks(wt, paths, budget=100_000)
    assert len(chunks) == 1
    assert set(chunks[0].paths) == set(paths)
    assert "truncated" not in chunks[0].ours
    assert "truncated" not in chunks[0].theirs
    # A tiny budget: one chunk per file, and an oversized single file's
    # sides are truncated with the explicit partial marker.
    chunks = mr.review_diff_chunks(wt, paths, budget=10)
    assert sorted(c.paths for c in chunks) == [["a.py"], ["b.py"], ["c.py"]]
    for chunk in chunks:
        assert "truncated" in chunk.ours
        assert "truncated" in chunk.theirs


def test_aggregate_review_verdicts_folds_chunks() -> None:
    # Any 'lost' dominates; the report carries every chunk that found a loss.
    label, report = mr.aggregate_review_verdicts(
        [
            ("intact", ""),
            ("lost", "a.py: wiring dropped"),
            ("lost", "c.py: helper gone"),
        ]
    )
    assert label == "lost"
    assert "wiring dropped" in report and "helper gone" in report
    # Without a loss, any 'unsure' blocks the auto-commit.
    label, report = mr.aggregate_review_verdicts(
        [("intact", ""), ("unsure", "diff too partial to judge")]
    )
    assert label == "unsure" and "too partial" in report
    # All intact → intact, with the chunk's report preserved.
    label, report = mr.aggregate_review_verdicts([("intact", "clean")])
    assert label == "intact" and report == "clean"
    # No verdicts at all can never read as a pass.
    assert mr.aggregate_review_verdicts([]) == (
        "unsure",
        "the review produced no chunk verdicts",
    )


def test_restore_conflict_returns_pristine_state(repo: Path) -> None:
    wt, _report = _conflicted_repo(repo, "t1")
    # Simulate an agent's failed attempt: the file was edited (markers gone).
    (wt / "app.py").write_text("half resolved\n")
    assert mr.restore_conflict(repo, "t1", wt, "main")
    # The conflict is deployed again: markers back, path still unmerged.
    text = (wt / "app.py").read_text(encoding="utf-8")
    assert "<<<<<<<" in text
    assert me.unmerged_paths(wt) == ["app.py"]
    report2 = me.load_report(repo, "t1")
    assert report2 is not None and report2.conflicted


def test_restore_conflict_discards_edits_outside_the_merge(repo: Path) -> None:
    """The 9c3236e8 incident: `git merge --abort` resets only the paths
    the merge itself touched — the resolver's edits OUTSIDE that set (a
    post-resolution fix to a path the merge never touched, an untracked
    scope violation) survived the rollback as uncommitted changes and
    blocked the next merge. The per-task worktree must come back with
    NOTHING but the redeployed conflict."""
    wt = _task_worktree(repo, "t1")
    (wt / "helper.py").write_text("helper\n")
    _run(wt, "add", "-A")
    _run(wt, "commit", "-qm", "task work")
    (wt / "app.py").write_text("task\nb\n")
    _run(wt, "commit", "-qam", "task edit")
    (repo / "app.py").write_text("main\nb\n")
    _run(repo, "commit", "-qam", "main edit")
    report = mr.prepare(repo, "t1", wt, "main")
    assert report.ok and report.conflicted
    # The failed attempt: app.py half-resolved, helper.py (a path the
    # merge never touched) given a post-resolution fix, plus an
    # untracked out-of-scope file.
    (wt / "app.py").write_text("half resolved\n")
    (wt / "helper.py").write_text("post-resolution compile fix\n")
    (wt / "foreign.py").write_text("x\n")
    assert mr.restore_conflict(repo, "t1", wt, "main", extra_paths=["foreign.py"])
    # Only the pristine conflict is left: markers back, the out-of-merge
    # edits gone, the worktree clean apart from the unmerged path.
    assert "<<<<<<<" in (wt / "app.py").read_text(encoding="utf-8")
    assert (wt / "helper.py").read_text(encoding="utf-8") == "helper\n"
    assert not (wt / "foreign.py").exists()
    assert me.unmerged_paths(wt) == ["app.py"]
    status = _run(wt, "status", "--porcelain", check=False).stdout
    dirty = [ln for ln in status.splitlines() if not ln.startswith("UU ")]
    assert not dirty, dirty


def test_conclude_commits_and_makes_base_fast_forward(repo: Path) -> None:
    wt, _report = _conflicted_repo(repo, "t1")
    (wt / "app.py").write_text("task\nmain\nb\n")
    _run(wt, "add", ".")
    ok, msg = mr.conclude(wt, "resolved")
    assert ok, msg
    assert me.unmerged_paths(wt) == []
    assert me.is_fast_forward(repo, "drcode/t1", "main")


def test_conclude_refuses_with_unmerged_paths(repo: Path) -> None:
    wt, _report = _conflicted_repo(repo, "t1")
    ok, msg = mr.conclude(wt, "premature")
    assert not ok and "remain" in msg


def test_stage_resolved_lets_conclude_commit(repo: Path) -> None:
    # The bcd4a7ad incident class: a clean resolution left in the
    # worktree only — the index stays unmerged, `finish` refuses. The
    # pipeline's post-funnel staging must be what unlocks the commit.
    wt, report = _conflicted_repo(repo, "t1")
    (wt / "app.py").write_text("task\nmain\nb\n")
    ok, msg = mr.conclude(wt, "premature")
    assert not ok and "remain" in msg
    staged, stage_msg = mr.stage_resolved(wt, [f.path for f in report.files])
    assert staged, stage_msg
    ok, msg = mr.conclude(wt, "resolved")
    assert ok, msg
    assert me.unmerged_paths(wt) == []
    assert me.is_fast_forward(repo, "drcode/t1", "main")


def test_stage_resolved_handles_deletion(repo: Path) -> None:
    # The agent resolved a modify/delete conflict by removing the file:
    # `git add` must stage the deletion, not fail.
    wt, report = _conflicted_repo(repo, "t1")
    (wt / "app.py").unlink()
    staged, stage_msg = mr.stage_resolved(wt, [f.path for f in report.files])
    assert staged, stage_msg
    assert me.unmerged_paths(wt) == []
    ok, msg = mr.conclude(wt, "resolved by deletion")
    assert ok, msg


def test_resolver_outcome_summary(repo: Path) -> None:
    outcome = mr.ResolverOutcome(verdict="resolved")
    outcome.checks = [
        mr.CheckResult(name="compile", ok=True),
        mr.CheckResult(name="ruff check", ok=True, skipped=True),
    ]
    outcome.tests = mr.CheckResult(name="test suite", ok=False, output="1 failed")
    text = outcome.summary()
    assert "needs-human" in text or "resolved" in text
    assert "compile: ok" in text
    assert "ruff check: skipped" in text
    assert "test suite: FAILED" in text
    # A failed suite must carry its pytest output into the report —
    # a bare FAILED line is undiagnosable in the service events.
    assert "test output:" in text and "1 failed" in text
    assert "NOTHING committed" in text

    # A skipped suite reports no output (nothing ran); a passing one
    # stays compact (the short `-q` tail is enough).
    skipped = mr.ResolverOutcome(verdict="resolved")
    skipped.tests = mr.CheckResult(name="test suite", ok=True, skipped=True)
    assert "test output:" not in skipped.summary()


# -- the verdict tools ----------------------------------------------------------------


def _resolver_deps(manager: TaskManager, task: Task, root: Path) -> ResolverDeps:
    return ResolverDeps(
        root=root, manager=manager, task_id=task.id, scratch=root / ".scratch"
    )


def _ctx(deps: ResolverDeps) -> RunContext[ResolverDeps]:
    return RunContext(deps=deps, model=TestModel(), usage=RunUsage())


def _tool(agent, name: str):
    return agent._function_toolset.tools[name].function


def test_set_resolution_records_verdict(
    repo: Path, manager: TaskManager, fake_config: Config
) -> None:
    task = manager.create("t", "d")
    deps = _resolver_deps(manager, task, repo)
    agent = build_resolver_agent(fake_config, root=repo)
    set_resolution = _tool(agent, "set_resolution")

    out = set_resolution(_ctx(deps), resolved=True, report="kept both sides")
    assert "verification" in out.lower()
    assert len(deps.verdicts) == 1
    assert deps.verdicts[-1].resolved and deps.verdicts[-1].label == "resolved"

    out = set_resolution(_ctx(deps), resolved=False, report="unsure about hunk 2")
    assert "human" in out.lower()
    assert deps.verdicts[-1].resolved is False and deps.verdicts[-1].label == "refused"


def test_set_review_verdicts(
    repo: Path, manager: TaskManager, fake_config: Config
) -> None:
    task = manager.create("t", "d")
    deps = _resolver_deps(manager, task, repo)
    agent = build_resolver_reviewer_agent(fake_config, root=repo)
    set_review = _tool(agent, "set_review")

    assert set_review(_ctx(deps), verdict="intact", report="both sides present")
    assert deps.verdicts[-1].resolved and deps.verdicts[-1].label == "intact"

    set_review(_ctx(deps), verdict="lost", report="wiring dropped")
    assert not deps.verdicts[-1].resolved and deps.verdicts[-1].label == "lost"

    set_review(_ctx(deps), verdict="unsure", report="")
    assert not deps.verdicts[-1].resolved and deps.verdicts[-1].label == "unsure"

    # An unknown verdict is rejected with a retry prompt, not recorded.
    out = set_review(_ctx(deps), verdict="maybe", report="")
    assert "Invalid verdict" in out
    assert len(deps.verdicts) == 3


def test_resolver_agents_toolsets(
    repo: Path, manager: TaskManager, fake_config: Config
) -> None:
    resolver = build_resolver_agent(fake_config, root=repo)
    names = {t.name for t in resolver._function_toolset.tools.values()}
    # The resolver edits files and reports, but never commits.
    assert {
        "read_file",
        "edit_file",
        "write_file",
        "run_bash",
        "set_resolution",
    } <= names
    assert "git_commit" not in names
    assert "set_verification" not in names

    reviewer = build_resolver_reviewer_agent(fake_config, root=repo)
    names = {t.name for t in reviewer._function_toolset.tools.values()}
    # The reviewer is read-only + its verdict tool.
    assert {"read_file", "grep_search", "glob_files", "set_review"} <= names
    assert not names & {"edit_file", "write_file", "run_bash"}


# -- prompts ------------------------------------------------------------------------


def test_resolver_prompt_placeholders_and_override(
    project_root: Path, repo: Path
) -> None:
    from drcode.prompts import load_resolver_prompt, load_resolver_reviewer_prompt

    prompt = load_resolver_prompt()
    assert "(unknown)" in prompt  # no root: the neutral marker is substituted
    substituted = load_resolver_prompt(repo)
    assert "{project_path}" not in substituted
    assert str(repo) in substituted
    # The reviewer prompt exists and is overridable per project.
    assert load_resolver_reviewer_prompt()
    override_dir = project_root / ".drcode" / "prompts"
    override_dir.mkdir(parents=True, exist_ok=True)
    (override_dir / "resolver_reviewer.md").write_text("custom reviewer rules")
    assert load_resolver_reviewer_prompt(project_root) == "custom reviewer rules"


def test_task_new_fields_default() -> None:
    task = Task(title="t")
    assert task.resolver_messages == []
    assert task.needs_human is False


# -- the targeted-repair fork (lost-intent-review repair) -----------------------------


def test_review_report_actionable_gate() -> None:
    """The repair fork needs a CONCRETE finding: a conflicted file (full
    path or bare name), any path-like token, or a detailed enough report.
    Vague/empty reports are rollback territory."""
    from drcode.core.pipeline_resolver import _review_report_actionable

    paths = ["src/mainwindow.cpp"]
    concrete = (
        "The onToolbarCreateScene wiring in src/mainwindow.cpp dropped the "
        "returned newId — createEntity takes the entity by value."
    )
    assert _review_report_actionable(concrete, paths)
    # Bare file name counts (the reviewer gets the conflicted list).
    assert _review_report_actionable(
        "mainwindow.cpp lost the base side's status-bar update.", paths
    )
    # A path-like token (dir/file) counts even for a foreign file.
    assert _review_report_actionable(
        "the handler in src/widgets/toolbar.cpp was dropped entirely", paths
    )
    # A long detailed report is actionable even without a path token.
    assert _review_report_actionable("x" * 200, paths)
    # Vague or empty: no repair, roll back as before.
    assert not _review_report_actionable("", paths)
    assert not _review_report_actionable("   \n  ", paths)
    assert not _review_report_actionable("some work may be missing", paths)
    assert not _review_report_actionable(
        "The resolution may have dropped some work from one side.", paths
    )


def test_build_repair_prompt_carries_finding_and_budget() -> None:
    from drcode.core.pipeline_resolver import (
        _MAX_REPAIR_ROUNDS,
        _build_repair_prompt,
    )

    assert _MAX_REPAIR_ROUNDS == 2
    prompt = _build_repair_prompt("mainwindow.cpp lost the wiring", 1)
    assert "repair round 1 of 2" in prompt
    assert "NOTHING was rolled back" in prompt
    assert "set_resolution" in prompt
    assert "mainwindow.cpp lost the wiring" in prompt
    # The scope guard stays in force across repair rounds — stated in
    # the prompt, not only enforced.
    assert "SCOPE LIMIT" in prompt


def test_build_mechanical_repair_prompt_carries_checks_and_scope() -> None:
    from drcode.core.pipeline_resolver import _build_mechanical_repair_prompt

    checks = [
        mr.CheckResult(name="ruff check", ok=False, output="F401 unused import 'json'"),
        mr.CheckResult(name="compile (py_compile of tracked .py files)", ok=False),
    ]
    prompt = _build_mechanical_repair_prompt(checks, 2)
    assert "repair round 2 of 2" in prompt
    assert "NOTHING was rolled back" in prompt
    assert "set_resolution" in prompt
    assert "SCOPE LIMIT" in prompt
    assert "ruff check" in prompt
    assert "F401 unused import 'json'" in prompt
    # A check without captured output still names the check itself.
    assert "(no output captured)" in prompt


def test_out_of_scope_changes_tracks_and_ignores(repo: Path) -> None:
    wt, report = _conflicted_repo(repo, "t-scope")
    allowed = [f.path for f in report.files]
    assert allowed == ["app.py"]
    # The conflict itself is in the allowed set — never out of scope.
    assert mr.out_of_scope_changes(wt, allowed) == []
    # The round's baseline is captured BEFORE the agent works (the merge's
    # own staging plus pre-existing untracked files).
    (wt / "preexisting.txt").write_text("predates the round\n")
    baseline = mr.dirty_paths(wt)
    assert "preexisting.txt" in baseline
    # A tracked edit outside the set (the incident: a foreign file edited
    # during the round) IS out of scope; the baseline untracked file is
    # not; a tool-cache path is never counted.
    (wt / "other.py").write_text("foreign\n")
    cache = wt / ".pytest_cache" / "v"
    cache.mkdir(parents=True)
    (cache / "x").write_text("cache artifact\n")
    assert mr.out_of_scope_changes(wt, allowed, baseline) == ["other.py"]


def test_out_of_scope_changes_merges_staging_is_legitimate(repo: Path) -> None:
    """The merge machinery stages the base side's clean merges (index-only
    `X ` entries outside the conflict set) — that is the deployment doing
    its job, never the resolver's scope expansion. The resolver agent
    never touches the index: only UNSTAGED worktree changes outside the
    set are its doing."""
    wt = _task_worktree(repo, "t-scope3")
    (wt / "app.py").write_text("task\nb\n")
    _run(wt, "commit", "-qam", "task edit")
    # The base side changes TWO files; only app.py will conflict.
    (repo / "app.py").write_text("main\nb\n")
    (repo / "baseonly.txt").write_text("base side feature\n")
    _run(repo, "add", "-A")
    _run(repo, "commit", "-qam", "main edit")
    report = mr.prepare(repo, "t-scope3", wt, "main")
    assert report.ok and report.conflicted
    allowed = [f.path for f in report.files]
    baseline = mr.dirty_paths(wt)
    assert "baseonly.txt" in baseline  # staged by the merge itself
    assert mr.out_of_scope_changes(wt, allowed, baseline) == []
    # The resolver editing that same merged file unstaged IS a violation.
    (wt / "baseonly.txt").write_text("resolver touched it\n")
    assert mr.out_of_scope_changes(wt, allowed, baseline) == ["baseonly.txt"]


def test_out_of_scope_changes_without_baseline_flags_untracked(repo: Path) -> None:
    """With no baseline (a resume round), even pre-existing-looking
    untracked files count — an interrupted attempt's own additions must
    not be re-blessed."""
    wt, report = _conflicted_repo(repo, "t-scope2")
    (wt / "new.py").write_text("made by the interrupted attempt\n")
    assert mr.out_of_scope_changes(wt, [f.path for f in report.files]) == ["new.py"]


def test_resolver_outcome_summary_names_scope_violations(repo: Path) -> None:
    outcome = mr.ResolverOutcome(verdict="needs-human")
    outcome.scope_violations = ["src/drcode/tui/merge/screen.py"]
    text = outcome.summary()
    assert "SCOPE EXPANSION" in text
    assert "src/drcode/tui/merge/screen.py" in text
    assert "NOTHING committed" in text


# -- Level-2 failure classification (retry / baseline / unrelated) -------------------


def test_baseline_parse_failed_test_ids_from_pytest_output() -> None:
    out = (
        "..F.E\n"
        "=========== short test summary info ===========\n"
        "FAILED tests/test_a.py::test_one - assert 1 == 2\n"
        "FAILED tests/test_a.py::TestK::test_two[x-1] - boom\n"
        "FAILED tests/test_a.py::test_one - assert 1 == 2\n"
        "ERROR tests/test_broken.py - SyntaxError: invalid\n"
        "FAILED without node id\n"
        "2 failed, 1 error, 7 passed in 0.5s\n"
    )
    assert mr.parse_failed_test_ids(out) == [
        "tests/test_a.py::test_one",
        "tests/test_a.py::TestK::test_two[x-1]",
        "tests/test_broken.py",
    ]
    assert mr.parse_failed_test_ids("3 passed in 0.1s") == []


def _classify_env(repo: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A repo on main with tests/ and a task worktree; deterministic
    interpreter choice (the drcode one) and no xdist."""
    monkeypatch.setattr(mr.shutil, "which", lambda name: None)
    _no_xdist(monkeypatch)
    (repo / "tests").mkdir()
    (repo / "tests" / "__init__.py").write_text("")
    (repo / "tests" / "test_foreign.py").write_text(
        "def test_foreign():\n    assert False, 'pre-existing'\n"
    )
    (repo / "tests" / "test_ok.py").write_text("def test_ok():\n    assert True\n")
    _run(repo, "add", ".")
    _run(repo, "commit", "-qm", "tests")
    return _task_worktree(repo, "t-cls")


def _classify(wt: Path) -> mr.FailureClassification:
    tests = mr.run_test_suite(wt)
    assert not tests.ok
    return mr.classify_test_failures(wt, tests, base_ref="main")


def test_baseline_run_test_suite_collects_failed_ids(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wt = _classify_env(repo, monkeypatch)
    tests = mr.run_test_suite(wt)
    assert tests.failed_tests == ["tests/test_foreign.py::test_foreign"]


def test_classify_unrelated_failure_found_by_baseline(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wt = _classify_env(repo, monkeypatch)
    result = _classify(wt)
    assert result.unrelated == ["tests/test_foreign.py::test_foreign"]
    assert result.blocking == [] and result.flaky == []
    # The temporary baseline worktree is gone.
    assert "drcode-baseline" not in _run(repo, "worktree", "list").stdout


def test_classify_regression_passing_on_baseline_blocks(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wt = _classify_env(repo, monkeypatch)
    (wt / "tests" / "test_ok.py").write_text("def test_ok():\n    assert False\n")
    result = _classify(wt)
    assert result.blocking == ["tests/test_ok.py::test_ok"]
    assert result.unrelated == ["tests/test_foreign.py::test_foreign"]


def test_classify_new_test_missing_on_baseline_blocks(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wt = _classify_env(repo, monkeypatch)
    (wt / "tests" / "test_new.py").write_text("def test_new():\n    assert False\n")
    result = _classify(wt)
    assert "tests/test_new.py::test_new" in result.blocking
    assert result.unrelated == ["tests/test_foreign.py::test_foreign"]


def test_classify_flaky_failure_dropped_by_retry(
    repo: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    wt = _classify_env(repo, monkeypatch)
    marker = tmp_path / "ran-once"
    (wt / "tests" / "test_flaky.py").write_text(
        "from pathlib import Path\n\n"
        "def test_flaky():\n"
        f"    m = Path({str(marker)!r})\n"
        "    first = not m.exists()\n"
        "    m.write_text('x')\n"
        "    assert not first\n"
    )
    result = _classify(wt)
    assert result.flaky == ["tests/test_flaky.py::test_flaky"]
    assert result.unrelated == ["tests/test_foreign.py::test_foreign"]
    assert result.blocking == []


def test_classify_unrelated_without_ids_or_over_cap_blocks(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty = mr.classify_test_failures(
        repo, mr.CheckResult(name="test suite", ok=False, output="boom")
    )
    assert empty.blocking == [] and empty.unrelated == [] and empty.note
    monkeypatch.setattr(mr, "MAX_CLASSIFIED_FAILURES", 1)
    ids = ["tests/a.py::t1", "tests/a.py::t2"]
    over = mr.classify_test_failures(
        repo, mr.CheckResult(name="test suite", ok=False, failed_tests=ids)
    )
    assert over.blocking == ids


def test_outcome_unrelated_failures_do_not_block_and_are_summarised() -> None:
    outcome = mr.ResolverOutcome(verdict="needs-human")
    outcome.tests = mr.CheckResult(
        name="test suite", ok=False, output="1 failed", failed_tests=["t.py::x"]
    )
    assert outcome.tests_failed
    outcome.apply_classification(mr.FailureClassification(unrelated=["t.py::x"]))
    assert not outcome.tests_failed
    assert outcome.unrelated_failures == ["t.py::x"]
    text = outcome.summary()
    assert "unrelated pre-existing test failures" in text and "- t.py::x" in text

    blocked = mr.ResolverOutcome(verdict="needs-human")
    blocked.tests = outcome.tests
    blocked.apply_classification(
        mr.FailureClassification(blocking=["t.py::y"], unrelated=["t.py::x"])
    )
    assert blocked.tests_failed
    assert "blocking test failures" in blocked.summary()


# -- mechanical bug report of foreign (pre-existing) failures ------------------------


def test_auto_report_title_and_description_carry_ids_command_and_output() -> None:
    ids = [f"tests/test_x.py::t{i}" for i in range(5)]
    title = mr.foreign_failures_title("abc123", ids)
    assert title == (
        "Упавшие тесты, не относящиеся к резолверу abc123: "
        "tests/test_x.py::t0, tests/test_x.py::t1, tests/test_x.py::t2 (+2)"
    )
    body = mr.foreign_failures_description(
        "abc123",
        ids[:1],
        "python -m pytest -q tests/test_x.py::t0",
        "f" * 40,
        "boom\n" * 9999,
    )
    assert "- tests/test_x.py::t0" in body
    assert "python -m pytest -q tests/test_x.py::t0" in body
    assert "ffffffffffff" in body and "boom" in body
    assert len(body) < 5000  # the output tail is capped


def test_auto_report_split_and_dedup_helpers() -> None:
    foreign, affected = mr.split_foreign_failures(
        ["tests/a.py::t", "tests/b.py::t[1]"], {"tests/b.py"}
    )
    assert foreign == ["tests/a.py::t"] and affected == ["tests/b.py::t[1]"]
    assert mr.report_mentions_all(["x tests/a.py::t y"], ["tests/a.py::t"])
    assert not mr.report_mentions_all(["tests/a.py::t"], ["tests/a.py::t", "b::c"])
    assert not mr.report_mentions_all(["anything"], [])


def test_auto_report_touched_paths_cover_triage_and_diff(repo: Path) -> None:
    wt, report = _conflicted_repo(repo, "t-touch")
    (repo / "baseonly.py").write_text("x = 1\n")
    # A staged base-side file and an unstaged resolver edit both count.
    (wt / "other.py").write_text("y = 1\n")
    _run(wt, "add", "other.py")
    (wt / "app.py").write_text("resolved\n")
    touched = mr.resolver_touched_paths(wt, [f.path for f in report.files])
    assert {"app.py", "other.py"} <= touched
    assert "baseonly.py" not in touched


def _pipeline_outcome(wt: Path) -> mr.ResolverOutcome:
    """A real Level-2 outcome: the fixture suite's foreign failing test,
    classified by the real retry + baseline machinery."""
    tests = mr.run_test_suite(wt)
    classification = mr.classify_test_failures(wt, tests, base_ref="main")
    outcome = mr.ResolverOutcome(verdict="needs-human")
    outcome.tests = tests
    outcome.apply_classification(classification)
    return outcome


def _bugs(app: Any) -> list[Any]:
    from drcode.models import TaskKind

    return [t for t in app.manager.tasks.values() if t.kind is TaskKind.BUG]


async def test_auto_report_files_bug_with_full_details(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from drcode.tui.app import DrCodeApp
    from tests.network_mocks import event_texts

    app = DrCodeApp(repo)
    async with app.run_test() as pilot:
        await pilot.pause()
        # The worktree is created AFTER the app started: its startup
        # cleanup would remove a pre-existing orphan task worktree.
        wt = _classify_env(repo, monkeypatch)
        outcome = _pipeline_outcome(wt)
        assert outcome.unrelated_failures == ["tests/test_foreign.py::test_foreign"]
        task = app.manager.create("resolver task", "x")
        report = me.MergeReport(
            task_id=task.id,
            branch="drcode/t-cls",
            base_branch="main",
            worktree=str(wt),
            ok=True,
            conflicted=True,
            files=[me.ConflictFile(path="app.py", kind="content")],
        )
        await app._report_foreign_failures(task, wt, report, outcome)
        bugs = _bugs(app)
        assert len(bugs) == 1
        bug = bugs[0]
        assert bug.title == (
            f"Упавшие тесты, не относящиеся к резолверу {task.id}: "
            "tests/test_foreign.py::test_foreign"
        )
        text = bug.pending_input[0].text
        assert "- tests/test_foreign.py::test_foreign" in text
        assert "-m pytest -q" in text and "tests/test_foreign.py::test_foreign" in text
        assert "pre-existing" in text  # the pytest output tail (assert message)
        assert any(f"Filed bug report #{bug.id}" in t for t in event_texts(task))

        # The same failure again: a duplicate is NOT created, the event
        # links the existing open report.
        await app._report_foreign_failures(task, wt, report, outcome)
        assert len(_bugs(app)) == 1
        assert any(
            f"already covered by the open bug report #{bug.id}" in t
            for t in event_texts(task)
        )


async def test_auto_report_skips_tests_touched_by_the_resolver(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from drcode.tui.app import DrCodeApp
    from tests.network_mocks import event_texts

    app = DrCodeApp(repo)
    async with app.run_test() as pilot:
        await pilot.pause()
        wt = _classify_env(repo, monkeypatch)
        outcome = _pipeline_outcome(wt)
        task = app.manager.create("resolver task", "x")
        # The failing test's file is part of the triage set.
        report = me.MergeReport(
            task_id=task.id,
            branch="drcode/t-cls",
            base_branch="main",
            worktree=str(wt),
            ok=True,
            conflicted=True,
            files=[me.ConflictFile(path="tests/test_foreign.py", kind="content")],
        )
        await app._report_foreign_failures(task, wt, report, outcome)
        assert _bugs(app) == []
        assert any("NOT filed as a bug report" in t for t in event_texts(task))


async def test_auto_report_skips_tests_in_the_resolved_tree_diff(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from drcode.tui.app import DrCodeApp

    app = DrCodeApp(repo)
    async with app.run_test() as pilot:
        await pilot.pause()
        wt = _classify_env(repo, monkeypatch)
        outcome = _pipeline_outcome(wt)
        # The resolved tree edits the failing test's file (not in the
        # triage set): it is in the diff against our side, so NOT foreign.
        (wt / "tests" / "test_foreign.py").write_text(
            "def test_foreign():\n    assert False, 'edited'\n"
        )
        task = app.manager.create("resolver task", "x")
        report = me.MergeReport(
            task_id=task.id,
            branch="drcode/t-cls",
            base_branch="main",
            worktree=str(wt),
            ok=True,
            conflicted=True,
            files=[me.ConflictFile(path="app.py", kind="content")],
        )
        await app._report_foreign_failures(task, wt, report, outcome)
        assert _bugs(app) == []


async def test_auto_report_completed_bug_does_not_dedup(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from drcode.models import TaskKind, TaskStatus
    from drcode.tui.app import DrCodeApp

    app = DrCodeApp(repo)
    async with app.run_test() as pilot:
        await pilot.pause()
        wt = _classify_env(repo, monkeypatch)
        outcome = _pipeline_outcome(wt)
        task = app.manager.create("resolver task", "x")
        old = app.manager.create(
            "old", "tests/test_foreign.py::test_foreign fails", kind=TaskKind.BUG
        )
        old.status = TaskStatus.COMPLETED
        report = me.MergeReport(
            task_id=task.id,
            branch="drcode/t-cls",
            base_branch="main",
            worktree=str(wt),
            ok=True,
            conflicted=True,
            files=[me.ConflictFile(path="app.py", kind="content")],
        )
        await app._report_foreign_failures(task, wt, report, outcome)
        assert len(_bugs(app)) == 2
