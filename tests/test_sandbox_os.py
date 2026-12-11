"""OS-level write sandbox for run_bash children (`hard_sandbox` chain).

On a supported platform (macOS sandbox-exec / Linux Landlock) the tests
REALLY spawn children under the sandbox: a write inside the perimeter must
succeed, a write outside it must fail with the child's own EPERM. On an
unsupported platform every mechanism test skips, and the degradation tests
pin the contract that matters there: run_bash keeps working and exactly ONE
deduplicated service event per run reports the degradation.
"""

from __future__ import annotations

import asyncio
import shutil
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from drcode import sandbox_os, tools
from drcode.agent_build import AgentDeps
from drcode.task_manager import TaskManager
from drcode.tool_runtime import _run_bash_logged


def _mechanism_supported() -> bool:
    if sys.platform == "darwin":
        return shutil.which("sandbox-exec") is not None
    if sys.platform.startswith("linux"):
        return sandbox_os._landlock().available
    return False


SUPPORTED = _mechanism_supported()

skip_unsupported = pytest.mark.skipif(
    not SUPPORTED, reason="no OS write sandbox on this platform"
)


# -- plan construction ----------------------------------------------------------


class _NoLandlock:
    """A stand-in for the Landlock probe: mechanism unavailable."""

    abi = 0

    @property
    def available(self) -> bool:
        return False

    def make_preexec(self, perimeter: list[Path]) -> Callable[[], None]:
        raise AssertionError("unavailable mechanism must never be applied")


def _force_unsupported(monkeypatch: pytest.MonkeyPatch) -> None:
    """Simulate a platform with NO OS write sandbox (both backends dead)."""
    monkeypatch.setattr(sandbox_os, "sys_platform_darwin", lambda: False)
    monkeypatch.setattr(sandbox_os, "_landlock", lambda: _NoLandlock())


def test_plan_none_when_no_mechanism(monkeypatch: pytest.MonkeyPatch) -> None:
    """A platform without any mechanism plans nothing (degrade, not crash)."""
    _force_unsupported(monkeypatch)
    assert sandbox_os.plan_write_sandbox(Path("/tmp"), None) is None


@pytest.mark.skipif(
    sys.platform != "darwin" or shutil.which("sandbox-exec") is None,
    reason="seatbelt-specific",
)
def test_seatbelt_profile_denies_writes_outside_perimeter(
    tmp_path: Path,
) -> None:
    root = tmp_path / "project"
    scratch = tmp_path / "scratch"
    profile = sandbox_os._seatbelt_profile([root, scratch])
    # blanket write deny, perimeter allows, reads untouched
    assert "(deny file-write*)" in profile
    assert f'(subpath "{scratch}")' in profile
    assert "(allow default)" in profile
    assert "deny read" not in profile


def test_plan_cleanup_removes_profile(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    plan = sandbox_os.plan_write_sandbox(root, None)
    if plan is None:
        pytest.skip("no OS write sandbox on this platform")
    assert plan.profile_path is not None
    profile = plan.profile_path
    assert profile.exists()
    plan.cleanup()
    assert not profile.exists()
    plan.cleanup()  # idempotent


# -- real children under the sandbox ----------------------------------------------


@skip_unsupported
def test_child_write_inside_perimeter_allowed(
    project_root: Path, tmp_path: Path
) -> None:
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    plan = sandbox_os.plan_write_sandbox(project_root, scratch)
    assert plan is not None
    out = asyncio.run(
        tools.run_bash(
            project_root,
            "echo inside > inside.txt && cat inside.txt",
            extra_writable=scratch,
            sandbox_plan=plan,
        )
    )
    assert "exit=0" in out, out
    assert "inside" in out
    assert (project_root / "inside.txt").read_text().strip() == "inside"
    plan.cleanup()


@skip_unsupported
def test_child_write_outside_perimeter_denied(
    project_root: Path, tmp_path: Path
) -> None:
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    outside = tmp_path / "outside.txt"
    plan = sandbox_os.plan_write_sandbox(project_root, scratch)
    assert plan is not None
    out = asyncio.run(
        tools.run_bash(
            project_root,
            f"(echo escape > {outside}); echo rc=$?",
            extra_writable=scratch,
            sandbox_plan=plan,
        )
    )
    plan.cleanup()
    # the child's OWN EPERM, surfaced verbatim — never interpreted
    assert "rc=1" in out, out
    assert "Operation not permitted" in out or "Permission denied" in out, out
    assert not outside.exists()


@skip_unsupported
def test_child_python_write_outside_denied_interpreter(
    project_root: Path, tmp_path: Path
) -> None:
    """The hole argv analysis cannot close: arbitrary interpreter code."""
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    outside = tmp_path / "outside-py.txt"
    plan = sandbox_os.plan_write_sandbox(project_root, scratch)
    assert plan is not None
    code = f"open({str(outside)!r}, 'w')"
    out = asyncio.run(
        tools.run_bash(
            project_root,
            f"{sys.executable} -c {code!r} 2>&1; echo rc=$?",
            extra_writable=scratch,
            sandbox_plan=plan,
        )
    )
    plan.cleanup()
    assert "rc=1" in out, out
    assert "Permission" in out or "permitted" in out, out
    assert not outside.exists()


@skip_unsupported
def test_child_writes_to_scratch_allowed(project_root: Path, tmp_path: Path) -> None:
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    plan = sandbox_os.plan_write_sandbox(project_root, scratch)
    assert plan is not None
    out = asyncio.run(
        tools.run_bash(
            project_root,
            f"echo scratchy > {scratch / 's.txt'} && cat {scratch / 's.txt'}",
            extra_writable=scratch,
            sandbox_plan=plan,
        )
    )
    plan.cleanup()
    assert "exit=0" in out, out
    assert (scratch / "s.txt").read_text().strip() == "scratchy"


@skip_unsupported
def test_child_reads_outside_perimeter_allowed(
    project_root: Path, tmp_path: Path
) -> None:
    """Reads are deliberately NOT restricted (module docstring)."""
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    readable = tmp_path / "readable.txt"
    readable.write_text("public\n")
    plan = sandbox_os.plan_write_sandbox(project_root, scratch)
    assert plan is not None
    out = asyncio.run(
        tools.run_bash(
            project_root,
            f"cat {readable}",
            extra_writable=scratch,
            sandbox_plan=plan,
        )
    )
    plan.cleanup()
    assert "exit=0" in out, out
    assert "public" in out


def test_sandbox_unavailable_reason_matches_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When no plan can be built, the degradation reason explains why."""
    _force_unsupported(monkeypatch)
    reason = sandbox_os.sandbox_unavailable_reason()
    assert reason is not None
    assert sandbox_os.plan_write_sandbox(Path("/tmp"), None) is None


# -- degradation: one deduplicated service event per run ---------------------------


def _hard_sandbox_deps(project_root: Path, manager: TaskManager) -> AgentDeps:
    task = manager.create("hard-sandbox-os", "check degradation")
    return AgentDeps(
        root=project_root,
        manager=manager,
        task_id=task.id,
        scratch=tools.scratch_dir(task.id),
        hard_sandbox=True,
    )


def test_degradation_logs_one_event_and_run_bash_still_works(
    project_root: Path, manager: TaskManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No mechanism → static guard only, run survives, ONE event per run."""
    from tests.network_mocks import event_texts

    monkeypatch.setattr(sandbox_os, "plan_write_sandbox", lambda **kw: None)
    deps = _hard_sandbox_deps(project_root, manager)

    out = asyncio.run(_run_bash_logged(deps, project_root, "echo degraded-ok"))
    assert "exit=0" in out, out
    assert "degraded-ok" in out

    events = [t for t in event_texts(manager.get(deps.task_id)) if "sandbox" in t]
    assert len(events) == 1
    assert "WITHOUT the OS-level" in events[0]

    # a second run_bash call in the same run does NOT repeat the event
    asyncio.run(_run_bash_logged(deps, project_root, "echo again"))
    events = [t for t in event_texts(manager.get(deps.task_id)) if "sandbox" in t]
    assert len(events) == 1


def test_no_degradation_event_when_sandbox_applies(
    project_root: Path, manager: TaskManager
) -> None:
    """A working mechanism must not log the degradation event."""
    from tests.network_mocks import event_texts

    if not SUPPORTED:
        pytest.skip("no OS write sandbox on this platform")
    deps = _hard_sandbox_deps(project_root, manager)

    out = asyncio.run(_run_bash_logged(deps, project_root, "echo sandboxed-ok"))
    assert "exit=0" in out, out
    events = [
        t for t in event_texts(manager.get(deps.task_id)) if "WITHOUT the OS-level" in t
    ]
    assert events == []
