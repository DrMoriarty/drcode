"""Tests for the custom team workflow: `.drcode/workflow.py` hooks
(subprocess JSON contract), `.drcode/git-workflow.md` prompt rules, the
external-review state machine (reject loop, accept, fail-closed), the
review-rejection loop protection and the retention exception for tasks
awaiting an async review. Git operations are mocked; the hook scripts
themselves run as real subprocesses; the model layer is stubbed (no
network anywhere) — same style as tests/network_mocks.py."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from drcode import agent_model, tools
from drcode.agent import all_user_prompts
from drcode.core.state import CoreState
from drcode.models import TaskKind, TaskStatus, VerificationStatus
from drcode.prompts import (
    GIT_WORKFLOW_HEADER,
    ROLE_INSTRUCTIONS_HEADER,
    load_system_prompt,
    load_tester_prompt,
)
from drcode.task_manager import TaskManager
from drcode.task_mentions import WORKFLOW_HEADING
from drcode.tui.app import DrCodeApp
from drcode.workflow import (
    CODER_INSTRUCTIONS_EXAMPLE_CONTENT,
    CODER_INSTRUCTIONS_FILE,
    GIT_WORKFLOW_EXAMPLE_FILE,
    HOOK_NAMES,
    HOOK_TIMEOUT,
    MAX_REVIEW_REJECTIONS,
    RESEARCHER_INSTRUCTIONS_EXAMPLE_CONTENT,
    TESTER_INSTRUCTIONS_EXAMPLE_CONTENT,
    WORKFLOW_EXAMPLE_FILE,
    WorkflowHooks,
    describe_project_workflow,
    ensure_workflow_examples,
    load_git_workflow,
    load_hooks,
    load_role_instructions,
)
from tests.network_mocks import (
    ScriptedState,
    event_texts,
    text_response,
    tool_response,
    wait_until,
)

# -- shared fixtures (mirroring tests/test_network_app.py) --------------------------


@pytest.fixture
def configured_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """A configured (but never contacted) model endpoint."""
    monkeypatch.setenv("DRCODE_MODEL", "mock-model")
    monkeypatch.setenv("DRCODE_API_KEY", "mock-key")
    monkeypatch.setenv("DRCODE_BASE_URL", "http://127.0.0.1:1/v1")


@pytest.fixture
def scripted(monkeypatch: pytest.MonkeyPatch) -> ScriptedState:
    """Every agent drcode builds is a FunctionModel consuming `steps`."""
    state = ScriptedState()
    monkeypatch.setattr(
        agent_model, "build_model", lambda cfg, announce_wait=None: state.model()
    )
    return state


# -- hook script sources (the documented format: plain hook functions; the
# runner's bootstrap does the stdin/stdout dispatch) ------------------------------

REVIEW_ACCEPT_SCRIPT = """
def on_review(task):
    return {"verdict": "accept"}
"""

PASSED_HOOK_SCRIPT = """
def on_tester_passed(task):
    return {"text": "installed with uv tool install"}
"""

PASSED_HOOK_CRASH_SCRIPT = """
def on_tester_passed(task):
    raise RuntimeError("uv install exploded")
"""

REVIEW_ACCEPT_AND_PASSED_SCRIPT = """
def on_review(task):
    return {"verdict": "accept"}

def on_tester_passed(task):
    return {"text": "installed with uv tool install"}

def on_accepted(task):
    return {"text": "merged the PR"}
"""

ECHO_SCRIPT = """
def on_task_start(task):
    return {"seen": task}
"""

REVIEW_DISPATCH_SCRIPT = """
def on_review(task):
    return {"verdict": "accept"}

def on_accepted(task):
    return {"text": "merged the PR"}
"""


def make_script(root: Path, source: str) -> Path:
    drcode = root / ".drcode"
    drcode.mkdir(parents=True, exist_ok=True)
    script = drcode / "workflow.py"
    script.write_text(source)
    return script


def make_hooks(project_root: Path) -> WorkflowHooks:
    hooks = load_hooks(project_root)
    assert hooks is not None
    return hooks


# -- hook discovery / loading ---------------------------------------------------------


def test_load_hooks_none_without_file(project_root: Path) -> None:
    assert load_hooks(project_root) is None
    assert describe_project_workflow(project_root) == "default"


# -- example scaffolding --------------------------------------------------------------


def test_examples_scaffolded_on_manager_init(project_root: Path) -> None:
    TaskManager(project_root)
    workflow_ex = project_root / ".drcode" / WORKFLOW_EXAMPLE_FILE
    git_ex = project_root / ".drcode" / GIT_WORKFLOW_EXAMPLE_FILE
    assert workflow_ex.is_file()
    assert git_ex.is_file()
    # The templates document activation (rename) and mention every hook.
    text = workflow_ex.read_text(encoding="utf-8")
    for hook in (
        "on_task_start",
        "on_development_done",
        "on_tester_passed",
        "on_review",
        "on_accepted",
        "on_research_accepted",
    ):
        assert hook in text
    assert "workflow.py" in text
    assert "git-workflow.md" in git_ex.read_text(encoding="utf-8")
    # The per-role instruction templates are scaffolded too, one per role.
    instructions = project_root / ".drcode" / "instructions"
    for content in (
        CODER_INSTRUCTIONS_EXAMPLE_CONTENT,
        RESEARCHER_INSTRUCTIONS_EXAMPLE_CONTENT,
        TESTER_INSTRUCTIONS_EXAMPLE_CONTENT,
    ):
        assert "ACTIVATION" in content
    assert (instructions / "coder.md.example").is_file()
    assert (instructions / "researcher.md.example").is_file()
    assert (instructions / "tester.md.example").is_file()


def test_examples_not_overwritten(project_root: Path) -> None:
    drcode = project_root / ".drcode"
    drcode.mkdir(parents=True, exist_ok=True)
    workflow_ex = drcode / WORKFLOW_EXAMPLE_FILE
    git_ex = drcode / GIT_WORKFLOW_EXAMPLE_FILE
    instructions_dir = drcode / "instructions"
    instructions_dir.mkdir(parents=True, exist_ok=True)
    coder_ex = instructions_dir / "coder.md.example"
    workflow_ex.write_text("# my edits\n")
    git_ex.write_text("my rules\n")
    coder_ex.write_text("my coder prefs\n")
    TaskManager(project_root)
    ensure_workflow_examples(project_root)  # direct repeat: still untouched
    assert workflow_ex.read_text(encoding="utf-8") == "# my edits\n"
    assert git_ex.read_text(encoding="utf-8") == "my rules\n"
    assert coder_ex.read_text(encoding="utf-8") == "my coder prefs\n"


def test_examples_do_not_activate_workflow(project_root: Path) -> None:
    ensure_workflow_examples(project_root)
    assert load_hooks(project_root) is None
    assert load_git_workflow(project_root) is None
    assert load_role_instructions(project_root, CODER_INSTRUCTIONS_FILE) is None
    assert describe_project_workflow(project_root) == "default"


# -- the activated example: task isolation + degenerate auto-merge --------------------


def _read_example(project_root: Path) -> str:
    ensure_workflow_examples(project_root)
    return (project_root / ".drcode" / WORKFLOW_EXAMPLE_FILE).read_text(
        encoding="utf-8"
    )


def _activated_example(project_root: Path) -> str:
    """The example as the user gets it by uncommenting the hooks: every
    commented line of the template is exactly a `# ` prefix over real
    code, so stripping the prefix from all of them is the uncomment."""
    source = _read_example(project_root)
    return "\n".join(line.removeprefix("# ") for line in source.splitlines()) + "\n"


def _git_ok(*args: str, cwd: Path) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def _git_out(*args: str, cwd: Path) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout


def test_example_as_shipped_is_valid_and_hookless(project_root: Path) -> None:
    source = _read_example(project_root)
    # No syntax rot in the shipped template itself...
    compile(source, "workflow.py.example", "exec")
    # ...and renaming it without editing defines no hooks (default behaviour).
    make_script(project_root, source)
    hooks = make_hooks(project_root)
    assert hooks.defined_hooks() == []


async def test_uncommented_example_merges_passed_tasks(
    project_root: Path, manager: TaskManager
) -> None:
    """The user flow the template promises: task isolation on, the example
    copied over workflow.py, the degenerate hooks uncommented — a passed
    task's branch `drcode/<id>` is merged into the checkout without any
    external review, and research tasks merge their docs branch too."""
    activated = _activated_example(project_root)
    compile(activated, "workflow.py", "exec")
    # A real repo shaped like a worktree-isolated project: main at the
    # base commit, the task branches one commit ahead of it.
    (project_root / "base.txt").write_text("base\n")
    _git_ok("init", "-q", "-b", "main", cwd=project_root)
    _git_ok("config", "user.email", "test@example.com", cwd=project_root)
    _git_ok("config", "user.name", "Test", cwd=project_root)
    _git_ok("add", "base.txt", cwd=project_root)
    _git_ok("commit", "-m", "base", cwd=project_root)
    _git_ok("checkout", "-q", "-b", "drcode/t1", cwd=project_root)
    (project_root / "feature.txt").write_text("feature\n")
    _git_ok("add", "feature.txt", cwd=project_root)
    _git_ok("commit", "-m", "feature", cwd=project_root)
    _git_ok("checkout", "-q", "main", cwd=project_root)
    # The activated script (untracked, like a user who has not committed
    # it yet) must not block anything.
    make_script(project_root, activated)
    hooks = make_hooks(project_root)
    assert set(hooks.defined_hooks()) == set(HOOK_NAMES)
    task = manager.create("t", "")
    worktree = {
        "path": str(project_root / ".drcode" / "worktrees" / "t1"),
        "branch": "drcode/t1",
    }
    review = await hooks.call("on_review", task, cwd=project_root, worktree=worktree)
    assert review.ok and review.output == {"verdict": "accept"}
    merged = await hooks.call("on_accepted", task, cwd=project_root, worktree=worktree)
    assert merged.ok, merged.error
    assert "merged drcode/t1" in merged.output["text"]
    assert (project_root / "feature.txt").read_text(encoding="utf-8") == "feature\n"
    # Research tasks: same degenerate accept for the docs branch.
    _git_ok("checkout", "-q", "-b", "drcode/r1", cwd=project_root)
    (project_root / "docs.md").write_text("docs\n")
    _git_ok("add", "docs.md", cwd=project_root)
    _git_ok("commit", "-m", "docs", cwd=project_root)
    _git_ok("checkout", "-q", "main", cwd=project_root)
    research = await hooks.call(
        "on_research_accepted",
        task,
        cwd=project_root,
        worktree={
            "path": str(project_root / ".drcode" / "worktrees" / "r1"),
            "branch": "drcode/r1",
        },
        extra={"project": {"path": str(project_root), "base_branch": "main"}},
    )
    assert research.ok, research.error
    assert "merged drcode/r1" in research.output["text"]
    assert (project_root / "docs.md").read_text(encoding="utf-8") == "docs\n"


async def test_uncommented_example_leaves_dirty_checkout_alone(
    project_root: Path, manager: TaskManager
) -> None:
    """The degenerate merge never fights the user's uncommitted work: a
    checkout with modified tracked files gets the manual-merge hint (and
    the branch stays for `git merge`), not a forced merge."""
    activated = _activated_example(project_root)
    (project_root / "base.txt").write_text("base\n")
    _git_ok("init", "-q", "-b", "main", cwd=project_root)
    _git_ok("config", "user.email", "test@example.com", cwd=project_root)
    _git_ok("config", "user.name", "Test", cwd=project_root)
    _git_ok("add", "base.txt", cwd=project_root)
    _git_ok("commit", "-m", "base", cwd=project_root)
    _git_ok("checkout", "-q", "-b", "drcode/t1", cwd=project_root)
    (project_root / "feature.txt").write_text("feature\n")
    _git_ok("add", "feature.txt", cwd=project_root)
    _git_ok("commit", "-m", "feature", cwd=project_root)
    _git_ok("checkout", "-q", "main", cwd=project_root)
    make_script(project_root, activated)
    hooks = make_hooks(project_root)
    task = manager.create("t", "")
    (project_root / "base.txt").write_text("local edit\n")  # dirty tracked file
    merged = await hooks.call(
        "on_accepted",
        task,
        cwd=project_root,
        worktree={
            "path": str(project_root / ".drcode" / "worktrees" / "t1"),
            "branch": "drcode/t1",
        },
    )
    assert merged.ok, merged.error
    assert "NOT merged" in merged.output["text"]
    assert "git merge drcode/t1" in merged.output["text"]
    assert not (project_root / "feature.txt").exists()


async def test_identical_tracked_changes_cleared_before_merge(
    project_root: Path, manager: TaskManager
) -> None:
    """Tracked modifications byte-identical to the merge target's
    versions do not block the hook-merge (the #a6552566 cascade: a
    fallback left edits identical to the task branches' versions in the
    main checkout, and every later accept refused with "the checkout has
    uncommitted changes"). Dropping them loses nothing — the bytes live
    on the branch — so the hook clears them and merges, like the TUI's
    ff-merge path already does for untracked copies."""
    activated = _activated_example(project_root)
    (project_root / "base.txt").write_text("base\n")
    _git_ok("init", "-q", "-b", "main", cwd=project_root)
    _git_ok("config", "user.email", "test@example.com", cwd=project_root)
    _git_ok("config", "user.name", "Test", cwd=project_root)
    _git_ok("add", "base.txt", cwd=project_root)
    _git_ok("commit", "-m", "base", cwd=project_root)
    _git_ok("checkout", "-q", "-b", "drcode/t1", cwd=project_root)
    (project_root / "base.txt").write_text("t1 version\n")
    _git_ok("add", "base.txt", cwd=project_root)
    _git_ok("commit", "-m", "t1", cwd=project_root)
    _git_ok("checkout", "-q", "main", cwd=project_root)
    # The uncommitted dirt: byte-identical to the branch version.
    (project_root / "base.txt").write_text("t1 version\n")
    make_script(project_root, activated)
    hooks = make_hooks(project_root)
    task = manager.create("t", "")
    merged = await hooks.call(
        "on_accepted",
        task,
        cwd=project_root,
        worktree={
            "path": str(project_root / ".drcode" / "worktrees" / "t1"),
            "branch": "drcode/t1",
        },
    )
    assert merged.ok, merged.error
    assert "merged drcode/t1" in merged.output["text"]
    assert "identical to the branch version" in merged.output["text"]
    assert (project_root / "base.txt").read_text(encoding="utf-8") == "t1 version\n"
    assert _git_out("status", "--porcelain", "-uno", cwd=project_root) == ""


async def test_differing_tracked_changes_still_refuse_and_survive(
    project_root: Path, manager: TaskManager
) -> None:
    """Foreign uncommitted work is never touched: with at least one dirty
    tracked file whose content DIFFERS from the branch version, the
    hook-merge still refuses — and the identical-to-branch file keeps its
    modification too (no partial repair)."""
    activated = _activated_example(project_root)
    (project_root / "base.txt").write_text("base\n")
    _git_ok("init", "-q", "-b", "main", cwd=project_root)
    _git_ok("config", "user.email", "test@example.com", cwd=project_root)
    _git_ok("config", "user.name", "Test", cwd=project_root)
    _git_ok("add", "base.txt", cwd=project_root)
    _git_ok("commit", "-m", "base", cwd=project_root)
    _git_ok("checkout", "-q", "-b", "drcode/t1", cwd=project_root)
    (project_root / "base.txt").write_text("t1 version\n")
    (project_root / "feature.txt").write_text("feature\n")
    _git_ok("add", "base.txt", "feature.txt", cwd=project_root)
    _git_ok("commit", "-m", "t1", cwd=project_root)
    _git_ok("checkout", "-q", "main", cwd=project_root)
    (project_root / "base.txt").write_text("t1 version\n")  # identical — repairable
    (project_root / "other.txt").write_text("base\n")
    _git_ok("add", "other.txt", cwd=project_root)
    _git_ok("commit", "-m", "other", cwd=project_root)
    (project_root / "other.txt").write_text("local edit\n")  # differs — refuse
    make_script(project_root, activated)
    hooks = make_hooks(project_root)
    task = manager.create("t", "")
    merged = await hooks.call(
        "on_accepted",
        task,
        cwd=project_root,
        worktree={
            "path": str(project_root / ".drcode" / "worktrees" / "t1"),
            "branch": "drcode/t1",
        },
    )
    assert merged.ok, merged.error
    assert "NOT merged" in merged.output["text"]
    assert "git merge drcode/t1" in merged.output["text"]
    assert "other.txt" in merged.output["text"]
    # Nothing was touched: both modifications survive, no merge happened.
    assert (project_root / "base.txt").read_text(encoding="utf-8") == "t1 version\n"
    assert (project_root / "other.txt").read_text(encoding="utf-8") == "local edit\n"
    assert not (project_root / "feature.txt").exists()
    status = _git_out("status", "--porcelain", "-uno", cwd=project_root)
    assert "base.txt" in status and "other.txt" in status


async def test_failed_example_merge_aborts_conflict(
    project_root: Path, manager: TaskManager
) -> None:
    """A conflicted hook-merge must not leave the shared checkout
    half-merged: the template aborts it before reporting FAILED, so the
    NEXT task's hook-merge does not cascade into "NOT merged — the
    checkout has uncommitted changes" (the #1bfd3666 cascade)."""
    activated = _activated_example(project_root)
    (project_root / "base.txt").write_text("base\n")
    _git_ok("init", "-q", "-b", "main", cwd=project_root)
    _git_ok("config", "user.email", "test@example.com", cwd=project_root)
    _git_ok("config", "user.name", "Test", cwd=project_root)
    _git_ok("add", "base.txt", cwd=project_root)
    _git_ok("commit", "-m", "base", cwd=project_root)
    # t1 rewrites base.txt on its branch; main rewrites it too — merging
    # t1 into main conflicts.
    _git_ok("checkout", "-q", "-b", "drcode/t1", cwd=project_root)
    (project_root / "base.txt").write_text("t1 version\n")
    _git_ok("add", "base.txt", cwd=project_root)
    _git_ok("commit", "-m", "t1", cwd=project_root)
    _git_ok("checkout", "-q", "main", cwd=project_root)
    (project_root / "base.txt").write_text("main version\n")
    _git_ok("add", "base.txt", cwd=project_root)
    _git_ok("commit", "-m", "main change", cwd=project_root)
    # t2 branches from main's new HEAD and adds a disjoint file — a clean
    # merge once the conflicted t1 attempt is out of the way.
    _git_ok("checkout", "-q", "-b", "drcode/t2", cwd=project_root)
    (project_root / "other.txt").write_text("other\n")
    _git_ok("add", "other.txt", cwd=project_root)
    _git_ok("commit", "-m", "t2", cwd=project_root)
    _git_ok("checkout", "-q", "main", cwd=project_root)
    make_script(project_root, activated)
    hooks = make_hooks(project_root)

    def worktree(branch: str) -> dict[str, str]:
        return {
            "path": str(project_root / ".drcode" / "worktrees" / branch),
            "branch": branch,
        }

    task1 = manager.create("t1", "")
    conflicted = await hooks.call(
        "on_accepted", task1, cwd=project_root, worktree=worktree("drcode/t1")
    )
    assert conflicted.ok, conflicted.error
    text = conflicted.output["text"]
    assert "FAILED" in text  # the marker the unmerged-work tracking stamps on
    assert "aborted" in text
    # The checkout is back to a clean pre-merge state — no half-done merge.
    assert _git_out("status", "--porcelain", "-uno", cwd=project_root) == ""
    assert (project_root / "base.txt").read_text(encoding="utf-8") == "main version\n"
    # The next hook-merge proceeds normally instead of cascading.
    task2 = manager.create("t2", "")
    merged = await hooks.call(
        "on_accepted", task2, cwd=project_root, worktree=worktree("drcode/t2")
    )
    assert merged.ok, merged.error
    assert "merged drcode/t2" in merged.output["text"]
    assert "NOT merged" not in merged.output["text"]


def _isolated_repo(project_root: Path) -> None:
    """A repo shaped like a worktree-isolated project: main at the base
    commit plus a REAL worktree for task t1 (the engine path needs it)."""
    (project_root / "base.txt").write_text("base\n")
    _git_ok("init", "-q", "-b", "main", cwd=project_root)
    _git_ok("config", "user.email", "test@example.com", cwd=project_root)
    _git_ok("config", "user.name", "Test", cwd=project_root)
    _git_ok("add", "base.txt", cwd=project_root)
    _git_ok("commit", "-m", "base", cwd=project_root)
    _git_ok(
        "worktree",
        "add",
        "-b",
        "drcode/t1",
        str(project_root / ".drcode" / "worktrees" / "t1"),
        cwd=project_root,
    )


async def test_conflicted_hook_merge_parks_in_task_worktree(
    project_root: Path, manager: TaskManager
) -> None:
    """A conflicted hook-merge never touches the user's checkout when the
    task's worktree exists: the merge is REVERSED into the worktree
    (drcode.merge_engine), a triage report is persisted there, and after
    the resolution the hook-merge fast-forwards the checkout."""
    activated = _activated_example(project_root)
    _isolated_repo(project_root)
    wt = project_root / ".drcode" / "worktrees" / "t1"
    (wt / "base.txt").write_text("t1 version\n")
    _git_ok("add", "base.txt", cwd=wt)
    _git_ok("commit", "-m", "t1", cwd=wt)
    (project_root / "base.txt").write_text("main version\n")
    _git_ok("commit", "-qam", "main change", cwd=project_root)
    make_script(project_root, activated)
    hooks = make_hooks(project_root)
    task = manager.create("t1", "")
    worktree = {"path": str(wt), "branch": "drcode/t1"}

    conflicted = await hooks.call("on_accepted", task, cwd=wt, worktree=worktree)
    assert conflicted.ok, conflicted.error
    text = conflicted.output["text"]
    # The markers the unmerged-work tracking stamps on ("FAILED"), plus
    # the context a human needs (where, what, how to conclude).
    assert "FAILED" in text and "CONFLICT" in text
    assert str(wt) in text and "--ff-only" in text
    # The checkout is clean and untouched — the conflict lives in the
    # task's worktree instead.
    assert _git_out("status", "--porcelain", "-uno", cwd=project_root) == ""
    assert (project_root / "base.txt").read_text(encoding="utf-8") == "main version\n"
    assert "<<<<<<<" in (wt / "base.txt").read_text(encoding="utf-8")
    # The triage report is persisted under the task's real id.
    assert (project_root / ".drcode" / "merge_reports" / f"{task.id}.json").is_file()

    # Resolve in the worktree (as a human or the future agent resolver
    # would), conclude the merge, re-run the hook: now a fast-forward.
    (wt / "base.txt").write_text("resolved version\n")
    _git_ok("add", "base.txt", cwd=wt)
    from drcode import merge_engine

    merge_engine.rerere_record(wt)
    ok, _ = merge_engine.finish(wt)
    assert ok
    accepted = await hooks.call("on_accepted", task, cwd=wt, worktree=worktree)
    assert accepted.ok, accepted.error
    assert "merged drcode/t1" in accepted.output["text"]
    assert (project_root / "base.txt").read_text(
        encoding="utf-8"
    ) == "resolved version\n"
    assert _git_out("status", "--porcelain", "-uno", cwd=project_root) == ""


async def test_clean_hook_merge_via_worktree_fast_forwards(
    project_root: Path, manager: TaskManager
) -> None:
    """No conflict: the reversed merge still lands in the checkout, as a
    fast-forward (the worktree merge committed the task's branch on top
    of the base)."""
    activated = _activated_example(project_root)
    _isolated_repo(project_root)
    wt = project_root / ".drcode" / "worktrees" / "t1"
    (project_root / "other.txt").write_text("main side\n")
    _git_ok("add", "other.txt", cwd=project_root)
    _git_ok("commit", "-m", "main work", cwd=project_root)
    (wt / "feature.txt").write_text("feature\n")
    _git_ok("add", "feature.txt", cwd=wt)
    _git_ok("commit", "-m", "feature", cwd=wt)
    make_script(project_root, activated)
    hooks = make_hooks(project_root)
    task = manager.create("t1", "")

    merged = await hooks.call(
        "on_accepted",
        task,
        cwd=wt,
        worktree={"path": str(wt), "branch": "drcode/t1"},
    )
    assert merged.ok, merged.error
    assert "merged drcode/t1" in merged.output["text"]
    assert (project_root / "feature.txt").read_text(encoding="utf-8") == "feature\n"
    assert (project_root / "other.txt").read_text(encoding="utf-8") == "main side\n"


async def test_dirty_task_worktree_hook_merge_reports_not_merged(
    project_root: Path, manager: TaskManager
) -> None:
    """The engine refuses to reverse-merge into a worktree with uncommitted
    TRACKED changes: reported as NOT merged, checkout untouched."""
    activated = _activated_example(project_root)
    _isolated_repo(project_root)
    wt = project_root / ".drcode" / "worktrees" / "t1"
    (project_root / "base.txt").write_text("main version\n")
    _git_ok("commit", "-qam", "main change", cwd=project_root)
    (project_root / "other.txt").write_text("main side\n")
    _git_ok("add", "other.txt", cwd=project_root)
    _git_ok("commit", "-m", "main work", cwd=project_root)
    (wt / "base.txt").write_text("uncommitted task scratch\n")
    make_script(project_root, activated)
    hooks = make_hooks(project_root)
    task = manager.create("t1", "")

    refused = await hooks.call(
        "on_accepted",
        task,
        cwd=wt,
        worktree={"path": str(wt), "branch": "drcode/t1"},
    )
    assert refused.ok, refused.error
    text = refused.output["text"]
    assert "NOT merged" in text
    assert _git_out("status", "--porcelain", "-uno", cwd=project_root) == ""
    assert not (project_root / "feature.txt").exists()


def test_describe_lists_defined_hooks(project_root: Path) -> None:
    make_script(project_root, "def on_review(task):\n    return None\n")
    hooks = make_hooks(project_root)
    assert hooks.has("on_review")
    assert not hooks.has("on_task_start")
    assert hooks.defined_hooks() == ["on_review"]
    assert "on_review" in describe_project_workflow(project_root)


def test_broken_script_yields_no_hooks(project_root: Path) -> None:
    make_script(project_root, "def broken(:\n")
    hooks = make_hooks(project_root)
    assert not hooks.has("on_review")
    assert hooks.load_error
    assert "unparseable" in describe_project_workflow(project_root)


def test_git_workflow_rules_loading(project_root: Path) -> None:
    assert load_git_workflow(project_root) is None
    drcode = project_root / ".drcode"
    drcode.mkdir()
    (drcode / "git-workflow.md").write_text("  \nBranch per task. \n")
    assert load_git_workflow(project_root) == "Branch per task."
    assert load_git_workflow(None) is None


# -- subprocess hook contract ---------------------------------------------------------


async def test_hook_roundtrip_accept(project_root: Path, manager: TaskManager) -> None:
    make_script(project_root, REVIEW_ACCEPT_SCRIPT)
    hooks = make_hooks(project_root)
    task = manager.create("Add logging", "add logging everywhere")
    result = await hooks.call("on_review", task)
    assert result.ok
    assert result.output == {"verdict": "accept"}


async def test_hook_receives_task_and_git_payload(
    project_root: Path, manager: TaskManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fake_run_bash(
        root: Path, command: str, timeout: float | None = None
    ) -> str:
        if "abbrev-ref" in command:
            return "exit=0\nfeature/login"
        return "exit=0\n M src/x.py\n"

    monkeypatch.setattr(tools, "run_bash", fake_run_bash)
    make_script(project_root, ECHO_SCRIPT)
    hooks = make_hooks(project_root)
    task = manager.create("Fix crash", "it crashes", kind=TaskKind.BUG)
    task.github_issue = 42
    result = await hooks.call("on_task_start", task)
    assert result.ok
    seen = result.output["seen"]
    assert seen["hook"] == "on_task_start"
    assert seen["task"]["id"] == task.id
    assert seen["task"]["title"] == "Fix crash"
    assert seen["task"]["kind"] == "bug"
    assert seen["task"]["github_issue"] == 42
    assert seen["git"] == {"branch": "feature/login", "dirty": True}


async def test_hook_crash_is_error(project_root: Path, manager: TaskManager) -> None:
    make_script(
        project_root,
        "raise RuntimeError('boom')\n\ndef on_review(task):\n    return {'verdict': 'accept'}\n",
    )
    hooks = make_hooks(project_root)
    result = await hooks.call("on_review", manager.create("t", ""))
    assert not result.ok
    assert "boom" in result.error


async def test_hook_unserializable_result_is_error(
    project_root: Path, manager: TaskManager
) -> None:
    make_script(project_root, "def on_review(task):\n    return object()\n")
    hooks = make_hooks(project_root)
    result = await hooks.call("on_review", manager.create("t", ""))
    assert not result.ok


async def test_hook_non_object_json_is_error(
    project_root: Path, manager: TaskManager
) -> None:
    make_script(project_root, "def on_review(task):\n    return [1]\n")
    hooks = make_hooks(project_root)
    result = await hooks.call("on_review", manager.create("t", ""))
    assert not result.ok
    assert "object" in result.error


async def test_hook_timeout_kills_script(
    project_root: Path, manager: TaskManager
) -> None:
    make_script(project_root, "import time\ndef on_review(task):\n    time.sleep(30)\n")
    hooks = make_hooks(project_root)
    result = await hooks.call("on_review", manager.create("t", ""), timeout=0.5)
    assert not result.ok
    assert "timed out" in result.error


async def test_hook_undefined_is_error(
    project_root: Path, manager: TaskManager
) -> None:
    make_script(project_root, REVIEW_ACCEPT_SCRIPT)
    hooks = make_hooks(project_root)
    result = await hooks.call("on_accepted", manager.create("t", ""))
    assert not result.ok
    assert "not defined" in result.error


def test_hook_timeout_constant_is_bounded() -> None:
    # A hook call blocks the pipeline (sync review) — it must never hang
    # forever, even though CI waits are legitimate.
    assert 0 < HOOK_TIMEOUT <= 3600


# -- frozen bundle: hooks via the binary's hidden --run-hook flag --------------------


@pytest.mark.skipif(sys.platform == "win32", reason="exec stub needs a POSIX shebang")
async def test_hook_frozen_binary_uses_run_hook_flag(
    project_root: Path,
    manager: TaskManager,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Regression (bibisco-ng #a0a55d3d): in a frozen bundle sys.executable
    is the drcode binary, which ignores `-c <bootstrap>` and used to boot a
    second TUI in the hook's cwd — the hook then hung until HOOK_TIMEOUT and
    on_review failed closed forever. The frozen path must spawn
    `<binary> --run-hook <script>` and the call must succeed through a
    binary that understands ONLY that flag."""
    stub = tmp_path / "drcode-binary"
    stub.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "if '--run-hook' in sys.argv:\n"
        "    from drcode.hook_runner import run\n"
        "    raise SystemExit(run())\n"
        "# without the flag the frozen binary used to start the TUI here\n"
        "sys.exit(3)\n",
        encoding="utf-8",
    )
    stub.chmod(0o755)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(stub))
    make_script(project_root, REVIEW_ACCEPT_SCRIPT)
    hooks = make_hooks(project_root)
    result = await hooks.call("on_review", manager.create("t", ""))
    assert result.ok, result.error
    assert result.output == {"verdict": "accept"}


def test_run_hook_cli_flag_processes_payload(
    project_root: Path, tmp_path: Path
) -> None:
    """`<python> -m drcode --run-hook <script>` (the frozen spawn path via
    main()) reads the JSON payload from stdin and prints the hook result."""
    script = make_script(project_root, ECHO_SCRIPT)
    payload = json.dumps(
        {"hook": "on_task_start", "task": {"id": "x", "title": "t"}, "git": {}}
    )
    proc = subprocess.run(
        [sys.executable, "-m", "drcode", "--run-hook", str(script)],
        check=False,
        input=payload,
        capture_output=True,
        text=True,
        cwd=tmp_path,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    output = json.loads(proc.stdout)
    assert output["seen"]["hook"] == "on_task_start"


def test_run_hook_flag_is_hidden_from_help(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["drcode", "--help"])
    monkeypatch.setattr("drcode._install_stderr_filter", lambda: None)
    from drcode import main as drcode_main

    drcode_main()
    assert "--run-hook" not in capsys.readouterr().out


# -- prompts: git-workflow rules -------------------------------------------------------


def test_system_prompt_default_has_never_commit(project_root: Path) -> None:
    prompt = load_system_prompt(TaskKind.FEATURE, project_root=project_root)
    assert "Never commit to" in prompt
    assert GIT_WORKFLOW_HEADER not in prompt


def test_system_prompt_with_git_workflow_replaces_never_commit(
    project_root: Path,
) -> None:
    drcode = project_root / ".drcode"
    drcode.mkdir()
    (drcode / "git-workflow.md").write_text("Commit only on a feature branch.")
    for kind in (TaskKind.FEATURE, TaskKind.BUG, TaskKind.RESEARCH):
        prompt = load_system_prompt(kind, project_root=project_root)
        assert "Never commit to" not in prompt
        assert GIT_WORKFLOW_HEADER in prompt
        assert "Commit only on a feature branch." in prompt


def test_system_prompt_without_root_keeps_never_commit() -> None:
    assert "Never commit to" in load_system_prompt(TaskKind.FEATURE)


def test_tester_prompt_with_git_workflow_appends_rules(project_root: Path) -> None:
    drcode = project_root / ".drcode"
    drcode.mkdir()
    (drcode / "git-workflow.md").write_text("Always rebase before push.")
    for allow_commit in (True, False):
        prompt = load_tester_prompt(allow_commit, project_root=project_root)
        assert "Always rebase before push." in prompt
        assert GIT_WORKFLOW_HEADER in prompt
    # The commit-without-push variant gets the workflow rules appended too.
    no_push_prompt = load_tester_prompt(
        True, project_root=project_root, allow_push=False
    )
    assert "Always rebase before push." in no_push_prompt
    assert GIT_WORKFLOW_HEADER in no_push_prompt


# -- prompts: per-role instruction fragments -------------------------------------------


def _write_instructions(project_root: Path, role_file: str, text: str) -> None:
    instructions = project_root / ".drcode" / "instructions"
    instructions.mkdir(parents=True, exist_ok=True)
    (instructions / role_file).write_text(text, encoding="utf-8")


def test_role_instructions_absent_by_default(project_root: Path) -> None:
    assert load_role_instructions(project_root, CODER_INSTRUCTIONS_FILE) is None
    prompt = load_system_prompt(TaskKind.FEATURE, project_root=project_root)
    assert ROLE_INSTRUCTIONS_HEADER not in prompt
    tester_prompt = load_tester_prompt(True, project_root=project_root)
    assert ROLE_INSTRUCTIONS_HEADER not in tester_prompt


def test_role_instructions_load_semantics(project_root: Path) -> None:
    # None without a root, None for a blank file, stripped content otherwise.
    assert load_role_instructions(None, CODER_INSTRUCTIONS_FILE) is None
    assert load_role_instructions(project_root, CODER_INSTRUCTIONS_FILE) is None
    _write_instructions(project_root, CODER_INSTRUCTIONS_FILE, "  \n")
    assert load_role_instructions(project_root, CODER_INSTRUCTIONS_FILE) is None
    _write_instructions(project_root, CODER_INSTRUCTIONS_FILE, "  Be terse.  \n")
    assert load_role_instructions(project_root, CODER_INSTRUCTIONS_FILE) == "Be terse."


def test_coder_instructions_pure_addition_feature_and_bug(
    project_root: Path,
) -> None:
    drcode = project_root / ".drcode"
    drcode.mkdir()
    _write_instructions(project_root, CODER_INSTRUCTIONS_FILE, "Titles in Russian.")
    for kind in (TaskKind.FEATURE, TaskKind.BUG):
        prompt = load_system_prompt(kind, project_root=project_root)
        assert ROLE_INSTRUCTIONS_HEADER in prompt
        assert "Titles in Russian." in prompt
        # Pure addition: the built-in commit rule stays, the git-workflow
        # header is untouched, and the fragment sits AFTER the git block.
        assert "Never commit to" in prompt
        assert GIT_WORKFLOW_HEADER not in prompt


def test_researcher_instructions_research_only(project_root: Path) -> None:
    _write_instructions(
        project_root, "researcher.md", "Docs changes go through git_commit_docs."
    )
    research = load_system_prompt(TaskKind.RESEARCH, project_root=project_root)
    assert ROLE_INSTRUCTIONS_HEADER in research
    assert "Docs changes go through git_commit_docs." in research
    # The coder fragment must not leak into the research prompt and vice
    # versa: researcher.md is unknown to the coding agent.
    assert load_role_instructions(project_root, CODER_INSTRUCTIONS_FILE) is None


def test_instructions_fragment_after_git_workflow(project_root: Path) -> None:
    drcode = project_root / ".drcode"
    drcode.mkdir()
    (drcode / "git-workflow.md").write_text("Commit only on a feature branch.")
    _write_instructions(project_root, CODER_INSTRUCTIONS_FILE, "Titles in Russian.")
    prompt = load_system_prompt(TaskKind.FEATURE, project_root=project_root)
    assert GIT_WORKFLOW_HEADER in prompt
    assert "Commit only on a feature branch." in prompt
    assert ROLE_INSTRUCTIONS_HEADER in prompt
    assert "Titles in Russian." in prompt
    assert prompt.index(GIT_WORKFLOW_HEADER) < prompt.index(ROLE_INSTRUCTIONS_HEADER)
    # AGENTS.md is appended even later (in agent_build, not here) — the
    # instructions fragment never displaces it.


def test_tester_instructions_all_three_variants(project_root: Path) -> None:
    _write_instructions(project_root, "tester.md", "Never approve flaky tests.")
    for allow_commit, allow_push in ((True, True), (False, True), (True, False)):
        prompt = load_tester_prompt(
            allow_commit, project_root=project_root, allow_push=allow_push
        )
        assert ROLE_INSTRUCTIONS_HEADER in prompt
        assert "Never approve flaky tests." in prompt


def test_blank_instructions_file_adds_nothing(project_root: Path) -> None:
    _write_instructions(project_root, CODER_INSTRUCTIONS_FILE, "\n\n")
    prompt = load_system_prompt(TaskKind.FEATURE, project_root=project_root)
    assert ROLE_INSTRUCTIONS_HEADER not in prompt


def test_project_prompt_override_wins(project_root: Path) -> None:
    drcode = project_root / ".drcode"
    (drcode / "prompts").mkdir(parents=True)
    (drcode / "prompts" / "feature.md").write_text(
        "Working directory (project root): {project_path}\nCustom feature prompt."
    )
    prompt = load_system_prompt(TaskKind.FEATURE, project_root=project_root)
    assert "Custom feature prompt." in prompt
    assert "implementing a FEATURE" not in prompt
    assert str(project_root) in prompt
    # Other kinds keep the bundled templates.
    assert "expert software engineering agent" in load_system_prompt(
        TaskKind.BUG, project_root=project_root
    )


# -- task manager: review-gate primitives ----------------------------------------------


def test_set_verification_review_gate_holds_task(manager: TaskManager) -> None:
    task = manager.create("t", "")
    task.status = TaskStatus.TESTING
    manager.storage.save(task)
    manager.set_verification(task.id, True, review_gate=True)
    assert task.status is TaskStatus.TESTING
    assert task.verification is VerificationStatus.PASSED


def test_set_verification_review_gate_failure_completes(manager: TaskManager) -> None:
    task = manager.create("t", "")
    task.status = TaskStatus.TESTING
    manager.storage.save(task)
    manager.set_verification(task.id, False, review_gate=True)
    assert task.status is TaskStatus.COMPLETED
    assert task.verification is VerificationStatus.FAILED


def test_set_verification_without_gate_completes(manager: TaskManager) -> None:
    task = manager.create("t", "")
    task.status = TaskStatus.TESTING
    manager.storage.save(task)
    manager.set_verification(task.id, True)
    assert task.status is TaskStatus.COMPLETED


def test_finalize_verified_completes_and_resets_rejections(
    manager: TaskManager,
) -> None:
    task = manager.create("t", "")
    task.status = TaskStatus.TESTING
    task.verification = VerificationStatus.PASSED
    task.review_rejections = 2
    manager.storage.save(task)
    manager.finalize_verified(task.id)
    assert task.status is TaskStatus.COMPLETED
    assert task.verification is VerificationStatus.PASSED
    assert task.completed_at is not None
    assert task.review_rejections == 0


def test_requeue_review_rejection(manager: TaskManager) -> None:
    task = manager.create("t", "")
    task.status = TaskStatus.TESTING
    task.verification = VerificationStatus.PASSED
    manager.storage.save(task)
    manager.requeue_review_rejection(task.id, "fix the style")
    assert task.status is TaskStatus.QUEUED
    assert task.verification is None
    assert task.review_rejections == 1
    assert [e.text for e in task.pending_input] == ["fix the style"]
    # The re-queued task is promotable (the agent gets the comment).
    assert manager.promote_next() is task


def test_requeue_review_rejection_ignores_active_task(manager: TaskManager) -> None:
    task = manager.create("t", "")
    task.status = TaskStatus.ACTIVE
    manager.storage.save(task)
    manager.requeue_review_rejection(task.id, "nope")
    assert task.status is TaskStatus.ACTIVE
    assert task.review_rejections == 0


def test_purge_skips_review_pending_tasks(manager: TaskManager) -> None:
    from datetime import UTC, datetime, timedelta

    task = manager.create("t", "")
    task.status = TaskStatus.COMPLETED
    task.completed_at = datetime.now(UTC) - timedelta(days=30)
    task.review_pending = True
    manager.storage.save(task)
    assert manager.purge_expired_completed(7) == []
    assert task.id in manager.tasks
    task.review_pending = False
    manager.storage.save(task)
    assert [t.id for t in manager.purge_expired_completed(7)] == [task.id]


def test_send_to_review_pending_clears_flag(manager: TaskManager) -> None:
    task = manager.create("t", "")
    task.status = TaskStatus.COMPLETED
    task.review_pending = True
    task.review_rejections = 2
    manager.storage.save(task)
    manager.send(task.id, "actually change the approach")
    assert task.status is TaskStatus.QUEUED
    assert task.review_pending is False
    assert task.review_rejections == 0


def test_cancel_clears_review_pending(manager: TaskManager) -> None:
    task = manager.create("t", "")
    task.status = TaskStatus.TESTING
    task.verification = VerificationStatus.PASSED
    task.review_pending = True
    manager.storage.save(task)
    manager.cancel(task.id)
    assert task.review_pending is False


# -- app-level pipeline: the external-review cycle ---------------------------------------


@pytest.fixture
def review_app(project_root: Path, configured_env: None) -> DrCodeApp:
    return DrCodeApp(project_root)


def passed_testing_task(app: DrCodeApp, title: str = "Add logging"):
    task = app.manager.create(title, "add logging")
    task.status = TaskStatus.TESTING
    task.verification = VerificationStatus.PASSED
    app.manager.storage.save(task)
    return task


REJECT_SCRIPT = """
def on_review(task):
    return {"verdict": "reject", "comment": "fix the style"}
"""

PENDING_SCRIPT = """
def on_review(task):
    return {"verdict": "pending"}
"""

CRASH_ON_REVIEW_SCRIPT = """
def on_review(task):
    return {"verdict": "accept"}
raise RuntimeError("boom")
"""


async def test_sync_review_reject_then_accept(
    review_app: DrCodeApp, scripted: ScriptedState
) -> None:
    """Reject: the reviewer's comment becomes the task's new input and the
    task re-enters the queue (the agent reworks it in the same transcript).
    Accept: the task completes and on_accepted is logged."""
    make_script(review_app.project_root, REVIEW_DISPATCH_SCRIPT)
    review_app.workflow = load_hooks(review_app.project_root)
    task = passed_testing_task(review_app)
    async with review_app.run_test() as pilot:
        await pilot.pause()
        await wait_until(
            lambda: task.status is TaskStatus.COMPLETED,
            pilot,
            what="review accept completes the task",
        )
        assert task.verification is VerificationStatus.PASSED
        assert task.review_rejections == 0
        await wait_until(
            lambda: "on_accepted:\nmerged the PR" in "\n".join(event_texts(task)),
            pilot,
            what="on_accepted logged",
        )

        # Now the reviewer rejects.
        make_script(review_app.project_root, REJECT_SCRIPT)
        review_app.workflow = load_hooks(review_app.project_root)
        task.status = TaskStatus.TESTING
        task.verification = VerificationStatus.PASSED
        review_app.manager.storage.save(task)
        review_app._advance()
        await wait_until(
            lambda: task.status is TaskStatus.QUEUED,
            pilot,
            what="review reject requeues the task",
        )
        assert task.verification is None
        assert task.review_rejections == 1
        # The comment reached the model context of the SAME transcript (the
        # pipeline promoted the task immediately; the rework continues in
        # place, no new task).
        assert any("fix the style" in p for p in all_user_prompts(task.messages))
        assert "External review: rejected" in "\n".join(event_texts(task))


async def test_reject_loop_parks_task_on_hold(
    review_app: DrCodeApp, scripted: ScriptedState
) -> None:
    """After MAX_REVIEW_REJECTIONS consecutive rejects the task is held
    for a human instead of looping agent ⇄ reviewer forever. Each cycle:
    dev round (text response) → tester passes (set_verification tool) →
    review rejects."""
    make_script(
        review_app.project_root,
        "def on_review(task):\n"
        "    return {'verdict': 'reject', 'comment': 'still not good'}\n",
    )
    review_app.workflow = load_hooks(review_app.project_root)
    steps: list[Any] = []
    for _ in range(MAX_REVIEW_REJECTIONS):
        # Dev round (one text response), then the tester round: the
        # set_verification tool call plus the model's closing response.
        steps.append(text_response("reworked"))
        steps.append(tool_response("set_verification", {"success": True}))
        steps.append(text_response("all checks passed"))
    scripted.steps = list(steps)
    task = review_app.manager.create("Add logging", "add logging")
    async with review_app.run_test() as pilot:
        await pilot.pause()
        review_app._advance()
        await wait_until(
            lambda: (
                task.status is TaskStatus.HOLD
                and not review_app.agent_running
                and not review_app.tester_running
            ),
            pilot,
            what="task held after the rejection cap",
            timeout=30.0,
        )
        assert task.review_rejections == MAX_REVIEW_REJECTIONS
        assert "human attention" in "\n".join(event_texts(task))
        # Each rejection round appended the reviewer's comment to the same
        # transcript (the rework happens in place, not in a new task).
        prompts = all_user_prompts(task.messages)
        # The LAST rejection parks the task on hold before its rework round
        # starts, so the transcript carries the comment one time fewer than
        # the rejection count.
        assert sum("still not good" in p for p in prompts) >= MAX_REVIEW_REJECTIONS - 1


async def test_review_failure_is_fail_closed(
    review_app: DrCodeApp, scripted: ScriptedState
) -> None:
    make_script(
        review_app.project_root,
        "def on_review(task):\n    raise RuntimeError('boom')\n",
    )
    review_app.workflow = load_hooks(review_app.project_root)
    task = passed_testing_task(review_app)
    async with review_app.run_test() as pilot:
        await pilot.pause()
        review_app._advance()
        await wait_until(
            lambda: (
                "External review (on_review) failed" in "\n".join(event_texts(task))
            ),
            pilot,
            what="review failure logged",
        )
        # Fail-closed: the task keeps waiting for the next attempt.
        assert task.status is TaskStatus.TESTING
        assert task.verification is VerificationStatus.PASSED
        assert task.id in review_app._review_retry_at


async def test_pending_verdict_keeps_task_waiting(
    review_app: DrCodeApp, scripted: ScriptedState
) -> None:
    make_script(review_app.project_root, PENDING_SCRIPT)
    review_app.workflow = load_hooks(review_app.project_root)
    task = passed_testing_task(review_app)
    async with review_app.run_test() as pilot:
        await pilot.pause()
        review_app._advance()
        await wait_until(
            lambda: "no final verdict" in "\n".join(event_texts(task)),
            pilot,
            what="pending verdict logged",
        )
        # A pending verdict RELEASES the pipeline: the task completes with
        # its PASSED label and the poll re-asks for the verdict.
        assert task.status is TaskStatus.COMPLETED
        assert task.verification is VerificationStatus.PASSED
        assert task.review_pending is True


async def test_async_review_poll_accepts_completed_task(
    review_app: DrCodeApp, scripted: ScriptedState, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Async mode: a task completed with an open PR (review_pending) gets
    its verdict from the periodic poll; accept clears the marker (the
    retention auto-cleanup applies again) and runs on_accepted."""
    make_script(review_app.project_root, REVIEW_DISPATCH_SCRIPT)
    review_app.workflow = load_hooks(review_app.project_root)
    task = review_app.manager.create("Add logging", "add logging")
    task.status = TaskStatus.COMPLETED
    task.verification = VerificationStatus.PASSED
    task.review_pending = True
    review_app.manager.storage.save(task)
    review_app._review_poll_at = 0.0
    async with review_app.run_test() as pilot:
        await pilot.pause()
        review_app._poll_workflow_review()
        await wait_until(
            lambda: (
                task.review_pending is False
                and "on_accepted:\nmerged the PR" in "\n".join(event_texts(task))
            ),
            pilot,
            what="async review accept",
        )
        assert task.status is TaskStatus.COMPLETED
        assert task.review_pending is False
        assert task.review_rejections == 0


async def test_task_start_instructions_injected(
    review_app: DrCodeApp, scripted: ScriptedState
) -> None:
    make_script(
        review_app.project_root,
        "def on_task_start(task):\n"
        "    return {'instructions': 'work on branch feature/x'}\n",
    )
    review_app.workflow = load_hooks(review_app.project_root)
    task = review_app.manager.create("Add logging", "add logging everywhere")
    scripted.steps = [text_response("done")]
    async with review_app.run_test() as pilot:
        await pilot.pause()
        await wait_until(
            lambda: task.status is TaskStatus.TESTING,
            pilot,
            what="task reached testing",
        )
    # The instructions ride in the FIRST prompt, after the user's text
    # (deliberate ordering since cd3430f: the user's brief stays the head
    # of the message; the TUI splits the known heading back into a
    # visually separated chat block at render time).
    prompt = scripted.calls[0]
    assert "work on branch feature/x" in prompt
    assert prompt.startswith("add logging everywhere")
    assert WORKFLOW_HEADING in prompt
    assert prompt.rstrip().endswith("work on branch feature/x")
    assert "Workflow on_task_start" in "\n".join(event_texts(task))


async def test_dev_done_note_reaches_tester_prompt(
    review_app: DrCodeApp, scripted: ScriptedState
) -> None:
    make_script(
        review_app.project_root,
        "def on_development_done(task):\n    return {'text': 'PR #7 opened'}\n",
    )
    review_app.workflow = load_hooks(review_app.project_root)
    task = review_app.manager.create("Add logging", "add logging everywhere")
    scripted.steps = [
        text_response("done"),
        tool_response("set_verification", {"success": True}),
        text_response("all checks passed"),
    ]
    async with review_app.run_test() as pilot:
        await pilot.pause()
        review_app._advance()
        await wait_until(
            lambda: (
                task.status is TaskStatus.COMPLETED
                and not review_app.agent_running
                and not review_app.tester_running
            ),
            pilot,
            what="task completed and pipeline settled",
        )
    # The tester round received the dev-done note (PR #7 opened).
    assert any("PR #7 opened" in call for call in scripted.calls[1:])
    # Without on_review the task simply completed — no review markers.
    assert task.review_pending is False


# -- task.verification_section: the tester's bounded acceptance criterion ------


def _verification_feature_desc() -> str:
    return (
        "Add a `--json` output flag to drcode's headless CLI.\n\n"
        "## Deliverable\n`drcode --list --json` prints a JSON document.\n\n"
        "## Files\n- src/drcode/cli.py\n- tests/test_cli.py\n\n"
        "## Verification\n`uv run pytest tests/test_cli.py -k json -n 0` "
        "passes; baseline on main: 0 selected, 0 failed.\n\n"
        "## Out of scope\nTUI rendering."
    )


async def test_verification_section_reaches_tester_prompt(
    review_app: DrCodeApp, scripted: ScriptedState
) -> None:
    """A description with a Verification section stores the bounded
    criterion on the task, and the tester round receives it as an explicit
    "Verification criteria" block in its start prompt."""
    task = review_app.manager.create("Add --json", _verification_feature_desc())
    assert task.verification_section is not None
    scripted.steps = [
        text_response("done"),
        tool_response("set_verification", {"success": True}),
        text_response("bounded criterion verified"),
    ]
    async with review_app.run_test() as pilot:
        await pilot.pause()
        review_app._advance()
        await wait_until(
            lambda: (
                task.status is TaskStatus.COMPLETED
                and not review_app.agent_running
                and not review_app.tester_running
            ),
            pilot,
            what="task completed and pipeline settled",
        )
    tester_calls = scripted.calls[1:]
    assert any("Verification criteria" in call for call in tester_calls)
    assert any("tests/test_cli.py" in call for call in tester_calls)


async def test_tester_prompt_without_verification_section_unchanged(
    review_app: DrCodeApp, scripted: ScriptedState
) -> None:
    """No Verification section in the description (older tasks, bug
    reports): no criteria block in the tester's prompt — the round runs
    exactly as before."""
    task = review_app.manager.create("Add logging", "add logging everywhere")
    assert task.verification_section is None
    scripted.steps = [
        text_response("done"),
        tool_response("set_verification", {"success": True}),
        text_response("all checks passed"),
    ]
    async with review_app.run_test() as pilot:
        await pilot.pause()
        review_app._advance()
        await wait_until(
            lambda: (
                task.status is TaskStatus.COMPLETED
                and not review_app.agent_running
                and not review_app.tester_running
            ),
            pilot,
            what="task completed and pipeline settled",
        )
    assert not any("Verification criteria" in call for call in scripted.calls[1:])


# -- the developer's report in the tester's start prompt -------------------------


async def test_tester_prompt_includes_developer_report(
    review_app: DrCodeApp, scripted: ScriptedState
) -> None:
    """The development round's final response reaches the tester's start
    prompt as an explicitly labelled CONTEXT block ("developer's report",
    NOT an acceptance criterion): a developer honestly reporting an
    unreachable target must not be re-failed for that target alone — the
    tester still verifies against the original task and the criteria."""
    task = review_app.manager.create("Add caching", "add caching everywhere")
    scripted.steps = [
        text_response(
            "Implemented caching on the hot path. The 100ms latency "
            "target is unreachable: the storage driver caps at 250ms."
        ),
        tool_response("set_verification", {"success": True}),
        text_response("verified with the reported limitation in mind"),
    ]
    async with review_app.run_test() as pilot:
        await pilot.pause()
        review_app._advance()
        await wait_until(
            lambda: (
                task.status is TaskStatus.COMPLETED
                and not review_app.agent_running
                and not review_app.tester_running
            ),
            pilot,
            what="task completed and pipeline settled",
        )
    tester_calls = scripted.calls[1:]
    assert any("Developer's report" in call for call in tester_calls)
    assert any("NOT an acceptance criterion" in call for call in tester_calls)
    assert any("storage driver caps at 250ms" in call for call in tester_calls)


# -- on_tester_passed: the unconditional post-verification hook -----------------------


def passed_hook_events(task) -> str:
    return "\n".join(
        e.text
        for e in task.events
        if e.kind == "workflow" and "tester_passed" in e.text
    )


async def test_tester_passed_hook_fires_without_review(
    review_app: DrCodeApp, scripted: ScriptedState
) -> None:
    """No on_review defined: the tester passes the task, it completes with
    the PASSED label and on_tester_passed runs — no fake review gate
    needed."""
    make_script(review_app.project_root, PASSED_HOOK_SCRIPT)
    review_app.workflow = load_hooks(review_app.project_root)
    task = review_app.manager.create("Add logging", "add logging everywhere")
    scripted.steps = [
        text_response("done"),
        tool_response("set_verification", {"success": True}),
        text_response("all checks passed"),
    ]
    async with review_app.run_test() as pilot:
        await pilot.pause()
        review_app._advance()
        await wait_until(
            lambda: (
                task.status is TaskStatus.COMPLETED
                and "installed with uv tool install" in passed_hook_events(task)
            ),
            pilot,
            what="on_tester_passed logged after the PASSED finalization",
        )
    assert task.verification is VerificationStatus.PASSED


async def test_tester_passed_hook_failure_is_non_fatal(
    review_app: DrCodeApp, scripted: ScriptedState
) -> None:
    """Fail-open: a crashing install step is logged into the service events
    and the task stays completed — it must not park the pipeline the way
    the fail-closed on_review does."""
    make_script(review_app.project_root, PASSED_HOOK_CRASH_SCRIPT)
    review_app.workflow = load_hooks(review_app.project_root)
    task = review_app.manager.create("Add logging", "add logging everywhere")
    scripted.steps = [
        text_response("done"),
        tool_response("set_verification", {"success": True}),
        text_response("all checks passed"),
    ]
    async with review_app.run_test() as pilot:
        await pilot.pause()
        review_app._advance()
        await wait_until(
            lambda: (
                task.status is TaskStatus.COMPLETED
                and "on_tester_passed failed (non-fatal)" in passed_hook_events(task)
            ),
            pilot,
            what="hook failure logged",
        )
    assert task.verification is VerificationStatus.PASSED
    assert "uv install exploded" in passed_hook_events(task)


async def test_tester_passed_hook_skipped_on_failed_verification(
    review_app: DrCodeApp, scripted: ScriptedState
) -> None:
    make_script(review_app.project_root, PASSED_HOOK_SCRIPT)
    review_app.workflow = load_hooks(review_app.project_root)
    task = review_app.manager.create("Add logging", "add logging everywhere")
    scripted.steps = [
        text_response("done"),
        # A foreign failure (retry_here=False): the task completes FAILED
        # and the passed-hook must not fire. The default retry_here=True
        # would requeue the task into another development round instead.
        tool_response("set_verification", {"success": False, "retry_here": False}),
        text_response("tests fail"),
    ]
    async with review_app.run_test() as pilot:
        await pilot.pause()
        review_app._advance()
        await wait_until(
            lambda: (
                task.status is TaskStatus.COMPLETED and not review_app.tester_running
            ),
            pilot,
            what="task completed with the FAILED label",
        )
    assert task.verification is VerificationStatus.FAILED
    assert passed_hook_events(task) == ""


async def test_tester_passed_hook_never_fires_for_research(
    review_app: DrCodeApp, scripted: ScriptedState
) -> None:
    """Research tasks skip testing entirely (mark_done completes them with
    no verification label) — the hook must not run."""
    make_script(review_app.project_root, PASSED_HOOK_SCRIPT)
    review_app.workflow = load_hooks(review_app.project_root)
    task = review_app.manager.create(
        "Research options", "compare the options", kind=TaskKind.RESEARCH
    )
    scripted.steps = [text_response("research done")]
    async with review_app.run_test() as pilot:
        await pilot.pause()
        review_app._advance()
        await wait_until(
            lambda: (
                task.status is TaskStatus.COMPLETED and not review_app.agent_running
            ),
            pilot,
            what="research task completed",
        )
    assert passed_hook_events(task) == ""


async def test_tester_passed_hook_fires_on_async_review_accept(
    review_app: DrCodeApp, scripted: ScriptedState
) -> None:
    """Review mode: a task completed while awaiting the async verdict gets
    on_tester_passed when the poll finally accepts it (after on_accepted —
    the merge lands first, so the install sees the merged checkout)
    — an install step runs on every path to COMPLETED-after-PASSED."""
    make_script(review_app.project_root, REVIEW_ACCEPT_AND_PASSED_SCRIPT)
    review_app.workflow = load_hooks(review_app.project_root)
    task = review_app.manager.create("Add logging", "add logging")
    task.status = TaskStatus.COMPLETED
    task.verification = VerificationStatus.PASSED
    task.review_pending = True
    review_app.manager.storage.save(task)
    review_app._review_poll_at = 0.0
    async with review_app.run_test() as pilot:
        await pilot.pause()
        review_app._poll_workflow_review()
        await wait_until(
            lambda: (
                task.review_pending is False
                and "installed with uv tool install" in passed_hook_events(task)
                and "on_accepted:" in "\n".join(e.text for e in task.events)
            ),
            pilot,
            what="async review accept runs on_tester_passed",
        )
    assert task.status is TaskStatus.COMPLETED
    events = "\n".join(e.text for e in task.events)
    assert events.index("on_accepted:") < events.index("on_tester_passed:")


def test_tester_passed_hook_in_lifecycle_order(project_root: Path) -> None:
    from drcode.workflow import HOOK_NAMES

    assert HOOK_NAMES == (
        "on_task_start",
        "on_development_done",
        "on_tester_passed",
        "on_review",
        "on_accepted",
        "on_research_accepted",
    )
    make_script(project_root, PASSED_HOOK_SCRIPT)
    hooks = make_hooks(project_root)
    assert hooks.has("on_tester_passed")
    assert hooks.defined_hooks() == ["on_tester_passed"]
    assert "on_tester_passed" in describe_project_workflow(project_root)


# -- hot reload of workflow.py (CoreState.workflow property) -------------------------


class _ToastHost:
    """Captures the reload announcements (`host.host_notify`)."""

    def __init__(self, toasts: list[tuple[str | None, str, str]]) -> None:
        self._toasts = toasts

    def host_notify(
        self,
        message: str = "",
        *,
        title: str | None = None,
        severity: str = "information",
        timeout: float | None = None,
    ) -> None:
        self._toasts.append((title, message, severity))


class _ReloadState(CoreState):
    """Minimal CoreState for the `workflow` property: only `project_root`
    and a stub host are needed — the property must not touch the UI."""

    def __init__(self, project_root: Path) -> None:
        self.project_root = project_root
        self.toasts: list[tuple[str | None, str, str]] = []
        self.host = _ToastHost(self.toasts)  # type: ignore[assignment]
        self.workflow = load_hooks(project_root)  # the __init__ setter path


def _bump_mtime(path: Path) -> None:
    """Force a fresh (mtime_ns, size) pair even on coarse filesystems."""
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))


def _workflow_toasts(state: _ReloadState) -> list[str]:
    return [m for title, m, _ in state.toasts if title == "Workflow"]


def test_hot_reload_file_appears_after_init(project_root: Path) -> None:
    """A workflow.py created AFTER the state was initialized (a -f case):
    the next `workflow` access loads it — `has("on_accepted")` becomes
    True without a restart, announced by a toast."""
    state = _ReloadState(project_root)
    assert state.workflow is None
    assert state._workflow_stat is None
    make_script(project_root, "def on_accepted(task):\n    return None\n")
    hooks = state.workflow
    assert hooks is not None
    assert hooks.has("on_accepted")
    toasts = _workflow_toasts(state)
    assert len(toasts) == 1
    assert "загружен" in toasts[0] and "on_accepted" in toasts[0]


def test_hot_reload_added_hook_becomes_visible(project_root: Path) -> None:
    """A hook ADDED to an existing workflow.py (a -b case): the changed
    (mtime_ns, size) pair triggers a reload with a fresh AST scan."""
    make_script(project_root, "def on_task_start(task):\n    return None\n")
    state = _ReloadState(project_root)
    first = state.workflow
    assert first is not None and not first.has("on_accepted")
    make_script(
        project_root,
        "def on_task_start(task):\n    return None\n\n"
        "def on_accepted(task):\n    return None\n",
    )
    _bump_mtime(project_root / ".drcode" / "workflow.py")
    hooks = state.workflow
    assert hooks is not None
    assert hooks.has("on_task_start") and hooks.has("on_accepted")
    assert hooks is not first  # a fresh object, not the stale cache
    toasts = _workflow_toasts(state)
    assert len(toasts) == 1
    assert "изменился" in toasts[0] and "on_accepted" in toasts[0]


def test_hot_reload_removed_file_drops_hooks(project_root: Path) -> None:
    """A deleted workflow.py (a -c case): the hooks honestly disappear
    (None again), announced with a warning toast."""
    make_script(project_root, "def on_accepted(task):\n    return None\n")
    state = _ReloadState(project_root)
    assert state.workflow is not None
    (project_root / ".drcode" / "workflow.py").unlink()
    assert state.workflow is None
    toasts = _workflow_toasts(state)
    assert len(toasts) == 1
    assert "удалён" in toasts[0]
    # And it can come back afterwards.
    make_script(project_root, "def on_review(task):\n    return None\n")
    hooks = state.workflow
    assert hooks is not None and hooks.has("on_review")


def test_hot_reload_broken_file_degrades(project_root: Path) -> None:
    """A syntactically broken workflow.py (a -d case): no crash, the
    hooks object survives with `load_error` in describe() and no hooks
    reported; the toast says the script is unparseable."""
    make_script(project_root, "def on_accepted(task):\n    return None\n")
    state = _ReloadState(project_root)
    assert state.workflow is not None
    (project_root / ".drcode" / "workflow.py").write_text("def broken(:\n")
    _bump_mtime(project_root / ".drcode" / "workflow.py")
    hooks = state.workflow
    assert hooks is not None
    assert "unparseable" in hooks.describe()
    assert not hooks.has("on_accepted")
    toasts = _workflow_toasts(state)
    assert len(toasts) == 1
    assert "не разбирается" in toasts[0]


def test_hot_reload_unchanged_file_not_reread(
    project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unchanged file (a -e case): repeated accesses return the SAME
    cached object and never call load_hooks again — one stat, zero file
    reads."""
    make_script(project_root, "def on_accepted(task):\n    return None\n")
    state = _ReloadState(project_root)
    first = state.workflow
    assert first is not None

    calls = []
    real = load_hooks

    def counting(project_root: Path) -> WorkflowHooks | None:
        calls.append(project_root)
        return real(project_root)

    monkeypatch.setattr("drcode.core.state.load_hooks", counting)
    for _ in range(3):
        hooks = state.workflow
        assert hooks is first
        assert hooks is not None and hooks.has("on_accepted")
    assert calls == []


def test_hot_reload_init_assignment_does_not_announce(project_root: Path) -> None:
    """The initial load (the app's __init__ path) is silent: no toast on
    the first access of an unchanged, already-loaded workflow.py."""
    make_script(project_root, "def on_accepted(task):\n    return None\n")
    state = _ReloadState(project_root)
    assert state.workflow is not None
    assert _workflow_toasts(state) == []
