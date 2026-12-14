"""Automatic merge-conflict resolution support (`drcode.merge_resolver`).

The second layer on top of the algorithmic merge engine
(`drcode.merge_engine`): the conflicts the provably-safe auto-resolvers
(identical stages, rerere) could not clear go to an AGENT — no human in
the loop, but with a mandatory verification funnel that gates the
auto-commit.

The module is deliberately LLM-free: it owns everything around the agent
round that must be deterministic —

- `prepare` — deploy (or re-detect) the conflicted merge in the task's
  worktree through the engine's reversed merge and return the triage
  report;
- `build_agent_context` — the resolver's assignment: the triage report,
  the task's intent (title/description), what each side changed
  (`drcode/<id>` vs the base branch) and the conflicted paths themselves;
- `mechanical_checks` / `run_test_suite` — level 1 and 2 of the
  verification funnel (the conflict-marker scan + compile/ruff/pyright;
  the project's test suite);
- `review_diffs` / `review_diff_chunks` — the level-3 payloads:
  diff(resolved, ours) and diff(resolved, theirs), the inputs of the
  intent-preservation review (the direct protection against the #6c065401
  incident class — a lost piece of someone else's feature inside a
  "clean" resolution). The chunked variant sizes its chunks from the
  reviewer model's context window (`review_char_budget`) so a
  many-file conflict is reviewed in several self-contained passes and
  the verdicts fold (`aggregate_review_verdicts`); the single-payload
  form is the unknown-window fallback;
- `restore_conflict` — roll a FAILED attempt back to the pristine
  conflicted state (abort + hard reset of the per-task worktree + re-run
  the reversed merge), so a human always takes over exactly the conflict
  the engine deployed — never a half-resolved tree with the resolver's
  out-of-merge edits still in it;
- `conclude` — commit the verified resolution (`merge_engine.finish`);
  the merge into the base branch becomes a fast-forward.

Contract unchanged: **drcode never merges on its own** — after `conclude`
the resolved branch is ready, but the fast-forward into the user's
checkout stays the workflow hook's / the user's job.

Sync module (plain subprocesses, mirroring `drcode.task_env` /
`drcode.merge_engine`): callers on the event loop wrap the calls in
`asyncio.to_thread`.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import textwrap
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

from . import merge_engine
from .merge_engine import MergeReport
from .tools import child_priority_kwargs, strip_malloc_stack_logging_noise

__all__ = [
    "REVIEW_DIFF_CHAR_CAP",
    "TEST_TIMEOUT",
    "CheckResult",
    "FailureClassification",
    "ReviewChunk",
    "aggregate_review_verdicts",
    "build_agent_context",
    "classify_test_failures",
    "compile_check",
    "conclude",
    "conflict_marker_check",
    "conflict_marker_hits",
    "dirty_paths",
    "failed_names",
    "format_verify_report",
    "mechanical_checks",
    "out_of_scope_changes",
    "parse_failed_test_ids",
    "plan_review_chunks",
    "prepare",
    "pyright_check",
    "restore_conflict",
    "review_char_budget",
    "review_diff_chunks",
    "review_diffs",
    "ruff_check",
    "run_test_suite",
    "save_verify_report",
    "stage_resolved",
    "unresolved_conflict_paths",
    "verify_report_path",
    "worktree_status",
]
# (check-timings helpers are intentionally not re-exported: they serve the
# interactive funnel only.)

# Longest a single git/subprocess call may run (mirrors the engine).
_TIMEOUT = 120
# The test-suite run of the verification funnel: a full pass may take a
# while, but it must never hang the pipeline forever (the stall watchdog
# does not cover this worker).
TEST_TIMEOUT = 1800
# Cap for each side's review diff (chars): the LEGACY fallback used only
# when the reviewer model's context window is unknown — the window-aware
# budget comes from `review_char_budget` below.
REVIEW_DIFF_CHAR_CAP = 120_000
# Reserve (tokens) of the reviewer's window for everything that is NOT the
# review diffs: the system prompt, the resolver's report, the chunk framing
# and the verdict/report output.
_REVIEW_OVERHEAD_TOKENS = 8_000
# The `len/4` chars-per-token heuristic of `context_layout` errs in both
# directions; keep headroom so a chunk never rides the window's edge.
_REVIEW_SAFETY_MARGIN = 0.8


# -- data model ----------------------------------------------------------------


@dataclass
class CheckResult:
    """One verification-funnel check's outcome. `ok` is False for both a
    real failure (nonzero exit) and a missing tool ONLY when the check is
    mandatory; `skipped` marks the best-effort checks a project does not
    have tooling for (they never fail the funnel)."""

    name: str
    ok: bool
    output: str = ""
    skipped: bool = False
    # pytest node ids of the failed tests, parsed from the FULL (untruncated)
    # output — filled only by the test-suite check (`run_test_suite`).
    failed_tests: list[str] = field(default_factory=list)

    @property
    def line(self) -> str:
        status = "skipped" if self.skipped else ("ok" if self.ok else "FAILED")
        return f"{self.name}: {status}"


# -- preparation -----------------------------------------------------------------


def prepare(
    project_root: Path,
    task_id: str,
    worktree: Path,
    base_branch: str,
    progress: Callable[[str], None] | None = None,
    dry_run: bool = False,
) -> MergeReport:
    """Deploy (or re-detect) the conflicted merge in the task's worktree.

    Runs the engine's reversed merge (`merge_base_into_worktree`): a
    merge already parked there is re-triaged in place (the engine handles
    `resuming`), a fresh one is attempted with the safe auto-resolvers
    switched on. Returns the report; the caller checks `report.ok` /
    `report.conflicted` — a non-conflicted outcome means there is nothing
    for the agent to do (clean merge, already up to date, or the engine
    refused).

    Like the engine's plain call, this MUTATES git state (the merge, the
    auto-resolvers, a commit on full auto-resolution). A diagnostic call
    passes `dry_run=True` — the engine then answers from pure reads and
    never touches the worktree (`report.dry_run` is stamped on the
    result).

    `progress` is an optional callback invoked from the calling thread at
    the step boundaries — ``"worktree"`` (this function's own deploy
    checks), then the engine's ``"merge"`` / ``"triage"`` /
    ``"auto-resolve"`` — so a UI can show per-step progress (the
    ConflictScreen's prepare panel). Plain calls from a worker thread;
    never made when None.
    """
    if progress is not None:
        progress("worktree")
    return merge_engine.merge_base_into_worktree(
        project_root,
        task_id,
        worktree,
        base_branch,
        save=not dry_run,
        dry_run=dry_run,
        progress=progress,
    )


def _git(*args: str, cwd: Path) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=_TIMEOUT,
            check=False,
            stdin=subprocess.DEVNULL,
            **child_priority_kwargs(),
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        return 1, f"{type(e).__name__}: {e}"
    return proc.returncode, strip_malloc_stack_logging_noise(
        proc.stdout + proc.stderr
    ).strip()


# -- conflict-marker scan -------------------------------------------------------
# The a6a6df25 incident class: the resolver agent described the resolution in
# prose and reported set_resolution(resolved=True) WITHOUT ever writing the
# files — the funnel then burned compile/ruff/pyright/pytest + a reviewer
# round on a syntactically still-conflicted tree. These helpers are the cheap
# (no-test-suite, near-no-subprocess) pre-checks that catch it immediately.


# A git conflict marker line: exactly seven marker chars at line start,
# optionally followed by a space + label (`<<<<<<< HEAD`, `||||||| 57cb0d9`,
# `=======`, `>>>>>>> main`). Eight or more chars (an RST heading, a `# =====`
# banner) do NOT match — the `(?: .*)?$` tail refuses anything but a space or
# end-of-line after the seventh char.
_CONFLICT_MARKER_RE = re.compile(r"^(<{7}|\|{7}|={7}|>{7})(?: .*)?$")


def conflict_marker_hits(worktree: Path, paths: list[str]) -> list[str]:
    """Scan the given worktree-relative paths for leftover conflict
    markers. Pure file reading, no subprocess; returns `path:line: <line>`
    entries (capped — a pathological file must not flood the caller)."""
    hits: list[str] = []
    for rel in paths:
        try:
            text = (worktree / rel).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            if _CONFLICT_MARKER_RE.match(line):
                hits.append(f"{rel}:{lineno}: {line[:80]}")
                if len(hits) >= 40:
                    return hits
    return hits


def _triage_remaining_paths(project_root: Path, task_id: str) -> list[str]:
    """The paths the task's persisted triage report lists as still
    conflicted (its `remaining` array); empty when the report is missing,
    corrupted or already fully resolved."""
    try:
        data = json.loads(
            merge_engine.report_path(project_root, task_id).read_text(encoding="utf-8")
        )
    except (OSError, ValueError):
        return []
    remaining = data.get("remaining") if isinstance(data, dict) else None
    if not isinstance(remaining, list):
        return []
    return [
        entry["path"]
        for entry in remaining
        if isinstance(entry, dict) and isinstance(entry.get("path"), str)
    ]


def unresolved_conflict_paths(
    project_root: Path, task_id: str, worktree: Path
) -> list[str]:
    """The paths that may still carry conflict markers in `worktree`:
    the triage report's `remaining` set when it is readable, else the
    in-progress merge's unmerged index entries. Empty = nothing to scan."""
    paths = _triage_remaining_paths(project_root, task_id)
    return paths or merge_engine.unmerged_paths(worktree)


def conflict_marker_check(
    worktree: Path, paths: list[str] | None = None
) -> CheckResult:
    """Level 0 of the verification funnel: the conflicted files must not
    carry leftover conflict markers. Scans `paths` (the triage report's
    conflicted set in the automatic funnel); defaults to the in-progress
    merge's unmerged index entries. Skipped when there is nothing to
    scan (no merge in progress)."""
    if paths is None:
        paths = merge_engine.unmerged_paths(worktree)
    if not paths:
        return CheckResult(
            name="conflict markers", ok=True, skipped=True, output="no conflicted paths"
        )
    hits = conflict_marker_hits(worktree, paths)
    return CheckResult(
        name="conflict markers",
        ok=not hits,
        output="\n".join(hits)[:8000],
    )


# -- agent context ---------------------------------------------------------------


def build_agent_context(
    project_root: Path,
    task_title: str,
    task_description: str,
    report: MergeReport,
    worktree: Path,
) -> str:
    """The resolver's assignment text: the triage report, the task's
    intent, and what each side changed around the conflict.

    "ours" is the task branch (`report.branch`), "theirs" the base branch
    (`report.base_branch`) — the merge runs INSIDE the task's worktree,
    so HEAD is the task and MERGE_HEAD the base. The two `git log` ranges
    (and the name-status of the overlapping changes) give the agent the
    semantic picture the zdiff3 hunks alone cannot carry.
    """
    remaining = report.remaining
    files_block = "\n".join(
        f"- {f.path} [{f.kind}]"
        + (
            f" — {f.hunks} hunk(s), conflict lines {f.conflict_lines or {}}"
            if f.hunks is not None
            else ""
        )
        + (f" — resolution: {f.resolution}" if f.resolution else "")
        for f in report.files
    )
    ours_log = _git("log", "--oneline", f"{report.base_branch}..HEAD", cwd=worktree)[1]
    theirs_log = _git("log", "--oneline", f"HEAD..{report.base_branch}", cwd=worktree)[
        1
    ]
    paths = " ".join(f"'{f.path}'" for f in report.files[:50])
    # Three-dot diffs: HEAD...MERGE_HEAD = what the BASE side changed in
    # those paths since the merge base; MERGE_HEAD...HEAD = what the TASK
    # side changed.
    base_touch = (
        _git("diff", "--name-status", "HEAD...MERGE_HEAD", "--", paths, cwd=worktree)[1]
        if paths
        else ""
    )
    task_touch = (
        _git("diff", "--name-status", "MERGE_HEAD...HEAD", "--", paths, cwd=worktree)[1]
        if paths
        else ""
    )
    return (
        f"Task #{report.task_id}: {task_title}\n"
        f"{(task_description or '').strip()[:4000]}\n\n"
        f"The merge of the base branch {report.base_branch} into this "
        f"task's branch {report.branch} conflicted; {len(remaining)} "
        f"path(s) still need a decision (the merge is in progress in THIS "
        f"worktree):\n{files_block}\n\n"
        f"What the TASK side changed relative to the base branch:\n"
        f"{ours_log or '(no commits)'}\n\n"
        f"What the BASE side changed that the task does not have:\n"
        f"{theirs_log or '(no commits)'}\n\n"
        f"How the conflicted paths were changed by each side since the "
        f"merge base (name-status):\n"
        f"base ({report.base_branch}):\n{base_touch or '(no changes)'}\n"
        f"task ({report.branch}):\n{task_touch or '(no changes)'}\n\n"
        f"Triage report: {merge_engine.report_path(project_root, report.task_id)}\n"
        f"Read the conflicted files (zdiff3 markers: ours = {report.branch}, "
        f"theirs = {report.base_branch}, plus the common-ancestor section), "
        f"resolve them, then report with set_resolution."
    )


# -- verification funnel -----------------------------------------------------------


def _run_capture(
    cmd: list[str],
    cwd: Path,
    timeout: int,
    env: dict[str, str] | None,
) -> tuple[int | None, str]:
    """Run `cmd`; (returncode, full cleaned output). The returncode is
    None — and the output the error text — when the command could not run
    or timed out."""
    try:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            env=env,
            stdin=subprocess.DEVNULL,
            **child_priority_kwargs(),
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        return None, f"{type(e).__name__}: {e}"
    out = strip_malloc_stack_logging_noise(proc.stdout + "\n" + proc.stderr).strip()
    return proc.returncode, out


def _run_checked(
    name: str,
    cmd: list[str],
    cwd: Path,
    timeout: int = _TIMEOUT,
    env: dict[str, str] | None = None,
    parse_failed_tests: bool = False,
) -> CheckResult:
    code, out = _run_capture(cmd, cwd, timeout, env)
    if code is None:
        return CheckResult(name=name, ok=False, output=out)
    return CheckResult(
        name=name,
        ok=code == 0,
        output=out[:8000],
        # Parsed from the FULL output: the short summary sits at the tail,
        # which the 8000-char cap above would cut off.
        failed_tests=parse_failed_test_ids(out) if parse_failed_tests else [],
    )


def _venv_python(worktree: Path) -> Path | None:
    """The worktree's own virtualenv interpreter, when one exists."""
    for rel in (".venv/bin/python", ".venv/Scripts/python.exe"):
        candidate = worktree / rel
        if candidate.exists():
            return candidate
    return None


def _main_checkout_root(worktree: Path) -> Path | None:
    """The main checkout's root when `worktree` is an ISOLATED task
    worktree of that checkout — identified as the working tree owning
    the common git dir (`git rev-parse --git-common-dir` resolves to
    `<main>/.git` from a linked worktree). None when the tree IS the
    main checkout, is not a git repository, or git cannot tell — the
    caller then simply has no separate environment to fall back to."""
    code, out = _git("rev-parse", "--git-common-dir", cwd=worktree)
    if code != 0 or not out:
        return None
    common = Path(out.splitlines()[-1])
    if not common.is_absolute():
        common = (worktree / common).resolve()
    root = common.parent
    if root == worktree.resolve() or not (root / ".git").exists():
        return None
    return root


def _module_importable(python_cmd: list[str], module: str, cwd: Path) -> bool:
    """True when `module` imports in the environment the given python
    command resolves to — probed with the SAME launcher the check would
    use, never a PATH lookup. Generous timeout: for `uv run` the probe
    doubles as the one-time sync of a fresh worktree's environment.
    That sync runs OFFLINE (`UV_OFFLINE=1`): on a machine without a
    direct route to the package index uv would otherwise burn minutes
    on fetch retries before failing — and still leave a skeleton .venv
    behind. The uv cache is usually enough; when it is not, the offline
    failure honestly falls through to the next `_project_python` option."""
    env: dict[str, str] | None = None
    if python_cmd and python_cmd[0] == "uv":
        env = {**os.environ, "UV_OFFLINE": "1"}
    try:
        proc = subprocess.run(
            [*python_cmd, "-c", f"import {module}"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
            env=env,
            stdin=subprocess.DEVNULL,
            **child_priority_kwargs(),
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return proc.returncode == 0


def _project_python(worktree: Path, module: str) -> tuple[list[str], bool] | None:
    """A command that runs the project's OWN python inside `worktree` —
    the interpreter whose environment actually holds the project's
    tooling — plus whether the worktree's code must be put on the path
    explicitly. None when no usable environment exists.

    Preference order: the worktree's synced .venv, then `uv run` (sync
    ALLOWED, but OFFLINE — see `_module_importable`: a fresh worktree
    has no .venv, and `--no-sync` would create
    an empty skeleton from which uv silently falls back to whatever
    pytest/ruff sits on PATH, reporting environment artifacts as merge
    regressions), then the MAIN CHECKOUT's .venv for an isolated task
    worktree (the 005c564a case: the worktree's own .venv is a useless
    skeleton, `uv run` cannot reach pypi to sync it, and drcode's own
    interpreter carries no pytest/ruff — the project's native venv one
    level up does; the worktree's code is put on PYTHONPATH explicitly,
    so the main checkout's editable install cannot shadow the resolved
    tree), then the interpreter drcode itself runs under. The probed
    `module` (pytest, ruff, …) must really import there — a skeleton or
    partially synced venv falls through to the next option."""
    venv_python = _venv_python(worktree)
    if venv_python is not None and _module_importable(
        [str(venv_python)], module, worktree
    ):
        return [str(venv_python)], False
    if (
        shutil.which("uv") is not None
        and (worktree / "pyproject.toml").is_file()
        and _module_importable(["uv", "run", "python"], module, worktree)
    ):
        return ["uv", "run", "python"], False
    if (main_root := _main_checkout_root(worktree)) is not None:
        main_python = _venv_python(main_root)
        if main_python is not None and _module_importable(
            [str(main_python)], module, worktree
        ):
            return [str(main_python)], True
    if _pytest_importable() and _module_importable([sys.executable], module, worktree):
        return [sys.executable], True
    return None


def _worktree_pythonpath_env(worktree: Path) -> dict[str, str]:
    """Environment for the drcode-interpreter fallback: the WORKTREE's
    code must be what the checks import, never drcode's own checkout
    (an editable install would otherwise shadow the resolved tree)."""
    env = dict(os.environ)
    src = worktree / "src"
    parts = [str(src if src.is_dir() else worktree)]
    if existing := env.get("PYTHONPATH"):
        parts.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    return env


def _venv_prefix(python_cmd: list[str]) -> Path | None:
    """The virtualenv prefix of the plan's interpreter, when it IS a venv
    python. `uv run` plans are excluded: uv itself exports VIRTUAL_ENV and
    prepends the venv's bin to the child's PATH, so node-based discovery
    already lands correctly there."""
    if python_cmd and python_cmd[0] == "uv":
        return None
    bin_dir = Path(python_cmd[0]).parent
    if bin_dir.name not in ("bin", "Scripts"):
        return None
    prefix = bin_dir.parent
    if not (prefix / "pyvenv.cfg").is_file():
        return None
    return prefix


def _venv_env(python_cmd: list[str], base_env: dict[str, str] | None) -> dict[str, str]:
    """Subprocess environment for a tool that does its OWN python
    discovery — the pip `pyright` package is a node wrapper that ignores
    the interpreter `-m pyright` ran under and probes VIRTUAL_ENV / PATH
    instead. Pin the plan's environment explicitly (VIRTUAL_ENV set, the
    venv's bin prepended to PATH); otherwise that discovery can land on
    an interpreter without the project's deps and report phantom
    reportMissingImports for every third-party import (the 9d29e63d
    failure class)."""
    env = dict(base_env) if base_env is not None else dict(os.environ)
    if prefix := _venv_prefix(python_cmd):
        env["VIRTUAL_ENV"] = str(prefix)
        bin_dir = prefix / ("Scripts" if os.name == "nt" else "bin")
        env["PATH"] = os.pathsep.join([str(bin_dir), env.get("PATH", "")])
    return env


def _python_files(worktree: Path) -> list[str]:
    """Tracked .py files of the worktree (git ls-files — the worktree may
    sit on a branch with different content than the main checkout).
    Deduplicated: with a merge parked in the index `git ls-files` lists
    every unmerged path once per STAGE — three entries per conflicted
    file (the 368b22bd command showed `agent_build.py`/`models.py` three
    times each) — so the conflicted set used to be compiled threefold."""
    code, out = _git("ls-files", "*.py", cwd=worktree)
    if code != 0:
        return []
    return list(dict.fromkeys(line for line in out.splitlines() if line.strip()))


def _compile_python(worktree: Path) -> list[str]:
    """Interpreter for the py_compile chunks. In a frozen (PyInstaller)
    bundle `sys.executable` is the drcode binary itself — it CAN run
    `-m py_compile`, but bootstrapping the whole frozen runtime per chunk
    is dramatically slower than a plain interpreter (the 368b22bd round:
    every 400-file chunk timed out on a loaded machine and the round was
    abandoned). Prefer a real interpreter: the worktree's own .venv, the
    main checkout's .venv (an isolated task worktree usually has only a
    skeleton venv), then a PATH python3; the frozen stub stays only as
    the last resort."""
    if not getattr(sys, "frozen", False):
        return [sys.executable]
    candidates: list[Path] = []
    if (venv := _venv_python(worktree)) is not None:
        candidates.append(venv)
    if (main_root := _main_checkout_root(worktree)) is not None and (
        main_python := _venv_python(main_root)
    ) is not None:
        candidates.append(main_python)
    if (path_python := shutil.which("python3")) is not None:
        candidates.append(Path(path_python))
    candidates.append(Path(sys.executable))
    for candidate in candidates:
        if candidate.exists():
            return [str(candidate)]
    return [sys.executable]


def _compile_chunks(
    worktree: Path, py_files: list[str], python_cmd: list[str]
) -> CheckResult:
    """Byte-compile `py_files` in chunks (a single command line with
    thousands of paths can overflow the OS arg limit). A chunk TIMEOUT is
    a FAILED check with an explicit message — never an escaping
    exception: an uncaught `TimeoutExpired` used to bubble into the
    resolver round's generic error path and restart the WHOLE round on
    backoff, burning the entire retry budget on an environmental problem
    no repair round can fix (368b22bd). The per-chunk timeout scales with
    the chunk size (1 s per file, at least `_TIMEOUT`) — a fixed 120 s
    per command is not headroom enough for a cold interpreter on a
    loaded machine."""
    chunk = 400
    ok = True
    output: list[str] = []
    for i in range(0, len(py_files), chunk):
        files = py_files[i : i + chunk]
        timeout = max(_TIMEOUT, len(files))
        try:
            proc = subprocess.run(
                [*python_cmd, "-m", "py_compile", *files],
                cwd=worktree,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
                stdin=subprocess.DEVNULL,
                **child_priority_kwargs(),
            )
        except subprocess.TimeoutExpired:
            ok = False
            output.append(
                f"py_compile timed out after {timeout} s (chunk of "
                f"{len(files)} files, interpreter {python_cmd[0]}) — an "
                "environment problem, not a compile error"
            )
            # Remaining chunks would time out for the same reason.
            break
        if proc.returncode != 0:
            ok = False
            output.append(
                strip_malloc_stack_logging_noise(proc.stdout + proc.stderr).strip()[
                    :4000
                ]
            )
    return CheckResult(
        name="compile (py_compile of tracked .py files)",
        ok=ok,
        output="\n".join(output)[:8000],
    )


def compile_check(worktree: Path) -> CheckResult:
    """The MANDATORY compile check: every tracked .py file must
    byte-compile. Skipped (best-effort) only when the tree tracks no
    Python files at all."""
    py_files = _python_files(worktree)
    if not py_files:
        return CheckResult(
            name="compile (py_compile of tracked .py files)",
            ok=True,
            skipped=True,
            output="no tracked .py files",
        )
    return _compile_chunks(worktree, py_files, _compile_python(worktree))


# The funnel judges the RESULT OF THE MERGE, not pre-existing lint debt in
# service files: `.drcode/` is only partially gitignored (subpaths like
# tasks/, worktrees/ — a user's `workflow.py` sits in the tree), and
# `respect-gitignore` alone does not hide it. `--extend-exclude` keeps
# ruff's default excludes AND hides drcode's own service dir (569b6a8a:
# PLW1510 in .drcode/workflow.py rolled back a correct resolution).
RUFF_CHECK_ARGS = ["-m", "ruff", "check", "--extend-exclude", ".drcode", "."]


def ruff_check(worktree: Path) -> CheckResult:
    """The best-effort ruff check — MUST come from the project's own
    environment: a random PATH binary carries a different default
    ruleset/version and reports phantom failures (e.g. DTZ005 from an old
    ruff) that roll back a correct resolution. Skipped when the project
    has no ruff."""
    plan = _project_python(worktree, "ruff")
    if plan is None:
        return CheckResult(name="ruff check", ok=True, skipped=True)
    cmd, fix_path = plan
    return _run_checked(
        "ruff check",
        [*cmd, *RUFF_CHECK_ARGS],
        worktree,
        # Same pinning as mechanical_checks: tools with their own
        # environment discovery must not land on a foreign interpreter.
        env=_venv_env(cmd, _worktree_pythonpath_env(worktree) if fix_path else None),
    )


def pyright_check(worktree: Path) -> CheckResult:
    """The best-effort pyright check, from the project's own environment
    (same reasoning as ruff). Skipped when the project has none."""
    plan = _project_python(worktree, "pyright")
    if plan is None:
        return CheckResult(name="pyright", ok=True, skipped=True)
    cmd, fix_path = plan
    return _run_checked(
        "pyright",
        [*cmd, "-m", "pyright"],
        worktree,
        timeout=900,
        # Node pyright discovers the environment itself — pin it to the
        # plan's venv (see _venv_env), same as inside mechanical_checks.
        env=_venv_env(cmd, _worktree_pythonpath_env(worktree) if fix_path else None),
    )


def mechanical_checks(
    worktree: Path, paths: list[str] | None = None
) -> list[CheckResult]:
    """Level 1 of the funnel: the tree must at least be sound. The
    conflict-marker scan runs FIRST (a prose-only resolution — the
    a6a6df25 class — must fail here, not after the test suite); the
    compile check is MANDATORY (every file git tracks must byte-compile);
    ruff/pyright run when the tool is available (best-effort — a project
    without them installed is not failed for it). `paths` limits the
    marker scan to the conflicted set; None scans the unmerged index
    entries (or skips when no merge is in progress)."""
    results: list[CheckResult] = [conflict_marker_check(worktree, paths)]
    results.append(compile_check(worktree))
    # ruff/pyright MUST come from the project's own environment: a random
    # PATH binary carries a different default ruleset/version and reports
    # phantom failures (e.g. DTZ005 from an old ruff) that roll back a
    # correct resolution. Skipped (best-effort) when the project has none.
    ruff_plan = _project_python(worktree, "ruff")
    if ruff_plan is not None:
        ruff_cmd, fix_path = ruff_plan
        results.append(
            _run_checked(
                "ruff check",
                [*ruff_cmd, *RUFF_CHECK_ARGS],
                worktree,
                env=_worktree_pythonpath_env(worktree) if fix_path else None,
            )
        )
    else:
        results.append(CheckResult(name="ruff check", ok=True, skipped=True))
    pyright_plan = _project_python(worktree, "pyright")
    if pyright_plan is not None:
        pyright_cmd, fix_path = pyright_plan
        base_env = _worktree_pythonpath_env(worktree) if fix_path else None
        results.append(
            _run_checked(
                "pyright",
                [*pyright_cmd, "-m", "pyright"],
                worktree,
                timeout=900,
                # Node pyright discovers the environment itself — pin it
                # to the plan's venv (see _venv_env).
                env=_venv_env(pyright_cmd, base_env),
            )
        )
    else:
        results.append(CheckResult(name="pyright", ok=True, skipped=True))
    return results


def run_test_suite(worktree: Path, timeout: int = TEST_TIMEOUT) -> CheckResult:
    """Level 2 of the funnel: the project's test suite in the resolved
    tree, run with the project's OWN environment (`_project_python`) —
    never a PATH pytest that cannot even `import drcode`. The xdist
    fan-out is capped at 4 workers (a project whose addopts carry
    `-n auto` would otherwise pin every core). Skipped (never a failure)
    when the project has no tests directory or no usable pytest
    environment at all."""
    if not (worktree / "tests").is_dir():
        return CheckResult(
            name="test suite", ok=True, skipped=True, output="no tests/ directory"
        )
    plan = _project_python(worktree, "pytest")
    if plan is None:
        return CheckResult(
            name="test suite", ok=True, skipped=True, output="pytest unavailable"
        )
    python_cmd, fix_path = plan
    # No `-x`: one broken or flaky test at the head of the alphabet must
    # not mask the results of everything after it (the 10fccdfa incident
    # — a single early failure hid a real regression further down). The
    # full pytest output rides in the CheckResult and reaches the service
    # events via ResolverOutcome.summary().
    args = ["-m", "pytest", "-q"]
    if _module_importable(python_cmd, "xdist", worktree):
        args += ["-n", "4"]
    return _run_checked(
        "test suite (pytest -q)",
        [*python_cmd, *args],
        worktree,
        timeout=timeout,
        env=_worktree_pythonpath_env(worktree) if fix_path else None,
        parse_failed_tests=True,
    )


# -- classification of Level-2 failures (mechanical, no LLM) -----------------------

# Retry and baseline run ONLY the failed node ids (never the full suite),
# each under its own timeout, and only for a bounded number of failures:
# a wide red suite is a regression signal, not something to second-guess.
CLASSIFY_TIMEOUT = 600
MAX_CLASSIFIED_FAILURES = 50

_FAILED_LINE = re.compile(r"^(?:FAILED|ERROR) (\S.*?)(?: - .*)?\s*$")


def parse_failed_test_ids(output: str) -> list[str]:
    """The failed pytest node ids from a `pytest -q` run: the `FAILED` /
    `ERROR` lines of the short test summary (`FAILED tests/a.py::t - msg`;
    a collection error is a bare file id). Deduplicated, in output order.
    Empty when the summary is absent (e.g. addopts `-rN`)."""
    ids: dict[str, None] = {}
    for line in output.splitlines():
        m = _FAILED_LINE.match(line)
        if m is None:
            continue
        node = m.group(1).strip()
        if "::" in node or node.endswith(".py"):
            ids[node] = None
    return list(ids)


@dataclass
class FailureClassification:
    """Verdict over the failed tests of one Level-2 run. `blocking` —
    failed in the resolved tree AND passed (or do not exist) on the base:
    the resolution's problem. `unrelated` — fail on retry AND on the base
    commit of the merge: pre-existing, not the resolution's problem.
    `flaky` — passed on the isolated retry. `note` explains a refusal to
    classify (everything is then `blocking`). `base_sha` / `base_command` /
    `base_output` are the evidence of the baseline run (the commit, the
    exact pytest command and its captured output) — filled only when
    the baseline actually ran; the mechanical bug report of the
    `unrelated` failures is built from them."""

    blocking: list[str] = field(default_factory=list)
    unrelated: list[str] = field(default_factory=list)
    flaky: list[str] = field(default_factory=list)
    note: str = ""
    base_sha: str = ""
    base_command: str = ""
    base_output: str = ""


def _pytest_ids_command(
    python_cmd: list[str], worktree: Path, ids: list[str]
) -> list[str]:
    args = ["-m", "pytest", "-q"]
    if _module_importable(python_cmd, "xdist", worktree):
        # Neutralize a project's addopts `-n auto`: a handful of ids
        # does not deserve a worker fan-out.
        args += ["-n", "0"]
    return [*python_cmd, *args, *ids]


def _run_pytest_ids(
    python_cmd: list[str],
    cwd: Path,
    env: dict[str, str] | None,
    ids: list[str],
    timeout: int,
) -> tuple[int | None, set[str]]:
    """One isolated pytest run over `ids`: (returncode, failed ids). The
    returncode is None when the run could not run / timed out. Only
    returncode 0/1 means the tests were actually executed."""
    code, out = _run_capture(
        _pytest_ids_command(python_cmd, cwd, ids), cwd, timeout, env
    )
    if code is None:
        return None, set()
    if code == 4 or code not in (0, 1):
        return code, set()
    return code, set(parse_failed_test_ids(out))


@dataclass
class _BaseRun:
    """The baseline run of `_failing_on_base`: the failed ids (None = the
    baseline could not be judged) and the captured pytest output of the
    last run (the evidence of an auto-filed bug report)."""

    failed: set[str] | None
    output: str = ""


def _failing_on_base(
    python_cmd: list[str],
    base_tree: Path,
    project_tree: Path,
    ids: list[str],
    timeout: int,
) -> _BaseRun:
    """The ids (of `ids`) that FAIL in `base_tree`; `failed` is None when
    the baseline could not be judged. Ids whose file does not exist there
    (a test the task added) simply do not fail on the base; ids pytest
    cannot find inside an existing file are dropped after one `not found`
    round."""
    candidates = [i for i in ids if (base_tree / i.split("::")[0]).exists()]
    cmd_python = python_cmd
    if python_cmd[:2] == ["uv", "run"]:
        # The base tree has no synced environment of its own: borrow the
        # resolved tree's (never sync a fresh one).
        cmd_python = [
            "uv",
            "run",
            "--project",
            str(project_tree),
            "--no-sync",
            *python_cmd[2:],
        ]
    # The BASE code must be what is imported, never an editable install
    # pointing at the resolved tree.
    env = _worktree_pythonpath_env(base_tree)
    out = ""
    for _ in range(2):
        if not candidates:
            return _BaseRun(set(), out)
        cmd = _pytest_ids_command(cmd_python, base_tree, candidates)
        code, out = _run_capture(cmd, base_tree, timeout, env)
        if code in (0, 1):
            failed = set(parse_failed_test_ids(out))
            if code == 1 and not failed:
                return _BaseRun(None, out)
            return _BaseRun(failed, out)
        if code != 4:
            return _BaseRun(None, out)
        missing = {
            i
            for i in candidates
            for line in out.splitlines()
            if line.startswith("ERROR: not found:") and line.rstrip().endswith(i)
        }
        if not missing:
            return _BaseRun(None, out)
        candidates = [i for i in candidates if i not in missing]
    return _BaseRun(None, out)


def classify_test_failures(
    worktree: Path,
    tests: CheckResult,
    timeout: int = CLASSIFY_TIMEOUT,
    base_ref: str = "MERGE_HEAD",
) -> FailureClassification:
    """Mechanically sort the failures of a failed Level-2 run (`tests`,
    from `run_test_suite` on `worktree`): (1) an isolated retry of just
    the failed node ids in the resolved tree drops the flakes; (2) the
    same ids run on the base commit of the merge (`base_ref`, default
    MERGE_HEAD) in a temporary detached worktree — a failure there is
    pre-existing (`unrelated`). Everything else is `blocking`. Never
    raises and never guesses: anything it cannot judge (no parsed ids,
    too many failures, no environment, timeouts, no base commit) leaves
    ALL the failures `blocking`."""
    ids = list(tests.failed_tests)
    if not ids:
        return FailureClassification(note="no failed test ids in the pytest output")
    if len(ids) > MAX_CLASSIFIED_FAILURES:
        return FailureClassification(
            blocking=ids,
            note=f"{len(ids)} failures exceed the classification cap "
            f"({MAX_CLASSIFIED_FAILURES})",
        )
    plan = _project_python(worktree, "pytest")
    if plan is None:
        return FailureClassification(blocking=ids, note="pytest unavailable")
    python_cmd, fix_path = plan
    code, failed_again = _run_pytest_ids(
        python_cmd,
        worktree,
        _worktree_pythonpath_env(worktree) if fix_path else None,
        ids,
        timeout,
    )
    if code not in (0, 1) or (code == 1 and not failed_again):
        return FailureClassification(blocking=ids, note="the isolated retry failed")
    flaky = [i for i in ids if i not in failed_again]
    persistent = [i for i in ids if i in failed_again]
    if not persistent:
        return FailureClassification(flaky=flaky)
    rc, sha = _git("rev-parse", "--verify", f"{base_ref}^{{commit}}", cwd=worktree)
    sha = sha.strip().splitlines()[-1] if sha.strip() else ""
    if rc != 0 or not sha:
        return FailureClassification(
            blocking=persistent, flaky=flaky, note=f"no base commit ({base_ref})"
        )
    tmp = Path(tempfile.mkdtemp(prefix="drcode-baseline-"))
    try:
        rc, msg = _git("worktree", "add", "--detach", str(tmp), sha, cwd=worktree)
        if rc != 0:
            return FailureClassification(
                blocking=persistent,
                flaky=flaky,
                note=f"baseline worktree failed: {msg[:200]}",
            )
        try:
            base_run = _failing_on_base(python_cmd, tmp, worktree, persistent, timeout)
        finally:
            _git("worktree", "remove", "--force", str(tmp), cwd=worktree)
    except Exception as e:  # noqa: BLE001 - classification must never kill the funnel
        return FailureClassification(
            blocking=persistent, flaky=flaky, note=f"baseline error: {e}"
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        _git("worktree", "prune", cwd=worktree)
    on_base = base_run.failed
    if on_base is None:
        return FailureClassification(
            blocking=persistent, flaky=flaky, note="the baseline run was inconclusive"
        )
    unrelated = [i for i in persistent if i in on_base]
    return FailureClassification(
        blocking=[i for i in persistent if i not in on_base],
        unrelated=unrelated,
        flaky=flaky,
        base_sha=sha,
        base_command=(
            shlex.join(_pytest_ids_command(python_cmd, worktree, unrelated))
            if unrelated
            else ""
        ),
        base_output=base_run.output,
    )


# -- mechanical bug report of the foreign (pre-existing) failures -----------------

# Tail of the baseline pytest output carried into the bug report.
BUG_REPORT_OUTPUT_TAIL = 3000
# How many node ids the report title names before folding the rest into "+N".
BUG_REPORT_TITLE_IDS = 3


def resolver_touched_paths(worktree: Path, triage_paths: Iterable[str]) -> set[str]:
    """Every path the resolution touches — the triage set (the conflicted
    files) plus the whole diff of the resolved tree against OUR side
    (`HEAD` = the task branch tip while the merge is parked): staged
    (the base side's clean merges and the staged resolutions), unstaged
    (the resolver's edits) and untracked files. A test living in one of
    these files is affected by the resolution — never "foreign"."""
    touched = {p for p in triage_paths}
    touched.update(
        path for _, path in worktree_status(worktree) if not _is_cache_path(path)
    )
    code, out = _git("diff", "--name-only", "HEAD", cwd=worktree)
    if code == 0:
        touched.update(line.strip() for line in out.splitlines() if line.strip())
    return touched


def failed_test_file(node_id: str) -> str:
    """The test FILE of a pytest node id (`tests/a.py::t[x]` → `tests/a.py`)."""
    return node_id.split("::", 1)[0].strip()


def split_foreign_failures(
    unrelated: Iterable[str], touched: set[str]
) -> tuple[list[str], list[str]]:
    """Split pre-existing failures into (foreign, affected): `affected`
    ones live in a file the resolution touched (see
    `resolver_touched_paths`) and are never filed as a mechanical bug
    report."""
    foreign: list[str] = []
    affected: list[str] = []
    for node_id in unrelated:
        (affected if failed_test_file(node_id) in touched else foreign).append(node_id)
    return foreign, affected


def report_mentions_all(texts: Iterable[str], node_ids: Iterable[str]) -> bool:
    """True when EVERY node id occurs in the joined `texts` (a candidate
    bug report's title + prompts) — the mechanical dedup test: such a
    report already covers these failures."""
    blob = "\n".join(texts)
    ids = list(node_ids)
    return bool(ids) and all(i in blob for i in ids)


def foreign_failures_title(task_id: str, node_ids: list[str]) -> str:
    """The bug-report title: `Упавшие тесты, не относящиеся к резолверу
    <task-id>: <first node ids>` (the rest folds into `+N`)."""
    shown = ", ".join(node_ids[:BUG_REPORT_TITLE_IDS])
    more = len(node_ids) - BUG_REPORT_TITLE_IDS
    if more > 0:
        shown += f" (+{more})"
    return f"Упавшие тесты, не относящиеся к резолверу {task_id}: {shown}"


def foreign_failures_description(
    task_id: str,
    node_ids: list[str],
    command: str,
    base_sha: str,
    output: str,
) -> str:
    """The bug-report body, assembled mechanically: the failed node ids
    (one `- <id>` line each — the dedup key), the exact repro command, the
    commit it was reproduced on and the tail of the pytest output."""
    ids = "\n".join(f"- {i}" for i in node_ids)
    tail = output.strip()[-BUG_REPORT_OUTPUT_TAIL:]
    on_commit = f" (commit {base_sha[:12]})" if base_sha else ""
    parts = [
        (
            f"These tests fail on the base commit of the merge resolved for "
            f"task #{task_id}{on_commit} and are NOT related to that "
            f"resolution (their files are not in the conflict triage set nor "
            f"in the resolved tree's diff against the task branch). Filed "
            f"mechanically by the resolver funnel."
        ),
        f"Failed tests:\n{ids}",
        f"Reproduce:\n```\n{command}\n```",
    ]
    if tail:
        parts.append(f"Tail of the pytest output:\n```\n{tail}\n```")
    return "\n\n".join(parts)


def _pytest_importable() -> bool:
    try:
        import pytest  # noqa: F401
    except ImportError:
        return False
    return True


def failed_names(results: list[CheckResult]) -> list[str]:
    """The names of the checks that actually failed (a skipped check
    never counts — it reports the absence of tooling, not a failure)."""
    return [c.name for c in results if not c.ok and not c.skipped]


# -- manual verification report ----------------------------------------------------


def verify_report_path(project_root: Path, task_id: str) -> Path:
    """Where the manual verification report of `task_id` is persisted —
    next to the engine's triage report (`merge_engine.report_path`).
    Rewritten on every manual `v` run of the ConflictScreen; survives
    the screen being closed."""
    return merge_engine.report_path(project_root, task_id).with_name(
        f"{task_id}-verify.txt"
    )


def format_verify_report(checks: list[CheckResult], tests: CheckResult) -> str:
    """The human-readable full report of one manual verification run
    (the ConflictScreen's `v` funnel) — modeled on
    `ResolverOutcome.summary()`: the verdict, one status line per check,
    then every check's full captured output."""
    all_checks = [*checks, tests]
    ok = all(c.ok for c in all_checks)
    lines = [f"Conflict resolution verification: {'PASSED' if ok else 'FAILED'}"]
    failed = failed_names(all_checks)
    if failed:
        lines.append(f"failed checks: {', '.join(failed)}")
    for c in all_checks:
        lines.append("")
        lines.append(c.line)
        if c.output:
            lines.append(textwrap.indent(c.output, "    "))
    return "\n".join(lines) + "\n"


def save_verify_report(
    project_root: Path,
    task_id: str,
    checks: list[CheckResult],
    tests: CheckResult,
) -> Path | None:
    """Persist the verification report (atomically, like the engine's
    triage report); best-effort — None on failure."""
    path = verify_report_path(project_root, task_id)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".txt.tmp")
        tmp.write_text(format_verify_report(checks, tests), encoding="utf-8")
        tmp.replace(path)
        return path
    except OSError:
        return None


# -- check timings (ETA history for the interactive funnel) -------------------------


def check_timings_path(project_root: Path, task_id: str) -> Path:
    """Where the rolling per-check durations of `task_id` are persisted —
    next to the verify report (`<task-id>-verify-timings.json`). Keyed by
    the short stage key the interactive funnel uses (compile / ruff /
    pyright / pytest), valued in seconds."""
    return merge_engine.report_path(project_root, task_id).with_name(
        f"{task_id}-verify-timings.json"
    )


def _load_timings(path: Path) -> dict[str, float]:
    """The persisted rolling averages from one timings file; an empty
    dict (missing / corrupted file — skipped, never fatal) means no
    history yet."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {
        str(key): float(value)
        for key, value in data.items()
        if isinstance(value, int | float) and value > 0
    }


def _save_timings(path: Path, timings: dict[str, float]) -> dict[str, float]:
    """Merge one run's measured durations into the persisted rolling
    averages of `path` (weight 0.7 old / 0.3 new) and write the file back
    atomically. Best-effort: any failure is swallowed — the ETA history
    is a UX nicety, never worth crashing over. Returns the merged
    averages."""
    try:
        old = _load_timings(path)
        merged = {
            **old,
            **{
                key: old.get(key, measured) * 0.7 + measured * 0.3
                for key, measured in timings.items()
                if measured > 0
            },
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(merged), encoding="utf-8")
        tmp.replace(path)
        return merged
    except (OSError, ValueError):
        return {}


def load_check_timings(project_root: Path, task_id: str) -> dict[str, float]:
    """The persisted rolling averages of the task's past check durations;
    an empty dict (missing / corrupted file — skipped, never fatal) means
    no history yet and the funnel falls back to its defaults."""
    return _load_timings(check_timings_path(project_root, task_id))


def save_check_timings(
    project_root: Path, task_id: str, timings: dict[str, float]
) -> dict[str, float]:
    """Merge one run's measured per-check durations into the persisted
    rolling averages (weight 0.7 old / 0.3 new) and write the file back
    atomically. Best-effort: any failure is swallowed — the ETA history
    is a UX nicety, never worth crashing over. Returns the merged
    averages."""
    return _save_timings(check_timings_path(project_root, task_id), timings)


def prepare_timings_path(project_root: Path, task_id: str) -> Path:
    """Where the rolling per-STEP durations of the task's prepare phase
    are persisted — next to the triage report
    (`<task-id>-prepare-timings.json`, same format as the check
    timings). Keyed by the short step key the ConflictScreen's prepare
    panel uses (worktree / merge / triage / auto-resolve), valued in
    seconds."""
    return merge_engine.report_path(project_root, task_id).with_name(
        f"{task_id}-prepare-timings.json"
    )


def load_prepare_timings(project_root: Path, task_id: str) -> dict[str, float]:
    """The persisted rolling averages of the task's past prepare-step
    durations; empty when there is no history yet (the prepare panel
    falls back to its conservative defaults)."""
    return _load_timings(prepare_timings_path(project_root, task_id))


def save_prepare_timings(
    project_root: Path, task_id: str, timings: dict[str, float]
) -> dict[str, float]:
    """Merge one prepare run's measured per-step durations into the
    persisted rolling averages (same format and weighting as the check
    timings). Best-effort — a failure just drops the ETA history."""
    return _save_timings(prepare_timings_path(project_root, task_id), timings)


@dataclass
class ReviewChunk:
    """One window-sized slice of the intent-preservation review: the diff
    payloads of a SUBSET of the conflicted paths, both sides. A multi-chunk
    review runs the reviewer once per chunk and folds the verdicts
    (`aggregate_review_verdicts`)."""

    paths: list[str]
    ours: str
    theirs: str


def review_diffs(
    worktree: Path, paths: list[str], cap: int = REVIEW_DIFF_CHAR_CAP
) -> tuple[str, str]:
    """The legacy single-payload form of the level-3 diffs:
    (diff(resolved, ours), diff(resolved, theirs)) limited to the
    conflicted paths. "ours" is HEAD (the task branch), "theirs"
    MERGE_HEAD (the base branch) of the in-progress merge. Each side is
    capped at `cap` chars with an explicit truncation marker — the
    reviewer must know when it sees a partial picture. The pipeline uses
    the window-aware `review_diff_chunks` instead; this shape remains the
    unknown-window fallback and a stable API for diagnostics."""
    ours = _git("diff", "HEAD", "--", *paths, cwd=worktree)[1]
    theirs = _git("diff", "MERGE_HEAD", "--", *paths, cwd=worktree)[1]
    return (_cap(ours, cap), _cap(theirs, cap))


def review_char_budget(max_context_tokens: int) -> int:
    """Combined character budget (BOTH diff sides together) for one review
    chunk, derived from the reviewer model's context window: the window
    minus the non-diff overhead (system prompt, resolver report, verdict
    output), times the `len/4` chars-per-token heuristic of
    `context_layout` and a safety margin. An unknown/zero window falls
    back to the legacy per-side `REVIEW_DIFF_CHAR_CAP`."""
    window = max(0, max_context_tokens)
    if window <= 0:
        return REVIEW_DIFF_CHAR_CAP * 2
    usable_tokens = int((window - _REVIEW_OVERHEAD_TOKENS) * _REVIEW_SAFETY_MARGIN)
    if usable_tokens <= 0:
        return REVIEW_DIFF_CHAR_CAP * 2
    return usable_tokens * 4


def plan_review_chunks(path_sizes: dict[str, int], budget: int) -> list[list[str]]:
    """Greedy packing of the conflicted paths into review chunks. Paths
    keep the given (triage report's) order and are grouped while the
    chunk's combined diff size fits `budget`; a path whose diffs alone
    overflow it gets a chunk of its own (its diffs are truncated at
    payload build time, see `review_diff_chunks`)."""
    if budget <= 0:
        budget = REVIEW_DIFF_CHAR_CAP * 2
    groups: list[list[str]] = []
    current: list[str] = []
    current_size = 0
    for path, size in path_sizes.items():  # dict insertion order = given order
        if current and current_size + size > budget:
            groups.append(current)
            current, current_size = [], 0
        current.append(path)
        current_size += size
    if current:
        groups.append(current)
    return groups


def review_diff_chunks(
    worktree: Path, paths: list[str], budget: int
) -> list[ReviewChunk]:
    """The level-3 payloads, window-aware: the conflicted paths are
    grouped into chunks whose combined diffs (both sides) fit `budget`
    characters — one chunk is one self-contained reviewer prompt. A
    single path whose diffs alone overflow the budget forms its own chunk
    with each side truncated at half the budget (explicit marker — the
    reviewer must know it sees a partial picture)."""
    if budget <= 0:
        budget = REVIEW_DIFF_CHAR_CAP * 2
    diffs: dict[str, tuple[str, str]] = {}
    sizes: dict[str, int] = {}
    for path in paths:
        ours = _git("diff", "HEAD", "--", path, cwd=worktree)[1]
        theirs = _git("diff", "MERGE_HEAD", "--", path, cwd=worktree)[1]
        diffs[path] = (ours, theirs)
        sizes[path] = len(ours) + len(theirs)
    chunks = []
    for group in plan_review_chunks(sizes, budget):
        ours = "".join(diffs[p][0] for p in group)
        theirs = "".join(diffs[p][1] for p in group)
        if len(ours) + len(theirs) > budget:
            half = budget // 2
            ours = _cap(ours, half)
            theirs = _cap(theirs, half)
        chunks.append(ReviewChunk(paths=group, ours=ours, theirs=theirs))
    return chunks


def aggregate_review_verdicts(
    results: list[tuple[str, str]],
) -> tuple[str, str]:
    """Fold the per-chunk review (label, report) pairs into one verdict:
    any 'lost' chunk fails the review (the report carries every chunk
    that found a loss), otherwise any 'unsure' blocks the auto-commit,
    otherwise the resolution is 'intact'. Reports are joined with blank
    lines; an empty result list can never read as a pass."""
    lost = [report for label, report in results if label == "lost"]
    unsure = [report for label, report in results if label == "unsure"]
    if lost:
        chosen = lost
    elif unsure:
        chosen = unsure
    else:
        chosen = [report for _, report in results]
    report = "\n\n".join(r.strip() for r in chosen if r.strip())
    if not results:
        return "unsure", "the review produced no chunk verdicts"
    return ("lost" if lost else "unsure" if unsure else "intact"), report


def _cap(text: str, cap: int) -> str:
    if len(text) <= cap:
        return text
    return text[:cap] + f"\n… [truncated at {cap} chars — the review diff is partial]"


# -- scope guard -------------------------------------------------------------------
# The c3b17718 incident: the resolver agent edited a file OUTSIDE the triage
# report's set (ported a foreign feature into the resolution round). The
# funnel measured only the conflicted paths, the concluding commit staged
# only them — the foreign edit stayed uncommitted in the worktree and
# blocked the accept hook hours later ("the worktree has uncommitted
# changes"), with the cause recoverable only from the transcript. These
# helpers let the pipeline detect out-of-scope worktree changes before the
# verdict is applied and name any leftover tail at every round end.


# Tool-cache paths a test/tool run creates inside the worktree — never
# counted as the resolver's doing (the funnel's pytest and the agent's own
# probe runs would otherwise trip the scope guard / the hygiene report).
_CACHE_PATH_PREFIXES = (
    "__pycache__/",
    ".pytest_cache/",
    ".ruff_cache/",
    ".mypy_cache/",
    ".hypothesis/",
    "htmlcov/",
    ".coverage",
)


def _is_cache_path(rel: str) -> bool:
    return rel.startswith(_CACHE_PATH_PREFIXES)


def worktree_status(worktree: Path) -> list[tuple[str, str]]:
    """The `(XY, path)` entries of `git status --porcelain` (with all
    untracked files): XY is the two-character status (`X` — the index
    side, `Y` — the worktree side, `??` — untracked). Empty when git
    fails; rename entries contribute their new path."""
    code, out = _git("status", "--porcelain", "--untracked-files=all", cwd=worktree)
    entries: list[tuple[str, str]] = []
    if code != 0:
        return entries
    for line in out.splitlines():
        if len(line) < 4:
            continue
        body = line[3:]
        if " -> " in body:
            body = body.split(" -> ", 1)[1]
        entries.append((line[:2], body.strip()))
    return entries


def dirty_paths(worktree: Path) -> set[str]:
    """Every path with a staged, unstaged or untracked change, from
    `worktree_status`. Serves as the round baseline (captured before the
    agent works) — whatever is dirty THEN predates the resolver."""
    return {path for _, path in worktree_status(worktree)}


def out_of_scope_changes(
    worktree: Path,
    allowed: Iterable[str],
    baseline: Iterable[str] = (),
) -> list[str]:
    """The paths the resolver touched OUTSIDE the conflicted set
    `allowed` (the c3b17718 incident class — silently unverified by the
    funnel, silently left uncommitted by the concluding commit).

    Authorship is inferred from the index discipline: the resolver agent
    never touches the index, so

    - an UNSTAGED worktree change (Y ≠ ' ') outside `allowed` is the
      resolver's doing, whatever the baseline says — a resumed round
      must still answer for the interrupted attempt's edits;
    - an index-only staged change (`X `) outside `allowed` is the merge
      machinery deploying the base side's clean merges — legitimate,
      UNLESS the path was not yet dirty in `baseline` (captured before
      the agent round): then someone staged it mid-round (run_bash);
    - an untracked path counts unless it is in `baseline` (pre-existing
      files are not the resolver's doing) or a tool-cache artifact.

    Returns a sorted list; empty = nothing out of scope."""
    allowed_set = set(allowed)
    baseline_set = set(baseline)
    extra: set[str] = set()
    for code, path in worktree_status(worktree):
        if path in allowed_set or _is_cache_path(path):
            continue
        if code == "??":
            if path not in baseline_set:
                extra.add(path)
        elif code[1] != " " or path not in baseline_set:
            extra.add(path)
    return sorted(extra)


# -- outcome -----------------------------------------------------------------------


def stage_resolved(worktree: Path, paths: list[str]) -> tuple[bool, str]:
    """Stage the resolved conflict paths (`git add -- <paths>`) so the
    concluding commit can proceed: `merge_engine.finish` refuses while
    unmerged index entries remain, and the resolver agent — by design —
    never touches the index (the resolved files would otherwise stay
    unmerged no matter how clean the worktree is). The pipeline calls
    this AFTER the full verification funnel has passed; `git add` stages
    a deletion too, so agent-chosen removals resolve correctly. Returns
    (ok, git output)."""
    if not paths:
        return True, ""
    code, out = _git("add", "--", *paths, cwd=worktree)
    return code == 0, out[:1000]


def conclude(worktree: Path, message: str) -> tuple[bool, str]:
    """Commit the verified resolution (`git commit` of the merge in
    progress). Refuses while unmerged paths remain — the caller must have
    verified first AND staged the resolved paths (`stage_resolved`)."""
    return merge_engine.finish(worktree, message)


def restore_conflict(
    project_root: Path,
    task_id: str,
    worktree: Path,
    base_branch: str,
    extra_paths: Iterable[str] = (),
) -> bool:
    """Roll a FAILED attempt back to the PRISTINE conflicted state: abort
    the in-progress merge (the resolver's edits are discarded — a failed
    verification must not leave a half-resolved, half-verified tree
    behind) and re-run the reversed merge, which redeploys the conflict
    with fresh zdiff3 markers and a fresh triage. rerere has not recorded
    anything at this point (nothing was committed), so the redeploy is
    faithful. Returns True when the worktree again holds the parked
    conflict.

    `git merge --abort` resets only the paths the merge itself touched —
    the resolver's edits OUTSIDE that set (scope expansion, post-
    resolution fixes to already-resolved paths) survive it as uncommitted
    changes and then block the next merge / pollute the parked conflict
    (the 9c3236e8 incident). The worktree is per-task — nothing but the
    parked conflict and the resolver's own round may live there — so
    after the abort the tracked state is hard-reset to the branch tip
    and untracked leftovers are cleaned from the conflicted paths and
    `extra_paths` (the round's scope violations, when the caller knows
    them)."""
    unmerged = (
        merge_engine.unmerged_paths(worktree)
        if merge_engine.in_progress(worktree)
        else []
    )
    if unmerged:
        merge_engine.abort(worktree)
    _git("reset", "--hard", cwd=worktree)
    for path in {*unmerged, *extra_paths}:
        _git("clean", "-fd", "--", path, cwd=worktree)
    report = prepare(project_root, task_id, worktree, base_branch)
    return bool(report.ok and report.conflicted)


@dataclass
class ResolverOutcome:
    """The full, human-readable funnel report the pipeline logs into the
    task's service events (both on success and on failure)."""

    verdict: str  # "resolved" | "needs-human"
    agent_resolved: bool = False
    agent_report: str = ""
    checks: list[CheckResult] = field(default_factory=list)
    tests: CheckResult | None = None
    review_verdict: str = ""  # "intact" | "lost" | "unsure" | "" (not run)
    review_report: str = ""
    # Paths the resolver changed outside the conflicted set (the scope
    # guard, c3b17718): the round is rejected outright, the files are
    # named here and in the service events — never silently absorbed.
    scope_violations: list[str] = field(default_factory=list)
    committed: bool = False
    # Level-2 failure classification (`classify_test_failures`): tests that
    # failed in the resolved tree but ALSO fail on the merge's base commit
    # (pre-existing — they do not block), flakes that passed an isolated
    # retry, and the regressions that still block.
    unrelated_failures: list[str] = field(default_factory=list)
    flaky_failures: list[str] = field(default_factory=list)
    blocking_failures: list[str] = field(default_factory=list)
    classification_note: str = ""
    # Evidence of the baseline run behind `unrelated_failures` (see
    # FailureClassification) — the raw material of the mechanical bug report.
    base_sha: str = ""
    base_command: str = ""
    base_output: str = ""
    # True when every failed test was classified away (unrelated/flaky):
    # the suite's raw FAILED result then no longer blocks the funnel.
    tests_cleared: bool = False

    @property
    def tests_failed(self) -> bool:
        """The test suite failed in a way that blocks the resolution."""
        return (
            self.tests is not None
            and not self.tests.ok
            and not self.tests.skipped
            and not self.tests_cleared
        )

    def apply_classification(self, c: FailureClassification) -> None:
        self.unrelated_failures = list(c.unrelated)
        self.flaky_failures = list(c.flaky)
        self.blocking_failures = list(c.blocking)
        self.classification_note = c.note
        self.base_sha = c.base_sha
        self.base_command = c.base_command
        self.base_output = c.base_output
        self.tests_cleared = not c.blocking and bool(c.unrelated or c.flaky)

    def summary(self) -> str:
        lines = [f"Conflict resolution: {self.verdict}"]
        # When the funnel rejected the attempt, the agent's "resolved"
        # claim must not read as success on its own (the a6a6df25
        # incident: an optimistic weave description right above the
        # FAILED line) — couple the claim to its rejection explicitly.
        rejected = self.agent_resolved and self.verdict != "resolved"
        lines.append(
            "resolver agent: "
            + ("resolved" if self.agent_resolved else "did NOT resolve")
            + (" (claim REJECTED by the verification below)" if rejected else "")
        )
        if self.agent_report:
            lines.append(f"resolver report:\n{self.agent_report[:4000]}")
        for c in self.checks:
            lines.append(c.line)
        if self.tests is not None:
            lines.append(self.tests.line)
            # A bare "test suite: FAILED" is undiagnosable in the service
            # events (the 10fccdfa incident: the tree had to be recovered
            # from dangling git objects to see WHICH test failed) — always
            # carry the pytest output of a failed run.
            if not self.tests.ok and not self.tests.skipped and self.tests.output:
                lines.append(f"test output:\n{self.tests.output}")
            if self.unrelated_failures:
                lines.append(
                    "unrelated pre-existing test failures (also fail on the "
                    "merge's base commit — NOT blocking):\n"
                    + "\n".join(f"- {t}" for t in self.unrelated_failures)
                )
            if self.flaky_failures:
                lines.append(
                    "flaky test failures (passed an isolated retry — NOT "
                    "blocking):\n" + "\n".join(f"- {t}" for t in self.flaky_failures)
                )
            if self.blocking_failures:
                lines.append(
                    "blocking test failures (pass on the base commit):\n"
                    + "\n".join(f"- {t}" for t in self.blocking_failures)
                )
            if self.classification_note:
                lines.append(f"failure classification: {self.classification_note}")
        if self.review_verdict:
            lines.append(f"intent review: {self.review_verdict}")
        if self.review_report:
            lines.append(f"review report:\n{self.review_report[:4000]}")
        if self.scope_violations:
            lines.append(
                "SCOPE EXPANSION — files changed outside the conflicted "
                "set (never verified, never committed):\n"
                + "\n".join(f"- {p}" for p in self.scope_violations)
            )
        lines.append("committed" if self.committed else "NOTHING committed")
        return "\n".join(lines)
