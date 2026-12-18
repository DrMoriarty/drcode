"""Long-lived background shell jobs started by `run_bash(background=True)`.

A background job is a shell command drcode spawns DETACHED from the agent
run: `run_bash` returns a handle immediately (no LLM request is spent on
polling), the command's output streams into a scratch file, and the job's
completion is delivered back into the agent's pipeline by a done-callback —
the wake appends a short summary (exit code + capped output tail) to the
task's `pending_input`, from where `promote_next` lifts the run with the
full history. The full output stays in the scratch file; only the tail
enters the context.

Lifecycle and the invariants behind it:

- ONE active job per task (user-approved constraint): a second
  `run_bash(background=True)` while one is running is refused.
- The job's process group stays under the ordinary `check_command` guards
  (the guard runs BEFORE the spawn, in `tools.run_bash`, exactly as for a
  foreground command) and is killed by THIS module when the job completes —
  the shell's death leaves grandchildren (daemons, watchers) in the group,
  and a best-effort `killpg` at completion takes them down. This replaces
  the foreground path's group kill: a background job is never killed by
  `run_bash`'s timeout machinery.
- The wake seam is injected, not imported: the job carries a `wake`
  callable built by the pipeline layer (`core.pipeline_agent_run`), which
  owns the event loop and the run registry. This module stays UI-neutral
  and manager-free — a job outlives the run that spawned it, so holding a
  manager or deps reference here would pin app state for the job's whole
  (possibly hours-long) life.
- Jobs are IN-PROCESS: an app restart loses the watcher, and the spawned
  process may keep running unwatched. Jobs do NOT resurrect — at the
  task's next activation a manifest sweep reports the leftovers as a
  service event (the OrphanedToolThread pattern: visibility, not recovery).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import signal
import sys
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .tools import MAX_TOOL_OUTPUT, scratch_dir, strip_malloc_stack_logging_noise

# The wake callable the pipeline layer injects into every job: called with
# (job, summary) when the job's process exits — on the event loop (the
# watcher coroutine runs there; the callable itself defers onto the loop
# with `call_soon_threadsafe` where it needs to). Never raises into the
# watcher: a wake failure is logged, the job's result stays in its file.
Wake = Callable[["BackgroundJob", str], None]

# Where the per-job artifacts live inside the task's scratch directory.
JOBS_DIRNAME = "background"

# The wake summary's output-tail cap. The full output file can be gigabytes;
# the pending-input summary must stay a context-tail-sized slice (the same
# budget as one foreground run_bash result).
SUMMARY_TAIL_CHARS = MAX_TOOL_OUTPUT


@dataclass
class BackgroundJob:
    """One detached shell command of one task.

    `id` is the handle the model sees (`bg-<hex>`); `output_path` is the
    scratch file the process's stdout+stderr stream into; `manifest_path`
    is the on-disk record the restart sweep reads (removed at completion).
    `wake` is the pipeline-injected completion callback (None in probe
    builds and plain tool-level tests — the result stays readable through
    `check_background` regardless).
    """

    id: str
    task_id: str
    command: str
    output_path: Path
    manifest_path: Path
    process: asyncio.subprocess.Process
    started_at: float = field(default_factory=time.monotonic)
    finished: bool = False
    exit_code: int | None = None
    killed: bool = False
    wake: Wake | None = None
    # The hard-sandbox plan whose profile file must outlive the spawn
    # (the child reads it at exec time) — cleaned up at completion.
    sandbox_plan: Any = None
    # Watcher bookkeeping: keeps the asyncio task referenced (an unreferenced
    # task can be garbage-collected mid-await) and marks the registry entry
    # consumed by `check_background` (the result was already returned to a
    # live run — nothing will wake).
    watcher: asyncio.Task[None] | None = None
    delivered: bool = False
    # The wake must not fire for a job whose result already reached a live
    # run through check_background (and vice versa — the check strips the
    # queued copy when the wake was faster).
    consumed: bool = False


_LOCK = threading.Lock()
# job id → job. Entries are removed when consumed by check_background,
# replaced by a new spawn, or killed-and-delivered; a finished-but-unread
# job stays queryable for the run that owns it.
_JOBS: dict[str, BackgroundJob] = {}
# task id → the task's current job id (the one-handle rule; also the
# check_background lookup key so a stale handle of a replaced job reads
# as unknown).
_TASK_JOBS: dict[str, str] = {}
# Watcher tasks kept alive for the registry (see BackgroundJob.watcher).
_WATCHERS: set[asyncio.Task[None]] = set()
# Manifests already reported as restart orphans (report once per id).
_REPORTED_ORPHANS: set[str] = set()


def active_job(task_id: str) -> BackgroundJob | None:
    """The task's running background job, if any."""
    with _LOCK:
        job_id = _TASK_JOBS.get(task_id)
        job = _JOBS.get(job_id) if job_id else None
        if job is None or job.finished:
            return None
        return job


def current_job(task_id: str) -> BackgroundJob | None:
    """The task's current job — running OR finished-but-unconsumed.

    A finished entry stays registered until check_background returns its
    result to a live run (result_reply) or a new spawn replaces it, so this
    is the run-epilogue's park test: while an entry exists, the job's story
    is not over — either the process still runs, or its summary has not
    reached the model yet."""
    with _LOCK:
        job_id = _TASK_JOBS.get(task_id)
        return _JOBS.get(job_id) if job_id else None


def get_job(task_id: str, job_id: str) -> BackgroundJob | None:
    """The task's job by handle (finished jobs stay readable until
    consumed or replaced)."""
    with _LOCK:
        if _TASK_JOBS.get(task_id) != job_id:
            return None
        return _JOBS.get(job_id)


def jobs_dir(task_id: str) -> Path:
    """The task's background-job directory inside its scratch area."""
    return scratch_dir(task_id) / JOBS_DIRNAME


# -- spawn ---------------------------------------------------------------------


async def spawn(
    task_id: str,
    command: str,
    env: dict[str, str],
    cwd: Path,
    *,
    wake: Wake | None = None,
    sandbox_plan: Any = None,
    spawn_kwargs: dict[str, Any] | None = None,
) -> tuple[BackgroundJob, str]:
    """Start a detached shell command and return (job, handle text) at once.

    The caller (`tools.run_bash`'s background branch) has already run the
    command guards and built the sanitized env; this only spawns, registers
    and starts the watcher. The child's stdout+stderr stream into the
    scratch log file (opened by the parent, handed to the child, closed
    here); stdin is DEVNULL exactly like the foreground path — a background
    command that would block on a prompt must die of EOF, not steal the
    TUI's keystrokes.
    """
    job_dir = jobs_dir(task_id)
    job_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    job_id = f"bg-{uuid.uuid4().hex[:8]}"
    output_path = job_dir / f"{job_id}.log"
    manifest_path = job_dir / f"{job_id}.json"

    with _LOCK:
        existing_id = _TASK_JOBS.get(task_id)
        existing = _JOBS.get(existing_id) if existing_id else None
        if existing is not None and not existing.finished:
            raise ValueError(
                f"this task already has a running background job "
                f"({existing_id}); check or kill it with check_background "
                f"before starting another one"
            )
        # A leftover finished job is replaced: its result was either
        # consumed or abandoned.
        if existing_id is not None:
            _JOBS.pop(existing_id, None)

    out_file = open(  # noqa: ASYNC230,SIM115 - a tiny fd hand-off to the child; closed right after the spawn
        output_path, "wb"
    )
    try:
        kwargs = dict(spawn_kwargs or {})
        if "preexec_fn" not in kwargs and os.name == "posix":
            # The detached spawn must still be its own group leader
            # (start_new_session) — the completion kill and the kill action
            # both take the whole tree down with one killpg. The caller
            # (tools.run_bash) normally supplies the priority kwargs
            # already; this fallback keeps direct spawns correct.
            kwargs.setdefault("start_new_session", True)
        if sandbox_plan is not None and sandbox_plan.command_argv is not None:
            proc = await asyncio.create_subprocess_exec(
                *sandbox_plan.command_argv,
                command,
                cwd=cwd,
                env=env,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=out_file,
                stderr=asyncio.subprocess.STDOUT,
                **kwargs,
            )
        else:
            proc = await asyncio.create_subprocess_shell(
                command,
                cwd=cwd,
                env=env,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=out_file,
                stderr=asyncio.subprocess.STDOUT,
                **kwargs,
            )
    finally:
        out_file.close()

    job = BackgroundJob(
        id=job_id,
        task_id=task_id,
        command=command,
        output_path=output_path,
        manifest_path=manifest_path,
        process=proc,
        wake=wake,
        sandbox_plan=sandbox_plan,
    )
    _write_manifest(job)
    with _LOCK:
        _JOBS[job_id] = job
        _TASK_JOBS[task_id] = job_id
    job.watcher = asyncio.create_task(_watch(job))
    _WATCHERS.add(job.watcher)
    job.watcher.add_done_callback(_WATCHERS.discard)
    return job, handle_text(job)


def handle_text(job: BackgroundJob) -> str:
    """The immediate run_bash reply: the handle plus the no-polling rule."""
    return (
        f"background job started: handle {job.id}\n"
        f"output file: {job.output_path}\n"
        f"pid: {job.process.pid}\n"
        "Do NOT poll with sleep loops: call check_background(job_id="
        f'"{job.id}") when you want the result. If the job is still running '
        "at that moment, the task parks and the run resumes automatically "
        "with the result (exit code + output tail) once the job finishes — "
        "you spend no requests waiting. Only one background job per task "
        "may run at a time."
    )


def _write_manifest(job: BackgroundJob) -> None:
    """Persist the restart-sweep record (atomic tmp + os.replace)."""
    payload = {
        "id": job.id,
        "task_id": job.task_id,
        "command": job.command,
        "log": str(job.output_path),
        "pid": job.process.pid,
        "started_at": time.time(),
    }
    tmp = job.manifest_path.with_suffix(".json.tmp")
    try:
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp, job.manifest_path)
    except OSError:
        pass  # the sweep degrades to "no record" — never fatal


def _remove_manifest(job: BackgroundJob) -> None:
    try:
        job.manifest_path.unlink(missing_ok=True)
    except OSError:
        pass


# -- completion ---------------------------------------------------------------


async def _watch(job: BackgroundJob) -> None:
    """Wait for the job's shell to exit, then finish the job: kill the
    process-group leftovers, clean the sandbox plan, remove the manifest
    and fire the wake."""
    try:
        code = await job.process.wait()
    except asyncio.CancelledError:
        # The event loop is shutting down (app quit): the unwatched process
        # keeps running — exactly the state the next session's manifest
        # sweep reports. Leave everything in place.
        return
    job.exit_code = code
    job.finished = True
    _kill_group(job)
    if job.sandbox_plan is not None:
        with contextlib.suppress(Exception):  # cleanup is best-effort
            job.sandbox_plan.cleanup()
    _remove_manifest(job)
    if job.wake is not None:
        try:
            job.wake(job, summary_text(job))
        except Exception as e:  # noqa: BLE001 - the wake must never kill the watcher
            print(
                f"drcode: background job {job.id} wake failed: {type(e).__name__}: {e}",
                file=sys.stderr,
            )


def _kill_group(job: BackgroundJob) -> None:
    """Best-effort SIGKILL of the job's whole process group.

    The shell exited, but grandchildren that outlive it (a daemon it
    backgrounded, a pty harness) stay in the group and reparent to init —
    the group exists while any member lives. The job's own shell is already
    reaped, so this takes down only the leftovers (ProcessLookupError = the
    group is already gone, which is the goal, not a failure).
    """
    if os.name != "posix":
        return
    try:
        os.killpg(job.process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        pass


def _read_tail(path: Path, limit: int = SUMMARY_TAIL_CHARS) -> str:
    """The last `limit` characters of the job's output file.

    Only a bounded window at the END of the file is read — the log of a
    hours-long job can be gigabytes, and the summary must not pay for it.
    The window is 4x the limit so the malloc-noise stripping (line-based)
    still leaves a full tail after it.
    """
    try:
        size = path.stat().st_size
        window = min(size, max(limit * 4, 65_536))
        with path.open("rb") as f:
            f.seek(size - window)
            data = f.read(window)
    except OSError:
        return "(output file unreadable)"
    text = strip_malloc_stack_logging_noise(data.decode(errors="replace"))
    if len(text) > limit:
        text = text[-limit:]
        nl = text.find("\n")
        if nl != -1:
            text = text[nl + 1 :]
    return text.strip()


def summary_text(job: BackgroundJob) -> str:
    """The short completion report (exit code + capped tail) that travels
    into pending_input; the full output stays in the scratch file."""
    if job.killed:
        head = f"background job {job.id} was killed (exit={job.exit_code})"
    else:
        head = f"background job {job.id} finished: exit={job.exit_code}"
    tail = _read_tail(job.output_path)
    body = tail or "(no output)"
    return f"{head}\nfull output: {job.output_path}\n--- output tail ---\n{body}"


def result_reply(job: BackgroundJob) -> str:
    """The check_background reply for a finished job; consuming the result
    releases the registry entry (the handle's story is over) and mutes the
    wake — the summary must not ALSO arrive as pending input."""
    job.consumed = True
    text = summary_text(job)
    with _LOCK:
        if _TASK_JOBS.get(job.task_id) == job.id:
            _TASK_JOBS.pop(job.task_id, None)
        _JOBS.pop(job.id, None)
    return text


# -- kill ----------------------------------------------------------------------


def kill(job: BackgroundJob) -> None:
    """Kill the job's whole process group now (the check_background kill
    action; also used when the owning task completes or is cancelled). The
    watcher notices the death and runs the ordinary completion path
    (cleanup, manifest removal, wake with the killed-job summary)."""
    job.killed = True
    _kill_group(job)


def kill_task_jobs(task_id: str) -> None:
    """Kill the task's live job and drop its registry entry (called when the
    task completes or is cancelled — nobody will ever check the handle
    again). Non-async and best-effort: safe to call from any manager
    transition. The watcher of a killed job still runs its completion path;
    the wake then finds the task completed and only reports where the
    output went."""
    with _LOCK:
        job_id = _TASK_JOBS.pop(task_id, None)
        job = _JOBS.pop(job_id, None) if job_id else None
    if job is not None and not job.finished:
        kill(job)


def reset_registry() -> None:
    """Test-only: clear every registry entry (and kill what still runs) so
    tests start from a clean slate — the registries are module-level by
    design (jobs outlive their spawning run)."""
    with _LOCK:
        jobs = list(_JOBS.values())
        _JOBS.clear()
        _TASK_JOBS.clear()
        _REPORTED_ORPHANS.clear()
    for job in jobs:
        if not job.finished:
            job.killed = True
            _kill_group(job)


# -- restart orphans -----------------------------------------------------------


def sweep_orphan_manifests(task_id: str) -> list[str]:
    """Report strings for background jobs of `task_id` left over from a
    previous app session (manifest on disk, no in-process watcher).

    Jobs never resurrect: the sweep only REPORTS (once per manifest — the
    file is renamed `.reported` afterwards) and leaves the log file for the
    model to read. Called at the task's run activation, the same point the
    OrphanedToolThread registry reports at.
    """
    reported: list[str] = []
    job_dir = jobs_dir(task_id)
    try:
        manifests = sorted(job_dir.glob("*.json"))
    except OSError:
        return reported
    with _LOCK:
        known = {j.id for j in _JOBS.values() if j.task_id == task_id}
    for manifest in manifests:
        job_id = manifest.stem
        if job_id in known or job_id in _REPORTED_ORPHANS:
            continue
        _REPORTED_ORPHANS.add(job_id)
        try:
            payload = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            payload = {}
        command = str(payload.get("command", "?"))
        log = str(payload.get("log", job_dir / f"{job_id}.log"))
        reported.append(f"{job_id}: {command} (output: {log})")
        try:
            os.replace(manifest, manifest.with_suffix(".json.reported"))
        except OSError:
            pass
    return reported
