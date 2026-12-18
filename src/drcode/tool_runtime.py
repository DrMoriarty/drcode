"""Tool runtime: run blocking tools in a worker thread and translate refusals.

`_run_tool` runs a tool in a thread (stalling the event loop otherwise, which
also drives the Textual UI); tools that raise a fixable error are converted to
`ModelRetry`. `_run_tool_logged` / `_run_bash_logged` additionally turn a
`PathViolation` into a logged service event plus a retry prompt. The deps types
are imported under `TYPE_CHECKING` to keep `agent.py` free of a circular import.

The worker threads are explicit daemon threads with an orphan registry — see
the "worker-thread lifecycle" comment below `TOOL_RETRY_ERRORS` for why
`asyncio.to_thread` was replaced and what happens to a tool thread that
outlives an aborted run.
"""

from __future__ import annotations

import asyncio
import contextvars
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import tools
from .local_network import LocalNetworkAllow
from .service_events import log_service_event, log_violation
from .tools import PathViolation

if TYPE_CHECKING:
    from .agent import AgentDeps, ResolverDeps, TesterDeps

# Errors tools raise for situations the model can fix (bad path, missing
# old_string, broken regex). pydantic-ai 2.x converts only ModelRetry and
# arg-validation failures into retry prompts; any other exception crashes
# the whole run, so these must be re-raised as ModelRetry.
TOOL_RETRY_ERRORS = (ValueError, OSError, re.error)

# -- worker-thread lifecycle -----------------------------------------------------
# A Python thread cannot be killed: when a run is aborted (Ctrl+R, stall
# watchdog, a newer run taking over), the awaiting coroutine is cancelled
# but the worker thread of the tool call in flight keeps executing. A tool
# that never returns (an infinite loop, a catastrophic regex backtracking
# inside C code that never releases the GIL — bug #51d31e4f class) would
# otherwise stay invisible AND block interpreter shutdown, because
# `asyncio.to_thread` runs on the loop's default ThreadPoolExecutor whose
# threads are joined by an atexit hook. The mitigations implemented in
# `_run_tool` below:
#
# 1. Tool threads are explicit DAEMON threads — they never block process
#    exit, so a spinning orphan cannot wedge the shutdown.
# 2. A thread left running by a cancelled call is registered as an ORPHAN
#    (`OrphanedToolThread`); the registry self-prunes dead entries and is
#    readable via `orphaned_tool_threads()`.
# 3. `_run_tool_logged` turns a surviving orphan into a persisted service
#    event on the owning task, and `_prepare_agent_run` reports orphans
#    still alive at the task's NEXT activation — so an abort that leaves
#    work behind is visible in the chat instead of mute.


@dataclass
class OrphanedToolThread:
    """A tool worker thread that outlived its (aborted) run.

    `finished` is set by the thread itself when its body returns — an
    orphan whose event is set is a leftover that merely awaits pruning.
    """

    tool: str
    task_id: str
    thread: threading.Thread
    finished: threading.Event
    started_at: float
    reported: bool = False


_ORPHAN_LOCK = threading.Lock()
_ORPHANS: list[OrphanedToolThread] = []


def orphaned_tool_threads() -> list[OrphanedToolThread]:
    """Tool worker threads orphaned by aborted runs, still alive.

    Diagnostics access point (tests, the next-activation sweep); finished
    entries are pruned on every read.
    """
    with _ORPHAN_LOCK:
        _ORPHANS[:] = [o for o in _ORPHANS if o.thread.is_alive()]
        return list(_ORPHANS)


# Set by `_run_tool_logged` so `_run_tool` can stamp its orphan entries
# with the tool name and owning task (plain `_run_tool` callers — the
# subagents' read tools — carry neither and degrade to the fn name).
_TOOL_NAME: contextvars.ContextVar[str] = contextvars.ContextVar(
    "drcode_tool_name", default=""
)
_TOOL_TASK_ID: contextvars.ContextVar[str] = contextvars.ContextVar(
    "drcode_tool_task", default=""
)


def _settle(fut: asyncio.Future[Any], result: Any, error: BaseException | None) -> None:
    """Deliver the worker thread's outcome to the awaiting coroutine
    (runs on the event loop; a future cancelled by an abort in the
    meantime is simply dropped)."""
    try:
        if fut.cancelled():
            return
        if error is not None:
            fut.set_exception(error)
        else:
            fut.set_result(result)
    except asyncio.InvalidStateError:  # pragma: no cover - defensive
        pass


async def _run_tool(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Run a blocking tool in a tracked daemon worker thread.

    Hand-rolled instead of `asyncio.to_thread` (see the lifecycle comment
    above): the thread is named after the tool, is a daemon so it can
    never block process shutdown, and — when the awaiting coroutine is
    cancelled while the thread still runs — is registered as an orphaned
    thread for the abort-time service event and the next-activation
    sweep. The result/error round-trip and the contextvars propagation
    (a copied context runs the body, like `to_thread` does) are preserved.
    """
    from pydantic_ai.exceptions import ModelRetry

    tool = _TOOL_NAME.get() or getattr(fn, "__name__", "tool")
    task_id = _TOOL_TASK_ID.get()
    loop = asyncio.get_running_loop()
    fut: asyncio.Future[Any] = loop.create_future()
    ctx = contextvars.copy_context()
    finished = threading.Event()

    def _runner() -> None:
        try:
            result: Any = ctx.run(fn, *args, **kwargs)
            error: BaseException | None = None
        except BaseException as e:  # noqa: BLE001 - re-raised on the loop
            result, error = None, e
        finished.set()
        try:
            loop.call_soon_threadsafe(_settle, fut, result, error)
        except RuntimeError:
            # The loop is closed (shutdown while an orphan still runs) —
            # the outcome has nowhere to go; the daemon thread just ends.
            pass

    thread = threading.Thread(target=_runner, name=f"drcode-tool:{tool}", daemon=True)
    try:
        thread.start()
        return await fut
    except asyncio.CancelledError:
        # The abort cancels only the coroutine; the thread lives on. An
        # orphan is registered only when it is REALLY still running — a
        # tool that finishes between the cancellation and this handler,
        # or one that itself raises CancelledError, must not be counted.
        if thread.is_alive():
            orphan = OrphanedToolThread(
                tool=tool,
                task_id=task_id,
                thread=thread,
                finished=finished,
                started_at=time.monotonic(),
            )
            with _ORPHAN_LOCK:
                _ORPHANS[:] = [o for o in _ORPHANS if o.thread.is_alive()]
                _ORPHANS.append(orphan)
        raise
    except TOOL_RETRY_ERRORS as e:
        raise ModelRetry(str(e) or type(e).__name__) from e


def _report_orphaned_threads(
    deps: AgentDeps | TesterDeps | ResolverDeps, tool: str
) -> None:
    """Persist one service event per tool thread the abort of `deps`' run
    leaves behind (deduplicated: each orphan is reported once)."""
    fresh = [
        o
        for o in orphaned_tool_threads()
        if o.task_id == deps.task_id and not o.reported
    ]
    if not fresh:
        return
    for orphan in fresh:
        orphan.reported = True
    names = ", ".join(sorted({o.tool for o in fresh}))
    log_service_event(
        deps,
        "orphan",
        f"run aborted while tool {tool} was executing — its worker thread"
        f" ({names}) cannot be killed and keeps running in the background;"
        f" it is a daemon thread and will not block shutdown",
    )


async def _run_tool_logged(
    deps: AgentDeps | TesterDeps | ResolverDeps,
    tool: str,
    fn: Callable[..., Any],
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Run a tool and turn a PathViolation into a retry prompt for the model,
    logging the refusal into the task history first. An abort that leaves
    the tool's worker thread running is reported as a service event."""
    from pydantic_ai.exceptions import ModelRetry

    name_token = _TOOL_NAME.set(tool)
    task_token = _TOOL_TASK_ID.set(deps.task_id)
    try:
        return await _run_tool(fn, *args, **kwargs)
    except asyncio.CancelledError:
        _report_orphaned_threads(deps, tool)
        raise
    except PathViolation as e:
        log_violation(deps, tool, str(e))
        raise ModelRetry(str(e)) from e
    finally:
        _TOOL_NAME.reset(name_token)
        _TOOL_TASK_ID.reset(task_token)


def web_fetch_available(deps: AgentDeps | TesterDeps | ResolverDeps) -> bool:
    """Whether the run that owns `deps` has the managed `web_fetch` tool.

    Only the RESEARCH agent ever gets it, and only when the project's
    web-fetch mode is not off — which the pipeline expresses as a present
    `web_fetch_gate` (see `agent_build.AgentDeps`). The coding, tester and
    resolver deps have no such field at all, so the flag is False there and
    the bash network guard's refusal says external access is closed instead
    of pointing at a tool the model does not have.
    """
    return getattr(deps, "web_fetch_gate", None) is not None


def network_unrestricted(deps: AgentDeps | TesterDeps | ResolverDeps) -> bool:
    """Whether this run's run_bash may reach external hosts.

    Mirrors the project's `unrestricted` web-fetch mode (the pipeline stamps
    it onto every dep shape — coding/tester/resolver included: the mode is a
    PROJECT-level network-access decision, not a property of one role). With
    the flag the bash network guard (`drcode.tools.check_command`) is lifted
    entirely — any host, redirect flags included; every other run_bash
    refusal (rm/mv/cp, git stash, filesystem scans) still applies. Off by
    default and for dep shapes that never carry the field.
    """
    return bool(getattr(deps, "network_unrestricted", False))


def local_network_allow(
    deps: AgentDeps | TesterDeps | ResolverDeps,
) -> LocalNetworkAllow | None:
    """The project's `local_network_allow` as stamped on this run's deps
    (None for dep shapes that never carry it = loopback only)."""
    value = getattr(deps, "local_network_allow", None)
    return value if isinstance(value, LocalNetworkAllow) else None


def hard_sandbox_enabled(deps: AgentDeps | TesterDeps | ResolverDeps) -> bool:
    """Whether this run's file tools are confined to the jail perimeter.

    Mirrors the project's `hard_sandbox` setting (stamped onto every dep
    shape like `network_unrestricted`). Off by default and for dep shapes
    that never carry the field."""
    return bool(getattr(deps, "hard_sandbox", False))


async def _run_bash_logged(
    deps: AgentDeps | TesterDeps | ResolverDeps,
    root: Path,
    command: str,
    timeout: float | None = None,
    *,
    background: bool = False,
) -> str:
    from pydantic_ai.exceptions import ModelRetry

    # OS write sandbox (hard_sandbox chain): the plan wraps every child of
    # run_bash in a kernel-enforced write jail (see `drcode.sandbox_os`).
    # When no mechanism exists on this platform the run DEGRADES to the
    # static tool-layer guard — never killed (principle 717651f7) — with ONE
    # deduplicated service event per run: the flag lives on the deps object,
    # which is rebuilt per run and shared by all of the run's tool calls.
    sandbox_plan = None
    if hard_sandbox_enabled(deps):
        from . import sandbox_os

        sandbox_plan = sandbox_os.plan_write_sandbox(
            root=root, extra_writable=deps.scratch
        )
        if sandbox_plan is None and not getattr(
            deps, "_os_write_sandbox_degraded", False
        ):
            deps._os_write_sandbox_degraded = True
            reason = sandbox_os.sandbox_unavailable_reason() or (
                "no supported mechanism on this platform"
            )
            log_service_event(
                deps,
                "sandbox",
                "hard sandbox: run_bash children run WITHOUT the OS-level"
                f" write sandbox ({reason}) — the static tool-layer guard"
                " still applies, but arbitrary code inside a command can"
                " write outside the project perimeter",
            )
    try:
        return await tools.run_bash(
            root,
            command,
            timeout,
            extra_writable=deps.scratch,
            task_id=deps.task_id,
            # Only shapes the network refusal's wording (see `check_command`):
            # an agent WITH web_fetch is pointed at it, one without is told
            # that external access is closed in this run.
            web_fetch_available=web_fetch_available(deps),
            # The project's `unrestricted` web-fetch mode lifts the whole
            # network guard (any host, redirect flags included) — see
            # `network_unrestricted`.
            network_unrestricted=network_unrestricted(deps),
            # The project's `local_network_allow` (empty = loopback only).
            local_network_allow=local_network_allow(deps),
            # Hard sandbox: redirect targets and the extra writing commands
            # must stay inside the perimeter (see `tools.check_command`).
            hard_sandbox=hard_sandbox_enabled(deps),
            # The OS write sandbox plan (None = flag off or platform
            # unsupported — the degradation was logged above).
            sandbox_plan=sandbox_plan,
            # Background mode: return a handle at once; the completion wake
            # (the pipeline layer's closure on deps) delivers the result
            # into the task's pending input. None = probe builds without a
            # live pipeline — the result stays readable through
            # check_background.
            background=background,
            background_wake=getattr(deps, "background_wake", None),
        )
    except PathViolation as e:
        log_violation(deps, "run_bash", str(e))
        raise ModelRetry(str(e)) from e


# Lazy re-export of the pydantic-ai-bound batch guard (see
# `drcode.tool_runtime_guard`): keeps historical
# `from .tool_runtime import attach_batch_guard` imports working while
# this module stays pydantic_ai-free at import time.
def __getattr__(name: str) -> Any:
    if name in ("BatchGuard", "BatchGuardToolset", "attach_batch_guard"):
        from . import tool_runtime_guard

        value = getattr(tool_runtime_guard, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
