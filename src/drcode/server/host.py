"""The server implementation of the pipeline host seam.

The headless (no-Textual) counterpart of ``tui.host.TextualHost``: the
same :class:`drcode.core.host.PipelineHost` callback protocol, backed
by asyncio primitives instead of the Textual app, with every event the
pipeline surfaces mirrored into a JSONL stream (stdout or a file) —
one JSON object per line:

- ``notify``        — host_notify toasts
- ``log``           — host_log diagnostics and worker crashes
- ``model_status``  — the header connection indicator's probe results
- ``block_new`` / ``block_begin`` / ``block_append`` /
  ``block_set_content`` / ``block_finish`` — the live chat blocks
  (see :mod:`drcode.server.blocks`)

Timers: ``host_set_timer`` → ``loop.call_later`` (the pipeline's
deferred ticks — retry backoffs, outage re-entries — are ordinary
event-loop callbacks here). ``host_call_after_refresh`` →
``loop.call_soon``; AUDIT of the call sites in core (as of this
module's introduction): exactly one —
``core/pipeline_agent_run.py`` (after a ``todo_*`` tool result,
refreshing the todo panel). That callback is a plain state refresh
with no compositor dependency, so "next loop iteration" preserves its
semantics; the server has no repaint pass to await.

Workers: ``host_spawn_worker`` delegates to
:class:`drcode.core.worker_runtime.AsyncioWorkerRuntime` — the
standalone asyncio registry keyed by group with textual's
exclusive-group semantics (an exclusive start cancels the group's
current worker; ``agent-<task-id>`` / ``tester-<id>`` groups keep
their meaning). A run-scoped worker (its group names a task id) gets
its factory wrapped: the worker body runs with the
``drcode.server.stream_task`` ContextVar set to the task id, so every
stream block created inside the run is stamped with its task, and the
task's previous block history is dropped from the
:class:`~drcode.server.blocks.StreamHub` registry — the WS replay
covers the CURRENT run only.

The hub (:attr:`stream_hub`) is this host's WS subscription point: the
web layer attaches WS clients to it, and every event the host emits is
offered to the hub for translation into the §3 protocol frames
(:mod:`drcode.server.stream_ws`).
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import sys
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO

from ..core.worker_runtime import AsyncioWorkerRuntime
from .blocks import ServerStreamBlock, StreamHub

#: The task id whose run is streaming on THIS worker, set by the
#: run-scoped factory wrapper of ``ServerHost.host_spawn_worker`` (the
#: worker body runs inside the spawned task, so the var is properly
#: scoped to the run's own context).
stream_task: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "drcode_server_stream_task", default=None
)

#: Worker-group prefixes that carry a task id (the documented group
#: naming of the worker runtime: ``agent-<task-id>`` / ``tester-<id>``).
_RUN_GROUP_PREFIXES = ("agent-", "tester-")


class ServerHost:
    """Implements the pipeline host seam over plain asyncio + JSONL."""

    def __init__(
        self,
        out: TextIO | str | Path | None = None,
        *,
        loop: asyncio.AbstractEventLoop | None = None,
    ) -> None:
        self._out: TextIO | None
        self._owns_out = False
        if out is None:
            self._out = sys.stdout
        elif isinstance(out, (str, Path)):
            self._out = open(out, "a", encoding="utf-8")  # noqa: SIM115 - closed in close()
            self._owns_out = True
        else:
            self._out = out
        self._loop = loop
        self._active = True
        self._lock = threading.Lock()
        self._block_seq = 0
        self._model_status_state = "ok"
        self._runtime = AsyncioWorkerRuntime(on_error=self._worker_error)
        # The WS stream fan-out (epic E3): blocks register here, every
        # emitted event is offered to it for translation.
        self._stream_hub = StreamHub()
        # The chat-view epoch provider (set by ServerAppState): a block
        # is stamped with the CURRENT epoch at creation — the pipeline
        # re-assigns the same value right after (pipeline_stream), but
        # the hub's block_new frame must not carry a stale 0.
        self.chat_epoch_provider: Callable[[], int] | None = None

    # -- event sink ----------------------------------------------------------

    @property
    def stream_hub(self) -> StreamHub:
        """The WS stream fan-out: the subscription point of the /ws
        channel (``stream_ws.make_ws_handler``) and the registry of the
        live stream blocks."""
        return self._stream_hub

    def emit(self, type_: str, **fields: Any) -> None:
        """Write one JSONL event (the envelope adds the UTC timestamp)."""
        self.emit_event({"type": type_, **fields})

    def emit_event(self, event: dict[str, Any]) -> None:
        """Write a pre-built event dict (the blocks' sink), stamping
        the UTC timestamp."""
        out = self._out
        if out is not None:
            full = {"ts": datetime.now(UTC).isoformat(), **event}
            line = json.dumps(full, ensure_ascii=False, default=str)
            with self._lock:
                try:
                    out.write(line + "\n")
                    out.flush()
                except Exception:  # noqa: BLE001, S110 - the sink must never kill a run
                    pass
        # The WS mirror (never fatal, never raising — principle 717651f7).
        self._stream_hub.observe(event)

    def close(self) -> None:
        """Tear down: stop accepting deferred work and close an owned
        output file (a passed-in stream is left to its owner)."""
        self._active = False
        self._runtime.cancel_all()
        if self._owns_out and self._out is not None:
            try:
                self._out.close()
            finally:
                self._out = None

    @property
    def workers(self) -> AsyncioWorkerRuntime:
        """The worker runtime (tests await groups through it)."""
        return self._runtime

    def _worker_error(self, name: str, exc: BaseException) -> None:
        self.emit(
            "log",
            message=f"worker {name} crashed: {type(exc).__name__}: {exc}",
        )

    def _loop_or_none(self) -> asyncio.AbstractEventLoop | None:
        """The event loop the host schedules on: captured lazily from the
        running loop (the pipeline calls this seam from worker bodies —
        they run on the loop, exactly like the textual ``@work`` workers
        they replace)."""
        if self._loop is None:
            try:
                self._loop = asyncio.get_running_loop()
            except RuntimeError:
                return None
        return self._loop

    # -- PipelineHost protocol ------------------------------------------------

    @property
    def host_active(self) -> bool:
        """False after ``close()``: deferred ticks and worker starts
        must be skipped (the pipeline's teardown-race guards key on it)."""
        return self._active

    def host_notify(
        self,
        message: str,
        *,
        title: str | None = None,
        severity: str = "information",
        timeout: float | None = None,
    ) -> None:
        self.emit(
            "notify",
            message=message,
            title=title or "",
            severity=severity,
            timeout=timeout,
        )

    def host_set_timer(self, delay: float, callback: Any) -> Any:
        loop = self._loop_or_none()
        if loop is None:
            # No loop to schedule on (host used outside asyncio): degrade —
            # report the dropped timer, never crash the caller.
            self.emit("log", message=f"set_timer({delay}) without a running loop")
            return None

        def tick() -> None:
            if self._active:
                try:
                    callback()
                except asyncio.CancelledError:
                    raise
                except Exception as e:  # noqa: BLE001 - a dead tick is logged
                    self.emit(
                        "log",
                        message=f"timer callback failed: {type(e).__name__}: {e}",
                    )

        return loop.call_later(delay, tick)

    def host_call_after_refresh(self, callback: Any, *args: Any) -> Any:
        loop = self._loop_or_none()
        if loop is None:
            self.emit("log", message="call_after_refresh without a running loop")
            return None
        # See the module docstring: the only core call site is a plain
        # view refresh — call_soon (next loop iteration) is the faithful
        # server-side equivalent of "after the next UI refresh pass".
        return loop.call_soon(callback, *args)

    def host_spawn_worker(
        self,
        factory: Any,
        *,
        name: str = "",
        group: str = "default",
        exclusive: bool = False,
    ) -> Any:
        if not self._active:
            self.emit("log", message=f"worker {name or group} skipped (shutting down)")
            return None
        loop = self._loop_or_none()
        if loop is None:
            self.emit("log", message=f"worker {name or group} skipped (no loop)")
            return None
        return self._runtime.spawn(
            self._stream_scoped_factory(factory, group),
            name=name,
            group=group,
            exclusive=exclusive,
        )

    def _stream_scoped_factory(self, factory: Any, group: str) -> Any:
        """Wrap a run-scoped worker factory (group ``agent-<id>`` /
        ``tester-<id>``): the worker body runs with the run's task id in
        the ``stream_task`` ContextVar (blocks created inside the run
        are stamped with it) and the task's block history is reset —
        the new run's WS replay starts empty."""
        task_id = None
        for prefix in _RUN_GROUP_PREFIXES:
            if group.startswith(prefix):
                task_id = group[len(prefix) :]
                break
        if task_id is None:
            return factory
        outer = factory
        hub = self._stream_hub

        def scoped() -> Any:
            stream_task.set(task_id)
            hub.reset_task(task_id)
            return outer()

        return scoped

    def host_log(self, message: Any) -> None:
        self.emit("log", message=str(message))

    # -- header connection indicator ------------------------------------------

    def host_model_status_is_error(self) -> bool:
        return self._model_status_state == "error"

    def host_publish_model_status(self, label: str, state: str) -> None:
        self._model_status_state = state
        self.emit("model_status", label=label, state=state)

    # -- live chat blocks -------------------------------------------------------

    def _next_block_id(self) -> int:
        self._block_seq += 1
        return self._block_seq

    def _new_block(
        self,
        kind: str,
        *,
        at: Any = None,
        initial_text: str = "",
    ) -> ServerStreamBlock:
        epoch = self.chat_epoch_provider() if self.chat_epoch_provider else 0
        block = ServerStreamBlock(
            kind,
            self.emit_event,
            block_id=self._next_block_id(),
            at=at,
            initial_text=initial_text,
            task=stream_task.get(),
        )
        block.stream_epoch = epoch
        # The WS §3 fan-out: block_new first (with the full initial text —
        # a tool-call block is exactly that), then the block's own
        # lifecycle events flow through emit_event → hub.observe.
        self._stream_hub.register(block)
        self.emit(
            "block_new",
            block_id=block.block_id,
            kind=kind,
            at=block.at.isoformat(),
            text=initial_text,
        )
        return block

    def host_new_reasoning_block(self, at: datetime | None = None) -> Any:
        return self._new_block("reasoning", at=at)

    def host_new_assistant_block(self) -> Any:
        return self._new_block("assistant")

    def host_new_tool_call_block(self, call_text: str) -> Any:
        return self._new_block("tool_call", initial_text=call_text)
