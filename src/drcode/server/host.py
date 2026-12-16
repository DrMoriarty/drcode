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
their meaning).
"""

from __future__ import annotations

import asyncio
import json
import sys
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO

from ..core.worker_runtime import AsyncioWorkerRuntime
from .blocks import ServerStreamBlock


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

    # -- event sink ----------------------------------------------------------

    def emit(self, type_: str, **fields: Any) -> None:
        """Write one JSONL event (the envelope adds the UTC timestamp)."""
        self.emit_event({"type": type_, **fields})

    def emit_event(self, event: dict[str, Any]) -> None:
        """Write a pre-built event dict (the blocks' sink), stamping
        the UTC timestamp."""
        out = self._out
        if out is None:
            return
        full = {"ts": datetime.now(UTC).isoformat(), **event}
        line = json.dumps(full, ensure_ascii=False, default=str)
        with self._lock:
            try:
                out.write(line + "\n")
                out.flush()
            except Exception:  # noqa: BLE001, S110 - the sink must never kill a run
                pass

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
        return self._runtime.spawn(factory, name=name, group=group, exclusive=exclusive)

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
        block = ServerStreamBlock(
            kind,
            self.emit_event,
            block_id=self._next_block_id(),
            at=at,
            initial_text=initial_text,
        )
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
