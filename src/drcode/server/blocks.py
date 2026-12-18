"""Server-side chat blocks for the headless pipeline shell.

The pipeline layers grow live-stream blocks through the
:class:`drcode.core.host.StreamBlock` protocol; under Textual the
concrete widgets live in ``tui.blocks``. The server shell has no DOM —
its blocks are plain accumulators that MIRROR every lifecycle step
(create / begin / append / finish) into the shell's JSONL event sink,
so a headless consumer sees exactly what the TUI chat would show.

Events emitted per block (see ``ServerHost.emit`` for the envelope):

- ``block_new``      — emitted by ``ServerHost.host_new_*_block``
- ``block_begin``    — streaming started (``begin``)
- ``block_append``   — one stream delta (``append``; content is
  accumulated immediately, there is no throttling to replay)
- ``block_set_content`` — filled from history (``set_content``)
- ``block_finish``   — the block's stream ended (``finish``; idempotent)

The same lifecycle feeds the WS stream channel (epic E3) through
:class:`StreamHub`: the hub keeps the registry of live blocks (its
``replay_frames`` rebuilds a fresh client's history of the current run
from the accumulated text), translates every block event into the
§3 protocol frame of ``docs/serve-design.md`` (``task`` / ``epoch`` /
``block`` addressing; ``block_set_content`` under its protocol name
``block_content``) and fans the frames out into one queue per
subscribed WS client (:class:`StreamSubscriber`). The coalescing of
append deltas lives on the consumer side (the per-connection pump of
:mod:`drcode.server.stream_ws`) — the blocks themselves stay
synchronous mirrors.

The tool-call blocks additionally expose ``start_spinner`` /
``stop_spinner`` (called by the run loops directly, outside the
protocol): on the server they carry no rendering, so they are silent
no-ops.

Besides the block frames the hub fans out the pre-built non-block
frames the web layer broadcasts (:meth:`StreamHub.broadcast_frame`):
the task-lifecycle events (``task_created`` / ``task_status`` /
``task_removed``, wired from the TaskManager listeners in ``web.py``)
and the merge-surface frames — the ``merge_state`` frame (M2), one per
merge mutation, built by :func:`merge_state_frame` from a fresh merge
snapshot, so a WS client follows the report / ``needs_human`` /
in-progress transitions without polling the REST read surface, and the
``merge_progress`` frame of the long ops (the prepare deploy and the
verification funnel), built by :func:`merge_progress_frame` at every
stage boundary so the web merge screen renders the same live
per-stage progress panel the TUI's ConflictScreen paints — plus
the ``clarification`` frame (the pending questions package, translated
from the pipeline shell's JSONL event in :meth:`StreamHub.observe`).
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, ClassVar

#: The JSONL sink a block mirrors its lifecycle into (a dict per event).
EventSink = Callable[[dict[str, Any]], None]


def merge_state_frame(task_id: str, snapshot: dict[str, Any]) -> dict[str, Any]:
    """The ``merge_state`` WS frame of the merge surface (M2): the
    event name + task id stamped over a fresh merge snapshot payload
    (the ``GET /tasks/{id}/merge`` projection — mode, in_progress,
    is_fast_forward, report — plus ``needs_human``). Broadcast by every
    merge mutation after it applied, so a WS client re-renders its merge
    screen from the frame instead of polling; never raises (the hub's
    own never-raise discipline covers the fan-out)."""
    return {"event": "merge_state", "task": task_id, **snapshot}


def merge_progress_frame(task_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    """The ``merge_progress`` WS frame of the merge surface's long ops:
    the event name + task id stamped over one progress snapshot —
    ``phase`` ("prepare" | "checks"), the per-stage rows (``stages``:
    key / label / status / duration / ok / skipped), the ``current``
    running stage, the ``percent`` / ``eta_seconds`` footer pair and the
    ``finished`` / ``ok`` conclusion flags. Broadcast at every stage
    boundary of a prepare or a checks run (from the worker thread — the
    hub hops onto its loop), so the web merge screen paints the same
    live per-stage panel the TUI's ConflictScreen does; never raises
    (the hub's own never-raise discipline covers the fan-out)."""
    return {"event": "merge_progress", "task": task_id, **payload}


def clarification_frame(task_id: str | None, payload: Any) -> dict[str, Any]:
    """The ``clarification`` WS frame: the pending clarifying-questions
    package (the ``Clarification`` dump the pipeline shell renders —
    ``{"questions": [{question, options, agent_proposals, multiple}]}``)
    addressed to its task, so a web client renders the interactive
    answer block instead of a bare needs-input chip. Emitted by the
    pipeline's end-of-turn clarification rendering (``_write_clarification``);
    the package going away is NOT a frame — the answering transition is a
    ``task_status`` frame, and the header read that follows it carries
    ``clarification: null``."""
    return {"event": "clarification", "task": task_id, "clarification": payload}


class ServerStreamBlock:
    """One streamed chat block (reasoning / assistant / tool call).

    Implements the core ``StreamBlock`` protocol over a plain string
    accumulator: the text a model streams (or history fills) is kept in
    ``_content`` so ``get_content()`` always returns the full streamed
    text — the contract the pipeline's mid-node re-render carry-over
    (``pipeline_stream``) relies on.
    """

    def __init__(
        self,
        kind: str,
        sink: EventSink,
        *,
        block_id: int,
        at: datetime | None = None,
        initial_text: str = "",
        task: str | None = None,
    ) -> None:
        self.kind = kind
        self._sink = sink
        self.block_id = block_id
        self.at = at or datetime.now(UTC)
        self.stream_epoch = 0
        # The task whose run is streaming this block (stamped by
        # ServerHost from its per-run task context — None outside a run).
        self.task = task
        self._content = initial_text
        self._finished = False
        self._begun = False

    @property
    def begun(self) -> bool:
        """Whether ``begin()`` already ran (replay uses it)."""
        return self._begun

    @property
    def finished(self) -> bool:
        """Whether ``finish()`` already ran (replay uses it)."""
        return self._finished

    # -- core StreamBlock protocol -------------------------------------------

    def begin(self) -> None:
        """Streaming starts (spinner on, header rendered)."""
        if self._begun:
            return
        self._begun = True
        self._sink(
            {
                "type": "block_begin",
                "block_id": self.block_id,
                "kind": self.kind,
            }
        )

    def append(self, text: str) -> None:
        """Append one stream delta (the repaint throttling of the TUI
        widgets does not exist here — every delta is one event)."""
        self._content += text
        self._sink(
            {
                "type": "block_append",
                "block_id": self.block_id,
                "kind": self.kind,
                "text": text,
            }
        )

    def thinking(self, on: bool) -> None:
        """Spinner on/off while the stream is still running — a pure
        rendering concern, silent on the server."""

    def finish(self) -> None:
        """The node's stream ended: stop spinners/timers. Idempotent."""
        if self._finished:
            return
        self._finished = True
        self._sink(
            {
                "type": "block_finish",
                "block_id": self.block_id,
                "kind": self.kind,
                "content": self._content,
            }
        )

    def set_content(self, text: str) -> None:
        """Fill from history (not streaming)."""
        self._content = text
        self._sink(
            {
                "type": "block_set_content",
                "block_id": self.block_id,
                "kind": self.kind,
                "content": text,
            }
        )

    def get_content(self) -> str:
        """The accumulated content so far."""
        return self._content

    # -- tool-call extras (outside the protocol, called by the run loops) ---

    def start_spinner(self) -> None:
        """Tool call started — nothing to render on the server."""

    def stop_spinner(self) -> None:
        """Tool result arrived — nothing to render on the server."""


# -- WS stream fan-out (epic E3, §3 of docs/serve-design.md) --------------------


class StreamSubscriber:
    """One connected WS client's outgoing frame queue.

    The queue is unbounded by design: the frames are small text JSON,
    the per-connection pump (``stream_ws``) drains continuously and the
    clients are loopback-only local shells (flow control is explicitly
    out of E3's scope, see the deliverable) — a slow client costs
    memory, never the run's integrity.
    """

    __slots__ = ("queue", "sid")

    def __init__(self, sid: int) -> None:
        self.sid = sid
        self.queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()


class StreamHub:
    """The fan-out point of the §3 WS stream protocol.

    Three responsibilities:

    1. **Live-block registry** — every block created by the host is
       kept here (with its accumulated text) until the task's NEXT run
       starts (:meth:`reset_task`): this is what a freshly connected WS
       client's replay of the current run is rebuilt from. Persistent
       transcripts of past nodes deliberately do NOT flow through WS —
       they are served by ``GET /tasks/{id}/messages``.
    2. **Translation** — :meth:`observe` consumes the JSONL events the
       host emits (the blocks' own sink plus the host's own events) and
       turns the relevant ones into §3 protocol frames: block events
       (addressed ``task``/``epoch``/``block``; ``block_set_content``
       under its protocol name ``block_content``), ``notify``,
       ``model_status`` and the ``view`` event as ``view_reset``.
    3. **Fan-out** — :meth:`broadcast_frame` (the task-status entries
       the web layer wires from the TaskManager listeners) and the
       frames above land in every subscriber's queue. Broadcasts are
       thread-safe: TaskManager listeners may fire from worker threads,
       in which case delivery hops onto the hub's loop via
       ``call_soon_threadsafe``.

    Nothing here may ever raise into the pipeline: a broken frame or a
    dead loop degrades to a dropped event (principle 717651f7).
    """

    #: JSONL event type → WS protocol event name. ``block_new`` is NOT
    #: in the map: the hub broadcasts it itself from :meth:`register`
    #: (the JSONL ``block_new`` carries no task/epoch stamp).
    _BLOCK_EVENTS: ClassVar[dict[str, str]] = {
        "block_begin": "block_begin",
        "block_append": "block_append",
        "block_set_content": "block_content",
        "block_finish": "block_finish",
    }

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subscribers: list[StreamSubscriber] = []
        self._next_sid = 0
        self._loop: asyncio.AbstractEventLoop | None = None
        self._blocks: list[ServerStreamBlock] = []
        self._blocks_by_id: dict[int, ServerStreamBlock] = {}

    # -- subscription ----------------------------------------------------------

    def subscribe(self) -> StreamSubscriber:
        """Register a new client: returns its queue holder. Must be
        called on the event loop the WS connection lives on."""
        with self._lock:
            self._next_sid += 1
            sub = StreamSubscriber(self._next_sid)
            self._subscribers.append(sub)
            try:
                self._loop = asyncio.get_running_loop()
            except RuntimeError:  # pragma: no cover - handler always has a loop
                pass
        return sub

    def unsubscribe(self, sub: StreamSubscriber) -> None:
        """Detach a client (its queue stops receiving frames)."""
        with self._lock:
            self._subscribers = [s for s in self._subscribers if s is not sub]

    # -- block registry ----------------------------------------------------------

    def register(self, block: ServerStreamBlock) -> None:
        """Add a freshly created block to the live registry and broadcast
        its ``block_new`` frame (with the full initial text — a tool-call
        block is exactly that: one message, no deltas)."""
        with self._lock:
            self._blocks.append(block)
            self._blocks_by_id[block.block_id] = block
        self._broadcast(
            self._block_frame(
                block, "block_new", at=block.at.isoformat(), text=block.get_content()
            )
        )

    def reset_task(self, task_id: str) -> None:
        """Drop the task's blocks from the registry — the NEXT run of the
        task just started, so its replay history starts empty."""
        with self._lock:
            self._blocks = [b for b in self._blocks if b.task != task_id]
            self._blocks_by_id = {
                bid: b for bid, b in self._blocks_by_id.items() if b.task != task_id
            }

    def replay_frames(self) -> list[dict[str, Any]]:
        """The current run's history as §3 frames, in block order: for
        every live block its lifecycle condensed (new → begin → full
        content → finish as far as it progressed). Sent to a client
        right after subscribe, before any queued live frame."""
        with self._lock:
            blocks = list(self._blocks)
        frames: list[dict[str, Any]] = []
        for block in blocks:
            frames.append(
                self._block_frame(block, "block_new", at=block.at.isoformat(), text="")
            )
            if block.begun:
                frames.append(self._block_frame(block, "block_begin"))
            content = block.get_content()
            if content:
                frames.append(self._block_frame(block, "block_content", text=content))
            if block.finished:
                frames.append(self._block_frame(block, "block_finish"))
        return frames

    # -- translation / fan-out -------------------------------------------------

    def observe(self, event: dict[str, Any]) -> None:
        """Translate one JSONL event into the WS protocol (never
        raises). Called by ``ServerHost.emit_event`` for every event it
        writes."""
        try:
            etype = event.get("type") or ""
            block_type = self._BLOCK_EVENTS.get(etype)
            if block_type is not None:
                raw_id = event.get("block_id")
                block = (
                    self._blocks_by_id.get(raw_id) if isinstance(raw_id, int) else None
                )
                if block is None:
                    return
                frame = self._block_frame(block, block_type)
                if etype == "block_append":
                    frame["text"] = event.get("text", "")
                elif etype == "block_set_content":
                    frame["text"] = event.get("content", "")
                self._broadcast(frame)
            elif etype == "notify":
                self._broadcast(
                    {
                        "event": "notify",
                        "message": event.get("message", ""),
                        "title": event.get("title", ""),
                        "severity": event.get("severity", "information"),
                    }
                )
            elif etype == "model_status":
                self._broadcast(
                    {
                        "event": "model_status",
                        "label": event.get("label", ""),
                        "state": event.get("state", "ok"),
                    }
                )
            elif etype == "clarification":
                # The pending clarifying-questions package (the webui's
                # interactive answer block): the JSONL event carries the
                # structured dump + its task stamp; a malformed event is
                # dropped, not broadcast.
                payload = event.get("clarification")
                if payload:
                    self._broadcast(clarification_frame(event.get("task_id"), payload))
            elif etype == "view":
                # view_task() switched the chat-view generation: the client
                # must wipe its timeline and re-address by the new epoch.
                self._broadcast(
                    {
                        "event": "view_reset",
                        "task": event.get("task_id"),
                        "epoch": event.get("epoch", 0),
                    }
                )
        except Exception:  # noqa: BLE001, S110 - a broken frame must never kill a run
            pass

    def broadcast_frame(self, frame: dict[str, Any]) -> None:
        """Fan one pre-built frame (the task-status entries) out to every
        subscriber. Thread-safe; a no-op before the first subscriber."""
        self._broadcast(frame)

    def _block_frame(
        self, block: ServerStreamBlock, event: str, **extra: Any
    ) -> dict[str, Any]:
        return {
            "event": event,
            "task": block.task,
            "epoch": block.stream_epoch,
            "block": f"b{block.block_id}",
            "kind": block.kind,
            **extra,
        }

    def _broadcast(self, frame: dict[str, Any]) -> None:
        with self._lock:
            subscribers = list(self._subscribers)
            loop = self._loop
        if not subscribers or loop is None or loop.is_closed():
            return
        try:
            running: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            self._fanout(frame, subscribers)
        else:
            # A TaskManager listener firing from a worker thread: hop onto
            # the hub's loop (the WS queues are asyncio queues).
            try:
                loop.call_soon_threadsafe(self._fanout, frame, subscribers)
            except RuntimeError:  # pragma: no cover - loop died mid-broadcast
                pass

    def _fanout(
        self, frame: dict[str, Any], subscribers: list[StreamSubscriber]
    ) -> None:
        for sub in subscribers:
            sub.queue.put_nowait(frame)
