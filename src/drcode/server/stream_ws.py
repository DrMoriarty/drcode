"""The ``/ws`` WebSocket channel of ``drcode serve`` (epic E3).

One WS connection per client, live-streaming the pipeline as the §3
JSON protocol of ``docs/serve-design.md``:

- the stream-block lifecycle (``block_new`` / ``block_begin`` /
  ``block_append`` / ``block_content`` / ``block_finish``), each frame
  addressed ``task`` / ``epoch`` / ``block`` / ``kind``;
- ``view_reset`` (``view_task()`` switched the chat-view generation —
  the client wipes its timeline and re-addresses by the new epoch);
- ``notify`` / ``model_status`` toasts and the header connection
  indicator;
- the task-status events (``task_created`` / ``task_status`` /
  ``task_removed``) the web layer wires from the TaskManager listeners.

Connection shape: subscribe to the hub → snapshot the replay of the
CURRENT run from the accumulated blocks (:meth:`StreamHub.replay_frames`)
→ send it → start the live pump. Subscribe happens BEFORE the snapshot
and nothing awaits between the two, so every broadcast lands either in
the replay snapshot or in the subscriber's queue — never both, never
neither. Persistent transcripts of PAST nodes are deliberately not
part of the channel: they are served by ``GET /tasks/{id}/messages``.

Coalescing: the per-connection pump merges the append deltas that pile
up while it sleeps out the latency window (the COALESCE approach of
``desktop/server.py``) into one ``block_append`` frame per block, up to
``APPEND_FRAME_MAX_BYTES`` — under a reasoning firehose this is the
difference between hundreds of WS frames per second and a few large
ones. Order is strictly preserved; only CONSECUTIVE appends of the
same block merge, every other frame cuts the batch (and is delivered
as its own message).

Client → server messages are reserved (nothing is defined yet) and
ignored. Authentication is the server-wide guard middleware: the token
in the query string (``/ws?token=…``), the loopback peer and the
loopback ``Host`` — a connection without a valid token is refused at
the HTTP handshake (401), before any frame flows.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable

from aiohttp import WSMsgType, web

from .blocks import StreamHub, StreamSubscriber

# Latency window the pump waits out after its first append frame before
# draining: an even (non-bursty) reasoning stream delivers each delta
# while the pump is already asleep in ``queue.get()``, so a drain of
# what-is-queued alone would still ship one tiny frame per delta. The
# window lets such a stream pile up; a lone keystroke-sized delta pays
# exactly the window (≤ 8 ms — imperceptible for a chat stream).
COALESCE_WINDOW_SECONDS = 0.008

# Upper bound of one coalesced block_append frame's text (the pump
# stops merging past it and starts a new frame; the batch may overshoot
# by at most one stream delta).
APPEND_FRAME_MAX_BYTES = 256 * 1024


def make_ws_handler(
    hub: StreamHub,
) -> Callable[[web.Request], Awaitable[web.StreamResponse]]:
    """Build the ``/ws`` route handler over one hub (the server host's
    :attr:`~drcode.server.host.ServerHost.stream_hub`). The web layer
    calls this with ``ctx.stream_hub``; a handler over a hub nobody
    broadcasts into simply keeps the connection open with an empty
    replay."""

    async def handler(request: web.Request) -> web.StreamResponse:
        return await _stream_ws(hub, request)

    return handler


async def _stream_ws(hub: StreamHub, request: web.Request) -> web.WebSocketResponse:
    ws = web.WebSocketResponse(heartbeat=30.0)
    await ws.prepare(request)
    sub = hub.subscribe()
    try:
        # Replay of the current run first (see the module docstring for
        # why subscribe-then-snapshot loses nothing and duplicates
        # nothing), THEN the pump over the live queue.
        for frame in hub.replay_frames():
            await ws.send_str(_dumps(frame))
        pump = asyncio.create_task(_pump(ws, sub))
        try:
            async for msg in ws:
                if msg.type is WSMsgType.ERROR:
                    break
                # Client → server messages are reserved; ignored.
        finally:
            pump.cancel()
            try:
                await pump
            except asyncio.CancelledError:
                pass
            except Exception:  # noqa: BLE001, S110 - a dead pump must not fail the close
                pass
    finally:
        hub.unsubscribe(sub)
    return ws


async def _pump(ws: web.WebSocketResponse, sub: StreamSubscriber) -> None:
    """Deliver the queued frames to one client, coalescing append
    deltas of the same block (see the module docstring)."""
    while True:
        frame = await sub.queue.get()
        batch = [frame]
        if frame.get("event") == "block_append":
            await asyncio.sleep(COALESCE_WINDOW_SECONDS)
            _drain_batch(sub.queue, batch)
        for single in batch:
            await ws.send_str(_dumps(single))


def _drain_batch(queue: asyncio.Queue[dict], batch: list[dict]) -> None:
    """Merge what has piled up in the queue into `batch` while it was
    being built: consecutive appends of the same block coalesce into
    one frame (up to APPEND_FRAME_MAX_BYTES), everything else is kept
    in order as its own frame."""
    while True:
        try:
            nxt = queue.get_nowait()
        except asyncio.QueueEmpty:
            return
        last = batch[-1]
        if (
            nxt.get("event") == "block_append"
            and last.get("event") == "block_append"
            and nxt.get("task") == last.get("task")
            and nxt.get("epoch") == last.get("epoch")
            and nxt.get("block") == last.get("block")
            and len(last.get("text", "")) + len(nxt.get("text", ""))
            <= APPEND_FRAME_MAX_BYTES
        ):
            last["text"] += nxt.get("text", "")
        else:
            batch.append(nxt)


def _dumps(frame: dict) -> str:
    return json.dumps(frame, ensure_ascii=False, default=str)
