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

The tool-call blocks additionally expose ``start_spinner`` /
``stop_spinner`` (called by the run loops directly, outside the
protocol): on the server they carry no rendering, so they are silent
no-ops.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

#: The JSONL sink a block mirrors its lifecycle into (a dict per event).
EventSink = Callable[[dict[str, Any]], None]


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
    ) -> None:
        self.kind = kind
        self._sink = sink
        self.block_id = block_id
        self.at = at or datetime.now(UTC)
        self.stream_epoch = 0
        self._content = initial_text
        self._finished = False
        self._begun = False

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
