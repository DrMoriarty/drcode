"""The server shell of the pipeline: the headless (no-Textual) frontend.

Epic E1 — the first non-TUI shell of the UI-neutral pipeline. The
pipeline layers (:mod:`drcode.core.pipeline`) own the state machine;
everything they need FROM the frontend flows through the
:class:`drcode.core.host.PipelineHost` seam, implemented here:

- :class:`.host.ServerHost` — the host seam over asyncio primitives,
  mirroring every pipeline event into a JSONL stream (stdout or file).
- :class:`.blocks.ServerStreamBlock` — the streamed chat blocks as
  plain accumulators that emit their lifecycle into the JSONL sink.
- :class:`.app_state.ServerAppState` — the core layers
  (:class:`drcode.core.pipeline.PipelineLayer`) assembled over
  ``CoreState`` without ``DrCodeApp``: the single-task headless runner,
  plus :func:`.app_state.run_serve` — the assembled pipeline inside the
  ``drcode serve`` server process.
- :mod:`.web` / :mod:`.auth` — the aiohttp REST surface of ``drcode
  serve`` (epic E2): task-lifecycle endpoints over the live manager,
  bearer-token + loopback + Host-header authentication. Imported lazily
  by ``run_serve`` only (aiohttp stays off every other startup path).

The WS stream channel and live blocks are epic E3; bundle packaging is
epic E4.
"""

from __future__ import annotations

from .app_state import ServerAppState, ServerVoiceHost
from .blocks import ServerStreamBlock
from .host import ServerHost

__all__ = [
    "ServerAppState",
    "ServerHost",
    "ServerStreamBlock",
    "ServerVoiceHost",
]
