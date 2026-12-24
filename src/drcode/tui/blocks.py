from __future__ import annotations

import json
import time
from datetime import datetime
from typing import Any

from rich.cells import cell_len
from rich.text import Text
from textual import events
from textual.containers import VerticalScroll
from textual.timer import Timer
from textual.widgets import Static

# UI-neutral markup builders live in drcode.core.blocks (reusable outside
# Textual); the widget classes below stay Textual-bound.
from ..core.blocks import (
    SPINNER_FRAMES as _SPINNER_FRAMES,
)
from ..core.blocks import (
    SPINNER_INTERVAL as _SPINNER_INTERVAL,
)
from ..core.blocks import (
    append_stamp as _append_stamp,
)
from ..core.blocks import (
    diff_text as _diff_text,
)
from ..core.blocks import (
    json_text as _json_text,
)
from ..core.blocks import (
    linkify,
)
from ..core.blocks import (
    markdown_text as _markdown_text,
)
from ..core.blocks import (
    stamp_label as _stamp_label,
)
from ..core.blocks import (
    streamable_markdown as _streamable_markdown,
)


class ChatLog(VerticalScroll):
    """The chat-history scroll (#chat-log).

    The gaps between blocks are CSS margin (`#chat-log > * { margin-bottom:
    1 }`), so those lines belong to NO widget: the block regions in the
    compositor's map exclude the margin, and the in-between lines are drawn
    by the parent VerticalScroll's background. The CHOPS renderer only sends
    dirty regions to the terminal, and on a scroll the gap lines land in
    dirty regions only by accident (the scrollbar column overlapping every
    line, a full-screen repaint) — when that doesn't happen, stale text from
    the previous frame survives in the gaps. The same class of artifact shows
    under a block that shrank (collapse click, markdown re-render after a
    stream ends). Full-viewport repaint on every scroll step eliminates it
    regardless of the compositor's dirty tracking; strip caching keeps the
    cost low (recompose of ~40 lines per frame).
    """

    # Anchored by construction (Textual's Widget.anchor mechanism): the
    # compositor pins the log to its bottom on every arrange while the
    # anchor is held, so content growth — streamed deltas, chunked drains,
    # plain mounts — keeps the tail on screen with no per-delta scrolling
    # and no races against stale max_scroll_y. Any user scroll (keyboard,
    # wheel, scrollbar) releases the anchor; scrolling back to the bottom
    # restores it (watch_scroll_y → _check_anchor).
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.anchor(True)

    def _on_mouse_scroll_down(self, event: events.MouseScrollDown) -> None:
        super()._on_mouse_scroll_down(event)
        # A wheel-down AT the bottom scrolls nowhere: _scroll_to has already
        # released the anchor, but watch_scroll_y never fires (the position
        # did not change) — re-run the restore check, or following would
        # silently die on the very gesture the user makes to confirm it.
        self._check_anchor()

    def _on_mouse_scroll_up(self, event: events.MouseScrollUp) -> None:
        super()._on_mouse_scroll_up(event)
        # Symmetric no-op for the reader at the bottom (scroll-up from the
        # bottom always moves, so this is only belt-and-braces) — and it
        # keeps the pair's behaviour uniform.
        self._check_anchor()

    def watch_scroll_y(self, old_value: float, new_value: float) -> None:
        super().watch_scroll_y(old_value, new_value)
        if round(old_value) != round(new_value):
            self.refresh()


class UserBlock(Static):
    """User message: full-width background with an accent bar on the left.

    Markdown-rendered content (headers, lists, bold, inline code and fenced
    code blocks are formatted) via the same `_markdown_text` pattern as
    AssistantBlock — width-cached and re-rendered on resize (markdown
    hard-wraps at the render width). The result is still a plain Text, not a
    rich renderable, so mouse selection stays clean; task-id mentions are
    linkified on the RENDERED Text and stay clickable.
    """

    DEFAULT_CSS = """
    UserBlock {
        background: $panel;
        border-left: thick $accent;
        padding: 1 2;
    }
    """

    def __init__(self, text: str) -> None:
        # Placeholder plain Text; the real content is markdown-rendered in
        # render() once the block knows its width (content_size is 0 until
        # layout). User messages are never streamed — plain markdown_text,
        # no _streamable_markdown.
        super().__init__(Text(text), expand=True)
        self._content = text
        self._text: Text | None = None
        self._width = 0

    def on_resize(self) -> None:
        # Markdown hard-wraps at the render width: a width change must
        # re-render, not just repaint.
        self._text = None
        self.refresh()

    def render(self) -> Text:
        width = self.content_size.width or self.size.width or 80
        if self._text is None or self._width != width:
            self._text = _markdown_text(self._content, width)
            # Linkify the RENDERED Text (markdown may swallow a line-initial
            # "#id" as an H1 — accepted, same trade-off as AssistantBlock),
            # inside the width cache branch so the cache rules stay untouched.
            linkify(self._text)
            self._width = width
        return self._text


class DeadEndBlock(Static):
    """The coder's dead-end report (the report_dead_end tool): a full-width
    panel with a RED bar on the left.

    The red bar is the whole point: the accent-barred UserBlock above is
    routine dialogue, a red bar means the goal is stopped — the block must
    be unmistakable among the other history blocks. Markdown-rendered with
    the same width-cached `_markdown_text` pattern as UserBlock, under a
    bold-red "dead end" header line; task-id mentions stay clickable.
    """

    DEFAULT_CSS = """
    DeadEndBlock {
        background: $panel;
        border-left: thick $error;
        padding: 1 2;
    }
    """

    def __init__(self, text: str) -> None:
        # Same lazy markdown render as UserBlock: content_size is 0 until
        # layout, so render() builds the Text once the width is known.
        super().__init__(Text(), expand=True)
        self._content = text
        self._text: Text | None = None
        self._width = 0

    def on_resize(self) -> None:
        # Markdown hard-wraps at the render width: re-render on a change.
        self._text = None
        self.refresh()

    def render(self) -> Text:
        width = self.content_size.width or self.size.width or 80
        if self._text is None or self._width != width:
            body = _markdown_text(self._content, width)
            linkify(body)
            # Style ONLY the header: a base style on the whole Text would
            # leak into the appended markdown body wherever the body has no
            # overriding style of its own.
            out = Text()
            out.append("dead end", style="bold red")
            out.append("\n")
            out.append_text(body)
            self._text = out
            self._width = width
        return self._text


class InputDeliveredBlock(UserBlock):
    """The audit record of a send_task_input delivery: a user-style block
    (accent left bar, like UserBlock) under an identifying header line.

    Rendered for `input-delivered` TaskEvents — the receiving task's
    record (header only: the delivered text itself lands in the
    transcript as a user prompt and renders as the neighbouring user
    block) and, with a body, the sender task's mirror if it ever uses
    this kind. The accent bar marks it as human-entered content; the
    header names who delivered the text and from which task. An empty
    body renders the bare header line — no dangling blank line.
    Markdown-rendered with the same width-cached
    `_markdown_text` pattern as UserBlock; task-id mentions stay
    clickable.
    """

    DEFAULT_CSS = """
    InputDeliveredBlock {
        background: $panel;
        border-left: thick $accent;
        padding: 1 2;
    }
    """

    def __init__(self, header: str, text: str) -> None:
        # Same lazy markdown render as UserBlock (see its __init__ note):
        # content_size is 0 until layout, so render() builds the Text once
        # the width is known.
        super().__init__(text)
        self._header = header

    def render(self) -> Text:
        width = self.content_size.width or self.size.width or 80
        if self._text is None or self._width != width:
            body = _markdown_text(self._content, width)
            linkify(body)
            # Style ONLY the header span: a base style on the whole Text
            # would leak into the appended markdown body wherever the body
            # carries no overriding style of its own.
            # Style ONLY the header span: a base style on the whole Text
            # would leak into the appended markdown body wherever the body
            # carries no overriding style of its own.
            out = Text()
            out.append(self._header, style="bold yellow")
            linkify(out)
            if self._content:
                out.append("\n")
                out.append_text(body)
            self._text = out
            self._width = width
        return self._text


def _header_line_width(widget: Static) -> int:
    """Usable width of a block's header line (0 before layout → fallback)."""
    return widget.content_size.width or widget.size.width or 80


def _fit_cells(text: str, max_cells: int) -> str:
    """Truncate plain text to `max_cells` display columns with an ellipsis
    ("" when even the ellipsis does not fit)."""
    if max_cells <= 0:
        return ""
    if cell_len(text) <= max_cells:
        return text
    # Text.truncate crops IN PLACE and returns None — mutate a throwaway
    # Text and read the result back.
    cropped = Text(text)
    cropped.truncate(max_cells, overflow="ellipsis")
    return cropped.plain


class ReasoningBlock(Static):
    """Collapsible model-reasoning block; collapsed by default, click to toggle.

    While the model is thinking, `append()` streams text into the block and
    an animated spinner runs in the header; `finish()` (the request stream
    ended) stops it. `thinking(False)` pauses the spinner mid-stream when the
    model moved on from thinking to the answer text.
    """

    def __init__(self, at: datetime | None = None) -> None:
        super().__init__(classes="reasoning collapsed")
        self.at = at or datetime.now()
        self._content = ""
        self._streaming = False
        self._flush_timer: Timer | None = None
        self._spin_timer: Timer | None = None
        self._spin_frame = 0
        # Markdown render of the body, cached and invalidated on content
        # change (see _render_body): a full markdown parse on every throttled
        # repaint would starve the event loop that drives the UI.
        self._body_key: tuple[Any, ...] = ()
        self._body_text: Text | None = None
        # Chat-view epoch this block belongs to; a mid-node view_task()
        # wipes the log and bumps the app's epoch, orphaning the block.
        self.stream_epoch = -1

    def begin(self) -> None:
        self._streaming = True
        self._set_thinking(True)
        self._redraw()

    def thinking(self, on: bool) -> None:
        """Spinner on/off while the stream is still running: True while a
        thinking part is arriving, False once text parts take over."""
        if self._streaming:
            self._set_thinking(on)

    def _set_thinking(self, on: bool) -> None:
        if on and self._spin_timer is None:
            self._spin_timer = self.set_interval(_SPINNER_INTERVAL, self._spin)
        elif not on and self._spin_timer is not None:
            self._spin_timer.stop()
            self._spin_timer = None

    def _spin(self) -> None:
        self._spin_frame = (self._spin_frame + 1) % len(_SPINNER_FRAMES)
        if self.is_attached:
            self._redraw()

    def append(self, delta: str) -> None:
        # Content is accumulated immediately (a mid-node view_task() carries
        # it over), but the redraw is throttled: _redraw rebuilds the full
        # Text from the whole accumulated content — doing that per delta
        # saturates the event loop (which also drives the UI) and makes
        # keyboard/mouse input lag while the agent runs.
        self._content += delta
        if self._flush_timer is None:
            self._flush_timer = self.set_timer(0.1, self._flush)

    def _flush(self) -> None:
        self._flush_timer = None
        if self.is_attached:
            self._redraw()

    def set_content(self, text: str) -> None:
        """Fill from history (not streaming)."""
        self._content = text
        self._redraw()

    def get_content(self) -> str:
        """The accumulated content so far (the stream view reads it to
        carry already-streamed text over a mid-node re-render)."""
        return self._content

    def finish(self) -> None:
        if self._flush_timer is not None:
            self._flush_timer.stop()
            self._flush_timer = None
        self._streaming = False
        self._set_thinking(False)
        self._redraw()

    def on_unmount(self) -> None:
        # A view switch wipes the block mid-stream: stop the animation, so
        # an orphaned widget doesn't keep ticking until the run ends.
        self._set_thinking(False)

    def on_click(self) -> None:
        # A mouse-up that lands on the block after a drag-selection still
        # fires `Click`, but collapsing here re-renders the widget and
        # invalidates the in-progress selection on the parent scrollable,
        # so the selected text is dropped instead of copied. Honour the
        # selection instead of toggling when one is active.
        if self.screen.selections:
            return
        self.toggle_class("collapsed")
        self._redraw()

    def on_resize(self) -> None:
        # The stamp is pushed to the right edge by padding: re-pad on width
        # changes (terminal resize).
        self._redraw()

    def _redraw(self) -> None:
        collapsed = self.has_class("collapsed")
        arrow = "▸" if collapsed else "▾"
        status = (
            f" {_SPINNER_FRAMES[self._spin_frame]}"
            if self._spin_timer is not None
            else ""
        )
        text = Text.assemble((f"{arrow} Reasoning{status}", "bold dim"))
        _append_stamp(text, _stamp_label(self.at), _header_line_width(self))
        if not collapsed:
            text.append("\n")
            body = self._render_body()
            if body is not None:
                text.append(body)
        self.update(text)

    def _render_body(self) -> Text | None:
        """Markdown render of the accumulated reasoning content.

        Live-highlight the already-received complete fragments while the model
        still streams; render the finished block as full markdown. The cache
        key (streaming flag, content, rendered width) re-renders only when the
        body actually changed — the animated spinner lives in the header, not
        in the body.
        """
        if not self._content:
            return Text("(empty)", "dim italic")
        width = self.content_size.width or self.size.width or 80
        if self._body_key == (self._streaming, self._content, width):
            return self._body_text
        renderer = _streamable_markdown if self._streaming else _markdown_text
        self._body_key = (self._streaming, self._content, width)
        self._body_text = renderer(self._content, width)
        return self._body_text


class AssistantBlock(Static):
    """Live assistant answer, streamed directly into the chat log.

    Grows in place like ReasoningBlock, so the text appears between the
    reasoning and tool-call blocks while the model is still producing it
    (instead of a preview panel under the chat log).
    """

    def __init__(self, text: str = "") -> None:
        super().__init__(classes="assistant")
        self._content = text
        self._text: Text | None = None
        self._width = 0
        self._streaming = False
        self._flush_timer: Timer | None = None
        # Chat-view epoch this block belongs to; see ReasoningBlock.
        self.stream_epoch = -1

    def append(self, delta: str) -> None:
        # Streaming mode: raw text, throttled repaint. Rendering the full
        # markdown (Rich parse + highlighting of the whole accumulated
        # answer) on every delta starves the event loop that also drives
        # the UI — the markdown is rendered once when the stream finishes.
        self._streaming = True
        self._content += delta
        if self._flush_timer is None:
            self._flush_timer = self.set_timer(0.1, self._flush)

    def _flush(self) -> None:
        self._flush_timer = None
        if self.is_attached:
            self._text = None
            # layout=True: the block's height is auto (computed at layout
            # time from the renderable) and the content just grew — a
            # repaint-only refresh would paint into the stale region and
            # clip the message to the old height until some other event
            # forces a re-layout.
            self.refresh(layout=True)

    def finish(self) -> None:
        if self._flush_timer is not None:
            self._flush_timer.stop()
            self._flush_timer = None
        self._streaming = False
        self._text = None
        self.refresh(layout=True)

    def set_content(self, text: str) -> None:
        """Fill or replace the markdown (also used for history rendering)."""
        self._content = text
        self._streaming = False
        self._text = None
        self.refresh()

    def get_content(self) -> str:
        """The accumulated content so far (see ReasoningBlock.get_content)."""
        return self._content

    def on_resize(self) -> None:
        self._text = None
        self.refresh()

    def render(self) -> Text:
        width = self.content_size.width or self.size.width or 80
        if self._text is None or self._width != width:
            if self._streaming:
                # Format the already-received complete lines live; the
                # still-producing tail streams in as raw text.
                self._text = _streamable_markdown(self._content, width)
            else:
                self._text = _markdown_text(self._content, width)
            # Linkify the RENDERED Text (markdown may swallow a line-initial
            # "#id" as an H1 — accepted), inside the width cache branch so
            # the cache rules stay untouched: the per-repaint regex over
            # text.plain is negligible.
            linkify(self._text)
            self._width = width
        return self._text


class ToolCallBlock(Static):
    """Collapsible tool-call block; collapsed by default, click to toggle.

    Header shows the tool name plus the value of its primary argument
    ("⚙ edit_file src/drcode/agent.py") in gray; expanding reveals the
    full arguments as syntax-highlighted JSON (keys, strings, numbers and
    punctuation in their own colors; unparsable arguments stay plain) —
    except for the file-edit tools, which render as a colored unified
    diff computed from the call arguments (edit_file: old_string →
    new_string; write_file: the whole content as added lines), falling
    back to the JSON body when the args don't carry the expected keys.
    """

    # Which parameter carries the "main" value when a tool takes several
    # (checked in order; the first present wins). Single-argument tools
    # always show that one argument's value.
    _MAIN_PARAM_KEYS = ("path", "command", "pattern", "question")

    def __init__(self, call: str, at: datetime | None = None) -> None:
        super().__init__(classes="tool-call collapsed")
        self._header, self._args = self._split(call)
        # The primary-argument value is kept FULL (never truncated here):
        # the width-aware fitting happens in _redraw against the real
        # available space between the block prefix and the elapsed
        # counter / timestamp — a fixed cap would waste a wide terminal.
        self._primary_suffix = self._primary_arg_value(self._args)
        self.at = at or datetime.now()
        self._spin_timer: Timer | None = None
        self._spin_frame = 0
        # Elapsed-execution counter: monotonic start of the running call.
        self._run_started: float | None = None
        # Highlighted-JSON body, computed lazily on first expand (the
        # pygments pass is not free and a collapsed block never shows it);
        # width-independent, so it survives terminal resizes.
        self._body: Text | None = None
        self._redraw()

    def start_spinner(self) -> None:
        """Tool execution in progress: animate the header marker until
        stop_spinner() (the result event) — or unmount (the view was
        switched away) — stops it."""
        if self._spin_timer is None:
            self._spin_timer = self.set_interval(_SPINNER_INTERVAL, self._spin)
            self._run_started = time.monotonic()

    def stop_spinner(self) -> None:
        if self._spin_timer is not None:
            self._spin_timer.stop()
            self._spin_timer = None
        if self.is_attached:
            self._redraw()

    def _spin(self) -> None:
        self._spin_frame = (self._spin_frame + 1) % len(_SPINNER_FRAMES)
        if self.is_attached:
            self._redraw()

    def on_unmount(self) -> None:
        # A view switch wipes the block while the tool is still running: the
        # animation must not keep ticking on an orphaned widget (the fresh
        # block created on re-render gets its own spinner).
        if self._spin_timer is not None:
            self._spin_timer.stop()
            self._spin_timer = None

    @staticmethod
    def _split(call: str) -> tuple[str, str]:
        """Split "name(args)" (possibly with a prefix like "tester: ") into
        (header, args). Falls back to (call, "") if the shape is unexpected."""
        open_idx = call.find("(")
        if open_idx != -1 and call.endswith(")"):
            return call[:open_idx].rstrip(), call[open_idx + 1 : -1]
        return call, ""

    @classmethod
    def _primary_arg_value(cls, args: str) -> str:
        """Return " value" (FULL, untruncated) for the tool's primary
        argument, "" if none; _redraw fits the joined header to the
        available width."""
        try:
            parsed = json.loads(args) if args else None
        except ValueError:
            return ""
        if not isinstance(parsed, dict) or not parsed:
            return ""
        if len(parsed) == 1:
            value = next(iter(parsed.values()))
        else:
            value = next((parsed[k] for k in cls._MAIN_PARAM_KEYS if k in parsed), None)
        if value is None:
            return ""
        text = " ".join(str(value).split())
        if not text:
            return ""
        return f" {text}"

    def on_click(self) -> None:
        # A mouse-up that lands on the block after a drag-selection still
        # fires `Click`, but collapsing here re-renders the widget and
        # invalidates the in-progress selection on the parent scrollable,
        # so the selected text is dropped instead of copied. Honour the
        # selection instead of toggling when one is active.
        if self.screen.selections:
            return
        self.toggle_class("collapsed")
        self._redraw()

    def on_resize(self) -> None:
        # The stamp is pushed to the right edge by padding: re-pad on width
        # changes (terminal resize).
        self._redraw()

    def _elapsed_text(self) -> str:
        """The " · 12s" header suffix while the call runs (live counter,
        fed by the same tick as the spinner frames); "" when the call is
        not running or has run for less than a second (no "0s" noise)."""
        if self._spin_timer is None or self._run_started is None:
            return ""
        seconds = time.monotonic() - self._run_started
        if seconds < 1:
            return ""
        total = int(seconds)
        if total >= 60:
            return f" · {total // 60}m{total % 60:02d}s"
        return f" · {total}s"

    @staticmethod
    def _tool_name(header: str) -> str:
        """Bare tool name from the header: role-prefixed call lines
        ("tester: edit_file(...)") carry the name after the prefix."""
        if ": " in header:
            return header.rsplit(": ", 1)[-1]
        return header

    @classmethod
    def _diff_body(cls, tool: str, args: str) -> Text | None:
        """Diff body for file-edit tools (edit_file: old_string →
        new_string; write_file: the whole content as added lines),
        computed STRICTLY from the call arguments — the file on disk may
        have changed since the call and must never be consulted. None
        when the args don't parse, lack the expected string keys, or
        would render an empty diff (caller falls back to JSON)."""
        try:
            parsed = json.loads(args) if args else None
        except ValueError:
            return None
        if not isinstance(parsed, dict):
            return None
        if tool == "edit_file":
            old = parsed.get("old_string")
            new = parsed.get("new_string")
            if not isinstance(old, str) or not isinstance(new, str) or old == new:
                return None
            return _diff_text(old, new)
        if tool == "write_file":
            content = parsed.get("content")
            if not isinstance(content, str) or not content:
                return None
            return _diff_text("", content)
        return None

    def _redraw(self) -> None:
        # Plain Text, not a markup string — tool arguments are model JSON and
        # may contain bracket sequences Textual's markup parser takes for tags.
        arrow = "▸" if self.has_class("collapsed") else "▾"
        marker = (
            _SPINNER_FRAMES[self._spin_frame] if self._spin_timer is not None else "⚙"
        )
        prefix = f"{arrow} {marker} "
        stamp = _stamp_label(self.at)
        elapsed = self._elapsed_text()
        width = _header_line_width(self)
        # The live " · 2m18s" counter grows while the call runs; truncate
        # the header so prefix + header + counter + stamp always stays on
        # ONE line. Without this the counter is not part of the budget and
        # append_stamp's minimum one-cell gap pushes the row past its
        # width — the event time wrapped to the next line (worst on the
        # longest headers, e.g. delegate_research's GOAL preview).
        # One EXTRA cell beyond append_stamp's own gap: a header filled to
        # a "- 1" budget makes append_stamp's pad clamp to its minimum and
        # lands the stamp at column `width` — one cell RIGHT of where every
        # short-header block's stamp sits (`width - 1`). Reserving the cell
        # keeps the stamp aligned across long and short headers alike.
        budget = width - cell_len(prefix) - cell_len(elapsed) - len(stamp) - 2
        text = Text(prefix + _fit_cells(self._header + self._primary_suffix, budget))
        if elapsed:
            text.append(elapsed, "dim")
        _append_stamp(text, stamp, width)
        if not self.has_class("collapsed") and self._args:
            if self._body is None:
                self._body = self._diff_body(
                    self._tool_name(self._header), self._args
                ) or _json_text(self._args)
            text.append("\n").append(self._body)
        self.update(text)
