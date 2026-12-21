"""Tests for TUI block rendering helpers."""

from __future__ import annotations

import time
import zlib
from collections.abc import Callable

import pytest
from rich.style import Style
from rich.text import Text
from textual.app import App, ComposeResult
from textual.content import Content

from drcode.core.blocks import diff_text, linkify, markdown_text, streamable_markdown
from drcode.core.blocks import json_text as _json_text
from drcode.core.blocks import stamp_label as _stamp_label
from drcode.tui.blocks import AssistantBlock, ToolCallBlock, UserBlock


def _clicks(text: Text) -> list[tuple[str, str]]:
    """(plain substring, task id) for every span carrying an @click meta."""
    clicks: list[tuple[str, str]] = []
    for span in text.spans:
        style = span.style
        if isinstance(
            style, str
        ):  # pragma: no cover — linkify always sets Style objects
            style = Style.parse(style)
        if "@click" in style.meta:
            clicks.append(
                (text.plain[span.start : span.end], str(style.meta["@click"]))
            )
    return clicks


def test_json_text_keeps_full_body() -> None:
    """The trailing newline from the Syntax render is cropped by one
    character, not by a cell-length computation that would cut off
    almost the whole multi-line body."""
    text = _json_text('{"command": "ls"}')
    assert text.plain == '{\n  "command": "ls"\n}'


def test_json_text_invalid_json_falls_back_to_plain() -> None:
    text = _json_text("{truncated")
    assert text.plain == "{truncated"


def test_diff_text_unified_structure_and_colors() -> None:
    """diff_text renders a real unified diff: the removed line carries a
    different (non-null) style than the added line, hunk headers present."""
    text = diff_text("foo\nshared\n", "bar\nshared\n")
    lines = text.plain.splitlines()
    assert any(line.startswith("@@") for line in lines)
    assert any(line == "-foo" for line in lines)
    assert any(line == "+bar" for line in lines)
    removed_idx = text.plain.index("-foo")
    added_idx = text.plain.index("+bar")
    removed_styles = [s.style for s in text.spans if s.start <= removed_idx < s.end]
    added_styles = [s.style for s in text.spans if s.start <= added_idx < s.end]
    assert removed_styles and added_styles
    assert removed_styles != added_styles


def test_diff_text_write_file_all_added() -> None:
    """An empty 'old' side renders every content line as added (green)."""
    text = diff_text("", "alpha\nbeta\n")
    plain = text.plain
    assert "+alpha" in plain
    assert "+beta" in plain
    assert "\n-" not in plain  # no removed lines at all
    added_idx = text.plain.index("+alpha")
    added_styles = [s.style for s in text.spans if s.start <= added_idx < s.end]
    assert added_styles
    assert any(
        s.style != Style.null() for s in text.spans if s.start <= added_idx < s.end
    )


async def test_tool_call_block_edit_file_diff_body() -> None:
    """Expanding an edit_file block shows a unified diff of old_string →
    new_string instead of the raw JSON arguments."""

    class _Host(App[None]):
        def compose(self) -> ComposeResult:
            yield ToolCallBlock(
                'edit_file({"path": "a.py", "old_string": "foo\\nshared\\n",'
                ' "new_string": "bar\\nshared\\n"})'
            )

    async with _Host().run_test() as pilot:
        block = pilot.app.query_one(ToolCallBlock)
        block.remove_class("collapsed")
        block._redraw()
        assert block._body is not None
        plain = block._body.plain
        assert "@@" in plain
        assert "-foo" in plain
        assert "+bar" in plain
        assert '"old_string"' not in plain  # raw JSON is gone


async def test_tool_call_block_write_file_diff_body() -> None:
    """Expanding a write_file block shows the whole content argument as
    added lines (all green), never diffed against the file on disk."""

    class _Host(App[None]):
        def compose(self) -> ComposeResult:
            yield ToolCallBlock(
                'write_file({"path": "new.py", "content": "one\\ntwo\\n"})'
            )

    async with _Host().run_test() as pilot:
        block = pilot.app.query_one(ToolCallBlock)
        block.remove_class("collapsed")
        block._redraw()
        assert block._body is not None
        plain = block._body.plain
        assert "+one" in plain
        assert "+two" in plain
        assert "\n-" not in plain


async def test_tool_call_block_diff_survives_reredraw() -> None:
    """The diff body is cached like the JSON one: a collapse/expand cycle
    (history re-render path) shows the same diff without recomputation."""

    class _Host(App[None]):
        def compose(self) -> ComposeResult:
            yield ToolCallBlock('edit_file({"old_string": "foo", "new_string": "bar"})')

    async with _Host().run_test() as pilot:
        block = pilot.app.query_one(ToolCallBlock)
        block.remove_class("collapsed")
        block._redraw()
        body = block._body
        assert body is not None and "+bar" in body.plain
        # Collapse and re-expand: same cached body object.
        block.add_class("collapsed")
        block._redraw()
        block.remove_class("collapsed")
        block._redraw()
        assert block._body is body


async def test_tool_call_block_tester_prefix_diff_body() -> None:
    """A role-prefixed call line ("tester: edit_file(...)") renders the
    diff body just like the bare one."""

    class _Host(App[None]):
        def compose(self) -> ComposeResult:
            yield ToolCallBlock(
                'tester: edit_file({"old_string": "foo", "new_string": "bar"})'
            )

    async with _Host().run_test() as pilot:
        block = pilot.app.query_one(ToolCallBlock)
        block.remove_class("collapsed")
        block._redraw()
        assert block._body is not None
        assert "+bar" in block._body.plain
        assert "-foo" in block._body.plain


async def test_tool_call_block_diff_falls_back_to_json() -> None:
    """Non-edit tools, unparsable args and missing keys keep the
    highlighted-JSON body (or plain text)."""

    class _Host(App[None]):
        def compose(self) -> ComposeResult:
            yield ToolCallBlock('run_bash({"command": "ls"})')
            yield ToolCallBlock("edit_file({truncated)")
            yield ToolCallBlock('edit_file({"path": "a.py"})')

    async with _Host().run_test() as pilot:
        blocks = list(pilot.app.query(ToolCallBlock))
        for block in blocks:
            block.remove_class("collapsed")
            block._redraw()
        run_block, truncated_block, missing_block = blocks
        assert run_block._body is not None
        assert run_block._body.plain == '{\n  "command": "ls"\n}'
        # Unparsable args: plain-text fallback, no diff markers.
        assert truncated_block._body is not None
        assert truncated_block._body.plain == "{truncated"
        # Parsed but missing old_string/new_string: JSON body.
        assert missing_block._body is not None
        assert '"path"' in missing_block._body.plain


async def test_tool_call_block_body_is_full_json() -> None:
    """Expanding a tool-call block shows the whole re-indented JSON body."""

    class _Host(App[None]):
        def compose(self) -> ComposeResult:
            yield ToolCallBlock('run_bash({"command": "ls"})')

    async with _Host().run_test() as pilot:
        block = pilot.app.query_one(ToolCallBlock)
        block.remove_class("collapsed")
        block._redraw()
        assert block._body is not None
        assert block._body.plain == '{\n  "command": "ls"\n}'


async def test_tool_call_block_elapsed_counter() -> None:
    """A running call's header shows the elapsed time, fed by the spinner
    tick; after stop_spinner() the header carries no time suffix at all."""

    class _Host(App[None]):
        def compose(self) -> ComposeResult:
            yield ToolCallBlock('search_task_history({"query": "compaction"})')

    async with _Host().run_test() as pilot:
        block = pilot.app.query_one(ToolCallBlock)
        # A call that never ran shows no counter.
        assert block._elapsed_text() == ""
        block.start_spinner()
        assert block._run_started is not None
        # Sub-second elapsed time: no suffix (never "0s").
        block._run_started = time.monotonic() - 0.4
        block._redraw()
        assert block._elapsed_text() == ""
        header = block.render()
        assert isinstance(header, Content)
        assert "0s" not in header.plain
        block._run_started -= 12  # simulate a ~12.5 s call without sleeping
        block._redraw()
        header = block.render()
        assert isinstance(header, Content)
        assert "· 12s" in header.plain
        assert "· 12s" in block._elapsed_text()
        block.stop_spinner()
        # Stopped: no time suffix at all, marker back to idle.
        assert block._elapsed_text() == ""
        frozen = block.render()
        assert isinstance(frozen, Content)
        assert "0s" not in frozen.plain
        assert "12s" not in frozen.plain
        # No wrap for an hour-long (exaggerated) call.
        block.start_spinner()
        block._run_started -= 3725
        block._redraw()
        assert block._elapsed_text() == " · 62m05s"
        block.stop_spinner()
        assert block._elapsed_text() == ""


async def test_tool_call_block_counter_restarts_on_reattach() -> None:
    """A fresh block handed the spinner after a view re-render starts the
    counter from zero (its own _run_started); a stopped block shows no
    time suffix whatsoever."""

    class _Host(App[None]):
        def compose(self) -> ComposeResult:
            yield ToolCallBlock('run_bash({"command": "ls"})')

    async with _Host().run_test() as pilot:
        block = pilot.app.query_one(ToolCallBlock)
        block.start_spinner()
        assert block._run_started is not None
        block._run_started -= 20
        assert block._elapsed_text() == " · 20s"
        block.stop_spinner()
        assert block._elapsed_text() == ""
        # Fresh block (as _reattach_tool_spinner would get): counter at zero,
        # which renders as no suffix at all (never "0s").
        fresh = ToolCallBlock('run_bash({"command": "ls"})')
        await pilot.app.mount(fresh)
        fresh.start_spinner()
        assert fresh._elapsed_text() == ""
        fresh_header = fresh.render()
        assert isinstance(fresh_header, Content)
        assert "0s" not in fresh_header.plain
        fresh.stop_spinner()
        assert fresh._elapsed_text() == ""


async def test_tool_call_block_counter_never_wraps_stamp() -> None:
    """While a long tool call runs, the live elapsed counter eats into the
    header line: the header must shrink so the right-edge event stamp stays
    on the SAME line (previously the stamp wrapped once header + counter +
    stamp outgrew the row width)."""

    class _Host(App[None]):
        CSS = "ToolCallBlock { width: 100; }"

        def compose(self) -> ComposeResult:
            yield ToolCallBlock(
                'delegate_research({"task": "GOAL: '
                + "map the startup path " * 20
                + '"})'
            )

    async with _Host().run_test(size=(120, 10)) as pilot:
        block = pilot.app.query_one(ToolCallBlock)
        block.start_spinner()
        assert block._run_started is not None
        block._run_started -= 138  # a " · 2m18s" counter
        block._redraw()
        rendered = block.render()
        assert isinstance(rendered, Content)
        plain = rendered.plain
        stamp = _stamp_label(block.at)
        assert " · 2m18s" in plain
        assert stamp in plain
        # One single rendered line, fitting the widget's content width.
        assert "\n" not in plain
        assert len(plain) <= block.content_size.width


async def test_tool_call_block_header_uses_full_width_budget() -> None:
    """The primary-argument value is NOT capped by a fixed constant: on a
    wide terminal the header grows to the real available space between the
    block prefix and the right-edge stamp (previously it was pre-truncated
    to 60 characters in the constructor and _redraw had nothing to add)."""

    class _Host(App[None]):
        CSS = "ToolCallBlock { width: 200; }"

        def compose(self) -> ComposeResult:
            yield ToolCallBlock(
                'run_bash({"command": "echo '
                + "x" * 140
                + ' tail_marker_reaches_the_end"})'
            )

    async with _Host().run_test(size=(220, 10)) as pilot:
        block = pilot.app.query_one(ToolCallBlock)
        rendered = block.render()
        assert isinstance(rendered, Content)
        plain = rendered.plain
        # Single line, stamp still at the right edge…
        assert "\n" not in plain
        assert _stamp_label(block.at) in plain
        # …and the command value survives far beyond the old 60-char cap,
        # up to its very tail.
        assert "tail_marker_reaches_the_end" in plain
        assert "x" * 140 in plain


async def test_tool_call_block_long_header_keeps_stamp_aligned() -> None:
    """A header long enough to FILL the width budget must not push the
    event stamp one cell right of where short-header blocks put it
    (append_stamp's gap clamps to one cell, so a full-budget header used
    to land the stamp at column `width` while every other block's stamp
    ends at `width - 1`)."""

    class _Host(App[None]):
        CSS = "ToolCallBlock { width: 100; }"

        def compose(self) -> ComposeResult:
            yield ToolCallBlock('run_bash({"command": "' + "y" * 200 + '"})')
            yield ToolCallBlock("edit_file({})")

    async with _Host().run_test(size=(120, 10)) as pilot:
        long_block, short_block = pilot.app.query(ToolCallBlock)
        stamp = _stamp_label(long_block.at)
        # Same wall-clock second for both blocks → identical stamps.
        short_block.at = long_block.at
        short_block._redraw()
        ends = []
        for block in (long_block, short_block):
            rendered = block.render()
            assert isinstance(rendered, Content)
            plain = rendered.plain
            assert "\n" not in plain
            ends.append(plain.rindex(stamp) + len(stamp))
        assert ends[0] == ends[1]


def test_linkify_matches_task_mention() -> None:
    text = linkify(Text("see #69c8bd30 please"))
    assert _clicks(text) == [("#69c8bd30", "app.open_task('69c8bd30')")]


def test_linkify_normalizes_uppercase() -> None:
    text = linkify(Text("#ABCDEF12"))
    assert _clicks(text) == [("#ABCDEF12", "app.open_task('abcdef12')")]


def test_linkify_multiple_mentions() -> None:
    text = linkify(Text("#69c8bd30 then #0badf00d"))
    assert [(s, c) for s, c in _clicks(text)] == [
        ("#69c8bd30", "app.open_task('69c8bd30')"),
        ("#0badf00d", "app.open_task('0badf00d')"),
    ]


def test_linkify_rejects_non_ids() -> None:
    # 9 hex chars, 6 (CSS color), 4, 12, and an id after another '#':
    # none of these is a bare 8-hex mention.
    for source in (
        "#abcdef123",
        "#aabbcc",
        "#abcd",
        "#aabbccddeeff",
        "##69c8bd30",
        "#69c8bd3",  # 7 chars
        "no mention here",
    ):
        assert _clicks(linkify(Text(source))) == [], source


def test_linkify_hex_prefix_boundary() -> None:
    # A hex char right before the '#' is part of a longer token, not a
    # mention; a non-hex word char before '#' leaves the mention intact.
    assert _clicks(linkify(Text("a#69c8bd30"))) == []
    assert _clicks(linkify(Text("x#69c8bd30"))) == [
        ("#69c8bd30", "app.open_task('69c8bd30')")
    ]


def test_user_block_links_mentions() -> None:
    # UserBlock linkifies the RENDERED markdown Text inside render()'s
    # width-cache branch (no app needed: without layout the width falls
    # back to 80).
    block = UserBlock("check #69C8BD30")
    content = block.render()
    assert isinstance(content, Text)
    assert _clicks(content) == [("#69C8BD30", "app.open_task('69c8bd30')")]


def test_user_block_no_mentions_no_spans() -> None:
    block = UserBlock("nothing to see")
    content = block.render()
    assert isinstance(content, Text)
    assert _clicks(content) == []


async def test_assistant_block_links_mentions_in_rendered_markdown() -> None:
    class _Host(App[None]):
        def compose(self) -> ComposeResult:
            yield AssistantBlock("Mentioned #69c8bd30 in the answer.")

    async with _Host().run_test() as pilot:
        rendered = pilot.app.query_one(AssistantBlock).render()
    assert "#69c8bd30" in rendered.plain
    assert _clicks(rendered) == [("#69c8bd30", "app.open_task('69c8bd30')")]


async def test_assistant_block_streaming_tail_links_mentions() -> None:
    class _Host(App[None]):
        def compose(self) -> ComposeResult:
            yield AssistantBlock()

    async with _Host().run_test() as pilot:
        block = pilot.app.query_one(AssistantBlock)
        block.append("partial line without newline #69c8bd30")
        block._flush()
        rendered = block.render()
    # The raw (unformatted) streaming tail is linkified too.
    assert _clicks(rendered) == [("#69c8bd30", "app.open_task('69c8bd30')")]


# A broken rich/pygments lazy import inside a frozen bundle surfaces as
# ImportError; a bundle swapped under a live process as zlib.error — the
# real crash-20261221-172755 case. Neither may escape the render helpers.
_CRASHES = [
    ImportError("cannot import name 'get_lexer_by_name'"),
    zlib.error("Error -3 while decompressing data: incorrect header check"),
]


@pytest.mark.parametrize("crash", _CRASHES)
@pytest.mark.parametrize(
    ("call", "needle"),
    [
        (lambda: markdown_text("# heading\n\nbody text", 80), "body text"),
        (lambda: streamable_markdown("para one\npara two", 80), "para one"),
        (lambda: diff_text("foo\nshared\n", "bar\nshared\n"), "+bar"),
        (lambda: _json_text('{"command": "ls"}'), '"command"'),
    ],
)
def test_render_helpers_degrade_to_plain_text_on_pygments_crash(
    monkeypatch: pytest.MonkeyPatch,
    crash: Exception,
    call: Callable[[], Text],
    needle: str,
) -> None:
    """Any exception raised by the rich render (broken lazy import,
    zlib.error) degrades the helpers to plain, unstyled Text carrying the
    original text — never an escape."""

    def boom(self, renderable, options=None):
        raise crash

    monkeypatch.setattr("rich.console.Console.render", boom)
    result = call()
    assert isinstance(result, Text)
    assert needle in result.plain
    assert result.spans == []  # degraded, not partially styled


@pytest.mark.parametrize("crash", _CRASHES)
def test_markdown_text_keeps_full_source_on_degrade(
    monkeypatch: pytest.MonkeyPatch, crash: Exception
) -> None:
    def boom(self, renderable, options=None):
        raise crash

    monkeypatch.setattr("rich.console.Console.render", boom)
    result = markdown_text("# heading\n\nbody text", 80)
    assert result.plain == "# heading\n\nbody text"


async def test_assistant_block_render_degrades_when_pygments_crashes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The crash site itself (AssistantBlock.render) survives a broken
    pygments import and renders the raw message text instead."""

    def boom(self, renderable, options=None):
        raise zlib.error("Error -3 while decompressing data: incorrect header check")

    monkeypatch.setattr("rich.console.Console.render", boom)

    class _Host(App[None]):
        def compose(self) -> ComposeResult:
            yield AssistantBlock("hello **world**")

    async with _Host().run_test() as pilot:
        rendered = pilot.app.query_one(AssistantBlock).render()
    assert "hello" in rendered.plain
    assert "world" in rendered.plain
