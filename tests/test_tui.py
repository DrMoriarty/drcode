"""Smoke tests for the TUI (drcode.tui.app) using textual's pilot harness.

These run the real app headlessly: mount, task creation through the
new-task form, sidebar/status rendering, service events and the task
actions (cancel, done, hold, delete, kind cycle). No model is configured
in tests, so agent runs stop at the "Model is not configured" guard —
no network access happens.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any, cast

import pytest
from pydantic_ai import ModelRequest, ModelResponse
from pydantic_ai.messages import TextPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel
from rich.markup import render as render_markup
from rich.text import Text
from textual import events
from textual.command import Command, CommandList
from textual.css.query import NoMatches
from textual.geometry import Offset
from textual.selection import Selection as ScreenSelection
from textual.widgets import ListView, RadioButton, Static, TextArea
from textual.widgets._list_item import ListItem
from textual.widgets.text_area import Selection

from drcode import agent_model
from drcode.agent import serialize_messages
from drcode.models import TaskEvent, TaskKind, TaskStatus
from drcode.providers import AgentRole
from drcode.settings import ProjectSettings
from drcode.storage import Storage
from drcode.task_search import TaskHit
from drcode.tui.app import DrCodeApp
from drcode.tui.blocks import AssistantBlock, UserBlock
from drcode.tui.chat_timeline import (
    _full_escape,
    _split_agent_marker,
    _split_chat_text,
)
from drcode.tui.command_providers import (
    SettingsPalette,
    role_model_options_provider,
)
from drcode.tui.confirm_dialog import ConfirmDialog
from drcode.tui.inputs import NewTaskInput
from drcode.tui.setup_dialog import ModelSetupDialog
from drcode.tui.sidebar import TaskItem
from tests.network_mocks import (
    ScriptedState,
    text_response,
    tool_response,
    wait_until,
)

# -- mounting ------------------------------------------------------------------


async def test_app_mounts_with_new_task_form(app: DrCodeApp) -> None:
    async with app.run_test():
        # No tasks yet: the new-task form covers the chat view.
        assert app._new_task_mode
        assert app.query_one("#nt-input")
        assert app.query_one("#chat-input")
        assert app.query_one("#sidebar", ListView) is not None


async def test_new_task_input_renders_at_zero_content_width(app: DrCodeApp) -> None:
    # At very narrow terminals (~30–40 columns) the layout can squeeze
    # #nt-input down to its border box, collapsing content_size.width to 0;
    # the stock TextArea placeholder wrapping then crashes in rich's
    # chop_cells with `range() arg 3 must not be zero`. The render_line
    # guard degrades to a blank strip instead.
    async with app.run_test(size=(40, 24)) as pilot:
        inp = app.query_one("#nt-input", NewTaskInput)
        assert not inp.text and inp.placeholder  # placeholder path is live
        for width in (40, 35, 32, 30):
            await pilot.resize_terminal(width, 24)
            await pilot.pause()
            assert inp.render_line(0).cell_length == inp.size.width


async def test_app_mounts_sidebar_with_existing_tasks(project_root: Path) -> None:
    app = DrCodeApp(project_root)
    app.manager.create("existing task", "first prompt")
    async with app.run_test() as pilot:
        await pilot.pause()
        assert len(app.manager.all_tasks()) == 1
        assert app.viewed_id is not None


# -- new-task form ----------------------------------------------------------------


async def test_create_task_through_ui(app: DrCodeApp) -> None:
    async with app.run_test() as pilot:
        # Skip the first-start setup dialog (no model configured in tests).
        await pilot.press("escape")
        await pilot.pause()
        nt_input = app.query_one("#nt-input", TextArea)
        nt_input.text = "Build the thing\nwith details"
        await pilot.press("ctrl+enter")
        await pilot.pause()

        tasks = app.manager.all_tasks()
        assert len(tasks) == 1
        task = tasks[0]
        # A fresh form always opens on research (see _KIND_CYCLE).
        assert task.kind is TaskKind.RESEARCH
        assert [e.text for e in task.pending_input] == ["Build the thing\nwith details"]
        # No model configured: the run stops at the guard and the task
        # stays active with its prompt kept (it will be sent once a model
        # is available).
        assert task.status is TaskStatus.ACTIVE
        # The form is left after creation.
        assert not app._new_task_mode


async def test_new_task_form_kind_switch_and_cancel(app: DrCodeApp) -> None:
    async with app.run_test() as pilot:
        # Skip the first-start setup dialog (no model configured in tests).
        await pilot.press("escape")
        await pilot.pause()
        nt_input = app.query_one("#nt-input", TextArea)
        nt_input.text = "a bug report"
        await pilot.press("tab")
        assert app.new_task_kind is TaskKind.FEATURE

        await pilot.press("tab")
        assert app.new_task_kind is TaskKind.BUG

        # esc cancels the form without creating anything.
        await pilot.press("escape")
        await pilot.pause()
        assert app.manager.all_tasks() == []
        assert app._new_task_mode is False


async def test_submit_empty_form_creates_nothing(app: DrCodeApp) -> None:
    async with app.run_test() as pilot:
        await pilot.press("ctrl+enter")
        await pilot.pause()
        assert app.manager.all_tasks() == []


# -- chat rendering ----------------------------------------------------------------


def _fat_transcript(turns: int) -> list[dict]:
    """Serialized user/assistant alternation — two blocks per turn."""
    messages: list[ModelRequest | ModelResponse] = []
    for i in range(turns):
        messages.append(ModelRequest(parts=[UserPromptPart(content=f"question {i}")]))
        messages.append(ModelResponse(parts=[TextPart(content=f"answer {i}")]))
    return serialize_messages(messages)


async def test_view_task_renders_pending_prompt(app: DrCodeApp) -> None:
    task = app.manager.create("shown task", "the original prompt")
    async with app.run_test() as pilot:
        await pilot.pause()
        # on_mount opened the first task automatically.
        assert app.viewed_id == task.id
        rendered = "\n".join(
            str(w.render()) for w in app.query_one("#chat-log").children
        )
        assert "the original prompt" in rendered


async def test_view_task_drains_fat_history_in_chunks(app: DrCodeApp) -> None:
    """A fat history mounts in chunks (input stays responsive); the drain
    must still end with the full timeline on screen and batching off."""
    task = app.manager.create("fat task", "prompt")
    task.messages = _fat_transcript(80)
    task.status = TaskStatus.COMPLETED
    async with app.run_test() as pilot:
        await pilot.pause()
        app.view_task(task.id)
        for _ in range(30):  # let the chunked drain run to completion
            await pilot.pause()
            if not app._chat_batching:
                break
        assert not app._chat_batching
        assert app._chat_batch == []
        log = app.query_one("#chat-log")
        # 2 blocks per turn + the still-pending original prompt.
        assert len(log.children) == 161
        rendered = "\n".join(str(w.render()) for w in log.children)
        assert "question 0" in rendered
        assert "answer 79" in rendered


async def test_drain_survives_dropped_call_later(app: DrCodeApp) -> None:
    """Regression (task #79099479): a dropped schedule (`call_later`, the
    drain's primary path, returns False when the message pump is
    closed/closing and never queues the Callback) used to kill the drain
    chain after the first chunk — the history stayed truncated at the chunk
    boundary with batching stuck on, swallowing every later live write (the
    whole tester round). The timer fallback must still drain everything."""
    task = app.manager.create("fat task", "prompt")
    task.messages = _fat_transcript(80)
    task.status = TaskStatus.COMPLETED
    async with app.run_test() as pilot:
        await pilot.pause()
        calls = {"n": 0}
        original = app.call_later

        def drop_first_schedule(callback, *args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                return False  # pump "closed": Callback never queued
            return original(callback, *args, **kwargs)

        app.call_later = drop_first_schedule  # type: ignore[method-assign]
        # The queued prompt left the pending input (the delta re-render
        # would otherwise be a no-op): the view_task below must rebuild.
        task.pending_input.clear()
        app.view_task(task.id)
        for _ in range(60):
            await pilot.pause()
            if not app._chat_batching:
                break
        assert calls["n"] >= 1  # the drop actually happened
        assert not app._chat_batching
        assert app._chat_batch == []
        log = app.query_one("#chat-log")
        # 2 blocks per turn (the rebuild no longer counts the drained
        # pending prompt — its input was cleared above).
        assert len(log.children) == 160
        rendered = "\n".join(str(w.render()) for w in log.children)
        assert "answer 79" in rendered


async def test_watchdog_resumes_dead_drain(app: DrCodeApp) -> None:
    """A drain chain that died outright (schedule dropped AND starved) is
    resurrected by the 1 s poll watchdog: pending blocks still mount and
    batching turns off."""
    task = app.manager.create("fat task", "prompt")
    task.messages = _fat_transcript(80)
    task.status = TaskStatus.COMPLETED
    async with app.run_test() as pilot:
        await pilot.pause()
        app.view_task(task.id)
        for _ in range(30):
            await pilot.pause()
            if not app._chat_batching:
                break
        assert not app._chat_batching
        # Simulate a new fat batch whose chain died right after the first
        # chunk: batching on, chunks pending, no progress for ages.
        app._chat_batching = True
        app._chat_batch_epoch = app._chat_epoch
        app._chat_batch = [
            Static(f"late block {i}", classes="chat-block") for i in range(40)
        ]
        app._chat_drain_at = time.monotonic() - 10
        app._poll_chat_drain()  # one 1 s poll tick
        for _ in range(60):
            await pilot.pause()
            if not app._chat_batching:
                break
        assert not app._chat_batching
        assert app._chat_batch == []
        rendered = "\n".join(
            str(w.render()) for w in app.query_one("#chat-log").children
        )
        assert "late block 39" in rendered


async def test_stale_drain_chain_leaves_new_view_alone(app: DrCodeApp) -> None:
    """A stale chain (scheduled under an older _chat_epoch, detected via
    the epoch captured per callback) must neither mount its chunks into
    the new view's log nor wipe the newer flush's state."""
    fat = app.manager.create("fat task", "prompt")
    fat.messages = _fat_transcript(80)
    fat.status = TaskStatus.COMPLETED
    other = app.manager.create("other task", "other prompt")
    async with app.run_test() as pilot:
        await pilot.pause()
        app.view_task(fat.id)
        stale_epoch = app._chat_epoch
        # Switch away before any drain chunk beyond the first could run:
        # the fat view's chain is now stale, the other view owns the log.
        app.view_task(other.id)
        app._drain_chat_batch(stale_epoch)  # the stale chain's callback fires
        await pilot.pause()  # let deferred DOM removal / queued callbacks settle
        # The stale callback neither mounted fat-view chunks…
        rendered = "\n".join(
            str(w.render()) for w in app.query_one("#chat-log").children
        )
        assert "question 0" not in rendered
        assert "other prompt" in rendered
        # …nor touched the new view's (already settled) drain state.
        assert not app._chat_batching
        assert app._chat_batch == []


async def test_view_switch_mid_drain_drops_stale_chunks(app: DrCodeApp) -> None:
    """Opening another task while a fat drain is still pending must not
    leak the old view's blocks into the new view's log."""
    fat = app.manager.create("fat task", "prompt")
    fat.messages = _fat_transcript(80)
    fat.status = TaskStatus.COMPLETED
    other = app.manager.create("other task", "other prompt")
    async with app.run_test() as pilot:
        await pilot.pause()
        app.view_task(fat.id)
        # Switch away before any drain chunk beyond the first could run.
        app.view_task(other.id)
        for _ in range(30):
            await pilot.pause()
            if not app._chat_batching:
                break
        assert not app._chat_batching
        rendered = "\n".join(
            str(w.render()) for w in app.query_one("#chat-log").children
        )
        assert "question 0" not in rendered
        assert "other prompt" in rendered


# -- fat live writes (split mount through the drain) --------------------------


def _fat_tool_output(lines: int = 400) -> str:
    """A pytest-like tool result big enough to trip the live-mount limit."""
    return "\n".join(
        f"PASSED tests/test_mod_{i:03d}.py::test_thing_{i}" for i in range(lines)
    )


def test_split_chat_text_parts_render_standalone() -> None:
    """Every part of a split markup string must render on its own: the tags
    still open at a part boundary are closed at its end and re-opened at the
    next part's start (an unclosed [dim] would raise MarkupError)."""
    text = (
        "[dim]head\n"
        + "\n".join(f"line {i} \\[escaped]" for i in range(300))
        + "\n[/]tail after close"
    )
    parts = _split_chat_text(text, 500)
    assert len(parts) > 1
    for part in parts:
        render_markup(part)  # must not raise
    assert "line 0" in parts[0]
    assert "tail after close" in parts[-1]
    # The still-open tag is re-opened at each continuation part.
    assert parts[1].startswith("[dim]")
    # Splitting never invents or loses visible text (tags aside).
    joined = "".join(render_markup(part).plain for part in parts)
    for i in (0, 1, 150, 299):
        # rendered plain text has the escape un-done: \[ → [
        assert f"line {i} [escaped]" in joined


def test_split_chat_text_hard_splits_long_line() -> None:
    """A single over-long line (no newline to split at) is cut at
    markup-safe positions; escaped brackets never end up split."""
    text = "[bold]start \\[lit] " + "y" * 10_000 + " end[/]"
    parts = _split_chat_text(text, 1_000)
    assert len(parts) > 5
    for part in parts:
        render_markup(part)
    # No part starts with a bare '[' that used to be an escape sequence.
    for part in parts[1:]:
        assert not part.startswith("[lit]")


def test_split_chat_text_raw_bracket_sequences_survive_render() -> None:
    """Regression: a tool/tester write containing a sequence rich's escape()
    leaves raw (e.g. `a[?]` — first char after `[` outside [a-z#/@]) used to
    crash the TUI when the write was split (_CHAT_LIVE_MOUNT_LIMIT path): the
    splitter counted `[?]` as an open tag while the Textual parser treats it
    as literal text, so the appended closers outnumbered the real open tags
    and each part raised MarkupError("auto closing tag … has nothing to
    close"). Raw text is now fully escaped (every `[`), so the splitter's
    tag stack matches the Textual parser's."""
    from textual.markup import MarkupError, to_content

    nasty = "a[?] [/] \\[lit] [] [Q] [!] back\\slash"
    text = "[dim]" + _full_escape((nasty + "\n") * 1_000) + "[/]"
    assert len(text) > 16_000
    parts = _split_chat_text(text, 4_000)
    assert len(parts) > 1
    for part in parts:
        to_content(part)  # must not raise MarkupError

    # The escape round-trips: the rendered plain text keeps the literal
    # brackets (and backslashes) the raw text carried.
    joined = "".join(to_content(part).plain for part in parts)
    assert "a[?]" in joined
    assert "\\[lit]" in joined
    assert "back\\slash" in joined

    # The short (non-split) path is consistent for the same input.
    with pytest.raises(MarkupError):
        # sanity: the UNescaped raw text inside [dim]…[/] still breaks the
        # parser once a stray closer shows up (this is what we fixed).
        to_content("[dim]a[?] x[/][/]")
    to_content(f"[dim]{_full_escape('a[?] x')}[/]")  # escaped: fine


def test_full_escape_round_trips_brackets_and_backslashes() -> None:
    """_full_escape escapes every bracket exactly once and leaves
    backslashes alone: the rendered text must be byte-identical to the
    raw input (doubling backslashes would corrupt every path or escape
    sequence a tool prints, since Textual renders a `\\\\` pair
    literally)."""
    from textual.markup import to_content

    raw = "plain [tag?] and \\[literal] and back\\slash"
    escaped = _full_escape(raw)
    assert "\\[" in escaped
    # every original backslash and bracket yields exactly ONE escape char
    assert escaped.count("\\") == raw.count("\\") + raw.count("[")
    # rendered back: brackets and backslashes exactly as in the raw text
    assert to_content(escaped).plain == raw


def test_split_chat_text_preserves_separators_exactly() -> None:
    """Splitting must neither lose nor invent text: the newline between two
    lines travels with the closing part (it used to be swallowed at every
    part boundary), and hard-split pieces of one over-long line are glued
    back WITHOUT an invented newline."""
    from textual.markup import to_content

    # Many short lines: every boundary newline survives.
    text = "[dim]" + _full_escape("ab\n" * 3_000) + "[/]"
    parts = _split_chat_text(text, 1_000)
    assert len(parts) > 5
    joined = "".join(to_content(part).plain for part in parts)
    assert joined == to_content(text).plain

    # One over-long line: no newline in the raw text — none in the render.
    text = "[dim]" + _full_escape("z" * 9_000 + "a[?]x") + "[/]"
    parts = _split_chat_text(text, 4_000)
    assert len(parts) > 2
    joined = "".join(to_content(part).plain for part in parts)
    assert joined == to_content(text).plain
    assert "\n" not in joined


def test_split_agent_marker_canonical_and_fallbacks() -> None:
    """Agent-initiative options lose the marker prefix in their DISPLAY
    text (rendered with ★ instead); the stored option keeps it — the
    click answer must send the full original text back to the model."""
    canonical = "(agent's suggestion, not from your request): включить попутную находку"
    assert _split_agent_marker(canonical) == (True, "включить попутную находку")

    # Uppercase / no space after the colon.
    assert _split_agent_marker("(AGENT'S SUGGESTION, NOT FROM YOUR REQUEST):Do X") == (
        True,
        "Do X",
    )

    # Localized fallback formulations a model may drift into.
    assert _split_agent_marker("(предложение агента): своё") == (True, "своё")
    assert _split_agent_marker("(моя инициатива): помочь") == (True, "помочь")

    # Marker NOT in the head but deep in the text: the option is still
    # recognized as agent-initiative, and the parenthesized marker span
    # is cut out of the display text.
    tail = "Продолжить работу (agent's suggestion, not from your request)"
    assert _split_agent_marker(tail) == (True, "Продолжить работу")
    tail_mid = "Починить тесты (agent's suggestion), потом деплой"
    assert _split_agent_marker(tail_mid) == (True, "Починить тесты, потом деплой")

    # Deep marker WITHOUT parentheses: still starred, text kept whole
    # (nothing safe to cut).
    deep = "x" * 61 + " mentioning not from your request deep in the text"
    assert _split_agent_marker(deep) == (True, deep.strip())

    # Plain options pass through untouched.
    plain = "Да, заведи багрепорт"
    assert _split_agent_marker(plain) == (False, plain)

    # Marker without a colon at the head: the parenthesized span is cut.
    no_colon = "(agent's suggestion, not from your request) weird shape"
    assert _split_agent_marker(no_colon) == (True, "weird shape")


async def test_clarification_render_stars_agent_options(app: DrCodeApp) -> None:
    """Agent-initiative options render with a ★ and lose the marker prefix;
    a dim footnote explains the ★ — but only when at least one option has
    it. The stored option text is untouched (the click sends it verbatim)."""
    from drcode.models import Clarification

    def rendered() -> str:
        return "\n".join(
            str(w.content)  # pyright: ignore[reportAttributeAccessIssue]
            for w in app.query(".chat-block")
        )

    async with app.run_test() as pilot:
        await pilot.pause()
        app._write_clarification(
            Clarification.single(
                "Register the poll?",
                options=[
                    "Да, заведи багрепорт",
                    (
                        "(agent's suggestion, not from your request): "
                        "включить попутную находку"
                    ),
                ],
            )
        )
        await pilot.pause()
        text = rendered()
        assert "включить попутную находку" in text
        # The agent option is rendered with a ★, the plain one without.
        assert "[bold yellow]★[/] [@click=app.pick_option(1)]" in text
        assert "★[/] [@click=app.pick_option(0)]" not in text
        # The marker prefix is stripped from the DISPLAY text only.
        assert "agent's suggestion" not in text
        assert (
            "★ — option proposed by the agent on its own initiative, "
            "not part of your request." in text
        )
        # Plain option untouched: rendered verbatim inside the click span.
        assert (
            "[@click=app.pick_option(0)][underline cyan]Да, заведи багрепорт[/]" in text
        )

        # Without agent options: no star, no footnote.
        app._write_clarification(Clarification.single("Which one?", ["a", "b"]))
        await pilot.pause()
        tail = rendered().split("Which one?")[1]
        assert "★" not in tail
        assert "option proposed by the agent" not in tail


async def test_clarification_render_agent_proposals_block(app: DrCodeApp) -> None:
    """Structural agent proposals (Clarification.agent_proposals) render as
    a starred block AFTER the plain options, with click indices continuing
    the numbering, and turn the ★ footnote on. A legacy Clarification
    without the field renders as before."""
    from drcode.models import Clarification

    def rendered() -> str:
        return "\n".join(
            str(w.content)  # pyright: ignore[reportAttributeAccessIssue]
            for w in app.query(".chat-block")
        )

    async with app.run_test() as pilot:
        await pilot.pause()
        app._write_clarification(
            Clarification.single(
                "Which fix?",
                options=["Откатить миграцию", "Починить индекс"],
                agent_proposals=["Заведи багрепорт: зависшие job_runs"],
            )
        )
        await pilot.pause()
        text = rendered()
        # Plain options: no stars, indices 0 and 1.
        assert "★[/] [@click=app.pick_option(0)]" not in text
        assert "★[/] [@click=app.pick_option(1)]" not in text
        assert "[@click=app.pick_option(0)][underline cyan]Откатить миграцию[/]" in text
        assert "[@click=app.pick_option(1)][underline cyan]Починить индекс[/]" in text
        # The proposal: starred, its index CONTINUES after the options.
        assert (
            "[bold yellow]★[/] [@click=app.pick_option(2)]"
            "[underline cyan]Заведи багрепорт: зависшие job_runs[/]" in text
        )
        # The footnote is on because a starred option exists.
        assert (
            "★ — option proposed by the agent on its own initiative, "
            "not part of your request." in text
        )

        # Legacy stored clarification without the field: plain render.
        legacy = Clarification.single("Which one?", ["a", "b"])
        assert legacy.questions[0].agent_proposals == []
        app._write_clarification(legacy)
        await pilot.pause()
        tail = rendered().split("Which one?")[1]
        assert "★" not in tail
        assert "option proposed by the agent" not in tail


async def test_pick_option_accepts_agent_proposal_index(app: DrCodeApp) -> None:
    """action_pick_option validates against the COMBINED list (options +
    agent_proposals): a click on a starred proposal submits the proposal
    text; an out-of-range index is a no-op."""
    from drcode.models import Clarification

    task = app.manager.create("feature", "prompt")
    task.clarification = Clarification.single(
        "Which fix?",
        options=["Откатить миграцию"],
        agent_proposals=["Заведи багрепорт: зависшие job_runs"],
    )
    async with app.run_test() as pilot:
        await pilot.pause()
        app.view_task(task.id)
        await pilot.pause()
        # Index 1 is the proposal (continues after the single option).
        app.action_pick_option(1)
        await pilot.pause()
        # (The task's creation prompt also sits in pending_input — it was
        # never consumed; the proposal is appended after it.)
        assert [e.text for e in task.pending_input][-1] == (
            "Заведи багрепорт: зависшие job_runs"
        )
        # Out of range: no-op.
        pending_before = list(task.pending_input)
        app.action_pick_option(2)
        app.action_pick_option(-1)
        await pilot.pause()
        assert list(task.pending_input) == pending_before


async def test_clarification_package_render_per_question(app: DrCodeApp) -> None:
    """A batched package renders EVERY question with its own clickable
    options; package options carry the question index in the click id
    (app.pick_option(<q>, <i>)) and the questions are numbered."""
    from drcode.models import Clarification, ClarificationItem

    def rendered() -> str:
        return "\n".join(
            str(w.content)  # pyright: ignore[reportAttributeAccessIssue]
            for w in app.query(".chat-block")
        )

    async with app.run_test() as pilot:
        await pilot.pause()
        app._write_clarification(
            Clarification(
                questions=[
                    ClarificationItem(
                        question="Какая БД?", options=["Postgres", "SQLite"]
                    ),
                    ClarificationItem(
                        question="Завести задачу?",
                        agent_proposals=["Да, заведи багрепорт"],
                    ),
                ]
            )
        )
        await pilot.pause()
        text = rendered()
    # Both questions render, numbered in order.
    assert "1. Какая БД?" in text
    assert "2. Завести задачу?" in text
    # Question 0's options: flat within the question but question-indexed.
    assert "[@click=app.pick_option(0,0)][underline cyan]Postgres[/]" in text
    assert "[@click=app.pick_option(0,1)][underline cyan]SQLite[/]" in text
    # Question 1's proposal: starred, index 0 WITHIN its question.
    assert (
        "[bold yellow]★[/] [@click=app.pick_option(1,0)]"
        "[underline cyan]Да, заведи багрепорт[/]" in text
    )


async def test_pick_option_in_package_collects_combined_answer(
    app: DrCodeApp,
) -> None:
    """Clicking an option in a BATCHED package does not send alone: it fills
    the question's line in the chat input, and submitting sends all the
    lines as ONE pending_input (one line per question, newline-joined)."""
    from drcode.models import Clarification, ClarificationItem

    task = app.manager.create("research", "plan it")
    task.clarification = Clarification(
        questions=[
            ClarificationItem(question="Какая БД?", options=["Postgres", "SQLite"]),
            ClarificationItem(question="Завести задачу?", options=["Да", "Нет"]),
        ]
    )
    async with app.run_test() as pilot:
        await pilot.pause()
        app.view_task(task.id)
        await pilot.pause()
        # Click q1's second option, then q2's first one.
        app.action_pick_option(0, 1)
        await pilot.pause()
        assert app.chat_input.text == "SQLite"
        app.action_pick_option(1, 0)
        await pilot.pause()
        # The draft holds one line per question, in question order.
        assert app.chat_input.text == "SQLite\nДа"
        # Enter (submit) sends the combined answer as a single pending_input
        # entry (after the creation prompt that is still queued).
        app.submit_chat_input()
        await pilot.pause()
        assert [e.text for e in task.pending_input][-1] == "SQLite\nДа"
        # The draft state is consumed: the input is empty again.
        assert app.chat_input.text == ""
        # Stale picks do not leak into a fresh package render.
        task.clarification = Clarification.single("next round?")
        app._write_clarification(task.clarification)
        await pilot.pause()
        assert app._clarification_picks == {}


async def test_pick_option_package_keeps_typed_free_text(app: DrCodeApp) -> None:
    """Free text typed into a question's line survives a later click: the
    draft adopts the current input lines before adding the picked option."""
    from drcode.models import Clarification, ClarificationItem

    task = app.manager.create("research", "plan it")
    task.clarification = Clarification(
        questions=[
            ClarificationItem(question="Какая БД?"),
            ClarificationItem(question="Завести задачу?", options=["Да", "Нет"]),
        ]
    )
    async with app.run_test() as pilot:
        await pilot.pause()
        app.view_task(task.id)
        await pilot.pause()
        # The user typed a free-text answer for question 1...
        app.chat_input.load_text("SQLite, но с миграцией")
        # ...then clicked question 2's option.
        app.action_pick_option(1, 1)
        await pilot.pause()
        assert app.chat_input.text == "SQLite, но с миграцией\nНет"


async def test_pick_option_multiple_accumulates_and_toggles(app: DrCodeApp) -> None:
    """A MULTIPLE-choice question never submits or replaces on click: clicks
    toggle membership in the accumulated set, the draft line shows the set
    "; "-joined, and Enter submits the joined line as ONE pending_input."""
    from drcode.models import Clarification, ClarificationItem

    task = app.manager.create("research", "plan it")
    task.clarification = Clarification(
        questions=[
            ClarificationItem(
                question="Какие меры оформить в бэклог?",
                options=["мера 1", "мера 2", "мера 3", "мера 4"],
                multiple=True,
            )
        ]
    )
    async with app.run_test() as pilot:
        await pilot.pause()
        app.view_task(task.id)
        await pilot.pause()
        # Clicks accumulate, nothing is sent (pending_input unchanged apart
        # from the creation prompt).
        app.action_pick_option(0, 1)
        await pilot.pause()
        assert app.chat_input.text == "мера 2"
        assert len(task.pending_input) == 1  # only the creation prompt
        app.action_pick_option(0, 3)
        await pilot.pause()
        assert app.chat_input.text == "мера 2; мера 4"
        # Clicking a selected option again unselects it (toggle).
        app.action_pick_option(0, 1)
        await pilot.pause()
        assert app.chat_input.text == "мера 4"
        app.action_pick_option(0, 0)
        await pilot.pause()
        assert app.chat_input.text == "мера 1; мера 4"
        # Enter submits the accumulated set as one answer.
        app.submit_chat_input()
        await pilot.pause()
        assert [e.text for e in task.pending_input][-1] == "мера 1; мера 4"
        assert app.chat_input.text == ""


async def test_pick_option_multiple_single_question_renders_question_indexed_ids(
    app: DrCodeApp,
) -> None:
    """A single MULTIPLE-choice question is rendered with the question-
    indexed click ids (app.pick_option(0, <i>)) instead of the legacy flat
    ones, and the hint advertises the multi-select behaviour."""
    from drcode.models import Clarification, ClarificationItem

    def rendered() -> str:
        return "\n".join(
            str(w.content)  # pyright: ignore[reportAttributeAccessIssue]
            for w in app.query(".chat-block")
        )

    app.manager.create("research", "plan it")
    async with app.run_test() as pilot:
        await pilot.pause()
        app._write_clarification(
            Clarification(
                questions=[
                    ClarificationItem(
                        question="Какие файлы трогать?",
                        options=["a.py", "b.py"],
                        multiple=True,
                    )
                ]
            )
        )
        await pilot.pause()
        text = rendered()
    assert "[@click=app.pick_option(0,0)][underline cyan]a.py[/]" in text
    assert "[@click=app.pick_option(0,1)][underline cyan]b.py[/]" in text
    assert "app.pick_option(0)]" not in text  # no legacy flat id
    assert "Multiple choices allowed" in text
    assert "Click an option or answer in the input below" not in text


async def test_pick_option_multiple_empty_enter_submits_nothing(app: DrCodeApp) -> None:
    """Submitting a MULTIPLE-choice question with nothing selected and no
    text is a valid "none of them" answer, not a no-op; without a
    multiple question an empty Enter still does nothing."""
    from drcode.models import Clarification, ClarificationItem

    task = app.manager.create("research", "plan it")
    task.clarification = Clarification(
        questions=[
            ClarificationItem(
                question="Какие меры оформить в бэклог?",
                options=["мера 1", "мера 2"],
                multiple=True,
            )
        ]
    )
    async with app.run_test() as pilot:
        await pilot.pause()
        app.view_task(task.id)
        await pilot.pause()
        # Click then unselect everything: the input is empty again, Enter
        # still submits the "nothing" answer.
        app.action_pick_option(0, 0)
        await pilot.pause()
        app.action_pick_option(0, 0)
        await pilot.pause()
        assert app.chat_input.text == ""
        app.submit_chat_input()
        await pilot.pause()
        assert [e.text for e in task.pending_input][-1] == "(nothing)"
        # ...and without an open multiple question an empty Enter is a no-op.
        app.chat_input.clear()
        app.submit_chat_input()
        await pilot.pause()
        assert [e.text for e in task.pending_input][-1] == "(nothing)"


async def test_pick_option_multiple_manual_text_overrides_clicks(
    app: DrCodeApp,
) -> None:
    """Free text typed into a multiple question's line overrides the
    accumulated click set for THAT question (both at render and at
    submit); clicking the question's options again switches back to the
    click set."""
    from drcode.models import Clarification, ClarificationItem

    task = app.manager.create("research", "plan it")
    task.clarification = Clarification(
        questions=[
            ClarificationItem(
                question="Какие меры?", options=["мера 1", "мера 2"], multiple=True
            ),
            ClarificationItem(question="Какая БД?", options=["Postgres", "SQLite"]),
        ]
    )
    async with app.run_test() as pilot:
        await pilot.pause()
        app.view_task(task.id)
        await pilot.pause()
        # Accumulate clicks on question 1...
        app.action_pick_option(0, 0)
        app.action_pick_option(0, 1)
        await pilot.pause()
        assert app.chat_input.text == "мера 1; мера 2"
        # ...then override the line with manual text and click question 2.
        app.chat_input.load_text("мера 1 и ещё своя\n")
        app.action_pick_option(1, 0)
        await pilot.pause()
        # The manual text survived the click on the OTHER question...
        assert app.chat_input.text == "мера 1 и ещё своя\nPostgres"
        app.submit_chat_input()
        await pilot.pause()
        assert [e.text for e in task.pending_input][-1] == "мера 1 и ещё своя\nPostgres"
        # ...but clicking the overridden question's own options switches it
        # back to the click set. (The submit above answered the pending
        # clarification, so re-ask a fresh identical package first.)
        task.clarification = Clarification(
            questions=[
                ClarificationItem(
                    question="Какие меры?", options=["мера 1", "мера 2"], multiple=True
                ),
                ClarificationItem(question="Какая БД?", options=["Postgres", "SQLite"]),
            ]
        )
        app._write_clarification(task.clarification)
        await pilot.pause()
        app.action_pick_option(0, 1)
        await pilot.pause()
        assert app.chat_input.text == "мера 2"


async def test_pick_option_multiple_legacy_flat_id_accumulates(app: DrCodeApp) -> None:
    """A legacy flat click id (app.pick_option(<i>)) pointing at a
    multiple-choice single question validates against the combined list and
    follows the accumulate path — immediate-submit is disabled for
    multiple."""
    from drcode.models import Clarification, ClarificationItem

    task = app.manager.create("research", "plan it")
    task.clarification = Clarification(
        questions=[
            ClarificationItem(
                question="Какие?",
                options=["a", "b"],
                agent_proposals=["c"],
                multiple=True,
            )
        ]
    )
    async with app.run_test() as pilot:
        await pilot.pause()
        app.view_task(task.id)
        await pilot.pause()
        # Flat ids (option is None): index 2 is the starred proposal.
        app.action_pick_option(0)
        await pilot.pause()
        assert app.chat_input.text == "a"
        assert len(task.pending_input) == 1  # nothing sent
        app.action_pick_option(2)
        await pilot.pause()
        assert app.chat_input.text == "a; c"
        app.action_pick_option(0)
        await pilot.pause()
        assert app.chat_input.text == "c"


async def test_fat_live_write_mounts_through_drain(app: DrCodeApp) -> None:
    """A fat live write (a big tool result) is NOT one synchronous mount:
    it seeds the chunked drain, the ledger counts it as ONE live entry, and
    once the drain ends the whole text is on screen with batching off."""
    app.manager.create("task", "prompt")
    async with app.run_test() as pilot:
        await pilot.pause()
        fat = _fat_tool_output()
        markup = f"[dim]{fat}[/]"
        assert len(markup) > 16_000
        app._write_chat(markup, note=("tool", markup, None))
        assert app._chat_batching  # seeded the drain, not one fat mount
        assert len(app._live_tail) == 1  # one logical write, not one per part
        assert app._live_tail[0][1] == markup
        for _ in range(60):
            await pilot.pause()
            if not app._chat_batching:
                break
        assert not app._chat_batching
        assert app._chat_batch == []
        log = app.query_one("#chat-log")
        parts = [w for w in log.children if w.__class__.__name__ == "_ChatPart"]
        assert len(parts) > 1  # actually split, actually several blocks
        rendered = "\n".join(str(w.render()) for w in log.children)
        assert "test_mod_000" in rendered
        assert "test_mod_399" in rendered


async def test_fat_live_write_view_switch_drops_tail(app: DrCodeApp) -> None:
    """Switching tasks while a split fat write is still draining must not
    leak its parts into the new view's log (the _chat_epoch guard)."""
    app.manager.create("task", "prompt")
    other = app.manager.create("other", "other prompt")
    async with app.run_test() as pilot:
        await pilot.pause()
        app._write_chat(f"[dim]{_fat_tool_output()}[/]")
        app.view_task(other.id)  # bumps the epoch, owns the log now
        for _ in range(60):
            await pilot.pause()
            if not app._chat_batching:
                break
        assert not app._chat_batching
        assert app._chat_batch == []
        rendered = "\n".join(
            str(w.render()) for w in app.query_one("#chat-log").children
        )
        assert "test_mod_000" not in rendered
        assert "other prompt" in rendered


async def test_fat_live_write_follows_tail_only_at_bottom(app: DrCodeApp) -> None:
    """The live-follow drain scrolls like a plain live write: a reader at
    the bottom keeps tracking the tail across the chunks; a reader who
    scrolled up is not yanked down."""
    app.manager.create("task", "prompt")
    async with app.run_test() as pilot:
        await pilot.pause()
        log = app.query_one("#chat-log")
        app._write_chat(f"[dim]{_fat_tool_output()}[/]")
        for _ in range(60):
            await pilot.pause()
            if not app._chat_batching:
                break
        assert not app._chat_batching
        # The reader never scrolled: the anchored log keeps tracking the
        # tail across the chunked mounts.
        await pilot.pause()
        assert log.scroll_offset.y >= log.max_scroll_y

        # Now a second fat write with the reader scrolling up after its
        # first chunk: the remaining chunks must not yank the view down.
        app._write_chat(f"[dim]{_fat_tool_output(500)}[/]")
        await pilot.pause()  # first chunk mounts + its deferred scroll lands
        log.scroll_to(y=0, animate=False)
        for _ in range(60):
            await pilot.pause()
            if not app._chat_batching:
                break
        assert not app._chat_batching
        assert log.scroll_offset.y == 0  # not yanked down by the chunks


async def test_fat_live_write_delta_view_reconciles(app: DrCodeApp) -> None:
    """A split fat write that mirrors a timeline entry (a fat service event)
    keeps the delta re-render working: one ledger entry reconciles against
    the timeline and the next view_task of the same task skips the rebuild."""
    task = app.manager.create("task", "prompt")
    async with app.run_test() as pilot:
        await pilot.pause()
        count_before = app._rendered_count
        assert count_before is not None
        fat_event = "\n".join(f"detail line {i}" for i in range(2_000))
        app._show_event(task, fat_event)
        for _ in range(60):
            await pilot.pause()
            if not app._chat_batching:
                break
        assert not app._chat_batching
        assert len(app._live_tail) == 1
        # The delta path reconciles the single ledger entry against the
        # timeline tail — no full rebuild, no duplicated event line.
        assert app._try_delta_view(task.id) is True
        log = app.query_one("#chat-log")
        rendered = "\n".join(str(w.render()) for w in log.children)
        assert rendered.count("detail line 1999") == 1
        assert app._live_tail == []


async def test_service_event_persisted_and_shown(app: DrCodeApp) -> None:
    task = app.manager.create("eventful", "prompt")
    async with app.run_test() as pilot:
        app._show_event(task, "something happened")
        await pilot.pause()
        assert task.events[-1].text == "something happened"
        # Persisted on disk as well.
        stored = Storage(app.project_root).load_all()
        assert stored[0].events[-1].text == "something happened"
        # And rendered in the chat (the task is open in the view).
        rendered = "\n".join(
            str(w.render()) for w in app.query_one("#chat-log").children
        )
        assert "something happened" in rendered


async def test_task_env_event_from_worker_thread_draws_live(app: DrCodeApp) -> None:
    """A worktree event logged from a worker thread (not the app thread)
    must be drawn live — one appended line via call_from_thread — instead
    of waiting for the next full view_task() rebuild (_on_app_thread bug:
    _thread_id was never assigned, the live branch was dead)."""
    import asyncio

    task = app.manager.create("isolated", "prompt")
    async with app.run_test() as pilot:
        await pilot.pause()
        results: list[bool] = []

        def _worker() -> None:
            results.append(app._on_app_thread())
            app._task_env_event(task.id, "worktree clean, nothing to snapshot")

        # A plain thread.join() here would block the event loop and
        # deadlock the worker's call_from_thread — await an executor
        # thread instead so the loop keeps serving the hop.
        await asyncio.get_running_loop().run_in_executor(None, _worker)
        await pilot.pause()
        assert results == [False]  # the worker really is off the app thread
        assert app._on_app_thread()  # ...while the app thread is recognized
        rendered = "\n".join(
            str(w.render()) for w in app.query_one("#chat-log").children
        )
        assert "worktree clean, nothing to snapshot" in rendered


async def test_on_app_thread_true_on_app_thread(app: DrCodeApp) -> None:
    async with app.run_test():
        assert app._on_app_thread()


async def test_view_task_same_task_delta_appends_without_wipe(app: DrCodeApp) -> None:
    """Re-opening the SAME task appends only the new timeline tail — the
    already-mounted blocks keep their identity (no wipe-and-remount, no
    multi-second flash on fat histories)."""
    task = app.manager.create("delta task", "prompt")
    task.status = TaskStatus.COMPLETED
    task.pending_input.clear()
    task.messages = _fat_transcript(3)
    async with app.run_test() as pilot:
        await pilot.pause()
        app.view_task(task.id)
        await pilot.pause()
        log = app.query_one("#chat-log")
        before = [id(w) for w in log.children]
        # A new service event lands in task.events without a live draw.
        task.events.append(TaskEvent(text="snapshot committed"))
        app.view_task(task.id)
        await pilot.pause()
        after = [id(w) for w in log.children]
        assert after[: len(before)] == before  # prefix kept, not remounted
        assert len(after) == len(before) + 1
        assert "snapshot committed" in str(log.children[-1].render())


async def test_ctx_dialog_failure_degrades_not_crashes(
    app: DrCodeApp, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failure while building the context reports (click on the context
    counter) degrades to an error toast + a service event — the app and
    the run survive (principle 717651f7); the dialog just does not open."""
    import drcode.tui.task_status_view as tsv

    def boom(*args: object, **kwargs: object) -> object:
        raise TypeError("'>' not supported between NoneType and int")

    monkeypatch.setattr(tsv, "task_reports", boom)
    from drcode.tui.ctx_dialog import ContextDialog

    task = app.manager.create("ctx-crash", "prompt")
    task.messages = _fat_transcript(1)
    async with app.run_test() as pilot:
        await pilot.pause()
        app.view_task(task.id)
        await pilot.pause()
        app.action_show_ctx_dialog()
        for _ in range(50):
            await pilot.pause()
            if task.events and "Context dialog failed" in task.events[-1].text:
                break
        # The failure is logged as a service event (persisted).
        assert task.events
        assert task.events[-1].kind == "system"
        assert "Context dialog failed" in task.events[-1].text
        # The app is alive: no dialog pushed on top, the screen still there.
        assert not isinstance(app.screen, ContextDialog)
        assert app.query_one("#chat-log") is not None


async def test_view_task_delta_skips_rebuild_when_nothing_new(app: DrCodeApp) -> None:
    task = app.manager.create("quiet task", "prompt")
    task.status = TaskStatus.COMPLETED
    task.pending_input.clear()
    task.messages = _fat_transcript(3)
    async with app.run_test() as pilot:
        await pilot.pause()
        app.view_task(task.id)
        await pilot.pause()
        log = app.query_one("#chat-log")
        before = [id(w) for w in log.children]
        assert app.view_task(task.id) is None
        assert [id(w) for w in log.children] == before


async def test_view_task_delta_falls_back_to_full_rebuild(app: DrCodeApp) -> None:
    """Delta state is fragile by design: a live mount (streaming block,
    event line) or a rewritten (compacted) transcript must force the full
    wipe-and-remount path again."""
    task = app.manager.create("live task", "prompt")
    task.status = TaskStatus.COMPLETED
    task.pending_input.clear()
    task.messages = _fat_transcript(3)
    async with app.run_test() as pilot:
        await pilot.pause()
        app.view_task(task.id)
        await pilot.pause()
        log = app.query_one("#chat-log")
        before = [id(w) for w in log.children]

        # A live block mounted outside the timeline invalidates the delta.
        app._write_chat("[dim]live block[/]")
        task.events.append(TaskEvent(text="later event"))
        app.view_task(task.id)
        await pilot.pause()
        after = [id(w) for w in log.children]
        assert after != before  # full rebuild: blocks were remounted
        rendered = "\n".join(str(w.render()) for w in log.children)
        assert "later event" in rendered

        # A shrunken (compacted) transcript must rebuild too, never append
        # onto a longer rendered prefix.
        before = [id(w) for w in log.children]
        task.messages = _fat_transcript(2)
        app.view_task(task.id)
        await pilot.pause()
        after = [id(w) for w in log.children]
        assert after != before
        rendered = "\n".join(str(w.render()) for w in log.children)
        assert "question 1" in rendered


async def test_view_task_delta_reconciles_streamed_tail(app: DrCodeApp) -> None:
    """Live writes that mirror the next timeline entries (noted into the
    live-tail ledger by _write_chat) keep the delta path alive: the
    following view_task appends only what the live view is missing instead
    of wiping the log (the end-of-turn / end-of-round rebuilds)."""
    task = app.manager.create("streamed task", "prompt")
    task.status = TaskStatus.COMPLETED
    task.pending_input.clear()
    base = _fat_transcript(3)
    task.messages = base
    async with app.run_test() as pilot:
        await pilot.pause()
        app.view_task(task.id)
        for _ in range(30):
            await pilot.pause()
            if not app._chat_batching:
                break
        log = app.query_one("#chat-log")
        before = [id(w) for w in log.children]

        # Simulate the run's live tail: the consumed prompt drawn as a user
        # block and the streamed answer block (mounted empty, content grows
        # in place) — both mirrored by the timeline entries the transcript
        # gains at the node boundary.
        app._write_history_line("user", "question 3")
        block = AssistantBlock()
        app._write_chat(block, note=("assistant", "", block))
        block.append("answer 3")
        # Now the transcript catches up (the node-boundary persist): the
        # first three turns keep their identity (same timestamps), the new
        # turn appends.
        task.messages = base + serialize_messages(
            [
                ModelRequest(parts=[UserPromptPart(content="question 3")]),
                ModelResponse(parts=[TextPart(content="answer 3")]),
            ]
        )
        app.view_task(task.id)
        await pilot.pause()
        after = [id(w) for w in log.children]
        assert after[: len(before)] == before  # nothing remounted
        # The two live writes (user prompt + streamed answer) are the only
        # additions — the view_task re-render appended nothing.
        assert len(after) == len(before) + 2
        assert "question 3" in str(log.children[-2].render())
        assert "answer 3" in str(log.children[-1].render())
        assert app._rendered_count is not None  # delta bookkeeping alive
        assert app._live_tail == []


async def test_view_task_delta_streamed_mismatch_rebuilds(app: DrCodeApp) -> None:
    """A live block whose content does NOT match the timeline (still
    streaming, or a text the transcript disagrees with) must fall back to
    the full rebuild."""
    task = app.manager.create("mismatch task", "prompt")
    task.status = TaskStatus.COMPLETED
    task.pending_input.clear()
    task.messages = _fat_transcript(3)
    async with app.run_test() as pilot:
        await pilot.pause()
        app.view_task(task.id)
        for _ in range(30):
            await pilot.pause()
            if not app._chat_batching:
                break
        log = app.query_one("#chat-log")
        before = [id(w) for w in log.children]

        block = AssistantBlock()
        app._write_chat(block, note=("assistant", "", block))
        block.append("still streaming…")  # transcript has no such entry
        after = [id(w) for w in log.children]
        assert after[: len(before)] == before  # nothing happened yet
        task.messages = _fat_transcript(4)
        app.view_task(task.id)
        await pilot.pause()
        after = [id(w) for w in log.children]
        assert after != before  # full rebuild: the ledger did not reconcile
        assert app._live_tail == []


async def test_view_task_delta_survives_prompt_consumption(app: DrCodeApp) -> None:
    """A queued prompt rendered as a pending bubble becomes a regular user
    entry once the run consumes it into the transcript (same timestamp —
    the request is backdated, same block look): the transition must keep
    the delta path instead of forcing a rebuild."""
    task = app.manager.create("pending task", "the queued brief")
    task.status = TaskStatus.ACTIVE
    async with app.run_test() as pilot:
        await pilot.pause()
        app.view_task(task.id)
        for _ in range(30):
            await pilot.pause()
            if not app._chat_batching:
                break
        log = app.query_one("#chat-log")
        before = [id(w) for w in log.children]
        assert len(before) == 1  # the pending bubble

        # The run consumed the prompt into the transcript (backdated to the
        # typing time) and streamed the answer live.
        typed_at = task.pending_input[0].at
        task.pending_input.clear()
        block = AssistantBlock()
        app._write_chat(block, note=("assistant", "", block))
        block.append("the answer")
        app._pending_rendered.clear()
        part = UserPromptPart(content="the queued brief")
        part.timestamp = typed_at
        req = ModelRequest(parts=[part])
        req.timestamp = typed_at
        task.messages = serialize_messages(
            [req, ModelResponse(parts=[TextPart(content="the answer")])]
        )
        app.view_task(task.id)
        await pilot.pause()
        after = [id(w) for w in log.children]
        assert after[: len(before)] == before  # the bubble stayed (no wipe)
        assert len(after) == len(before) + 1
        assert "the answer" in str(log.children[-1].render())


# -- full-pipeline delta runs (FunctionModel stub) ---------------------------------


@pytest.fixture
def configured_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DRCODE_MODEL", "mock-model")
    monkeypatch.setenv("DRCODE_API_KEY", "mock-key")
    monkeypatch.setenv("DRCODE_BASE_URL", "http://127.0.0.1:1/v1")


@pytest.fixture
def scripted(monkeypatch: pytest.MonkeyPatch) -> ScriptedState:
    state = ScriptedState()
    monkeypatch.setattr(
        agent_model, "build_model", lambda cfg, announce_wait=None: state.model()
    )
    return state


def _spy_wipes(app: DrCodeApp) -> list[int]:
    """Record every chat-log wipe (the full rebuild's remove_children)."""
    log = app.query_one("#chat-log")
    wipes: list[int] = []
    orig = log.remove_children

    def spy() -> None:
        wipes.append(len(log.children))
        orig()

    log.remove_children = spy  # type: ignore[method-assign]
    return wipes


async def test_pipeline_final_answer_never_wipes_chat(
    project_root: Path,
    configured_env: None,
    scripted: ScriptedState,
) -> None:
    """The task watched live through a whole pipeline run (agent answer →
    mark_done → tester round) must not wipe-and-remount the chat: the
    streamed blocks are reconciled against the timeline by the ledger and
    every end-of-turn / end-of-round view_task appends only the tail."""
    app = DrCodeApp(project_root)
    task = app.manager.create("delta pipeline", "do the thing")
    scripted.steps = [
        text_response("work done"),  # dev round
        tool_response("set_verification", {"success": True}),  # tester
        text_response("all good"),
    ]
    # Emulate the production loop (see test_tui_consumed_prompt).
    asyncio.get_running_loop().set_task_factory(asyncio.eager_task_factory)
    async with app.run_test() as pilot:
        await pilot.pause()
        wipes = _spy_wipes(app)
        await wait_until(
            lambda: (
                task.status is TaskStatus.COMPLETED
                and not app.agent_running
                and not app.tester_running
            ),
            pilot,
            what="pipeline settled",
            timeout=30.0,
        )
        await pilot.pause()
        assert wipes == [], "the chat was wiped around the final answer"
        rendered = "\n".join(
            str(w.render()) for w in app.query_one("#chat-log").children
        )
        assert "do the thing" in rendered
        assert "work done" in rendered
        assert "testing" in rendered
        assert "all good" in rendered
        # The delta bookkeeping survived the run (nothing invalidated it).
        assert app._rendered_count is not None
        assert app._live_tail == []


async def test_pipeline_switch_back_mid_run_appends_without_wipe(
    project_root: Path,
    configured_env: None,
    scripted: ScriptedState,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Acceptance scenario: the user is on another task, switches to this
    one when the answer appears, and watches it finish (then the tester
    round) — no full wipe-and-remount may follow the switch-back."""
    app = DrCodeApp(project_root)
    task = app.manager.create("watched task", "do the thing")
    other = app.manager.create("other task", "other brief")
    release = asyncio.Event()
    orig_stream = scripted.stream_fn

    async def gated_stream(
        messages: list[Any], info: AgentInfo
    ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        for m in messages:
            if hasattr(m, "parts"):
                for p in m.parts:
                    if "do the thing" in str(getattr(p, "content", "")):
                        await release.wait()
        async for chunk in orig_stream(messages, info):
            yield chunk

    monkeypatch.setattr(
        scripted,
        "model",
        lambda: FunctionModel(scripted.fn, stream_function=gated_stream),
    )
    scripted.steps = [
        text_response("work done"),
        tool_response("set_verification", {"success": True}),
        text_response("all good"),
    ]
    asyncio.get_running_loop().set_task_factory(asyncio.eager_task_factory)
    async with app.run_test() as pilot:
        await pilot.pause()
        await wait_until(lambda: app.agent_running, pilot, what="agent running")
        # Switch away and back while the run holds at its first request.
        app.view_task(other.id)
        await pilot.pause()
        app.view_task(task.id)
        await pilot.pause()
        wipes = _spy_wipes(app)
        # The answer appears: the run resumes and the pipeline settles.
        release.set()
        await wait_until(
            lambda: (
                task.status is TaskStatus.COMPLETED
                and not app.agent_running
                and not app.tester_running
            ),
            pilot,
            what="pipeline settled",
            timeout=30.0,
        )
        await pilot.pause()
        assert wipes == [], "full rebuild after the switch-back"
        rendered = "\n".join(
            str(w.render()) for w in app.query_one("#chat-log").children
        )
        assert "work done" in rendered
        assert "all good" in rendered
        assert app._rendered_count is not None
        assert app._live_tail == []


async def test_cancel_without_pending_skips_full_rebuild(app: DrCodeApp) -> None:
    """Ctrl+X draws its event line live; without queued input no full
    chat rebuild may follow (the mounted blocks keep their identity)."""
    task = app.manager.create("cancelled", "prompt")
    async with app.run_test() as pilot:
        await pilot.pause()  # on_mount opened the task
        task.pending_input.clear()  # no queued comment: rebuild must be skipped
        app.view_task(task.id)
        await pilot.pause()
        log = app.query_one("#chat-log")
        before = [id(w) for w in log.children]
        app.action_cancel_task()
        await pilot.pause()
        assert task.status is TaskStatus.COMPLETED
        after = [id(w) for w in log.children]
        assert after[: len(before)] == before
        assert len(after) == len(before) + 1  # only the event line appended
        assert "cancelled by the user" in str(log.children[-1].render()).lower()


async def test_cancel_with_pending_input_rebuilds(app: DrCodeApp) -> None:
    """A queued comment leaves pending_input with the cancel — but it is
    preserved in the transcript first (never-run briefs must not vanish):
    the re-render shows it once, as a transcript user block now."""
    task = app.manager.create("cancelled", "prompt")
    async with app.run_test() as pilot:
        await pilot.pause()
        task.status = TaskStatus.HOLD
        app.manager.send(task.id, "a queued comment")
        app.view_task(task.id)
        await pilot.pause()
        log = app.query_one("#chat-log")
        assert "a queued comment" in "\n".join(str(w.render()) for w in log.children)
        app.action_cancel_task()
        await pilot.pause()
        rendered = "\n".join(str(w.render()) for w in log.children)
        # The brief survives the cancel — rendered exactly once (the
        # pending copy is gone, the transcript copy took its place).
        assert rendered.count("a queued comment") == 1


# -- task actions ------------------------------------------------------------------


async def test_action_cancel_task(app: DrCodeApp) -> None:
    task = app.manager.create("doomed", "prompt")
    async with app.run_test() as pilot:
        await pilot.pause()  # on_mount opened the task
        app.action_cancel_task()
        await pilot.pause()
        assert task.status is TaskStatus.COMPLETED
        assert task.completed_at is not None
        assert task.pending_input == []


async def test_task_action_keys_work_while_chat_input_focused(app: DrCodeApp) -> None:
    """ctrl+x / ctrl+d must reach the app actions even when the chat input
    (a TextArea subclass) is focused: its built-in `cut`/`delete_right`
    bindings must not shadow the app-level task actions."""
    async with app.run_test() as pilot:
        # Skip the first-start setup dialog (no model configured in tests).
        await pilot.press("escape")
        await pilot.pause()
        nt_input = app.query_one("#nt-input", TextArea)
        nt_input.text = "active task"
        await pilot.press("ctrl+enter")
        await pilot.pause()
        task = app.manager.all_tasks()[0]
        # No model configured: the run stops at the guard and the task
        # stays active with its prompt kept.
        assert task.status is TaskStatus.ACTIVE

        app.chat_input.focus()
        await pilot.pause()
        assert app.focused is app.chat_input

        # The footer resolves both keys to the app actions, not to the
        # TextArea's hidden `cut`/`delete_right` bindings.
        bindings = app.screen.active_bindings
        assert bindings["ctrl+x"].binding.action == "app.cancel_task"
        assert bindings["ctrl+d"].binding.action == "app.done_task"

        await pilot.press("ctrl+x")
        await pilot.pause()
        assert task.status is TaskStatus.COMPLETED
        assert app.chat_input.text == ""  # draft was not cut into clipboard


async def test_done_key_while_chat_input_focused_sends_to_testing(
    app: DrCodeApp,
) -> None:
    task = app.manager.create("feature", "prompt")
    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        app.view_task(task.id)
        app.chat_input.focus()
        await pilot.pause()
        await pilot.press("ctrl+d")
        await pilot.pause()
        assert task.status is TaskStatus.TESTING


async def test_done_task_sends_to_testing(app: DrCodeApp) -> None:
    task = app.manager.create("feature", "prompt")
    async with app.run_test() as pilot:
        await pilot.pause()
        app.action_done_task()
        await pilot.pause()
        assert task.status is TaskStatus.TESTING


async def test_action_done_task_research_completes(app: DrCodeApp) -> None:
    task = app.manager.create("docs", "prompt", kind=TaskKind.RESEARCH)
    async with app.run_test() as pilot:
        await pilot.pause()
        app.action_done_task()
        await pilot.pause()
        assert task.status is TaskStatus.COMPLETED


async def test_action_toggle_hold_and_delete(app: DrCodeApp) -> None:
    task = app.manager.create("parked", "")  # no input: stays queued
    async with app.run_test() as pilot:
        await pilot.pause()
        app.action_hold_task()
        assert task.status is TaskStatus.HOLD

        app.action_resume_task()
        assert task.status is TaskStatus.QUEUED

        # Only held tasks can be deleted.
        app.action_delete_task()
        assert task.id in app.manager.tasks

        app.action_hold_task()
        app.action_delete_task()
        assert app.manager.all_tasks() == []
        assert not (app.project_root / ".drcode" / "tasks" / f"{task.id}.json").exists()


async def test_action_delete_completed_task(app: DrCodeApp) -> None:
    task = app.manager.create("docs", "prompt", kind=TaskKind.RESEARCH)
    async with app.run_test() as pilot:
        await pilot.pause()
        app.action_done_task()
        await pilot.pause()
        assert task.status is TaskStatus.COMPLETED

        app.action_delete_task()
        await pilot.pause()
        assert app.manager.all_tasks() == []
        assert not (app.project_root / ".drcode" / "tasks" / f"{task.id}.json").exists()


async def test_delete_completed_task_via_keybinding(app: DrCodeApp) -> None:
    """Ctrl+Delete must actually delete a COMPLETED task: the binding goes
    through check_action, so a gate that still requires HOLD would swallow
    the key before it reaches action_delete_task (regression from #51192f29)."""
    task = app.manager.create("docs", "prompt", kind=TaskKind.RESEARCH)
    async with app.run_test() as pilot:
        await pilot.press("escape")  # skip the setup dialog
        app.action_done_task()
        await pilot.pause()
        assert task.status is TaskStatus.COMPLETED
        app.view_task(task.id)
        await pilot.pause()

        await pilot.press("ctrl+delete")
        await pilot.pause()

        assert app.manager.all_tasks() == []
        assert not (app.project_root / ".drcode" / "tasks" / f"{task.id}.json").exists()


async def test_delete_keybinding_blocked_for_review_pending_completed(
    app: DrCodeApp,
) -> None:
    """A COMPLETED task with review_pending keeps Ctrl+Delete disabled at
    the binding gate (mirrors the handler's refusal), so the key press is
    a no-op and the task survives."""
    task = app.manager.create("docs", "prompt", kind=TaskKind.RESEARCH)
    async with app.run_test() as pilot:
        await pilot.press("escape")  # skip the setup dialog
        app.action_done_task()
        await pilot.pause()
        task.review_pending = True  # an open PR awaits its external verdict
        app.view_task(task.id)
        await pilot.pause()

        assert app.check_action("delete_task", ()) is False

        await pilot.press("ctrl+delete")
        await pilot.pause()

        assert task.id in app.manager.tasks
        assert (app.project_root / ".drcode" / "tasks" / f"{task.id}.json").exists()


async def test_delete_keybinding_refuses_running_statuses_via_pilot(
    app: DrCodeApp,
) -> None:
    """QUEUED/ACTIVE/TESTING keep the ctrl+delete binding disabled: the
    key press is swallowed by check_action and nothing is deleted."""
    task = app.manager.create("work", "prompt")
    async with app.run_test() as pilot:
        await pilot.press("escape")  # skip the setup dialog
        app.view_task(task.id)
        await pilot.pause()

        for status in (TaskStatus.QUEUED, TaskStatus.ACTIVE, TaskStatus.TESTING):
            task.status = status
            await pilot.pause()
            assert app.check_action("delete_task", ()) is False
            await pilot.press("ctrl+delete")
            await pilot.pause()
            assert task.id in app.manager.tasks
            assert (app.project_root / ".drcode" / "tasks" / f"{task.id}.json").exists()


async def test_action_delete_refuses_running_statuses(app: DrCodeApp) -> None:
    task = app.manager.create("work", "prompt")
    async with app.run_test() as pilot:
        await pilot.pause()
        # QUEUED is refused (hold it first).
        app.action_delete_task()
        assert task.id in app.manager.tasks

        task.status = TaskStatus.ACTIVE
        app.action_delete_task()
        assert task.id in app.manager.tasks

        task.status = TaskStatus.TESTING
        app.action_delete_task()
        assert task.id in app.manager.tasks
        assert (app.project_root / ".drcode" / "tasks" / f"{task.id}.json").exists()


async def test_action_delete_completed_review_pending_blocked(app: DrCodeApp) -> None:
    task = app.manager.create("docs", "prompt", kind=TaskKind.RESEARCH)
    async with app.run_test() as pilot:
        await pilot.pause()
        app.action_done_task()
        await pilot.pause()
        task.review_pending = True  # an open PR awaits its external verdict

        toasts: list[tuple[Any, ...]] = []
        app.notify = lambda *a, **k: toasts.append(a)  # type: ignore[method-assign]
        app.action_delete_task()
        await pilot.pause()

        # The task survives — deleting it would lose the pending verdict.
        assert task.id in app.manager.tasks
        assert (app.project_root / ".drcode" / "tasks" / f"{task.id}.json").exists()
        assert toasts
        assert any("review" in e.text for e in task.events)


async def test_delete_completed_task_then_purge_no_double_delete(
    app: DrCodeApp,
) -> None:
    app.manager.create("docs", "prompt", kind=TaskKind.RESEARCH)
    async with app.run_test() as pilot:
        await pilot.pause()
        app.action_done_task()
        await pilot.pause()
        app.action_delete_task()
        await pilot.pause()
        assert app.manager.all_tasks() == []
        # The retention purge runs over the remaining tasks only — the
        # already-deleted one cannot be removed twice.
        assert app.manager.purge_expired_completed(retention_days=0) == []


async def test_action_cycle_task_kind(app: DrCodeApp) -> None:
    task = app.manager.create("typed", "")  # no input: stays queued
    async with app.run_test() as pilot:
        await pilot.pause()
        app.action_cycle_task_kind()  # feature → bug
        assert task.kind is TaskKind.BUG
        app.action_cycle_task_kind()  # bug → research
        assert task.kind is TaskKind.RESEARCH
        app.action_cycle_task_kind()  # research → feature
        assert task.kind is TaskKind.FEATURE


async def test_action_new_task_reopens_form(app: DrCodeApp) -> None:
    app.manager.create("t", "prompt")
    async with app.run_test() as pilot:
        await pilot.pause()
        assert not app._new_task_mode
        app.action_new_task()
        await pilot.pause()
        assert app._new_task_mode


# -- create on hold / edit held task ----------------------------------------------


async def test_create_task_on_hold_through_ui(app: DrCodeApp) -> None:
    async with app.run_test() as pilot:
        await pilot.press("escape")  # skip the first-start setup dialog
        await pilot.pause()
        nt_input = app.query_one("#nt-input", TextArea)
        nt_input.text = "parked work\nwith details"
        await pilot.press("ctrl+h")
        await pilot.pause()

        tasks = app.manager.all_tasks()
        assert len(tasks) == 1
        task = tasks[0]
        assert task.status is TaskStatus.HOLD
        assert [e.text for e in task.pending_input] == ["parked work\nwith details"]
        assert not app._new_task_mode
        # The created task is opened in the chat pane.
        assert app.viewed_id == task.id


async def test_create_task_as_draft_through_ui(app: DrCodeApp) -> None:
    async with app.run_test() as pilot:
        await pilot.press("escape")  # skip the first-start setup dialog
        await pilot.pause()
        nt_input = app.query_one("#nt-input", TextArea)
        nt_input.text = "draft idea\nmore text"
        await pilot.press("ctrl+d")
        await pilot.pause()

        tasks = app.manager.all_tasks()
        assert len(tasks) == 1
        task = tasks[0]
        assert task.status is TaskStatus.DRAFT
        assert [e.text for e in task.pending_input] == ["draft idea\nmore text"]
        assert not app._new_task_mode
        # A draft has no chat view: the form closes without redirecting
        # into the draft's editor (view_task's draft redirect), the
        # pre-form view is restored instead.
        assert app.viewed_id != task.id
        # The pipeline never picks a draft up.
        assert app.manager.promote_next() is None

        # The draft waits in the sidebar's DRAFTS block and is finished
        # through the usual open-draft path (ctrl+enter → queue).
        app.action_open_draft(task.id)
        await pilot.pause()
        assert app._editing_task_id == task.id
        await pilot.press("ctrl+enter")
        await pilot.pause()
        assert task.status is not TaskStatus.DRAFT
        assert app.viewed_id == task.id


async def test_save_draft_edit_as_draft_through_ui(app: DrCodeApp) -> None:
    task = app.manager.create("", "draft idea", draft=True)
    async with app.run_test() as pilot:
        await pilot.press("escape")  # skip the first-start setup dialog
        await pilot.pause()
        app.action_open_draft(task.id)
        await pilot.pause()
        assert app._editing_task_id == task.id
        app.new_task_input.text = "rewritten draft\nmore text"
        await pilot.press("ctrl+d")
        await pilot.pause()
        # Saved back into the same draft: condition rewritten, no
        # finish_draft — the task stays a DRAFT in the sidebar's DRAFTS
        # block and the form is closed without a chat redirect.
        assert task.status is TaskStatus.DRAFT
        assert task.title == "rewritten draft"
        assert [e.text for e in task.pending_input] == ["rewritten draft\nmore text"]
        assert not app._new_task_mode
        assert app._editing_task_id is None
        assert app.viewed_id != task.id
        # The pipeline never picks a draft up.
        assert app.manager.promote_next() is None


async def test_draft_submit_gated_while_editing_held_task(app: DrCodeApp) -> None:
    task = app.manager.create("held", "condition")
    app.manager.set_hold(task.id, on=True)
    async with app.run_test() as pilot:
        await pilot.press("escape")  # skip the first-start setup dialog
        await pilot.pause()
        app.action_edit_task()
        await pilot.pause()
        app.new_task_input.text = "edited condition"
        await pilot.press("ctrl+d")
        await pilot.pause()
        # The edit mode has no draft semantics: the key falls through to
        # the app's global ctrl+d ("Done"), a no-op inside the form —
        # nothing is created, the held task stays held, the form is open.
        assert [t.status for t in app.manager.all_tasks()] == [TaskStatus.HOLD]
        assert app._new_task_mode
        assert app._editing_task_id == task.id
        assert [e.text for e in task.pending_input] == ["condition"]


async def test_edit_held_task_merges_and_queues(app: DrCodeApp) -> None:
    task = app.manager.create("held", "original condition")
    app.manager.send(task.id, "extra comment")
    app.manager.set_hold(task.id, on=True)
    async with app.run_test() as pilot:
        await pilot.press("escape")  # skip the first-start setup dialog
        await pilot.pause()
        # on_mount opened the only task (the held one).
        assert app.viewed_id == task.id
        app.action_edit_task()
        await pilot.pause()
        assert app._new_task_mode
        assert app._editing_task_id == task.id
        # The condition and the comment are merged into the editor.
        assert app.new_task_input.text == "original condition\n\nextra comment"
        assert app.new_task_kind is task.kind

        # The user rewrites everything and switches the type, then queues.
        app.new_task_input.text = "rewritten condition"
        await pilot.press("tab")  # feature → bug
        assert app.new_task_kind is TaskKind.BUG  # cycle: research → feature → bug
        await pilot.press("ctrl+enter")
        await pilot.pause()

        assert not app._new_task_mode
        # Out of hold and into the pipeline (with no model configured the
        # promotion leaves it active with the prompt kept).
        assert task.status is not TaskStatus.HOLD
        assert task.kind is TaskKind.BUG
        # The separate comment is gone — folded into the merged condition.
        assert [e.text for e in task.pending_input] == ["rewritten condition"]
        assert task.title == "rewritten condition"


async def test_edit_held_task_save_back_on_hold(app: DrCodeApp) -> None:
    task = app.manager.create("held", "condition")
    app.manager.set_hold(task.id, on=True)
    async with app.run_test() as pilot:
        await pilot.press("escape")  # skip the first-start setup dialog
        await pilot.pause()
        app.action_edit_task()
        await pilot.pause()
        app.new_task_input.text = "edited condition"
        await pilot.press("ctrl+h")
        await pilot.pause()

        assert not app._new_task_mode
        assert task.status is TaskStatus.HOLD
        assert [e.text for e in task.pending_input] == ["edited condition"]
        # The task stays out of the pipeline.
        assert app.manager.promote_next() is None


async def test_edit_form_cancel_keeps_task_untouched(app: DrCodeApp) -> None:
    task = app.manager.create("held", "condition")
    app.manager.set_hold(task.id, on=True)
    async with app.run_test() as pilot:
        await pilot.press("escape")  # skip the first-start setup dialog
        await pilot.pause()
        app.action_edit_task()
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()

        assert not app._new_task_mode
        assert app._editing_task_id is None
        assert task.status is TaskStatus.HOLD
        assert [e.text for e in task.pending_input] == ["condition"]


async def test_edit_binding_only_for_held_tasks(app: DrCodeApp) -> None:
    queued = app.manager.create("queued", "prompt")
    held = app.manager.create("held", "prompt", hold=True)
    async with app.run_test() as pilot:
        await pilot.press("escape")  # skip the first-start setup dialog
        await pilot.pause()
        app.view_task(queued.id)
        await pilot.pause()
        assert app.check_action("edit_task", ()) is False
        app.view_task(held.id)
        await pilot.pause()
        assert app.check_action("edit_task", ()) is True
        binding = app.screen.active_bindings["ctrl+e"]
        assert binding.binding is not None
        assert binding.binding.action in ("edit_task", "app.edit_task")


# -- sidebar / status rendering -------------------------------------------------------


async def test_sidebar_shows_task_statuses(app: DrCodeApp) -> None:
    app.manager.create("visible", "prompt")
    async with app.run_test() as pilot:
        await pilot.pause()
        items = app.query("TaskItem")
        assert items
        app.action_hold_task()
        await pilot.pause()
        # Sidebar snapshot changed → the poller redraws it.
        app._poll_sidebar()
        items = app.query("TaskItem")
        assert items


async def test_sidebar_testing_section_mirrors_tester_pick_order(
    app: DrCodeApp,
) -> None:
    """Several TESTING tasks: the section reads as the actual tester queue
    (`_next_testing` precedence — bugs first, within a kind oldest first)
    reversed, so the next-to-be-tested task sits just above the currently
    tested one at the bottom of the section."""
    feat_old = app.manager.create("feat old", "p")
    feat_new = app.manager.create("feat new", "p")
    bug_old = app.manager.create("bug old", "p", kind=TaskKind.BUG)
    bug_new = app.manager.create("bug new", "p", kind=TaskKind.BUG)
    for t in (feat_old, feat_new, bug_old, bug_new):
        t.status = TaskStatus.TESTING
    # The tester is working on the oldest bug (its actual pick).
    app._tester_runs[bug_old.id] = 1
    async with app.run_test() as pilot:
        await pilot.pause()
        sections = dict(app._sidebar_sections())
        testing_ids = [t.id for t in sections["TESTING"]]
        # Pick order: bug_old, bug_new, feat_old, feat_new — reversed for
        # display, current tester task (bug_old) pinned to the bottom.
        assert testing_ids == [feat_new.id, feat_old.id, bug_new.id, bug_old.id]


async def test_sidebar_click_opens_task_and_cancels_new_task(app: DrCodeApp) -> None:
    """A plain click on a sidebar task opens it, leaving the new-task form."""
    task = app.manager.create("clickable", "")
    async with app.run_test() as pilot:
        # Skip the first-start setup dialog (no model configured in tests).
        await pilot.press("escape")
        await pilot.pause()
        assert app.viewed_id == task.id  # on_mount opened the only task
        app.action_new_task()
        await pilot.pause()
        assert app._new_task_mode

        item = next(i for i in app.query(TaskItem) if i.task_id == task.id)
        await pilot.click(item)
        await pilot.pause()
        assert not app._new_task_mode
        assert app.viewed_id == task.id


async def test_sidebar_drag_selection_does_not_navigate(app: DrCodeApp) -> None:
    """Selecting text in a sidebar row (press-and-drag) must not open the task.

    Textual synthesizes a Click at the release point even for a drag, as
    long as press and release land on the same widget — the sidebar tells
    the two apart and suppresses the synthetic click.
    """
    task = app.manager.create("selectable", "")
    async with app.run_test() as pilot:
        # Skip the first-start setup dialog (no model configured in tests).
        await pilot.press("escape")
        await pilot.pause()
        app.action_new_task()
        await pilot.pause()
        assert app._new_task_mode

        item = next(i for i in app.query(TaskItem) if i.task_id == task.id)
        # Press on the row…
        await pilot.mouse_down(item, offset=(1, 0))
        await pilot.pause()
        sidebar = app.sidebar
        assert sidebar._mouse_down_offset is not None
        # …and release a few cells to the right (same widget → synthesized
        # Click): the mouse moved between press and release, so it was a
        # selection, not a click.
        app.mouse_position = sidebar._mouse_down_offset + Offset(3, 0)
        sidebar.post_message(ListItem._ChildClicked(item))
        await pilot.pause()
        # Still in the new-task form — no navigation happened.
        assert app._new_task_mode


# -- sidebar collapsible sections -------------------------------------------------


async def test_sidebar_header_enter_and_space_collapse_section(app: DrCodeApp) -> None:
    # No pending input: the tasks stay QUEUED (and in the QUEUE section)
    # for the whole test.
    app.manager.create("task one", "")
    app.manager.create("task two", "")
    async with app.run_test() as pilot:
        await pilot.pause()
        # Skip the first-start setup dialog (no model configured in tests).
        await pilot.press("escape")
        await pilot.pause()
        sidebar = app.sidebar
        sidebar.focus()
        await pilot.pause()
        # The always-mounted GOALS block leads the sidebar; the test
        # targets the first PIPELINE section below it.
        section = next(
            item.section
            for item in sidebar.children
            if isinstance(item, TaskItem) and item.section not in (None, "GOALS")
        )
        header = next(
            item
            for item in sidebar.children
            if isinstance(item, TaskItem) and item.section == section
        )
        sidebar.index = sidebar._nodes.index(header)
        row_count = len(sidebar.children)
        assert row_count > 1

        # Enter on the header collapses the category: only the header row
        # (with the "+" marker) remains — plus the always-mounted GOALS
        # section (header + "+ add goal" row), which never hides.
        await pilot.press("enter")
        await pilot.pause()
        assert section in app._collapsed_sections
        assert len(sidebar.children) == 3
        header = sidebar.highlighted_child
        assert isinstance(header, TaskItem)
        assert header.text.lstrip().startswith("+")

        # Space expands it back ("-" marker, all rows visible again).
        await pilot.press("space")
        await pilot.pause()
        assert section not in app._collapsed_sections
        assert len(sidebar.children) == row_count
        header = sidebar.highlighted_child
        assert isinstance(header, TaskItem)
        assert header.text.lstrip().startswith("-")


async def test_sidebar_header_click_toggles_section(app: DrCodeApp) -> None:
    app.manager.create("task one", "")
    async with app.run_test() as pilot:
        await pilot.pause()
        # Skip the first-start setup dialog (no model configured in tests).
        await pilot.press("escape")
        await pilot.pause()
        sidebar = app.sidebar
        section = next(
            item.section
            for item in sidebar.children
            if isinstance(item, TaskItem) and item.section not in (None, "GOALS")
        )
        row_count = len(sidebar.children)
        header = next(
            item
            for item in sidebar.children
            if isinstance(item, TaskItem) and item.section == section
        )
        # Click the header row: collapses (only the header stays of the
        # section; the always-mounted GOALS header + add-row keep it at 3).
        await pilot.click(header)
        await pilot.pause()
        assert section in app._collapsed_sections
        assert len(sidebar.children) == 3
        # Click again: expands. (The always-mounted GOALS block now leads
        # the list; the clicked section's header sits after it.)
        header = next(
            item
            for item in sidebar.children
            if isinstance(item, TaskItem) and item.section == section
        )
        await pilot.click(header)
        await pilot.pause()
        assert section not in app._collapsed_sections
        assert len(sidebar.children) == row_count


async def test_sidebar_task_row_click_still_opens_task(app: DrCodeApp) -> None:
    task = app.manager.create("clickable", "")
    async with app.run_test() as pilot:
        await pilot.pause()
        sidebar = app.sidebar
        row = next(
            item
            for item in sidebar.children
            if isinstance(item, TaskItem) and item.task_id == task.id
        )
        await pilot.click(row)
        await pilot.pause()
        assert app.viewed_id == task.id


# -- notifications ---------------------------------------------------------------


async def test_notifications_dialog_saves_project_settings(
    app: DrCodeApp, project_root: Path
) -> None:
    from textual.widgets import Input, RadioButton

    from drcode.settings import ProjectSettingsStore
    from drcode.tui.notifications_dialog import NotificationsDialog

    async with app.run_test() as pilot:
        await pilot.press("escape")  # skip the setup dialog
        await pilot.pause()
        app.action_change_notifications()
        await pilot.pause()
        assert isinstance(app.screen, NotificationsDialog)
        app.screen.query_one("#ntf-enabled", RadioButton).value = True
        app.screen.query_one("#ntf-topic", Input).value = "my-secret-topic"
        await pilot.pause()
        await pilot.click("#ntf-save")
        await pilot.pause()
        settings = ProjectSettingsStore(project_root).load()
        assert settings.notifications_enabled is True
        assert settings.ntfy_topic == "my-secret-topic"


async def test_notifications_dialog_escape_keeps_settings(
    app: DrCodeApp, project_root: Path
) -> None:
    from textual.widgets import Input, RadioButton

    from drcode.settings import ProjectSettingsStore
    from drcode.tui.notifications_dialog import NotificationsDialog

    async with app.run_test() as pilot:
        await pilot.press("escape")  # skip the setup dialog
        await pilot.pause()
        # Pre-existing saved values: the dialog opens pre-filled with them.
        app.settings.notifications_enabled = True
        app.settings.ntfy_topic = "topic-a"
        app.settings_store.save(app.settings)
        app.action_change_notifications()
        await pilot.pause()
        assert isinstance(app.screen, NotificationsDialog)
        app.screen.query_one("#ntf-enabled", RadioButton).value = False
        app.screen.query_one("#ntf-topic", Input).value = "changed"
        await pilot.press("escape")
        await pilot.pause()
        settings = ProjectSettingsStore(project_root).load()
        assert settings.notifications_enabled is True
        assert settings.ntfy_topic == "topic-a"


async def test_notifications_dialog_changed_markers(
    app: DrCodeApp, project_root: Path
) -> None:
    """The orange "changed" marker appears when a field is edited away from
    its saved value and clears again on revert (topic Input, Enabled
    ToggleRow label)."""
    from textual.widgets import Input, RadioButton

    from drcode.tui.notifications_dialog import NotificationsDialog
    from drcode.tui.toggle_row import ToggleRow

    async with app.run_test() as pilot:
        await pilot.press("escape")  # skip the setup dialog
        await pilot.pause()
        app.action_change_notifications()
        await pilot.pause()
        dialog = app.screen
        assert isinstance(dialog, NotificationsDialog)

        topic = dialog.query_one("#ntf-topic", Input)
        row = dialog.query_one("#ntf-enabled-row", ToggleRow)
        assert not topic.has_class("changed")
        assert not row.label.has_class("changed")

        # Edit the topic away from the saved value (empty) — the Input
        # tints; reverting to the saved value clears the tint.
        topic.value = "my-secret-topic"
        await pilot.pause()
        assert topic.has_class("changed")
        topic.value = ""
        await pilot.pause()
        assert not topic.has_class("changed")

        # The Enabled toggle marks the row's explanatory Label.
        enabled = dialog.query_one("#ntf-enabled", RadioButton)
        enabled.value = True
        await pilot.pause()
        assert row.label.has_class("changed")
        enabled.value = False
        await pilot.pause()
        assert not row.label.has_class("changed")


async def test_notifications_dialog_footer_save_right_aligned(
    app: DrCodeApp,
) -> None:
    """The footer is docked to the dialog's bottom edge and the single
    action button (Save) sits at the RIGHT edge, with the esc-hint to its
    left (the shared footer standard, cf. #mc-btn-col)."""
    from textual.containers import Horizontal

    from drcode.tui.notifications_dialog import NotificationsDialog

    async with app.run_test() as pilot:
        await pilot.press("escape")  # skip the setup dialog
        await pilot.pause()
        app.action_change_notifications()
        await pilot.pause()
        dialog = app.screen
        assert isinstance(dialog, NotificationsDialog)

        footer = dialog.query_one("#ntf-buttons", Horizontal)
        # Docked bottom: the footer is the last child of the dialog's
        # vertical layout, hugging its bottom edge.
        assert dialog.query_one("#ntf-dialog").children[-1] is footer

        save = dialog.query_one("#ntf-save")
        hint = dialog.query_one("#ntf-hint")
        await pilot.pause()
        # Save pressed against the footer's right edge; the hint fills
        # the remaining space on the left.
        assert save.region.right == footer.content_region.right
        assert hint.region.right <= save.region.x
        # The button stays vertically at the footer's bottom edge.
        assert save.region.bottom == footer.content_region.bottom


# -- task search dialog (Ctrl+F) ---------------------------------------------------


def _result_ids(dialog: Any) -> list[str]:
    """Task ids currently on the search dialog's result list, in order."""
    from drcode.tui.sidebar import TaskItem

    return [
        item.task_id
        for item in dialog.query_one("#srch-results", ListView).children
        if isinstance(item, TaskItem) and item.task_id
    ]


async def test_search_dialog_finds_and_opens_task(app: DrCodeApp) -> None:
    from drcode.tui.search_dialog import SearchDialog

    hit = app.manager.create("websocket reconnect", "fix the websocket reconnect flake")
    other = app.manager.create("unrelated topic", "something else entirely")
    async with app.run_test() as pilot:
        await pilot.press("escape")  # skip the setup dialog
        await pilot.press("ctrl+f")
        await pilot.pause()
        assert isinstance(app.screen, SearchDialog)
        # Typing into the input (debounced, worker-loaded archive) lists
        # the matching task.
        for char in "websocket":
            await pilot.press(char)
        await wait_until(
            lambda: bool(_result_ids(app.screen)) and hit.id in _result_ids(app.screen),
            pilot,
        )
        assert other.id not in _result_ids(app.screen)
        # Enter opens the task — the sidebar-click flow (view_task +
        # chat_input.focus) — and dismisses the dialog.
        await pilot.press("enter")
        await pilot.pause()
        assert app.viewed_id == hit.id
        assert app.chat_input.has_focus
        assert not isinstance(app.screen, SearchDialog)


async def test_sidebar_opens_draft_focuses_new_task_editor(
    app: DrCodeApp,
) -> None:
    """Opening a DRAFT from the sidebar must leave the focus in the
    new-task editor (Ctrl+Enter works right away); a non-draft task
    still returns the focus to the chat input."""
    draft = app.manager.create("draft item", "compose me", draft=True)
    queued = app.manager.create("queued item", "plain task")
    async with app.run_test() as pilot:
        await pilot.press("escape")  # skip the setup dialog
        await pilot.pause()
        sidebar = app.sidebar

        async def open_from_sidebar(task_id: str) -> None:
            row = next(
                w
                for w in sidebar.children
                if isinstance(w, TaskItem) and w.task_id == task_id
            )
            sidebar.focus()
            sidebar.index = sidebar._nodes.index(row)
            await pilot.pause()
            sidebar.action_select_cursor()
            await pilot.pause()

        # Normalize the state: the startup view pick skips DRAFTS, so view
        # the queued task first (the editor is NOT open on the draft).
        await open_from_sidebar(queued.id)
        assert not app._new_task_mode
        assert app.chat_input.has_focus

        await open_from_sidebar(draft.id)
        # action_open_draft clears viewed_id: nothing is "viewed" while the
        # editor is open.
        assert app._new_task_mode
        assert app.viewed_id is None
        assert app.new_task_input.has_focus
        assert not app.chat_input.has_focus

        # Regression: a non-draft task returns the focus to the chat input.
        await open_from_sidebar(queued.id)
        assert not app._new_task_mode
        assert app.viewed_id == queued.id
        assert app.chat_input.has_focus


async def test_search_dialog_opens_draft_focuses_new_task_editor(
    app: DrCodeApp,
) -> None:
    """The same draft-focus rule holds for the Ctrl+F search dialog."""
    from drcode.tui.search_dialog import SearchDialog

    draft = app.manager.create("websocket draft", "compose me", draft=True)
    # A second non-draft task: the startup view pick skips DRAFTS, so the
    # draft's editor is NOT already open when the dialog opens.
    app.manager.create("unrelated", "something else entirely")
    async with app.run_test() as pilot:
        await pilot.press("escape")  # skip the setup dialog
        await pilot.press("escape")  # close the editor the startup pick opened
        await pilot.pause()
        assert not app._new_task_mode
        await pilot.press("ctrl+f")
        await pilot.pause()
        assert isinstance(app.screen, SearchDialog)
        for char in "websocket":
            await pilot.press(char)
        await wait_until(
            lambda: (
                bool(_result_ids(app.screen)) and draft.id in _result_ids(app.screen)
            ),
            pilot,
        )
        await pilot.press("enter")
        await pilot.pause()
        await pilot.pause()
        assert app._new_task_mode
        assert app.viewed_id is None  # the editor is open on the draft
        assert app.new_task_input.has_focus
        assert app.chat_input.has_focus is False
        assert not isinstance(app.screen, SearchDialog)


async def test_search_dialog_row_shows_prompt_over_two_lines(
    app: DrCodeApp,
) -> None:
    """A result row is one logical line: the head (#id, status/kind,
    date) followed by the task description on the SAME line, which
    visually wraps onto the second line — much more of the original task
    description than a single-line row could show stays visible."""
    from drcode.tui.search_dialog import SearchDialog

    body = " ".join(["reconnect"] * 15)  # > the old single-line prompt cap
    task = app.manager.create("two-line needle", body)
    async with app.run_test() as pilot:
        await pilot.press("escape")  # skip the setup dialog
        await pilot.press("ctrl+f")
        await pilot.pause()
        assert isinstance(app.screen, SearchDialog)
        for char in "two-line":
            await pilot.press(char)
        await wait_until(lambda: task.id in _result_ids(app.screen), pilot)
        from drcode.tui.sidebar import TaskItem

        items = [
            item
            for item in app.screen.query_one("#srch-results", ListView).children
            if isinstance(item, TaskItem) and item.task_id == task.id
        ]
        assert len(items) == 1
        text = items[0].text
        # The description starts on the head line — no second logical line.
        assert "\n" not in text
        assert "[bold cyan]#" in text  # the id is highlighted
        assert "\\[queued/" in text  # the status keeps its raw text
        # The description's tail is on the row — it used to be cut off.
        assert body in text
        # At render time the row wraps onto two visual lines.
        await wait_until(lambda: items[0].size.height >= 2, pilot)


async def test_settings_palette_find_task_opens_search_dialog(
    app: DrCodeApp,
) -> None:
    """The Settings menu has a "Find task…" entry that opens the same
    search dialog as Ctrl+F."""
    from drcode.tui.search_dialog import SearchDialog

    async with app.run_test() as pilot:
        await pilot.press("escape")  # skip the setup dialog
        app.action_settings()
        await pilot.pause()
        for char in "find task":
            await pilot.press(char)
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        assert isinstance(app.screen, SearchDialog)


async def test_search_dialog_escape_closes(app: DrCodeApp) -> None:
    from drcode.tui.search_dialog import SearchDialog

    async with app.run_test() as pilot:
        await pilot.press("escape")  # skip the setup dialog
        await pilot.press("ctrl+f")
        await pilot.pause()
        assert isinstance(app.screen, SearchDialog)
        await pilot.press("escape")
        await pilot.pause()
        assert not isinstance(app.screen, SearchDialog)


async def test_search_dialog_copy_id(app: DrCodeApp) -> None:
    from drcode.tui.search_dialog import SearchDialog

    task = app.manager.create("copyable needle", "a very distinct body text")
    async with app.run_test() as pilot:
        await pilot.press("escape")  # skip the setup dialog
        await pilot.press("ctrl+f")
        await pilot.pause()
        assert isinstance(app.screen, SearchDialog)
        copied: list[str] = []
        app._copy_with_fallback = copied.append  # type: ignore[method-assign]
        for char in "copyable":
            await pilot.press(char)
        await wait_until(
            lambda: task.id in _result_ids(app.screen),
            pilot,
        )
        # Move focus to the results (down) and copy the highlighted id.
        await pilot.press("down")
        await pilot.press("c")
        await pilot.pause()
        assert copied == [f"#{task.id}"]


async def test_search_dialog_dismiss_during_search_does_not_crash(
    app: DrCodeApp,
) -> None:
    """Teardown race: a search worker suspended in its off-loop step can
    resume after the dialog is dismissed. DOM pruning of a popped screen
    is gradual (each child leaves in its own message-loop exit), so the
    resumed worker can find its nodes already gone — it must drop the
    render instead of raising NoMatches out of the worker (which crashes
    the app). Reproduced deterministically by resuming the search after
    the dialog's DOM is fully pruned."""
    from drcode.tui.search_dialog import SearchDialog

    app.manager.create("prune needle", "dismissed mid search")
    async with app.run_test() as pilot:
        await pilot.press("escape")  # skip the setup dialog
        await pilot.press("ctrl+f")
        await pilot.pause()
        dialog = app.screen
        assert isinstance(dialog, SearchDialog)
        await wait_until(lambda: dialog._records is not None, pilot)
        await pilot.press("p")  # any keystroke: debounce runs one search
        await wait_until(lambda: bool(_result_ids(dialog)), pilot)
        await pilot.press("escape")
        await pilot.pause()
        assert not isinstance(app.screen, SearchDialog)

        def status_pruned() -> bool:
            try:
                dialog.query_one("#srch-status")
            except NoMatches:
                return True
            return False

        await wait_until(status_pruned, pilot)
        # The resumed search runs against the pruned dialog — on the old
        # code this raised NoMatches out of the worker and crashed.
        await dialog._search()


async def test_search_dialog_valueerror_after_partial_prune_does_not_crash(
    app: DrCodeApp,
) -> None:
    """Same teardown race, ValueError branch: a whitespace-only query makes
    _search_sync raise ValueError, and pruning is gradual — #srch-status can
    already be gone while #srch-input/#srch-results are still attached (the
    exact shape of the field crash: NoMatches on '#srch-status' out of
    _show_hits). The render must be dropped, not raised out of the worker."""
    from drcode.tui.search_dialog import SearchDialog

    app.manager.create("prune needle", "valueerror mid search")
    async with app.run_test() as pilot:
        await pilot.press("escape")  # skip the setup dialog
        await pilot.press("ctrl+f")
        await pilot.pause()
        dialog = app.screen
        assert isinstance(dialog, SearchDialog)
        await wait_until(lambda: dialog._records is not None, pilot)
        await pilot.press("p")  # any keystroke: debounce runs one search
        await wait_until(lambda: bool(_result_ids(dialog)), pilot)

        def empty_query(query: str) -> list[TaskHit]:
            raise ValueError("empty keyword list")

        dialog._search_sync = empty_query  # type: ignore[method-assign]
        dialog.query_one("#srch-status").remove()
        await pilot.pause()
        # On the old code this raised NoMatches out of the worker.
        await dialog._search()


async def test_pipeline_settled_notification_primes_then_sends(
    app: DrCodeApp,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A held task blocks the pipeline (blocked state, primed at startup —
    nothing sent); after the user finishes it off the empty queue is
    announced once."""
    from drcode.models import Task

    sent: list[tuple[str, str]] = []
    monkeypatch.setattr(
        app.notifier,
        "notify",
        lambda title, message, **kw: sent.append((title, message)),
    )

    held = Task(title="parked", status=TaskStatus.HOLD)
    app.manager.tasks[held.id] = held
    app.manager.storage.save(held)

    async with app.run_test() as pilot:
        await pilot.press("escape")  # skip the setup dialog
        await pilot.pause()
        # First _advance(): primes the "blocked" settled state, nothing sent.
        app._advance()
        await pilot.pause()
        assert sent == []
        # User finishes the parked task: the queue becomes empty — the
        # settled-state transition is announced.
        app.manager.cancel(held.id)
        app._advance()
        await pilot.pause()
        assert len(sent) == 1
        assert "empty" in sent[0][0]
        # Another _advance() with the same (empty) state: deduplicated.
        app._advance()
        await pilot.pause()
        assert len(sent) == 1


# -- settings palette -----------------------------------------------------------


async def test_settings_palette_entry_order(app: DrCodeApp) -> None:
    """The Settings menu lists its entries in the fixed logical order
    (Keys, Theme, …, Screenshot, Statistics, Quit) — never alphabetically
    and never in the provider-completion order, which would differ from
    run to run."""
    async with app.run_test() as pilot:
        await pilot.press("escape")  # skip the first-start setup dialog
        app.action_settings()
        await pilot.pause()
        palette = app.screen
        assert isinstance(palette, SettingsPalette)
        command_list = palette.query_one(CommandList)
        # Wait for the palette's gather worker to finish (it adds "-ready").
        for _ in range(100):
            if "-ready" in palette.classes and command_list.option_count:
                break
            await pilot.pause()
        await pilot.pause()
        names = [
            cast(Command, command).hit.text or "" for command in command_list._options
        ]

        order = SettingsPalette.ENTRY_ORDER
        ranks = [
            next(i for i, prefix in enumerate(order) if n.startswith(prefix))
            for n in names
        ]
        assert ranks == sorted(ranks)
        # Head block, no goal capture (the sidebar owns it) and the pinned
        # read-only tail, exactly as the UX specifies.
        assert names[0] == "Keys"
        assert names[1] == "Theme"
        assert "Create goal…" not in names
        assert "ESC stop behavior: double-press confirm" not in "".join(names)
        assert names[-3:] == ["Screenshot", "Statistics…", "Quit"]


# -- terminal tab title ---------------------------------------------------------


async def test_terminal_title_tracks_working_agent(
    app: DrCodeApp, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The tab title reflects which agent is working: F/B/R for an active
    development task (by kind), T while the tester runs, and no badge at all
    when the pipeline is idle. The title is refreshed on status changes."""
    written: list[str] = []
    monkeypatch.setattr(
        DrCodeApp, "_set_terminal_title", lambda self, title: written.append(title)
    )
    async with app.run_test() as pilot:
        await pilot.press("escape")  # skip the first-start setup dialog
        await pilot.pause()
        base = f"DrCode — {app.project_root.name}"
        assert written[-1] == base  # idle: no agent badge

        # Feature goes active → development agent F.
        feature = app.manager.create("feature task", "build it")
        app.manager.send(feature.id, "go")
        app.manager.promote_next()
        await pilot.pause()
        assert written[-1] == f"DrCode [F] — {app.project_root.name}"

        # Development finished → tester T.
        app.manager.mark_done(feature.id)
        await pilot.pause()
        assert written[-1] == f"DrCode [T] — {app.project_root.name}"

        # Tester passed → completed, pipeline idle again.
        app.manager.set_verification(feature.id, success=True)
        await pilot.pause()
        assert written[-1] == base

        # Bug task active → B (mark_done → tester T → passed → idle).
        bug = app.manager.create("bug task", "fix it", kind=TaskKind.BUG)
        app.manager.send(bug.id, "go")
        app.manager.promote_next()
        await pilot.pause()
        assert written[-1] == f"DrCode [B] — {app.project_root.name}"
        app.manager.mark_done(bug.id)
        await pilot.pause()
        assert written[-1] == f"DrCode [T] — {app.project_root.name}"
        app.manager.set_verification(bug.id, success=True)
        await pilot.pause()
        assert written[-1] == base

        # Research task active → R; it completes right away (no tester).
        research = app.manager.create("research task", "do it", kind=TaskKind.RESEARCH)
        app.manager.send(research.id, "go")
        app.manager.promote_next()
        await pilot.pause()
        assert written[-1] == f"DrCode [R] — {app.project_root.name}"
        app.manager.mark_done(research.id)
        await pilot.pause()
        assert written[-1] == base


# -- new-task input: cursor scrolling & clipboard ---------------------------------


def _wrapped_row(input: TextArea) -> int:
    """Visual (soft-wrapped) row of the cursor inside the input."""
    return input.wrapped_document.location_to_offset(input.cursor_location).y


async def test_new_task_input_keeps_cursor_visible_after_edit(app: DrCodeApp) -> None:
    """Pressing Enter past the bottom of the input must scroll immediately.

    The stock TextArea scrolls the cursor into view before the layout
    refreshes virtual_size, so the first scroll is clamped to the old
    size and the cursor stays below the fold until the next keystroke.
    """
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.press("escape")  # skip the first-start setup dialog
        await pilot.pause()
        nt_input = app.query_one("#nt-input", TextArea)
        nt_input.focus()
        await pilot.pause()
        # Six logical lines, each soft-wrapping to two visual lines: more
        # than the 10-row (8 inner) input can show at once.
        nt_input.insert("\n".join("word " * 16 for _ in range(6)))
        await pilot.pause()
        inner_h = nt_input.scrollable_content_region.height
        nt_input.move_cursor((0, 0))
        nt_input.scroll_to(0, 0, animate=False)
        await pilot.pause()

        # Arrow down through every visual row: the cursor must always stay
        # inside the visible window.
        for _ in range(14):
            await pilot.press("down")
            await pilot.pause()
            row_in_view = _wrapped_row(nt_input) - nt_input.scroll_offset.y
            assert 0 <= row_in_view < inner_h

        # Enter at the very end appends empty lines below the fold; each
        # one must immediately bring the cursor into view.
        for _ in range(4):
            await pilot.press("enter")
            await pilot.pause()
            row_in_view = _wrapped_row(nt_input) - nt_input.scroll_offset.y
            assert 0 <= row_in_view < inner_h


async def test_new_task_input_copy_uses_clipboard_fallback(
    app: DrCodeApp, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ctrl+C in the input copies the selection and shows the toast.

    The stock TextArea copy only emits OSC 52, which macOS Terminal.app
    and iTerm2 ignore — the input must route through the app's fallback.
    """
    # Neutralize pbcopy so the test is deterministic on macOS too (the
    # OSC 52 write into app._clipboard is what we assert on).
    monkeypatch.setattr("shutil.which", lambda name: None)
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.press("escape")  # skip the first-start setup dialog
        await pilot.pause()
        nt_input = app.query_one("#nt-input", TextArea)
        nt_input.focus()
        nt_input.insert("hello copyable world")
        nt_input.selection = Selection((0, 0), (0, 5))
        await pilot.pause()

        await pilot.press("ctrl+c")
        await pilot.pause()

        assert app._clipboard == "hello"
        toast = app.query_one("#copy-toast")
        assert not toast.has_class("hidden")


async def test_copy_toast_mounts_on_top_screen_over_modal(
    app: DrCodeApp, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The copy toast paints over an open modal screen.

    Textual layers (`layers: base toast`) exist only within ONE screen and
    modals are separate ModalScreens on top of the screen stack, so the
    toast must be mounted on the ACTIVE screen (the top of the stack) —
    a static widget on the main screen can never rise above a modal.
    """
    monkeypatch.setattr("shutil.which", lambda name: None)
    captured: dict[str, object] = {}
    real_set_timer = app.set_timer

    def capture_set_timer(*args: Any, **kwargs: Any) -> Any:
        captured["callback"] = kwargs.get(
            "callback", args[1] if len(args) > 1 else None
        )
        return real_set_timer(*args, **kwargs)

    monkeypatch.setattr(app, "set_timer", capture_set_timer)
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.press("escape")  # skip the first-start setup dialog
        await pilot.pause()
        modal = ConfirmDialog("confirm", "body")
        await app.push_screen(modal)
        await pilot.pause()
        assert app.screen is modal

        app._show_copy_toast("hello")
        await pilot.pause()

        # The toast lives on the TOP screen (the modal), visible there.
        toast = app.screen.query_one("#copy-toast", Static)
        assert not toast.has_class("hidden")
        assert "✓ copied: hello" in str(toast.render())

        # The 2 s auto-dismiss timer survives the modal being popped:
        # the screen has left the stack, the callback degrades to a no-op
        # instead of touching the dead widget.
        callback = cast("Callable[[], Any]", captured.get("callback"))
        assert callback is not None
        await app.pop_screen()
        await pilot.pause()
        callback()
        await pilot.pause()


# -- per-role model selection (slots, custom models, picker) ---------------------


def _picker_names(app: DrCodeApp, role: AgentRole) -> list[str]:
    """Discovery entries of the role's model picker (fresh instance)."""
    provider_cls = role_model_options_provider(role)
    provider = provider_cls(app.screen)
    commands = provider._commands()  # pyright: ignore[reportAttributeAccessIssue]
    return [c.name for c in commands]


def _write_user_catalog(
    role: AgentRole = AgentRole.CODING,
    model_id: str = "qwen3-coder-30b",
    with_default: bool = True,
) -> None:
    from drcode.providers import (
        ModelEntry,
        ModelRef,
        Provider,
        UserModelsConfig,
        UserModelsStore,
    )

    catalog = UserModelsConfig(
        providers=[
            Provider(
                name="local-swap",
                base_url="http://localhost:8080/v1",
                models=[ModelEntry(id=model_id), ModelEntry(id="small")],
            )
        ]
    )
    if with_default:
        catalog.defaults[role] = [ModelRef(provider="local-swap", model=model_id)]
    UserModelsStore().save(catalog)


def _project_json(project_root: Path) -> dict:
    return json.loads((project_root / ".drcode" / "drcode.json").read_text())


async def test_no_setup_dialog_when_user_catalog_has_providers(
    project_root: Path,
) -> None:
    from drcode.tui.app import DrCodeApp
    from drcode.tui.setup_wizard import FirstSetupWizard

    _write_user_catalog()
    app = DrCodeApp(project_root)
    async with app.run_test() as pilot:
        await pilot.pause()
        assert not isinstance(app.screen, FirstSetupWizard)


async def test_wizard_shown_when_project_has_custom_models(
    project_root: Path,
) -> None:
    """A git-cloned project with its own selection still gets the
    first-start wizard (the user catalog is empty on this machine); the
    wizard then writes the USER level only."""
    from drcode.providers import CustomModelEntry, set_project_custom_model
    from drcode.tui.app import DrCodeApp
    from drcode.tui.setup_wizard import FirstSetupWizard

    set_project_custom_model(
        project_root,
        AgentRole.CODING,
        CustomModelEntry(model="m", base_url="http://x/v1"),
    )
    app = DrCodeApp(project_root)
    async with app.run_test() as pilot:
        await pilot.pause()
        assert isinstance(app.screen, FirstSetupWizard)


async def test_setup_dialog_condition_skips_dialog_with_env(
    project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from drcode.tui.app import DrCodeApp

    monkeypatch.setenv("DRCODE_MODEL", "env-m")
    app = DrCodeApp(project_root)
    async with app.run_test() as pilot:
        await pilot.pause()
        assert not isinstance(app.screen, ModelSetupDialog)


async def test_setup_dialog_footer_button_column(app: DrCodeApp) -> None:
    """The action footer follows the ModelCatalogScreen standard
    (#mc-btn-col): a right-aligned vertical column docked to the dialog's
    bottom — the esc-hint above Save, one blank row between them, Save
    the bottom-most widget pressed against the bottom of the window.
    Focus/Enter semantics are untouched (the first field keeps focus)."""
    from textual.containers import Horizontal, Vertical
    from textual.widgets import Button, Input, Static

    dialog = ModelSetupDialog()
    async with app.run_test(size=(100, 50)) as pilot:
        await app.push_screen(dialog)
        await pilot.pause()
        assert app.screen is dialog

        foot = dialog.query_one("#sd-buttons", Vertical)
        assert foot.styles.dock == "bottom"
        hint = dialog.query_one("#sd-hint", Static)
        col = dialog.query_one("#sd-btn-col", Horizontal)
        save = dialog.query_one("#sd-save", Button)
        dlg = dialog.query_one("#setup-dialog")
        assert list(foot.children) == [hint, col]
        assert list(col.children) == [save]

        # Vertical column: the hint sits above Save with exactly one
        # blank row between them (region bottoms are exclusive).
        assert hint.region.y < col.region.y
        assert save.region.y - hint.region.bottom == 1

        # The column is right-aligned: Save shares the dialog's innermost
        # content column (border + right padding accounted).
        inner_right = dlg.region.x + dlg.region.width - 1 - 2
        assert save.region.right == inner_right

        # Save is pressed against the bottom of the window: its last row
        # is the dialog's innermost content row (border + bottom padding).
        inner_bottom = dlg.region.y + dlg.region.height - 1 - 1
        assert save.region.bottom == inner_bottom
        assert save.region.bottom == foot.region.bottom

        # Focus semantics untouched: the model field, not the button.
        assert dialog.focused is dialog.query_one("#sd-model", Input)


async def test_setup_dialog_saves_three_custom_models_research_inherits(
    app: DrCodeApp, project_root: Path
) -> None:
    from drcode.providers import load_project_custom_models
    from drcode.tui.setup_dialog import ModelSetup

    async with app.run_test() as pilot:
        await pilot.press("escape")  # skip the dialog, call the callback directly
        await pilot.pause()
        app._model_setup_done(
            ModelSetup(
                model="first-m",
                base_url="http://x/v1",
                api_key="k",
                max_context_tokens=123456,
                max_tokens=2048,
                health_check_url="http://x/health",
            )
        )
        await pilot.pause()
    data = _project_json(project_root)
    # Three "custom" slots (coding/tester/compaction), three separate
    # copies, no flat model keys. The research role stays unpinned: it
    # inherits the coding model via the resolve_effective fallback.
    assert data["models"] == {
        "coding": "custom",
        "tester": "custom",
        "compaction": "custom",
    }
    customs = load_project_custom_models(project_root)
    assert len(customs) == 3
    for entry in customs.values():
        assert entry.model == "first-m"
        assert entry.base_url == "http://x/v1"
        assert entry.max_context_tokens == 123456
    for key in ("model", "base_url", "api_key", "max_context_tokens", "max_tokens"):
        assert key not in data
    # Independence: the entries are distinct objects.
    values = list(customs.values())
    assert values[0] is not values[1]
    # The coding model is live: the header/statusbar show it; research
    # transparently runs on the same connection.
    assert app.resolved_config(AgentRole.CODING).model == "first-m"
    assert app.resolved_config(AgentRole.RESEARCH).model == "first-m"


async def test_research_role_resolves_with_coding_fallback(
    app: DrCodeApp, project_root: Path
) -> None:
    """The app-level resolution: with no research selection, the research
    role transparently resolves to the coding model; a dedicated research
    custom model overrides it while coding keeps its own."""
    _write_user_catalog()
    app.invalidate_resolved_configs()
    assert app.resolved_config(AgentRole.CODING).model == "qwen3-coder-30b"
    assert app.resolved_config(AgentRole.RESEARCH).model == "qwen3-coder-30b"
    from drcode.providers import CustomModelEntry, set_project_custom_model

    set_project_custom_model(
        project_root,
        AgentRole.RESEARCH,
        CustomModelEntry(
            model="research-m",
            base_url="http://research/v1",
            max_context_tokens=400_000,
        ),
    )
    app.invalidate_resolved_configs()
    assert app.resolved_config(AgentRole.RESEARCH).model == "research-m"
    assert app.resolved_config(AgentRole.RESEARCH).max_context_tokens == 400_000
    # Coding is untouched by the research entry.
    assert app.resolved_config(AgentRole.CODING).model == "qwen3-coder-30b"


async def test_task_role_follows_kind_and_compaction_uses_serving_role(
    app: DrCodeApp, project_root: Path
) -> None:
    """Research tasks map to the RESEARCH role (`_task_role`), and the
    compaction gate measures their transcript against the research model's
    window — not the coding model's."""
    from drcode.providers import CustomModelEntry, set_project_custom_model

    _write_user_catalog()
    set_project_custom_model(
        project_root,
        AgentRole.RESEARCH,
        CustomModelEntry(
            model="research-m",
            base_url="http://research/v1",
            max_context_tokens=1000,
        ),
    )
    app.invalidate_resolved_configs()
    research = app.manager.create("r", "prompt", kind=TaskKind.RESEARCH)
    feature = app.manager.create("f", "prompt", kind=TaskKind.FEATURE)
    assert app._task_role(research) is AgentRole.RESEARCH
    assert app._task_role(feature) is AgentRole.CODING
    # A transcript whose last reading is 900 tokens: under the coding
    # model's 200k window the gate stays off for the feature task, but
    # the research task (1000-token window, default 80% threshold) is due.
    msg = [
        {"kind": "request", "role": "user", "parts": []},
        {"kind": "response", "usage": {"input_tokens": 850, "output_tokens": 50}},
    ]
    research.messages = msg
    feature.messages = msg
    assert app._compaction_due(research) == 900
    assert app._compaction_due(feature) is None


async def test_role_picker_marks_default_and_clears_slot(
    app: DrCodeApp, project_root: Path
) -> None:
    from drcode.providers import ModelRef, load_project_model_slots, set_project_model

    _write_user_catalog()
    ref = ModelRef(provider="local-swap", model="qwen3-coder-30b")
    set_project_model(project_root, AgentRole.CODING, ref)
    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        names = _picker_names(app, AgentRole.CODING)
        assert "local-swap/qwen3-coder-30b (default) (current)" in names
        assert "local-swap/small" in names
        assert "(default — user catalog)" in names
        assert "Custom…" in names
        # Selecting the "(default — user catalog)" entry removes the
        # project override; the user default becomes effective again.
        provider = role_model_options_provider(AgentRole.CODING)(app.screen)
        commands = provider._commands()  # pyright: ignore[reportAttributeAccessIssue]
        callback = next(
            c.callback for c in commands if c.name == "(default — user catalog)"
        )
        callback()
        await pilot.pause()
        assert load_project_model_slots(project_root) == {}
        assert app.resolved_config(AgentRole.CODING).model == "qwen3-coder-30b"


async def test_role_picker_custom_toggle_roundtrip(
    app: DrCodeApp, project_root: Path
) -> None:
    from drcode.providers import (
        CustomModelEntry,
        ModelRef,
        load_project_custom_models,
        set_project_custom_model,
        set_project_model,
    )

    entry = CustomModelEntry(
        model="custom-m", base_url="http://custom/v1", api_key="ck"
    )
    set_project_custom_model(project_root, AgentRole.TESTER, entry)
    set_project_model(
        project_root, AgentRole.TESTER, ModelRef(provider="local-swap", model="small")
    )
    _write_user_catalog(role=AgentRole.TESTER, model_id="small")
    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        names = _picker_names(app, AgentRole.TESTER)
        # The saved custom model is listed although a catalog ref is active.
        assert "Custom: custom-m" in names
        # "small" is both the user default for the role and the effective
        # model (the project slot points at it): both marks.
        assert "local-swap/small (default) (current)" in names
        provider = role_model_options_provider(AgentRole.TESTER)(app.screen)
        commands = {c.name: c.callback for c in provider._commands()}  # pyright: ignore[reportAttributeAccessIssue]
        # Switch back to the custom model: slot flips to "custom", the
        # entry is reused without re-entering anything.
        commands["Custom: custom-m"]()
        await pilot.pause()
        assert app.resolved_config(AgentRole.TESTER).model == "custom-m"
        assert _project_json(project_root)["models"]["tester"] == "custom"
        # And to the catalog again: the custom entry survives ("parked").
        provider = role_model_options_provider(AgentRole.TESTER)(app.screen)
        names = _picker_names(app, AgentRole.TESTER)
        assert "Custom: custom-m (current)" in names
        commands = provider._commands()  # pyright: ignore[reportAttributeAccessIssue]
        catalog_switch = next(
            c.callback for c in commands if c.name.startswith("local-swap/small")
        )
        catalog_switch()
        await pilot.pause()
        assert load_project_custom_models(project_root)[AgentRole.TESTER] == entry
        assert app.resolved_config(AgentRole.TESTER).model == "small"


async def test_role_picker_activate_custom_with_broken_entry_warns(
    app: DrCodeApp, project_root: Path
) -> None:
    """models[role]="custom" pointing at a broken entry: activation warns
    and the file is not silently rewritten."""
    cfg_file = project_root / ".drcode" / "drcode.json"
    cfg_file.parent.mkdir(parents=True, exist_ok=True)
    cfg_file.write_text(
        json.dumps({"models": {"tester": "custom"}, "custom_models": {"tester": {}}})
    )
    notified: list[str] = []
    app.notify = lambda message, **kw: notified.append(str(message))  # type: ignore[method-assign]
    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        app.action_activate_role_custom(AgentRole.TESTER)
        await pilot.pause()
    assert any("No valid custom model" in n for n in notified)
    data = json.loads(cfg_file.read_text())
    assert data["custom_models"] == {"tester": {}}


async def test_role_picker_empty_catalog_opens_custom_dialog(
    app: DrCodeApp,
) -> None:
    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        app._open_role_model_picker(AgentRole.COMPACTION)
        await pilot.pause()
        assert isinstance(app.screen, ModelSetupDialog)


async def test_role_model_label_variants(app: DrCodeApp, project_root: Path) -> None:
    from drcode.providers import CustomModelEntry, set_project_custom_model

    assert app.role_model_label(AgentRole.CODING) == "not set"
    _write_user_catalog()
    assert app.role_model_label(AgentRole.CODING) == "local-swap/qwen3-coder-30b"
    set_project_custom_model(
        project_root,
        AgentRole.TESTER,
        CustomModelEntry(model="custom-m", base_url="http://c/v1"),
    )
    assert app.role_model_label(AgentRole.TESTER) == "custom-m"


# -- project model settings dialog -----------------------------------------------


async def test_project_model_dialog_long_names_middle_truncated(
    app: DrCodeApp, project_root: Path
) -> None:
    """A long model id is middle-truncated (beginning and end kept, the
    middle cut into ``…``) so the narrow Select row never wraps onto a
    second line; the marker gutter (default ``▸`` + favorite tier glyph
    columns, 4 cells together) and the ``Custom: `` prefix come off the
    truncation budget — every row, markers included, fits one line."""
    from drcode.providers import (
        ModelEntry,
        ModelRef,
        Provider,
        UserModelsConfig,
        UserModelsStore,
    )
    from drcode.tui.project_model_settings_dialog import (
        DEFAULT_MARKER,
        ProjectModelSettingsDialog,
    )

    long_id = "meta-llama/Llama-3.1-405B-Instruct-fp8-very-long-suffix"
    catalog = UserModelsConfig(
        providers=[
            Provider(
                name="local-swap",
                base_url="http://localhost:8080/v1",
                models=[
                    ModelEntry(id=long_id),
                    ModelEntry(id=f"{long_id}-fav", favorite=2),
                ],
            )
        ]
    )
    catalog.defaults[AgentRole.CODING] = [
        ModelRef(provider="local-swap", model=long_id)
    ]
    UserModelsStore().save(catalog)
    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        app.action_open_project_model_settings()
        await pilot.pause()
        dialog = app.screen
        assert isinstance(dialog, ProjectModelSettingsDialog)
        select = _pms_select(dialog, AgentRole.CODING)
        plain = [str(p) for p, _ in select._options]
        # The long default name (with its ▸ marker and blank favorite
        # column) and the long favorite name are cut in the middle, both
        # endings visible; short names pass through untouched.
        default_row = next(p for p in plain if p.startswith(DEFAULT_MARKER))
        assert default_row.startswith(f"{DEFAULT_MARKER}   local-swap/")
        assert default_row.endswith("-suffix")
        assert "…" in default_row
        fav_row = next(p for p in plain if "fav" in p)
        assert fav_row.startswith("  ★ local-swap/")
        assert fav_row.endswith("-suffix-fav")
        assert "…" in fav_row
        # Whole rows (markers included) stay within one line: no option
        # is longer than the select's row budget (name + markers).
        budget = dialog._row_budget(AgentRole.CODING)
        assert max(len(p) for p in plain) <= budget
        # The custom entry is truncated after its "Custom: " prefix.
        # (No custom model saved here — the plain tail options are short.)
        assert plain[-1] == "Custom…"


def _pms_select(dialog: Any, role: AgentRole) -> Any:
    from textual.widgets import Select

    return dialog.query_one(f"#pms-model-{role.value}", Select)


def _pms_input(dialog: Any, role: AgentRole) -> Any:
    from textual.widgets import Input

    return dialog.query_one(f"#pms-tokens-{role.value}", Input)


def _pms_placeholder(dialog: Any, role: AgentRole) -> str:
    """The max_tokens Input's live placeholder (the draft preview of the
    role's effective cap — see providers.preview_max_tokens)."""
    return str(_pms_input(dialog, role).placeholder)


def _pms_effort_select(dialog: Any, role: AgentRole) -> Any:
    from drcode.tui.project_model_settings_dialog import _EffortSelect

    return dialog.query_one(f"#pms-effort-{role.value}", _EffortSelect)


def _pms_effort_placeholder(dialog: Any, role: AgentRole) -> str:
    """The effort Select's live placeholder (the draft preview of the
    role's effective effort — see providers.preview_reasoning_effort),
    shown while no explicit option is selected."""
    return str(_pms_effort_select(dialog, role).prompt)


def _write_effort_catalog() -> None:
    """A catalog for the draft-preview tests: the CODING user default is
    the plain (no effort) model; the siblings carry different efforts /
    caps / an explicit max_tokens."""
    from drcode.providers import (
        ModelEntry,
        ModelRef,
        Provider,
        UserModelsConfig,
        UserModelsStore,
    )

    catalog = UserModelsConfig(
        providers=[
            Provider(
                name="local-swap",
                base_url="http://localhost:8080/v1",
                models=[
                    ModelEntry(id="plain"),
                    ModelEntry(id="eff-medium", reasoning_effort="medium"),
                    ModelEntry(id="eff-high", reasoning_effort="high"),
                    ModelEntry(
                        id="capped", reasoning_effort="high", max_context_tokens=10_000
                    ),
                    ModelEntry(
                        id="explicit", reasoning_effort="high", max_tokens=12345
                    ),
                ],
            )
        ]
    )
    catalog.defaults[AgentRole.CODING] = [
        ModelRef(provider="local-swap", model="plain")
    ]
    UserModelsStore().save(catalog)


async def test_project_model_dialog_form_and_apply(
    app: DrCodeApp, project_root: Path
) -> None:
    """The dialog shows one section per role (model Select + max_tokens
    Input with the effective placeholder); Apply persists the slot into
    drcode.json and the override into settings.json once, and the live
    resolution picks both up."""
    from textual.widgets import Button

    from drcode.providers import ModelRef, set_project_model
    from drcode.settings import ProjectSettingsStore
    from drcode.tui.project_model_settings_dialog import ProjectModelSettingsDialog

    _write_user_catalog()
    set_project_model(
        project_root, AgentRole.TESTER, ModelRef(provider="local-swap", model="small")
    )
    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        app.action_open_project_model_settings()
        await pilot.pause()
        dialog = app.screen
        assert isinstance(dialog, ProjectModelSettingsDialog)

        # Six role sections (incl. the subagents pseudo-role) in the
        # dialog's own display order (NOT the AgentRole enum order),
        # each with a model Select and a max_tokens Input whose
        # placeholder is the role's effective cap.
        sections = [str(label.render()) for label in dialog.query(".pms-section")]
        assert sections == [
            "Research",
            "Coding",
            "Tester",
            "Resolver",
            "Subagents (delegate_research)",
            "Compaction",
        ]
        for role in AgentRole:
            select = _pms_select(dialog, role)
            input_widget = _pms_input(dialog, role)
            values = [str(v) for _, v in select._options]
            prompts = [str(p) for p, _ in select._options]
            assert "__custom__" in values
            # No selectable reset option: an empty slot is the Select's
            # blank value, the reset is the dedicated ✕ button.
            assert "__user_default__" not in values
            assert "User default" not in prompts
            assert "Inherit parent role" not in prompts
            assert "Custom…" in prompts
            # The reset button exists per role, left of the Select.
            dialog.query_one(f"#pms-reset-{role.value}", Button)
            # The placeholder previews the DRAFT selection's effective cap
            # (providers.preview_max_tokens). "Model not set" — nothing
            # selected anywhere, no fallback, no inheritance — shows an
            # EMPTY placeholder now; the subagent pseudo-role instead
            # previews the coding role's model (resolve_subagent
            # semantics).
            resolved = app.resolved_config(role)
            if resolved.is_ready:
                expected = str(resolved.max_tokens)
            elif role is AgentRole.SUBAGENT:
                expected = str(app.resolved_config(AgentRole.CODING).max_tokens)
            else:
                expected = ""
            assert input_widget.placeholder == expected
        # The selected model carries NO marker — the Select's own field
        # shows it — and the appended " (default)"/" (current)" words are
        # gone for good: the user default is a single "▸" glyph plus a
        # bold name instead (the tester's own user default is unset here,
        # the coding one is the big model).
        prompts_by_role = {
            role: [str(prompt) for prompt, _ in _pms_select(dialog, role)._options]
            for role in AgentRole
        }
        assert all(
            "(current)" not in prompt and "(default)" not in prompt
            for prompts in prompts_by_role.values()
            for prompt in prompts
        )
        assert "▸   local-swap/qwen3-coder-30b" in prompts_by_role[AgentRole.CODING]

        # Edit the tester: switch to the big catalog model and set an
        # override. Nothing is persisted while editing.
        _pms_select(dialog, AgentRole.TESTER).value = "local-swap/qwen3-coder-30b"
        await pilot.pause()
        _pms_input(dialog, AgentRole.TESTER).value = "24576"
        await pilot.pause()
        settings_store = ProjectSettingsStore(project_root)
        assert ProjectSettingsStore(project_root).load().role_max_tokens == {}
        # No explicit effort anywhere: the tester's built-in default
        # (medium) drives the derived cap.
        assert app.resolved_config(AgentRole.TESTER).max_tokens == 16384

        # Apply: both files updated, resolution invalidated.
        dialog.query_one("#pms-apply", Button).press()
        await pilot.pause()
        assert app.resolved_config(AgentRole.TESTER).max_tokens == 24576
        data = json.loads((project_root / ".drcode" / "drcode.json").read_text())
        assert data["models"]["tester"] == "local-swap/qwen3-coder-30b"
        assert settings_store.load().role_max_tokens == {"tester": 24576}


async def test_project_model_dialog_marks_default_and_changed_fields(
    app: DrCodeApp, project_root: Path
) -> None:
    """The user-level default model is marked by a single "▸" glyph and a
    bold name inside the row's marker gutter (no " (default)" suffix that
    wrapped the narrow rows), a favorite default carries both marks
    ("▸ ★ name"), and every field whose draft value differs from the
    persisted one gets the orange "changed" tint — the same signal as the
    Task-settings dialog — including the max_tokens Inputs, which are
    re-evaluated on each keystroke."""
    from textual.widgets._select import SelectCurrent

    from drcode.providers import (
        ModelEntry,
        ModelRef,
        Provider,
        UserModelsConfig,
        UserModelsStore,
    )
    from drcode.settings import ProjectSettingsStore
    from drcode.tui.project_model_settings_dialog import (
        DEFAULT_MARKER,
        ProjectModelSettingsDialog,
    )

    catalog = UserModelsConfig(
        providers=[
            Provider(
                name="local-swap",
                base_url="http://localhost:8080/v1",
                models=[
                    ModelEntry(id="plain-def"),
                    ModelEntry(id="fav-def", favorite=2),
                    ModelEntry(id="plain"),
                ],
            )
        ]
    )
    catalog.defaults[AgentRole.TESTER] = [
        ModelRef(provider="local-swap", model="plain-def")
    ]
    UserModelsStore().save(catalog)
    store = ProjectSettingsStore(project_root)
    store.save(store.load().model_copy(update={"role_max_tokens": {"coding": 4096}}))

    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        app.action_open_project_model_settings()
        await pilot.pause()
        dialog = app.screen
        assert isinstance(dialog, ProjectModelSettingsDialog)

        prompts = {
            str(prompt): prompt
            for prompt, _ in _pms_select(dialog, AgentRole.TESTER)._options
        }
        # A plain default: the marker in the gutter, then the glyph column
        # (blank), then the bold name.
        default_prompt = prompts[f"{DEFAULT_MARKER}   local-swap/plain-def"]
        assert default_prompt.plain == "▸   local-swap/plain-def"
        assert [(sp.start, sp.end, str(sp.style)) for sp in default_prompt.spans] == [
            (4, len(default_prompt.plain), "bold")
        ]
        # A non-default favorite keeps the plain two-space gutter.
        assert "  ★ local-swap/fav-def" in prompts
        assert "    local-swap/plain" in prompts
        # The names line up: every row starts with the same 4-character
        # gutter (the default marker column + the favorite glyph column),
        # so marking a default costs no extra width before the name.
        catalog_rows = [p.plain for p in prompts.values() if isinstance(p, Text)]
        assert sorted(catalog_rows) == [
            "    local-swap/plain",
            "  ★ local-swap/fav-def",
            "▸   local-swap/plain-def",
        ]
        assert all(row[2:].startswith(("  ", "★ ", "• ", "✚ ")) for row in catalog_rows)
        # ...and the name itself always starts at the same offset.
        assert all(row[4:].startswith("local-swap/") for row in catalog_rows)

        # Nothing is changed yet on mount.
        for role in AgentRole:
            assert not _pms_select(dialog, role).has_class("changed")
        assert not _pms_input(dialog, AgentRole.TESTER).has_class("changed")

        # Changing a model tints the SELECT's inner SelectCurrent (a tint
        # on the Select itself is hidden behind it — the historical bug
        # this test pins).
        _pms_select(dialog, AgentRole.TESTER).value = "local-swap/plain"
        await pilot.pause()
        select = _pms_select(dialog, AgentRole.TESTER)
        assert select.has_class("changed")
        current = select.query_one(SelectCurrent)
        assert (
            current.background_colors[1]
            != (
                _pms_select(dialog, AgentRole.CODING)
                .query_one(SelectCurrent)
                .background_colors[1]
            )
        )

        # Typing an override tints the Input live (it had no marker at all
        # before), and clearing it back to the saved value un-tints it.
        tokens = _pms_input(dialog, AgentRole.CODING)
        assert not tokens.has_class("changed")
        tokens.value = "8192"
        await pilot.pause()
        assert tokens.has_class("changed")
        tokens.value = "4096"
        await pilot.pause()
        assert not tokens.has_class("changed")
        tokens.value = ""
        await pilot.pause()
        assert tokens.has_class("changed")


async def test_project_model_dialog_slot_missing_from_user_catalog(
    app: DrCodeApp, project_root: Path
) -> None:
    """A project slot referencing a provider absent from THIS machine's
    user catalog (settings committed to git, cloned elsewhere) must not
    crash the dialog with InvalidSelectValueError: the dialog opens and
    the slot stays selectable as "(not in user catalog)"."""
    from drcode.providers import ModelRef, set_project_model
    from drcode.tui.project_model_settings_dialog import ProjectModelSettingsDialog

    _write_user_catalog()
    set_project_model(
        project_root,
        AgentRole.CODING,
        ModelRef(provider="api-copilot.x5.ru", model="x5-airun-small-thinking"),
    )
    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        app.action_open_project_model_settings()
        await pilot.pause()
        dialog = app.screen
        assert isinstance(dialog, ProjectModelSettingsDialog)
        select = _pms_select(dialog, AgentRole.CODING)
        assert select.value == "api-copilot.x5.ru/x5-airun-small-thinking"
        assert any(
            "not in user catalog" in str(prompt) for prompt, _ in select._options
        )


async def test_project_model_dialog_favorites_sorted_first(
    app: DrCodeApp, project_root: Path
) -> None:
    """Catalog models with favorite levels 1..3 sit above the
    non-favorites (tier order, original order within each tier); the
    non-catalog tail options (custom / Custom…) stay at the bottom —
    there is no selectable "User default" reset option anymore."""
    from textual.widgets import Select

    from drcode.providers import (
        ModelEntry,
        Provider,
        UserModelsConfig,
        UserModelsStore,
    )
    from drcode.tui.project_model_settings_dialog import ProjectModelSettingsDialog

    catalog = UserModelsConfig(
        providers=[
            Provider(
                name="local-swap",
                base_url="http://localhost:8080/v1",
                models=[
                    ModelEntry(id="plain-a"),
                    ModelEntry(id="fav2-b", favorite=2),
                    ModelEntry(id="fav1-a", favorite=1),
                    ModelEntry(id="plain-b"),
                    ModelEntry(id="fav3", favorite=3),
                    ModelEntry(id="fav1-b", favorite=1),
                ],
            )
        ]
    )
    UserModelsStore().save(catalog)
    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        app.action_open_project_model_settings()
        await pilot.pause()
        dialog = app.screen
        assert isinstance(dialog, ProjectModelSettingsDialog)
        # With allow_blank the Select prepends its internal blank option
        # ("", Select.NULL) — the dim prompt row; the real options follow.
        select = _pms_select(dialog, AgentRole.CODING)
        assert select._options[0] == ("", Select.NULL)
        values = [str(v) for _, v in select._options[1:]]
        assert values == [
            "local-swap/fav1-a",
            "local-swap/fav1-b",
            "local-swap/fav2-b",
            "local-swap/fav3",
            "local-swap/plain-a",
            "local-swap/plain-b",
            "__custom__",
        ]
        # Favorites carry their tier glyph (same shapes/colors as the
        # catalog table's Favorites column) before the model name; every
        # catalog row starts with a two-space indent (same layout as the
        # agent-chains dialog's right list).
        prompts = [p for p, _ in select._options[1:]]
        plain = [str(p) for p in prompts]
        assert plain[:4] == [
            "  • local-swap/fav1-a",
            "  • local-swap/fav1-b",
            "  ★ local-swap/fav2-b",
            "  ✚ local-swap/fav3",
        ]
        assert plain[4:6] == [
            "    local-swap/plain-a",
            "    local-swap/plain-b",
        ]
        glyphs = [
            (p.spans[0].style, p.plain[2:4])
            for p in prompts
            if isinstance(p, Text) and p.spans
        ]
        assert glyphs == [
            ("bold red", "• "),
            ("bold red", "• "),
            ("bold yellow", "★ "),
            ("bold cyan", "✚ "),
        ]
        # The tail option stays a plain string, unindented; the unset
        # slot is NOT marked " (current)" and there is no selectable
        # reset option — the Select's field (blank prompt) is the
        # "current"/empty indicator.
        assert plain[-1] == "Custom…"


async def test_project_model_dialog_custom_slot_without_saved_entry(
    app: DrCodeApp, project_root: Path
) -> None:
    """A "custom" slot whose custom_models[role] entry is missing must
    not crash the dialog either."""
    from drcode.tui.project_model_settings_dialog import ProjectModelSettingsDialog

    (project_root / ".drcode").mkdir(parents=True, exist_ok=True)
    (project_root / ".drcode" / "drcode.json").write_text(
        json.dumps({"models": {"tester": "custom"}})
    )
    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        app.action_open_project_model_settings()
        await pilot.pause()
        dialog = app.screen
        assert isinstance(dialog, ProjectModelSettingsDialog)
        assert _pms_select(dialog, AgentRole.TESTER).value == "custom"


async def test_project_model_dialog_reset_to_user_default(
    app: DrCodeApp, project_root: Path
) -> None:
    """The ✕ reset button is available for EVERY role: pressing it drops
    the draft slot (the Select goes blank — its prompt shows the empty
    state — and gets the orange "changed" tint) and applying persists
    the null (the project override removal = inherit the user catalog
    default); for an overridden role the max_tokens key drops too when
    the field is emptied."""
    from textual.widgets import Button, Select

    from drcode.providers import ModelRef, set_project_model
    from drcode.settings import ProjectSettingsStore
    from drcode.tui.project_model_settings_dialog import ProjectModelSettingsDialog

    _write_user_catalog()
    set_project_model(
        project_root, AgentRole.CODING, ModelRef(provider="local-swap", model="small")
    )
    store = ProjectSettingsStore(project_root)
    store.save(ProjectSettings(role_max_tokens={"coding": 9999}))

    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        app.action_open_project_model_settings()
        await pilot.pause()
        dialog = app.screen
        assert isinstance(dialog, ProjectModelSettingsDialog)
        # The saved override prefills the input.
        assert _pms_input(dialog, AgentRole.CODING).value == "9999"

        # Reset the model slot to the user default AND empty the
        # override (= inherit).
        dialog.query_one("#pms-reset-coding", Button).press()
        await pilot.pause()
        # The Select went blank (Select.NULL, the dim prompt row) ...
        assert _pms_select(dialog, AgentRole.CODING).value == Select.NULL
        # ...and carries the orange "changed" tint (slot None differs
        # from the persisted override).
        assert _pms_select(dialog, AgentRole.CODING).has_class("changed")
        _pms_input(dialog, AgentRole.CODING).value = ""
        await pilot.pause()
        dialog.query_one("#pms-apply", Button).press()
        await pilot.pause()

        data = json.loads((project_root / ".drcode" / "drcode.json").read_text())
        # The single slot went null: the "models" key is dropped entirely
        # (absence == null, the no-non-null-slots invariant).
        assert data.get("models", {}).get("coding") is None
        assert store.load().role_max_tokens == {}
        # The coding role now inherits the user catalog default; the
        # override is gone and the built-in coding default (high) drives
        # the derived cap.
        assert app.resolved_config(AgentRole.CODING).model == "qwen3-coder-30b"
        assert app.resolved_config(AgentRole.CODING).max_tokens == 32768


async def test_project_model_dialog_esc_discards(
    app: DrCodeApp, project_root: Path
) -> None:
    """ESC (and Cancel) persist nothing: slots, custom models and the
    max_tokens overrides all stay as they were."""
    from drcode.providers import ModelRef, set_project_model
    from drcode.settings import ProjectSettingsStore
    from drcode.tui.project_model_settings_dialog import ProjectModelSettingsDialog

    _write_user_catalog()
    set_project_model(
        project_root, AgentRole.TESTER, ModelRef(provider="local-swap", model="small")
    )
    store = ProjectSettingsStore(project_root)

    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        app.action_open_project_model_settings()
        await pilot.pause()
        dialog = app.screen
        assert isinstance(dialog, ProjectModelSettingsDialog)
        _pms_select(dialog, AgentRole.TESTER).value = "local-swap/qwen3-coder-30b"
        await pilot.pause()
        _pms_input(dialog, AgentRole.TESTER).value = "24576"
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()
        assert app.resolved_config(AgentRole.TESTER).model == "small"
        # The tester's built-in medium default drives the derived cap.
        assert app.resolved_config(AgentRole.TESTER).max_tokens == 16384
        assert store.load().role_max_tokens == {}
        data = json.loads((project_root / ".drcode" / "drcode.json").read_text())
        assert data["models"]["tester"] == "local-swap/small"
        assert "custom_models" not in data


async def test_project_model_dialog_custom_model_flow(
    app: DrCodeApp,
    project_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ "Custom…" opens the existing ModelSetupDialog; the entered model
    is held in the draft and persisted (stored + activated) only on
    Apply of the outer dialog."""
    from textual.widgets import Button, Input

    from drcode.providers import load_project_custom_models
    from drcode.settings import ProjectSettingsStore
    from drcode.tui.project_model_settings_dialog import (
        _CUSTOM_NEW,
        ProjectModelSettingsDialog,
    )
    from drcode.tui.setup_dialog import ModelSetupDialog

    # The setup dialog probes the endpoint before it dismisses — stub
    # the probe so the flow completes offline.
    async def _probe_ok(model, base_url, api_key, timeout=15.0):
        return True, "ok", base_url + "/models"

    monkeypatch.setattr("drcode.tui.setup_dialog.probe_model", _probe_ok)

    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        app.action_open_project_model_settings()
        await pilot.pause()
        dialog = app.screen
        assert isinstance(dialog, ProjectModelSettingsDialog)

        _pms_select(dialog, AgentRole.RESOLVER).value = _CUSTOM_NEW
        await pilot.pause()
        setup_dialog = app.screen
        assert isinstance(setup_dialog, ModelSetupDialog)
        setup_dialog.query_one("#sd-model", Input).value = "free-m"
        setup_dialog.query_one("#sd-url", Input).value = "http://free/v1"
        await pilot.pause()
        setup_dialog.query_one("#sd-save", Button).press()
        await pilot.pause()
        # Back in the outer dialog: the custom entry is drafted, not saved.
        assert isinstance(app.screen, ProjectModelSettingsDialog)
        assert load_project_custom_models(project_root) == {}
        assert _pms_select(dialog, AgentRole.RESOLVER).value == "custom"
        assert "Custom: free-m" in [
            str(prompt)
            for prompt, _ in _pms_select(dialog, AgentRole.RESOLVER)._options
        ]

        dialog.query_one("#pms-apply", Button).press()
        await pilot.pause()
        customs = load_project_custom_models(project_root)
        assert customs[AgentRole.RESOLVER].model == "free-m"
        data = json.loads((project_root / ".drcode" / "drcode.json").read_text())
        assert data["models"]["resolver"] == "custom"
        assert app.resolved_config(AgentRole.RESOLVER).model == "free-m"
        assert ProjectSettingsStore(project_root).load().role_max_tokens == {}


async def test_project_model_dialog_invalid_max_tokens_blocks_apply(
    app: DrCodeApp, project_root: Path
) -> None:
    """A non-integer max_tokens shows an error hint and blocks Apply:
    nothing is persisted."""
    from textual.widgets import Button

    from drcode.providers import ModelRef, set_project_model
    from drcode.settings import ProjectSettingsStore
    from drcode.tui.project_model_settings_dialog import ProjectModelSettingsDialog

    _write_user_catalog()
    set_project_model(
        project_root, AgentRole.TESTER, ModelRef(provider="local-swap", model="small")
    )
    store = ProjectSettingsStore(project_root)

    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        app.action_open_project_model_settings()
        await pilot.pause()
        dialog = app.screen
        assert isinstance(dialog, ProjectModelSettingsDialog)
        _pms_input(dialog, AgentRole.TESTER).value = "abc"
        await pilot.pause()
        # The live hint flags the invalid value...
        hint = dialog.query_one("#pms-hint-tester")
        assert hint.has_class("error")
        # ...and Apply keeps the dialog open, persisting nothing.
        dialog.query_one("#pms-apply", Button).press()
        await pilot.pause()
        assert isinstance(app.screen, ProjectModelSettingsDialog)
        assert store.load().role_max_tokens == {}

        # Fixing the value unblocks Apply.
        _pms_input(dialog, AgentRole.TESTER).value = "16384"
        await pilot.pause()
        dialog.query_one("#pms-apply", Button).press()
        await pilot.pause()
        assert store.load().role_max_tokens == {"tester": 16384}


async def test_project_model_settings_dialog_effort_fields_form_and_apply(
    app: DrCodeApp, project_root: Path
) -> None:
    """Every role section carries a reasoning-effort Select (the catalog
    combobox's option set); the saved overrides prefill it (re-picking
    the saved level is NOT a change — the comparison is on the values),
    Apply persists the map into settings.json, picking "auto" DROPS the
    key (= inherit, never an empty string) and "off" is stored
    verbatim."""
    from textual.widgets import Button

    from drcode.providers import ModelRef, set_project_model
    from drcode.settings import ProjectSettings, ProjectSettingsStore
    from drcode.tui.project_model_settings_dialog import ProjectModelSettingsDialog

    _write_user_catalog()
    # The tester and the resolver need OWN model slots: an unselected role
    # is "model not set" — its effort override is inert (the derived cap
    # stays flat) and the resolver would inherit the coding model.
    set_project_model(
        project_root, AgentRole.TESTER, ModelRef(provider="local-swap", model="small")
    )
    set_project_model(
        project_root, AgentRole.RESOLVER, ModelRef(provider="local-swap", model="small")
    )
    store = ProjectSettingsStore(project_root)
    store.save(ProjectSettings(role_reasoning_effort={"tester": "low"}))

    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        app.action_open_project_model_settings()
        await pilot.pause()
        dialog = app.screen
        assert isinstance(dialog, ProjectModelSettingsDialog)

        # One effort Select per role, the saved override preselected.
        for role in AgentRole:
            _pms_effort_select(dialog, role)
        assert _pms_effort_select(dialog, AgentRole.TESTER).value == "low"
        assert not _pms_effort_select(dialog, AgentRole.TESTER).has_class("changed")

        # Re-picking the saved level is the same value — no "changed"
        # tint; a different level tints.
        _pms_effort_select(dialog, AgentRole.TESTER).value = "low"
        await pilot.pause()
        assert not _pms_effort_select(dialog, AgentRole.TESTER).has_class("changed")
        _pms_effort_select(dialog, AgentRole.TESTER).value = "high"
        await pilot.pause()
        assert _pms_effort_select(dialog, AgentRole.TESTER).has_class("changed")

        # "off" on coding (the escape hatch) and an override on research.
        _pms_effort_select(dialog, AgentRole.CODING).value = "off"
        _pms_effort_select(dialog, AgentRole.RESEARCH).value = "minimal"
        await pilot.pause()
        # Nothing is persisted while editing.
        assert store.load().role_reasoning_effort == {"tester": "low"}

        dialog.query_one("#pms-apply", Button).press()
        await pilot.pause()
        # The tester field was emptied? No — it holds "high"; every
        # draft value lands in the map verbatim ("off" included).
        assert store.load().role_reasoning_effort == {
            "coding": "off",
            "tester": "high",
            "research": "minimal",
        }
        # The overrides ride the resolution: coding "off" suppresses the
        # field (its derived cap falls back to the flat 8192), the tester
        # runs at "high" (32768), research keeps its own "minimal" (8192).
        assert app.resolved_config(AgentRole.CODING).reasoning_effort == "off"
        assert app.resolved_config(AgentRole.CODING).max_tokens == 8192
        assert app.resolved_config(AgentRole.TESTER).reasoning_effort == "high"
        assert app.resolved_config(AgentRole.TESTER).max_tokens == 32768
        # Research stays UNSELECTED: its own "minimal" override is inert
        # (a not-ready role is replaced by the coding resolution whole —
        # the resolve_effective fallback), so it inherits coding's "off".
        assert app.resolved_config(AgentRole.RESEARCH).reasoning_effort == "off"

        # Reopen: prefilled from the store; picking "auto" drops the key
        # on Apply (never an empty string in the map).
        app.action_open_project_model_settings()
        await pilot.pause()
        dialog = app.screen
        assert isinstance(dialog, ProjectModelSettingsDialog)
        assert _pms_effort_select(dialog, AgentRole.CODING).value == "off"
        assert _pms_effort_select(dialog, AgentRole.TESTER).value == "high"
        _pms_effort_select(
            dialog, AgentRole.TESTER
        ).value = ""  # the "auto" option's value
        _pms_effort_select(
            dialog, AgentRole.RESEARCH
        ).value = ""  # the "auto" option's value
        await pilot.pause()
        dialog.query_one("#pms-apply", Button).press()
        await pilot.pause()
        assert store.load().role_reasoning_effort == {"coding": "off"}
        # The tester is back on its built-in default (medium).
        assert app.resolved_config(AgentRole.TESTER).reasoning_effort == "medium"
        assert app.resolved_config(AgentRole.TESTER).max_tokens == 16384


async def test_project_model_settings_dialog_effort_placeholders_mirror_chain(
    app: DrCodeApp, project_root: Path
) -> None:
    """The effort placeholder is the DRAFT's effective effort with the
    full resolver logic mirrored (providers.preview_reasoning_effort):
    the built-in role default when nothing else is set (coding=high,
    tester=medium, none for compaction), the catalog entry's effort when
    it carries one, the coding draft for the inheriting roles
    (research/resolver/subagent) — all re-priced live on a model switch
    or an effort pick."""
    from textual.widgets import Select

    from drcode.tui.project_model_settings_dialog import ProjectModelSettingsDialog

    _write_effort_catalog()
    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        app.action_open_project_model_settings()
        await pilot.pause()
        dialog = app.screen
        assert isinstance(dialog, ProjectModelSettingsDialog)

        # The coding user default ("plain", no effort) leaves the built-in
        # defaults visible; research/resolver/subagent inherit the coding
        # draft ("high"), compaction has no default at all.
        assert _pms_effort_placeholder(dialog, AgentRole.CODING) == "high"
        assert _pms_effort_placeholder(dialog, AgentRole.TESTER) == "medium"
        assert _pms_effort_placeholder(dialog, AgentRole.RESEARCH) == "high"
        assert _pms_effort_placeholder(dialog, AgentRole.RESOLVER) == "high"
        assert _pms_effort_placeholder(dialog, AgentRole.SUBAGENT) == "high"
        assert _pms_effort_placeholder(dialog, AgentRole.COMPACTION) == ""

        # The quiet state carries NO hint text anymore — the field's
        # placeholder names the effective effort ("high"); the
        # default-less role shows an empty placeholder instead.
        coding_hint = dialog.query_one("#pms-effort-hint-coding")
        assert not str(coding_hint.render()).strip()
        compaction_hint = dialog.query_one("#pms-effort-hint-compaction")
        assert not str(compaction_hint.render()).strip()

        # Switching the coding draft to an entry WITH an effort re-prices
        # the coding placeholder AND the inheriting roles' placeholders.
        _pms_select(dialog, AgentRole.CODING).value = "local-swap/eff-medium"
        await pilot.pause()
        assert _pms_effort_placeholder(dialog, AgentRole.CODING) == "medium"
        assert _pms_effort_placeholder(dialog, AgentRole.RESEARCH) == "medium"
        assert _pms_effort_placeholder(dialog, AgentRole.SUBAGENT) == "medium"
        # The tester keeps its own (empty) slot: built-in medium.
        assert _pms_effort_placeholder(dialog, AgentRole.TESTER) == "medium"

        # A tester slot whose ENTRY carries an effort: the entry beats the
        # built-in default in the placeholder.
        _pms_select(dialog, AgentRole.TESTER).value = "local-swap/eff-high"
        await pilot.pause()
        assert _pms_effort_placeholder(dialog, AgentRole.TESTER) == "high"

        # Picking an override drafts the TOP layer: the placeholder follows
        # the DRAFT chain (the field is part of it — same rule as the
        # max_tokens field), the hint stays quiet, and the
        # tester's DERIVED max_tokens placeholder re-prices (high → 32768,
        # minimal → 8192).
        tester_effort = _pms_effort_select(dialog, AgentRole.TESTER)
        tester_effort.value = "minimal"
        await pilot.pause()
        assert _pms_effort_placeholder(dialog, AgentRole.TESTER) == "minimal"
        tester_hint = dialog.query_one("#pms-effort-hint-tester")
        assert not str(tester_hint.render()).strip()
        assert _pms_placeholder(dialog, AgentRole.TESTER) == "8192"
        tester_effort.value = ""  # the "auto" option's value
        await pilot.pause()
        # "auto" cleared the override: the Select is back on its blank
        # row and the placeholder names the draft chain's effort again.
        assert _pms_effort_select(dialog, AgentRole.TESTER).value == Select.NULL
        assert _pms_effort_placeholder(dialog, AgentRole.TESTER) == "high"
        assert _pms_placeholder(dialog, AgentRole.TESTER) == "32768"

        # A coding effort pick re-prices the inheriting roles too.
        _pms_effort_select(dialog, AgentRole.CODING).value = "low"
        await pilot.pause()
        assert _pms_effort_placeholder(dialog, AgentRole.CODING) == "low"
        assert _pms_effort_placeholder(dialog, AgentRole.RESEARCH) == "low"


async def test_project_model_settings_dialog_effort_auto_clears_override(
    app: DrCodeApp, project_root: Path
) -> None:
    """The effort Select has a fixed option set — no invalid state exists
    (no junk, no coercion); picking "auto" on a role with a saved
    override clears the draft back to the blank row (the dim placeholder
    names the effective effort again) and Apply drops the key."""
    from textual.widgets import Button, Select

    from drcode.providers import ModelRef, set_project_model
    from drcode.settings import ProjectSettings, ProjectSettingsStore
    from drcode.tui.project_model_settings_dialog import ProjectModelSettingsDialog

    _write_user_catalog()
    set_project_model(
        project_root, AgentRole.RESOLVER, ModelRef(provider="local-swap", model="small")
    )
    store = ProjectSettingsStore(project_root)
    store.save(ProjectSettings(role_reasoning_effort={"resolver": "off"}))
    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        app.action_open_project_model_settings()
        await pilot.pause()
        dialog = app.screen
        assert isinstance(dialog, ProjectModelSettingsDialog)

        resolver = _pms_effort_select(dialog, AgentRole.RESOLVER)
        assert resolver.value == "off"
        assert not resolver.has_class("changed")

        # Picking a level tints; picking "auto" clears the override —
        # the Select bounces back to the blank row and the tint clears.
        resolver.value = "high"
        await pilot.pause()
        assert resolver.has_class("changed")
        hint = dialog.query_one("#pms-effort-hint-resolver")
        assert not hint.has_class("error")  # no invalid state exists
        resolver.value = ""  # the "auto" option's value
        await pilot.pause()
        assert resolver.value == Select.NULL
        # The override was cleared — a deviation from the saved "off",
        # so the tint STAYS (same rule as emptying the old Input).
        assert resolver.has_class("changed")
        assert not str(hint.render()).strip()

        # Apply persists the removal: the resolver is back on the draft
        # chain's effort (its slot's entry carries none — the built-in
        # role default, medium).
        dialog.query_one("#pms-apply", Button).press()
        await pilot.pause()
        assert store.load().role_reasoning_effort == {}
        # The resolver HAS its own slot here, so its default is live (an
        # unselected role would inherit the coding model's effort
        # instead — the resolve_effective fallback).
        assert app.resolved_config(AgentRole.RESOLVER).reasoning_effort == "medium"


async def test_project_model_dialog_compaction_extras(
    app: DrCodeApp, project_root: Path
) -> None:
    """The compaction extras of the project model settings dialog: the
    request-timeout input (seconds; empty = the SDK default) and the
    giant-prompt-split switch persist to the project settings on Apply —
    the timeout merged per-role (a hand-set timeout of another role, which
    has no UI field here, survives), the toggle as a plain boolean. ESC
    discards, an invalid value blocks Apply."""
    from textual.widgets import Button, Input, RadioButton

    from drcode.settings import ProjectSettings, ProjectSettingsStore
    from drcode.tui.project_model_settings_dialog import ProjectModelSettingsDialog

    _write_user_catalog()
    store = ProjectSettingsStore(project_root)
    store.save(ProjectSettings(role_request_timeout={"coding": 60}))

    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        app.action_open_project_model_settings()
        await pilot.pause()
        dialog = app.screen
        assert isinstance(dialog, ProjectModelSettingsDialog)

        timeout_input = dialog.query_one("#pms-timeout-compaction", Input)
        split_switch = dialog.query_one("#pms-split-giant", RadioButton)
        assert timeout_input.value == ""  # empty = the SDK default
        assert split_switch.value is False

        # An invalid value blocks Apply, nothing is persisted.
        timeout_input.value = "abc"
        await pilot.pause()
        hint = dialog.query_one("#pms-timeout-hint")
        assert hint.has_class("error")
        dialog.query_one("#pms-apply", Button).press()
        await pilot.pause()
        assert isinstance(app.screen, ProjectModelSettingsDialog)
        assert store.load().role_request_timeout == {"coding": 60}

        # Valid values: drafted, not persisted until Apply.
        timeout_input.value = "900"
        await pilot.pause()
        split_switch.value = True
        await pilot.pause()
        assert store.load().role_request_timeout == {"coding": 60}
        assert store.load().compaction_split_giant_prompt is False

        dialog.query_one("#pms-apply", Button).press()
        await pilot.pause()
        settings = store.load()
        assert settings.role_request_timeout == {"coding": 60, "compaction": 900}
        assert settings.compaction_split_giant_prompt is True
        # The overrides ride the resolved configs: compaction 900 s,
        # coding keeps its hand-set 60 s (no UI field, untouched).
        assert app.resolved_config(AgentRole.COMPACTION).request_timeout == 900.0
        assert app.resolved_config(AgentRole.CODING).request_timeout == 60.0

        # Reopen: both prefilled from the store; emptying the input and
        # switching off drops the override on Apply.
        app.action_open_project_model_settings()
        await pilot.pause()
        dialog = app.screen
        assert isinstance(dialog, ProjectModelSettingsDialog)
        assert dialog.query_one("#pms-timeout-compaction", Input).value == "900"
        assert dialog.query_one("#pms-split-giant", RadioButton).value is True
        dialog.query_one("#pms-timeout-compaction", Input).value = ""
        await pilot.pause()
        dialog.query_one("#pms-split-giant", RadioButton).value = False
        await pilot.pause()
        dialog.query_one("#pms-apply", Button).press()
        await pilot.pause()
        settings = store.load()
        assert settings.role_request_timeout == {"coding": 60}
        assert settings.compaction_split_giant_prompt is False
        assert app.resolved_config(AgentRole.COMPACTION).request_timeout == 0


async def test_project_model_dialog_esc_discards_compaction_extras(
    app: DrCodeApp, project_root: Path
) -> None:
    """ESC persists nothing of the compaction extras either."""
    from textual.widgets import Input, RadioButton

    from drcode.settings import ProjectSettingsStore
    from drcode.tui.project_model_settings_dialog import ProjectModelSettingsDialog

    _write_user_catalog()
    store = ProjectSettingsStore(project_root)

    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        app.action_open_project_model_settings()
        await pilot.pause()
        dialog = app.screen
        assert isinstance(dialog, ProjectModelSettingsDialog)
        dialog.query_one("#pms-timeout-compaction", Input).value = "900"
        await pilot.pause()
        dialog.query_one("#pms-split-giant", RadioButton).value = True
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()
        settings = store.load()
        assert settings.role_request_timeout == {}
        assert settings.compaction_split_giant_prompt is False


async def test_project_model_dialog_footer_button_column(
    app: DrCodeApp, project_root: Path
) -> None:
    """The footer actions follow the standard shape (the catalog's
    #mc-btn-col): a vertical column at the RIGHT edge of the bottom-docked
    footer — Cancel above the primary Apply, Apply the bottom-most button
    flush with the footer's bottom; the esc hint stays in the footer (to
    the left of the column) and Cancel still discards without
    persisting."""
    from textual.containers import Horizontal, Vertical
    from textual.widgets import Button, Static

    from drcode.settings import ProjectSettingsStore
    from drcode.tui.project_model_settings_dialog import ProjectModelSettingsDialog

    _write_user_catalog()

    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        app.action_open_project_model_settings()
        await pilot.pause()
        dialog = app.screen
        assert isinstance(dialog, ProjectModelSettingsDialog)

        footer = dialog.query_one("#pms-buttons", Horizontal)
        assert footer.styles.dock == "bottom"
        # The esc hint lives in the footer itself, NOT inside the column.
        dialog.query_one("#pms-esc-note", Static)
        column = dialog.query_one("#pms-btn-col", Vertical)
        assert [button.id for button in column.query(Button)] == [
            "pms-cancel",
            "pms-apply",
        ]
        cancel_btn = dialog.query_one("#pms-cancel", Button)
        apply_btn = dialog.query_one("#pms-apply", Button)
        # Apply sits BELOW Cancel (Cancel on top of the column)...
        assert apply_btn.region.y > cancel_btn.region.y
        # ...both equal-sized (the fixed 16-cell width, as in the
        # catalog's column) and the column's bottom edge is flush with
        # the docked footer's bottom.
        assert apply_btn.region.width == cancel_btn.region.width == 16
        assert apply_btn.region.height == cancel_btn.region.height
        assert (
            footer.region.y + footer.region.height
            == apply_btn.region.y + apply_btn.region.height
        )

        # Cancel discards: the dialog closes, nothing is persisted.
        cancel_btn.press()
        await pilot.pause()
        assert not isinstance(app.screen, ProjectModelSettingsDialog)
        assert ProjectSettingsStore(project_root).load().role_max_tokens == {}


async def test_project_model_dialog_preview_follows_draft_model_effort(
    app: DrCodeApp, project_root: Path
) -> None:
    """The max_tokens placeholder previews the DRAFT selection's
    effort-derived default live: switching the model in the Select
    re-prices it immediately (medium → 16384, high → 32768, no effort →
    the built-in coding default high → 32768) — and the empty subagent
    slot inherits the CODING draft."""
    from drcode.tui.project_model_settings_dialog import ProjectModelSettingsDialog

    _write_effort_catalog()
    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        app.action_open_project_model_settings()
        await pilot.pause()
        dialog = app.screen
        assert isinstance(dialog, ProjectModelSettingsDialog)

        # No project slot: the user default (plain, no effort) falls back
        # to the coding role's built-in default (high) → 32768.
        assert _pms_placeholder(dialog, AgentRole.CODING) == "32768"
        # The empty SUBAGENT slot previews the CODING role's draft
        # (resolve_subagent semantics).
        assert _pms_placeholder(dialog, AgentRole.SUBAGENT) == "32768"

        select = _pms_select(dialog, AgentRole.CODING)
        select.value = "local-swap/eff-medium"
        await pilot.pause()
        assert _pms_placeholder(dialog, AgentRole.CODING) == "16384"
        assert _pms_placeholder(dialog, AgentRole.SUBAGENT) == "16384"

        select.value = "local-swap/eff-high"
        await pilot.pause()
        assert _pms_placeholder(dialog, AgentRole.CODING) == "32768"
        assert _pms_placeholder(dialog, AgentRole.SUBAGENT) == "32768"
        # The quiet hint carries nothing — the placeholder names the
        # live effective value.
        hint = dialog.query_one("#pms-hint-coding", Static)
        assert not str(hint.render()).strip()

        select.value = "local-swap/plain"
        await pilot.pause()
        assert _pms_placeholder(dialog, AgentRole.CODING) == "32768"


async def test_project_model_dialog_preview_explicit_entry_and_clamp(
    app: DrCodeApp, project_root: Path
) -> None:
    """An explicit entry.max_tokens beats the derived default; a derived
    value is clamped to the selected model's context window."""
    from drcode.tui.project_model_settings_dialog import ProjectModelSettingsDialog

    _write_effort_catalog()
    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        app.action_open_project_model_settings()
        await pilot.pause()
        dialog = app.screen
        assert isinstance(dialog, ProjectModelSettingsDialog)

        select = _pms_select(dialog, AgentRole.CODING)
        # high (32768) clamped to the entry's 10k window.
        select.value = "local-swap/capped"
        await pilot.pause()
        assert _pms_placeholder(dialog, AgentRole.CODING) == "10000"
        # The entry's explicit max_tokens wins over the effort table.
        select.value = "local-swap/explicit"
        await pilot.pause()
        assert _pms_placeholder(dialog, AgentRole.CODING) == "12345"


async def test_project_model_dialog_preview_role_max_tokens_override(
    app: DrCodeApp, project_root: Path
) -> None:
    """A saved role_max_tokens override beats the effort-derived default
    of the draft selection (the placeholder shows the saved value)."""
    from drcode.settings import ProjectSettingsStore
    from drcode.tui.project_model_settings_dialog import ProjectModelSettingsDialog

    _write_effort_catalog()
    store = ProjectSettingsStore(project_root)
    store.save(store.load().model_copy(update={"role_max_tokens": {"coding": 9999}}))
    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        app.action_open_project_model_settings()
        await pilot.pause()
        dialog = app.screen
        assert isinstance(dialog, ProjectModelSettingsDialog)

        assert _pms_placeholder(dialog, AgentRole.CODING) == "9999"
        # Still the saved override with a high-effort model selected
        # (its derived 32768 loses to the explicit role cap).
        _pms_select(dialog, AgentRole.CODING).value = "local-swap/eff-high"
        await pilot.pause()
        assert _pms_placeholder(dialog, AgentRole.CODING) == "9999"


async def test_project_model_dialog_preview_role_effort_override(
    app: DrCodeApp, project_root: Path
) -> None:
    """A saved role_reasoning_effort override beats the selected entry's
    effort when the cap is derived (plain + role effort high → 32768)."""
    from drcode.settings import ProjectSettingsStore
    from drcode.tui.project_model_settings_dialog import ProjectModelSettingsDialog

    _write_effort_catalog()
    store = ProjectSettingsStore(project_root)
    store.save(
        store.load().model_copy(update={"role_reasoning_effort": {"coding": "high"}})
    )
    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        app.action_open_project_model_settings()
        await pilot.pause()
        dialog = app.screen
        assert isinstance(dialog, ProjectModelSettingsDialog)

        # The user default has no effort of its own; the role override
        # drives the derivation.
        assert _pms_placeholder(dialog, AgentRole.CODING) == "32768"
        # The override also beats the entry's medium effort.
        _pms_select(dialog, AgentRole.CODING).value = "local-swap/eff-medium"
        await pilot.pause()
        assert _pms_placeholder(dialog, AgentRole.CODING) == "32768"


async def test_project_model_dialog_preview_env_max_tokens_wins(
    project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DRCODE_MAX_TOKENS beats the effort-derived default: the flat env
    cap is previewed even with a high-effort model selected (the app must
    be built AFTER the env is set — the flat config bakes it in)."""
    from drcode.tui.project_model_settings_dialog import ProjectModelSettingsDialog

    monkeypatch.setenv("DRCODE_MAX_TOKENS", "4096")
    local_app = DrCodeApp(project_root)
    _write_effort_catalog()
    async with local_app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        local_app.action_open_project_model_settings()
        await pilot.pause()
        dialog = local_app.screen
        assert isinstance(dialog, ProjectModelSettingsDialog)

        assert _pms_placeholder(dialog, AgentRole.CODING) == "4096"
        _pms_select(dialog, AgentRole.CODING).value = "local-swap/eff-high"
        await pilot.pause()
        assert _pms_placeholder(dialog, AgentRole.CODING) == "4096"


async def test_project_model_dialog_preview_reset_to_user_default(
    app: DrCodeApp, project_root: Path
) -> None:
    """After the ✕ reset the placeholder returns to the user-default
    model's derived value."""
    from textual.widgets import Button

    from drcode.providers import ModelRef, set_project_model
    from drcode.tui.project_model_settings_dialog import ProjectModelSettingsDialog

    _write_effort_catalog()
    set_project_model(
        project_root,
        AgentRole.CODING,
        ModelRef(provider="local-swap", model="eff-medium"),
    )
    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        app.action_open_project_model_settings()
        await pilot.pause()
        dialog = app.screen
        assert isinstance(dialog, ProjectModelSettingsDialog)

        assert _pms_placeholder(dialog, AgentRole.CODING) == "16384"
        dialog.query_one("#pms-reset-coding", Button).press()
        await pilot.pause()
        # The user-default model is plain: the coding role's built-in
        # high default drives the derived cap.
        assert _pms_placeholder(dialog, AgentRole.CODING) == "32768"


async def test_project_model_dialog_preview_custom_model(
    app: DrCodeApp, project_root: Path
) -> None:
    """The draft custom model's effort drives the placeholder too: a
    seeded custom entry previews its derived cap, and a custom entry
    entered in the draft re-prices it live."""
    from drcode.providers import CustomModelEntry
    from drcode.tui.project_model_settings_dialog import ProjectModelSettingsDialog

    (project_root / ".drcode").mkdir(parents=True, exist_ok=True)
    (project_root / ".drcode" / "drcode.json").write_text(
        json.dumps(
            {
                "models": {"tester": "custom"},
                "custom_models": {
                    "tester": {
                        "model": "free-m",
                        "base_url": "http://free/v1",
                        "reasoning_effort": "high",
                        "max_context_tokens": 100_000,
                    }
                },
            }
        )
    )
    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        app.action_open_project_model_settings()
        await pilot.pause()
        dialog = app.screen
        assert isinstance(dialog, ProjectModelSettingsDialog)

        # The seeded custom entry's high effort derives 32768.
        assert _pms_placeholder(dialog, AgentRole.TESTER) == "32768"

        # A custom entry freshly entered into the DRAFT (the
        # _custom_setup_done path) re-prices the placeholder live.
        dialog._customs[AgentRole.CODING] = CustomModelEntry(
            model="free-c",
            base_url="http://free/v1",
            reasoning_effort="medium",
        )
        dialog._slots[AgentRole.CODING] = "custom"
        dialog._refresh_role(AgentRole.CODING)
        assert _pms_placeholder(dialog, AgentRole.CODING) == "16384"


async def test_settings_menu_model_settings_entry(app: DrCodeApp) -> None:
    """The main Settings menu collapses all model-related entries into one
    "Model settings…" item, which opens the sub-menu with the provider
    catalog editor, the agent model chains editor and the single "Project
    model settings…" entry (the per-role model/max_tokens form — it
    replaced the per-role picker entries)."""
    from textual.command import CommandList

    from drcode.tui.agent_chains_dialog import AgentChainsScreen
    from drcode.tui.command_providers import (
        AgentChainsCommandProvider,
        ModelCatalogCommandProvider,
        ModelSettingsCommandProvider,
        ModelSettingsPalette,
        ProjectModelSettingsCommandProvider,
        SettingsPalette,
    )
    from drcode.tui.project_model_settings_dialog import ProjectModelSettingsDialog

    # The main menu has no direct model entries anymore.
    assert "Model settings" in SettingsPalette.ENTRY_ORDER
    assert "Provider catalog…" not in SettingsPalette.ENTRY_ORDER
    assert "Coding model:" not in SettingsPalette.ENTRY_ORDER
    # The sub-menu has the single form entry instead of the role pickers.
    for prefix in (
        "Coding model:",
        "Research model:",
        "Tester model:",
        "Compaction model:",
        "Resolver model:",
    ):
        assert prefix not in ModelSettingsPalette.ENTRY_ORDER

    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        provider = ModelSettingsCommandProvider(app.screen)
        commands = provider._commands()  # pyright: ignore[reportAttributeAccessIssue]
        assert [(c.name, c.callback) for c in commands] == [
            ("Model settings…", app.action_open_model_settings)
        ]
        app.action_open_model_settings()
        await pilot.pause()
        palette = app.screen
        assert isinstance(palette, ModelSettingsPalette)
        # Wait for the palette's gather worker to finish.
        command_list = palette.query_one(CommandList)
        for _ in range(100):
            if "-ready" in palette.classes and command_list.option_count:
                break
            await pilot.pause()
        await pilot.pause()
        names = [
            cast(Command, command).hit.text or "" for command in command_list._options
        ]
        assert names == [
            "Provider catalog…",
            "Agent model chains…",
            "Project model settings…",
        ]
        # Sub-menu providers: the catalog editor, the chains editor and
        # the form entry, nothing else (project preferences stay in the
        # main menu).
        form = ProjectModelSettingsCommandProvider(palette)._commands()  # pyright: ignore[reportAttributeAccessIssue]
        assert [(c.name, c.callback) for c in form] == [
            ("Project model settings…", app.action_open_project_model_settings)
        ]
        catalog = ModelCatalogCommandProvider(palette)._commands()  # pyright: ignore[reportAttributeAccessIssue]
        assert [c.name for c in catalog] == ["Provider catalog…"]
        chains = AgentChainsCommandProvider(palette)._commands()  # pyright: ignore[reportAttributeAccessIssue]
        assert [(c.name, c.callback) for c in chains] == [
            ("Agent model chains…", app.action_open_agent_chains)
        ]
        # The chains entry opens the per-role chains modal.
        await pilot.press("escape")
        await pilot.pause()
        app.action_open_agent_chains()
        await pilot.pause()
        assert isinstance(app.screen, AgentChainsScreen)
        await pilot.press("escape")
        await pilot.pause()
        # The form entry opens the per-role modal dialog.
        app.action_open_project_model_settings()
        await pilot.pause()
        assert isinstance(app.screen, ProjectModelSettingsDialog)
        await pilot.press("escape")
        await pilot.pause()


async def test_settings_menu_task_settings_entries(app: DrCodeApp) -> None:
    """The main Settings menu carries the TWO task-settings entries:
    "Project environment…" (the infrastructure dialog) and "Agent
    runtime…" (the runtime-behavior dialog). The Code index preference
    lives ONLY in the runtime dialog — no palette entry anymore."""
    from textual.widgets import Label, RadioButton

    from drcode.settings import Verification
    from drcode.tui.command_providers import (
        AgentRuntimeCommandProvider,
        ProjectEnvironmentCommandProvider,
        ProjectSettingsCommandsProvider,
    )
    from drcode.tui.task_settings_dialog import (
        AgentRuntimeDialog,
        ProjectEnvironmentDialog,
    )

    # The main menu has no direct task entries anymore (the ESC stop
    # behavior moved into the dialogs too).
    assert "Project environment" in SettingsPalette.ENTRY_ORDER
    assert "Agent runtime" in SettingsPalette.ENTRY_ORDER
    assert "Task settings" not in SettingsPalette.ENTRY_ORDER
    assert "Code index:" not in SettingsPalette.ENTRY_ORDER
    assert "ESC stop behavior:" not in SettingsPalette.ENTRY_ORDER
    for prefix in (
        "Auto-delete completed tasks:",
        "Verification:",
        "Git (tester):",
        "Git (research):",
        "Workflow preset:",
        "Worktree removal:",
        "Max development rounds:",
        "Nudge stalled agent after:",
        "Task isolation:",
        "Parallel tasks:",
    ):
        assert prefix not in SettingsPalette.ENTRY_ORDER

    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        env_provider = ProjectEnvironmentCommandProvider(app.screen)
        env_commands = env_provider._commands()  # pyright: ignore[reportAttributeAccessIssue]
        assert [(c.name, c.callback) for c in env_commands] == [
            ("Project environment…", app.action_open_project_environment)
        ]
        runtime_provider = AgentRuntimeCommandProvider(app.screen)
        runtime_commands = runtime_provider._commands()  # pyright: ignore[reportAttributeAccessIssue]
        assert [(c.name, c.callback) for c in runtime_commands] == [
            ("Agent runtime…", app.action_open_agent_runtime)
        ]

        # -- environment dialog: the isolation/infra cluster ----------
        app.action_open_project_environment()
        await pilot.pause()
        dialog = app.screen
        assert isinstance(dialog, ProjectEnvironmentDialog)
        for selector in (
            "#ts-isolation",
            "#ts-start-branch",
            "#ts-parallel",
            "#ts-testers",
            "#ts-removal",
            "#ts-snapshot",
            "#ts-git-tester",
            "#ts-git-research",
            "#ts-retention",
            "#ts-keep-awake",
            "#ts-mcp-enabled",
            "#ts-principles-mode",
        ):
            assert dialog.query_one(selector)
        assert dialog.query_one("#ts-keep-awake", RadioButton).value is (
            app.settings.keep_awake
        )
        assert dialog.query_one("#ts-mcp-enabled", RadioButton).value is (
            app.settings.mcp_enabled
        )
        sections = [
            str(cast(Label, label).render())
            for label in dialog.query(".ts-section").results(Label)
        ]
        assert sections == [
            "Workflow preset",
            "Workflow",
            "Git",
            "Principles digest",
        ]
        await pilot.press("escape")
        await pilot.pause()

        # -- runtime dialog: the frequently-tuned behavior -----------
        app.action_open_agent_runtime()
        await pilot.pause()
        dialog = app.screen
        assert isinstance(dialog, AgentRuntimeDialog)
        for selector in (
            "#ts-subagents-coder",
            "#ts-subagents-researcher",
            "#ts-web-fetch-mode",
            "#ts-code-index-mode",
            "#ts-verification",
            "#ts-dev-rounds",
            "#ts-nudge",
            "#ts-esc-abort",
            "#ts-agent-drafts",
            "#ts-generate-titles",
            "#ts-task-sizer",
            "#ts-eviction-hint",
            "#ts-todo-tail",
        ):
            assert dialog.query_one(selector)
        assert dialog.query_one("#ts-verification", RadioButton).value is (
            app.settings.verification is Verification.TESTER
        )
        sections = [
            str(cast(Label, label).render())
            for label in dialog.query(".ts-section").results(Label)
        ]
        assert sections == [
            "Subagents",
            "Research web fetch",
            "Code index",
            "Context management",
            "Testing",
            "Agent behavior",
        ]
        # The main-menu provider no longer carries the task entries nor
        # the MCP toggle (it moved into the environment dialog): it keeps
        # the integration preferences (github/notifications/voice).
        main = ProjectSettingsCommandsProvider(app.screen)._commands()  # pyright: ignore[reportAttributeAccessIssue]
        main_names = [c.name for c in main]
        assert main_names == [
            (f"GitHub integration: {'on' if app.settings.github_enabled else 'off'}"),
            (f"Notifications: {'on' if app.settings.notifications_enabled else 'off'}"),
            f"Voice: {app.voice_status_label()}",
        ]


async def test_mcp_toggle_hot_switches_the_server(app: DrCodeApp) -> None:
    """The "MCP server" toggle of the Project-environment dialog
    hot-starts/stops the embedded server on Apply without a restart:
    enabling starts it right away (endpoint published in
    .drcode/mcp.json), disabling shuts it down and removes the
    descriptor; the setting is persisted either way."""
    from textual.widgets import Button

    from drcode.mcp.endpoint import endpoint_path, load_endpoint
    from drcode.settings import ProjectSettingsStore

    async def toggle_mcp(value: bool) -> None:
        """Open the environment dialog, flip the MCP toggle to `value`
        and Apply."""
        app.action_open_project_environment()
        await pilot.pause()
        dialog = app.screen
        assert isinstance(dialog, ProjectEnvironmentDialog)
        dialog.query_one("#ts-mcp-enabled", RadioButton).value = value
        await pilot.pause()
        dialog.query_one("#ts-apply", Button).press()
        await pilot.pause()

    from drcode.tui.task_settings_dialog import ProjectEnvironmentDialog

    async with app.run_test() as pilot:
        await pilot.press("escape")  # skip the first-start setup dialog
        await pilot.pause()
        assert app.settings.mcp_enabled is False
        assert app.mcp_service.running is False

        # Toggle on + Apply: hot start, endpoint published, persisted.
        await toggle_mcp(True)
        try:
            assert app.settings.mcp_enabled is True
            assert ProjectSettingsStore(app.project_root).load().mcp_enabled is True
            assert app.mcp_service.running is True
            assert load_endpoint(app.project_root) is not None
        finally:
            # Toggle off + Apply: hot stop, endpoint removed, persisted.
            await toggle_mcp(False)
        assert app.settings.mcp_enabled is False
        assert ProjectSettingsStore(app.project_root).load().mcp_enabled is False
        assert app.mcp_service.running is False
        assert not endpoint_path(app.project_root).exists()


async def test_task_settings_dialog_draft_isolation_and_apply(
    app: DrCodeApp, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The runtime dialog works on a deep copy: nothing is persisted
    until Apply, ESC discards everything, and Apply persists ONCE and
    replays the same side effects as the per-field actions (_advance,
    _update_keepawake)."""
    from textual.widgets import Button, RadioButton

    from drcode.settings import ProjectSettingsStore, Verification
    from drcode.tui.task_settings_dialog import AgentRuntimeDialog

    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        saves: list[ProjectSettings] = []
        real_save = app.settings_store.save

        def _counting_save(s: ProjectSettings) -> None:
            saves.append(s)
            real_save(s)

        monkeypatch.setattr(
            app.settings_store,
            "save",
            _counting_save,  # pyright: ignore[reportAttributeAccessIssue,reportArgumentType]
        )
        events: list[str] = []
        monkeypatch.setattr(
            app,
            "_advance",
            lambda: events.append("advance"),  # pyright: ignore[reportAttributeAccessIssue,reportArgumentType]
        )
        monkeypatch.setattr(
            app,
            "_update_keepawake",
            lambda: events.append("keepawake"),  # pyright: ignore[reportAttributeAccessIssue,reportArgumentType]
        )

        app.action_open_agent_runtime()
        await pilot.pause()
        dialog = app.screen
        assert isinstance(dialog, AgentRuntimeDialog)

        # Edit a field through the widget.
        dialog.query_one("#ts-verification", RadioButton).value = False
        await pilot.pause()
        # Nothing persisted while editing; the live settings are untouched.
        assert saves == []
        assert events == []
        assert app.settings.verification is Verification.TESTER

        # ESC cancels: no save, no side effect, nothing changed.
        await pilot.press("escape")
        await pilot.pause()
        assert saves == []
        assert events == []
        assert app.settings.verification is Verification.TESTER

        # Re-open, change, Apply: one save, both side effects, live
        # settings + file updated.
        app.action_open_agent_runtime()
        await pilot.pause()
        dialog = app.screen
        assert isinstance(dialog, AgentRuntimeDialog)
        dialog.query_one("#ts-verification", RadioButton).value = False
        await pilot.pause()
        dialog.query_one("#ts-apply", Button).press()
        await pilot.pause()
        assert len(saves) == 1
        assert app.settings.verification is Verification.NONE
        assert ProjectSettingsStore(app.project_root).load().verification is (
            Verification.NONE
        )
        assert events == ["advance", "keepawake"]


async def test_task_settings_dialog_eviction_hint_toggle(app: DrCodeApp) -> None:
    """The eviction-hint switch edits a draft copy and persists on Apply;
    the dialog's field copy includes it too."""
    from textual.widgets import Button, RadioButton

    from drcode.settings import ProjectSettingsStore
    from drcode.tui.task_settings_dialog import AgentRuntimeDialog

    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        app.action_open_agent_runtime()
        await pilot.pause()
        dialog = app.screen
        assert isinstance(dialog, AgentRuntimeDialog)

        # Default off; toggling updates only the draft.
        toggle = dialog.query_one("#ts-eviction-hint", RadioButton)
        assert toggle.value is False
        assert app.settings.eviction_hint is False
        toggle.value = True
        await pilot.pause()
        assert app.settings.eviction_hint is False

        # Apply persists the flag; reopening shows it on.
        dialog.query_one("#ts-apply", Button).press()
        await pilot.pause()
        assert app.settings.eviction_hint is True
        assert ProjectSettingsStore(app.project_root).load().eviction_hint is True

        app.action_open_agent_runtime()
        await pilot.pause()
        dialog = app.screen
        assert isinstance(dialog, AgentRuntimeDialog)
        assert dialog.query_one("#ts-eviction-hint", RadioButton).value is True


async def test_task_settings_dialog_auto_unloading_toggle(app: DrCodeApp) -> None:
    """The automatic-unloading switch edits a draft copy and persists on
    Apply; the dialog's field copy includes it too."""
    from textual.widgets import Button, RadioButton

    from drcode.settings import ProjectSettingsStore
    from drcode.tui.task_settings_dialog import AgentRuntimeDialog

    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        app.action_open_agent_runtime()
        await pilot.pause()
        dialog = app.screen
        assert isinstance(dialog, AgentRuntimeDialog)

        # Default off; toggling updates only the draft.
        toggle = dialog.query_one("#ts-auto-unload", RadioButton)
        assert toggle.value is False
        assert app.settings.auto_context_unloading is False
        toggle.value = True
        await pilot.pause()
        assert app.settings.auto_context_unloading is False

        # Apply persists the flag; reopening shows it on.
        dialog.query_one("#ts-apply", Button).press()
        await pilot.pause()
        assert app.settings.auto_context_unloading is True
        assert ProjectSettingsStore(app.project_root).load() is not None
        assert (
            ProjectSettingsStore(app.project_root).load().auto_context_unloading is True
        )

        app.action_open_agent_runtime()
        await pilot.pause()
        dialog = app.screen
        assert isinstance(dialog, AgentRuntimeDialog)
        assert dialog.query_one("#ts-auto-unload", RadioButton).value is True


async def test_task_settings_dialog_todo_tail_toggle(app: DrCodeApp) -> None:
    """The todo-tail switch edits a draft copy and persists on Apply; the
    dialog's field copy includes it too."""
    from textual.widgets import Button, RadioButton

    from drcode.settings import ProjectSettingsStore
    from drcode.tui.task_settings_dialog import AgentRuntimeDialog

    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        app.action_open_agent_runtime()
        await pilot.pause()
        dialog = app.screen
        assert isinstance(dialog, AgentRuntimeDialog)

        # Default off; toggling updates only the draft.
        toggle = dialog.query_one("#ts-todo-tail", RadioButton)
        assert toggle.value is False
        assert app.settings.todo_tail is False
        toggle.value = True
        await pilot.pause()
        assert app.settings.todo_tail is False

        # Apply persists the flag; reopening shows it on.
        dialog.query_one("#ts-apply", Button).press()
        await pilot.pause()
        assert app.settings.todo_tail is True
        assert ProjectSettingsStore(app.project_root).load().todo_tail is True

        app.action_open_agent_runtime()
        await pilot.pause()
        dialog = app.screen
        assert isinstance(dialog, AgentRuntimeDialog)
        assert dialog.query_one("#ts-todo-tail", RadioButton).value is True


async def test_task_settings_dialog_web_fetch_host_lists_hidden(
    app: DrCodeApp,
) -> None:
    """Each host list belongs to its own mode: the allow list shows ONLY
    in allowlist mode, the block list ONLY in blacklist mode; `off` and
    `unrestricted` hide both (both host lists are dormant there — the
    saved values are kept, never rewritten)."""
    from textual.widgets import Select

    from drcode.settings import WebFetchMode
    from drcode.tui.task_settings_dialog import AgentRuntimeDialog

    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()

        def hidden_map(dialog: AgentRuntimeDialog) -> dict[str, bool]:
            allow_col = dialog.query_one("#ts-web-fetch-allow").parent
            assert allow_col is not None  # the input always sits in a ts-col
            return {
                "allow": "ts-hidden" in allow_col.classes,
                "block": (
                    "ts-hidden" in dialog.query_one("#ts-web-fetch-block-col").classes
                ),
            }

        # Per-mode visibility (fresh dialog per mode).
        for mode, allow_hidden, block_hidden in [
            (WebFetchMode.OFF, True, True),
            (WebFetchMode.ALLOWLIST, False, True),
            (WebFetchMode.ALL, True, False),
            (WebFetchMode.UNRESTRICTED, True, True),
        ]:
            app.settings.web_fetch_mode = mode
            app.action_open_agent_runtime()
            await pilot.pause()
            dialog = app.screen
            assert isinstance(dialog, AgentRuntimeDialog)
            assert hidden_map(dialog) == {
                "allow": allow_hidden,
                "block": block_hidden,
            }, f"mode={mode}"
            await pilot.press("escape")
            await pilot.pause()

        # Live switching in an open dialog.
        app.settings.web_fetch_mode = WebFetchMode.ALLOWLIST
        app.action_open_agent_runtime()
        await pilot.pause()
        dialog = app.screen
        assert isinstance(dialog, AgentRuntimeDialog)
        mode_select = dialog.query_one("#ts-web-fetch-mode", Select)
        for mode, allow_hidden, block_hidden in [
            (WebFetchMode.UNRESTRICTED, True, True),
            (WebFetchMode.ALL, True, False),
            (WebFetchMode.OFF, True, True),
            (WebFetchMode.ALLOWLIST, False, True),
        ]:
            mode_select.value = mode
            await pilot.pause()
            assert hidden_map(dialog) == {
                "allow": allow_hidden,
                "block": block_hidden,
            }, f"switched to {mode}"

        # Geometry: the block field sits in the mode row, to the RIGHT of
        # the "Research web fetch" select (mirroring the allow field's
        # placement in allowlist mode) — not full-width below it.
        mode_select.value = WebFetchMode.ALL
        await pilot.pause()
        block_col = dialog.query_one("#ts-web-fetch-block-col")
        mode_row = mode_select.parent
        assert mode_row is not None and mode_row.parent is not None
        assert block_col.parent is mode_row.parent, (
            "block col must share the mode row with the select"
        )
        assert (
            dialog.query_one("#ts-web-fetch-block-label").region.x
            > mode_select.region.x + mode_select.region.width - 1
        ), "block label must start right of the mode select"
        # In allowlist mode the allow field is visible (in the same row as
        # the select) and the block field is hidden — each list belongs to
        # its own mode.
        mode_select.value = WebFetchMode.ALLOWLIST
        await pilot.pause()
        allow_input = dialog.query_one("#ts-web-fetch-allow")
        assert allow_input.parent is not None
        assert allow_input.parent.parent is mode_row.parent
        assert "ts-hidden" in dialog.query_one("#ts-web-fetch-block-col").classes, (
            "block field must be hidden in allowlist mode"
        )
        await pilot.press("escape")
        await pilot.pause()


async def test_task_settings_dialog_local_network_allow_field(
    app: DrCodeApp,
) -> None:
    """`#ts-local-network-allow` is always visible (the setting also governs
    run_bash, so it ignores web_fetch_mode), pre-filled from the saved list,
    and an edit persists on Apply."""
    from textual.widgets import Button, Input

    from drcode.settings import ProjectSettingsStore, WebFetchMode
    from drcode.tui.task_settings_dialog import AgentRuntimeDialog

    def visible(dialog: AgentRuntimeDialog) -> bool:
        node = dialog.query_one("#ts-local-network-allow")
        while node is not dialog:
            if not node.display or "ts-hidden" in node.classes:
                return False
            assert node.parent is not None
            node = node.parent
        return True

    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        app.settings.local_network_allow = ["orb.local", "192.168.97.0/24"]

        for mode in WebFetchMode:
            app.settings.web_fetch_mode = mode
            app.action_open_agent_runtime()
            await pilot.pause()
            dialog = app.screen
            assert isinstance(dialog, AgentRuntimeDialog)
            field = dialog.query_one("#ts-local-network-allow", Input)
            assert visible(dialog), f"mode={mode}"
            assert field.placeholder == "orb.local, 192.168.97.0/24, 172.17.0.0/16"
            assert field.value == "orb.local, 192.168.97.0/24"
            await pilot.press("escape")
            await pilot.pause()

        app.action_open_agent_runtime()
        await pilot.pause()
        dialog = app.screen
        assert isinstance(dialog, AgentRuntimeDialog)
        field = dialog.query_one("#ts-local-network-allow", Input)
        field.value = "orb.local, 10.10.0.0/24"
        await pilot.pause()
        assert "changed" in field.classes
        dialog.query_one("#ts-apply", Button).press()
        await pilot.pause()
        assert ProjectSettingsStore(app.project_root).load().local_network_allow == [
            "orb.local",
            "10.10.0.0/24",
        ]


async def test_task_settings_dialog_label_click_toggles(app: DrCodeApp) -> None:
    """Clicking a toggle row's explanatory Label flips the RadioButton and
    runs the same draft handler as a click on the glyph (the rows are the
    shared ToggleRow; the label click POSTS RadioButton.Changed)."""
    from textual.widgets import Button, Label, RadioButton

    from drcode.settings import ProjectSettingsStore
    from drcode.tui.task_settings_dialog import AgentRuntimeDialog

    # A taller-than-default terminal: the runtime dialog is long, and the
    # agent-drafts row must be FULLY visible for the click (a partial row
    # keeps the click coordinates clipped).
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.press("escape")
        await pilot.pause()
        app.action_open_agent_runtime()
        await pilot.pause()
        dialog = app.screen
        assert isinstance(dialog, AgentRuntimeDialog)

        row = dialog.query_one("#ts-agent-drafts", RadioButton).parent
        assert row is not None
        label = row.query_one(Label)
        assert dialog.query_one("#ts-agent-drafts", RadioButton).value is False

        # The row sits far down the scrollable form — center it in the
        # scroll area (a partial row keeps the click coordinates clipped).
        body = dialog.query_one("#ts-body")
        body.scroll_to_center(label, animate=False)
        await pilot.pause()
        await pilot.pause()
        await pilot.click(label)
        await pilot.pause()
        assert dialog.query_one("#ts-agent-drafts", RadioButton).value is True
        # The draft-tracking handler ran (the label click posts Changed).
        assert dialog._draft.agent_creates_drafts is True
        assert app.settings.agent_creates_drafts is False  # still draft-only

        # Apply persists what the label click set.
        dialog.query_one("#ts-apply", Button).press()
        await pilot.pause()
        assert app.settings.agent_creates_drafts is True
        assert (
            ProjectSettingsStore(app.project_root).load().agent_creates_drafts is True
        )


async def test_task_settings_dialog_preset_and_custom(app: DrCodeApp) -> None:
    """Picking a preset rewrites the field widgets; the first manual
    change flips the radio row to "Custom". The preset also touches the
    runtime dialog's verification field — the draft carries it even
    though the widget lives in the other dialog."""
    from textual.widgets import RadioButton, Select

    from drcode.settings import GitPolicy, TaskIsolation, Verification
    from drcode.tui.task_settings_dialog import ProjectEnvironmentDialog

    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        app.action_open_project_environment()
        await pilot.pause()
        dialog = app.screen
        assert isinstance(dialog, ProjectEnvironmentDialog)

        # Defaults match no preset → "Custom" is selected.
        assert dialog.query_one("#ts-preset-custom", RadioButton).value

        # Pick "Local sandbox": every declared field updates in place
        # (verification has no widget HERE — check the draft).
        dialog.query_one("#ts-preset-local_sandbox", RadioButton).value = True
        await pilot.pause()
        assert dialog._draft.verification is Verification.TESTER  # pyright: ignore[reportAttributeAccessIssue]
        assert dialog.query_one("#ts-git-tester", Select).value is GitPolicy.LOCAL
        assert dialog.query_one("#ts-git-research", Select).value is GitPolicy.LOCAL
        assert dialog.query_one("#ts-isolation", Select).value is (
            TaskIsolation.WORKTREE
        )
        assert dialog.query_one("#ts-preset-custom", RadioButton).value is False
        # Fields the preset changed relative to the saved settings are
        # marked; the ones it left alone are not. (Verification has no
        # widget in this dialog — its draft change shows up in the
        # Agent-runtime dialog on its next open.)
        assert dialog.query_one("#ts-isolation", Select).has_class("changed")
        assert not dialog.query_one("#ts-retention", Select).has_class("changed")

        # A manual change away from the preset → "Custom" auto-selected.
        dialog.query_one("#ts-git-research", Select).value = GitPolicy.OFF
        await pilot.pause()
        assert dialog.query_one("#ts-preset-custom", RadioButton).value is True
        assert dialog.query_one("#ts-preset-local_sandbox", RadioButton).value is False


async def test_task_settings_dialog_hints_and_fix_button(app: DrCodeApp) -> None:
    """The hint panel re-renders on every draft change; a dormant hint
    carries a fix button that mutates the draft only when pressed."""
    from textual.widgets import Button, Select

    from drcode.settings import TaskIsolation
    from drcode.tui.task_settings_dialog import ProjectEnvironmentDialog

    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        # git_available=True: the fixed draft (worktree) is then clean.
        dialog = ProjectEnvironmentDialog(app.settings, git_available=True)
        app.push_screen(dialog)
        await pilot.pause()
        assert not dialog.query("#ts-hints .ts-hint")

        # parallel > 1 without isolation → dormant hint with a fix button.
        dialog.query_one("#ts-parallel", Select).value = 2
        await pilot.pause()
        rows = list(dialog.query("#ts-hints .ts-hint"))
        assert len(rows) == 1
        assert "dormant" in rows[0].classes
        assert "Parallel tasks" in str(rows[0].query_one(".ts-hint-text").render())
        fix_button = rows[0].query_one(".ts-fix", Button)
        fix_button.press()
        await pilot.pause()
        # The fix enabled the isolation (and the hint is gone).
        assert dialog.query_one("#ts-isolation", Select).value is (
            TaskIsolation.WORKTREE
        )
        assert not dialog.query("#ts-hints .ts-hint")


async def test_task_settings_dialog_conflict_without_git(app: DrCodeApp) -> None:
    """Worktree isolation without a git repository is a conflict hint
    (no fix button — resolving it is the user's call)."""
    from textual.widgets import Select

    from drcode.settings import TaskIsolation
    from drcode.tui.task_settings_dialog import ProjectEnvironmentDialog

    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        dialog = ProjectEnvironmentDialog(app.settings, git_available=False)
        app.push_screen(dialog)
        await pilot.pause()
        assert not dialog.query("#ts-hints .ts-hint")

        dialog.query_one("#ts-isolation", Select).value = TaskIsolation.WORKTREE
        await pilot.pause()
        rows = list(dialog.query("#ts-hints .ts-hint"))
        assert len(rows) == 1
        assert "conflict" in rows[0].classes
        assert not rows[0].query(".ts-fix")


async def test_task_settings_dialog_dormant_fields_dim_and_park(
    app: DrCodeApp,
) -> None:
    """Fields governed by task isolation are dimmed while isolation is
    off but stay editable: the parked value activates when isolation
    turns on (never silently rewritten)."""
    from textual.widgets import Select

    from drcode.settings import TaskIsolation, WorktreeRemoval
    from drcode.tui.task_settings_dialog import ProjectEnvironmentDialog

    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        dialog = ProjectEnvironmentDialog(app.settings, git_available=True)
        app.push_screen(dialog)
        await pilot.pause()
        removal_select = dialog.query_one("#ts-removal", Select)
        assert dialog.query_one("#ts-isolation", Select).value is TaskIsolation.OFF
        # Dormant: dimmed but editable.
        for selector in (
            "#ts-start-branch",
            "#ts-parallel",
            "#ts-testers",
            "#ts-removal",
        ):
            assert dialog.query_one(selector, Select).has_class("ts-dormant")
        removal_select.value = WorktreeRemoval.NEVER
        await pilot.pause()
        assert dialog._draft.worktree_removal is WorktreeRemoval.NEVER  # pyright: ignore[reportAttributeAccessIssue]
        # Turning isolation on un-dims the governed fields.
        dialog.query_one("#ts-isolation", Select).value = TaskIsolation.WORKTREE
        await pilot.pause()
        for selector in (
            "#ts-start-branch",
            "#ts-parallel",
            "#ts-testers",
            "#ts-removal",
        ):
            assert not dialog.query_one(selector, Select).has_class("ts-dormant")


async def test_task_settings_dialog_parallel_testers_select(app: DrCodeApp) -> None:
    """Parallel testers: options 1..3, changed marker, dormant hint with fix."""
    from textual.widgets import Select

    from drcode.settings import TaskIsolation
    from drcode.tui.task_settings_dialog import ProjectEnvironmentDialog

    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        dialog = ProjectEnvironmentDialog(app.settings, git_available=True)
        app.push_screen(dialog)
        await pilot.pause()
        select = dialog.query_one("#ts-testers", Select)
        assert select.value == 1
        assert not select.has_class("changed")
        select.value = 2
        await pilot.pause()
        assert dialog._draft.parallel_testers == 2  # pyright: ignore[reportAttributeAccessIssue]
        assert select.has_class("changed")
        rows = list(dialog.query("#ts-hints .ts-hint"))
        assert len(rows) == 1
        assert "dormant" in rows[0].classes
        assert "Parallel testers" in str(rows[0].query_one(".ts-hint-text").render())
        rows[0].query_one(".ts-fix").press()  # type: ignore[attr-defined]
        await pilot.pause()
        assert dialog.query_one("#ts-isolation", Select).value is (
            TaskIsolation.WORKTREE
        )
        assert not dialog.query("#ts-hints .ts-hint")


async def test_task_settings_dialog_rapid_dual_subagent_change(
    app: DrCodeApp,
) -> None:
    """Changing BOTH subagent selects back-to-back (both Changed events
    queued before either handler runs — fast user input under load) must
    not start the sync/event feedback loop: the programmatic writes in
    _refresh are prevented from posting messages, so both edits settle
    and no oscillation happens (the old bug flipped the values ~58 times
    in 2 s and toggled the `changed` border endlessly)."""
    from textual.widgets import Select

    from drcode.tui.task_settings_dialog import AgentRuntimeDialog

    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        dialog = AgentRuntimeDialog(app.settings, git_available=True)
        app.push_screen(dialog)
        await pilot.pause()
        coder = dialog.query_one("#ts-subagents-coder", Select)
        researcher = dialog.query_one("#ts-subagents-researcher", Select)
        assert coder.value == 0
        assert researcher.value == 0

        # Both changes land before either handler runs: no pause between
        # the two assignments.
        coder.value = 1
        researcher.value = 1
        for _ in range(5):
            await pilot.pause()
            snapshot = (coder.value, researcher.value)
            # No self-sustaining loop: the values are identical on every
            # drain of the message queue...
            assert snapshot == (1, 1)
            assert coder.has_class("changed")
            assert researcher.has_class("changed")
        # ...and both edits made it into the draft exactly once.
        assert dialog._draft.subagents_coder == 1  # pyright: ignore[reportAttributeAccessIssue]
        assert dialog._draft.subagents_researcher == 1  # pyright: ignore[reportAttributeAccessIssue]


async def test_task_settings_dialog_start_branch_survives_branch_load(
    project_root: Path,
) -> None:
    """Regression: reopening the dialog with a persisted
    isolation_start_branch must keep it. Textual 8.2.8's Select.set_options
    RESETS the selection to the first option ("auto" / "") and posts a
    Changed event with that reset value; the stale event used to arrive
    after _load_branches finished, pass the differs-from-draft guard and
    write "" into the draft — the dialog then showed "auto (HEAD branch)"
    and Apply wiped the saved value."""
    import subprocess

    from textual.widgets import Select

    from drcode.settings import ProjectSettings, ProjectSettingsStore
    from drcode.tui.app import DrCodeApp
    from drcode.tui.task_settings_dialog import ProjectEnvironmentDialog

    def _git(*args: str) -> None:
        subprocess.run(
            ["git", "-C", str(project_root), *args],
            check=True,
            capture_output=True,
        )

    _git("init", "-q", "-b", "main")
    _git("config", "user.email", "test@example.com")
    _git("config", "user.name", "Test")
    (project_root / "app.py").write_text("a\n")
    _git("add", "-A")
    _git("commit", "-qm", "base")
    # The value IS persisted correctly — the dialog clobbered only its draft.
    ProjectSettingsStore(project_root).save(
        ProjectSettings(isolation_start_branch="main")
    )

    app = DrCodeApp(project_root)
    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        app.action_open_project_environment()
        await pilot.pause()
        dialog = app.screen
        assert isinstance(dialog, ProjectEnvironmentDialog)
        select = dialog.query_one("#ts-start-branch", Select)
        assert select.value == "main"

        # Wait for the _load_branches worker (group "ts-branches") to fetch
        # the repository's branches and swap in the full option list...
        await wait_until(
            lambda: dialog._branches == ["main"],  # pyright: ignore[reportAttributeAccessIssue]
            pilot,
            what="start-branch options loaded",
        )
        assert [value for _, value in dialog._branch_options()] == ["", "main"]
        # ...then give any stale Select.Changed event its chance to deliver
        # (it used to land here and clobber the draft with "").
        await pilot.pause()
        await pilot.pause()
        assert select.value == "main"
        assert dialog._draft.isolation_start_branch == "main"  # pyright: ignore[reportAttributeAccessIssue]


async def test_task_settings_dialog_worktree_snapshot_field(
    app: DrCodeApp,
) -> None:
    """The dialog's Worktree snapshot select follows the same rules as the
    other isolation-governed fields: dimmed while isolation is off but
    editable, and the edit lands in the draft only."""
    from textual.widgets import Select

    from drcode.settings import TaskIsolation, WorktreeSnapshot
    from drcode.tui.task_settings_dialog import ProjectEnvironmentDialog

    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        dialog = ProjectEnvironmentDialog(app.settings, git_available=True)
        app.push_screen(dialog)
        await pilot.pause()
        assert dialog.query_one("#ts-snapshot", Select).has_class("ts-dormant")
        dialog.query_one("#ts-snapshot", Select).value = WorktreeSnapshot.NEVER
        await pilot.pause()
        assert dialog._draft.worktree_snapshot is WorktreeSnapshot.NEVER  # pyright: ignore[reportAttributeAccessIssue]
        dialog.query_one("#ts-isolation", Select).value = TaskIsolation.WORKTREE
        await pilot.pause()
        assert not dialog.query_one("#ts-snapshot", Select).has_class("ts-dormant")


async def test_workflow_preset_apply_semantics(app: DrCodeApp) -> None:
    """The workflow-preset applier (the machinery behind the Project
    environment dialog's preset select): applying a preset writes exactly
    the documented field combination into the project settings; the match
    flips to Custom when an individual setting changes."""
    from drcode.settings import (
        GitPolicy,
        ProjectSettingsStore,
        TaskIsolation,
        Verification,
        WorktreeRemoval,
    )
    from drcode.tui.command_providers import WORKFLOW_PRESETS, workflow_preset_for

    def apply_preset(label: str) -> None:
        """Apply one preset through the live dialog tail (a draft copy
        merged atomically by action_apply_task_settings)."""
        preset = next(p for p in WORKFLOW_PRESETS if p.label == label)
        draft = app.settings.model_copy(deep=True)
        preset.apply(draft)
        app.action_apply_task_settings(draft)

    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        # Default settings (tester+push, no isolation) match no preset.
        assert workflow_preset_for(app.settings) is None

        # Local sandbox: verification tester; both policies local;
        # isolation worktree; removal on_delete.
        apply_preset("Local sandbox")
        assert app.settings.verification is Verification.TESTER
        assert app.settings.git_policy.tester is GitPolicy.LOCAL
        assert app.settings.git_policy.research is GitPolicy.LOCAL
        assert app.settings.task_isolation is TaskIsolation.WORKTREE
        assert app.settings.worktree_removal is WorktreeRemoval.ON_DELETE
        assert workflow_preset_for(app.settings).label == "Local sandbox"  # pyright: ignore[reportOptionalMemberAccess]
        stored = ProjectSettingsStore(app.project_root).load()
        assert stored.git_policy.tester is GitPolicy.LOCAL

        # Team / PR flow: both policies push, isolation worktree — it
        # does NOT touch verification or worktree removal.
        apply_preset("Team / PR flow")
        assert app.settings.git_policy.tester is GitPolicy.PUSH
        assert app.settings.git_policy.research is GitPolicy.PUSH
        assert app.settings.task_isolation is TaskIsolation.WORKTREE
        assert app.settings.verification is Verification.TESTER  # untouched
        assert app.settings.worktree_removal is WorktreeRemoval.ON_DELETE  # kept
        assert workflow_preset_for(app.settings).label == "Team / PR flow"  # pyright: ignore[reportOptionalMemberAccess]

        # Minimal: no tester, both policies off.
        apply_preset("Minimal")
        assert app.settings.verification is Verification.NONE
        assert app.settings.git_policy.tester is GitPolicy.OFF
        assert app.settings.git_policy.research is GitPolicy.OFF
        assert workflow_preset_for(app.settings).label == "Minimal"  # pyright: ignore[reportOptionalMemberAccess]

        # Any manual change of an individual setting flips to Custom.
        app.settings.git_policy.research = GitPolicy.LOCAL
        assert workflow_preset_for(app.settings) is None


async def test_git_policy_tester_dormant_warning(
    project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """verification=none with a non-off tester git policy: the policy is
    persisted but dormant — the app warns at EVERY startup (like the
    dormant parallelism)."""
    from drcode.settings import ProjectSettingsStore, Verification

    store = ProjectSettingsStore(project_root)
    store.save(ProjectSettings(verification=Verification.NONE))
    app = DrCodeApp(project_root)
    toasts: list[str] = []
    monkeypatch.setattr(
        app, "notify", lambda message, **kw: toasts.append(str(message))
    )
    async with app.run_test() as pilot:
        await pilot.pause()
        assert any("dormant" in t or "no tester runs" in t for t in toasts), (
            "startup must warn that the tester's git policy is dormant"
        )


async def test_custom_role_model_dialog_prefills_and_saves(
    app: DrCodeApp, project_root: Path
) -> None:
    """The per-role "Custom…" dialog: pre-filled from the saved custom
    model; saving overwrites the entry and keeps the role's slot custom."""
    from textual.widgets import Input

    from drcode.providers import (
        CustomModelEntry,
        load_project_custom_models,
        set_project_custom_model,
    )
    from drcode.tui.setup_dialog import ModelSetup

    set_project_custom_model(
        project_root,
        AgentRole.COMPACTION,
        CustomModelEntry(
            model="old-m",
            base_url="http://old/v1",
            api_key="ok",
            max_context_tokens=32000,
        ),
    )
    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        app.action_custom_role_model(AgentRole.COMPACTION)
        await pilot.pause()
        dialog = app.screen
        assert isinstance(dialog, ModelSetupDialog)
        assert dialog.query_one("#sd-model", Input).value == "old-m"
        assert dialog.query_one("#sd-url", Input).value == "http://old/v1"
        assert dialog.query_one("#sd-key", Input).value == "ok"
        assert dialog.query_one("#sd-ctx", Input).value == "32000"
        # A fresh role starts with an empty form.
        app.action_custom_role_model(AgentRole.CODING)
        await pilot.pause()
        dialog = app.screen
        assert isinstance(dialog, ModelSetupDialog)
        assert dialog.query_one("#sd-model", Input).value == ""
        # Save (the callback is invoked directly — the probe is bypassed).
        dialog.dismiss(
            ModelSetup(
                model="new-m",
                base_url="http://new/v1",
                api_key="nk",
                max_context_tokens=64000,
                max_tokens=None,
            )
        )
        await pilot.pause()
    customs = load_project_custom_models(project_root)
    assert customs[AgentRole.CODING].model == "new-m"
    assert customs[AgentRole.CODING].max_context_tokens == 64000
    # Untouched by the coding edit: the compaction entry stays as it was —
    # custom models of different roles never mix.
    assert customs[AgentRole.COMPACTION].model == "old-m"
    assert customs[AgentRole.COMPACTION].max_context_tokens == 32000
    assert _project_json(project_root)["models"]["coding"] == "custom"


# -- copy on select -----------------------------------------------------------------


async def test_copy_on_select_matches_visual_selection(
    app: DrCodeApp, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mouse-selecting a code fragment inside a wrapped user prompt copies
    exactly that fragment: the selection offsets are content coordinates,
    so the extraction must not index them against display rows (padding
    and soft-wrapped rows above the selection would shift the fragment)."""
    long_prompt = (
        "The custom workflow layer has no hook for a post-verification step. "
        "The closest hook, `on_accepted`, is only reachable through the "
        "external-review gate:\n"
        "\n"
        "- `_run_accepted_hook` is called from exactly one place — inside "
        "`run_external_review` (`src/drcode/tui/pipeline.py:1749`);\n"
        "- the external review only starts when the script defines `on_review`.\n"
        "\n"
        'So a user who just wants "after the tester PASSED the task, run '
        '`uv tool install . --force`" must define a fake review gate:\n'
        "\n"
        "```python\n"
        "def on_review(task):\n"
        '    return {"verdict": "accept"}   # dummy, only to unlock on_accepted\n'
        "\n"
        "def on_accepted(task):\n"
        '    subprocess.run(["uv", "tool", "install", ".", "--force"], check=True)\n'
        "```\n"
    )
    task = app.manager.create("hook task", long_prompt)
    copied: list[str] = []
    monkeypatch.setattr(app, "_copy_with_fallback", copied.append)
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("escape")  # skip the first-start setup dialog
        await pilot.pause()
        assert app.viewed_id == task.id
        # The rendered user block (markdown): locate the display rows of the
        # code block the user would drag over (the fence markers are consumed
        # by the markdown render — only the highlighted code lines show).
        block = next(
            w
            for w in app.query_one("#chat-log").children
            if "def on_review(task):" in str(w.render())
        )
        first_row = last_row = None
        for y in range(block.size.height):
            line = block.render_line(y).text
            if "def on_review(task):" in line:
                first_row = y
            if "subprocess.run" in line:
                last_row = y
        assert first_row is not None and last_row is not None
        content = block.content_region
        await pilot.mouse_down(offset=(content.x, content.y + first_row))
        # Drag to just past the last code line (as a user selecting the whole
        # displayed fragment would).
        await pilot.mouse_up(offset=(content.x + 4, content.y + last_row))
        await pilot.pause()
        # The copied fragment is exactly the dragged display rows (content
        # coordinates): padding and wrapped rows above the selection must
        # not shift it. Derived from the rendered block, so the assertion
        # tracks the markdown wrapping at the test width; the markdown code
        # panel pads every row to the full width, and the mouse_up at x+4
        # crops the last row to 5 cells.
        rows = [block.render_line(y).text for y in range(first_row, last_row + 1)]
        expected = "\n".join(rows[:-1] + [rows[-1][:5]])
    assert copied == [expected]


async def test_copy_on_select_in_multi_line_inputs(
    app: DrCodeApp, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mouse-selecting text inside the multi-line inputs (NewTaskInput,
    ChatInput) copies it on mouse-up: the terminal has no own selection
    under mouse reporting and Cmd-C never reaches the app, so the widget
    itself must copy. A plain click without a drag selects nothing and
    must not copy or show the toast."""
    copied: list[str] = []
    monkeypatch.setattr(app, "_copy_with_fallback", copied.append)
    async with app.run_test() as pilot:
        await pilot.press("escape")  # skip the first-start setup dialog
        await pilot.pause()
        nt_input = app.query_one("#nt-input", TextArea)
        nt_input.text = "hello selectable world"
        await pilot.pause()
        region = nt_input.content_region

        # Plain click (down and up at the same spot): no selection —
        # nothing copied, no toast mounted (the toast is mounted on
        # demand on the active screen, never part of compose()).
        await pilot.mouse_down(offset=(region.x, region.y))
        await pilot.mouse_up(offset=(region.x, region.y))
        await pilot.pause()
        assert copied == []
        assert not app.query("#copy-toast")

        # Drag-select "hello": mouse_up posts a final MouseMove, which
        # extends the selection before the MouseUp finalizes it.
        await pilot.mouse_down(offset=(region.x, region.y))
        await pilot.mouse_up(offset=(region.x + 5, region.y))
        await pilot.pause()
        assert copied == ["hello"]
        toast = app.query_one("#copy-toast", Static)
        assert not toast.has_class("hidden")
        assert "✓ copied: hello" in str(toast.render())

        # Ctrl+C with a selection still works (binding → action_copy).
        copied.clear()
        nt_input.selection = Selection((0, 6), (0, 16))
        await pilot.press("ctrl+c")
        await pilot.pause()
        assert copied == ["selectable"]

        # Same behavior in the chat editor.
        copied.clear()
        await pilot.press("escape")  # cancel the new-task form
        await pilot.pause()
        chat_input = app.query_one("#chat-input", TextArea)
        chat_input.text = "chat draft text"
        await pilot.pause()
        region = chat_input.content_region
        await pilot.mouse_down(offset=(region.x, region.y))
        await pilot.mouse_up(offset=(region.x + 4, region.y))
        await pilot.pause()
        assert copied == ["chat"]


async def test_copy_on_select_stale_selection_does_not_crash(
    app: DrCodeApp, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A selection whose start line points past the widget's current content
    (the block re-rendered — streaming flush / resize — and the markdown
    re-wrapped to fewer lines) must not crash on TextSelected: upstream
    Selection.extract clamps only the end line, so the stale start index
    raises IndexError. The stale selection simply copies nothing."""
    copied: list[str] = []
    monkeypatch.setattr(app, "_copy_with_fallback", copied.append)
    app.manager.create("stale selection", "alpha\nbeta\ngamma")
    async with app.run_test() as pilot:
        await pilot.press("escape")  # skip the first-start setup dialog
        await pilot.pause()
        block = next(
            w for w in app.query_one("#chat-log").children if isinstance(w, UserBlock)
        )
        assert block.is_attached
        # Markdown folds the \n-joined lines into ONE paragraph line (no
        # wrapping at the test width); a selection captured when the block
        # still rendered 4 lines points at y=3 — past the current content.
        assert len(str(block._render()).splitlines()) == 1
        app.screen.selections[block] = ScreenSelection(Offset(0, 3), None)
        assert not app._selected_text()
        app.post_message(events.TextSelected())
        await pilot.pause()
    assert copied == []
