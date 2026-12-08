"""Regression (task #17e64711): the chat must not lose the task's brief
between the run consuming the pending input and its first persist.

The incident: a task queued in a previous session auto-started on launch;
the original brief (still in pending_input) was rendered once — and then a
view_task() re-render in the first seconds of the run wiped it: the prompt
was already popped from pending_input but not persisted into the transcript
yet (the first node boundary does that), so the re-render found neither
copy and the screen showed only the agent's live work. Re-opening the task
later (after the persist) showed the brief again — from the transcript.

The fix records the consumed-but-unpersisted prompt in app state
(_consumed_prompts); _render_task_history draws it until the transcript
picks it up (or it is re-queued / the run ends).
"""

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel

from drcode import agent_model
from drcode.models import TaskKind, TaskStatus
from drcode.task_manager import TaskManager
from drcode.task_mentions import POI_HEADING, WORKFLOW_HEADING
from drcode.transcript import all_user_prompts
from drcode.tui.app import DrCodeApp
from drcode.tui.chat_timeline import _split_injected_blocks
from tests.network_mocks import (
    ScriptedState,
    text_response,
    tool_response,
    wait_until,
)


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


async def test_reopen_during_consumption_window_keeps_prompt(
    project_root: Path,
    configured_env: None,
    scripted: ScriptedState,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task = TaskManager(project_root).create(
        "bug title", "исходное условие задачи", kind=TaskKind.BUG
    )
    app = DrCodeApp(project_root)
    # Hold the first model call, so the consumption happens but the prompt
    # is not persisted yet (the node boundary is what persists it).
    release = asyncio.Event()
    orig_stream = scripted.stream_fn

    async def gated_stream(
        messages: list[Any], info: AgentInfo
    ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        for m in messages:
            if hasattr(m, "parts"):
                for p in m.parts:
                    if "исходное условие" in str(getattr(p, "content", "")):
                        await release.wait()
        async for chunk in orig_stream(messages, info):
            yield chunk

    monkeypatch.setattr(
        scripted,
        "model",
        lambda: FunctionModel(scripted.fn, stream_function=gated_stream),
    )
    scripted.steps = [
        tool_response("read_file", {"path": "x.py"}),
        text_response("готово"),
    ]
    # Emulate the production loop: Textual's real app installs
    # asyncio.eager_task_factory, the pilot env does not.
    asyncio.get_running_loop().set_task_factory(asyncio.eager_task_factory)
    async with app.run_test() as pilot:
        task = app.manager.get(task.id)
        await wait_until(
            lambda: app.agent_running and not task.pending_input,
            pilot,
            what="brief consumed",
        )
        # The consumed prompt is not in the transcript yet.
        assert task.messages == []

        def chat_text() -> str:
            return "\n".join(
                str(w.render()) for w in app.query_one("#chat-log").children
            )

        assert "исходное условие" in chat_text()
        # User re-opens the task mid-window: the brief must survive.
        app.view_task(task.id)
        for _ in range(20):
            await pilot.pause()
            if not app._chat_batching:
                break
        assert "исходное условие" in chat_text()

        # Once the transcript has the prompt, the record stops rendering
        # (no duplicate) and the fresh re-render shows the single copy.
        release.set()
        await wait_until(lambda: bool(task.messages), pilot, what="prompt persisted")
        app.view_task(task.id)
        for _ in range(20):
            await pilot.pause()
            if not app._chat_batching:
                break
        assert "исходное условие" in chat_text()
        assert not app._consumed_prompts or task.id not in app._consumed_prompts
        hits = sum(
            1
            for w in app.query_one("#chat-log").children
            if "исходное условие" in str(w.render())
        )
        assert hits == 1


async def test_cancel_during_consumption_window_keeps_prompt(
    project_root: Path,
    configured_env: None,
    scripted: ScriptedState,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression (task #0c519559): Ctrl+X during the consumption window must
    not swallow the brief.

    The run has already popped the prompt from pending_input but has not
    persisted it into the transcript yet; cancel() clears pending_input and
    completes the task, and the cancelled run's own persist skips a
    no-longer-ACTIVE task. The flush into the transcript is what keeps the
    user's input visible in the chat history."""
    task = TaskManager(project_root).create(
        "bug title", "исходное условие задачи", kind=TaskKind.BUG
    )
    app = DrCodeApp(project_root)
    # Hold the first model call: consumption happens, the persist doesn't.
    release = asyncio.Event()
    orig_stream = scripted.stream_fn

    async def gated_stream(
        messages: list[Any], info: AgentInfo
    ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        for m in messages:
            if hasattr(m, "parts"):
                for p in m.parts:
                    if "исходное условие" in str(getattr(p, "content", "")):
                        await release.wait()
        async for chunk in orig_stream(messages, info):
            yield chunk

    monkeypatch.setattr(
        scripted,
        "model",
        lambda: FunctionModel(scripted.fn, stream_function=gated_stream),
    )
    scripted.steps = [text_response("готово")]
    asyncio.get_running_loop().set_task_factory(asyncio.eager_task_factory)
    async with app.run_test() as pilot:
        task = app.manager.get(task.id)
        await wait_until(
            lambda: app.agent_running and not task.pending_input,
            pilot,
            what="brief consumed",
        )
        assert task.messages == []

        app.action_cancel_task()
        await pilot.pause()

        assert task.status is TaskStatus.COMPLETED
        # The brief survived the cancel: it is in the transcript now.
        assert "исходное условие" in "\n".join(all_user_prompts(task.messages))
        # The in-flight record is consumed (no stale duplicate rendering).
        assert task.id not in app._consumed_prompts
        # Re-opening the cancelled task shows the brief from the transcript.
        app.view_task(task.id)
        for _ in range(20):
            await pilot.pause()
            if not app._chat_batching:
                break
        rendered = "\n".join(
            str(w.render()) for w in app.query_one("#chat-log").children
        )
        assert "исходное условие" in rendered
        assert "cancelled by the user" in rendered.lower()
    release.set()


async def test_poi_block_visible_immediately_after_consumption(
    project_root: Path,
    configured_env: None,
    scripted: ScriptedState,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression (#7e10def7): a prompt mentioning another task by id gets
    the "Points of interest" block appended at consumption — but the chat
    showed it only after a switch-away-and-back (the in-flight render drew
    the raw entry texts, and the delta re-render never re-drew the already
    mounted pending bubble). The block must appear on the FIRST re-render
    inside the consumption window, before the transcript persists."""
    tasks_dir = project_root / ".drcode" / "tasks"
    tasks_dir.mkdir(parents=True, exist_ok=True)
    (tasks_dir / "bbbb0002.json").write_text(
        json.dumps({"id": "bbbb0002", "title": "Other task", "status": "completed"})
    )
    task = TaskManager(project_root).create("t", "смотри #bbbb0002", kind=TaskKind.BUG)
    app = DrCodeApp(project_root)
    # Hold the first model call: consumption happens, the persist doesn't.
    release = asyncio.Event()
    orig_stream = scripted.stream_fn

    async def gated_stream(
        messages: list[Any], info: AgentInfo
    ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        for m in messages:
            if hasattr(m, "parts"):
                for p in m.parts:
                    if "смотри" in str(getattr(p, "content", "")):
                        await release.wait()
        async for chunk in orig_stream(messages, info):
            yield chunk

    monkeypatch.setattr(
        scripted,
        "model",
        lambda: FunctionModel(scripted.fn, stream_function=gated_stream),
    )
    scripted.steps = [text_response("готово")]
    asyncio.get_running_loop().set_task_factory(asyncio.eager_task_factory)
    async with app.run_test() as pilot:
        task = app.manager.get(task.id)
        await wait_until(
            lambda: app.agent_running and not task.pending_input,
            pilot,
            what="brief consumed",
        )
        assert task.messages == []  # consumption window: nothing persisted

        def chat_widgets() -> list[str]:
            return [str(w.render()) for w in app.query_one("#chat-log").children]

        # The block must show on the very next re-render — no task switch.
        app.view_task(task.id)
        for _ in range(20):
            await pilot.pause()
            if not app._chat_batching:
                break
        texts = chat_widgets()
        poi_idx = next(
            (i for i, t in enumerate(texts) if "points of interest" in t), None
        )
        assert poi_idx is not None, texts
        assert "bbbb0002" in texts[poi_idx]

        # After the persist the block comes from the transcript split —
        # still exactly one copy, no duplicate from the in-flight record.
        release.set()
        await wait_until(lambda: bool(task.messages), pilot, what="persisted")
        app.view_task(task.id)
        for _ in range(20):
            await pilot.pause()
            if not app._chat_batching:
                break
        texts = chat_widgets()
        assert sum(1 for t in texts if "points of interest" in t) == 1
        hits = sum(1 for t in texts if "смотри #bbbb0002" in t)
        assert hits == 1, texts
    release.set()


# -- render-time split of the injected blocks ---------------------------------


def test_split_injected_blocks_tail_order() -> None:
    """New-shape combined prompt (user text → workflow → POI): the user's
    text comes first, each block after it without its heading line."""
    combined = (
        "my brief\n\n"
        f"{WORKFLOW_HEADING}\n\nrun ruff first\n\n"
        f"{POI_HEADING}\n\nintro\n\n- #bbbb0002"
    )
    assert _split_injected_blocks(combined) == [
        ("user", "my brief"),
        ("workflow-note", "run ruff first"),
        ("poi-note", "intro\n\n- #bbbb0002"),
    ]


def test_split_injected_blocks_legacy_prefix_order() -> None:
    """Legacy persisted transcripts carry the blocks as a PREFIX (the
    pre-tail shape). The block bodies are free-form, so the user-text
    tail boundary is unrecoverable there — the text renders unchanged as
    ONE user block (exactly the pre-change behavior, no regression)."""
    combined = (
        f"{WORKFLOW_HEADING}\n\nrun ruff first\n\n"
        f"{POI_HEADING}\n\nintro\n\n- #bbbb0002\n\n"
        "my brief"
    )
    assert _split_injected_blocks(combined) == [("user", combined)]


def test_split_injected_blocks_passthrough() -> None:
    """No known heading → single unchanged user entry (every later user
    message, queued input, etc.)."""
    assert _split_injected_blocks("plain brief") == [("user", "plain brief")]
    assert _split_injected_blocks("# Not a known heading\nbody") == [
        ("user", "# Not a known heading\nbody")
    ]


async def test_persisted_combined_prompt_renders_separated_blocks(
    project_root: Path,
) -> None:
    """Re-render from the persisted transcript: the combined first prompt
    (the injections live inside the single user message — the persisted
    format is untouched) renders as the user block plus two separate,
    separator-styled blocks AFTER it."""
    from drcode.models import PendingInput, TaskStatus

    task = TaskManager(project_root).create("t", "ignored", kind=TaskKind.BUG)
    task.pending_input.clear()
    combined = (
        "my brief\n\n"
        f"{WORKFLOW_HEADING}\n\nrun ruff first\n\n"
        f"{POI_HEADING}\n\nintro\n\n- #bbbb0002"
    )
    task.messages = [
        {
            "kind": "request",
            "parts": [{"part_kind": "user-prompt", "content": combined}],
        }
    ]
    task.status = TaskStatus.COMPLETED
    TaskManager(project_root).storage.save(task)

    app = DrCodeApp(project_root)
    async with app.run_test() as pilot:
        app.view_task(task.id)
        for _ in range(20):
            await pilot.pause()
            if not app._chat_batching:
                break
        widgets = list(app.query_one("#chat-log").children)
        texts = [str(w.render()) for w in widgets]
        # The user block holds ONLY the user's own text.
        user_blocks = [t for t in texts if "my brief" in t]
        assert user_blocks, texts
        assert WORKFLOW_HEADING not in user_blocks[0]
        assert POI_HEADING not in user_blocks[0]
        # Each injected block renders as its own separated block.
        wf_idx = next(
            (i for i, t in enumerate(texts) if "project workflow instructions" in t),
            None,
        )
        poi_idx = next(
            (i for i, t in enumerate(texts) if "points of interest" in t), None
        )
        assert wf_idx is not None and poi_idx is not None
        assert wf_idx != poi_idx
        user_idx = texts.index(user_blocks[0])
        assert user_idx < wf_idx < poi_idx
        # The block bodies ride along (dimmed), the POI mention too.
        assert "run ruff first" in texts[wf_idx]
        assert "bbbb0002" in texts[poi_idx]
        # And a re-render (view switch) reproduces the same split.
        app.view_task(task.id)
        for _ in range(20):
            await pilot.pause()
            if not app._chat_batching:
                break
        texts2 = [str(w.render()) for w in app.query_one("#chat-log").children]
        assert texts2 == texts
    # The transcript was never rewritten: the combined text persists.
    assert all_user_prompts(task.messages) == [combined]
    assert task.pending_input == [] or all(
        isinstance(p, PendingInput) for p in task.pending_input
    )
