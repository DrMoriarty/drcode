"""Unit tests for the "Points of interest" task-mention pointers
(drcode.task_mentions + its injection seam in the agent run loop)."""

from __future__ import annotations

import json
from pathlib import Path

from drcode.task_mentions import (
    MAX_POI_FILES,
    MAX_POI_TASKS,
    POI_HEADING,
    build_points_of_interest,
    extract_mention_ids,
)


def _write_task(
    tasks_dir: Path,
    task_id: str,
    *,
    title: str = "Some task",
    status: str = "completed",
    edited_files: list[str] | None = None,
) -> None:
    tasks_dir.mkdir(parents=True, exist_ok=True)
    data = {
        "id": task_id,
        "title": title,
        "status": status,
        "edited_files": edited_files or [],
    }
    (tasks_dir / f"{task_id}.json").write_text(json.dumps(data))


class _StubEnv:
    """Duck-typed TaskEnvironment: .active / .branch(id) / .unmerged_ids."""

    def __init__(self, active: bool = True, unmerged: set[str] | None = None):
        self._active = active
        self._unmerged = unmerged or set()

    @property
    def active(self) -> bool:
        return self._active

    def branch(self, task_id: str) -> str:
        return f"drcode/{task_id}"

    def unmerged_ids(self, task_ids: list[str]) -> set[str]:
        return {i for i in task_ids if i in self._unmerged}


# -- extraction ---------------------------------------------------------------


def test_extract_mentions_basic_and_dedup() -> None:
    text = (
        "Similar to #b63d2ad8 — see also #B63D2AD8 (case-insensitive dup) "
        "and #0a1b2c3d."
    )
    assert extract_mention_ids([text]) == ["b63d2ad8", "0a1b2c3d"]


def test_extract_mentions_rejects_non_mentions() -> None:
    text = (
        "#aabbcc is a CSS color, #abcdef123 is too long, "
        "##69c8bd30 is a double-hash, plain words too. "
        "Only #1234abcd counts."
    )
    assert extract_mention_ids([text]) == ["1234abcd"]
    # An 8-digit CSS hex color is byte-identical to the id shape — the
    # shared regex (and the TUI links) cannot tell them apart, so it
    # matches too. Same behavior both sides, no false asymmetry.
    assert extract_mention_ids(["border: #AABBCCDD"]) == ["aabbccdd"]


def test_extract_mentions_excludes_own_id_and_spans_texts() -> None:
    texts = ["fix like in #aaaa0001", "also #aaaa0002 and #AAAA0001 again"]
    # Own id dropped (case-insensitively), dedup keeps first-occurrence order.
    assert extract_mention_ids(texts, exclude="aaaa0001") == ["aaaa0002"]


def test_extract_mentions_empty() -> None:
    assert extract_mention_ids(["no mentions here at all"]) == []
    assert extract_mention_ids([]) == []


# -- block building -----------------------------------------------------------


def _tasks_dir(tmp_path: Path) -> Path:
    return tmp_path / ".drcode" / "tasks"


def test_build_block_full_format(tmp_path: Path) -> None:
    tasks_dir = _tasks_dir(tmp_path)
    _write_task(
        tasks_dir,
        "b63d2ad8",
        title="Fix tokenizer crash",
        status="completed",
        edited_files=["src/drcode/tokenizer.py", "tests/test_tokenizer.py"],
    )
    block = build_points_of_interest(["b63d2ad8"], tasks_dir, _StubEnv(unmerged=set()))
    assert block is not None
    assert block.startswith(POI_HEADING)
    line = next(l for l in block.splitlines() if l.startswith("- #b63d2ad8"))
    assert '"Fix tokenizer crash"' in line
    assert "completed" in line
    assert "drcode/b63d2ad8" in line
    assert "no unmerged commits" in line
    assert "src/drcode/tokenizer.py" in line
    assert ".drcode/tasks/b63d2ad8.json" in line


def test_build_block_unmerged_and_nonfinal_statuses(tmp_path: Path) -> None:
    tasks_dir = _tasks_dir(tmp_path)
    _write_task(tasks_dir, "aaaa0001", status="completed")
    _write_task(tasks_dir, "bbbb0002", status="hold")
    _write_task(tasks_dir, "cccc0003", status="testing")
    block = build_points_of_interest(
        ["aaaa0001", "bbbb0002", "cccc0003"],
        tasks_dir,
        _StubEnv(unmerged={"aaaa0001"}),
    )
    assert block is not None
    lines = {l.split(" — ")[0]: l for l in block.splitlines() if l.startswith("- #")}
    assert "UNMERGED" in lines["- #aaaa0001"]
    assert "do NOT count on it" in lines["- #bbbb0002"]
    assert "tester verdict pending" in lines["- #cccc0003"]


def test_build_block_missing_metadata(tmp_path: Path) -> None:
    block = build_points_of_interest(["deadbeef"], _tasks_dir(tmp_path), _StubEnv())
    assert block is not None
    assert "task file not found" in block
    assert "drcode/deadbeef" in block


def test_build_block_cap_and_overflow_line(tmp_path: Path) -> None:
    tasks_dir = _tasks_dir(tmp_path)
    ids = [f"aaaa00{i:02d}" for i in range(7)]
    for task_id in ids:
        _write_task(tasks_dir, task_id, title=f"Task {task_id}")
    block = build_points_of_interest(ids, tasks_dir, _StubEnv())
    assert block is not None
    detail_lines = [l for l in block.splitlines() if l.startswith("- #aaaa00")]
    assert len(detail_lines) == MAX_POI_TASKS
    assert "(+2 more mentioned task(s) not shown" in block
    assert "search_task_history" in block


def test_build_block_files_capped(tmp_path: Path) -> None:
    tasks_dir = _tasks_dir(tmp_path)
    many = [f"f{i}.py" for i in range(MAX_POI_FILES + 3)]
    _write_task(tasks_dir, "aaaa0001", edited_files=many)
    block = build_points_of_interest(["aaaa0001"], tasks_dir, _StubEnv())
    assert block is not None
    assert f"f{MAX_POI_FILES - 1}.py" in block
    assert f"f{MAX_POI_FILES}.py" not in block


def test_build_block_env_inactive_omits_branch_clauses(tmp_path: Path) -> None:
    tasks_dir = _tasks_dir(tmp_path)
    _write_task(tasks_dir, "aaaa0001", status="completed")
    block = build_points_of_interest(
        ["aaaa0001"], tasks_dir, _StubEnv(active=False, unmerged={"aaaa0001"})
    )
    assert block is not None
    assert "drcode/aaaa0001" not in block
    assert "UNMERGED" not in block
    assert "completed" in block


def test_build_block_none_without_mentions(tmp_path: Path) -> None:
    # Empty mention list → NO block at all: zero regression on the prompt
    # prefix (the caller must not prepend anything).
    assert build_points_of_interest([], _tasks_dir(tmp_path), _StubEnv()) is None


# -- injection seam -----------------------------------------------------------


def _make_layer():
    from drcode.core.pipeline_agent_run import PipelineAgentRunLayer

    layer = PipelineAgentRunLayer.__new__(PipelineAgentRunLayer)
    layer.viewed_id = None
    layer._consumed_prompts = {}
    layer._pending_rendered = []
    return layer


def test_poi_intro_points_above() -> None:
    # The block now rides AFTER the user text — the intro must say so.
    from drcode.task_mentions import _POI_INTRO

    assert "above" in _POI_INTRO
    assert "below" not in _POI_INTRO


def test_consume_turn_input_appends_poi_tail(monkeypatch, tmp_path: Path) -> None:
    """The block is APPENDED to the first prompt (after the user text);
    with no block passed the prompt is byte-identical to the pre-feature
    shape."""
    import asyncio

    from drcode.models import PendingInput, Task

    task = Task(
        id="aaaa0001",
        title="t",
        pending_input=[PendingInput(text="#bbbb0002 please")],
    )
    layer = _make_layer()

    poi = POI_HEADING + "\n\nintro\n\n- #bbbb0002"
    turn = asyncio.run(layer._consume_turn_input(task, task.id, None, poi))
    assert turn is not None
    content, _consumed, _wf, poi_left = turn
    assert isinstance(content, str)
    assert content == "#bbbb0002 please\n\n" + poi
    assert content.endswith(poi)
    assert poi_left is None  # consumed with the first batch

    # Empty mention list → the block is absent entirely: the prompt text
    # carries no tail block.
    task2 = Task(
        id="aaaa0001",
        title="t",
        pending_input=[PendingInput(text="no mentions")],
    )
    layer2 = _make_layer()
    turn2 = asyncio.run(layer2._consume_turn_input(task2, task2.id, None, None))
    assert turn2 is not None
    content2, _c2, _wf2, poi2 = turn2
    assert content2 == "no mentions"
    assert poi2 is None


def test_consume_turn_input_tail_order_workflow_then_poi() -> None:
    """Both blocks ride AFTER the user text inside the SAME user message,
    preserving their relative order: user text → workflow instructions →
    Points of interest. Both die after the first batch."""
    import asyncio

    from drcode.models import PendingInput, Task
    from drcode.task_mentions import WORKFLOW_HEADING

    task = Task(
        id="aaaa0001",
        title="t",
        pending_input=[PendingInput(text="do the thing")],
    )
    layer = _make_layer()
    wf = "always run ruff"
    poi = POI_HEADING + "\n\nintro\n\n- #bbbb0002"
    turn = asyncio.run(layer._consume_turn_input(task, task.id, wf, poi))
    assert turn is not None
    content, _consumed, wf_left, poi_left = turn
    assert isinstance(content, str)
    assert content == (
        "do the thing\n\n"
        f"{WORKFLOW_HEADING}\n\n{wf}\n\n"
        f"{POI_HEADING}\n\nintro\n\n- #bbbb0002"
    )
    # First batch only: both injections are consumed with this batch.
    assert wf_left is None
    assert poi_left is None
    # The chat-display record keeps the combined text (render-time split
    # re-derives the blocks from the headings).
    assert layer._consumed_prompts["aaaa0001"][0] == content
