"""Crash-safety matrix: no persistent drcode store file may crash its
consumer with an unhandled exception (the #aeec08db precedent — a naive
`created_at` in a principle file passed pydantic validation and killed the
TUI startup on `principles.py:131`).

One deliverable, one matrix: store × damage class. Damage classes:

- broken JSON (decode error);
- valid JSON with a non-dict root (list / string / number / null);
- ValidationError (missing field, wrong-typed field, value outside its
  enum, invalid ISO date);
- schema-valid but invariant-breaking (naive datetime next to an aware
  one on any date sort, duplicate ids, negative/huge queue_seq stamps,
  a date from the future);
- file shell — empty file, a file-named directory, no read permission
  (OSError), file vanished between the glob and the read, binary content
  (UnicodeDecodeError);
- main/sidecar desync (principles and the transcript sidecars) — sidecar
  without main, status outside enum, wrong-format updated_at;
- caches/indexes and configs — regression grid (already fail-open, must
  stay that way).

Contract under test: a corrupted or invariant-breaking file is isolated
(`.json.bak` / skipped / normalized at load) and the work continues;
valid neighbour files stay readable. Every fixture writes into tmp
directories only — the real `~/.config/drcode/` is never touched (the
conftest sandbox redirects it anyway; stores here get explicit paths).

The crash-class tests were RED on main before the fix; the regression
grid was green and stays green.
"""

from __future__ import annotations

import json
import os
import stat as statmod
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pydantic_ai.usage import RunUsage

from drcode.config import Config
from drcode.goals import GoalStore
from drcode.mcp.client_config import McpServersStore
from drcode.notifications import Notifier
from drcode.principles import PrincipleStore
from drcode.providers import AgentRole, UserModelsStore
from drcode.settings import ProjectSettings, ProjectSettingsStore
from drcode.stats import StatsStore
from drcode.task_manager import TaskManager
from drcode.task_search import load_archive
from drcode.usage_store import UsageStore

# An aware and a naive ISO stamp: the mixed pair is the #aeec08db crash.
AWARE_ISO = "2025-03-10T12:00:00+00:00"
NAIVE_ISO = "2024-07-01T08:30:00"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _write_json(path: Path, payload: object) -> Path:
    return _write(path, json.dumps(payload))


def _write_binary(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x00\xff\xfebinary\xff\x00")
    return path


def _assert_backed_up(path: Path) -> None:
    assert path.with_suffix(".json.bak").exists(), f"{path.name} not isolated"


def _principle_payload(
    *,
    id_: str = "p1",
    created_at: str = AWARE_ISO,
    updated_at: str = AWARE_ISO,
    **over: object,
) -> dict[str, object]:
    data: dict[str, object] = {
        "id": id_,
        "title": "Rule",
        "body": "",
        "status": "accepted",
        "created_at": created_at,
        "updated_at": updated_at,
    }
    data.update(over)
    return data


def _goal_payload(
    *,
    id_: str = "g1",
    created_at: str = AWARE_ISO,
    updated_at: str = AWARE_ISO,
    **over: object,
) -> dict[str, object]:
    data: dict[str, object] = {
        "id": id_,
        "title": "Goal",
        "description": "",
        "notes": "",
        "type": "idea",
        "status": "active",
        "parent_id": None,
        "order": None,
        "created_at": created_at,
        "updated_at": updated_at,
    }
    data.update(over)
    return data


def _task_payload(
    *,
    id_: str = "t1",
    created_at: str = AWARE_ISO,
    updated_at: str = AWARE_ISO,
    **over: object,
) -> dict[str, object]:
    data: dict[str, object] = {
        "id": id_,
        "title": "Task",
        "status": "queued",
        "kind": "feature",
        "created_at": created_at,
        "updated_at": updated_at,
    }
    data.update(over)
    return data


def _future_iso() -> str:
    return (datetime.now(UTC) + timedelta(days=3650)).isoformat()


IS_ROOT = os.geteuid() == 0 if hasattr(os, "geteuid") else False


def _make_unreadable(path: Path) -> None:
    path.chmod(0)


def _restore_permissions(path: Path) -> None:
    path.chmod(statmod.S_IRUSR | statmod.S_IWUSR)


# ---------------------------------------------------------------------------
# PrincipleStore  (.drcode/architecture/<id>.json + <id>.state.json)
# ---------------------------------------------------------------------------


def principles_dir(root: Path) -> Path:
    return root / ".drcode" / "architecture"


class TestPrincipleStoreCrashSafety:
    @pytest.mark.parametrize(
        "raw",
        [
            "{not json at all",
            "",  # empty file
            "[1, 2, 3]",  # list root
            '"a string"',  # string root
            "42",  # number root
            "null",  # null root
        ],
        ids=[
            "broken-json",
            "empty",
            "list-root",
            "string-root",
            "number-root",
            "null-root",
        ],
    )
    def test_unparsable_or_non_dict_root_is_isolated(self, tmp_path, raw):
        path = _write(principles_dir(tmp_path) / "bad.json", raw)
        store = PrincipleStore(tmp_path)
        assert store.principles == {}
        _assert_backed_up(path)

    @pytest.mark.parametrize(
        "over",
        [
            {"title": None},  # wrong-typed field
            {"status": "bogus-status"},  # value outside the enum
            {"created_at": "not-a-date"},  # invalid ISO date
            {"created_at": [1, 2]},  # wrong-typed date
        ],
        ids=["wrong-type", "bad-enum", "invalid-iso", "int-date"],
    )
    def test_validation_error_is_isolated(self, tmp_path, over):
        path = _write_json(
            principles_dir(tmp_path) / "bad.json", _principle_payload(**over)
        )
        store = PrincipleStore(tmp_path)
        assert store.principles == {}
        _assert_backed_up(path)

    def test_missing_required_field_is_isolated(self, tmp_path):
        path = _write_json(
            principles_dir(tmp_path) / "bad.json", {"id": "bad", "body": "x"}
        )
        store = PrincipleStore(tmp_path)
        assert store.principles == {}
        _assert_backed_up(path)

    def test_mixed_naive_and_aware_created_at_loads(self, tmp_path):
        # The #aeec08db crash: naive created_at in one file, aware in
        # another — the load_all sort raised TypeError.
        _write_json(
            principles_dir(tmp_path) / "a.json",
            _principle_payload(id_="a", created_at=NAIVE_ISO, updated_at=NAIVE_ISO),
        )
        _write_json(principles_dir(tmp_path) / "b.json", _principle_payload(id_="b"))
        store = PrincipleStore(tmp_path)
        assert sorted(store.principles) == ["a", "b"]
        # Everything the store holds is aware now — comparable with now.
        now = datetime.now(UTC)
        for principle in store.principles.values():
            assert principle.created_at.tzinfo is not None
            assert principle.updated_at.tzinfo is not None
            assert (now - principle.created_at).total_seconds() > 0

    def test_naive_file_plus_in_memory_aware_listing(self, tmp_path):
        # The incident reproduction named by the task: a naive created_at
        # in the file plus one aware principle created in memory —
        # listing() sorted them and died.
        _write_json(
            principles_dir(tmp_path) / "n.json",
            _principle_payload(id_="n", created_at=NAIVE_ISO, updated_at=NAIVE_ISO),
        )
        store = PrincipleStore(tmp_path)
        store.create("Fresh rule")  # aware _now() stamp in memory
        listed = store.listing()
        assert len(listed) == 2
        assert listed[0].created_at <= listed[-1].created_at

    def test_binary_content_is_isolated(self, tmp_path):
        path = _write_binary(principles_dir(tmp_path) / "bin.json")
        store = PrincipleStore(tmp_path)
        assert store.principles == {}
        _assert_backed_up(path)

    def test_directory_named_json_is_skipped(self, tmp_path):
        (principles_dir(tmp_path) / "dir.json").mkdir(parents=True)
        store = PrincipleStore(tmp_path)
        assert store.principles == {}

    def test_unreadable_file_is_skipped(self, tmp_path):
        if IS_ROOT:
            pytest.skip("root ignores file permissions")
        path = _write_json(
            principles_dir(tmp_path) / "locked.json", _principle_payload(id_="l")
        )
        _make_unreadable(path)
        try:
            store = PrincipleStore(tmp_path)
            assert store.principles == {}
        finally:
            _restore_permissions(path)

    def test_file_vanished_between_glob_and_read(self, tmp_path):
        # A dangling symlink: glob lists it, read_text fails with
        # FileNotFoundError — the load contract skips it silently.
        target = tmp_path / "gone-target.json"
        link = principles_dir(tmp_path) / "ghost.json"
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(target)
        store = PrincipleStore(tmp_path)
        assert store.principles == {}

    def test_duplicate_ids_do_not_crash(self, tmp_path):
        _write_json(
            principles_dir(tmp_path) / "one.json", _principle_payload(id_="same")
        )
        _write_json(
            principles_dir(tmp_path) / "two.json",
            _principle_payload(id_="same", title="Other"),
        )
        store = PrincipleStore(tmp_path)
        assert "same" in store.principles

    def test_future_date_is_kept_not_repaired(self, tmp_path):
        _write_json(
            principles_dir(tmp_path) / "f.json",
            _principle_payload(id_="f", created_at=_future_iso()),
        )
        store = PrincipleStore(tmp_path)
        assert store.get("f").created_at > datetime.now(UTC)

    def test_valid_neighbours_survive_a_broken_file(self, tmp_path):
        good = _write_json(
            principles_dir(tmp_path) / "good.json", _principle_payload(id_="good")
        )
        _write(principles_dir(tmp_path) / "bad.json", "{oops")
        store = PrincipleStore(tmp_path)
        assert "good" in store.principles
        assert good.exists()  # untouched

    # -- sidecar desync ------------------------------------------------------

    def test_sidecar_status_outside_enum_is_ignored(self, tmp_path):
        _write_json(principles_dir(tmp_path) / "p.json", _principle_payload(id_="p"))
        _write_json(
            principles_dir(tmp_path) / "p.state.json",
            {"status": "bogus", "updated_at": AWARE_ISO},
        )
        store = PrincipleStore(tmp_path)
        assert store.get("p").status.value == "accepted"

    def test_sidecar_updated_at_wrong_format_is_ignored(self, tmp_path):
        _write_json(principles_dir(tmp_path) / "p.json", _principle_payload(id_="p"))
        _write_json(
            principles_dir(tmp_path) / "p.state.json",
            {"status": "accepted", "updated_at": "15/03/2025"},
        )
        store = PrincipleStore(tmp_path)
        assert store.get("p").updated_at.tzinfo is not None

    def test_sidecar_naive_updated_at_is_normalized(self, tmp_path):
        _write_json(principles_dir(tmp_path) / "p.json", _principle_payload(id_="p"))
        _write_json(
            principles_dir(tmp_path) / "p.state.json",
            {"status": "under_review", "updated_at": NAIVE_ISO},
        )
        store = PrincipleStore(tmp_path)
        principle = store.get("p")
        assert principle.updated_at.tzinfo is not None
        assert principle.status.value == "under_review"

    def test_sidecar_binary_content_is_ignored(self, tmp_path):
        _write_json(principles_dir(tmp_path) / "p.json", _principle_payload(id_="p"))
        _write_binary(principles_dir(tmp_path) / "p.state.json")
        store = PrincipleStore(tmp_path)
        assert "p" in store.principles

    def test_sidecar_without_main_file_is_ignored(self, tmp_path):
        _write_json(
            principles_dir(tmp_path) / "orphan.state.json",
            {"status": "accepted", "updated_at": AWARE_ISO},
        )
        store = PrincipleStore(tmp_path)
        assert store.principles == {}


# ---------------------------------------------------------------------------
# GoalStore  (.drcode/goals/<id>.json + <id>.state.json)
# ---------------------------------------------------------------------------


def goals_dir(root: Path) -> Path:
    return root / ".drcode" / "goals"


class TestGoalStoreCrashSafety:
    @pytest.mark.parametrize(
        "raw",
        [
            "{broken",
            "",
            "[]",
            "5",
            "null",
        ],
        ids=["broken-json", "empty", "list-root", "number-root", "null-root"],
    )
    def test_unparsable_or_non_dict_root_is_isolated(self, tmp_path, raw):
        path = _write(goals_dir(tmp_path) / "bad.json", raw)
        store = GoalStore(tmp_path)
        assert store.goals == {}
        _assert_backed_up(path)

    @pytest.mark.parametrize(
        "over",
        [
            {"title": None},
            {"status": "no-such-status"},
            {"type": "no-such-type"},
            {"created_at": "01.02.2024"},
        ],
        ids=["wrong-type", "bad-status", "bad-type", "invalid-iso"],
    )
    def test_validation_error_is_isolated(self, tmp_path, over):
        path = _write_json(goals_dir(tmp_path) / "bad.json", _goal_payload(**over))
        store = GoalStore(tmp_path)
        assert store.goals == {}
        _assert_backed_up(path)

    def test_mixed_naive_and_aware_created_at_loads(self, tmp_path):
        # goals.py:134 sorts by created_at on load — the same #aeec08db
        # crash class as the principles.
        _write_json(
            goals_dir(tmp_path) / "a.json",
            _goal_payload(id_="a", created_at=NAIVE_ISO, updated_at=NAIVE_ISO),
        )
        _write_json(goals_dir(tmp_path) / "b.json", _goal_payload(id_="b"))
        store = GoalStore(tmp_path)
        assert sorted(store.goals) == ["a", "b"]
        for goal in store.goals.values():
            assert goal.created_at.tzinfo is not None

    def test_naive_created_at_with_in_memory_aware_order_key(self, tmp_path):
        _write_json(
            goals_dir(tmp_path) / "a.json",
            _goal_payload(
                id_="a", created_at=NAIVE_ISO, updated_at=NAIVE_ISO, order=None
            ),
        )
        store = GoalStore(tmp_path)
        store.create("Fresh goal")  # aware stamp + an explicit order stamp
        ordered = store.top_level()
        assert len(ordered) == 2
        assert ordered[-1].id == "a"  # legacy unordered goal trails

    def test_binary_content_is_isolated(self, tmp_path):
        path = _write_binary(goals_dir(tmp_path) / "bin.json")
        store = GoalStore(tmp_path)
        assert store.goals == {}
        _assert_backed_up(path)

    def test_directory_named_json_is_skipped(self, tmp_path):
        (goals_dir(tmp_path) / "dir.json").mkdir(parents=True)
        store = GoalStore(tmp_path)
        assert store.goals == {}

    def test_unreadable_file_is_skipped(self, tmp_path):
        if IS_ROOT:
            pytest.skip("root ignores file permissions")
        path = _write_json(goals_dir(tmp_path) / "locked.json", _goal_payload())
        _make_unreadable(path)
        try:
            store = GoalStore(tmp_path)
            assert store.goals == {}
        finally:
            _restore_permissions(path)

    def test_file_vanished_between_glob_and_read(self, tmp_path):
        link = goals_dir(tmp_path) / "ghost.json"
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(tmp_path / "absent.json")
        store = GoalStore(tmp_path)
        assert store.goals == {}

    def test_duplicate_ids_do_not_crash(self, tmp_path):
        _write_json(goals_dir(tmp_path) / "one.json", _goal_payload(id_="same"))
        _write_json(
            goals_dir(tmp_path) / "two.json", _goal_payload(id_="same", title="Other")
        )
        store = GoalStore(tmp_path)
        assert "same" in store.goals

    def test_sidecar_naive_updated_at_is_normalized(self, tmp_path):
        _write_json(goals_dir(tmp_path) / "g.json", _goal_payload(id_="g"))
        _write_json(
            goals_dir(tmp_path) / "g.state.json",
            {"status": "done", "updated_at": NAIVE_ISO},
        )
        store = GoalStore(tmp_path)
        goal = store.get("g")
        assert goal.updated_at.tzinfo is not None
        assert goal.status.value == "done"

    def test_sidecar_binary_content_is_ignored(self, tmp_path):
        _write_json(goals_dir(tmp_path) / "g.json", _goal_payload(id_="g"))
        _write_binary(goals_dir(tmp_path) / "g.state.json")
        store = GoalStore(tmp_path)
        assert "g" in store.goals

    def test_future_date_is_kept_not_repaired(self, tmp_path):
        _write_json(
            goals_dir(tmp_path) / "f.json",
            _goal_payload(id_="f", created_at=_future_iso()),
        )
        store = GoalStore(tmp_path)
        assert store.get("f").created_at > datetime.now(UTC)

    def test_valid_neighbours_survive_a_broken_file(self, tmp_path):
        good = _write_json(goals_dir(tmp_path) / "good.json", _goal_payload(id_="good"))
        _write(goals_dir(tmp_path) / "bad.json", "nope{")
        store = GoalStore(tmp_path)
        assert "good" in store.goals
        assert good.exists()


# ---------------------------------------------------------------------------
# Storage / TaskManager  (.drcode/tasks/<id>.json + <id>.transcript.json)
# ---------------------------------------------------------------------------


def tasks_dir(root: Path) -> Path:
    return root / ".drcode" / "tasks"


class TestTaskStorageCrashSafety:
    @pytest.mark.parametrize(
        "raw",
        [
            "{broken",
            "",
            '"just a string"',
            "7",
            "null",
        ],
        ids=["broken-json", "empty", "string-root", "number-root", "null-root"],
    )
    def test_unparsable_or_non_dict_root_is_isolated(self, tmp_path, raw):
        path = _write(tasks_dir(tmp_path) / "bad.json", raw)
        manager = TaskManager(tmp_path)
        assert manager.tasks == {}
        _assert_backed_up(path)

    @pytest.mark.parametrize(
        "over",
        [
            {"title": None},  # wrong-typed field
            {"status": "no-such-status"},  # enum violation
            {"created_at": "31.12.2025"},  # invalid ISO date
            {"queue_seq": "many"},  # wrong-typed stamp
        ],
        ids=["wrong-type", "bad-enum", "invalid-iso", "bad-queue-seq"],
    )
    def test_validation_error_is_isolated(self, tmp_path, over):
        path = _write_json(tasks_dir(tmp_path) / "bad.json", _task_payload(**over))
        manager = TaskManager(tmp_path)
        assert manager.tasks == {}
        _assert_backed_up(path)

    def test_missing_required_field_is_isolated(self, tmp_path):
        path = _write_json(tasks_dir(tmp_path) / "bad.json", {"id": "bad"})
        manager = TaskManager(tmp_path)
        assert manager.tasks == {}
        _assert_backed_up(path)

    def test_mixed_naive_and_aware_created_at_loads(self, tmp_path):
        # storage.load_all sorts by created_at; task_manager re-sorts —
        # both crashed on a naive/aware mix before the fix.
        _write_json(
            tasks_dir(tmp_path) / "a.json",
            _task_payload(id_="a", created_at=NAIVE_ISO, updated_at=NAIVE_ISO),
        )
        _write_json(tasks_dir(tmp_path) / "b.json", _task_payload(id_="b"))
        manager = TaskManager(tmp_path)
        assert sorted(manager.tasks) == ["a", "b"]
        now = datetime.now(UTC)
        for task in manager.tasks.values():
            assert task.created_at.tzinfo is not None
            assert (now - task.created_at).total_seconds() > 0

    def test_naive_status_changed_at_on_active_task_loads(self, tmp_path):
        # The startup demotion computes now - status_changed_at: a naive
        # stamp in the file crashed TaskManager(project_root) itself.
        _write_json(
            tasks_dir(tmp_path) / "a.json",
            _task_payload(
                id_="a",
                status="active",
                created_at=NAIVE_ISO,
                updated_at=NAIVE_ISO,
                status_changed_at=NAIVE_ISO,
            ),
        )
        manager = TaskManager(tmp_path)
        task = manager.tasks["a"]
        assert task.status_changed_at is not None
        assert task.status_changed_at.tzinfo is not None
        # Demoted to queued, as the stale-ACTIVE rule demands.
        assert task.status.value == "queued"

    def test_naive_completed_at_survives_retention_comparison(self, tmp_path):
        # The retention cleanup compares completed_at with a cutoff.
        _write_json(
            tasks_dir(tmp_path) / "old.json",
            _task_payload(
                id_="old",
                status="completed",
                created_at=NAIVE_ISO,
                updated_at=NAIVE_ISO,
                completed_at=NAIVE_ISO,
            ),
        )
        manager = TaskManager(tmp_path)
        assert "old" in manager.tasks

    def test_binary_metadata_is_isolated(self, tmp_path):
        path = _write_binary(tasks_dir(tmp_path) / "bin.json")
        manager = TaskManager(tmp_path)
        assert manager.tasks == {}
        _assert_backed_up(path)

    def test_binary_sidecar_degrades_to_empty_transcripts(self, tmp_path):
        _write_json(tasks_dir(tmp_path) / "t.json", _task_payload(id_="t"))
        _write_binary(tasks_dir(tmp_path) / "t.transcript.json")
        manager = TaskManager(tmp_path)
        assert manager.tasks["t"].messages == []

    def test_sidecar_without_main_is_ignored(self, tmp_path):
        _write_json(
            tasks_dir(tmp_path) / "orphan.transcript.json",
            {"messages": [], "tester_messages": [], "resolver_messages": []},
        )
        manager = TaskManager(tmp_path)
        assert manager.tasks == {}

    def test_sidecar_non_list_values_degrade_to_empty(self, tmp_path):
        _write_json(tasks_dir(tmp_path) / "t.json", _task_payload(id_="t"))
        _write_json(
            tasks_dir(tmp_path) / "t.transcript.json",
            {"messages": "not a list", "tester_messages": {"x": 1}},
        )
        manager = TaskManager(tmp_path)
        task = manager.tasks["t"]
        assert task.messages == []
        assert task.tester_messages == []

    def test_directory_named_json_is_skipped(self, tmp_path):
        (tasks_dir(tmp_path) / "dir.json").mkdir(parents=True)
        manager = TaskManager(tmp_path)
        assert manager.tasks == {}

    def test_unreadable_file_is_skipped(self, tmp_path):
        if IS_ROOT:
            pytest.skip("root ignores file permissions")
        path = _write_json(tasks_dir(tmp_path) / "locked.json", _task_payload())
        _make_unreadable(path)
        try:
            manager = TaskManager(tmp_path)
            assert manager.tasks == {}
        finally:
            _restore_permissions(path)

    def test_file_vanished_between_glob_and_read(self, tmp_path):
        link = tasks_dir(tmp_path) / "ghost.json"
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(tmp_path / "absent.json")
        manager = TaskManager(tmp_path)
        assert manager.tasks == {}

    def test_anomalous_queue_seq_stamps_do_not_crash(self, tmp_path):
        _write_json(
            tasks_dir(tmp_path) / "a.json", _task_payload(id_="a", queue_seq=-50)
        )
        _write_json(
            tasks_dir(tmp_path) / "b.json", _task_payload(id_="b", queue_seq=10**15)
        )
        manager = TaskManager(tmp_path)
        assert len(manager.tasks) == 2

    def test_duplicate_ids_do_not_crash(self, tmp_path):
        _write_json(tasks_dir(tmp_path) / "one.json", _task_payload(id_="same"))
        _write_json(
            tasks_dir(tmp_path) / "two.json", _task_payload(id_="same", title="Other")
        )
        manager = TaskManager(tmp_path)
        assert "same" in manager.tasks

    def test_future_dates_are_kept_not_repaired(self, tmp_path):
        future = _future_iso()
        _write_json(
            tasks_dir(tmp_path) / "f.json", _task_payload(id_="f", created_at=future)
        )
        manager = TaskManager(tmp_path)
        assert manager.tasks["f"].created_at > datetime.now(UTC)

    def test_naive_event_and_pending_input_stamps_are_normalized(self, tmp_path):
        _write_json(
            tasks_dir(tmp_path) / "t.json",
            _task_payload(
                id_="t",
                events=[{"at": NAIVE_ISO, "kind": "system", "text": "boom"}],
                pending_input=[{"text": "hi", "at": NAIVE_ISO}],
            ),
        )
        manager = TaskManager(tmp_path)
        task = manager.tasks["t"]
        assert task.events[0].at.tzinfo is not None
        assert task.pending_input[0].at.tzinfo is not None

    def test_valid_neighbours_survive_a_broken_file(self, tmp_path):
        good = _write_json(tasks_dir(tmp_path) / "good.json", _task_payload(id_="good"))
        _write(tasks_dir(tmp_path) / "bad.json", "]not json[")
        manager = TaskManager(tmp_path)
        assert "good" in manager.tasks
        assert good.exists()


# ---------------------------------------------------------------------------
# caches / indexes
# ---------------------------------------------------------------------------


class TestStatsStoreCrashSafety:
    def _path(self, root: Path) -> Path:
        return root / ".drcode" / "stats.json"

    @pytest.mark.parametrize(
        "raw",
        [
            "{broken",
            "",  # empty file
            "[1, 2]",  # list root
            "null",  # null root
        ],
        ids=["broken-json", "empty", "list-root", "null-root"],
    )
    def test_corrupted_file_starts_fresh_and_is_backed_up(self, tmp_path, raw):
        path = _write(self._path(tmp_path), raw)
        store = StatsStore(tmp_path)
        store.record_created()  # the store keeps working
        assert store.snapshot(days=1)[0][1].created == 1
        _assert_backed_up(path)

    def test_binary_content_degrades_to_empty_store(self, tmp_path):
        # Unreadable bytes: skipped (the file is left for the user), the
        # store starts fresh and keeps working.
        _write_binary(self._path(tmp_path))
        store = StatsStore(tmp_path)
        store.record_created()
        assert store.snapshot(days=1)[0][1].created == 1

    def test_bad_day_entry_degrades(self, tmp_path):
        _write_json(
            self._path(tmp_path),
            {"days": {"2025-01-01": {"created": "not-a-number"}}},
        )
        store = StatsStore(tmp_path)
        store.record_created()
        assert store.snapshot(days=1)[0][1].created == 1


class TestUsageStoreCrashSafety:
    def _path(self, tmp_path: Path) -> Path:
        return tmp_path / "usage.json"

    @pytest.mark.parametrize(
        "raw",
        [
            "{broken",
            "",
            "[]",
            "42",
            "null",
            '{"version": 999}',  # foreign future version
            '{"days": "not-a-dict"}',
        ],
        ids=[
            "broken-json",
            "empty",
            "list-root",
            "number-root",
            "null-root",
            "foreign-version",
            "bad-days-shape",
        ],
    )
    def test_corrupted_file_degrades_to_empty(self, tmp_path, raw):
        path = _write(self._path(tmp_path), raw)
        store = UsageStore(path=path)
        assert store.load() == {}
        assert store.load_costs() == {}
        assert store.load_recent() == []
        store.record(
            AgentRole.CODING,
            "test-model",
            RunUsage(
                requests=1,
                input_tokens=10,
                output_tokens=5,
                cache_read_tokens=0,
                cache_write_tokens=0,
            ),
        )  # the store keeps working afterwards
        assert store.load() != {}

    def test_binary_content_degrades_to_empty(self, tmp_path):
        path = _write_binary(self._path(tmp_path))
        store = UsageStore(path=path)
        assert store.load() == {}
        assert store.load_recent() == []


class TestSearchIndexCrashSafety:
    def _index(self, root: Path) -> Path:
        return root / ".drcode" / "search_index.json"

    @pytest.mark.parametrize(
        "raw",
        ["{broken", "", "[]", '"str"', "null", '{"entries": "not-a-dict"}'],
        ids=[
            "broken-json",
            "empty",
            "list-root",
            "string-root",
            "null-root",
            "bad-entries",
        ],
    )
    def test_corrupted_index_is_rebuilt(self, tmp_path, raw):
        _write(self._index(tmp_path), raw)
        _write_json(tasks_dir(tmp_path) / "t.json", _task_payload(id_="t"))
        records = load_archive(tmp_path)
        assert [r[0] for r in records] == ["t"]

    def test_binary_index_is_rebuilt(self, tmp_path):
        _write_binary(self._index(tmp_path))
        _write_json(tasks_dir(tmp_path) / "t.json", _task_payload(id_="t"))
        records = load_archive(tmp_path)
        assert [r[0] for r in records] == ["t"]


class TestPendingNotificationsCrashSafety:
    def _path(self, root: Path) -> Path:
        return root / ".drcode" / "pending_notifications.json"

    def _notifier(self, root: Path) -> Notifier:
        return Notifier(lambda: ProjectSettings(), project_root=root)

    @pytest.mark.parametrize(
        "raw",
        [
            "{broken",
            "",  # empty file
            '{"not": "a list"}',  # dict root
            '[{"no_text_field": true}]',  # bad item
        ],
        ids=["broken-json", "empty", "dict-root", "bad-item"],
    )
    def test_corrupted_queue_starts_empty_and_is_backed_up(self, tmp_path, raw):
        path = _write(self._path(tmp_path), raw)
        notifier = self._notifier(tmp_path)
        assert notifier._pending == []
        _assert_backed_up(path)

    def test_binary_queue_degrades_to_empty(self, tmp_path):
        # Unreadable bytes: skipped (the file is left for the user), the
        # queue starts empty and keeps working.
        _write_binary(self._path(tmp_path))
        notifier = self._notifier(tmp_path)
        assert notifier._pending == []

    def test_valid_queue_still_loads(self, tmp_path):
        stamp = datetime.now(UTC).isoformat()
        _write_json(
            self._path(tmp_path),
            [
                {
                    "topic": "demo",
                    "title": "T",
                    "message": "hello",
                    "created_at": stamp,
                    "delayed": True,
                }
            ],
        )
        notifier = self._notifier(tmp_path)
        assert len(notifier._pending) == 1


# ---------------------------------------------------------------------------
# configs (regression grid — already fail-open, must stay that way)
# ---------------------------------------------------------------------------


class TestConfigLayersCrashSafety:
    @pytest.mark.parametrize(
        "raw",
        ["{broken", "", "[]", '"text"', "null"],
        ids=["broken-json", "empty", "list-root", "string-root", "null-root"],
    )
    def test_project_drcode_json_corrupted(self, tmp_path, raw):
        _write(tmp_path / ".drcode" / "drcode.json", raw)
        config = Config(project_root=tmp_path)
        assert config._project_root == tmp_path  # startup completed intact

    def test_project_drcode_json_binary(self, tmp_path):
        _write_binary(tmp_path / ".drcode" / "drcode.json")
        Config(project_root=tmp_path)  # must not raise

    def test_user_models_json_corrupted(self, tmp_path):
        path = _write(tmp_path / "models.json", "{broken")
        store = UserModelsStore(path=path)
        catalog = store.load()
        assert catalog.providers == []
        assert store.last_warning is not None

    def test_user_models_json_binary(self, tmp_path):
        path = _write_binary(tmp_path / "models.json")
        store = UserModelsStore(path=path)
        assert store.load().providers == []

    def test_user_models_json_non_dict_root(self, tmp_path):
        path = _write_json(tmp_path / "models.json", ["not", "a", "catalog"])
        store = UserModelsStore(path=path)
        assert store.load().providers == []

    @pytest.mark.parametrize(
        "raw",
        ["{broken", "", "[]", "null"],
        ids=["broken-json", "empty", "list-root", "null-root"],
    )
    def test_mcp_servers_layers_corrupted(self, tmp_path, raw):
        user_dir = tmp_path / "user" / "mcp-servers"
        project_dir = tmp_path / ".drcode" / "mcp-servers"
        _write(user_dir / "srv.json", raw)
        _write(project_dir / "srv.json", raw)
        store = McpServersStore(user_dir=user_dir, project_dir=project_dir)
        merged, warnings = store.load()
        assert merged.servers == []
        assert len(warnings) == 2  # both junk files reported, neither fatal

    def test_mcp_servers_layers_binary(self, tmp_path):
        user_dir = tmp_path / "user" / "mcp-servers"
        project_dir = tmp_path / ".drcode" / "mcp-servers"
        _write_binary(user_dir / "srv.json")
        _write_binary(project_dir / "srv.json")
        store = McpServersStore(user_dir=user_dir, project_dir=project_dir)
        merged, warnings = store.load()
        assert merged.servers == []
        assert len(warnings) == 2

    def test_mcp_servers_junk_file_leaves_other_files_alive(self, tmp_path):
        user_dir = tmp_path / "user" / "mcp-servers"
        _write(user_dir / "broken.json", "{broken")
        _write(
            user_dir / "ok.json",
            '{"id": "ok", "transport": "stdio", "command": "x", "roles": ["coding"]}',
        )
        merged, warnings = McpServersStore(user_dir=user_dir).load()
        assert [s.id for s in merged.servers] == ["ok"]
        assert len(warnings) == 1 and "broken.json" in warnings[0]

    @pytest.mark.parametrize(
        "raw",
        ["{broken", "", "[]", '"str"', "null"],
        ids=["broken-json", "empty", "list-root", "string-root", "null-root"],
    )
    def test_project_settings_corrupted_degrades_to_defaults(self, tmp_path, raw):
        path = _write(tmp_path / ".drcode" / "settings.json", raw)
        settings = ProjectSettingsStore(tmp_path).load()
        assert settings == ProjectSettings()
        assert path.exists()  # left in place for the user to fix

    def test_project_settings_binary_degrades_to_defaults(self, tmp_path):
        _write_binary(tmp_path / ".drcode" / "settings.json")
        settings = ProjectSettingsStore(tmp_path).load()
        assert settings == ProjectSettings()
