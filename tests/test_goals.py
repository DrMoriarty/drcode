"""Tests for the product-goal registry (stage A) and the research agent's
planning layer on top of it (stage B).

Covers: the Goal model + GoalStore persistence (atomic per-goal JSON,
corrupted-file backup), the TaskManager integration (goal_id linking at
task creation, the completion service event "цель Y: n/m задач
завершено"), the research agent's goal tools (list/read/create/update +
service events, registration per kind), the compact dynamic-instructions
injection and the goal_id parameter of create_bug_report.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic_ai.exceptions import ModelRetry
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage

from drcode import agent as agent_mod
from drcode.agent import AgentDeps
from drcode.config import Config
from drcode.goals import GoalStore
from drcode.models import Goal, GoalStatus, GoalType, Task, TaskKind, TaskStatus


@pytest.fixture
def fake_config() -> Config:
    return Config(project_root=Path.cwd(), model="test-model", api_key="sk-test")


def _tool_names(ag) -> set[str]:
    return {t.name for t in ag._function_toolset.tools.values()}


def _deps(manager, task: Task, root: Path) -> AgentDeps:
    return AgentDeps(
        root=root,
        manager=manager,
        task_id=task.id,
        scratch=agent_mod.tools.scratch_dir(task.id),
    )


def _ctx(deps: AgentDeps):
    from pydantic_ai.tools import RunContext

    return RunContext(deps=deps, model=TestModel(), usage=RunUsage())


def _research_task(manager, title: str = "research") -> Task:
    return manager.create(title, "brief", kind=TaskKind.RESEARCH)


# -- Goal model ---------------------------------------------------------------


def test_goal_model_defaults() -> None:
    g = Goal(title="Async core")
    assert g.type is GoalType.IDEA
    assert g.status is GoalStatus.ACTIVE
    assert g.parent_id is None
    assert g.description == ""


def test_goal_summary_line_caps_description() -> None:
    g = Goal(title="Async core", description="x" * 500)
    line = g.summary_line(160)
    assert "Async core" in line
    assert len(line.split("— ", 1)[1]) == 160
    assert "—" not in g.summary_line()


# -- GoalStore persistence ------------------------------------------------------


def test_goal_store_persists_and_reloads(project_root: Path) -> None:
    store = GoalStore(project_root)
    parent = store.create("Milestone: async core", description="ship it")
    child = store.create("Sub: migrate storage", parent_id=parent.id)

    assert (project_root / ".drcode" / "goals" / f"{parent.id}.json").exists()
    reloaded = GoalStore(project_root)
    assert set(reloaded.goals) == {parent.id, child.id}
    assert reloaded.get(child.id).parent_id == parent.id
    assert reloaded.get(parent.id).description == "ship it"
    # Creation order is stable.
    assert [g.id for g in reloaded.load_all()] == [parent.id, child.id]


def test_goal_store_corrupted_file_backed_up_never_fatal(project_root: Path) -> None:
    store = GoalStore(project_root)
    good = store.create("fine")
    bad = project_root / ".drcode" / "goals" / "broken123.json"
    bad.write_text("{not json")

    reloaded = GoalStore(project_root)
    assert good.id in reloaded.goals
    assert not bad.exists()
    assert bad.with_suffix(".json.bak").exists()


def test_goal_store_create_validates_parent(project_root: Path) -> None:
    store = GoalStore(project_root)
    with pytest.raises(ValueError, match="unknown parent goal id"):
        store.create("orphan", parent_id="nope1234")


def test_goal_store_update_partial_fields(project_root: Path) -> None:
    store = GoalStore(project_root)
    goal = store.create("idea")
    updated = store.update(goal.id, title="real goal", type=GoalType.GOAL)
    assert updated.title == "real goal"
    assert updated.type is GoalType.GOAL
    assert updated.status is GoalStatus.ACTIVE
    assert store.get(goal.id).title == "real goal"


def test_goal_store_update_rejects_bad_fields_and_values(project_root: Path) -> None:
    store = GoalStore(project_root)
    goal = store.create("idea")
    with pytest.raises(ValueError, match="unknown goal fields"):
        store.update(goal.id, nonexistent=1)
    with pytest.raises(ValueError, match="invalid goal status"):
        store.update(goal.id, status="vanished")
    with pytest.raises(ValueError, match="unknown parent goal id"):
        store.update(goal.id, parent_id="nope1234")
    with pytest.raises(ValueError, match="descendant"):
        store.update(goal.id, parent_id=goal.id)


def test_goal_store_decomposition_is_acyclic(project_root: Path) -> None:
    store = GoalStore(project_root)
    parent = store.create("milestone")
    child = store.create("sub", parent_id=parent.id)
    # Making the parent a child of its own descendant would create a cycle.
    with pytest.raises(ValueError, match="descendant"):
        store.update(parent.id, parent_id=child.id)


def test_goal_store_active_filters_closed_goals(project_root: Path) -> None:
    store = GoalStore(project_root)
    a = store.create("active one")
    b = store.create("done one")
    c = store.create("archived one")
    store.update(b.id, status=GoalStatus.DONE)
    store.update(c.id, status=GoalStatus.ARCHIVED)
    assert [g.id for g in store.active()] == [a.id]


def test_goal_store_delete(project_root: Path) -> None:
    store = GoalStore(project_root)
    goal = store.create("temporary")
    store.delete(goal.id)
    assert goal.id not in store.goals
    assert not (project_root / ".drcode" / "goals" / f"{goal.id}.json").exists()
    assert not (project_root / ".drcode" / "goals" / f"{goal.id}.state.json").exists()


def test_goal_store_status_lives_in_gitignored_sidecar(project_root: Path) -> None:
    store = GoalStore(project_root)
    goal = store.create("roadmap item")
    store.update(goal.id, status=GoalStatus.DONE, description="shipped")

    main_data = json.loads(
        (project_root / ".drcode" / "goals" / f"{goal.id}.json").read_text()
    )
    assert main_data["description"] == "shipped"
    # The tracked file carries the roadmap only — no lifecycle state.
    for key in ("status", "updated_at", "linked_task_ids"):
        assert key not in main_data
    state_data = json.loads(
        (project_root / ".drcode" / "goals" / f"{goal.id}.state.json").read_text()
    )
    assert state_data["status"] == "done"

    reloaded = GoalStore(project_root)
    assert reloaded.get(goal.id).status is GoalStatus.DONE


def test_goal_store_auto_status_leaves_tracked_file_untouched(
    project_root: Path,
) -> None:
    store = GoalStore(project_root)
    goal = store.create("auto done target")
    main_path = project_root / ".drcode" / "goals" / f"{goal.id}.json"
    before = main_path.read_text()

    store.update_status(goal.id, GoalStatus.DONE)
    assert main_path.read_text() == before  # the tracked file did not move
    assert store.get(goal.id).status is GoalStatus.DONE
    reloaded = GoalStore(project_root)
    assert reloaded.get(goal.id).status is GoalStatus.DONE


def test_goal_store_migrates_legacy_file_once(project_root: Path) -> None:
    goals_dir = project_root / ".drcode" / "goals"
    goals_dir.mkdir(parents=True, exist_ok=True)
    legacy = {
        "id": "legacy01",
        "title": "Old roadmap",
        "description": "",
        "notes": "",
        "type": "goal",
        "status": "done",
        "parent_id": None,
        "linked_task_ids": ["deadbeef"],
        "order": None,
        "created_at": "2024-01-01T00:00:00",
        "updated_at": "2024-06-01T00:00:00",
    }
    path = goals_dir / "legacy01.json"
    path.write_text(json.dumps(legacy))

    store = GoalStore(project_root)
    goal = store.get("legacy01")
    assert goal.title == "Old roadmap"
    # The sidecar is seeded from the legacy file's own state.
    assert goal.status is GoalStatus.DONE
    state = json.loads((goals_dir / "legacy01.state.json").read_text())
    assert state["status"] == "done"
    # The legacy naive stamp is normalized to the local timezone at load
    # (the #aeec08db contract): same wall-clock time, now aware.
    assert state["updated_at"].startswith("2024-06-01T00:00:00")
    # The one-time rewrite stripped the stale keys — an expected one-off
    # diff the user commits.
    data = json.loads(path.read_text())
    for key in ("status", "updated_at", "linked_task_ids"):
        assert key not in data
    # Idempotent: the next load does not touch the file again.
    mtime = path.stat().st_mtime_ns
    again = GoalStore(project_root)
    assert again.get("legacy01").status is GoalStatus.DONE
    assert path.stat().st_mtime_ns == mtime


def test_goal_state_sidecar_is_gitignored(project_root: Path) -> None:
    (project_root / ".git").mkdir()  # GoalStore.__init__ ensures the mask
    store = GoalStore(project_root)
    store.create("tracked roadmap")
    assert ".drcode/goals/*.state.json" in (project_root / ".gitignore").read_text()


# -- TaskManager integration -----------------------------------------------------


def test_manager_create_links_task_to_goal(manager, project_root: Path) -> None:
    goal = manager.goals.create("Async core")
    task = manager.create("migrate storage", "do it", goal_id=goal.id)

    assert task.goal_id == goal.id
    # The link lives only on the task side — the goal's counters derive
    # it dynamically; the tracked goal file stays untouched by the link.
    assert manager.goal_progress(goal) == (0, 1)
    goal_data = json.loads(
        (project_root / ".drcode" / "goals" / f"{goal.id}.json").read_text()
    )
    assert "linked_task_ids" not in goal_data
    loaded_task = json.loads(
        (project_root / ".drcode" / "tasks" / f"{task.id}.json").read_text()
    )
    assert loaded_task["goal_id"] == goal.id


def test_manager_create_rejects_unknown_goal(manager) -> None:
    with pytest.raises(ValueError, match="unknown goal id"):
        manager.create("t", "brief", goal_id="nope1234")
    assert not manager.tasks


def test_completion_appends_goal_progress_event(manager) -> None:
    goal = manager.goals.create("Async core")
    first = manager.create(
        "migrate storage", "do it", kind=TaskKind.RESEARCH, goal_id=goal.id
    )
    second = manager.create(
        "migrate agent", "do it", kind=TaskKind.RESEARCH, goal_id=goal.id
    )

    manager.mark_done(first.id)
    events = [e.text for e in manager.get(first.id).events if e.kind == "goals"]
    assert len(events) == 1
    assert "1/2 задач завершено" in events[0]
    assert goal.title_display in events[0]
    # The second task's own completion sees both done — and closes the
    # goal: the progress event is followed by the auto-done one.
    manager.mark_done(second.id)
    events2 = [e.text for e in manager.get(second.id).events if e.kind == "goals"]
    assert "2/2 задач завершено" in events2[0]
    assert any("переведена" in e and "done" in e for e in events2)


def test_completion_all_tasks_done_but_active_subgoal_says_open(manager) -> None:
    parent = manager.goals.create("roadmap")
    manager.goals.create("sub", parent_id=parent.id)
    first = manager.create("a", "do it", kind=TaskKind.RESEARCH, goal_id=parent.id)
    second = manager.create("b", "do it", kind=TaskKind.RESEARCH, goal_id=parent.id)

    manager.mark_done(first.id)
    events = [e.text for e in manager.get(first.id).events if e.kind == "goals"]
    assert len(events) == 1
    assert "1/2 задач завершено" in events[0]

    manager.mark_done(second.id)
    events2 = [e.text for e in manager.get(second.id).events if e.kind == "goals"]
    assert len(events2) == 1
    assert "2/2 привязанных задач завершено" in events2[0]
    assert "остаётся active из-за незавершённых подцелей" in events2[0]
    assert "переведена" not in events2[0]
    assert manager.goals.get(parent.id).status is GoalStatus.ACTIVE


def test_completion_without_goal_has_no_goal_event(manager) -> None:
    task = manager.create("plain", "brief", kind=TaskKind.RESEARCH)
    manager.mark_done(task.id)
    assert not [e for e in manager.get(task.id).events if e.kind == "goals"]


def test_completion_with_deleted_goal_is_skipped(manager) -> None:
    goal = manager.goals.create("to be deleted")
    task = manager.create("t", "brief", kind=TaskKind.RESEARCH, goal_id=goal.id)
    manager.goals.delete(goal.id)
    manager.mark_done(task.id)
    assert not [e for e in manager.get(task.id).events if e.kind == "goals"]


def test_requeued_completed_task_keeps_goal_link_and_counts_once(manager) -> None:
    goal = manager.goals.create("Async core")
    task = manager.create("migrate", "do it", kind=TaskKind.RESEARCH, goal_id=goal.id)
    manager.mark_done(task.id)
    # Re-queue via send (a completed task with input re-enters), complete again.
    manager.send(task.id, "one more thing")
    assert task.status is TaskStatus.QUEUED
    assert task.goal_id == goal.id
    manager.mark_done(task.id)
    events = [e.text for e in task.events if e.kind == "goals"]
    # Two progress events (one per completion) plus the auto-done line the
    # first completion produced (the goal re-opens only via a NEW task
    # assignment, not by re-queuing an old one — see the lifecycle tests;
    # the second completion finds the goal already DONE and adds nothing).
    progress = [e for e in events if "задач завершено" in e and "переведена" not in e]
    assert len(progress) == 2
    assert "1/1 задач завершено" in progress[-1]
    assert sum("переведена" in e for e in events) == 1


def test_goal_auto_done_when_all_linked_tasks_complete(manager, project_root) -> None:
    goal = manager.goals.create("Async core")
    first = manager.create(
        "migrate storage", "do it", kind=TaskKind.RESEARCH, goal_id=goal.id
    )
    second = manager.create(
        "migrate agent", "do it", kind=TaskKind.RESEARCH, goal_id=goal.id
    )

    manager.mark_done(first.id)
    assert manager.goals.get(goal.id).status is GoalStatus.ACTIVE
    manager.mark_done(second.id)
    assert manager.goals.get(goal.id).status is GoalStatus.DONE
    # The auto-done is announced in the last completing task's chat log.
    events = [e.text for e in manager.get(second.id).events if e.kind == "goals"]
    assert any("переведена" in e and "done" in e for e in events)
    # Persisted.
    reloaded = GoalStore(project_root)
    assert reloaded.get(goal.id).status is GoalStatus.DONE


def test_goal_auto_done_single_task(manager) -> None:
    goal = manager.goals.create("solo")
    task = manager.create("t", "brief", kind=TaskKind.RESEARCH, goal_id=goal.id)
    manager.mark_done(task.id)
    assert manager.goals.get(goal.id).status is GoalStatus.DONE


def test_goal_auto_done_ignores_goal_without_tasks(manager) -> None:
    goal = manager.goals.create("orphan idea")
    task = manager.create("t", "brief", kind=TaskKind.RESEARCH)
    manager.mark_done(task.id)
    assert manager.goals.get(goal.id).status is GoalStatus.ACTIVE


def test_goal_auto_done_not_triggered_by_cancel(manager) -> None:
    goal = manager.goals.create("Async core")
    first = manager.create(
        "migrate storage", "do it", kind=TaskKind.RESEARCH, goal_id=goal.id
    )
    second = manager.create(
        "migrate agent", "do it", kind=TaskKind.RESEARCH, goal_id=goal.id
    )
    manager.mark_done(first.id)
    manager.cancel(second.id)
    # A cancelled task is not an honest completion: the goal stays active.
    assert manager.goals.get(goal.id).status is GoalStatus.ACTIVE


def test_goal_auto_done_skips_archived_goal(manager) -> None:
    goal = manager.goals.create("shelved")
    manager.goals.update(goal.id, status=GoalStatus.ARCHIVED)
    task = manager.create("t", "brief", kind=TaskKind.RESEARCH, goal_id=goal.id)
    manager.mark_done(task.id)
    assert manager.goals.get(goal.id).status is GoalStatus.ARCHIVED


def test_goal_auto_done_blocked_by_active_subgoal(manager) -> None:
    parent = manager.goals.create("parent")
    sub = manager.goals.create("sub", parent_id=parent.id)
    parent_task = manager.create(
        "p", "brief", kind=TaskKind.RESEARCH, goal_id=parent.id
    )
    sub_task = manager.create("s", "brief", kind=TaskKind.RESEARCH, goal_id=sub.id)
    # Parent's own tasks are done, but the subgoal is still active.
    manager.mark_done(parent_task.id)
    assert manager.goals.get(parent.id).status is GoalStatus.ACTIVE
    # Closing the subgoal's task cascades: sub done → parent done.
    manager.mark_done(sub_task.id)
    assert manager.goals.get(sub.id).status is GoalStatus.DONE
    assert manager.goals.get(parent.id).status is GoalStatus.DONE
    events = [e.text for e in manager.get(sub_task.id).events if e.kind == "goals"]
    assert sum("переведена" in e and "done" in e for e in events) == 2


def test_goal_auto_done_cascade_up_multiple_levels(manager) -> None:
    root = manager.goals.create("root")
    mid = manager.goals.create("mid", parent_id=root.id)
    sub = manager.goals.create("sub", parent_id=mid.id)
    # No direct tasks on root/mid at all — they close via the cascade.
    task = manager.create("t", "brief", kind=TaskKind.RESEARCH, goal_id=sub.id)
    manager.mark_done(task.id)
    assert manager.goals.get(sub.id).status is GoalStatus.DONE
    assert manager.goals.get(mid.id).status is GoalStatus.DONE
    assert manager.goals.get(root.id).status is GoalStatus.DONE
    events = [e.text for e in manager.get(task.id).events if e.kind == "goals"]
    assert sum("переведена" in e and "done" in e for e in events) == 3


def test_goal_auto_done_without_tasks_needs_subgoals(manager) -> None:
    # An idea without tasks AND without subgoals stays out of auto-done.
    orphan = manager.goals.create("orphan")
    sub = manager.goals.create("sub", parent_id=orphan.id)
    assert manager.goals.get(orphan.id).status is GoalStatus.ACTIVE
    task = manager.create("t", "brief", kind=TaskKind.RESEARCH, goal_id=sub.id)
    manager.mark_done(task.id)
    assert manager.goals.get(orphan.id).status is GoalStatus.DONE


def test_goal_auto_done_archived_subgoal_does_not_block(manager) -> None:
    parent = manager.goals.create("parent")
    sub = manager.goals.create("sub", parent_id=parent.id)
    manager.goals.update(sub.id, status=GoalStatus.ARCHIVED)
    task = manager.create("t", "brief", kind=TaskKind.RESEARCH, goal_id=parent.id)
    manager.mark_done(task.id)
    assert manager.goals.get(parent.id).status is GoalStatus.DONE


def test_goal_auto_done_active_subgoal_tree_blocks_deep(manager) -> None:
    parent = manager.goals.create("parent")
    sub = manager.goals.create("sub", parent_id=parent.id)
    deep = manager.goals.create("deep", parent_id=sub.id)
    # A subgoal's own unfinished subgoal (any depth) blocks the parent.
    manager.create("s", "brief", kind=TaskKind.RESEARCH, goal_id=deep.id)
    task = manager.create("t", "brief", kind=TaskKind.RESEARCH, goal_id=parent.id)
    manager.mark_done(task.id)
    assert manager.goals.get(parent.id).status is GoalStatus.ACTIVE
    assert manager.goals.get(sub.id).status is GoalStatus.ACTIVE


def test_goal_reactivate_cascades_up_from_subgoal(manager) -> None:
    parent = manager.goals.create("parent")
    sub = manager.goals.create("sub", parent_id=parent.id)
    done = manager.create("t", "brief", kind=TaskKind.RESEARCH, goal_id=sub.id)
    manager.mark_done(done.id)
    assert manager.goals.get(sub.id).status is GoalStatus.DONE
    assert manager.goals.get(parent.id).status is GoalStatus.DONE

    # A fresh task on the subgoal re-opens the whole chain up.
    fresh = manager.create("t2", "more", kind=TaskKind.RESEARCH, goal_id=sub.id)
    assert manager.goals.get(sub.id).status is GoalStatus.ACTIVE
    assert manager.goals.get(parent.id).status is GoalStatus.ACTIVE
    events = [e.text for e in manager.get(fresh.id).events if e.kind == "goals"]
    assert sum("возвращена" in e and "active" in e for e in events) == 2


def test_goal_reactivate_cascade_stops_at_active_ancestor(manager) -> None:
    parent = manager.goals.create("parent")
    sub = manager.goals.create("sub", parent_id=parent.id)
    task = manager.create("t", "brief", kind=TaskKind.RESEARCH, goal_id=sub.id)
    manager.mark_done(task.id)
    assert manager.goals.get(parent.id).status is GoalStatus.DONE
    # Parent re-opened by its own new task: the chain below re-opens
    # only up to it — an ACTIVE ancestor is not touched again.
    manager.create("p2", "more", kind=TaskKind.RESEARCH, goal_id=parent.id)
    assert manager.goals.get(parent.id).status is GoalStatus.ACTIVE
    manager.create("s2", "more", kind=TaskKind.RESEARCH, goal_id=sub.id)
    assert manager.goals.get(sub.id).status is GoalStatus.ACTIVE
    assert manager.goals.get(parent.id).status is GoalStatus.ACTIVE


def test_goal_reactivates_when_new_task_created(manager) -> None:
    goal = manager.goals.create("Async core")
    first = manager.create("t1", "brief", kind=TaskKind.RESEARCH, goal_id=goal.id)
    manager.mark_done(first.id)
    assert manager.goals.get(goal.id).status is GoalStatus.DONE

    manager.create("t2", "more work", goal_id=goal.id)
    assert manager.goals.get(goal.id).status is GoalStatus.ACTIVE


def test_goal_reactivates_on_create_but_not_draft(manager) -> None:
    goal = manager.goals.create("Async core")
    first = manager.create("t1", "brief", kind=TaskKind.RESEARCH, goal_id=goal.id)
    manager.mark_done(first.id)
    assert manager.goals.get(goal.id).status is GoalStatus.DONE

    # A DRAFT keeps the done goal done: it is parked, never picked up by
    # the pipeline, so there is no fresh work to re-open the goal for.
    draft = manager.create("t2", "brief", goal_id=goal.id, draft=True)
    assert draft.status is TaskStatus.DRAFT
    assert manager.goals.get(goal.id).status is GoalStatus.DONE

    # Finishing the draft (into the queue or on hold) re-opens the goal.
    manager.finish_draft(draft.id, hold=True)
    assert manager.goals.get(goal.id).status is GoalStatus.ACTIVE


def test_goal_reactivates_on_link(manager) -> None:
    goal = manager.goals.create("Async core")
    done = manager.create("t1", "brief", kind=TaskKind.RESEARCH, goal_id=goal.id)
    manager.mark_done(done.id)
    assert manager.goals.get(goal.id).status is GoalStatus.DONE

    other = manager.create("t2", "brief", kind=TaskKind.RESEARCH)
    manager.link_goal(other.id, goal.id)
    assert manager.goals.get(goal.id).status is GoalStatus.ACTIVE
    events = [e.text for e in manager.get(other.id).events if e.kind == "goals"]
    assert any("возвращена" in e and "active" in e for e in events)


def test_goal_reactivate_skips_completed_task_and_archived(manager) -> None:
    goal = manager.goals.create("Async core")
    done = manager.create("t1", "brief", kind=TaskKind.RESEARCH, goal_id=goal.id)
    manager.mark_done(done.id)

    # Linking a COMPLETED task leaves the goal done.
    another_done = manager.create("t2", "brief", kind=TaskKind.RESEARCH)
    manager.mark_done(another_done.id)
    manager.link_goal(another_done.id, goal.id)
    assert manager.goals.get(goal.id).status is GoalStatus.DONE

    # An archived goal is never resurrected by an unfinished task.
    archived = manager.goals.create("shelved")
    manager.goals.update(archived.id, status=GoalStatus.ARCHIVED)
    manager.create("t3", "brief", goal_id=archived.id)
    assert manager.goals.get(archived.id).status is GoalStatus.ARCHIVED


# -- goal tools (agent layer) -----------------------------------------------------


def test_goal_tools_registered_only_for_research(fake_config: Config) -> None:
    from drcode.agent import build_agent, build_tester_agent

    names = _tool_names(build_agent(fake_config, kind=TaskKind.RESEARCH))
    assert {"list_goals", "read_goal", "create_goal", "update_goal"} <= names

    # Coding agents get ONLY the narrowed read_goal of their own task's
    # linked goal — never the registry tools.
    for ag in (
        build_agent(fake_config, kind=TaskKind.FEATURE),
        build_agent(fake_config, kind=TaskKind.BUG),
    ):
        tool_names = _tool_names(ag)
        assert "read_goal" in tool_names
        assert not tool_names & {"list_goals", "create_goal", "update_goal"}

    # The tester is never goal-aware at all.
    tester_names = _tool_names(build_tester_agent(fake_config))
    assert not tester_names & {
        "list_goals",
        "read_goal",
        "create_goal",
        "update_goal",
    }


def test_list_goals_and_read_goal(manager, project_root: Path) -> None:
    store = manager.goals
    parent = store.create("Milestone: async", description="the big rewrite")
    child = store.create("Sub: storage", parent_id=parent.id)
    done = store.create("shipped thing")
    store.update(done.id, status=GoalStatus.DONE)
    task = _research_task(manager)
    goal_task = manager.create("migrate", "do it", goal_id=parent.id)

    deps = _deps(manager, task, project_root)
    listing = agent_mod._list_goals(deps)
    assert parent.id in listing and "Milestone: async" in listing
    assert child.id in listing
    assert done.id not in listing  # done goals are hidden by default
    assert "include_done=True" in listing

    full = agent_mod._list_goals(deps, include_done=True)
    assert done.id in full

    details = agent_mod._read_goal(deps, parent.id)
    assert "the big rewrite" in details
    assert child.id in details  # sub-goals listed
    assert goal_task.id in details  # linked tasks with live status
    assert "queued" in details


def test_read_goal_unknown_id_raises(manager, project_root: Path) -> None:
    task = _research_task(manager)
    deps = _deps(manager, task, project_root)
    with pytest.raises(ValueError, match="unknown goal id"):
        agent_mod._read_goal(deps, "nope1234")


def test_create_goal_sets_type_and_logs_service_event(
    manager, project_root: Path
) -> None:
    task = _research_task(manager)
    deps = _deps(manager, task, project_root)
    result = agent_mod._create_goal(
        deps, "Milestone: async", description="rewrite", goal_type="milestone"
    )
    assert len(manager.goals.goals) == 1
    goal = next(iter(manager.goals.goals.values()))
    assert goal.type is GoalType.MILESTONE
    assert goal.description == "rewrite"
    assert f"#{goal.id}" in result
    # Never silent: the research task's chat carries the service event.
    events = [e.text for e in manager.get(task.id).events if e.kind == "goals"]
    assert events and "создана агентом" in events[0] and goal.id in events[0]


def test_create_goal_invalid_type_raises(manager, project_root: Path) -> None:
    task = _research_task(manager)
    deps = _deps(manager, task, project_root)
    with pytest.raises(ValueError, match="invalid goal type"):
        agent_mod._create_goal(deps, "t", goal_type="someday")
    assert not manager.goals.goals


def test_update_goal_partial_and_service_event(manager, project_root: Path) -> None:
    store = manager.goals
    parent = store.create("parent")
    goal = store.create("idea")
    task = _research_task(manager)
    deps = _deps(manager, task, project_root)

    agent_mod._update_goal(
        deps, goal.id, goal_type="goal", parent_id=parent.id, description="refined"
    )
    updated = store.get(goal.id)
    assert updated.type is GoalType.GOAL
    assert updated.parent_id == parent.id
    assert updated.description == "refined"
    assert updated.status is GoalStatus.ACTIVE  # untouched field
    events = [e.text for e in manager.get(task.id).events if e.kind == "goals"]
    assert events and "уточнена агентом" in events[0]
    assert "тип → goal" in events[0]
    assert f"#{parent.id}" in events[0]


def test_update_goal_status_done_and_detach(manager, project_root: Path) -> None:
    store = manager.goals
    parent = store.create("parent")
    goal = store.create("sub", parent_id=parent.id)
    task = _research_task(manager)
    deps = _deps(manager, task, project_root)

    agent_mod._update_goal(deps, goal.id, parent_id="")
    assert store.get(goal.id).parent_id is None
    agent_mod._update_goal(deps, goal.id, status="done")
    assert store.get(goal.id).status is GoalStatus.DONE
    assert goal.id not in [g.id for g in store.active()]


def test_update_goal_validates_everything(manager, project_root: Path) -> None:
    store = manager.goals
    parent = store.create("parent")
    child = store.create("sub", parent_id=parent.id)
    task = _research_task(manager)
    deps = _deps(manager, task, project_root)

    with pytest.raises(ValueError, match="unknown goal id"):
        agent_mod._update_goal(deps, "nope1234", title="x")
    with pytest.raises(ValueError, match="invalid goal status"):
        agent_mod._update_goal(deps, child.id, status="finished")
    with pytest.raises(ValueError, match="descendant"):
        agent_mod._update_goal(deps, parent.id, parent_id=child.id)
    with pytest.raises(ValueError, match="nothing to change"):
        agent_mod._update_goal(deps, child.id)


# -- dynamic instructions injection -----------------------------------------------


def test_goals_injection_research_only(manager, project_root: Path) -> None:
    goal = manager.goals.create("Async core", description="the direction")
    research = _research_task(manager)
    feature = manager.create("feature", "brief", kind=TaskKind.FEATURE)

    block = agent_mod.goals_dynamic_instructions(
        _ctx(_deps(manager, research, project_root))
    )
    assert block is not None
    assert goal.id in block and "Async core" in block
    assert "the direction" in block

    assert (
        agent_mod.goals_dynamic_instructions(
            _ctx(_deps(manager, feature, project_root))
        )
        is None
    )


def test_goals_injection_excludes_closed_and_empty(manager, project_root: Path) -> None:
    research = _research_task(manager)
    deps = _deps(manager, research, project_root)
    assert agent_mod.goals_dynamic_instructions(_ctx(deps)) is None

    goal = manager.goals.create("done already")
    manager.goals.update(goal.id, status=GoalStatus.DONE)
    assert agent_mod.goals_dynamic_instructions(_ctx(deps)) is None


def test_goals_injection_truncates_long_description(
    manager, project_root: Path
) -> None:
    research = _research_task(manager)
    deps = _deps(manager, research, project_root)
    manager.goals.create("big", description="word " * 200)
    block = agent_mod.goals_dynamic_instructions(_ctx(deps))
    assert block is not None
    # Context discipline: the block stays compact, the tail is not included.
    # The bound covers the roadmap lines plus the fixed "iterative goal
    # landing" subsection (~2 KB) — it must not grow with description size.
    assert "word word" in block
    assert len(block) < 3200


def test_goals_injection_coder_linked_goal(manager, project_root: Path) -> None:
    goal = manager.goals.create(
        "Async core",
        description="the direction",
        notes="detailed roadmap markdown",
    )
    feature = manager.create("feature", "brief", kind=TaskKind.FEATURE, goal_id=goal.id)
    bug = manager.create("bug", "brief", kind=TaskKind.BUG, goal_id=goal.id)

    for task in (feature, bug):
        block = agent_mod.goals_dynamic_instructions(
            _ctx(_deps(manager, task, project_root))
        )
        assert block is not None
        assert "# Task goal" in block
        assert goal.id in block and "Async core" in block
        assert "the direction" in block  # short description in full
        assert "read_goal" in block  # pointer to the detail tool
        # Context discipline: the detailed notes stay behind read_goal.
        assert "detailed roadmap markdown" not in block

    # A coding task without a linked goal stays goal-free.
    plain = manager.create("plain", "brief", kind=TaskKind.FEATURE)
    assert (
        agent_mod.goals_dynamic_instructions(_ctx(_deps(manager, plain, project_root)))
        is None
    )


def test_read_linked_goal_returns_full_detail(manager, project_root: Path) -> None:
    goal = manager.goals.create(
        "Async core", description="the direction", notes="detailed notes body"
    )
    task = manager.create("migrate", "brief", kind=TaskKind.FEATURE, goal_id=goal.id)
    deps = _deps(manager, task, project_root)

    result = agent_mod._read_linked_goal(deps)
    assert "the direction" in result
    assert "detailed notes body" in result  # notes in full
    assert goal.id in result


def test_read_linked_goal_no_goal_retries(manager, project_root: Path) -> None:
    task = manager.create("migrate", "brief", kind=TaskKind.FEATURE)
    deps = _deps(manager, task, project_root)
    with pytest.raises(ValueError, match="no linked goal"):
        agent_mod._read_linked_goal(deps)


def test_read_linked_goal_foreign_id_retries(manager, project_root: Path) -> None:
    linked = manager.goals.create("linked goal")
    foreign = manager.goals.create("foreign goal")
    task = manager.create("migrate", "brief", kind=TaskKind.FEATURE, goal_id=linked.id)
    deps = _deps(manager, task, project_root)

    with pytest.raises(ValueError, match="does not match"):
        agent_mod._read_linked_goal(deps, foreign.id)
    # Explicitly passing the task's own id is fine.
    assert linked.id in agent_mod._read_linked_goal(deps, linked.id)


def test_goal_instructions_none_without_goals() -> None:
    assert agent_mod.goals_instructions([]) is None


def test_goal_instructions_lists_every_active_goal() -> None:
    block = agent_mod.goals_instructions(
        [
            Goal(title="First", description="d1"),
            Goal(title="Second", type=GoalType.MILESTONE, description="d2"),
        ]
    )
    assert block is not None
    assert "First" in block and "Second" in block
    assert "(milestone)" in block
    assert "read_goal" in block


# -- create_bug_report with goal_id -------------------------------------------------


def test_validated_goal_id_returns_none_or_id(manager, project_root: Path) -> None:
    from drcode.agent_build import _validated_goal_id

    goal = manager.goals.create("g")
    research = _research_task(manager)
    deps = _deps(manager, research, project_root)
    ctx = _ctx(deps)

    assert _validated_goal_id(ctx, None) is None
    assert _validated_goal_id(ctx, "  ") is None
    assert _validated_goal_id(ctx, f" {goal.id} ") == goal.id
    with pytest.raises(ModelRetry, match="unknown goal id"):
        _validated_goal_id(ctx, "nope1234")


class _CreateBugModel(TestModel):
    """TestModel variant simulating the research agent: ONE
    create_bug_report call with a goal_id, then a final answer."""

    def __init__(self, goal_id: str) -> None:
        super().__init__()
        self.goal_id = goal_id

    def _get_tool_calls(self, model_request_parameters):  # type: ignore[no-untyped-def]
        if not getattr(self, "_called", False):
            self._called = True
            defs = {t.name: t for t in model_request_parameters.function_tools}
            return [("create_bug_report", defs["create_bug_report"])]
        return []

    def gen_tool_args(self, tool_def):  # type: ignore[no-untyped-def]
        if tool_def.name == "create_bug_report":
            return {
                "title": "goal-driven bugfix",
                "description": "do it",
                "goal_id": self.goal_id,
            }
        return super().gen_tool_args(tool_def)


async def test_create_bug_report_links_goal(
    fake_config: Config, manager, project_root: Path
) -> None:
    from pydantic_ai import capture_run_messages

    from drcode.agent_build import build_agent

    goal = manager.goals.create("Async core")
    research = _research_task(manager)
    agent = build_agent(fake_config, kind=TaskKind.RESEARCH, root=project_root)
    deps = _deps(manager, research, project_root)
    before = set(manager.tasks)

    with capture_run_messages():
        async with agent.iter(
            "file the bug", model=_CreateBugModel(goal.id), deps=deps
        ) as run:
            async for _node in run:
                pass

    created = [t for t in manager.all_tasks() if t.id not in before]
    assert len(created) == 1
    assert created[0].goal_id == goal.id
    assert manager.goal_progress(goal) == (0, 1)
    assert created[0].kind is TaskKind.BUG


def test_task_model_round_trip_keeps_goal_id() -> None:
    task = Task(title="t")
    assert task.model_dump()["goal_id"] is None
    task.goal_id = "ab12cd34"
    assert task.model_dump()["goal_id"] == "ab12cd34"
