"""Tests for stage 3 of the architecture-principles feature: the review
cycle.

Covers: the `update_principle` tool (the review cycle, with the
transcription rule baked in STRUCTURALLY — no verbatim user answer, no
change), the `create_principle` tool (registry growth on the user's
explicit request only, through the manager's live store, new entries
start PROPOSED), their research-only registration, the review triggers +
the transcription rule in the assembled research system prompt (through
the real build path), and the violation-collection path: recorded
"principle violation: …" service events stay searchable across ALL task
statuses — including COMPLETED — via search_task_history's index.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from drcode import agent as agent_mod
from drcode import task_search
from drcode.agent import AgentDeps
from drcode.config import Config
from drcode.models import PrincipleStatus, TaskKind, TaskStatus
from drcode.principles import PrincipleStore
from drcode.service_events import log_service_event

ARCH = ".drcode/architecture"


@pytest.fixture
def fake_config() -> Config:
    return Config(project_root=Path.cwd(), model="test-model", api_key="sk-test")


def _tool_names(ag) -> set[str]:
    return {t.name for t in ag._function_toolset.tools.values()}


def _instructions_text(ag) -> str:
    return "\n".join(
        si.instruction for si in ag._instructions if isinstance(si.instruction, str)
    )


def _deps(manager, task, root: Path) -> AgentDeps:
    return AgentDeps(
        root=root,
        manager=manager,
        task_id=task.id,
        scratch=agent_mod.tools.scratch_dir(task.id),
    )


def _research_task(manager, title: str = "principles review"):
    return manager.create(title, "brief", kind=TaskKind.RESEARCH)


# -- update_principle: registration ----------------------------------------------


def test_update_principle_registered_only_for_research(fake_config: Config) -> None:
    from drcode.agent import build_agent, build_tester_agent

    names = _tool_names(build_agent(fake_config, kind=TaskKind.RESEARCH))
    assert "update_principle" in names

    # Coding agents never mutate the registry; the tester neither.
    for ag in (
        build_agent(fake_config, kind=TaskKind.FEATURE),
        build_agent(fake_config, kind=TaskKind.BUG),
        build_tester_agent(fake_config),
    ):
        assert "update_principle" not in _tool_names(ag)


def test_tool_description_carries_transcription_rule(fake_config: Config) -> None:
    from drcode.agent import build_agent

    ag = build_agent(fake_config, kind=TaskKind.RESEARCH)
    tool = ag._function_toolset.tools["update_principle"]
    assert "verbatim transcription" in (tool.description or "")
    assert "user_answer" in (tool.description or "")


# -- update_principle: the tool body -----------------------------------------------


def test_update_principle_changes_status_and_persists(
    manager, project_root: Path
) -> None:
    store = manager.principles
    p = store.create("One abstraction per module")
    assert p.status is PrincipleStatus.PROPOSED
    task = _research_task(manager)
    deps = _deps(manager, task, project_root)

    tracked = project_root / ARCH / f"{p.id}.json"
    before = tracked.read_text()

    result = agent_mod._update_principle(
        deps, p.id, user_answer="да, принимаем", status="accepted"
    )
    assert "accepted" in result
    assert store.get(p.id).status is PrincipleStatus.ACCEPTED
    # The tracked content file did not move; the sidecar carries the state.
    assert tracked.read_text() == before
    state = json.loads((project_root / ARCH / f"{p.id}.state.json").read_text())
    assert state["status"] == "accepted"
    # The change survives a reload — the sidecar is the write target.
    reloaded = PrincipleStore(project_root)
    assert reloaded.get(p.id).status is PrincipleStatus.ACCEPTED
    # The change is auditable: a service event with the user's answer.
    events = [e.text for e in manager.get(task.id).events]
    assert any("принцип" in e and "принимаем" in e for e in events)


def test_update_principle_updates_wording_only_with_user_answer(
    manager, project_root: Path
) -> None:
    store = manager.principles
    p = store.create("Small reviewable PRs", body="Keep every PR under ~400 lines.")
    task = _research_task(manager)
    deps = _deps(manager, task, project_root)

    result = agent_mod._update_principle(
        deps,
        p.id,
        user_answer="ок, переформулируем как в ответе",
        body="Keep every PR under ~300 lines.",
    )
    assert "текст" in result
    updated = store.get(p.id)
    assert updated.body == "Keep every PR under ~300 lines."
    assert updated.status is PrincipleStatus.PROPOSED  # status untouched
    # The content edit lands in the tracked file.
    reloaded = PrincipleStore(project_root)
    assert reloaded.get(p.id).body == "Keep every PR under ~300 lines."


def test_update_principle_without_user_answer_refused(
    manager, project_root: Path
) -> None:
    """The structural half of the transcription rule: no verbatim user
    answer — no change, ever (a ModelRetry-able ValueError)."""
    store = manager.principles
    p = store.create("Auto-movable rule")
    task = _research_task(manager)
    deps = _deps(manager, task, project_root)

    for bad_answer in ("", "   "):
        with pytest.raises(ValueError, match="verbatim transcription"):
            agent_mod._update_principle(
                deps, p.id, user_answer=bad_answer, status="accepted"
            )
        with pytest.raises(ValueError, match="verbatim transcription"):
            agent_mod._update_principle(deps, p.id, user_answer=bad_answer, body="x")
    # The registry did not move an inch.
    assert store.get(p.id).status is PrincipleStatus.PROPOSED
    assert store.get(p.id).body == ""
    assert not manager.get(task.id).events


def test_update_principle_unknown_id(manager, project_root: Path) -> None:
    task = _research_task(manager)
    deps = _deps(manager, task, project_root)
    with pytest.raises(ValueError, match="unknown principle id"):
        agent_mod._update_principle(
            deps, "nope1234", user_answer="принимаем", status="accepted"
        )


def test_update_principle_bad_status(manager, project_root: Path) -> None:
    store = manager.principles
    p = store.create("rule")
    task = _research_task(manager)
    deps = _deps(manager, task, project_root)
    with pytest.raises(ValueError, match="invalid principle status"):
        agent_mod._update_principle(
            deps, p.id, user_answer="make it great", status="enforced"
        )
    assert store.get(p.id).status is PrincipleStatus.PROPOSED


def test_update_principle_nothing_to_change(manager, project_root: Path) -> None:
    """A user answer without any field to apply is a fixable mistake too —
    and NOT a silent no-op success."""
    store = manager.principles
    p = store.create("rule")
    task = _research_task(manager)
    deps = _deps(manager, task, project_root)
    with pytest.raises(ValueError, match="nothing to change"):
        agent_mod._update_principle(deps, p.id, user_answer="хорошо")
    # Blank title is treated as absent, same as _update_goal.
    with pytest.raises(ValueError, match="nothing to change"):
        agent_mod._update_principle(deps, p.id, user_answer="хорошо", title="   ")


# -- create_principle: registration ------------------------------------------------


def test_create_principle_registered_only_for_research(fake_config: Config) -> None:
    from drcode.agent import build_agent, build_tester_agent

    names = _tool_names(build_agent(fake_config, kind=TaskKind.RESEARCH))
    assert "create_principle" in names

    # Coding agents never grow the registry; the tester neither.
    for ag in (
        build_agent(fake_config, kind=TaskKind.FEATURE),
        build_agent(fake_config, kind=TaskKind.BUG),
        build_tester_agent(fake_config),
    ):
        assert "create_principle" not in _tool_names(ag)


def test_create_principle_tool_description_carries_creation_rule(
    fake_config: Config,
) -> None:
    from drcode.agent import build_agent

    ag = build_agent(fake_config, kind=TaskKind.RESEARCH)
    tool = ag._function_toolset.tools["create_principle"]
    assert "explicit request" in (tool.description or "")
    assert "user_request" in (tool.description or "")


# -- create_principle: the tool body -----------------------------------------------


def test_create_principle_writes_proposed_store_file(
    manager, project_root: Path
) -> None:
    """The write goes through the manager's live store: the tracked file
    lands in the MAIN checkout's .drcode/architecture/ with PROPOSED
    status — never a worktree-local file a merge would lose."""
    task = _research_task(manager)
    deps = _deps(manager, task, project_root)

    result = agent_mod._create_principle(
        deps,
        title="Settings live in receiver dialogs",
        user_request="давай зафиксируем правило про палитру настроек",
        body="Command palette stays small; new settings live in a dialog.",
    )

    store = manager.principles
    assert len(store.principles) == 1
    p = next(iter(store.principles.values()))
    assert p.status is PrincipleStatus.PROPOSED
    assert p.title == "Settings live in receiver dialogs"
    assert p.body.startswith("Command palette")
    # The tracked content file + the state sidecar exist in the manager root.
    tracked = project_root / ARCH / f"{p.id}.json"
    assert json.loads(tracked.read_text())["title"] == p.title
    state = json.loads((project_root / ARCH / f"{p.id}.state.json").read_text())
    assert state["status"] == "proposed"
    # The record survives a reload from disk.
    reloaded = PrincipleStore(project_root)
    assert reloaded.get(p.id).status is PrincipleStatus.PROPOSED
    # The result names the id, the title and the confirmation path.
    assert p.id in result
    assert p.title in result
    assert "proposed" in result
    assert "update_principle" in result


def test_create_principle_without_user_request_refused(
    manager, project_root: Path
) -> None:
    """The structural guard: no verbatim user request — no creation,
    ever (a ModelRetry-able ValueError)."""
    task = _research_task(manager)
    deps = _deps(manager, task, project_root)

    for bad_request in ("", "   "):
        with pytest.raises(ValueError, match="explicit request"):
            agent_mod._create_principle(
                deps, title="rule", user_request=bad_request, body="x"
            )
    # The registry did not grow; nothing was logged.
    assert not manager.principles.principles
    assert not (project_root / ARCH).exists() or not list(
        (project_root / ARCH).glob("*.json")
    )
    assert not manager.get(task.id).events


def test_create_principle_blank_title_refused(
    manager, project_root: Path
) -> None:
    """A blank title is a fixable mistake too — never a silent
    'Untitled principle' fallback."""
    task = _research_task(manager)
    deps = _deps(manager, task, project_root)

    for bad_title in ("", "   "):
        with pytest.raises(ValueError, match="non-empty `title`"):
            agent_mod._create_principle(
                deps, title=bad_title, user_request="создай принцип"
            )
    assert not manager.principles.principles
    assert not manager.get(task.id).events


def test_create_principle_lists_duplicate_titles(
    manager, project_root: Path
) -> None:
    """A duplicate title is NOT a refusal (the registry enforces no
    uniqueness) — but the result must name every twin (id + title) so
    the agent can surface the duplication."""
    store = manager.principles
    first = store.create("Small reviewable PRs")
    second = store.create("Small reviewable PRs")
    task = _research_task(manager)
    deps = _deps(manager, task, project_root)

    result = agent_mod._create_principle(
        deps, title="Small reviewable PRs", user_request="ещё такой же принцип"
    )

    assert len(store.principles) == 3
    for twin in (first, second):
        assert twin.id in result
        assert twin.title in result


def test_create_principle_logs_service_event(
    manager, project_root: Path
) -> None:
    """Every creation is auditable: a service event carrying the user's
    request excerpt — never silent."""
    task = _research_task(manager)
    deps = _deps(manager, task, project_root)

    request = "зафиксируй правило: принципы живут в трёх диалогах"
    agent_mod._create_principle(
        deps, title="Principles in receiver dialogs", user_request=request
    )

    events = [e.text for e in manager.get(task.id).events]
    assert any("создан принцип" in e and "зафиксируй правило" in e for e in events)


# -- the research prompt (real build path) ------------------------------------------


def test_research_prompt_carries_review_triggers(fake_config: Config) -> None:
    """The three review triggers, the violation-collection recipe and the
    transcription rule are all present in the ASSEMBLED research system
    prompt (build_agent, not the raw template) — the model meets them on
    every request."""
    from drcode.agent import build_agent

    text = _instructions_text(build_agent(fake_config, kind=TaskKind.RESEARCH))
    assert "NEW DIRECTION WITHOUT A COVERING PRINCIPLE" in text
    assert "CONFLICTS WITH AN ACCEPTED PRINCIPLE" in text
    assert "SYSTEMATIC VIOLATIONS" in text
    # The collection path: searchable violation events, incl. COMPLETED.
    assert "principle violation" in text
    assert "search_task_history" in text
    # The action options offered to the user on collected violations.
    assert "refine the wording" in text
    assert "under_review" in text
    # The transcription rule lives in the prompt too, not only the schema.
    assert "verbatim transcription" in text
    assert "update_principle" in text
    # Proposed principles are confirmed by the user from a live run.
    assert "ask_clarifying_question" in text


# -- violation collection: searchability -------------------------------------------


def test_violation_events_searchable_across_completed_tasks(manager) -> None:
    """The collection premise: "principle violation: …" service events of
    ALL tasks — including already-fixed COMPLETED ones — come back from
    the search_task_history index, so systematic violations aggregate."""
    store = manager.principles
    p = store.create("No wildcards in public API")
    for _ in range(2):
        task = manager.create("violating task", "brief", kind=TaskKind.FEATURE)
        log_service_event(
            _deps(manager, task, manager.storage.root),
            "principle",
            f"principle violation: {p.id} {p.title}",
        )
        task.status = TaskStatus.COMPLETED
        task.touch()
        manager.storage.save(task)

    hits = task_search.search(manager.storage.root, ["principle violation"])
    # The output is the compact hit-line list: one line per violating task.
    assert "no exact AND match" not in hits
    lines = [line for line in hits.splitlines() if line.startswith("#")]
    assert len(lines) == 2
    # Narrowing by the principle id finds the same violations.
    by_id = task_search.search(manager.storage.root, ["principle violation", p.id])
    by_id_lines = [line for line in by_id.splitlines() if line.startswith("#")]
    assert len(by_id_lines) == 2
