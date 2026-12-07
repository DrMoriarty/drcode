"""Tests for the accepted-principles digest (stage 2 of the principles
feature).

Covers: the digest build (only ACCEPTED + UNDER_REVIEW enter, creation
order, the overflow cap omitting whole entries), the `principles_mode`
gating (auto = on with a non-empty registry, explicit off wins even over
accepted principles, no active principles = nothing injected), the
static-block injection next to AGENTS.md into the coding agent's and the
tester's instructions plus the `read_principle` registration for the run
agents, and the tester's violation verdict: the retry_here requeue plus
the searchable "principle violation: <id> <title>" service event.
"""

from __future__ import annotations

import types
from pathlib import Path
from typing import Any

import pytest

from drcode import agent as agent_mod
from drcode.agent import build_agent, build_tester_agent
from drcode.config import Config
from drcode.core.pipeline import PipelineLayer
from drcode.models import PrincipleStatus, TaskKind, TaskStatus
from drcode.principles import PrincipleStore
from drcode.principles_digest import (
    build_principles_digest,
    digest_block,
)
from drcode.settings import (
    PrinciplesMode,
    PrinciplesRegistrySummary,
    ProjectSettings,
    task_settings_hints,
)

ARCH = ".drcode/architecture"


@pytest.fixture
def fake_config() -> Config:
    return Config(project_root=Path.cwd(), model="test-model", api_key="sk-test")


def _tool_names(ag) -> set[str]:
    return {t.name for t in ag._function_toolset.tools.values()}


def _instructions_text(ag) -> str:
    # Dynamic instruction hooks are functions recomputed per request —
    # only the literal (static) parts carry prompt text.
    return "\n".join(
        si.instruction for si in ag._instructions if isinstance(si.instruction, str)
    )


# -- digest build -----------------------------------------------------------------


def _store_with_statuses(store: PrincipleStore) -> dict[str, str]:
    ids: dict[str, str] = {}
    proposed = store.create("A proposal", body="not a rule yet")
    ids["proposed"] = proposed.id
    accepted = store.create("Small PRs", body="Keep every PR under ~400 lines.")
    store.update_status(accepted.id, PrincipleStatus.ACCEPTED)
    ids["accepted"] = accepted.id
    review = store.create("Typed boundaries", body="Public APIs carry type hints.")
    store.update_status(review.id, PrincipleStatus.UNDER_REVIEW)
    ids["under_review"] = review.id
    deprecated = store.create("SVN workflow")
    store.update_status(deprecated.id, PrincipleStatus.DEPRECATED)
    ids["deprecated"] = deprecated.id
    return ids


def test_digest_builds_only_accepted_and_under_review(project_root: Path) -> None:
    store = PrincipleStore(project_root)
    ids = _store_with_statuses(store)

    build = build_principles_digest(store)

    assert build is not None
    assert build.active == 2
    assert build.omitted == 0
    assert ids["accepted"] in build.text
    assert ids["under_review"] in build.text
    assert "Small PRs" in build.text and "Typed boundaries" in build.text
    assert ids["proposed"] not in build.text
    assert ids["deprecated"] not in build.text


def test_digest_none_without_active_principles(project_root: Path) -> None:
    store = PrincipleStore(project_root)
    assert build_principles_digest(store) is None  # empty registry

    store.create("A proposal")
    assert build_principles_digest(store) is None  # proposed only

    retired = store.create("Retired")
    store.update_status(retired.id, PrincipleStatus.DEPRECATED)
    assert build_principles_digest(store) is None  # proposed + deprecated


def test_digest_overflow_omits_whole_entries(
    project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = PrincipleStore(project_root)
    for i in range(3):
        p = store.create(f"Rule {i}", body="x" * 200)
        store.update_status(p.id, PrincipleStatus.ACCEPTED)
    monkeypatch.setattr("drcode.principles_digest.DIGEST_MAX_CHARS", 250)

    build = build_principles_digest(store)

    assert build is not None
    assert build.active == 3
    assert build.omitted == 2
    # Whole entries, never mid-sentence cuts (except a single oversized
    # first entry, which is truncated with a marker).
    block = digest_block(build, tester=False)
    assert "omitted" in block
    assert block.index("[") >= 0


def test_digest_block_framing(project_root: Path) -> None:
    store = PrincipleStore(project_root)
    _store_with_statuses(store)
    build = build_principles_digest(store)
    assert build is not None

    coding = digest_block(build, tester=False)
    tester = digest_block(build, tester=True)

    assert coding.startswith("# Architecture principles (accepted digest)")
    assert "read_principle" in coding
    # The tester block carries the enforcement instruction: a violation
    # is a retry_here failure with the violated principle id.
    assert "violated_principle" in tester
    assert "retry_here=True" in tester
    # The coding block does not teach the tester's verdict call.
    assert "violated_principle" not in coding


# -- principles_mode gating ---------------------------------------------------------


def _fake_pipeline(settings: ProjectSettings, manager) -> Any:
    events: list[str] = []

    def _show_event(task, text: str, *, kind: str = "system") -> None:
        events.append(text)

    return types.SimpleNamespace(
        settings=settings, manager=manager, _show_event=_show_event, events=events
    )


def test_mode_auto_off_with_empty_registry(manager) -> None:
    task = manager.create("t", "x")
    fake = _fake_pipeline(ProjectSettings(), manager)

    assert PipelineLayer._principles_digest(fake, task, tester=False) is None
    assert fake.events == []


def test_mode_auto_injects_accepted_principles(manager) -> None:
    ids = _store_with_statuses(manager.principles)
    assert ids["accepted"] in manager.principles.principles
    task = manager.create("t", "x")
    fake = _fake_pipeline(ProjectSettings(), manager)

    coding = PipelineLayer._principles_digest(fake, task, tester=False)
    tester = PipelineLayer._principles_digest(fake, task, tester=True)

    assert coding is not None and ids["accepted"] in coding
    assert "violated_principle" not in coding
    assert tester is not None and "violated_principle" in tester
    assert fake.events == []  # no truncation — no event


def test_mode_off_disables_injection_even_with_accepted(manager) -> None:
    _store_with_statuses(manager.principles)
    task = manager.create("t", "x")
    fake = _fake_pipeline(ProjectSettings(principles_mode=PrinciplesMode.OFF), manager)

    assert PipelineLayer._principles_digest(fake, task, tester=False) is None


def test_mode_on_with_empty_registry_still_none_without_active(manager) -> None:
    manager.principles.create("A proposal")  # registry non-empty, no active
    task = manager.create("t", "x")
    settings = ProjectSettings(principles_mode=PrinciplesMode.ON)
    fake = _fake_pipeline(settings, manager)

    # ON makes the mode effective, but with no accepted/under_review
    # principles the digest body is empty — nothing is injected.
    assert PipelineLayer._principles_digest(fake, task, tester=False) is None


def test_digest_truncation_surfaces_service_event(
    manager, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = manager.principles
    for i in range(3):
        p = store.create(f"Rule {i}", body="y" * 200)
        store.update_status(p.id, PrincipleStatus.ACCEPTED)
    monkeypatch.setattr("drcode.principles_digest.DIGEST_MAX_CHARS", 250)
    task = manager.create("t", "x")
    fake = _fake_pipeline(ProjectSettings(principles_mode=PrinciplesMode.ON), manager)

    digest = PipelineLayer._principles_digest(fake, task, tester=False)

    assert digest is not None
    assert fake.events and "truncated" in fake.events[0]
    assert "2 of 3" in fake.events[0]


# -- injection into the agent builders ------------------------------------------------


def test_coding_agent_gets_digest_and_read_principle(
    fake_config: Config, project_root: Path
) -> None:
    store = PrincipleStore(project_root)
    ids = _store_with_statuses(store)
    build = build_principles_digest(store)
    assert build is not None
    block = digest_block(build, tester=False)

    for kind in (TaskKind.FEATURE, TaskKind.BUG):
        ag = build_agent(fake_config, kind=kind, principles_digest=block)
        assert "Architecture principles (accepted digest)" in _instructions_text(ag)
        assert ids["accepted"] in _instructions_text(ag)
        assert "read_principle" in _tool_names(ag)

    # Without the digest: neither the block nor the tool (the stage-1
    # behavior for bug/feature agents is preserved).
    for kind in (TaskKind.FEATURE, TaskKind.BUG):
        ag = build_agent(fake_config, kind=kind)
        assert "Architecture principles" not in _instructions_text(ag)
        assert "read_principle" not in _tool_names(ag)


def test_research_agent_keeps_registry_tools(
    fake_config: Config, project_root: Path
) -> None:
    store = PrincipleStore(project_root)
    _store_with_statuses(store)
    build = build_principles_digest(store)
    assert build is not None
    block = digest_block(build, tester=False)

    ag = build_agent(fake_config, kind=TaskKind.RESEARCH, principles_digest=block)
    assert {"list_principles", "read_principle"} <= _tool_names(ag)
    assert "Architecture principles (accepted digest)" in _instructions_text(ag)


def test_tester_agent_gets_digest_and_read_principle(
    fake_config: Config, project_root: Path
) -> None:
    store = PrincipleStore(project_root)
    _store_with_statuses(store)
    build = build_principles_digest(store)
    assert build is not None
    block = digest_block(build, tester=True)

    ag = build_tester_agent(fake_config, principles_digest=block)
    assert "Architecture principles (accepted digest)" in _instructions_text(ag)
    assert "violated_principle" in _instructions_text(ag)
    assert "read_principle" in _tool_names(ag)

    plain = build_tester_agent(fake_config)
    assert "read_principle" not in _tool_names(plain)
    assert "Architecture principles" not in _instructions_text(plain)


# -- the tester's violation verdict ---------------------------------------------------


def _testing_deps(root: Path) -> agent_mod.TesterDeps:
    from drcode.task_manager import TaskManager

    manager = TaskManager(root)
    task = manager.create("t", "x")
    task.pending_input.clear()
    task.status = TaskStatus.TESTING
    manager.storage.save(task)
    return agent_mod.TesterDeps(
        root=root,
        manager=manager,
        task_id=task.id,
        scratch=agent_mod.tools.scratch_dir(task.id),
    )


async def test_violation_requeues_and_logs_searchable_event(
    project_root: Path,
) -> None:
    store = PrincipleStore(project_root)
    ids = _store_with_statuses(store)
    deps = _testing_deps(project_root)
    task = deps.manager.get(deps.task_id)

    message = agent_mod._retry_failed_here(
        deps,
        "violates the small-PR rule: split the module",
        violated_principle=ids["accepted"],
    )

    assert task.status is TaskStatus.QUEUED
    assert task.fix_rounds == 1
    assert [e.text for e in task.pending_input] == [
        "violates the small-PR rule: split the module"
    ]
    # The searchable fact: kind=principle, text "principle violation: <id> <title>".
    violations = [e for e in task.events if e.kind == "principle"]
    assert len(violations) == 1
    assert violations[0].text.startswith("principle violation: ")
    assert ids["accepted"] in violations[0].text
    assert "Small PRs" in violations[0].text
    # The report itself is not duplicated anywhere else.
    assert not any("violates the small-PR rule" in e.text for e in task.events)
    assert "round 2/3" in message


async def test_violation_unknown_id_still_recorded(project_root: Path) -> None:
    store = PrincipleStore(project_root)
    _store_with_statuses(store)
    deps = _testing_deps(project_root)

    agent_mod._retry_failed_here(deps, "broken", violated_principle="deadbeef")

    task = deps.manager.get(deps.task_id)
    violations = [e for e in task.events if e.kind == "principle"]
    assert len(violations) == 1
    assert "principle violation: deadbeef" in violations[0].text
    assert "(unknown principle)" in violations[0].text


async def test_no_violation_argument_no_principle_event(project_root: Path) -> None:
    store = PrincipleStore(project_root)
    _store_with_statuses(store)
    deps = _testing_deps(project_root)

    agent_mod._retry_failed_here(deps, "ordinary failure")

    task = deps.manager.get(deps.task_id)
    assert [e for e in task.events if e.kind == "principle"] == []


async def test_stale_violation_verdict_records_nothing(project_root: Path) -> None:
    store = PrincipleStore(project_root)
    _store_with_statuses(store)
    deps = _testing_deps(project_root)
    task = deps.manager.get(deps.task_id)
    task.status = TaskStatus.ACTIVE
    deps.manager.storage.save(task)

    message = agent_mod._retry_failed_here(deps, "late", violated_principle="anything")

    assert "ignored" in message
    task = deps.manager.get(deps.task_id)
    assert [e for e in task.events if e.kind == "principle"] == []


async def test_set_verification_tool_accepts_violated_principle(
    project_root: Path, fake_config: Config
) -> None:
    """The registered tester tool carries the `violated_principle`
    argument and requeues + records through it (the end-to-end tool
    contract, not just the helper)."""
    from types import SimpleNamespace
    from typing import Any as _Any
    from typing import cast as _cast

    store = PrincipleStore(project_root)
    ids = _store_with_statuses(store)
    deps = _testing_deps(project_root)
    config = Config(project_root=project_root, model="test-model", api_key="sk-test")
    tester = build_tester_agent(config)
    tool = next(
        t
        for t in tester._function_toolset.tools.values()
        if t.name == "set_verification"
    )

    result = tool.function(
        _cast(_Any, SimpleNamespace(deps=deps)),
        success=False,
        retry_here=True,
        report="violates the small-PR rule",
        violated_principle=ids["accepted"],
    )

    task = deps.manager.get(deps.task_id)
    assert task.status is TaskStatus.QUEUED
    assert "round 2/3" in result
    violations = [e for e in task.events if e.kind == "principle"]
    assert len(violations) == 1
    assert violations[0].text.startswith("principle violation: ")
    assert "Small PRs" in violations[0].text


# -- settings hints --------------------------------------------------------------------


def test_hints_need_registry_summary() -> None:
    draft = ProjectSettings(principles_mode=PrinciplesMode.ON)

    # No registry summary: no principles hint either way.
    assert not [
        h for h in task_settings_hints(draft, git_available=True) if "digest" in h.text
    ]


def test_hint_digest_enabled_registry_empty() -> None:
    draft = ProjectSettings(principles_mode=PrinciplesMode.ON)
    empty = PrinciplesRegistrySummary()

    hints = task_settings_hints(draft, git_available=True, principles_registry=empty)

    assert any("enabled, but the registry holds no accepted" in h.text for h in hints)


def test_hint_mode_off_with_principles_dormant() -> None:
    draft = ProjectSettings(principles_mode=PrinciplesMode.OFF)
    registry = PrinciplesRegistrySummary(
        proposed=2, accepted=1, under_review=0, deprecated=1
    )

    hints = task_settings_hints(draft, git_available=True, principles_registry=registry)

    dormant = [h for h in hints if h.severity == "dormant" and "mode=off" in h.text]
    assert len(dormant) == 1
    assert "do NOT act" in dormant[0].text
    assert dormant[0].fix is not None


def test_no_hints_for_auto_with_active_principles() -> None:
    draft = ProjectSettings()  # auto
    registry = PrinciplesRegistrySummary(
        proposed=0, accepted=2, under_review=1, deprecated=0
    )

    hints = task_settings_hints(draft, git_available=True, principles_registry=registry)

    assert not [h for h in hints if "digest" in h.text or "principle" in h.text]


def test_effective_mode_matrix() -> None:
    assert PrinciplesMode.AUTO.effective(False) is False
    assert PrinciplesMode.AUTO.effective(True) is True
    assert PrinciplesMode.ON.effective(False) is True
    assert PrinciplesMode.OFF.effective(True) is False
