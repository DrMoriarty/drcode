"""Tests for the architecture-principle registry (stage 1: the passive
store + the research agent's read-only tools).

Covers: the Principle model + PrincipleStore persistence (atomic per-
principle JSON under `.drcode/architecture/`, corrupted-file backup,
missing-file tolerance, the gitignored status sidecar), the gitignore
carve-out (the principle files themselves stay COMMITTED — only the
`.state.json` sidecars are private), the TaskManager wiring and the
research agent's list_principles/read_principle tools with the baked-in
status-transcription rule.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from drcode import agent as agent_mod
from drcode.agent import AgentDeps
from drcode.config import Config
from drcode.gitignore import GITIGNORE_ENTRIES
from drcode.models import Principle, PrincipleStatus, TaskKind
from drcode.principles import PrincipleStore

ARCH = ".drcode/architecture"


@pytest.fixture
def fake_config() -> Config:
    return Config(project_root=Path.cwd(), model="test-model", api_key="sk-test")


def _tool_names(ag) -> set[str]:
    return {t.name for t in ag._function_toolset.tools.values()}


def _deps(manager, task, root: Path) -> AgentDeps:
    return AgentDeps(
        root=root,
        manager=manager,
        task_id=task.id,
        scratch=agent_mod.tools.scratch_dir(task.id),
    )


def _research_task(manager, title: str = "research"):
    return manager.create(title, "brief", kind=TaskKind.RESEARCH)


# -- Principle model ----------------------------------------------------------


def test_principle_model_defaults() -> None:
    p = Principle(title="One abstraction per module")
    assert p.status is PrincipleStatus.PROPOSED
    assert p.body == ""


def test_principle_summary_line() -> None:
    p = Principle(title="Prefer composition over inheritance")
    assert (
        p.summary_line() == f"[{p.id}] (proposed) Prefer composition over inheritance"
    )


# -- PrincipleStore persistence -------------------------------------------------


def test_store_persists_and_reloads(project_root: Path) -> None:
    store = PrincipleStore(project_root)
    first = store.create("No wildcards in public API", body="be explicit")
    second = store.create("Tests before refactor")

    assert (project_root / ARCH / f"{first.id}.json").exists()
    reloaded = PrincipleStore(project_root)
    assert set(reloaded.principles) == {first.id, second.id}
    assert reloaded.get(first.id).body == "be explicit"
    # Creation order is stable.
    assert [p.id for p in reloaded.load_all()] == [first.id, second.id]


def test_store_corrupted_file_backed_up_never_fatal(project_root: Path) -> None:
    store = PrincipleStore(project_root)
    good = store.create("fine")
    bad = project_root / ARCH / "broken123.json"
    bad.write_text("{not json")

    reloaded = PrincipleStore(project_root)
    assert good.id in reloaded.principles
    assert not bad.exists()
    assert bad.with_suffix(".json.bak").exists()


def test_store_missing_file_is_skipped_not_fatal(project_root: Path) -> None:
    """A principle file deleted from the project by hand must not break
    the store or any consumer: it simply drops out of the registry."""
    store = PrincipleStore(project_root)
    kept = store.create("stays")
    gone = store.create("hand-deleted")
    (project_root / ARCH / f"{gone.id}.json").unlink(missing_ok=True)
    (project_root / ARCH / f"{gone.id}.state.json").unlink(missing_ok=True)

    reloaded = PrincipleStore(project_root)
    assert kept.id in reloaded.principles
    assert gone.id not in reloaded.principles
    # And the store still works afterwards.
    reloaded.create("new one after deletion")
    assert len(reloaded.principles) == 2


def test_store_lists_creation_order(project_root: Path) -> None:
    store = PrincipleStore(project_root)
    a = store.create("first")
    b = store.create("second")
    assert [p.id for p in store.listing()] == [a.id, b.id]


def test_store_listing_hides_deprecated_by_default(project_root: Path) -> None:
    store = PrincipleStore(project_root)
    live = store.create("live rule")
    retired = store.create("old rule")
    store.update_status(retired.id, PrincipleStatus.DEPRECATED)

    assert [p.id for p in store.listing()] == [live.id]
    assert [p.id for p in store.listing(include_deprecated=True)] == [
        live.id,
        retired.id,
    ]


def test_store_status_lives_in_gitignored_sidecar(project_root: Path) -> None:
    store = PrincipleStore(project_root)
    p = store.create("rule", body="the text")
    store.update(p.id, body="the new text")

    main_data = json.loads((project_root / ARCH / f"{p.id}.json").read_text())
    assert main_data["body"] == "the new text"
    # The tracked file carries the content only — no lifecycle state.
    for key in ("status", "updated_at"):
        assert key not in main_data
    state_data = json.loads((project_root / ARCH / f"{p.id}.state.json").read_text())
    assert state_data["status"] == "proposed"

    reloaded = PrincipleStore(project_root)
    assert reloaded.get(p.id).status is PrincipleStatus.PROPOSED


def test_update_status_leaves_tracked_file_untouched(project_root: Path) -> None:
    store = PrincipleStore(project_root)
    p = store.create("auto-review target")
    main_path = project_root / ARCH / f"{p.id}.json"
    before = main_path.read_text()

    store.update_status(p.id, PrincipleStatus.UNDER_REVIEW)
    assert main_path.read_text() == before  # the tracked file did not move
    assert store.get(p.id).status is PrincipleStatus.UNDER_REVIEW
    reloaded = PrincipleStore(project_root)
    assert reloaded.get(p.id).status is PrincipleStatus.UNDER_REVIEW


def test_store_update_rejects_bad_fields_and_values(project_root: Path) -> None:
    store = PrincipleStore(project_root)
    p = store.create("rule")
    with pytest.raises(ValueError, match="unknown principle fields"):
        store.update(p.id, nonexistent=1)
    # Status is volatile: it never moves through the content update —
    # only through update_status (the user's transcription rule).
    with pytest.raises(ValueError, match="unknown principle fields: status"):
        store.update(p.id, status="vanished")
    with pytest.raises(ValueError, match="must be a string"):
        store.update(p.id, body=42)


def test_store_create_strips_empty_title(project_root: Path) -> None:
    store = PrincipleStore(project_root)
    p = store.create("   ")
    assert p.title == "Untitled principle"


# -- gitignore carve-out ----------------------------------------------------------


def test_architecture_sidecar_entry_in_gitignore_entries() -> None:
    assert ".drcode/architecture/*.state.json" in GITIGNORE_ENTRIES


def test_architecture_content_files_not_ignored(project_root: Path) -> None:
    """The carve-out: `.drcode/architecture/*.json` is NOT gitignored —
    the principle files are committed and reach every contributor; only
    the runtime-state sidecar stays private (the mcp-servers.json
    precedent)."""
    (project_root / ".git").mkdir()
    PrincipleStore(project_root)  # __init__ ensures the mask
    text = (project_root / ".gitignore").read_text()
    assert ".drcode/architecture/*.state.json\n" in text
    # No entry swallows the tracked principle files themselves.
    for entry in GITIGNORE_ENTRIES:
        assert entry != ".drcode/architecture/"
        assert entry != ".drcode/architecture/*.json"


def test_architecture_git_check_ignore_semantics(project_root: Path) -> None:
    """Real git check: a committed principle file is NOT ignored, its
    state sidecar IS."""
    subprocess.run(["git", "init", "-q"], cwd=project_root, check=True)
    PrincipleStore(project_root)
    tracked = project_root / ARCH / "abc12345.json"
    sidecar = project_root / ARCH / "abc12345.state.json"
    tracked.write_text("{}\n")
    sidecar.write_text("{}\n")

    def ignored(path: Path) -> bool:
        result = subprocess.run(
            ["git", "check-ignore", "-q", path.relative_to(project_root).as_posix()],
            cwd=project_root,
            check=False,
        )
        return result.returncode == 0

    assert not ignored(tracked)
    assert ignored(sidecar)


# -- TaskManager wiring ----------------------------------------------------------


def test_manager_exposes_principle_store(manager) -> None:
    p = manager.principles.create("Manager-visible rule")
    assert p.id in manager.principles
    assert manager.principles.get(p.id).title == "Manager-visible rule"


# -- principle tools (agent layer) --------------------------------------------------


def test_principle_tools_registered_only_for_research(fake_config: Config) -> None:
    from drcode.agent import build_agent, build_tester_agent

    names = _tool_names(build_agent(fake_config, kind=TaskKind.RESEARCH))
    assert {"list_principles", "read_principle"} <= names

    # Coding agents never see the registry; the tester neither.
    for ag in (
        build_agent(fake_config, kind=TaskKind.FEATURE),
        build_agent(fake_config, kind=TaskKind.BUG),
        build_tester_agent(fake_config),
    ):
        assert not _tool_names(ag) & {"list_principles", "read_principle"}


def test_list_and_read_principle(manager, project_root: Path) -> None:
    store = manager.principles
    live = store.create("Small reviewable PRs", body="Keep every PR under ~400 lines.")
    retired = store.create("SVN workflow")
    store.update_status(retired.id, PrincipleStatus.DEPRECATED)
    task = _research_task(manager)
    deps = _deps(manager, task, project_root)

    listing = agent_mod._list_principles(deps)
    assert live.id in listing and "Small reviewable PRs" in listing
    assert retired.id not in listing  # deprecated hidden by default
    assert "include_deprecated=True" in listing
    # The status rule is baked into the OUTPUT, not only the schema.
    assert "verbatim transcription" in listing

    full = agent_mod._list_principles(deps, include_deprecated=True)
    assert retired.id in full

    details = agent_mod._read_principle(deps, live.id)
    assert "Keep every PR under ~400 lines." in details
    assert "proposed" in details
    assert "verbatim transcription" in details


def test_read_principle_unknown_id_raises(manager, project_root: Path) -> None:
    task = _research_task(manager)
    deps = _deps(manager, task, project_root)
    with pytest.raises(ValueError, match="unknown principle id"):
        agent_mod._read_principle(deps, "nope1234")


def test_read_principle_after_file_deleted_by_hand(manager, project_root: Path) -> None:
    """A principle deleted from disk mid-session reads as an unknown id in
    the tools — a fixable ModelRetry, never a crash."""
    store = manager.principles
    p = store.create("vanishing rule")
    (project_root / ARCH / f"{p.id}.json").unlink()
    (project_root / ARCH / f"{p.id}.state.json").unlink()
    store.load_all()  # refresh from disk: the file is gone
    assert p.id not in store.principles

    task = _research_task(manager)
    deps = _deps(manager, task, project_root)
    listing = agent_mod._list_principles(deps)
    assert p.id not in listing
    with pytest.raises(ValueError, match="unknown principle id"):
        agent_mod._read_principle(deps, p.id)


def test_tool_descriptions_carry_status_rule(fake_config: Config) -> None:
    from drcode.agent import build_agent

    ag = build_agent(fake_config, kind=TaskKind.RESEARCH)
    for name in ("list_principles", "read_principle"):
        tool = ag._function_toolset.tools[name]
        assert "verbatim transcription" in (tool.description or "")


def test_store_has_no_delete(project_root: Path) -> None:
    """Out of scope by design: records are never deleted — a retired
    principle becomes deprecated and stays readable."""
    assert not hasattr(PrincipleStore, "delete")
