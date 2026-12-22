"""Tests for drcode.settings: retention enum and the project settings store."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import pytest

from drcode.server.settings_api import apply_settings_patch, mask_settings
from drcode.settings import (
    RETENTION_OPTIONS,
    STALL_NUDGE_OPTIONS,
    WORKTREE_REMOVAL_OPTIONS,
    WORKTREE_SNAPSHOT_OPTIONS,
    CompletedRetention,
    GitPolicy,
    GitPolicySetting,
    ProjectSettings,
    ProjectSettingsStore,
    StallNudge,
    Verification,
    WorktreeRemoval,
    WorktreeSnapshot,
)

# -- CompletedRetention -------------------------------------------------------


def test_retention_days() -> None:
    assert CompletedRetention.DAYS_7.days == 7
    assert CompletedRetention.DAYS_30.days == 30
    assert CompletedRetention.DAYS_90.days == 90
    assert CompletedRetention.NEVER.days is None


def test_retention_labels() -> None:
    assert CompletedRetention.DAYS_7.label == "after 7 days"
    assert CompletedRetention.DAYS_30.label == "after 30 days"
    assert CompletedRetention.DAYS_90.label == "after 90 days"
    assert CompletedRetention.NEVER.label == "never"


def test_retention_values_stable() -> None:
    # Persisted in settings.json — must not change silently.
    assert CompletedRetention.DAYS_7.value == "7"
    assert CompletedRetention.NEVER.value == "never"


def test_retention_options_order() -> None:
    assert RETENTION_OPTIONS == (
        CompletedRetention.DAYS_7,
        CompletedRetention.DAYS_30,
        CompletedRetention.DAYS_90,
        CompletedRetention.NEVER,
    )


# -- StallNudge ---------------------------------------------------------------


def test_stall_nudge_minutes() -> None:
    assert StallNudge.MIN_15.minutes == 15
    assert StallNudge.MIN_30.minutes == 30
    assert StallNudge.HOUR_1.minutes == 60
    assert StallNudge.HOUR_2.minutes == 120
    assert StallNudge.NEVER.minutes is None


def test_stall_nudge_labels() -> None:
    assert StallNudge.MIN_15.label == "15 min"
    assert StallNudge.MIN_30.label == "30 min"
    assert StallNudge.HOUR_1.label == "1 hour"
    assert StallNudge.HOUR_2.label == "2 hours"
    assert StallNudge.NEVER.label == "never"


def test_stall_nudge_values_stable() -> None:
    # Persisted in settings.json — must not change silently.
    assert StallNudge.MIN_30.value == "30"
    assert StallNudge.HOUR_1.value == "60"
    assert StallNudge.NEVER.value == "never"


def test_stall_nudge_options_order() -> None:
    assert STALL_NUDGE_OPTIONS == (
        StallNudge.MIN_15,
        StallNudge.MIN_30,
        StallNudge.HOUR_1,
        StallNudge.HOUR_2,
        StallNudge.NEVER,
    )


# -- WorktreeRemoval ------------------------------------------------------------


def test_worktree_removal_default() -> None:
    # The historical behaviour: the worktree lives as long as the task.
    assert ProjectSettings().worktree_removal is WorktreeRemoval.ON_DELETE


def test_worktree_removal_labels() -> None:
    assert WorktreeRemoval.ON_DELETE.label == "on task deletion"
    assert WorktreeRemoval.ON_COMPLETION.label == "on task completion"
    assert WorktreeRemoval.NEVER.label == "never"


def test_worktree_removal_values_stable() -> None:
    # Persisted in settings.json — must not change silently.
    assert WorktreeRemoval.ON_DELETE.value == "on_delete"
    assert WorktreeRemoval.ON_COMPLETION.value == "on_completion"
    assert WorktreeRemoval.NEVER.value == "never"


def test_worktree_removal_options_order() -> None:
    assert WORKTREE_REMOVAL_OPTIONS == (
        WorktreeRemoval.ON_DELETE,
        WorktreeRemoval.ON_COMPLETION,
        WorktreeRemoval.NEVER,
    )


def test_store_worktree_removal_roundtrip(project_root: Path) -> None:
    store = ProjectSettingsStore(project_root)
    store.save(ProjectSettings(worktree_removal=WorktreeRemoval.ON_COMPLETION))
    assert store.load().worktree_removal is WorktreeRemoval.ON_COMPLETION
    store.save(ProjectSettings(worktree_removal=WorktreeRemoval.NEVER))
    assert store.load().worktree_removal is WorktreeRemoval.NEVER


# -- WorktreeSnapshot -------------------------------------------------------------


def test_worktree_snapshot_default() -> None:
    # The smart default: the snapshot is insurance only when the run made
    # no commits of its own.
    assert ProjectSettings().worktree_snapshot is WorktreeSnapshot.ONLY_IF_NO_COMMITS


def test_worktree_snapshot_labels() -> None:
    assert WorktreeSnapshot.ALWAYS.label == "always"
    assert WorktreeSnapshot.ONLY_IF_NO_COMMITS.label == "only if no commits"
    assert WorktreeSnapshot.NEVER.label == "never"


def test_worktree_snapshot_values_stable() -> None:
    # Persisted in settings.json — must not change silently.
    assert WorktreeSnapshot.ALWAYS.value == "always"
    assert WorktreeSnapshot.ONLY_IF_NO_COMMITS.value == "only-if-no-commits"
    assert WorktreeSnapshot.NEVER.value == "never"


def test_worktree_snapshot_options_order() -> None:
    assert WORKTREE_SNAPSHOT_OPTIONS == (
        WorktreeSnapshot.ALWAYS,
        WorktreeSnapshot.ONLY_IF_NO_COMMITS,
        WorktreeSnapshot.NEVER,
    )


def test_store_worktree_snapshot_roundtrip(project_root: Path) -> None:
    store = ProjectSettingsStore(project_root)
    store.save(ProjectSettings(worktree_snapshot=WorktreeSnapshot.ALWAYS))
    assert store.load().worktree_snapshot is WorktreeSnapshot.ALWAYS
    store.save(ProjectSettings(worktree_snapshot=WorktreeSnapshot.NEVER))
    assert store.load().worktree_snapshot is WorktreeSnapshot.NEVER


# -- ProjectSettings ------------------------------------------------------------


def test_default_settings() -> None:
    settings = ProjectSettings()
    assert settings.completed_retention is CompletedRetention.DAYS_7
    # A silent agent gets nudged after half an hour by default.
    assert settings.stall_nudge is StallNudge.MIN_30


def test_store_roundtrip(project_root: Path) -> None:
    store = ProjectSettingsStore(project_root)
    settings = ProjectSettings(completed_retention=CompletedRetention.NEVER)
    store.save(settings)

    assert (project_root / ".drcode" / "settings.json").is_file()
    assert store.load() == settings


def test_store_creates_parent_dir(project_root: Path) -> None:
    store = ProjectSettingsStore(project_root / "sub" / "dir")
    store.save(ProjectSettings())
    # Settings live under <root>/.drcode/settings.json; the store must
    # create the whole chain itself.
    assert (project_root / "sub" / "dir" / ".drcode" / "settings.json").is_file()


def test_store_missing_file_returns_defaults(project_root: Path) -> None:
    store = ProjectSettingsStore(project_root)
    assert store.load() == ProjectSettings()


def test_store_corrupted_json_returns_defaults(project_root: Path) -> None:
    path = project_root / ".drcode" / "settings.json"
    path.parent.mkdir(parents=True)
    path.write_text("{broken")
    store = ProjectSettingsStore(project_root)
    assert store.load() == ProjectSettings()


def test_store_invalid_enum_returns_defaults(project_root: Path) -> None:
    path = project_root / ".drcode" / "settings.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"completed_retention": "bogus"}))
    store = ProjectSettingsStore(project_root)
    assert store.load() == ProjectSettings()


def test_store_stall_nudge_roundtrip(project_root: Path) -> None:
    store = ProjectSettingsStore(project_root)
    store.save(ProjectSettings(stall_nudge=StallNudge.HOUR_2))
    assert store.load().stall_nudge is StallNudge.HOUR_2
    # A stale/unknown value must not break the app either.
    (project_root / ".drcode" / "settings.json").write_text(
        json.dumps({"stall_nudge": "3"})
    )
    assert store.load().stall_nudge is StallNudge.MIN_30


def test_store_overwrite(project_root: Path) -> None:
    store = ProjectSettingsStore(project_root)
    store.save(ProjectSettings(completed_retention=CompletedRetention.DAYS_7))
    store.save(ProjectSettings(completed_retention=CompletedRetention.DAYS_90))
    assert store.load().completed_retention is CompletedRetention.DAYS_90


def test_store_save_leaves_no_tmp_files(project_root: Path) -> None:
    store = ProjectSettingsStore(project_root)
    store.save(ProjectSettings())
    assert list(store.path.parent.glob("*.tmp")) == []


# -- Verification / GitPolicy ---------------------------------------------------


def test_default_verification_and_git_policy() -> None:
    settings = ProjectSettings()
    # The historical behavior: tester on, both roles commit + push.
    assert settings.verification is Verification.TESTER
    assert settings.git_policy.tester is GitPolicy.LOCAL
    assert settings.git_policy.research is GitPolicy.LOCAL


def test_verification_values_and_labels() -> None:
    assert Verification.TESTER.value == "tester"
    assert Verification.NONE.value == "none"
    assert Verification.TESTER.label == "tester"
    assert Verification.NONE.label == "none"


def test_git_policy_values_and_labels() -> None:
    # Persisted in settings.json — must not change silently.
    assert GitPolicy.OFF.value == "off"
    assert GitPolicy.LOCAL.value == "local"
    assert GitPolicy.PUSH.value == "push"
    assert GitPolicy.OFF.label == "off"
    assert GitPolicy.LOCAL.label == "commit locally"
    assert GitPolicy.PUSH.label == "commit + push"


def test_git_policy_commits_and_pushes() -> None:
    assert GitPolicy.OFF.commits is False
    assert GitPolicy.LOCAL.commits is True
    assert GitPolicy.PUSH.commits is True
    assert not GitPolicy.OFF.pushes and not GitPolicy.LOCAL.pushes
    assert GitPolicy.PUSH.pushes is True


def test_store_git_policy_roundtrip(project_root: Path) -> None:
    store = ProjectSettingsStore(project_root)
    settings = ProjectSettings(
        verification=Verification.NONE,
        git_policy=GitPolicySetting(tester=GitPolicy.LOCAL, research=GitPolicy.OFF),
    )
    store.save(settings)
    assert store.load() == settings
    # The nested shape lands in the file as an object.
    data = json.loads(store.path.read_text())
    assert data["git_policy"] == {"tester": "local", "research": "off"}
    assert data["verification"] == "none"
    assert "task_finalization" not in data


# -- role_max_tokens -----------------------------------------------------------------


def test_role_max_tokens_default_empty() -> None:
    """No overrides by default: every role inherits (the catalog entry's
    max_tokens or the flat-config default)."""
    assert ProjectSettings().role_max_tokens == {}


def test_store_role_max_tokens_roundtrip(project_root: Path) -> None:
    store = ProjectSettingsStore(project_root)
    settings = ProjectSettings(role_max_tokens={"tester": 32768, "resolver": 16384})
    store.save(settings)
    assert store.load() == settings
    # Persisted as the raw string-keyed dict in settings.json.
    data = json.loads(store.path.read_text())
    assert data["role_max_tokens"] == {"tester": 32768, "resolver": 16384}


def test_role_max_tokens_invalid_entries_dropped() -> None:
    """Unknown role keys and non-positive values are dropped at load —
    a stray entry must not invalidate the whole settings file."""
    settings = ProjectSettings(
        role_max_tokens={
            "tester": 16384,
            "bogus": 4096,  # not an AgentRole value
            "coding": 0,  # not positive
            "resolver": -1,  # not positive
        }
    )
    assert settings.role_max_tokens == {"tester": 16384}


def test_store_role_max_tokens_stale_entries_dropped(
    project_root: Path,
) -> None:
    """The same filtering runs on the raw json layer (the persisted
    file, not just the constructor): unknown keys and non-numeric or
    non-positive values are dropped, valid ones survive."""
    store = _write_raw_settings(
        project_root,
        {"role_max_tokens": {"tester": 16384, "bogus": 7, "coding": 0}},
    )
    loaded = store.load()
    assert loaded.role_max_tokens == {"tester": 16384}


# -- role_request_timeout / compaction_split_giant_prompt ----------------------------


def test_role_request_timeout_default_empty() -> None:
    """No timeout overrides by default: every role keeps the OpenAI SDK
    default (600 s read/write)."""
    assert ProjectSettings().role_request_timeout == {}
    assert ProjectSettings().compaction_split_giant_prompt is False


def test_store_role_request_timeout_roundtrip(project_root: Path) -> None:
    store = ProjectSettingsStore(project_root)
    settings = ProjectSettings(
        role_request_timeout={"compaction": 900},
        compaction_split_giant_prompt=True,
    )
    store.save(settings)
    assert store.load() == settings
    data = json.loads(store.path.read_text())
    assert data["role_request_timeout"] == {"compaction": 900}
    assert data["compaction_split_giant_prompt"] is True


def test_role_request_timeout_invalid_entries_dropped() -> None:
    """Same filtering as role_max_tokens: unknown role keys and
    non-positive values are dropped at load, a typo must not invalidate
    the whole settings file."""
    settings = ProjectSettings(
        role_request_timeout={
            "compaction": 900,
            "bogus": 60,  # not an AgentRole value
            "tester": 0,  # not positive
            "coding": -5,  # not positive
        }
    )
    assert settings.role_request_timeout == {"compaction": 900}


def test_store_role_request_timeout_stale_entries_dropped(
    project_root: Path,
) -> None:
    store = _write_raw_settings(
        project_root,
        {"role_request_timeout": {"compaction": 900, "bogus": 7, "tester": 0}},
    )
    loaded = store.load()
    assert loaded.role_request_timeout == {"compaction": 900}


# -- Legacy task_finalization migration ------------------------------------------


def _write_raw_settings(project_root: Path, data: dict) -> ProjectSettingsStore:
    store = ProjectSettingsStore(project_root)
    store.path.parent.mkdir(parents=True, exist_ok=True)
    store.path.write_text(json.dumps(data))
    return store


@pytest.mark.parametrize(
    ("legacy", "verification", "tester_policy"),
    [
        ("testing_commit", Verification.TESTER, GitPolicy.PUSH),
        ("testing_commit_no_push", Verification.TESTER, GitPolicy.LOCAL),
        ("testing", Verification.TESTER, GitPolicy.OFF),
        ("none", Verification.NONE, GitPolicy.PUSH),
    ],
)
def test_legacy_finalization_migration(
    project_root: Path,
    legacy: str,
    verification: Verification,
    tester_policy: GitPolicy,
) -> None:
    """Each legacy `task_finalization` value maps onto the orthogonal
    fields: the tester policy follows the legacy commit/push combination
    (NONE completes without verification) and the research policy keeps
    its default (local commit)."""
    store = _write_raw_settings(project_root, {"task_finalization": legacy})
    settings = store.load()
    assert settings.verification is verification
    assert settings.git_policy.tester is tester_policy
    assert settings.git_policy.research is GitPolicy.LOCAL
    # Saving writes only the new shape: the legacy key is gone.
    store.save(settings)
    data = json.loads(store.path.read_text())
    assert "task_finalization" not in data


def test_legacy_finalization_migration_unknown_value(
    project_root: Path,
) -> None:
    """An unrecognized legacy value must not corrupt the settings: the
    new fields keep their defaults."""
    store = _write_raw_settings(project_root, {"task_finalization": "bogus"})
    settings = store.load()
    assert settings == ProjectSettings()


def test_legacy_finalization_migration_new_keys_win(project_root: Path) -> None:
    """When the file already carries the new fields, the legacy key is
    dropped and the new values survive untouched."""
    store = _write_raw_settings(
        project_root,
        {
            "task_finalization": "testing",
            "verification": "tester",
            "git_policy": {"tester": "push", "research": "local"},
        },
    )
    settings = store.load()
    assert settings.verification is Verification.TESTER
    assert settings.git_policy.tester is GitPolicy.PUSH
    assert settings.git_policy.research is GitPolicy.LOCAL


def test_git_policy_stale_value_returns_defaults(project_root: Path) -> None:
    """A stale/unknown policy value must not break the app either."""
    store = _write_raw_settings(project_root, {"git_policy": {"tester": "rebase-all"}})
    assert store.load() == ProjectSettings()


# -- task_settings_hints -------------------------------------------------------


def test_hints_parallel_dormant_without_isolation() -> None:
    """parallel_tasks > 1 without worktree isolation is dormant, and its
    fix (a callable the user opts into) enables the isolation."""
    from drcode.settings import TaskIsolation, task_settings_hints

    draft = ProjectSettings(parallel_tasks=3)
    hints = task_settings_hints(draft, git_available=True)
    dormant = [
        h for h in hints if h.severity == "dormant" and "Parallel tasks" in h.text
    ]
    assert len(dormant) == 1
    hint = dormant[0]
    assert hint.fix is not None
    assert hint.fix_label
    hint.fix(draft)
    assert draft.task_isolation is TaskIsolation.WORKTREE


def test_hints_no_parallel_hint_under_isolation() -> None:
    from drcode.settings import TaskIsolation, task_settings_hints

    draft = ProjectSettings(parallel_tasks=3, task_isolation=TaskIsolation.WORKTREE)
    assert not [
        h
        for h in task_settings_hints(draft, git_available=True)
        if "Parallel tasks" in h.text
    ]


def test_parallel_testers_roundtrip(project_root: Path) -> None:
    """parallel_testers defaults to 1 and persists through the store."""
    from drcode.settings import (
        PARALLEL_TESTERS_OPTIONS,
        parallel_testers_label,
    )

    store = ProjectSettingsStore(project_root)
    assert store.load().parallel_testers == 1
    assert PARALLEL_TESTERS_OPTIONS == (1, 2, 3)
    assert parallel_testers_label(1) == "1 tester"
    assert parallel_testers_label(3) == "3 testers"
    settings = ProjectSettings(parallel_testers=3)
    store.save(settings)
    assert ProjectSettingsStore(project_root).load().parallel_testers == 3


def test_hints_parallel_testers_dormant_without_isolation() -> None:
    from drcode.settings import TaskIsolation, task_settings_hints

    draft = ProjectSettings(parallel_testers=2)
    hints = task_settings_hints(draft, git_available=True)
    dormant = [
        h for h in hints if h.severity == "dormant" and "Parallel testers" in h.text
    ]
    assert len(dormant) == 1
    assert dormant[0].fix is not None
    assert dormant[0].fix_label
    dormant[0].fix(draft)
    assert draft.task_isolation is TaskIsolation.WORKTREE


def test_hints_no_parallel_testers_hint_when_single_or_isolated() -> None:
    from drcode.settings import TaskIsolation, task_settings_hints

    for draft in (
        ProjectSettings(),
        ProjectSettings(parallel_testers=3, task_isolation=TaskIsolation.WORKTREE),
    ):
        assert not [
            h
            for h in task_settings_hints(draft, git_available=True)
            if "Parallel testers" in h.text
        ]


def test_hints_tester_git_policy_dormant_under_no_verification() -> None:
    """A non-off tester git policy with verification none is dormant; the
    fix sets the tester policy to off."""
    from drcode.settings import GitPolicy, task_settings_hints

    draft = ProjectSettings(
        verification=Verification.NONE,
        git_policy=GitPolicySetting(tester=GitPolicy.LOCAL),
    )
    hints = task_settings_hints(draft, git_available=True)
    dormant = [h for h in hints if h.severity == "dormant" and "Git (tester)" in h.text]
    assert len(dormant) == 1
    assert dormant[0].fix is not None
    dormant[0].fix(draft)
    assert draft.git_policy.tester is GitPolicy.OFF


def test_hints_tester_git_policy_fine_with_verification() -> None:
    from drcode.settings import task_settings_hints

    draft = ProjectSettings(verification=Verification.TESTER)
    assert task_settings_hints(draft, git_available=True) == []


def test_hints_parked_fields_under_isolation_off() -> None:
    """A configured start branch / non-default removal are inert without
    isolation (dormant); the defaults stay silent."""
    from drcode.settings import WorktreeRemoval, task_settings_hints

    base = ProjectSettings()
    assert task_settings_hints(base, git_available=True) == []

    parked = ProjectSettings(
        isolation_start_branch="main",
        worktree_removal=WorktreeRemoval.NEVER,
        worktree_snapshot=WorktreeSnapshot.NEVER,
    )
    texts = [h.text for h in task_settings_hints(parked, git_available=True)]
    assert any("main" in t for t in texts)
    assert any("Worktree removal" in t for t in texts)
    assert any("Worktree snapshot" in t for t in texts)


def test_hints_worktree_without_git_is_conflict() -> None:
    """Worktree isolation without a git repository is a conflict, not a
    dormant value (it cannot work here at all)."""
    from drcode.settings import TaskIsolation, task_settings_hints

    draft = ProjectSettings(task_isolation=TaskIsolation.WORKTREE)
    hints = task_settings_hints(draft, git_available=False)
    assert [h.severity for h in hints] == ["conflict"]
    # With git available the same draft is clean.
    assert task_settings_hints(draft, git_available=True) == []


# -- task_settings_hints: subagent usage ----------------------------------------


def test_hints_subagents_enabled_never_used() -> None:
    """subagents_* > 0 with a ZERO delegation count is the drcode-bench
    observability hole: the hint must say it outright."""
    from drcode.settings import SubagentUsageSummary, task_settings_hints

    draft = ProjectSettings(subagents_coder=1, subagents_researcher=1)
    usage = SubagentUsageSummary(total_spawns=0, recent_spawns=0)
    hints = task_settings_hints(draft, git_available=True, subagent_usage=usage)
    assert len(hints) == 1
    assert hints[0].severity == "info"
    assert "NEVER" in hints[0].text
    assert hints[0].fix is None  # the user decides — no auto-fix


def test_hints_subagents_enabled_stale_usage() -> None:
    """Used once upon a time, but not in the recent window: a softer hint
    naming the window and the ever-total."""
    from drcode.settings import SubagentUsageSummary, task_settings_hints

    draft = ProjectSettings(subagents_coder=2)
    usage = SubagentUsageSummary(total_spawns=5, recent_spawns=0, recent_days=14)
    hints = task_settings_hints(draft, git_available=True, subagent_usage=usage)
    assert len(hints) == 1
    assert hints[0].severity == "info"
    assert "last 14 days" in hints[0].text
    assert "5" in hints[0].text


def test_hints_subagents_recently_used_is_silent() -> None:
    from drcode.settings import SubagentUsageSummary, task_settings_hints

    draft = ProjectSettings(subagents_coder=1, subagents_researcher=0)
    usage = SubagentUsageSummary(total_spawns=3, recent_spawns=2)
    assert task_settings_hints(draft, git_available=True, subagent_usage=usage) == []


def test_hints_subagents_without_usage_data_is_silent() -> None:
    """No stats handy (None) or subagents off: no hint either way — the
    default draft must stay hint-free."""
    from drcode.settings import SubagentUsageSummary, task_settings_hints

    assert task_settings_hints(ProjectSettings(), git_available=True) == []
    on = ProjectSettings(subagents_coder=1)
    assert task_settings_hints(on, git_available=True) == []
    usage = SubagentUsageSummary(total_spawns=0, recent_spawns=0)
    assert task_settings_hints(on, git_available=True, subagent_usage=usage)


# -- skills_enabled ------------------------------------------------------------------


def test_skills_enabled_default_empty() -> None:
    """No skills enabled by default: every role is off (a skill must never
    enter a prompt the user has not opted in)."""
    assert ProjectSettings().skills_enabled == {}


def test_skills_enabled_junk_dropped_not_raised() -> None:
    """Unknown roles, non-list values, non-string/blank names and
    duplicates are dropped by the validator — a hand-edited settings.json
    must not invalidate the WHOLE file."""
    settings = ProjectSettings(
        skills_enabled={
            "coder": ["deploy", "deploy", "", 42, None],  # type: ignore[list-item]
            "research": "deploy",  # type: ignore[dict-item]
            "tester": ["ok"],
            "resolver": ["nope"],  # not a skill role
            "nonsense-role": ["x"],
        }
    )
    assert settings.skills_enabled == {"coder": ["deploy"], "tester": ["ok"]}


def test_skills_enabled_non_dict_becomes_empty() -> None:
    assert ProjectSettings(skills_enabled="deploy").skills_enabled == {}  # type: ignore[arg-type]
    assert ProjectSettings(skills_enabled=None).skills_enabled == {}  # type: ignore[arg-type]


def test_skills_enabled_names_stripped_and_deduped() -> None:
    settings = ProjectSettings(skills_enabled={"coder": ["  deploy  ", "deploy", "x"]})
    assert settings.skills_enabled == {"coder": ["deploy", "x"]}


def test_store_skills_enabled_roundtrip(project_root: Path) -> None:
    store = ProjectSettingsStore(project_root)
    settings = ProjectSettings(
        skills_enabled={"coder": ["deploy"], "tester": ["check"]}
    )
    store.save(settings)
    loaded = store.load()
    assert loaded.skills_enabled == {"coder": ["deploy"], "tester": ["check"]}


def test_store_skills_enabled_stale_entries_dropped(project_root: Path) -> None:
    """The same filtering runs on the raw json layer: junk keys/values in
    the persisted file never poison the load (and never reset the whole
    file — the other preferences survive)."""
    store = _write_raw_settings(
        project_root,
        {
            "skills_enabled": {
                "coder": ["deploy", 7, ""],
                "weird": ["x"],
                "tester": "not-a-list",
            },
            "max_dev_rounds": 5,
        },
    )
    loaded = store.load()
    assert loaded.skills_enabled == {"coder": ["deploy"]}
    assert loaded.max_dev_rounds == 5


# -- hard_sandbox ---------------------------------------------------------------


def test_hard_sandbox_default_false() -> None:
    """Stage 1 of the hard-sandbox chain: the flag is OFF by default —
    an absent key (an old settings.json) must degrade to False."""
    assert ProjectSettings().hard_sandbox is False


def test_store_hard_sandbox_missing_key_defaults_false(
    project_root: Path,
) -> None:
    store = _write_raw_settings(project_root, {"max_dev_rounds": 5})
    loaded = store.load()
    assert loaded.max_dev_rounds == 5
    assert loaded.hard_sandbox is False


def test_store_hard_sandbox_corrupted_json_defaults_false(
    project_root: Path,
) -> None:
    """A corrupt settings.json degrades to the defaults (principle
    0c5910b6) — hard_sandbox included."""
    path = project_root / ".drcode" / "settings.json"
    path.parent.mkdir(parents=True)
    path.write_text("{broken")
    store = ProjectSettingsStore(project_root)
    assert store.load().hard_sandbox is False


def test_store_hard_sandbox_roundtrip(project_root: Path) -> None:
    store = ProjectSettingsStore(project_root)
    store.save(ProjectSettings(hard_sandbox=True))
    assert store.load().hard_sandbox is True
    store.save(ProjectSettings(hard_sandbox=False))
    assert store.load().hard_sandbox is False


def test_deps_carry_hard_sandbox() -> None:
    """The flag rides the run deps next to network_unrestricted: every
    role's deps dataclass accepts it and defaults to False (the OFF
    default keeps the tool layer byte-for-byte identical)."""
    from typing import Any, cast

    from drcode.agent_build import AgentDeps, ResolverDeps, TesterDeps

    for cls in (AgentDeps, TesterDeps, ResolverDeps):
        deps = cls(
            root=Path("."),
            manager=cast(Any, None),
            task_id="t1",
            scratch=Path("/tmp"),
        )
        assert deps.hard_sandbox is False
        assert deps.network_unrestricted is False
        deps = cls(
            root=Path("."),
            manager=cast(Any, None),
            task_id="t1",
            scratch=Path("/tmp"),
            hard_sandbox=True,
        )
        assert deps.hard_sandbox is True


async def test_hard_sandbox_toggle_in_project_environment_dialog(
    project_root: Path,
) -> None:
    """The Project-environment dialog carries the hard-sandbox toggle
    (project infrastructure — principle 0368257c): it reflects the
    settings value and Apply persists the flipped value."""
    from textual.widgets import Button, RadioButton

    from drcode.tui.app import DrCodeApp
    from drcode.tui.task_settings_dialog import ProjectEnvironmentDialog

    app = DrCodeApp(project_root)
    async with app.run_test() as pilot:
        await pilot.press("escape")  # skip the first-start setup dialog
        await pilot.pause()
        app.action_open_project_environment()
        await pilot.pause()
        dialog = app.screen
        assert isinstance(dialog, ProjectEnvironmentDialog)
        toggle = dialog.query_one("#ts-hard-sandbox", RadioButton)
        assert toggle.value is False
        toggle.value = True
        await pilot.pause()
        assert dialog._draft.hard_sandbox is True
        assert dialog._original.hard_sandbox is False
        dialog.query_one("#ts-apply", Button).press()
        await pilot.pause()
        assert app.settings.hard_sandbox is True
        assert ProjectSettingsStore(project_root).load().hard_sandbox is True


# -- footer button column ------------------------------------------------------


async def test_project_environment_footer_button_column(
    project_root: Path,
) -> None:
    """The footer of the Project-environment dialog is a vertical button
    column hugging the right edge (the #mc-btn-col reference in
    model_setup_app): Cancel above the primary Apply, Apply the lowest
    row pinned to the dialog's bottom edge, and the esc-note stays in
    the footer outside the column."""
    from textual.containers import Horizontal, Vertical
    from textual.widgets import Button

    from drcode.tui.app import DrCodeApp
    from drcode.tui.task_settings_dialog import ProjectEnvironmentDialog

    app = DrCodeApp(project_root)
    async with app.run_test() as pilot:
        await pilot.press("escape")  # skip the first-start setup dialog
        await pilot.pause()
        app.action_open_project_environment()
        await pilot.pause()
        dialog = app.screen
        assert isinstance(dialog, ProjectEnvironmentDialog)
        col = dialog.query_one("#ts-buttons", Vertical)
        assert [b.id for b in col.query(Button)] == ["ts-cancel", "ts-apply"]
        footer = dialog.query_one("#ts-footer", Horizontal)
        assert col.parent is footer
        assert dialog.query_one("#ts-esc-note").parent is footer
        # One blank row between Cancel and Apply; Apply is the column's
        # last row and the docked footer pins it to the dialog's bottom
        # edge (the content area inside the border/padding).
        apply_btn = dialog.query_one("#ts-apply", Button)
        cancel_btn = dialog.query_one("#ts-cancel", Button)
        assert apply_btn.region.y == cancel_btn.region.y + 2
        assert (
            apply_btn.region.y + apply_btn.region.height
            == dialog.query_one("#ts-dialog").content_region.bottom
        )


# -- resolver_autostart ---------------------------------------------------------


def test_resolver_autostart_default_false() -> None:
    """The autostart checkbox is OFF by default: every AUTOMATIC resolver
    trigger stays a silent no-op until the user opts in (the manual
    A / a path is never gated, so the human path always works)."""
    assert ProjectSettings().resolver_autostart is False


def test_store_resolver_autostart_roundtrip(project_root: Path) -> None:
    store = ProjectSettingsStore(project_root)
    store.save(ProjectSettings(resolver_autostart=True))
    assert store.load().resolver_autostart is True
    store.save(ProjectSettings(resolver_autostart=False))
    assert store.load().resolver_autostart is False


def test_store_resolver_autostart_missing_key_defaults_false(
    project_root: Path,
) -> None:
    """An old settings.json without the key degrades to the default
    (principle 0c5910b6), not to an error."""
    store = _write_raw_settings(project_root, {"max_dev_rounds": 5})
    loaded = store.load()
    assert loaded.max_dev_rounds == 5
    assert loaded.resolver_autostart is False


def test_resolver_autostart_survives_copy_task_settings() -> None:
    """The Agent-runtime dialog applies its draft through the shared
    field-by-field merge — the new flag must be among the copied fields
    or Apply would silently drop it."""
    from drcode.tui.task_settings_dialog import copy_task_settings

    dst = ProjectSettings()
    src = ProjectSettings(resolver_autostart=True)
    copy_task_settings(dst, src)
    assert dst.resolver_autostart is True
    dst = ProjectSettings(resolver_autostart=True)
    copy_task_settings(dst, ProjectSettings())
    assert dst.resolver_autostart is False


async def test_resolver_autostart_toggle_in_agent_runtime_dialog(
    project_root: Path,
) -> None:
    """The Agent-runtime dialog carries the ts-resolver-autostart toggle
    right after the Verification one: it reflects the settings value and
    Apply persists the flipped value through copy_task_settings."""
    from textual.widgets import Button, RadioButton

    from drcode.tui.app import DrCodeApp
    from drcode.tui.task_settings_dialog import AgentRuntimeDialog

    app = DrCodeApp(project_root)
    async with app.run_test() as pilot:
        await pilot.press("escape")  # skip the first-start setup dialog
        await pilot.pause()
        app.action_open_agent_runtime()
        await pilot.pause()
        dialog = app.screen
        assert isinstance(dialog, AgentRuntimeDialog)
        toggle = dialog.query_one("#ts-resolver-autostart", RadioButton)
        assert toggle.value is False
        toggle.value = True
        await pilot.pause()
        assert dialog._draft.resolver_autostart is True
        assert dialog._original.resolver_autostart is False
        dialog.query_one("#ts-apply", Button).press()
        await pilot.pause()
        assert app.settings.resolver_autostart is True
        assert ProjectSettingsStore(project_root).load().resolver_autostart is True


# -- local_network_allow ------------------------------------------------------


def test_local_network_allow_roundtrip(project_root: Path) -> None:
    store = ProjectSettingsStore(project_root)
    assert store.load().local_network_allow == []
    store.save(ProjectSettings(local_network_allow=["192.168.97.0/24", "orb.local"]))
    loaded = ProjectSettingsStore(project_root).load()
    assert loaded.local_network_allow == ["192.168.97.0/24", "orb.local"]


def test_local_network_allow_junk_does_not_reset_file(project_root: Path) -> None:
    path = project_root / ".drcode" / "settings.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                "stall_nudge": StallNudge.HOUR_2.value,
                "local_network_allow": [
                    " 192.168.97.0/24 ",
                    "192.168.97.0/24",
                    "0.0.0.0/0",
                    "10.0.0.0/8",
                    "local",
                    "garbage entry",
                    42,
                    "ORB.local.",
                ],
            }
        )
    )
    loaded = ProjectSettingsStore(project_root).load()
    assert loaded.stall_nudge is StallNudge.HOUR_2
    assert loaded.local_network_allow == ["192.168.97.0/24", "orb.local"]


def test_local_network_allow_non_list_becomes_empty(project_root: Path) -> None:
    path = project_root / ".drcode" / "settings.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps({"stall_nudge": StallNudge.HOUR_2.value, "local_network_allow": 5})
    )
    loaded = ProjectSettingsStore(project_root).load()
    assert loaded.stall_nudge is StallNudge.HOUR_2
    assert loaded.local_network_allow == []


# -- the web settings surface (GET/PATCH /settings round-trips) --------------
#
# The REST handlers of server/settings_api.py are thin over these two
# functions: GET is `mask_settings(live)`, PATCH is
# `apply_settings_patch(live, patch)` + a save. A round-trip here is
# therefore the exact GET→PATCH→GET semantics the web client exercises.

#: Every field the settings web surface gained with the TUI-parity wave
#: (environment cluster + agent-runtime cluster): (field, PATCH value,
#: the value the next GET must carry).
WEB_SURFACE_FIELDS: list[tuple[str, object, object]] = [
    # -- environment (the TUI Project-environment dialog) -------------------
    ("parallel_testers", 3, 3),
    ("worktree_removal", "on_completion", WorktreeRemoval.ON_COMPLETION),
    ("worktree_snapshot", "never", WorktreeSnapshot.NEVER),
    ("isolation_start_branch", "main", "main"),
    ("keep_awake", False, False),
    ("mcp_enabled", True, True),
    ("hard_sandbox", True, True),
    ("principles_mode", "on", "on"),
    # -- agent runtime (the TUI Agent-runtime dialog) -----------------------
    (
        "local_network_allow",
        ["orb.local", "192.168.97.0/24"],
        ["orb.local", "192.168.97.0/24"],
    ),
    ("eviction_hint", True, True),
    ("auto_context_unloading", True, True),
    ("todo_tail", True, True),
    ("background_compaction", True, True),
    ("thinking_keep_recent_turns", 12, 12),
    ("compaction_resume_min_tokens", 25000, 25000),
    ("stall_nudge", "60", "60"),
    ("tool_batch_limit", 16, 16),
    ("task_sizer", "on", "on"),
    ("redact_secrets_on_completion", False, False),
    # -- voice (the TUI voice-dialog parity; voice_api_key is a SECRET
    #    field — masked by mask_settings, covered separately below) -----
    ("voice_api_url", "http://audio.local/v1", "http://audio.local/v1"),
    ("voice_asr_model", "x5-asr/x5-asr-large", "x5-asr/x5-asr-large"),
    ("voice_tts_model", "x5-tts/tts-1", "x5-tts/tts-1"),
    ("voice_tts_voice", "alloy", "alloy"),
    ("voice_tts_completed", True, True),
    ("voice_tts_tester_failed", True, True),
    ("voice_tts_queue_empty", True, True),
    ("voice_tts_clarification", True, True),
    ("voice_language", "ru", "ru"),
]


@pytest.mark.parametrize(("field", "value", "expected"), WEB_SURFACE_FIELDS)
def test_web_patch_get_round_trip_preserves_value(
    field: str, value: object, expected: object
) -> None:
    """PATCH → GET → PATCH → GET: every newly surfaced field survives the
    masked-dump round-trip the web client performs (its save echoes the
    fresh GET dump as the next seed)."""
    live = ProjectSettings()
    apply_settings_patch(live, {field: value})
    first = mask_settings(live)
    assert first[field] == expected
    # The echo path: a client PATCHes the value it just read back.
    live2 = ProjectSettings()
    apply_settings_patch(live2, {field: first[field]})
    assert mask_settings(live2)[field] == expected


def test_web_patch_degrades_junk_field_not_the_rest() -> None:
    """The degrade-validators fire per field on a PATCH: junk in one
    field lands on that field's default (the same rule a hand-edited
    settings.json follows) and never resets the OTHER fields — the
    0c5910b6 discipline over the REST surface."""
    live = ProjectSettings()
    apply_settings_patch(live, {"stall_nudge": "120", "keep_awake": False})
    apply_settings_patch(live, {"tool_batch_limit": "banana"})
    assert live.tool_batch_limit == 8  # the default, not a crash
    assert live.stall_nudge is StallNudge.HOUR_2  # neighbours untouched
    assert live.keep_awake is False
    apply_settings_patch(live, {"thinking_keep_recent_turns": "x"})
    assert live.thinking_keep_recent_turns == 0
    assert live.stall_nudge is StallNudge.HOUR_2


def test_web_patch_unknown_field_is_refused_nothing_written() -> None:
    """A typo'd field name is a 400-shaped ValueError and the live
    settings stay byte-identical (the patch validates as a whole before
    anything is assigned)."""
    live = ProjectSettings()
    before = live.model_dump()
    with pytest.raises(ValueError, match="unknown settings field"):
        apply_settings_patch(live, {"paralel_tasks": 3})
    assert live.model_dump() == before


def test_web_patch_junk_enum_is_refused_nothing_written() -> None:
    """A value no validator accepts (a junk enum string) raises — and the
    live object keeps its previous state (the PATCH validates before it
    assigns)."""
    live = ProjectSettings()
    apply_settings_patch(live, {"keep_awake": False})
    with pytest.raises(ValueError, match="invalid settings update"):
        apply_settings_patch(live, {"stall_nudge": "banana"})
    assert live.keep_awake is False


def test_store_web_surface_fields_roundtrip(project_root: Path) -> None:
    """The whole newly surfaced cluster survives the atomic store write
    (the PATCH handler's save path)."""
    settings = ProjectSettings(
        parallel_testers=2,
        worktree_removal=WorktreeRemoval.ON_COMPLETION,
        worktree_snapshot=WorktreeSnapshot.NEVER,
        isolation_start_branch="main",
        keep_awake=False,
        mcp_enabled=True,
        hard_sandbox=True,
        local_network_allow=["192.168.97.0/24", "orb.local"],
        eviction_hint=True,
        auto_context_unloading=True,
        todo_tail=True,
        background_compaction=True,
        thinking_keep_recent_turns=6,
        compaction_resume_min_tokens=30000,
        stall_nudge=StallNudge.NEVER,
        tool_batch_limit=32,
    )
    ProjectSettingsStore(project_root).save(settings)
    loaded = ProjectSettingsStore(project_root).load()
    assert loaded.parallel_testers == 2
    assert loaded.worktree_removal is WorktreeRemoval.ON_COMPLETION
    assert loaded.worktree_snapshot is WorktreeSnapshot.NEVER
    assert loaded.isolation_start_branch == "main"
    assert loaded.keep_awake is False
    assert loaded.mcp_enabled is True
    assert loaded.hard_sandbox is True
    assert loaded.local_network_allow == ["192.168.97.0/24", "orb.local"]
    assert loaded.eviction_hint is True
    assert loaded.auto_context_unloading is True
    assert loaded.todo_tail is True
    assert loaded.background_compaction is True
    assert loaded.thinking_keep_recent_turns == 6
    assert loaded.compaction_resume_min_tokens == 30000
    assert loaded.stall_nudge is StallNudge.NEVER
    assert loaded.tool_batch_limit == 32


# -- the user-level provider catalog + chains REST surface -----------------------------
#
# The web counterpart of the TUI ModelCatalogScreen / AgentChainsScreen:
# GET|PUT /settings/providers (wholesale save, api_key masked to the
# "***" sentinel — an echoed sentinel keeps the STORED key), POST
# /settings/providers/check + /fetch-models (the connection probe and
# the /models discovery over the DRAFT values, exercised here through
# httpx.MockTransport — the suite never touches the real network) and
# GET|PUT /settings/chains (the per-role ordered fallback chains, at
# most 3 references per role). All of it rides the SAME UserModelsStore
# the TUI writes (one file, atomic tmp+os.replace, .bak degradation).

import httpx
import pytest
from aiohttp.test_utils import TestClient, TestServer

from drcode import agent_model
from drcode.providers import (
    ModelEntry,
    Provider,
    UserModelsConfig,
    UserModelsStore,
)
from drcode.server import settings_api
from drcode.server.web import WebContext, make_app

CATALOG_AUTH = {"Authorization": "Bearer test-token"}


@pytest.fixture
async def catalog_client(manager):
    """The server app over a bare WebContext: the catalog surface needs
    no settings wiring (the user-level store resolves its own path —
    the conftest sandbox redirects it to the tmp config dir)."""
    ctx = WebContext(token="test-token", manager=manager)
    server = TestServer(make_app(ctx))
    client = TestClient(server)
    await client.start_server()
    yield client
    await client.close()


def _catalog_path(user_config_dir) -> Path:
    return user_config_dir / "models.json"


def _seed_provider(user_config_dir, **over) -> None:
    raw = {
        "name": "p1",
        "base_url": "http://x/v1",
        "api_key": "sk-stored-1",
        "models": [{"id": "m1", "max_context_tokens": 1000}],
    }
    raw.update(over)
    UserModelsStore().save(UserModelsConfig(providers=[Provider.model_validate(raw)]))


async def test_providers_get_masks_api_key(catalog_client, user_config_dir) -> None:
    UserModelsStore().save(
        UserModelsConfig(
            providers=[
                Provider(
                    name="p1",
                    base_url="http://x/v1",
                    api_key="sk-secret",
                    models=[ModelEntry(id="m1")],
                ),
                Provider(name="empty", base_url="http://y/v1", api_key=""),
            ]
        )
    )
    resp = await catalog_client.get("/settings/providers", headers=CATALOG_AUTH)
    assert resp.status == 200
    payload = await resp.json()
    keys = {p["name"]: p["api_key"] for p in payload["providers"]}
    # A non-empty key is masked; an empty one stays "" (the client can
    # tell "unset" from "hidden") — the settings-secrets discipline.
    assert keys == {"p1": "***", "empty": ""}
    assert payload["warning"] is None


async def test_providers_put_roundtrip_and_sentinel_keeps_stored_key(
    catalog_client, user_config_dir
) -> None:
    _seed_provider(user_config_dir)
    # A client echoing the GET dump back: the masked sentinel travels,
    # the STORED plaintext key survives on disk.
    resp = await catalog_client.put(
        "/settings/providers",
        headers=CATALOG_AUTH,
        json={
            "providers": [
                {
                    "name": "p1",
                    "base_url": "http://x/v1",
                    "api_key": "***",
                    "models": [{"id": "m1", "max_context_tokens": 131072}],
                }
            ]
        },
    )
    assert resp.status == 200
    body = await resp.json()
    assert body["providers"][0]["api_key"] == "***"
    disk = json.loads(_catalog_path(user_config_dir).read_text())
    assert disk["providers"][0]["api_key"] == "sk-stored-1"
    assert disk["providers"][0]["models"][0]["max_context_tokens"] == 131072
    # An empty string IS a deliberate clear.
    resp = await catalog_client.put(
        "/settings/providers",
        headers=CATALOG_AUTH,
        json={
            "providers": [
                {"name": "p1", "base_url": "http://x/v1", "api_key": "", "models": []}
            ]
        },
    )
    assert resp.status == 200
    disk = json.loads(_catalog_path(user_config_dir).read_text())
    assert disk["providers"][0]["api_key"] == ""
    # A NEW provider with a stray sentinel degrades to an empty key
    # (nothing is stored under that name yet).
    resp = await catalog_client.put(
        "/settings/providers",
        headers=CATALOG_AUTH,
        json={
            "providers": [{"name": "new", "base_url": "http://z/v1", "api_key": "***"}]
        },
    )
    assert resp.status == 200
    disk = json.loads(_catalog_path(user_config_dir).read_text())
    assert disk["providers"][0]["api_key"] == ""


async def test_providers_put_wholesale_keeps_chains(
    catalog_client, user_config_dir
) -> None:
    """The provider list is replaced wholesale; the fallback chains are
    PUT /settings/chains' property and survive untouched."""
    _seed_provider(user_config_dir)
    resp = await catalog_client.put(
        "/settings/chains",
        headers=CATALOG_AUTH,
        json={"chains": {"coding": ["p1/m1", "p1/m2"]}},
    )
    assert resp.status == 200
    resp = await catalog_client.put(
        "/settings/providers",
        headers=CATALOG_AUTH,
        json={
            "providers": [
                {
                    "name": "p1",
                    "base_url": "http://x/v1",
                    "api_key": "***",
                    "models": [],
                }
            ]
        },
    )
    assert resp.status == 200
    resp = await catalog_client.get("/settings/chains", headers=CATALOG_AUTH)
    assert (await resp.json())["chains"]["coding"] == ["p1/m1", "p1/m2"]


async def test_providers_put_validates(catalog_client, user_config_dir) -> None:
    cases = [
        # duplicate names — the "<provider>/<model>" ref format breaks
        (
            {
                "providers": [
                    {"name": "dup", "base_url": "http://a/v1"},
                    {"name": "dup", "base_url": "http://b/v1"},
                ]
            },
            "duplicate provider name(s): dup",
        ),
        # a provider without base_url
        (
            {"providers": [{"name": "p", "base_url": ""}]},
            "name and base_url must not be empty",
        ),
        # a slash in the name (the ref-format separator)
        (
            {"providers": [{"name": "a/b", "base_url": "http://x/v1"}]},
            "must not contain",
        ),
        # not a list / unknown body key
        ({"providers": "nope"}, "providers must be a list"),
        ({"unknown": 1}, "unknown provider field(s): unknown"),
    ]
    for body, detail in cases:
        resp = await catalog_client.put(
            "/settings/providers", headers=CATALOG_AUTH, json=body
        )
        assert resp.status == 400, body
        assert detail in (await resp.json())["error"]
    # Nothing was written by any refused PUT.
    assert not _catalog_path(user_config_dir).exists()


def _mock_transport(handler) -> httpx.MockTransport:
    return httpx.MockTransport(handler)


@pytest.fixture
def patched_probe(monkeypatch):
    """Route the check endpoint's real probe_model through a
    MockTransport (the network-mock discipline: only stubs travel)."""

    def install(handler):
        seen: dict[str, object] = {}

        def transport_handler(request: httpx.Request) -> httpx.Response:
            seen["url"] = str(request.url)
            seen["auth"] = request.headers.get("Authorization")
            return handler(request)

        real = agent_model.probe_model

        async def patched(
            model,
            base_url,
            api_key,
            *,
            timeout=5.0,
            health_check_url="",
            _transport=None,
        ):
            return await real(
                model,
                base_url,
                api_key,
                timeout=timeout,
                health_check_url=health_check_url,
                _transport=_mock_transport(transport_handler),
            )

        monkeypatch.setattr(agent_model, "probe_model", patched)
        return seen

    return install


@pytest.fixture
def patched_fetch(monkeypatch):
    """The same seam for fetch_models."""

    def install(handler):
        seen: dict[str, object] = {}

        def transport_handler(request: httpx.Request) -> httpx.Response:
            seen["url"] = str(request.url)
            seen["auth"] = request.headers.get("Authorization")
            return handler(request)

        real = agent_model.fetch_models

        async def patched(base_url, api_key, *, timeout=10.0, _transport=None):
            return await real(
                base_url,
                api_key,
                timeout=timeout,
                _transport=_mock_transport(transport_handler),
            )

        monkeypatch.setattr(agent_model, "fetch_models", patched)
        return seen

    return install


async def test_providers_check_probes_with_stored_key(
    catalog_client, user_config_dir, patched_probe
) -> None:
    """With a model id the endpoint ladder runs (probe_model); the
    mask sentinel in the draft body resolves to the STORED key."""
    _seed_provider(user_config_dir)
    seen = patched_probe(
        lambda request: httpx.Response(
            200, json={"data": [{"id": "m1"}]}, request=request
        )
    )
    resp = await catalog_client.post(
        "/settings/providers/check",
        headers=CATALOG_AUTH,
        json={
            "name": "p1",
            "base_url": "http://x/v1",
            "api_key": "***",
            "model": "m1",
        },
    )
    assert resp.status == 200
    body = await resp.json()
    assert body["ok"] is True
    assert body["checked_url"]
    assert seen["auth"] == "Bearer sk-stored-1"


async def test_providers_check_reports_failure_as_result(
    catalog_client, user_config_dir, patched_probe
) -> None:
    _seed_provider(user_config_dir)

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    patched_probe(handler)
    resp = await catalog_client.post(
        "/settings/providers/check",
        headers=CATALOG_AUTH,
        json={"name": "p1", "base_url": "http://x/v1", "api_key": "***", "model": "m1"},
    )
    assert resp.status == 200
    body = await resp.json()
    assert body["ok"] is False
    assert "unavailable" in body["detail"]


async def test_providers_check_without_model_counts_models(
    catalog_client, user_config_dir, patched_fetch
) -> None:
    """The no-model branch (the TUI's fresh-provider check): a
    reachability probe through the /models discovery."""
    _seed_provider(user_config_dir)
    patched_fetch(
        lambda request: httpx.Response(
            200,
            json={"data": [{"id": "a"}, {"id": "b"}]},
            request=request,
        )
    )
    resp = await catalog_client.post(
        "/settings/providers/check",
        headers=CATALOG_AUTH,
        json={"name": "p1", "base_url": "http://x/v1", "api_key": "***"},
    )
    body = await resp.json()
    assert body == {"ok": True, "detail": "", "checked_url": "", "models": 2}


async def test_providers_fetch_models_returns_entries(
    catalog_client, user_config_dir, patched_fetch
) -> None:
    _seed_provider(user_config_dir)
    patched_fetch(
        lambda request: httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": "m2",
                        "max_model_len": 4096,
                        "pricing": {"prompt": "0.5", "completion": "1.0"},
                    },
                    {"id": "m1"},
                ]
            },
            request=request,
        )
    )
    resp = await catalog_client.post(
        "/settings/providers/fetch-models",
        headers=CATALOG_AUTH,
        json={"name": "p1", "base_url": "http://x/v1", "api_key": "***"},
    )
    assert resp.status == 200
    models = (await resp.json())["models"]
    assert [m["id"] for m in models] == ["m2", "m1"]
    assert models[0]["max_context_tokens"] == 4096
    # The merge into the draft is the CLIENT's job: the catalog on disk
    # is untouched by a discovery.
    disk = json.loads(_catalog_path(user_config_dir).read_text())
    assert [m["id"] for m in disk["providers"][0]["models"]] == ["m1"]


async def test_providers_fetch_models_failure_is_400(
    catalog_client, user_config_dir, patched_fetch
) -> None:
    _seed_provider(user_config_dir)
    patched_fetch(lambda request: httpx.Response(401, json={}, request=request))
    resp = await catalog_client.post(
        "/settings/providers/fetch-models",
        headers=CATALOG_AUTH,
        json={"name": "p1", "base_url": "http://x/v1", "api_key": "***"},
    )
    assert resp.status == 400
    assert "auth failed" in (await resp.json())["error"]


async def test_chains_put_roundtrip_and_cap(catalog_client, user_config_dir) -> None:
    resp = await catalog_client.put(
        "/settings/chains",
        headers=CATALOG_AUTH,
        json={"chains": {"coding": ["a/1", "b/2"]}},
    )
    assert resp.status == 200
    body = await resp.json()
    assert body["chains"]["coding"] == ["a/1", "b/2"]
    assert body["max"] == 3
    disk = json.loads(_catalog_path(user_config_dir).read_text())
    assert disk["defaults"]["coding"] == ["a/1", "b/2"]
    # A role absent from the map is untouched.
    await catalog_client.put(
        "/settings/chains",
        headers=CATALOG_AUTH,
        json={"chains": {"tester": ["t/1"]}},
    )
    resp = await catalog_client.get("/settings/chains", headers=CATALOG_AUTH)
    chains = (await resp.json())["chains"]
    assert chains["coding"] == ["a/1", "b/2"]
    assert chains["tester"] == ["t/1"]
    # An empty list clears the chain (absence, the loader's normal form).
    await catalog_client.put(
        "/settings/chains", headers=CATALOG_AUTH, json={"chains": {"coding": []}}
    )
    resp = await catalog_client.get("/settings/chains", headers=CATALOG_AUTH)
    assert (await resp.json())["chains"]["coding"] == []


async def test_chains_put_validates(catalog_client, user_config_dir) -> None:
    cases = [
        (
            {"chains": {"coding": ["a/1", "b/2", "c/3", "d/4"]}},
            "at most 3 models per role",
        ),
        ({"chains": {"subagent": ["a/1"]}}, "no user-level chain"),
        ({"chains": {"wat": ["a/1"]}}, "unknown agent role"),
        ({"chains": {"coding": "a/1"}}, "must be a list of references"),
        ({"chains": {"coding": ["nopair"]}}, "invalid model slot"),
        ({"chains": {"coding": [42]}}, 'must be a "provider/model" reference'),
        ({"unknown": 1}, "unknown chain field(s): unknown"),
    ]
    for body, detail in cases:
        resp = await catalog_client.put(
            "/settings/chains", headers=CATALOG_AUTH, json=body
        )
        assert resp.status == 400, body
        assert detail in (await resp.json())["error"]
    assert not _catalog_path(user_config_dir).exists()


async def test_providers_get_degrades_on_corrupt_file(
    catalog_client, user_config_dir
) -> None:
    """A corrupt models.json never 500s: the store degrades to an empty
    catalog and the warning is surfaced for the UI (principle 0c5910b6);
    a PUT over the debris rebuilds the file."""
    path = _catalog_path(user_config_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{corrupt json")
    resp = await catalog_client.get("/settings/providers", headers=CATALOG_AUTH)
    assert resp.status == 200
    payload = await resp.json()
    assert payload["providers"] == []
    assert payload["warning"] and "ignored" in payload["warning"]
    resp = await catalog_client.put(
        "/settings/providers",
        headers=CATALOG_AUTH,
        json={"providers": [{"name": "p", "base_url": "http://x/v1"}]},
    )
    assert resp.status == 200
    resp = await catalog_client.get("/settings/providers", headers=CATALOG_AUTH)
    payload = await resp.json()
    assert [p["name"] for p in payload["providers"]] == ["p"]
    assert payload["warning"] is None


# -- the voice check surface (POST /settings/voice/check|tts-test) ------------
#
# The web counterpart of the TUI voice dialog's Check button: the ASR
# probe (GET /models) + the test voicing (the check-passed phrase
# synthesized on the draft TTS model, base64 WAV back). The routes probe
# the DRAFT field values (unsaved edits are checkable); the masked
# voice_api_key sentinel resolves to the STORED key; every network touch
# goes through the _voice_client factory seam → httpx.MockTransport (the
# network-mock discipline — no real API access anywhere).


@pytest.fixture
async def voice_client(manager, project_root):
    """The server app with the settings infrastructure wired (the voice
    check routes need the live settings object + the store)."""
    store = ProjectSettingsStore(project_root)
    ctx = WebContext(
        token="test-token",
        manager=manager,
        settings=store.load(),
        settings_store=store,
    )
    server = TestServer(make_app(ctx))
    client = TestClient(server)
    await client.start_server()
    yield client
    await client.close()


@pytest.fixture
def patched_voice_client(monkeypatch):
    """Route the voice check routes' audio client through a
    MockTransport: the seam is settings_api._voice_client (the handlers'
    only client factory). The install returns a `seen` dict carrying the
    config the factory received and every request's url/auth."""

    def install(handler):
        from drcode.voice import VoiceClient

        seen: dict[str, Any] = {}

        def transport_handler(request: httpx.Request) -> httpx.Response:
            seen["url"] = str(request.url)
            seen["auth"] = request.headers.get("Authorization")
            return handler(request)

        def factory(config: Any) -> Any:
            seen["config"] = config
            return VoiceClient(config, transport=httpx.MockTransport(transport_handler))

        monkeypatch.setattr(settings_api, "_voice_client", factory)
        return seen

    return install


async def test_voice_check_probes_draft_and_resolves_stored_key(
    voice_client, patched_voice_client
) -> None:
    # The stored key goes in through the very PATCH surface the web
    # client uses; the live settings object the server holds is the same
    # instance, so the sentinel resolution sees it.
    resp = await voice_client.patch(
        "/settings", headers=CATALOG_AUTH, json={"voice_api_key": "stored-voice-key"}
    )
    assert resp.status == 200
    seen = patched_voice_client(
        lambda request: httpx.Response(200, json={"data": [{"id": "m1"}, {"id": "m2"}]})
    )
    resp = await voice_client.post(
        "/settings/voice/check",
        headers=CATALOG_AUTH,
        json={
            "api_url": "http://audio.local/v1",
            "api_key": "***",
            "asr_model": "x5-asr/x5-asr-large",
            "tts_model": "",
            "tts_voice": "",
            "language": "ru",
        },
    )
    assert resp.status == 200
    assert await resp.json() == {"ok": True, "detail": "OK — 2 models available"}
    # the DRAFT values probed; the masked sentinel resolved to the
    # STORED key, never sent as a literal "***"
    assert seen["url"] == "http://audio.local/v1/models"
    assert seen["auth"] == "Bearer stored-voice-key"
    assert seen["config"].asr_model == "x5-asr/x5-asr-large"


async def test_voice_check_empty_key_falls_back_to_catalog(
    voice_client, user_config_dir, patched_voice_client
) -> None:
    """An empty (cleared) explicit key rides the same resolution the
    announcements use: the user-catalog provider whose host matches the
    audio URL lends its token."""
    UserModelsStore().save(
        UserModelsConfig(
            providers=[
                Provider(
                    name="x5",
                    base_url="http://audio.local:8000/aigw/v1",
                    api_key="catalog-token",
                    models=[],
                )
            ]
        )
    )
    seen = patched_voice_client(lambda request: httpx.Response(200, json={}))
    resp = await voice_client.post(
        "/settings/voice/check",
        headers=CATALOG_AUTH,
        json={"api_url": "http://audio.local:8000/v1", "api_key": ""},
    )
    assert resp.status == 200
    assert (await resp.json())["ok"] is True
    assert seen["auth"] == "Bearer catalog-token"


async def test_voice_check_failure_is_a_result_not_an_error(
    voice_client, patched_voice_client
) -> None:
    """A failed probe answers ok:false + detail over HTTP 200 (the
    providers/check shape): the client renders it, the server stays
    stateless."""
    patched_voice_client(lambda request: httpx.Response(401, json={"error": "no"}))
    resp = await voice_client.post(
        "/settings/voice/check",
        headers=CATALOG_AUTH,
        json={"api_url": "http://audio.local/v1"},
    )
    assert resp.status == 200
    payload = await resp.json()
    assert payload["ok"] is False
    assert payload["detail"] == "HTTP 401"


async def test_voice_check_without_url_is_a_400(voice_client) -> None:
    resp = await voice_client.post(
        "/settings/voice/check", headers=CATALOG_AUTH, json={"asr_model": "x"}
    )
    assert resp.status == 400
    assert "api_url is required" in (await resp.json())["error"]


async def test_voice_tts_test_returns_base64_wav(
    voice_client, patched_voice_client
) -> None:
    wav = b"RIFF24\x00\x00\x00WAVEfake-wav-bytes"
    seen = patched_voice_client(lambda request: httpx.Response(200, content=wav))
    resp = await voice_client.post(
        "/settings/voice/tts-test",
        headers=CATALOG_AUTH,
        json={
            "api_url": "http://audio.local/v1",
            "tts_model": "x5-tts/tts-1",
            "tts_voice": "alloy",
            "language": "en",
        },
    )
    assert resp.status == 200
    payload = await resp.json()
    # the check-passed confirmation phrase, in the picked language, as
    # base64 WAV for the browser's Audio element (the server has no
    # speakers)
    assert payload["ok"] is True
    assert payload["phrase"] == ("Voice connection check passed, everything is fine")
    assert base64.b64decode(payload["audio"]) == wav
    assert seen["url"] == "http://audio.local/v1/audio/speech"
    assert seen["config"].tts_voice == "alloy"


async def test_voice_tts_test_russian_phrase(
    voice_client, patched_voice_client
) -> None:
    patched_voice_client(lambda request: httpx.Response(200, content=b"RIFF"))
    resp = await voice_client.post(
        "/settings/voice/tts-test",
        headers=CATALOG_AUTH,
        json={
            "api_url": "http://audio.local/v1",
            "tts_model": "tts-1",
            "language": "ru",
        },
    )
    payload = await resp.json()
    assert payload["ok"] is True
    assert payload["phrase"] == "Проверка голосового соединения пройдена, всё хорошо"


async def test_voice_tts_test_synthesis_failure_is_a_result(
    voice_client, patched_voice_client
) -> None:
    """A failed synthesis is ok:false + detail over HTTP 200 (the
    announcement never kills the check flow); the phrase still travels
    so the client can show what was attempted."""
    patched_voice_client(lambda request: httpx.Response(500, text="boom"))
    resp = await voice_client.post(
        "/settings/voice/tts-test",
        headers=CATALOG_AUTH,
        json={
            "api_url": "http://audio.local/v1",
            "tts_model": "tts-1",
            "language": "ru",
        },
    )
    assert resp.status == 200
    payload = await resp.json()
    assert payload["ok"] is False
    assert "500" in payload["detail"]
    assert payload["phrase"] == "Проверка голосового соединения пройдена, всё хорошо"
    assert payload["audio"] is None


async def test_voice_tts_test_without_model_is_a_400(voice_client) -> None:
    resp = await voice_client.post(
        "/settings/voice/tts-test",
        headers=CATALOG_AUTH,
        json={"api_url": "http://audio.local/v1"},
    )
    assert resp.status == 400
    assert "tts_model is required" in (await resp.json())["error"]


async def test_voice_check_without_settings_shell_refused(catalog_client) -> None:
    """A bare server shell (no settings infrastructure) refuses both
    voice routes with the uniform 501 — nothing touches any store."""
    for path in ("/settings/voice/check", "/settings/voice/tts-test"):
        resp = await catalog_client.post(
            path, headers=CATALOG_AUTH, json={"api_url": "http://x/v1"}
        )
        assert resp.status == 501, path


async def test_settings_patch_voice_sentinel_keeps_stored_key(
    voice_client, project_root
) -> None:
    """The voice_api_key secret round-trips like github_token: a PATCH
    carrying the GET mask sentinel keeps the STORED key (a client
    echoing the dump back must not clobber what it cannot see); an empty
    string IS a deliberate clear."""
    resp = await voice_client.patch(
        "/settings", headers=CATALOG_AUTH, json={"voice_api_key": "stored-voice-key"}
    )
    assert resp.status == 200
    assert (await resp.json())["voice_api_key"] == "***"
    resp = await voice_client.patch(
        "/settings", headers=CATALOG_AUTH, json={"voice_api_key": "***"}
    )
    assert resp.status == 200
    stored = ProjectSettingsStore(project_root).load()
    assert stored.voice_api_key == "stored-voice-key"
    resp = await voice_client.patch(
        "/settings", headers=CATALOG_AUTH, json={"voice_api_key": ""}
    )
    assert resp.status == 200
    assert ProjectSettingsStore(project_root).load().voice_api_key == ""


def test_mask_settings_masks_voice_api_key() -> None:
    assert (
        mask_settings(ProjectSettings(voice_api_key="sk-voice"))["voice_api_key"]
        == "***"
    )
    assert mask_settings(ProjectSettings())["voice_api_key"] == ""
