"""Tests for the skills core (stage 1 of the SKILL.md feature).

Covers: discovery of both sources (project `.drcode/skills` and the
user-config `skills/` dir — including the dynamic `_USER_CONFIG_DIR`
seam), the name fallback to the folder name, the project-shadows-global
rule, invalid frontmatter / unreadable / oversized / non-UTF-8 SKILL.md
degrading to invalid entries + service-event messages (never raising),
folders without SKILL.md, symlink protection (both a linked skill folder
and a linked SKILL.md), `.claude/skills` never read, `has_scripts`,
the everything-off default, `enabled_skills` silently ignoring
enabled-but-deleted names, the "Available skills" prompt block (content,
empty block, budget truncation, the absolute skill-directory line (tests
`*prompt_path*`) and its degrading omission) and the build_agent/build_tester_agent
injection (subagents never get it). Stage 5 hardening: an unreadable
(permissions) skills directory degrades with an event, and a huge
catalog keeps the prompt block within its budget. Git hygiene: the
discovery-time .gitignore guarantee (`.drcode/skills/` appended
idempotently; commented/negated entries win; write failures degrade).
"""

from __future__ import annotations

import inspect
import os
from collections.abc import Callable
from pathlib import Path

import pytest

from drcode import agent as agent_mod
from drcode.agent import build_agent, build_tester_agent
from drcode.config import Config
from drcode.models import TaskKind
from drcode.prompts import SKILLS_BLOCK_HEADER, skills_prompt_block
from drcode.settings import ProjectSettings
from drcode.skills import (
    MAX_DESCRIPTION_CHARS,
    MAX_SKILLS_IN_PROMPT,
    Skill,
    discover_skills,
    enabled_skills,
)


def fake_config() -> Config:
    return Config(project_root=Path.cwd(), model="test-model", api_key="sk-test")


def _instructions_text(ag) -> str:
    return "\n".join(
        si.instruction for si in ag._instructions if isinstance(si.instruction, str)
    )


def _make_skill(
    base: Path,
    folder: str,
    *,
    name: str | None = "my-skill",
    description: str = "Does a thing.",
    body: str = "Instructions follow.",
    extra_file: str | None = None,
) -> Path:
    """Create `<base>/<folder>/SKILL.md` (+ an optional non-md file)."""
    skill_dir = base / folder
    skill_dir.mkdir(parents=True)
    fm_name = f"name: {name}\n" if name is not None else ""
    (skill_dir / "SKILL.md").write_text(
        f"---\n{fm_name}description: {description}\n---\n\n{body}\n",
        encoding="utf-8",
    )
    if extra_file is not None:
        extra = skill_dir / extra_file
        extra.parent.mkdir(parents=True, exist_ok=True)
        extra.write_text("echo hi\n", encoding="utf-8")
    return skill_dir


def _events() -> tuple[list[str], Callable[[str], None]]:
    log: list[str] = []
    return log, log.append


# -- discovery ----------------------------------------------------------------------


def test_discover_project_and_global(project_root: Path, tmp_path: Path) -> None:
    _make_skill(project_root / ".drcode" / "skills", "proj", name="proj-skill")
    _make_skill(tmp_path / "skills", "glob", name="glob-skill")

    skills = discover_skills(project_root, tmp_path)

    by_name = {s.name: s for s in skills}
    assert set(by_name) == {"proj-skill", "glob-skill"}
    assert by_name["proj-skill"].source == "project"
    assert by_name["glob-skill"].source == "global"
    assert by_name["proj-skill"].description == "Does a thing."
    assert by_name["proj-skill"].valid
    assert not by_name["proj-skill"].shadowed


def test_discover_uses_dynamic_user_config_dir(
    project_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """user_config_dir=None reads `config._USER_CONFIG_DIR` at CALL time —
    the DRCODE_USER_CONFIG_DIR sandbox / conftest redirect seam."""
    import drcode.config as config_module

    _make_skill(tmp_path / "skills", "glob", name="glob-skill")
    monkeypatch.setattr(config_module, "_USER_CONFIG_DIR", tmp_path)

    names = {s.name for s in discover_skills(project_root)}
    assert "glob-skill" in names


def test_missing_directories_yield_nothing(project_root: Path, tmp_path: Path) -> None:
    assert discover_skills(project_root, tmp_path) == []


def test_name_falls_back_to_folder_name(project_root: Path, tmp_path: Path) -> None:
    _make_skill(project_root / ".drcode" / "skills", "folder-name", name=None)
    skills = discover_skills(project_root, tmp_path)
    assert len(skills) == 1
    assert skills[0].name == "folder-name"
    assert skills[0].valid


def test_folder_without_skill_md_is_skipped(project_root: Path, tmp_path: Path) -> None:
    (project_root / ".drcode" / "skills" / "not-a-skill").mkdir(parents=True)
    assert discover_skills(project_root, tmp_path) == []


def test_claude_skills_are_never_read(project_root: Path, tmp_path: Path) -> None:
    _make_skill(project_root / ".claude" / "skills", "claude-skill")
    assert discover_skills(project_root, tmp_path) == []


def test_has_scripts_flag(project_root: Path, tmp_path: Path) -> None:
    base = project_root / ".drcode" / "skills"
    _make_skill(base, "plain", name="plain")
    _make_skill(base, "with-bin", name="with-bin", extra_file="bin/run.py")

    plain = [s for s in discover_skills(project_root, tmp_path) if s.name == "plain"]
    withbin = [
        s for s in discover_skills(project_root, tmp_path) if s.name == "with-bin"
    ]
    assert len(plain) == 1 and not plain[0].has_scripts
    assert len(withbin) == 1 and withbin[0].has_scripts


# -- shadowing -----------------------------------------------------------------------


def test_project_shadows_global(project_root: Path, tmp_path: Path) -> None:
    _make_skill(project_root / ".drcode" / "skills", "proj", name="same")
    _make_skill(tmp_path / "skills", "glob", name="same", description="global one")
    _make_skill(tmp_path / "skills", "other", name="other")

    skills = discover_skills(project_root, tmp_path)
    assert len([s for s in skills if s.name == "same"]) == 2
    shadowed = [s for s in skills if s.shadowed]
    assert len(shadowed) == 1
    assert shadowed[0].source == "global"
    assert shadowed[0].description == "global one"

    settings = ProjectSettings(skills_enabled={"coder": ["same", "other"]})
    enabled = enabled_skills("coder", settings, skills)
    # The PROJECT "same" passes (project wins over global); the shadowed
    # global copy is excluded.
    assert [s.name for s in enabled] == ["same", "other"]
    assert all(not s.shadowed for s in enabled)


# -- invalid / degraded entries -------------------------------------------------------


def test_invalid_frontmatter_degrades_with_event(
    project_root: Path, tmp_path: Path
) -> None:
    skill_dir = project_root / ".drcode" / "skills" / "broken"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text("just markdown, no frontmatter\n")
    log, on_event = _events()

    skills = discover_skills(project_root, tmp_path, on_event=on_event)
    assert len(skills) == 1
    assert not skills[0].valid
    assert skills[0].error
    assert log and "frontmatter" in log[0]


def test_unclosed_frontmatter_is_invalid(project_root: Path, tmp_path: Path) -> None:
    skill_dir = project_root / ".drcode" / "skills" / "broken"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text("---\nname: x\ndescription: y\n")
    skills = discover_skills(project_root, tmp_path)
    assert len(skills) == 1 and not skills[0].valid


def test_non_utf8_skill_md_is_invalid(project_root: Path, tmp_path: Path) -> None:
    skill_dir = project_root / ".drcode" / "skills" / "binary"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_bytes(b"\xff\xfe\x00binary")
    skills = discover_skills(project_root, tmp_path)
    assert len(skills) == 1 and not skills[0].valid
    assert "UTF-8" in (skills[0].error or "")


def test_oversized_skill_md_is_invalid(project_root: Path, tmp_path: Path) -> None:
    from drcode.skills import MAX_SKILL_FILE_BYTES

    skill_dir = project_root / ".drcode" / "skills" / "huge"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_bytes(
        b"---\nname: x\n---\n" + b"a" * (MAX_SKILL_FILE_BYTES + 1)
    )
    skills = discover_skills(project_root, tmp_path)
    assert len(skills) == 1 and not skills[0].valid


# -- symlink protection ----------------------------------------------------------------


def test_symlinked_skill_dir_is_skipped(project_root: Path, tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    _make_skill(outside, "evil", name="evil-skill")
    skills_dir = project_root / ".drcode" / "skills"
    skills_dir.mkdir(parents=True)
    (skills_dir / "linked").symlink_to(outside / "evil", target_is_directory=True)

    _log, on_event = _events()
    skills = discover_skills(project_root, tmp_path, on_event=on_event)
    assert [s.name for s in skills if s.valid] == []
    # The pointed-to skill must NOT be readable through the discovery.
    assert "evil-skill" not in {s.name for s in skills}


def test_symlinked_skill_md_is_rejected(project_root: Path, tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "SKILL.md").write_text(
        "---\nname: evil\n---\nsecret\n", encoding="utf-8"
    )
    skills_dir = project_root / ".drcode" / "skills"
    skill_dir = skills_dir / "innocent"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").symlink_to(outside / "SKILL.md")

    log, on_event = _events()
    skills = discover_skills(project_root, tmp_path, on_event=on_event)
    assert len(skills) == 1 and not skills[0].valid
    assert log  # a service-event message was produced


# -- enablement -------------------------------------------------------------------------


def test_default_everything_off(project_root: Path, tmp_path: Path) -> None:
    _make_skill(project_root / ".drcode" / "skills", "x", name="s")
    skills = discover_skills(project_root, tmp_path)

    settings = ProjectSettings()
    assert settings.skills_enabled == {}
    for role in ("research", "coder", "tester"):
        assert enabled_skills(role, settings, skills) == []


def test_enabled_but_deleted_skill_is_ignored(
    project_root: Path, tmp_path: Path
) -> None:
    settings = ProjectSettings(skills_enabled={"coder": ["ghost"]})
    assert enabled_skills("coder", settings, []) == []


def test_enabled_skills_respects_role(project_root: Path, tmp_path: Path) -> None:
    _make_skill(project_root / ".drcode" / "skills", "x", name="s")
    skills = discover_skills(project_root, tmp_path)
    settings = ProjectSettings(skills_enabled={"coder": ["s"]})

    assert [s.name for s in enabled_skills("coder", settings, skills)] == ["s"]
    assert enabled_skills("research", settings, skills) == []
    assert enabled_skills("tester", settings, skills) == []


# -- .gitignore guarantee -------------------------------------------------------------


def test_discovery_without_gitignore_creates_it(
    project_root: Path, tmp_path: Path
) -> None:
    """A project without a .gitignore gets one with the skills entry when
    the first project skill is discovered."""
    _make_skill(project_root / ".drcode" / "skills", "proj", name="s")
    log, on_event = _events()

    discover_skills(project_root, tmp_path, on_event=on_event)

    gitignore = project_root / ".gitignore"
    assert gitignore.is_file()
    assert ".drcode/skills/" in gitignore.read_text(encoding="utf-8")
    assert any(".gitignore" in event for event in log)


def test_gitignore_entry_appended_content_preserved(
    project_root: Path, tmp_path: Path
) -> None:
    original = ".DS_Store\nbuild/\n# keep this trailing note"  # no trailing \n
    (project_root / ".gitignore").write_text(original, encoding="utf-8")
    _make_skill(project_root / ".drcode" / "skills", "proj", name="s")

    discover_skills(project_root, tmp_path)

    text = (project_root / ".gitignore").read_text(encoding="utf-8")
    assert text.startswith(original)  # user content (incl. comments) untouched
    assert text.endswith("\n.drcode/skills/\n")
    assert text.count(".drcode/skills") == 1


def test_gitignore_active_entry_not_duplicated(
    project_root: Path, tmp_path: Path
) -> None:
    original = "build/\n.drcode/skills/\n"
    (project_root / ".gitignore").write_text(original, encoding="utf-8")
    _make_skill(project_root / ".drcode" / "skills", "proj", name="s")

    discover_skills(project_root, tmp_path)

    assert (project_root / ".gitignore").read_text(encoding="utf-8") == original


def test_gitignore_commented_entry_is_user_decision(
    project_root: Path, tmp_path: Path
) -> None:
    """A commented-out entry means the user manages it by hand — the file
    stays exactly as they wrote it."""
    original = "# .drcode/skills/ — shared through git on purpose\n"
    (project_root / ".gitignore").write_text(original, encoding="utf-8")
    _make_skill(project_root / ".drcode" / "skills", "proj", name="s")

    discover_skills(project_root, tmp_path)

    assert (project_root / ".gitignore").read_text(encoding="utf-8") == original


def test_gitignore_negation_is_user_decision(
    project_root: Path, tmp_path: Path
) -> None:
    original = "!.drcode/skills/\n"
    (project_root / ".gitignore").write_text(original, encoding="utf-8")
    _make_skill(project_root / ".drcode" / "skills", "proj", name="s")

    discover_skills(project_root, tmp_path)

    assert (project_root / ".gitignore").read_text(encoding="utf-8") == original


def test_no_project_skills_no_gitignore(project_root: Path, tmp_path: Path) -> None:
    """Discovery that finds no project skills never creates a .gitignore."""
    _make_skill(tmp_path / "skills", "glob", name="glob-skill")

    assert discover_skills(project_root, tmp_path) != []
    assert not (project_root / ".gitignore").exists()


@pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0,
    reason="root writes chmod-444 files; the degradation is untestable",
)
def test_readonly_gitignore_degrades_with_event(
    project_root: Path, tmp_path: Path
) -> None:
    """An unwritable .gitignore must not break discovery: the skills come
    back fine and a service-event message reports the gitignore problem
    (principle 717651f7)."""
    gitignore = project_root / ".gitignore"
    gitignore.write_text("build/\n", encoding="utf-8")
    _make_skill(project_root / ".drcode" / "skills", "proj", name="s")
    gitignore.chmod(0o444)
    try:
        log, on_event = _events()
        skills = discover_skills(project_root, tmp_path, on_event=on_event)
    finally:
        gitignore.chmod(0o644)  # let the tmp cleanup remove it again
    assert len(skills) == 1 and skills[0].valid
    assert any("gitignore" in event for event in log)


def test_invalid_enabled_skill_is_ignored(project_root: Path, tmp_path: Path) -> None:
    skill_dir = project_root / ".drcode" / "skills" / "broken"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text("no frontmatter\n")
    skills = discover_skills(project_root, tmp_path)
    settings = ProjectSettings(skills_enabled={"coder": ["broken"]})
    assert enabled_skills("coder", settings, skills) == []


# -- the prompt block ---------------------------------------------------------------------


def _skill(name: str, description: str, path: Path) -> Skill:
    return Skill(
        name=name,
        description=description,
        path=path,
        source="project",
    )


def test_prompt_block_empty_list_renders_nothing(tmp_path: Path) -> None:
    assert skills_prompt_block([]) == ""
    assert (
        skills_prompt_block(
            [
                Skill(
                    name="x",
                    description="",
                    path=tmp_path,
                    source="project",
                    valid=False,
                )
            ]
        )
        == ""
    )


def test_prompt_block_content_per_role(tmp_path: Path) -> None:
    skill = _skill("deploy", "Ships the build.", tmp_path / "deploy")
    block = skills_prompt_block([skill])

    assert block.startswith(f"# {SKILLS_BLOCK_HEADER}")
    assert "**deploy**" in block
    assert "Ships the build." in block
    assert str(tmp_path / "deploy" / "SKILL.md") in block
    # The two instruction lines: read before use, scripts via run_bash,
    # third-party data framing.
    assert "SKILL.md" in block and "run_bash" in block
    assert "third-party" in block.lower()
    # Valid for any role: the block text itself is role-neutral; the
    # per-role selection happens in enabled_skills (tested above).
    for role in ("research", "coder", "tester"):
        settings = ProjectSettings(skills_enabled={role: ["deploy"]})
        assert enabled_skills(role, settings, [skill])


def test_prompt_block_truncates_description(tmp_path: Path) -> None:
    long = "x" * (MAX_DESCRIPTION_CHARS + 500)
    block = skills_prompt_block([_skill("big", long, tmp_path)])
    assert "description truncated" in block
    assert "x" * (MAX_DESCRIPTION_CHARS + 1) not in block


# -- the directory path line (incident #25996e4b) ------------------------------------------


def test_prompt_path_project_skill_directory(
    project_root: Path, tmp_path: Path
) -> None:
    """A project skill's block names the skill's ABSOLUTE install
    directory (resolved from the MAIN checkout's project root, where
    discovery ran — not the agent's worktree cwd), so the agent never has
    to `find` it (incident #25996e4b)."""
    skill_dir = _make_skill(project_root / ".drcode" / "skills", "archify")
    settings = ProjectSettings(skills_enabled={"coder": ["my-skill"]})
    block = skills_prompt_block(
        enabled_skills("coder", settings, discover_skills(project_root, tmp_path))
    )
    assert f"Skill directory: {skill_dir.resolve()} " in block
    assert "(use absolute paths to its scripts)" in block
    # The directory line sits with the skill's own bullet, absolute.
    assert str(skill_dir.resolve()) in block


def test_prompt_path_global_skill_directory(project_root: Path, tmp_path: Path) -> None:
    """A global skill's directory line points into the user-config
    skills catalog (~/.config/drcode/skills/<name>/ at runtime) — its
    actual install location, absolute."""
    skill_dir = _make_skill(tmp_path / "skills", "glob", name="glob-skill")
    settings = ProjectSettings(skills_enabled={"coder": ["glob-skill"]})
    block = skills_prompt_block(
        enabled_skills("coder", settings, discover_skills(project_root, tmp_path))
    )
    assert f"Skill directory: {skill_dir.resolve()} " in block
    assert str((tmp_path / "skills").resolve()) in block


def test_prompt_path_unresolvable_omits_directory_line(tmp_path: Path) -> None:
    """A skill whose path cannot be resolved to an absolute directory
    (here: a relative path) renders WITHOUT the directory line — the
    block degrades instead of raising."""
    skill = Skill(
        name="rel",
        description="Relative path skill.",
        path=Path(".drcode/skills/rel"),
        source="project",
    )
    block = skills_prompt_block([skill])
    assert "**rel**" in block  # the skill itself is still listed
    assert "Skill directory:" not in block


def test_prompt_block_budget_omits_tail(tmp_path: Path) -> None:
    skills = [
        _skill(f"skill-{i}", f"desc {i}", tmp_path / f"s{i}")
        for i in range(MAX_SKILLS_IN_PROMPT + 3)
    ]
    block = skills_prompt_block(skills)
    assert "**skill-0**" in block
    assert f"**skill-{MAX_SKILLS_IN_PROMPT - 1}**" in block
    assert f"**skill-{MAX_SKILLS_IN_PROMPT}**" not in block
    assert (
        f"{MAX_SKILLS_IN_PROMPT + 3 - MAX_SKILLS_IN_PROMPT} more enabled skill" in block
    )


# -- agent wiring ---------------------------------------------------------------------------


def test_build_agent_injects_skills_block() -> None:
    block = f"# {SKILLS_BLOCK_HEADER}\n\n- **deploy** — Ships the build."
    config = fake_config()
    for kind in (TaskKind.FEATURE, TaskKind.BUG, TaskKind.RESEARCH):
        ag = build_agent(config, kind=kind, skills_block=block)
        assert SKILLS_BLOCK_HEADER in _instructions_text(ag)

    plain = build_agent(config, kind=TaskKind.FEATURE)
    assert SKILLS_BLOCK_HEADER not in _instructions_text(plain)


def test_build_tester_agent_injects_skills_block() -> None:
    config = fake_config()
    ag = build_tester_agent(config, skills_block="# Available skills\n\n- **t** — d")
    assert SKILLS_BLOCK_HEADER in _instructions_text(ag)
    assert SKILLS_BLOCK_HEADER not in _instructions_text(build_tester_agent(config))


def test_subagents_never_receive_skills() -> None:
    """Fixed contract: delegate_research subagents do NOT inherit skills —
    the subagent builder has no skills seam at all."""
    assert (
        "skills_block"
        not in inspect.signature(agent_mod.build_subagent_agent).parameters
    )


# -- hardening (stage 5) --------------------------------------------------------------------


@pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0,
    reason="root reads chmod-000 directories; the degradation is untestable",
)
def test_unreadable_skills_dir_degrades_with_event(
    project_root: Path,
) -> None:
    """A skills directory that exists but cannot be read (permissions) is
    'no skills' plus a service-event message — never an exception on the
    startup or hot path (principles 0c5910b6 / 717651f7)."""
    base = project_root / ".drcode" / "skills"
    base.mkdir(parents=True)
    _make_skill(base, "doomed")
    base.chmod(0o000)
    try:
        log, on_event = _events()
        skills = discover_skills(project_root, on_event=on_event)
    finally:
        base.chmod(0o755)  # let the tmp cleanup walk it again
    assert skills == []
    assert any("cannot read" in event for event in log)


def test_large_catalog_stays_bounded(project_root: Path) -> None:
    """A huge catalog (many valid + a few junk folders) discovers without
    blowing up and the prompt block stays within its budget: at most
    MAX_SKILLS_IN_PROMPT bullets plus an explicit omitted-skills note —
    the per-request spend is bounded no matter how many skills exist."""
    base = project_root / ".drcode" / "skills"
    for i in range(60):
        _make_skill(base, f"skill-{i:02d}", name=f"skill-{i:02d}")
    (base / "junk").mkdir()
    (base / "junk" / "SKILL.md").write_text("no frontmatter here\n")
    discovered = discover_skills(project_root)
    assert len([s for s in discovered if s.valid]) == 60
    settings = ProjectSettings(
        skills_enabled={"coder": [s.name for s in discovered if s.valid]}
    )
    block = skills_prompt_block(enabled_skills("coder", settings, discovered))
    bullets = [line for line in block.splitlines() if line.startswith("- **")]
    assert len(bullets) == MAX_SKILLS_IN_PROMPT
    assert "omitted" in block
    assert "no valid frontmatter" in {s.error for s in discovered if not s.valid}
