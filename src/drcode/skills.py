"""Custom agent skills (SKILL.md folders) — discovery, gating, budget.

A skill is a FOLDER holding a ``SKILL.md`` (YAML frontmatter with ``name``
and ``description``, then free markdown) plus optional references and
scripts (``references/*.md``, ``bin/*.py``, …). The agent consumes a skill
with the EXISTING tools — it reads ``SKILL.md`` via ``read_file`` and runs
scripts via ``run_bash`` — so this module only discovers skills, resolves
which ones are enabled for a role and reports them; no new tools.

Sources (ONLY these two; ``.claude/skills`` is deliberately never read):

- project: ``<project>/.drcode/skills/<name>/``
- global:  ``<user-config-dir>/skills/<name>/`` — resolved through the SAME
  user-config-dir seam as ``drcode.config`` / ``drcode.providers``
  (``config._USER_CONFIG_DIR``, read dynamically at call time), so the
  ``DRCODE_USER_CONFIG_DIR`` sandbox of ``run_bash`` children and the
  conftest redirect both work unchanged.

A project skill with the same name as a global one SHADOWS it (project
wins); the shadowed global entry is still returned, flagged
``shadowed=True`` — the UI (stage 2) wants to show the overlap, the
prompt block simply skips shadowed entries.

Everything here degrades, never raises (principles 0c5910b6 / 717651f7):
a missing directory is "no skills", an unreadable or oversized
``SKILL.md``, broken frontmatter or a symlink escaping the skills tree
produce an INVALID ``Skill`` entry (``valid=False`` with a human-readable
``error``) and — when the caller supplies ``on_event`` — a service-event
message, instead of an exception that would kill a run or the startup.

Enablement lives in ``ProjectSettings.skills_enabled`` (a per-role map of
skill names; everything is OFF by default). :func:`enabled_skills` is the
single gating helper: only skills that EXIST, are VALID, are NOT shadowed
and are enabled for the role pass; an enabled-but-deleted (or invalid)
name is silently ignored.

INHERITANCE: subagents explicitly do NOT inherit skills. The
``delegate_research`` subagents' prompts are built without a skills block
(``agent_build.build_subagent_agent`` receives none and has no parameter
for one) — a parent's enabled skills stay the parent's own context,
unless a future stage opts a role in explicitly.

GIT HYGIENE: when a discovery pass finds project skills,
:func:`ensure_skills_gitignored` idempotently adds ``.drcode/skills/``
to the project's ``.gitignore`` (commented/negated user entries win;
errors degrade to an event) — skills are machine-local by default and
task worktree checkouts must not pick them up unpredictably.

Cold start: the module imports only stdlib plus the (already-loaded,
stdlib-only-resolved) ``drcode.config`` for the user-config-dir seam; no
pydantic_ai, textual, tree-sitter or network code is touched.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from . import config
from .settings import ProjectSettings

# Subdirectory of the user config dir holding global skills (next to
# models.json / drcode.json).
GLOBAL_SKILLS_DIRNAME = "skills"

# The per-role keys of ProjectSettings.skills_enabled (duplicated as
# literals — settings.py must not import providers.py, and skills.py keeps
# its import surface minimal the same way).
ROLE_KEYS: tuple[str, ...] = ("research", "coder", "tester")

# Prompt budget (docs/context-defaults.md decision table): at most this
# many enabled skills are listed in the "Available skills" block, and a
# description is truncated to this many characters (marked with an
# explicit "truncated" note, never a silent cut).
MAX_SKILLS_IN_PROMPT = 8
MAX_DESCRIPTION_CHARS = 200

# A SKILL.md larger than this is treated as invalid (misplaced garbage,
# not a skill) rather than read into memory.
MAX_SKILL_FILE_BYTES = 64 * 1024

SKILL_FILENAME = "SKILL.md"

# The .gitignore entry that keeps project skills out of git: project
# skills are personal/machine-local by default (they are untracked
# today, which makes task worktree checkouts unpredictable — incident
# #25996e4b); a user who wants to share skills through git removes or
# edits this line themselves.
SKILLS_GITIGNORE_ENTRY = ".drcode/skills/"


@dataclass(frozen=True)
class Skill:
    """One discovered skill folder.

    ``name`` comes from the frontmatter, falling back to the folder name
    when the frontmatter omits it. ``path`` is the skill's (resolved,
    absolute) folder; ``SKILL.md`` sits at ``path / SKILL.md``.
    ``source`` is ``"project"`` or ``"global"``; ``shadowed`` marks a
    global skill overridden by a same-name project one. ``valid=False``
    means the folder was skipped as a skill (``error`` says why) — such
    entries never reach a prompt. ``has_scripts`` reports files other
    than ``*.md`` anywhere inside the folder (informational: the prompt
    block does not depend on it).
    """

    name: str
    description: str
    path: Path
    source: str  # "project" | "global"
    shadowed: bool = False
    valid: bool = True
    error: str | None = None
    has_scripts: bool = False

    @property
    def skill_md_path(self) -> Path:
        """Absolute path of the skill's SKILL.md (what the prompt block
        publishes for ``read_file``)."""
        return self.path / SKILL_FILENAME


def _parse_frontmatter(text: str) -> dict[str, str] | None:
    """Parse the YAML frontmatter of a SKILL.md — ONLY the flat scalar
    keys drcode needs (``name``, ``description``; ``license``/``metadata``
    and nested blocks are ignored). Returns None when the file carries no
    (or an unclosed) frontmatter block; a YAML dependency is deliberately
    not pulled in for two string fields."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return None
    end = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end = i
            break
    if end is None:
        return None
    fields: dict[str, str] = {}
    for line in lines[1:end]:
        if not line.strip() or line[:1] in (" ", "\t", "#"):
            continue  # nested / commented frontmatter is not ours to parse
        key, sep, value = line.partition(":")
        if not sep:
            continue
        value = value.strip().strip("'\"")
        fields[key.strip()] = value
    return fields


def _has_scripts(folder: Path) -> bool:
    """Whether the skill folder holds any non-markdown file (scripts,
    data files, …) — walked without following symlinks; a walk error
    simply reports "no scripts" (informational field, never fatal)."""
    try:
        for dirpath, dirnames, filenames in os.walk(folder):
            dirnames[:] = [d for d in dirnames if not (Path(dirpath) / d).is_symlink()]
            for name in filenames:
                if Path(name).suffix.lower() != ".md":
                    return True
    except OSError:
        return False
    return False


def _scan_skills_dir(
    base: Path, source: str, on_event: Callable[[str], None] | None
) -> list[Skill]:
    """Scan one skills directory (project or global) for skill folders.

    A base that does not exist or cannot be read yields nothing; child
    symlinks (dirs and SKILL.md files) are refused — they are the escape
    hatch out of the skills tree this scanner must never open.
    """
    skills: list[Skill] = []
    try:
        entries = sorted(os.scandir(base), key=lambda e: e.name)
    except FileNotFoundError:
        return []
    except OSError as exc:
        if on_event is not None:
            on_event(f"Skills: cannot read {base}: {exc}")
        return []
    for entry in entries:
        folder = Path(entry.path)
        if entry.is_symlink() or not entry.is_dir():
            continue  # plain files and linked folders are not skills
        skill_md = folder / SKILL_FILENAME
        name = entry.name
        if skill_md.is_symlink():
            if on_event is not None:
                on_event(
                    f"Skills: {skill_md} is a symlink — the skill is "
                    "skipped (symlinks may not leave the skills tree)."
                )
            skills.append(
                Skill(
                    name=name,
                    description="",
                    path=folder.resolve(),
                    source=source,
                    valid=False,
                    error="SKILL.md is a symlink",
                )
            )
            continue
        if not skill_md.is_file():
            continue  # a folder without SKILL.md is just a folder
        try:
            raw = skill_md.read_bytes()
        except OSError as exc:
            if on_event is not None:
                on_event(f"Skills: cannot read {skill_md}: {exc}")
            skills.append(
                Skill(
                    name=name,
                    description="",
                    path=folder.resolve(),
                    source=source,
                    valid=False,
                    error=f"unreadable: {exc}",
                )
            )
            continue
        if len(raw) > MAX_SKILL_FILE_BYTES:
            if on_event is not None:
                on_event(
                    f"Skills: {skill_md} exceeds "
                    f"{MAX_SKILL_FILE_BYTES // 1024} KiB — the skill is "
                    "skipped."
                )
            skills.append(
                Skill(
                    name=name,
                    description="",
                    path=folder.resolve(),
                    source=source,
                    valid=False,
                    error="SKILL.md too large",
                )
            )
            continue
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            if on_event is not None:
                on_event(f"Skills: {skill_md} is not valid UTF-8 — skipped.")
            skills.append(
                Skill(
                    name=name,
                    description="",
                    path=folder.resolve(),
                    source=source,
                    valid=False,
                    error="SKILL.md is not valid UTF-8",
                )
            )
            continue
        fields = _parse_frontmatter(text)
        if fields is None:
            if on_event is not None:
                on_event(
                    f"Skills: {skill_md} has no (or an unclosed) YAML "
                    "frontmatter — the skill is marked invalid."
                )
            skills.append(
                Skill(
                    name=name,
                    description="",
                    path=folder.resolve(),
                    source=source,
                    valid=False,
                    error="no valid frontmatter",
                )
            )
            continue
        # Belt-and-suspenders against a symlinked parent chain: the
        # resolved SKILL.md must still live under the resolved base.
        try:
            inside = skill_md.resolve().is_relative_to(base.resolve())
        except OSError:
            inside = True  # resolution failed — do not invent an error
        if not inside:
            if on_event is not None:
                on_event(f"Skills: {skill_md} resolves outside {base} — skipped.")
            skills.append(
                Skill(
                    name=name,
                    description="",
                    path=folder.resolve(),
                    source=source,
                    valid=False,
                    error="resolves outside the skills tree",
                )
            )
            continue
        fm_name = fields.get("name", "").strip()
        skills.append(
            Skill(
                name=fm_name or name,
                description=fields.get("description", "").strip(),
                path=folder.resolve(),
                source=source,
                has_scripts=_has_scripts(folder),
            )
        )
    return skills


def ensure_skills_gitignored(
    project_root: Path,
    *,
    on_event: Callable[[str], None] | None = None,
) -> bool:
    """Keep ``.drcode/skills/`` out of the project's git, idempotently.

    When the project's ``.gitignore`` does not yet mention the skills
    catalog, the entry :data:`SKILLS_GITIGNORE_ENTRY` is appended at the
    end of the file (a missing ``.gitignore`` is created with the single
    entry). Any existing mention of ``.drcode/skills`` — an active
    entry, a commented-out one or a ``!``-negation — is the user's
    decision and wins: the file is left untouched (so a re-run never
    duplicates the line or "repairs" an intentional un-ignore).

    Degrading (principle 717651f7): any read/write error is reported
    through ``on_event`` (when supplied) and the function returns
    ``False`` — it never raises and never breaks a skill install or a
    discovery pass. Returns ``True`` only when the file was changed.
    """
    gitignore = Path(project_root) / ".gitignore"
    try:
        if gitignore.is_file():
            text = gitignore.read_text(encoding="utf-8", errors="replace")
        else:
            text = ""
    except OSError as exc:
        if on_event is not None:
            on_event(
                f"Skills: cannot read {gitignore}: {exc} — cannot check "
                f"whether {SKILLS_GITIGNORE_ENTRY} is ignored."
            )
        return False
    if SKILLS_GITIGNORE_ENTRY.rstrip("/") in text:
        return False  # mentioned in any form (active/commented/negated): hands off
    try:
        prefix = text if text.endswith("\n") or not text else text + "\n"
        gitignore.write_text(prefix + SKILLS_GITIGNORE_ENTRY + "\n", encoding="utf-8")
    except OSError as exc:
        if on_event is not None:
            on_event(
                f"Skills: cannot add {SKILLS_GITIGNORE_ENTRY} to "
                f"{gitignore}: {exc} — the skills catalog may be picked "
                "up by git unexpectedly."
            )
        return False
    if on_event is not None:
        on_event(
            f"Skills: added {SKILLS_GITIGNORE_ENTRY} to {gitignore} — "
            "project skills stay out of git by default; edit .gitignore "
            "to share them."
        )
    return True


def discover_skills(
    project_root: Path,
    user_config_dir: Path | None = None,
    *,
    on_event: Callable[[str], None] | None = None,
) -> list[Skill]:
    """Discover skills in the project's and the user's skills directories.

    Project first (``<project_root>/.drcode/skills``), then global
    (``<user_config_dir>/skills`` — ``config._USER_CONFIG_DIR`` when the
    argument is None, honoring the DRCODE_USER_CONFIG_DIR sandbox the same
    way providers does). A project skill shadows the same-name global one
    (the shadowed global entry stays in the list, ``shadowed=True``); the
    first folder wins within one source when the frontmatter names
    collide. Invalid/oversized/unreadable entries degrade to invalid
    ``Skill`` items (plus an ``on_event`` message) — this function never
    raises. ``.claude/skills`` is never read.

    When at least one project-sourced skill is found, the project's
    ``.gitignore`` is (idempotently) ensured to ignore
    ``.drcode/skills/`` — see :func:`ensure_skills_gitignored`.
    """
    base = Path(user_config_dir) if user_config_dir is not None else None
    if base is None:
        # Read dynamically (not bound at import): tests redirect the whole
        # user config dir by monkeypatching `config._USER_CONFIG_DIR`.
        base = config._USER_CONFIG_DIR
    by_name: dict[str, Skill] = {}
    ordered: list[Skill] = []
    project_found = False
    for source, root in (
        ("project", Path(project_root) / ".drcode" / "skills"),
        ("global", Path(base) / GLOBAL_SKILLS_DIRNAME),
    ):
        for skill in _scan_skills_dir(root, source, on_event):
            if source == "project":
                project_found = True
            seen = by_name.get(skill.name)
            if seen is None:
                by_name[skill.name] = skill
                ordered.append(skill)
            elif source == "global":
                # A global duplicate of an already-seen name: mark it
                # shadowed (project wins by name, first folder wins in
                # one source) but keep it visible to the UI.
                ordered.append(
                    Skill(
                        name=skill.name,
                        description=skill.description,
                        path=skill.path,
                        source=skill.source,
                        shadowed=True,
                        valid=skill.valid,
                        error=skill.error,
                        has_scripts=skill.has_scripts,
                    )
                )
    if project_found:
        ensure_skills_gitignored(Path(project_root), on_event=on_event)
    return ordered


def enabled_skills(
    role: str,
    settings: ProjectSettings,
    discovered: list[Skill],
) -> list[Skill]:
    """The skills enabled for a role, ready for the prompt block.

    ``role`` is a key of ``ProjectSettings.skills_enabled`` ("research" /
    "coder" / "tester"); ``discovered`` is a :func:`discover_skills`
    result. Only skills that EXIST, are VALID, are NOT shadowed and are
    enabled for the role pass; an enabled-but-deleted (or invalid) name is
    silently ignored — enablement persistence never invents skills back.
    """
    enabled = settings.skills_enabled.get(role) or []
    wanted = set(enabled)
    return [s for s in discovered if s.valid and not s.shadowed and s.name in wanted]
