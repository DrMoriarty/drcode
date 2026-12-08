"""The research prompt's goal-decomposition integrity rules (incident
#aeec08db): a sub-goal must be self-sufficient without reading its parent —
implemented through two branches of ONE rule.

Verified against the ACTUAL prompt assembly (`load_system_prompt_components`
+ the join `load_system_prompt` performs), never against the raw file text:
a project override, a placeholder substitution or a future restructuring of
the assembly must not silently break or bypass the rules.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from drcode.models import TaskKind
from drcode.prompts import load_system_prompt, load_system_prompt_components
from drcode.settings import GitPolicy


def _assembled_research_prompt(
    project_root: Path | None = None,
    research_git: GitPolicy = GitPolicy.LOCAL,
) -> str:
    """The full research system prompt the way the agent build assembles it:
    base (with the git fragment per policy) + git workflow + role
    instructions, all joined the way `load_system_prompt` joins them."""
    base, git_workflow, role_instructions = load_system_prompt_components(
        TaskKind.RESEARCH, project_root, research_git
    )
    parts = [base]
    if git_workflow is not None:
        parts.append(git_workflow)
    if role_instructions is not None:
        parts.append(role_instructions)
    return "\n\n".join(parts)


def _normalized(prompt: str) -> str:
    return " ".join(prompt.split())


@pytest.mark.parametrize("research_git", list(GitPolicy))
def test_research_prompt_carries_decomposition_rules(research_git: GitPolicy) -> None:
    """Both branches of the sub-goal integrity rule survive every git-policy
    assembly of the research prompt (the git fragment is appended after the
    base template — the rules live in the base and must never be lost)."""
    prompt = _normalized(_assembled_research_prompt(research_git=research_git))
    # The section itself is present.
    assert "Правила декомпозиции целей" in prompt
    # The ONE rule, stated as such (single rule, two branches).
    assert "self-sufficient without reading its parent" in prompt
    assert "single rule" in prompt
    # Branch 1 — a design document exists: the link goes into EVERY
    # sub-goal's notes with the concrete sections it implements.
    assert "EVERY" in prompt and "`notes`" in prompt
    assert "sections/subsections" in prompt
    # ...and the forbidden reliance on the parent's context.
    assert "FORBIDDEN" in prompt and "from the parent goal" in prompt
    # Branch 2 — no document: the full explicit work inventory (no "and
    # related infrastructure" placeholders) + a definitions-of-done block.
    assert "ALL implied kinds of work" in prompt
    assert "related\ninfrastructure" in prompt or "related infrastructure" in prompt
    assert "definitions of done" in prompt


def test_research_prompt_decomposition_rules_carry_the_precedent() -> None:
    """The motivating incident is recorded in the prompt so the rule is not
    an arbitrary demand: the document referenced only from the main goal and
    the create_principle path that landed in no task."""
    prompt = _normalized(_assembled_research_prompt())
    assert "#aeec08db" in prompt
    assert "create_principle" in prompt
    assert "architecture-principles.md" in prompt


def test_research_prompt_decomposition_rules_survive_project_layers(
    tmp_path,
) -> None:
    """A project shipping its own git-workflow / role-instructions layers
    keeps the rules: they live in the base template, and the layers append
    after it (the 'Never commit' removal must not clip the section
    either)."""
    (tmp_path / ".drcode").mkdir()
    (tmp_path / ".drcode" / "git-workflow.md").write_text(
        "# Team rules\n\nSquash-merge only.\n", encoding="utf-8"
    )
    (tmp_path / ".drcode" / "instructions").mkdir()
    (tmp_path / ".drcode" / "instructions" / "researcher.md").write_text(
        "Extra project rule.\n", encoding="utf-8"
    )
    prompt = _normalized(_assembled_research_prompt(project_root=tmp_path))
    assert "Правила декомпозиции целей" in prompt
    assert "definitions of done" in prompt
    # The appended layers are really there, i.e. this assembly is the
    # layered one, not a bare base.
    assert "Squash-merge only." in prompt
    assert "Extra project rule." in prompt


def test_research_prompt_decomposition_rules_in_joined_prompt() -> None:
    """`load_system_prompt` (the consumer-facing join of the components)
    carries the same rules — the components and the joined prompt cannot
    drift apart."""
    prompt = _normalized(load_system_prompt(TaskKind.RESEARCH))
    assert "self-sufficient without reading its parent" in prompt
    assert "definitions of done" in prompt
