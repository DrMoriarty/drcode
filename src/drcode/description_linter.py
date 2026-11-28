"""Mechanical (LLM-free) linter for feature-request descriptions.

The research agent's create_feature_request tool asks for the four-section
description template (Deliverable / Files / Verification / Out of scope —
see prompts/feature_task_template.md, added by task #24a13124). Nothing
enforced it, though: incident #def088db (a four-subproject feature filed
with the unbounded criterion "tests are green") sailed through as a single
task and ran for days.

This module is the enforcement: a pure function over the description text
that returns a list of human-readable violations. It runs only where the
template applies — create_feature_request; bug reports and research tasks
keep their own description formats and are never linted. Every check is a
regex over the text, no model involvement, so the lint is free, instant
and deterministic.

The linter is deliberately CONSERVATIVE: it fires only on descriptions
long enough to plausibly follow the template (FEATURE_LINT_MIN_CHARS) —
a short free-form description without the template headings is left alone
rather than rejected. The failure mode is "a malformed description became
a DRAFT the agent must fix", never "a valid task was blocked".
"""

from __future__ import annotations

import re

# Trigger threshold, in characters of the stripped description. Below it
# the lint is a no-op: a short description has no room for the four-section
# template, and demanding the headings there would break ordinary terse
# feature requests. Raise it if short descriptions still trip the checks.
FEATURE_LINT_MIN_CHARS = 300

# Headings the template marks as mandatory (Out of scope is recommended in
# the template but NOT enforced here — a missing "do not do" list never
# grew a task's scope the way a missing Verification does).
_REQUIRED_SECTIONS: tuple[str, ...] = ("Deliverable", "Files", "Verification")

# A numbered-list item inside the Deliverable body: `1.`, `2)`, `  3.` …
_NUMBERED_ITEM = re.compile(r"^\s{0,6}\d{1,2}[.)]\s+\S", re.MULTILINE)

# Any of the template's section headings: its presence means the agent
# ATTEMPTED the template, so the lint applies no matter how short the
# description is (a truncated template attempt must not slip through the
# length threshold).
_TEMPLATE_HEADING = re.compile(
    r"^\s*#{1,6}\s*(?:Deliverable|Files|Verification|Out\s+of\s+scope)\b",
    re.IGNORECASE | re.MULTILINE,
)


def _section_body(text: str, section: str) -> str | None:
    """The text between this section's heading and the next heading of any
    kind (or the end of the description). None when the section is absent.
    A heading is `#`-style markdown or a bold-only line matching the name;
    the match is case-insensitive."""
    pattern = re.compile(
        rf"^\s*(?:#{{1,6}}\s*|\\?\*\*){re.escape(section)}(?:\*\*)?\s*:?\s*$",
        re.IGNORECASE | re.MULTILINE,
    )
    match = pattern.search(text)
    if match is None:
        # Tolerate a `## Deliverable: one outcome` heading with inline text.
        inline = re.compile(
            rf"^\s*(?:#{{1,6}}\s*){re.escape(section)}\s*:\s*(.+)$",
            re.IGNORECASE | re.MULTILINE,
        )
        inline_match = inline.search(text)
        if inline_match is None:
            return None
        return inline_match.group(1)
    rest = text[match.end() :]
    next_heading = re.search(
        r"^\s*(?:#{1,6}\s*[^\s#][^\n]*|\*\*[^*\n]+\*\*:?[ \t]*)$",
        rest,
        re.MULTILINE,
    )
    if next_heading is not None:
        rest = rest[: next_heading.start()]
    return rest


def verification_section_of(description: str) -> str | None:
    """The task's bounded acceptance criterion: the stripped body of the
    description's "Verification" section, or None when the description has
    no such section (or only an empty one).

    Pure extraction, deliberately NOT gated on the template lint: any task
    whose description carries a Verification heading — a feature request
    from the template, but also an older task or a hand-written description
    that happens to use one — gets the section stored on it, and the tester
    verifies against it. Tasks without the section keep the unscoped
    verification behavior."""
    body = _section_body(description, "Verification")
    if body is None:
        return None
    stripped = body.strip()
    return stripped or None


def _deliverable_plan_violation(deliverable: str) -> str | None:
    """The one-deliverable rule: a numbered plan of two or more
    independently committable steps is an epic, not a task (the template's
    size rule; incident #def088db)."""
    steps = _NUMBERED_ITEM.findall(deliverable)
    if len(steps) >= 2:
        return (
            f"Deliverable lists a numbered plan of {len(steps)} steps — a "
            "feature request must contain ONE independently committable "
            "outcome; split it into a chain of create_feature_request "
            "calls chained with depends_on."
        )
    return None


# Bare, unbounded verification criteria (the #def088db pattern). A phrase
# only counts as a violation when the section names NO concrete check
# (suite path, test file, command) anywhere — "tests are green: uv run
# pytest tests/test_storage.py" is bounded enough.
_BARE_VERIFICATION = re.compile(
    r"\btests?\s+(?:are|is)?\s*(?:all\s+)?green\b"
    r"|\ball\s+tests?\s+(?:pass|green)\b"
    r"|\btests?\s+(?:pass(?:es|ing)?|succeed)\b"
    r"|\bтесты\s+(?:зел[её]н[ыое]+|проходят|прошли)\b"
    r"|\bвсе\s+тесты\s+(?:зел[её]н[ыое]+|проходят|прошли)\b",
    re.IGNORECASE,
)
# A concrete, named check: a repo test path, a test module name, the
# pytest/uv invocations, or an explicit `-k` selection.
_CONCRETE_CHECK = re.compile(
    r"(?:^|[\s(`\"'])(?:\.{0,2}/)?tests?/[\w./-]+"
    r"|\btest_[\w.]+\.py\b"
    r"|\bpytest\b"
    r"|\buv\s+run\b"
    r"|\bruff\s+check\b"
    r"|\bpyright\b"
    r"(?:^|[\s(`\"'])-k\b"
    r"|\bбазлайн\b|\bbaseline\b",
    re.IGNORECASE,
)


def _verification_violation(verification: str) -> str | None:
    """The bounded-criterion rule: the Verification section must name a
    concrete suite/command/baseline; a bare "tests are green" / "tests
    pass" with nothing named is the unbounded criterion that silently
    re-scopes the task to every failing test in the repository."""
    concrete = bool(_CONCRETE_CHECK.search(verification))
    bare = _BARE_VERIFICATION.search(verification)
    if bare is not None and not concrete:
        return (
            f"Verification uses the unbounded criterion "
            f'"{bare.group(0)}" without naming a concrete suite, command '
            "or baseline — name the exact test file/`-k` selection (and "
            "the pre-task baseline) instead."
        )
    if bare is None and not concrete:
        return (
            "Verification names no concrete suite, command or baseline — "
            "state the exact check (a test file, a `-k` selection, the "
            "command and its pre-task baseline)."
        )
    return None


def lint_feature_description(text: str) -> list[str]:
    """Lint a create_feature_request description against the bundled
    four-section template. Returns the list of violations (empty = pass).

    Only FEATURE descriptions are ever passed here — bug reports and
    research tasks are never linted (the template is explicit about that).
    Descriptions below FEATURE_LINT_MIN_CHARS pass unconditionally: the
    threshold keeps short free-form descriptions (which clearly do not
    follow the template at all) from being broken by the section checks."""
    stripped = (text or "").strip()
    if len(stripped) < FEATURE_LINT_MIN_CHARS and not _TEMPLATE_HEADING.search(
        stripped
    ):
        return []
    violations: list[str] = []
    bodies: dict[str, str | None] = {}
    for section in _REQUIRED_SECTIONS:
        body = _section_body(stripped, section)
        bodies[section] = body
        if body is None:
            violations.append(f"Missing required template section: {section}.")
        elif not body.strip().strip("*").strip():
            violations.append(f"The {section} section is present but empty.")
    # Content checks run on whatever sections ARE present, so one lint
    # round reports everything the agent has to fix (no fix-iteration
    # ping-pong where fixing section A reveals a violation in B).
    deliverable = bodies["Deliverable"]
    if deliverable and deliverable.strip():
        violation = _deliverable_plan_violation(deliverable)
        if violation is not None:
            violations.append(violation)
    verification = bodies["Verification"]
    if verification and verification.strip():
        violation = _verification_violation(verification)
        if violation is not None:
            violations.append(violation)
    return violations


def lint_draft_description(task: object) -> list[str]:
    """Lint the effective description of a lint-pending DRAFT task: the
    queued pending_input texts merged the same way
    TaskManager.editable_condition merges them (a draft's whole brief
    lives in pending_input — TaskManager.create puts it there)."""
    texts = [
        entry.text
        for entry in getattr(task, "pending_input", [])
        if isinstance(getattr(entry, "text", None), str)
    ]
    return lint_feature_description("\n\n".join(texts))
