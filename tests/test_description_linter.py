"""Tests for the mechanical (LLM-free) feature-description linter.

The linter guards create_feature_request against the #def088db pattern: a
multi-subproject description with an unbounded "tests are green" criterion
filed as ONE task. Bug reports and research tasks are never linted — that
is a property of the call site (agent_tools), not of this module."""

from __future__ import annotations

import pytest

from drcode.description_linter import (
    FEATURE_LINT_MIN_CHARS,
    lint_feature_description,
)

VALID = """\
Add a `--json` output flag to drcode's headless CLI so scripts can parse
task listings in automation.

## Deliverable
`drcode --list --json` prints the queued task list as a single JSON
document (id, title, status, kind per task) instead of the human table.

## Files
- src/drcode/cli.py (arg parsing + output branch)
- tests/test_cli.py

## Verification
`uv run pytest tests/test_cli.py -k json -n 0` — the new tests pass;
baseline on main: the same selection reports 0 selected, 0 failed.

## Out of scope
TUI rendering, the MCP reads surface.
"""


def test_valid_description_passes() -> None:
    assert lint_feature_description(VALID) == []


def test_short_description_without_template_passes() -> None:
    # Below the threshold and without any template heading: not linted.
    assert len("Make the button blue.") < FEATURE_LINT_MIN_CHARS
    assert lint_feature_description("Make the button blue.") == []


def test_threshold_constant_is_tunable(monkeypatch: pytest.MonkeyPatch) -> None:
    # The trigger threshold is a module constant: a huge value switches
    # the lint off for descriptions that do not attempt the template.
    monkeypatch.setattr("drcode.description_linter.FEATURE_LINT_MIN_CHARS", 10_000)
    assert lint_feature_description("x" * 500) == []
    # ...but a template ATTEMPT is always linted, however short.
    assert lint_feature_description("## Deliverable\n\n## Files\n\n## Verification\n")


@pytest.mark.parametrize("section", ["Deliverable", "Files", "Verification"], ids=str)
def test_missing_section(section: str) -> None:
    text = VALID.replace(f"## {section}", "## Renamed away")
    violations = lint_feature_description(text)
    assert any(
        v.startswith(f"Missing required template section: {section}")
        for v in violations
    )


def test_empty_section() -> None:
    text = VALID.replace(
        "`drcode --list --json` prints the queued task list as a single JSON\n"
        "document (id, title, status, kind per task) instead of the human table.",
        "",
    )
    violations = lint_feature_description(text)
    assert any("Deliverable section is present but empty" in v for v in violations)


def test_numbered_plan_in_deliverable() -> None:
    text = VALID.replace(
        "`drcode --list --json` prints the queued task list as a single JSON\n"
        "document (id, title, status, kind per task) instead of the human table.",
        "1. Extract the LRU cache into its own module.\n"
        "2) Move the sidecar flush logic into storage.py.\n"
        "3. Delete the legacy migration path.",
    )
    violations = lint_feature_description(text)
    assert any("numbered plan of 3 steps" in v for v in violations)


def test_bare_green_verification() -> None:
    text = VALID.replace(
        "`uv run pytest tests/test_cli.py -k json -n 0` — the new tests pass;\n"
        "baseline on main: the same selection reports 0 selected, 0 failed.",
        "Tests are green.",
    )
    violations = lint_feature_description(text)
    assert any("unbounded criterion" in v for v in violations)


def test_verification_without_any_concrete_check() -> None:
    text = VALID.replace(
        "`uv run pytest tests/test_cli.py -k json -n 0` — the new tests pass;\n"
        "baseline on main: the same selection reports 0 selected, 0 failed.",
        "Проверить вручную, что всё работает.",
    )
    violations = lint_feature_description(text)
    assert any("names no concrete suite" in v for v in violations)


def test_bare_phrase_with_named_suite_passes() -> None:
    # "All tests pass" is unbounded ONLY when nothing concrete is named
    # alongside it — a suite/command reference bounds the criterion.
    text = VALID.replace(
        "`uv run pytest tests/test_cli.py -k json -n 0` — the new tests pass;\n"
        "baseline on main: the same selection reports 0 selected, 0 failed.",
        "All tests pass — specifically `uv run pytest tests/test_cli.py "
        "-k json -n 0`; baseline on main: 0 selected.",
    )
    assert lint_feature_description(text) == []


def test_all_violations_reported_in_one_round() -> None:
    # No fix-iteration ping-pong: everything wrong is named at once.
    text = VALID.replace("## Files", "## Extra").replace(
        "`drcode --list --json` prints the queued task list as a single JSON\n"
        "document (id, title, status, kind per task) instead of the human table.",
        "1. Do storage.\n2. Do the kernel.",
    )
    violations = lint_feature_description(text)
    assert any("Missing required template section: Files" in v for v in violations)
    assert any("numbered plan of 2 steps" in v for v in violations)
