"""Tests for drcode.gitignore: drcode's private state kept out of version
control, coverage-aware — user-written rules (including broad whole-directory
ones) are respected, only genuinely uncovered entries are appended."""

from __future__ import annotations

import subprocess
from pathlib import Path

from drcode.gitignore import GITIGNORE_ENTRIES, ensure_drcode_gitignored

ENTRIES = "\n".join(GITIGNORE_ENTRIES) + "\n"


def make_git_repo(root: Path, real: bool = False) -> None:
    if real:
        subprocess.run(["git", "init", "-q", str(root)], check=True)
    else:
        (root / ".git").mkdir()


def test_creates_gitignore_in_git_repo(project_root: Path) -> None:
    make_git_repo(project_root)
    ensure_drcode_gitignored(project_root)
    assert (project_root / ".gitignore").read_text() == ENTRIES


def test_creates_gitignore_in_real_repo(project_root: Path) -> None:
    make_git_repo(project_root, real=True)
    ensure_drcode_gitignored(project_root)
    assert (project_root / ".gitignore").read_text() == ENTRIES


def test_appends_to_existing_gitignore(project_root: Path) -> None:
    make_git_repo(project_root)
    (project_root / ".gitignore").write_text("*.pyc\nbuild/\n")
    ensure_drcode_gitignored(project_root)
    text = (project_root / ".gitignore").read_text()
    assert text.startswith("*.pyc\nbuild/\n")
    assert text.endswith("\n" + ENTRIES)


def test_no_trailing_blank_line_added(project_root: Path) -> None:
    make_git_repo(project_root)
    (project_root / ".gitignore").write_text("*.pyc")  # no trailing newline
    ensure_drcode_gitignored(project_root)
    assert (project_root / ".gitignore").read_text() == "*.pyc\n" + ENTRIES


def test_no_duplicate_entries(project_root: Path) -> None:
    make_git_repo(project_root)
    (project_root / ".gitignore").write_text(ENTRIES)
    ensure_drcode_gitignored(project_root)
    assert (project_root / ".gitignore").read_text() == ENTRIES


def test_machine_state_files_ignored(project_root: Path) -> None:
    """The search index and the pending-notification queue are pure
    machine state — they must always be among the written entries."""
    make_git_repo(project_root)
    ensure_drcode_gitignored(project_root)
    text = (project_root / ".gitignore").read_text()
    assert ".drcode/search_index.json\n" in text
    assert ".drcode/pending_notifications.json\n" in text


def test_partial_entries_completed(project_root: Path) -> None:
    make_git_repo(project_root)
    (project_root / ".gitignore").write_text(".drcode/tasks/\n")
    ensure_drcode_gitignored(project_root)
    assert (project_root / ".gitignore").read_text() == ENTRIES


# --- broad whole-directory entries are respected, not migrated ---------


def test_broad_entry_respected_untouched(project_root: Path) -> None:
    """A broad `.drcode/` entry is the user's choice to ignore the whole
    directory: the file stays byte-identical, nothing is appended, the
    entry is neither rewritten nor removed."""
    make_git_repo(project_root, real=True)
    original = "*.pyc\n.drcode/\n"
    (project_root / ".gitignore").write_text(original)
    ensure_drcode_gitignored(project_root)
    assert (project_root / ".gitignore").read_text() == original


def test_broad_entry_respected_without_git_binary(project_root: Path) -> None:
    """Fallback heuristic: broad spellings cover everything even when git
    cannot answer (fake `.git` dir here, no working check-ignore)."""
    make_git_repo(project_root)
    original = "*.pyc\n.drcode/\n"
    (project_root / ".gitignore").write_text(original)
    ensure_drcode_gitignored(project_root)
    assert (project_root / ".gitignore").read_text() == original


def test_broad_spelling_variants_respected(project_root: Path) -> None:
    make_git_repo(project_root, real=True)
    for spelling in (".drcode", "/.drcode", "/.drcode/", ".drcode/*", ".drcode/**"):
        (project_root / ".gitignore").write_text(spelling + "\n")
        ensure_drcode_gitignored(project_root)
        assert (project_root / ".gitignore").read_text() == spelling + "\n", spelling


def test_broad_doublestar_prefix_respected(project_root: Path) -> None:
    make_git_repo(project_root, real=True)
    original = "**/.drcode/\n"
    (project_root / ".gitignore").write_text(original)
    ensure_drcode_gitignored(project_root)
    assert (project_root / ".gitignore").read_text() == original


def test_removed_broad_pointer_readds_entries(project_root: Path) -> None:
    """If the user deletes the broad pointer, the uncovered entries are
    appended again on the next run."""
    make_git_repo(project_root, real=True)
    (project_root / ".gitignore").write_text("*.pyc\n.drcode/\n")
    ensure_drcode_gitignored(project_root)
    (project_root / ".gitignore").write_text("*.pyc\n")
    ensure_drcode_gitignored(project_root)
    text = (project_root / ".gitignore").read_text()
    assert text == "*.pyc\n" + ENTRIES


# --- coverage by user-written equivalent rules -------------------------


def test_user_equivalent_rule_not_duplicated(project_root: Path) -> None:
    """A user-written rule that actually covers an entry (any spelling git
    accepts) suppresses that entry — no duplicate is appended."""
    make_git_repo(project_root, real=True)
    (project_root / ".gitignore").write_text("**/.drcode/settings.json\n")
    ensure_drcode_gitignored(project_root)
    text = (project_root / ".gitignore").read_text()
    assert text.startswith("**/.drcode/settings.json\n")
    assert text.count(".drcode/settings.json\n") == 1
    assert ".drcode/tasks/\n" in text  # the rest is still appended


def test_glob_coverage_via_check_ignore(project_root: Path) -> None:
    """The user's own glob (`.drcode/goals/**`) covers the matching
    `.state.json` entry even though the spelling differs."""
    make_git_repo(project_root, real=True)
    (project_root / ".gitignore").write_text(".drcode/goals/**\n")
    ensure_drcode_gitignored(project_root)
    text = (project_root / ".gitignore").read_text()
    assert text.startswith(".drcode/goals/**\n")
    assert ".drcode/goals/*.state.json\n" not in text
    assert ".drcode/tasks/\n" in text  # the rest is still appended


# --- negations ---------------------------------------------------------


def test_negated_entry_left_alone(project_root: Path) -> None:
    """A custom negation means the user manages the entries by hand —
    never rewrite those."""
    make_git_repo(project_root)
    (project_root / ".gitignore").write_text("!.drcode\n")
    ensure_drcode_gitignored(project_root)
    assert (project_root / ".gitignore").read_text() == "!.drcode\n" + ENTRIES


def test_negated_path_not_repaired_with_duplicates(project_root: Path) -> None:
    """The user negated one concrete path after our glob entry: the glob
    entry is already there, so nothing may be appended (no duplicate),
    and the negation itself is never touched."""
    make_git_repo(project_root, real=True)
    original = ENTRIES + "!.drcode/goals/x.state.json\n"
    (project_root / ".gitignore").write_text(original)
    ensure_drcode_gitignored(project_root)
    assert (project_root / ".gitignore").read_text() == original


def test_negation_revealing_path_gets_entry_once(project_root: Path) -> None:
    """Broad ignore + negation of a concrete file: the probe paths stay
    covered, so nothing is appended and the user's setup survives."""
    make_git_repo(project_root, real=True)
    original = ".drcode/\n!.drcode/settings.json\n"
    (project_root / ".gitignore").write_text(original)
    ensure_drcode_gitignored(project_root)
    assert (project_root / ".gitignore").read_text() == original


# --- other pre-existing mentions ---------------------------------------


def test_nested_drcode_mention_not_touched(project_root: Path) -> None:
    make_git_repo(project_root)
    (project_root / ".gitignore").write_text("sub/.drcode/\n")
    ensure_drcode_gitignored(project_root)
    text = (project_root / ".gitignore").read_text()
    assert "sub/.drcode/\n" in text
    for entry in GITIGNORE_ENTRIES:
        assert entry in text


def test_no_git_repo_untouched(project_root: Path) -> None:
    ensure_drcode_gitignored(project_root)
    assert not (project_root / ".gitignore").exists()


def test_git_worktree_dotgit_file_counts(project_root: Path) -> None:
    # In worktrees/submodules `.git` is a file pointing at the real dir.
    (project_root / ".git").write_text("gitdir: ../main/.git\n")
    ensure_drcode_gitignored(project_root)
    assert (project_root / ".gitignore").is_file()


def test_unreadable_gitignore_left_alone(project_root: Path) -> None:
    make_git_repo(project_root)
    gitignore = project_root / ".gitignore"
    gitignore.write_bytes(b"\xff\xfe\x00")  # not valid UTF-8
    ensure_drcode_gitignored(project_root)  # must not raise
    assert gitignore.read_bytes() == b"\xff\xfe\x00"


def test_mcp_example_template_not_ignored(project_root: Path) -> None:
    """`.drcode/mcp-servers.json.example` (the scaffolded MCP-configuration
    hint, drcode.mcp.client_config.ensure_project_example) is a
    team-shareable template — it must NOT match any private entry: only
    the secret-carrying `mcp-servers.json` itself is ignored."""
    make_git_repo(project_root)
    ensure_drcode_gitignored(project_root)
    text = (project_root / ".gitignore").read_text()
    assert ".drcode/mcp-servers.json\n" in text
    assert ".drcode/mcp-servers.json.example" not in text
    example = ".drcode/mcp-servers.json.example"
    for entry in GITIGNORE_ENTRIES:
        assert entry != example
        # No wildcard entry may swallow the .example suffix.
        assert not (entry.endswith("*") and example.startswith(entry.rstrip("*")))
