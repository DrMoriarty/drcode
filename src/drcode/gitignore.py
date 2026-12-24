"""Keeps drcode's private per-project state out of version control.

`.drcode/` mixes private state with team-shared configuration: the task
transcripts (`drcode.storage`), the per-project settings with secrets
(`drcode.settings`) and the GitHub-sync bookkeeping never belong in a
repository, while the workflow files (`.drcode/git-workflow.md`,
`.drcode/workflow.py`), the model selection (`.drcode/drcode.json`) and
the architecture principles (`.drcode/architecture/*.json`, only their
`.state.json` sidecars are private) are deliberately committable — the
team shares its branching/review rules, model picks and architecture
principles through them.

Whenever the project directory contains a git repository, the project's
`.gitignore` is checked entry by entry against the private subset (below):
only the entries not already covered by existing rules — the user's own
included — are appended. Coverage is decided by actual gitignore semantics
(`git check-ignore` against a representative path per entry, so rule order
and `!`-negations are honored) with a conservative string heuristic as
fallback when git is unusable. A broad entry covering the whole `.drcode/`
tree (`.drcode/`, `/.drcode`, `.drcode/**`, `**/.drcode/`, ...) is
respected as the user's choice to ignore everything under it: nothing is
appended and the entry itself is never rewritten or removed — if the user
later deletes it, the uncovered entries simply get appended again on the
next run. Projects without a git repository are left alone (no stray
`.gitignore` is created for them).
"""

from __future__ import annotations

import subprocess
from pathlib import Path

# The private subset: per-task transcripts (may contain proprietary code
# and conversation), settings (tokens), sync bookkeeping (machine state),
# the task-archive search index (machine state), merge-conflict triage
# reports, pending push notifications and the volatile lifecycle sidecars
# of the goals and the architecture principles (the tracked
# `<id>.json` files carry only the content — status changes must never
# dirty a team's checkout). The principle CONTENT files
# (`.drcode/architecture/*.json`) are deliberately NOT ignored: the
# registry is team-shared and committed, only its runtime state sidecar
# stays private.
GITIGNORE_ENTRIES: tuple[str, ...] = (
    ".drcode/tasks/",
    ".drcode/settings.json",
    ".drcode/mcp.json",
    ".drcode/tui.json",
    ".drcode/mcp-servers.json",
    ".drcode/mcp-servers/",
    ".drcode/github_state.json",
    ".drcode/search_index.json",
    ".drcode/code_index.json",
    ".drcode/worktrees/",
    ".drcode/merge_reports/",
    ".drcode/stats.json",
    ".drcode/pending_notifications.json",
    ".drcode/goals/*.state.json",
    ".drcode/architecture/*.state.json",
)

# Non-negated spellings that ignore the whole `.drcode/` tree. Any of them
# is respected as the user's "ignore the entire directory" decision: no
# entry is appended and the line is never rewritten or removed (the
# coverage check itself sees through them, so this set only matters for
# the string-heuristic fallback when git is unusable).
_BROAD_ENTRIES = frozenset(
    {
        ".drcode",
        ".drcode/",
        "/.drcode",
        "/.drcode/",
        ".drcode/*",
        ".drcode/**",
        "**/.drcode",
        "**/.drcode/",
    }
)


def _is_git_repo(project_root: Path) -> bool:
    # `.git` is a directory for normal clones and a plain file for
    # worktrees/submodules — `exists()` covers both shapes.
    return (project_root / ".git").exists()


def _is_broad_entry(line: str) -> bool:
    stripped = line.strip()
    return not stripped.startswith("!") and stripped in _BROAD_ENTRIES


def _has_entry(lines: list[str], entry: str) -> bool:
    return any(line.strip() == entry for line in lines)


def _probe_path(entry: str) -> str:
    """A concrete path the entry would cover (globs get a sample name)."""
    if entry.endswith("/"):
        return entry + "probe"
    if "*" in entry:
        return entry.replace("*", "probe")
    return entry


def _git_ignored(
    project_root: Path, entries: tuple[str, ...]
) -> dict[str, bool] | None:
    """Ask git which of the entries are already ignored.

    `git check-ignore` applies the real gitignore semantics — rule order,
    `!`-negations, the repository's own additional sources (`.git/info/exclude`,
    nested `.gitignore` files) — so its verdict is authoritative. Returns
    None when git cannot answer (missing binary, not a repository, ...) and
    the caller must fall back to string heuristics.
    """
    probes = [_probe_path(e) for e in entries]
    try:
        proc = subprocess.run(
            ["git", "-C", str(project_root), "check-ignore", "--", *probes],
            check=False,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode not in (0, 1):
        return None  # 128 = not a repository / bad git state
    # check-ignore echoes every ignored pathname to stdout (exit 0 if any,
    # 1 if none).
    ignored = set(proc.stdout.splitlines())
    return {e: _probe_path(e) in ignored for e in entries}


def _coverage(project_root: Path, lines: list[str]) -> dict[str, bool]:
    """Which GITIGNORE_ENTRIES are already covered by the current rules."""
    covered = {e: _has_entry(lines, e) for e in GITIGNORE_ENTRIES}
    pending = tuple(e for e in GITIGNORE_ENTRIES if not covered[e])
    if not lines or not pending:
        return covered
    git_covered = _git_ignored(project_root, pending)
    if git_covered is not None:
        covered.update(git_covered)
    elif any(_is_broad_entry(line) for line in lines):
        # Fallback without git: a broad whole-directory entry covers
        # everything; otherwise only exact spellings are trusted.
        for e in pending:
            covered[e] = True
    return covered


def ensure_drcode_gitignored(project_root: Path) -> None:
    """Make the project's `.gitignore` ignore drcode's private state.

    Coverage-aware and idempotent: of GITIGNORE_ENTRIES, only the entries
    not already covered by the current rules (the user's own included, in
    any spelling git accepts) are appended — nothing covered is ever
    duplicated. A broad entry covering the whole `.drcode/` tree is
    respected as the user's choice to ignore the entire directory: nothing
    is appended and the entry is never rewritten or removed. A missing
    `.gitignore` is created. Never raises: an unwritable project directory
    or an unusable git just means the user has to ignore the entries by
    hand.
    """
    if not _is_git_repo(project_root):
        return
    gitignore = project_root / ".gitignore"
    lines: list[str] = []
    ends_nl = True
    if gitignore.is_file():
        try:
            raw = gitignore.read_text(encoding="utf-8")
            lines = raw.splitlines()
            ends_nl = raw.endswith("\n") or not raw
        except (OSError, UnicodeDecodeError):
            return  # unreadable file — don't risk corrupting it further
    try:
        covered = _coverage(project_root, lines)
        missing = [e for e in GITIGNORE_ENTRIES if not covered[e]]
        if not missing:
            return
        with gitignore.open("a", encoding="utf-8") as f:
            if lines and not ends_nl:
                # The file lacks a trailing newline: keep the appended
                # entries on their own line.
                f.write("\n")
            for entry in missing:
                f.write(entry + "\n")
    except OSError:
        pass
