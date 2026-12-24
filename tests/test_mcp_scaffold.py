"""The MCP-catalog scaffold: per-server example files.

On every start `Storage.__init__` scaffolds the packaged per-server
examples (`mcp/examples/<id>.json`, task #abeb1388) into the project's
catalog folder `.drcode/mcp-servers/` — strictly if-absent, never
overwriting, never fatal. Every example ships disabled and role-less:
scaffolding attaches nothing anywhere until the user edits the file.
"""

from __future__ import annotations

import json
import stat
from pathlib import Path

import pytest

from drcode.mcp import client_config
from drcode.mcp.client_config import (
    PROJECT_EXAMPLE_IDS,
    McpServerFile,
    ensure_project_examples,
    project_servers_dir,
)
from drcode.storage import Storage


def _scaffold_dir(project_root: Path) -> Path:
    return project_servers_dir(project_root)


def test_storage_init_creates_all_examples(project_root: Path) -> None:
    """First start: one `<id>.json` per packaged example lands in
    `.drcode/mcp-servers/`, and nothing else is scaffolded there."""
    Storage(project_root)
    scaffolded = sorted(p.name for p in _scaffold_dir(project_root).glob("*.json"))
    assert scaffolded == sorted(
        f"{server_id}.json" for server_id in PROJECT_EXAMPLE_IDS
    )


def test_examples_are_disabled_and_roleless(project_root: Path) -> None:
    """Every scaffolded example is a valid per-server record with
    `enabled: false` and an empty `roles` — a scaffolded catalog can
    never attach a toolset on its own."""
    Storage(project_root)
    for path in sorted(_scaffold_dir(project_root).glob("*.json")):
        parsed = McpServerFile.parse(json.loads(path.read_text(encoding="utf-8")))
        assert parsed.server.enabled is False, path
        assert parsed.roles == [], path
        assert parsed.server.id in PROJECT_EXAMPLE_IDS, path


def test_examples_match_packaged_templates_verbatim(project_root: Path) -> None:
    """The scaffolded files are verbatim copies of the packaged templates
    (the user edits the copy, the package stays the source of truth)."""
    from drcode.mcp.client_config import _examples_dir

    Storage(project_root)
    for server_id in PROJECT_EXAMPLE_IDS:
        source = _examples_dir() / f"{server_id}.json"
        target = _scaffold_dir(project_root) / f"{server_id}.json"
        assert target.read_text(encoding="utf-8") == source.read_text(encoding="utf-8")


def test_rerun_never_overwrites_modified_file(project_root: Path) -> None:
    """A user-edited example (or any same-named file) survives every
    subsequent start byte-for-byte."""
    Storage(project_root)
    target = _scaffold_dir(project_root) / "ssh-remote.json"
    target.write_text('{"id": "ssh-remote", "command": "mine", "enabled": true}\n')
    Storage(project_root)
    Storage(project_root)
    data = json.loads(target.read_text(encoding="utf-8"))
    assert data == {"id": "ssh-remote", "command": "mine", "enabled": True}


def test_rerun_is_idempotent(project_root: Path) -> None:
    """A second start changes nothing: same files, same content, no
    temp-file leftovers."""
    Storage(project_root)
    before = {
        p.name: p.read_bytes() for p in sorted(_scaffold_dir(project_root).iterdir())
    }
    Storage(project_root)
    after = {
        p.name: p.read_bytes() for p in sorted(_scaffold_dir(project_root).iterdir())
    }
    assert after == before


def test_examples_written_0600(project_root: Path) -> None:
    """The catalog folder is gitignored because edited examples carry
    secrets — scaffolded files get the store's 0600 mode."""
    if hasattr(stat, "S_IMODE"):
        Storage(project_root)
        for path in _scaffold_dir(project_root).glob("*.json"):
            assert stat.S_IMODE(path.stat().st_mode) == 0o600, path


def test_example_files_parse_as_valid_records(project_root: Path) -> None:
    """The PACKAGED templates themselves are valid per-server files:
    every one parses through `McpServerFile.parse` (a broken shipped
    example would scaffold a file the catalog then skips with a
    warning on every start)."""
    from drcode.mcp.client_config import _examples_dir

    for server_id in PROJECT_EXAMPLE_IDS:
        source = _examples_dir() / f"{server_id}.json"
        parsed = McpServerFile.parse(json.loads(source.read_text(encoding="utf-8")))
        assert parsed.server.id == server_id
        assert parsed.server.enabled is False
        assert parsed.roles == []


def test_direct_call_is_if_absent_and_returns_warnings(
    project_root: Path,
) -> None:
    """`ensure_project_examples` alone: creates the folder on demand,
    skips existing files, returns no warnings on the happy path."""
    assert ensure_project_examples(project_root) == []
    assert len(list(_scaffold_dir(project_root).glob("*.json"))) == len(
        PROJECT_EXAMPLE_IDS
    )
    assert ensure_project_examples(project_root) == []


def test_unwritable_target_is_never_fatal(project_root: Path) -> None:
    """An unwritable target (`.drcode/mcp-servers` occupied by a regular
    file, so the folder cannot be created) is skipped with warning texts
    — Storage init still succeeds and the function returns instead of
    raising."""
    drcode_dir = project_root / ".drcode"
    drcode_dir.mkdir(parents=True, exist_ok=True)
    (drcode_dir / "mcp-servers").write_text("not a directory\n")
    storage = Storage(project_root)
    assert storage.root == project_root  # init completed
    warnings = ensure_project_examples(project_root)
    assert warnings, "the write failure must be reported, not swallowed silently"
    assert all("mcp-servers" in w or "examples" in w for w in warnings)


def test_missing_packaged_template_degrades(
    project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A template missing from the installation (a broken bundle) is one
    skipped file with a warning — the other examples still scaffold."""
    monkeypatch.setattr(
        client_config,
        "_examples_dir",
        lambda: project_root / ".drcode" / "no-such-examples-dir",
    )
    warnings = ensure_project_examples(project_root)
    assert len(warnings) == len(PROJECT_EXAMPLE_IDS)
    assert not _scaffold_dir(project_root).exists()


def test_notify_sink_receives_warnings(
    project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When a notify sink is given, every warning text reaches it (the
    run-context callers turn them into service events); a raising sink
    must not kill the scaffold."""
    monkeypatch.setattr(
        client_config,
        "_examples_dir",
        lambda: project_root / ".drcode" / "no-such-examples-dir",
    )
    received: list[str] = []

    def sink(text: str) -> None:
        received.append(text)
        raise RuntimeError("sink boom")

    warnings = ensure_project_examples(project_root, notify=sink)
    assert warnings and received == warnings
