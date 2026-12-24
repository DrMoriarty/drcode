"""The MCP-catalog scaffold regression guard.

The OLD `.drcode/mcp-servers.json.example` scaffolding
(`ensure_project_example`) is gone: the catalog is a folder of per-server
files now (task #69850d1e), and the NEW example servers are installed by
a separate follow-up task (#abeb1388). Until that task lands, startup
must scaffold NOTHING into the project's MCP config.
"""

from __future__ import annotations

from pathlib import Path

from drcode.storage import Storage


def test_storage_init_scaffolds_nothing_mcp_related(project_root: Path) -> None:
    """Startup creates neither the old example file nor a catalog folder —
    example servers come with the follow-up example task, the real
    catalog is created only by an explicit save."""
    Storage(project_root)
    assert not (project_root / ".drcode" / "mcp-servers.json.example").exists()
    assert not (project_root / ".drcode" / "mcp-servers.json").exists()
    assert not (project_root / ".drcode" / "mcp-servers").exists()
