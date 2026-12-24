"""Shared helpers for the MCP-catalog tests.

The test suites still SPEAK the old single-file dialect (`{"servers":
[...], "roles": {...}}` dicts) because it is a compact way to describe a
whole catalog; `write_catalog` translates that shape into the NEW
per-server folder layout (one `<id>.json` file per server, roles and
budget flattened into each file), so the call sites stay readable and
the store is always exercised through real files.
"""

from __future__ import annotations

import json
from pathlib import Path

from drcode.mcp.client_config import MCP_SERVERS_DIRNAME


def write_catalog(directory: Path, data: object) -> Path:
    """Write an old-dialect catalog description into `directory`
    (the per-server folder layout). Returns the folder."""
    directory.mkdir(parents=True, exist_ok=True)
    if not isinstance(data, dict):
        raise TypeError("write_catalog expects the {servers, roles} shape")
    roles: dict[str, list[str]] = data.get("roles") or {}
    for raw in data.get("servers", []):
        if not isinstance(raw, dict) or not raw.get("id"):
            continue  # junk records have no file of their own
        server_id = raw["id"]
        payload = dict(raw)
        payload["roles"] = [
            role
            for role, ids in roles.items()
            if isinstance(ids, list) and server_id in ids
        ]
        if "tool_budget_tokens" in data:
            payload["tool_budget_tokens"] = data["tool_budget_tokens"]
        (directory / f"{server_id}.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )
    return directory


def user_catalog_dir() -> Path:
    """The user-level catalog folder of the current (sandboxed) config."""
    from drcode.mcp.client_config import user_servers_dir

    return user_servers_dir()


def project_catalog_dir(project_root: Path) -> Path:
    return project_root / ".drcode" / MCP_SERVERS_DIRNAME
