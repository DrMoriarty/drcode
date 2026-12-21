"""MCP client, stage 1 (docs/mcp-client-design.md §1-§2, §6-§7).

Covers the config layer (McpServersStore: two-layer merge, tolerance,
gitignore entry, mode-0600 writes), the role gating of
`mcp_toolsets_for` (empty matrix = no tools, ever) and the builder seam
(`toolsets=` is a pure extension point: the default builds stay exactly
as before, prefixed tools appear when passed).
"""

from __future__ import annotations

import json
import stat
from pathlib import Path

import pytest
from pydantic_ai import RunContext
from pydantic_ai.models.test import TestModel
from pydantic_ai.toolsets import FunctionToolset, PrefixedToolset
from pydantic_ai.usage import RunUsage

from drcode import gitignore
from drcode.agent_build import (
    build_agent,
    build_resolver_agent,
    build_resolver_reviewer_agent,
    build_tester_agent,
)
from drcode.config import Config
from drcode.mcp import client_toolsets
from drcode.mcp.client_config import (
    MCP_SERVERS_FILENAME,
    OAUTH_INIT_TIMEOUT,
    McpServerEntry,
    McpServersFile,
    McpServersStore,
    project_servers_file,
    user_servers_file,
)
from drcode.mcp.client_toolsets import SafeToolset, mcp_toolsets_for, resolve_prefix
from drcode.models import TaskKind
from drcode.providers import AgentRole

ALL_AGENT_ROLES = (
    AgentRole.CODING,
    AgentRole.RESEARCH,
    AgentRole.TESTER,
    AgentRole.RESOLVER,
)


# -- helpers ---------------------------------------------------------------


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def user_config(data: object) -> None:
    write_json(user_servers_file(), data)


def project_config(root: Path, data: object) -> None:
    write_json(project_servers_file(root), data)


def _tool_names(toolsets: list) -> list[str]:
    # Stage 2: every assembled toolset is SafeToolset(PrefixedToolset(...)).
    names = []
    for toolset in toolsets:
        if isinstance(toolset, SafeToolset):
            toolset = toolset.wrapped
        assert isinstance(toolset, PrefixedToolset)
        names.append(toolset.prefix)
    return sorted(names)


def _agent_tool_names(agent) -> list[str]:
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage(), retries={})

    async def run():
        tools = await agent._get_toolset().get_tools(ctx)
        return sorted(t if isinstance(t, str) else t.name for t in tools)

    import asyncio

    return asyncio.run(run())


# -- config: load / merge / tolerance ---------------------------------------


def test_missing_files_yield_empty_default(project_root: Path) -> None:
    config, warnings = McpServersStore(
        project_path=project_servers_file(project_root)
    ).load()
    assert config.servers == []
    assert config.roles == {}
    assert warnings == []


def test_merge_union_by_id_project_wins(project_root: Path) -> None:
    user_config(
        {
            "servers": [
                {
                    "id": "ssh-remote",
                    "transport": "stdio",
                    "command": "npx",
                    "args": ["-y", "@tufantunc/ssh-mcp"],
                },
                {
                    "id": "legacy",
                    "transport": "http",
                    "url": "http://127.0.0.1:9000/mcp",
                },
            ],
            "roles": {"coding": ["ssh-remote", "legacy"]},
        }
    )
    # The project redefines ssh-remote (transport change) and adds one.
    project_config(
        project_root,
        {
            "servers": [
                {
                    "id": "ssh-remote",
                    "transport": "http",
                    "url": "http://127.0.0.1:9001/mcp",
                    "headers": {"Authorization": "Bearer x"},
                },
                {"id": "extra", "transport": "stdio", "command": "uvx", "args": ["m"]},
            ],
            "roles": {"coding": ["ssh-remote", "extra"]},
        },
    )
    config, warnings = McpServersStore(
        project_path=project_servers_file(project_root)
    ).load()
    assert [s.id for s in config.servers] == ["ssh-remote", "legacy", "extra"]
    ssh = config.server_by_id("ssh-remote")
    assert ssh is not None and ssh.transport == "http"
    assert ssh.headers == {"Authorization": "Bearer x"}
    # A role key present in the project file overrides that role's list.
    assert config.roles == {"coding": ["ssh-remote", "extra"]}
    assert warnings == []


def test_corrupted_file_is_skipped_with_warning(project_root: Path) -> None:
    user_config(
        {
            "servers": [{"id": "ok", "transport": "stdio", "command": "x"}],
            "roles": {"coding": ["ok"]},
        }
    )
    secret = "Bearer super-secret-token"
    broken_path = project_servers_file(project_root)
    broken_path.parent.mkdir(parents=True, exist_ok=True)
    broken_path.write_text(
        json.dumps(
            {
                "servers": [
                    {
                        "id": "p",
                        "transport": "http",
                        "url": "http://x/mcp",
                        "headers": {"Authorization": secret},
                    }
                ]
            }
        ).replace("}", "broken"),
        encoding="utf-8",
    )
    config, warnings = McpServersStore(
        project_path=project_servers_file(project_root)
    ).load()
    # The broken layer is skipped WHOLE, the user layer survives.
    assert [s.id for s in config.servers] == ["ok"]
    assert len(warnings) == 1 and "invalid JSON" in warnings[0]
    # Secrets never reach the warning texts (file paths and error classes
    # only — the env/headers content is never quoted).
    assert all(secret not in w for w in warnings)


def test_junk_records_dropped_valid_ones_survive(project_root: Path) -> None:
    user_config(
        {
            "servers": [
                {"id": "good", "transport": "stdio", "command": "x"},
                {"id": "no-transport"},  # stdio without command → junk
                {"junk": True},  # no id → junk
                "not-even-a-dict",
                42,
            ],
            "roles": {"tester": ["good", "no-transport"], "nonsense": ["x"]},
        }
    )
    config, warnings = McpServersStore(
        project_path=project_servers_file(project_root)
    ).load()
    assert [s.id for s in config.servers] == ["good"]
    # Unknown role keys and references to dropped records are not fatal —
    # the resolver just never finds them.
    assert config.roles == {"tester": ["good", "no-transport"]}
    assert warnings == []


def test_record_coercion_is_tolerant() -> None:
    file = McpServersFile.model_validate(
        {
            "servers": [
                {
                    "id": "ssh",
                    "transport": "stdio",
                    "command": "npx",
                    "env": {"N": 1, "S": "v"},  # non-str values stringified
                    "init_timeout": "junk",  # → default
                    "call_timeout": -5,  # → default
                    "unknown_key": "ignored",  # tolerated, not fatal
                },
                {"id": "", "transport": "stdio", "command": "x"},  # junk
                {"id": "h", "transport": "http"},  # http without url → junk
            ]
        }
    )
    assert [s.id for s in file.servers] == ["ssh"]
    entry = file.servers[0]
    assert entry.env == {"N": "1", "S": "v"}
    assert entry.init_timeout == 5.0 and entry.call_timeout == 300.0


def test_project_file_with_roles_only_is_valid(project_root: Path) -> None:
    user_config(
        {
            "servers": [{"id": "ssh", "transport": "stdio", "command": "x"}],
            "roles": {"coding": ["ssh"], "tester": ["ssh"]},
        }
    )
    project_config(project_root, {"roles": {"tester": []}})
    config, warnings = McpServersStore(
        project_path=project_servers_file(project_root)
    ).load()
    assert config.roles == {"coding": ["ssh"], "tester": []}
    assert warnings == []


def test_gitignore_entry_present() -> None:
    # The project file carries secrets (env/headers) — it must be in the
    # private subset, next to the `.drcode/mcp.json` precedent.
    assert ".drcode/mcp-servers.json" in gitignore.GITIGNORE_ENTRIES


def test_save_project_writes_mode_0600(project_root: Path) -> None:
    path = project_servers_file(project_root)
    store = McpServersStore(project_path=path)
    data = McpServersFile.model_validate(
        {
            "servers": [
                {
                    "id": "ssh",
                    "transport": "http",
                    "url": "http://x/mcp",
                    "headers": {"Authorization": "Bearer s"},
                }
            ],
            "roles": {"coding": ["ssh"]},
        }
    )
    written = store.save_project(data)
    assert written == path
    mode = stat.S_IMODE(path.stat().st_mode)
    assert mode == 0o600
    roundtripped, _ = McpServersStore(project_path=path).load()
    assert roundtripped.servers[0].headers == {"Authorization": "Bearer s"}


def test_save_refuses_default_resolved_store_inside_agent(monkeypatch) -> None:
    # Incident ebe6ba15 pattern: a store constructed inside a drcode agent's
    # verification snippet must never write the real user-level catalog.
    monkeypatch.setenv("DRCODE_TASK_ID", "4bcf3332")
    with pytest.raises(ValueError, match="drcode run"):
        McpServersStore(user_path=None).save_user(McpServersFile())


def test_user_file_path_resolves_dynamically(monkeypatch, tmp_path: Path) -> None:
    from drcode import config as config_module

    monkeypatch.setattr(config_module, "_USER_CONFIG_DIR", tmp_path / "cfg")
    assert user_servers_file() == tmp_path / "cfg" / MCP_SERVERS_FILENAME


# -- gating (§1.3) -----------------------------------------------------------


def test_empty_matrix_yields_no_toolsets_for_any_role(
    project_root: Path,
) -> None:
    user_config({"servers": [{"id": "ssh", "transport": "stdio", "command": "x"}]})
    for role in ALL_AGENT_ROLES:
        (toolsets,) = (mcp_toolsets_for(role, project_root=project_root),)
        assert toolsets == []
    # With no files at all, too.
    empty_root = project_root / "nowhere"
    for role in ALL_AGENT_ROLES:
        assert mcp_toolsets_for(role, project_root=empty_root) == []


def test_compaction_and_subagent_never_get_toolsets(project_root: Path) -> None:
    # COMPACTION is listed in the format for completeness; the summarizer
    # must never carry tools. SUBAGENT (read-only research) is not gateable
    # at all.
    user_config(
        {
            "servers": [{"id": "ssh", "transport": "stdio", "command": "x"}],
            "roles": {
                "compaction": ["ssh"],
                "coding": ["ssh"],
                "tester": ["ssh"],
                "research": ["ssh"],
                "resolver": ["ssh"],
            },
        }
    )
    assert mcp_toolsets_for(AgentRole.COMPACTION, project_root=project_root) == []
    assert mcp_toolsets_for(AgentRole.SUBAGENT, project_root=project_root) == []
    for role in (AgentRole.CODING, AgentRole.TESTER):
        assert mcp_toolsets_for(role, project_root=project_root)


def test_role_gating_is_exact(project_root: Path) -> None:
    user_config(
        {
            "servers": [{"id": "ssh", "transport": "stdio", "command": "x"}],
            "roles": {"coding": ["ssh"]},
        }
    )
    coding = mcp_toolsets_for(AgentRole.CODING, project_root=project_root)
    assert _tool_names(coding) == ["ssh"]  # prefix defaults to the id
    assert all(
        isinstance(t, SafeToolset) and isinstance(t.wrapped, PrefixedToolset)
        for t in coding
    )
    for role in (AgentRole.RESEARCH, AgentRole.TESTER, AgentRole.RESOLVER):
        assert mcp_toolsets_for(role, project_root=project_root) == []


def test_disabled_server_skipped_with_note(project_root: Path) -> None:
    user_config(
        {
            "servers": [
                {
                    "id": "off",
                    "transport": "stdio",
                    "command": "x",
                    "enabled": False,
                }
            ],
            "roles": {"coding": ["off"]},
        }
    )
    notes: list[str] = []
    assert (
        mcp_toolsets_for(
            AgentRole.CODING, project_root=project_root, notify=notes.append
        )
        == []
    )
    assert len(notes) == 1 and "disabled" in notes[0]


def test_unknown_server_id_warns_but_never_fails(project_root: Path) -> None:
    user_config({"roles": {"coding": ["ghost"]}})
    notes: list[str] = []
    assert (
        mcp_toolsets_for(
            AgentRole.CODING, project_root=project_root, notify=notes.append
        )
        == []
    )
    assert len(notes) == 1 and "ghost" in notes[0]


def test_project_layer_read_from_drcode_dir(project_root: Path) -> None:
    project_config(
        project_root,
        {
            "servers": [
                {
                    "id": "proj",
                    "transport": "http",
                    "url": "http://127.0.0.1:9000/mcp",
                    "prefix": "pfx",
                }
            ],
            "roles": {"research": ["proj"]},
        },
    )
    toolsets = mcp_toolsets_for(AgentRole.RESEARCH, project_root=project_root)
    assert _tool_names(toolsets) == ["pfx"]


def test_prefix_collision_forces_disambiguation(project_root: Path) -> None:
    user_config(
        {
            "servers": [
                {
                    "id": "one",
                    "transport": "stdio",
                    "command": "x",
                    "prefix": "ssh",
                },
                {
                    "id": "two",
                    "transport": "stdio",
                    "command": "y",
                    "prefix": "ssh",
                },
            ],
            "roles": {"coding": ["one", "two"]},
        }
    )
    notes: list[str] = []
    toolsets = mcp_toolsets_for(
        AgentRole.CODING, project_root=project_root, notify=notes.append
    )
    assert _tool_names(toolsets) == ["ssh", "ssh_two"]
    assert any("collision" in n for n in notes)


def test_resolve_prefix_coerces_empty_to_id() -> None:
    from drcode.mcp.client_config import McpServerEntry

    base = {"transport": "stdio", "command": "x"}
    assert resolve_prefix(McpServerEntry.model_validate({"id": "a", **base})) == "a"
    assert (
        resolve_prefix(McpServerEntry.model_validate({"id": "a", "prefix": "", **base}))
        == "a"
    )
    assert (
        resolve_prefix(
            McpServerEntry.model_validate({"id": "a", "prefix": "ssh", **base})
        )
        == "ssh"
    )


# -- the builder seam (§2.1) -------------------------------------------------


def test_default_builders_register_no_user_toolsets(fake_config: Config) -> None:
    # Regression: with no MCP config the agents must be constructed exactly
    # as before the feature — `toolsets=None`, empty user toolsets.
    assert build_agent(fake_config)._user_toolsets == []
    assert build_tester_agent(fake_config)._user_toolsets == []
    assert build_resolver_agent(fake_config)._user_toolsets == []
    assert build_resolver_reviewer_agent(fake_config)._user_toolsets == []
    # An explicitly EMPTY list is the same thing.
    assert build_agent(fake_config, mcp_toolsets=[])._user_toolsets == []


def test_passed_toolsets_land_under_prefix_and_native_set_unchanged(
    fake_config: Config,
) -> None:
    def ping() -> str:
        return "pong"

    native = _agent_tool_names(build_agent(fake_config))
    mcp_agent = build_agent(
        fake_config,
        mcp_toolsets=[PrefixedToolset(FunctionToolset([ping]), "mcpx")],
    )
    names = _agent_tool_names(mcp_agent)
    assert "mcpx_ping" in names
    # No bare names leak: the prefixed toolset adds exactly one tool.
    assert [n for n in names if not n.startswith("mcpx_")] == native


def test_two_servers_same_tool_names_do_not_collide(fake_config: Config) -> None:
    def ping() -> str:
        return "pong"

    mcp_agent = build_agent(
        fake_config,
        kind=TaskKind.FEATURE,
        mcp_toolsets=[
            PrefixedToolset(FunctionToolset([ping]), "one"),
            PrefixedToolset(FunctionToolset([ping]), "two"),
        ],
    )
    names = _agent_tool_names(mcp_agent)
    assert "one_ping" in names and "two_ping" in names


def test_all_builder_kinds_accept_the_seam(fake_config: Config) -> None:
    def ping() -> str:
        return "pong"

    toolsets = [PrefixedToolset(FunctionToolset([ping]), "m")]
    for builder in (
        build_tester_agent,
        build_resolver_agent,
        build_resolver_reviewer_agent,
    ):
        agent = builder(fake_config, mcp_toolsets=toolsets)
        assert len(agent._user_toolsets) == 1


# -- OAuth http servers (design doc §9 addendum) -----------------------------


OAUTH_RECORD = {
    "id": "idp-mcp",
    "transport": "http",
    "url": "https://idp.example.com/core/mcp",
    "oauth": {
        "client_id": "idp-mcp-agent-prod",
        "scope": "openid profile mcp.invoke",
        "callback_port": 19876,
        "redirect_uri": "http://127.0.0.1:19876/mcp/oauth/callback",
    },
}


def test_oauth_block_accepted_and_parsed() -> None:
    entry = McpServerEntry.model_validate(OAUTH_RECORD)
    oauth = entry.oauth
    assert oauth is not None
    assert oauth.client_id == "idp-mcp-agent-prod"
    assert oauth.scope == "openid profile mcp.invoke"
    assert oauth.callback_port == 19876
    assert oauth.client_secret is None
    # The explicit redirect_uri is consistent with callback_port and is
    # the flow's ACTUAL redirect (exact-match contract with the IdP).
    assert oauth.effective_redirect_uri == "http://127.0.0.1:19876/mcp/oauth/callback"


def test_oauth_redirect_uri_derives_callback_port() -> None:
    entry = McpServerEntry.model_validate(
        {
            "id": "x",
            "transport": "http",
            "url": "https://x/mcp",
            "oauth": {
                "client_id": "c",
                "redirect_uri": "http://127.0.0.1:20123/callback",
            },
        }
    )
    assert entry.oauth is not None and entry.oauth.callback_port == 20123


def test_oauth_minimal_block_only_client_id() -> None:
    # No port/redirect: fastmcp picks a random free callback port.
    entry = McpServerEntry.model_validate(
        {
            "id": "x",
            "transport": "http",
            "url": "https://x/mcp",
            "oauth": {"client_id": "c"},
        }
    )
    assert entry.oauth is not None
    assert entry.oauth.callback_port is None
    assert entry.oauth.effective_redirect_uri is None


@pytest.mark.parametrize("raw", [{}, {"client_id": ""}, {"client_id": "   "}])
def test_oauth_without_client_id_is_valid_dcr(raw: object) -> None:
    # `client_id` is optional: absent (or empty) means fastmcp performs
    # dynamic client registration (DCR, RFC 7591) on the server's
    # registration endpoint — the record is NOT junk anymore.
    entry = McpServerEntry.model_validate(
        {"id": "x", "transport": "http", "url": "https://x/mcp", "oauth": raw}
    )
    assert entry.oauth is not None
    assert entry.oauth.client_id is None


def test_oauth_dcr_record_loads_without_warning(project_root: Path) -> None:
    # A record whose oauth block omits client_id must not only validate —
    # it must survive the file-level tolerance as a normal server,
    # silently (no drop warning, nothing to debug).
    user_config(
        {
            "servers": [
                {
                    "id": "dcr",
                    "transport": "http",
                    "url": "https://x/mcp",
                    "oauth": {},
                }
            ],
            "roles": {"coding": ["dcr"]},
        }
    )
    config, warnings = McpServersStore(
        project_path=project_servers_file(project_root)
    ).load()
    assert [s.id for s in config.servers] == ["dcr"]
    assert warnings == []
    oauth = config.servers[0].oauth
    assert oauth is not None and oauth.client_id is None


def test_oauth_default_redirect_unchanged_without_redirect_uri() -> None:
    # The fastmcp default shape is kept when no redirect_uri is given —
    # the exact-redirect pinning must not change it.
    entry = McpServerEntry.model_validate(
        {
            "id": "x",
            "transport": "http",
            "url": "https://x/mcp",
            "oauth": {"client_id": "c", "callback_port": 20123},
        }
    )
    assert entry.oauth is not None
    assert entry.oauth.redirect_uri is None
    assert entry.oauth.effective_redirect_uri == "http://localhost:20123/callback"


@pytest.mark.parametrize(
    "oauth",
    [
        "yes",  # not even a dict
        {"client_id": "c", "callback_port": 0},  # out of range
        {"client_id": "c", "callback_port": 70000},
        {"client_id": "c", "callback_port": True},  # bool is not a port
        {  # redirect port disagrees with callback_port
            "client_id": "c",
            "callback_port": 19876,
            "redirect_uri": "http://127.0.0.1:19999/cb",
        },
        {"client_id": "c", "redirect_uri": "ftp://x/cb"},  # not http(s)
        {"client_id": "c", "redirect_uri": "https://x/no-port"},  # no port
        {"client_id": "c", "redirect_uri": "http://:19876/cb"},  # no host
    ],
)
def test_junk_oauth_block_drops_record_with_warning(
    oauth: object, project_root: Path
) -> None:
    user_config(
        {
            "servers": [
                {"id": "good", "transport": "stdio", "command": "x"},
                {
                    "id": "broken",
                    "transport": "http",
                    "url": "https://x/mcp",
                    "oauth": oauth,
                    # a secret nearby must never reach the warning text:
                    "headers": {"Authorization": "Bearer super-secret"},
                },
            ],
            "roles": {"coding": ["good", "broken"]},
        }
    )
    config, warnings = McpServersStore(
        project_path=project_servers_file(project_root)
    ).load()
    assert [s.id for s in config.servers] == ["good"]
    assert len(warnings) == 1
    assert "broken" in warnings[0] and "oauth" in warnings[0]
    assert "super-secret" not in warnings[0]


def test_non_oauth_junk_record_still_dropped_silently(
    project_root: Path,
) -> None:
    # Regression: the oauth-drop warning does not spill over to the
    # pre-existing silent drop of ordinary junk records.
    user_config(
        {
            "servers": [
                {"id": "good", "transport": "stdio", "command": "x"},
                {"id": "no-transport"},
            ],
            "roles": {"coding": ["good"]},
        }
    )
    config, warnings = McpServersStore(
        project_path=project_servers_file(project_root)
    ).load()
    assert [s.id for s in config.servers] == ["good"]
    assert warnings == []


def test_oauth_block_survives_save_roundtrip(project_root: Path) -> None:
    path = project_servers_file(project_root)
    store = McpServersStore(project_path=path)
    data = McpServersFile.model_validate(
        {"servers": [OAUTH_RECORD], "roles": {"research": ["idp-mcp"]}}
    )
    store.save_project(data)
    roundtripped, _ = McpServersStore(project_path=path).load()
    oauth = roundtripped.servers[0].oauth
    assert oauth is not None and oauth.client_id == "idp-mcp-agent-prod"
    # The bookkeeping field never lands in the file.
    assert '"drop_notes"' not in path.read_text(encoding="utf-8")


def test_stdio_record_tolerates_oauth_block() -> None:
    # oauth is only meaningful for http; on stdio it is validated but
    # ignored (no crash, no special-casing).
    entry = McpServerEntry.model_validate(
        {"id": "s", "transport": "stdio", "command": "x", "oauth": {"client_id": "c"}}
    )
    assert entry.oauth is not None and entry.oauth.client_id == "c"


# -- toolset assembly: oauth http records ------------------------------------


class _FakeOAuth:
    """Records the constructor kwargs — no network, no browser.

    Everything beyond `mcp_url` arrives as **kwargs (mirroring fastmcp's
    keyword-only-style OAuth API), so a test can tell an ABSENT kwarg
    (`"client_id" not in kwargs` — fastmcp's DCR path) from a None one.
    """

    last: _FakeOAuth | None = None

    def __init__(self, mcp_url=None, **kwargs):
        self.mcp_url = mcp_url
        self.scopes = kwargs.get("scopes")
        self.client_id = kwargs.get("client_id")
        self.client_secret = kwargs.get("client_secret")
        self.callback_port = kwargs.get("callback_port")
        self.callback_host = kwargs.get("callback_host")
        self.redirect_uri = kwargs.get("redirect_uri")
        self.token_storage = kwargs.get("token_storage")
        self.kwargs = kwargs
        _FakeOAuth.last = self


class _FakeClient:
    """Mimics fastmcp.Client: a pre-built client carrying auth + timeouts."""

    def __init__(self, transport, auth=None, init_timeout=None, timeout=None):
        self.transport = transport
        self.auth = auth
        self.init_timeout = init_timeout
        self.timeout = timeout


class _FakeMCPToolset:
    """Captures what the builder passed instead of connecting."""

    def __init__(self, client=None, **kwargs):
        self.client = client
        self.kwargs = kwargs


def _patch_stack(monkeypatch) -> None:
    monkeypatch.setattr(
        client_toolsets,
        "_import_client_stack",
        lambda warn: (_FakeMCPToolset, _FakeClient, None, {}, _FakeOAuth),
    )


def test_oauth_http_record_builds_prebuilt_client_with_auth(
    monkeypatch, project_root: Path
) -> None:
    _patch_stack(monkeypatch)
    user_config({"servers": [OAUTH_RECORD], "roles": {"coding": ["idp-mcp"]}})
    toolsets = mcp_toolsets_for(AgentRole.CODING, project_root=project_root)
    assert len(toolsets) == 1
    provider = _FakeOAuth.last
    assert provider is not None
    assert provider.mcp_url == "https://idp.example.com/core/mcp"
    assert provider.client_id == "idp-mcp-agent-prod"
    assert provider.scopes == "openid profile mcp.invoke"
    assert provider.callback_port == 19876
    assert provider.client_secret is None
    # The pre-built Client carries the auth provider and the timeouts
    # itself (MCPToolset must NOT get init_timeout/read_timeout). No
    # explicit init_timeout → the 300 s oauth window (OAUTH_INIT_TIMEOUT),
    # not the 5 s DEFAULT_INIT_TIMEOUT: the whole interactive flow
    # (discovery → DCR → browser → callback → code exchange) must fit
    # inside the first connect's `anyio.fail_after(init_timeout)`.
    inner = toolsets[0].wrapped.wrapped.wrapped.wrapped
    assert isinstance(inner, _FakeMCPToolset)
    assert isinstance(inner.client, _FakeClient)
    assert inner.client.auth is provider
    assert inner.client.init_timeout == OAUTH_INIT_TIMEOUT == 300.0
    assert inner.client.timeout == 300.0
    assert "init_timeout" not in inner.kwargs
    assert "read_timeout" not in inner.kwargs
    # The full §2.2 wrapper chain is intact for oauth records too.
    assert isinstance(toolsets[0], SafeToolset)


def test_oauth_record_init_timeout_defaults_to_300() -> None:
    # No explicit init_timeout: the record keeps None (so "not set" stays
    # distinguishable from an explicit 5.0) and resolves to the 300 s
    # oauth window — the interactive flow (discovery → DCR → browser →
    # callback → code exchange) must fit inside the first connect.
    entry = McpServerEntry.model_validate(OAUTH_RECORD)
    assert entry.init_timeout is None
    assert entry.effective_init_timeout == OAUTH_INIT_TIMEOUT == 300.0


def test_oauth_record_explicit_init_timeout_wins() -> None:
    # An explicit value in the record always beats the oauth default —
    # including an explicit 5.0.
    entry = McpServerEntry.model_validate({**OAUTH_RECORD, "init_timeout": 30})
    assert entry.init_timeout == 30.0
    assert entry.effective_init_timeout == 30.0


def test_oauth_record_junk_init_timeout_degrades_to_300() -> None:
    # §3.1 degrade contract: junk never raises; on an oauth record it
    # degrades to the oauth window (300 s), not to 5 s.
    entry = McpServerEntry.model_validate({**OAUTH_RECORD, "init_timeout": "junk"})
    assert entry.init_timeout is None
    assert entry.effective_init_timeout == 300.0


def test_http_record_without_oauth_keeps_default_init_timeout() -> None:
    # The new oauth window does not leak into plain http records: absent
    # or junk init_timeout still degrades to DEFAULT_INIT_TIMEOUT (5 s).
    plain = {"id": "h", "transport": "http", "url": "https://x/mcp"}
    assert McpServerEntry.model_validate(plain).effective_init_timeout == 5.0
    assert (
        McpServerEntry.model_validate(
            {**plain, "init_timeout": "junk"}
        ).effective_init_timeout
        == 5.0
    )
    assert (
        McpServerEntry.model_validate(
            {**plain, "init_timeout": 7}
        ).effective_init_timeout
        == 7.0
    )
    # A stdio record carrying an (ignored) oauth block is NOT an oauth
    # record: it keeps the 5 s default too.
    stdio_oauth = McpServerEntry.model_validate(
        {"id": "s", "transport": "stdio", "command": "x", "oauth": {"client_id": "c"}}
    )
    assert stdio_oauth.effective_init_timeout == 5.0


def test_oauth_builder_uses_300_default_init_timeout(
    monkeypatch, project_root: Path
) -> None:
    _patch_stack(monkeypatch)
    user_config({"servers": [OAUTH_RECORD], "roles": {"coding": ["idp-mcp"]}})
    toolsets = mcp_toolsets_for(AgentRole.CODING, project_root=project_root)
    inner = toolsets[0].wrapped.wrapped.wrapped.wrapped
    assert inner.client.init_timeout == 300.0


def test_oauth_builder_keeps_explicit_init_timeout(
    monkeypatch, project_root: Path
) -> None:
    _patch_stack(monkeypatch)
    user_config(
        {
            "servers": [{**OAUTH_RECORD, "init_timeout": 30.0}],
            "roles": {"coding": ["idp-mcp"]},
        }
    )
    toolsets = mcp_toolsets_for(AgentRole.CODING, project_root=project_root)
    inner = toolsets[0].wrapped.wrapped.wrapped.wrapped
    assert inner.client.init_timeout == 30.0


def test_oauth_client_secret_reaches_the_provider(
    monkeypatch, project_root: Path
) -> None:
    _patch_stack(monkeypatch)
    record = {
        **OAUTH_RECORD,
        "oauth": {**OAUTH_RECORD["oauth"], "client_secret": "s3cret"},
    }
    user_config({"servers": [record], "roles": {"coding": ["idp-mcp"]}})
    mcp_toolsets_for(AgentRole.CODING, project_root=project_root)
    assert _FakeOAuth.last is not None
    assert _FakeOAuth.last.client_secret == "s3cret"


def test_oauth_redirect_uri_and_host_reach_the_provider(
    monkeypatch, project_root: Path
) -> None:
    # The exact-redirect contract: the provider gets the configured
    # redirect_uri verbatim and a callback_host matching its host, so the
    # local callback server binds to the address the IdP redirects to.
    _patch_stack(monkeypatch)
    user_config({"servers": [OAUTH_RECORD], "roles": {"coding": ["idp-mcp"]}})
    mcp_toolsets_for(AgentRole.CODING, project_root=project_root)
    provider = _FakeOAuth.last
    assert provider is not None
    assert provider.redirect_uri == "http://127.0.0.1:19876/mcp/oauth/callback"
    assert provider.callback_host == "127.0.0.1"


def test_oauth_without_redirect_uri_passes_no_host(
    monkeypatch, project_root: Path
) -> None:
    # Default shape: no redirect_uri → no callback_host/redirect_uri kwargs
    # reach the provider at all (fastmcp's own defaults stay in force).
    _patch_stack(monkeypatch)
    record = {
        "id": "plain",
        "transport": "http",
        "url": "https://x/mcp",
        "oauth": {"client_id": "c", "callback_port": 20123},
    }
    user_config({"servers": [record], "roles": {"coding": ["plain"]}})
    mcp_toolsets_for(AgentRole.CODING, project_root=project_root)
    provider = _FakeOAuth.last
    assert provider is not None
    assert provider.redirect_uri is None
    assert provider.callback_host is None


def test_oauth_dcr_provider_built_without_client_id(
    monkeypatch, project_root: Path
) -> None:
    # oauth without client_id → DCR mode: the provider is built with the
    # `client_id` kwarg ABSENT (fastmcp >= 4.2.5 then registers the
    # client dynamically, RFC 7591) — not merely None.
    _patch_stack(monkeypatch)
    record = {
        "id": "dcr",
        "transport": "http",
        "url": "https://x/mcp",
        "oauth": {},
    }
    user_config({"servers": [record], "roles": {"coding": ["dcr"]}})
    mcp_toolsets_for(AgentRole.CODING, project_root=project_root)
    provider = _FakeOAuth.last
    assert provider is not None
    assert provider.client_id is None
    assert "client_id" not in provider.kwargs


def test_oauth_empty_client_id_builds_provider_without_client_id(
    monkeypatch, project_root: Path
) -> None:
    # An empty (or whitespace) client_id normalizes to None in the config
    # and takes the same DCR path as an absent one.
    _patch_stack(monkeypatch)
    record = {
        "id": "dcr",
        "transport": "http",
        "url": "https://x/mcp",
        "oauth": {"client_id": "   "},
    }
    user_config({"servers": [record], "roles": {"coding": ["dcr"]}})
    mcp_toolsets_for(AgentRole.CODING, project_root=project_root)
    provider = _FakeOAuth.last
    assert provider is not None
    assert provider.client_id is None
    assert "client_id" not in provider.kwargs


def test_oauth_static_client_id_still_reaches_the_provider(
    monkeypatch, project_root: Path
) -> None:
    # Regression on the static-client path: an explicit client_id is
    # passed through as before (DCR must not kick in).
    _patch_stack(monkeypatch)
    user_config({"servers": [OAUTH_RECORD], "roles": {"coding": ["idp-mcp"]}})
    mcp_toolsets_for(AgentRole.CODING, project_root=project_root)
    provider = _FakeOAuth.last
    assert provider is not None
    assert provider.client_id == "idp-mcp-agent-prod"
    assert provider.kwargs["client_id"] == "idp-mcp-agent-prod"


# -- persistent token storage (§9 addendum: Keyring → FileTree → Memory) -----


@pytest.fixture
def fresh_token_storage(monkeypatch) -> None:
    """Reset the per-process token-storage cache so a test exercises the
    full backend chain (and cannot inherit the previous test's store)."""
    monkeypatch.setattr(client_toolsets, "_TOKEN_STORAGE", None)


@pytest.fixture
def seeded_token_storage(monkeypatch):
    """Pre-seed the cache with an in-memory store: the real-fastmcp tests
    below must never touch a real keychain or the real token directory."""
    from key_value.aio.stores.memory import MemoryStore

    store = MemoryStore()
    monkeypatch.setattr(client_toolsets, "_TOKEN_STORAGE", store)
    return store


def test_oauth_provider_gets_keyring_storage(
    monkeypatch, project_root: Path, fresh_token_storage: None
) -> None:
    # A usable keyring backend → the provider gets a KeyringStore under
    # the drcode-mcp service name (per-server separation is the adapter's
    # job, the service name stays fixed).
    pytest.importorskip("key_value.aio.stores.keyring")
    from key_value.aio.stores.keyring import KeyringStore

    monkeypatch.setattr(client_toolsets, "_keyring_backend_available", lambda: True)
    _patch_stack(monkeypatch)
    user_config({"servers": [OAUTH_RECORD], "roles": {"coding": ["idp-mcp"]}})
    toolsets = mcp_toolsets_for(AgentRole.CODING, project_root=project_root)
    assert len(toolsets) == 1
    provider = _FakeOAuth.last
    assert provider is not None
    assert isinstance(provider.token_storage, KeyringStore)
    assert provider.token_storage._service_name == "drcode-mcp"


def test_oauth_provider_falls_back_to_filetree_storage(
    monkeypatch, project_root: Path, fresh_token_storage: None
) -> None:
    # No usable keyring backend (absent package, headless machine, locked
    # keychain — the probe stub covers all of them) → the file-tree store
    # under the SANDBOXED user config dir, mode 0700.
    monkeypatch.setattr(client_toolsets, "_keyring_backend_available", lambda: False)
    _patch_stack(monkeypatch)
    user_config({"servers": [OAUTH_RECORD], "roles": {"coding": ["idp-mcp"]}})
    mcp_toolsets_for(AgentRole.CODING, project_root=project_root)
    provider = _FakeOAuth.last
    assert provider is not None
    store = provider.token_storage
    assert store is not None
    assert type(store).__name__ == "FileTreeStore"
    import drcode.config as config_module

    tokens_dir = config_module._USER_CONFIG_DIR / "mcp-tokens"
    assert Path(str(store._data_directory)) == tokens_dir
    assert tokens_dir.is_dir()
    assert stat.S_IMODE(tokens_dir.stat().st_mode) & 0o777 == 0o700


def test_oauth_provider_memory_fallback_announces_and_run_continues(
    monkeypatch, project_root: Path, fresh_token_storage: None
) -> None:
    # Both backends unusable: no usable keyring (stubbed probe), and the
    # file-tree store fails at construction (a dead disk / unwritable
    # dir, simulated by a raising stub) → MemoryStore + a warning on the
    # notify sink (a service event at the callers), and the run still
    # gets its toolset.
    from key_value.aio.stores import filetree as filetree_module
    from key_value.aio.stores.memory import MemoryStore

    class _BrokenFileTreeStore:
        def __init__(self, **_kw: object) -> None:
            raise OSError("disk unavailable")

    monkeypatch.setattr(client_toolsets, "_keyring_backend_available", lambda: False)
    monkeypatch.setattr(filetree_module, "FileTreeStore", _BrokenFileTreeStore)
    _patch_stack(monkeypatch)
    user_config({"servers": [OAUTH_RECORD], "roles": {"coding": ["idp-mcp"]}})
    events: list[str] = []
    toolsets = mcp_toolsets_for(
        AgentRole.CODING, project_root=project_root, notify=events.append
    )
    assert len(toolsets) == 1  # the run continues
    provider = _FakeOAuth.last
    assert provider is not None
    assert isinstance(provider.token_storage, MemoryStore)
    assert any("in-memory" in e and "mcp-tokens" in e for e in events)


def test_non_oauth_record_gets_no_oauth_provider_at_all(
    monkeypatch, project_root: Path
) -> None:
    # A plain http record goes through the static-headers path: no OAuth
    # provider is built, so no token_storage kwarg exists anywhere.
    _FakeOAuth.last = None  # a class attr, leaks across tests in a worker
    _patch_stack(monkeypatch)
    record = {
        "id": "plain",
        "transport": "http",
        "url": "http://127.0.0.1:9000/mcp",
        "headers": {"Authorization": "Bearer x"},
    }
    user_config({"servers": [record], "roles": {"coding": ["plain"]}})
    toolsets = mcp_toolsets_for(AgentRole.CODING, project_root=project_root)
    assert len(toolsets) == 1
    assert _FakeOAuth.last is None


def test_oauth_token_storage_built_once_per_process(
    monkeypatch, fresh_token_storage: None
) -> None:
    # The `_exact_redirect_oauth_cls` pattern: the backend chain (including
    # its keychain probe) runs once, later assemblies reuse the store.
    probes = []
    monkeypatch.setattr(
        client_toolsets,
        "_keyring_backend_available",
        lambda: probes.append(1) or False,
    )
    first = client_toolsets._oauth_token_storage(lambda _text: None)
    second = client_toolsets._oauth_token_storage(lambda _text: None)
    assert first is second
    assert len(probes) == 1


def test_non_oauth_http_record_unchanged_static_headers_path(
    project_root: Path,
) -> None:
    pytest.importorskip("fastmcp")
    from pydantic_ai.mcp import MCPToolset

    record = {
        "id": "gateway",
        "transport": "http",
        "url": "http://127.0.0.1:9000/mcp",
        "headers": {"Authorization": "Bearer x"},
    }
    user_config({"servers": [record], "roles": {"coding": ["gateway"]}})
    toolsets = mcp_toolsets_for(AgentRole.CODING, project_root=project_root)
    assert len(toolsets) == 1
    # The plain http record still goes through the URL-string MCPToolset
    # path (no pre-built Client, no auth provider).
    inner = toolsets[0].wrapped.wrapped.wrapped.wrapped
    assert isinstance(inner, MCPToolset)


def test_oauth_build_with_real_fastmcp_constructs_without_network(
    project_root: Path, seeded_token_storage: None
) -> None:
    # Construction-only integration: the real fastmcp OAuth provider and
    # Client accept the record's shape (the browser round-trip itself is
    # a real-network flow and is never exercised in tests).
    pytest.importorskip("fastmcp")
    from fastmcp.client.auth import OAuth

    user_config({"servers": [OAUTH_RECORD], "roles": {"coding": ["idp-mcp"]}})
    toolsets = mcp_toolsets_for(AgentRole.CODING, project_root=project_root)
    assert len(toolsets) == 1
    inner = toolsets[0].wrapped.wrapped.wrapped.wrapped
    # fastmcp.Client parks the auth provider on its transport.
    auth = inner.client.transport.auth
    assert isinstance(auth, OAuth)
    assert auth._client_id == "idp-mcp-agent-prod"
    # The provider bound to the record's URL and fixed callback port.
    assert auth._bound is True
    assert auth.redirect_port == 19876


def test_oauth_exact_redirect_with_real_fastmcp(
    project_root: Path, seeded_token_storage: None
) -> None:
    # The full exact-redirect contract on the REAL fastmcp subclass: the
    # metadata (authorize request + token exchange) and the static client
    # info (pre-registered client) carry the configured URI verbatim, the
    # callback server binds to its host and serves its path.
    pytest.importorskip("fastmcp")

    user_config({"servers": [OAUTH_RECORD], "roles": {"coding": ["idp-mcp"]}})
    toolsets = mcp_toolsets_for(AgentRole.CODING, project_root=project_root)
    inner = toolsets[0].wrapped.wrapped.wrapped.wrapped
    auth = inner.client.transport.auth
    expected = "http://127.0.0.1:19876/mcp/oauth/callback"
    assert str(auth.context.client_metadata.redirect_uris[0]) == expected
    assert auth._static_client_info is not None
    assert str(auth._static_client_info.redirect_uris[0]) == expected
    assert auth._callback_host == "127.0.0.1"
    assert auth._callback_path == "/mcp/oauth/callback"
    assert auth.redirect_port == 19876


def test_oauth_default_shape_with_real_fastmcp(
    project_root: Path, seeded_token_storage: None
) -> None:
    # Without redirect_uri the real fastmcp default is untouched: the
    # plain OAuth class, localhost host, /callback path.
    pytest.importorskip("fastmcp")
    from fastmcp.client.auth import OAuth

    record = {
        "id": "plain",
        "transport": "http",
        "url": "https://x/mcp",
        "oauth": {"client_id": "c", "callback_port": 20123},
    }
    user_config({"servers": [record], "roles": {"coding": ["plain"]}})
    toolsets = mcp_toolsets_for(AgentRole.CODING, project_root=project_root)
    inner = toolsets[0].wrapped.wrapped.wrapped.wrapped
    auth = inner.client.transport.auth
    assert type(auth) is OAuth  # the plain class, not the exact-redirect one
    assert auth.context.client_metadata.redirect_uris is not None
    assert str(auth.context.client_metadata.redirect_uris[0]) == (
        "http://localhost:20123/callback"
    )
    assert auth._callback_host == "localhost"


def test_build_oauth_provider_lazy_import_fallback(
    seeded_token_storage: None,
) -> None:
    # Without an injected class the provider factory imports fastmcp
    # itself (the lazy-seam pattern).
    pytest.importorskip("fastmcp")
    from fastmcp.client.auth import OAuth

    server = McpServerEntry.model_validate(OAUTH_RECORD)
    provider = client_toolsets._build_oauth_provider(server)
    assert isinstance(provider, OAuth)
    assert provider._client_id == "idp-mcp-agent-prod"
