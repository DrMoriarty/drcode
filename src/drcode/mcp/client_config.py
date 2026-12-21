"""External MCP servers as tool sources — configuration.

The config layer of the MCP client (§1 of docs/mcp-client-design.md):
external MCP servers an agent may connect to live in their OWN catalog
file, `mcp-servers.json`, by the model of `models.json` — a list of
records with nested env/headers secrets does not belong into
`drcode.json` (whose `_EXAMPLE_PLACEHOLDERS` machinery) or
`settings.json` (deliberately committable, see `mcp/endpoint.py` for
the "secrets never in a committed file" rule).

Two layers, merged on load:

- user level: ``~/.config/drcode/mcp-servers.json`` — servers useful
  everywhere (e.g. SSH execution);
- project level: ``.drcode/mcp-servers.json`` — servers of one project.

Union by record ``id``; on a duplicate the PROJECT record wins ("the
specific layer sits on top", as in ``providers._resolve_connection``).
The project file contains secrets (env/headers), so it is listed in
``gitignore.GITIGNORE_ENTRIES`` and written with mode 0600.

Tolerance rules (the "isError, never fatal" philosophy of the server
stack): a corrupted/unreadable file is skipped WHOLE with a warning
(never an exception, the file is left for the user to fix), while junk
records inside a valid file are dropped individually — one bad server
never invalidates the others (the `_normalized_hosts` pattern of
`settings.py`). A dropped record is silent by default (hand-written
files often carry half-finished entries), EXCEPT records carrying an
`oauth` block: an OAuth server that silently vanishes is baffling to
debug, so such a drop produces a warning line (no field VALUES — error
class and message only, per the "secrets never in warnings" rule).
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from drcode import config as _config

MCP_SERVERS_FILENAME = "mcp-servers.json"
MCP_EXAMPLE_FILENAME = "mcp-servers.json.example"

# The bundled annotated template, shipped as package data next to this
# module (pyproject `include` + drcode.spec `datas` carry it into wheels
# and frozen bundles). Read at call time, never at import time.
_EXAMPLE_PATH = Path(__file__).resolve().parent / MCP_EXAMPLE_FILENAME

# Role keys of the per-role gating matrix ("roles" in the file). COMPACTION
# is listed for completeness of the format; the implementation IGNORES it —
# the compaction summarizer must never carry tools at all.
MCP_ROLE_KEYS: tuple[str, ...] = (
    "coding",
    "tester",
    "research",
    "resolver",
    "compaction",
)

DEFAULT_INIT_TIMEOUT = 5.0
DEFAULT_CALL_TIMEOUT = 300.0

# An http record with an `oauth` block that does NOT set `init_timeout`
# explicitly resolves to this instead of DEFAULT_INIT_TIMEOUT: the first
# connect must fit the whole interactive OAuth flow (discovery → DCR →
# browser round-trip → local callback → code exchange) inside
# `anyio.fail_after(init_timeout)` of the fastmcp client
# (fastmcp/client/client.py:920-938), whose own callback window is
# 300 s (fastmcp/client/auth/oauth.py:222) — a 5 s default would kill
# the flow before the user reaches the consent screen. An explicit
# `init_timeout` in the record always wins.
OAUTH_INIT_TIMEOUT = 300.0

# §3.3 of the design doc: after a successful list_tools the tool list is
# cost-estimated by the chars/4 heuristic (transcript.estimate_tokens); a
# server whose list exceeds the budget does NOT attach — one full catalog
# from a real server (bvisible/mcp-ssh-manager, 37 tools) is ≈43.5k "tokens",
# a third of a typical window. Overridable per file with the top-level
# `tool_budget_tokens` key (project layer wins on merge).
DEFAULT_TOOL_BUDGET_TOKENS = 10_000


class McpOAuthConfig(BaseModel):
    """The `oauth` block of an http server record (authorization-code flow).

    `client_id` is OPTIONAL: when absent (or empty), fastmcp performs
    dynamic client registration (DCR, RFC 7591) on the server's
    registration endpoint — no pre-registered client needed. When set,
    the flow runs as a static pre-registered client. `client_secret` is
    optional. `scope` is the
    space-separated scope string. `callback_port` fixes the local callback
    HTTP server's port (fastmcp picks a random free port when absent);
    `redirect_uri` pins the redirect of the flow EXACTLY (scheme, host,
    port and path — an IdP with a strict exact-match registration rejects
    anything else): its port is used as `callback_port` when the latter is
    absent, a disagreement between the two is junk (the record is dropped),
    and `effective_redirect_uri` returns it verbatim. Without
    `redirect_uri` the fastmcp default shape is kept:
    ``http://localhost:<callback_port>/callback``.

    Validation is deliberately STRICT inside the block: a half-written
    oauth config silently falling back to "no auth" (or a random port)
    would be worse than the record being dropped with a warning — the
    record-level tolerance (drop + warn, never fatal) is the safety net.
    """

    model_config = ConfigDict(extra="ignore")  # tolerant to unknown keys

    client_id: str | None = None
    client_secret: str | None = None
    scope: str | None = None
    callback_port: int | None = None
    redirect_uri: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _coerce(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        data = dict(data)
        for key in ("client_id", "client_secret", "scope", "redirect_uri"):
            if isinstance(data.get(key), str):
                data[key] = data[key].strip()
        # A bool is not a port (pydantic lax mode would coerce True → 1);
        # ValueError, not TypeError — pydantic converts it into a
        # ValidationError (record dropped), a TypeError would escape.
        if isinstance(data.get("callback_port"), bool):
            raise ValueError(  # noqa: TRY004
                "'callback_port' must be an integer"
            )
        return data

    @model_validator(mode="after")
    def _check(self) -> McpOAuthConfig:
        # An absent/empty client_id is a valid configuration — fastmcp
        # performs dynamic client registration (DCR, RFC 7591) on the
        # server's registration endpoint. Normalize "" → None so the
        # builder's "client_id set?" check sees exactly one falsy shape.
        if not self.client_id:
            self.client_id = None
        if self.callback_port is not None and not (1 <= self.callback_port <= 65535):
            raise ValueError("'callback_port' must be in range 1..65535")
        redirect_port: int | None = None
        if self.redirect_uri:
            parts = None
            try:
                parts = urlsplit(self.redirect_uri)
                redirect_port = parts.port
            except ValueError:
                redirect_port = None
            if (
                parts is None
                or parts.scheme not in ("http", "https")
                or not redirect_port
                or not parts.hostname
            ):
                raise ValueError(
                    "'redirect_uri' must be an http(s) URL with an explicit "
                    "port and a host"
                )
        if (
            redirect_port is not None
            and self.callback_port is not None
            and redirect_port != self.callback_port
        ):
            raise ValueError("'redirect_uri' port disagrees with 'callback_port'")
        if self.callback_port is None:
            self.callback_port = redirect_port
        return self

    @property
    def effective_redirect_uri(self) -> str | None:
        """The redirect the flow will actually use: an explicit
        `redirect_uri` VERBATIM (the exact-match contract of the IdP —
        see `_ExactRedirectOAuth` in `client_toolsets.py`); otherwise
        fastmcp's default construction
        ``http://localhost:<callback_port>/callback``. None when the port
        is left to fastmcp's random pick (which cannot be pre-registered
        on the IdP side, so fixed ports are recommended for real servers).
        """
        if self.redirect_uri:
            return self.redirect_uri
        if self.callback_port is None:
            return None
        return f"http://localhost:{self.callback_port}/callback"


class McpServerEntry(BaseModel):
    """One external MCP server record (§1.2 of the design doc).

    Validation failures are not allowed to escape to the file level:
    `McpServersFile`'s tolerant before-validator drops a record that does
    not validate, keeping the rest of the file alive.
    """

    model_config = ConfigDict(extra="ignore")  # tolerant to unknown keys

    id: str
    transport: Literal["stdio", "http"] = "stdio"
    # stdio:
    command: str = ""
    args: list[str] = Field(default_factory=list)
    # ADDS to the mcp-SDK default environment (whitelist-based) — the host
    # process's own environment never leaks to the server wholesale (§1.2).
    env: dict[str, str] = Field(default_factory=dict)
    cwd: str | None = None
    # http:
    url: str = ""
    headers: dict[str, str] = Field(default_factory=dict)
    # http + OAuth 2.0 authorization-code flow: when set, the client
    # authenticates via fastmcp's OAuth provider instead of static
    # `headers`. `client_id` inside is optional — without it fastmcp
    # performs dynamic client registration (RFC 7591). Only meaningful
    # for transport="http" (ignored for stdio). Junk block → the record
    # is dropped with a warning.
    oauth: McpOAuthConfig | None = None
    # common (tools_allow/tools_deny budgets are stage 2, the fields are
    # part of the format already — tolerated and preserved, unused):
    tools_allow: list[str] = Field(default_factory=list)
    tools_deny: list[str] = Field(default_factory=list)
    prefix: str | None = None  # default tool-name prefix = id
    # Optional, deliberately: on an http+oauth record "not set" must stay
    # distinguishable from an explicit 5.0 (the record-level normalizer
    # keeps it None; junk also degrades to None, §3.1 "never fatal").
    # Resolve through `effective_init_timeout`, never read the raw field.
    init_timeout: float | None = None
    call_timeout: float = DEFAULT_CALL_TIMEOUT  # read_timeout of the client
    enabled: bool = True

    @model_validator(mode="before")
    @classmethod
    def _coerce(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        data = dict(data)
        # Non-string env/header values are stringified, not fatal: the
        # transport needs strings anyway.
        for key in ("env", "headers"):
            value = data.get(key)
            if isinstance(value, dict):
                data[key] = {
                    str(k): v if isinstance(v, str) else str(v)
                    for k, v in value.items()
                }
        for key in ("id", "command", "url"):
            if isinstance(data.get(key), str):
                data[key] = data[key].strip()
        for key in ("prefix", "cwd"):
            if isinstance(data.get(key), str):
                data[key] = data[key].strip() or None
        # init_timeout on an http+oauth record: only an explicit valid
        # value is stored; absent or junk stays None and resolves to
        # OAUTH_INIT_TIMEOUT at build time (substituting the 5 s default
        # here would make "not set" and "explicitly 5.0"
        # indistinguishable). Junk never raises — §3.1 degrade contract.
        oauth_http = data.get("transport") == "http" and data.get("oauth") is not None
        value = data.get("init_timeout")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
            data["init_timeout"] = None if oauth_http else DEFAULT_INIT_TIMEOUT
        elif oauth_http:
            data["init_timeout"] = float(value)
        call_value = data.get("call_timeout")
        if (
            isinstance(call_value, bool)
            or not isinstance(call_value, (int, float))
            or call_value <= 0
        ):
            data["call_timeout"] = DEFAULT_CALL_TIMEOUT
        return data

    @model_validator(mode="after")
    def _check_transport(self) -> McpServerEntry:
        if not self.id:
            raise ValueError("server record requires a non-empty 'id'")
        if self.transport == "stdio" and not self.command:
            raise ValueError("stdio server requires 'command'")
        if self.transport == "http" and not self.url:
            raise ValueError("http server requires 'url'")
        return self

    @property
    def effective_init_timeout(self) -> float:
        """The init timeout the builder must use: an explicit record value
        always wins; an http+oauth record without one gets
        OAUTH_INIT_TIMEOUT (the interactive flow needs the 300 s window —
        see the constant); everything else falls back to
        DEFAULT_INIT_TIMEOUT."""
        if self.init_timeout is not None:
            return self.init_timeout
        if self.transport == "http" and self.oauth is not None:
            return OAUTH_INIT_TIMEOUT
        return DEFAULT_INIT_TIMEOUT


def _record_label(raw: dict[str, Any]) -> str:
    """A log-safe label of a dropped record: the id when identifiable,
    'without id' otherwise (never any field values)."""
    rid = raw.get("id")
    return f"'{rid}'" if isinstance(rid, str) and rid.strip() else "without id"


def _brief(exc: ValidationError) -> str:
    """One-line reason from a record ValidationError: error type + message
    only — pydantic error dicts carry the offending input in 'input'/'ctx',
    which must never reach the log (secrets rule)."""
    err = exc.errors()[0]
    return f"{err.get('type', 'error')}: {err.get('msg', 'invalid record')}"


class McpServersFile(BaseModel):
    """The parsed content of one mcp-servers.json file (tolerant)."""

    model_config = ConfigDict(extra="ignore")

    servers: list[McpServerEntry] = Field(default_factory=list)
    roles: dict[str, list[str]] = Field(default_factory=dict)
    # Estimated-tokens ceiling for one server's tool list (§3.3); junk in
    # the file degrades to the default, never invalidates the layer.
    tool_budget_tokens: int = DEFAULT_TOOL_BUDGET_TOKENS
    # Why records were dropped (oauth-block failures only — see the module
    # docstring); `exclude=True` keeps it out of `save_project` output.
    drop_notes: list[str] = Field(default_factory=list, exclude=True)

    @model_validator(mode="before")
    @classmethod
    def _tolerant(cls, data: Any) -> Any:
        """Drop junk records, keep valid ones — one bad server must never
        invalidate the file (settings.py's `_normalized_hosts` pattern)."""
        if not isinstance(data, dict):
            raise TypeError("mcp-servers.json must be a JSON object")
        data = dict(data)
        drops: list[str] = []
        raw_servers = data.get("servers", [])
        servers: list[McpServerEntry] = []
        if isinstance(raw_servers, list):
            for raw in raw_servers:
                if not isinstance(raw, dict):
                    continue
                try:
                    servers.append(McpServerEntry.model_validate(raw))
                except ValidationError as exc:
                    # A dropped record is silent — except one carrying an
                    # `oauth` block: a silently missing authenticated
                    # server is too baffling to debug. Only error class +
                    # message go into the note, never field values
                    # (client_secret must not reach the log).
                    if "oauth" in raw:
                        drops.append(
                            f"server record {_record_label(raw)} dropped: "
                            f"invalid 'oauth' block ({_brief(exc)})"
                        )
                    continue
        data["servers"] = servers
        data["drop_notes"] = drops
        raw_roles = data.get("roles", {})
        roles: dict[str, list[str]] = {}
        if isinstance(raw_roles, dict):
            for key, ids in raw_roles.items():
                if key not in MCP_ROLE_KEYS or not isinstance(ids, list):
                    continue  # unknown role key / junk value: ignored
                roles[key] = [i for i in ids if isinstance(i, str) and i.strip()]
        data["roles"] = roles
        budget = data.get("tool_budget_tokens")
        if (
            isinstance(budget, bool)
            or not isinstance(budget, (int, float))
            or budget <= 0
            or (isinstance(budget, float) and not budget.is_integer())
        ):
            # Junk = the key is treated as ABSENT (the field default
            # applies, the layer does not override the other one).
            data.pop("tool_budget_tokens", None)
        else:
            data["tool_budget_tokens"] = int(budget)
        return data

    def server_by_id(self, server_id: str) -> McpServerEntry | None:
        for server in self.servers:
            if server.id == server_id:
                return server
        return None


def user_servers_file() -> Path:
    """Path of the user-level catalog (XDG_CONFIG_HOME-aware).

    Resolved dynamically through the config module (never imported by
    value): the conftest sandbox and the per-task run_bash redirect both
    repoint `config._USER_CONFIG_DIR`, and a binding captured at import
    time would pin the store to whichever env was live first (the
    incident-ebe6ba15 trap `usage_store.usage_file` documents).
    """
    return _config._USER_CONFIG_DIR / MCP_SERVERS_FILENAME


def project_servers_file(project_root: Path) -> Path:
    """Path of the project-level catalog: `<project>/.drcode/mcp-servers.json`."""
    return project_root / ".drcode" / MCP_SERVERS_FILENAME


def project_example_file(project_root: Path) -> Path:
    """Path of the scaffolded template: `<project>/.drcode/mcp-servers.json.example`."""
    return project_root / ".drcode" / MCP_EXAMPLE_FILENAME


def ensure_project_example(project_root: Path) -> None:
    """Scaffold the annotated MCP-servers template into the project.

    On startup every project gets `<root>/.drcode/mcp-servers.json.example`
    (a hint how external MCP servers are configured) unless it already
    exists — the file is a template the user may edit/commit, so it is
    written strictly if-absent (`ensure_user_config_dir` pattern). The
    `.drcode/` directory is created lazily, only when the file is actually
    written. Never fatal: an unwritable project directory (no permissions,
    read-only volume, `.drcode` occupied by a regular file) just means no
    template — the MCP client stack reads the real `mcp-servers.json` and
    could not care less.
    """
    target = project_example_file(project_root)
    if target.exists():
        return
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(_EXAMPLE_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    except OSError:
        pass


class McpServersStore:
    """Loads the two mcp-servers.json layers and merges them.

    Constructor accepts explicit paths (tests, tooling); the defaults
    resolve dynamically at load time, so the conftest sandbox applies.
    `load()` never raises: corrupted layers come back as warnings (texts
    for service events — they contain file paths and error classes,
    never file CONTENT: env/headers secrets must not reach the log).
    """

    def __init__(
        self,
        user_path: Path | None = None,
        project_path: Path | None = None,
    ) -> None:
        self.user_path = user_path
        self.project_path = project_path

    def _read_layer(self, path: Path) -> tuple[McpServersFile | None, str | None]:
        """Parse one file: (file, None) on success, (None, warning) when the
        layer must be skipped whole, (None, None) when absent."""
        try:
            raw = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None, None  # absent layer is fine
        except (OSError, UnicodeDecodeError) as exc:
            return None, f"unreadable ({type(exc).__name__}), layer skipped"
        try:
            data = json.loads(raw)
        except (json.JSONDecodeError, ValueError):
            return None, "invalid JSON, layer skipped"
        try:
            return McpServersFile.model_validate(data), None
        except (ValidationError, TypeError, ValueError) as exc:
            # Defensive: _tolerant absorbs junk records; a non-dict
            # document (TypeError from the before-validator) is still
            # only a skipped layer, never a crash.
            if isinstance(exc, ValidationError):
                return (
                    None,
                    f"invalid structure ({exc.error_count()} errors), layer skipped",
                )
            return None, "invalid structure, layer skipped"

    def load(self) -> tuple[McpServersFile, list[str]]:
        """Merged view (project wins per id) + warning texts.

        Role matrix merge: a role key present in the PROJECT file overrides
        that whole role's list (the specific layer sits on top); keys only
        in the user file pass through.
        """
        merged = McpServersFile()
        warnings: list[str] = []
        by_id: dict[str, McpServerEntry] = {}
        user_roles: dict[str, list[str]] = {}
        project_roles: dict[str, list[str]] | None = None
        user_budget: int | None = None
        project_budget: int | None = None

        for path, layer in self._layers():
            if path is None:
                continue
            parsed, warning = self._read_layer(path)
            if warning is not None:
                warnings.append(f"MCP config {path}: {warning}")
                continue
            if parsed is None:
                continue
            warnings.extend(f"MCP config {path}: {note}" for note in parsed.drop_notes)
            for server in parsed.servers:
                by_id[server.id] = server  # later (project) layer wins
            if layer == "project":
                project_roles = dict(parsed.roles)
                if "tool_budget_tokens" in parsed.model_fields_set:
                    project_budget = parsed.tool_budget_tokens
            else:
                user_roles.update(parsed.roles)
                if "tool_budget_tokens" in parsed.model_fields_set:
                    user_budget = parsed.tool_budget_tokens

        merged.servers = list(by_id.values())
        merged.roles = {**user_roles, **(project_roles or {})}
        # The specific layer sits on top, as for the role matrix.
        if project_budget is not None:
            merged.tool_budget_tokens = project_budget
        elif user_budget is not None:
            merged.tool_budget_tokens = user_budget
        return merged, warnings

    def _layers(self) -> list[tuple[Path | None, str]]:
        layers: list[tuple[Path | None, str]] = [
            (self.user_path or user_servers_file(), "user")
        ]
        project = self.project_path
        if project is None:
            return layers
        return [*layers, (project, "project")]

    def save_project(self, data: McpServersFile) -> Path:
        """Atomically write the PROJECT file with mode 0600.

        `tempfile.mkstemp` already opens with 0600 — the secrets are never
        readable by other users, not even for the instant before a later
        chmod; `os.replace` keeps the inode's mode (endpoint.py's
        save_endpoint pattern). Refuses to run inside a drcode agent's
        verification snippet without explicit paths (incident ebe6ba15: a
        default-resolved store must never clobber the real user files).
        """
        if self.project_path is None:
            raise ValueError(
                "save_project requires an explicit project_path"
                " (a default-resolved store must never write the real file)"
            )
        return self._write(self.project_path, data)

    def save_user(self, data: McpServersFile) -> Path:
        """Atomically write the USER file (mode 0600 — it carries secrets too)."""
        return self._write(self.user_path or user_servers_file(), data)

    @staticmethod
    def _write(path: Path, data: McpServersFile) -> Path:
        if os.environ.get("DRCODE_TASK_ID"):  # agent snippet guard
            raise ValueError(
                "refusing to write mcp-servers.json from inside a drcode run"
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = (
            json.dumps(json.loads(data.model_dump_json()), indent=2, ensure_ascii=False)
            + "\n"
        )
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(payload)
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        return path
