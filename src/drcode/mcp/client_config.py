"""External MCP servers as tool sources — configuration.

The config layer of the MCP client (§1 of docs/mcp-client-design.md):
external MCP servers an agent may connect to live in their OWN catalog,
stored BY THE MODEL OF THE SKILLS FOLDER (`skills.py`): a DIRECTORY with
ONE self-sufficient JSON file per server, not a single list file.
A record with nested env/headers/oauth secrets does not belong into
`drcode.json` (whose `_EXAMPLE_PLACEHOLDERS` machinery) or
`settings.json` (deliberately committable, see `mcp/endpoint.py` for
the "secrets never in a committed file" rule) — and one file per server
keeps hand-editing, diffing and per-server deletion trivial.

Two layers, merged on load:

- user level: ``~/.config/drcode/mcp-servers/`` — servers useful
  everywhere (e.g. SSH execution);
- project level: ``.drcode/mcp-servers/`` — servers of one project.

Each file (``<id>.json`` by convention; the id is validated from the
CONTENT, the name is only a hint) carries ALL fields of one
`McpServerEntry` (id, transport, command/args/env/cwd or url/headers/
oauth, tools_allow/tools_deny, prefix, timeouts, enabled) PLUS the two
keys that used to live at the old single-file level:

- ``roles`` — the LIST of role keys (``MCP_ROLE_KEYS``) this server is
  attached to (replaces the old ``roles`` matrix);
- ``tool_budget_tokens`` — the §3.3 cost ceiling for THIS server's tool
  list (replaces the old file-level default).

Merge: union by record ``id``; on a duplicate the PROJECT file wins
("the specific layer sits on top", as in ``providers._resolve_connection``)
— its roles and budget come with it. The project folder contains secrets
(env/headers), so it is listed in ``gitignore.GITIGNORE_ENTRIES`` and
written with mode 0600.

The OLD single-file catalog (``mcp-servers.json`` in either layer) is
NOT read anymore and there is NO auto-migration: the user moves entries
by hand (a decision recorded in task #69850d1e).

On startup the project catalog folder is SCAFFOLDED with packaged example
servers (`ensure_project_examples`, called from `Storage.__init__`):
one ready-to-edit `<id>.json` per server, strictly if-absent, all
disabled and role-less — examples never attach anything by themselves.

Tolerance rules (the "isError, never fatal" philosophy of the server
stack, principle 0c5910b6): a corrupted/unreadable/junk FILE is skipped
WHOLE with a warning (never an exception, the file is left for the user
to fix) while the other files of the folder live on — with one file per
server there is no "junk record inside a valid file" case anymore, so
every skip is loud (a silently missing server is baffling to debug).
A file without a valid ``id`` is skipped with a warning, too. Symlinked
files are refused (the escape-hatch rule of the skills scanner). Warning
texts carry file paths and error classes only, never field VALUES (per
the "secrets never in warnings" rule).
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from drcode import config as _config

MCP_SERVERS_DIRNAME = "mcp-servers"

# Role keys of the per-role gating matrix ("roles" in a server file).
# COMPACTION is listed for completeness of the format; the implementation
# IGNORES it — the compaction summarizer must never carry tools at all.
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
# a third of a typical window. Overridable per server file with the
# `tool_budget_tokens` key.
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
    file-level tolerance (skip + warn, never fatal) is the safety net.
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

    This is the PURE server record — the connection shape plus its tool
    budget filters. The per-server catalog FILE wraps it with the
    role-attachment keys (see `McpServerFile`); validation failures are
    not allowed to escape to the store: a file that does not validate is
    skipped with a warning, the rest of the folder lives on.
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
    # for transport="http" (ignored for stdio). Junk block → the file
    # is skipped with a warning.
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


def _clean_roles(raw: Any) -> list[str]:
    """Sanitize a file's `roles` value: keep the known role keys only,
    strings only (junk keys/values are ignored, never fatal)."""
    if not isinstance(raw, list):
        return []
    return [r for r in raw if isinstance(r, str) and r in MCP_ROLE_KEYS]


def _clean_budget(raw: Any) -> int | None:
    """Sanitize a file's `tool_budget_tokens` value: junk degrades to
    None (= "not set" → DEFAULT_TOOL_BUDGET_TOKENS at use time), never
    invalidates the file."""
    if (
        isinstance(raw, bool)
        or not isinstance(raw, (int, float))
        or raw <= 0
        or (isinstance(raw, float) and not raw.is_integer())
    ):
        return None
    return int(raw)


class McpServerFile(BaseModel):
    """ONE per-server catalog file: the server record plus the two keys
    that used to live at the old single-file level.

    The on-disk shape is FLAT — the `McpServerEntry` fields at the top
    level, `roles` and `tool_budget_tokens` next to them — so a file
    reads as one server and stays hand-editable:

    ``{"id": "ssh", "transport": "stdio", "command": "npx", ...,
    "roles": ["coding"], "tool_budget_tokens": 5000}``

    `roles` carries the role keys (MCP_ROLE_KEYS) this server is attached
    to; `tool_budget_tokens` is the §3.3 cost ceiling for THIS server
    (None = DEFAULT_TOOL_BUDGET_TOKENS). `save_project`/`save_user`
    serialize this shape (a None budget is omitted).
    """

    model_config = ConfigDict(extra="ignore")

    server: McpServerEntry
    roles: list[str] = Field(default_factory=list)
    tool_budget_tokens: int | None = None

    @classmethod
    def parse(cls, data: Any) -> McpServerFile:
        """Parse one file's decoded JSON (flat shape).

        Raises on a non-object document or an invalid server record —
        the store turns that into a skip-with-warning, never a crash.
        Junk `roles`/`tool_budget_tokens` keys degrade (never fatal).
        """
        if not isinstance(data, dict):
            raise TypeError("a server file must be a JSON object")
        server = McpServerEntry.model_validate(data)
        return cls(
            server=server,
            roles=_clean_roles(data.get("roles")),
            tool_budget_tokens=_clean_budget(data.get("tool_budget_tokens")),
        )

    def to_payload(self) -> dict[str, Any]:
        """The flat on-disk shape (the record fields + roles + budget)."""
        payload: dict[str, Any] = dict(self.server.model_dump())
        payload["roles"] = self.roles
        if self.tool_budget_tokens is not None:
            payload["tool_budget_tokens"] = self.tool_budget_tokens
        return payload


def _brief(exc: ValidationError) -> str:
    """One-line reason from a record ValidationError: error type + message
    only — pydantic error dicts carry the offending input in 'input'/'ctx',
    which must never reach the log (secrets rule)."""
    err = exc.errors()[0]
    return f"{err.get('type', 'error')}: {err.get('msg', 'invalid record')}"


class McpServersCatalog:
    """The merged in-memory view of both catalog folders (never a file).

    `servers` is the union by id (project layer wins on duplicates), in
    user-then-project file order. `roles` maps a role key to the ids of
    the winning files that attach it. `tool_budgets` carries the explicit
    per-server budgets; `budget_for` resolves one against the default.
    """

    def __init__(
        self,
        servers: Sequence[McpServerEntry] = (),
        roles: dict[str, list[str]] | None = None,
        tool_budgets: dict[str, int] | None = None,
    ) -> None:
        self.servers: list[McpServerEntry] = list(servers)
        self.roles: dict[str, list[str]] = roles or {}
        self.tool_budgets: dict[str, int] = tool_budgets or {}

    def server_by_id(self, server_id: str) -> McpServerEntry | None:
        for server in self.servers:
            if server.id == server_id:
                return server
        return None

    def budget_for(self, server_id: str) -> int:
        """The effective §3.3 budget of one server: its file's explicit
        `tool_budget_tokens`, else DEFAULT_TOOL_BUDGET_TOKENS."""
        return self.tool_budgets.get(server_id, DEFAULT_TOOL_BUDGET_TOKENS)


def user_servers_dir() -> Path:
    """Path of the user-level catalog folder (XDG_CONFIG_HOME-aware).

    Resolved dynamically through the config module (never imported by
    value): the conftest sandbox and the per-task run_bash redirect both
    repoint `config._USER_CONFIG_DIR`, and a binding captured at import
    time would pin the store to whichever env was live first (the
    incident-ebe6ba15 trap `usage_store.usage_file` documents).
    """
    return _config._USER_CONFIG_DIR / MCP_SERVERS_DIRNAME


def project_servers_dir(project_root: Path) -> Path:
    """Path of the project-level catalog: `<project>/.drcode/mcp-servers/`."""
    return project_root / ".drcode" / MCP_SERVERS_DIRNAME


_FILENAME_SAFE = re.compile(r"[^A-Za-z0-9._-]")


def _server_filename(server_id: str) -> str:
    """The file name for a server id: `<id>.json` when the id is already
    a safe name, else a sanitized variant (the id lives in the CONTENT —
    the name is only a hint, collisions collapse onto the same file)."""
    safe = _FILENAME_SAFE.sub("_", server_id).strip("._") or "server"
    return f"{safe}.json"


# The packaged example servers: one self-sufficient `<id>.json` per server
# under `src/drcode/mcp/examples/` (wheel + frozen-bundle data), scaffolded
# into the project's catalog folder on startup. Each file is a READY
# per-server record (full `McpServerEntry` fields + `roles` +
# `tool_budget_tokens`) with explanatory `_..._примечание` comment keys —
# no service/readme keys anymore: the user edits and enables it in place,
# nothing to strip or rename.
MCP_EXAMPLES_DIRNAME = "examples"
PROJECT_EXAMPLE_IDS: tuple[str, ...] = (
    "ssh-remote",
    "filesystem",
    "project-gateway",
    "idp-mcp",
    "drcode-project-b",
)


def _examples_dir() -> Path:
    """The packaged examples directory next to this module (resolves into
    the frozen bundle's copy in a PyInstaller app via the `drcode.spec`
    datas entry)."""
    return Path(__file__).parent / MCP_EXAMPLES_DIRNAME


def ensure_project_examples(
    project_root: Path, notify: Callable[[str], None] | None = None
) -> list[str]:
    """Scaffold the example MCP-server files into the project's catalog.

    On startup every project's `.drcode/mcp-servers/` gets one
    `<id>.json` per entry of `PROJECT_EXAMPLE_IDS`, copied VERBATIM from
    the packaged templates (`mcp/examples/<id>.json`) — strictly
    if-absent: an existing file (an example the user already edited, a
    real server file that happens to share the name) is NEVER read,
    compared or overwritten, the existence check is the whole contract.
    Every example ships with `"enabled": false` and an empty `roles`, so
    a scaffolded file attaches nothing anywhere: the user edits it and
    enables it deliberately.

    Never fatal and never raises: an unwritable project directory (no
    permissions, read-only volume, `.drcode` occupied by a regular file),
    a missing/broken packaged template — each is one skipped file. Every
    skip produces a warning TEXT (paths and error classes only) that is
    appended to the returned list and, when a `notify` sink is given,
    handed to it too — the callers turn the texts into service events
    when a run context exists (there is none at `Storage.__init__` time,
    which is the primary caller). Writes are atomic with mode 0600
    (`save_project`'s pattern — the folder is gitignored because edited
    examples carry secrets).
    """
    warnings: list[str] = []
    target_dir = project_servers_dir(project_root)
    for server_id in PROJECT_EXAMPLE_IDS:
        target = target_dir / f"{server_id}.json"
        if target.exists():
            continue
        source = _examples_dir() / f"{server_id}.json"
        try:
            content = source.read_text(encoding="utf-8")
        except OSError as exc:
            warnings.append(
                f"MCP example {target}: template unreadable "
                f"({type(exc).__name__}), skipped"
            )
            continue
        try:
            # mkstemp already opens 0600; os.replace keeps the inode's
            # mode (endpoint.py's save_endpoint pattern).
            target_dir.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=target_dir, suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    f.write(content)
                os.replace(tmp, target)
            finally:
                if os.path.exists(tmp):
                    os.unlink(tmp)
        except OSError as exc:
            warnings.append(
                f"MCP example {target}: not written ({type(exc).__name__}), skipped"
            )
    if notify is not None:
        for warning in warnings:
            try:
                notify(warning)
            except Exception:  # noqa: BLE001, S110 - the sink must not kill startup
                pass
    return warnings


class McpServersStore:
    """Loads the two per-server catalog folders and merges them.

    Constructor accepts explicit directories (tests, tooling); the
    defaults resolve dynamically at load time, so the conftest sandbox
    applies. `load()` never raises: corrupted files come back as warnings
    (texts for service events — they contain file paths and error
    classes, never file CONTENT: env/headers secrets must not reach the
    log).
    """

    def __init__(
        self,
        user_dir: Path | None = None,
        project_dir: Path | None = None,
    ) -> None:
        self.user_dir = user_dir
        self.project_dir = project_dir

    def load(self) -> tuple[McpServersCatalog, list[str]]:
        """Merged view (project wins per id) + warning texts.

        A server's roles and budget come from its WINNING file: when the
        project layer redefines an id, its roles/budget replace the user
        ones wholesale (the specific layer sits on top).
        """
        warnings: list[str] = []
        files_by_id: dict[str, McpServerFile] = {}
        for directory in self._layers():
            for path, parsed in self._scan_dir(directory, warnings):
                files_by_id[parsed.server.id] = parsed  # later layer wins

        catalog = McpServersCatalog(
            servers=[f.server for f in files_by_id.values()],
        )
        for server_file in files_by_id.values():
            for role in server_file.roles:
                catalog.roles.setdefault(role, []).append(server_file.server.id)
            if server_file.tool_budget_tokens is not None:
                catalog.tool_budgets[server_file.server.id] = (
                    server_file.tool_budget_tokens
                )
        return catalog, warnings

    def _layers(self) -> list[Path]:
        return [
            self.user_dir or user_servers_dir(),
            *([self.project_dir] if self.project_dir is not None else []),
        ]

    def _scan_dir(
        self, directory: Path, warnings: list[str]
    ) -> list[tuple[Path, McpServerFile]]:
        """Parse every `*.json` file of one catalog folder, sorted by name.

        Every skipped file appends ONE warning (the others live on); a
        missing folder and non-json entries are silently fine.
        """
        try:
            entries = sorted(os.scandir(directory), key=lambda e: e.name)
        except FileNotFoundError:
            return []  # an absent layer is fine
        except OSError as exc:
            warnings.append(
                f"MCP config {directory}: unreadable ({type(exc).__name__}), "
                "folder skipped"
            )
            return []
        found: list[tuple[Path, McpServerFile]] = []
        seen_ids: dict[str, str] = {}
        for entry in entries:
            path = Path(entry.path)
            if not entry.name.endswith(".json") or entry.is_dir():
                continue
            if entry.is_symlink():
                # The skills-scanner rule: a symlinked file may point
                # anywhere — refused, never followed.
                warnings.append(f"MCP config {path}: symlink refused, file skipped")
                continue
            parsed, warning = self._read_file(path)
            if warning is not None:
                warnings.append(f"MCP config {path}: {warning}")
                continue
            if parsed is None:
                continue
            previous = seen_ids.get(parsed.server.id)
            if previous is not None:
                warnings.append(
                    f"MCP config {path}: duplicate id '{parsed.server.id}' "
                    f"(already defined in {previous}) — this file overrides it"
                )
            seen_ids[parsed.server.id] = entry.name
            found.append((path, parsed))
        return found

    def _read_file(self, path: Path) -> tuple[McpServerFile | None, str | None]:
        """Parse one file: (file, None) on success, (None, warning) when the
        file must be skipped, (None, None) never (absence is handled by the
        scandir)."""
        try:
            raw = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            return None, f"unreadable ({type(exc).__name__}), file skipped"
        try:
            data = json.loads(raw)
        except (json.JSONDecodeError, ValueError):
            return None, "invalid JSON, file skipped"
        try:
            return McpServerFile.parse(data), None
        except (ValidationError, TypeError, ValueError) as exc:
            if isinstance(exc, ValidationError):
                return None, f"invalid server record ({_brief(exc)}), file skipped"
            return None, "invalid structure, file skipped"

    def save_project(self, servers: Sequence[McpServerFile]) -> list[Path]:
        """Atomically write the PROJECT folder: one 0600 file per server.

        `tempfile.mkstemp` already opens with 0600 — the secrets are never
        readable by other users, not even for the instant before a later
        chmod; `os.replace` keeps the inode's mode (endpoint.py's
        save_endpoint pattern). The folder is the catalog's source of
        truth: stale `*.json` files (servers removed since the last save)
        are deleted, mirroring the old whole-file rewrite. Refuses to run
        inside a drcode agent's verification snippet without explicit
        paths (incident ebe6ba15: a default-resolved store must never
        clobber the real user files).
        """
        if self.project_dir is None:
            raise ValueError(
                "save_project requires an explicit project_dir"
                " (a default-resolved store must never write the real folder)"
            )
        return self._write(self.project_dir, servers)

    def save_user(self, servers: Sequence[McpServerFile]) -> list[Path]:
        """Atomically write the USER folder (mode 0600 — it carries secrets too)."""
        return self._write(self.user_dir or user_servers_dir(), servers)

    @staticmethod
    def _write(directory: Path, servers: Sequence[McpServerFile]) -> list[Path]:
        if os.environ.get("DRCODE_TASK_ID"):  # agent snippet guard
            raise ValueError(
                "refusing to write the mcp-servers catalog from inside a drcode run"
            )
        directory.mkdir(parents=True, exist_ok=True)
        written: list[Path] = []
        for server_file in servers:
            path = directory / _server_filename(server_file.server.id)
            payload = (
                json.dumps(server_file.to_payload(), indent=2, ensure_ascii=False)
                + "\n"
            )
            fd, tmp = tempfile.mkstemp(dir=directory, suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    f.write(payload)
                os.replace(tmp, path)
            finally:
                if os.path.exists(tmp):
                    os.unlink(tmp)
            written.append(path)
        # Catalog replacement semantics (the old whole-file rewrite):
        # server files no longer in the save are removed.
        for stale in directory.glob("*.json"):
            if stale not in written:
                try:
                    stale.unlink()
                except OSError:
                    pass  # left for the user, never fatal
        return written
