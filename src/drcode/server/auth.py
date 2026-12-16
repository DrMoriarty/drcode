"""Loopback authentication of the `drcode serve` REST server (epic E2).

The server listens on ``127.0.0.1`` on an EPHEMERAL port, but "loopback"
is not an access control: every local process — and every web page in the
user's browser through a DNS-rebinding attack — can reach the port. The
same two independent checks the embedded MCP server's guard
(:mod:`drcode.mcp.guard`) and the desktop bridge (``desktop/server.py``)
use, applied to the aiohttp transport:

1. **Bearer token** — a random per-run token (``secrets.token_urlsafe``,
   the desktop pattern) printed to stdout at startup alongside the port
   (the spawning process reads both). REST requests carry it in the
   ``Authorization: Bearer <token>`` header; the WS channel (epic E3)
   will take it from the query string (``/ws?token=…``) — one helper
   serves both. Comparison is constant-time (``hmac.compare_digest``).
2. **Loopback + Host guard** — the peer address must be loopback, and
   the ``Host`` header must name a loopback host (any port — the port is
   ephemeral by design). That is what stops ``evil.example`` from
   resolving to ``127.0.0.1`` and talking to the port with the user's
   browser as the confused deputy.

The reuse-from-:mod:`drcode.mcp.guard` is deliberate: the loopback
hostname set, the Host-header parser and the constant-time token check
are battle-tested there; this module only re-derives the transport-level
plumbing (aiohttp request → checks) and the token GENERATION, which the
MCP server does not need (its token is persisted in ``.drcode/mcp.json``,
the serve token lives only in memory + stdout).

This module must stay import-light: it is loaded by ``drcode serve`` and
the tests only — but nothing here pulls aiohttp either, so the pure
predicates are unit-testable without a server.
"""

from __future__ import annotations

import secrets

from ..mcp.guard import is_loopback_host, token_matches

#: Length/entropy of the per-run token: `token_urlsafe(24)` — 32 chars,
#: ~144 bits. Same shape as the desktop bridge's token (desktop/server.py:
#: `secrets.token_urlsafe(24)`), so the stdout contract reads identically.
_TOKEN_ENTROPY_BYTES = 24

#: The `Authorization` header scheme prefix (lower-case compare).
_BEARER_PREFIX = "bearer "

#: Query parameter carrying the token on the WS endpoint (epic E3).
TOKEN_QUERY_PARAM = "token"


def generate_token() -> str:
    """A fresh random per-run token (never persisted — stdout only)."""
    return secrets.token_urlsafe(_TOKEN_ENTROPY_BYTES)


def token_from_headers(
    headers: dict[str, str] | None = None,
    query_token: str | None = None,
) -> str | None:
    """The presented token: ``Authorization: Bearer …`` header first, then
    the query string (the WS transport, epic E3). `None` when neither
    carries one."""
    if headers:
        value = headers.get("Authorization") or headers.get("authorization")
        if value:
            stripped = value.strip()
            if stripped.lower().startswith(_BEARER_PREFIX):
                return stripped[len(_BEARER_PREFIX) :].strip()
            return None
    return query_token


def check_token(expected: str, presented: str | None) -> bool:
    """Whether the presented token is the expected one (constant-time)."""
    return token_matches(expected, presented)


def check_request(
    *,
    expected_token: str,
    presented_token: str | None,
    remote: str | None,
    host_header: str | None,
) -> str | None:
    """All three admission checks of one request, in one place.

    Returns `None` when the request may pass, or a short machine-readable
    reason string (``"token"`` / ``"loopback"`` / ``"host"``) that maps
    onto the HTTP status at the transport layer — the response body must
    not help a guesser, so the reason stays as coarse as the guard's own
    bare-401 discipline.
    """
    if not is_loopback_address(remote):
        return "loopback"
    if not is_loopback_host(host_header):
        return "host"
    if not check_token(expected_token, presented_token):
        return "token"
    return None


def is_loopback_address(remote: str | None) -> bool:
    """Whether the peer address of the connection is a loopback address.

    `request.remote` carries the plain IP (``127.0.0.1``, ``::1``); the
    bracketed IPv6 spelling is accepted too for symmetry with the Host
    check. `None` (no peer info) fails closed.
    """
    if not remote:
        return False
    return remote.strip().lower().rstrip("]").lstrip("[") in {
        "127.0.0.1",
        "::1",
        "::ffff:127.0.0.1",
    }
