"""The `.drcode/tui.json` instance descriptor: "is this project already open?".

Two drcode TUIs over the same project directory fight over the same task
files, worktrees and the embedded MCP server. This module is the
detection half of the guard: a running TUI *claims* the project by
publishing a small descriptor next to the rest of the project's private
state, and a starting one asks whether a live foreign owner exists:

```json
{"pid": 4711, "started_at": "…", "hostname": "my-laptop", "version": "1.2.3"}
```

It follows the `mcp/endpoint.py` descriptor (design doc §2/§3) — atomic
tmp + `os.replace` write, an ownership-checked removal, `pid_alive` for
liveness (reused, not duplicated) — with two differences: the file is NOT
a secret (plain, umask-governed mode; it carries nothing but a pid, a
hostname and a version) and it is only *detected* here. There is no UI, no
dialog and no kill/takeover: what to do with a conflict is the caller's
decision.

Rules:

- A descriptor is a conflict only when its pid is alive AND its hostname is
  the local one. A live pid under a FOREIGN hostname is meaningless (the
  project folder is shared over the network, or the pid belongs to another
  machine): `find_live_instance` answers None for it, but the file is not
  silently erased either — `claim` overwrites unconditionally (the caller
  has decided), so a caller that wants to warn about a possibly-live
  foreign host asks `foreign_host_instance` first.
- Our own pid is never "another instance" (a stale descriptor that merely
  carries a recycled pid equal to ours can only be stale).
- An unreadable, corrupted or partial file is simply "no descriptor" —
  never fatal (principle 0c5910b6); it is overwritten atomically by the
  next `claim`, no `.bak` is kept.

Known and accepted gap (TOCTOU): `find_live_instance` followed by `claim`
is not atomic, so two TUIs started in the very same instant can both see
"free" and both claim; the last writer owns the file. Protecting against a
start race within one second is a non-goal of this guard — it targets the
human who opens a second terminal minutes later. (An exclusive-create lock
would not help anyway: a crashed owner leaves the file behind.)

UI-neutral and I/O-only: no `textual`, no telemetry.
"""

from __future__ import annotations

import json
import os
import secrets
import socket
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

from pydantic import BaseModel, Field, ValidationError

from .config import PROJECT_STATE_DIRNAME
from .mcp.endpoint import pid_alive
from .version import app_version

#: Name of the descriptor inside `<project>/.drcode/`.
INSTANCE_FILENAME: Final = "tui.json"


def instance_path(project_root: Path) -> Path:
    """`<project>/.drcode/tui.json`."""
    return Path(project_root) / PROJECT_STATE_DIRNAME / INSTANCE_FILENAME


def local_hostname() -> str:
    """The hostname published in, and compared against, descriptors."""
    return socket.gethostname()


def _same_host(a: str, b: str) -> bool:
    return a.strip().casefold() == b.strip().casefold()


class InstanceInfo(BaseModel):
    """The published descriptor of one running drcode TUI."""

    pid: int = Field(gt=0)
    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    hostname: str = Field(min_length=1)
    version: str = ""


def load_instance(project_root: Path) -> InstanceInfo | None:
    """Read the descriptor; None when absent, unreadable or corrupted."""
    try:
        raw = instance_path(project_root).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    try:
        data = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    try:
        return InstanceInfo.model_validate(data)
    except ValidationError:
        return None


def claim(project_root: Path) -> InstanceInfo:
    """Atomically publish the descriptor of THIS process and return it.

    Overwrites whatever is there (see the module docstring on the foreign
    host and TOCTOU notes). The file is written with the ordinary mode —
    it is not a secret. Raises `OSError` when the directory is not
    writable; the caller decides whether that matters (the guard is
    best-effort).
    """
    info = InstanceInfo(
        pid=os.getpid(),
        hostname=local_hostname(),
        version=app_version(),
    )
    path = instance_path(project_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    try:
        tmp.write_text(info.model_dump_json(indent=2), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass
    return info


def release(project_root: Path) -> bool:
    """Delete the descriptor when THIS process owns it; True if it went.

    Same contract as `remove_endpoint_if_owned_by`: a descriptor with
    somebody else's pid (or an unreadable one) is left alone. A foreign
    hostname with a coincidentally equal pid is not ours either.
    """
    info = load_instance(project_root)
    if info is None or info.pid != os.getpid():
        return False
    if not _same_host(info.hostname, local_hostname()):
        return False
    try:
        instance_path(project_root).unlink()
    except OSError:
        return False
    return True


def find_live_instance(project_root: Path) -> InstanceInfo | None:
    """The OTHER live local drcode that owns this project, or None.

    A conflict needs a readable descriptor, a pid that is alive and is not
    ours, and the local hostname. Anything else — no file, garbage, a dead
    pid, a foreign host — is "free".
    """
    info = load_instance(project_root)
    if info is None or info.pid == os.getpid():
        return None
    if not _same_host(info.hostname, local_hostname()):
        return None
    if not pid_alive(info.pid):
        return None
    return info


def foreign_host_instance(project_root: Path) -> InstanceInfo | None:
    """A descriptor published from ANOTHER host, or None.

    Its liveness cannot be checked from here, so it is never reported as a
    conflict by `find_live_instance`; this lets a caller warn instead of
    silently overwriting it on `claim`.
    """
    info = load_instance(project_root)
    if info is None or _same_host(info.hostname, local_hostname()):
        return None
    return info
