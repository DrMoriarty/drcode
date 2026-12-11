"""OS-level WRITE sandbox for run_bash child processes (the `hard_sandbox`
chain, third link).

The first link put the `hard_sandbox` flag into the project settings and the
dep shapes (#2c096e9d); the second hardened the TOOL layer — argv analysis
jails the file tools and the bash guard's redirect/writer-command checks
(#bb8862a8). What argv analysis cannot close is the arbitrary-code hole: a
child spawned by run_bash (`python -c "open('/x','w')"`, `bash -c`,
`xargs rm`, pip, a build script ...) can write anywhere the drcode process
can. This module closes that hole at the OS level: when the plan produced
here is applied, EVERY child of run_bash runs under a kernel-enforced
sandbox where writes are allowed only inside the perimeter (project root /
worktree + the task's scratch directory). Reads are deliberately NOT
restricted — git needs ~/.gitconfig, /etc and ssh keys, python needs its
site-packages; the read jail stays the tool layer's job (#bb8862a8).

Mechanisms, best available first:

- **macOS** — the child is spawned as
  ``sandbox-exec -f <profile> /bin/sh -c <command>`` with a generated
  Seatbelt profile (``allow default`` minus ``file-write*`` outside the
  perimeter). `sandbox-exec` is formally deprecated by Apple; it is accepted
  here as best-effort and no migration is planned.
- **Linux** — Landlock (LSM, kernel ≥ 5.13) applied in a `preexec_fn` on
  bare ctypes syscalls: no root, no external dependencies, no filesystem
  changes. Unsupported kernel/arch → unavailable (degrade).
- **Other platforms / unavailable mechanism** — `plan_write_sandbox`
  returns None: the caller degrades to the static tool-layer guard of
  #bb8862a8 and logs ONE deduplicated service event per run (the run is
  never killed — principle 717651f7).

A refusal INSIDE the sandboxed child surfaces as its own EPERM in the
captured output. drcode does not interpret it, does not special-case it and
does not retry: the child hit the perimeter it was promised, and the message
is the child's own business.
"""

from __future__ import annotations

import ctypes
import os
import platform
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

__all__ = [
    "WriteSandboxPlan",
    "plan_write_sandbox",
    "sandbox_unavailable_reason",
]

# -- Linux / Landlock ----------------------------------------------------------
#
# Landlock is driven through three syscalls added in kernel 5.13. The unified
# numbers on every architecture that got Landlock (x86_64, arm64, i386, riscv,
# ...) are 444/445/446 — the allocation happened after the per-arch numbering
# had already been unified for new LSMs. A wrong number for some exotic arch
# degrades (ENOSYS → unavailable), never misfires.

_SYS_landlock_create_ruleset = 444
_SYS_landlock_add_rule = 445
_SYS_landlock_restrict_self = 446

# landlock_create_ruleset flags: LANDLOCK_CREATE_RULESET_VERSION.
_LL_CREATE_RULESET_VERSION = 1 << 0
# landlock_add_rule rule types: LANDLOCK_RULE_PATH_BENEATH.
_LL_RULE_PATH_BENEATH = 1

# Landlock filesystem access rights, ABI v1 (kernel 5.13). The WRITE-only
# handling set: everything that mutates the tree. READ_FILE / READ_DIR /
# EXECUTE are deliberately NOT handled — reads stay unrestricted (module
# docstring).
_LL_WRITE_RIGHTS_V1 = (
    1 << 1  # WRITE_FILE
    | 1 << 4  # REMOVE_DIR
    | 1 << 5  # REMOVE_FILE
    | 1 << 6  # MAKE_CHAR
    | 1 << 7  # MAKE_DIR
    | 1 << 8  # MAKE_REG
    | 1 << 9  # MAKE_SOCK
    | 1 << 10  # MAKE_FIFO
    | 1 << 11  # MAKE_BLOCK
    | 1 << 12  # MAKE_SYM
)
# ABI v2 (kernel 5.19): REFER — rename/link between two different directories.
_LL_REFER = 1 << 13
# ABI v3 (kernel 6.2): TRUNCATE — open(..., O_TRUNC) / truncate() on an
# existing file. Without it handled, a child could shorten files outside the
# perimeter even though plain WRITE_FILE was denied.
_LL_TRUNCATE = 1 << 14

# prctl PR_SET_NO_NEW_PRIVS: required before landlock_restrict_self for an
# unprivileged caller, and it also blocks setuid escalation inside the child
# — exactly what a sandbox wants.
_PR_SET_NO_NEW_PRIVS = 38

# O_PATH flag (missing from the os module on some platforms).
_O_PATH = getattr(os, "O_PATH", 0o10000000)


class _Landlock:
    """The ctypes surface of Landlock, bound once per process.

    `available` is probed once (a VERSION query is a single syscall); the
    other methods are only meaningful when it is True. Everything degrades:
    a probing or applying failure means "unavailable", never a crash.
    """

    def __init__(self) -> None:
        self._libc = None
        self.abi = 0
        if platform.system() != "Linux":
            # Not a probing accident: on non-Linux kernels syscall 444 is
            # SOME OTHER call — probing it would be meaningless at best.
            return
        try:
            self._libc = ctypes.CDLL(None, use_errno=True)
            self._libc.syscall.restype = ctypes.c_long
        except (OSError, AttributeError):  # pragma: no cover — no libc
            self._libc = None
        if self._libc is not None:
            self.abi = self._probe_abi()

    def _probe_abi(self) -> int:
        """Landlock ABI version (0 = unavailable)."""
        libc = self._libc
        if libc is None:  # pragma: no cover — guarded by the caller
            return 0
        try:
            version = libc.syscall(
                _SYS_landlock_create_ruleset,
                ctypes.c_void_p(0),
                ctypes.c_size_t(0),
                ctypes.c_uint(_LL_CREATE_RULESET_VERSION),
            )
        except (OSError, AttributeError):  # pragma: no cover — defensive
            return 0
        return int(version) if version > 0 else 0

    @property
    def available(self) -> bool:
        return self.abi >= 1

    def _handled_rights(self) -> int:
        rights = _LL_WRITE_RIGHTS_V1
        if self.abi >= 2:
            rights |= _LL_REFER
        if self.abi >= 3:
            rights |= _LL_TRUNCATE
        return rights

    def make_preexec(self, perimeter: list[Path]) -> Callable[[], None]:
        """A `preexec_fn` that applies the write-only Landlock ruleset.

        Runs in the forked child before exec (like the existing `_nice_child`):
        set no_new_privs, create a ruleset handling the write rights, grant
        them under every perimeter path, restrict self. A failure of any step
        raises — the caller decides whether that fails the spawn (an
        unavailable mechanism must never produce a HALF-applied sandbox, so
        this code path is fail-closed at the plan level: the plan is built
        only when the probe succeeded, and a preexec crash of a healthy
        kernel is treated as a spawn failure, not as silent unsandboxing).
        """
        libc = self._libc
        if libc is None:  # pragma: no cover — only reachable off-Linux
            raise OSError("Landlock unavailable")
        rights = self._handled_rights()
        paths = [os.fspath(p) for p in perimeter]

        def _apply() -> None:
            if libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
                raise OSError("prctl(PR_SET_NO_NEW_PRIVS) failed")
            ruleset_fd = libc.syscall(
                _SYS_landlock_create_ruleset,
                ctypes.byref(ctypes.c_uint64(rights)),
                ctypes.c_size_t(ctypes.sizeof(ctypes.c_uint64)),
                ctypes.c_uint(0),
            )
            if ruleset_fd < 0:
                raise OSError("landlock_create_ruleset failed")
            try:
                rule = (ctypes.c_uint64 * 2)(rights, 0)
                parent_fd_slot = ctypes.cast(rule, ctypes.POINTER(ctypes.c_int32))
                for p in paths:
                    try:
                        pfd = os.open(p, _O_PATH | os.O_CLOEXEC)
                    except OSError:
                        continue  # perimeter path vanished — skip, not fatal
                    rule[1] = 0
                    # struct landlock_path_beneath_attr { u64 allowed_access;
                    # s32 parent_fd; } — the fd goes into the padded tail.
                    parent_fd_slot[2] = pfd
                    rc = libc.syscall(
                        _SYS_landlock_add_rule,
                        ctypes.c_long(ruleset_fd),
                        ctypes.c_int(_LL_RULE_PATH_BENEATH),
                        ctypes.byref(rule),
                        ctypes.c_uint(0),
                    )
                    os.close(pfd)
                    if rc != 0:
                        raise OSError(f"landlock_add_rule({p}) failed")
                if (
                    libc.syscall(
                        _SYS_landlock_restrict_self,
                        ctypes.c_long(ruleset_fd),
                        ctypes.c_uint(0),
                    )
                    != 0
                ):
                    raise OSError("landlock_restrict_self failed")
            finally:
                os.close(ruleset_fd)

        return _apply


_LANDLOCK: _Landlock | None = None


def _landlock() -> _Landlock:
    global _LANDLOCK
    if _LANDLOCK is None:
        _LANDLOCK = _Landlock()
    return _LANDLOCK


# -- macOS / Seatbelt -----------------------------------------------------------


def _seatbelt_profile(perimeter: list[Path]) -> str:
    """Generate the Seatbelt profile for a write-only jail.

    Everything is allowed (reads, network, process, signals — children must
    run ordinary tooling) EXCEPT `file-write*` outside the perimeter. The
    allow-after-deny form is the canonical SBPL pattern (Apple's own
    /System/Library/Sandbox/Profiles use it): an explicit allow with a
    matching filter overrides the blanket deny.

    Both the raw and the resolved spelling of every perimeter path are
    listed: on macOS /tmp is a symlink to /private/tmp and the subpath
    filter matches against one concrete string.
    """
    subpaths: list[str] = []
    for p in perimeter:
        for candidate in (p, p.resolve() if p.exists() else p):
            s = os.fspath(candidate)
            if s not in subpaths:
                subpaths.append(s)
    filters = "\n".join(f'        (subpath "{s}")' for s in subpaths)
    return f"""\
(version 1)
(allow default)
(deny file-write*)
(allow file-write*
    (require-any
{filters}
        (subpath "/dev/null")
        (subpath "/dev/zero")
    ))
"""


# -- the plan --------------------------------------------------------------------


@dataclass
class WriteSandboxPlan:
    """A ready-to-apply OS write sandbox for ONE run_bash child.

    `mechanism` names the backend ("seatbelt" | "landlock"). Exactly one of
    `preexec` (Landlock — merge into the child's preexec chain) and
    `command_argv` (Seatbelt — replace the shell-string spawn with this argv)
    is set; `profile_path` is the Seatbelt profile file the caller must
    unlink once the child has been spawned (kept alive until then).
    """

    mechanism: str
    preexec: Callable[[], None] | None = None
    command_argv: list[str] | None = None
    profile_path: Path | None = field(default=None, repr=False)

    def cleanup(self) -> None:
        """Remove the Seatbelt profile file (best-effort)."""
        if self.profile_path is not None:
            try:
                self.profile_path.unlink()
            except OSError:
                pass
            self.profile_path = None


def plan_write_sandbox(
    root: Path,
    extra_writable: Path | None = None,
) -> WriteSandboxPlan | None:
    """Build the OS write-sandbox plan for a run_bash child, or None.

    The perimeter is the write perimeter the tool layer already enforces
    (#bb8862a8): the project root / worktree plus the task's scratch
    directory (`extra_writable`). None means "no mechanism available on
    this platform" — the caller degrades to the static guard and logs one
    deduplicated service event per run (never kills the run).

    A plan built for a mechanism that then FAILS to apply (Landlock preexec
    crash, sandbox-exec exec error) fails the spawn itself — fail-closed:
    a hard_sandbox run must not silently run unsandboxed children.
    """
    if os.name == "nt":
        return None
    perimeter = [root]
    if extra_writable is not None:
        perimeter.append(extra_writable)
    if sys_platform_darwin():
        return _plan_seatbelt(perimeter)
    if os.name == "posix" and _landlock().available:
        return WriteSandboxPlan(
            mechanism="landlock", preexec=_landlock().make_preexec(perimeter)
        )
    return None


def sys_platform_darwin() -> bool:
    return platform.system() == "Darwin"


def sandbox_unavailable_reason() -> str | None:
    """Human-readable reason why no OS write sandbox is available here.

    None = a plan would be produced (the platform IS supported). Used for
    the degradation service event's wording.
    """
    if os.name == "nt":
        return "no OS-level write sandbox for Windows"
    if sys_platform_darwin():
        # sandbox-exec ships with macOS; only its absence can degrade.
        import shutil

        if shutil.which("sandbox-exec") is None:
            return "sandbox-exec not found"
        return None
    ll = _landlock()
    if not ll.available:
        return (
            f"Landlock unavailable (ABI probe returned {ll.abi}; "
            "kernel ≥ 5.13 with Landlock enabled is required)"
        )
    return None


def _plan_seatbelt(perimeter: list[Path]) -> WriteSandboxPlan | None:
    import shutil

    if shutil.which("sandbox-exec") is None:
        return None
    profile = _seatbelt_profile(perimeter)
    fd, path = tempfile.mkstemp(prefix="drcode-seatbelt-", suffix=".sb")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(profile)
    except OSError:
        try:
            os.unlink(path)
        except OSError:
            pass
        return None
    return WriteSandboxPlan(
        mechanism="seatbelt",
        command_argv=["/usr/bin/sandbox-exec", "-f", path, "/bin/sh", "-c"],
        profile_path=Path(path),
    )
