"""Tests for the frozen-bundle interpreter emulation in the entry stub.

`drcode_entry.py` is a plain top-level script (runs `main()` at the
bottom), so it cannot be imported — each test drives it through a small
python subprocess that sets ``sys.frozen`` and execs the stub source,
propagating the stub's ``SystemExit`` code. This covers the desktop
keyboard-input incident class (#a523e035 for `-c`, its uncovered `-m`
sibling here): a frozen probe child (`drcode -m pytest ...` spawned by
`_run_project_check` when no project venv imports the module) must run
the module one-shot and exit — never fall through to `main()` and lift a
FULL second drcode instance holding the parent's TTY on fd 0.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

STUB_PATH = Path(__file__).resolve().parent.parent / "drcode_entry.py"

# Driver: emulate a frozen run of the stub with the given argv. The stub
# exits before importing drcode on the -c/-m paths, so a plain python is
# enough — no bundle build needed.
DRIVER = f"""
import sys

sys.frozen = True
sys.argv = ["drcode", *sys.argv[1:]]
src = open({str(STUB_PATH)!r}).read()
try:
    exec(compile(src, "drcode_entry.py", "exec"), {{"__name__": "__main__"}})
except SystemExit as e:
    sys.exit(e.code if isinstance(e.code, int) else 0)
"""


def run_stub(*argv: str, stdin: bytes = b"") -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        [sys.executable, "-c", DRIVER, *argv],
        input=stdin,
        capture_output=True,
        timeout=30,
        check=False,
    )


def test_frozen_m_runs_module_one_shot() -> None:
    """`<frozen binary> -m this` executes the module (Zen of Python) and
    exits 0 — it must NEVER fall through to main() and start the TUI."""
    proc = run_stub("-m", "this")
    assert proc.returncode == 0
    assert b"Zen of Python" in proc.stdout


def test_frozen_m_passes_rest_of_argv_and_stdin() -> None:
    """Arguments after `-m <module>` reach the module's sys.argv, and
    stdin flows: `json.tool` gets the piped document and pretty-prints it."""
    proc = run_stub("-m", "json.tool", stdin=b'{"a": 1}')
    assert proc.returncode == 0
    assert b'"a": 1' in proc.stdout


def test_frozen_m_missing_module_traceback_exit_1() -> None:
    """A module the bundle does not carry (pytest in the real incident)
    exits 1 with the ImportError traceback — a one-shot probe, no live
    second instance."""
    proc = run_stub("-m", "no_such_module_xyz_9137")
    assert proc.returncode == 1
    assert b"No module named no_such_module_xyz_9137" in proc.stderr


def test_frozen_m_without_module_mirrors_cpython() -> None:
    """A bare `-m` mirrors CPython's message and exit code 2."""
    proc = run_stub("-m")
    assert proc.returncode == 2
    assert b"Argument expected for the -m option" in proc.stderr


def test_emulation_gated_on_frozen() -> None:
    """The emulation branches must be gated on sys.frozen: an unfrozen
    source run (real python on PATH, where `-c`/`-m` work natively) must
    not intercept the flags. The stub guards on `getattr(sys, "frozen",
    False)` — assert both branches carry that guard, so a future edit
    cannot silently drop it (dropping it would make `drcode -c`/`-m`
    source runs exit before reaching main())."""
    src = STUB_PATH.read_text()
    assert src.count('getattr(sys, "frozen", False) and "') == 2
