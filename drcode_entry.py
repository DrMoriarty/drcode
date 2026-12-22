# PyInstaller entry stub: a plain script that imports the installed/source
# package and starts the TUI on the current working directory.
import os
import sys

# The logfire pydantic plugin (transitive dep of pydantic-ai) calls
# inspect.getsource() on pydantic's compiled PluggableSchemaValidator at
# import time, which fails in a frozen app (no source files). Disable it
# before pydantic is first imported. Disabled by entry-point name
# (`logfire-plugin`); `logfire` is matched too for older logfire versions.
os.environ.setdefault("PYDANTIC_DISABLE_PLUGINS", "logfire-plugin,logfire")

# The code index's tree-sitter grammars are prefetched at BUILD time into
# the payload (scripts/build-binary.sh runs drcode.code_index.prefetch,
# drcode.spec ships the cache as drcode/ts_parsers — the on-demand
# download is impossible in a frozen, network-free app; §2.4 of
# docs/code-index-design.md). Point the language pack at the bundled
# cache before drcode (and thus the pack) is first imported.
if getattr(sys, "frozen", False):
    bundled = os.path.join(getattr(sys, "_MEIPASS", ""), "drcode", "ts_parsers")
    if os.path.isdir(bundled):
        os.environ.setdefault("DRCODE_TS_PACK_CACHE", bundled)

# Frozen mode must also behave like an interpreter for the classic `-c`
# one-liners and `-m <module>` invocations external tooling spawns with
# sys.executable as the python command — notably merge_resolver's
# `_module_importable` probe (`<binary> -c "import <module>"`) and
# run_check's fallback plan (`<binary> -m pytest ...` from
# `_run_project_check` when no project venv/uv imports the module).
# Ignoring the arguments would launch a FULL second drcode instance
# (live event loop, holding the parent's TTY on fd 0) instead of a
# one-shot import/module run — two readers split the keyboard input of
# the real TUI. Unfrozen runs are untouched: there sys.executable is a
# real python and `-c`/`-m` work natively.
if getattr(sys, "frozen", False) and "-c" in sys.argv:
    _idx = sys.argv.index("-c")
    if _idx + 1 >= len(sys.argv):
        # Mirror CPython's own message/exit code for `python -c` with no code.
        print("Argument expected for the -c option", file=sys.stderr)
        sys.exit(2)
    _code = sys.argv[_idx + 1]
    try:
        exec(compile(_code, "<string>", "exec"), {"__name__": "__main__"})  # noqa: S102 — the whole point: frozen interpreter emulation
    except SystemExit:
        raise
    except BaseException:  # noqa: BLE001 — mirror CPython: ANY error in -c code exits 1 with a traceback
        import traceback

        traceback.print_exc()
        sys.exit(1)
    sys.exit(0)

# Same emulation for `-m <module>`: runpy executes the module as
# __main__ with the rest of sys.argv handed over (argv[0] is replaced
# with the module file, exactly like CPython). Missing module →
# traceback + exit 1, mirroring the `-c` branch; a bare `-m` mirrors
# CPython's message/exit code.
if getattr(sys, "frozen", False) and "-m" in sys.argv:
    _idx = sys.argv.index("-m")
    if _idx + 1 >= len(sys.argv):
        # Mirror CPython's own message/exit code for `python -m` with no module.
        print("Argument expected for the -m option", file=sys.stderr)
        sys.exit(2)
    _module = sys.argv[_idx + 1]
    sys.argv = [_module, *sys.argv[_idx + 2 :]]
    import runpy

    try:
        runpy.run_module(_module, run_name="__main__", alter_sys=True)
    except SystemExit:
        raise
    except BaseException:  # noqa: BLE001 — mirror CPython: ANY error in -m module exits 1 with a traceback
        import traceback

        traceback.print_exc()
        sys.exit(1)
    sys.exit(0)

# Crash logging (src/drcode/crash_log.py): arm sys.excepthook +
# threading.excepthook + faulthandler before drcode (and Textual) is
# imported, so even an import-time crash of the frozen bundle lands in
# ~/.local/state/drcode/crash/ instead of vanishing with the tab's PTY.
# The stub cannot tell TUI from headless mode yet (that is main()'s
# flag parsing); hooking the headless CLI too is harmless — it only
# adds a crash file when a headless run actually crashes. run_app
# re-arms the hooks for console-script (non-stub) source runs; the
# install is idempotent.
import drcode.crash_log as _crash_log

_crash_log.install_crash_hooks()

from drcode import main

main()
