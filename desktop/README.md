# DrCodeDesktop

Thin native client around the drcode serve core: a pywebview window
that spawns the existing `drcode` onedir bundle (see
`scripts/build-binary.sh`) as a headless `drcode serve` server over the
user's chosen project and loads the bundled web client straight from it
(the OpenCode pattern — the shell is a client of the core's REST+WS
surface, not a terminal emulator).

The same `desktop/` tree also builds the **legacy shell, DrCodeApp**
(see [Legacy shell (DrCodeApp)](#legacy-shell-drcodeapp) below): the
previous PTY-bridge client — pywebview + xterm.js + the shell's own
ws/pty server — kept buildable as a separate target (`--legacy`).

**The shell contains zero drcode logic.** Functional parity with the TUI
holds by construction: the payload is the unmodified onedir bundle, taken
as `build-binary.sh` produced it, and run with `cwd` = the user's chosen
project folder (drcode operates on `Path.cwd()`). The bundle's version
inside a desktop build is the repo root `version` file (same `v*` tag).

## Launch mode

The payload runs as `drcode serve` with the project as `cwd`; the shell
reads the base URL and the per-run token from its stdout (two flushed
lines, the contract in `serve_session.py`) and the webview opens
`<url>/?token=<token>` — the bundled webui served by the core itself
(`src/drcode/webui/`). The shell hosts SEVERAL projects at once: every
tab of the window is its own serve process over its own project (see
`tabs.py`); the last tab closing (or the last session exiting) closes
the window and terminates the remaining processes. A serve exit closes
its tab — only the LAST one closes the window. Closing the window
terminates all live serve processes.

**Tabs in the title bar** (the OpenCode look): on macOS the shell keeps
the native titled window but blends the page under the title bar
(transparent titlebar + full-size content view —
`_enable_macos_titlebar_blend` in `app.py`), so the webui's tab strip
renders IN the system title bar with the native traffic lights intact;
empty strip areas drag the window via pywebview's
`.pywebview-drag-region`. `frameless=True` is deliberately NOT used —
pywebview 5.4's frameless branch hides the traffic lights. On Linux
(WebKitGTK) the strip falls back to a row UNDER the system title bar;
the decision per platform is made at runtime by
`DesktopApi.desktop_state` (`titlebar: "custom" | "system"`).

**Launching without `--project`** (double-click in Finder, `open -a`,
the `.desktop` entry): before anything spawns the shell shows a native
modal folder dialog (`choose_project_standalone()` in `app.py` — a
direct `NSOpenPanel` on macOS, a GTK3 `FileChooserDialog` on Linux; the
pywebview loop is not running yet, so the window-based
`DesktopApi.choose_project` cannot be used here). The picked folder is
used as the serve process's cwd — exactly the path an explicit
`--project` takes — and is recorded as a recent. Cancelling the dialog
(or a failed platform dialog) exits cleanly with code 0 and no console
output: the frozen shell is built with `console=False`, so nothing is
printed anywhere. An explicit `--project` skips the dialog entirely;
further tabs are opened from the strip's `+` button (the window-based
native dialog).

## Layout

| file | role |
|---|---|
| `app.py` | pywebview window + lifecycle: the TAB POOL of serve sessions, open the webui URL; native folder dialog, clipboard bridge, fullscreen/title/close, the macOS title-bar blend |
| `tabs.py` | the tab pool: one `drcode serve` session per open project tab; spawn/teardown, activation (the window navigates between the sessions' webui URLs), last-tab-closes-window |
| `serve_session.py` | the serve-mode spawn: payload + `serve` as its own process group, the stdout contract parser (`drcode serve: <url>` / `drcode serve: token <token>`), readiness wait with the stderr tail for the failure report, group-SIGTERM teardown, payload resolution (`resolve_payload`) |
| `spawn_env.py` | the child environment of the serve process (GUI-launch PATH augmentation, forced overrides) |
| `projects.py` | recent projects (`~/.config/drcode-desktop.json`, XDG-aware) + font settings storage |
| `fonts.py` | system font enumeration for the webui's font dialog (via `api.get_available_fonts`) |
| `packaging.py` | `.app` / AppImage / `.deb` assembly for BOTH flavors (see below) |
| `desktop.spec` | PyInstaller spec for the SHELL; copies the pre-built payload in as `resources/drcode`; the flavor comes from `DRCODE_DESKTOP_LEGACY` |
| `legacy_app_hook.py` | runtime hook of the legacy bundle only: makes the PTY mode the app default |

## Crash logs

When drcode crashes (unhandled exception, thread crash, fatal signal),
it writes a traceback to disk under `~/.local/state/drcode/crash/`
(`XDG_STATE_HOME`-aware; override with `DRCODE_STATE_DIR`). Files are
named `crash-<timestamp>-<pid>.log` (plus a `faulthandler-<pid>.log`
for hard faults), only the newest 10 are kept, and a clean exit leaves
no files. The webui's crash surface names this directory so the log can
be opened after the process is gone; the shell's failure report carries
the serve process's stderr tail.

## Building

```bash
bash scripts/build-binary.sh     # payload first: dist/drcode/
uv sync --group desktop --group build
uv run --group desktop --group build python -m desktop.packaging --target macos     # DrCodeDesktop.app → drcode-desktop-<version>-<target>.zip
uv run --group desktop --group build python -m desktop.packaging --target appimage  # drcode-desktop-<version>-<target>.AppImage (Linux)
uv run --group desktop --group build python -m desktop.packaging --target deb       # drcode-desktop-<version>-<target>.deb (Linux)
```

- **macOS** — PyInstaller BUNDLE with Info.plist + generated icon;
  ad-hoc codesigned locally (first launch: right-click → Open). Release
  builds: set `DRCODE_CODESIGN_IDENTITY` to a Developer ID Application
  certificate (then notarize the zip externally) — an external condition,
  not automated here.
- **AppImage** — bundles WebKitGTK: `packaging.py` copies the seed libs
  (`libwebkit2gtk-4.1`, `libgtk-3`, …) plus their `ldd` closure into
  `AppDir/usr/lib`, bundles all gobject-introspection typelibs, and wraps
  it in an `AppRun` that extends `LD_LIBRARY_PATH`/`GI_TYPELIB_PATH`.
  Build-time needs: `libwebkit2gtk-4.1-dev libgtk-3-dev`.
- **.deb** — installs to `/opt/drcode-desktop/` with
  `/usr/bin/drcode-desktop` and a desktop entry; `Depends:` on the
  distro's WebKitGTK instead of bundling it.

The shell is built into `dist-desktop/`/`build-desktop/` (NOT the repo
root `dist/`): on macOS's case-insensitive filesystem, a shell output
named like the payload (`drcode`) would collide with it and corrupt it.

## Legacy shell (DrCodeApp)

The pre-serve desktop client, restored as a separate build target: a
pywebview window whose webview loads an xterm.js page
(`desktop/web/`) served by the shell's OWN aiohttp server
(`desktop/server.py`); every tab spawns the payload as the plain TUI in
a PTY (`desktop/pty_session.py`). One window, one tab per project; the
`+` button opens a project-picker tab, `--project` pre-launches tab #1.
Tab sessions survive a WebSocket reconnect; the client kills its PTY
explicitly on tab close. Knowingly out of scope: the same project in
two tabs at once, activity badges on inactive tabs, several terminals
inside one tab.

Build it with `--legacy` (any target):

```bash
uv run --group desktop --group build python -m desktop.packaging --target macos --legacy     # DrCodeApp.app → drcode-app-<version>-<target>.zip
uv run --group desktop --group build python -m desktop.packaging --target appimage --legacy  # drcode-app-<version>-<target>.AppImage (Linux)
uv run --group desktop --group build python -m desktop.packaging --target deb --legacy       # drcode-app-<version>-<target>.deb (Linux)
```

Mechanics: `packaging.py` sets `DRCODE_DESKTOP_LEGACY=1` for the
PyInstaller run; `desktop.spec` then names the bundle `DrCodeApp`
(CFBundleIdentifier `com.drmoriarty.drcode-app`, `.deb` package
`drcode-app`, `/opt/drcode-app/` + `/usr/bin/drcode-app`), ships
`desktop/web/` as bundle data, and includes the `legacy_app_hook.py`
runtime hook — inside the frozen app it sets
`DRCODE_DESKTOP_LEGACY=1`, so the PTY mode is the DrCodeApp default
without any flag. The regular DrCodeDesktop build is untouched.

In dev mode the legacy mode is reachable from the DrCodeDesktop shell
itself via the `--legacy-pty` flag:

```bash
uv run --group desktop python desktop/app.py --dev --legacy-pty --project /path/to/project
```

Legacy tests: `uv run pytest tests/test_desktop_legacy.py -n 0`.

## Dev mode / smoke run

```bash
uv sync --group desktop --group build
bash scripts/build-binary.sh                 # or place a bundle in dist/
uv run --group desktop python desktop/app.py --project /path/to/project
```

Useful switches: `--payload <bundle-executable>` overrides the payload
path; `DRCODE_DESKTOP_SERVE_TIMEOUT` raises the readiness wait (seconds,
default 30). `DRCODE_DESKTOP_DEBUG=1` turns on pywebview's JS console.

CI (`.github/workflows/build-binaries.yml`, `desktop` job) builds the
macOS zip and the Linux AppImage/.deb on `v*` tags and attaches them to
the GitHub Release.
