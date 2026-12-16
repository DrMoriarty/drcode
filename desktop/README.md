# DrCode Desktop

Thin native client around the drcode serve core: a pywebview window
that spawns the existing `drcode` onedir bundle (see
`scripts/build-binary.sh`) as a headless `drcode serve` server over the
user's chosen project and loads the bundled web client straight from it
(the OpenCode pattern — the shell is a client of the core's REST+WS
surface, not a terminal emulator).

**The shell contains zero drcode logic.** Functional parity with the TUI
holds by construction: the payload is the unmodified onedir bundle, taken
as `build-binary.sh` produced it, and run with `cwd` = the user's chosen
project folder (drcode operates on `Path.cwd()`). The bundle's version
inside a desktop build is the repo root `version` file (same `v*` tag).

## Launch modes

- **serve (default)** — the payload runs as `drcode serve` with the
  project as `cwd`; the shell reads the base URL and the per-run token
  from its stdout (two flushed lines, the contract in `serve_session.py`)
  and the webview opens `<url>/?token=<token>` — the bundled webui
  served by the core itself (`src/drcode/webui/`). A serve exit closes
  the window; closing the window terminates the serve process.
- **`--legacy-pty`** — the previous mode: the shell's own aiohttp server
  (`server.py`) serves `web/` (xterm.js) and relays terminal bytes
  between the webview and a PTY (`pty_session.py`). Kept behind the
  explicit flag and scheduled for removal; the web/ assets stay shipped
  in the shell bundle only for this mode.

## Layout

| file | role |
|---|---|
| `app.py` | pywebview window + lifecycle: serve mode (default) or the legacy PTY bridge (`--legacy-pty`); native folder dialog, clipboard bridge, fullscreen/title/close |
| `serve_session.py` | the serve-mode spawn: payload + `serve` as its own process group, the stdout contract parser (`drcode serve: <url>` / `drcode serve: token <token>`), readiness wait with the stderr tail for the failure report, group-SIGTERM teardown |
| `spawn_env.py` | the shared child environment of both launch modes (GUI-launch PATH augmentation, forced overrides) |
| `server.py` | LEGACY: aiohttp on `127.0.0.1:<ephemeral>`; serves `web/`; `/ws?token=<random>&tab=<id>` is the WebSocket ↔ PTY bridge, one connection per tab (pywebview's own HTTP helper has no WebSocket support — not used) |
| `pty_session.py` | LEGACY: `os.openpty()` + spawn; asyncio read/write pumps; window resize → `ioctl(TIOCSWINSZ)` (Textual reacts to SIGWINCH itself); child env `TERM=xterm-256color`, `COLORTERM=truecolor` |
| `projects.py` | recent projects (`~/.config/drcode-desktop.json`, XDG-aware) |
| `packaging.py` | `.app` / AppImage / `.deb` assembly (see below) |
| `desktop.spec` | PyInstaller spec for the SHELL; copies the pre-built payload in as `resources/drcode` |
| `web/` | LEGACY (used by `--legacy-pty` only): `index.html`, `term.js`, vendored xterm.js UMD bundles + fit/WebGL/unicode11 addons (no npm/webpack), bundled Nerd font |

Legacy mode (one window, one tab per project). Each tab runs its own
drcode process
in its own PTY with the project as `cwd` and has its own xterm.js
instance plus its own WebSocket connection (`/ws?token=…&tab=<id>`); the
`+` button next to the tab bar opens a fresh project-picker tab, and the
`--project` CLI flag simply pre-launches tab #1. Tab switching re-fits
the active terminal and resizes its PTY. Font settings, recents,
fullscreen and the OSC 52 clipboard are shared for the whole window.

When a tab's drcode exits with code 0, that tab closes (the window goes
away when the last tab is gone); a crash (non-zero exit) opens a
per-tab restart dialog. Tab sessions deliberately outlive a WebSocket
reconnect — the client kills its PTY explicitly on tab close.

Knowingly out of scope: opening the same project in two tabs at once
(the shared `<project>/.drcode/` state would conflict), activity badges
on inactive tabs, several terminals inside one tab.

## Crash logs

A tab's drcode process writes its stderr into the tab's PTY — once the
process dies, that output is gone. When drcode crashes (unhandled
exception, thread crash, fatal signal), it therefore also writes a
traceback to disk, under `~/.local/state/drcode/crash/`
(`XDG_STATE_HOME`-aware; override with `DRCODE_STATE_DIR`). Files are
named `crash-<timestamp>-<pid>.log` (plus a `faulthandler-<pid>.log`
for hard faults), only the newest 10 are kept, and a clean exit leaves
no files. The tab's restart dialog ("The drcode process exited
unexpectedly…") names this directory so the log can be opened after the
tab is gone.

## Terminal compatibility

- **OSC 52** — `term.js` intercepts `ESC]52;…` in the output byte stream
  *before* xterm.js and routes it to the system clipboard:
  `navigator.clipboard` first, then the pywebview bridge
  (`api.set_clipboard` → `NSPasteboard` on macOS, `wl-copy`/`xclip`/`xsel`
  on Linux). Without this handler, copying in the TUI would not work.
- **Bracketed paste** — handled by xterm.js out of the box (DECSET 2004).
- **Character width** — `term.js` loads the vendored
  `xterm-addon-unicode11.js` and activates `term.unicode.activeVersion = "11"`.
  xterm.js's built-in UnicodeV6 tables predate emoji, so characters like ✅
  (U+2705) were measured 1 cell wide while Textual (Python wcwidth) emits them
  as 2 — everything after such a character drifted one cell to the left.
  Unicode 11 makes the vast majority of emoji wide, matching Textual; a few
  characters introduced in Unicode 13–15 may still disagree.
- **Nerd font** — bundled in `web/fonts/` via `@font-face`.
- **Mouse** — SGR escapes, covered by xterm.js; kitty protocol not
  required (graceful fallback).
- **Cyrillic / IME** — UTF-8 bytes flow to xterm.js unmodified (it keeps
  its own UTF-8 state across chunks); composition works natively on
  WebKit. Verified in the macOS spike.
- **Alternate screen** — scrollback is disabled in xterm.js; Textual
  scrolls its own content.
- **Voice** — sounddevice lives inside the drcode process; the shell
  needs nothing (the macOS bundle declares `NSMicrophoneUsageDescription`
  so the child's push-to-talk prompts correctly).

## Keyboard shortcuts

- `F11` — fullscreen.
- `⌘/Ctrl+⇧+[` / `⌘/Ctrl+⇧+]` (the `Cmd+{` / `Cmd+}` keycaps) — previous /
  next tab, cyclic (the last tab wraps to the first, standard macOS
  behavior). Matched by the physical key (`ev.code` `BracketLeft` /
  `BracketRight`), so it works on any keyboard layout (a Cyrillic layout
  turns the key into «х»/«ъ» — `ev.key`-based matching would break);
  works with focus in the terminal and on the UI. Implemented in
  `web/term.js`: `terminalKeyHandler` intercepts the combo before xterm.js
  can forward it to the PTY, the window `keydown` listener covers focus
  outside the terminal, and both share one handler deduped by the event's
  `timeStamp`.
- `⌘/Ctrl+⇧+R` — restart the active tab's session.
- `⌘/Ctrl+,` — terminal font dialog; `⌘/Ctrl+=` / `⌘/Ctrl+-` /
  `⌘/Ctrl+0` — font size up / down / reset.
- `Ctrl+<C0 key>` — xterm.js does not speak the kitty keyboard protocol
  and encodes ctrl combinations colliding with C0 bytes as those raw
  bytes (Ctrl+M → `\r`, Ctrl+H → `\x08`, Ctrl+I → `\t`, Ctrl+J → `\n`,
  Ctrl+[ → ESC, Ctrl+Space → `\x00`), so Textual sees the named key, not
  `ctrl+<letter>`, and the binding never fires. `terminalKeyHandler`
  intercepts the whole colliding set (letters a–z plus Space/@/`[`/`\`/`]`/
  `^`/`_`) and forwards it as the kitty CSI u form
  `\x1b[<codepoint>;5u` for Textual to decode back. Native terminals
  already speaking the kitty protocol are unaffected.

## Building

```bash
bash scripts/build-binary.sh     # payload first: dist/drcode/
uv sync --group desktop --group build
uv run --group desktop --group build python -m desktop.packaging --target macos     # DrCode.app → drcode-desktop-<version>-<target>.zip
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
root `dist/`): on macOS's case-insensitive filesystem, a `DrCode` output
would collide with the payload's `drcode` directory and corrupt it.

## Dev mode / smoke run

```bash
uv sync --group desktop --group build
bash scripts/build-binary.sh                 # or place a bundle in dist/
uv run --group desktop python desktop/app.py --project /path/to/project
uv run --group desktop python desktop/app.py --legacy-pty --project /path/to/project
```

Useful switches: `--payload <bundle-executable>` overrides the payload
path; in serve mode `DRCODE_DESKTOP_SERVE_TIMEOUT` raises the readiness
wait (seconds, default 30). `DRCODE_DESKTOP_DEBUG=1` turns on pywebview's
JS console and server-side control-message logging.

CI (`.github/workflows/build-binaries.yml`, `desktop` job) builds the
macOS zip and the Linux AppImage/.deb on `v*` tags and attaches them to
the GitHub Release.
