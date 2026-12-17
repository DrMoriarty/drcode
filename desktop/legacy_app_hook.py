"""PyInstaller runtime hook of the LEGACY DrCodeApp bundle (PTY bridge).

Included ONLY by the legacy flavor of desktop.spec (DRCODE_DESKTOP_LEGACY=1
at build time — see desktop/packaging.py --legacy). It runs before
desktop/app.py inside the frozen app and flips the launch-mode default:
the DrCodeApp shell IS the legacy PTY bridge (desktop/server.py +
desktop/pty_session.py + the bundled xterm.js page), so no --legacy-pty
flag is needed at runtime. The DrCodeDesktop bundle does not ship this
hook and keeps `drcode serve` as its default.
"""

import os

os.environ["DRCODE_DESKTOP_LEGACY"] = "1"
