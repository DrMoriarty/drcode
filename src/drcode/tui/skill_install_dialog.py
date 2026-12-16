"""The "Install skill" dialog — the deterministic installer's TUI entry.

Opened from the Skills tab of the Agent-runtime dialog (the stage-2
screen, :class:`drcode.tui.task_settings_dialog.AgentRuntimeDialog`).
The flow mirrors :mod:`drcode.skill_install` exactly, with the user's
confirmations between the steps:

1. a link (git / SKILL.md / archive / llms.txt-like instruction file or
   a local git repo path) and the scope (project / global);
2. "Fetch plan" builds the dry-run plan OFF the event loop and shows
   it: every skill, its files with sizes, the executable/script
   warnings, the name conflicts;
3. an existing skill folder is NEVER overwritten silently — the
   "Install" button stays disabled until the explicit
   "Replace existing folders" checkbox is ticked when a conflict is
   reported;
4. "Install" applies the plan atomically (still off the event loop) and
   dismisses with ``True`` — the caller re-scans the skills list. The
   installed skill stays DISABLED for every role: enabling it is the
   Skills tab's toggle job (``skills_enabled`` is never touched here).

While a worker (fetch or apply) is running the dialog shows an animated
progress indicator with an elapsed-time counter — the fetch step can
download tens of megabytes and must never look frozen.

When the source cannot be installed deterministically
(:class:`drcode.skill_install.AgentNeeded`) the dialog shows the hint
about the AGENT install (stage 4) — a normal outcome, not an error.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import ClassVar

from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.timer import Timer
from textual.widgets import (
    Button,
    Checkbox,
    Input,
    LoadingIndicator,
    Select,
    Static,
)

from ..skill_install import (
    AGENT_INSTALL_HINT,
    AgentNeeded,
    InstallPlan,
    SkillInstallError,
    apply_plan,
    build_plan,
    format_plan,
)
from ._markup_safe import literal

SCOPE_OPTIONS = [
    ("Project (.drcode/skills)", "project"),
    ("Global (user skills catalog)", "global"),
]


def format_elapsed(seconds: float) -> str:
    """Seconds as ``mm:ss`` (``h:mm:ss`` past the hour) — for the
    install dialog's elapsed-time counter."""
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


class SkillInstallDialog(ModalScreen[bool]):
    """Modal "Install skill" flow; dismisses with True when something
    was installed (the caller refreshes the skills list), False/None
    otherwise."""

    BINDINGS: ClassVar = [
        Binding("escape", "cancel", "Close", priority=True),
    ]

    DEFAULT_CSS = """
    SkillInstallDialog {
        align: center middle;
    }
    #si-dialog {
        width: 88;
        max-width: 95%;
        height: auto;
        max-height: 90%;
        padding: 0 2 1 2;
        background: $panel;
        border: thick $accent;
    }
    #si-title { text-style: bold; margin-bottom: 1; }
    #si-url { margin-bottom: 1; }
    #si-scope { width: 1fr; margin-bottom: 1; }
    #si-progress { display: none; height: auto; margin-bottom: 1; }
    #si-progress #si-spinner { width: auto; height: 1; margin-right: 1; }
    #si-progress #si-elapsed { width: 1fr; color: $text-muted; }
    #si-message { height: auto; color: $text-muted; margin-bottom: 1; }
    #si-message.si-ok { color: $success; }
    #si-plan-body {
        height: auto;
        max-height: 18;
        overflow-y: auto;
        color: $text;
        margin-bottom: 1;
        border-top: solid $panel-lighten-2;
    }
    #si-replace {
        display: none;
        height: auto;
        margin-bottom: 1;
    }
    /* The single action column in the footer, right-aligned (mirrors
       #mc-btn-col): one blank line between the rows, the primary Install
       at the very bottom. */
    #si-buttons {
        height: auto;
        align-horizontal: right;
    }
    /* Equal-width buttons: an explicit 12-cell width matches the wider
       "Fetch plan" label (10 chars + 2 padding). `1fr` does NOT work
       here — inside the column it resolves against the dialog's width,
       stretching every button across the whole row. */
    #si-buttons Button { min-width: 0; width: 12; }
    #si-buttons #si-close,
    #si-buttons #si-install { margin-top: 1; }
    """

    def __init__(self, project_root: Path) -> None:
        super().__init__()
        self._project_root = project_root
        self._plan: InstallPlan | None = None  # set by the fetch worker
        # Progress-indicator state (see _start_progress/_stop_progress).
        self._elapsed_timer: Timer | None = None
        self._progress_started: float | None = None
        self._progress_label = ""

    def compose(self) -> ComposeResult:
        with Vertical(id="si-dialog"):
            yield Static("Install skill", id="si-title")
            yield Input(
                placeholder="git or https link to a repo, SKILL.md, archive or instructions file",
                id="si-url",
            )
            yield Select(
                SCOPE_OPTIONS, value="project", allow_blank=False, id="si-scope"
            )
            with Horizontal(id="si-progress"):
                yield LoadingIndicator(id="si-spinner")
                yield Static("", id="si-elapsed")
            yield Static("", id="si-message")
            yield Static("", id="si-plan-body")
            yield Checkbox("Replace existing folders", id="si-replace")
            # The single action column (mirrors #mc-btn-col in the model
            # catalog dialog): every button of the dialog lives here,
            # right-aligned, one blank line apart — the primary Install
            # is the bottom-most button, pinned to the dialog's bottom
            # edge (the column is the last child of the auto-height
            # dialog). Order top→down: Fetch plan → Close → Install.
            with Vertical(id="si-buttons"):
                yield Button("Fetch plan", id="si-plan", variant="default")
                yield Button("Close", id="si-close")
                yield Button(
                    "Install", variant="primary", id="si-install", disabled=True
                )

    def action_cancel(self) -> None:
        self._stop_progress()
        self._cleanup_plan()
        self.dismiss(False)

    def _cleanup_plan(self) -> None:
        if self._plan is not None:
            self._plan.cleanup()
            self._plan = None

    # -- progress --------------------------------------------------------------

    def _start_progress(self, label: str) -> None:
        """Show the animated indicator plus the elapsed-time counter while
        a worker (fetch / apply) runs off the event loop."""
        self._progress_label = label
        self._progress_started = time.monotonic()
        self.query_one("#si-progress", Horizontal).display = True
        if self._elapsed_timer is None:
            self._elapsed_timer = self.set_interval(1.0, self._tick_elapsed)
        else:
            self._elapsed_timer.reset()
        self._render_elapsed()

    def _stop_progress(self) -> None:
        self._progress_started = None
        self._progress_label = ""
        if self._elapsed_timer is not None:
            self._elapsed_timer.stop()
            self._elapsed_timer = None
        if self.is_mounted:
            self.query_one("#si-progress", Horizontal).display = False

    def _tick_elapsed(self) -> None:
        self._render_elapsed()

    def _render_elapsed(self) -> None:
        if not self.is_mounted or self._progress_started is None:
            return
        elapsed = time.monotonic() - self._progress_started
        self.query_one("#si-elapsed", Static).update(
            f"{self._progress_label}: {format_elapsed(elapsed)}"
        )

    # -- plan ------------------------------------------------------------------

    @on(Button.Pressed, "#si-plan")
    def _plan_pressed(self) -> None:
        url = self.query_one("#si-url", Input).value.strip()
        message = self.query_one("#si-message", Static)
        body = self.query_one("#si-plan-body", Static)
        if not url:
            message.update("Pass a link (or a local git repository path) first.")
            return
        scope = self.query_one("#si-scope", Select).value
        self._cleanup_plan()
        message.update("Fetching and scanning the source…")
        body.update("")
        self._start_progress("Fetching")
        self.run_worker(
            self._build_plan_worker(str(url), str(scope)),
            exclusive=True,
            group="si-plan",
        )

    async def _build_plan_worker(self, url: str, scope: str) -> None:
        try:
            plan = await asyncio.to_thread(build_plan, url, self._project_root, scope)
        except AgentNeeded:
            self._plan = None
            self._show_message(AGENT_INSTALL_HINT, error=False)
            return
        except SkillInstallError as e:
            self._plan = None
            self._show_message(str(e), error=True)
            return
        except Exception as e:  # noqa: BLE001 — the dialog must not die
            self._plan = None  # (principle 717651f7)
            self._show_message(f"unexpected failure: {e}", error=True)
            return
        if not self.is_mounted:
            plan.cleanup()
            return
        self._plan = plan
        self._show_plan()

    def _show_message(self, text: str, *, error: bool) -> None:
        self._stop_progress()
        static = self.query_one("#si-message", Static)
        static.update(literal(text))
        static.set_class(not error, "si-ok")
        self.query_one("#si-plan-body", Static).update("")
        self.query_one("#si-replace", Checkbox).display = False
        self.query_one("#si-install", Button).disabled = True

    def _show_plan(self) -> None:
        self._stop_progress()
        assert self._plan is not None
        message = self.query_one("#si-message", Static)
        conflicts = self._plan.conflicts
        if conflicts:
            message.update(
                literal(
                    "Existing folder(s) will be REPLACED: "
                    + ", ".join(sorted(conflicts))
                    + " — tick the replacement checkbox to proceed."
                )
            )
            message.set_class(False, "si-ok")
            replace_box = self.query_one("#si-replace", Checkbox)
            replace_box.display = True
            replace_box.value = False
        else:
            message.update("Plan ready — review it and press Install.")
            message.set_class(True, "si-ok")
            self.query_one("#si-replace", Checkbox).display = False
        self.query_one("#si-plan-body", Static).update(literal(format_plan(self._plan)))
        self.query_one("#si-install", Button).disabled = False

    @on(Checkbox.Changed, "#si-replace")
    def _replace_changed(self, event: Checkbox.Changed) -> None:
        # The Install button requires: a plan, and NO conflict without
        # the explicit replace consent.
        if self._plan is None:
            return
        button = self.query_one("#si-install", Button)
        button.disabled = bool(self._plan.conflicts) and not event.value

    # -- install ---------------------------------------------------------------

    @on(Button.Pressed, "#si-install")
    def _install_pressed(self) -> None:
        if self._plan is None:
            return
        replace = self.query_one("#si-replace", Checkbox).value
        if self._plan.conflicts and not replace:
            self._show_message(
                "Existing skill folders must be explicitly confirmed for replacement.",
                error=True,
            )
            return
        self.query_one("#si-install", Button).disabled = True
        self.query_one("#si-plan", Button).disabled = True
        self._show_message("Installing…", error=False)
        self._start_progress("Installing")
        self.run_worker(self._apply_worker(replace), exclusive=True, group="si-apply")

    async def _apply_worker(self, replace: bool) -> None:
        assert self._plan is not None
        try:
            installed = await asyncio.to_thread(apply_plan, self._plan, replace=replace)
        except SkillInstallError as e:
            self._show_message(str(e), error=True)
            self.query_one("#si-plan", Button).disabled = False
            return
        except Exception as e:  # noqa: BLE001 — principle 717651f7
            self._show_message(f"unexpected failure: {e}", error=True)
            self.query_one("#si-plan", Button).disabled = False
            return
        finally:
            self._cleanup_plan()
        if not self.is_mounted:
            return
        names = ", ".join(a.name for a in installed)
        self._show_message(
            f"Installed: {names} — the skill(s) stay DISABLED until you "
            "enable them per role in the Skills tab.",
            error=False,
        )
        self.query_one("#si-install", Button).disabled = True
        self.dismiss(True)

    @on(Button.Pressed, "#si-close")
    def _close_pressed(self) -> None:
        self.action_cancel()
