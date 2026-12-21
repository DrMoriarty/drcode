"""Branch-switch dialog — the click target of the sidebar's project
label (`~/pr/drcode:main`).

Lists the repository's local branches (the same source the task-settings
start-branch picker uses — ``TaskEnvironment.local_branches``, loaded off
the event loop), marks the current one and switches on command (`git
switch`; creating a new branch is `git switch -c` with a user-typed
name). Switching happens ONLY behind the pre-flight guard
(``drcode.task_env.branch_guard.blocking_switch_reason``): a dirty main
checkout or a mid-work task without worktree isolation BLOCKS the switch
with an explicit notice — inline in the dialog and as a toast — never a
silent refusal. Esc/Cancel dismisses without touching anything.

Task branches (`drcode/<id>`) are not offered and refused when typed:
they belong to task worktrees (checking one out in the main checkout is
how a task's branch gets mangled) — the isolation contract keeps them
out of the user's checkout.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, ClassVar

from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Input, RadioButton, RadioSet, Static

from ..task_env import TaskEnvironment
from ..task_env.branch_guard import blocking_switch_reason

if TYPE_CHECKING:
    from .app import DrCodeApp

# The task-worktree branch prefix (branch per isolated task) — never
# offered for a checkout switch, never created from this dialog.
_TASK_BRANCH_PREFIX = "drcode/"


class BranchSwitchDialog(ModalScreen[str | None]):
    """Modal: pick a local branch (current one preselected) or type a
    new name to create; Switch/Create run the guard first and `git
    switch` second. Esc — close without changing anything. The dialog
    dismisses with the switched-to branch name, or None on cancel."""

    BINDINGS: ClassVar = [
        Binding("escape", "cancel", "Close", priority=True),
    ]

    DEFAULT_CSS = """
    BranchSwitchDialog {
        align: center middle;
    }
    #bs-dialog {
        width: 60;
        max-width: 95%;
        height: auto;
        max-height: 90%;
        padding: 1 2;
        background: $panel;
        border: thick $accent;
        overflow-y: auto;
    }
    #bs-title { color: $text; text-style: bold; margin-bottom: 1; }
    #bs-current { color: $text-muted; margin-bottom: 1; }
    .bs-label {
        width: auto;
        margin-top: 1;
        color: $text-muted;
        text-style: bold;
    }
    #bs-branches {
        max-height: 14;
        overflow-y: auto;
        border: none;
        padding: 0;
        background: transparent;
    }
    #bs-new-row {
        height: auto;
        margin-top: 1;
    }
    #bs-new-input { width: 1fr; }
    #bs-status {
        height: auto;
        min-height: 1;
        margin-top: 1;
        color: $text-muted;
    }
    #bs-status.error { color: $error; }
    #bs-status.ok { color: $success; }
    #bs-buttons {
        dock: bottom;
        height: auto;
        margin-top: 1;
        background: $panel;
    }
    #bs-hint {
        width: 100%;
        content-align: right middle;
        color: $text-disabled;
    }
    #bs-btn-row {
        height: auto;
        align-horizontal: right;
    }
    #bs-btn-row Button { margin-left: 1; }
    """

    def __init__(self) -> None:
        super().__init__()
        self._branches: list[str] = []
        self._current: str | None = None

    def compose(self) -> ComposeResult:
        with Vertical(id="bs-dialog"):
            yield Static("Switch branch", id="bs-title")
            yield Static("Loading…", id="bs-current")
            yield Static("Local branches", classes="bs-label")
            yield RadioSet(id="bs-branches")
            yield Static("New branch", classes="bs-label")
            with Horizontal(id="bs-new-row"):
                yield Input(
                    placeholder="new branch name (git switch -c)",
                    id="bs-new-input",
                )
                yield Button("Create & switch", id="bs-create")
            yield Static("", id="bs-status")
            with Vertical(id="bs-buttons"):
                yield Static("esc — close without switching", id="bs-hint")
                with Horizontal(id="bs-btn-row"):
                    yield Button("Cancel", id="bs-cancel")
                    yield Button("Switch", variant="primary", id="bs-switch")

    def on_mount(self) -> None:
        self.query_one("#bs-new-input", Input).focus()
        self.run_worker(self._load(), exclusive=True, group="bs-load")

    def action_cancel(self) -> None:
        self.dismiss(None)

    def _drcode_app(self) -> DrCodeApp:
        from .app import DrCodeApp

        app = self.app
        assert isinstance(app, DrCodeApp)
        return app

    # -- branch list ----------------------------------------------------------

    async def _load(self) -> None:
        """Fetch the local branches and the current one (off the event
        loop) and fill the picker; without git the dialog stays empty —
        it is only reachable from a repo in the first place."""
        app = self._drcode_app()
        env: TaskEnvironment = app.task_env
        try:
            if env.available:
                self._branches, self._current = await asyncio.to_thread(
                    self._collect_branches, env
                )
        except Exception:  # noqa: BLE001 — a broken git must not kill the dialog
            self._branches, self._current = [], None
        if not self.is_mounted:  # dismissed while git ran
            return
        self.query_one("#bs-current", Static).update(
            f"Current: {self._current or 'detached HEAD / unknown'}"
        )
        radio_set = self.query_one("#bs-branches", RadioSet)
        if self._branches:
            radio_set.mount(*(RadioButton(name) for name in self._branches))
            # Preselect the current branch AFTER the mount: the pressed
            # state is what the Switch button reads.
            for button in radio_set.query(RadioButton):
                if str(button.label) == self._current:
                    button.value = True
        else:
            self._set_status("No local branches found.", error=True)

    @staticmethod
    def _collect_branches(env: TaskEnvironment) -> tuple[list[str], str | None]:
        """Both git reads in one thread hop: the branch list with the
        task-worktree branches (`drcode/<id>`) filtered out — they are
        owned by task worktrees, not by the user's checkout."""
        branches = [
            b for b in env.local_branches() if not b.startswith(_TASK_BRANCH_PREFIX)
        ]
        return branches, env.current_branch()

    # -- switching ------------------------------------------------------------

    @on(Button.Pressed, "#bs-cancel")
    def _cancel_clicked(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed, "#bs-switch")
    def _switch_clicked(self) -> None:
        radio_set = self.query_one("#bs-branches", RadioSet)
        pressed = radio_set.pressed_button
        if pressed is None:
            self._set_status("Pick a branch first.", error=True)
            return
        self.run_worker(
            self._do_switch(str(pressed.label), create=False),
            exclusive=True,
            group="bs-switch",
        )

    @on(Button.Pressed, "#bs-create")
    def _create_clicked(self) -> None:
        name = self.query_one("#bs-new-input", Input).value.strip()
        if not name:
            self._set_status("Type the new branch name first.", error=True)
            return
        if name.startswith(_TASK_BRANCH_PREFIX):
            self._set_status(
                f"Names under {_TASK_BRANCH_PREFIX}… are reserved for "
                "task worktree branches.",
                error=True,
            )
            return
        if name in self._branches:
            self._set_status(
                f"Branch {name} already exists — pick it in the list.",
                error=True,
            )
            return
        self.run_worker(
            self._do_switch(name, create=True), exclusive=True, group="bs-switch"
        )

    async def _do_switch(self, branch: str, create: bool) -> None:
        """Guard, then switch — both off the event loop; a block shows
        inline AND as a toast (never a silent refusal), a failed `git
        switch` surfaces git's own output."""
        app = self._drcode_app()
        env: TaskEnvironment = app.task_env
        reason = await asyncio.to_thread(blocking_switch_reason, env, app.manager)
        if reason is not None:
            self._set_status(reason, error=True)
            app.notify(reason, title="Branch switch blocked", severity="warning")
            return
        ok, out = await asyncio.to_thread(env.switch_branch, branch, create)
        if not self.is_mounted:
            return
        if not ok:
            verb = "create" if create else "switch to"
            detail = f"git refused to {verb} {branch}:\n{out}"
            self._set_status(detail, error=True)
            app.notify(detail, title="Branch switch failed", severity="error")
            return
        verb = "Created and switched to" if create else "Switched to"
        app.notify(f"{verb} {branch}", title="Branch", timeout=4)
        self.dismiss(branch)

    def _set_status(self, text: str, error: bool = False) -> None:
        status = self.query_one("#bs-status", Static)
        status.remove_class("ok", "error")
        status.add_class("error" if error else "ok")
        status.update(text)
