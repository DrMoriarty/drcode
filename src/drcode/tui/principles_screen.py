"""User-facing architecture-principles UI: the full-screen registry.

``PrinciplesScreen`` — modeled on the GoalScreen (``tui.goal_screen``),
a 50/50 vertical split. LEFT: the flat list of ALL principles — every
status, deprecated included (the sidebar shows only the ones in force;
the registry screen is where the retired record stays readable). RIGHT:
the selected principle rendered AND edited in one panel — the id/title/
status line, the body TextArea and the status buttons (accept /
under review / deprecated / restore-to-proposed). There is deliberately
NO delete: retiring a principle is the deprecated status.

Every mutation goes through ``TaskManager.principles`` (the stage-1
store) and is logged as a service event into the VIEWED task's chat —
the goal-tools pattern (``agent_tools`` logs every agent-made goal
change, the UI mirrors it for the user's own edits): nothing the user
does to the shared registry stays silent.

Never fatal: the store tolerates a missing/corrupted principle file
(a corrupted one is parked as ``.json.bak``), and every read here
re-checks membership — a principle deleted from disk mid-session
degrades to a cleared panel + a toast, never a crash.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Label, ListView, Static, TextArea

from ..models import Principle, PrincipleStatus
from ..principles import PrincipleStore
from ._markup_safe import literal
from .sidebar import TaskItem

if TYPE_CHECKING:
    from .app import DrCodeApp

# The status buttons of the detail panel, top to bottom: promote to
# force, mark as being reconsidered, retire, and the undo that drops a
# principle back to the proposed draft state. Save (the primary action)
# is composed separately, BELOW them — the bottom-most button.
_STATUS_BUTTONS: list[tuple[str, str, PrincipleStatus]] = [
    ("principles-status-accept", "Accept", PrincipleStatus.ACCEPTED),
    ("principles-status-review", "Under review", PrincipleStatus.UNDER_REVIEW),
    ("principles-status-deprecate", "Deprecated", PrincipleStatus.DEPRECATED),
]

_RESTORE_BUTTON_ID = "principles-status-restore"

_STATUS_COLORS: dict[PrincipleStatus, str] = {
    PrincipleStatus.PROPOSED: "dim",
    PrincipleStatus.ACCEPTED: "green",
    PrincipleStatus.UNDER_REVIEW: "yellow",
    PrincipleStatus.DEPRECATED: "dim",
}


def _status_label(status: PrincipleStatus) -> str:
    """The colored status tag of a list row / the panel's status line."""
    color = _STATUS_COLORS[status]
    return f"[{color}]{status.value}[/]"


def _principle_full_title(principle: Principle) -> str:
    """Whitespace-normalized FULL title — no 40-char cap. The screen is
    a wide layout, not an agent-facing listing: the title is limited by
    the available width only (`title_display` keeps its cap for the
    compact listings)."""
    return " ".join(principle.title.split())


def _principle_row(principle: Principle) -> TaskItem:
    """Composed list row "§ <title>  <status>": the title label takes
    ALL the row width except the status label (width auto) and is
    ellipsized by the layout (`text-overflow: ellipsis`) only when it
    genuinely doesn't fit — never pre-truncated in Python."""
    if principle.status is PrincipleStatus.ACCEPTED:
        marker = "[green]§[/]"
    elif principle.status is PrincipleStatus.UNDER_REVIEW:
        marker = "[yellow]§[/]"
    else:
        marker = "[dim]§[/]"
    row = Horizontal(
        Label(
            f"{marker} {literal(_principle_full_title(principle))}",
            classes="principles-row-title",
        ),
        Label(f"  {_status_label(principle.status)}", classes="principles-row-status"),
    )
    return TaskItem("", None, principle_id=principle.id, content=row)


class PrinciplesScreen(ModalScreen[None]):
    """The full-screen principles registry (opened from the sidebar's
    PRINCIPLES section or Ctrl+P): the flat list of every principle on
    the left, the view+edit panel with the status buttons on the right.
    Moving the cursor re-renders the panel; a click/Enter on a row loads
    it into the panel and focuses the body. Save is enabled only while
    the body text differs from the loaded principle; a status button is
    disabled while the principle already carries that status ("Вернуть"
    — back to proposed — while it is already proposed). Esc closes
    without saving. Local bindings shadow the app's globals (the
    merge-screen pattern): enter edit · tab list↔body · esc close."""

    BINDINGS: ClassVar = [
        Binding("escape", "close", "Close", priority=True),
        # Priority: must win over ListView's own Enter (= Selected), so
        # the key loads the row into the panel while a click stays on the
        # Selected handler. When the focus sits in the body TextArea the
        # action replicates the newline insertion the key would have
        # performed there.
        Binding("enter", "list_enter", "Edit", priority=True, show=False),
        Binding("tab", "next_field", "Next field", priority=True, show=False),
        Binding(
            "shift+tab", "previous_field", "Previous field", priority=True, show=False
        ),
    ]

    DEFAULT_CSS = """
    PrinciplesScreen {
        align: center middle;
    }
    #principles-screen-dialog {
        width: 98%;
        max-width: 200;
        height: 98%;
        padding: 0 1 1 1;
        background: $panel;
        border: thick $accent;
    }
    #principles-screen-top {
        height: auto;
        padding: 0 1;
    }
    #principles-screen-top-label {
        width: 1fr;
        height: 1;
        color: $text;
        text-style: bold;
    }
    #principles-screen-body {
        height: 1fr;
    }
    #principles-list-pane {
        width: 1fr;
        height: 1fr;
    }
    #principles-detail-pane {
        width: 1fr;
        height: 1fr;
        padding: 0 1 0 1;
    }
    #principles-list {
        height: 1fr;
        background: $surface;
    }
    #principles-list > ListItem { padding: 0 1; }
    #principles-list ListItem Label { width: 1fr; }
    #principles-list ListItem Horizontal { width: 1fr; height: auto; }
    #principles-list ListItem Label.principles-row-status { width: auto; }
    .principles-row-title {
        height: auto;
        text-wrap: nowrap;
        text-overflow: ellipsis;
    }
    #principles-detail-title {
        height: auto;
        text-style: bold;
        text-wrap: nowrap;
        text-overflow: ellipsis;
        margin-bottom: 1;
    }
    #principles-detail-status {
        height: auto;
        color: $text-muted;
        margin-bottom: 1;
    }
    #principles-detail-body-label {
        height: auto;
        color: $text-muted;
    }
    #principles-detail-body {
        height: 1fr;
        min-height: 4;
        border: solid $primary;
    }
    /* Docked to the pane's bottom edge: stays visible on a small
    terminal while the TextArea above squeezes (the goal-detail-save
    pattern). The actions form a vertical column aligned to the pane's
    right edge (the #mc-btn-col pattern): the four status buttons on
    top, the primary Save at the very bottom, one blank line between
    the buttons. The per-button margin-top doubles as the column's gap
    to the TextArea above, so the container itself needs none. */
    #principles-detail-buttons {
        dock: bottom;
        height: auto;
        align-horizontal: right;
    }
    #principles-detail-buttons Button {
        width: auto;
        margin-top: 1;
    }
    #principles-screen-footer {
        dock: bottom;
        height: auto;
        padding: 0 1;
        color: $text-muted;
    }
    """

    def __init__(self, focus_principle_id: str | None = None) -> None:
        super().__init__()
        # The principle a refresh must put the cursor back onto (the
        # ListView index is position-based, a rebuild would drop it).
        self._focus_principle_id = focus_principle_id
        # The principle currently loaded into the right panel and the
        # body text it was loaded with — the dirty baseline of the Save
        # button. A re-load of the SAME principle is a no-op, so unsaved
        # edits survive the cursor-restore round-trips of a rebuild.
        self._panel_id: str | None = None
        self._panel_original: str | None = None

    # -- helpers ------------------------------------------------------------

    def _app(self) -> DrCodeApp:
        from .app import DrCodeApp  # lazy: widget→app edge, avoids a cycle

        app = self.app
        assert isinstance(app, DrCodeApp)
        return app

    def _store(self) -> PrincipleStore:
        return self._app().manager.principles

    def _panel_principle(self) -> Principle | None:
        """The principle loaded into the panel, re-read from the store —
        None when nothing is loaded or it vanished from the registry
        (a hand-deleted file mid-session)."""
        pid = self._panel_id
        store = self._store()
        if pid is None or pid not in store:
            return None
        return store.get(pid)

    def _log_mutation(self, text: str) -> None:
        """Every registry mutation from this screen lands in the VIEWED
        task's chat as a service event (the goal-tools pattern: agent
        made changes are never silent, neither are the user's own). No
        viewed task — nothing to annotate, the mutation still applies."""
        app = self._app()
        task = app.viewed
        if task is not None:
            app._show_event(task, text, kind="principles")

    # -- composition / rendering ----------------------------------------------

    def compose(self) -> ComposeResult:
        with Vertical(id="principles-screen-dialog"):
            with Horizontal(id="principles-screen-top"):
                yield Static("", id="principles-screen-top-label", markup=False)
            with Horizontal(id="principles-screen-body"):
                with Vertical(id="principles-list-pane"):
                    yield ListView(id="principles-list")
                with Vertical(id="principles-detail-pane"):
                    yield Static("", id="principles-detail-title")
                    yield Static("", id="principles-detail-status")
                    yield Static(
                        "body — the full principle text (markdown): the rule, "
                        "its rationale, the exceptions",
                        id="principles-detail-body-label",
                    )
                    yield TextArea("", id="principles-detail-body")
                    with Vertical(id="principles-detail-buttons"):
                        for button_id, label, _status in _STATUS_BUTTONS:
                            yield Button(label, id=button_id)
                        yield Button("Вернуть", id=_RESTORE_BUTTON_ID)
                        yield Button(
                            "Save",
                            variant="primary",
                            id="principles-detail-save",
                            disabled=True,
                            tooltip="enabled while the text differs from the "
                            "loaded principle",
                        )
            yield Static(
                "enter = edit in panel · tab list↔body · "
                "no delete — deprecate instead · esc close",
                id="principles-screen-footer",
            )

    def on_mount(self) -> None:
        # The first render waits one layout round: ListView appends that
        # run inside on_mount are dropped (the goal-screen pattern — the
        # list itself is still mounting).
        self.call_after_refresh(self._first_render)

    def _first_render(self) -> None:
        if not self.is_mounted:
            return
        self._rebuild()
        self.query_one("#principles-list", ListView).focus()

    def _update_top(self) -> None:
        store = self._store()
        principles = list(store.principles.values())
        by_status: dict[str, int] = {}
        for p in principles:
            by_status[p.status.value] = by_status.get(p.status.value, 0) + 1
        parts = [
            f"{count} {name}"
            for name, count in (
                ("accepted", by_status.get("accepted", 0)),
                ("under review", by_status.get("under_review", 0)),
                ("proposed", by_status.get("proposed", 0)),
                ("deprecated", by_status.get("deprecated", 0)),
            )
            if count
        ]
        self.query_one("#principles-screen-top-label", Static).update(
            f"architecture principles — {len(principles)} total"
            + (f" ({', '.join(parts)})" if parts else "")
        )

    def _rebuild(self) -> None:
        """Re-render the list, keeping the cursor on its principle.

        The actual re-render runs in an exclusive worker: ListView's
        clear()/extend() settle asynchronously (the goal-screen
        pattern) — restoring the cursor synchronously would scan the
        doomed pre-clear children."""
        if not self.is_mounted:
            return
        self.run_worker(
            self._rebuild_worker(), exclusive=True, group="principles-rebuild"
        )

    async def _rebuild_worker(self) -> None:
        listing = self.query_one("#principles-list", ListView)
        cursor_id = self._cursor_principle_id() or self._focus_principle_id
        # Compute every row BEFORE clearing (the goal-screen pattern:
        # clear() yields to the event loop).
        rows = self._store().listing(include_deprecated=True)
        items = [_principle_row(p) for p in rows]
        async with self.batch():
            removed = listing.clear()
            mounted = listing.extend(items)
        await removed
        await mounted

        def restore(match) -> bool:
            for index, child in enumerate(listing.children):
                if isinstance(child, TaskItem) and match(child):
                    listing.index = index
                    return True
            return False

        if not (
            (cursor_id and restore(lambda c: c.principle_id == cursor_id))
            or (
                self._focus_principle_id
                and restore(lambda c: c.principle_id == self._focus_principle_id)
            )
        ):
            restore(lambda _c: True)
        if listing.index is None and listing.children:
            listing.index = 0
        self._focus_principle_id = cursor_id
        self._update_top()

    def _refresh_all(self) -> None:
        self._app().refresh_sidebar()
        self._rebuild()

    # -- events -----------------------------------------------------------------

    def _cursor_principle_id(self) -> str | None:
        item = self.query_one("#principles-list", ListView).highlighted_child
        if isinstance(item, TaskItem):
            return item.principle_id
        return None

    @on(ListView.Highlighted, "#principles-list")
    def _list_highlighted(self, event: ListView.Highlighted) -> None:
        """Cursor movement over the list re-renders the right panel with
        the principle under the cursor — the content can be read just by
        moving."""
        item = event.item
        if isinstance(item, TaskItem) and item.principle_id:
            self._load_panel(item.principle_id)

    @on(ListView.Selected, "#principles-list")
    def _list_selected(self, event: ListView.Selected) -> None:
        """A CLICK on a row (Enter is intercepted by the screen's
        priority ``enter`` binding): load the principle into the panel
        and focus the body."""
        item = event.item
        if isinstance(item, TaskItem) and item.principle_id:
            event.stop()
            self._load_panel(item.principle_id)
            self.query_one("#principles-detail-body", TextArea).focus()

    def action_list_enter(self) -> None:
        """Enter (the priority binding): with the focus on the list —
        load the highlighted principle into the panel and focus the
        body; with the focus in the body TextArea — insert the newline
        the key would have performed. A no-op for any other focused
        widget, so a focused button keeps its own Enter."""
        listing = self.query_one("#principles-list", ListView)
        if self.focused is not listing:
            if isinstance(self.focused, TextArea):
                self.focused.insert("\n")
            return
        item = listing.highlighted_child
        if isinstance(item, TaskItem) and item.principle_id:
            self._load_panel(item.principle_id)
            self.query_one("#principles-detail-body", TextArea).focus()

    # -- the right detail panel ---------------------------------------------------

    def _load_panel(self, principle_id: str) -> None:
        """Render `principle_id` into the right panel: the id/title line,
        the status line and the body. A re-load of the principle ALREADY
        showing is a no-op — the cursor-restore round-trips of a rebuild
        must not clobber the unsaved edits of the principle in the
        panel."""
        if principle_id == self._panel_id:
            return
        self._panel_id = principle_id
        principle = self._panel_principle()
        title = self.query_one("#principles-detail-title", Static)
        status = self.query_one("#principles-detail-status", Static)
        body = self.query_one("#principles-detail-body", TextArea)
        if principle is None:
            self._panel_original = None
            title.update("")
            status.update("")
            body.load_text("")
        else:
            self._panel_original = principle.body
            title.update(
                f"#{principle.id} — {literal(_principle_full_title(principle))}"
            )
            status.update(
                f"status: {_status_label(principle.status)} · "
                f"created {principle.created_at:%Y-%m-%d} · "
                f"updated {principle.updated_at:%Y-%m-%d}"
            )
            body.load_text(principle.body)
        self._update_buttons_enabled()
        self._update_save_enabled()

    def _sync_panel_state(self) -> None:
        """Re-read the panel principle's NON-text state (status line,
        button enablement) after a mutation — the body TextArea is left
        alone, so unsaved edits survive a status move."""
        principle = self._panel_principle()
        status = self.query_one("#principles-detail-status", Static)
        if principle is None:
            status.update("")
        else:
            status.update(
                f"status: {_status_label(principle.status)} · "
                f"created {principle.created_at:%Y-%m-%d} · "
                f"updated {principle.updated_at:%Y-%m-%d}"
            )
        self._update_buttons_enabled()

    def _update_buttons_enabled(self) -> None:
        if not self.is_mounted or not self.query("#principles-detail-save"):
            return
        principle = self._panel_principle()
        disabled = principle is None
        for button_id, _label, status in _STATUS_BUTTONS:
            self.query_one(f"#{button_id}", Button).disabled = (
                disabled or principle.status is status
            )
        self.query_one(f"#{_RESTORE_BUTTON_ID}", Button).disabled = (
            disabled or principle.status is PrincipleStatus.PROPOSED
        )

    def _panel_dirty(self) -> bool:
        """True while the panel body differs from the loaded baseline —
        ANY difference counts (the goal-screen rule)."""
        if self._panel_id is None or self._panel_original is None:
            return False
        return self.query_one("#principles-detail-body", TextArea).text != (
            self._panel_original
        )

    def _update_save_enabled(self) -> None:
        if not self.is_mounted or not self.query("#principles-detail-save"):
            return
        self.query_one(
            "#principles-detail-save", Button
        ).disabled = not self._panel_dirty()

    @on(TextArea.Changed, "#principles-detail-body")
    def _body_changed(self, event: TextArea.Changed) -> None:
        self._update_save_enabled()

    @on(Button.Pressed, "#principles-detail-save")
    def _save_pressed(self) -> None:
        self._save_body()

    def _save_body(self) -> None:
        """Persist the panel body through the store (the only save path
        — Esc closes without saving; the button is disabled while the
        text equals the loaded baseline)."""
        principle = self._panel_principle()
        if principle is None or not self._panel_dirty():
            return
        body = self.query_one("#principles-detail-body", TextArea).text
        try:
            self._store().update(principle.id, body=body)
        except (KeyError, ValueError) as e:
            self.notify(str(e), title="Principles", severity="error", timeout=6)
            return
        self._panel_original = body
        self._log_mutation(
            f"принцип «{principle.title_display}» ({principle.id}): текст обновлён"
        )
        self._update_save_enabled()
        self._refresh_all()

    # -- status buttons ----------------------------------------------------------

    @on(Button.Pressed, "#principles-status-accept")
    def _accept_pressed(self) -> None:
        self._apply_status(PrincipleStatus.ACCEPTED)

    @on(Button.Pressed, "#principles-status-review")
    def _review_pressed(self) -> None:
        self._apply_status(PrincipleStatus.UNDER_REVIEW)

    @on(Button.Pressed, "#principles-status-deprecate")
    def _deprecate_pressed(self) -> None:
        self._apply_status(PrincipleStatus.DEPRECATED)

    @on(Button.Pressed, "#principles-status-restore")
    def _restore_pressed(self) -> None:
        self._apply_status(PrincipleStatus.PROPOSED)

    def _apply_status(self, status: PrincipleStatus) -> None:
        """Move the panel principle to `status` through the store's
        volatile mutation (the tracked file is untouched — the sidecar
        carries the lifecycle state) and log the service event. There is
        deliberately NO delete anywhere: retiring a principle is the
        deprecated status."""
        principle = self._panel_principle()
        if principle is None:
            self.notify(
                "The principle is no longer in the registry",
                title="Principles",
                severity="warning",
                timeout=6,
            )
            self._refresh_all()
            return
        moved = self._store().update_status(principle.id, status)
        self._log_mutation(
            f"принцип «{moved.title_display}» ({moved.id}): статус → {status.value}"
        )
        self._sync_panel_state()
        self._refresh_all()

    # -- actions -------------------------------------------------------------------

    def action_close(self) -> None:
        self.dismiss(None)

    def _focus_cycle(self, step: int) -> None:
        """Tab/Shift+Tab: the focus ring list → body → list (a focused
        widget outside the ring lands back on the list)."""
        ring = [
            self.query_one("#principles-list", ListView),
            self.query_one("#principles-detail-body", TextArea),
        ]
        try:
            index = ring.index(self.focused)
        except ValueError:
            index = 0
        ring[(index + step) % len(ring)].focus()

    def action_next_field(self) -> None:
        self._focus_cycle(1)

    def action_previous_field(self) -> None:
        self._focus_cycle(-1)
