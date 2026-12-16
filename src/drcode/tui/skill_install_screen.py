"""The skill-install session screen (stage 4) — the TUI shell of the
agent-driven skill installation (docs/skill-install-session.md).

A modal screen driving ONE :class:`drcode.skill_session.SkillInstallSession`:

1. the user enters the instruction URL and picks the scope
   (project/global), presses "Start";
2. the session's agent dialog streams into the feed (agent replies, tool
   calls, proposals, service lines);
3. every ``propose_action`` parks the session on the confirmation panel:
   the FULL proposal text (command/URL/plan — never truncated), an
   optional separate "allow network" checkbox for ``run_command``, and the
   "Разрешить"/"Отклонить" buttons with the FOCUS ON "Отклонить" by
   default (the safe choice is one keystroke away);
4. "Остановить" (and closing the screen) cancels the session and removes
   the sandbox directory; a successful installation dismisses with True so
   the caller re-scans the skills list.

The installed skill stays DISABLED for every role — enabling is the Skills
tab's job; this screen never touches ``skills_enabled``.

Entry: the Skills tab of the Agent-runtime dialog ("Install with agent…")
— deliberately NOT the Settings palette (principle 0368257c). Feed texts
pass one-way secret redaction (:func:`drcode.redact.redact_text`) before
they are shown; the session itself keeps no disk log.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

from rich.segment import Segment
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.selection import Selection
from textual.strip import Strip
from textual.widgets import Button, Checkbox, Input, RichLog, Select, Static

from ..redact import redact_text
from ..skill_session import Decision, SkillInstallSession
from ._markup_safe import literal

if TYPE_CHECKING:
    from textual.worker import Worker

    from ..config import Config
    from ..skill_session import Proposal

SCOPE_OPTIONS = [
    ("Project (.drcode/skills)", "project"),
    ("Global (user skills catalog)", "global"),
]


class SelectableRichLog(RichLog):
    """A RichLog whose text can be selected with the mouse and copied
    (copy-on-select, like everywhere else in the TUI).

    Stock RichLog renders outside textual's Visual pipeline: its strips
    carry no per-cell ``offset`` meta (the compositor cannot map a mouse
    position to a content coordinate) and it never overrides
    ``get_selection`` (so ``Screen.get_selected_text`` extracts nothing).
    Both gaps are filled here, mirroring textual's own ``Log`` widget:
    ``render_line`` stamps the offsets and paints the selection style,
    ``get_selection`` extracts from the stored lines.
    """

    def render_line(self, y: int) -> Strip:
        strip = super().render_line(y)
        scroll_x, scroll_y = self.scroll_offset
        line_no = scroll_y + y
        selection = self.text_selection
        if selection is not None:
            span = selection.get_span(line_no)
            if span is not None:
                strip = self._stylize_span(strip, span, scroll_x)
        return strip.apply_offsets(scroll_x, line_no)

    def _stylize_span(
        self, strip: Strip, span: tuple[int, int], scroll_x: int
    ) -> Strip:
        """Paint the selection style over the selected cell span of one
        (already cropped) strip; span coordinates are content-space."""
        start, end = span
        start = max(0, start - scroll_x)
        end = strip.cell_length if end == -1 else min(end - scroll_x, strip.cell_length)
        if end <= start:
            return strip
        style = self.screen.get_component_rich_style("screen--selection")
        segments: list[Segment] = []
        if start > 0:
            segments.extend(strip.crop(0, start))
        # post_style is concatenated LAST and therefore wins over the
        # segments' own colors (style + segment.style would silently drop
        # the selection style on segments with explicit theme colors).
        segments.extend(Segment.apply_style(strip.crop(start, end), post_style=style))
        if end < strip.cell_length:
            segments.extend(strip.crop(end))
        return Strip(segments, strip.cell_length)

    def get_selection(self, selection: Selection) -> tuple[str, str] | None:
        text = "\n".join(strip.text.rstrip() for strip in self.lines)
        return selection.extract(text), "\n"


class SkillInstallScreen(ModalScreen[bool]):
    """Modal agent-driven "Install skill with agent" session; dismisses
    with True when something was installed (the caller re-scans skills),
    False/None otherwise."""

    BINDINGS: ClassVar = [
        Binding("escape", "cancel", "Close", priority=True),
    ]

    DEFAULT_CSS = """
    SkillInstallScreen {
        align: center middle;
    }
    #sis-dialog {
        width: 96;
        max-width: 97%;
        height: 98%;
        padding: 0 2 1 2;
        background: $panel;
        border: thick $accent;
    }
    #sis-title { text-style: bold; margin-bottom: 1; }
    #sis-setup { height: auto; margin-bottom: 1; }
    #sis-url { width: 1fr; margin-right: 1; }
    #sis-scope { width: 34; margin-right: 1; }
    #sis-feed {
        height: 1fr;
        min-height: 4;
        border: solid $panel-lighten-2;
        margin-bottom: 1;
    }
    #sis-feed.sis-dimmed { display: none; }
    #sis-confirm {
        display: none;
        height: auto;
        max-height: 40%;
        border: thick $warning;
        padding: 0 1;
        margin-bottom: 1;
    }
    #sis-confirm-title { text-style: bold; }
    #sis-confirm-scroll { height: auto; max-height: 8; margin-bottom: 1; }
    #sis-network { display: none; height: auto; margin-bottom: 1; }
    /* The unified action-button standard (the #mc-btn-col pattern from
    model_setup_app.py): every action group is a VERTICAL column pushed
    to the right edge, one blank row between the stacked buttons, the
    group's main button at the BOTTOM. An explicit 16-cell width (the
    Button default min-width) keeps the stacked buttons equal-width —
    all labels here fit it. */
    .sis-btn-col { width: auto; height: auto; }
    .sis-btn-col Button { min-width: 0; width: 16; }
    #sis-confirm-buttons { height: auto; align-horizontal: right; margin-bottom: 1; }
    #sis-confirm-buttons #sis-allow { margin-top: 1; }
    #sis-footer { height: auto; }
    #sis-footer #sis-close { margin-top: 1; }
    #sis-usage { width: 1fr; height: auto; color: $text-muted; }
    """

    def __init__(self, project_root: Path, config: Config) -> None:
        super().__init__()
        self._project_root = project_root
        self._config = config
        self._session: SkillInstallSession | None = None
        self._worker: Worker | None = None
        # The redacted feed texts in arrival order (the RichLog is the
        # display copy; tests assert on this buffer).
        self.feed_texts: list[str] = []

    # -- composition -----------------------------------------------------------

    def compose(self) -> ComposeResult:
        with Vertical(id="sis-dialog"):
            yield Static(
                "Install skill with agent (instruction link → sandboxed "
                "session → explicit confirmations)",
                id="sis-title",
            )
            with Horizontal(id="sis-setup"):
                yield Input(
                    placeholder="https://… link to the skill-install instruction",
                    id="sis-url",
                )
                yield Select(
                    SCOPE_OPTIONS, value="project", allow_blank=False, id="sis-scope"
                )
                with Vertical(classes="sis-btn-col"):
                    yield Button("Start", id="sis-start", variant="primary")
            yield SelectableRichLog(
                id="sis-feed", wrap=True, max_lines=4000, markup=False
            )
            with Vertical(id="sis-confirm"):
                yield Static("", id="sis-confirm-title")
                with VerticalScroll(id="sis-confirm-scroll"):
                    yield Static("", id="sis-confirm-details")
                yield Checkbox("Разрешить этой команде доступ в сеть", id="sis-network")
                with (
                    Horizontal(id="sis-confirm-buttons"),
                    Vertical(classes="sis-btn-col"),
                ):
                    yield Button("Отклонить", id="sis-deny", variant="default")
                    yield Button("Разрешить", id="sis-allow", variant="warning")
            with Horizontal(id="sis-footer"):
                yield Static("", id="sis-usage")
                with Vertical(classes="sis-btn-col"):
                    yield Button("Остановить", id="sis-stop", disabled=True)
                    yield Button("Закрыть", id="sis-close")

    # -- feed ------------------------------------------------------------------

    def _append(self, kind: str, text: str) -> None:
        """One redacted feed line ("kind: text") — never fatal. RichLog is
        created with markup=False, so no rich escaping is needed here."""
        shown = redact_text(text)
        self.feed_texts.append(f"[{kind}] {shown}")
        feed = self.query_one("#sis-feed", RichLog)
        if kind == "proposal":
            feed.write("─" * 60)
            feed.write(shown)
        elif kind == "agent" or kind == "usage":
            feed.write(shown)
        else:
            feed.write(f"{kind}: {shown}")

    def _on_event(self, kind: str, text: str) -> None:
        """The session's event sink (called on the UI loop from the session
        run); redaction happens here, display-only."""
        if not self.is_mounted:
            return
        self._append(kind, text)
        if kind == "usage":
            self.query_one("#sis-usage", Static).update(literal(redact_text(text)))

    def _show_proposal(self, proposal: Proposal) -> None:
        """Surface a pending proposal: full text, optional network
        checkbox, focus on "Отклонить" (the safe default). While the
        decision is pending the feed gives its space to the panel — the
        confirmation must never be pushed out of the visible area."""
        if not self.is_mounted:
            return
        self.query_one("#sis-feed", RichLog).add_class("sis-dimmed")
        panel = self.query_one("#sis-confirm", Vertical)
        panel.display = True
        self.query_one("#sis-confirm-title", Static).update(
            literal(f"Action requires confirmation: {proposal.title}")
        )
        self.query_one("#sis-confirm-details", Static).update(literal(proposal.details))
        network = self.query_one("#sis-network", Checkbox)
        network.display = proposal.needs_network
        network.value = False
        deny = self.query_one("#sis-deny", Button)
        deny.focus()

    def _hide_proposal(self) -> None:
        self.query_one("#sis-confirm", Vertical).display = False
        self.query_one("#sis-network", Checkbox).display = False
        self.query_one("#sis-feed", RichLog).remove_class("sis-dimmed")

    # -- start / stop ------------------------------------------------------------

    @on(Button.Pressed, "#sis-start")
    def _start_pressed(self) -> None:
        url = self.query_one("#sis-url", Input).value.strip()
        if not url:
            self._append("system", "Enter the instruction link first.")
            return
        scope = str(self.query_one("#sis-scope", Select).value)
        self._session = SkillInstallSession(
            self._project_root,
            self._config,
            url,
            scope,
            on_event=self._on_event,
            on_proposal=self._show_proposal,
        )
        self.query_one("#sis-start", Button).disabled = True
        self.query_one("#sis-url", Input).disabled = True
        self.query_one("#sis-scope", Select).disabled = True
        self.query_one("#sis-stop", Button).disabled = False
        self._append(
            "system",
            f"Sandbox: {self._session.staging} — nothing runs without your "
            "explicit confirmation.",
        )
        self._worker = self.run_worker(
            self._run_session(), exclusive=True, group="sis-run"
        )

    async def _run_session(self) -> None:
        assert self._session is not None
        outcome = await self._session.run()
        if not self.is_mounted:
            return
        self._append("system", f"Session finished: {outcome}.")
        self._set_running(False)
        self._hide_proposal()
        if outcome == "installed":
            self.dismiss(True)

    def _set_running(self, running: bool) -> None:
        self.query_one("#sis-stop", Button).disabled = not running

    @on(Button.Pressed, "#sis-stop")
    def _stop_pressed(self) -> None:
        self._append("system", "Stopping the session…")
        self._shutdown_session()

    def action_cancel(self) -> None:
        self._shutdown_session()
        self.dismiss(False)

    def _shutdown_session(self) -> None:
        """Cancel the run (the session resolves its pending proposal as a
        refusal, the worker unwinds) and remove the sandbox."""
        if self._session is not None:
            self._session.request_cancel()
        if self._worker is not None and self._worker.is_running:
            self._worker.cancel()
        if self._session is not None:
            self._session.cleanup()
        self._set_running(False)
        self._hide_proposal()

    # -- confirmations -------------------------------------------------------------

    def _resolve_pending(self, decision: Decision) -> None:
        session = self._session
        if session is None or session._pending is None:
            return
        future = session._pending.future
        self._hide_proposal()
        if not future.done():
            future.set_result(decision)

    @on(Button.Pressed, "#sis-allow")
    def _allow_pressed(self) -> None:
        network = self.query_one("#sis-network", Checkbox)
        self._resolve_pending(
            Decision(approved=True, allow_network=network.value and network.display)
        )

    @on(Button.Pressed, "#sis-deny")
    def _deny_pressed(self) -> None:
        self._resolve_pending(Decision(approved=False))

    @on(Button.Pressed, "#sis-close")
    def _close_pressed(self) -> None:
        self.action_cancel()
