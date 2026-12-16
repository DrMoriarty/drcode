"""Modal dialog: the ≈ context layout of the viewed task.

Opened by clicking the context counter in the task status bar (the 🧠
token figure at its right corner). Shows, per agent of the task — the
development transcript (`task.messages`), the latest testing round
(`task.tester_messages[-1]`) and the latest conflict-resolution round
(`task.resolver_messages[-1]`) — the estimated breakdown by section
(system prompt parts, tool descriptions, transcript parts) plus the exact
figures the API reported (last context fill, cache split, whole-task
cumulative usage). The agents are presented as tabs; the tab of the
active/last agent is selected on open.

Every estimated figure carries "≈": there is no tokenizer (the model is any
OpenAI-compatible endpoint), the estimate is chars/4 — and its sum is NOT
normalized to 100% and will not match the exact usage.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

if TYPE_CHECKING:
    from pydantic_ai.usage import RunUsage

from rich.cells import cell_len
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.css.query import NoMatches
from textual.screen import ModalScreen
from textual.widgets import Static, Tab, Tabs

from ..context_layout import (
    AGENT_DEV,
    AGENT_RESOLVER,
    AGENT_TESTER,
    CHARS_PER_TOKEN,
    CtxReport,
    format_tokens,
)
from ..usage_store import hit_rate
from ._markup_safe import literal
from .modal_click import DismissOnClickMixin

_TAB_LABELS = {
    AGENT_DEV: "Development",
    AGENT_TESTER: "Testing",
    AGENT_RESOLVER: "Resolver",
}


# Text width of the dialog body when it is not laid out yet: dialog 84 minus
# border (2), padding (4) and the scrollbar (2).
_DEFAULT_WIDTH = 76


def _pct(tokens: int | None, max_tokens: int) -> str:
    if max_tokens <= 0 or tokens is None:
        return ""
    return f" · {round(tokens * 100 / max_tokens)}%"


def _fit(text: str, cap: int) -> str:
    """Trim `text` to at most `cap` cells with a trailing ellipsis."""
    if cap < 1:
        return ""
    if cell_len(text) <= cap:
        return text
    while text and cell_len(text) > cap - 1:
        text = text[:-1]
    return text.rstrip() + "…"


def _report_lines(report: CtxReport, width: int = _DEFAULT_WIDTH) -> list[str]:
    """Render one report as markup lines; `width` is the room of one line,
    the heaviest-tool-result rows are trimmed to fit it (no wrapping)."""
    max_tokens = report.max_context_tokens
    out: list[str] = [
        (
            f"[bold $accent]{literal(report.title)}[/]"
            f" [dim]model (at run): {literal(report.model) or '—'}[/]"
        )
    ]
    if report.exact_tokens is not None:
        exact = (
            f"exact (API): {format_tokens(report.exact_tokens)} tok"
            f"{_pct(report.exact_tokens, max_tokens)} of "
            f"{format_tokens(max_tokens)}"
        )
        headroom = report.headroom_tokens
        if headroom is not None:
            exact += (
                f" · headroom to compaction {report.threshold_pct}% "
                f"({format_tokens(report.threshold_tokens or 0)}): "
                f"{format_tokens(headroom)}"
            )
        out.append(f"  {literal(exact)}")
    else:
        out.append("  [dim]exact (API): no model request yet — estimate only[/]")
    if report.last_cache_read or report.last_cache_write:
        out.append(
            "  last request cache: read "
            f"{format_tokens(report.last_cache_read)} / write "
            f"{format_tokens(report.last_cache_write)}"
        )
    estimate = (
        f"estimate: ≈{format_tokens(report.estimate_total)} tok"
        f"{_pct(report.estimate_total, max_tokens)}"
        f" — chars/{CHARS_PER_TOKEN} heuristic, no tokenizer; the sum of"
        " sections will NOT match the exact usage"
    )
    out.append(f"  [dim italic]{literal(estimate)}[/]")
    for section in report.sections:
        out.append(
            f"  [bold]{literal(section.title)}[/]"
            f" [dim]≈{format_tokens(section.total)}{_pct(section.total, max_tokens)}[/]"
        )
        for line in section.lines:
            if line.note == "absent":
                out.append(f"    [dim]{literal(line.label)} — absent[/]")
                continue
            row = (
                f"    {literal(line.label)} [dim]≈{format_tokens(line.tokens)}"
                f"{_pct(line.tokens, max_tokens)}[/]"
            )
            if line.note:
                row += f" [dim italic]({literal(line.note)})[/]"
            out.append(row)
    if report.heaviest:
        out.append("  [bold]top-5 heaviest tool results[/]")
        for result in report.heaviest:
            size = f" ≈{format_tokens(result.tokens)}"
            # 4 spaces of indent + the size suffix stay on the same line;
            # one spare cell guards against off-by-one wrapping.
            label = _fit(result.label, width - 4 - cell_len(size) - 1)
            out.append(f"    {literal(label)}[dim]{size}[/]")
    service: list[str] = []
    if report.compacted:
        service.append("AFTER COMPACTION (transcript rewritten)")
    service.append(f"{report.message_count} message(s)")
    service.append(f"{report.tool_calls} tool call(s)")
    service.append(f"max_tokens {format_tokens(report.max_output_tokens)}")
    out.append(f"  [dim]{literal(' · '.join(service))}[/]")
    return out


class ContextDialog(DismissOnClickMixin, ModalScreen[None]):
    """Read-only modal: the ≈ context layout of the viewed task, tabbed per
    agent. ESC dismisses; nothing else in it is interactive beyond the
    tab switching."""

    CLICK_DISMISS_ACTION: ClassVar[str] = "close"

    BINDINGS: ClassVar = [
        Binding("escape", "close", "Close", priority=True),
    ]

    DEFAULT_CSS = """
    ContextDialog {
        align: center middle;
    }
    #ctx-dialog {
        width: 84;
        max-width: 95%;
        height: 32;
        max-height: 90%;
        padding: 1 2;
        background: $panel;
        border: thick $accent;
    }
    #ctx-scroll { height: 1fr; }
    #ctx-body { width: 1fr; }
    #ctx-close-row {
        height: auto;
        margin-top: 1;
        align-horizontal: right;
    }
    """

    def __init__(
        self,
        reports: list[tuple[str, CtxReport | None]],
        cumulative: RunUsage,
        requests: int,
        default_agent: str = AGENT_DEV,
    ) -> None:
        super().__init__()
        # Only the agents that have a report get a tab, in the fixed
        # dev → tester → resolver order.
        self._reports: dict[str, CtxReport] = {
            agent: report for agent, report in reports if report is not None
        }
        self._cumulative = cumulative
        self._requests = requests
        self._agent = default_agent if default_agent in self._reports else AGENT_DEV
        if self._agent not in self._reports and self._reports:
            self._agent = next(iter(self._reports))

    def compose(self) -> ComposeResult:
        with Vertical(id="ctx-dialog"):
            if len(self._reports) > 1:
                yield Tabs(
                    *[
                        Tab(_TAB_LABELS.get(agent, agent), id=agent)
                        for agent in self._reports
                    ],
                    id="ctx-tabs",
                )
            yield VerticalScroll(
                Static(self._body_text(), id="ctx-body"), id="ctx-scroll"
            )
            with Vertical(id="ctx-close-row"):
                yield Static("[dim]esc — close[/]")

    def on_mount(self) -> None:
        try:
            tabs = self.query_one("#ctx-tabs", Tabs)
        except NoMatches:
            return
        tabs.active = self._agent

    def on_tabs_tab_activated(self, event: Tabs.TabActivated) -> None:
        event.stop()
        agent = str(event.tab.id or AGENT_DEV)
        if agent in self._reports:
            self._agent = agent
            body = self.query_one("#ctx-body", Static)
            body.update(self._body_text())

    def on_resize(self) -> None:
        # The body's real width is known only after layout: re-render then.
        self.call_after_refresh(self._refresh_body)

    def _refresh_body(self) -> None:
        try:
            body = self.query_one("#ctx-body", Static)
        except NoMatches:
            return
        body.update(self._body_text())

    def _body_width(self) -> int:
        try:
            width = self.query_one("#ctx-body", Static).size.width
        except NoMatches:
            return _DEFAULT_WIDTH
        return width if width > 0 else _DEFAULT_WIDTH

    def _body_text(self) -> str:
        lines: list[str] = [
            (
                "[bold]Task context layout[/] "
                f"[dim](≈ estimates: chars/{CHARS_PER_TOKEN}, no tokenizer — "
                "arbitrary OpenAI-compatible model)[/]"
            )
        ]
        report = self._reports.get(self._agent)
        if report is not None:
            lines.append("")
            lines.extend(_report_lines(report, self._body_width()))
        if self._requests:
            u = self._cumulative
            parts: list[str] = [f"in {format_tokens(u.input_tokens)}"]
            if u.cache_read_tokens or u.cache_write_tokens:
                cache_part = (
                    f"cache {format_tokens(u.cache_read_tokens)}"
                    f"/{format_tokens(u.cache_write_tokens)}"
                )
                # Cumulative hit-rate (cache_read / input; pydantic-ai's
                # input already includes the cache tokens — see
                # transcript._usage_context_tokens).
                rate = hit_rate(u.cache_read_tokens or 0, u.input_tokens or 0)
                if rate is not None:
                    cache_part += f" · hit {round(rate * 100)}%"
                parts.append(cache_part)
            parts.append(f"out {format_tokens(u.output_tokens)}")
            parts.append(f"{self._requests} request(s)")
            lines.append("")
            lines.append(
                f"[bold]Whole task[/] [dim](exact, all transcripts): "
                f"{literal(' · '.join(parts))}[/]"
            )
        return "\n".join(lines)

    def action_close(self) -> None:
        self.dismiss(None)
