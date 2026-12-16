"""Project model settings dialog — the single modal form for the
per-role model selection and the per-role max_tokens overrides.

Opened from the "Model settings…" sub-menu's single "Project model
settings…" entry (it replaces the old per-role picker entries of the
sub-menu; the underlying per-role picker machinery
(``role_model_options_provider`` + ``action_change_*_model``) stays for
the actions layer and tests). The dialog mirrors the Task-settings
dialog:

- works on a DRAFT: model slots, per-role custom models and the
  per-role ``max_tokens`` overrides are persisted only on Apply (ESC
  dismisses with None and discards everything);
- one section per agent role, in the dialog's own display order
  (research / coding / tester / resolver / subagents / compaction —
  deliberately not the load-bearing ``AgentRole`` enum order) with a
  model Select (catalog models, the role's saved custom model as
  "Custom: <model-id>", and "Custom…" to enter a free-form model via the
  existing ModelSetupDialog) plus a small reset button that drops the
  project slot — available for EVERY role, including those the old
  palette offered no reset for; an empty slot renders as the Select's
  blank value (the prompt reads "(user default)", for the SUBAGENTS
  section "(inherit parent role)" — an empty slot means the
  `delegate_research` subagents run on the parent task's role model).
  The user-level default model of
  a role is marked by a single ``▸`` glyph and a bold name in the row's
  marker gutter; the currently selected model carries no marker at all
  (the Select's own field shows it) — the old " (default)"/" (current)"
  suffixes made the narrow rows wrap;
- an "max_tokens" Input per role (narrow, on the model row): empty =
  inherit (the catalog entry's
  cap or the flat-config default — the override key is removed), a
  value = a positive-integer override that beats the more general
  layers (``providers.resolve`` applies it last). The input's
  placeholder previews the LIVE effective
  cap of the CURRENT draft selection (``providers.preview_max_tokens``
  — recomputed on every model switch / custom-model edit / reset), and
  a live hint warns when the value exceeds the role model's context
  window (the only non-error hint the dialog still shows; a static
  note explains the effort-derived default table);
- a "reasoning effort" Select per role (compact, on the same row as the
  tokens field): the fixed option set of the model catalog's effort
  editor — "auto" (= not set), minimal/low/medium/high, and "off" = never
  send the field. No selection (the blank row) = inherit (the key is
  REMOVED from `ProjectSettings.role_reasoning_effort` — never an empty
  string); picking "auto" clears the override the same way. The dim
  placeholder previews the LIVE effective effort of the draft selection
  (``providers.preview_reasoning_effort`` — the exact mirror of the
  resolver's chain: the draft field value on top, then the draft entry's /
  custom model's effort, then the built-in role default
  `ROLE_DEFAULT_REASONING_EFFORT`); no hint is needed (a fixed option
  set has no invalid state — the placeholder already names the effective
  value);
- both widgets are tinted orange ("changed") as soon as their draft
  value differs from the persisted one — the same marker the
  Task-settings dialog uses (for the toggle the tint rides the row's
  Label via ``ToggleRow.set_changed``, never the glyph);
- COMPACTION-only extras: a "request timeout" Input (seconds; empty =
  the OpenAI SDK default 600 s — a summarizer call prefills a
  multi-hundred-k-token transcript and may need a longer read window)
  and a flat toggle row "split a giant summarizer prompt" (the
  shared ``ToggleRow`` widget — the Task-settings look; the
  ``compaction_split_giant_prompt`` project setting: when ON, a
  single-shot summarizer prompt past ~256k tokens is cut into ~equal
  map-reduce slices instead of one giant call). The underlying
  ``role_request_timeout`` plumbing is role-generic, the dialog edits
  the compaction slot only — a summarizer is the role whose requests
  legitimately outlast a coding turn.

On Apply the draft is handed back to the app layer
(``ModelSelectionLayer._project_model_settings_done``), which persists
the new custom models (``set_project_custom_model``), the slots
(``set_project_model``) and the settings overrides, and replays the
same invalidation side effects as the old pickers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, cast

from rich.text import Text
from textual import events, on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches
from textual.message import Message
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Label, RadioButton, Select, Static

from ..providers import (
    AgentRole,
    CustomModelEntry,
    ModelRef,
    UserModelsStore,
    load_project_custom_models,
    load_project_model_slots,
    preview_max_tokens,
    preview_reasoning_effort,
)
from ..settings import ProjectSettingsStore
from .model_setup_app import (
    _EFFORT_AUTO,
    _EFFORT_OPTIONS,
    _FAVORITE_GLYPHS,
    _truncate_middle,
)
from .setup_dialog import ModelSetup, ModelSetupDialog
from .toggle_row import ToggleRow

if TYPE_CHECKING:
    from ..config import Config

# Sentinel value of the model Select's "Custom…" entry. It is transient:
# picking it only opens the setup dialog, the select bounces back to the
# draft slot until a setup is returned. ModelRef instances and the
# "custom" string are real option values (mirroring the project slot
# forms); an EMPTY slot is the Select's blank value (allow_blank=True,
# prompt — see _slot_value), never a selectable option.
_CUSTOM_NEW = "__custom__"

# One-character marker of the user-level default model — it replaced the
# " (default)" suffix (long catalog names wrapped in the narrow Select
# rows). It sits in the two-column gutter every catalog row starts with,
# so no row grows wider than before.
DEFAULT_MARKER = "▸"

# Fallback Select width, used before the first layout pass (the widget's
# render region is still empty): the measured Select width inside the
# default 88-col dialog. Option labels are middle-truncated to the
# select's real width (see `_FittingSelect` / `_row_budget`) so long
# model names never wrap onto a second line — same approach as the agent
# chains dialog's `_label_width`.
_FALLBACK_SELECT_WIDTH = 48
# Chrome cells an option's text loses inside the select: the dropdown
# overlay's tall border (4) + the option component's padding (2) + the
# vertical scrollbar that shows once the options exceed the overlay's
# max-height (2) — measured 38 usable cells at a 48-wide select; the
# closed SelectCurrent field is 2 cells wider, so the dropdown governs.
_SELECT_CHROME = 10
# Floor for the whole row budget on very narrow terminals — never
# truncate below this, a readable stub beats a clipped one.
_MIN_ROW_BUDGET = 20


class _FittingSelect(Select):
    """Select that reports its own width changes to the dialog: option
    labels are middle-truncated to the select's current width, so a
    terminal resize must re-fit them (`events.Resize` does NOT bubble —
    same pattern as the agent chains dialog's `_FittingOptionList`)."""

    class WidthChanged(Message):
        """The Select's width changed; its option labels should be
        re-fitted."""

    def on_resize(self, event: events.Resize) -> None:
        self.post_message(self.WidthChanged())


class _EffortSelect(Select):
    """The per-role reasoning-effort dropdown: the SAME fixed option set
    as the model catalog's effort editor (`_EFFORT_OPTIONS` — "auto" =
    not set, the four `REASONING_EFFORT_LEVELS`, the "off" sentinel). The
    blank state (no explicit override) shows the role's DRAFT effective
    effort as the dim placeholder (`set_placeholder`) — the exact mirror
    of the resolve chain, re-priced on every model switch / effort pick;
    picking "auto" or the blank row clears the override back to that
    placeholder."""

    def set_placeholder(self, text: str) -> None:
        self.prompt = text
        try:
            label = self.query_one("#label", Static)
        except NoMatches:
            # compose() is still building the widget — the constructor's
            # prompt already carries the value.
            return
        label.update(Text(text, style="dim"))


_ROLE_TITLES: dict[AgentRole, str] = {
    AgentRole.CODING: "Coding",
    AgentRole.RESEARCH: "Research",
    AgentRole.TESTER: "Tester",
    AgentRole.COMPACTION: "Compaction",
    AgentRole.RESOLVER: "Resolver",
    AgentRole.SUBAGENT: "Subagents (delegate_research)",
}

# The dialog's section display order — deliberately NOT the AgentRole
# enum order: the enum's own order is load-bearing across the
# persistence/resolution/migration loops (`for role in AgentRole`), the
# UI just presents the roles in this sequence (compaction last — its
# extras close the form).
_ROLE_SECTION_ORDER: list[AgentRole] = [
    AgentRole.RESEARCH,
    AgentRole.CODING,
    AgentRole.TESTER,
    AgentRole.RESOLVER,
    AgentRole.SUBAGENT,
    AgentRole.COMPACTION,
]

# The model Select's blank-state prompt (allow_blank=True) and the reset
# button's tooltip — the empty slot means "drop the project override",
# which for the SUBAGENT pseudo-role reads as "run on the parent task's
# role model" (the subagent slot has no user-level default chain — see
# providers.resolve_subagent).
_ROLE_BLANK_PROMPT: dict[AgentRole, str] = {
    role: "(inherit parent role)" if role is AgentRole.SUBAGENT else "(user default)"
    for role in AgentRole
}
_ROLE_RESET_TOOLTIP: dict[AgentRole, str] = {
    role: "Inherit parent role"
    if role is AgentRole.SUBAGENT
    else "Reset to User default"
    for role in AgentRole
}

THINKING_HINT = (
    "Thinking models spend their reasoning tokens from the same output "
    "budget — with no explicit value the default max_tokens follows the "
    "model's reasoning effort: minimal/low 8192, medium 16384, high 32768 "
    "(clamped to the context window; an explicit value always wins)."
)


@dataclass
class ProjectModelSettingsResult:
    """The dialog's accepted draft: the per-role model slots (a ModelRef,
    "custom", or None = drop the project override / inherit), the per-role max_tokens
    overrides (only the roles with a value) and the NEW/changed custom
    model entries to persist."""

    slots: dict[AgentRole, ModelRef | str | None] = field(default_factory=dict)
    role_max_tokens: dict[AgentRole, int] = field(default_factory=dict)
    # The per-role reasoning-effort overrides (only the roles with a
    # value; "off" stays "off") — the caller merges them into
    # `ProjectSettings.role_reasoning_effort` (every role's key is
    # re-derived, an emptied field means the key is dropped).
    role_reasoning_effort: dict[AgentRole, str] = field(default_factory=dict)
    # The compaction role's request-timeout override (seconds; only this
    # role is editable in the dialog, so only its key is ever present) and
    # the giant-prompt split toggle — both applied by the caller.
    role_request_timeout: dict[AgentRole, int] = field(default_factory=dict)
    split_giant_prompt: bool = False
    customs: dict[AgentRole, CustomModelEntry] = field(default_factory=dict)


def custom_entry_from_setup(setup: ModelSetup) -> CustomModelEntry:
    """The setup-dialog result as a per-role custom model entry (a None
    cap from the dialog means "keep the default"/"no cap"). Mirrors
    ``ModelSelectionLayer.custom_entry_from_setup`` (kept here so the
    dialog does not import the actions layer)."""
    return CustomModelEntry(
        model=setup.model,
        base_url=setup.base_url,
        api_key=setup.api_key,
        health_check_url=setup.health_check_url,
        max_context_tokens=setup.max_context_tokens or 200_000,
        max_tokens=setup.max_tokens,
    )


class ProjectModelSettingsDialog(ModalScreen[ProjectModelSettingsResult | None]):
    """Modal form: one section per role (model Select + max_tokens
    Input), live validation hints, Apply / ESC-to-cancel. Returns the
    accepted draft or None on cancel."""

    BINDINGS: ClassVar = [
        Binding("escape", "cancel", "Close", priority=True),
    ]

    DEFAULT_CSS = """
    ProjectModelSettingsDialog {
        align: center middle;
    }
    #pms-dialog {
        width: 88;
        max-width: 95%;
        height: auto;
        max-height: 92%;
        padding: 0 2 1 2;
        background: $panel;
        border: thick $accent;
    }
    #pms-title {
        color: $text;
        text-style: bold;
        margin-bottom: 1;
    }
    #pms-body {
        height: auto;
        max-height: 30;
        overflow-y: auto;
    }
    .pms-section {
        color: $text;
        text-style: bold;
        margin-top: 1;
        background: $panel;
    }
    .pms-row {
        height: auto;
    }
    .pms-model-col {
        width: 1fr;
        height: auto;
    }
    .pms-model-row {
        height: auto;
    }
    .pms-reset {
        width: auto;
        min-width: 3;
        height: auto;
        margin-right: 1;
    }
    # The override fields are narrow fixed-width widgets on ONE row with
    # the model Select (the Select takes the remaining 1fr — more than
    # the old 2fr-of-3 split, since the fields no longer flex). The app's
    # global Input style (height 1, padding 0 1) leaves width − 2 content
    # cells: tokens holds 7 characters (200000), the compaction timeout
    # 6. The effort field is a compact Select (borderless, height 1 —
    # same geometry the old Input had) at the catalog combobox's width.
    .pms-tokens-col {
        width: auto;
        height: auto;
        margin-left: 1;
    }
    .pms-tokens-col Input {
        width: 9;
    }
    .pms-effort-col {
        width: auto;
        height: auto;
        margin-left: 1;
    }
    .pms-effort-col Select {
        width: 12;
    }
    .pms-timeout-col {
        width: auto;
        height: auto;
        # First col of its own row: no separator margin — the Input's
        # left edge must align with the labels/model column above.
        margin-left: 0;
    }
    .pms-timeout-col Input {
        width: 8;
    }
    # The "request timeout, s" caption rides to the RIGHT of the Input
    # on the same line (unlike the stacked labels of the other cols).
    .pms-timeout-col .pms-label {
        margin-left: 1;
    }
    .pms-hint-col {
        width: 1fr;
        height: auto;
        margin-left: 1;
    }
    .pms-label {
        width: auto;
        color: $text-muted;
        margin-top: 0; /* compact widgets need no border-spacing */
        height: 1;
    }
    Select {
        width: 1fr;
    }
    # "Changed" marker (a field differing from the saved value), same
    # orange tint as the Task-settings dialog: a border-tint is useless
    # under the compact form styles (the border the signal used to color
    # is gone), and a tint set on the Select itself is hidden behind the
    # opaque SelectCurrent — it goes on that child, plus $warning text for
    # terminals without truecolor. Inputs get the same treatment (they had
    # no marker at all here, unlike the Task-settings dialog's Switch).
    Select.changed > SelectCurrent {
        background-tint: $warning 25%;
        color: $warning;
    }
    Input.changed {
        background-tint: $warning 25%;
    }
    .pms-hint {
        height: auto;
        color: $text-disabled;
    }
    .pms-hint.warning {
        color: $warning;
    }
    .pms-hint.error {
        color: $error;
        text-style: bold;
    }
    #pms-thinking-hint {
        height: auto;
        margin-top: 1;
        color: $text-muted;
    }
    /* The footer: the grey esc hint on the left (1fr pushes the button
       column to the right edge) and the actions in a VERTICAL column —
       the same shape as the catalog's #mc-btn-col. Cancel sits above
       the primary Apply; the one blank line pushes Apply to the bottom
       of the column (= the bottom edge of the docked footer). */
    #pms-buttons {
        dock: bottom;
        height: auto;
        margin-top: 1;
    }
    #pms-btn-col {
        width: auto;
        height: auto;
        margin-left: 1;
    }
    /* Equal-width buttons (Apply/Cancel are both short — 16 cells keeps
       them visually identical to the catalog column). */
    #pms-btn-col Button {
        min-width: 0;
        width: 16;
    }
    #pms-btn-col #pms-apply {
        margin-top: 1;
    }
    #pms-esc-note {
        width: 1fr;
        height: auto;
        color: $text-disabled;
    }
    """

    def __init__(
        self,
        project_root: Path,
        resolved: dict[AgentRole, Config],
        config: Config,
    ) -> None:
        super().__init__()
        self._project_root = project_root
        # The per-role effective configs (from providers.resolve_effective):
        # the context-size comparison of the over-context live hint (the
        # placeholder and the inherit hint are computed LIVE from the
        # draft — see _draft_max_tokens).
        self._resolved = dict(resolved)
        # The flat base config the draft preview resolves against (the
        # env-driven container — `providers.preview_max_tokens` mirrors
        # the resolve() tail over it).
        self._base_config = config
        # Draft state (see the module docstring): the per-role slot
        # (ModelRef / "custom" / None), the role's custom entry (saved or
        # freshly entered — persisted on Apply only) and the per-role
        # max_tokens override (None = inherit).
        self._slots: dict[AgentRole, ModelRef | str | None] = {
            role: load_project_model_slots(project_root).get(role) for role in AgentRole
        }
        self._customs: dict[AgentRole, CustomModelEntry] = load_project_custom_models(
            project_root
        )
        # The saved overrides prefill the inputs: an untouched field keeps
        # its override on Apply, an emptied one drops it (= inherit).
        saved_settings = ProjectSettingsStore(project_root).load()
        saved_overrides = saved_settings.role_max_tokens
        self._saved_overrides = dict(saved_overrides)
        # The saved reasoning-effort overrides prefill the NEW effort
        # fields (one per role) and feed the "changed" tint; the DRAFT
        # values (the fields are the editor of
        # `ProjectSettings.role_reasoning_effort`) ride every preview —
        # the field value is the top layer of the mirrored effort chain.
        self._saved_efforts = dict(saved_settings.role_reasoning_effort)
        self._efforts: dict[AgentRole, str | None] = {
            role: self._saved_efforts.get(role.value) for role in AgentRole
        }
        self._max_tokens: dict[AgentRole, int | None] = {
            role: saved_overrides.get(role.value) for role in AgentRole
        }
        # The compaction extras (see the docstring): the per-role request
        # timeout (only the compaction slot is editable) and the
        # giant-prompt split toggle. Same untouched/emptied rule as the
        # token caps.
        saved_timeouts = saved_settings.role_request_timeout
        self._saved_timeouts = dict(saved_timeouts)
        self._timeouts: dict[AgentRole, int | None] = {
            role: saved_timeouts.get(role.value) for role in AgentRole
        }
        self._split_giant = saved_settings.compaction_split_giant_prompt
        self._saved_split_giant = self._split_giant

    # -- draft ---------------------------------------------------------------------

    def _model_options(self, role: AgentRole) -> list[tuple[Text | str, object]]:
        """The model Select options of one role.

        Catalog models (as "provider/model" prompts — Select values must be
        hashable and are the plain "provider/model" strings) are sorted
        favorites-first — level 1, then 2, then 3, then the non-favorites,
        the original order kept within each group. A row is built as a
        compact marker gutter followed by the name:

        - a favorite carries its tier glyph, same shapes and colors as the
          catalog table's Favorites column (``★ ``), non-favorites keep the
          same two-space indent so the names align;
        - the user-level default model of the role is marked with a single
          ``▸`` in the gutter and a BOLD name (the old " (default)" suffix
          made the narrow rows wrap); a favorite default gets both marks
          (``▸ ★ name``). No word is ever appended to a name.

        The effective slot is deliberately NOT marked: the Select's own
        field already shows the selected value (the old " (current)" suffix
        was pure noise). Then the saved/draft custom model and "Custom…".
        There is NO selectable reset option here: an empty slot is the
        Select's blank value (prompt "(user default)" / "(inherit parent
        role)" for SUBAGENT), and the reset is the dedicated ✕ button next
        to the Select.

        Every name is middle-truncated (beginning and end kept, the
        middle cut into a single ``…``) to the select's real width, so a
        long model id never wraps the narrow row onto a second line; the
        marker gutter (default ``▸`` column + favorite tier glyph column
        — 4 cells together) and the ``Custom: `` prefix are subtracted
        from the budget, they occupy the same row."""
        budget = self._row_budget(role)
        catalog = UserModelsStore().load()
        user_default = catalog.default_ref(role)
        slot = self._slots[role]
        options: list[tuple[Text | str, object]] = []
        # (tier rank, "provider/model", is user default) — 4 = not a
        # favorite, sorts after the 1..3 tiers.
        catalog_options: list[tuple[int, str, bool]] = []
        for provider in catalog.providers:
            for entry in provider.models:
                ref = f"{provider.name}/{entry.id}"
                is_default = user_default is not None and ref == str(user_default)
                catalog_options.append((entry.favorite or 4, ref, is_default))
        catalog_options.sort(key=lambda item: item[0])
        for favorite, ref, is_default in catalog_options:
            # Fixed two-column gutter before the name: the default marker
            # column ("▸ " or blank) and the favorite tier column ("★ " or
            # blank), so every name starts at the same offset — marking a
            # default widens nothing but the marker itself.
            prompt = Text(f"{DEFAULT_MARKER} " if is_default else "  ")
            glyph = _FAVORITE_GLYPHS.get(favorite)
            if glyph is None:
                prompt.append("  ")
            else:
                # ONLY the glyph carries the tier color (a span, not the
                # base style — same rule as the catalog table and the
                # chains dialog).
                prompt.append(f"{glyph.plain} ", style=glyph.style)
            # The default's name is bold on top of the arrow marker; the
            # 4-cell gutter (marker + favorite columns) comes off the
            # budget before truncation.
            prompt.append(
                _truncate_middle(ref, max(8, budget - 4)),
                style="bold" if is_default else None,
            )
            options.append((prompt, ref))
        if isinstance(slot, ModelRef) and str(slot) not in {
            value for _, value in options
        }:
            # A catalog reference whose provider/model is missing from THIS
            # machine's user catalog (project settings committed to git and
            # cloned elsewhere): without an option carrying the slot value
            # the Select constructor raises InvalidSelectValueError. Keep
            # the draft slot selectable instead of crashing.
            suffix = " (not in user catalog)"
            name = _truncate_middle(str(slot), max(8, budget - len(suffix)))
            options.append((f"{name}{suffix}", str(slot)))
        custom = self._customs.get(role)
        if custom is not None:
            prefix = "Custom: "
            options.append(
                (
                    f"{prefix}{_truncate_middle(custom.model, max(8, budget - len(prefix)))}",
                    "custom",
                )
            )
        elif slot == "custom":
            # A "custom" slot whose saved custom_models[role] entry is
            # missing/invalid: same missing-value hazard as above.
            options.append(("Custom: <no saved model>", "custom"))
        options.append(("Custom…", _CUSTOM_NEW))
        return options

    def _slot_value(self, role: AgentRole) -> object:
        """The Select value for the draft slot. An empty slot is the
        Select's blank value (``Select.NULL`` — the prompt "(user
        default)" / "(inherit parent role)" shows it, both as the
        closed-field placeholder and as the dim first dropdown row); a
        ModelRef becomes its "provider/model" string; "custom" stays
        itself."""
        slot = self._slots[role]
        if slot is None:
            return Select.NULL
        return slot if isinstance(slot, str) else str(slot)

    def _select(self, role: AgentRole) -> Select:
        return self.query_one(f"#pms-model-{role.value}", Select)

    def _row_budget(self, role: AgentRole) -> int:
        """Usable character width for ONE option row of a role's Select —
        the whole prompt, markers included.

        Measured from the select's real width (`_FittingSelect` re-fits
        the labels on resize; `events.Resize` does not bubble, hence the
        message round-trip); `_FALLBACK_SELECT_WIDTH` before the first
        layout pass. The chrome around the text is the dropdown overlay's
        border + option padding + scrollbar (the tighter side — the
        closed field has 2 cells more)."""
        try:
            width = self._select(role).size.width
        except NoMatches:
            # compose() is still building the widgets — the fallback
            # (dialog-designed) width applies.
            width = 0
        width = width or _FALLBACK_SELECT_WIDTH
        return max(_MIN_ROW_BUDGET, width - _SELECT_CHROME)

    def _tokens_input(self, role: AgentRole) -> Input:
        return self.query_one(f"#pms-tokens-{role.value}", Input)

    def _hint(self, role: AgentRole) -> Static:
        return self.query_one(f"#pms-hint-{role.value}", Static)

    def _role_of_widget_id(
        self, widget_id: str | None, prefix: str
    ) -> AgentRole | None:
        if not widget_id or not widget_id.startswith(prefix):
            return None
        tail = widget_id[len(prefix) :]
        return next((r for r in AgentRole if r.value == tail), None)

    # -- composition -----------------------------------------------------------------

    def compose(self) -> ComposeResult:
        with Vertical(id="pms-dialog"):
            yield Static("Project model settings", id="pms-title")
            with VerticalScroll(id="pms-body"):
                for role in _ROLE_SECTION_ORDER:
                    yield Label(_ROLE_TITLES[role], classes="pms-section")
                    with Horizontal(classes="pms-row"):
                        with Vertical(classes="pms-model-col"):
                            yield Label("Model", classes="pms-label")
                            with Horizontal(classes="pms-model-row"):
                                yield Button(
                                    "✕",
                                    classes="pms-reset",
                                    tooltip=_ROLE_RESET_TOOLTIP[role],
                                    id=f"pms-reset-{role.value}",
                                )
                                yield _FittingSelect(
                                    self._model_options(role),
                                    value=self._slot_value(role),
                                    prompt=_ROLE_BLANK_PROMPT[role],
                                    allow_blank=True,
                                    id=f"pms-model-{role.value}",
                                )
                        with Vertical(classes="pms-tokens-col"):
                            yield Label("max_tokens", classes="pms-label")
                            yield Input(
                                placeholder=self._placeholder(role),
                                value=self._input_value(role),
                                id=f"pms-tokens-{role.value}",
                            )
                        # The effort field shares the model/tokens row: the
                        # tokens input and the effort Select are narrow
                        # fixed-width fields, so the model Select keeps
                        # MORE space than under the old 2fr-of-3 split —
                        # the middle-truncation of long catalog names
                        # stays off an 80-column terminal.
                        with Vertical(classes="pms-effort-col"):
                            yield Label("effort", classes="pms-label")
                            yield _EffortSelect(
                                _EFFORT_OPTIONS,
                                value=(
                                    self._efforts[role]
                                    if self._efforts[role] is not None
                                    else Select.NULL
                                ),
                                prompt=self._effort_placeholder(role),
                                allow_blank=True,
                                compact=True,
                                id=f"pms-effort-{role.value}",
                            )
                    if role is AgentRole.COMPACTION:
                        # Compaction-only extras (see the module
                        # docstring): the request-timeout override and the
                        # giant-prompt split toggle — both live in
                        # ProjectSettings, not in the model catalog.
                        with Horizontal(classes="pms-row"):
                            with Horizontal(classes="pms-timeout-col"):
                                yield Input(
                                    placeholder="600",
                                    value=self._timeout_value(role),
                                    id="pms-timeout-compaction",
                                )
                                yield Label("request timeout, s", classes="pms-label")
                            with Vertical(classes="pms-hint-col"):
                                # No leading pad label: the timeout col
                                # is single-line, so the hint sits on
                                # the SAME line as the Input.
                                yield Static(
                                    "",
                                    classes="pms-hint",
                                    id="pms-timeout-hint",
                                )
                        yield ToggleRow(
                            "Split a giant summarizer prompt — a single-shot "
                            "compaction call past ~256k tokens is cut into "
                            "~equal map-reduce slices instead of one huge "
                            "prefill (off: one call while it fits the "
                            "window)",
                            value=self._split_giant,
                            toggle_id="pms-split-giant",
                            id="pms-split-row",
                        )
                    yield Static("", classes="pms-hint", id=f"pms-hint-{role.value}")
                    yield Static(
                        "", classes="pms-hint", id=f"pms-effort-hint-{role.value}"
                    )
            yield Static(THINKING_HINT, id="pms-thinking-hint")
            with Horizontal(id="pms-buttons"):
                yield Static("esc — discard all changes", id="pms-esc-note")
                with Vertical(id="pms-btn-col"):
                    yield Button("Cancel", id="pms-cancel")
                    yield Button("Apply", variant="primary", id="pms-apply")

    def _draft_max_tokens(self, role: AgentRole) -> int | None:
        """The effective max_tokens preview of the role's DRAFT selection
        (not the persisted one): the exact mirror of the resolve() tail
        (`providers.preview_max_tokens`) over the draft slot/custom plus
        the catalog and the saved overrides — recomputed on every refresh,
        so a model switch re-prices the placeholder immediately.

        The pseudo-role inheritances mirror their resolvers: an empty
        SUBAGENT slot previews the CODING draft (`resolve_subagent`
        semantics), empty RESEARCH/RESOLVER fall back to CODING
        (`resolve_effective`). None = "model not set" (empty
        placeholder)."""
        catalog = UserModelsStore().load()
        efforts = self._draft_efforts_map()
        fallback: int | None = None
        if role is not AgentRole.CODING:
            fallback = preview_max_tokens(
                self._base_config,
                AgentRole.CODING,
                draft_slot=self._slots[AgentRole.CODING],
                draft_custom=self._customs.get(AgentRole.CODING),
                role_max_tokens=self._saved_overrides,
                role_reasoning_effort=efforts,
                catalog=catalog,
            )
        return preview_max_tokens(
            self._base_config,
            role,
            draft_slot=self._slots[role],
            draft_custom=self._customs.get(role),
            role_max_tokens=self._saved_overrides,
            role_reasoning_effort=efforts,
            fallback_max_tokens=fallback,
            catalog=catalog,
        )

    def _draft_efforts_map(self) -> dict[str, str]:
        """The DRAFT reasoning-effort overrides as the map shape the
        previews consume (`ProjectSettings.role_reasoning_effort`): only
        the roles with a value — an emptied field means the key is
        dropped (= inherit), never an empty string."""
        return {
            role.value: value
            for role, value in self._efforts.items()
            if value is not None
        }

    def _draft_reasoning_effort(self, role: AgentRole) -> str | None:
        """The effective reasoning-effort preview of the role's DRAFT
        (not the persisted one): the exact mirror of the effort chain of
        `_apply_role_overrides` (`providers.preview_reasoning_effort`)
        over the draft slot/custom plus the catalog — with the draft
        field values as the top layer. Recomputed on every refresh, so a
        model switch or an effort keystroke re-prices the placeholder
        immediately.

        The pseudo-role inheritances mirror their resolvers: an empty
        SUBAGENT slot previews the CODING draft (`resolve_subagent`
        semantics), empty RESEARCH/RESOLVER fall back to CODING
        (`resolve_effective`). Unlike the token cap, the chain applies
        even to a "model not set" outcome — a role selected nowhere
        still previews its built-in default (coding=high, tester/
        research/resolver=medium; none for compaction/subagent)."""
        catalog = UserModelsStore().load()
        fallback: str | None = None
        if role is not AgentRole.CODING:
            fallback = self._draft_reasoning_effort(AgentRole.CODING)
        return preview_reasoning_effort(
            self._base_config,
            role,
            draft_slot=self._slots[role],
            draft_custom=self._customs.get(role),
            role_reasoning_effort=self._draft_efforts_map(),
            fallback_effort=fallback,
            catalog=catalog,
        )

    def _placeholder(self, role: AgentRole) -> str:
        value = self._draft_max_tokens(role)
        return "" if value is None else str(value)

    def _input_value(self, role: AgentRole) -> str:
        value = self._max_tokens[role]
        return "" if value is None else str(value)

    def _effort_select(self, role: AgentRole) -> _EffortSelect:
        return self.query_one(f"#pms-effort-{role.value}", _EffortSelect)

    def _effort_hint(self, role: AgentRole) -> Static:
        return self.query_one(f"#pms-effort-hint-{role.value}", Static)

    def _effort_placeholder(self, role: AgentRole) -> str:
        value = self._draft_reasoning_effort(role)
        return "" if value is None else value

    def _set_effort_placeholder(self, role: AgentRole) -> None:
        """Push the role's DRAFT effective effort into the effort
        Select's dim placeholder (visible only while no explicit option
        is selected — the placeholder IS the not-set state)."""
        self._effort_select(role).set_placeholder(self._effort_placeholder(role))

    def _timeout_input(self, role: AgentRole) -> Input:
        return self.query_one("#pms-timeout-compaction", Input)

    def _timeout_value(self, role: AgentRole) -> str:
        value = self._timeouts[role]
        return "" if value is None else str(value)

    def _split_toggle(self) -> ToggleRow:
        return self.query_one("#pms-split-row", ToggleRow)

    def on_mount(self) -> None:
        for role in AgentRole:
            self._refresh_role(role)

    @on(_FittingSelect.WidthChanged)
    def _refit_options(self) -> None:
        """Re-truncate every role's option labels after a width change
        (a terminal resize) — the same re-fit rule as the agent chains
        dialog. Before mount the selects are not built yet: nothing to
        re-fit (the compose-time options already carry the fallback)."""
        if not self.is_attached:
            return
        for role in AgentRole:
            self._refresh_role(role)

    # -- refresh -----------------------------------------------------------------------

    def _refresh_role(self, role: AgentRole) -> None:
        """Sync one role's select to the draft and render its live hint
        (invalid value / over-context warning / quiet)."""
        select = self._select(role)
        with self.prevent(Select.Changed):
            # set_options RESETS the selection and posts a Changed event —
            # prevented and the draft value re-applied explicitly (same
            # staleness rule as the Task-settings dialog).
            select.set_options(self._model_options(role))
            select.value = self._slot_value(role)
        original_slot = load_project_model_slots(self._project_root).get(role)
        select.set_class(self._slots[role] != original_slot, "changed")
        # The max_tokens / effort placeholders preview the DRAFT
        # selection's effective values live (the compose-time values are
        # only the starting point) — a model switch re-prices both
        # immediately.
        self._tokens_input(role).placeholder = self._placeholder(role)
        self._set_effort_placeholder(role)
        self._mark_tokens_changed(role)
        self._render_hint(role)
        self._render_effort_hint(role)

    def _refresh_inheriting_roles(self, role: AgentRole) -> None:
        """Re-price the placeholder/hint of the roles whose draft can
        inherit `role`'s model: an empty SUBAGENT slot and empty/fallen-
        through RESEARCH/RESOLVER slots all resolve to CODING
        (resolve_subagent / resolve_effective) — a CODING draft change
        (model switch, reset, custom-model edit) must re-price their
        previews too."""
        if role is not AgentRole.CODING:
            return
        for dep in (AgentRole.RESEARCH, AgentRole.RESOLVER, AgentRole.SUBAGENT):
            self._tokens_input(dep).placeholder = self._placeholder(dep)
            self._set_effort_placeholder(dep)
            self._render_hint(dep)
            self._render_effort_hint(dep)

    def _mark_tokens_changed(self, role: AgentRole) -> None:
        """The max_tokens Input's "changed" class: an override differing
        from the saved one (set or cleared) is tinted, same marker as the
        model Select — it must be re-evaluated on every keystroke, not only
        with the model options. For the compaction role the request-timeout
        input and the split switch are marked the same way (and the
        timeout hint re-renders)."""
        self._tokens_input(role).set_class(
            self._max_tokens[role] != self._saved_overrides.get(role.value),
            "changed",
        )
        if role is AgentRole.COMPACTION:
            self._timeout_input(role).set_class(
                self._timeouts[role] != self._saved_timeouts.get(role.value),
                "changed",
            )
            self._split_toggle().set_changed(
                self._split_giant != self._saved_split_giant
            )
            self._render_timeout_hint()

    def _mark_effort_changed(self, role: AgentRole) -> None:
        """The effort Select's "changed" class: a draft value differing
        from the saved one (set or cleared) is tinted, same marker as the
        model Select and the max_tokens Input."""
        self._effort_select(role).set_class(
            self._efforts[role] != self._saved_efforts.get(role.value),
            "changed",
        )

    def _render_effort_hint(self, role: AgentRole) -> None:
        """The live hint of the role's reasoning-effort Select: always
        quiet — the fixed option set makes an invalid value impossible
        (the old free-text Input's junk/error state is gone), and the
        field's placeholder already names the LIVE effective effort of
        the draft chain."""
        hint = self._effort_hint(role)
        hint.remove_class("warning", "error")
        hint.update("")
        hint.display = False

    def _render_hint(self, role: AgentRole) -> None:
        """The live hint of the role's max_tokens input: only the ERROR
        (junk in the field) and WARNING (over the context window) states
        are shown — the quiet/override states stay silent, the field's
        placeholder already names the LIVE effective value."""
        text = self._tokens_input(role).value.strip()
        value = self._max_tokens[role]
        resolved = self._resolved.get(role)
        context = resolved.max_context_tokens if resolved is not None else 200_000
        hint = self._hint(role)
        if not text:
            hint.remove_class("warning", "error")
            hint.update("")
            hint.display = False
        elif value is None:
            hint.add_class("error")
            hint.remove_class("warning")
            hint.display = True
            hint.update("max_tokens must be a positive integer")
        elif value > context:
            hint.add_class("warning")
            hint.remove_class("error")
            hint.display = True
            hint.update(
                f"{value} exceeds the model's context window ({context}) "
                "— requests will likely be rejected"
            )
        else:
            hint.remove_class("warning", "error")
            hint.update("")
            hint.display = False

    # -- widgets -> draft ----------------------------------------------------------------

    @on(Select.Changed)
    def _model_changed(self, event: Select.Changed) -> None:
        role = self._role_of_widget_id(event.select.id, "pms-model-")
        if role is None:
            return
        if event.value == _CUSTOM_NEW:
            # Transient choice: bounce the select back to the draft slot
            # and open the existing free-form setup dialog (pre-filled
            # from the role's saved custom model). The result is held in
            # the draft and persisted on Apply only.
            with self.prevent(Select.Changed):
                event.select.value = self._slot_value(role)  # type: ignore[assignment]
            self._open_custom_setup(role)
            return
        value = event.value
        if value == Select.NULL:
            # The blank value (allow_blank=True): an empty slot = the
            # user-level default /, for SUBAGENT, the parent-role
            # inheritance. Reachable via the reset button's refresh, the
            # dim prompt row or a manual clear — all mean "drop the
            # project override".
            self._slots[role] = None
        elif value == "custom" or value == _CUSTOM_NEW:
            self._slots[role] = cast("ModelRef | str", value)
        elif isinstance(value, str) and "/" in value:
            # A "provider/model" catalog reference: parse back into a
            # ModelRef (the Select's value is the plain string — Select
            # values must be hashable, ModelRef is not).
            provider, _, model = value.partition("/")
            self._slots[role] = ModelRef(provider=provider, model=model)
        else:
            return
        self._refresh_role(role)
        self._refresh_inheriting_roles(role)

    @on(Button.Pressed, ".pms-reset")
    def _reset_pressed(self, event: Button.Pressed) -> None:
        """The role's reset button: drop the project slot (None = the
        user-level default; SUBAGENT = inherit the parent role model)
        and re-sync the section — the Select goes blank (its prompt
        shows the empty state) and the existing "changed" tint marks the
        deviation from the persisted slot; None is persisted as the
        override removal on Apply."""
        role = self._role_of_widget_id(event.button.id, "pms-reset-")
        if role is None:
            return
        self._slots[role] = None
        self._refresh_role(role)
        self._refresh_inheriting_roles(role)

    def _open_custom_setup(self, role: AgentRole) -> None:
        custom = self._customs.get(role)
        self.app.push_screen(
            ModelSetupDialog(
                model=custom.model if custom else "",
                base_url=custom.base_url if custom else "",
                api_key=custom.api_key if custom else "",
                max_context_tokens=(custom.max_context_tokens if custom else 200_000),
                max_tokens=(
                    custom.max_tokens if custom and custom.max_tokens else 8192
                ),
            ),
            lambda setup, role=role: self._custom_setup_done(role, setup),
        )

    def _custom_setup_done(self, role: AgentRole, setup: ModelSetup | None) -> None:
        if setup is None:
            return  # cancelled in the setup dialog — draft untouched
        self._customs[role] = custom_entry_from_setup(setup)
        self._slots[role] = "custom"
        self._refresh_role(role)
        self._refresh_inheriting_roles(role)

    @on(Select.Changed)
    def _effort_select_changed(self, event: Select.Changed) -> None:
        """The role's effort dropdown changed (a user pick — programmatic
        refreshes are prevented): "auto" or the blank row clears the
        override (= inherit), any level / the "off" sentinel drafts
        itself. The effort field is the top layer of the mirrored effort
        chain, and the chain also drives the DERIVED max_tokens — both
        placeholders re-price immediately, and a CODING pick re-prices
        the inheriting roles too (resolve_effective / resolve_subagent)."""
        role = self._role_of_widget_id(event.select.id, "pms-effort-")
        if role is None:
            return
        if event.value in (Select.NULL, _EFFORT_AUTO):
            self._efforts[role] = None  # auto = not set (inherit)
        else:
            self._efforts[role] = str(event.value)
        if event.value == _EFFORT_AUTO:
            # The "auto" option means the not-set state: bounce back to
            # the blank row so the dim placeholder (the role's computed
            # default) shows again — the echo is prevented.
            with self.prevent(Select.Changed):
                event.select.value = Select.NULL
        self._mark_effort_changed(role)
        self._render_effort_hint(role)
        self._set_effort_placeholder(role)
        self._tokens_input(role).placeholder = self._placeholder(role)
        self._render_hint(role)
        self._refresh_inheriting_roles(role)

    @on(Input.Changed)
    def _tokens_changed(self, event: Input.Changed) -> None:
        role = self._role_of_widget_id(event.input.id, "pms-tokens-")
        if role is not None:
            text = event.value.strip()
            if not text:
                self._max_tokens[role] = None  # empty = inherit
            elif text.isdigit() and int(text) > 0:
                self._max_tokens[role] = int(text)
            else:
                self._max_tokens[role] = None  # invalid: the hint says so
            self._mark_tokens_changed(role)
            self._render_hint(role)
            return
        role = self._role_of_widget_id(event.input.id, "pms-timeout-")
        if role is not None:
            text = event.value.strip()
            if not text:
                self._timeouts[role] = None  # empty = the SDK default
            elif text.isdigit() and int(text) > 0:
                self._timeouts[role] = int(text)
            else:
                self._timeouts[role] = None  # invalid: the hint says so
            self._render_timeout_hint()

    def _render_timeout_hint(self) -> None:
        """The live hint of the compaction request-timeout input: only
        the ERROR state is shown (junk in the field) — the quiet/override
        states stay silent, the field's own value/placeholder already
        names the timeout."""
        text = self._timeout_input(AgentRole.COMPACTION).value.strip()
        value = self._timeouts[AgentRole.COMPACTION]
        hint = self.query_one("#pms-timeout-hint", Static)
        if not text:
            hint.remove_class("warning", "error")
            hint.update("")
            hint.display = False
        elif value is None:
            hint.add_class("error")
            hint.remove_class("warning")
            hint.display = True
            hint.update("request timeout must be a positive integer (seconds)")
        else:
            hint.remove_class("warning", "error")
            hint.update("")
            hint.display = False

    @on(RadioButton.Changed, "#pms-split-giant")
    def _split_giant_changed(self, event: RadioButton.Changed) -> None:
        self._split_giant = event.value
        self._split_toggle().set_changed(self._split_giant != self._saved_split_giant)

    # -- apply / cancel --------------------------------------------------------------------

    def _first_invalid(self) -> str | None:
        """A description of the first invalid field (its override stays
        unset), or None. Checks every max_tokens input and the
        compaction request-timeout input (the effort field is a fixed
        option set — no invalid state exists)."""
        for role in AgentRole:
            text = self._tokens_input(role).value.strip()
            if text and self._max_tokens[role] is None:
                return f"max_tokens for {role.value}"
        timeout_text = self._timeout_input(AgentRole.COMPACTION).value.strip()
        if timeout_text and self._timeouts[AgentRole.COMPACTION] is None:
            return "request timeout for compaction"
        return None

    @on(Button.Pressed, "#pms-apply")
    def _apply_pressed(self) -> None:
        invalid = self._first_invalid()
        if invalid is not None:
            self.notify(
                f"{invalid} is invalid (max_tokens/seconds must be a positive integer)",
                title="Project model settings",
                severity="error",
                timeout=6,
            )
            return
        original_customs = load_project_custom_models(self._project_root)
        timeouts = {
            role: value for role, value in self._timeouts.items() if value is not None
        }
        self.dismiss(
            ProjectModelSettingsResult(
                slots=dict(self._slots),
                role_max_tokens={
                    role: value
                    for role, value in self._max_tokens.items()
                    if value is not None
                },
                role_reasoning_effort={
                    role: value
                    for role, value in self._efforts.items()
                    if value is not None
                },
                role_request_timeout=timeouts,
                split_giant_prompt=self._split_giant,
                customs={
                    role: entry
                    for role, entry in self._customs.items()
                    if original_customs.get(role) != entry
                },
            )
        )

    @on(Button.Pressed, "#pms-cancel")
    def _cancel_pressed(self) -> None:
        self.dismiss(None)

    def action_cancel(self) -> None:
        self.dismiss(None)
