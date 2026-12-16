"""Agent model chains editor: the ordered per-role fallback lists.

Edits the user-level `defaults[role]` ordered chains of `models.json`
(see `drcode.providers`): up to `MAX_ROLE_DEFAULTS` catalog references
per agent role, in priority order — the first entry is the role's
PRIMARY model (the historical single default), the rest are availability
fallbacks tried in order (`resolve_available`). This dialog replaces the
single-slot role binding that used to live in the provider catalog
screen; it is opened from that screen's "Assign agents…" button and from
the "Model settings…" palette ("Agent model chains…").

Layout: RIGHT — every model of the whole catalog (all providers),
favorites highlighted with the same tier glyphs/colors as the catalog
table's Favorites column (the color on the GLYPH only — the model name
stays uncolored except the provider part, which is gray), labels
middle-truncated to the list width so long ids
never wrap, with a case-insensitive substring filter above
(model and/or provider name). LEFT — one group per agent role, each
holding the role's selected references in chain order (long names
middle-truncated the same way, no positional prefix — the primary is
simply the first entry). Order is the
insertion order on purpose: no internal re-sorting, reordering is done
by removing and re-adding (at most three entries).

Save writes the whole user catalog atomically through `UserModelsStore`
(the project's drcode.json is never touched here) and invalidates the
app's per-role resolution caches. No provider/availability editing
happens in this dialog — that stays in the catalog's provider editor.
"""

from __future__ import annotations

from typing import ClassVar, cast

from rich.text import Text
from textual import events, on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.message import Message
from textual.screen import ModalScreen
from textual.widgets import Button, Input, OptionList, Static
from textual.widgets.option_list import Option

from ..providers import (
    MAX_ROLE_DEFAULTS,
    USER_MODELS_FILENAME,
    AgentRole,
    ModelEntry,
    ModelRef,
    Provider,
    UserModelsConfig,
    UserModelsStore,
)
from .changed_highlight import ChangedHighlightMixin
from .model_setup_app import (
    _FAVORITE_GLYPHS,
    _model_sort_key,
    _truncate_middle,
)

# Fallback label widths, used before the first layout pass (the widget's
# render region is still empty): roughly the CSS width of the lists minus
# the prefix. Labels are middle-truncated to the list's real render width
# (see `_label_width`) so they never wrap onto a second line — same
# approach as the catalog table's model id column.
_FALLBACK_RIGHT_WIDTH = 50
_FALLBACK_GROUP_WIDTH = 42

# The roles the user-level fallback chains are edited for: every agent
# role EXCEPT the SUBAGENT pseudo-role — its model slot is project-level
# and its fallback is the parent run's model, so no user-level chain
# exists for it (see providers.resolve_subagent).
CHAIN_ROLES: tuple[AgentRole, ...] = tuple(
    role for role in AgentRole if role is not AgentRole.SUBAGENT
)


class _FittingOptionList(OptionList):
    """OptionList that reports its own width changes to the screen:
    `events.Resize` does NOT bubble (see `_ModelTable` in
    `model_setup_app`), but the labels are middle-truncated to the list's
    current width, so a terminal resize must trigger a re-render."""

    class WidthChanged(Message):
        """Posted when the list's size changed and the labels it holds
        should be re-fitted."""

    def on_resize(self, event: events.Resize) -> None:
        self.post_message(self.WidthChanged())


def _label_width(option_list: OptionList, fallback: int) -> int:
    """Usable character width for one option line of `option_list`.

    Measured from the widget's REAL render geometry: OptionList renders an
    option's text at `scrollable_content_region.width` MINUS the option
    COMPONENT's padding (`option-list--option` — the app-level CSS in
    `app.py` sets it to `0 2`, carving 4 cells out of the strip width;
    `OptionList._get_option_render` wraps the visual in that Padding
    inside the strip width). The list's own border/padding are already
    excluded by `scrollable_content_region`. When the vertical scrollbar
    is not shown yet its cells are still reserved — it appears only once
    the options are added, and no Resize event fires then, so an
    un-reserved label would wrap. `fallback` before the first layout
    (the render region is still empty)."""
    width = option_list.scrollable_content_region.width
    if not width:
        return fallback
    if not option_list.show_vertical_scrollbar:
        width -= option_list.styles.scrollbar_size_vertical
    width -= option_list.get_component_styles("option-list--option").padding.width
    return max(8, width)


# The provider part of a right-hand list label (everything up to the
# first slash) is rendered gray; the model id keeps the default (white)
# color. The favorite tier glyph keeps its own tier color.
_PROVIDER_STYLE = "grey50"


def _model_label(entry: ModelEntry, provider_name: str, name_width: int) -> Text:
    """One right-hand list line: the favorite tier glyph (same shapes and
    colors as the catalog table's Favorites column — единообразие with the
    catalog screen) followed by "provider/model". ONLY the glyph carries
    the tier color (a span, not the base style — otherwise Rich would
    paint the whole line); the provider part of the name is gray, the
    model id stays default (white); the full name is middle-truncated to
    `name_width` so long ids never wrap."""
    name = _truncate_middle(f"{provider_name}/{entry.id}", name_width)
    glyph = _FAVORITE_GLYPHS.get(entry.favorite)
    line = Text("  ")
    if glyph is not None:
        line.append(f"{glyph.plain} ", style=glyph.style)
    # Style the truncated name in place: the provider (up to the first
    # slash) gray, the model id default. A name truncated so hard that
    # no slash survives keeps the plain default color.
    provider, sep, model = name.partition("/")
    if sep:
        line.append(f"{provider}/", style=_PROVIDER_STYLE)
        line.append(model)
    else:
        line.append(name)
    return line


class AgentChainsScreen(ChangedHighlightMixin, ModalScreen["bool | None"]):
    """Per-role ordered model chains editor (modal screen)."""

    BINDINGS: ClassVar = [
        Binding("escape", "close", "Close", priority=True),
    ]

    DEFAULT_CSS = """
    AgentChainsScreen {
        align: center middle;
    }
    #ac-dialog {
        width: 110;
        max-width: 98%;
        height: 96%;
        padding: 1 2;
        background: $panel;
        border: thick $accent;
    }
    /* Until the first post-layout label refit: the on_mount refresh builds
    the option labels at the fallback widths (the lists have no render
    region yet), so painting that state shows wrapped names for a frame
    and then repaints — the blink on open. Opacity, NOT visibility:
    `visibility: hidden` makes Textual skip the subtree's layout entirely
    (zero regions), and the refit needs the real geometry. */
    #ac-dialog.ac-preparing {
        opacity: 0;
    }
    .ac-title {
        color: $accent;
        text-style: bold;
    }
    #ac-main {
        height: 1fr;
    }
    #ac-left {
        width: 48;
        max-width: 45%;
        margin-right: 2;
        height: 1fr;
        overflow-y: auto;
    }
    #ac-right {
        width: 1fr;
        height: 1fr;
    }
    .ac-group-head {
        height: auto;
        margin-top: 1;
    }
    .ac-role {
        width: 1fr;
        color: $accent;
        text-style: bold;
    }
    /* The "changed" marker (the shared $warning signal): the chain is a
       list, not a Select/Input/ToggleRow — the tint rides the role's
       header label, the same scheme as the ToggleRow rows. */
    .ac-role.changed {
        color: $warning;
    }
    .ac-group-head Button {
        height: 1;
        min-width: 5;
        width: auto;
        padding: 0 1;
        margin-left: 1;
    }
    .ac-group-list {
        height: auto;
        max-height: 3;
        min-height: 1;
        scrollbar-size: 0 0;
    }
    #ac-filter {
        height: 1;
    }
    #ac-models {
        height: 1fr;
        margin-top: 1;
    }
    #ac-status {
        height: auto;
        min-height: 1;
        color: $text-muted;
    }
    /* The FIXED bottom zone: the grey hint on the left (width 1fr
       absorbs the rest, pushing the column to the right edge) and the
       action column on the right — Cancel above Save. Same standard as
       #mc-btn-col in ModelCatalogScreen. */
    #ac-footer {
        height: auto;
        margin-top: 1;
        align-horizontal: right;
    }
    #ac-btn-col {
        width: auto;
        height: auto;
        margin-left: 1;
    }
    /* One blank line above Save pushes it a row below Cancel: the
       primary action is the lowest button, and since #ac-main absorbs
       the spare height of the dialog, the column (its bottom = Save)
       sits flush against the dialog's bottom edge. */
    #ac-btn-col #ac-save {
        margin-top: 1;
    }
    #ac-hint {
        width: 1fr;
        padding: 1 2 1 2;
        color: $text-disabled;
    }
    """

    def __init__(
        self,
        store: UserModelsStore | None = None,
        catalog: UserModelsConfig | None = None,
    ) -> None:
        super().__init__()
        self.store = store or UserModelsStore()
        # `catalog` is the SHARED in-memory config when the dialog is opened
        # from the provider catalog screen (its unsaved provider edits stay
        # authoritative and its later Save persists the chains too); without
        # one, the dialog works on its own freshly loaded copy.
        self.catalog: UserModelsConfig
        if catalog is not None:
            self.catalog = catalog
        else:
            self.catalog = self.store.load()
        # Working copy of the chains (role → ordered refs), seeded from the
        # catalog; mutated live, flushed into `catalog.defaults` on Save.
        # The SUBAGENT pseudo-role is excluded: its model slot is
        # PROJECT-level (`models["subagent"]`, edited in the project model
        # settings dialog), and its fallback is the parent run's model —
        # no user-level default chain exists for it (see
        # providers.resolve_subagent).
        self.chains: dict[AgentRole, list[ModelRef]] = {
            role: self.catalog.role_refs(role) for role in CHAIN_ROLES
        }
        # The saved chains at open time (a copy — `chains` mutates live):
        # the "changed" highlight compares against this snapshot.
        self._original_chains: dict[AgentRole, list[ModelRef]] = {
            role: list(refs) for role, refs in self.chains.items()
        }
        self._filter_text: str = ""
        self._selected_ref: ModelRef | None = None

    # -- compose ----------------------------------------------------------

    def compose(self) -> ComposeResult:
        with Vertical(id="ac-dialog", classes="ac-preparing"):
            yield Static(
                "Agent model chains — up to 3 models per agent role, in "
                "priority order (first = primary, the rest are availability "
                f"fallbacks). Stored in [b]{self.store.path.name}[/b] "
                "(user level).",
                classes="ac-title",
            )
            with Horizontal(id="ac-main"):
                with Vertical(id="ac-left"):
                    for role in CHAIN_ROLES:
                        with Horizontal(classes="ac-group-head"):
                            yield Static(
                                f"{role.value} · 0/{MAX_ROLE_DEFAULTS}",
                                id=f"ac-role-{role.value}",
                                classes="ac-role",
                            )
                            yield Button(
                                "Add", id=f"ac-add-{role.value}", classes="ac-add"
                            )
                            yield Button(
                                "Del", id=f"ac-del-{role.value}", classes="ac-del"
                            )
                        yield _FittingOptionList(
                            id=f"ac-list-{role.value}", classes="ac-group-list"
                        )
                with Vertical(id="ac-right"):
                    yield Input(
                        id="ac-filter",
                        placeholder="filter models… (substring, matches model and/or provider name)",
                    )
                    yield _FittingOptionList(id="ac-models")
            yield Static("", id="ac-status")
            # The FIXED bottom zone: the grey hint on the left, the
            # action column on the right — Cancel above the primary
            # Save (Save lowest, one blank row between).
            with Horizontal(id="ac-footer"):
                yield Static(
                    "esc — close without saving · pick a model on the right, "
                    "then its group's Add appends it to that agent's chain; "
                    "Del removes the highlighted entry of the group (with a "
                    "single entry, no highlighting needed). No "
                    "reordering: remove and re-add to change the order.",
                    id="ac-hint",
                )
                with Vertical(id="ac-btn-col"):
                    yield Button("Cancel", id="ac-cancel")
                    yield Button("Save", variant="primary", id="ac-save")

    # -- helpers ------------------------------------------------------------

    def _status(self, text: str) -> None:
        self.query_one("#ac-status", Static).update(text)

    def _all_models(self) -> list[tuple[Provider, ModelEntry]]:
        """Every catalog model as (provider, entry) pairs, in the catalog's
        favorite-tier display order (the same view order the catalog table
        uses — the stored order is never rewritten)."""
        pairs = [
            (provider, entry)
            for provider in self.catalog.providers
            for entry in provider.models
        ]
        return sorted(pairs, key=lambda pair: _model_sort_key(pair[1]))

    def _refresh_right(self) -> None:
        option_list = self.query_one("#ac-models", OptionList)
        # Remember the highlighted option (a refit-width rebuild — e.g. the
        # first layout pass or a terminal resize — must not silently drop
        # the user's picked model; a filtered-out one legitimately does).
        highlighted_id: str | None = None
        if option_list.highlighted is not None and option_list.highlighted < len(
            option_list.options
        ):
            highlighted_id = option_list.options[option_list.highlighted].id
        option_list.clear_options()
        needle = self._filter_text.casefold()
        # The glyph prefix ("❶ " / two spaces) occupies 2 cells before the
        # "provider/model" name.
        name_width = _label_width(option_list, _FALLBACK_RIGHT_WIDTH) - 2
        for provider, entry in self._all_models():
            if needle and needle not in f"{provider.name} {entry.id}".casefold():
                continue
            option_list.add_option(
                Option(
                    _model_label(entry, provider.name, name_width),
                    id=f"ref:{provider.name}/{entry.id}",
                )
            )
        # The rebuild drops the highlight — the picked model must not
        # survive invisibly (Add would use a stale, unlisted entry).
        self._selected_ref = None
        if highlighted_id is not None:
            for index, option in enumerate(option_list.options):
                if option.id == highlighted_id:
                    option_list.highlighted = index  # re-fires the handler
                    break

    def _refresh_group(self, role: AgentRole) -> None:
        refs = self.chains.get(role, [])
        option_list = self.query_one(f"#ac-list-{role.value}", OptionList)
        prev_highlight = option_list.highlighted
        option_list.clear_options()
        # No positional prefix (a leading number makes long ids wrap onto
        # a second line); the name is middle-truncated so it never wraps.
        name_width = _label_width(option_list, _FALLBACK_GROUP_WIDTH)
        for index, ref in enumerate(refs):
            name = _truncate_middle(str(ref), name_width)
            option_list.add_option(Option(name, id=f"{role.value}:{index}"))
        if prev_highlight is not None and prev_highlight < len(refs):
            option_list.highlighted = prev_highlight
        self.query_one(f"#ac-role-{role.value}", Static).update(
            f"{role.value} · {len(refs)}/{MAX_ROLE_DEFAULTS}"
        )

    def _refresh_all_groups(self) -> None:
        for role in CHAIN_ROLES:
            self._refresh_group(role)

    def _role_from_button(self, button_id: str | None, prefix: str) -> AgentRole | None:
        if not button_id or not button_id.startswith(prefix + "-"):
            return None
        role_value = button_id[len(prefix) + 1 :]
        return next((r for r in AgentRole if r.value == role_value), None)

    # -- changed markers ------------------------------------------------------

    def _sync_changed(self) -> None:
        """Mark the roles whose chain differs from the saved one (the
        shared "changed" highlight — the tint rides the role's header
        label, the ToggleRow scheme)."""
        self._apply_changed(
            {
                self.query_one(f"#ac-role-{role.value}", Static): (
                    self.chains.get(role, []) != self._original_chains.get(role, [])
                )
                for role in CHAIN_ROLES
            }
        )

    # -- lifecycle ------------------------------------------------------------

    def on_mount(self) -> None:
        if self.store.last_warning:
            self._status(f"⚠ {self.store.last_warning}")
        self._refresh_right()
        self._refresh_all_groups()
        # The refreshes above run before the first layout pass (the lists
        # still have no render region), so the labels are built at the
        # fallback widths; re-fit them once the layout is final even if no
        # Resize event arrives — and only then show the dialog (the
        # pre-layout paint is the reported blink).
        self.call_after_refresh(self._reveal)
        self.query_one("#ac-filter", Input).focus()

    def action_close(self) -> None:
        self.dismiss(None)

    def _reveal(self) -> None:
        """Re-fit the labels to the real render geometry (the on_mount
        refresh ran before the first layout pass) and only then show the
        dialog: the single visible paint already carries the final,
        fitted labels, so no delayed repaint is ever seen."""
        if not self.is_mounted:
            return
        self._lists_resized()
        self.query_one("#ac-dialog").remove_class("ac-preparing")

    @on(_FittingOptionList.WidthChanged)
    def _lists_resized(self) -> None:
        """A list's width changed (e.g. terminal resize): re-fit the
        middle-truncated labels of every list."""
        self._refresh_right()
        self._refresh_all_groups()

    # -- right-hand model list --------------------------------------------------

    @on(Input.Changed, "#ac-filter")
    def _filter_changed(self, event: Input.Changed) -> None:
        self._filter_text = event.value
        self._refresh_right()

    @on(OptionList.OptionHighlighted, "#ac-models")
    def _model_highlighted(self, event: OptionList.OptionHighlighted) -> None:
        option_id = event.option.id or ""
        if not option_id.startswith("ref:"):
            self._selected_ref = None
            return
        raw = option_id[len("ref:") :]
        provider, _, model = raw.partition("/")
        self._selected_ref = ModelRef(provider=provider, model=model)

    # -- chain editing ------------------------------------------------------------

    @on(Button.Pressed, ".ac-add")
    def _add_clicked(self, event: Button.Pressed) -> None:
        role = self._role_from_button(event.button.id or "", "ac-add")
        if role is not None:
            self._add_to_role(role)

    def _add_to_role(self, role: AgentRole) -> None:
        ref = self._selected_ref
        if ref is None:
            self._status("Select a model on the right first (click or arrow keys).")
            return
        refs = self.chains.setdefault(role, [])
        if ref in refs:
            self._status(f"✗ {ref} is already in the {role.value} chain")
            return
        if len(refs) >= MAX_ROLE_DEFAULTS:
            self._status(
                f"✗ the {role.value} chain is full ({MAX_ROLE_DEFAULTS} models "
                "max) — remove one before adding another"
            )
            return
        refs.append(ref)
        self._refresh_group(role)
        self._sync_changed()
        position = len(refs)
        note = "primary" if position == 1 else f"fallback #{position}"
        self._status(f"✓ {ref} added to {role.value} as {note}")

    @on(Button.Pressed, ".ac-del")
    def _del_clicked(self, event: Button.Pressed) -> None:
        role = self._role_from_button(event.button.id or "", "ac-del")
        if role is not None:
            self._remove_from_role(role)

    def _remove_from_role(self, role: AgentRole) -> None:
        option_list = self.query_one(f"#ac-list-{role.value}", OptionList)
        index = option_list.highlighted
        refs = self.chains.get(role, [])
        if index is None or not 0 <= index < len(refs):
            if len(refs) == 1:
                # A single-entry chain needs no highlight: the only option
                # is unambiguously the one the user wants gone (an
                # OptionList keeps `highlighted=None` until the user moves
                # onto the entry — Del must not demand a selection then).
                index = 0
            else:
                self._status(f"Select an entry in the {role.value} list first.")
                return
        removed = refs.pop(index)
        self._refresh_group(role)
        self._sync_changed()
        self._status(f"✓ {removed} removed from {role.value}")

    # -- save -----------------------------------------------------------------

    def _flush_chains(self) -> None:
        """Write the working chains into the catalog object: empty chains
        are absence (the slot is dropped, matching the on-load normalizer)."""
        for role in CHAIN_ROLES:
            refs = self.chains.get(role, [])
            if refs:
                self.catalog.defaults[role] = list(refs)
            else:
                self.catalog.defaults.pop(role, None)

    def _invalidate_app_caches(self) -> None:
        """Drop the app's per-role resolution caches after a save (same
        pattern as `_model_catalog_done` in actions_models.py). Duck-typed:
        the standalone debug app host has none of these methods."""
        app = self.app
        invalidate = getattr(app, "invalidate_resolved_configs", None)
        if not callable(invalidate):
            return
        before: dict[AgentRole, str] = {}
        snapshot = getattr(app, "_snapshot_model_keys", None)
        if callable(snapshot):
            before = cast("dict[AgentRole, str]", snapshot())
        invalidate()
        emit = getattr(app, "_emit_manual_model_change_events", None)
        if callable(emit):
            emit(before)
        refresh = getattr(app, "refresh_connection", None)
        if callable(refresh):
            refresh()
        status = getattr(app, "refresh_status", None)
        if callable(status):
            status()
        advance = getattr(app, "_advance", None)
        if callable(advance):
            advance()

    @on(Button.Pressed, "#ac-cancel")
    def _cancel(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed, "#ac-save")
    def _save(self) -> None:
        self._flush_chains()
        try:
            self.store.save(self.catalog)
        except OSError as e:
            self._status(f"✗ could not write {USER_MODELS_FILENAME}: {e}")
            return
        self._invalidate_app_caches()
        self.dismiss(True)
