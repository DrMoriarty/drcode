"""Tests for the agent model chains dialog (drcode.tui.agent_chains_dialog).

Runs the screen headlessly via textual's pilot: prefill from the stored
chains, the right-hand catalog list (favorites highlight + filter),
adding to / removing from the per-role chains (duplicate and 3-entry
limit included), the save path (ordered lists into the user models.json,
empty chains dropped) and the entry point from the provider catalog
screen's "Assign agents…" button.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from rich.text import Text
from textual.app import App
from textual.css.query import NoMatches
from textual.widgets import Button, Input, OptionList, Static

from drcode.providers import (
    AgentRole,
    ModelEntry,
    ModelRef,
    Provider,
    UserModelsConfig,
    UserModelsStore,
)
from drcode.tui.agent_chains_dialog import AgentChainsScreen
from drcode.tui.model_setup_app import ModelCatalogScreen


class _Host(App):
    """Minimal host pushing the chains screen (the palette entry point).

    Mirrors the app-level OptionList override from `tui/app.py` (`padding:
    0` on the list, `0 2` on the option component): that override is what
    decides the real render width of an option line, so the truncation
    regression test below is meaningless without it — a bare App silently
    gives OptionList its default geometry and the labels fit where the
    real app's don't."""

    CSS = """
    OptionList {
        padding: 0;
        & > .option-list--option { padding: 0 2 0 2; }
    }
    """

    def __init__(self, store: UserModelsStore) -> None:
        super().__init__()
        self._store = store

    def on_mount(self) -> None:
        self.push_screen(AgentChainsScreen(store=self._store))


class _CatalogHost(App):
    """Host pushing the provider catalog screen (its entry point)."""

    def __init__(self, store: UserModelsStore) -> None:
        super().__init__()
        self._store = store

    def on_mount(self) -> None:
        self.push_screen(ModelCatalogScreen(store=self._store))


def _seed_store(path: Path) -> UserModelsStore:
    """A catalog with two providers / three models (m2 is a tier-1
    favorite) and no chains yet."""
    store = UserModelsStore(path)
    store.save(
        UserModelsConfig(
            providers=[
                Provider(
                    name="alpha",
                    base_url="http://a/v1",
                    models=[ModelEntry(id="m1"), ModelEntry(id="m2", favorite=1)],
                ),
                Provider(
                    name="beta", base_url="http://b/v1", models=[ModelEntry(id="m3")]
                ),
            ]
        )
    )
    return store


def _right_list(screen: AgentChainsScreen) -> OptionList:
    return screen.query_one("#ac-models", OptionList)


def _group_list(screen: AgentChainsScreen, role: AgentRole) -> OptionList:
    return screen.query_one(f"#ac-list-{role.value}", OptionList)


def _status(screen: AgentChainsScreen) -> str:
    return str(screen.query_one("#ac-status", Static).render())


async def test_prefill_and_favorites_order(tmp_path: Path) -> None:
    """Stored chains prefill the left groups in order; the right list
    shows every catalog model (favorites first, same tier glyphs as the
    catalog table)."""
    path = tmp_path / "models.json"
    store = _seed_store(path)
    catalog = store.load()
    catalog.defaults[AgentRole.CODING] = [
        ModelRef(provider="alpha", model="m1"),
        ModelRef(provider="beta", model="m3"),
    ]
    store.save(catalog)
    async with _Host(store).run_test(size=(120, 56)) as pilot:
        await pilot.pause()
        screen = pilot.app.screen
        assert isinstance(screen, AgentChainsScreen)
        coding = _group_list(screen, AgentRole.CODING)
        texts = [str(option.prompt) for option in coding.options]
        assert texts == ["alpha/m1", "beta/m3"]
        header = screen.query_one("#ac-role-coding", Static)
        assert "2/3" in str(header.render())
        # Other roles start empty.
        assert _group_list(screen, AgentRole.RESEARCH).option_count == 0
        # Right list: favorite m2 first, then the rest alphabetically by
        # model id; the favorite row carries the tier glyph.
        right = _right_list(screen)
        labels = [option.id for option in right.options]
        assert labels == ["ref:alpha/m2", "ref:alpha/m1", "ref:beta/m3"]
        first_prompt = right.options[0].prompt
        assert isinstance(first_prompt, Text)
        assert "•" in first_prompt.plain and "alpha/m2" in first_prompt.plain
        # The glyph carries the favorite color ("• " prefix) and the
        # provider part ("alpha/", up to the first slash) is gray; the
        # model id stays default (white).
        assert [(s.start, s.end, s.style) for s in first_prompt.spans] == [
            (2, 4, "bold red"),
            (4, 10, "grey50"),
        ]
        assert "•" not in str(right.options[1].prompt)
        non_favorite = right.options[1].prompt
        assert isinstance(non_favorite, Text)
        # No favorite glyph here — only the gray provider span.
        assert [(s.start, s.end, s.style) for s in non_favorite.spans] == [
            (2, 8, "grey50")
        ]


async def test_long_names_middle_truncated_no_wrap(tmp_path: Path) -> None:
    """Long provider/model names are middle-truncated — in the right
    catalog list and in the per-agent group lists alike — so an option
    never wraps onto a second line. The fitting width is the list's REAL
    render width (`scrollable_content_region`), not the widget size:
    OptionList's border+padding eat 2 cells per side and the vertical
    scrollbar appears only once the options are added."""
    long_id = "a-very-long-model-identifier-that-would-wrap-in-a-narrow-column"
    exact_fallback = "api-copilot.x5.ru/x5-airun-medium-thinking"  # 42 chars
    path = tmp_path / "models.json"
    store = UserModelsStore(path)
    store.save(
        UserModelsConfig(
            providers=[
                Provider(
                    name="alpha",
                    base_url="http://a/v1",
                    models=[
                        ModelEntry(id=long_id),
                        ModelEntry(id=exact_fallback),
                    ],
                )
            ]
        )
    )
    catalog = store.load()
    catalog.defaults[AgentRole.CODING] = [
        ModelRef(provider="alpha", model=long_id),
        ModelRef(provider="alpha", model=exact_fallback),
    ]
    store.save(catalog)
    async with _Host(store).run_test(size=(110, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.screen
        assert isinstance(screen, AgentChainsScreen)
        right = _right_list(screen)
        group = _group_list(screen, AgentRole.CODING)
        # Ground truth for "no wrap": every option occupies exactly one
        # rendered line of its list.
        for option_list in (right, group):
            assert option_list.virtual_size.height == option_list.option_count
        label = str(right.options[0].prompt)
        # Fits the list's real render width and keeps BOTH ends visible
        # around the ellipsis.
        assert len(label) <= right.scrollable_content_region.width
        assert "…" in label
        assert label.startswith("  alpha/a-very-long")
        assert label.endswith("column")
        # Same treatment in the per-agent chain list (no positional
        # prefix — a number would make long ids wrap). The 42-char name
        # sits exactly at the pre-layout fallback width: it must still be
        # re-fitted to the (narrower) real render width after layout.
        group_label = str(group.options[0].prompt)
        assert len(group_label) <= group.scrollable_content_region.width
        assert "…" in group_label
        assert group_label.startswith("alpha/a-very-")
        assert group_label.endswith("-a-narrow-column")
        second_group_label = str(group.options[1].prompt)
        assert len(second_group_label) <= group.scrollable_content_region.width


async def test_dialog_hidden_until_first_label_refit(tmp_path: Path) -> None:
    """On open the dialog is painted transparent (ac-preparing): the
    on_mount refresh builds the labels at the fallback widths (no render
    region yet), so showing the dialog before the post-layout refit
    painted wrapped names for a frame and then repainted — the blink.
    After the first refit round the reveal class is gone (the dialog is
    never left stuck invisible) and every label fits on one line."""
    path = tmp_path / "models.json"
    store = _seed_store(path)
    async with _Host(store).run_test(size=(120, 56)) as pilot:
        screen = pilot.app.screen
        assert isinstance(screen, AgentChainsScreen)
        await pilot.pause()
        assert not screen.query_one("#ac-dialog").has_class("ac-preparing")
        right = _right_list(screen)
        group = _group_list(screen, AgentRole.CODING)
        for option_list in (right, group):
            if option_list.option_count:
                assert option_list.virtual_size.height == option_list.option_count


async def test_filter_narrows_model_list(tmp_path: Path) -> None:
    path = tmp_path / "models.json"
    store = _seed_store(path)
    async with _Host(store).run_test(size=(120, 56)) as pilot:
        await pilot.pause()
        screen = pilot.app.screen
        assert isinstance(screen, AgentChainsScreen)
        flt = screen.query_one("#ac-filter", Input)
        flt.value = "BET"  # case-insensitive provider-name match
        await pilot.pause()
        right = _right_list(screen)
        assert [option.id for option in right.options] == ["ref:beta/m3"]
        flt.value = "m1"  # model-name match
        await pilot.pause()
        assert [option.id for option in right.options] == ["ref:alpha/m1"]
        flt.value = "no-such-model"
        await pilot.pause()
        assert _right_list(screen).option_count == 0


async def test_add_to_chain_and_save(tmp_path: Path) -> None:
    """Highlighting a model on the right and pressing a group's Add
    appends it to that role's chain (insertion order); Save persists the
    ordered lists into the user models.json."""
    path = tmp_path / "models.json"
    store = _seed_store(path)
    async with _Host(store).run_test(size=(120, 56)) as pilot:
        await pilot.pause()
        screen = pilot.app.screen
        assert isinstance(screen, AgentChainsScreen)
        right = _right_list(screen)
        right.highlighted = 1  # alpha/m1
        await pilot.pause()
        await pilot.click("#ac-add-coding")
        await pilot.pause()
        right.highlighted = 0  # alpha/m2 (favorite, first row)
        await pilot.pause()
        # Second press via Button.press(): two pilot.click() calls on the
        # same button back to back are flaky — Button._on_click ignores a
        # click while the previous press's `-active` class (a 0.2 s real-
        # time effect) is still set, and pilot.pause() passes no real time.
        screen.query_one("#ac-add-coding", Button).press()
        await pilot.pause()
        texts = [str(o.prompt) for o in _group_list(screen, AgentRole.CODING).options]
        assert texts == ["alpha/m1", "alpha/m2"]
        assert "added to coding" in _status(screen)
        await pilot.click("#ac-save")
        await pilot.pause()
        data = json.loads(path.read_text())
        assert data["defaults"] == {
            "coding": ["alpha/m1", "alpha/m2"],
        }


async def test_add_requires_selected_model(tmp_path: Path) -> None:
    path = tmp_path / "models.json"
    store = _seed_store(path)
    async with _Host(store).run_test(size=(120, 56)) as pilot:
        await pilot.pause()
        screen = pilot.app.screen
        assert isinstance(screen, AgentChainsScreen)
        await pilot.click("#ac-add-coding")
        await pilot.pause()
        assert "Select a model" in _status(screen)
        assert _group_list(screen, AgentRole.CODING).option_count == 0


async def test_duplicate_add_rejected(tmp_path: Path) -> None:
    path = tmp_path / "models.json"
    store = _seed_store(path)
    async with _Host(store).run_test(size=(120, 56)) as pilot:
        await pilot.pause()
        screen = pilot.app.screen
        assert isinstance(screen, AgentChainsScreen)
        _right_list(screen).highlighted = 0
        await pilot.pause()
        await pilot.click("#ac-add-coding")
        await pilot.pause()
        screen.query_one("#ac-add-coding", Button).press()
        await pilot.pause()
        assert "already in the coding chain" in _status(screen)
        assert _group_list(screen, AgentRole.CODING).option_count == 1


async def test_limit_three_per_role(tmp_path: Path) -> None:
    """Adding a fourth model is forbidden with a clear message; the chain
    keeps exactly the first three entries in insertion order."""
    path = tmp_path / "models.json"
    store = UserModelsStore(path)
    store.save(
        UserModelsConfig(
            providers=[
                Provider(
                    name="alpha",
                    base_url="http://a/v1",
                    models=[ModelEntry(id="m1"), ModelEntry(id="m2", favorite=1)],
                ),
                Provider(
                    name="beta",
                    base_url="http://b/v1",
                    models=[ModelEntry(id="m3"), ModelEntry(id="m4")],
                ),
            ]
        )
    )
    async with _Host(store).run_test(size=(120, 56)) as pilot:
        await pilot.pause()
        screen = pilot.app.screen
        assert isinstance(screen, AgentChainsScreen)
        right = _right_list(screen)
        add = screen.query_one("#ac-add-tester", Button)
        for index in range(3):
            right.highlighted = index
            await pilot.pause()
            add.press()
            await pilot.pause()
        assert _group_list(screen, AgentRole.TESTER).option_count == 3
        # A fourth add (a model NOT yet in the chain) is rejected.
        right.highlighted = 3  # beta/m4
        await pilot.pause()
        add.press()
        await pilot.pause()
        assert "chain is full (3 models max)" in _status(screen)
        assert _group_list(screen, AgentRole.TESTER).option_count == 3
        await pilot.click("#ac-save")
        await pilot.pause()
        data = json.loads(path.read_text())
        assert data["defaults"]["tester"] == [
            "alpha/m2",
            "alpha/m1",
            "beta/m3",
        ]


async def test_remove_from_chain(tmp_path: Path) -> None:
    """Del removes the highlighted entry; the rest keep their insertion
    order."""
    path = tmp_path / "models.json"
    store = _seed_store(path)
    async with _Host(store).run_test(size=(120, 56)) as pilot:
        await pilot.pause()
        screen = pilot.app.screen
        assert isinstance(screen, AgentChainsScreen)
        right = _right_list(screen)
        right.highlighted = 1  # alpha/m1
        await pilot.pause()
        await pilot.click("#ac-add-coding")
        await pilot.pause()
        right.highlighted = 0  # alpha/m2
        await pilot.pause()
        # Second press via Button.press() — same-button double pilot.click
        # can be swallowed inside the 0.2 s `-active` debounce (see
        # test_add_to_chain_and_save).
        screen.query_one("#ac-add-coding", Button).press()
        await pilot.pause()
        # Nothing highlighted in the group list yet → a hint, no removal.
        await pilot.click("#ac-del-coding")
        await pilot.pause()
        assert "Select an entry" in _status(screen)
        coding = _group_list(screen, AgentRole.CODING)
        assert coding.option_count == 2
        coding.highlighted = 0  # alpha/m1 (primary)
        await pilot.pause()
        screen.query_one("#ac-del-coding", Button).press()
        await pilot.pause()
        assert "removed" in _status(screen)
        texts = [str(o.prompt) for o in coding.options]
        assert texts == ["alpha/m2"]


async def test_remove_single_entry_without_highlight(tmp_path: Path) -> None:
    """A single-entry chain needs no highlighting: Del removes the only
    entry even when the group list was never focused (an OptionList keeps
    `highlighted=None` until the user moves onto an option). With two or
    more entries and no highlight Del still refuses."""
    path = tmp_path / "models.json"
    store = _seed_store(path)
    catalog = store.load()
    catalog.defaults[AgentRole.CODING] = [ModelRef(provider="alpha", model="m1")]
    catalog.defaults[AgentRole.RESEARCH] = [
        ModelRef(provider="alpha", model="m1"),
        ModelRef(provider="beta", model="m3"),
    ]
    store.save(catalog)
    async with _Host(store).run_test(size=(120, 56)) as pilot:
        await pilot.pause()
        screen = pilot.app.screen
        assert isinstance(screen, AgentChainsScreen)
        # Single-entry chain: no highlight → Del still removes it.
        assert _group_list(screen, AgentRole.CODING).highlighted is None
        await pilot.click("#ac-del-coding")
        await pilot.pause()
        assert "removed" in _status(screen)
        assert _group_list(screen, AgentRole.CODING).option_count == 0
        # Multi-entry chain, nothing highlighted → the hint, no removal.
        assert _group_list(screen, AgentRole.RESEARCH).highlighted is None
        await pilot.click("#ac-del-research")
        await pilot.pause()
        assert "Select an entry" in _status(screen)
        assert _group_list(screen, AgentRole.RESEARCH).option_count == 2
        # Saving now persists only the untouched research chain.
        await pilot.click("#ac-save")
        await pilot.pause()
        data = json.loads(path.read_text())
        assert data["defaults"] == {"research": ["alpha/m1", "beta/m3"]}


async def test_save_drops_emptied_chain(tmp_path: Path) -> None:
    """Removing every entry of a prefilled chain and saving drops the
    role's slot entirely (empty chain = absence)."""
    path = tmp_path / "models.json"
    store = _seed_store(path)
    catalog = store.load()
    catalog.defaults[AgentRole.RESEARCH] = [ModelRef(provider="beta", model="m3")]
    store.save(catalog)
    async with _Host(store).run_test(size=(120, 56)) as pilot:
        await pilot.pause()
        screen = pilot.app.screen
        assert isinstance(screen, AgentChainsScreen)
        research = _group_list(screen, AgentRole.RESEARCH)
        research.highlighted = 0
        await pilot.pause()
        await pilot.click("#ac-del-research")
        await pilot.pause()
        await pilot.click("#ac-save")
        await pilot.pause()
        data = json.loads(path.read_text())
        assert data.get("defaults", {}) == {}


async def test_escape_closes_without_saving(tmp_path: Path) -> None:
    path = tmp_path / "models.json"
    store = _seed_store(path)
    async with _Host(store).run_test(size=(120, 56)) as pilot:
        await pilot.pause()
        screen = pilot.app.screen
        assert isinstance(screen, AgentChainsScreen)
        _right_list(screen).highlighted = 0
        await pilot.pause()
        await pilot.click("#ac-add-coding")
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()
        data = json.loads(path.read_text())
        assert data.get("defaults", {}) == {}


async def test_opened_from_catalog_screen_shares_catalog(tmp_path: Path) -> None:
    """The "Assign agents…" button opens the chains dialog over the
    catalog screen's in-memory catalog; the dialog's Save persists the
    chains (together with the shared catalog object), and the catalog
    screen's own Save keeps them."""
    path = tmp_path / "models.json"
    store = _seed_store(path)
    async with _CatalogHost(store).run_test(size=(120, 56)) as pilot:
        await pilot.pause()
        catalog_screen = pilot.app.screen
        assert isinstance(catalog_screen, ModelCatalogScreen)
        await pilot.click("#mc-assign-agents")
        await pilot.pause()
        screen = pilot.app.screen
        assert isinstance(screen, AgentChainsScreen)
        # The dialog edits the SAME catalog object the catalog screen holds.
        assert screen.catalog is catalog_screen.catalog
        _right_list(screen).highlighted = 2  # beta/m3
        await pilot.pause()
        await pilot.click("#ac-add-compaction")
        await pilot.pause()
        await pilot.click("#ac-save")
        await pilot.pause()
        # Back on the catalog screen after the dialog closed.
        assert isinstance(pilot.app.screen, ModelCatalogScreen)
        data = json.loads(path.read_text())
        assert data["defaults"] == {"compaction": ["beta/m3"]}
        # The catalog screen's Save must not clobber the saved chains.
        await pilot.click("#mc-save")
        await pilot.pause()
        data = json.loads(path.read_text())
        assert data["defaults"] == {"compaction": ["beta/m3"]}


async def test_footer_button_column_layout(tmp_path: Path) -> None:
    """The footer keeps the standard action-button layout (same as
    #mc-btn-col in ModelCatalogScreen): a Horizontal footer with the grey
    hint on the left and a vertical button column on the right — Cancel
    above the primary Save, one blank row between them, Save the lowest
    child of the column (flush with the dialog's bottom edge, since
    #ac-main absorbs the spare height)."""
    from textual.containers import Horizontal, Vertical

    path = tmp_path / "models.json"
    store = _seed_store(path)
    async with _Host(store).run_test(size=(120, 56)) as pilot:
        await pilot.pause()
        screen = pilot.app.screen
        assert isinstance(screen, AgentChainsScreen)
        footer = screen.query_one("#ac-footer")
        assert type(footer) is Horizontal
        children = list(footer.children)
        # Hint on the left, the button column last (rightmost).
        assert isinstance(children[0], Static)
        assert children[0].id == "ac-hint"
        column = children[-1]
        assert isinstance(column, Vertical)
        assert [w.id for w in column.children] == ["ac-cancel", "ac-save"]
        save = screen.query_one("#ac-save", Button)
        # Save is the LAST child of the column → the lowest button.
        assert column.children[-1] is save
        assert save.variant == "primary"
        # One-row gap between Cancel and Save.
        assert save.styles.margin.top == 1
        # The column is right-aligned: the lowest button's right edge is
        # flush with the footer's content edge.
        assert save.region.right == footer.content_region.right


async def test_add_button_ids_cover_all_roles(tmp_path: Path) -> None:
    """Every chain role group carries its Add/Del buttons (the ids the
    handlers dispatch on). The SUBAGENT pseudo-role has no group: its
    model slot is project-level, no user-level chain exists for it."""
    path = tmp_path / "models.json"
    store = _seed_store(path)
    async with _Host(store).run_test(size=(120, 56)) as pilot:
        await pilot.pause()
        screen = pilot.app.screen
        assert isinstance(screen, AgentChainsScreen)
        for role in AgentRole:
            if role is AgentRole.SUBAGENT:
                with pytest.raises(NoMatches):
                    screen.query_one(f"#ac-add-{role.value}", Button)
                continue
            assert screen.query_one(f"#ac-add-{role.value}", Button)
            assert screen.query_one(f"#ac-del-{role.value}", Button)
            assert screen.query_one(f"#ac-list-{role.value}", OptionList)
