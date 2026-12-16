"""The principles interface layer: the sidebar PRINCIPLES section, the
full-screen PrinciplesScreen and the app-level entry.

Covers: the PRINCIPLES block sitting ABOVE the GOALS section (only the
principles in force — accepted and under_review — listed and visually
distinct, deprecated/proposed hidden), the row-click routing into the
PrinciplesScreen focused on that principle, the screen's full-status
list (deprecated included), the view+edit panel (body save through the
store), the status buttons (accept / under review / deprecated /
restore-to-proposed) with a service event per mutation into the viewed
task's chat, and the never-fatal contract: a missing or corrupted
principle file degrades to a dropped entry, never a crash.
"""

from __future__ import annotations

from itertools import pairwise

from textual.containers import Vertical
from textual.widgets import Button, ListView, TextArea

from drcode.models import PrincipleStatus, TaskKind
from drcode.settings import PrinciplesMode
from drcode.tui.app import DrCodeApp
from drcode.tui.principles_screen import PrinciplesScreen
from drcode.tui.sidebar import TaskItem
from tests.network_mocks import wait_until


async def _started(app: DrCodeApp, pilot) -> None:
    # Skip the first-start setup dialog (no model configured in tests).
    await pilot.press("escape")
    await pilot.pause()


def _principle_rows(app: DrCodeApp) -> dict[str, TaskItem]:
    """Live principle rows of the sidebar by principle id (headers and
    the open-row excluded)."""
    return {
        w.principle_id: w
        for w in app.sidebar.children
        if isinstance(w, TaskItem) and w.principle_id
    }


def _headers(app: DrCodeApp) -> dict[str, int]:
    """Positions of the section headers within the sidebar's live rows."""
    positions: dict[str, int] = {}
    for index, w in enumerate(app.sidebar.children):
        if isinstance(w, TaskItem) and w.section:
            positions.setdefault(w.section, index)
    return positions


def _open_screen(app: DrCodeApp, principle_id: str | None = None) -> PrinciplesScreen:
    app.action_open_principles(principle_id)
    screen = app.screen
    assert isinstance(screen, PrinciplesScreen)
    return screen


def _screen_ready(app: DrCodeApp) -> bool:
    """True once the PrinciplesScreen is active AND its list has composed
    with the cursor on a row (both ride call_after_refresh / a rebuild
    worker — a bare pause() can lose that race under load)."""
    screen = app.screen
    if not isinstance(screen, PrinciplesScreen):
        return False
    listing = screen.query("#principles-list")
    first = listing.first() if listing else None
    return (
        isinstance(first, ListView)
        and bool(first.children)
        and first.highlighted_child is not None
    )


# -- sidebar PRINCIPLES section ----------------------------------------------------


async def test_sidebar_principles_block_above_goals(app: DrCodeApp) -> None:
    async with app.run_test() as pilot:
        await _started(app, pilot)
        accepted = app.manager.principles.create(
            "Small PRs", status=PrincipleStatus.ACCEPTED
        )
        review = app.manager.principles.create(
            "Event sourcing", status=PrincipleStatus.UNDER_REVIEW
        )
        app.manager.principles.create("Old rule", status=PrincipleStatus.DEPRECATED)
        app.manager.principles.create("Draft rule")
        app.manager.goals.create("Release 1.0")
        app.refresh_sidebar()
        await pilot.pause()

        positions = _headers(app)
        # The block exists, sits ABOVE GOALS and above every pipeline section.
        assert "PRINCIPLES" in positions
        assert "GOALS" in positions
        assert positions["PRINCIPLES"] < positions["GOALS"]
        for section, pos in positions.items():
            if section not in ("PRINCIPLES", "GOALS"):
                assert positions["PRINCIPLES"] < pos

        # The block starts COLLAPSED: only the "+"-marked header renders.
        assert "PRINCIPLES" in app._collapsed_sections
        assert not _principle_rows(app)
        header = next(
            w
            for w in app.sidebar.children
            if isinstance(w, TaskItem) and w.section == "PRINCIPLES"
        )
        assert header.text.lstrip().startswith("+")

        # Expanding (the explicit user toggle) lists the principles.
        app.toggle_sidebar_section("PRINCIPLES")
        await pilot.pause()
        rows = _principle_rows(app)
        # Only the principles in force are listed...
        assert set(rows) == {accepted.id, review.id}
        # ...and they are visually distinct (marker color + review suffix).
        assert "[green]§[/]" in rows[accepted.id].text
        assert "[yellow]§[/]" in rows[review.id].text
        assert "· review" in rows[review.id].text
        assert "review" not in rows[accepted.id].text


async def test_sidebar_principles_block_hidden_when_empty(app: DrCodeApp) -> None:
    async with app.run_test() as pilot:
        await _started(app, pilot)
        app.refresh_sidebar()
        await pilot.pause()
        assert "PRINCIPLES" not in _headers(app)
        # The first principle makes the block appear — no restart needed.
        app.manager.principles.create("First rule", status=PrincipleStatus.ACCEPTED)
        app.refresh_sidebar()
        await pilot.pause()
        assert "PRINCIPLES" in _headers(app)


async def test_sidebar_principles_mode_on_visible_when_empty(app: DrCodeApp) -> None:
    """ON keeps the block visible over an EMPTY registry: header
    `PRINCIPLES (0)` plus the `→ all principles…` entry row render, so
    the management screen stays reachable (the GOALS-block analogue)."""
    async with app.run_test() as pilot:
        await _started(app, pilot)
        app.settings.principles_mode = PrinciplesMode.ON
        app.refresh_sidebar()
        await pilot.pause()

        positions = _headers(app)
        assert "PRINCIPLES" in positions
        assert "GOALS" in positions
        assert positions["PRINCIPLES"] < positions["GOALS"]

        # The block starts COLLAPSED: the "+"-marked header renders, no
        # open-row and no principle rows until the user expands it.
        header = next(
            w
            for w in app.sidebar.children
            if isinstance(w, TaskItem) and w.section == "PRINCIPLES"
        )
        assert "PRINCIPLES (0)" in header.text
        assert header.text.lstrip().startswith("+")
        assert not _principle_rows(app)
        assert not [
            w
            for w in app.sidebar.children
            if isinstance(w, TaskItem) and w.principles_open
        ]

        # Expanding reveals the `→ all principles…` entry row (the
        # management screen stays reachable — the GOALS-block analogue).
        app.toggle_sidebar_section("PRINCIPLES")
        await pilot.pause()
        open_rows = [
            w
            for w in app.sidebar.children
            if isinstance(w, TaskItem) and w.principles_open
        ]
        assert len(open_rows) == 1
        assert "→ all principles…" in open_rows[0].text
        # No principle rows: the registry is empty.
        assert not _principle_rows(app)


async def test_sidebar_principles_mode_off_hidden_despite_registry(
    app: DrCodeApp,
) -> None:
    """OFF hides the block entirely, even with principles in the
    registry (the digest and the screen entry are both off)."""
    async with app.run_test() as pilot:
        await _started(app, pilot)
        app.manager.principles.create("Small PRs", status=PrincipleStatus.ACCEPTED)
        app.settings.principles_mode = PrinciplesMode.OFF
        app.refresh_sidebar()
        await pilot.pause()

        assert "PRINCIPLES" not in _headers(app)
        assert not _principle_rows(app)
        assert not [
            w
            for w in app.sidebar.children
            if isinstance(w, TaskItem) and w.principles_open
        ]


async def test_sidebar_principle_click_opens_screen_focused(app: DrCodeApp) -> None:
    async with app.run_test() as pilot:
        await _started(app, pilot)
        target = app.manager.principles.create(
            "Small PRs", status=PrincipleStatus.ACCEPTED
        )
        app.manager.principles.create(
            "Event sourcing", status=PrincipleStatus.UNDER_REVIEW
        )
        app.refresh_sidebar()
        await pilot.pause()
        # The block starts collapsed — expand it to reach the rows.
        app.toggle_sidebar_section("PRINCIPLES")
        await pilot.pause()

        row = _principle_rows(app)[target.id]
        # The same routing the real click takes (on_list_view_selected).
        index = app.sidebar.children.index(row)
        app.on_list_view_selected(ListView.Selected(app.sidebar, row, index))
        await wait_until(lambda: _screen_ready(app), pilot=pilot)
        await pilot.pause()
        screen = app.screen
        assert isinstance(screen, PrinciplesScreen)
        # The panel loaded the clicked principle, not the first row.
        assert screen._panel_id == target.id


# -- PrinciplesScreen -----------------------------------------------------------------


async def test_screen_action_buttons_vertical_column_save_bottom(
    app: DrCodeApp,
) -> None:
    """The detail pane's footer is a vertical column docked to the
    bottom edge and aligned to the right (the #mc-btn-col pattern):
    the four status buttons on top, the primary Save at the very
    bottom, one blank line between the buttons."""
    async with app.run_test() as pilot:
        await _started(app, pilot)
        principle = app.manager.principles.create("Small PRs")
        screen = _open_screen(app, principle.id)
        await wait_until(lambda: _screen_ready(app), pilot=pilot)
        await pilot.pause()

        container = screen.query_one("#principles-detail-buttons")
        assert isinstance(container, Vertical)
        assert container.styles.dock == "bottom"
        buttons = list(container.query(Button))
        assert [b.id for b in buttons] == [
            "principles-status-accept",
            "principles-status-review",
            "principles-status-deprecate",
            "principles-status-restore",
            "principles-detail-save",
        ]
        save = buttons[-1]
        assert save.variant == "primary"
        # Right-aligned: Save's right edge matches the container's.
        assert (
            save.region.x + save.region.width
            == container.region.x + container.region.width
        )
        # Save pressed to the docked container's bottom edge.
        assert (
            save.region.y + save.region.height
            == container.region.y + container.region.height
        )
        # Exactly one blank line between every pair of buttons.
        for prev, cur in pairwise(buttons):
            assert cur.region.y == prev.region.y + prev.region.height + 1


async def test_screen_lists_all_statuses_including_deprecated(app: DrCodeApp) -> None:
    async with app.run_test() as pilot:
        await _started(app, pilot)
        ids = {
            p.id
            for p in (
                app.manager.principles.create("A", status=PrincipleStatus.ACCEPTED),
                app.manager.principles.create("B", status=PrincipleStatus.UNDER_REVIEW),
                app.manager.principles.create("C"),
                app.manager.principles.create("D", status=PrincipleStatus.DEPRECATED),
            )
        }
        screen = _open_screen(app)
        await wait_until(lambda: _screen_ready(app), pilot=pilot)
        await pilot.pause()
        listing = screen.query_one("#principles-list", ListView)
        listed = {
            child.principle_id
            for child in listing.children
            if isinstance(child, TaskItem)
        }
        # The screen is the full registry: deprecated and proposed included
        # (the sidebar shows only the first two statuses).
        assert listed == ids


async def test_screen_edit_body_saves_and_logs_event(app: DrCodeApp) -> None:
    async with app.run_test() as pilot:
        await _started(app, pilot)
        principle = app.manager.principles.create(
            "Small PRs", body="original body", status=PrincipleStatus.ACCEPTED
        )
        task = app.manager.create("viewer", "x", kind=TaskKind.RESEARCH)
        app.view_task(task.id)
        screen = _open_screen(app, principle.id)
        await wait_until(lambda: _screen_ready(app), pilot=pilot)
        await pilot.pause()

        body = screen.query_one("#principles-detail-body", TextArea)
        assert body.text == "original body"
        body.load_text("edited body")
        await pilot.pause()
        # Save enabled only while the text differs from the baseline.
        assert not screen.query_one("#principles-detail-save", Button).disabled
        screen.query_one("#principles-detail-save", Button).press()
        await pilot.pause()

        stored = app.manager.principles.get(principle.id)
        assert stored.body == "edited body"
        events = [e for e in task.events if e.kind == "principles"]
        assert len(events) == 1
        assert "текст обновлён" in events[0].text
        assert principle.id in events[0].text


async def test_screen_status_buttons_mutate_store_and_log_events(
    app: DrCodeApp,
) -> None:
    async with app.run_test() as pilot:
        await _started(app, pilot)
        principle = app.manager.principles.create("Small PRs")
        task = app.manager.create("viewer", "x", kind=TaskKind.RESEARCH)
        app.view_task(task.id)
        screen = _open_screen(app, principle.id)
        await wait_until(lambda: _screen_ready(app), pilot=pilot)
        await pilot.pause()

        # proposed: accept/review/deprecate enabled, "Вернуть" is a no-op
        # on the draft state and therefore disabled.
        assert not screen.query_one("#principles-status-accept", Button).disabled
        assert screen.query_one("#principles-status-restore", Button).disabled

        screen.query_one("#principles-status-accept", Button).press()
        await pilot.pause()
        assert (
            app.manager.principles.get(principle.id).status is PrincipleStatus.ACCEPTED
        )
        # A status button is disabled while the principle already carries
        # that status — "accept" goes dark after accepting.
        assert screen.query_one("#principles-status-accept", Button).disabled
        assert not screen.query_one("#principles-status-review", Button).disabled
        assert not screen.query_one("#principles-status-restore", Button).disabled

        screen.query_one("#principles-status-review", Button).press()
        await pilot.pause()
        assert (
            app.manager.principles.get(principle.id).status
            is PrincipleStatus.UNDER_REVIEW
        )

        screen.query_one("#principles-status-deprecate", Button).press()
        await pilot.pause()
        assert (
            app.manager.principles.get(principle.id).status
            is PrincipleStatus.DEPRECATED
        )

        screen.query_one("#principles-status-restore", Button).press()
        await pilot.pause()
        assert (
            app.manager.principles.get(principle.id).status is PrincipleStatus.PROPOSED
        )

        events = [e for e in task.events if e.kind == "principles"]
        assert len(events) == 4
        assert "→ accepted" in events[0].text
        assert "→ under_review" in events[1].text
        assert "→ deprecated" in events[2].text
        assert "→ proposed" in events[3].text
        # Status moves are VOLATILE: only the sidecar is rewritten, the
        # tracked principle file stays byte-identical.
        assert app.manager.principles._state_path(principle.id).exists()


async def test_screen_survives_missing_and_corrupted_files(app: DrCodeApp) -> None:
    async with app.run_test() as pilot:
        await _started(app, pilot)
        doomed = app.manager.principles.create(
            "Vanished", status=PrincipleStatus.ACCEPTED
        )
        corrupted = app.manager.principles.create(
            "Broken", status=PrincipleStatus.ACCEPTED
        )
        survivor = app.manager.principles.create(
            "Solid", status=PrincipleStatus.UNDER_REVIEW
        )
        # A hand-deleted file and a hand-corrupted one: the store's load
        # contract (never fatal) must hold through the sidebar AND the screen.
        (app.project_root / ".drcode" / "architecture" / f"{doomed.id}.json").unlink()
        (
            app.project_root / ".drcode" / "architecture" / f"{corrupted.id}.json"
        ).write_text("{not json")

        app.refresh_sidebar()
        await pilot.pause()
        app.toggle_sidebar_section("PRINCIPLES")
        await pilot.pause()
        rows = _principle_rows(app)
        assert set(rows) == {survivor.id}

        screen = _open_screen(app)
        await wait_until(lambda: _screen_ready(app), pilot=pilot)
        await pilot.pause()
        listing = screen.query_one("#principles-list", ListView)
        listed = {
            child.principle_id
            for child in listing.children
            if isinstance(child, TaskItem)
        }
        assert listed == {survivor.id}
        # The corrupted file is parked as .json.bak, never deleted.
        assert (
            app.project_root / ".drcode" / "architecture" / f"{corrupted.id}.json.bak"
        ).exists()
