"""The Skills tab of the "Agent runtime…" dialog (stage 2 of the custom
skills feature).

Covers the tab layout itself (General keeps every old widget and is the
default tab), the rendering of the discovered skills (source labels,
descriptions, the shadowed/invalid/scripts warnings), the per-role
toggles (research/coder/tester) bound to the dialog's DRAFT —
persisted only by the shared Apply button, discarded by Cancel — the
"Refresh list" re-scan, the empty state and the corrupted-settings.json
degradation (a broken file must never crash the dialog, principle
0c5910b6).
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import cast

import pytest
from textual.containers import Vertical
from textual.pilot import Pilot
from textual.widgets import Button, Label, RadioButton, Static, TabbedContent

from drcode.settings import ProjectSettingsStore
from drcode.skills import SKILL_FILENAME
from drcode.tui.app import DrCodeApp
from drcode.tui.skill_install_dialog import SkillInstallDialog
from drcode.tui.task_settings_dialog import AgentRuntimeDialog, DialogScroll

# The General-tab widget ids that MUST survive the tab refactor untouched.
GENERAL_WIDGET_IDS = (
    "#ts-subagents-coder",
    "#ts-subagents-researcher",
    "#ts-web-fetch-mode",
    "#ts-web-fetch-allow",
    "#ts-web-fetch-block",
    "#ts-code-index-mode",
    "#ts-eviction-hint",
    "#ts-auto-unload",
    "#ts-thinking-keep",
    "#ts-todo-tail",
    "#ts-compaction-resume",
    "#ts-background-compaction",
    "#ts-verification",
    "#ts-dev-rounds",
    "#ts-nudge",
    "#ts-esc-abort",
    "#ts-agent-drafts",
    "#ts-generate-titles",
    "#ts-task-sizer",
    "#ts-redact-secrets",
)

GENERAL_SECTIONS = [
    "Subagents",
    "Research web fetch",
    "Code index",
    "Context management",
    "Testing",
    "Agent behavior",
]


def make_skill(
    base: Path,
    name: str,
    *,
    description: str = "does things",
    frontmatter: bool = True,
    scripts: bool = False,
) -> Path:
    """Create a skill folder `<base>/<name>/SKILL.md` (+ a script file)."""
    folder = base / name
    folder.mkdir(parents=True)
    body = (
        f"---\nname: {name}\ndescription: {description}\n---\n\n"
        f"# {name}\n\nInstructions.\n"
        if frontmatter
        else f"# {name}\n\nNo frontmatter here.\n"
    )
    (folder / SKILL_FILENAME).write_text(body)
    if scripts:
        (folder / "bin").mkdir()
        (folder / "bin" / "run.py").write_text("print('hi')\n")
    return folder


def project_skills_dir(project_root: Path) -> Path:
    return project_root / ".drcode" / "skills"


async def open_runtime_dialog(app: DrCodeApp, pilot: Pilot) -> AgentRuntimeDialog:
    app.action_open_agent_runtime()
    await pilot.pause()
    dialog = app.screen
    assert isinstance(dialog, AgentRuntimeDialog)
    return dialog


async def wait_for_skills(dialog: AgentRuntimeDialog, count: int) -> None:
    """Wait until the off-loop skills scan has delivered `count` skills
    and their rows are mounted (the scan runs in a worker thread)."""
    for _ in range(500):
        await asyncio.sleep(0.01)
        rows = list(dialog.query("#ts-skills-list .ts-skill").results(Vertical))
        if len(dialog._skills) == count and len(rows) == count:
            await asyncio.sleep(0.01)
            return
    pytest.fail(f"skills scan did not settle at {count} skills")


# -- tab layout ---------------------------------------------------------------


async def test_dialog_has_general_and_skills_tabs_general_is_default(
    app: DrCodeApp, project_root: Path
) -> None:
    async with app.run_test() as pilot:
        await pilot.press("escape")  # skip the first-start setup dialog
        await pilot.pause()
        dialog = await open_runtime_dialog(app, pilot)
        tabs = dialog.query_one("#ts-tabs", TabbedContent)
        assert tabs.active == "ts-tab-general"  # General opens by default
        assert dialog.query_one("#ts-tab-general")
        assert dialog.query_one("#ts-tab-skills")
        # Save/Cancel and the title sit OUTSIDE the tabs.
        dialog.query_one("#ts-apply", Button)
        dialog.query_one("#ts-cancel", Button)
        dialog.query_one("#ts-title", Static)


async def test_footer_button_column_in_runtime_dialog(
    app: DrCodeApp, project_root: Path
) -> None:
    """The runtime dialog shares the base footer: a vertical button
    column on the right (Cancel above Apply, Apply the lowest row) with
    the esc-note staying in the footer outside the column."""
    from textual.containers import Horizontal, Vertical

    async with app.run_test() as pilot:
        await pilot.press("escape")  # skip the first-start setup dialog
        await pilot.pause()
        dialog = await open_runtime_dialog(app, pilot)
        col = dialog.query_one("#ts-buttons", Vertical)
        assert [b.id for b in col.query(Button)] == ["ts-cancel", "ts-apply"]
        footer = dialog.query_one("#ts-footer", Horizontal)
        assert col.parent is footer
        assert dialog.query_one("#ts-esc-note").parent is footer
        apply_btn = dialog.query_one("#ts-apply", Button)
        cancel_btn = dialog.query_one("#ts-cancel", Button)
        assert apply_btn.region.y == cancel_btn.region.y + 2
        assert (
            apply_btn.region.y + apply_btn.region.height
            == dialog.query_one("#ts-dialog").content_region.bottom
        )


async def test_general_tab_keeps_every_old_widget_and_section(
    app: DrCodeApp, project_root: Path
) -> None:
    from textual.widgets import Label

    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        dialog = await open_runtime_dialog(app, pilot)
        for selector in GENERAL_WIDGET_IDS:
            assert dialog.query_one(selector), f"missing {selector}"
        sections = [
            str(cast(Label, label).render())
            for label in dialog.query(".ts-section").results(Label)
        ]
        assert sections == GENERAL_SECTIONS


# -- skills rendering ----------------------------------------------------------


async def test_skills_rows_render_with_source_description_and_scripts_warning(
    app: DrCodeApp, project_root: Path, user_config_dir: Path
) -> None:
    make_skill(
        project_skills_dir(project_root),
        "deploy",
        description="deploys the stack",
        scripts=True,
    )
    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        dialog = await open_runtime_dialog(app, pilot)
        await wait_for_skills(dialog, 1)
        texts = [
            str(cast(Label, label).render())
            for label in dialog.query(".ts-skill *").results(Label)
        ]
        joined = "\n".join(texts)
        assert "deploy" in joined
        assert "project" in joined  # the source column
        assert "deploys the stack" in joined
        assert "run_bash" in joined  # the scripts warning
        # The paths line names both catalogs.
        paths = str(dialog.query_one("#ts-skills-paths", Static).render())
        assert str(project_skills_dir(project_root)) in paths
        assert str(user_config_dir / "skills") in paths
        # Three role checkboxes per skill.
        checks = list(dialog.query(".ts-skill-check").results(RadioButton))
        assert len(checks) == 3


async def test_shadowed_and_invalid_skills_show_blocked_checkboxes(
    app: DrCodeApp, project_root: Path, user_config_dir: Path
) -> None:
    # A project skill shadowing a same-name global one, an invalid
    # (frontmatter-less) one and a plain valid one.
    make_skill(project_skills_dir(project_root), "deploy")
    make_skill(user_config_dir / "skills", "deploy", description="global deploy")
    make_skill(project_skills_dir(project_root), "broken", frontmatter=False)
    make_skill(project_skills_dir(project_root), "healthy")
    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        dialog = await open_runtime_dialog(app, pilot)
        await wait_for_skills(dialog, 4)
        # Locate rows by their name label (order is name-sorted within a
        # source, project before global).
        rows = list(dialog.query("#ts-skills-list .ts-skill").results(Vertical))
        assert len(rows) == 4

        def row_of(fragment: str) -> Vertical:
            for row in rows:
                if fragment in str(
                    cast(Label, row.query(".ts-skill-name").first()).render()
                ):
                    return row
            pytest.fail(f"no row matching {fragment!r}")

        project_deploy = row_of("deploy — project")
        global_deploy = row_of("deploy — global")
        broken = row_of("broken")
        healthy = row_of("healthy")
        for check in project_deploy.query(".ts-skill-check").results(RadioButton):
            assert check.disabled is False
        # The shadowed global: rendered with a shadowed note and
        # disabled checkboxes.
        assert any(
            "shadowed" in str(cast(Label, l).render())
            for l in global_deploy.query("Label").results(Label)
        )
        for check in global_deploy.query(".ts-skill-check").results(RadioButton):
            assert check.disabled is True
        # The invalid skill: rendered with its error and blocked checkboxes.
        assert any(
            "invalid" in str(cast(Label, l).render())
            for l in broken.query("Label").results(Label)
        )
        for check in broken.query(".ts-skill-check").results(RadioButton):
            assert check.disabled is True
        # The valid skill stays togglable.
        for check in healthy.query(".ts-skill-check").results(RadioButton):
            assert check.disabled is False


async def test_empty_state_when_no_skills(app: DrCodeApp, project_root: Path) -> None:
    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        dialog = await open_runtime_dialog(app, pilot)
        await wait_for_skills(dialog, 0)
        empty = dialog.query_one("#ts-skills-empty", Label)
        assert "ts-hidden" not in empty.classes  # visible
        assert ".drcode/skills" in str(empty.render())  # the where-to-put hint
        assert not list(dialog.query("#ts-skills-list .ts-skill"))


# -- draft model: save / cancel -------------------------------------------------


async def test_checkbox_toggle_and_apply_persists_skills_enabled(
    app: DrCodeApp, project_root: Path
) -> None:
    make_skill(project_skills_dir(project_root), "deploy")
    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        dialog = await open_runtime_dialog(app, pilot)
        await wait_for_skills(dialog, 1)
        # Nothing is persisted while editing.
        coder = dialog.query_one("#ts-skill-0-coder", RadioButton)
        assert coder.value is False
        coder.value = True
        await pilot.pause()
        assert app.settings.skills_enabled == {}
        assert ProjectSettingsStore(project_root).load().skills_enabled == {}

        # Apply persists the draft ONCE, into settings.json.
        dialog.query_one("#ts-apply", Button).press()
        await pilot.pause()
        assert app.settings.skills_enabled == {"coder": ["deploy"]}
        assert ProjectSettingsStore(project_root).load().skills_enabled == {
            "coder": ["deploy"]
        }

        # Reopening shows the persisted state.
        dialog = await open_runtime_dialog(app, pilot)
        await wait_for_skills(dialog, 1)
        assert dialog.query_one("#ts-skill-0-coder", RadioButton).value is True
        assert dialog.query_one("#ts-skill-0-research", RadioButton).value is False


async def test_cancel_discards_skill_toggles(
    app: DrCodeApp, project_root: Path
) -> None:
    make_skill(project_skills_dir(project_root), "deploy")
    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        dialog = await open_runtime_dialog(app, pilot)
        await wait_for_skills(dialog, 1)
        dialog.query_one("#ts-skill-0-tester", RadioButton).value = True
        await pilot.pause()
        dialog.query_one("#ts-cancel", Button).press()
        await pilot.pause()
        assert app.settings.skills_enabled == {}
        assert ProjectSettingsStore(project_root).load().skills_enabled == {}


async def test_blocked_skills_never_enter_the_draft(
    app: DrCodeApp, project_root: Path, user_config_dir: Path
) -> None:
    make_skill(project_skills_dir(project_root), "deploy")
    make_skill(user_config_dir / "skills", "deploy", description="global deploy")
    make_skill(project_skills_dir(project_root), "broken", frontmatter=False)
    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        dialog = await open_runtime_dialog(app, pilot)
        await wait_for_skills(dialog, 3)
        # Locate the shadowed global deploy row and the invalid one by
        # name; their checkboxes are disabled — they cannot be toggled
        # into the draft.
        rows = list(dialog.query("#ts-skills-list .ts-skill").results(Vertical))
        blocked_rows = [
            row
            for row in rows
            if "deploy — global"
            in str(cast(Label, row.query(".ts-skill-name").first()).render())
            or "broken"
            in str(cast(Label, row.query(".ts-skill-name").first()).render())
        ]
        assert len(blocked_rows) == 2
        for row in blocked_rows:
            for check in row.query(".ts-skill-check").results(RadioButton):
                assert check.disabled is True
        assert dialog._draft.skills_enabled == {}


# -- refresh button ---------------------------------------------------------------


async def test_refresh_button_rescans_the_directories(
    app: DrCodeApp, project_root: Path
) -> None:
    make_skill(project_skills_dir(project_root), "first")
    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        dialog = await open_runtime_dialog(app, pilot)
        await wait_for_skills(dialog, 1)

        make_skill(project_skills_dir(project_root), "second")
        dialog.query_one("#ts-skills-refresh", Button).press()
        await wait_for_skills(dialog, 2)
        names = [s.name for s in dialog._skills]
        assert names == ["first", "second"]


# -- long descriptions and scrolling --------------------------------------------


async def activate_skills_tab(dialog: AgentRuntimeDialog, pilot: Pilot) -> None:
    """Switch the dialog to the Skills tab and let the layout settle."""
    dialog.query_one("#ts-tabs", TabbedContent).active = "ts-tab-skills"
    await pilot.pause()
    await asyncio.sleep(0.05)


def footer_line(dialog: AgentRuntimeDialog) -> str:
    """The rendered text of the tab-scoped footer line below the tabs."""
    return str(dialog.query_one("#ts-hints .ts-hint-empty", Static).render())


async def test_footer_line_follows_the_active_tab(
    app: DrCodeApp, project_root: Path
) -> None:
    """The footer line below the tabs is tab-scoped: "No conflicts …"
    (the General-tab reassurance) shows only while General is active;
    on the Skills tab the footer carries the skills note instead (the
    in-pane copy is gone — the note lives in the footer now)."""
    make_skill(project_skills_dir(project_root), "alpha")
    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        dialog = await open_runtime_dialog(app, pilot)
        await wait_for_skills(dialog, 1)
        # General is the default tab → the General reassurance.
        assert "No conflicts" in footer_line(dialog)
        await activate_skills_tab(dialog, pilot)
        assert "NEW runs only" in footer_line(dialog)
        assert not dialog.query("#ts-skills-note")
        # Back to General → the reassurance returns.
        dialog.query_one("#ts-tabs", TabbedContent).active = "ts-tab-general"
        await pilot.pause()
        assert "No conflicts" in footer_line(dialog)


async def test_long_description_is_capped_at_three_lines(
    app: DrCodeApp, project_root: Path
) -> None:
    make_skill(
        project_skills_dir(project_root),
        "verbose",
        description=" ".join(f"word-{i}" for i in range(200)),
    )
    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        dialog = await open_runtime_dialog(app, pilot)
        await wait_for_skills(dialog, 1)
        await activate_skills_tab(dialog, pilot)
        desc = dialog.query_one(".ts-skill-desc", Label)
        assert desc.size.height <= 3  # the visible label never exceeds 3 lines
        # The full text stays reachable: the tooltip carries the whole
        # description, not just the visible prefix.
        assert desc.tooltip is not None
        assert "word-199" in str(desc.tooltip)  # the tail survives in the tooltip
        assert "deploys" not in str(desc.render())  # sanity: it IS long


async def test_many_skills_scroll_in_the_skills_body(
    app: DrCodeApp, project_root: Path
) -> None:
    for i in range(10):
        make_skill(
            project_skills_dir(project_root),
            f"skill-{i}",
            description="does things " * 20,
        )
    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        dialog = await open_runtime_dialog(app, pilot)
        await wait_for_skills(dialog, 10)
        await activate_skills_tab(dialog, pilot)
        body = dialog.query_one("#ts-skills-body", DialogScroll)
        # The rows container grows with its content (a 1fr Vertical here
        # would clip the rows past the fold with no scrollbar), so the
        # scroll area is actually scrollable and reaches the last skill.
        assert body.max_scroll_y > 0
        body.scroll_end()
        await pilot.pause()
        assert body.scroll_y > 0


# -- corruption degradation (principle 0c5910b6) -----------------------------------


async def test_corrupted_settings_json_does_not_break_the_dialog(
    app: DrCodeApp, project_root: Path
) -> None:
    settings_file = project_root / ".drcode" / "settings.json"
    settings_file.parent.mkdir(parents=True, exist_ok=True)
    settings_file.write_text("{ this is not json")
    make_skill(project_skills_dir(project_root), "deploy")
    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        dialog = await open_runtime_dialog(app, pilot)
        await wait_for_skills(dialog, 1)
        dialog.query_one("#ts-skill-0-research", RadioButton).value = True
        await pilot.pause()
        dialog.query_one("#ts-apply", Button).press()
        await pilot.pause()
        # The save rewrote the file with valid JSON carrying the toggle;
        # neither the dialog nor the run crashed.
        loaded = ProjectSettingsStore(project_root).load()
        assert loaded.skills_enabled == {"research": ["deploy"]}


# -- install dialog footer structure -----------------------------------------------


async def test_skill_install_dialog_buttons_are_one_right_column(
    app: DrCodeApp, project_root: Path
) -> None:
    """The "Install skill" dialog gathers ALL of its buttons into a single
    vertical action column in the footer (the #mc-btn-col reference):
    right-aligned, one blank line apart, ordered Fetch plan → Close →
    Install with the primary Install as the bottom-most button."""
    async with app.run_test() as pilot:
        await pilot.press("escape")  # skip the first-start setup dialog
        await pilot.pause()
        await app.push_screen(SkillInstallDialog(project_root))
        await pilot.pause()
        dialog = app.screen
        assert isinstance(dialog, SkillInstallDialog)
        # One column, not the old scattered rows: no other button lives
        # outside #si-buttons.
        assert isinstance(dialog.query_one("#si-buttons"), Vertical)
        buttons = list(dialog.query("#si-buttons Button").results(Button))
        assert [b.id for b in buttons] == ["si-plan", "si-close", "si-install"]
        # The column is the dialog's last content block, so the primary
        # Install sits at the very bottom edge.
        assert buttons[-1].id == "si-install"
        assert buttons[-1].variant == "primary"
        # The install/plan logic is untouched: Install starts disabled
        # until a plan is fetched, the other two are clickable.
        assert buttons[-1].disabled
        assert not buttons[0].disabled
        assert not buttons[1].disabled
