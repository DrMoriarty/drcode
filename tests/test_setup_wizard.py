"""Tests for the first-start setup wizard (tui/setup_wizard.py).

Covers the show-condition (`first_setup_needed`), the quick and the
advanced step flow over a stubbed gateway, the user-level persistence
contract (models.json + user drcode.json + optional settings.json) and
the key guarantee: the project's drcode.json is NEVER written.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from textual.containers import Horizontal, Vertical
from textual.widgets import Button, Input, RadioButton, RadioSet, Select, Static

from drcode.agent import ModelFetchError
from drcode.providers import (
    AgentRole,
    CustomModelEntry,
    ModelEntry,
    ModelRef,
    Provider,
    UserModelsConfig,
    UserModelsStore,
    load_project_custom_models,
    load_project_model_refs,
    set_project_custom_model,
)
from drcode.settings import (
    ProjectSettings,
    ProjectSettingsStore,
    TaskIsolation,
    Verification,
)
from drcode.tui.app import DrCodeApp
from drcode.tui.setup_wizard import (
    FirstSetupResult,
    FirstSetupWizard,
    first_setup_needed,
)

from .network_mocks import wait_until

# -- helpers ------------------------------------------------------------------


def _user_catalog_path() -> Path:
    from drcode import config

    return config._USER_CONFIG_DIR / "models.json"


def _user_drcode_path() -> Path:
    from drcode import config

    return config.USER_CONFIG_FILE


def _stub_fetch(monkeypatch: pytest.MonkeyPatch, entries: list[ModelEntry]):
    async def fake_fetch(base_url, api_key, *, timeout=10.0, _transport=None):
        return entries

    monkeypatch.setattr("drcode.tui.setup_wizard.fetch_models", fake_fetch)


# -- show condition -----------------------------------------------------------


def test_first_setup_needed_true_when_nothing_configured(project_root: Path):
    assert first_setup_needed() is True


def test_first_setup_needed_false_with_env(
    project_root: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("DRCODE_MODEL", "env-m")
    assert first_setup_needed() is False
    monkeypatch.setenv("DRCODE_BASE_URL", "http://x/v1")
    monkeypatch.delenv("DRCODE_MODEL")
    assert first_setup_needed() is False


def test_first_setup_needed_false_with_user_catalog(project_root: Path):
    store = UserModelsStore()
    store.save(
        UserModelsConfig(
            providers=[
                Provider(
                    name="p",
                    base_url="http://x/v1",
                    models=[ModelEntry(id="m")],
                )
            ]
        )
    )
    assert first_setup_needed() is False


def test_first_setup_needed_true_with_project_selection_only(
    project_root: Path,
):
    """THE key case: a git-cloned project with its own model selection
    still gets the wizard (the user catalog is empty on this machine)."""
    set_project_custom_model(
        project_root,
        AgentRole.CODING,
        CustomModelEntry(model="m", base_url="http://x/v1"),
    )
    assert first_setup_needed() is True


# -- wizard flow over a stubbed gateway ----------------------------------------
#
# Navigation is keyboard-driven (Enter on the focused nav button): the
# wizard focuses "#wiz-next" on every non-provider step and the provider
# step focuses "#ws-url" (Enter there = check). pilot.click races the
# re-layout after a step transition — its target region goes stale — so
# the tests press keys instead of clicking coordinates.


async def _press_until_step(
    pilot: Any,
    app: DrCodeApp,
    wizard: FirstSetupWizard,
    target: str,
    what: str,
) -> None:
    """Activate the focused control (Enter) and wait for the step.

    The nav button keeps its `-active` press state for a short while
    after an activation — a second Enter during that window is
    swallowed — so wait the state out before pressing."""
    await wait_until(
        lambda: app.focused is None or "-active" not in app.focused.classes,
        pilot,
        what=f"button idle before {what}",
    )
    await pilot.press("enter")
    await wait_until(lambda: wizard._step == target, pilot, what=what)
    await pilot.pause()


async def test_wizard_quick_path_writes_user_level_only(
    project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_fetch(
        monkeypatch,
        [ModelEntry(id="big-model", max_context_tokens=131_072)],
    )
    app = DrCodeApp(project_root)
    async with app.run_test(size=(100, 46)) as pilot:
        await pilot.pause()
        wizard = app.screen
        assert isinstance(wizard, FirstSetupWizard)
        wizard.query_one("#ws-url", Input).value = "http://localhost:8080/v1"
        await _press_until_step(pilot, app, wizard, "mode", "mode step")
        await _press_until_step(pilot, app, wizard, "quick", "quick step")
        model_input = wizard.query_one("#ws-model-id", Input)
        assert model_input.value == "big-model"
        await _press_until_step(pilot, app, wizard, "runtime", "runtime step")
        await _press_until_step(pilot, app, wizard, "summary", "summary step")
        await _press_until_step(pilot, app, wizard, "summary", "apply")
        await wait_until(
            lambda: app._start_pipeline_after_load,
            pilot,
            what="pipeline start armed",
        )

    catalog = UserModelsStore().load()
    assert len(catalog.providers) == 1
    provider = catalog.providers[0]
    assert provider.base_url == "http://localhost:8080/v1"
    assert [e.id for e in provider.models] == ["big-model"]
    assert provider.models[0].max_context_tokens == 131_072
    assert provider.models[0].reasoning_effort == "medium"
    assert provider.models[0].max_tokens is None
    for role in (AgentRole.CODING, AgentRole.TESTER, AgentRole.COMPACTION):
        assert catalog.default_ref(role) is not None
        assert catalog.default_ref(role).model == "big-model"  # type: ignore[union-attr]
    # research/resolver/subagent stay unpinned (they inherit).
    for role in (AgentRole.RESEARCH, AgentRole.RESOLVER, AgentRole.SUBAGENT):
        assert catalog.default_ref(role) is None
    # The project was not touched.
    assert not (project_root / ".drcode" / "drcode.json").exists()
    # Quick path: no user drcode.json limits written.
    assert not _user_drcode_path().exists()


async def test_wizard_advanced_path_roles_caps_limits(
    project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_fetch(
        monkeypatch,
        [
            ModelEntry(id="big-model", max_context_tokens=131_072),
            ModelEntry(id="small-model"),
        ],
    )
    app = DrCodeApp(project_root)
    async with app.run_test(size=(100, 46)) as pilot:
        await pilot.pause()
        wizard = app.screen
        assert isinstance(wizard, FirstSetupWizard)
        wizard.query_one("#ws-url", Input).value = "http://gw.example.com/v1"
        await _press_until_step(pilot, app, wizard, "mode", "mode step")
        # switch to advanced
        wizard.query_one("#ws-mode-set", RadioSet).query(RadioButton)[1].value = True
        await _press_until_step(pilot, app, wizard, "roles", "roles step")
        compaction = wizard.query_one("#role-select-compaction", Select)
        compaction.value = "small-model"
        await _press_until_step(pilot, app, wizard, "caps", "caps step")
        # two unique models, pre-filled caps
        assert wizard._cap_models == ["big-model", "small-model"]
        assert wizard.query_one("#cap-ctx-0", Input).value == "131072"
        assert wizard.query_one("#cap-ctx-1", Input).value == "200000"
        wizard.query_one("#lim-request", Input).value = "100"
        await _press_until_step(pilot, app, wizard, "runtime", "runtime step")
        await _press_until_step(pilot, app, wizard, "summary", "summary step")
        await _press_until_step(pilot, app, wizard, "summary", "apply")
        await wait_until(
            lambda: app._start_pipeline_after_load,
            pilot,
            what="pipeline start armed",
        )

    catalog = UserModelsStore().load()
    provider = catalog.providers[0]
    by_id = {e.id: e for e in provider.models}
    assert set(by_id) == {"big-model", "small-model"}
    assert by_id["big-model"].max_context_tokens == 131_072
    assert by_id["small-model"].max_context_tokens == 200_000
    assert by_id["small-model"].reasoning_effort == "medium"
    for role in (AgentRole.CODING, AgentRole.TESTER):
        assert catalog.default_ref(role).model == "big-model"  # type: ignore[union-attr]
    assert catalog.default_ref(AgentRole.COMPACTION).model == "small-model"  # type: ignore[union-attr]
    for role in (AgentRole.RESEARCH, AgentRole.RESOLVER, AgentRole.SUBAGENT):
        assert catalog.default_ref(role) is None
    user_data = json.loads(_user_drcode_path().read_text())
    assert user_data["request_limit"] == 100
    assert not (project_root / ".drcode" / "drcode.json").exists()


async def test_wizard_fetch_failure_falls_back_to_manual(
    project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """fetch_models fails, probe_model answers: manual id entry, the
    connection still counts as valid."""

    async def failing_fetch(base_url, api_key, *, timeout=10.0, _transport=None):
        raise ModelFetchError("unavailable (HTTP 404)")

    monkeypatch.setattr("drcode.tui.setup_wizard.fetch_models", failing_fetch)

    async def ok_probe(model, base_url, api_key, *, timeout=5.0, health_check_url=""):
        return True, "", f"{base_url.rstrip('/')}/health"

    monkeypatch.setattr("drcode.tui.setup_wizard.probe_model", ok_probe)

    app = DrCodeApp(project_root)
    async with app.run_test(size=(100, 46)) as pilot:
        await pilot.pause()
        wizard = app.screen
        assert isinstance(wizard, FirstSetupWizard)
        wizard.query_one("#ws-url", Input).value = "http://localhost:8080/v1"
        await _press_until_step(pilot, app, wizard, "quick", "manual quick step")
        wizard.query_one("#ws-model-id", Input).value = "manual-model"
        await _press_until_step(pilot, app, wizard, "runtime", "runtime step")
        await _press_until_step(pilot, app, wizard, "summary", "summary step")
        await _press_until_step(pilot, app, wizard, "summary", "apply")
        await wait_until(
            lambda: app._start_pipeline_after_load,
            pilot,
            what="pipeline start armed",
        )

    catalog = UserModelsStore().load()
    provider = catalog.providers[0]
    assert [e.id for e in provider.models] == ["manual-model"]
    assert provider.models[0].max_context_tokens == 200_000
    assert provider.health_check_url.endswith("/health")


async def test_wizard_auth_failure_blocks_check(
    project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def failing_fetch(base_url, api_key, *, timeout=10.0, _transport=None):
        raise ModelFetchError("auth failed (HTTP 401)")

    monkeypatch.setattr("drcode.tui.setup_wizard.fetch_models", failing_fetch)
    probed = False

    async def no_probe(model, base_url, api_key, *, timeout=5.0, health_check_url=""):
        nonlocal probed
        probed = True
        return False, "unavailable", ""

    monkeypatch.setattr("drcode.tui.setup_wizard.probe_model", no_probe)

    app = DrCodeApp(project_root)
    async with app.run_test(size=(100, 46)) as pilot:
        await pilot.pause()
        wizard = app.screen
        assert isinstance(wizard, FirstSetupWizard)
        wizard.query_one("#ws-url", Input).value = "http://x/v1"
        await pilot.press("enter")  # check
        await wait_until(
            lambda: "rejected" in str(wizard.query_one("#wiz-status", Static).render()),
            pilot,
            what="auth rejection status",
        )
        # An auth failure is a dead end for the check: the wizard stays on
        # the provider step and does NOT probe.
        assert wizard._step == "provider"
        assert not probed
        # ...but "Continue without check" still works (manual entry).
        wizard.query_one("#ws-skip").focus()
        await pilot.pause()
        await pilot.press("enter")
        await wait_until(
            lambda: wizard._step == "quick", pilot, what="manual quick step"
        )


async def test_wizard_escape_saves_nothing(project_root: Path) -> None:
    app = DrCodeApp(project_root)
    async with app.run_test(size=(100, 46)) as pilot:
        await pilot.pause()
        assert isinstance(app.screen, FirstSetupWizard)
        await pilot.press("escape")
        await pilot.pause()
    assert not _user_catalog_path().exists()
    assert not (project_root / ".drcode" / "drcode.json").exists()


# -- button layout standard ----------------------------------------------------
#
# Both action rows follow the #mc-btn-col standard from
# model_setup_app.py: a vertical button column aligned to the right,
# one blank row between the buttons, the primary button at the bottom.


async def test_wizard_button_columns_layout(project_root: Path) -> None:
    app = DrCodeApp(project_root)
    async with app.run_test(size=(100, 46)) as pilot:
        await pilot.pause()
        wizard = app.screen
        assert isinstance(wizard, FirstSetupWizard)
        dialog = wizard.query_one("#wiz-dialog")

        # The provider-step actions: a vertical column, "Continue
        # without check" above the primary Check, one blank row between
        # them, right-aligned inside the dialog.
        assert isinstance(wizard.query_one("#wiz-actions"), Vertical)
        skip = wizard.query_one("#ws-skip", Button)
        check = wizard.query_one("#ws-check", Button)
        assert check.variant == "primary"
        assert skip.region.x == check.region.x
        assert check.region.y == skip.region.y + skip.region.height + 1
        assert check.region.right > dialog.region.right // 2

        # The nav row: the hint on the left, the Back/Next column on the
        # right; Next (primary) is the bottom button and sits at the
        # dialog's bottom edge (within one row — border/padding
        # accounting).
        assert isinstance(wizard.query_one("#wiz-nav"), Horizontal)
        assert isinstance(wizard.query_one("#wiz-btn-col"), Vertical)
        back = wizard.query_one("#wiz-back", Button)
        nxt = wizard.query_one("#wiz-next", Button)
        wizard._show_step("provider", back_target="quick")
        await pilot.pause()
        assert back.visible
        assert nxt.variant == "primary"
        assert back.region.x == nxt.region.x
        assert nxt.region.y == back.region.y + back.region.height + 1
        assert abs(nxt.region.bottom - dialog.content_region.bottom) <= 1
        # The hint stays on the left of the column.
        assert wizard.query_one("#wiz-hint", Static).region.x < back.region.x


# -- persistence contract ------------------------------------------------------


def _make_result(**overrides: object) -> FirstSetupResult:
    values: dict[str, object] = {
        "provider_name": "example.com",
        "base_url": "https://example.com/v1",
        "api_key": "k",
        "health_check_url": "",
        "max_parallel_requests": 0,
        "models": [ModelEntry(id="m1", max_context_tokens=200_000)],
        "defaults": {
            AgentRole.CODING: ModelRef(provider="example.com", model="m1"),
            AgentRole.TESTER: ModelRef(provider="example.com", model="m1"),
            AgentRole.COMPACTION: ModelRef(provider="example.com", model="m1"),
        },
        "limits": {},
        "project_settings": None,
    }
    values.update(overrides)
    return FirstSetupResult(**values)  # type: ignore[arg-type]


async def test_first_setup_done_writes_user_level_project_untouched(
    app: DrCodeApp, project_root: Path
) -> None:
    async with app.run_test(size=(100, 46)) as pilot:
        await pilot.press("escape")  # skip the wizard, call the callback directly
        await pilot.pause()
        app._first_setup_done(
            _make_result(
                limits={"request_limit": 250, "compaction_threshold": 70},
                project_settings=ProjectSettings(task_isolation=TaskIsolation.WORKTREE),
            )
        )
        await pilot.pause()

    catalog = UserModelsStore().load()
    assert [p.name for p in catalog.providers] == ["example.com"]
    for role in (AgentRole.CODING, AgentRole.TESTER, AgentRole.COMPACTION):
        ref = catalog.default_ref(role)
        assert ref is not None and ref.model == "m1"
    # Project drcode.json untouched — no models/custom_models keys.
    assert not (project_root / ".drcode" / "drcode.json").exists()
    # User drcode.json got the limits.
    user_data = json.loads(_user_drcode_path().read_text())
    assert user_data["request_limit"] == 250
    assert user_data["compaction_threshold"] == 70
    # Fresh project settings.json was created.
    settings = ProjectSettingsStore(project_root).load()
    assert settings.task_isolation is TaskIsolation.WORKTREE
    assert settings.verification is Verification.TESTER
    # The pipeline start was armed.
    assert app._start_pipeline_after_load is True


async def test_first_setup_done_skipped_keeps_project_working(
    app: DrCodeApp, project_root: Path
) -> None:
    """ESC with a resolvable project selection (self-contained custom
    models): nothing is written, but the pipeline may start."""
    set_project_custom_model(
        project_root,
        AgentRole.CODING,
        CustomModelEntry(model="m", base_url="http://x/v1", api_key="k"),
    )
    async with app.run_test(size=(100, 46)) as pilot:
        # The wizard shows (the user catalog is empty)...
        assert isinstance(app.screen, FirstSetupWizard)
        await pilot.press("escape")
        await pilot.pause()
        app._first_setup_done(None)
        await pilot.pause()
    assert not _user_catalog_path().exists()
    assert app._start_pipeline_after_load is True


async def test_first_setup_done_skipped_without_model_stays_idle(
    app: DrCodeApp, project_root: Path
) -> None:
    async with app.run_test(size=(100, 46)) as pilot:
        assert isinstance(app.screen, FirstSetupWizard)
        await pilot.press("escape")
        await pilot.pause()
        app._first_setup_done(None)
        await pilot.pause()
    assert app._start_pipeline_after_load is False


async def test_first_setup_done_summary_warns_about_stale_refs(
    app: DrCodeApp, project_root: Path
) -> None:
    """A project drcode.json referencing a foreign provider gets the
    fallback warning in the summary step."""
    set_project_custom_model(
        project_root,
        AgentRole.CODING,
        CustomModelEntry(model="old-m", base_url="http://old-host/v1"),
    )
    async with app.run_test(size=(100, 46)) as pilot:
        await pilot.press("escape")
        await pilot.pause()
        wizard = FirstSetupWizard(project_root=project_root)
        app.push_screen(wizard)
        await pilot.pause()
        wizard.query_one("#ws-url", Input).value = "https://new.example.com/v1"
        wizard._show_step("summary")
        await pilot.pause()
        text = str(wizard.query_one("#wiz-summary", Static).render())
        assert "not in the new catalog" in text
        assert "coding" in text
        # The old custom model survives untouched in the project file.
        customs = load_project_custom_models(project_root)
        assert customs[AgentRole.CODING].model == "old-m"
        assert load_project_model_refs(project_root) == {}


# -- layout -------------------------------------------------------------------


async def test_wizard_layout_provider_step_fits_nav_visible(
    app: DrCodeApp, project_root: Path
) -> None:
    """The provider step is sized to its content (not stretched to the
    dialog's max-height) and Next/Back stay visible even with the
    advanced section open."""
    from textual.containers import Vertical
    from textual.widgets import Button

    async with app.run_test(size=(100, 46)) as pilot:
        wizard = app.screen
        assert isinstance(wizard, FirstSetupWizard)
        dialog = wizard.query_one("#wiz-dialog", Vertical)
        body = wizard.query_one("#wiz-body", Vertical)
        nxt = wizard.query_one("#wiz-next", Button)
        wizard._toggle_advanced()
        await pilot.pause()
        # Content-sized: the dialog must not be pinned to its 92% cap.
        assert dialog.region.height < 0.92 * 46
        assert body.scroll_y == 0
        assert nxt.region.bottom <= 46


async def test_wizard_layout_short_terminal_body_scrolls_nav_pinned(
    app: DrCodeApp, project_root: Path
) -> None:
    """On a short terminal #wiz-body scrolls instead of the dialog and
    the nav row stays pinned in view."""
    from textual.containers import Vertical
    from textual.widgets import Button

    async with app.run_test(size=(80, 24)) as pilot:
        wizard = app.screen
        assert isinstance(wizard, FirstSetupWizard)
        body = wizard.query_one("#wiz-body", Vertical)
        nxt = wizard.query_one("#wiz-next", Button)
        wizard._toggle_advanced()
        await pilot.pause()
        assert body.max_scroll_y > 0
        assert nxt.region.bottom <= 24


async def test_wizard_layout_caps_step_labels_and_compact_inputs(
    app: DrCodeApp, project_root: Path
) -> None:
    """On the caps step the global-limit inputs are compact so the hint
    labels next to them keep their full width."""
    from textual.widgets import Button, Input

    entries = [
        ModelEntry(id="m-a", max_context_tokens=128000),
        ModelEntry(id="m-b", max_context_tokens=200000),
    ]
    async with app.run_test(size=(100, 46)) as pilot:
        wizard = app.screen
        assert isinstance(wizard, FirstSetupWizard)
        wizard._entries = entries
        wizard._show_step("roles")
        await pilot.pause()
        wizard._next_clicked()
        await pilot.pause()
        for lim in ("#lim-request", "#lim-run-tokens", "#lim-compaction"):
            assert wizard.query_one(lim, Input).region.width <= 12
        for hint in wizard.query("Horizontal.wiz-cap-row Static"):
            label = str(hint.render())
            assert hint.region.width >= len(label), (
                f"label too narrow ({hint.region.width} < {len(label)}): {label}"
            )
        nxt = wizard.query_one("#wiz-next", Button)
        assert nxt.region.bottom <= 46
