"""First-start setup wizard.

Replaces the bare ModelSetupDialog as the FIRST-START flow (the dialog
itself stays available as a targeted path from Settings): a step-by-step
wizard that configures a full USER-LEVEL setup instead of writing one
custom model into the project.

Steps
-----
1. Provider — base_url (required), api_key (optional), a collapsed
   "advanced" section (health_check_url, max_parallel_requests). The
   "Check" button runs `fetch_models`; when the model list is
   unavailable but `probe_model` answers, the connection still counts
   as valid and the wizard continues with a manual model id. A complete
   failure offers "Continue without check" (manual entry, no probe).
2. Mode (only after a successful fetch) — quick (one model for
   everything) vs advanced (per-role models + caps + limits). On a
   fetch failure the wizard jumps straight to the manual quick step.
3. Quick — one model from the fetched list or a manual id; caps are
   pre-filled (context from the gateway response, else 200k; effort
   medium; max_tokens empty → derived from the effort at resolve time).
4a. Advanced roles — role → model table with hints and defaults.
4b. Advanced caps — per unique model: max_context_tokens, max_tokens,
    reasoning_effort (ModelEntry fields, i.e. the USER catalog — the
    per-role effort overlays deliberately stay in the project's
    settings.json and are NOT part of the wizard), plus the global
    limits for the USER drcode.json (request_limit, run_token_limit,
    compaction_threshold).
5. Runtime (only when the project has no .drcode/settings.json —
   otherwise a note that the existing settings are kept as is).
6. Summary — everything that will be written and where, plus a warning
   when the project's drcode.json references models that are not in the
   new catalog (those roles fall back to the user defaults). The
   PROJECT's drcode.json is never written by the wizard — that is the
   key difference to the old ModelSetupDialog.

ESC on any step dismisses with None: work without a model, ask again on
the next start (the historical ModelSetupDialog behavior).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar
from urllib.parse import urlparse

from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import (
    Button,
    Input,
    OptionList,
    RadioButton,
    RadioSet,
    Select,
    Static,
    Switch,
)
from textual.widgets.option_list import Option

from ..agent import ModelFetchError, fetch_models, probe_model
from ..providers import (
    REASONING_EFFORT_LEVELS,
    REASONING_EFFORT_OFF,
    AgentRole,
    ModelEntry,
    ModelRef,
    UserModelsStore,
    load_project_custom_models,
    load_project_model_refs,
)
from ..settings import (
    CODE_INDEX_MODE_OPTIONS,
    ISOLATION_OPTIONS,
    PARALLEL_TASKS_OPTIONS,
    PARALLEL_TESTERS_OPTIONS,
    STALL_NUDGE_OPTIONS,
    VERIFICATION_OPTIONS,
    WEB_FETCH_MODE_OPTIONS,
    GitPolicy,
    GitPolicySetting,
    ProjectSettings,
    ProjectSettingsStore,
    TaskSizerMode,
    parallel_tasks_label,
    parallel_testers_label,
)

# A slow gateway deserves more patience than the background probes.
_PROBE_TIMEOUT = 15.0

# The model id used for the fallback probe when the model list could not
# be fetched: the pure availability endpoints (/health, /metrics, …)
# need no model at all, and the last-resort generation ping only proves
# that the endpoint speaks the protocol — any id works for that.
_PROBE_MODEL_ID = "probe"

_DEFAULT_CONTEXT = 200_000
_DEFAULT_EFFORT = "medium"

# Role-select values for the inherit slots (model ids can never look
# like these, so a plain string comparison is safe).
_INHERIT_CODING = "__inherit:coding__"
_INHERIT_PARENT = "__inherit:parent__"

_ROLE_HINTS: dict[AgentRole, str] = {
    AgentRole.CODING: "the smartest model — all code goes through it",
    AgentRole.RESEARCH: "smart; one tier cheaper is fine",
    AgentRole.TESTER: "mid-tier / cheap (tests, verification)",
    AgentRole.COMPACTION: "the cheapest and fastest (summaries)",
    AgentRole.RESOLVER: "like coding (it edits code)",
    AgentRole.SUBAGENT: "the cheapest (wide scans)",
}

StepName = str

_STEPS_PROVIDER: StepName = "provider"
_STEPS_MODE: StepName = "mode"
_STEPS_QUICK: StepName = "quick"
_STEPS_ROLES: StepName = "roles"
_STEPS_CAPS: StepName = "caps"
_STEPS_RUNTIME: StepName = "runtime"
_STEPS_SUMMARY: StepName = "summary"

_STEP_TITLES: dict[str, str] = {
    _STEPS_PROVIDER: "First-time setup — 1/6 · Provider",
    _STEPS_MODE: "First-time setup — 2/6 · Setup mode",
    _STEPS_QUICK: "First-time setup — 3/6 · Model",
    _STEPS_ROLES: "First-time setup — 4/6 · Roles",
    _STEPS_CAPS: "First-time setup — 5/6 · Model caps & limits",
    _STEPS_RUNTIME: "First-time setup — 6/6 · Runtime settings",
    _STEPS_SUMMARY: "First-time setup — Summary",
}


@dataclass
class FirstSetupResult:
    """Everything the wizard collected, handed to the app on Apply.

    The app persists this at the USER level only (models.json +
    user drcode.json + optionally a fresh project settings.json) —
    the project's drcode.json is never touched.
    """

    provider_name: str
    base_url: str
    api_key: str
    health_check_url: str
    max_parallel_requests: int
    models: list[ModelEntry]
    # Roles WITHOUT an entry (research/resolver/subagent inheriting) are
    # simply absent — the resolution fallbacks pick them up.
    defaults: dict[AgentRole, ModelRef] = field(default_factory=dict)
    # Keys for save_user_non_provider_settings (user drcode.json); empty
    # = nothing to write (the quick path keeps the built-in defaults).
    limits: dict[str, int | None] = field(default_factory=dict)
    # A fresh project settings.json — only when the project had none.
    project_settings: ProjectSettings | None = None


def first_setup_needed() -> bool:
    """Whether the first-start wizard should be shown.

    The environment suppresses it (env beats everything); a non-empty
    user catalog means a returning user. A project-level selection does
    NOT suppress the wizard any more (the old ModelSetupDialog
    condition): a project downloaded from git may carry a drcode.json
    whose references resolve against a catalog this machine does not
    have — the wizard then fills the USER level and the project slots
    start falling back to the working user defaults. The project file
    itself is never touched.
    """
    if os.environ.get("DRCODE_MODEL") or os.environ.get("DRCODE_BASE_URL"):
        return False
    return not UserModelsStore().load().providers


def _provider_name_for(base_url: str, taken: set[str]) -> str:
    """Derive a catalog provider name from the base URL host."""
    host = (urlparse(base_url).hostname or "").strip().lower()
    name = host.removeprefix("api.").strip(".-") if host else ""
    name = name or "provider"
    candidate = name
    n = 2
    while candidate in taken:
        candidate = f"{name}-{n}"
        n += 1
    return candidate


def _step_container_id(step: str) -> str:
    return f"#wiz-step-{step}"


class FirstSetupWizard(ModalScreen[FirstSetupResult | None]):
    """The first-start wizard. ESC — work without a model (ask again on
    the next start); Apply — persist the user-level setup."""

    BINDINGS: ClassVar = [
        Binding("escape", "cancel", "Skip", priority=True),
    ]

    DEFAULT_CSS = """
    FirstSetupWizard {
        align: center middle;
    }
    #wiz-dialog {
        width: 78;
        max-width: 96%;
        /* Fixed height (clamped to the screen): no step-to-step resizing,
           and the inner flex split is deterministic — #wiz-body takes the
           remaining space and is the only scrolling area, so #wiz-nav
           (Next/Back) always stays visible. */
        height: 40;
        max-height: 92%;
        overflow-y: hidden;
        padding: 1 2;
        background: $panel;
        border: thick $accent;
    }
    #wiz-title {
        width: 1fr;
        color: $text;
        text-style: bold;
        margin-bottom: 1;
    }
    /* The step content area: takes the space between the title and the
       status/nav block and is the only area that scrolls (short
       terminals, tall steps). */
    #wiz-body {
        height: 1fr;
        overflow-y: auto;
    }
    .wiz-step {
        display: none;
        /* Vertical defaults to 1fr, which would stretch every step to the
           dialog's full max-height (and force scrolling) even when the
           step's content is short. */
        height: auto;
    }
    .wiz-step.visible { display: block; }
    .wiz-label {
        width: auto;
        margin-top: 0;
        color: $text-muted;
        text-style: bold;
    }
    .wiz-opt { color: $text-disabled; text-style: italic; }
    .wiz-hint {
        width: 1fr;
        color: $text-disabled;
        margin-top: 1;
    }
    #wiz-adv {
        display: none;
        height: auto;
        margin-left: 2;
        /* Compact: each optional field is a label + input on one row. */
        layout: grid;
        grid-size: 2;
        grid-columns: auto 1fr;
        grid-gutter: 0 1;
    }
    /* Center the label vertically against its 3-row input cell. */
    #wiz-adv .wiz-label {
        height: 1fr;
        content-align: left middle;
    }
    #wiz-adv.visible { display: block; }
    #wiz-status {
        height: auto;
        min-height: 1;
        margin-top: 1;
        color: $text-muted;
    }
    #wiz-status.error { color: $error; }
    /* Status + nav grouped at the end of the dialog (below #wiz-body). */
    #wiz-bottom {
        height: auto;
    }
    /* The nav row: the grey esc-hint stretches on the left, the
       Back/Next column sits on the right — the #mc-btn-col standard
       from model_setup_app.py (vertical column, right-aligned, one
       blank row between the buttons, the primary at the bottom). */
    #wiz-nav {
        height: auto;
        margin-top: 1;
    }
    #wiz-back { display: none; }
    #wiz-back.visible { display: block; }
    #wiz-btn-col {
        width: auto;
        height: auto;
        margin-left: 1;
    }
    /* Equal-width buttons: an explicit 16-cell width matches the
       "Apply" label. `1fr` does NOT work here — inside the auto-width
       column it resolves against the row's width and absorbs it (see
       the #mc-btn-col comment in model_setup_app.py). */
    #wiz-btn-col Button { min-width: 0; width: 16; }
    #wiz-btn-col #wiz-next { margin-top: 1; }
    #wiz-hint {
        width: 1fr;
        height: auto;
        padding: 1 1 0 1;
        color: $text-disabled;
    }
    #wiz-quick-models { height: auto; max-height: 10; margin-bottom: 1; }
    /* Dynamically mounted step content must size to its content too. */
    #wiz-roles-list,
    #wiz-caps-list,
    #wiz-runtime-list { height: auto; }
    .wiz-role-row { height: auto; margin-bottom: 0; }
    .wiz-role-hint { margin-left: 2; color: $text-disabled; }
    .wiz-role-select { width: 1fr; }
    .wiz-cap-row { height: auto; margin-bottom: 0; }
    /* Global-limit inputs: compact (a ~6-digit number + padding), so the
       1fr hint labels next to them stay readable. */
    #lim-request,
    #lim-run-tokens,
    #lim-compaction { width: 12; }
    #wiz-summary {
        height: auto;
        max-height: 24;
        overflow-y: auto;
        color: $text;
    }
    /* The provider-step action column — same standard as #wiz-nav:
       right-aligned vertical stack, "Continue without check" above the
       primary Check. The explicit 24-cell width matches the wider
       "Continue without check" label (22 chars + 2 padding). */
    #wiz-actions {
        height: auto;
        margin-top: 1;
        align-horizontal: right;
    }
    #wiz-actions Button { min-width: 0; width: 24; }
    #wiz-actions #ws-check { margin-top: 1; }
    """

    def __init__(self, project_root: Path) -> None:
        super().__init__()
        self._project_root = project_root
        self._step: str = _STEPS_PROVIDER
        self._back_target: str | None = None
        # The step the user came from into runtime (for Back).
        self._pre_runtime: str = _STEPS_QUICK
        self._checking = False
        # Fetch results (None = the model list is unavailable — manual id).
        self._entries: list[ModelEntry] | None = None
        self._entries_url: str = ""
        self._health_check_url: str = ""
        self._quick_model_id: str = ""
        self._cap_models: list[str] = []
        # Whether the runtime step was actually visited: _build_result may
        # run from the summary without the runtime widgets ever being
        # mounted (a direct jump in tests) — the widgets must not be
        # queried then.
        self._runtime_visited = False
        self._project_settings_exist = ProjectSettingsStore(
            self._project_root
        ).path.exists()

    # -- compose ------------------------------------------------------------

    def compose(self) -> ComposeResult:
        with Vertical(id="wiz-dialog"):
            yield Static(_STEP_TITLES[self._step], id="wiz-title")
            with Vertical(id="wiz-body"):
                with Vertical(classes="wiz-step", id="wiz-step-provider"):
                    yield Static(
                        "Configure the OpenAI-compatible endpoint. Settings are "
                        "saved at the [b]user level[/b] (~/.config/drcode) — the "
                        "project's .drcode/drcode.json is not modified.",
                        classes="wiz-hint",
                    )
                    yield Static("Base URL *", classes="wiz-label")
                    yield Input(placeholder="https://api.openai.com/v1", id="ws-url")
                    yield Static("API key (optional)", classes="wiz-label wiz-opt")
                    yield Input(
                        placeholder="leave empty if the endpoint needs no key",
                        password=True,
                        id="ws-key",
                    )
                    yield Button(
                        "Advanced options ▸", variant="default", id="ws-adv-toggle"
                    )
                    with Vertical(id="wiz-adv"):
                        yield Static(
                            "Health check URL (optional)", classes="wiz-label wiz-opt"
                        )
                        yield Input(
                            placeholder="availability endpoint, probed first",
                            id="ws-health",
                        )
                        yield Static(
                            "Max parallel requests (0 = no limit)",
                            classes="wiz-label wiz-opt",
                        )
                        yield Input(str(0), id="ws-parallel")
                    # The action column (the #mc-btn-col standard): a
                    # vertical stack on the right, the primary Check at
                    # the bottom.
                    with Vertical(id="wiz-actions"):
                        yield Button(
                            "Continue without check",
                            variant="default",
                            id="ws-skip",
                        )
                        yield Button("Check", variant="primary", id="ws-check")
                with Vertical(classes="wiz-step", id="wiz-step-mode"):
                    yield Static(
                        "The model list was fetched from the endpoint. Pick how "
                        "thorough the setup should be.",
                        classes="wiz-hint",
                    )
                    with RadioSet(id="ws-mode-set"):
                        yield RadioButton(
                            "Quick setup (recommended) — one model for everything",
                            value=True,
                        )
                        yield RadioButton(
                            "Advanced setup — models per role, caps and limits"
                        )
                with Vertical(classes="wiz-step", id="wiz-step-quick"):
                    yield Static("", id="ws-quick-hint", classes="wiz-hint")
                    yield OptionList(id="wiz-quick-models")
                    yield Static("Model id", classes="wiz-label")
                    yield Input(
                        placeholder="e.g. gpt-4o (pick from the list or type)",
                        id="ws-model-id",
                    )
                    yield Static(
                        "Caps are pre-filled: context from the gateway response "
                        "(else 200k), reasoning effort medium, max output tokens "
                        "derived from the effort.",
                        classes="wiz-hint",
                    )
                with Vertical(classes="wiz-step", id="wiz-step-roles"):
                    yield Static(
                        "Pick a model per role. Coding and the roles that edit "
                        "or verify code should get the stronger models; the "
                        "utility roles inherit or stay cheap.",
                        classes="wiz-hint",
                    )
                    yield Vertical(id="wiz-roles-list")
                    yield Button("Reset all to one model", id="ws-reset-roles")
                with Vertical(classes="wiz-step", id="wiz-step-caps"):
                    yield Static(
                        "Per-model caps (stored in the user catalog) and the "
                        "global run limits (stored in the USER drcode.json). "
                        "Per-role effort overlays live in the project settings "
                        "and are not part of this wizard.",
                        classes="wiz-hint",
                    )
                    yield Vertical(id="wiz-caps-list")
                    yield Static("Global limits", classes="wiz-label wiz-opt")
                    with Horizontal(classes="wiz-cap-row"):
                        yield Static(
                            "Request limit per run (0 = off)", classes="wiz-hint"
                        )
                        yield Input("500", id="lim-request")
                    with Horizontal(classes="wiz-cap-row"):
                        yield Static(
                            "Run token budget (empty = off)", classes="wiz-hint"
                        )
                        yield Input("", id="lim-run-tokens")
                    with Horizontal(classes="wiz-cap-row"):
                        yield Static("Compaction threshold %", classes="wiz-hint")
                        yield Input("80", id="lim-compaction")
                with Vertical(classes="wiz-step", id="wiz-step-runtime"):
                    yield Static("", id="ws-runtime-note", classes="wiz-hint")
                    yield Vertical(id="wiz-runtime-list")
                with Vertical(classes="wiz-step", id="wiz-step-summary"):
                    yield Static("", id="wiz-summary")
            with Vertical(id="wiz-bottom"):
                yield Static("", id="wiz-status")
                with Horizontal(id="wiz-nav"):
                    yield Static(
                        "esc — work without a model (ask again next start)",
                        id="wiz-hint",
                    )
                    # The nav column (the #mc-btn-col standard): Back above,
                    # the primary Next/Apply at the bottom, pinned to the
                    # dialog's bottom edge.
                    with Vertical(id="wiz-btn-col"):
                        yield Button("Back", id="wiz-back")
                        yield Button("Next", variant="primary", id="wiz-next")

    def on_mount(self) -> None:
        self._show_step(_STEPS_PROVIDER)

    def action_cancel(self) -> None:
        """ESC: keep working without a model (nothing is saved)."""
        self.dismiss(None)

    # -- step plumbing ------------------------------------------------------

    def _set_visible(self, step: str) -> None:
        for name in _STEP_TITLES:
            self.query_one(_step_container_id(name)).set_class(name == step, "visible")

    def _show_step(self, step: str, back_target: str | None = None) -> None:
        self._step = step
        if back_target is not None:
            self._back_target = back_target
        self._set_visible(step)
        self.query_one("#wiz-title", Static).update(_STEP_TITLES[step])
        back = self.query_one("#wiz-back", Button)
        back.set_class(self._back_target is not None, "visible")
        if step == _STEPS_QUICK:
            self._prepare_quick()
        elif step == _STEPS_ROLES:
            self._prepare_roles()
        elif step == _STEPS_CAPS:
            self._prepare_caps()
        elif step == _STEPS_RUNTIME:
            self._prepare_runtime()
        elif step == _STEPS_SUMMARY:
            self._prepare_summary()
        nav = self.query_one("#wiz-next", Button)
        nav.label = "Apply" if step == _STEPS_SUMMARY else "Next"
        self.query_one("#wiz-status", Static).update("")
        if step == _STEPS_PROVIDER:
            self.query_one("#ws-url", Input).focus()
        else:
            self.query_one("#wiz-next", Button).focus()

    def _status(self, message: str, error: bool = False) -> None:
        status = self.query_one("#wiz-status", Static)
        status.update(message)
        status.set_class(error, "error")

    @property
    def _has_entries(self) -> bool:
        return bool(self._entries)

    # -- provider step ------------------------------------------------------

    @on(Button.Pressed, "#ws-adv-toggle")
    def _toggle_advanced(self) -> None:
        adv = self.query_one("#wiz-adv", Vertical)
        visible = not adv.has_class("visible")
        adv.set_class(visible, "visible")
        self.query_one("#ws-adv-toggle", Button).label = (
            "Advanced options ▴" if visible else "Advanced options ▸"
        )

    def _provider_values(self) -> tuple[str, str, str, int | None]:
        base_url = self.query_one("#ws-url", Input).value.strip()
        api_key = self.query_one("#ws-key", Input).value.strip()
        health = self.query_one("#ws-health", Input).value.strip()
        parallel_raw = self.query_one("#ws-parallel", Input).value.strip()
        parallel: int | None = None
        if parallel_raw:
            try:
                parallel = int(parallel_raw)
            except ValueError:
                parallel = None
        return base_url, api_key, health, parallel

    @on(Button.Pressed, "#ws-check")
    async def _check_clicked(self) -> None:
        await self._check_connection()

    @on(Input.Submitted)
    async def _input_submitted(self, event: Input.Submitted) -> None:
        # Enter on the provider step = Check; on the quick step = Next.
        event.stop()
        if self._step == _STEPS_PROVIDER:
            await self._check_connection()
        elif self._step in (
            _STEPS_QUICK,
            _STEPS_MODE,
            _STEPS_ROLES,
            _STEPS_CAPS,
            _STEPS_RUNTIME,
            _STEPS_SUMMARY,
        ):
            self._next_clicked()

    async def _check_connection(self) -> None:
        if self._checking:
            return
        base_url, api_key, health, _ = self._provider_values()
        if not base_url:
            self._status("✗ Base URL is required.", error=True)
            self.query_one("#ws-url", Input).focus()
            return
        self._checking = True
        check = self.query_one("#ws-check", Button)
        check.disabled = True
        try:
            self._status("Checking connection…")
            try:
                entries = await fetch_models(base_url, api_key, timeout=_PROBE_TIMEOUT)
            except ModelFetchError as e:
                if "auth failed" in str(e):
                    self._entries = None
                    self._status(f"✗ The API key was rejected ({e}).", error=True)
                    return
                ok, detail, checked = await probe_model(
                    _PROBE_MODEL_ID,
                    base_url,
                    api_key,
                    timeout=_PROBE_TIMEOUT,
                    health_check_url=health,
                )
                if ok:
                    self._entries = None
                    self._entries_url = ""
                    self._health_check_url = checked or health
                    self._status(
                        "✓ Endpoint reachable, but the model list is "
                        "unavailable — enter the model id manually."
                    )
                    self._goto_after_check()
                else:
                    self._entries = None
                    self._status(
                        f"✗ Endpoint unavailable ({detail}). You can "
                        "continue without checking.",
                        error=True,
                    )
                return
            self._entries = entries
            self._entries_url = base_url
            self._health_check_url = health
            self._status(f"✓ {len(entries)} models fetched.")
            self._goto_after_check()
        finally:
            self._checking = False
            check.disabled = False

    def _goto_after_check(self) -> None:
        if self._has_entries:
            self._show_step(_STEPS_MODE, back_target=_STEPS_PROVIDER)
        else:
            self._pre_runtime = _STEPS_QUICK
            self._show_step(_STEPS_QUICK, back_target=_STEPS_PROVIDER)

    @on(Button.Pressed, "#ws-skip")
    def _skip_clicked(self) -> None:
        base_url, _, _, _ = self._provider_values()
        if not base_url:
            self._status("✗ Base URL is required.", error=True)
            self.query_one("#ws-url", Input).focus()
            return
        if self._entries is not None and self._entries_url == base_url:
            # A previously successful check still counts.
            self._pre_runtime = _STEPS_MODE
            self._show_step(_STEPS_MODE, back_target=_STEPS_PROVIDER)
            return
        self._entries = None
        self._pre_runtime = _STEPS_QUICK
        self._show_step(_STEPS_QUICK, back_target=_STEPS_PROVIDER)

    # -- mode step ----------------------------------------------------------

    @on(Button.Pressed, "#wiz-next")
    def _next_clicked(self) -> None:
        if self._step == _STEPS_MODE:
            buttons = list(self.query_one("#ws-mode-set", RadioSet).query(RadioButton))
            advanced = len(buttons) > 1 and buttons[1].value
            if advanced:
                self._pre_runtime = _STEPS_ROLES
                self._show_step(_STEPS_ROLES, back_target=_STEPS_MODE)
            else:
                self._pre_runtime = _STEPS_QUICK
                self._show_step(_STEPS_QUICK, back_target=_STEPS_MODE)
        elif self._step == _STEPS_QUICK:
            self._quick_next()
        elif self._step == _STEPS_ROLES:
            self._pre_runtime = _STEPS_CAPS
            self._show_step(_STEPS_CAPS, back_target=_STEPS_ROLES)
        elif self._step == _STEPS_CAPS:
            if self._caps_valid():
                self._show_step(_STEPS_RUNTIME, back_target=_STEPS_CAPS)
        elif self._step == _STEPS_RUNTIME:
            self._show_step(_STEPS_SUMMARY, back_target=_STEPS_RUNTIME)
        elif self._step == _STEPS_SUMMARY:
            self._apply()

    @on(Button.Pressed, "#wiz-back")
    def _back_clicked(self) -> None:
        if self._back_target is not None:
            self._show_step(self._back_target)

    # -- quick step ---------------------------------------------------------

    def _prepare_quick(self) -> None:
        option_list = self.query_one("#wiz-quick-models", OptionList)
        option_list.clear_options()
        has_list = self._has_entries
        option_list.display = has_list
        if has_list:
            assert self._entries is not None
            for entry in self._entries:
                ctx = entry.max_context_tokens or _DEFAULT_CONTEXT
                option_list.add_option(
                    Option(f"{entry.id}   ({ctx:,} ctx)", id=entry.id)
                )
        hint = self.query_one("#ws-quick-hint", Static)
        hint.update(
            "Pick a model from the list or type an id manually."
            if has_list
            else "The model list is unavailable — type the model id "
            "manually. Caps default to 200k context and medium effort."
        )
        entries = self._entries
        if entries and not self.query_one("#ws-model-id", Input).value:
            self.query_one("#ws-model-id", Input).value = entries[0].id

    @on(OptionList.OptionHighlighted, "#wiz-quick-models")
    def _quick_option_highlighted(self, event: OptionList.OptionHighlighted) -> None:
        if event.option_id:
            self.query_one("#ws-model-id", Input).value = event.option_id

    def _entry_for(self, model_id: str) -> ModelEntry | None:
        for entry in self._entries or []:
            if entry.id == model_id:
                return entry
        return None

    def _quick_next(self) -> None:
        model_id = self.query_one("#ws-model-id", Input).value.strip()
        if not model_id:
            self._status("✗ Model id is required.", error=True)
            self.query_one("#ws-model-id", Input).focus()
            return
        self._quick_model_id = model_id
        self._pre_runtime = _STEPS_QUICK
        self._show_step(_STEPS_RUNTIME, back_target=_STEPS_QUICK)

    # -- roles step (advanced) ----------------------------------------------

    def _role_select_id(self, role: AgentRole) -> str:
        return f"#role-select-{role.value}"

    def _prepare_roles(self) -> None:
        assert self._entries, "roles step requires a fetched model list"
        entries = self._entries
        model_options = [(e.id, e.id) for e in entries]
        default_id = self._quick_model_id or entries[0].id
        if not any(v == default_id for _, v in model_options):
            default_id = entries[0].id
        container = self.query_one("#wiz-roles-list", Vertical)
        container.remove_children()
        for role in AgentRole:
            hint = _ROLE_HINTS[role]
            if role is AgentRole.CODING:
                options = list(model_options)
                value: str = default_id
            elif role in (AgentRole.RESEARCH, AgentRole.RESOLVER):
                options = [("(inherits coding)", _INHERIT_CODING), *model_options]
                value = _INHERIT_CODING
            elif role is AgentRole.SUBAGENT:
                options = [
                    ("(inherits the parent run's model)", _INHERIT_PARENT),
                    *model_options,
                ]
                value = _INHERIT_PARENT
            else:  # tester / compaction
                options = list(model_options)
                value = default_id
            label = Static(
                f"[b]{role.value}[/b] — {hint}",
                classes="wiz-role-row wiz-role-hint",
            )
            select = Select(
                options,
                value=value,
                allow_blank=False,
                id=f"role-select-{role.value}",
                classes="wiz-role-row wiz-role-select",
            )
            container.mount(label, select)
        container.mount(
            Static(
                "The per-role reasoning-effort overlays are edited in the "
                "project settings, not here.",
                classes="wiz-role-hint",
            )
        )

    @on(Button.Pressed, "#ws-reset-roles")
    def _reset_roles(self) -> None:
        """Reset every role to the default mapping (one model + inherits)."""
        assert self._entries, "roles step requires a fetched model list"
        default_id = self._quick_model_id or self._entries[0].id
        mapping = {
            AgentRole.CODING: default_id,
            AgentRole.TESTER: default_id,
            AgentRole.COMPACTION: default_id,
            AgentRole.RESEARCH: _INHERIT_CODING,
            AgentRole.RESOLVER: _INHERIT_CODING,
            AgentRole.SUBAGENT: _INHERIT_PARENT,
        }
        for role, value in mapping.items():
            self.query_one(self._role_select_id(role), Select).value = value

    # -- caps step (advanced) -----------------------------------------------

    def _selected_role_models(self) -> dict[AgentRole, str]:
        """Role → concrete model id (inherit slots omitted)."""
        out: dict[AgentRole, str] = {}
        for role in AgentRole:
            value = self.query_one(self._role_select_id(role), Select).value
            if isinstance(value, str) and not value.startswith("__inherit"):
                out[role] = value
        return out

    def _prepare_caps(self) -> None:
        unique: list[str] = []
        for model_id in self._selected_role_models().values():
            if model_id not in unique:
                unique.append(model_id)
        self._cap_models = unique
        container = self.query_one("#wiz-caps-list", Vertical)
        container.remove_children()
        for index, model_id in enumerate(unique):
            entry = self._entry_for(model_id)
            ctx = entry.max_context_tokens if entry else _DEFAULT_CONTEXT
            container.mount(
                Static(f"[b]{model_id}[/b]", classes="wiz-cap-row wiz-hint")
            )
            with_row = Vertical(classes="wiz-cap-row")
            container.mount(with_row)
            with_row.mount(Static("Max context tokens", classes="wiz-label wiz-opt"))
            with_row.mount(Input(str(ctx), id=f"cap-ctx-{index}"))
            with_row.mount(
                Static(
                    "Max output tokens (empty = derive from effort)",
                    classes="wiz-label wiz-opt",
                )
            )
            with_row.mount(Input("", id=f"cap-tokens-{index}"))
            with_row.mount(Static("Reasoning effort", classes="wiz-label wiz-opt"))
            with_row.mount(
                Select(
                    [(v, v) for v in (REASONING_EFFORT_OFF, *REASONING_EFFORT_LEVELS)],
                    value=_DEFAULT_EFFORT,
                    allow_blank=False,
                    id=f"cap-effort-{index}",
                )
            )

    def _caps_valid(self) -> bool:
        for index in range(len(self._cap_models)):
            for prefix, label in (
                (f"cap-ctx-{index}", "Max context tokens"),
                (f"cap-tokens-{index}", "Max output tokens"),
            ):
                raw = self.query_one(f"#{prefix}", Input).value.strip()
                if raw:
                    try:
                        if int(raw) <= 0:
                            raise ValueError
                    except ValueError:
                        self._status(
                            f"✗ {label} must be a positive integer.",
                            error=True,
                        )
                        self.query_one(f"#{prefix}", Input).focus()
                        return False
        limits = self._collect_limits()
        return limits is not None

    def _collect_limits(self) -> dict[str, int | None] | None:
        """Parse the global-limits inputs; None = a validation error was
        shown."""
        out: dict[str, int | None] = {}
        request = self._parse_optional_int("#lim-request", "Request limit")
        if isinstance(request, str):
            self._status(f"✗ {request}", error=True)
            return None
        if request is not None:
            out["request_limit"] = request
        run_tokens = self._parse_optional_int("#lim-run-tokens", "Run token budget")
        if isinstance(run_tokens, str):
            self._status(f"✗ {run_tokens}", error=True)
            return None
        if run_tokens is not None:
            out["run_token_limit"] = run_tokens
        compaction = self._parse_optional_int("#lim-compaction", "Compaction threshold")
        if isinstance(compaction, str):
            self._status(f"✗ {compaction}", error=True)
            return None
        if compaction is not None:
            out["compaction_threshold"] = compaction
        return out

    def _parse_optional_int(self, selector: str, label: str) -> int | None | str:
        raw = self.query_one(selector, Input).value.strip()
        if not raw:
            return None
        try:
            value = int(raw)
        except ValueError:
            return f"{label} must be an integer."
        if value < 0:
            return f"{label} must be a non-negative integer."
        return value

    # -- runtime step -------------------------------------------------------

    def _prepare_runtime(self) -> None:
        self._runtime_visited = True
        note = self.query_one("#ws-runtime-note", Static)
        runtime_list = self.query_one("#wiz-runtime-list", Vertical)
        runtime_list.remove_children()
        if self._project_settings_exist:
            note.update(
                "Project settings found (.drcode/settings.json) — they are "
                "kept as is; this step is skipped."
            )
            runtime_list.display = False
            return
        runtime_list.display = True
        note.update(
            "Optional runtime settings for THIS project "
            "(.drcode/settings.json — created on Apply). The recommended "
            "defaults are pre-filled."
        )
        runtime_list.mount(
            Static("Verification (QA tester round)", classes="wiz-label")
        )
        runtime_list.mount(
            Select(
                [(v.label, v.value) for v in VERIFICATION_OPTIONS],
                value=ProjectSettings().verification.value,
                allow_blank=False,
                id="rt-verification",
            )
        )
        runtime_list.mount(Static("Task isolation", classes="wiz-label"))
        runtime_list.mount(
            Select(
                [(v.label, v.value) for v in ISOLATION_OPTIONS],
                value=ProjectSettings().task_isolation.value,
                allow_blank=False,
                id="rt-isolation",
            )
        )
        runtime_list.mount(
            Static(
                "Parallel development slots (needs worktree isolation)",
                classes="wiz-label",
            )
        )
        runtime_list.mount(
            Select(
                [(parallel_tasks_label(n), str(n)) for n in PARALLEL_TASKS_OPTIONS],
                value=str(ProjectSettings().parallel_tasks),
                allow_blank=False,
                id="rt-parallel",
            )
        )
        runtime_list.mount(
            Static(
                "Parallel tester rounds (needs worktree isolation)",
                classes="wiz-label",
            )
        )
        runtime_list.mount(
            Select(
                [(parallel_testers_label(n), str(n)) for n in PARALLEL_TESTERS_OPTIONS],
                value=str(ProjectSettings().parallel_testers),
                allow_blank=False,
                id="rt-testers",
            )
        )
        runtime_list.mount(Static("Git policy (tester commits)", classes="wiz-label"))
        runtime_list.mount(
            Select(
                [
                    (v.label, v.value)
                    for v in (GitPolicy.LOCAL, GitPolicy.PUSH, GitPolicy.OFF)
                ],
                value=ProjectSettings().git_policy.tester.value,
                allow_blank=False,
                id="rt-git",
            )
        )
        runtime_list.mount(
            Static("Stall watchdog (auto-restart of a silent run)", classes="wiz-label")
        )
        runtime_list.mount(
            Select(
                [(v.label, v.value) for v in STALL_NUDGE_OPTIONS],
                value=ProjectSettings().stall_nudge.value,
                allow_blank=False,
                id="rt-stall",
            )
        )
        with_row = Horizontal(classes="wiz-cap-row")
        runtime_list.mount(with_row)
        with_row.mount(Static("Generate task titles", classes="wiz-hint"))
        with_row.mount(
            Switch(value=ProjectSettings().generate_task_titles, id="rt-titles")
        )
        sizer_row = Horizontal(classes="wiz-cap-row")
        runtime_list.mount(sizer_row)
        sizer_row.mount(Static("Task sizer (LLM scope estimate)", classes="wiz-hint"))
        sizer_row.mount(
            Switch(
                value=ProjectSettings().task_sizer is TaskSizerMode.ON,
                id="rt-sizer",
            )
        )
        runtime_list.mount(Static("Symbolic code index", classes="wiz-label"))
        runtime_list.mount(
            Select(
                [(v.label, v.value) for v in CODE_INDEX_MODE_OPTIONS],
                value=ProjectSettings().code_index_mode.value,
                allow_blank=False,
                id="rt-code-index",
            )
        )
        runtime_list.mount(
            Static("Research web fetch (off is the safe default)", classes="wiz-label")
        )
        runtime_list.mount(
            Select(
                [(v.label, v.value) for v in WEB_FETCH_MODE_OPTIONS],
                value=ProjectSettings().web_fetch_mode.value,
                allow_blank=False,
                id="rt-webfetch",
            )
        )
        runtime_list.mount(Button("Keep recommended", id="rt-keep"))

    @on(Button.Pressed, "#rt-keep")
    def _keep_recommended(self) -> None:
        """Reset every runtime widget to the recommended defaults."""
        defaults = ProjectSettings()
        self.query_one("#rt-verification", Select).value = defaults.verification.value
        self.query_one("#rt-isolation", Select).value = defaults.task_isolation.value
        self.query_one("#rt-parallel", Select).value = str(defaults.parallel_tasks)
        self.query_one("#rt-testers", Select).value = str(defaults.parallel_testers)
        self.query_one("#rt-git", Select).value = defaults.git_policy.tester.value
        self.query_one("#rt-stall", Select).value = defaults.stall_nudge.value
        self.query_one("#rt-titles", Switch).value = defaults.generate_task_titles
        self.query_one("#rt-sizer", Switch).value = (
            defaults.task_sizer is TaskSizerMode.ON
        )
        self.query_one("#rt-code-index", Select).value = defaults.code_index_mode.value
        self.query_one("#rt-webfetch", Select).value = defaults.web_fetch_mode.value

    def _collect_project_settings(self) -> ProjectSettings | None:
        if self._project_settings_exist or not self._runtime_visited:
            return None
        parallel_raw = str(self.query_one("#rt-parallel", Select).value)
        testers_raw = str(self.query_one("#rt-testers", Select).value)
        git_raw = str(self.query_one("#rt-git", Select).value)
        return ProjectSettings(
            verification=self._select_enum("#rt-verification", VERIFICATION_OPTIONS),
            task_isolation=self._select_enum("#rt-isolation", ISOLATION_OPTIONS),
            parallel_tasks=int(parallel_raw),
            parallel_testers=int(testers_raw),
            git_policy=GitPolicySetting(tester=GitPolicy(git_raw)),
            stall_nudge=self._select_enum("#rt-stall", STALL_NUDGE_OPTIONS),
            generate_task_titles=self.query_one("#rt-titles", Switch).value,
            task_sizer=(
                TaskSizerMode.ON
                if self.query_one("#rt-sizer", Switch).value
                else TaskSizerMode.OFF
            ),
            code_index_mode=self._select_enum(
                "#rt-code-index", CODE_INDEX_MODE_OPTIONS
            ),
            web_fetch_mode=self._select_enum("#rt-webfetch", WEB_FETCH_MODE_OPTIONS),
        )

    def _select_enum(self, selector: str, options: tuple[Any, ...]) -> Any:
        value = self.query_one(selector, Select).value
        for option in options:
            if option.value == value:
                return option
        return options[0]

    # -- summary ------------------------------------------------------------

    def _project_conflicts(
        self, provider_name: str, known_models: set[str]
    ) -> list[str]:
        """Roles whose project selection will not resolve against the new
        user catalog — they fall back to the user defaults until switched."""
        roles: list[str] = []
        for role, ref in load_project_model_refs(self._project_root).items():
            if not (ref.provider == provider_name and ref.model in known_models):
                roles.append(role.value)
        for role, custom in load_project_custom_models(self._project_root).items():
            if custom.base_url.rstrip("/") != self._current_base_url().rstrip("/"):
                roles.append(role.value)
        return sorted(set(roles))

    def _current_base_url(self) -> str:
        base_url, _, _, _ = self._provider_values()
        return base_url

    def _build_result(self) -> FirstSetupResult | None:
        base_url, api_key, _health, parallel = self._provider_values()
        if not base_url:
            self._status("✗ Base URL is required.", error=True)
            self._show_step(_STEPS_PROVIDER)
            return None
        catalog_names = {p.name for p in UserModelsStore().load().providers}
        provider_name = _provider_name_for(base_url, catalog_names)
        defaults: dict[AgentRole, ModelRef] = {}
        if self._step_path_is_quick():
            model_id = self._quick_model_id
            entry = self._entry_for(model_id)
            models = [
                ModelEntry(
                    id=model_id,
                    max_context_tokens=(
                        entry.max_context_tokens if entry else _DEFAULT_CONTEXT
                    ),
                    reasoning_effort=_DEFAULT_EFFORT,
                )
            ]
            ref = ModelRef(provider=provider_name, model=model_id)
            for role in (AgentRole.CODING, AgentRole.TESTER, AgentRole.COMPACTION):
                defaults[role] = ref
            limits: dict[str, int | None] = {}
        else:
            role_models = self._selected_role_models()
            unique: list[str] = []
            for model_id in role_models.values():
                if model_id not in unique:
                    unique.append(model_id)
            models = []
            for index, model_id in enumerate(self._cap_models):
                entry = self._entry_for(model_id)
                ctx_raw = self.query_one(f"#cap-ctx-{index}", Input).value
                tokens_raw = self.query_one(f"#cap-tokens-{index}", Input).value
                effort = self.query_one(f"#cap-effort-{index}", Select).value
                models.append(
                    ModelEntry(
                        id=model_id,
                        max_context_tokens=(
                            int(ctx_raw) if ctx_raw.strip() else _DEFAULT_CONTEXT
                        ),
                        max_tokens=(int(tokens_raw) if tokens_raw.strip() else None),
                        reasoning_effort=str(effort) if effort else None,
                        price_prompt=entry.price_prompt if entry else None,
                        price_completion=(entry.price_completion if entry else None),
                        price_cache_read=(entry.price_cache_read if entry else None),
                    )
                )
            for role, model_id in role_models.items():
                defaults[role] = ModelRef(provider=provider_name, model=model_id)
            limits = self._collect_limits() or {}
        project_settings = self._collect_project_settings()
        return FirstSetupResult(
            provider_name=provider_name,
            base_url=base_url,
            api_key=api_key,
            # The verified availability endpoint (from the last check) —
            # empty when the user skipped the check.
            health_check_url=self._health_check_url,
            max_parallel_requests=parallel or 0,
            models=models,
            defaults=defaults,
            limits=limits,
            project_settings=project_settings,
        )

    def _step_path_is_quick(self) -> bool:
        return self._pre_runtime == _STEPS_QUICK

    def _prepare_summary(self) -> None:
        result = self._build_result()
        if result is None:
            return
        lines: list[str] = []
        lines.append("[b]User catalog[/b] (~/.config/drcode/models.json):")
        lines.append(
            f"  • provider [b]{result.provider_name}[/b] — {result.base_url}"
            + ("  (api key set)" if result.api_key else "")
        )
        for entry in result.models:
            caps = f"{entry.max_context_tokens:,} ctx"
            if entry.max_tokens:
                caps += f", {entry.max_tokens:,} out"
            if entry.reasoning_effort:
                caps += f", effort {entry.reasoning_effort}"
            lines.append(f"  • model [b]{entry.id}[/b] — {caps}")
        if result.defaults:
            mapping = ", ".join(
                f"{role.value} → {ref.model}" for role, ref in result.defaults.items()
            )
            inherited = [
                role.value for role in AgentRole if role not in result.defaults
            ]
            inherit_note = f" (inherits: {', '.join(inherited)})" if inherited else ""
            lines.append(f"  • defaults: {mapping}{inherit_note}")
        if result.limits:
            rendered = ", ".join(
                f"{key}={value}" for key, value in result.limits.items()
            )
            lines.append(
                f"[b]User limits[/b] (~/.config/drcode/drcode.json): {rendered}"
            )
        else:
            lines.append("[b]User limits[/b]: unchanged (built-in defaults apply).")
        if result.project_settings is not None:
            lines.append(
                "[b]Project settings[/b] (.drcode/settings.json): will be "
                "created with the values chosen above."
            )
        elif self._project_settings_exist:
            lines.append("[b]Project settings[/b]: found — kept as is.")
        conflicts = self._project_conflicts(
            result.provider_name,
            {entry.id for entry in result.models},
        )
        if conflicts:
            lines.append("")
            lines.append(
                "[yellow]Warning:[/yellow] the project's .drcode/drcode.json "
                f"selects models for roles {', '.join(conflicts)} that are "
                "not in the new catalog — these roles will work on the user "
                "defaults until you switch them in the project settings."
            )
        lines.append("")
        lines.append("The project's .drcode/drcode.json is [b]not[/b] modified.")
        self.query_one("#wiz-summary", Static).update("\n".join(lines))

    # -- apply ---------------------------------------------------------------

    def _apply(self) -> None:
        result = self._build_result()
        if result is None:
            return
        self.dismiss(result)
