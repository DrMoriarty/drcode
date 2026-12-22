"""Task settings dialogs — the TWO modal forms for the task-management
project preferences.

The former single overloaded "Task settings…" dialog is split by the
settings' nature (the user's variant 3 of the settings redesign):

- :class:`ProjectEnvironmentDialog` ("Project environment…") — the
  project INFRASTRUCTURE, configured once and rarely revisited: the
  workflow presets, the task-isolation cluster (isolation, start
  branch, parallelism, worktree removal/snapshot), completed-task
  retention, the per-role git policies, keep-awake and the MCP server;
- :class:`AgentRuntimeDialog` ("Agent runtime…") — the RUNTIME
  behavior, tuned more often: subagent budgets, the research agent's
  web fetch, the code index, the context-management cluster, testing
  (verification, dev rounds, nudge, ESC stop) and the agent-behavior
  toggles — organized into TWO tabs: "General" (all the fields above,
  opened by default) and "Skills" (the per-role enablement toggles
  of the discovered custom skills, :mod:`drcode.skills`).

Both are opened from the Settings palette (``ProjectEnvironment`` /
``AgentRuntimeCommandProvider`` → ``action_open_project_environment`` /
``action_open_agent_runtime``). Each dialog:

- works on a DEEP COPY of the saved settings: nothing is persisted until
  Apply (ESC dismisses with None and discards everything);
- the environment dialog offers the workflow presets as a two-column
  radio grid on top — picking one applies it to the draft (it may also
  touch the runtime dialog's `verification` field — the draft is shared
  state, the runtime dialog picks the change up on its next open) and
  every field widget of THIS dialog updates in place; "Custom" is only
  the display state of a draft matching no preset (not a choice);
- groups its field widgets into sections (ts-section headers) — the
  closely-related fields sit side by side in two-column rows — marking
  fields that differ from the saved values and dimming the currently
  dormant ones (their value parks and activates when the governing
  field turns on — the user's choice is never silently rewritten);
- re-renders a hint panel on every draft change from
  :func:`drcode.settings.task_settings_hints` — one shared source of
  the coupling rules, with an optional fix button per hint the user
  must press explicitly. Each dialog renders ONLY the hints of its own
  fields (:attr:`SettingsHint.scope`).

On Apply the draft is handed back to the app layer
(``SettingsLayer._task_settings_done`` → ``action_apply_task_settings``)
which persists it once and replays the same side effects as the
per-field actions. The draft is a FULL copy of the settings, so either
dialog can be applied through the same merge (``copy_task_settings``).
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches
from textual.screen import ModalScreen
from textual.widgets import (
    Button,
    Input,
    Label,
    RadioButton,
    RadioSet,
    Select,
    Static,
    TabbedContent,
    TabPane,
)

from .. import config
from ..settings import (
    DEV_ROUNDS_OPTIONS,
    ESC_ABORT_OPTIONS,
    GIT_POLICY_OPTIONS,
    ISOLATION_OPTIONS,
    PARALLEL_TASKS_OPTIONS,
    PARALLEL_TESTERS_OPTIONS,
    PRINCIPLES_MODE_OPTIONS,
    RETENTION_OPTIONS,
    STALL_NUDGE_OPTIONS,
    SUBAGENTS_OPTIONS,
    TOOL_BATCH_LIMIT_OPTIONS,
    WEB_FETCH_MODE_OPTIONS,
    WORKTREE_REMOVAL_OPTIONS,
    WORKTREE_SNAPSHOT_OPTIONS,
    CodeIndexMode,
    CompletedRetention,
    EscAbort,
    GitPolicy,
    PrinciplesMode,
    PrinciplesRegistrySummary,
    ProjectSettings,
    StallNudge,
    SubagentUsageSummary,
    TaskIsolation,
    TaskSizerMode,
    Verification,
    WebFetchMode,
    WorktreeRemoval,
    WorktreeSnapshot,
    dev_rounds_label,
    normalize_host_entry,
    parallel_tasks_label,
    parallel_testers_label,
    subagents_label,
    task_settings_hints,
    tool_batch_limit_label,
)
from ..skills import GLOBAL_SKILLS_DIRNAME, ROLE_KEYS, discover_skills
from .command_providers import WORKFLOW_PRESETS, workflow_preset_for
from .toggle_row import ToggleRow

if TYPE_CHECKING:
    from ..skills import Skill
    from .app import DrCodeApp


def copy_task_settings(dst: ProjectSettings, src: ProjectSettings) -> None:
    """Copy the task-management fields of `src` into `dst` IN PLACE.

    The app's live settings object is shared (the TaskEnvironment holds
    the same instance so isolation toggles propagate to the next
    activation), so an accepted draft is merged field-by-field instead of
    replacing the object. Deliberately only the fields the dialogs edit —
    the rest of ProjectSettings (GitHub, voice, …) is untouched. BOTH
    dialogs apply through this one merge: a dialog's draft is a deep copy
    of the live settings with only its own fields edited, so the fields
    the OTHER dialog owns pass through unchanged.
    """
    dst.completed_retention = src.completed_retention
    dst.esc_abort = src.esc_abort
    dst.verification = src.verification
    dst.git_policy.tester = src.git_policy.tester
    dst.git_policy.research = src.git_policy.research
    dst.max_dev_rounds = src.max_dev_rounds
    dst.stall_nudge = src.stall_nudge
    dst.task_isolation = src.task_isolation
    dst.parallel_tasks = src.parallel_tasks
    dst.parallel_testers = src.parallel_testers
    dst.tool_batch_limit = src.tool_batch_limit
    dst.subagents_coder = src.subagents_coder
    dst.subagents_researcher = src.subagents_researcher
    dst.web_fetch_mode = src.web_fetch_mode
    dst.code_index_mode = src.code_index_mode
    dst.principles_mode = src.principles_mode
    dst.web_fetch_allow_hosts = list(src.web_fetch_allow_hosts)
    dst.web_fetch_block_hosts = list(src.web_fetch_block_hosts)
    dst.local_network_allow = list(src.local_network_allow)
    dst.agent_creates_drafts = src.agent_creates_drafts
    dst.resolver_autostart = src.resolver_autostart
    dst.generate_task_titles = src.generate_task_titles
    dst.task_sizer = src.task_sizer
    dst.eviction_hint = src.eviction_hint
    dst.redact_secrets_on_completion = src.redact_secrets_on_completion
    dst.auto_context_unloading = src.auto_context_unloading
    dst.thinking_keep_recent_turns = src.thinking_keep_recent_turns
    dst.todo_tail = src.todo_tail
    dst.compaction_resume_min_tokens = src.compaction_resume_min_tokens
    dst.background_compaction = src.background_compaction
    dst.worktree_removal = src.worktree_removal
    dst.worktree_snapshot = src.worktree_snapshot
    dst.isolation_start_branch = src.isolation_start_branch
    dst.keep_awake = src.keep_awake
    # Skills enablement (the Agent-runtime dialog's Skills tab): a fresh
    # dict/list copy — the draft's map must not alias the live settings.
    dst.skills_enabled = {
        role: list(names) for role, names in src.skills_enabled.items()
    }
    dst.mcp_enabled = src.mcp_enabled
    dst.hard_sandbox = src.hard_sandbox


def _parse_host_list(text: str) -> list[str]:
    """Parse a host-list Input into normalized entries.

    Delegates the normalization to `drcode.settings.normalize_host_entry`
    (the same function `ProjectSettings` runs on load) so a comma-, space-
    or newline-separated field, a pasted URL or a `host:port` entry all end
    up identical to what a hand-edited settings.json would produce —
    duplicates drop out, junk is skipped, the user's order is kept.
    """
    hosts: list[str] = []
    for chunk in text.replace(",", " ").replace("\n", " ").split():
        host = normalize_host_entry(chunk)
        if host and host not in hosts:
            hosts.append(host)
    return hosts


def _split_entries(text: str) -> list[str]:
    """Split a comma-/space-/newline-separated Input into raw entries.

    Same separators as `_parse_host_list`, but WITHOUT host normalization
    (it would mangle `192.168.97.0/24` into `192.168.97.0`): entries are
    kept verbatim, in the user's order, minus exact duplicates. Validation
    belongs to `ProjectSettings` (`local_network_allow` validator).
    """
    entries: list[str] = []
    for chunk in text.replace(",", " ").replace("\n", " ").split():
        if chunk not in entries:
            entries.append(chunk)
    return entries


class DialogScroll(VerticalScroll):
    """Dialog scroll area: on a line-granular scroll change a full
    refresh — the CHOPS renderer misses the viewport's last line in its
    dirty regions during wheel-event scrolling (same workaround as
    ConflictView/CheckOutputView in merge_screen)."""

    def watch_scroll_y(self, old_value: float, new_value: float) -> None:
        super().watch_scroll_y(old_value, new_value)
        if round(old_value) != round(new_value):
            self.refresh()


class TaskSettingsDialogBase(ModalScreen[ProjectSettings | None]):
    """Shared machinery of the two task-settings dialogs: the deep-copy
    draft, the section/row CSS, the changed/dormant marking helpers, the
    scoped hint panel and the Apply / ESC-to-cancel contract. Subclasses
    provide the field widgets (:meth:`compose`), their handlers and
    :meth:`_sync_fields`; :attr:`HINT_SCOPES` selects which of
    :func:`task_settings_hints`' hints this dialog renders (each dialog
    shows only the hints of its own fields)."""

    BINDINGS: ClassVar = [
        Binding("escape", "cancel", "Close", priority=True),
    ]

    AUTO_LABEL = "auto (HEAD branch)"

    # The SettingsHint.scopes this dialog renders (see SettingsHint.scope).
    HINT_SCOPES: ClassVar[frozenset[str]] = frozenset()

    # The dialog's title line (a Static under #ts-dialog).
    DIALOG_TITLE: ClassVar[str] = "Task settings"

    DEFAULT_CSS = """
    TaskSettingsDialogBase {
        align: center middle;
    }
    #ts-dialog {
        width: 96;
        max-width: 95%;
        height: auto;
        max-height: 92%;
        padding: 0 2 1 2;
        background: $panel;
        border: thick $accent;
    }
    #ts-title {
        color: $text;
        text-style: bold;
        margin-bottom: 1;
    }
    #ts-body {
        height: auto;
        max-height: 24;
        overflow-y: auto;
    }
    /* The Agent-runtime dialog's tab body: auto height bounded by the
       same budget #ts-body had, so the dialog never outgrows the
       screen; each pane scrolls through its own DialogScroll. */
    #ts-tabs {
        height: auto;
        max-height: 26;
    }
    #ts-tabs TabPane {
        height: auto;
        padding: 0;
    }
    #ts-skills-body {
        height: auto;
        max-height: 24;
        overflow-y: auto;
    }
    /* The rows container: MUST be height auto. A plain Vertical defaults
       to height 1fr + overflow hidden — inside the DialogScroll it would
       expand to the viewport and CLIP every row past the fold with no
       scrollbar (the scroll area would never learn its content is
       taller). Height auto lets the rows push the scroll area's content
       height, engaging its overflow-y scrollbar. */
    #ts-skills-list {
        height: auto;
    }
    .ts-skill {
        height: auto;
        margin-top: 1;
    }
    /* A skill description can be arbitrarily long (the whole SKILL.md
       frontmatter) — cap it at 3 wrapped lines and clip the rest; the
       full text stays reachable via the label's tooltip. */
    .ts-skill-desc {
        max-height: 3;
    }
    .ts-skill-name {
        color: $text;
        text-style: bold;
        width: 1fr;
        height: auto;
    }
    .ts-skill-meta {
        width: 1fr;
        height: auto;
        color: $text-muted;
    }
    .ts-skill-warn {
        width: 1fr;
        height: auto;
        color: $warning;
    }
    .ts-skill-error {
        width: 1fr;
        height: auto;
        color: $error;
    }
    .ts-skill-checks {
        width: auto;
        height: auto;
        /* Keep the stacked toggles hugging the row's right edge. */
        align-horizontal: right;
    }
    .ts-skill-check {
        width: auto;
        margin-left: 1;
        height: auto;
        /* The General tab's flat toggle look (the ToggleRow reference
           styling): transparent, borderless, no padding — the round
           glyph, nothing else. */
        background: transparent;
        border: none;
        padding: 0;
        margin-right: 1;
    }
    #ts-skills-refresh {
        width: auto;
        height: auto;
        margin-top: 1;
    }
    #ts-skills-buttons {
        height: auto;
        margin-top: 1;
    }
    #ts-skills-buttons Button {
        width: auto;
        height: auto;
        margin-right: 1;
    }
    .ts-section {
        color: $text;
        text-style: bold;
        margin-top: 1;
        background: $panel;
    }
    .ts-label {
        width: 1fr; /* fill the row/column so long text WRAPS, never clips */
        height: auto; /* grow with the wrapped line count */
        color: $text-muted;
        margin-top: 0; /* compact widgets need no border-spacing */
    }
    /* One blank line ABOVE a setting that follows another setting (not
       a section header): ToggleRows carry their own margin-top, but the
       plain .ts-row rows and .ts-label labels start flush against the
       previous setting. Declare AFTER .ts-label so a label carrying
       both classes wins the margin. */
    .ts-gap {
        margin-top: 1;
    }
    #ts-preset {
        margin-top: 1;
        layout: grid;
        grid-size: 2;
    }
    .ts-row {
        height: auto;
    }
    .ts-col {
        width: 1fr;
        height: auto;
    }
    .ts-row .ts-col:first-child {
        margin-right: 1;
    }
    Select {
        width: 1fr;
    }
    /* Both short numeric fields of the context-management cluster sit
       LEFT of their descriptions and share the SAME pinned width (the
       larger of the two) so the two rows read as one aligned column.
       The width MUST be pinned: the Input's default width is 100%,
       which would squeeze the 1fr description label down to ~one
       character per wrapped line and blow the auto-height row into a
       huge blank gap. */
    #ts-thinking-keep {
        width: 10; /* aligned to the compaction threshold's width */
        margin-top: 0;
        margin-right: 1; /* gap between the field and its description */
    }
    /* The pre-run compaction threshold: a SHORT numeric field (6
       characters) sitting LEFT of its description, on one line with the
       description's first line. */
    #ts-compaction-resume {
        width: 10; /* 6 editable characters + the border — the larger
                       of the two fields; the thinking window matches */
        margin-top: 0;
        margin-right: 1; /* gap between the field and its description */
    }
    /* The Principles digest mode combobox: pinned to the minimum width
       that shows the longest value ("auto") on ONE line — the closed
       SelectCurrent needs 4 (text) + 2 (arrow + its padding) + 4 (inner
       padding) + 2 (border) = 12 columns; the dropdown overlay matches
       the select's width, so the options never wrap either. */
    #ts-principles-mode {
        width: 12;
        margin-top: 0;
        margin-right: 1; /* gap between the field and its description */
    }
    /* The "Changed" marker: a border-tint is useless under the compact
       form styles (the border the signal used to color is gone). Boolean
       toggles are ToggleRows — their tint goes on the row's Label (the
       ToggleRow's own CSS; the glyph renders identically on and off);
       for Select the tint goes on the child SelectCurrent
       — its opaque background hides the parent's tint. */
    Select.changed > SelectCurrent {
        background-tint: $warning 25%;
        color: $warning;
    }
    .ts-dormant {
        opacity: 0.55;
    }
    .ts-hidden {
        display: none;
    }
    #ts-hints {
        height: auto;
        max-height: 8;
        overflow-y: auto;
        margin-top: 1;
    }
    .ts-hint {
        height: auto;
        margin-bottom: 1;
    }
    .ts-hint.dormant {
        color: $warning;
    }
    .ts-hint.conflict {
        color: $error;
        text-style: bold;
    }
    .ts-hint.info {
        color: $text-muted;
    }
    .ts-hint-empty {
        color: $text-disabled;
    }
    .ts-hint-text {
        width: 1fr;
    }
    .ts-fix {
        width: auto;
        margin-left: 1;
        height: auto;
    }
    #ts-workflow-info {
        width: 1fr; /* wrap long info lines instead of overflowing the dialog */
        color: $text-muted;
        margin-top: 1;
    }
    /* Footer: the esc-note fills the left side, the action column hugs
       the right edge (the #mc-btn-col reference in model_setup_app). */
    #ts-footer {
        dock: bottom;
        height: auto;
        margin-top: 1;
    }
    #ts-buttons {
        width: auto;
        height: auto;
        margin-left: 1;
    }
    /* Equal-width buttons (Cancel is the wider label: 6 chars + padding),
       Cancel above the primary Apply with one blank row between; the
       docked footer pushes the column's last row (Apply) against the
       dialog's bottom edge. */
    #ts-buttons Button {
        min-width: 0;
        width: 8;
    }
    #ts-apply {
        margin-top: 1;
    }
    #ts-esc-note {
        width: 1fr;
        /* Full footer height so `content-align` can drop the text onto
           the column's bottom row, next to Apply. */
        height: 100%;
        content-align: right bottom;
        color: $text-disabled;
    }
    """

    def __init__(
        self,
        settings: ProjectSettings,
        *,
        git_available: bool | None = None,
        subagent_usage: SubagentUsageSummary | None = None,
        principles_registry: PrinciplesRegistrySummary | None = None,
    ) -> None:
        super().__init__()
        self._original = settings.model_copy(deep=True)
        self._draft = settings.model_copy(deep=True)
        # None = derive from the app's TaskEnvironment at mount time.
        self._git_available = git_available
        # delegate_research usage counts (from the per-day project stats)
        # for the "enabled but never used" hint; None = no stats handy.
        self._subagent_usage = subagent_usage
        # Per-status counts of the architecture-principle registry for the
        # principles hints (only the Project-environment dialog passes
        # them — the field lives there).
        self._principles_registry = principles_registry
        self._branches: list[str] = []
        # fix-button id -> the hint's fix callable (rebuilt per render).
        self._fixes: dict[str, Callable[[ProjectSettings], None]] = {}

    # -- composition -----------------------------------------------------------

    def _branch_options(self) -> list[tuple[str, str]]:
        """The isolation-start-branch options: auto + every local branch,
        plus the draft's current value when git does not list it (a
        parked branch name must stay selectable — never rewritten)."""
        options: list[tuple[str, str]] = [(self.AUTO_LABEL, "")]
        options.extend((branch, branch) for branch in self._branches)
        current = self._draft.isolation_start_branch
        if current and current not in {value for _, value in options}:
            options.append((current, current))
        return options

    def compose(self) -> ComposeResult:
        raise NotImplementedError

    def _yield_action_footer(self) -> ComposeResult:
        """The shared bottom zone of both dialogs: the esc-note stays in
        the footer's left side while the actions become a vertical column
        on the right — Cancel above the primary Apply, Apply the lowest
        row (pinned to the dialog's bottom edge by the footer's dock),
        one blank row between them."""
        with Horizontal(id="ts-footer"):
            yield Static("esc — discard all changes", id="ts-esc-note")
            with Vertical(id="ts-buttons"):
                yield Button("Cancel", id="ts-cancel")
                yield Button("Apply", variant="primary", id="ts-apply")

    def _drcode_app(self) -> DrCodeApp:
        from .app import DrCodeApp

        app = self.app
        assert isinstance(app, DrCodeApp)
        return app

    def _compaction_model_differs(self) -> bool:
        """The live model-equality verdict of the background-compaction
        gate (`core/pipeline_compaction._maybe_start_background_compaction`):
        the feature activates only when the resolved COMPACTION model
        exists and differs from every serving role's model (coding and
        research — the only roles serving a main transcript; the research
        key already falls back to the coding model). False = the gate
        would refuse to start a background summarization → the runtime
        hint stays visible."""
        from ..providers import AgentRole

        app = self._drcode_app()
        comp_key = app.resolved_model_key(AgentRole.COMPACTION)
        if not comp_key:
            return False
        serve_keys = {
            app.resolved_model_key(AgentRole.CODING),
            app.resolved_model_key(AgentRole.RESEARCH),
        }
        if "" in serve_keys:
            # A serving role resolves to nothing — the gate returns early
            # for its tasks; the condition does not hold.
            return False
        return comp_key not in serve_keys

    def on_mount(self) -> None:
        if self._git_available is None:
            app = self._drcode_app()
            self._git_available = app.task_env.available
        self._refresh()

    # -- draft -> widgets ------------------------------------------------------

    def _set_select(self, selector: str, value: object) -> None:
        select = self.query_one(selector, Select)
        if select.value != value:
            # Programmatic sync must never post Select.Changed: Textual
            # delivers messages asynchronously, so such an event can be
            # STALE by the time its handler runs (the user has already
            # moved the widget on) — the handler would re-apply the stale
            # value into the draft and _refresh() would answer by writing
            # another widget, regenerating events forever (the
            # both-subagents-selects flicker loop).
            with self.prevent(Select.Changed):
                select.value = value  # type: ignore[assignment]

    def _set_toggle(self, selector: str, value: bool) -> None:
        toggle = self.query_one(selector, RadioButton)
        if toggle.value != value:
            with self.prevent(RadioButton.Changed):  # same staleness rule
                toggle.value = value

    def _sync_fields(self) -> None:
        """Push the draft into this dialog's field widgets and mark/dim
        them (the subclass's field set; after a preset pick where one
        exists)."""

    def _sync_hints(self) -> None:
        hints = task_settings_hints(
            self._draft,
            git_available=bool(self._git_available),
            subagent_usage=self._subagent_usage,
            compaction_model_differs=self._compaction_model_differs(),
            principles_registry=self._principles_registry,
        )
        panel = self.query_one("#ts-hints", Vertical)
        self._fixes = {}
        rows: list[Static | Horizontal] = []
        for i, hint in enumerate(hints):
            if hint.scope not in self.HINT_SCOPES:
                continue  # another dialog's field — rendered there
            children: list[Static | Button] = [
                Static(hint.text, classes="ts-hint-text")
            ]
            if hint.fix is not None:
                button_id = f"ts-fix-{i}"
                self._fixes[button_id] = hint.fix
                children.append(
                    Button(
                        hint.fix_label or "Fix",
                        id=button_id,
                        classes="ts-fix",
                    )
                )
            rows.append(Horizontal(*children, classes=f"ts-hint {hint.severity}"))
        panel.remove_children()
        if rows:
            panel.mount(*rows)
        else:
            empty = self._empty_hints_message()
            if empty is not None:
                panel.mount(Static(empty, classes="ts-hint-empty"))

    def _empty_hints_message(self) -> str | None:
        """The footer line shown when no scoped hints apply; ``None``
        renders nothing. Subclasses (tabbed dialogs) override it to make
        the footer line tab-scoped."""
        return "No conflicts — every setting takes effect."

    def _refresh(self) -> None:
        self._sync_fields()
        self._sync_hints()

    # -- widgets -> draft ------------------------------------------------------
    # Only genuine user edits reach these handlers: the programmatic
    # widget writes in _refresh are wrapped in self.prevent(...) so they
    # never post Changed messages at all (Textual delivers messages
    # asynchronously — an un-prevented sync write can come back as a
    # STALE event and re-enter its handler after the user has already
    # moved the widget on). The handlers keep the "does the event value
    # already equal the draft" guard as the second half of the loop
    # protection.

    @on(Button.Pressed, ".ts-fix")
    def _fix_pressed(self, event: Button.Pressed) -> None:
        fix = self._fixes.get(event.button.id or "")
        if fix is not None:
            fix(self._draft)
            self._refresh()

    # -- apply / cancel ----------------------------------------------------------

    @on(Button.Pressed, "#ts-apply")
    def _apply_pressed(self) -> None:
        self.dismiss(self._draft)

    @on(Button.Pressed, "#ts-cancel")
    def _cancel_pressed(self) -> None:
        self.dismiss(None)

    def action_cancel(self) -> None:
        self.dismiss(None)


class ProjectEnvironmentDialog(TaskSettingsDialogBase):
    """The "Project environment…" dialog — the project INFRASTRUCTURE
    preferences, set once and rarely revisited: workflow presets, the
    task-isolation cluster, completed-task retention, the per-role git
    policies, keep-awake, the MCP server and the architecture-principles
    digest mode. Renders only the environment-scoped hints (parallel-
    dormant, worktree-without-git, the parked isolation fields, the
    principles-registry notes)."""

    DIALOG_TITLE: ClassVar[str] = "Project environment"

    HINT_SCOPES: ClassVar[frozenset[str]] = frozenset({"environment"})

    def compose(self) -> ComposeResult:
        d = self._draft
        matched = workflow_preset_for(d)
        with Vertical(id="ts-dialog"):
            yield Static(self.DIALOG_TITLE, id="ts-title")
            with DialogScroll(id="ts-body"):
                yield Label("Workflow preset", classes="ts-section")
                with RadioSet(id="ts-preset"):
                    for preset in WORKFLOW_PRESETS:
                        yield RadioButton(
                            preset.label,
                            value=matched is preset,
                            id=f"ts-preset-{preset.key}",
                        )
                    yield RadioButton(
                        "Custom", value=matched is None, id="ts-preset-custom"
                    )
                yield Label("Workflow", classes="ts-section")
                with Horizontal(classes="ts-row"):
                    with Vertical(classes="ts-col"):
                        yield Label("Task isolation", classes="ts-label")
                        yield Select(
                            [(o.label, o) for o in ISOLATION_OPTIONS],
                            value=d.task_isolation,
                            allow_blank=False,
                            id="ts-isolation",
                        )
                    with Vertical(classes="ts-col"):
                        yield Label("Isolation start branch", classes="ts-label")
                        yield Select(
                            self._branch_options(),
                            value=d.isolation_start_branch,
                            allow_blank=False,
                            id="ts-start-branch",
                        )
                with Horizontal(classes="ts-row"):
                    with Vertical(classes="ts-col"):
                        yield Label("Parallel tasks", classes="ts-label")
                        yield Select(
                            [
                                (parallel_tasks_label(n), n)
                                for n in PARALLEL_TASKS_OPTIONS
                            ],
                            value=d.parallel_tasks,
                            allow_blank=False,
                            id="ts-parallel",
                        )
                    with Vertical(classes="ts-col"):
                        yield Label("Parallel testers", classes="ts-label")
                        yield Select(
                            [
                                (parallel_testers_label(n), n)
                                for n in PARALLEL_TESTERS_OPTIONS
                            ],
                            value=d.parallel_testers,
                            allow_blank=False,
                            id="ts-testers",
                        )
                with Horizontal(classes="ts-row"):
                    with Vertical(classes="ts-col"):
                        yield Label("Worktree removal", classes="ts-label")
                        yield Select(
                            [(o.label, o) for o in WORKTREE_REMOVAL_OPTIONS],
                            value=d.worktree_removal,
                            allow_blank=False,
                            id="ts-removal",
                        )
                    with Vertical(classes="ts-col"):
                        yield Label("Worktree snapshot", classes="ts-label")
                        yield Select(
                            [(o.label, o) for o in WORKTREE_SNAPSHOT_OPTIONS],
                            value=d.worktree_snapshot,
                            allow_blank=False,
                            id="ts-snapshot",
                        )
                with Horizontal(classes="ts-row"), Vertical(classes="ts-col"):
                    yield Label("Auto-delete completed tasks", classes="ts-label")
                    yield Select(
                        [(o.label, o) for o in RETENTION_OPTIONS],
                        value=d.completed_retention,
                        allow_blank=False,
                        id="ts-retention",
                    )
                yield Label("Git", classes="ts-section")
                with Horizontal(classes="ts-row"):
                    with Vertical(classes="ts-col"):
                        yield Label("Git (tester)", classes="ts-label")
                        yield Select(
                            [(o.label, o) for o in GIT_POLICY_OPTIONS],
                            value=d.git_policy.tester,
                            allow_blank=False,
                            id="ts-git-tester",
                        )
                    with Vertical(classes="ts-col"):
                        yield Label("Git (research)", classes="ts-label")
                        yield Select(
                            [(o.label, o) for o in GIT_POLICY_OPTIONS],
                            value=d.git_policy.research,
                            allow_blank=False,
                            id="ts-git-research",
                        )
                with Horizontal(classes="ts-row"):
                    with Vertical(classes="ts-col"):
                        yield ToggleRow(
                            "Keep computer awake",
                            value=d.keep_awake,
                            toggle_id="ts-keep-awake",
                        )
                    with Vertical(classes="ts-col"):
                        yield ToggleRow(
                            "MCP server",
                            value=d.mcp_enabled,
                            toggle_id="ts-mcp-enabled",
                        )
                with Horizontal(classes="ts-row"):
                    with Vertical(classes="ts-col"):
                        yield ToggleRow(
                            "Hard sandbox",
                            value=d.hard_sandbox,
                            toggle_id="ts-hard-sandbox",
                        )
                    with Vertical(classes="ts-col"):
                        yield Label(
                            "Runs the agents' tool layer in the hardened "
                            "sandbox mode (stage 1 — the flag only; the "
                            "tool and OS layers of the chain activate in "
                            "their own stages)",
                            classes="ts-label",
                        )
                yield Label("Principles digest", classes="ts-section")
                yield Label("Principles digest", classes="ts-label")
                with Horizontal(classes="ts-row"):
                    yield Select(
                        [(o.label, o) for o in PRINCIPLES_MODE_OPTIONS],
                        value=d.principles_mode,
                        allow_blank=False,
                        id="ts-principles-mode",
                    )
                    yield Label(
                        "Injects the accepted architecture principles "
                        "(.drcode/architecture/) as a static digest "
                        "next to AGENTS.md into the coding/tester/"
                        "research agents and registers read_principle; "
                        "the tester fails a task that violates one "
                        "(auto = on as soon as the registry holds "
                        "principles)",
                        classes="ts-label",
                    )
            yield Vertical(id="ts-hints")
            yield Static("", id="ts-workflow-info")
            yield from self._yield_action_footer()

    def on_mount(self) -> None:
        super().on_mount()
        self._fill_workflow_info()
        self.run_worker(self._load_branches(), exclusive=True, group="ts-branches")

    def _fill_workflow_info(self) -> None:
        """The bottom info block: the status of the optional custom team
        workflow (the former "Workflow" Settings entry, now folded here —
        informational, nothing to toggle)."""
        try:
            lines = self._drcode_app().workflow_info_lines()
        except Exception:  # noqa: BLE001 — info must never break the dialog
            lines = []
        self.query_one("#ts-workflow-info", Static).update("\n".join(lines))

    async def _load_branches(self) -> None:
        """Fetch the repository's local branches (off the event loop) and
        refresh the start-branch options; without git the select keeps
        just the auto entry."""
        try:
            app = self._drcode_app()
            if app.task_env.available:
                self._branches = await asyncio.to_thread(app.task_env.local_branches)
        except Exception:  # noqa: BLE001 — a broken git must not kill the dialog
            self._branches = []
        if not self.is_mounted:  # dismissed while git ran
            return
        select = self.query_one("#ts-start-branch", Select)
        # set_options RESETS the selection (to the first option) and posts
        # a Select.Changed with that reset value — a stale event that would
        # clobber the draft after this worker returns. Suppress the event
        # and re-apply the draft value explicitly instead of relying on
        # set_options preserving it.
        with self.prevent(Select.Changed):
            select.set_options(self._branch_options())
            if select.value != self._draft.isolation_start_branch:
                select.value = self._draft.isolation_start_branch
        self._refresh()

    # -- draft -> widgets ------------------------------------------------------

    def _sync_preset(self) -> None:
        """Press the radio of the preset the draft currently matches, or
        "Custom" when it matches none (the display-state rule)."""
        matched = workflow_preset_for(self._draft)
        for preset in WORKFLOW_PRESETS:
            radio = self.query_one(f"#ts-preset-{preset.key}", RadioButton)
            should = matched is preset
            if radio.value != should:
                radio.value = should
        custom_radio = self.query_one("#ts-preset-custom", RadioButton)
        if custom_radio.value != (matched is None):
            custom_radio.value = matched is None

    def _sync_fields(self) -> None:
        """Push the draft into the field widgets (after a preset pick) and
        mark/dim them."""
        d = self._draft
        o = self._original
        self._sync_preset()
        self._set_select("#ts-isolation", d.task_isolation)
        self._set_select("#ts-start-branch", d.isolation_start_branch)
        self._set_select("#ts-parallel", d.parallel_tasks)
        self._set_select("#ts-testers", d.parallel_testers)
        self._set_select("#ts-removal", d.worktree_removal)
        self._set_select("#ts-snapshot", d.worktree_snapshot)
        self._set_select("#ts-git-tester", d.git_policy.tester)
        self._set_select("#ts-git-research", d.git_policy.research)
        self._set_select("#ts-retention", d.completed_retention)
        self._set_toggle("#ts-keep-awake", d.keep_awake)
        self._set_toggle("#ts-mcp-enabled", d.mcp_enabled)
        self._set_toggle("#ts-hard-sandbox", d.hard_sandbox)
        self._set_select("#ts-principles-mode", d.principles_mode)
        changed = {
            "#ts-isolation": d.task_isolation is not o.task_isolation,
            "#ts-start-branch": d.isolation_start_branch != o.isolation_start_branch,
            "#ts-parallel": d.parallel_tasks != o.parallel_tasks,
            "#ts-testers": d.parallel_testers != o.parallel_testers,
            "#ts-removal": d.worktree_removal is not o.worktree_removal,
            "#ts-snapshot": d.worktree_snapshot is not o.worktree_snapshot,
            "#ts-git-tester": d.git_policy.tester is not o.git_policy.tester,
            "#ts-git-research": d.git_policy.research is not o.git_policy.research,
            "#ts-retention": d.completed_retention is not o.completed_retention,
            "#ts-keep-awake": d.keep_awake != o.keep_awake,
            "#ts-mcp-enabled": d.mcp_enabled != o.mcp_enabled,
            "#ts-hard-sandbox": d.hard_sandbox != o.hard_sandbox,
            "#ts-principles-mode": d.principles_mode is not o.principles_mode,
        }
        for selector, is_changed in changed.items():
            widget = self.query_one(selector)
            if isinstance(widget, RadioButton) and isinstance(widget.parent, ToggleRow):
                # A toggle's changed marker rides the row's Label, not the
                # glyph (the glyph renders identically on and off).
                widget.parent.set_changed(is_changed)
            else:
                widget.set_class(is_changed, "changed")
        dormant: set[str] = set()
        if d.task_isolation is not TaskIsolation.WORKTREE:
            dormant |= {
                "#ts-start-branch",
                "#ts-parallel",
                "#ts-testers",
                "#ts-removal",
                "#ts-snapshot",
            }
        if d.verification is Verification.NONE:
            dormant.add("#ts-git-tester")
        for selector in (
            "#ts-start-branch",
            "#ts-parallel",
            "#ts-testers",
            "#ts-removal",
            "#ts-snapshot",
            "#ts-git-tester",
        ):
            self.query_one(selector).set_class(selector in dormant, "ts-dormant")

    # -- widgets -> draft ------------------------------------------------------

    @on(RadioSet.Changed, "#ts-preset")
    def _preset_changed(self, event: RadioSet.Changed) -> None:
        index = event.index
        matched = workflow_preset_for(self._draft)
        matched_index = (
            WORKFLOW_PRESETS.index(matched)
            if matched is not None
            else len(WORKFLOW_PRESETS)
        )
        if index == matched_index:
            # The pressed radio is already the truth (programmatic sync,
            # or a "Custom" pick on a draft matching no preset).
            return
        if index >= len(WORKFLOW_PRESETS):
            # "Custom" picked: a display state, never an applier.
            self._refresh()
            return
        # A preset is a multi-field applier over the draft; it may also
        # touch verification — an Agent-runtime field that has no widget
        # HERE. The draft carries it (workflow_preset_for keeps matching),
        # and the runtime dialog shows it on its next open.
        WORKFLOW_PRESETS[index].apply(self._draft)
        self._refresh()

    @on(Select.Changed, "#ts-isolation")
    def _isolation_changed(self, event: Select.Changed) -> None:
        if isinstance(event.value, TaskIsolation) and (
            event.value is not self._draft.task_isolation
        ):
            self._draft.task_isolation = event.value
            self._refresh()

    @on(Select.Changed, "#ts-start-branch")
    def _start_branch_changed(self, event: Select.Changed) -> None:
        if isinstance(event.value, str) and (
            event.value != self._draft.isolation_start_branch
        ):
            self._draft.isolation_start_branch = event.value
            self._refresh()

    @on(Select.Changed, "#ts-parallel")
    def _parallel_changed(self, event: Select.Changed) -> None:
        if isinstance(event.value, int) and event.value != self._draft.parallel_tasks:
            self._draft.parallel_tasks = event.value
            self._refresh()

    @on(Select.Changed, "#ts-testers")
    def _testers_changed(self, event: Select.Changed) -> None:
        if isinstance(event.value, int) and event.value != self._draft.parallel_testers:
            self._draft.parallel_testers = event.value
            self._refresh()

    @on(Select.Changed, "#ts-removal")
    def _removal_changed(self, event: Select.Changed) -> None:
        if isinstance(event.value, WorktreeRemoval) and (
            event.value is not self._draft.worktree_removal
        ):
            self._draft.worktree_removal = event.value
            self._refresh()

    @on(Select.Changed, "#ts-snapshot")
    def _snapshot_changed(self, event: Select.Changed) -> None:
        if isinstance(event.value, WorktreeSnapshot) and (
            event.value is not self._draft.worktree_snapshot
        ):
            self._draft.worktree_snapshot = event.value
            self._refresh()

    @on(Select.Changed, "#ts-git-tester")
    def _git_tester_changed(self, event: Select.Changed) -> None:
        if isinstance(event.value, GitPolicy) and (
            event.value is not self._draft.git_policy.tester
        ):
            self._draft.git_policy.tester = event.value
            self._refresh()

    @on(Select.Changed, "#ts-git-research")
    def _git_research_changed(self, event: Select.Changed) -> None:
        if isinstance(event.value, GitPolicy) and (
            event.value is not self._draft.git_policy.research
        ):
            self._draft.git_policy.research = event.value
            self._refresh()

    @on(Select.Changed, "#ts-retention")
    def _retention_changed(self, event: Select.Changed) -> None:
        if isinstance(event.value, CompletedRetention) and (
            event.value is not self._draft.completed_retention
        ):
            self._draft.completed_retention = event.value
            self._refresh()

    @on(RadioButton.Changed, "#ts-keep-awake")
    def _keep_awake_changed(self, event: RadioButton.Changed) -> None:
        if event.value != self._draft.keep_awake:
            self._draft.keep_awake = event.value
            self._refresh()

    @on(RadioButton.Changed, "#ts-mcp-enabled")
    def _mcp_enabled_changed(self, event: RadioButton.Changed) -> None:
        if event.value != self._draft.mcp_enabled:
            self._draft.mcp_enabled = event.value
            self._refresh()

    @on(RadioButton.Changed, "#ts-hard-sandbox")
    def _hard_sandbox_changed(self, event: RadioButton.Changed) -> None:
        if event.value != self._draft.hard_sandbox:
            self._draft.hard_sandbox = event.value
            self._refresh()

    @on(Select.Changed, "#ts-principles-mode")
    def _principles_mode_changed(self, event: Select.Changed) -> None:
        if isinstance(event.value, PrinciplesMode) and (
            event.value is not self._draft.principles_mode
        ):
            self._draft.principles_mode = event.value
            self._refresh()


class AgentRuntimeDialog(TaskSettingsDialogBase):
    """The "Agent runtime…" dialog — the RUNTIME behavior preferences,
    tuned more often: subagent budgets, the research agent's web fetch,
    the code index, the context-management cluster, testing and the
    agent-behavior toggles — plus a second "Skills" tab with the
    per-role enablement of the discovered custom skills (``drcode.skills``).
    Renders only the runtime-scoped hints (web fetch, subagents usage,
    background compaction, and the cross verification→git(tester)
    coupling — the hint sits with its GOVERNING field, verification).

    Tabs: "General" (every field above, opened by default) and "Skills"
    (one row per discovered skill with research/coder/tester round
    toggles — the same RadioButton glyph the General tab uses). The
    Skills tab follows the SAME draft model as the
    General fields: a toggle flips ``skills_enabled`` on the
    dialog's deep-copy draft and nothing is persisted until the shared
    Apply button (``#ts-apply``); Cancel/ESC dismisses with None and
    discards the toggles together with every other edit. Persistence
    itself stays with the app layer (``_task_settings_done`` → the
    atomic ``ProjectSettingsStore``), so a corrupted settings.json can
    never crash the dialog (principle 0c5910b6). Shadowed global skills
    (overridden by a same-name project one) and invalid skills are
    shown with their toggles disabled; a skill holding non-markdown
    files carries an informational scripts warning — enabling it needs
    no confirmation, the agent simply gains run_bash access to those
    files. While the Skills tab is active the footer below the tabs
    carries the skills-scoped note "Skill changes take effect for NEW
    runs only." (the General-tab "No conflicts …" line and the runtime
    hint rows describe General fields only)."""

    DIALOG_TITLE: ClassVar[str] = "Agent runtime"

    HINT_SCOPES: ClassVar[frozenset[str]] = frozenset({"runtime"})

    SKILLS_FOOTER_NOTE: ClassVar[str] = "Skill changes take effect for NEW runs only."

    def __init__(
        self,
        settings: ProjectSettings,
        *,
        git_available: bool | None = None,
        subagent_usage: SubagentUsageSummary | None = None,
        principles_registry: PrinciplesRegistrySummary | None = None,
    ) -> None:
        super().__init__(
            settings,
            git_available=git_available,
            subagent_usage=subagent_usage,
            principles_registry=principles_registry,
        )
        # The discovered skills (filled in by the mount-time scan and the
        # "refresh" button) and the toggle-id -> (skill name, role)
        # mapping of the currently built rows.
        self._skills: list[Skill] = []
        self._skill_toggles: dict[str, tuple[str, str]] = {}

    def compose(self) -> ComposeResult:
        d = self._draft
        with Vertical(id="ts-dialog"):
            yield Static(self.DIALOG_TITLE, id="ts-title")
            with TabbedContent(id="ts-tabs"):
                with (
                    TabPane("General", id="ts-tab-general"),
                    DialogScroll(id="ts-body"),
                ):
                    yield Label("Subagents", classes="ts-section")
                    with Horizontal(classes="ts-row"):
                        with Vertical(classes="ts-col"):
                            yield Label("Subagents (researcher)", classes="ts-label")
                            yield Select(
                                [(subagents_label(n), n) for n in SUBAGENTS_OPTIONS],
                                value=d.subagents_researcher,
                                allow_blank=False,
                                id="ts-subagents-researcher",
                            )
                        with Vertical(classes="ts-col"):
                            yield Label("Subagents (coder)", classes="ts-label")
                            yield Select(
                                [(subagents_label(n), n) for n in SUBAGENTS_OPTIONS],
                                value=d.subagents_coder,
                                allow_blank=False,
                                id="ts-subagents-coder",
                            )
                    yield Label("Research web fetch", classes="ts-section")
                    with Horizontal(classes="ts-row"):
                        with Vertical(classes="ts-col"):
                            yield Label("Research web fetch", classes="ts-label")
                            yield Select(
                                [(o.label, o) for o in WEB_FETCH_MODE_OPTIONS],
                                value=d.web_fetch_mode,
                                allow_blank=False,
                                id="ts-web-fetch-mode",
                            )
                        with Vertical(classes="ts-col"):
                            yield Label(
                                "Web fetch allow list (comma-separated hosts)",
                                classes="ts-label",
                            )
                            yield Input(
                                value=", ".join(d.web_fetch_allow_hosts),
                                id="ts-web-fetch-allow",
                                placeholder="docs.example.com, github.com",
                            )
                        with Vertical(classes="ts-col", id="ts-web-fetch-block-col"):
                            yield Label(
                                "Web fetch block list (comma-separated hosts) — "
                                "these hosts are refused; private and "
                                "link-local addresses are refused in every "
                                "mode",
                                id="ts-web-fetch-block-label",
                                classes="ts-label",
                            )
                            yield Input(
                                value=", ".join(d.web_fetch_block_hosts),
                                id="ts-web-fetch-block",
                                placeholder="(empty — nothing blocked)",
                            )
                    # Always visible: the setting also governs run_bash, not
                    # only web_fetch, so it is NOT mode-driven.
                    yield Label(
                        "Local networks (comma-separated subnets / domain "
                        "suffixes) — reachable by agents' curl and web_fetch",
                        classes="ts-label",
                    )
                    yield Input(
                        value=", ".join(d.local_network_allow),
                        id="ts-local-network-allow",
                        placeholder="orb.local, 192.168.97.0/24, 172.17.0.0/16",
                    )
                    yield Label("Code index", classes="ts-section")
                    yield ToggleRow(
                        "Code index — the agents get the code_symbols/"
                        "code_callers/code_refs tools (a tree-sitter symbol "
                        "index of the project; the first ON costs one full "
                        "indexing pass); off: nothing is indexed, the agents "
                        "navigate with grep/read as before",
                        value=d.code_index_mode is CodeIndexMode.ON,
                        toggle_id="ts-code-index-mode",
                    )
                    yield Label("Context management", classes="ts-section")
                    yield ToggleRow(
                        "Context-eviction hint — remind the model about "
                        "mark_unneeded when the context fill passes ~half its "
                        "window (useful only on some setups)",
                        value=d.eviction_hint,
                        toggle_id="ts-eviction-hint",
                    )
                    yield ToggleRow(
                        "Automatic context unloading — auto-clear old tool "
                        "results (collapse to re-runnable stubs) once they age "
                        "past ~10 model exchanges; off: results are cleared "
                        "only when the agent marks them mark_unneeded",
                        value=d.auto_context_unloading,
                        toggle_id="ts-auto-unload",
                    )
                    yield ToggleRow(
                        "Live todo tail — attach the task's live checklist to "
                        "every model request as a trailing message (off: the "
                        "requests are never modified; the checklist stays in "
                        "the TUI)",
                        value=d.todo_tail,
                        toggle_id="ts-todo-tail",
                    )
                    yield ToggleRow(
                        "Background compaction — prepare the context summary "
                        "before the compaction threshold is crossed, without "
                        "pausing the run (needs a compaction model different "
                        "from the agent's model; held summaries are lost on "
                        "restart)",
                        value=d.background_compaction,
                        toggle_id="ts-background-compaction",
                    )
                    with Horizontal(classes="ts-row ts-gap"):
                        yield Input(
                            value=str(d.thinking_keep_recent_turns),
                            id="ts-thinking-keep",
                            placeholder="0",
                            max_length=3,
                        )
                        yield Label(
                            "Thinking window — model exchanges whose reasoning "
                            "stays in the history verbatim; older thinking is "
                            "stripped in batches to cut the re-prefilled tokens "
                            "(reasoning models only; 0 = off)",
                            classes="ts-label",
                        )
                    with Horizontal(classes="ts-row ts-gap"):
                        yield Input(
                            value=str(d.compaction_resume_min_tokens),
                            id="ts-compaction-resume",
                            placeholder="0",
                            max_length=6,
                        )
                        yield Label(
                            "Pre-run compaction threshold (tokens) — when a "
                            "task resumes after ≥3 min idle (cache burnt out) "
                            "and its transcript exceeds this fill, compact it "
                            "before the first turn; below 20000 = off",
                            classes="ts-label",
                        )
                    yield Label("Testing", classes="ts-section")
                    yield ToggleRow(
                        "Verification — the tester round: after development "
                        "a tester verifies the task before it completes "
                        "(off: tasks complete right after development; the "
                        "tester's Git policy stays parked)",
                        value=d.verification is Verification.TESTER,
                        toggle_id="ts-verification",
                    )
                    yield ToggleRow(
                        "Resolver autostart — a parked merge conflict is "
                        "handed to the automatic conflict resolver "
                        "(startup scan, failed hook merge); off: conflicts "
                        "wait for the manual A / a key",
                        value=d.resolver_autostart,
                        toggle_id="ts-resolver-autostart",
                    )
                    yield Label("Max development rounds", classes="ts-label ts-gap")
                    yield Select(
                        [(dev_rounds_label(n), n) for n in DEV_ROUNDS_OPTIONS],
                        value=d.max_dev_rounds,
                        allow_blank=False,
                        id="ts-dev-rounds",
                    )
                    with Horizontal(classes="ts-row ts-gap"):
                        with Vertical(classes="ts-col"):
                            yield Label("Nudge stalled agent after", classes="ts-label")
                            yield Select(
                                [(o.label, o) for o in STALL_NUDGE_OPTIONS],
                                value=d.stall_nudge,
                                allow_blank=False,
                                id="ts-nudge",
                            )
                        with Vertical(classes="ts-col"):
                            yield Label("ESC stop behavior", classes="ts-label")
                            yield Select(
                                [(o.label, o) for o in ESC_ABORT_OPTIONS],
                                value=d.esc_abort,
                                allow_blank=False,
                                id="ts-esc-abort",
                            )
                    yield Label("Agent behavior", classes="ts-section")
                    yield Label(
                        "Tool calls per response — how many distinct tool "
                        "calls of ONE model response run; the rest are "
                        "answered with a re-issue notice",
                        classes="ts-label",
                    )
                    yield Select(
                        [
                            (tool_batch_limit_label(n), n)
                            for n in TOOL_BATCH_LIMIT_OPTIONS
                        ],
                        value=d.tool_batch_limit,
                        allow_blank=False,
                        id="ts-tool-batch-limit",
                    )
                    yield ToggleRow(
                        "Agent creates drafts — the agents' task-creation tools "
                        "(research: bug/feature, tester: bug) create DRAFT tasks; "
                        "a draft does not enter the queue until you open and "
                        "finish it",
                        value=d.agent_creates_drafts,
                        toggle_id="ts-agent-drafts",
                    )
                    yield ToggleRow(
                        "Generate task titles — the agent names a task from its "
                        "description on the task's first activation (once per "
                        "task; a failure keeps the first-line title)",
                        value=d.generate_task_titles,
                        toggle_id="ts-generate-titles",
                    )
                    yield ToggleRow(
                        "Task sizer — an LLM estimates the task's scope "
                        "(deliverables, verification criterion, model-run "
                        "estimate) before its first development activation; "
                        "a split/clarify verdict pauses the task on an open "
                        "question you answer",
                        value=d.task_sizer is TaskSizerMode.ON,
                        toggle_id="ts-task-sizer",
                    )
                    yield ToggleRow(
                        "Redact secrets on completion — when a task turns "
                        "COMPLETED, credential-like strings (provider tokens, "
                        "Bearer, JWT, GUIDs) are IRREVERSIBLY masked in its "
                        "transcripts, title, events and search/archive copies",
                        value=d.redact_secrets_on_completion,
                        toggle_id="ts-redact-secrets",
                    )
                with (
                    TabPane("Skills", id="ts-tab-skills"),
                    DialogScroll(id="ts-skills-body"),
                ):
                    yield Static(id="ts-skills-paths", classes="ts-skill-meta")
                    yield Label(
                        "No skills found. Create a folder holding a"
                        " SKILL.md in .drcode/skills/<name>/ (project —"
                        " overrides global) or in the global skills"
                        " folder above.",
                        id="ts-skills-empty",
                        classes="ts-skill-meta",
                    )
                    with Vertical(id="ts-skills-list"):
                        pass  # rows are built by the mount-time scan
                    with Horizontal(id="ts-skills-buttons"):
                        yield Button("Install skill…", id="ts-skills-install")
                        yield Button(
                            "Install with agent…", id="ts-skills-install-agent"
                        )
                        yield Button("Refresh list", id="ts-skills-refresh")
            yield Vertical(id="ts-hints")
            yield from self._yield_action_footer()

    # -- draft -> widgets ------------------------------------------------------

    def _skills_tab_active(self) -> bool:
        """True while the Skills tab pane is the active one (the footer
        line below the tabs follows the tab)."""
        return self.query_one("#ts-tabs", TabbedContent).active == "ts-tab-skills"

    def _empty_hints_message(self) -> str | None:
        if self._skills_tab_active():
            # The General-tab reassurance ("No conflicts …") describes the
            # General fields only; on the Skills tab the footer carries the
            # skills-scoped note instead.
            return self.SKILLS_FOOTER_NOTE
        return super()._empty_hints_message()

    def _sync_hints(self) -> None:
        if self._skills_tab_active():
            # The runtime hint rows describe GENERAL-tab fields (web
            # fetch, subagents, compaction); on the Skills tab the footer
            # shows the skills note alone — the rows come back when the
            # user switches back to General.
            panel = self.query_one("#ts-hints", Vertical)
            panel.remove_children()
            panel.mount(Static(self.SKILLS_FOOTER_NOTE, classes="ts-hint-empty"))
            return
        super()._sync_hints()

    @on(TabbedContent.TabActivated, "#ts-tabs")
    def _tab_activated(self, event: TabbedContent.TabActivated) -> None:
        # The footer line is tab-scoped: re-render it on every switch.
        self._sync_hints()

    def _sync_fields(self) -> None:
        """Push the draft into the field widgets and mark/hide them."""
        d = self._draft
        o = self._original
        self._set_select("#ts-subagents-coder", d.subagents_coder)
        self._set_select("#ts-subagents-researcher", d.subagents_researcher)
        self._set_select("#ts-web-fetch-mode", d.web_fetch_mode)
        self._set_toggle("#ts-code-index-mode", d.code_index_mode is CodeIndexMode.ON)
        self._set_toggle("#ts-verification", d.verification is Verification.TESTER)
        self._set_toggle("#ts-resolver-autostart", d.resolver_autostart)
        self._set_select("#ts-dev-rounds", d.max_dev_rounds)
        self._set_select("#ts-nudge", d.stall_nudge)
        self._set_select("#ts-esc-abort", d.esc_abort)
        self._set_select("#ts-tool-batch-limit", d.tool_batch_limit)
        self._set_toggle("#ts-agent-drafts", d.agent_creates_drafts)
        self._set_toggle("#ts-generate-titles", d.generate_task_titles)
        self._set_toggle("#ts-task-sizer", d.task_sizer is TaskSizerMode.ON)
        self._set_toggle("#ts-eviction-hint", d.eviction_hint)
        self._set_toggle("#ts-redact-secrets", d.redact_secrets_on_completion)
        self._set_toggle("#ts-auto-unload", d.auto_context_unloading)
        self._set_toggle("#ts-todo-tail", d.todo_tail)
        self._set_toggle("#ts-background-compaction", d.background_compaction)
        resume_input = self.query_one("#ts-compaction-resume", Input)
        if resume_input.value != str(d.compaction_resume_min_tokens):
            with self.prevent(Input.Changed):  # same staleness rule
                resume_input.value = str(d.compaction_resume_min_tokens)
        thinking_input = self.query_one("#ts-thinking-keep", Input)
        if thinking_input.value != str(d.thinking_keep_recent_turns):
            with self.prevent(Input.Changed):  # same staleness rule
                thinking_input.value = str(d.thinking_keep_recent_turns)
        changed = {
            "#ts-subagents-coder": d.subagents_coder != o.subagents_coder,
            "#ts-subagents-researcher": (
                d.subagents_researcher != o.subagents_researcher
            ),
            "#ts-web-fetch-mode": d.web_fetch_mode is not o.web_fetch_mode,
            "#ts-code-index-mode": d.code_index_mode is not o.code_index_mode,
            "#ts-web-fetch-allow": d.web_fetch_allow_hosts != o.web_fetch_allow_hosts,
            "#ts-web-fetch-block": d.web_fetch_block_hosts != o.web_fetch_block_hosts,
            "#ts-local-network-allow": d.local_network_allow != o.local_network_allow,
            "#ts-verification": d.verification is not o.verification,
            "#ts-resolver-autostart": (d.resolver_autostart != o.resolver_autostart),
            "#ts-dev-rounds": d.max_dev_rounds != o.max_dev_rounds,
            "#ts-nudge": d.stall_nudge is not o.stall_nudge,
            "#ts-esc-abort": d.esc_abort is not o.esc_abort,
            "#ts-tool-batch-limit": d.tool_batch_limit != o.tool_batch_limit,
            "#ts-agent-drafts": d.agent_creates_drafts != o.agent_creates_drafts,
            "#ts-generate-titles": (d.generate_task_titles != o.generate_task_titles),
            "#ts-task-sizer": d.task_sizer is not o.task_sizer,
            "#ts-eviction-hint": d.eviction_hint != o.eviction_hint,
            "#ts-redact-secrets": (
                d.redact_secrets_on_completion != o.redact_secrets_on_completion
            ),
            "#ts-auto-unload": (d.auto_context_unloading != o.auto_context_unloading),
            "#ts-todo-tail": d.todo_tail != o.todo_tail,
            "#ts-background-compaction": (
                d.background_compaction != o.background_compaction
            ),
            "#ts-compaction-resume": (
                d.compaction_resume_min_tokens != o.compaction_resume_min_tokens
            ),
            "#ts-thinking-keep": (
                d.thinking_keep_recent_turns != o.thinking_keep_recent_turns
            ),
        }
        for selector, is_changed in changed.items():
            widget = self.query_one(selector)
            if isinstance(widget, RadioButton) and isinstance(widget.parent, ToggleRow):
                # A toggle's changed marker rides the row's Label, not the
                # glyph (the glyph renders identically on and off).
                widget.parent.set_changed(is_changed)
            else:
                widget.set_class(is_changed, "changed")
        # Web fetch host lists (their values are kept in the dormant modes,
        # never rewritten — the user's entries come back when the mode
        # turns on): each list belongs to its own mode — the allow list
        # shows ONLY in allowlist mode, the block list ONLY in blacklist
        # mode; `off` and `unrestricted` hide BOTH lists (dormant — the
        # saved values have no effect there). Each field hides through its
        # own ts-col in the mode row, independently.
        allow_visible = d.web_fetch_mode is WebFetchMode.ALLOWLIST
        block_visible = d.web_fetch_mode is WebFetchMode.ALL
        allow_col = self.query_one("#ts-web-fetch-allow").parent
        assert allow_col is not None  # the input always sits in a ts-col
        allow_col.set_class(not allow_visible, "ts-hidden")
        self.query_one("#ts-web-fetch-block-col").set_class(
            not block_visible, "ts-hidden"
        )
        self._sync_skills_fields()

    # -- Skills tab ------------------------------------------------------------

    def on_mount(self) -> None:
        super().on_mount()
        # The initial skills scan: a filesystem walk of two small
        # directories, run off the event loop like the branch listing of
        # the environment dialog; the rows appear a beat after the tab.
        self.run_worker(self._load_skills(), exclusive=True, group="ts-skills")

    async def _load_skills(self) -> None:
        """Re-scan the skills directories and rebuild the Skills tab rows
        (the mount-time initial pass and the "Refresh list" button)."""
        try:
            app = self._drcode_app()
            skills = await asyncio.to_thread(discover_skills, app.project_root)
        except Exception:  # noqa: BLE001 — a broken skills scan must not
            skills = []  # kill the dialog (principle 717651f7)
        if not self.is_mounted:  # dismissed while the scan ran
            return
        self._skills = skills
        self._rebuild_skills()

    def _rebuild_skills(self) -> None:
        """Rebuild the Skills tab's rows from ``self._skills``.

        One row per skill: the name, the source (project/global), the
        description (capped at 3 wrapped lines, full text on the
        tooltip) and the warnings (invalid, shadowed by a
        same-name project skill, contains scripts), plus a
        research/coder/tester toggle per role. Shadowed and invalid
        skills render with DISABLED toggles (a shadowed global skill
        never reaches a prompt, an invalid one is skipped entirely).
        The toggle values come from the DRAFT (``skills_enabled``), so
        a refresh never discards un-applied toggles. Built with plain
        constructors (not the compose ``with``-form): the rows are
        mounted at refresh time, not compose time."""
        list_view = self.query_one("#ts-skills-list", Vertical)
        paths = self.query_one("#ts-skills-paths", Static)
        try:
            global_dir: Path | None = config._USER_CONFIG_DIR / GLOBAL_SKILLS_DIRNAME
        except Exception:  # noqa: BLE001 — config seam must never crash
            global_dir = None  # the dialog
        project_dir = self._drcode_app().project_root / ".drcode" / "skills"
        paths.update(f"Project skills: {project_dir}  ·  Global skills: {global_dir}")
        empty = self.query_one("#ts-skills-empty", Label)
        empty.set_class(bool(self._skills), "ts-hidden")
        # Drop the stale rows and their id->(name, role) mapping first:
        # the rebuild is the single source of truth for both.
        self._skill_toggles = {}
        list_view.remove_children()
        rows: list[Vertical] = []
        for i, skill in enumerate(self._skills):
            blocked = (not skill.valid) or skill.shadowed
            warnings_: list[Label] = []
            if not skill.valid:
                warnings_.append(
                    Label(f"invalid: {skill.error}", classes="ts-skill-error")
                )
            if skill.shadowed:
                warnings_.append(
                    Label(
                        "shadowed — overridden by a same-name project skill",
                        classes="ts-skill-warn",
                    )
                )
            if skill.has_scripts:
                warnings_.append(
                    Label(
                        "contains scripts (non-markdown files) — the agent "
                        "will be able to run them via run_bash",
                        classes="ts-skill-warn",
                    )
                )
            checks = [
                # The round glyph of the General tab's toggles (the
                # ToggleRow reference look): a standalone RadioButton —
                # NOT inside a RadioSet, so the three role buttons of a
                # row toggle independently like checkboxes did.
                RadioButton(
                    role,
                    value=skill.name in (self._draft.skills_enabled.get(role) or []),
                    disabled=blocked,
                    id=f"ts-skill-{i}-{role}",
                    classes="ts-skill-check",
                )
                for role in ROLE_KEYS
            ]
            description = skill.description or "no description"
            desc_label = Label(
                description,
                classes="ts-skill-meta ts-skill-desc",
            )
            # The full text (the visible label is capped at 3 wrapped
            # lines by .ts-skill-desc). Set as an attribute: Label's
            # constructor does not forward the tooltip kwarg.
            desc_label.tooltip = description
            name_col = Vertical(
                Label(f"{skill.name} — {skill.source}", classes="ts-skill-name"),
                desc_label,
                classes="ts-col",
            )
            # The three role toggles sit in their own narrow COLUMN to the
            # right: stacking them vertically frees the row's width for
            # the description (which is capped at 3 wrapped lines and
            # therefore starves in a wide horizontal layout).
            checks_col = Vertical(*checks, classes="ts-skill-checks")
            # The warnings render BELOW the name/description + toggles
            # row, at the row's FULL width — they are long sentences and
            # wrap better without the toggle column stealing their span.
            rows.append(
                Vertical(
                    Horizontal(name_col, checks_col, classes="ts-row"),
                    *warnings_,
                    classes="ts-skill",
                )
            )
        if rows:
            list_view.mount(*rows)
        # Record the fresh id->(name, role) mapping AFTER the widgets are
        # built (mounting does not change the ids).
        self._skill_toggles = {
            f"ts-skill-{i}-{role}": (skill.name, role)
            for i, skill in enumerate(self._skills)
            for role in ROLE_KEYS
        }
        self._sync_skills_fields()

    def _sync_skills_fields(self) -> None:
        """Push the draft's ``skills_enabled`` into the skill toggles
        (the same prevent-stale-events rule as every other field)."""
        for cb_id, (name, role) in self._skill_toggles.items():
            try:
                cb = self.query_one(f"#{cb_id}", RadioButton)
            except NoMatches:  # rows not built (yet) — nothing to sync
                continue
            value = name in (self._draft.skills_enabled.get(role) or [])
            if cb.value != value:
                with self.prevent(RadioButton.Changed):
                    cb.value = value

    @on(RadioButton.Changed, ".ts-skill-check")
    def _skill_toggle_changed(self, event: RadioButton.Changed) -> None:
        """A role toggle writes straight into the dialog's DRAFT
        (``skills_enabled``); persistence happens only on the shared
        Apply, Cancel/ESC discards it with the rest."""
        mapping = self._skill_toggles.get(event.radio_button.id or "")
        if mapping is None:  # a stale row's event after a rebuild
            return
        name, role = mapping
        roles = dict(self._draft.skills_enabled)
        names = [n for n in roles.get(role, []) if n != name]
        if event.value:
            names.append(name)
        if names:
            roles[role] = names
        else:
            roles.pop(role, None)  # an empty role list normalizes to {}
        self._draft.skills_enabled = roles

    @on(Button.Pressed, "#ts-skills-refresh")
    def _skills_refresh_pressed(self) -> None:
        self.run_worker(self._load_skills(), exclusive=True, group="ts-skills")

    @on(Button.Pressed, "#ts-skills-install")
    def _skills_install_pressed(self) -> None:
        """Open the "Install skill" dialog (the deterministic installer);
        a successful install re-scans the skills list so the new folder
        shows up with its per-role toggles (all OFF)."""
        if self._drcode_app().package_drift_guard():  # lazy import below
            return
        from .skill_install_dialog import SkillInstallDialog

        self.app.push_screen(
            SkillInstallDialog(self._drcode_app().project_root),
            self._skill_installed,
        )

    @on(Button.Pressed, "#ts-skills-install-agent")
    def _skills_install_agent_pressed(self) -> None:
        """Open the skill-install SESSION screen (stage 4): the
        agent-driven installation for sources the deterministic installer
        cannot mine (an llms.txt-style instruction file) — every
        side-effecting step confirmed in the UI. A successful install
        re-scans the skills list (the new folder shows up all OFF)."""
        app = self._drcode_app()
        if app.package_drift_guard():  # lazy import below
            return
        from .skill_install_screen import SkillInstallScreen

        self.app.push_screen(
            SkillInstallScreen(app.project_root, app.config),
            self._skill_installed,
        )

    def _skill_installed(self, installed: bool | None) -> None:
        if installed:
            self.run_worker(self._load_skills(), exclusive=True, group="ts-skills")

    # -- widgets -> draft ------------------------------------------------------

    @on(Select.Changed, "#ts-subagents-coder")
    def _subagents_coder_changed(self, event: Select.Changed) -> None:
        if isinstance(event.value, int) and (
            event.value != self._draft.subagents_coder
        ):
            self._draft.subagents_coder = event.value
            self._refresh()

    @on(Select.Changed, "#ts-subagents-researcher")
    def _subagents_researcher_changed(self, event: Select.Changed) -> None:
        if isinstance(event.value, int) and (
            event.value != self._draft.subagents_researcher
        ):
            self._draft.subagents_researcher = event.value
            self._refresh()

    @on(Select.Changed, "#ts-web-fetch-mode")
    def _web_fetch_mode_changed(self, event: Select.Changed) -> None:
        if isinstance(event.value, WebFetchMode) and (
            event.value is not self._draft.web_fetch_mode
        ):
            self._draft.web_fetch_mode = event.value
            self._refresh()

    @on(RadioButton.Changed, "#ts-code-index-mode")
    def _code_index_mode_changed(self, event: RadioButton.Changed) -> None:
        value = CodeIndexMode.ON if event.value else CodeIndexMode.OFF
        if value is not self._draft.code_index_mode:
            self._draft.code_index_mode = value
            self._refresh()

    @on(Input.Changed, "#ts-web-fetch-allow")
    def _web_fetch_allow_changed(self, event: Input.Changed) -> None:
        hosts = _parse_host_list(event.value)
        if hosts != self._draft.web_fetch_allow_hosts:
            self._draft.web_fetch_allow_hosts = hosts
            self._refresh()

    @on(Input.Changed, "#ts-web-fetch-block")
    def _web_fetch_block_changed(self, event: Input.Changed) -> None:
        hosts = _parse_host_list(event.value)
        if hosts != self._draft.web_fetch_block_hosts:
            self._draft.web_fetch_block_hosts = hosts
            self._refresh()

    @on(Input.Changed, "#ts-local-network-allow")
    def _local_network_allow_changed(self, event: Input.Changed) -> None:
        # No validation here: over-broad/junk entries are dropped by the
        # ProjectSettings validator on save/load.
        entries = _split_entries(event.value)
        if entries != self._draft.local_network_allow:
            self._draft.local_network_allow = entries
            self._refresh()

    @on(RadioButton.Changed, "#ts-verification")
    def _verification_changed(self, event: RadioButton.Changed) -> None:
        value = Verification.TESTER if event.value else Verification.NONE
        if value is not self._draft.verification:
            self._draft.verification = value
            self._refresh()

    @on(RadioButton.Changed, "#ts-resolver-autostart")
    def _resolver_autostart_changed(self, event: RadioButton.Changed) -> None:
        if event.value != self._draft.resolver_autostart:
            self._draft.resolver_autostart = event.value
            self._refresh()

    @on(Select.Changed, "#ts-dev-rounds")
    def _dev_rounds_changed(self, event: Select.Changed) -> None:
        if isinstance(event.value, int) and event.value != self._draft.max_dev_rounds:
            self._draft.max_dev_rounds = event.value
            self._refresh()

    @on(Select.Changed, "#ts-nudge")
    def _nudge_changed(self, event: Select.Changed) -> None:
        if (
            isinstance(event.value, StallNudge)
            and event.value is not self._draft.stall_nudge
        ):
            self._draft.stall_nudge = event.value
            self._refresh()

    @on(Select.Changed, "#ts-tool-batch-limit")
    def _tool_batch_limit_changed(self, event: Select.Changed) -> None:
        if isinstance(event.value, int) and event.value != self._draft.tool_batch_limit:
            self._draft.tool_batch_limit = event.value
            self._refresh()

    @on(Select.Changed, "#ts-esc-abort")
    def _esc_abort_changed(self, event: Select.Changed) -> None:
        if isinstance(event.value, EscAbort) and (
            event.value is not self._draft.esc_abort
        ):
            self._draft.esc_abort = event.value
            self._refresh()

    @on(RadioButton.Changed, "#ts-agent-drafts")
    def _agent_drafts_changed(self, event: RadioButton.Changed) -> None:
        if event.value != self._draft.agent_creates_drafts:
            self._draft.agent_creates_drafts = event.value
            self._refresh()

    @on(RadioButton.Changed, "#ts-generate-titles")
    def _generate_titles_changed(self, event: RadioButton.Changed) -> None:
        if event.value != self._draft.generate_task_titles:
            self._draft.generate_task_titles = event.value
            self._refresh()

    @on(RadioButton.Changed, "#ts-task-sizer")
    def _task_sizer_changed(self, event: RadioButton.Changed) -> None:
        if event.value != (self._draft.task_sizer is TaskSizerMode.ON):
            self._draft.task_sizer = (
                TaskSizerMode.ON if event.value else TaskSizerMode.OFF
            )
            self._refresh()

    @on(RadioButton.Changed, "#ts-eviction-hint")
    def _eviction_hint_changed(self, event: RadioButton.Changed) -> None:
        if event.value != self._draft.eviction_hint:
            self._draft.eviction_hint = event.value
            self._refresh()

    @on(RadioButton.Changed, "#ts-redact-secrets")
    def _redact_secrets_changed(self, event: RadioButton.Changed) -> None:
        if event.value != self._draft.redact_secrets_on_completion:
            self._draft.redact_secrets_on_completion = event.value
            self._refresh()

    @on(RadioButton.Changed, "#ts-auto-unload")
    def _auto_unload_changed(self, event: RadioButton.Changed) -> None:
        if event.value != self._draft.auto_context_unloading:
            self._draft.auto_context_unloading = event.value
            self._refresh()

    @on(RadioButton.Changed, "#ts-todo-tail")
    def _todo_tail_changed(self, event: RadioButton.Changed) -> None:
        if event.value != self._draft.todo_tail:
            self._draft.todo_tail = event.value
            self._refresh()

    @on(RadioButton.Changed, "#ts-background-compaction")
    def _background_compaction_changed(self, event: RadioButton.Changed) -> None:
        if event.value != self._draft.background_compaction:
            self._draft.background_compaction = event.value
            self._refresh()

    @on(Input.Changed, "#ts-compaction-resume")
    def _compaction_resume_changed(self, event: Input.Changed) -> None:
        """Parse the threshold field: empty/garbage keeps the previous
        draft value (the user may be mid-typing — the placeholder names
        the minimum), a number clamps to ≥ 0 (anything below 20000 is
        persisted but means off — see the ProjectSettings docstring)."""
        text = event.value.strip()
        try:
            value = max(int(text), 0) if text else 0
        except ValueError:
            return
        if value != self._draft.compaction_resume_min_tokens:
            self._draft.compaction_resume_min_tokens = value
            self._refresh()

    @on(Input.Changed, "#ts-thinking-keep")
    def _thinking_keep_changed(self, event: Input.Changed) -> None:
        """Parse the thinking-window field: empty/garbage keeps the
        previous draft value (the user may be mid-typing), a number
        clamps to ≥ 0 (0 = the sliding-window strip is off — nothing but
        the model-switch housekeeping ever touches thinking parts)."""
        text = event.value.strip()
        try:
            value = max(int(text), 0) if text else 0
        except ValueError:
            return
        if value != self._draft.thinking_keep_recent_turns:
            self._draft.thinking_keep_recent_turns = value
            self._refresh()
