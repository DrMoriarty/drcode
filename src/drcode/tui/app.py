from __future__ import annotations

import asyncio
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, ClassVar

from textual import events, messages
from textual.app import (
    App,
    ComposeResult,
    SystemCommand,
    get_system_commands_provider,
)
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.css.query import NoMatches
from textual.screen import Screen
from textual.timer import Timer
from textual.widget import Widget
from textual.widgets import (
    Footer,
    Static,
)

from ..config import Config
from ..core.pipeline_compaction import BackgroundCompaction
from ..core.usage import CacheHitRateMonitor, SessionTokenUsage
from ..crash_log import (
    discard_empty_faulthandler_log,
    install_crash_hooks,
    install_termination_handlers,
    write_crash_log,
)
from ..github import GitHubSyncState, GitHubSyncStateStore
from ..keepawake import KeepAwake
from ..mcp import McpService
from ..models import (
    Clarification,
    PendingInput,
    Task,
    TaskEvent,
    TaskKind,
    TaskStatus,
    VerificationStatus,
)
from ..notifications import Notifier
from ..package_watch import capture_baseline, drift_since_baseline
from ..providers import (
    AgentRole,
    migrate_project_config,
    migrate_user_config,
)
from ..settings import (
    GitPolicy,
    ProjectSettings,
    ProjectSettingsStore,
    TaskIsolation,
    Verification,
    WorktreeRemoval,
)
from ..task_env import TaskEnvironment
from ..task_manager import TaskManager
from ..tools import cleanup_orphan_scratches
from ..usage_store import UsageStore, usage_file
from ..workflow import load_hooks
from . import clipboard_diag
from ._markup_safe import literal
from .actions import ActionsLayer
from .attachments import StagedImage
from .blocks import (  # noqa: F401
    AssistantBlock,
    ChatLog,
    ReasoningBlock,
    ToolCallBlock,
)
from .chat_view import ChatViewLayer
from .clipboard_diag import (
    DiagState,
    arm_probe,
    disarm_probe,
    install_parser_hook,
    poll_probe_reply,
    send_osc52_query,
    toast_message,
)
from .command_providers import (
    AgentRuntimeCommandProvider,
    ModelSettingsCommandProvider,
    ProjectEnvironmentCommandProvider,
    ProjectSettingsCommandsProvider,
    ServiceCommandsProvider,
)
from .header import ModelStatusHeader
from .host import TextualHost
from .inputs import ChatInput, DepsInput, NewTaskInput
from .key_compat import apply_alt_enter_fix, apply_layout_translit_fix
from .pipeline import PipelineLayer
from .setup_wizard import FirstSetupWizard, first_setup_needed
from .sidebar import Sidebar, TaskItem
from .sidebar_view import SIDEBAR_COMPLETED_VISIBLE
from .state import LiveTailEntry
from .sync_output import (
    apply_sync_output_override,
    sync_output_off_reason,
    sync_output_should_be_off,
)
from .todo_panel import TodoPanel
from .voice_input import TextualVoiceHost, VoiceInputController


class DrCodeApp(ChatViewLayer, ActionsLayer, PipelineLayer, App[None]):
    # The stock command-palette binding (ctrl+p, shown as "palette" in the
    # footer) is replaced by our own "Settings" binding (ctrl+s) below;
    # disabling the built-in also stops it from shadowing the app's own
    # settings binding.
    ENABLE_COMMAND_PALETTE: ClassVar[bool] = False

    # Header title: the stock Textual default is the class name (DrCodeApp).
    # Unannotated on purpose — Textual declares TITLE as an instance
    # variable, so a ClassVar override trips pyright.
    TITLE = "DrCode"

    # Terminal tab title (iTerm2 etc.): Textual never emits an OSC title
    # sequence itself, so the tab falls back to the process name ("Python").
    # We write OSC 0 on mount (see _set_terminal_title) and clear it on
    # unmount so the title doesn't linger after the app exits.
    TERMINAL_TITLE: ClassVar[str] = "DrCode"

    # Providers for the Settings palette (it passes no explicit providers,
    # so it reads this set): the system commands (theme, quit, …) plus our
    # own service commands (AGENTS.md refresh and friends). The model
    # entries (provider catalog, per-role picks) live in the "Model
    # settings…" sub-menu (its provider is passed explicitly by
    # action_open_model_settings) and the task-management preferences in
    # the two modal dialogs, opened by the "Project environment…" and
    # "Agent runtime…" entries.
    COMMANDS: ClassVar = {
        get_system_commands_provider,
        ModelSettingsCommandProvider,
        ProjectEnvironmentCommandProvider,
        AgentRuntimeCommandProvider,
        ServiceCommandsProvider,
        ProjectSettingsCommandsProvider,
    }

    CSS = """
    Screen { layers: base toast; }

    # --- Compact form widgets -------------------------------------------
    # Stock Textual draws a tall border (1 line above + 1 below) around
    # every form widget, so each Button/Select/Input/Switch eats 3 lines
    # and dialog forms (setup, task settings, github, voice, …) balloon.
    # Force the stock "compact" geometry app-wide (the same rules the
    # widgets' own DEFAULT_CSS applies under `.-textual-compact`): the
    # border goes away and the widget becomes 1 line tall. Focus stays
    # readable without the border — the widgets' :focus rules already
    # paint a background-tint; the block below strengthens it slightly so
    # a borderless focused field is still obvious.
    Button, Input, Switch, Checkbox, RadioButton, RadioSet, OptionList,
    Select > SelectCurrent {
        border: none !important;
    }
    Input {
        height: 1;
        padding: 0 1;
    }
    Select > SelectCurrent {
        padding: 0 1 0 0;
    }
    RadioSet {
        padding: 0;
    }
    OptionList {
        padding: 0;
        # Keep the rows 1 line tall, but preserve a 2-column left inset so
        # the option text is not glued to the modal's edge (Settings and
        # the option pickers).
        & > .option-list--option { padding: 0 2 0 2; }
    }
    Button:focus, Input:focus, Switch:focus, Checkbox:focus,
    RadioButton:focus, OptionList:focus, Select:focus > SelectCurrent {
        background-tint: $foreground 10%;
    }



    #main { height: 1fr; }
    #sidebar-col { width: 36; border-right: solid $primary; }
    #sidebar { height: 1fr; border: none; }
    # Sidebar bottom: project-info then activity-status, plain flow (no
    # dock) so they always stack in compose order under the list.
    # project-info is the directory line plus one blank line; the activity
    # line (agent status left, app name+version right) and the detail line
    # below it are rendered by _render_activity().
    #project-info { height: auto; padding: 0 1; text-align: right; }
    #project-info .project-dir { color: $text-muted; }
    # Connection status lives in the header (see tui/header.py), docked
    # left between the icon and the title; the ok/warn/error classes are
    # set by _check_model().
    #model-status { width: auto; padding: 0 1; }
    #model-status.ok { color: $success; }
    #model-status.warn { color: $warning; }
    #model-status.error { color: $error; }
    #activity-status {
        height: auto; padding: 0 1;
        color: $text-disabled;
    }
    #activity-status.fresh { color: $success; }
    #activity-status.stale { color: $warning; }
    #chat-col { height: 1fr; }
    #task-statusbar { dock: top; height: auto; background: $panel; padding: 0 1; }
    #task-status-row { height: 1; }
    #task-status-left { width: 1fr; color: $text; }
    #task-status-mid { width: auto; color: $text; }
    #task-status-right { width: auto; color: $text; }
    # Second header row (deps/goal/issue/branch + warning markers); the
    # .hidden toggle keeps it at zero height when there is nothing to show.
    #task-status-extra { width: 1fr; color: $text; }
    #task-status-extra.hidden { display: none; }
    # Context counter: red from the compaction threshold, yellow from
    # twice the remaining headroom (threshold 80 → yellow from 60%).
    #task-status-right.ctx-warn { color: $warning; }
    #task-status-right.ctx-crit { color: $error; }
    # The counter is a link (opens the context-layout dialog).
    #task-status-right:hover { text-style: underline; }
    # 1-column empty gutter on both sides: no text sticks to the window edge.
    #chat-log { height: 1fr; border: none; background: $surface; padding: 0 1; }
    #chat-log > * { margin-bottom: 1; }
    # Split continuation parts of an over-long live write (see
    # _split_chat_text in chat_timeline.py) mount seamlessly: no inter-block
    # margin inside one logical entry.
    #chat-log > .chat-cont { margin-bottom: 0; }
    # Read-only todo checklist between the chat log and the input: hidden
    # while the viewed task has no checklist, auto-sized to its items
    # otherwise (capped, so a long list cannot crush the chat log).
    # The cap is a viewport cap, not a content cap: overflow-y turns the
    # panel scrollable so a long checklist stays fully readable (the
    # header line counts toward the cap too — items start at line 2).
    #todo-panel {
        height: auto;
        max-height: 16;
        overflow-y: auto;
        border-top: solid $panel;
        background: $surface;
        padding: 0 1;
    }
    # Multi-line chat editor: height is driven from Python (wrapped line
    # count, capped); auto here is just the pre-measure fallback.
    #chat-input {
        height: auto;
        min-height: 2;
        padding: 0 1;
        border: none;
        # Always visibly distinct from the $surface chat log above, even
        # without focus; focus brightens it one more step.
        background: $surface-lighten-1;
    }
    #chat-input:focus {
        background: $surface-lighten-2;
    }
    # Same dim style as the new-task form's hint line (#nt-hint); the
    # padding aligns the text with the editor above it.
    # Attachment chips (one per staged image) sit between the editor and
    # the key-hint line; same dim family as the hints, only muted so the
    # chips read as content, not chrome.
    #chat-attachments {
        width: auto;
        color: $text-muted;
        padding: 0 1;
    }
    #nt-attachments {
        width: 80%;
        color: $text-muted;
        text-align: center;
    }
    #chat-hint {
        width: auto;
        color: $text-disabled;
        padding: 0 1;
    }
    .reasoning { padding: 0 4; color: $text-muted; }
    .reasoning:hover { background: $panel; }
    .tool-call { padding: 0 4; color: $text-muted; }
    .tool-call:hover { background: $panel; }
    # Fixed width: the markdown is rendered to a Text at the content width,
    # so an auto-width widget would resize (and rewrap) as lines arrive.
    .assistant { width: 100%; }
    #statusbar { dock: bottom; height: 1; background: $panel; color: $text; padding: 0 1; }
    .section-header { color: $accent; text-style: bold; padding: 0 1; }
    .task-item { padding: 0 1; }
    # Highlight for the task currently open in the chat pane: a strong
    # tint of the sidebar cursor colour (plus bold cursor-coloured text).
    # The old $panel background was barely distinguishable from the
    # sidebar's $surface and the viewed row was easy to lose; the cursor
    # colour keeps the marker consistent with the keyboard cursor across
    # every built-in theme (alpha blends resolve per theme).
    TaskItem.viewed { background: $block-cursor-background 30%; }
    TaskItem.viewed > .task-item {
        color: $block-cursor-foreground;
        text-style: bold;
    }
    # Sidebar keyboard cursor: the stock blurred style (~30% of the same
    # colour) is too dim to tell from the surrounding rows. The viewed
    # marker uses 30%, so the cursor row gets 45% — same colour family,
    # clearly the brighter of the two; a focused sidebar keeps the stock
    # full-strength block cursor.
    #sidebar > ListItem.-highlight {
        color: $block-cursor-foreground;
        background: $block-cursor-background 45%;
        text-style: bold;
    }
    #sidebar:focus > ListItem.-highlight {
        background: $block-cursor-background;
    }
    #copy-toast {
        layer: toast;
        dock: bottom;
        width: auto;
        height: auto;
        margin: 0 0 3 1;
        padding: 0 2;
        background: $panel;
        border: solid $success;
        color: $text;
    }
    # Persistent dictation indicator, bottom-right corner (on the toast
    # layer so it paints over the statusbar/footer row). Shown for the
    # whole RECORDING/TRANSCRIBING session — the auto-dismissing toasts
    # left a long utterance with no visible sign that dictation is still
    # running. The strip is exactly as wide as its content: Textual does
    # not blend overlay layers, so a full-width strip wipes the row
    # beneath it (the sidebar's agent-status line) even with a
    # transparent background. Docking pins a widget to x=0, so the right
    # edge is set from Python (offset-x in _render_voice_indicator).
    #voice-indicator {
        layer: toast;
        dock: bottom;
        width: auto;
        height: 1;
        margin-bottom: 1;
        padding: 0 1 0 0;
        background: transparent;
        color: $warning;
        text-style: bold;
    }
    .hidden { display: none; }
    #new-task {
        height: 1fr; width: 1fr;
        align: center middle;
    }
    #new-task.hidden { display: none; }
    #nt-note {
        width: 80%;
        color: $text-disabled;
        text-align: center;
        margin-bottom: 1;
    }
    #nt-input {
        width: 80%; height: 10;
        border: solid $primary;
    }
    #nt-deps {
        width: 80%;
        border: none;
        background: $surface-lighten-1;
    }
    #nt-deps-note {
        width: 80%;
        color: $error;
    }
    #nt-goal {
        width: 80%;
        color: $text-muted;
    }
    # Labels must stay width: auto: a full-width (1fr) sibling disables
    # horizontal centering for the whole #new-task container, leaving the
    # input glued to the left edge.
    #nt-kind-label {
        width: auto;
        margin-top: 1;
        text-style: bold;
    }
    # Literal colors: they must match the markup colors used for the kind
    # descriptions (#nt-kinds, _KIND_COLOR) and the task status bar — the
    # theme's $success/$error are different shades and would not line up.
    #nt-kind-label.kind-feature { color: green; }
    #nt-kind-label.kind-bug { color: red; }
    #nt-kind-label.kind-research { color: yellow; }
    # The hint and the kind descriptions must stay inside the form's 80%
    # width: an auto-width child wider than the container (the hint line
    # is ~130 columns of key hints) clamps the group's horizontal
    # alignment to 0 and glues the whole form — the centered input
    # included — to the left edge.
    #nt-hint {
        width: 80%;
        text-align: center;
        color: $text-disabled;
    }
    #nt-kinds {
        width: 80%;
        margin-top: 1;
        text-align: center;
        color: $text-disabled;
    }

    # --- Compact footer --------------------------------------------------
    # The footer is a single height:1 line with no wrapping and no
    # ellipsis — entries that don't fit just vanish past the right edge.
    # With the new-task form focused ~13 entries render at once (the
    # form's priority bindings + the app row). Besides Footer(compact=True)
    # drop the gap between the key chip and the description: the distinct
    # key/description backgrounds still separate the entry visually. The
    # per-entry margin-right is left to textual's own compact CSS
    # (margin-right: 1) so entries keep a visible gap.
    Footer.-compact FooterKey .footer-key--description {
        padding-left: 0;
    }
    # Grouped footer entries (the Move pair: a KeyGroup + a trailing
    # FooterLabel): textual's compact CSS pads the group's left edge
    # (doubling the gap the preceding entry's margin-right already
    # gives) and zeroes the label's margin, so the next entry touches
    # the group label. Even it out: no extra space before the group,
    # one space after its label.
    Footer.-compact KeyGroup {
        padding-left: 0;
    }
    Footer.-compact FooterLabel {
        margin-right: 1;
    }
    """
    # Shared group object for the ctrl+up/ctrl+down move pair: one
    # identity guarantees textual's consecutive-groupby merges them into
    # a single KeyGroup footer entry.
    _MOVE_GROUP: ClassVar = Binding.Group("Move", compact=True)
    # Footer descriptions are kept SHORT (the full wording rides in
    # `tooltip`, which textual 8.2.8 shows on hover over the footer
    # entry): with the new-task form focused the footer accumulates
    # ~9 extra priority entries and the stock one-line footer has no
    # wrapping — long descriptions pushed the tail entries past the
    # right edge of a ~100-column terminal.
    BINDINGS: ClassVar = [
        Binding("ctrl+n", "new_task", "New", tooltip="New task"),
        # Ctrl+Y, not ctrl+g: the new-task editor's TextArea binding owns
        # ctrl+g ("Depends on", priority=True) — inside the form the
        # global would never fire. NewTaskInput/ChatInput re-declare
        # ctrl+y on the `app` namespace (the stock TextArea binding
        # would otherwise eat it while focused); everywhere else the
        # app-level binding below applies.
        ("ctrl+y", "new_goal", "New goal"),
        # The principles registry (the sidebar's PRINCIPLES section opens
        # it too; ctrl+p is free — the print shortcut means nothing here).
        ("ctrl+p", "open_principles", "Principles"),
        ("ctrl+d", "done_task", "Done"),
        Binding("ctrl+x", "cancel_task", "Cancel", tooltip="Cancel task"),
        # Duplicate Tab/Shift+Tab (screen-level tab → app.focus_next/previous,
        # show=False so the footer is not cluttered — the keys keep working).
        Binding("ctrl+o", "focus_sidebar", "Tasks", show=False),
        Binding("ctrl+i", "focus_input", "Input", show=False),
        Binding("ctrl+t", "cycle_task_kind", "Type", tooltip="Change task type"),
        # The move pair renders as ONE grouped footer entry (KeyGroup:
        # both keys, a single "Move" label) instead of two long rows;
        # identical check_action gate for both (QUEUED + ≥2 in queue).
        Binding(
            "ctrl+up",
            "move_task_up",
            "Move up",
            group=_MOVE_GROUP,
        ),
        Binding(
            "ctrl+down",
            "move_task_down",
            "Move down",
            group=_MOVE_GROUP,
        ),
        # Alt+Up/Down duplicates for macOS, where the system intercepts
        # ctrl+arrows (Mission Control / App Exposé) before the terminal;
        # show=False so the footer is not cluttered with duplicates (and
        # deliberately NOT in the move group above — they never render).
        Binding("alt+up", "move_task_up", "Move up", show=False),
        Binding("alt+down", "move_task_down", "Move down", show=False),
        ("ctrl+e", "edit_task", "Edit held"),
        Binding("ctrl+f", "search_tasks", "Find", tooltip="Search the task archive"),
        ("ctrl+g", "task_statistics", "Stats"),
        ("ctrl+m", "open_merge", "Merge…"),
        ("ctrl+s", "settings", "Settings"),
        # Three bindings on ctrl+h plus two on the held-task keys: the
        # footer (and the key dispatch) picks the first one whose
        # check_action allows it — so exactly one of +Hold / Save hold /
        # Hold / Resume is shown, depending on whether the
        # new-task form is open (fresh vs editing) and the viewed task's
        # status. The TextArea does not bind ctrl+h, so the key reaches the
        # app while the form editor is focused.
        Binding(
            "ctrl+h",
            "submit_new_task_hold",
            "+Hold",
            tooltip="Create the task on hold",
        ),
        Binding(
            "ctrl+h",
            "save_task_edit_hold",
            "Save hold",
            tooltip="Save the task back on hold",
        ),
        ("ctrl+h", "hold_task", "Hold"),
        ("ctrl+h", "resume_task", "Resume"),
        Binding(
            "ctrl+delete",
            "delete_task",
            "Delete",
            tooltip="Delete held/completed task",
        ),
        Binding("escape", "abort_run", "Stop", tooltip="Stop the agent run"),
        Binding("ctrl+r", "nudge_run", "Nudge", tooltip="Nudge the agent"),
        ("ctrl+q", "quit", "Quit"),
    ]

    def __init__(self, project_root: Path) -> None:
        # iTerm2 3.7.x workaround (see tui/sync_output.py): stop textual from
        # probing for / enabling DEC 2026 synchronized output whenever it
        # must stay off — DRCODE_DISABLE_SYNC_OUTPUT=1 explicitly, or on
        # iTerm2 by default (the terminal buffers the synced frames and
        # keystroke echo lags 0.5–1.0 s). No-op otherwise.
        apply_sync_output_override()
        # Terminal.app Alt+Enter workaround (see tui/key_compat.py): textual
        # 8.2.8's parser drops the Alt modifier from ESC-prefixed keys whose
        # sequence maps to a tuple (ESC+CR → plain enter), which made
        # Alt+Enter send the chat draft instead of inserting a newline.
        # No-op on the second call.
        apply_alt_enter_fix()
        # Russian (ЙЦУКЕН) layout workaround (see tui/key_compat.py): textual
        # 8.2.8 builds kitty-protocol key names from the active layout's
        # codepoint, so Ctrl+S arrived as ctrl+ы and matched no Latin
        # binding. Modifier+letter combos are transliterated to their
        # physical QWERTY names; plain Cyrillic typing is untouched.
        # No-op on the second call.
        apply_layout_translit_fix()
        super().__init__()
        # The UI seam of the core pipeline (toasts, timers, workers, chat
        # blocks) — the pipeline layers call nothing Textual directly.
        self.host = TextualHost(self)
        # Resolve once: a relative or symlinked root would leak into storage,
        # git and the tool sandbox (tools compare resolved paths against it).
        project_root = Path(project_root).resolve()
        self.project_root = project_root
        # Pin the installed package's fingerprint BEFORE anything else:
        # every later lazy screen import is measured against this capture
        # (see package_watch — an on-disk upgrade under a live TUI makes
        # stale sys.modules meet fresh files and ends in ImportErrors).
        capture_baseline()
        self._package_drift_reported = False
        # Throttle for the repeat reminders the drift guard emits on each
        # blocked action (monotonic; -inf → the first blocked click always
        # reminds, the full explanation toast may have scrolled away).
        self._package_drift_remind_at = float("-inf")
        # One-time migrations BEFORE the config is built: legacy flat model
        # keys in the user-level / project drcode.json move into the user
        # catalog and the project's per-role custom models, and are removed
        # from the json files (both idempotent, never fatal).
        migrate_user_config()
        migrate_project_config(project_root)
        # Layered config: env > project (.env / drcode.json) >
        # ~/.config/drcode/drcode.json > defaults. The json layers carry
        # only non-provider settings; the model comes from the catalog /
        # project selections / env (see drcode.providers.resolve).
        self.config = Config(project_root=project_root)
        # Deferred archive load (large archives): TaskManager leaves a big
        # archive unread; _finish_startup (via the archive-load worker in
        # on_mount) loads it AFTER the first frame and starts the pipeline
        # only then. Small archives load eagerly inside the constructor.
        self.manager = TaskManager(project_root, defer_load=True)
        # Whether the archive load was actually deferred (a SMALL archive
        # loads eagerly inside the constructor even with defer_load=True):
        # the retention purge below ran against an empty task set then and
        # is re-run in _finish_startup — the eager path must NOT re-run it
        # (tasks backdated before mount would suddenly look expired).
        self._archive_load_deferred = not self.manager.loaded
        # Project-scoped preferences (<project>/.drcode/settings.json), then
        # the startup cleanup: completed tasks older than the retention
        # setting are removed before anything is shown or resumed.
        self.settings_store = ProjectSettingsStore(project_root)
        self.settings: ProjectSettings = self.settings_store.load()
        # Per-task worktree isolation (project setting `task_isolation`,
        # default off): holds the LIVE settings instance, so toggling the
        # setting in the dialog applies from the next activation. Removal
        # of a task (cancel/delete/purge) tears its worktree down here.
        self.task_env = TaskEnvironment(project_root, self.settings)
        # Idempotence guard for _ensure_unmerged_tracking (below): the
        # git-indicator poll / startup reminder must be registered once,
        # either at mount (isolation already active) or on the first
        # mid-session toggle that activates isolation.
        self._unmerged_tracking_registered = False
        # Worktree service events (snapshot commits, kept-branch notices)
        # surface through the task's event history — or a toast when the
        # task is already gone (delete / retention purge).
        self.task_env.event_log = self._task_env_event
        # Removal teardown (cancel / delete / retention purge) in a
        # daemon thread: a giant worktree takes tens of seconds to
        # snapshot and delete — synchronously that froze the event loop.
        # The task object (when the task still exists) is re-checked on
        # the thread: a task re-queued in the meantime keeps its worktree.
        self.manager.add_removal_listener(self._remove_worktree_background)
        # worktree_removal: on_completion — the worktree directory goes as
        # soon as the task reaches COMPLETED (research done, the tester's
        # verdict, a no-tester / review-accept finalization). The removal
        # runs in a daemon thread (schedule_removal): a real-world
        # worktree takes tens of seconds to snapshot and delete, far too
        # long for the UI thread. The old re-queue race is handled by the
        # per-task removal lock + re-check in TaskEnvironment, and the
        # pipeline waits the removal out (wait_removal) before the accept
        # hooks.
        self.manager.add_completion_listener(self._completion_removal_background)
        # RULE 1 (see drcode.task_env): a verdict never leaves the task
        # with a dirty tree — every transition out of active work
        # (tester verdict, cancel) snapshots the worktree onto the task's
        # branch before anything can tear it down.
        self.manager.add_status_listener(self._snapshot_on_settled)
        # Strong references to the in-flight background snapshot tasks
        # (a bare create_task result can be garbage-collected mid-flight).
        self._snapshot_jobs: set[asyncio.Task[None]] = set()
        # GitHub Issues sync: persisted bookkeeping (last sync, seen issue
        # numbers) and the monotonic time of the next scheduled cycle. The
        # first cycle runs shortly after startup.
        self._github_state_store = GitHubSyncStateStore(project_root)
        self._github_state: GitHubSyncState = self._github_state_store.load()
        self._github_next_sync = time.monotonic() + 15.0
        # Expanded-header bookkeeping: whether a sync cycle is in flight
        # right now and the last cycle's failure reason (None = the last
        # cycle either succeeded or has not run yet).
        self._github_syncing = False
        self._github_last_error: str | None = None
        # ntfy.sh push notifications: the notifier reads the project
        # settings on every event, so a change made in the settings dialog
        # applies immediately. Delivery failures are surfaced as in-app
        # toasts (the delivery itself runs in a daemon thread). The same
        # notifier voices the configured events (TTS announcements via the
        # audio gateway): the speaker serializes playback one phrase at a
        # time in its own daemon thread and shares the settings getter.
        # Deferred: the voice package pulls the NATIVE PortAudio library
        # (sounddevice) at import time — never on the cold-start path.
        from ..voice import TtsSpeaker

        self.voice_tts = TtsSpeaker(lambda: self.settings, on_error=self._notify_error)
        self.notifier = Notifier(
            lambda: self.settings,
            project=project_root.name,
            project_root=project_root,
            on_error=self._notify_error,
            speaker=self.voice_tts.speak,
        )
        # Push-queue secret sweep (see _redact_pending_notifications):
        # registered here, after the notifier exists.
        self.manager.add_completion_listener(self._redact_pending_notifications)
        # Push-to-talk voice dictation (Ctrl+B in the input fields).
        self.voice_input = VoiceInputController(TextualVoiceHost(self))
        # Keep-awake (system-sleep assertion while the pipeline has work):
        # re-evaluated by the pipeline on every _advance() and by a
        # periodic tick (see on_mount); released at teardown. The busy
        # detection and the platform backends live in drcode.keepawake.
        self.keepawake = KeepAwake()
        # Embedded MCP server (docs/mcp-server-design.md): inert until the
        # `mcp_enabled` project setting is on. It owns the uvicorn daemon
        # thread, the endpoint descriptor `.drcode/mcp.json` and the
        # one-server-per-project rule; the TUI only reconciles it via
        # _sync_mcp_server (startup, the Settings toggle, teardown) and
        # renders its state in the statusbar/header. Every lifecycle step
        # reports through the event sink wired on mount. The server
        # factory builds the read surface (§5/§7: tools + resources +
        # event bridge) fresh per start — the surface is stored on
        # `_mcp_surface` so the bridge can be attached to the manager
        # once the server loop is alive, and detached on stop.
        self._mcp_surface = None
        self.mcp_service = McpService(
            project_root, server_factory=self._build_mcp_server
        )
        # The "queue empty" / "pipeline blocked" notifications are sent only
        # on state transitions; the very first pipeline evaluation after
        # startup only primes the state (a cold start on an empty queue
        # must not announce "queue is empty").
        self._notifications_primed = False
        self._purged_tasks = self.manager.purge_expired_completed(
            self.settings.completed_retention.days
        )
        # Scratch hygiene (remove /tmp/drcode/<id> directories whose task no
        # longer exists — leftovers from a crashed previous session) runs in
        # _finish_startup, NOT here: with a deferred archive load the task
        # set is still empty at this point and every scratch would look
        # orphaned — including those of live tasks.
        # Custom team workflow (opt-in by file presence): .drcode/workflow.py
        # hooks (branch checkout, dev-done, external review, accept) and
        # .drcode/git-workflow.md rules (read at prompt-build time). None =
        # the default single-developer workflow, the pipeline unchanged.
        # The assignment goes through CoreState.workflow's setter; the
        # property getter hot-reloads the script on an (mtime_ns, size)
        # change, so a workflow.py created after this line still works.
        self.workflow = load_hooks(project_root)
        # External-review bookkeeping (session-scoped): whether a review
        # worker is in flight (set synchronously in _advance, like
        # tester_running) and which task it verifies; per-task retry backoff
        # and failure counts of the on_review hook; the monotonic time the
        # async review poll may fire at next; the on_development_done notes
        # waiting for the tester prompt; and the tasks whose dev-done hook
        # ran in async review mode.
        self._review_running = False
        self._review_task_id: str | None = None
        self._review_retry_at: dict[str, float] = {}
        self._review_fail_count: dict[str, int] = {}
        self._review_poll_at = 0.0
        self._dev_done_notes: dict[str, str] = {}
        # Serializes the accept hooks (on_accepted / on_research_accepted):
        # with parallel slots two tasks can finalize at once, and their
        # merges into the shared main checkout must not interleave (git
        # index.lock, conflicting merges).
        self._accept_hook_lock = asyncio.Lock()
        # Self-heal audit cache (see _hook_merge_still_owns): task id ->
        # the completed_at the audit passed against — re-completing a task
        # (re-queue → finalize again) re-arms the audit.
        self._hook_merge_audit_ok: dict[str, datetime] = {}
        # Per-task mergedness of COMPLETED tasks' `drcode/<id>` branches
        # (the sidebar colors their ✓ marker by it): "none" (no branch —
        # isolation off, no repo, or the merged branch was cleaned up),
        # "unmerged", "merged". Refreshed off the event loop by
        # _unmerged_completed_ids (the same 10 s poll as the header's ⎇
        # counter); tasks absent from the dict render the plain marker.
        # Replaced wholesale by the worker thread — never mutated in
        # place — so a read on the event loop is always consistent.
        self._merge_state: dict[str, str] = {}
        # Task ids already handed to the post-merge worktree removal
        # (see _remove_merged_completed_worktrees) — at most one scheduled
        # removal per task per session.
        self._post_merge_removal_done: set[str] = set()
        # Footer visibility of the Merge… binding as of the last
        # _poll_git_indicator pass: the poll refreshes the bindings only
        # when this flips (None = never evaluated — the first pass
        # decides; see check_action "open_merge").
        self._merge_binding_visible: bool | None = None
        # Whether the unmerged-work tracking has produced at least ONE
        # fill (the 10 s poll's immediate first fill, the startup scan,
        # or an action_open_merge run): until then check_action must not
        # hide the Merge… item — the candidate state is UNKNOWN, and in
        # Textual a False from check_action also SUPPRESSES the key
        # dispatch (App.run_action), silently swallowing ctrl+m.
        self._merge_poll_done = False
        # Deferred on_tester_passed installs (task.install_pending — the
        # hook was skipped over a half-done merge): ids the last
        # _unmerged_completed_ids pass found re-runnable (branch merged /
        # checkout clean again), consumed by the 10 s poll and the startup
        # scan via _maybe_rerun_pending_installs. Replaced wholesale by
        # the worker thread like _merge_state.
        self._install_rerun_ids: list[str] = []
        self._install_rerun_running = False
        self.viewed_id: str | None = None
        # Counted run state (parallel development slots): the in-flight
        # agent runs (task id -> generation) and the per-task run
        # generation counter. Tester rounds are counted the same way
        # (parallel testers): task id -> generation of its round;
        # `tester_running` is a property over this registry.
        self._agent_runs: dict[str, int] = {}
        self._tester_runs: dict[str, int] = {}
        # Armed-ESC confirmation (project setting `esc_abort`, default
        # double_press): the signature of the run state the arming saw
        # (None = not armed), the monotonic time it was armed at, the time
        # of the last ACCEPTED ESC press (debounce of accidental fast
        # repeats) and the window-expiry timer. All session-only.
        self._esc_armed_signature: tuple | None = None
        self._esc_armed_at: float = 0.0
        self._esc_last_press: float = 0.0
        self._esc_disarm_timer: Timer | None = None
        self.new_task_kind: TaskKind = TaskKind.RESEARCH
        # Per task: incremented on every run_agent() start; the finally
        # block of a superseded (cancelled) run must not touch shared
        # state.
        self._agent_generations: dict[str, int] = {}
        # Pending messages already drawn in the current chat view, so the
        # agent run doesn't re-render them when it consumes them.
        self._pending_rendered: list[str] = []
        # Per task: the prompt a run consumed (merged pending input) that is
        # not persisted into the transcript yet — see _consumed_prompts in
        # state.py and the consumption in run_agent.
        self._consumed_prompts: dict[str, tuple[str, list[PendingInput]]] = {}
        # Whether the chat log currently holds at least one block.
        self._chat_has_content = False
        # Auto-hide timer for the "copied" toast.
        self._copy_toast_timer: Timer | None = None
        # Remote (ssh/tmux) clipboard-delivery diagnostics, cached for the
        # session (see tui/clipboard_diag.py). The parser hook MUST be
        # installed before run() starts application mode — the driver's
        # input thread builds its parser at startup, and the hook is what
        # keeps an OSC 52 probe reply away from the key parser.
        install_parser_hook()
        self._clipboard_diag = DiagState()
        # Per-task tester failure tracking: consecutive failure count and
        # the earliest monotonic time the task may be retried. A failed
        # tester run is retried with backoff, not dropped: tasks in TESTING
        # block the whole pipeline, so they must eventually get their round.
        self._tester_fail_count: dict[str, int] = {}
        self._tester_retry_at: dict[str, float] = {}
        # Network-retry bookkeeping for tester runs (mirrors the agent's
        # dicts below): a testing round killed by a transient network error
        # is retried in place — the round transcript is kept and the retry
        # resumes it as a continuation turn — instead of restarting the
        # round from scratch. `_tester_resume_round` marks tasks whose next
        # tester run must continue the current round rather than start a
        # new one.
        self._tester_net_count: dict[str, int] = {}
        self._tester_resume_round: set[str] = set()
        # Tasks whose testing round already used its single forced-
        # compaction recovery of a deterministic context-overflow rejection
        # (the #f425b421 class): a second overflow gives the round up.
        self._tester_overflow_retried: set[str] = set()
        # Tasks whose pending round-resume follows a SUCCESSFUL compaction
        # (mid-round pause, or the forced context-overflow recovery): the
        # resumed continuation turn must carry the compaction-resume note
        # (TESTER_COMPACTION_RESUME_PROMPT, see run_tester).
        self._tester_compaction_resumed: set[str] = set()
        # Tasks whose testing round already issued its set_verification
        # verdict before a compaction (the #490d5652 class): the resumed
        # round must not re-issue it. See state.py / _maybe_compact_tester_round.
        self._tester_compaction_verdict: set[str] = set()
        # Merge-conflict resolver (single-slot worker, mirrors the tester's
        # bookkeeping): singular running flag, per-round generation, failure
        # counters (model errors vs transient network errors) and the
        # resume-round set for continuation turns. The compaction-failure
        # sets are the resolver's own — separate from the agent/tester ones.
        self._resolver_running: bool = False
        self._resolver_task_id: str | None = None
        self._resolver_generation: int = 0
        self._resolver_fail_count: dict[str, int] = {}
        self._resolver_retry_at: dict[str, float] = {}
        self._resolver_net_count: dict[str, int] = {}
        self._resolver_resume_round: set[str] = set()
        self._resolver_round_baseline: dict[str, set[str]] = {}
        # Targeted-repair continuation of a lost-intent-review verdict
        # (task id -> repair prompt) and the per-conflict repair counter
        # (budget 2, reset on a fresh prepare/triage). See state.py /
        # pipeline_resolver._apply_resolver_outcome.
        self._resolver_repair_round: dict[str, str] = {}
        self._resolver_repair_count: dict[str, int] = {}
        self._resolver_compaction_failed: set[str] = set()
        self._resolver_hard_limit_exhausted: set[str] = set()
        self._resolver_hard_limit_compactions: dict[str, int] = {}
        self._resolver_threshold_compactions: dict[str, int] = {}
        # Same idea for agent runs: a task whose run crashed (e.g. the model
        # gateway is unreachable) is demoted to QUEUED and skipped by
        # promote_next for the rest of the session, so one broken task (or a
        # dead gateway) doesn't loop the whole queue through the error.
        self._agent_failed: set[str] = set()
        # Subset of _agent_failed whose failure is DETERMINISTIC (currently:
        # the transcript exceeds the model's context window — HTTP 400
        # context-overflow, see _is_context_overflow_error): requeueing and
        # rescuing such a task would only loop it through the same error,
        # so the failed-queue deadlock escape never lifts _agent_dead — the
        # task needs manual intervention (delete, or a smaller transcript
        # once mechanical compaction lands). Session-only.
        self._agent_dead: set[str] = set()
        # Deterministic-UNTIL-RECONFIGURATION subset (the response hit the
        # model's max_tokens cap — OutputTokenLimitExceeded): the failed-queue
        # rescue never lifts it (a retry with the same settings is the same
        # guaranteed cut-off — incident #fbc805da), but a model-configuration
        # change releases the task (see invalidate_resolved_configs).
        # Session-only.
        self._agent_config_dead: set[str] = set()
        # Deadlock escape for a queue where every task failed this session
        # (see PipelineLayer._promote_failed_queue): the rescue-round counter
        # (backoff base 60s doubling, capped) and the earliest monotonic time
        # the next rescue may fire at. Reset when a model call succeeds.
        self._failed_queue_rounds = 0
        self._failed_queue_retry_at = 0.0
        # Dependency gate (depends_on promotion condition): the last
        # computed gate (task id -> unsatisfied dep id -> reason) for the
        # sidebar/task-status rendering and the settled notification, plus
        # the per-task dedup flags of its service events. Filled by
        # PipelineLayer._promote_with_dependencies; session-only.
        self._dep_gate: dict[str, dict[str, str]] = {}
        self._dep_block_notified: set[str] = set()
        # Network-retry bookkeeping for agent runs, per task: consecutive
        # transient network failures this session (retry budget) and the
        # earliest monotonic time the delayed re-run fires at. Unlike a
        # generic failure (immediate requeue), a network-retried run keeps
        # the task ACTIVE and is retried after a backoff delay.
        self._agent_net_count: dict[str, int] = {}
        self._agent_net_retry_at: dict[str, float] = {}
        # Task ids whose next run start is an in-place network-retry resume
        # (set by _agent_turn_network_error, consumed by
        # _emit_run_model_event — such resumes repeat no "Model:" line).
        self._agent_retry_resumes: set[str] = set()
        # Per-task retries of a first-request content-filter refusal
        # (see core.state._agent_filter_retries). Session-only.
        self._agent_filter_retries: dict[str, int] = {}
        # Task ids whose current activation already attempted the LLM task
        # sizer (see the declaration in core.state): set by _maybe_size_task
        # before its model call, cleared by _dispatch_promotions on a fresh
        # (non-unfinished) activation. Session-only.
        self._agent_sizer_attempted: set[str] = set()
        # Total network-retry backoffs this session (the per-task dict above
        # holds only the current retry budgets); shown in the expanded
        # header.
        self._net_retries_total = 0
        # Exact cumulative token usage of every model call this session
        # (main agent + tester + compaction summarizer) — shown in the
        # expanded header's bottom line. Session-scoped: resets on restart.
        self._session_usage = SessionTokenUsage()
        # Persistent per-day, per-model token usage
        # (~/.config/drcode/usage.json): every model call funnels through
        # _record_session_usage, which folds into BOTH the session totals
        # above and this store (one atomic file write per model call — a
        # crash loses at most the in-flight call, never the day).
        # The path is passed EXPLICITLY (resolved through the ordinary
        # config layering): a dogfood child TUI inherits DRCODE_TASK_ID
        # from the run_bash that launched it, and the store's agent-guard
        # fires only for a non-explicit path — a legitimate TUI process
        # (main or child) must write to its own, possibly sandboxed
        # location, while a bare UsageStore() in an agent's verification
        # snippet stays guarded.
        self._usage_store = UsageStore(path=usage_file())
        # Runtime cache hit-rate watchdog (see core.usage.CacheHitRateMonitor):
        # feeds on the per-request usage of the active runs and drops a
        # deduplicated service event into the task's chat when the hit-rate
        # collapses — the prefix invalidations are otherwise invisible until
        # the bill arrives.
        self._cache_hit_monitor = CacheHitRateMonitor(self._cache_hit_alert)
        # True while the new-task form covers the chat view. Must exist from
        # the start: the streaming loop reads it on every text delta, and an
        # unset attribute would crash the run (it did — the AttributeError
        # surfaced as a red "error ›" line and killed the first streamed run
        # after a startup resume).
        self._new_task_mode = False
        # Task that was open in the chat when the new-task form was entered;
        # cancel (ESC) restores its view (action_new_task() clears
        # viewed_id, but the chat log keeps showing the previous task).
        self._new_task_prev_id: str | None = None
        # While the form edits an existing held task (instead of composing a
        # new one): the id of that task, None otherwise. submit/hold keys
        # branch on it (create vs merge-and-save).
        self._editing_task_id: str | None = None
        # The goal link preset into the new-task form (the GoalScreen's
        # T): the created task is attached to this goal. Consumed by the
        # submit, cleared with the form (cancel/close) — see
        # _leave_new_task_mode.
        self._new_task_goal_id: str | None = None
        # What the in-flight goal-capture dialog (Ctrl+Y / the palette's
        # "Create goal…") should wire its result to: (parent goal id,
        # task id to link). Read back in _goal_captured.
        self._goal_capture_context: tuple[str | None, str | None] = (None, None)
        # Snapshot of the task state the sidebar was last rendered from; the
        # poller compares against it to redraw only on actual change.
        self._sidebar_snapshot: tuple = ()
        # Last branch seen by the 5 s `.git/HEAD` poll (_poll_git_branch):
        # a content comparison — the project-info label is redrawn only
        # when the branch actually changed (an external `git switch`).
        self._git_branch_snapshot: str | None = None
        # Mounted sidebar rows by key (("header", section) / ("task", id)):
        # refresh_sidebar() reuses these widgets instead of rebuilding the
        # whole list every time (a full rebuild of a few hundred tasks
        # costs over a second of mounting + layout).
        self._sidebar_items: dict[tuple[str, str], TaskItem] = {}
        # Same idea for the todo panel: (new-task mode, viewed id, checklist
        # items) of the last render — the 1s poll re-renders the panel only
        # when this changes (todo tools refresh it instantly themselves).
        self._todo_snapshot: tuple = ()
        # Sidebar sections currently collapsed (Enter/space/click on a
        # section header toggles it); session-only, not persisted.
        # PRINCIPLES starts collapsed by default (the digest lives on the
        # PrinciplesScreen — the sidebar keeps only its one header line
        # until the user expands it). _expanded_sections is the explicit
        # counterpart for the COMPLETED
        # auto-collapse: a large completed archive is collapsed BY DEFAULT
        # (mounting ~900 rows costs seconds) until the user expands it.
        self._collapsed_sections: set[str] = {"PRINCIPLES"}
        self._expanded_sections: set[str] = set()
        # Lazy mounting of the expanded COMPLETED section: at most
        # SIDEBAR_COMPLETED_VISIBLE rows plus a "show all" row; None once
        # the user asked for the full list (session-only).
        self._completed_limit: int | None = SIDEBAR_COMPLETED_VISIBLE
        # One-stat snapshot of the tasks directory feeding the
        # external-task poll (see _poll_new_tasks): the poll re-scans only
        # when the directory changed, not every second.
        self._tasks_dir_snapshot: tuple[int, int] | None = None
        # Bumped whenever _merge_state is replaced with DIFFERENT content —
        # the sidebar fingerprint reads this instead of sweeping the dict.
        self._merge_state_epoch = 0
        # Startup tail that needs the loaded archive (see _finish_startup):
        # run synchronously for an eagerly loaded archive, otherwise from
        # the archive-load worker.
        self._startup_finished = False
        # Set in on_mount when the model is configured and the pipeline
        # should start (also by _model_setup_done once the setup dialog is
        # saved) — consumed by _finish_startup AFTER the archive load.
        self._start_pipeline_after_load = False
        # Per-run activity bookkeeping (parallel slots): the last moment a
        # run emitted an event (stream delta, tool call/result) — the
        # activity label and the stall watchdog compare it against now.
        self._last_activity: dict[str, float] = {}
        # Tool each run is currently waiting on (name at call start,
        # cleared on the result event) — lets the label distinguish "tool
        # busy" from "total silence".
        self._current_tool: dict[str, str | None] = {}
        # Sliding window of streamed output per run ((monotonic stamp,
        # approximated token count) samples) — feeds the live tok/s
        # figure in the header connection status. See
        # _record_stream_tokens/_tokens_per_second.
        self._tps_samples: dict[str, deque[tuple[float, int]]] = {}
        # Base text of the header connection label ("● model" / "✗ …"),
        # written by _check_model; _render_model_status appends the live
        # activity suffix (tok/s / waiting / testing) on top of it.
        self._conn_label = "○ checking…"
        # The role whose connection the header currently shows (None until
        # the first render picks the active role and fires the probe).
        self._conn_role: AgentRole | None = None
        # Connection probe bookkeeping for the expanded header: last
        # round-trip of probe_model in ms (None = no probe finished yet)
        # and the streak of consecutive failed probes (reset on success).
        self._last_probe_ms: int | None = None
        self._probe_fail_streak = 0
        # Tool calls currently executing, per run (the run key is
        # ("agent"|"tester", task_id, generation)): tool_call_id ->
        # (task_id, rendered call text, live block with the spinner). The
        # text lets a mid-run view re-render (view_task wipes the chat log)
        # re-attach the running spinner to the freshly rendered block.
        self._active_tools: dict[
            tuple[str, str, int], dict[str, tuple[str, str, ToolCallBlock]]
        ] = {}
        # Monotonic stamp distinguishing successive tester runs.
        self._tester_generation = 0
        # Context fill (tokens) seen by the latest completed model request,
        # per task, updated live while the run streams. The stored transcript
        # is only refreshed at persist points, so the status bar reads the
        # live value first and falls back to the persisted one (the final
        # value of a finished task — it stays in the history via the saved
        # per-response usage).
        self._live_ctx_tokens: dict[str, int] = {}
        # Eviction credit per task (see state.py): the ≈tokens the batch
        # eviction of the agent-marked tool results collapsed, subtracted
        # from the dev transcript's fill readings until a fresh usage
        # report consumes it.
        self._evicted_ctx_tokens: dict[str, int] = {}
        # Per-agent live readings for the tester and resolver rounds (see
        # state.py): filled from the respective run's model-request nodes,
        # popped in the run's finally-block.
        self._live_ctx_tester: dict[str, int] = {}
        self._live_ctx_resolver: dict[str, int] = {}
        # Tasks whose latest compaction attempt failed: the mid-run
        # compaction gate must not stop the run for them at the THRESHOLD
        # level (a persistently failing summarizer would otherwise loop
        # break→continuation→break forever); turn-boundary compaction still
        # retries each turn, and the HARD-LIMIT level ignores this flag
        # entirely (growth past the hard limit is never allowed — it
        # escalates to the mechanical trim instead). DEV/RESEARCH
        # transcript only: the tester and resolver rounds keep their own
        # sets so a failure seen by one role's transcript never disables
        # another role's gate.
        self._compaction_failed: set[str] = set()
        # Transient-failure re-arm bookkeeping of the same gate
        # (session-only): remaining cooldown ticks per task (presence = the
        # transient latch is ON) and consecutive transient failures without
        # a success in between (the anti-DDOS cap turns it into the
        # permanent latch above). See core.state and
        # core.pipeline_compaction.COMPACTION_RETRY_COOLDOWN_TURNS.
        self._compaction_transient_cooldown: dict[str, int] = {}
        self._compaction_transient_streak: dict[str, int] = {}
        # See core.state._last_compaction_llm_transient.
        self._last_compaction_llm_transient: bool = False
        # Tasks whose HARD-LIMIT escalation could not shrink the transcript
        # either (nothing beyond the verbatim original prompts to trim): the
        # hard-level gate bypass must stop firing for them, or the pause →
        # resume cycle would repeat at every tool boundary with no effect.
        # Cleared as soon as any compaction actually shrinks the transcript.
        self._hard_limit_exhausted: set[str] = set()
        # The same bookkeeping for the tester ROUND gate (see
        # _maybe_compact_tester_round): an agent-transcript compaction
        # failure or livelock must never disable the testing round's
        # mid-round gate (the #c1edeefe poisoning — a dev-transcript
        # livelock stop silenced the tester's gate entirely and the round
        # died on a deterministic context overflow with no compaction
        # attempt at all).
        self._tester_compaction_failed: set[str] = set()
        self._tester_hard_limit_exhausted: set[str] = set()
        # Livelock guard: consecutive hard-limit compactions per task that
        # never landed a turn under the hard limit — past
        # _HARD_LIMIT_COMPACTION_LIMIT the gate stops compacting (the cap is
        # below the transcript's irreducible floor; see _livelock_stop). One
        # counter per layer (dev transcript, tester round; the resolver
        # keeps its own).
        self._hard_limit_compactions: dict[str, int] = {}
        self._tester_hard_limit_compactions: dict[str, int] = {}
        # The same guard at the threshold level: consecutive threshold
        # compactions per task with no demonstrated progress under the
        # threshold in between (every turn's growth re-crosses it — the
        # bench live-lock of successful-but-useless compactions; the
        # counter is reset only by _threshold_observation's progress
        # streak). One counter per
        # layer: a stale count of one layer must never disable another
        # layer's gate.
        self._threshold_compactions: dict[str, int] = {}
        self._tester_threshold_compactions: dict[str, int] = {}
        # Progress streak toward the threshold-livelock counter's reset:
        # consecutive gate observations under the threshold since the last
        # over-threshold one. The counter starts over only after
        # _THRESHOLD_PROGRESS_OBS of them (the first observation of a
        # resumed segment is under the threshold by construction — see
        # _threshold_observation). One dict for all three layers: a task
        # runs at most one of them at a time.
        self._threshold_under_obs: dict[str, int] = {}
        # Background compaction (project setting `background_compaction`,
        # the OpenCode v2 pattern): held state per task — session-only by
        # design (a restart discards a matured-but-unlanded summary), a
        # strong-ref set for the in-flight summarizer tasks (a bare
        # create_task result can be garbage-collected mid-flight) and the
        # failure latch (a failed attempt is not retried until the fill
        # drops back under the trigger point).
        self._background_compactions: dict[str, BackgroundCompaction] = {}
        self._background_compaction_jobs: set[asyncio.Task[None]] = set()
        self._background_compaction_failed: set[str] = set()
        # Bumped by every view_task(): the streaming loop compares it with
        # each block's stream_epoch to detect that a mid-node re-render
        # orphaned the live blocks and they must be re-mounted.
        self._chat_epoch = 0
        # While True, _write_chat() collects blocks into _chat_batch instead
        # of mounting them one by one (view_task's history rebuild mounts the
        # whole timeline chunked + one final scroll — per-block mounting of
        # a fat transcript forces a layout/scroll pass per block and freezes
        # the event loop for seconds).
        self._chat_batching = False
        self._chat_batch: list[Widget] = []
        # _chat_epoch value the running drain belongs to: a view switch
        # mid-drain bumps the epoch and the remaining stale chunks are
        # dropped instead of mounting into the new view's log.
        self._chat_batch_epoch = 0
        # monotonic() stamp of the last drain-chunk progress: the 1 s poll
        # watchdog (_poll_chat_drain) re-kicks a drain whose reschedule
        # chain died or starved (see chat_view._schedule_drain).
        self._chat_drain_at = 0.0
        # Watchdog diagnostics for the drain: the re-kick count within the
        # current drain episode and the last stall event's stamp (the
        # diagnostics are throttled, see _report_drain_stall).
        self._chat_drain_rekicks = 0
        self._chat_drain_diag_at = 0.0
        # Delta re-render bookkeeping (see _try_delta_view): None/() until
        # the first full history render; live writes that mirror the next
        # timeline entries are recorded in _live_tail instead of
        # invalidating, so a subsequent view_task can append just the tail.
        self._rendered_count: int | None = None
        self._rendered_prefix: tuple[tuple[str, ...], ...] = ()
        # Live-tail ledger: (role, text, block) of every chat write mounted
        # since the last delta-consistent point that _try_delta_view has not
        # reconciled against the timeline yet. `block` (a ReasoningBlock /
        # AssistantBlock) is set when the entry's final text lives in the
        # widget's own `_content` (streamed blocks whose text was still
        # partial at mount time); otherwise `text` is the exact timeline-
        # comparable string. Cleared by full renders and invalidation.
        self._live_tail: list[LiveTailEntry] = []
        # Clarification object currently rendered in the open chat view.
        # Compared by identity: a newly asked question is a fresh instance,
        # so the agent run's end-of-run handler never re-draws a question
        # that a view_task() re-render has already put on screen (which
        # used to show the question twice while the dialog stayed open).
        self._rendered_clarification: Clarification | None = None
        # Clicked options of the currently open clarification package
        # (question index → option text), rendered into the chat input as
        # one line per question and submitted together on Enter — see
        # action_pick_option. Reset whenever a fresh Clarification is
        # rendered (_write_clarification) or the input is sent.
        self._clarification_picks: dict[int, str] = {}
        # Accumulated clicks of MULTIPLE-choice questions (question index →
        # selected indices in the question's combined option list): a click
        # toggles membership instead of submitting/replacing, and the set is
        # rendered into the question's draft line as "; "-joined texts — see
        # action_pick_option. Same lifecycle as _clarification_picks.
        self._clarification_multi: dict[int, set[int]] = {}
        # Fingerprint of the screen's active bindings at the last footer
        # refresh (refresh_task_status): a bindings publish that changes
        # nothing still recomposes the whole Footer (see the annotation).
        self._footer_bindings_fp: tuple | None = None
        # Per-role resolved model connections (see drcode.providers.resolve),
        # cached: resolution reads the project config + the user-level
        # catalog from disk. Invalidated whenever the flat config, the
        # project `models` slots or the catalog change.
        self._resolved_configs: dict[AgentRole, Config] = {}
        # Usage-accounting keys ("<provider>/<model-id>" or the bare
        # model id) of the resolved configs, cached with them — see
        # `resolved_model_key`.
        self._resolved_model_keys: dict[AgentRole, str] = {}
        # Factual run-start availability resolutions (see
        # `CoreState._pin_resolution`), pinned over the caches above.
        self._pinned_resolutions: dict[AgentRole, tuple[Config, str]] = {}
        # The model key each task's agent last started a run on (session
        # bookkeeping for the run-start / manual-change model events — see
        # `CoreState._emit_run_model_event`).
        self._last_agent_model_keys: dict[str, str] = {}
        # Staged image attachments of the chat editor and the new-task form
        # (see drcode.tui.attachments): bytes held in memory while the
        # message is composed; on submit they are written to the task's
        # attachment directory and only the ImageAttachment references ride
        # into manager.send / manager.create (the FR #407e1959 contract).
        self._chat_attachments: list[StagedImage] = []
        self._form_attachments: list[StagedImage] = []

    # -- per-role model resolution (implemented in core.state.CoreState) -----

    def push_screen(self, *args: Any, **kwargs: Any) -> Any:
        """A modal screen is a context change: any in-flight dictation
        belongs to the screen it was started on and must not outlive it
        (its insert-time validation would drop the text anyway — this
        just releases the microphone immediately)."""
        self.voice_input.cancel(silent=True)
        return super().push_screen(*args, **kwargs)

    # -- layout -------------------------------------------------------------

    def compose(self) -> ComposeResult:
        yield ModelStatusHeader(show_clock=True)
        with Horizontal(id="main"):
            with Vertical(id="sidebar-col"):
                yield Sidebar(id="sidebar")
                yield Static("", id="project-info")
                yield Static("", id="activity-status")
            with Vertical(id="chat-col"):
                with Vertical(id="task-statusbar"):
                    with Horizontal(id="task-status-row"):
                        yield Static("", id="task-status-left")
                        yield Static("", id="task-status-mid")
                        yield Static("", id="task-status-right")
                    # Second header row: depends on / goal / issue / branch
                    # + warning markers; hidden when all of them are empty.
                    yield Static("", id="task-status-extra", classes="hidden")
                yield ChatLog(id="chat-log")
                yield TodoPanel("", id="todo-panel", classes="hidden")
                yield ChatInput(placeholder="Type a message…", id="chat-input")
                # Attachment chips (see drcode.tui.attachments): one chip
                # per staged image, visible while the editor holds unsent
                # screenshots; rendered by _render_attachment_chips.
                yield Static("", id="chat-attachments", classes="hidden")
                # Dim key hints for the editor above (Send/Voice live here
                # instead of the footer): rendered by _render_chat_hint.
                yield Static("", id="chat-hint")
                with Vertical(id="new-task", classes="hidden"):
                    yield Static(
                        "This is not a live chat with the agent — "
                        "you are composing a task to be executed later.",
                        id="nt-note",
                    )
                    yield NewTaskInput(placeholder="Describe the task…", id="nt-input")
                    # Attachment chips of the form's staged images (sent
                    # with the first message on create).
                    yield Static("", id="nt-attachments", classes="hidden")
                    yield DepsInput(
                        placeholder="Depends on — comma-separated task ids (Ctrl+G)",
                        id="nt-deps",
                    )
                    yield Static("", id="nt-deps-note")
                    # The preset goal link (the GoalScreen's T): shown as
                    # a read-only line above the kind selector; cleared
                    # with the form.
                    yield Static("", id="nt-goal")
                    yield Static("type: feature", id="nt-kind-label")
                    yield Static(
                        "tab — switch type   ctrl+g — depends on   "
                        "ctrl+l — goal   ctrl+v — image   ctrl+j — file   "
                        "ctrl+enter — create   ctrl+h — create on hold   "
                        "esc — cancel",
                        id="nt-hint",
                    )
                    yield Static("", id="nt-kinds")
        yield Static("", id="statusbar")
        # #copy-toast is NOT a static compose() widget: Textual layers
        # (`layers: base toast`) exist only within one screen, and modal
        # dialogs are separate ModalScreens on top of the screen stack —
        # a widget fixed on the main screen could never paint over an open
        # modal. _show_copy_toast mounts the toast on the ACTIVE screen
        # (the top of the stack) on demand instead.
        yield Static("", id="voice-indicator", classes="hidden")
        # compact=True: tighter paddings/margins on every FooterKey — with
        # the full set of bindings (new-task form focus adds ~9 priority
        # entries) the stock airy footer overflows a ~100-column terminal
        # and the tail entries vanish past the right edge.
        yield Footer(compact=True)

    def _set_terminal_title(self, title: str) -> None:
        """Write an OSC 0 sequence so the terminal shows `title` in its tab.

        iTerm2 (and other xterm-like terminals) title a tab from the last
        title escape received, falling back to the job name — which is why
        an untitled TUI shows up as "Python".
        """
        driver = self._driver
        if driver is not None:
            driver.write(f"\x1b]0;{title}\x07")
            driver.flush()

    def _agent_badge(self) -> str:
        """Letter of the agent currently working, empty when idle.

        Mirrors the pipeline: an ACTIVE task means the development agent runs
        (its letter is the task kind's, same F/B/R the sidebar uses), any
        TESTING task means the tester runs. Everything else — queued, held,
        awaiting clarification, completed — is idle: no agent letter.
        """
        active = self.manager.active
        if active is not None:
            return {
                TaskKind.FEATURE: "F",
                TaskKind.BUG: "B",
                TaskKind.RESEARCH: "R",
            }[active.kind]
        if any(t.status is TaskStatus.TESTING for t in self.manager.all_tasks()):
            return "T"
        return ""

    def _update_terminal_title(self) -> None:
        """Recompute the tab title from the current pipeline state.

        Runs on the app thread (status listeners hop here via call_later,
        since they may fire from worker threads).
        """
        badge = self._agent_badge()
        base = f"{self.TERMINAL_TITLE} — {self.project_root.name}"
        self._set_terminal_title(
            f"{self.TERMINAL_TITLE} [{badge}] — {self.project_root.name}"
            if badge
            else base
        )

    def _on_title_status_change(
        self, task: Task, old: TaskStatus, new: TaskStatus, origin: str
    ) -> None:
        """Status listener keeping the tab title in sync with the pipeline.

        The title must reflect the agent switch at the exact moment a task
        changes status. Listeners may be called from worker threads, so the
        actual redraw is scheduled onto the app thread (post_message is
        thread-safe); it is a no-op once the app is shutting down.
        """
        self.call_later(self._update_terminal_title)

    def _on_terminal_supports_synchronized_output(
        self, message: messages.TerminalSupportsSynchronizedOutput
    ) -> None:
        """iTerm2 3.7.x workaround (see tui/sync_output.py): when
        synchronized output must stay off (explicit
        DRCODE_DISABLE_SYNC_OUTPUT, or iTerm2 by default), never flip
        ``_sync_available`` — even if a DECRQM 2026 answer slips through,
        frames stay unwrapped."""
        if sync_output_should_be_off():
            return
        super()._on_terminal_supports_synchronized_output(message)
        # The terminal answered the probe "yes": the effective state is
        # final (this very answer is what makes textual flip
        # _sync_available above). App-log diagnostic only — the startup
        # toast was retired, a silent log line is enough.
        self.log("Synchronized output (DEC 2026): on")

    def _log_sync_mode_state(self) -> None:
        """Startup diagnostic for the DEC 2026 synchronized-output mode
        (see tui/sync_output.py): when the mode is forced off by a branch
        of the priority matrix whose outcome is known without asking the
        terminal (explicit opt-out, iTerm2 default), the reason goes to
        the app log ONLY — never a toast. When the probe goes out instead
        (reason None), the effective state is logged by
        _on_terminal_supports_synchronized_output on the terminal's
        DECRQM 2026 answer."""
        reason = sync_output_off_reason()
        if reason is not None:
            self.log(f"Synchronized output (DEC 2026): off ({reason})")

    def _notify_error(self, text: str) -> None:
        """Delivery failures of the notifications module, surfaced in-app.

        Called from the delivery's daemon thread: hop into the app thread
        (a broken ntfy.sh must never crash anything, hence the blanket
        except — the failure is already on stderr at that point)."""
        if self._exit or not self.is_running:
            # The delivery thread outlives the app (daemon): hopping into a
            # closed event loop would raise "Event loop is closed" from
            # call_soon_threadsafe. The send failure is already on stderr.
            return
        try:
            self.call_from_thread(
                self.notify,
                f"Failed to send notification: {text}",
                title="Notifications",
                severity="warning",
                timeout=6,
            )
        except Exception as e:  # noqa: BLE001 - best-effort surface only
            print(f"drcode: notification error surfacing failed: {e}", file=sys.stderr)

    # -- worktree snapshots (task-isolation bookkeeping) -------------------------

    def _remove_worktree_background(self, task_id: str) -> None:
        """Removal-listener adapter: hand the worktree teardown to
        TaskEnvironment's background scheduler, passing the task (when it
        still exists — delete/purge have already popped it) so the
        scheduler can skip a re-queued task."""
        self.task_env.schedule_removal(task_id, self.manager.tasks.get(task_id))

    def _completion_removal_background(
        self, task: Task, old: TaskStatus, origin: str
    ) -> None:
        """Completion-listener adapter for `worktree_removal:
        on_completion` — like TaskEnvironment.on_completed, but the
        removal is scheduled in a daemon thread (see
        _remove_worktree_background)."""
        if self.settings.worktree_removal is not WorktreeRemoval.ON_COMPLETION:
            return
        self.task_env.schedule_removal(task.id, task)

    def _redact_pending_notifications(
        self, task: Task, old: TaskStatus, origin: str
    ) -> None:
        """Completion listener sweeping the PUSH queue for credential-like
        patterns (drcode.redact): the "task completed" notification was
        already built from the task's title by the STATUS-listener stage
        (it fires before the completion listeners in
        `fire_status_change`), and earlier failed pushes keep sitting in
        the pending file with their original text. The task-side scrubber
        (registered in TaskManager) covers the task's own files; this
        covers the notifier's queue. Never raises on its own —
        Notifier.redact_pending swallows its failures."""
        self.notifier.redact_pending()

    def _remove_merged_completed_worktrees(self) -> None:
        """Post-merge tail of `worktree_removal: on_completion`, called
        from the 10 s git-indicator poll after every unmerged-work fill.

        The completion listener's removal is one-shot — but the directory
        can come BACK afterwards: the conflict resolver's `ensure_root`
        re-creates it from the kept `drcode/<id>` branch to re-deploy a
        parked conflict, and a human may work in it via the merge
        screens. When the branch then ends up merged (the resolver or a
        hook concluded, the user ff-merged by hand), nothing cleaned the
        directory up — it lingered until the retention purge, collecting
        .venv-sized trees (the dogfooding incident: 154 worktrees,
        ~47 GB, dozens of them behind tasks whose removal had already
        run). A COMPLETED task whose branch reads "merged" in the
        refreshed `_merge_state` and whose directory still exists gets
        its removal scheduled here — covering the resolver recreation
        and the manual merges alike.

        Each task is handed to the scheduler at most once per session
        (`_post_merge_removal_done`): a removal that keeps the directory
        (the snapshot-skip warning) is never retried in a loop. The
        scheduler's per-task lock plus its COMPLETED re-check keep this
        race-safe against a concurrent re-activation; a live resolver
        round in that worktree postpones the scheduling to the next
        poll."""
        if self.settings.worktree_removal is not WorktreeRemoval.ON_COMPLETION:
            return
        env = self.task_env
        if not env.available:
            return
        for task_id, state in list(self._merge_state.items()):
            if state != "merged" or task_id in self._post_merge_removal_done:
                continue
            task = self.manager.tasks.get(task_id)
            if task is None or task.status is not TaskStatus.COMPLETED:
                continue
            if not env.worktree_path(task_id).is_dir():
                continue  # nothing on disk (already removed, never created)
            if self._resolver_running and self._resolver_task_id == task_id:
                continue  # a resolver round is live in that worktree
            self._post_merge_removal_done.add(task_id)
            env.schedule_removal(task_id, task)

    def _on_app_thread(self) -> bool:
        return getattr(self, "_thread_id", None) == threading.get_ident()

    def _snapshot_on_settled(
        self, task: Task, old: TaskStatus, new: TaskStatus, origin: str
    ) -> None:
        """Status listener: RULE 1 of the worktree contract — a verdict
        never leaves the task with a dirty tree. On every transition out
        of active work into COMPLETED (the tester's PASSED/FAILED
        verdict, Ctrl+X cancel, finalize without verification) the task's
        worktree is committed onto its branch `drcode/<task-id>` in the
        background; the result lands in the task's service-event history.
        When the tester already committed via its git_commit tool, the
        snapshot is a no-op. Without isolation this never fires: the work
        lives in the shared main tree and nothing here may touch it —
        except for a task PINNED to a worktree (first activated under
        isolation): its tree keeps snapshotting even after the setting
        was turned off, exactly like `task_env.snapshot` does."""
        if new is not TaskStatus.COMPLETED or old not in (
            TaskStatus.ACTIVE,
            TaskStatus.TESTING,
        ):
            return
        if not (self.task_env.active or task.isolation_pinned is True):
            return
        if self.settings.worktree_removal is WorktreeRemoval.ON_COMPLETION:
            # The completion removal (task_env.on_completed, a completion
            # listener) snapshots the tree itself before tearing the
            # worktree down — a parallel snapshot job would race its git
            # calls in the same worktree.
            return
        if origin == "user":
            note = "cancelled"
        elif task.verification is not None:
            note = f"tester verdict: {task.verification.value}"
        else:
            note = "completed without verification"
        self._snapshot_in_background(task.id, note)

    def _snapshot_in_background(self, task_id: str, note: str) -> None:
        """Run task_env.snapshot off the UI thread (blocking git calls —
        this is bookkeeping, not model work) and log the result into the
        task's service-event history."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # A worker thread (e.g. the tester's set_verification tool):
            # no loop here — a plain daemon thread does the job.

            def _run() -> None:
                msg = self.task_env.snapshot(task_id, note)
                if msg is not None:
                    self._task_env_event(task_id, msg)

            threading.Thread(target=_run, name="drcode-snapshot", daemon=True).start()
        else:

            async def _job() -> None:
                msg = await asyncio.to_thread(self.task_env.snapshot, task_id, note)
                if msg is not None:
                    self._task_env_event(task_id, msg)

            # Hold a strong reference: a bare create_task result can be
            # garbage-collected mid-flight.
            job = loop.create_task(_job())
            self._snapshot_jobs.add(job)
            job.add_done_callback(self._snapshot_jobs.discard)

    def _task_env_event(self, task_id: str, text: str) -> None:
        """Service-event sink for the worktree environment
        (TaskEnvironment.event_log): snapshot commits and kept-branch
        notices. Logged into the task's service-event history when the
        task still exists; otherwise (delete / retention purge / orphan
        sweep — the task's chat is already gone) surfaced as a toast, so
        the user still learns that a branch with its work was kept."""
        task = self.manager.tasks.get(task_id)
        if task is not None:
            if self._on_app_thread():
                self._show_event(task, text)
            else:
                # A worker thread (e.g. the tester's set_verification tool
                # snapshot): persisting alone would leave the line invisible
                # until the next full re-render — hop into the app thread and
                # draw it live, one appended line (never fatal).
                try:
                    self.call_from_thread(self._show_event, task, text)
                except Exception:  # noqa: BLE001 - app not running/shutting down
                    self._log_event(task, text)
            return
        self._announce_cleanup(text)

    def _announce_cleanup(self, text: str) -> None:
        """Best-effort toast for worktree notices of tasks that no longer
        exist (never fatal, also before the app is mounted / from worker
        threads)."""
        if not self.is_running:
            return
        try:
            if self._on_app_thread():
                self.notify(text, title="Worktree cleanup", timeout=8)
            else:
                self.call_from_thread(
                    self.notify, text, title="Worktree cleanup", timeout=8
                )
        except Exception as e:  # noqa: BLE001 - the toast is best-effort
            print(
                f"drcode: worktree notice failed: {type(e).__name__}: {e}",
                file=sys.stderr,
            )

    def _mcp_event(self, text: str) -> None:
        """Service-event sink of the embedded MCP server (never fatal).

        The MCP package reports start/stop/refusal as plain lines, from
        whatever thread triggered the step (a hot toggle runs on the app
        thread, but a start is slow enough that a future caller may push
        it to a worker). Surfaced as a toast: MCP events are app-level,
        not task-level, so they belong in the chat's event stream only
        when a task is open — the toast is what the user sees from
        anywhere. The token is never part of these lines (§6)."""
        print(f"drcode: {text}", file=sys.stderr)
        if not self.is_running:
            return
        try:
            if self._on_app_thread():
                self.notify(text, title="MCP server", timeout=8)
            else:
                self.call_from_thread(self.notify, text, title="MCP server", timeout=8)
        except Exception as e:  # noqa: BLE001 - the toast is best-effort
            print(
                f"drcode: mcp notice failed: {type(e).__name__}: {e}",
                file=sys.stderr,
            )
        self.refresh_status()

    def _build_mcp_server(self):
        """The `McpService` server factory: a fresh surface per start.

        An SDK server is per-instance state (tool manager, session
        manager), so every start builds a new one over the live manager.
        The mutation hooks (§6) bind the surface to THIS app: every
        successful mutation schedules `_advance()` (and the cancel
        power-action's worker aborts) through `call_from_thread` — the
        §6 guarantee that the post-steps land on the one application
        event loop. The surface is kept on `self._mcp_surface` for the
        bridge attach/detach in `_sync_mcp_server` / teardown.
        """
        from drcode.mcp.mutations import app_hooks
        from drcode.mcp.wiring import McpSurface

        surface = McpSurface(self.manager, hooks=app_hooks(self))
        self._mcp_surface = surface
        return surface.server

    def _sync_mcp_server(self) -> None:
        """Reconcile the MCP server with the `mcp_enabled` setting.

        The single entry point of the server's lifecycle: called on mount
        (startup, §6), by the Settings toggle (hot start/stop, §2) and by
        the Task-settings dialog's atomic apply. `McpService.apply` is
        idempotent and never raises, so a mismatched state cannot wedge
        anything; the refusal path (another instance already serves this
        project, §3) is reported through the event sink and leaves
        `mcp_service.running` False, which the UI renders honestly.

        On top of the service lifecycle this attaches/detaches the event
        bridge (§5): listening while the server runs, detached the moment
        it stops — a dead server thread must keep receiving no manager
        events.
        """
        self.mcp_service.set_event_sink(self._mcp_event)
        surface = self._mcp_surface
        if surface is not None and not self.settings.mcp_enabled:
            # Detach BEFORE the thread dies (the toggle-off path; the
            # startup path has no surface yet and the no-op is free).
            surface.stop_notifications()
        if (
            self.settings.mcp_enabled
            and self._mcp_surface is None
            and not {"drcode.mcp.mutations", "drcode.mcp.wiring"} <= sys.modules.keys()
            # The server factory (`_build_mcp_server`, run on the service
            # thread) lazily imports these two modules: on a hot start (the
            # Settings toggle) after an on-disk upgrade that reads the
            # replaced files. Guard here, on the app thread, instead.
            and self.package_drift_guard()
        ):
            return
        try:
            running = self.mcp_service.apply(self.settings.mcp_enabled)
        finally:
            # The statusbar / header indicator follows the REAL state, not
            # the setting: a refused instance is "off" with a reason.
            self.refresh_status()
        if running:
            surface = self._mcp_surface
            loop = self.mcp_service.loop
            if surface is not None and loop is not None:
                try:
                    surface.start_notifications(loop)
                except Exception as e:  # noqa: BLE001 - notifications are an optimization
                    self._mcp_event(
                        f"MCP: event bridge not attached: {type(e).__name__}: {e}"
                    )

    def on_unmount(self) -> None:
        # Clear the tab title so "DrCode — <project>" doesn't stick around
        # in the terminal after the app has exited.
        self._set_terminal_title("")
        # Teardown must never leave a sleep assertion behind: the machine
        # is free to sleep once drcode is gone (keepawake.stop is
        # idempotent and thread-safe; the periodic tick stops calling it
        # with the DOM gone).
        self.keepawake.stop()
        # Stop the embedded MCP server and drop OUR endpoint descriptor
        # (§6): should_exit + a bounded join, so the listening socket is
        # released before the process exits. `stop()` is idempotent, never
        # raises, and leaves a descriptor owned by another pid alone. The
        # event bridge is detached and the sink cleared first — the chat
        # is going away, and the shutdown line would only race the
        # teardown.
        surface = self._mcp_surface
        if surface is not None:
            surface.stop_notifications()
        self.mcp_service.set_event_sink(None)
        self.mcp_service.stop()

    async def on_event(self, event: events.Event) -> None:
        # Any raw user input (a key press, a click) dismisses the sticky
        # corner error of a failed dictation — the message must not hang
        # in the corner forever. Intercepted here, before the event is
        # forwarded to the focused widget: a widget that consumes the key
        # (TextArea, bindings) never bubbles it back to the App, so the
        # forwarded pass is not a reliable hook.
        if isinstance(event, events.InputEvent) and not event.is_forwarded:
            self.voice_input.dismiss_sticky_error()
        await super().on_event(event)

    def on_mount(self) -> None:
        # The app thread is the thread running the asyncio loop: recorded
        # here so _on_app_thread() can tell live UI writes (safe) from
        # worker-thread calls that must hop over via call_from_thread.
        self._thread_id = threading.get_ident()
        self._update_terminal_title()
        # One-shot remote clipboard diagnostics (tmux set-clipboard + OSC 52
        # probe), in a worker — the tmux call is a subprocess with a timeout.
        self._start_clipboard_diag()
        # Keep the tab title's agent badge in sync with the pipeline: every
        # status transition (active/testing/queued/…) re-renders the title.
        self.manager.add_status_listener(self._on_title_status_change)
        # Status observers (notifications): wired on mount, so the startup
        # demotions in TaskManager.__init__ never produce events.
        self.manager.add_status_listener(self.notifier.task_status)
        # TTS "bug report created" hook: the tester's create_bug_report
        # tool calls manager.create directly (no status transition), so
        # the voice path needs the creation listener. The startup reload
        # (purge/demotion) does not re-create tasks — wiring on mount is
        # quiet by construction.
        self.manager.add_creation_listener(self.notifier.bug_report_created)
        # Startup diagnostic for the DEC 2026 synchronized-output mode
        # (see tui/sync_output.py): app-log line only, no toast.
        self._log_sync_mode_state()
        if self._purged_tasks:
            # The startup cleanup removed something — say so, so deleted
            # history never "silently vanishes".
            self.notify(
                f"Deleted completed tasks: {len(self._purged_tasks)} "
                f"({self.settings.completed_retention.label})",
                title="Auto cleanup",
                timeout=6,
            )
        if (
            self.settings.task_isolation is TaskIsolation.WORKTREE
            and not self.task_env.available
        ):
            # Worktree isolation is persisted even without a git repo (the
            # user's choice is never rewritten silently) — but then it is
            # dormant: warn at EVERY startup until the situation resolves
            # (git init, or the setting switched back to off).
            self.notify(
                "Task isolation is set to worktree, but this project "
                "has no git repository — the mode will not work and "
                "tasks run in the project directory. Run `git init` "
                "(and commit) or switch the setting to off in "
                "Settings (Ctrl+S).",
                title="Task isolation",
                severity="warning",
                timeout=12,
            )
        if self.settings.parallel_tasks > 1 and not self.task_env.active:
            # Parallel development needs per-task worktrees: without a
            # usable isolation the persisted value is dormant and the
            # pipeline behaves as 1 (warned once per startup).
            self.notify(
                f"Parallel tasks: {self.settings.parallel_tasks} is saved, "
                "but needs Task isolation: worktree (a git repository) — "
                "tasks run one at a time until it is on.",
                title="Parallel tasks",
                severity="warning",
                timeout=12,
            )
        if self.settings.parallel_testers > 1 and not self.task_env.active:
            # Same gating as parallel tasks: concurrent tester rounds need
            # separate worktrees, so the persisted value is dormant.
            self.notify(
                f"Parallel testers: {self.settings.parallel_testers} is saved, "
                "but needs Task isolation: worktree (a git repository) — "
                "tester rounds run one at a time until it is on.",
                title="Parallel testers",
                severity="warning",
                timeout=12,
            )
        if (
            self.settings.verification is Verification.NONE
            and self.settings.git_policy.tester is not GitPolicy.OFF
        ):
            # The tester's git policy is persisted even with no tester
            # round (the user's choice is never rewritten silently) — but
            # then it is dormant: warn at EVERY startup until verification
            # is back on or the policy is switched to off.
            self.notify(
                "Verification is set to none, but the tester's Git "
                f"policy ({self.settings.git_policy.tester.label}) is "
                "saved — no tester runs, so nothing commits. Switch "
                "Verification to tester or Git (tester) to off in "
                "Settings (Ctrl+S).",
                title="Git (tester)",
                severity="warning",
                timeout=12,
            )
        # Deferred installs (on_tester_passed skipped over a half-done
        # merge — task.install_pending): poll for the resolution
        # UNCONDITIONALLY. The guard applies with and without isolation,
        # but the git-indicator poll above only runs with it; the scan is
        # cheap when no task carries the flag (no git before the first
        # candidate, see _install_rerun_candidates).
        self.set_interval(10, self._poll_pending_installs)
        self.refresh_project_info()
        # Prime the branch snapshot so the first _poll_git_branch tick
        # (5 s later) does not redraw the just-rendered label (content
        # comparison against what is on screen right now).
        self._git_branch_snapshot = self._git_branch()
        self._render_chat_hint()
        # First frame with the sidebar SKELETON: on a large archive the
        # tasks are not loaded yet — the sections fill in when the
        # archive-load worker finishes (_finish_startup re-renders).
        self.refresh_sidebar()
        self.refresh_status()
        self.refresh_connection()
        self.set_interval(30, self.refresh_connection)
        # The sidebar must follow task-status changes on its own: statuses
        # also mutate mid-run (agent tools, promote_next in the worker
        # finally-blocks) where no one calls refresh_sidebar().
        self.set_interval(1.0, self._poll_sidebar)
        # External branch switch (`git switch` in a terminal / IDE) must
        # move the `~/pr/drcode:branch` label without a restart: a light
        # `.git/HEAD` poll — a single small file read per tick, redraw
        # only on a content change (see _poll_git_branch).
        self.set_interval(5, self._poll_git_branch)
        # External task pickup: task files written by other processes
        # (drcode --feature-request, one-shot GitHub sync) join the running
        # app's queue without a restart (see _poll_new_tasks).
        self.set_interval(1.0, self._poll_new_tasks)
        self.set_interval(1.0, self._poll_activity)
        # Stall watchdog: auto-nudge a run that stopped showing signs of
        # life for the configured period (see _poll_stall).
        self.set_interval(1.0, self._poll_stall)
        # GitHub Issues sync scheduler: every 30s, checks whether the
        # configured interval has elapsed (see _poll_github_sync).
        self.set_interval(30, self._poll_github_sync)
        # Async external review poll (custom workflow without a synchronous
        # on_review hook): asks the hook for the verdict of every completed
        # task with an open PR (see _poll_workflow_review).
        self.set_interval(30, self._poll_workflow_review)
        # Dependency-gate unblock tick: a manual `git merge drcode/<dep>`
        # (or a foreign merge) must unblock waiting dependents even when
        # the pipeline is otherwise idle and nothing re-fires _advance()
        # (see _poll_dependency_unblock).
        self.set_interval(30, self._poll_dependency_unblock)
        # Keep-awake safety tick (see _update_keepawake): re-evaluates the
        # busy state independent of pipeline transitions and respawns a
        # dead caffeinate child while work is in flight.
        self.set_interval(5, self._update_keepawake)
        # On-disk package upgrade detector: `uv tool upgrade` (or a dev
        # edit) under a live session leaves stale modules in sys.modules
        # while lazy imports read the new files — warn instead of letting
        # the next Ctrl+M crash with a cryptic ImportError (see
        # _poll_package_drift).
        self.set_interval(30, self._poll_package_drift)
        # Model setup: without any configured model the first-start wizard
        # takes precedence (the pipeline stays idle until it is applied or
        # skipped with ESC — tasks can still be created and browsed, they
        # just never start). The wizard itself is task-independent — pushed
        # on mount; the pipeline's first _advance() waits for the archive
        # load (see _start_pipeline_after_load / _finish_startup).
        #
        # Wizard condition: the env vars suppress it as before and a
        # non-empty user catalog means a returning user. A project-level
        # selection does NOT suppress it (unlike the old ModelSetupDialog
        # condition): a project downloaded from git may reference models
        # this machine's catalog does not have — the wizard then fills the
        # USER level only and the project slots start falling back to those
        # working defaults (first_setup_needed / setup_wizard.py).
        if first_setup_needed():
            self.push_screen(
                FirstSetupWizard(project_root=self.project_root),
                self._first_setup_done,
            )
        elif self.resolved_config(AgentRole.CODING).is_ready:
            self._start_pipeline_after_load = True
        # Everything below needs the loaded task archive: the initial view
        # pick, the isolation prestamps, the startup sweeps and the
        # pipeline's first _advance(). With an eagerly loaded archive
        # (small project) this is the same synchronous tail on_mount always
        # had; on a large archive it runs from the archive-load worker once
        # the tasks are in — the first frame is already painted by then.
        if self.manager.loaded:
            self._finish_startup()
        else:
            self.run_worker(
                self._deferred_startup(),
                exclusive=True,
                group="archive-load",
            )

    def _finish_startup(self) -> None:
        """The task-dependent startup tail, run exactly once.

        Synchronous path: right at the end of on_mount (eagerly loaded
        archive). Deferred path: from the archive-load worker after
        TaskManager.load() finished — the first frame is already up, the
        sidebar fills in here. The order mirrors the historic on_mount
        tail: sweeps before the first promotion, the prestamped isolation
        pins before _advance(), the MCP server after it."""
        if self._startup_finished:
            return
        self._startup_finished = True
        # Retention cleanup for the deferred-load path: the __init__ pass
        # ran against an empty task set (see _archive_load_deferred).
        late_purged = (
            self.manager.purge_expired_completed(self.settings.completed_retention.days)
            if self._archive_load_deferred
            else []
        )
        if late_purged:
            self._purged_tasks = [*self._purged_tasks, *late_purged]
            self.notify(
                f"Deleted completed tasks: {len(late_purged)} "
                f"({self.settings.completed_retention.label})",
                title="Auto cleanup",
                timeout=6,
            )
        # Scratch hygiene (moved out of __init__ — with a deferred load the
        # task set is empty there and every scratch would look orphaned).
        cleanup_orphan_scratches(set(self.manager.tasks))
        if self.task_env.available:
            # Sweep worktrees/branches of tasks that no longer exist
            # (crashed session, retention cleanup) off the startup
            # path: a few git calls in a worker thread. Runs regardless
            # of the setting: `cleanup_orphans` itself no-ops when the
            # setting is off and there is nothing left to sweep, so
            # leftovers of a session with isolation toggled on are still
            # cleaned after the user switches it off.
            self.run_worker(
                self._worktree_startup_cleanup,
                exclusive=True,
                group="worktree-cleanup",
            )
        if self.task_env.active:
            # Remind about completed tasks whose work never reached the
            # current branch (old "stuck" fixes on drcode/* branches —
            # see _unmerged_work_startup_scan) plus the header's
            # unmerged-work counter (`⎇ N` left of the clock): an
            # immediate first fill plus a 10 s poll — a manual
            # `git merge drcode/<id>` clears it without a restart (see
            # _poll_git_indicator / _unmerged_completed_ids). When
            # isolation is switched ON mid-session (Settings), the same
            # registration happens there — the poll would otherwise only
            # appear after a restart.
            self._ensure_unmerged_tracking()
        self.refresh_sidebar()
        # Open the chat on the task at the top of the first non-empty
        # sidebar section (same pick the sidebar renders first), not on the
        # active task / newest entry — unless the user already started
        # interacting during the load window (a submitted task, the
        # new-task form): their choice wins over the startup pick.
        if self.viewed_id is None and not self._new_task_mode:
            initial = self._sidebar_top_task()
            if initial:
                self.view_task(initial.id)
            else:
                self.action_new_task()
        self.refresh_status()
        # Pre-stamp the isolation pins of tasks that were mid-work at the
        # previous shutdown (see prestamp_isolation_pins): this must land
        # BEFORE the pipeline's first _advance() below — the resumed
        # tester round resolves its root through ensure_root and would
        # otherwise read the (possibly toggled) live setting first and
        # silently move the task into the wrong tree. At most one cheap
        # git call per candidate (a stat when the worktree directory
        # exists); failures are swallowed — the tasks then stamp at their
        # next activation as before.
        if self.task_env.available:
            try:
                pinned = self.task_env.prestamp_isolation_pins(
                    list(self.manager.tasks.values())
                )
            except (OSError, subprocess.SubprocessError):
                pinned = []
            for t in pinned:
                self.manager.storage.save(t)
        # Resume after restart: _advance() re-tests TESTING tasks (the app
        # died during testing) FIRST, then promotes the queue — the startup
        # demotion (active -> queued) leaves pending_input stranded unless
        # the queue is promoted here. Gated on the model being configured;
        # the setup-dialog path arms the flag from _model_setup_done.
        if self._start_pipeline_after_load:
            self._advance()
            # Model settings exist — offer to create AGENTS.md if the
            # project has none (the setup-dialog path offers it too,
            # right after the settings are saved).
            self._maybe_offer_agents_md()
        # Embedded MCP server (§6): started when the project setting is
        # on. Deliberately AFTER the pipeline's first _advance() — the
        # server's whole point is mutating a live pipeline, and starting
        # it against a half-initialised app would export an endpoint that
        # answers before the gate is ready. The call is a no-op when the
        # setting is off (no socket is bound).
        self._sync_mcp_server()

    async def _deferred_startup(self) -> None:
        """Load the task archive off the startup path and run the
        task-dependent startup tail (see _finish_startup)."""
        started = time.monotonic()
        await asyncio.to_thread(self.manager.load)
        self.log(
            f"archive load: {len(self.manager.tasks)} tasks in "
            f"{time.monotonic() - started:.2f}s"
        )
        self._finish_startup()

    @property
    def chat_input(self) -> ChatInput:
        return self.query_one("#chat-input", ChatInput)

    async def _worktree_startup_cleanup(self) -> None:
        """Startup sweep of the worktree environment: worktree directories
        and `drcode/*` branches whose task no longer exists are removed
        (see drcode.task_env.cleanup_orphans). Blocking git calls — run in
        this worker, off the startup path."""
        removed = await asyncio.to_thread(
            self.task_env.cleanup_orphans, set(self.manager.tasks)
        )
        if removed:
            self.notify(
                f"Removed orphaned task worktrees: {len(removed)}",
                title="Task isolation",
                timeout=6,
            )

    # Grace between a task's completion and the self-heal audit of its
    # accept-hook merge (see _hook_merge_still_owns): right after the
    # finalization the hook may still be running — do not distrust it yet.
    HOOK_MERGE_AUDIT_GRACE: ClassVar[timedelta] = timedelta(minutes=5)

    def _set_merge_state(self, state: dict[str, str]) -> None:
        """Replace the per-task mergedness map wholesale (called off the
        event loop by the 10 s git poll) and bump the change epoch the
        sidebar fingerprint reads — but ONLY when the content actually
        changed: an equal re-fill must not wake the poll into a redraw."""
        if state == self._merge_state:
            return
        self._merge_state = state
        self._merge_state_epoch += 1

    def _unmerged_completed_ids(self) -> list[str]:
        """Synchronous half of the unmerged-work tracking: ids of
        completed tasks whose `drcode/<task-id>` branch still holds
        commits the base branch does not have — the
        "stuck" fixes the startup scan reminds about and the header's
        unmerged-work indicator counts. Skipped per task kind when the
        merge is automated by the kind's accept hook (`on_accepted` /
        `on_research_accepted`) — but only while that hook-merge has not
        FAILED (`task.hook_merge_failed`): a stuck/conflicted merge needs
        a human, so the task counts again exactly as if no hook existed
        (a manual `git merge drcode/<id>` clears it dynamically, and a
        later successful hook re-run clears the flag).

        The flag is stamped by the live pipeline at hook time — knowledge
        a long-lived session can lack (a process started before the
        stamping code shipped, or a crash between the FAILED event and
        the save). So for hook-owned tasks the tracking does not trust
        the flag blindly: past a grace period the actual branch state is
        audited (see _hook_merge_still_owns) and a failed hook-merge is
        back-stamped, re-admitting the task no matter which process
        finalized it. Conversely a stale flag whose branch has since been
        merged by hand is cleared here. The whole audit reads one
        batched mergedness snapshot (`drcode_branch_state` — one
        `show-ref` plus a single `for-each-ref` glob, cached per
        fingerprint), so the cost does not grow with the number of
        completed tasks. Side effect: the same snapshot refreshes
        `_merge_state` (per-task none/unmerged/merged), which the
        sidebar's ✓ marker colors read — the state covers exactly the
        candidate set of this method. Verification is not part of the
        filter: a FAILED verdict (or none at all) does not mean the
        branch is empty — the safety snapshot at finalization can still
        have committed real work onto it. Blocking git calls — run in a
        worker thread."""
        env = self.task_env
        workflow = self.workflow
        # Candidates come from task statuses alone — no git here.
        candidates: list[Task] = []
        for task in list(self.manager.tasks.values()):
            if task.status is not TaskStatus.COMPLETED:
                continue
            research = task.kind is TaskKind.RESEARCH
            if not research and task.review_pending:
                continue  # the external review has not accepted it yet
            # Verification is NOT filtered: a FAILED completion (or a task
            # that never reached a verdict) can still carry uncommitted
            # work — the safety snapshot commits it onto drcode/<id>
            # anyway (branch kept), so every unmerged branch deserves a
            # place in the tracking.
            candidates.append(task)
        # A task PINNED to isolation keeps its branch machinery (hook
        # merge, reminder, this tracking) even after the setting was
        # turned off — it is tracked exactly like an isolated task.
        pinned = any(t.isolation_pinned is True for t in candidates)
        if not env.active and not pinned:
            self._set_merge_state({})
            # No isolation for any candidate — no branches to track; the
            # only deferred-install blocker is the shared checkout itself
            # (mid-merge / dirty).
            self._install_rerun_ids = self._install_rerun_candidates([])
            self._purge_stale_merge_reports()
            self._merge_poll_done = True
            return []
        if not candidates:
            self._set_merge_state({})
            self._install_rerun_ids = self._install_rerun_candidates([])
            self._purge_stale_merge_reports()
            self._merge_poll_done = True
            return []
        # ONE wholesale mergedness answer for every candidate branch (a
        # snapshot + glob over refs/heads/drcode/, cached per the
        # fingerprint shared with unmerged_ids): the existence/mergedness
        # check below AND the hook-merge audit both read from it — zero
        # git processes per task, so a project with hundreds of
        # completed tasks polls in well under a second. The per-task
        # state doubles as the sidebar's ✓ color source (none/unmerged/
        # merged — the batched answer yields branch existence for free,
        # which is the white-vs-colored discriminator).
        existing, unmerged_branches = env.drcode_branch_state(pinned=pinned)
        self._set_merge_state(
            {
                task.id: (
                    "unmerged"
                    if env.branch(task.id) in unmerged_branches
                    else "merged"
                    if env.branch(task.id) in existing
                    else "none"
                )
                for task in candidates
            }
        )
        result: list[str] = []
        for task in candidates:
            research = task.kind is TaskKind.RESEARCH
            hook = "on_research_accepted" if research else "on_accepted"
            if (
                workflow is not None
                and workflow.has(hook)
                and not task.hook_merge_failed
                and self._hook_merge_still_owns(task, hook, unmerged_branches)
            ):
                continue  # the merge is the hook's job (and it worked)
            if env.branch(task.id) in unmerged_branches:
                result.append(task.id)
            elif task.hook_merge_failed:
                # A manual `git merge drcode/<id>` (or a successful hook
                # re-run on another path) merged the branch since the
                # failure — drop the stale flag instead of keeping it
                # forever; the dynamic check hides the task either way,
                # but the flag would survive into toasts/reminders.
                task.hook_merge_failed = False
                task.touch()
                self.manager.storage.save(task)
        # A fill has completed: check_action "open_merge" may now trust
        # the negative answer (until the next poll refreshes it). The
        # stale-report sweep runs first — a resolved conflict's leftover
        # report must not keep the footer's Merge… entry alive.
        self._purge_stale_merge_reports()
        self._merge_poll_done = True
        # Same pass, different flag: deferred installs whose blocker just
        # disappeared (the branch is merged — exactly the ids NOT in the
        # unmerged result above).
        self._install_rerun_ids = self._install_rerun_candidates(result)
        return result

    def _purge_stale_merge_reports(self) -> None:
        """Delete triage reports whose conflict is already gone.

        The engine persists a report only while a conflicted merge is
        parked (see merge_engine._maybe_save), but nothing used to clean
        it up when the merge concluded — a stale `.drcode/merge_reports/
        <id>.json` then kept the footer's Merge… entry and the header's
        ✋ marker claiming work that no longer existed (the exact
        "Merge visible with nothing to merge" report). A report survives
        this sweep only while it still vouches for something real: the
        task carries `needs_human`, the branch counts as unmerged (the
        10 s poll's snapshot — also covers the hook's grace window), or
        a merge is still half-done in the task's worktree. Blocking file
        IO plus one git call per surviving-candidate worktree — run in
        the tracking's worker thread (the callers of
        _unmerged_completed_ids). Best-effort: a purge failure keeps the
        file for the next tick."""
        from ..merge_engine import in_progress as merge_in_progress
        from ..merge_engine import remove_report, triage_reports

        for _path, task_id in triage_reports(self.project_root):
            task = self.manager.tasks.get(task_id)
            if task is not None and task.needs_human:
                continue
            if self._merge_state.get(task_id) == "unmerged":
                continue
            worktree = (
                self.task_env.worktree_path(task_id)
                if (
                    self.task_env.active
                    or (task is not None and task.isolation_pinned is True)
                )
                else None
            )
            if worktree is not None and merge_in_progress(worktree):
                continue
            remove_report(self.project_root, task_id)

    def _install_rerun_candidates(self, unmerged_ids: list[str]) -> list[str]:
        """Completed PASSED tasks with a deferred on_tester_passed install
        (`task.install_pending` — the hook was skipped over a half-done
        merge) whose blocker is GONE: the branch is merged (or there is
        no isolation — the branch was never the blocker) and the main
        checkout is clean again — no MERGE_HEAD, no uncommitted tracked
        changes. The returned ids are handed to
        _maybe_rerun_pending_installs by the poll/startup-scan callers.
        Blocking git — run in a worker thread."""
        if self.workflow is None or not self.workflow.has("on_tester_passed"):
            return []
        unmerged = set(unmerged_ids)
        tasks = [
            task
            for task in list(self.manager.tasks.values())
            if task.install_pending
            and task.id not in unmerged
            and task.status is TaskStatus.COMPLETED
            and task.kind is not TaskKind.RESEARCH
            and task.verification is VerificationStatus.PASSED
            and not task.review_pending
        ]
        if not tasks:
            return []
        from ..merge_engine import in_progress as merge_in_progress

        if merge_in_progress(self.project_root) or self.task_env.main_checkout_dirty():
            return []  # the checkout is still mid-merge / dirty — wait
        return [task.id for task in tasks]

    def _hook_merge_still_owns(
        self, task: Task, hook: str, unmerged_branches: set[str]
    ) -> bool:
        """Whether the kind's accept hook can still be trusted with a
        COMPLETED task's merge (`task.hook_merge_failed` unset): True
        keeps the task hidden from the unmerged-work tracking, False
        re-admits it. The optimistic answer stands while the hook may
        still be running (within HOOK_MERGE_AUDIT_GRACE of completed_at);
        after that the branch is audited against the caller's batched
        mergedness snapshot (`unmerged_drcode_branches`, already taken
        once for the whole poll — no git call here): work still unmerged
        means the hook-merge failed without anyone stamping the flag
        (a session on older code, a crash mid-stamp) — the failure is
        back-stamped and persisted, so `_remind_unmerged_work` and the
        header tooltip see it too. Audited-merged tasks are cached per
        (id, completed_at) so the 10 s poll does not re-audit them
        forever."""
        audited = self._hook_merge_audit_ok.get(task.id)
        if audited is not None and audited == task.completed_at:
            return True
        if task.completed_at is not None and datetime.now(UTC) - task.completed_at < (
            self.HOOK_MERGE_AUDIT_GRACE
        ):
            return True  # too fresh — the hook may still be merging
        if self.task_env.branch(task.id) not in unmerged_branches:
            self._hook_merge_audit_ok[task.id] = task.completed_at or datetime.now(UTC)
            return True  # merged — the hook (or a hand) did its job
        if not task.hook_merge_failed:
            # The batched snapshot may predate a merge that just landed
            # (the hook finishing, a manual `git merge`): re-read THIS
            # branch's mergedness fresh before stamping the failure, or
            # a race stamps a merged branch and starts a resolver round
            # that has nothing to resolve. Blocking git is fine here —
            # this audit runs inside _unmerged_completed_ids, already on
            # a worker thread.
            if self.task_env.unmerged_commits(task.id) == 0:
                self._hook_merge_audit_ok[task.id] = task.completed_at or datetime.now(
                    UTC
                )
                return True  # merged between the snapshot and now
            task.hook_merge_failed = True
            task.touch()
            self.manager.storage.save(task)
            # Re-stamped failure: give the automatic conflict resolver a
            # shot (no-op without isolation / without a resolver model).
            self._maybe_start_resolver(task.id)
        return False

    def _ensure_unmerged_tracking(self) -> None:
        """Register the unmerged-work tracking exactly once: the one-shot
        startup reminder (_unmerged_work_startup_scan) plus the header
        counter's poll (_poll_git_indicator — an immediate first fill and
        a 10 s interval). Called from two places: on_mount when
        isolation is already active, and the dialog path
        action_apply_task_settings ("Project environment…" / "Agent
        runtime…") when the user switches isolation ON mid-session —
        at mount the setting may still have
        been off, `task_env.active` False, and without this the poll was
        only registered after a restart. The flag guard keeps repeated
        calls (mount + toggle, or several toggles) from stacking duplicate
        intervals; the poll itself no-ops while isolation is inactive
        (see _unmerged_completed_ids)."""
        if self._unmerged_tracking_registered:
            return
        self._unmerged_tracking_registered = True
        self.run_worker(
            self._unmerged_work_startup_scan,
            exclusive=True,
            group="unmerged-scan",
        )
        self.run_worker(
            self._poll_git_indicator,
            exclusive=True,
            group="git-indicator",
        )
        self.set_interval(10, self._poll_git_indicator)

    async def _unmerged_work_startup_scan(self) -> None:
        """Startup reminder for old "stuck" fixes: completed tasks whose
        `drcode/<task-id>` branch still holds commits the main checkout's
        current branch does not have (drcode never merges — the branch
        survives the retention cleanup and nothing nags about it, so a
        PASSED task from a previous session can sit unmerged forever —
        and a finished research task's docs commit can too).
        One toast for the whole session, listing the branch names; each
        task's chat already carries the per-task reminder written at its
        finalization. Same criteria as the header's unmerged-work
        indicator (see _unmerged_completed_ids)."""
        env = self.task_env
        stuck_ids = await asyncio.to_thread(self._unmerged_completed_ids)
        # Deferred installs resolved while the app was down (the user
        # merged the branch by hand): the same scan re-runs them.
        self._maybe_rerun_pending_installs()
        if not stuck_ids:
            return
        # Tasks whose hook-merge FAILED (a conflicted merge likely parked
        # in their worktree): hand each to the automatic conflict resolver
        # once per session — silently a no-op when the resolver model is
        # not configured or isolation is off.
        for task_id in stuck_ids:
            task = self.manager.tasks.get(task_id)
            if task is not None and task.hook_merge_failed:
                self._maybe_start_resolver(task_id)
        stuck = [env.branch(task_id) for task_id in stuck_ids]
        base = await asyncio.to_thread(env.base_branch)
        shown = ", ".join(stuck[:5]) + ("…" if len(stuck) > 5 else "")
        self.notify(
            f"Completed task work not merged into {base} yet: {shown}. "
            "Merge it (git merge <branch>) or wire an on_accepted / "
            "on_research_accepted hook in .drcode/workflow.py.",
            title="Unmerged work",
            severity="warning",
            timeout=12,
        )

    @property
    def sidebar(self) -> Sidebar:
        return self.query_one("#sidebar", Sidebar)

    @property
    def todo_panel(self) -> TodoPanel:
        return self.query_one("#todo-panel", TodoPanel)

    @property
    def project_info(self) -> Static:
        return self.query_one("#project-info", Static)

    @property
    def model_status(self) -> Static:
        return self.query_one("#model-status", Static)

    @property
    def activity_status(self) -> Static:
        return self.query_one("#activity-status", Static)

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """Gate the app-level bindings on the current state: a binding that
        can't do anything right now (no viewed task, wrong status, nothing
        running) is hidden from the footer instead of failing silently.

        True = enabled+visible, False = disabled+hidden, None = disabled
        but grayed out in the footer.
        """
        task = self.viewed
        if action == "done_task":
            return task is not None and task.status is not TaskStatus.COMPLETED
        if action == "cancel_task":
            return task is not None and task.status is not TaskStatus.COMPLETED
        if action == "cycle_task_kind":
            # Only a queued (not yet started) task can be re-typed.
            return task is not None and task.status is TaskStatus.QUEUED
        if action in ("move_task_up", "move_task_down"):
            # Manual reordering works on queued tasks only. The finer
            # impossibility cases (queue edge, bug-block boundary,
            # dependency-blocked tier) are deliberately NOT hidden here:
            # a falsy check_action also SUPPRESSES the key dispatch
            # (App.run_action), and a Ctrl+Up/Down that dies without a
            # trace reads as "the sorting is broken" — the action itself
            # toasts the reason instead (see _move_viewed_task).
            if task is None or task.status is not TaskStatus.QUEUED:
                return False
            order = self.manager.queued()
            return len(order) >= 2 and task in order
        if action == "edit_task":
            # Only a held task or a draft can be edited: the editor merges
            # the held task's text and comments (a draft's composition is
            # finished in the same form); nothing is running for either.
            return task is not None and task.status in (
                TaskStatus.HOLD,
                TaskStatus.DRAFT,
            )
        if action == "open_merge":
            # Contextual visibility, same semantics as action_open_merge /
            # the command palette's merge provider — but SYNCHRONOUS:
            # only state flags and cheap file stats, no blocking git.
            # needs_human covers a task parked for a human; _merge_state
            # is the mergedness snapshot the 10 s git-indicator poll
            # keeps fresh (see _unmerged_completed_ids), surfaced into
            # the footer by _poll_git_indicator's refresh_bindings; the
            # persisted triage report is the engine's marker of a parked
            # conflict the screen can deploy (one stat per task).
            #
            # CAVEAT: in Textual a falsy check_action also SUPPRESSES the
            # key dispatch (App.run_action), not just the footer entry —
            # so a False is only safe when the candidate state is KNOWN
            # to be empty. Until the tracking's first fill
            # (_merge_poll_done) the state is unknown (an unmerged branch
            # may exist that no poll has seen yet) — dispatch the action:
            # it computes candidates itself and toasts "No parked merge
            # conflict" when there are none, exactly the pre-change
            # behaviour. Isolation off skips the unknown window (no
            # branches to track; the stale-report check below keeps a
            # leftover report visible, matching the old toast path).
            if not self._merge_poll_done and self.task_env.active:
                return True
            from ..merge_engine import report_path

            tasks = self.manager.all_tasks()
            return (
                any(t.needs_human for t in tasks)
                or "unmerged" in self._merge_state.values()
                or any(report_path(self.project_root, t.id).exists() for t in tasks)
            )
        if action == "submit_new_task_hold":
            return self._new_task_mode and self._editing_task_id is None
        if action == "assign_new_task_goal":
            # Ctrl+L in the fresh new-task form only: the edit/draft
            # modes never re-link (the goal line is read-only there).
            return self._new_task_mode and self._editing_task_id is None
        if action == "submit_new_task_draft":
            # Fresh creation only — a held task cannot become a draft (a
            # draft being edited saves via save_task_edit_draft below).
            return self._new_task_mode and self._editing_task_id is None
        if action == "save_task_edit_draft":
            # Editing an agent-created draft: Ctrl+D saves the edits back
            # into the same draft (the task keeps its DRAFT status).
            if not (self._new_task_mode and self._editing_task_id is not None):
                return False
            task = self.manager.tasks.get(self._editing_task_id)
            return task is not None and task.status is TaskStatus.DRAFT
        if action == "save_task_edit_hold":
            return self._new_task_mode and self._editing_task_id is not None
        if action == "hold_task":
            return task is not None and task.status in (
                TaskStatus.QUEUED,
                TaskStatus.AWAITING_CLARIFICATION,
            )
        if action == "resume_task":
            return task is not None and task.status is TaskStatus.HOLD
        if action == "delete_task":
            # Same rules as action_delete_task: HOLD, DRAFT and COMPLETED
            # are deletable, but a COMPLETED task still awaiting its
            # external review verdict (open PR) is not.
            if task is None:
                return False
            if task.status in (TaskStatus.HOLD, TaskStatus.DRAFT):
                return True
            if task.status is TaskStatus.COMPLETED:
                return not task.review_pending
            return False
        if action == "abort_run":
            return self.agent_running or self.tester_running
        if action == "nudge_run":
            # A nudge makes sense on a task the pipeline is (or was) working
            # on: abort the hung run and restart it. Also the one-key resume
            # for "active, nothing running" after a previous abort.
            return task is not None and task.status in (
                TaskStatus.ACTIVE,
                TaskStatus.TESTING,
            )
        return True

    # -- copy on select -------------------------------------------------------

    def _start_clipboard_diag(self) -> None:
        """Kick off the one-shot remote clipboard diagnostics (worker).

        Runs when the session is remote (ssh/tmux — detected in
        __init__); a local session never pays for anything here. Also
        re-checked (idempotently) on the first copy, so a copy racing the
        mount still gets diagnostics.
        """
        state = self._clipboard_diag
        if state.probe_started or not state.remote:
            return
        driver = self._driver
        if driver is not None and type(driver).__name__ == "HeadlessDriver":
            # No real terminal behind the app (tests): probing would be a
            # pure no-op with a pointless wait window.
            return
        state.probe_started = True
        self.run_worker(
            self._clipboard_diag_worker(),
            group="clipboard-diag",
            exclusive=False,
            exit_on_error=False,
        )

    async def _clipboard_diag_worker(self) -> None:
        """tmux set-clipboard check + one silent OSC 52 read probe.

        Never fatal: every failure degrades to "unknown", which the toast
        handles with the honest (non-promising) wording. Silence on the
        probe is deliberately NOT reported — most terminals refuse
        clipboard reads but accept writes (kitty by default, xterm).
        """
        state = self._clipboard_diag
        try:
            await asyncio.to_thread(state.run_tmux_check)
            if state.tmux_off:
                self._log_clipboard_diag_event(
                    "tmux set-clipboard off — копирование из TUI не дойдёт "
                    "до локального буфера: добавьте set -g set-clipboard on "
                    "в ~/.tmux.conf и перезагрузите конфиг"
                )
                return
            arm_probe()
            if not send_osc52_query(self):
                return
            deadline = time.monotonic() + clipboard_diag.PROBE_WINDOW_SECONDS
            while time.monotonic() < deadline:
                if poll_probe_reply() is not None:
                    state.probe_ok = True
                    break
                await asyncio.sleep(0.05)
        except Exception:  # noqa: BLE001, S110 - diagnostics never break a copy
            pass
        finally:
            state.probe_done = True
            disarm_probe()
            if state.probe_ok:
                self._log_clipboard_diag_event(
                    "Буфер подтверждён: цепочка OSC 52 рабочая "
                    "(терминал ответил на read-запрос)"
                )

    def _log_clipboard_diag_event(self, text: str) -> None:
        """Best-effort service event for clipboard diagnostics: into the
        viewed task's event log when one is open, else a plain notification
        (diagnostics are session-level, not tied to a task)."""
        task = (
            self.manager.tasks.get(self.viewed_id)
            if self.viewed_id is not None
            else None
        )
        if task is not None:
            self._show_event(task, text)
        elif self.is_running:
            try:
                self.notify(text, title="Clipboard", timeout=8)
            except Exception:  # noqa: BLE001, S110 - app shutting down
                pass

    def _selected_text(self) -> str | None:
        """Extract the currently selected text.

        Screen.get_selected_text maps the selection through the per-cell
        meta offsets of the rendered strips, so wrapped display rows and
        content lines stay aligned (a row-based extraction here drifts by
        every padding/wrapped row above the selection).
        """
        try:
            return self.screen.get_selected_text()
        except (IndexError, ValueError):
            # Stale selection: the widget re-rendered since the selection was
            # captured (streaming flush, resize — markdown re-wraps and the
            # line count changes), and Selection.extract indexes the captured
            # offsets against the SHORTER text (upstream clamps only the end
            # line, not the start). The selection points past the content —
            # nothing sensible to copy.
            return None

    def _copy_with_fallback(self, text: str) -> None:
        # copy_to_clipboard uses OSC52, which macOS Terminal.app ignores;
        # pbcopy always works there.
        self.copy_to_clipboard(text)
        if sys.platform == "darwin" and shutil.which("pbcopy"):
            subprocess.run(["pbcopy"], input=text.encode(), check=False)

    def _show_copy_toast(self, text: str) -> None:
        # The toast lives on the ACTIVE screen (top of the stack — a modal,
        # if one is open): layers are per-screen in Textual, so only a
        # widget mounted on the top screen paints over an open modal.
        if self._copy_toast_timer is not None:
            self._copy_toast_timer.stop()
            self._copy_toast_timer = None
        preview = literal(text if len(text) <= 40 else text[:39] + "…")
        # The honest toast: over ssh/tmux an OSC 52 write is only a HOPE,
        # not a delivery confirmation — the wording depends on what the
        # one-shot diagnostics know (clipboard_diag). A local session
        # ("local" verdict) or a probe-confirmed chain keeps the
        # confident toast.
        verdict = self._clipboard_diag.verdict()
        if verdict not in ("local", "confirmed"):
            self._start_clipboard_diag()
        message = toast_message(verdict, preview)
        screen = self.screen
        try:
            toast = screen.query_one("#copy-toast", Static)
        except NoMatches:
            toast = Static(message, id="copy-toast", classes="hidden")
            screen.mount(toast)
        toast.update(message)
        toast.remove_class("hidden")

        def _hide_toast() -> None:
            # The screen the toast was mounted on may have been popped
            # while the timer ran (modal closed): its widgets are no
            # longer reachable through app.query — degrade to a no-op
            # instead of touching a dead widget.
            if screen not in self.screen_stack:
                return
            try:
                screen.query_one("#copy-toast", Static).add_class("hidden")
            except NoMatches:
                pass

        self._copy_toast_timer = self.set_timer(2.0, _hide_toast)

    def on_text_selected(self, event: events.TextSelected) -> None:
        text = self._selected_text()
        if not text:
            return
        self._copy_with_fallback(text)
        self._show_copy_toast(text)

    def _poll_package_drift(self) -> None:
        """Periodic package-drift check (30 s tick, stat-only — see
        package_watch). The poll reports ONCE per session with the full
        explanation (a re-toast every 30 s would bury the user in noise);
        after that the drift guard re-toasts a SHORT reminder on each
        blocked action, throttled — see `package_drift_guard`."""
        if self._package_drift_reported:
            return
        reason = self._report_package_drift()
        if reason is not None:
            self._package_drift_reported = True

    def _report_package_drift(self) -> str | None:
        """Check for on-disk drift; toast + service event when found.

        Returns the drift reason (also when already reported — the
        import guards use the truthiness only) or None when the package
        matches the startup fingerprint. Never raises: a stat error is
        folded into the fingerprint by package_watch itself."""
        try:
            reason = drift_since_baseline()
        except Exception:  # noqa: BLE001 - defensive, keep the UI alive
            return None
        if reason is None:
            return None
        frozen = getattr(sys, "frozen", False)
        if frozen:
            # The onedir bundle was rebuilt under the live session
            # (build-binary.sh while DrCode Desktop kept it alive,
            # 17.11): lazy imports re-read the replaced PyInstaller
            # archive and die with a cryptic zlib.error — restart first.
            self.notify(
                f"The app bundle was rebuilt on disk ({reason}) — "
                "build-binary.sh under a live session? Restart this "
                "tab/app before it crashes: a lazy import may fail "
                "with a cryptic zlib.error.",
                title="App bundle rebuilt",
                severity="warning",
                timeout=12,
            )
        else:
            self.notify(
                f"The drcode package was upgraded on disk ({reason}). "
                "Loaded modules are stale — restart the app (Ctrl+C, "
                "`uv run drcode`) before opening screens; a lazy import "
                "may otherwise fail with a confusing ImportError.",
                title="Package upgraded",
                severity="warning",
                timeout=12,
            )
        task = self.viewed
        if task is not None:
            if frozen:
                event_text = (
                    f"App bundle rebuilt on disk while the app runs "
                    f"({reason}) — lazy imports read the replaced "
                    f"PyInstaller archive, restart this tab/app before "
                    f"it crashes"
                )
            else:
                event_text = (
                    f"Package upgraded on disk while the app runs "
                    f"({reason}) — in-memory modules are stale, restart "
                    f"recommended"
                )
            task.events.append(TaskEvent(kind="package", text=event_text))
            task.touch()
            self.manager.storage.save(task)
        return reason

    def package_drift_guard(self) -> bool:
        """True when the package drifted since startup (and the drift
        was just reported). The lazy screen imports call this BEFORE
        touching disk — importing a fresh screen module against stale
        sys.modules is the exact crash this feature exists to explain
        (Ctrl+M → merge_screen → conflict, 31.10→01.11).

        Every True here interrupts a user action, so an already-known
        drift re-toasts a short reminder (throttled — see
        `_remind_package_drift`); only the FIRST report carries the
        full explanation."""
        if self._package_drift_reported:
            self._remind_package_drift()
            return True
        return self._report_package_drift() is not None

    _PACKAGE_DRIFT_REMIND_INTERVAL = 30.0

    def _remind_package_drift(self) -> None:
        """Short repeat toast for actions the drift guard keeps refusing.

        The one-time poll toast (12 s) is easy to miss; without this every
        later Ctrl+M / footer / ⎇-click died silently while the UI kept
        showing unmerged work (real case 02.11). Throttled to one reminder
        per `_PACKAGE_DRIFT_REMIND_INTERVAL` seconds — the action is still
        refused on every press, only the noise is capped."""
        now = time.monotonic()
        if now - self._package_drift_remind_at < self._PACKAGE_DRIFT_REMIND_INTERVAL:
            return
        self._package_drift_remind_at = now
        self.notify(
            "Package upgraded on disk — restart the app (Ctrl+C, "
            "drcode) to open screens",
            title="Package upgraded",
            severity="warning",
            timeout=6,
        )

    def _handle_exception(self, error: Exception) -> None:
        # Textual swallows app crashes (crash screen + normal return from
        # App.run), so neither sys.excepthook nor the finally in run_app
        # sees them: write the crash log here, before the PTY dies.
        # write_crash_log never raises.
        import traceback

        write_crash_log(
            "unhandled app exception",
            "".join(traceback.format_exception(error)),
        )
        super()._handle_exception(error)

    def get_system_commands(self, screen: Screen) -> Iterable[SystemCommand]:
        for command in super().get_system_commands(screen):
            if command.title == "Maximize":
                continue
            yield command


def run_app(project_root: Path) -> None:
    """Start the TUI with crash logging armed for the whole run.

    Hooks are installed here (not only in the entry stubs) so source
    runs via the console script are covered too; installation is
    idempotent, so a stub that already armed them costs nothing. On a
    clean exit the empty faulthandler file is removed again — a normal
    run must leave nothing in the crash directory.
    """
    install_crash_hooks()
    install_termination_handlers()
    from .duplicate_launch_dialog import run_guarded

    try:
        # Single-instance guard (instance_lock): dialog before the heavy
        # app exists, claim before the run, release on every way out.
        run_guarded(project_root, lambda: DrCodeApp(project_root).run())
    finally:
        discard_empty_faulthandler_log()
