"""Textual-bound shared state of the :class:`~drcode.tui.app.DrCodeApp`
layer mixins.

The coding UI is split into several mixin layers (:mod:`chat_view`,
:mod:`actions`, :mod:`pipeline`) that are combined with the base ``App``
in a single :class:`~drcode.tui.app.DrCodeApp`. Every layer references a
large set of shared instance attributes that are only *assigned* inside
``DrCodeApp.__init__``; pyright cannot see those assignments from a
sibling mixin, so they are declared as class-level annotations here (and
in the UI-neutral :class:`drcode.core.state.CoreState` this class builds
on).

This module keeps ONLY the Textual-bound part: widget getters, widget-
and timer-typed bookkeeping and the action-layer protocol stubs whose
signatures carry Textual/widget types. Everything UI-neutral (the run
registries, settings, the pipeline bookkeeping, the per-role model
resolution) lives in :mod:`drcode.core.state`; the pipeline reaches the
UI through the ``host`` seam instead of this class.

There is intentionally no runtime value in the stubs —
``DrCodeApp.__init__`` still owns the actual assignment — so behaviour
is unchanged (reading an attribute before ``__init__`` still raises
``AttributeError`` exactly as before).
"""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Any

from textual.app import App
from textual.timer import Timer
from textual.widget import Widget
from textual.widgets import ListView, Static

from ..core.state import CoreState
from ..models import Task, TaskEvent
from ..providers import AgentRole
from .attachments import StagedImage
from .blocks import AssistantBlock, ChatLog, ReasoningBlock, ToolCallBlock
from .github_dialog import GitHubSetup
from .header import ModelStatusHeader
from .inputs import ChatInput, NewTaskInput
from .setup_dialog import ModelSetup
from .sidebar import Sidebar, TaskItem
from .todo_panel import TodoPanel

if TYPE_CHECKING:
    from .goal_screen import GoalCaptureResult

# A live-tail ledger entry (see chat_view._write_chat's `note`): (role,
# text, block). `block` is set only for streamed ReasoningBlock/
# AssistantBlock mounts — their final text lives in the widget's `_content`
# (still partial at mount time); every other entry is compared by the exact
# `text` written.
LiveTailEntry = tuple[str, str, ReasoningBlock | AssistantBlock | None]


def update_static_if_changed(widget: Static, markup: str) -> bool:
    """Update a :class:`~textual.widgets.Static` only when its content changes.

    The 1 s pollers re-render the status lines every tick; an update with
    identical content is NOT free: ``Static.update`` re-visualizes the
    markup and refreshes the widget with ``layout=True``, and a layout
    pass re-measures every auto-height block in the DOM — over a heavy
    chat history (hundreds of blocks, megabyte transcripts) that is a
    full rich re-render of the screen once per poll tick, forever. The
    pollers call this instead, so an idle UI stays clean and the event
    loop goes back to sleep.

    Returns True when the widget was actually updated.
    """
    if widget.content == markup:
        return False
    widget.update(markup)
    return True


class DrCodeState(CoreState, App[None]):
    # -- UI-typed protocol stubs (implemented in the layers below) ----------

    @property
    def header_conn_info(self) -> Static: ...

    @property
    def header_session_info(self) -> Static: ...

    @staticmethod
    def _fmt_tokens(n: int) -> str: ...

    def _header_usage_text(self) -> str: ...

    def _render_header_tall(self) -> None: ...

    def on_model_status_header_tall_toggled(
        self, event: ModelStatusHeader.TallToggled
    ) -> None: ...

    @staticmethod
    def _fmt_age(seconds: int) -> str: ...

    def _ctx_counter(self, task: Task) -> tuple[str, str, str] | None: ...

    @staticmethod
    def _fmt_ctx_tokens(n: int) -> str: ...

    def action_show_ctx_dialog(self) -> None: ...

    # -- service events (implemented in ChatTimelineLayer) --------------------

    def _show_event(self, task: Task, text: str, *, kind: str = "system") -> None: ...

    # -- MCP server (implemented in DrCodeApp, see drcode.mcp) ----------------

    def _sync_mcp_server(self) -> None: ...

    # -- clipboard (implemented in DrCodeApp) ---------------------------------

    def _copy_with_fallback(self, text: str) -> None: ...

    def _show_copy_toast(self, text: str) -> None: ...

    # -- image attachments (implemented in TaskFormLayer, see
    #    drcode.tui.attachments) --------------------------------------------

    # Staged image attachments (bytes in memory until submit), assigned in
    # DrCodeApp.__init__ — see the module docstring: the layers can only see
    # them through these class-level annotations.
    _chat_attachments: list[StagedImage]
    _form_attachments: list[StagedImage]

    def stage_attachment(self, staged: StagedImage) -> None: ...

    def attach_clipboard_image(self) -> None: ...

    def attach_file_dialog(self) -> None: ...

    def _render_attachment_chips(self) -> None: ...

    def _drop_staged_attachments(
        self, target: str, *, notify: bool = False
    ) -> None: ...

    def _model_setup_done(self, setup: ModelSetup | None) -> None: ...

    # -- package drift guard (implemented in DrCodeApp, see package_watch) ----

    def package_drift_guard(self) -> bool: ...

    # -- model selection actions (implemented in ActionsLayer) ----------------

    def action_open_model_catalog(self) -> None: ...

    def action_change_coding_model(self) -> None: ...

    def action_change_research_model(self) -> None: ...

    def action_change_tester_model(self) -> None: ...

    def action_change_compaction_model(self) -> None: ...

    def action_change_resolver_model(self) -> None: ...

    def _maybe_offer_agents_md(self) -> None: ...

    def _agents_md_answered(self, create: bool | None) -> None: ...

    @property
    def new_task_input(self) -> NewTaskInput: ...

    def action_new_task(self) -> None: ...

    def action_open_draft(self, task_id: str | None = None) -> None: ...

    # -- goals (implemented in tui.actions_goals.GoalsActionsLayer) ----------

    def action_open_goals(self, goal_id: str | None = None) -> None: ...

    # -- principles (implemented in tui.actions_principles) ------------------

    def action_open_principles(self, principle_id: str | None = None) -> None: ...

    def open_new_goal_dialog(
        self,
        *,
        parent_id: str | None = None,
        parent_label: str | None = None,
        link_task_id: str | None = None,
    ) -> None: ...

    def action_new_goal(self) -> None: ...

    def _goal_captured(self, result: GoalCaptureResult | None) -> None: ...

    def create_goal_from_capture(
        self,
        result: GoalCaptureResult,
        *,
        parent_id: str | None = None,
        link_task_id: str | None = None,
    ) -> Any: ...

    def link_viewed_goal(self, goal_id: str) -> None: ...

    def action_unlink_viewed_goal(self) -> None: ...

    def action_assign_goal(self) -> None: ...

    def _goal_assigned(self, goal_id: str | None) -> None: ...

    def start_goal_research(self, goal_id: str) -> None: ...

    def start_goal_task(self, goal_id: str) -> None: ...

    def _new_task_chrome(self) -> None: ...

    def action_edit_task(self) -> None: ...

    def _leave_new_task_mode(self) -> None: ...

    def cancel_new_task(self) -> None: ...

    def toggle_new_task_kind(self) -> None: ...

    def _update_kind_label(self) -> None: ...

    def _update_kind_descriptions(self) -> None: ...

    def submit_new_task(self) -> None: ...

    def action_submit_new_task_hold(self) -> None: ...

    def action_save_task_edit_hold(self) -> None: ...

    def action_submit_new_task_draft(self) -> None: ...

    def action_save_task_edit_draft(self) -> None: ...

    def _submit_new_form(self, *, hold: bool, draft: bool = False) -> None: ...

    def _finish_task_edit(self, *, queue: bool) -> None: ...

    def _save_task_edit_as_draft(self) -> None: ...

    def action_done_task(self) -> None: ...

    def action_cancel_task(self) -> None: ...

    def action_abort_run(self) -> None: ...

    def action_nudge_run(self) -> None: ...

    def action_cycle_task_kind(self) -> None: ...

    def action_move_task_up(self) -> None: ...

    def action_move_task_down(self) -> None: ...

    def _move_viewed_task(self, *, up: bool) -> None: ...

    def _can_edit_dependencies(self, task: Task | None) -> bool: ...

    def action_add_dependency(self, dep_id: str) -> None: ...

    def action_remove_dependency(self, dep_id: str) -> None: ...

    def action_remove_viewed_dependency(self, dep_id: str) -> None: ...

    def _dependency_removal_confirmed(
        self, task_id: str, dep_id: str, confirmed: bool | None
    ) -> None: ...

    def _drop_dependency(self, task_id: str, dep_id: str) -> None: ...

    def action_pick_dependency(self) -> None: ...

    def _dependency_picked(self, dep_id: str | None) -> None: ...

    def action_hold_task(self) -> None: ...

    def action_resume_task(self) -> None: ...

    def action_delete_task(self) -> None: ...

    def action_focus_sidebar(self) -> None: ...

    def action_focus_input(self) -> None: ...

    def action_search_tasks(self) -> None: ...

    def action_settings(self) -> None: ...

    def workflow_info_lines(self) -> list[str]: ...

    def action_change_github(self) -> None: ...

    def _github_settings_done(self, setup: GitHubSetup | None) -> None: ...

    def _poll_github_sync(self) -> None: ...

    def action_update_agents_md(self) -> None: ...

    def _create_agents_task(self) -> None: ...

    def action_change_theme(self) -> None: ...

    def on_list_view_selected(self, event: ListView.Selected) -> None: ...

    def submit_chat_input(self) -> None: ...

    def _submit_user_text(self, task: Task, text: str) -> None: ...

    def action_pick_option(self, question: int, option: int | None = None) -> None: ...

    def _render_chat_hint(self) -> None: ...

    # -- UI-layer protocol stubs with no core pipeline involvement ----------
    def _git_branch(self) -> str | None: ...

    def _display_dir(self) -> str: ...

    def refresh_project_info(self) -> None: ...

    def action_switch_branch(self) -> None: ...

    def refresh_connection(self) -> None: ...

    def _sidebar_fingerprint(self) -> tuple: ...

    def _poll_sidebar(self) -> None: ...

    def _poll_git_branch(self) -> None: ...

    def _sidebar_sections(self) -> list[tuple[str, list[Task]]]: ...

    def _sidebar_top_task(self, *, skip_drafts: bool = False) -> Task | None: ...

    def _sync_sidebar_cursor(self, task_id: str | None) -> None: ...

    def _refocus_sidebar_task(self, task_id: str) -> None: ...

    def toggle_sidebar_section(self, section: str) -> None: ...

    def action_toggle_todo_panel(self) -> None: ...

    def _ensure_unmerged_tracking(self) -> None: ...

    async def _poll_git_indicator(self) -> None: ...

    def _header_conn_text(self) -> str: ...

    def _header_stats_text(self) -> str: ...

    def _header_github_text(self) -> str: ...

    def role_model_label(self, role: AgentRole) -> str: ...

    def action_copy_task_id(self, task_id: str) -> None: ...

    def action_copy_task_branch(self, branch: str) -> None: ...

    # -- UI-typed annotations (assigned in DrCodeApp.__init__) ---------------

    # Armed-ESC window-expiry timer (the arm/ disarm state machine itself
    # is UI-neutral and lives in core.state).
    _esc_disarm_timer: Timer | None

    # Last observed `.git/HEAD` branch (see SidebarLayer._poll_git_branch).
    _git_branch_snapshot: str | None

    # -- copy toast ---------------------------------------------------------
    _copy_toast_timer: Timer | None

    # -- live stream / tool-call registry (Textual widgets) ------------------
    _active_tools: dict[tuple[str, str, int], dict[str, tuple[str, str, ToolCallBlock]]]

    # -- chat batch drain (mounted widgets) ---------------------------------
    _chat_batch: list[Widget]
    # Live-tail ledger (see LiveTailEntry above).
    _live_tail: list[LiveTailEntry]

    # -- sidebar (mounted rows) ---------------------------------------------
    # Mounted sidebar rows by key ("header", section) / ("task", id) —
    # reused by the incremental refresh instead of a full rebuild.
    _sidebar_items: dict[tuple[str, str], TaskItem]

    # -- widget getters (defined in the DrCodeApp skeleton) -----------------
    @property
    def chat_log(self) -> ChatLog:
        return self.query_one("#chat-log", ChatLog)

    @property
    def chat_input(self) -> ChatInput: ...

    @property
    def sidebar(self) -> Sidebar: ...

    @property
    def todo_panel(self) -> TodoPanel: ...

    @property
    def project_info(self) -> Static: ...

    @property
    def model_status(self) -> Static: ...

    @property
    def activity_status(self) -> Static: ...

    # -- event formatting helper (typed for the UI renderer) ----------------
    @staticmethod
    def _format_event(event: TaskEvent) -> str: ...

    def _render_task_history(
        self, task: Task, task_id: str
    ) -> list[tuple[datetime, int, str, str]]: ...

    def _reattach_tool_spinner(
        self, block: ToolCallBlock, call_text: str, task_id: str
    ) -> None: ...

    def _write_history_line(
        self, role: str, text: str, at: datetime | None = None
    ) -> Widget | None: ...

    def _flush_chat_batch(self) -> None: ...

    def _drain_chat_batch(self) -> None: ...

    def _poll_chat_drain(self) -> None: ...
