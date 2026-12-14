"""Task-form actions layer — the new-task / edit-task editor.

Everything the new-task form does: entering and leaving the form, the
kind (feature/bug/research) cycling with its label and descriptions, the
"Depends on" field, submitting a fresh task or saving an edited held one.
Also the first-start model-setup result handling and the AGENTS.md
startup offer (both create/queue tasks through the same form machinery).

Split out of :mod:`drcode.tui.actions` — see the composition in
``ActionsLayer``.
"""

from __future__ import annotations

from typing import ClassVar

from textual.containers import Vertical
from textual.widgets import Static

from ..config import save_user_non_provider_settings
from ..models import TaskKind, TaskStatus
from ..prompts import load_init_repo_prompt
from ..providers import (
    AgentRole,
    ModelRef,
    Provider,
    UserModelsStore,
    set_project_custom_model,
)
from ..settings import ProjectSettingsStore
from ..task_manager import validate_dependencies
from ._markup_safe import literal
from .actions_models import custom_entry_from_setup
from .agents_dialog import AgentsMdDialog
from .attach_dialog import AttachPathScreen
from .attachments import (
    MAX_IMAGE_BYTES,
    MAX_STAGED_IMAGES,
    StagedImage,
    load_staged_file,
    read_clipboard_image,
    read_clipboard_text,
    render_chip_line,
    save_staged,
)
from .inputs import DepsInput, NewTaskInput
from .setup_dialog import ModelSetup
from .setup_wizard import FirstSetupResult
from .state import DrCodeState


class TaskFormLayer(DrCodeState):
    def _first_setup_done(self, result: FirstSetupResult | None) -> None:
        """Result of the first-start setup wizard.

        None — the user skipped it (ESC): keep running without a model
        unless the project's own selection already resolves (a git-cloned
        project with self-contained custom models keeps working — the
        wizard never touched it). A result is persisted at the USER level
        ONLY: the provider + models + per-role defaults go into the user
        catalog (~/.config/drcode/models.json), the global limits into
        the USER drcode.json, and — when the project had none — a fresh
        .drcode/settings.json. The project's drcode.json is never
        written: its old provider references now fall back to the new
        user defaults until switched in the project settings.
        """
        if result is None:
            if self.resolved_config(AgentRole.CODING).is_ready:
                self._arm_pipeline_start()
            return
        try:
            store = UserModelsStore()
            catalog = store.load()
            catalog.providers.append(
                Provider(
                    name=result.provider_name,
                    base_url=result.base_url,
                    api_key=result.api_key,
                    health_check_url=result.health_check_url,
                    max_parallel_requests=result.max_parallel_requests,
                    models=list(result.models),
                )
            )
            for role, ref in result.defaults.items():
                catalog.set_default(
                    role,
                    ModelRef(provider=result.provider_name, model=ref.model),
                )
            store.save(catalog)
        except (OSError, ValueError) as e:
            self.notify(
                f"Could not write the user model catalog: {e}",
                title="Model setup",
                severity="error",
                timeout=8,
            )
            return
        if result.limits:
            try:
                save_user_non_provider_settings(result.limits)
            except OSError as e:
                self.notify(
                    f"Could not write the user drcode.json: {e}",
                    title="Model setup",
                    severity="error",
                    timeout=8,
                )
        if result.project_settings is not None:
            try:
                ProjectSettingsStore(self.project_root).save(result.project_settings)
            except OSError as e:
                self.notify(
                    f"Could not write .drcode/settings.json: {e}",
                    title="Model setup",
                    severity="error",
                    timeout=8,
                )
        self.notify(
            "Model setup saved at the user level (~/.config/drcode) — "
            "the project's drcode.json was not modified",
            title="Model setup",
            timeout=5,
        )
        # The user-level defaults changed: per-role resolutions are stale.
        self.invalidate_resolved_configs()
        self.refresh_connection()
        self.refresh_status()
        self._arm_pipeline_start()

    def _arm_pipeline_start(self) -> None:
        """The pipeline may start now. If the archive is still loading
        (deferred startup load), _finish_startup runs the first
        _advance() and the AGENTS.md offer once the tasks are in —
        promoting into an empty task dict here would strand the queue
        until an unrelated event fires _advance() again."""
        self._start_pipeline_after_load = True
        if self._startup_finished:
            self._advance()
            self._maybe_offer_agents_md()

    def _model_setup_done(self, setup: ModelSetup | None) -> None:
        """Result of the first-start setup dialog.

        None — the user skipped it (ESC): keep running without a model.
        ModelSetup — the connection was probed successfully: it is saved
        as a CUSTOM model for each of the coding / tester / compaction
        roles (independent copies in .drcode/drcode.json — each editable
        separately later) and applied to the live config. The research
        role is deliberately left unpinned: it inherits the coding model
        via the `resolve_effective` fallback, so improving the coding
        model later also improves research until a dedicated research
        model is picked.
        """
        if setup is None:
            return
        # Apply to the flat config as well: it is the live container the
        # env layer writes into (the project slots resolve on top of it).
        self.config.model = setup.model
        # The flat connection changed: per-role resolutions are stale.
        self.invalidate_resolved_configs()
        self.config.base_url = setup.base_url
        self.config.api_key = setup.api_key
        self.config.health_check_url = setup.health_check_url
        if setup.max_context_tokens is not None:
            self.config.max_context_tokens = setup.max_context_tokens
        if setup.max_tokens is not None:
            self.config.max_tokens = setup.max_tokens
        entry = custom_entry_from_setup(setup)
        try:
            for role in AgentRole:
                if role in (
                    AgentRole.RESEARCH,
                    AgentRole.RESOLVER,
                    AgentRole.SUBAGENT,
                ):
                    # Unpinned on purpose: research and the merge-conflict
                    # resolver fall back to the coding model (see
                    # providers.resolve_effective); the subagent slot
                    # inherits the PARENT run's role model (see
                    # providers.resolve_subagent).
                    continue
                set_project_custom_model(self.project_root, role, entry)
        except OSError as e:
            self.notify(
                f"Could not write drcode.json: {e}",
                title="Model setup",
                severity="error",
                timeout=8,
            )
        else:
            self.notify(
                "Custom model saved for coding, tester and compaction "
                "(research and the conflict resolver follow the coding model)",
                title="Model setup",
                timeout=4,
            )
        self.refresh_connection()
        self.refresh_status()
        self._arm_pipeline_start()

    def _maybe_offer_agents_md(self) -> None:
        """Startup offer: model configured, project root has no AGENTS.md.

        Asks the user once per session; on agreement creates the same
        pre-filled research task as the Settings palette's
        "Update/create AGENTS.md" entry. Skipped silently when the model
        is not configured (the pipeline is idle anyway), when AGENTS.md
        already exists, or when such a research task is already in the
        backlog.
        """
        if not self.resolved_config(AgentRole.CODING).is_ready:
            return
        if (self.project_root / "AGENTS.md").exists():
            return
        if any(
            t.kind is TaskKind.RESEARCH and "AGENTS.md" in t.title
            for t in self.manager.tasks.values()
        ):
            return
        self.push_screen(AgentsMdDialog(), self._agents_md_answered)

    def _agents_md_answered(self, create: bool | None) -> None:
        # Textual's dismissal type includes None (ESC without a result);
        # the dialog always answers with True/False, treat None as "no".
        if create:
            self._create_agents_task()

    # -- widgets helpers ------------------------------------------------------

    @property
    def new_task_input(self) -> NewTaskInput:
        return self.query_one("#nt-input", NewTaskInput)

    def _clear_stream_label(self) -> None:
        """Legacy hook of the removed streaming-preview widget.

        The preview was replaced by in-place assistant blocks; nothing to
        clear — kept as a no-op so abort/new-task paths stay simple.
        """

    def _drop_stream_preview(self, task_id: str, generation: int) -> None:
        """Clear the streaming preview after an agent run ends, but only if
        no newer run of the SAME task has (already) taken over the label."""
        if self._agent_generations.get(task_id) == generation:
            self._clear_stream_label()

    def action_new_task(self) -> None:
        # Every entry into the new-task screen starts from a clean editor.
        if not self._new_task_mode:
            # Entering the form is a context change: a dictation started
            # in the chat input must not outlive it.
            self.voice_input.cancel(silent=True)
        self._editing_task_id = None
        self.new_task_input.clear()
        self._clear_deps_field()
        # A fresh form starts without staged images (a leftover from an
        # earlier composition would silently ride the new task's first
        # message).
        self._drop_staged_attachments("form")
        # A fresh form has no preset goal (the GoalScreen's T sets it
        # AFTER entering the form).
        self._new_task_goal_id = None
        self.query_one("#nt-goal", Static).update("")
        # Every fresh creation starts on research (the first entry of
        # _KIND_CYCLE): the selection never carries over from the previous
        # task — edits/drafts still set their own kind below.
        self.new_task_kind = TaskKind.RESEARCH
        self._new_task_mode = True
        # The form is not tied to any task: drop the viewed highlight so the
        # sidebar doesn't single out a task while the user composes a new one.
        self._new_task_prev_id = self.viewed_id
        self.viewed_id = None
        self.refresh_sidebar()
        # The streaming preview belongs to the chat view, not the form: a
        # run in progress must not leak its orange text over the form.
        self._clear_stream_label()
        self.chat_log.add_class("hidden")
        self.chat_input.add_class("hidden")
        self.query_one("#new-task", Vertical).remove_class("hidden")
        self._new_task_chrome()
        self._update_kind_label()
        self.refresh_task_status()
        self.refresh_todo_panel()
        self.new_task_input.focus()
        # After the focus move (the cursor may only be kept while the
        # sidebar itself is focused): drop the ListView cursor that was
        # parked on the previously viewed row — with viewed_id cleared it
        # would light that row in the cursor colour while composing.
        self._sync_sidebar_cursor(None)

    # Goal capture lives in tui.actions_goals (GoalsActionsLayer): the
    # plain Ctrl+Y dialog grew a parent preset and a task-link context
    # shared with the GoalScreen.

    # -- editing a held task ---------------------------------------------------

    def _render_chat_hint(self) -> None:
        """Dim key-hint line under the chat editor (#chat-hint): Send and
        Voice live here instead of the footer — a key with a permanent
        affordance next to its field does not take a footer slot. The
        voice part appears only while dictation is configured (everything
        empty = voice off, see voice_dictation_configured)."""
        text = "enter — send · shift+enter — newline · ctrl+v — image · ctrl+j — file"
        if self.voice_dictation_configured:
            text += " · ctrl+b — voice"
        self.query_one("#chat-hint", Static).update(text)

    # -- image attachments (chat editor + new-task form) -----------------------
    #
    # The staging target is chosen by mode (`_new_task_mode`): the form's
    # bucket rides manager.create's first message, the chat editor's bucket
    # manager.send (both take ImageAttachment references — the bytes are
    # written to the task's attachment directory on submit, see
    # _submit_user_text / _submit_new_form and the FR #407e1959 contract).

    def _attachment_bucket(self) -> list[StagedImage]:
        return self._form_attachments if self._new_task_mode else self._chat_attachments

    def stage_attachment(self, staged: StagedImage) -> None:
        """Stage an image for the next send (paste path / clipboard / file
        dialog all land here). Duplicate bytes are ignored — a screenshot
        pasted twice must not attach twice."""
        if len(staged.data) > MAX_IMAGE_BYTES:
            self.notify(
                "Image is too large — the limit is "
                f"{MAX_IMAGE_BYTES // (1024 * 1024)} MB",
                title="Attach image",
                severity="error",
                timeout=6,
            )
            return
        bucket = self._attachment_bucket()
        if any(s.data == staged.data for s in bucket):
            self.notify(
                "This image is already attached", title="Attach image", timeout=4
            )
            return
        if len(bucket) >= MAX_STAGED_IMAGES:
            self.notify(
                f"At most {MAX_STAGED_IMAGES} images per message",
                title="Attach image",
                severity="error",
                timeout=6,
            )
            return
        bucket.append(staged)
        self._render_attachment_chips()

    def _render_attachment_chips(self) -> None:
        """The `[image/png]` chip lines under both editors (hidden when the
        bucket is empty)."""
        chat = self.query_one("#chat-attachments", Static)
        form = self.query_one("#nt-attachments", Static)
        chat.update(render_chip_line(self._chat_attachments))
        chat.set_class(not self._chat_attachments, "hidden")
        form.update(render_chip_line(self._form_attachments))
        form.set_class(not self._form_attachments, "hidden")

    def _drop_staged_attachments(self, target: str, *, notify: bool = False) -> None:
        """Discard a bucket's staged images (form close / edit mode —
        attachments are only supported on fresh creations). The target is
        explicit: the form lifecycle flips `_new_task_mode` before cleanup
        runs, so a mode-derived bucket would pick the wrong one."""
        bucket = self._form_attachments if target == "form" else self._chat_attachments
        if bucket:
            bucket.clear()
            self._render_attachment_chips()
            if notify:
                self.notify(
                    "Attachments are supported on new tasks only — "
                    "staged images dropped",
                    title="Attach image",
                    timeout=6,
                )

    def attach_clipboard_image(self) -> None:
        """ctrl+v in an editor: stage the clipboard IMAGE — the primary
        screenshot scenario. No image on the clipboard → the key keeps its
        normal paste semantics and inserts the clipboard text (the stock
        TextArea ctrl+v binding is shadowed by ours); nothing readable →
        a toast."""
        staged = read_clipboard_image()
        if staged is not None:
            self.stage_attachment(staged)
            return
        widget = self.new_task_input if self._new_task_mode else self.chat_input
        text = read_clipboard_text()
        if text and not widget.read_only:
            widget.insert(text)
            return
        self.notify("The clipboard holds no image", title="Attach image", timeout=5)

    def attach_file_dialog(self) -> None:
        """ctrl+j in an editor: pick an image file by path (ctrl+f stays
        the app-level "Find task")."""
        self.push_screen(AttachPathScreen(), self._on_attach_path)

    def _on_attach_path(self, path: str | None) -> None:
        if not path:
            return
        try:
            staged = load_staged_file(path)
        except ValueError as e:
            self.notify(str(e), title="Attach file", severity="error", timeout=6)
            return
        self.stage_attachment(staged)

    def _new_task_chrome(self) -> None:
        """Note + hint line of the new-task form, per mode: fresh creation,
        editing a held task or finishing an agent-created draft (the same
        editor, different wording)."""
        # The chat hint belongs to the (hidden) chat editor below — it must
        # not float above the form.
        self.query_one("#chat-hint", Static).add_class("hidden")
        note = self.query_one("#nt-note", Static)
        hint = self.query_one("#nt-hint", Static)
        # Push-to-talk is bound in the form's editor too; advertised only
        # while it can actually record (see _render_chat_hint).
        voice = "   ctrl+b — voice" if self.voice_dictation_configured else ""
        editing = (
            self.manager.tasks.get(self._editing_task_id)
            if self._editing_task_id
            else None
        )
        if editing is not None and editing.status is TaskStatus.DRAFT:
            note.update(
                "Finishing an agent-created draft — its text is loaded below; "
                "send it into the queue, park it on hold or save the edits "
                "back as a draft. Esc discards the edits without saving — "
                "the draft keeps its previous text."
            )
            hint.update(
                "tab — switch type   ctrl+g — depends on   "
                "ctrl+enter — finish & queue   ctrl+h — finish on hold   "
                "ctrl+d — save as draft   "
                "esc — discard edits, keep draft" + voice
            )
        elif self._editing_task_id is not None:
            note.update(
                "Editing a held task — its original text and queued comments "
                "are merged below; save it back on hold or into the queue."
            )
            hint.update(
                "tab — switch type   ctrl+g — depends on   "
                "ctrl+enter — save & queue   ctrl+h — save on hold   esc — cancel"
                + voice
            )
        else:
            note.update(
                "This is not a live chat with the agent — "
                "you are composing a task to be executed later."
            )
            hint.update(
                "tab — switch type   ctrl+g — depends on   ctrl+l — goal   "
                "ctrl+enter — create   ctrl+h — create on hold   "
                "ctrl+d — create as draft   esc — cancel" + voice
            )

    def action_edit_task(self) -> None:
        """Edit the condition of the viewed held task: the original text and
        every additional comment still queued in pending_input are merged
        into the new-task editor. On save the merged text replaces them (the
        separate comments are gone), the type can be changed like on
        creation, and the task either stays on hold or re-enters the queue."""
        task = self.viewed
        if task is None or task.status is not TaskStatus.HOLD:
            return
        # Opening the editor is a context change: drop any dictation
        # started in the chat input (the editor reuses the new-task form).
        self.voice_input.cancel(silent=True)
        self._editing_task_id = task.id
        self.new_task_input.load_text(self.manager.editable_condition(task.id))
        self._load_deps_field(task.depends_on)
        # Editing rewrites the condition: staged images from a previous
        # composition have nowhere to go (attachments only ride a fresh
        # creation) — dropped with a note on submit, cleared here.
        self._drop_staged_attachments("form")
        # The edit path never re-links the task: show its current goal as
        # read-only info (the Link/Unlink palette commands own the link).
        self._new_task_goal_id = None
        goal_label = self.query_one("#nt-goal", Static)
        if task.goal_id and task.goal_id in self.manager.goals:
            goal = self.manager.goals.get(task.goal_id)
            goal_label.update(
                f"goal: [magenta]◆[/] {literal(goal.title_display)} (kept)"
            )
        else:
            goal_label.update("")
        self.new_task_kind = task.kind
        self._new_task_mode = True
        self._new_task_prev_id = self.viewed_id
        self.viewed_id = None
        self.refresh_sidebar()
        self._clear_stream_label()
        self.chat_log.add_class("hidden")
        self.chat_input.add_class("hidden")
        self.query_one("#new-task", Vertical).remove_class("hidden")
        self._new_task_chrome()
        self._update_kind_label()
        self.refresh_task_status()
        self.refresh_todo_panel()
        self.new_task_input.focus()
        # See action_new_task: drop the cursor parked on the edited task's
        # row — nothing is viewed while the editor is open.
        self._sync_sidebar_cursor(None)

    def action_open_draft(self, task_id: str | None = None) -> None:
        """Open an agent-created DRAFT task in the new-task editor (the
        same form action_edit_task reuses) instead of the chat view: a
        draft has no conversation yet — the user is meant to finish its
        composition here. On save the draft enters the queue (Ctrl+Enter)
        or is parked on hold (Ctrl+H); ESC leaves it a draft.

        Called by view_task's draft redirect (sidebar clicks, mentions,
        the startup view pick) and the Ctrl+E binding."""
        task = self.manager.tasks.get(task_id) if task_id else self.viewed
        if task is None or task.status is not TaskStatus.DRAFT:
            return
        # Opening the editor is a context change: drop any dictation
        # started in the chat input (the editor reuses the new-task form).
        self.voice_input.cancel(silent=True)
        self._editing_task_id = task.id
        self.new_task_input.load_text(self.manager.editable_condition(task.id))
        self._load_deps_field(task.depends_on)
        # See action_edit_task: the draft-edit path never carries staged
        # images either.
        self._drop_staged_attachments("form")
        # The draft path never re-links the task: show its current goal as
        # read-only info (the Link/Unlink palette commands own the link).
        self._new_task_goal_id = None
        goal_label = self.query_one("#nt-goal", Static)
        if task.goal_id and task.goal_id in self.manager.goals:
            goal = self.manager.goals.get(task.goal_id)
            goal_label.update(
                f"goal: [magenta]◆[/] {literal(goal.title_display)} (kept)"
            )
        else:
            goal_label.update("")
        self.new_task_kind = task.kind
        self._new_task_mode = True
        self._new_task_prev_id = self.viewed_id
        self.viewed_id = None
        self.refresh_sidebar()
        self._clear_stream_label()
        self.chat_log.add_class("hidden")
        self.chat_input.add_class("hidden")
        self.query_one("#new-task", Vertical).remove_class("hidden")
        self._new_task_chrome()
        self._update_kind_label()
        self.refresh_task_status()
        self.refresh_todo_panel()
        self.new_task_input.focus()
        # See action_new_task: drop the cursor parked on the draft's row —
        # nothing is viewed while the editor is open.
        self._sync_sidebar_cursor(None)

    def _leave_new_task_mode(self) -> None:
        # Leaving the form (cancel, submit, sidebar click) is a context
        # change: a dictation started in the form's editors is discarded.
        self.voice_input.cancel(silent=True)
        self._new_task_mode = False
        self.query_one("#new-task", Vertical).add_class("hidden")
        self.chat_log.remove_class("hidden")
        # The chat editor is back — restore its hint line.
        self.query_one("#chat-hint", Static).remove_class("hidden")
        # The preset goal link (the GoalScreen's T) belongs to the form
        # session: consumed by the submit, dropped by a cancel.
        self._new_task_goal_id = None
        self.query_one("#nt-goal", Static).update("")
        # Same session rule for staged images: consumed by the create, or
        # gone when the form closes without one.
        self._drop_staged_attachments("form")
        # Content may be stale (a run streamed while the form was open, or
        # finished in the background): don't resurrect it.
        self._clear_stream_label()
        self.chat_input.remove_class("hidden")
        self.refresh_task_status()
        self.refresh_todo_panel()

    def cancel_new_task(self) -> None:
        self._editing_task_id = None
        self._leave_new_task_mode()
        # The chat log still shows the task that was open before the form:
        # restore its view so the status bar matches the visible content
        # (action_new_task() cleared viewed_id, leaving the bar empty).
        if self.viewed_id is None:
            prev = self._new_task_prev_id
            task = self.manager.tasks.get(prev) if prev else None
            if task is not None and task.status is TaskStatus.DRAFT:
                # A draft re-opens its editor (view_task's redirect) — ESC
                # would trap the user in the form forever. Never restore
                # to a draft; prefer a non-draft task or an empty pane.
                task = None
            if task is None:
                task = self._sidebar_top_task(skip_drafts=True)
            if task is not None:
                self.view_task(task.id)
            else:
                self._sync_sidebar_cursor(None)
        self.chat_input.focus()

    # Tab cycles the new-task type through all three kinds (research first —
    # every fresh form also opens on it, see action_new_task).
    _KIND_CYCLE: ClassVar = (TaskKind.RESEARCH, TaskKind.FEATURE, TaskKind.BUG)

    # One-line summary per kind, shown at the bottom of the new-task form;
    # the currently selected kind is highlighted (markup colors mirror the
    # #nt-kind-label classes above).
    _KIND_DESCRIPTIONS: ClassVar[dict[TaskKind, str]] = {
        TaskKind.BUG: "fix broken functionality with minimal, targeted changes",
        TaskKind.FEATURE: "build new functionality and refactor the codebase",
        TaskKind.RESEARCH: (
            "explore the project, answer questions and file follow-up tasks"
        ),
    }
    _KIND_COLOR: ClassVar[dict[TaskKind, str]] = {
        TaskKind.BUG: "red",
        TaskKind.FEATURE: "green",
        TaskKind.RESEARCH: "yellow",
    }

    def toggle_new_task_kind(self) -> None:
        idx = self._KIND_CYCLE.index(self.new_task_kind)
        self.new_task_kind = self._KIND_CYCLE[(idx + 1) % len(self._KIND_CYCLE)]
        self._update_kind_label()

    def _update_kind_label(self) -> None:
        label = self.query_one("#nt-kind-label", Static)
        label.remove_class("kind-feature", "kind-bug", "kind-research")
        if self.new_task_kind is TaskKind.BUG:
            label.update("type: bug")
            label.add_class("kind-bug")
        elif self.new_task_kind is TaskKind.RESEARCH:
            label.update("type: research")
            label.add_class("kind-research")
        else:
            label.update("type: feature")
            label.add_class("kind-feature")
        self._update_kind_descriptions()

    def _update_kind_descriptions(self) -> None:
        lines = []
        for kind in self._KIND_CYCLE:
            active = kind is self.new_task_kind
            name = kind.value.ljust(8)
            if active:
                name = f"[{self._KIND_COLOR[kind]}][b]{name}[/][/]"
            marker = "▸" if active else " "
            lines.append(f"{marker} {name} — {self._KIND_DESCRIPTIONS[kind]}")
        self.query_one("#nt-kinds", Static).update("\n".join(lines))

    def submit_new_task(self) -> None:
        """Ctrl+Enter in the form: create a task (or save the edited held
        one) and put it into the queue."""
        self._submit_new_form(hold=False)

    # -- the "Depends on" field of the new-task form ---------------------------

    def _clear_deps_field(self) -> None:
        self.query_one("#nt-deps", DepsInput).value = ""
        self.query_one("#nt-deps-note", Static).update("")

    def _load_deps_field(self, deps: list[str]) -> None:
        self.query_one("#nt-deps", DepsInput).value = ", ".join(deps)
        self.query_one("#nt-deps-note", Static).update("")

    def _deps_from_form(self) -> list[str] | None:
        """Parse + validate the form's Depends-on field.

        Returns the cleaned id list, or None on a violation — the error is
        shown in the form (#nt-deps-note) so the user can fix it without
        losing the composed text. Validation mirrors
        TaskManager.set_dependencies (existence, no self-reference, no
        cycles); for a fresh creation the task id is still unknown (None —
        self-reference and cycles are impossible then)."""
        raw = self.query_one("#nt-deps", DepsInput).value
        deps = [part for part in raw.replace(",", " ").split()]
        if not deps:
            self.query_one("#nt-deps-note", Static).update("")
            return []
        try:
            cleaned = validate_dependencies(
                self.manager.tasks, self._editing_task_id, deps
            )
        except ValueError as e:
            self.query_one("#nt-deps-note", Static).update(literal(str(e)))
            return None
        self.query_one("#nt-deps-note", Static).update("")
        return cleaned

    def action_submit_new_task_hold(self) -> None:
        """Ctrl+H in the form: create the task directly on hold — or, while
        editing a held task, save it back on hold (still out of the
        pipeline). Same behaviour as save_task_edit_hold; the two actions
        exist so the footer can label the key per mode."""
        self._submit_new_form(hold=True)

    def action_save_task_edit_hold(self) -> None:
        """Ctrl+H while editing a held task: save it back on hold."""
        self._submit_new_form(hold=True)

    def action_submit_new_task_draft(self) -> None:
        """Ctrl+D in the form: create the task as a DRAFT — parked in the
        sidebar's DRAFTS block, never picked up by the pipeline until the
        user opens it (Ctrl+E) and finishes it. While editing an
        agent-created draft the same key saves the edits back into the
        draft: the condition and dependencies are rewritten and the form
        closes, the task stays a DRAFT (see _save_task_edit_as_draft).
        A held task cannot become a draft — the app's check_action keeps
        the key disabled while editing one."""
        self._submit_new_form(hold=False, draft=True)

    def action_save_task_edit_draft(self) -> None:
        """Ctrl+D while editing an agent-created draft: save the edits
        back into the same draft (it stays parked in the DRAFTS block)."""
        self._submit_new_form(hold=False, draft=True)

    def _submit_new_form(self, *, hold: bool, draft: bool = False) -> None:
        if self._editing_task_id is not None:
            # Attachments are a fresh-creation feature: an edit rewrites
            # the condition text and has no first message to ride.
            self._drop_staged_attachments("form", notify=True)
            if draft:
                self._save_task_edit_as_draft()
            else:
                self._finish_task_edit(queue=not hold)
            return
        text = self.new_task_input.text.strip()
        if not text:
            return
        # Validate the dependencies BEFORE creating: an invalid list keeps
        # the form open with the error shown, nothing is created.
        deps = self._deps_from_form()
        if deps is None:
            return
        task = self.manager.create(
            "",
            text,
            kind=self.new_task_kind,
            hold=hold,
            draft=draft,
            goal_id=self._new_task_goal_id,
        )
        # The staged images ride the task's FIRST message (the initial
        # PendingInput). The task id only exists after create(), so the
        # bytes are written to the task's attachment directory here and the
        # references are folded into the queued entry — the contract
        # (references stored in metadata, bytes on disk via
        # Storage.save_attachment) is exactly what manager.create keeps.
        if self._form_attachments:
            refs = save_staged(self.manager.storage, task.id, self._form_attachments)
            self._form_attachments = []
            self._render_attachment_chips()
            if task.pending_input:
                task.pending_input[0].attachments.extend(refs)
                self.manager.storage.save(task)
        if deps:
            self.manager.set_dependencies(task.id, deps)
        if draft:
            # A draft never enters the pipeline and has no chat view:
            # leave the form and restore the pre-form view (cancel_new_task
            # skips drafts — no redirect trap), the draft waits in the
            # sidebar's DRAFTS block.
            self.cancel_new_task()
            self.refresh_sidebar()
            self.notify(
                "Draft created — open it (ctrl+e) to finish and queue it",
                title="New task",
                timeout=6,
            )
            return
        self._leave_new_task_mode()
        self.refresh_sidebar()
        self.view_task(task.id)
        self.chat_input.focus()
        # Starts immediately unless testing is pending, the queue is busy —
        # or the task was created on hold.
        self._advance()

    def _finish_task_edit(self, *, queue: bool) -> None:
        """Save the edited held task: the merged text replaces the old
        condition and comments; `queue` decides between re-entering the
        pipeline and staying parked on hold."""
        task_id = self._editing_task_id
        task = self.manager.tasks.get(task_id) if task_id else None
        if task is None:
            # The task vanished while the form was open (deleted elsewhere):
            # just close the editor.
            self._editing_task_id = None
            self.cancel_new_task()
            return
        text = self.new_task_input.text.strip()
        if not text:
            return
        deps = self._deps_from_form()
        if deps is None:
            return
        was_draft = task.status is TaskStatus.DRAFT
        self.manager.edit_task(task.id, text, kind=self.new_task_kind)
        self.manager.set_dependencies(task.id, deps)
        self._editing_task_id = None
        self._leave_new_task_mode()
        if was_draft:
            # An agent-created draft: the edit finished its composition —
            # Ctrl+Enter sends it into the queue, Ctrl+H parks it on hold
            # (ESC discards the edits; saving as a draft goes through
            # _save_task_edit_as_draft, never here).
            self.manager.finish_draft(task.id, hold=not queue)
            if queue:
                self._advance()
        elif queue:
            # Back to where the task was parked from (its clarification, if
            # any, was dropped by edit_task — so this lands in the queue).
            self.manager.set_hold(task.id, on=False)
            self._advance()
        self.refresh_sidebar()
        self.view_task(task.id)
        self.chat_input.focus()

    def _save_task_edit_as_draft(self) -> None:
        """Ctrl+D while editing an agent-created draft: rewrite the
        condition and dependencies (edit_task + set_dependencies — the
        manager deliberately leaves the DRAFT status alone) and close the
        form WITHOUT finish_draft — the task stays a DRAFT in the
        sidebar's DRAFTS block until the user opens it again and finishes
        it. Unlike _finish_task_edit there is no queue/hold transition and
        no _advance()."""
        task_id = self._editing_task_id
        task = self.manager.tasks.get(task_id) if task_id else None
        if task is None:
            # The draft vanished while the form was open (deleted
            # elsewhere): just close the editor.
            self._editing_task_id = None
            self.cancel_new_task()
            return
        text = self.new_task_input.text.strip()
        if not text:
            return
        deps = self._deps_from_form()
        if deps is None:
            return
        self.manager.edit_task(task.id, text, kind=self.new_task_kind)
        self.manager.set_dependencies(task.id, deps)
        self._editing_task_id = None
        # A draft has no chat view: close the form like the
        # fresh-creation draft path above (cancel_new_task skips the
        # draft-redirect trap and restores the pre-form view).
        self.cancel_new_task()
        self.refresh_sidebar()
        self.notify(
            "Draft saved — open it (ctrl+e) to finish and queue it",
            title="New task",
            timeout=6,
        )

    def action_update_agents_md(self) -> None:
        """Create a research task that writes/refreshes AGENTS.md.

        The task is pre-filled with the bundled init-repo prompt (its final
        paragraph names the actual project directory) and runs with the
        `research` kind: the tester is skipped and mark_done() completes
        it right away."""
        self._create_agents_task()

    def _create_agents_task(self) -> None:
        """Shared body of the Settings action and the startup AGENTS.md
        offer: queue the pre-filled research task and open it in chat."""
        task = self.manager.create(
            "Update/create AGENTS.md",
            load_init_repo_prompt(self.project_root),
            kind=TaskKind.RESEARCH,
        )
        self.refresh_sidebar()
        self.view_task(task.id)
        self.chat_input.focus()
        # Starts immediately unless testing is pending or the queue is busy.
        self._advance()
