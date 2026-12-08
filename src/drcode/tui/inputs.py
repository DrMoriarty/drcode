from __future__ import annotations

import math
from typing import ClassVar

from rich.cells import cell_len
from textual import events
from textual.actions import SkipAction
from textual.binding import Binding
from textual.strip import Strip
from textual.widgets import Input, TextArea

from .attachments import load_staged_from_path_text


class WordNavTextArea(TextArea):
    """TextArea with macOS-style Option+Arrow word navigation, a working
    copy/cut and edit-time cursor scrolling.

    Terminals report Option+Left/Right as `alt+left`/`alt+right` (kitty
    keyboard protocol or CSI 1;3x sequences), but stock TextArea only binds
    `ctrl+left`/`ctrl+right` — so Option+Arrow arrives unbound. Some
    terminals (legacy esc+b / esc+f meta encoding) surface as `alt+b` /
    `alt+f`, so those aliases are bound too. Option+Shift+Arrow extends the
    selection by word, matching native macOS text fields.
    """

    BINDINGS: ClassVar = [
        # TextArea's built-in `cut` (ctrl+x) and `delete_right` (ctrl+d)
        # bindings would shadow the app-level task actions whenever this
        # input has focus: Screen.active_bindings resolves a key conflict in
        # favor of the widget closest to the focus, and the keyboard event
        # never reaches the app. Re-declaring the keys here on the `app`
        # namespace displaces the TextArea bindings; visibility/disabled
        # state is still gated by the app's check_action (COMPLETED tasks
        # hide both, new-task mode hides both).
        Binding("ctrl+x", "app.cancel_task", "Cancel", tooltip="Cancel task"),
        Binding("ctrl+d", "app.done_task", "Done"),
        # Same story: the stock TextArea binding (cursor_line_end) would
        # shadow the app-level "Edit held" action while this input is
        # focused — and a TextArea stops unhandled keys entirely, so the
        # app-level binding alone would never fire.
        Binding("ctrl+e", "app.edit_task", "Edit held"),
        Binding("alt+left,alt+b", "cursor_word_left", "Cursor word left", show=False),
        Binding(
            "alt+right,alt+f", "cursor_word_right", "Cursor word right", show=False
        ),
        Binding(
            "alt+shift+left,alt+shift+b",
            "cursor_word_left(True)",
            "Cursor word left select",
            show=False,
        ),
        Binding(
            "alt+shift+right,alt+shift+f",
            "cursor_word_right(True)",
            "Cursor word right select",
            show=False,
        ),
    ]

    def _app(self):
        from .app import DrCodeApp

        app = self.app
        assert isinstance(app, DrCodeApp)
        return app

    def render_line(self, y: int) -> Strip:
        """Render a line, guarding the zero-width degenerate case.

        At very narrow terminals (~30–40 columns) the layout can squeeze
        the widget down to its border box, collapsing content_size.width
        to 0; the stock TextArea then wraps its placeholder with rich's
        chop_cells(width=0) → `range(0, len(text), 0)` → ValueError.
        A blank strip is the correct render for a zero-width interior.
        """
        if self.content_size.width < 1:
            return Strip.blank(self.size.width)
        return super().render_line(y)

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        # Editing scrolls the cursor into view while virtual_size is still
        # stale (the layout hasn't caught up with the new line count yet):
        # scroll_to_region clamps against the old size, so the first scroll
        # is a no-op and the cursor stays below the fold — the next
        # keystroke finally scrolls. Re-running after the refresh settles
        # makes the cursor visible immediately (an empty new line, a paste,
        # a wrap that pushes the cursor down).
        self.call_after_refresh(self.scroll_cursor_visible)

    async def _on_mouse_up(self, event: events.MouseUp) -> None:
        # Copy-on-select: terminals with mouse reporting leave selection to
        # the widget, and Cmd-C never reaches the app (Terminal.app/iTerm2
        # swallow it), so the mouse-up that finalizes a selection is the
        # only reliable hook. super() ends the selection (the endpoints are
        # already tracked on mouse-move), so selected_text is final here.
        await super()._on_mouse_up(event)
        text = self.selected_text
        if text:
            app = self._app()
            app._copy_with_fallback(text)
            app._show_copy_toast(text)

    async def _on_paste(self, event: events.Paste) -> None:
        # A bracketed paste whose text is exactly a path to an existing
        # image file (a file copied in Finder/Explorer, a dragged or typed
        # path) is staged as an attachment instead of littering the editor
        # with the path; anything else falls through to the normal text
        # paste. Images never arrive AS bytes through a terminal paste —
        # the clipboard-image scenario is the explicit ctrl+v action (see
        # TaskFormLayer.attach_clipboard_image).
        #
        # The prevent_default() before the super() call matters: Textual's
        # event dispatcher walks the whole MRO and invokes _on_paste of
        # EVERY class that defines it (message_pump._get_dispatch_methods),
        # so the stock TextArea._on_paste would run AGAIN after this one —
        # a plain super() call alone inserted the paste text twice. Flagging
        # the event as handled breaks the dispatcher's walk right after this
        # method returns; the explicit super() call keeps the handler
        # self-contained (it also inserts when invoked directly, e.g. tests).
        if not self.read_only:
            staged = load_staged_from_path_text(event.text)
            if staged is not None:
                event.stop()
                event.prevent_default()
                self._app().stage_attachment(staged)
                return
        event.prevent_default()
        await super()._on_paste(event)

    def action_copy(self) -> None:
        """Copy the selection via the app's clipboard fallback.

        The stock action only writes OSC 52, which macOS Terminal.app and
        iTerm2 (default settings) silently ignore — the copy then does
        nothing. _copy_with_fallback adds pbcopy, and the toast confirms
        that something was actually copied.
        """
        text = self.selected_text
        if not text:
            raise SkipAction()
        app = self._app()
        app._copy_with_fallback(text)
        app._show_copy_toast(text)

    def action_cut(self) -> None:
        # Super deletes the selection (or the cursor line) and copies via
        # OSC 52; add the system-clipboard fallback and the toast on top.
        text = self.selected_text
        super().action_cut()
        if text:
            app = self._app()
            app._copy_with_fallback(text)
            app._show_copy_toast(text)


class NewTaskInput(WordNavTextArea):
    """Multi-line editor for a new task; Tab toggles the task type.

    Ctrl+H creates the task directly on hold (or, while editing a held
    task, saves it back on hold). The binding lives on the widget because
    a focused TextArea stops unhandled key events before they reach the
    app; which of the two same-key bindings fires is gated by the app's
    check_action on the editing mode (the footer then shows exactly one)."""

    BINDINGS: ClassVar = [
        Binding(
            "tab", "toggle_kind", "Type", tooltip="Toggle task type", priority=True
        ),
        Binding("ctrl+enter", "submit_new_task", "Create", priority=True),
        Binding(
            "ctrl+g",
            "focus_deps",
            "Deps",
            tooltip="Depends on (comma-separated task ids)",
            priority=True,
        ),
        # Push-to-talk (voice dictation): ctrl+b — ctrl+g is taken by
        # "Depends on" here, and this is the only ctrl-letter free in BOTH
        # this editor and ChatInput (TextArea owns ctrl+u/y/k/w, the app
        # owns n/d/x/o/i/t/e/s/h/r/q). The binding lives on the widget
        # because a focused TextArea stops unhandled keys.
        # Off the footer (show=False): the key is advertised in the form's
        # hint line (#nt-hint) only while voice is configured.
        Binding("ctrl+b", "push_to_talk", "Voice", priority=True, show=False),
        # Short footer descriptions with the full wording in the tooltip —
        # kept in sync with the app-level ctrl+h/ctrl+d bindings (only one
        # of the pair is ever shown, gated by the app's check_action).
        Binding(
            "ctrl+h",
            "app.submit_new_task_hold",
            "+Hold",
            tooltip="Create the task on hold",
            priority=True,
        ),
        Binding(
            "ctrl+h",
            "app.save_task_edit_hold",
            "Save hold",
            tooltip="Save the task back on hold",
            priority=True,
        ),
        # Ctrl+L — assign a goal to the task being composed (the same
        # GoalAssignPicker the task header's "+ assign" link opens).
        # Fresh creation only: the app's check_action hides the key
        # while editing (the edit/draft modes never re-link).
        Binding(
            "ctrl+l",
            "app.assign_new_task_goal",
            "Goal",
            tooltip="Assign a goal",
            priority=True,
        ),
        # Ctrl+D — create as draft / save as draft while editing one
        # (gated by the app's check_action like the ctrl+h pair above).
        # The widget binding out-prioritizes the app's global ctrl+d
        # ("Done"), which is guarded to no-op in the form anyway.
        Binding(
            "ctrl+d",
            "app.submit_new_task_draft",
            "+Draft",
            tooltip="Create the task as a draft",
            priority=True,
        ),
        Binding(
            "ctrl+d",
            "app.save_task_edit_draft",
            "Save draft",
            tooltip="Save the task back as a draft",
            priority=True,
        ),
        # Ctrl+Y — goal capture: the stock TextArea owns ctrl+y (Redo), so
        # the app-level binding alone never fires while this editor is
        # focused (and it is the default focus at startup). Off the footer
        # (show=False): the app binding already shows "New goal" there.
        Binding("ctrl+y", "app.new_goal", "New goal", priority=True, show=False),
        # Same attach pair as ChatInput (clipboard image / file path) —
        # staged into the form's own bucket and sent with the FIRST
        # message on create.
        Binding(
            "ctrl+v",
            "attach_clipboard",
            "Image",
            tooltip="Paste image from clipboard",
            priority=True,
        ),
        Binding(
            "ctrl+j",
            "attach_file",
            "File",
            tooltip="Attach a file",
            priority=True,
        ),
        Binding("escape", "cancel_new_task", "Cancel", priority=True),
    ]

    def action_toggle_kind(self) -> None:
        self._app().toggle_new_task_kind()

    def action_attach_clipboard(self) -> None:
        self._app().attach_clipboard_image()

    def action_attach_file(self) -> None:
        self._app().attach_file_dialog()

    def action_submit_new_task(self) -> None:
        self._app().submit_new_task()

    def action_cancel_new_task(self) -> None:
        # While a voice recording runs, ESC belongs to it (cancel the
        # recording, keep the form); otherwise it cancels the form.
        if self._app().voice_input.cancel():
            return
        self._app().cancel_new_task()

    def action_push_to_talk(self) -> None:
        self._app().voice_input.toggle(self)

    def action_focus_deps(self) -> None:
        from textual.widgets import Input

        self._app().query_one("#nt-deps", Input).focus()


class DepsInput(Input):
    """Single-line "Depends on" field of the new-task form: comma-separated
    task ids whose COMPLETED+merged state gates this task's promotion.

    Ctrl+G from the description editor jumps here; Ctrl+G/Tab jumps back.
    The value is validated on submit (existence, no self-reference, no
    cycles — TaskManager.validate_dependencies) and the error is shown in
    the form (#nt-deps-note) instead of closing it."""

    BINDINGS: ClassVar = [
        Binding("ctrl+enter", "submit_new_task", "Create", priority=True),
        Binding(
            "ctrl+g,tab",
            "focus_editor",
            "Editor",
            tooltip="Back to the editor",
            priority=True,
        ),
        # Same shortened footer descriptions/tooltips as NewTaskInput —
        # only one of each same-key pair is ever shown (app check_action).
        Binding(
            "ctrl+h",
            "app.submit_new_task_hold",
            "+Hold",
            tooltip="Create the task on hold",
            priority=True,
        ),
        Binding(
            "ctrl+h",
            "app.save_task_edit_hold",
            "Save hold",
            tooltip="Save the task back on hold",
            priority=True,
        ),
        Binding(
            "ctrl+l",
            "app.assign_new_task_goal",
            "Goal",
            tooltip="Assign a goal",
            priority=True,
        ),
        Binding(
            "ctrl+d",
            "app.submit_new_task_draft",
            "+Draft",
            tooltip="Create the task as a draft",
            priority=True,
        ),
        Binding(
            "ctrl+d",
            "app.save_task_edit_draft",
            "Save draft",
            tooltip="Save the task back as a draft",
            priority=True,
        ),
        Binding("escape", "cancel_new_task", "Cancel", priority=True),
    ]

    def _app(self):
        from .app import DrCodeApp

        app = self.app
        assert isinstance(app, DrCodeApp)
        return app

    def action_submit_new_task(self) -> None:
        self._app().submit_new_task()

    def action_cancel_new_task(self) -> None:
        # Mirror NewTaskInput: while a voice recording runs, ESC belongs
        # to it (cancel the recording, keep the form).
        if self._app().voice_input.cancel():
            return
        self._app().cancel_new_task()

    def action_focus_editor(self) -> None:
        self._app().query_one("#nt-input", TextArea).focus()


class ChatInput(WordNavTextArea):
    """Multi-line chat editor that grows with the text.

    Enter sends the message; Shift+Enter / Alt+Enter insert a newline.
    Soft wrapping breaks long lines at the right edge, and the widget's
    height follows the wrapped text (up to a cap) so the whole draft
    stays visible while typing; beyond the cap it scrolls internally.
    """

    MAX_LINES: ClassVar = 10

    BINDINGS: ClassVar = [
        # Send lives off the footer (show=False): the key has a permanent
        # dim hint right under the editor (#chat-hint, see DrCodeApp).
        Binding("enter", "submit", "Send", priority=True, show=False),
        # Push-to-talk (voice dictation), same key as NewTaskInput
        # (ctrl+g is free here but the shared muscle memory wins; ctrl+b
        # is free in the stock TextArea bindings too). Off the footer —
        # the key shows up in #chat-hint only while voice is configured.
        Binding("ctrl+b", "push_to_talk", "Voice", priority=True, show=False),
        # ESC during a recording cancels the recording (not the agent
        # run): when nothing is recorded, SkipAction lets the key fall
        # through to the app's abort binding.
        Binding("escape", "voice_cancel", "Cancel recording", priority=True),
        # Ctrl+Y — goal capture: the stock TextArea owns ctrl+y (Redo), so
        # the app-level binding alone never fires while this editor is
        # focused. Off the footer (show=False): the app binding already
        # shows "New goal" there.
        Binding("ctrl+y", "app.new_goal", "New goal", priority=True, show=False),
        # ctrl+v — attach the clipboard IMAGE (the primary screenshot
        # scenario: the shot is already in the clipboard); it deliberately
        # shadows TextArea's stock ctrl+v paste action and falls back to a
        # normal text paste when the clipboard holds no image (see
        # TaskFormLayer.attach_clipboard_image). ctrl+j — attach an image
        # file by path (AttachPathScreen); ctrl+f stays the app-level
        # "Find task" (the search dialog must open while composing too).
        Binding(
            "ctrl+v",
            "attach_clipboard",
            "Image",
            tooltip="Paste image from clipboard",
            priority=True,
        ),
        Binding(
            "ctrl+j",
            "attach_file",
            "File",
            tooltip="Attach a file",
            priority=True,
        ),
    ]

    def __init__(self, **kwargs: object) -> None:
        super().__init__(
            soft_wrap=True,
            show_line_numbers=False,
            **kwargs,  # type: ignore[arg-type]
        )

    def action_submit(self) -> None:
        self._app().submit_chat_input()

    def action_attach_clipboard(self) -> None:
        self._app().attach_clipboard_image()

    def action_attach_file(self) -> None:
        self._app().attach_file_dialog()

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        # "Cancel recording" only makes sense while a dictation is in
        # flight — hidden from the footer (and disabled) otherwise, so
        # ESC falls through to the app's abort binding as before.
        if action == "voice_cancel":
            return self._app().voice_input.active
        return True

    def action_push_to_talk(self) -> None:
        self._app().voice_input.toggle(self)

    def action_voice_cancel(self) -> None:
        if not self._app().voice_input.cancel():
            raise SkipAction()

    async def _on_key(self, event: events.Key) -> None:
        # A "vertical" Enter variant inserts a newline; plain Enter is
        # bound to submit above. Terminals without the kitty keyboard
        # protocol report Shift+Enter as plain Enter — Alt+Enter is the
        # portable fallback for a newline.
        if event.key in ("shift+enter", "alt+enter"):
            event.stop()
            event.prevent_default()
            if not self.read_only:
                self.insert("\n")
                self._update_height()
            return
        await super()._on_key(event)

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        super().on_text_area_changed(event)
        self._update_height()

    def on_resize(self) -> None:
        self._update_height()

    def _wrapped_line_count(self) -> int:
        """Number of visual lines the draft occupies at the current width
        (soft-wrapped)."""
        # content_size excludes the 1+1 horizontal padding; before the first
        # layout it may be 0 — fall back to the widget/screen width so the
        # estimate stays sane.
        width = (
            self.content_size.width
            or (self.size.width - 2)
            or (self.screen.size.width - 2)
            or 80
        )
        width = max(width, 1)
        return sum(
            max(1, math.ceil(cell_len(line) / width))
            for line in (self.text.splitlines() or [""])
        )

    def _update_height(self) -> None:
        self.styles.height = max(2, min(self._wrapped_line_count(), self.MAX_LINES))
