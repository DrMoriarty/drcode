"""Click-outside-to-dismiss for the pure picker / confirmation / viewer modals.

:class:`DismissOnClickMixin` is mixed in FRONT of ``ModalScreen`` (the
mixin must precede it in the bases so its ``on_click`` wins). A left
click on the dimmed screen background — i.e. outside the screen's single
centered root container (the ``Vertical#…-dialog`` every modal composes
first) — runs the same action the ESC binding runs, so the result is the
very value ESC would dismiss with.

What counts as "inside" (does nothing):

* any click that lands on a widget other than the screen itself — the
  dialog's own widgets, but also everything in the app's overlay / tooltip
  layer (``Select`` dropdowns, tab popups, tooltips), which Textual
  parents to the screen outside the root container; opening a popup must
  never close the dialog;
* a click on the screen whose point still lies inside the root region
  (a defensive double check).

Opt-in only, for dialogs without typed user input: form dialogs keep
their ESC-only behavior so a stray click never throws away typing.

Per-screen knobs (class attributes / hooks):

* ``CLICK_DISMISS_ACTION`` — the action name ESC is bound to
  (``"cancel"`` by default; ``"close"``, ``"back"``, ``"decline"`` …).
  It is run through ``run_action`` so the screen's ``check_action`` gate
  applies like it does for the key.
* :meth:`click_dismiss_allowed` — extra gate for a screen whose
  ESC stays live but a click must not act (e.g. a busy worker).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar, cast

from textual import events

if TYPE_CHECKING:
    from textual.screen import Screen


class DismissOnClickMixin:
    """Dismiss the modal screen on a click outside its root container."""

    CLICK_DISMISS_ACTION: ClassVar[str] = "cancel"

    def click_dismiss_allowed(self) -> bool:
        """Hook: return False to ignore background clicks right now."""
        return True

    async def on_click(self, event: events.Click) -> None:
        screen = cast("Screen[Any]", self)
        if event.button != 1:
            return
        # Only a click that hit the screen itself is "background": every
        # widget (dialog content, Select overlay, tooltip) is a different
        # widget object, however far outside the root it is drawn.
        if event.widget is not screen:
            return
        children = screen.children
        if children:
            root = children[0]
            if root.region.contains(int(event.screen_x), int(event.screen_y)):
                return
        if not self.click_dismiss_allowed():
            return
        # A queued second click (double click) can arrive after the first
        # one already popped the screen.
        if not screen.is_attached or screen.app.screen is not screen:
            return
        event.stop()
        await screen.run_action(self.CLICK_DISMISS_ACTION)
