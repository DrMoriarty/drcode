"""Principles actions layer — the PrinciplesScreen entry.

Everything the UI does with the architecture-principles registry beyond
the agent's read-only tools: opening the full-screen registry view
(``tui.principles_screen.PrinciplesScreen``) from the sidebar's
PRINCIPLES section or Ctrl+P. All mutations (edits, status moves) live
on the screen itself and go through ``TaskManager.principles`` — the
store owns persistence, the screen owns the service-event logging.

Split from the goal actions (``tui.actions_goals``) — the principles are
a separate registry with its own lifecycle, only the UI pattern is
shared.
"""

from __future__ import annotations

from .principles_screen import PrinciplesScreen
from .state import DrCodeState


class PrinciplesActionsLayer(DrCodeState):
    def action_open_principles(self, principle_id: str | None = None) -> None:
        """Open the PrinciplesScreen (Ctrl+P or a click/Enter on the
        sidebar's PRINCIPLES section; `principle_id` focuses that
        principle's row and loads it into the panel)."""
        self.push_screen(PrinciplesScreen(focus_principle_id=principle_id))
