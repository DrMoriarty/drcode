"""Branch actions layer — opening the branch-switch dialog.

The sidebar's project label (`~/pr/drcode:main`, rendered by
``SidebarLayer.refresh_project_info``) is a `@click` target inside a git
repository; this layer owns the action it fires: push the
``BranchSwitchDialog`` (``tui.branch_switch_dialog``) and, on a
successful switch, refresh the label right away (the `.git/HEAD` poller
would catch it too — within its 5 s interval — but the user should see
their own action immediately).
"""

from __future__ import annotations

from .state import DrCodeState


class BranchActionsLayer(DrCodeState):
    def action_switch_branch(self) -> None:
        """`@click` target of the sidebar's project/branch label: open
        the branch-switch dialog when the project is a git repository
        (the label is only clickable there, but the guard is cheap)."""
        from .branch_switch_dialog import BranchSwitchDialog

        if not self.task_env.available:
            self.notify(
                "Not a git repository — there are no branches to switch.",
                title="Branch switch",
                severity="warning",
            )
            return
        self.push_screen(BranchSwitchDialog(), self._branch_switched)

    def _branch_switched(self, branch: str | None) -> None:
        """Dialog callback: a successful switch dismisses with the new
        branch name — re-render the project-info label now instead of
        waiting for the `.git/HEAD` poll tick. None = cancelled/failed:
        nothing changed."""
        if branch is None:
            return
        self._git_branch_snapshot = None  # force the poll's content compare
        self._poll_git_branch()
