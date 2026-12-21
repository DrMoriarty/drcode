"""Pre-flight guard for switching the MAIN checkout's branch (`drcode.task_env.branch_guard`).

The sidebar's branch-switch dialog (``drcode.tui.branch_switch_dialog``)
refuses a `git switch` in the user's checkout when the switch would pull
the ground out from under live work. Two conditions block it:

1. the main checkout is dirty (uncommitted TRACKED changes —
   `git status --porcelain`; a switch would drag them onto the target
   branch or refuse, and drcode never decides for the user which);
2. a task is mid-work WITHOUT worktree isolation (`task_isolation` off,
   the task's pin honored via ``active_for``) — it is editing the very
   checkout the switch would move, and unlike the isolated case there is
   no private worktree shielding it.

Both checks are plain functions over the existing primitives
(``TaskEnvironment.main_checkout_dirty`` / ``active_for`` +
``TaskManager.all_tasks``) so they are unit-testable on a tmp repository
with a stub manager — no Textual involved, ``core/`` purity holds.
"""

from __future__ import annotations

from typing import Any

from ..models import Task, TaskStatus
from . import TaskEnvironment

# Statuses of a task whose work plausibly lives in the SHARED checkout
# right now: actively running (dev or tester), or a queued task with an
# unfinished attempt that will resume in the main checkout (the same
# mid-work set the isolation-pin reconstruction uses).
_MID_WORK_STATUSES = (TaskStatus.ACTIVE, TaskStatus.TESTING)


def mid_work_in_main_checkout(task: Task) -> bool:
    """True when the task's work plausibly happens in the shared main
    checkout NOW: it is mid-work (active/testing, or queued with an
    unfinished attempt awaiting a resume) — the isolation question only
    matters for those."""
    if task.status in _MID_WORK_STATUSES:
        return True
    return task.status is TaskStatus.QUEUED and task.unfinished


def unisolated_mid_work_tasks(env: TaskEnvironment, manager: Any) -> list[Task]:
    """Mid-work tasks that run WITHOUT worktree isolation — i.e. directly
    in the shared main checkout (`env.active_for` resolves the live
    `task_isolation` setting with the task's pin honored). Ordered by
    task id for a stable message."""
    all_tasks = getattr(manager, "all_tasks", None)
    tasks: list[Task]
    if callable(all_tasks):
        got = all_tasks()
        tasks = list(got) if isinstance(got, (list, tuple)) else []
    else:
        tasks = []
    return sorted(
        (t for t in tasks if mid_work_in_main_checkout(t) and not env.active_for(t)),
        key=lambda t: t.id,
    )


def blocking_switch_reason(env: TaskEnvironment, manager: Any) -> str | None:
    """Why switching the main checkout's branch must be refused right
    now, or None when the switch is safe to attempt.

    The isolation block wins over the dirty-tree one: a task writing
    into the checkout is the sharper hazard, and fixing the dirty tree
    does not lift it."""
    blocked = unisolated_mid_work_tasks(env, manager)
    if blocked:
        ids = ", ".join(f"#{t.id}" for t in blocked)
        return (
            "Task(s) " + ids + " are working without worktree isolation "
            "directly in the project checkout — switching branches would "
            "move the ground under them. Wait for them to finish or turn "
            "on worktree isolation first."
        )
    if env.main_checkout_dirty():
        return (
            "The working tree has uncommitted changes — commit or stash "
            "them before switching branches."
        )
    return None
