"""Tool bodies and service helpers behind the coding/tester agents.

This module holds the *logic* of the agent-facing tools that are too
substantial to inline in the builders: the self-managed todo checklist
(``todo_create`` / ``todo_update`` plus the dynamic-instructions hook),
dependency editing for the research agent, edited-file tracking and the
commit/push helpers, and the tester's retry-here verdict handler. The
builders in `agent_build` register thin pydantic-ai tool wrappers that
delegate here (usually via `_run_tool`, so fixable ValueErrors become
ModelRetry prompts for the model).

The deps types are imported only for typing: the helpers receive them at
runtime from the tool wrappers and never construct or isinstance-check
them, so a module-level import would be a needless cycle.
"""

from __future__ import annotations

import json
import re
import shlex
import subprocess
import sys
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic_ai import RunContext
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ToolCallPart,
    ToolReturnPart,
)

from . import eviction, tools
from .description_linter import lint_feature_description, verification_section_of
from .merge_resolver import _project_python, _venv_env, _worktree_pythonpath_env
from .models import (
    Goal,
    GoalStatus,
    GoalType,
    PendingInput,
    PrincipleStatus,
    Task,
    TaskEvent,
    TaskKind,
    TaskStatus,
    TodoItem,
    VerificationStatus,
    ensure_aware,
    render_todos,
)
from .providers import AgentRole
from .service_events import log_service_event
from .task_env import WORKTREES_SUBDIR, branch_for
from .task_overlap import (
    build_overlap_event_text,
    build_overlap_warning,
    find_file_overlaps,
)
from .transcript import ctx_context_tokens, estimate_tokens, serialize_messages

if TYPE_CHECKING:
    from .agent_build import AgentDeps, TesterDeps

__all__ = [
    "REPORT_DESC_MIN_CHARS",
    "TODO_MIN_ITEMS",
    "InputDeliveryHooks",
    "_commit_tracked_files",
    "_create_goal",
    "_create_report_task",
    "_create_tester_bug_report",
    "_deps_suffix",
    "_git_push",
    "_list_goals",
    "_list_principles",
    "_mark_unneeded",
    "_read_goal",
    "_read_principle",
    "_retry_failed_here",
    "_run_project_check",
    "_send_task_input",
    "_set_task_dependencies",
    "_todo_create",
    "_todo_update",
    "_track_edited_file",
    "_update_goal",
    "_update_principle",
    "eviction_dynamic_instructions",
    "goals_dynamic_instructions",
    "goals_instructions",
    "load_agents_md",
    "subagent_notice",
    "todo_instructions",
]


# Minimum checklist size: a shorter list is the degenerate anti-pattern
# (OpenCode-style one-item todos on trivial work) — the guard rejects the
# call and the ModelRetry corrects the model in-session.
TODO_MIN_ITEMS = 3


def _todo_create(deps: AgentDeps, items: list[str]) -> str:
    """Create/replace the task's todo checklist (feature tasks only).

    Raises ValueError (→ ModelRetry via _run_tool) for a degenerate list:
    the agent must not maintain a checklist for single-step work."""
    cleaned = [item.strip() for item in items if item and item.strip()]
    if len(cleaned) < TODO_MIN_ITEMS:
        raise ValueError(
            f"todo_create needs at least {TODO_MIN_ITEMS} items, got "
            f"{len(cleaned)}: for single-step work do not use the checklist, "
            "just work."
        )
    task = deps.manager.get(deps.task_id)
    replaced = bool(task.todos)
    task.todos = [TodoItem(text=text) for text in cleaned]
    task.touch()
    deps.manager.storage.save(task)
    head = "Checklist replaced" if replaced else "Checklist created"
    return (
        f"{head} with {len(cleaned)} items:\n{render_todos(task.todos)}\n\n"
        "Keep the list accurate: call todo_update immediately after "
        "finishing each item, before starting the next one."
    )


def _todo_update(deps: AgentDeps, targets: list[int | str], done: bool) -> str:
    """Check/uncheck checklist items by 1-based index or text fragment.

    Raises ValueError (→ ModelRetry via _run_tool) when a target matches
    nothing — the model then corrects itself instead of silently losing an
    item."""
    task = deps.manager.get(deps.task_id)
    if not task.todos:
        raise ValueError("This task has no checklist — call todo_create first.")
    matched: set[int] = set()
    for target in targets:
        if isinstance(target, int):
            index = target
        elif isinstance(target, str) and target.strip().isdigit():
            index = int(target.strip())
        else:
            fragment = str(target).strip().lower()
            hits = [
                i for i, item in enumerate(task.todos) if fragment in item.text.lower()
            ]
            if not hits:
                raise ValueError(
                    f"No checklist item matches {target!r}; the current "
                    f"items are:\n{render_todos(task.todos)}"
                )
            matched.update(hits)
            continue
        if not 1 <= index <= len(task.todos):
            raise ValueError(
                f"todo index {index} is out of range 1..{len(task.todos)}."
            )
        matched.add(index - 1)
    for i in sorted(matched):
        task.todos[i].done = done
    task.touch()
    deps.manager.storage.save(task)
    return (
        f"Checklist updated ({len(matched)} item(s) marked "
        f"{'done' if done else 'not done'}):\n{render_todos(task.todos)}"
    )


def _set_task_dependencies(deps: AgentDeps, task_id: str, dep_ids: list[str]) -> str:
    """Replace a task's depends_on list (research agent only).

    Raises ValueError (→ ModelRetry via _run_tool) when the task does not
    exist, is already under way (only QUEUED/HOLD/DRAFT tasks are editable —
    the same rule as the command palette; a draft is not started either, the
    user is still composing it) or a dependency id is unknown /
    would form a cycle."""
    if task_id not in deps.manager.tasks:
        raise ValueError(f"unknown task id: {task_id}")
    task = deps.manager.get(task_id)
    if task.status not in (TaskStatus.QUEUED, TaskStatus.HOLD, TaskStatus.DRAFT):
        raise ValueError(
            f"task #{task_id} is {task.status.value} — dependencies can only "
            "be set on queued, held or draft tasks (before development starts)."
        )
    deps.manager.set_dependencies(task_id, dep_ids)
    if task.depends_on:
        return (
            f"Task #{task_id} now waits for: "
            + ", ".join(f"#{d}" for d in task.depends_on)
            + " — it is not promoted until every listed task is COMPLETED "
            "and (under worktree isolation) merged."
        )
    return f"Task #{task_id} has no dependencies — it is freely promotable."


def _deps_suffix(task: Task) -> str:
    """The dependency note appended to a create_* tool result."""
    if not task.depends_on:
        return ""
    return (
        " It waits for: "
        + ", ".join(f"#{d}" for d in task.depends_on)
        + " (not promoted until all are COMPLETED and merged)."
    )


def _create_report_task(
    deps: AgentDeps | TesterDeps,
    title: str,
    description: str,
    *,
    kind: TaskKind,
    creator: str,
    depends_on: list[str] | None = None,
    goal_id: str | None = None,
) -> tuple[Task, str]:
    """Shared body of the agents' task-creation tools (research:
    create_bug_report / create_feature_request / create_research_task;
    tester: create_bug_report).

    Honors `deps.agent_creates_drafts`: the new task is then created in
    the DRAFT status — it never enters the queue by itself, the user must
    open it in the new-task editor and finish it (a service event on the
    draft tells them so). The headless CLI and the GitHub Issues import
    do not run through here: they create full tasks unconditionally.
    origin="system" — the tool (not the user) created the task, so
    creation listeners (e.g. the voice announcements) can tell
    agent-created reports from hand-typed ones. Returns the created task
    and the leading part of the tool-result text (the callers append
    their dependency/goal suffixes)."""
    draft = deps.agent_creates_drafts
    # The mechanical feature-description lint (the #def088db guard): a
    # feature request whose description violates the four-section template
    # (missing sections, a multi-step Deliverable, an unbounded
    # Verification) is parked as a DRAFT even in the "full tasks" mode,
    # and the tool result tells the agent exactly what to fix. Only
    # FEATURE is linted — bug reports and research tasks keep their own
    # description formats. In the agent_creates_drafts mode the lint cycle
    # is skipped entirely: every creation is an unconditional DRAFT anyway
    # and the user finishes it by hand.
    lint_violations: list[str] = []
    if kind is TaskKind.FEATURE and not draft:
        lint_violations = lint_feature_description(description)
        draft = bool(lint_violations)
    task = deps.manager.create(
        title,
        description,
        kind=kind,
        origin="system",
        draft=draft,
        depends_on=depends_on,
        goal_id=goal_id,
    )
    # Persistent provenance (Task.created_by_task_id): the send_task_input
    # tool later allows extra input ONLY into tasks this very run created,
    # and the check reads this persisted field — a TUI restart between the
    # creation and the follow-up input must not forget the creator.
    task.created_by_task_id = deps.task_id
    if lint_violations:
        task.description_lint_pending = True
    task.touch()
    deps.manager.storage.save(task)
    # Label of the tool-result text and queue placement per kind: a bug
    # report joins the head of the queue, a feature request and a research
    # task the tail (the ordinary TaskManager.create placement).
    label = {
        TaskKind.BUG: "Bug report",
        TaskKind.RESEARCH: "Research task",
    }.get(kind, "Feature request")
    if draft:
        task.events.append(
            TaskEvent(
                kind="system",
                text=(
                    f"Created as a draft by the {creator} — open the task "
                    "and finish it to put it into the queue."
                ),
            )
        )
        if lint_violations:
            listed = "\n".join(f"- {v}" for v in lint_violations)
            task.events.append(
                TaskEvent(
                    kind="system",
                    text=(
                        f"Description failed the template lint "
                        f"({len(lint_violations)} violation(s)):\n{listed}"
                    ),
                )
            )
        warning = _file_overlap_warning(deps, task, description)
        task.touch()
        deps.manager.storage.save(task)
        if lint_violations:
            listed = "\n".join(f"- {v}" for v in lint_violations)
            return (
                task,
                (
                    f"{label} #{task.id} '{task.title}' created as a draft — "
                    "its description failed the mechanical template lint:\n"
                    f"{listed}\n"
                    "Fix it by sending the FULL corrected description via "
                    "send_task_input: each delivery into this draft is "
                    "re-linted and REPLACES the queued description; once it "
                    "passes, the draft enters the queue by itself. "
                    "Description template: Deliverable (ONE outcome) / "
                    "Files / Verification (named suite + baseline) / "
                    "Out of scope."
                )
                + warning
                + _send_task_input_hint(),
            )
        return (
            task,
            (
                f"{label} #{task.id} '{task.title}' created as a draft — the "
                "user must finish it before it enters the queue."
            )
            + warning
            + _send_task_input_hint(),
        )
    warning = _file_overlap_warning(deps, task, description)
    placement = (
        "at the head of the queue"
        if kind is TaskKind.BUG
        else "at the tail of the queue"
    )
    return task, (
        f"{label} #{task.id} '{task.title}' created {placement}."
        + warning
        + _send_task_input_hint()
    )


def _check_background(deps: Any, job_id: str, kill: bool = False) -> str:
    """The check_background tool body (see agent_build for registration).

    Three outcomes:
    - finished job → the result (exit code + capped output tail), and the
      handle is consumed;
    - still running → the task is PARKED (the attempt is marked unfinished,
      exactly like an abort pause): the model ends its turn, and the job's
      completion wake delivers the summary into pending_input and re-queues
      the task — the run resumes with the full history, no polling requests
      were spent;
    - kill=True → SIGKILL the job's whole process group now; the ordinary
      completion path then delivers a killed-job summary.

    An unknown handle degrades to a plain explanatory result (never a
    retry loop: there is no listing tool to recover the id with)."""
    from . import background_jobs

    job = background_jobs.get_job(deps.task_id, job_id)
    if job is None:
        return (
            f"unknown background job handle '{job_id}' for this task — it "
            "was already consumed, replaced by a newer job, or belongs to "
            "a previous session; start a new command with "
            "run_bash(background=True) if you need a fresh job"
        )
    if kill:
        if job.finished:
            return _consume_finished(deps, job)
        background_jobs.kill(job)
        return (
            f"kill signal sent to background job {job_id} (process group "
            f"{job.process.pid}); its completion summary (exit code + "
            "output tail) is delivered like a normal finish — end your "
            "turn if you have nothing else to do"
        )
    if not job.finished:
        task = deps.manager.get(deps.task_id)
        if task.status is TaskStatus.ACTIVE and not task.unfinished:
            # Park: the run ends after this tool result; the wake resumes it.
            task.unfinished = True
            task.touch()
            deps.manager.storage.save(task)
            parked_note = (
                " The task is now parked: END YOUR TURN now and do not call "
                "any more tools — when the job finishes, its result (exit "
                "code + output tail) is delivered automatically and the run "
                "resumes from your full history. Do NOT sleep-poll or call "
                "check_background again."
            )
        else:
            parked_note = ""
        return (
            f"background job {job_id} is still running (started "
            f"{int(time.monotonic() - job.started_at)}s ago); output so far "
            f"streams into {job.output_path}.{parked_note}"
        )
    return _consume_finished(deps, job)


def _consume_finished(deps: Any, job: Any) -> str:
    """Return a finished job's result to a live run: consume the handle and
    strip the pending-input copy the wake may already have queued — the
    model has the output NOW, a queued duplicate would deliver it twice."""
    from . import background_jobs

    text = background_jobs.result_reply(job)
    if job.delivered:
        try:
            task = deps.manager.get(deps.task_id)
            task.pending_input[:] = [e for e in task.pending_input if e.text != text]
            deps.manager.storage.save(task)
        except Exception:  # noqa: BLE001, S110 - a dedup must never fail the check
            pass
    return text


def _send_task_input_hint() -> str:
    """The one-line suffix of every agent task-creation result pointing at
    the send_task_input tool (the safe replacement for the incident-prone
    manual editing of another task's JSON file)."""
    return (
        " To append more input to it later, call the send_task_input tool "
        "(it works on tasks you created yourself)."
    )


@dataclass
class InputDeliveryHooks:
    """The pipeline triggers the send_task_input tool fires after a
    successful delivery — exactly the two steps the TUI performs after a
    user send on an ACTIVE task: restart the receiver's in-flight run
    (`run_agent` — the exclusive `agent-<task-id>` worker group supersedes
    it, pending input is picked up by the fresh run) and schedule the
    pipeline's single `_advance()` gate. The pipeline builds the hooks as
    `loop.call_soon_threadsafe` wrappers: the tool body may run on a worker
    thread, the pipeline lives on the app's event loop. Both hooks are
    optional and no-op when absent — tests and probe builds (no live
    pipeline behind the deps) still deliver the input; the ordinary
    pipeline events then advance it later. A hook failure after a
    successful mutation is logged, never raised: the input is already
    delivered and the next pipeline event re-advances."""

    advance: Callable[[], None] | None = None
    restart_run: Callable[[str], None] | None = None

    def schedule_advance(self) -> None:
        if self.advance is not None:
            try:
                self.advance()
            except Exception as e:  # noqa: BLE001 - post-step, never fatal
                print(
                    f"drcode: send_task_input advance hook failed: "
                    f"{type(e).__name__}: {e}",
                    file=sys.stderr,
                )

    def restart_task_run(self, task_id: str) -> None:
        if self.restart_run is not None:
            try:
                self.restart_run(task_id)
            except Exception as e:  # noqa: BLE001 - post-step, never fatal
                print(
                    f"drcode: send_task_input restart hook failed: "
                    f"{type(e).__name__}: {e}",
                    file=sys.stderr,
                )


def _send_task_input(
    deps: AgentDeps | TesterDeps,
    task_id: str,
    text: str,
    sender_label: str = "agent",
) -> str:
    """Deliver extra input into ANOTHER task as user input, through the
    manager (never through direct file edits — the #e5449310 incident: an
    agent edited `.drcode/tasks/<id>.json` behind the live manager and the
    running task's next in-memory save wiped the edit).

    Ownership: the target must carry the persisted provenance stamp
    `created_by_task_id == deps.task_id` (set by _create_report_task at
    creation) — an agent may append input only into tasks ITS OWN run
    created, never into foreign or unknown ones (checked BEFORE any
    mutation: a refused call sends nothing). Raises ValueError (→
    ModelRetry via _run_tool) for unknown ids, foreign tasks and empty
    text; the message is a plain, actionable error, not a run crash.
    Delivery goes through TaskManager.send, so re-queue of
    COMPLETED/TESTING targets, verification reset and duplicate-text
    deduplication all come from that one path unchanged. The caller (the
    registered tool wrapper) must invoke the hooks of `deps` afterwards —
    restart_task_run for an ACTIVE target and schedule_advance always."""
    stripped = text.strip()
    if not stripped:
        raise ValueError(
            "send_task_input: the input text is empty — write the "
            "addition you want to deliver into the task."
        )
    target = deps.manager.tasks.get(task_id)
    if target is None:
        raise ValueError(
            f"send_task_input: no task with id '{task_id}' — use one of the "
            "short ids shown in the queue or the create_* tool result."
        )
    creator = target.created_by_task_id
    if creator != deps.task_id:
        if creator is None and target.id == deps.task_id:
            reason = (
                "it is the very task of your current run — use "
                "ask_clarifying_question instead"
            )
        elif creator is None:
            reason = (
                "it was not created by an agent (user, headless CLI or GitHub import)"
            )
        else:
            reason = f"it was created by task #{creator}, not by your run"
        raise ValueError(
            f"send_task_input: task #{target.id} is out of your reach — "
            f"{reason}. The tool delivers input only into tasks YOUR OWN run "
            "created (the provenance is persisted in the task file)."
        )
    pre_status = target.status
    was_active = pre_status is TaskStatus.ACTIVE
    delivered = deps.manager.send(task_id, stripped)
    # The description-lint fix loop (see _create_report_task): a delivery
    # into a lint-pending FEATURE draft is a REFORMULATION, not an
    # addition — the delivered text REPLACES the queued description (the
    # same semantics the new-task editor's edit_task has), then the lint
    # runs again over exactly what will become the task's brief. Pass →
    # the draft is finished into the queue; fail → the task stays a draft
    # and the return text names the remaining violations.
    lint_pending = (
        delivered.status is TaskStatus.DRAFT
        and delivered.kind is TaskKind.FEATURE
        and delivered.description_lint_pending
    )
    lint_outcome = ""
    if lint_pending:
        delivered.pending_input.clear()
        delivered.pending_input.append(PendingInput(text=stripped))
        # Same reformulation semantics as edit_task: the replaced
        # description re-derives the Verification section too.
        delivered.verification_section = verification_section_of(stripped)
        violations = lint_feature_description(stripped)
        if violations:
            listed = "\n".join(f"- {v}" for v in violations)
            lint_outcome = (
                "\nThe description still fails the template lint — the "
                f"task STAYS a draft:\n{listed}\nSend the FULL corrected "
                "description via send_task_input (each delivery replaces "
                "the queued description and is re-linted)."
            )
            delivered.events.append(
                TaskEvent(
                    kind="system",
                    text=(
                        f"Re-lint after additional input failed "
                        f"({len(violations)} violation(s)):\n{listed}"
                    ),
                )
            )
        else:
            delivered.description_lint_pending = False
            deps.manager.finish_draft(task_id)
            lint_outcome = (
                "\nThe description passed the template lint — the draft "
                f"#{delivered.id} is finished into the queue and will be "
                "promoted like any queued task."
            )
            delivered.events.append(
                TaskEvent(
                    kind="system",
                    text=(
                        "Description passed the template lint — the draft "
                        "entered the queue."
                    ),
                )
            )
        delivered.touch()
        deps.manager.storage.save(delivered)
    # Audit trail on both sides (chat-visible service events, never model
    # context): who appended what into which task. The receiver side gets a
    # dedicated `input-delivered` kind (not `system`): the timeline renders
    # it as a user-style accent-barred block instead of an "event ›" line,
    # and the text keeps the FULL delivered text (no preview truncation —
    # the truncation is exactly what made the addition easy to lose) with
    # the identifying header as its first line. The sender side keeps the
    # plain `system` record with a 160-char preview — the full text already
    # lives in the target task.
    delivered.events.append(
        TaskEvent(
            kind="input-delivered",
            text=(
                f"Additional input delivered by the {sender_label} of task "
                f"#{deps.task_id} (send_task_input)\n{stripped}"
            ),
        )
    )
    delivered.touch()
    deps.manager.storage.save(delivered)
    sender = deps.manager.tasks.get(deps.task_id)
    if sender is not None:
        preview = stripped if len(stripped) <= 160 else stripped[:157] + "..."
        sender.events.append(
            TaskEvent(
                kind="system",
                text=(
                    f"Input delivered into task #{delivered.id} "
                    f"'{delivered.title}' by the {sender_label} "
                    f'(send_task_input): "{preview}"'
                ),
            )
        )
        sender.touch()
        deps.manager.storage.save(sender)
    hooks = getattr(deps, "input_hooks", None) or InputDeliveryHooks()
    if was_active:
        hooks.restart_task_run(task_id)
        outcome = (
            "delivered — the in-flight run is interrupted and the task "
            "restarts with your text as the next user prompt"
        )
    elif pre_status in (TaskStatus.COMPLETED, TaskStatus.TESTING):
        outcome = (
            "delivered — the task is re-queued for a fresh development "
            "round (its verification label was reset)"
        )
    else:
        outcome = (
            "delivered — the text is queued as pending user input and "
            "reaches the agent on its next activation"
        )
    if lint_pending:
        outcome = (
            "delivered — it REPLACES the queued description of the "
            "lint-pending draft (reformulation semantics)"
        )
    hooks.schedule_advance()
    return f"Input {outcome}.{lint_outcome}"


def _file_overlap_warning(
    deps: AgentDeps | TesterDeps, task: Task, description: str
) -> str:
    """The file-overlap warning of a freshly created report task.

    Appends a system TaskEvent to the new task (per-task breakdown for
    the human) and returns the one-line warning for the tool result —
    the creating agent reads THAT text right now, while `depends_on` is
    still a parameter it can pass on the next call. Never raises and
    never blocks: a scan failure must not fail a task creation."""
    try:
        # The task the creating run itself serves (deps.task_id) is
        # excluded when it is a research task: its description/skeleton
        # almost always mentions the very files the report is about, so
        # the scan would otherwise warn the run about itself (the
        # #d6c7d687 incident). The tester path needs nothing here — the
        # verified task is already listed in the new report's
        # depends_on (agent_tools._retry-style creation).
        extra_excluded: list[str] = []
        # .tasks.get, not manager.get: the latter raises KeyError for an
        # unknown id and deps.task_id may not even exist (test stand-ins).
        current = deps.manager.tasks.get(deps.task_id)
        if current is not None and current.kind is TaskKind.RESEARCH:
            extra_excluded.append(current.id)
        overlaps = find_file_overlaps(
            deps.manager.tasks,
            f"{task.title}\n{description}",
            exclude_id=task.id,
            depends_on=task.depends_on,
            exclude_ids=extra_excluded,
        )
    except Exception as e:  # noqa: BLE001 - a warning must never break creation
        print(
            f"drcode: file-overlap scan failed: {type(e).__name__}: {e}",
            file=sys.stderr,
        )
        return ""
    if not overlaps:
        return ""
    task.events.append(
        TaskEvent(kind="system", text=build_overlap_event_text(overlaps))
    )
    # Persist immediately, like log_service_event does: the event must
    # survive a forced TUI death before the pipeline's next save.
    task.touch()
    deps.manager.storage.save(task)
    return "\n" + build_overlap_warning(overlaps)


# Minimum meaningful bug-report description (chars): anything shorter cannot
# say what is wrong, where and how it manifests. A degraded model at the end
# of a long testing round emits stub calls; a length floor is the mechanical
# line of defense no prompt edit can provide at the context limit.
REPORT_DESC_MIN_CHARS = 40

# Template stubs a degraded call uses as the WHOLE description, matched after
# normalization (lowercase, whitespace collapsed, surrounding punctuation
# stripped). Only full-match stubs are rejected: a title "placeholder" with a
# real description stays allowed, and so does a genuine description that
# merely mentions the word (e.g. a bug about placeholder rendering).
_REPORT_DESC_STUBS = frozenset(
    {
        "placeholder",
        "placeholder report",
        "placeholder bug report",
        "placeholder will not file",
        "placeholder will not be filed",
        "stub",
        "todo",
        "tbd",
        "n/a",
        "na",
        "none",
        "no description",
        "description",
        "empty",
        "test",
        "testing",
        "bug",
        "bug report",
        "issue",
        "report",
        "описание",
        "нет описания",
        "заглушка",
        "тест",
        "баг",
        "багрепорт",
    }
)


def _validate_bug_report_args(title: str, description: str) -> None:
    """Mechanical guard on the tester's create_bug_report arguments.

    Raises ValueError (→ ModelRetry via _run_tool) when the arguments are
    empty, degenerately short or a template stub: a degraded-model call
    must never become a real task (the #f668795c incident — title=
    "placeholder", description="placeholder - will not file" reached the
    queue as a phantom bug report). The retry tells the model to re-call
    the tool with actual content; nothing is created in between."""
    if not title.strip():
        raise ValueError(
            "create_bug_report: title is empty — repeat the call with a "
            "short imperative summary of the defect."
        )
    desc = description.strip()
    if not desc:
        raise ValueError(
            "create_bug_report: description is empty — repeat the call "
            "with a description of what is wrong, where (files/lines) and "
            "how it manifests."
        )
    normalized = re.sub(r"\s+", " ", desc.lower()).strip(" .!?,;:'\"`()[]<>-*—–…~")
    # A second view with punctuation between words turned into spaces, so
    # "placeholder - will not file" matches its dash-free stub entry (n/a
    # keeps its own entry in both spellings).
    collapsed = re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", normalized)).strip()
    if normalized in _REPORT_DESC_STUBS or collapsed in _REPORT_DESC_STUBS:
        raise ValueError(
            f"create_bug_report: description {description!r} is a "
            "placeholder, not a bug report — repeat the call with a real "
            "description of the defect, or do not file a report at all."
        )
    if len(desc) < REPORT_DESC_MIN_CHARS:
        raise ValueError(
            f"create_bug_report: description is too short ({len(desc)} "
            f"chars, minimum {REPORT_DESC_MIN_CHARS}) — describe what is "
            "wrong, where (files/lines) and how it manifests."
        )


def _create_tester_bug_report(deps: TesterDeps, title: str, description: str) -> str:
    """Body of the tester's create_bug_report tool (the builder registers
    a thin wrapper that runs this via `_run_tool`, so a ValueError from the
    validation below becomes a ModelRetry prompt).

    Validates the arguments mechanically first — a degraded-model stub call
    is refused before anything is created — then files the report with a
    dependency on the verified task: it is not promoted until that task is
    COMPLETED and (under worktree isolation) merged, so the fix agent gets a
    worktree where the observed defect actually exists (the c8623e0c
    incident: a fix agent editing pyproject "blindly"). A task completed as
    FAILED after the fix-round cap is COMPLETED too, so the gate resolves on
    that path as well."""
    _validate_bug_report_args(title, description)
    task_id = deps.task_id
    origin = (
        f"\n\nOrigin: filed by the tester of task #{task_id} — the defect"
        " was observed in that task's verification environment"
    )
    if (
        deps.root.resolve()
        == (deps.manager.storage.root / WORKTREES_SUBDIR / task_id).resolve()
    ):
        origin += f" (its worktree, branch {branch_for(task_id)})"
    origin += "."
    bug, text = _create_report_task(
        deps,
        title,
        description + origin,
        kind=TaskKind.BUG,
        creator="tester",
        depends_on=[task_id],
    )
    return text + _deps_suffix(bug)


# Context discipline of the goal injection: the system prompt carries only
# the title and the first ~160 chars of each description (1–2 lines) — the
# full text stays behind read_goal, like todo lists stay behind their own
# compact rendering. There are deliberately few active goals, but a roadmap
# description can be a couple of paragraphs; never pour it into the prompt.
_GOAL_PROMPT_CAP = 160


def goals_instructions(active: list[Goal]) -> str | None:
    """The compact "active goals" block for the research agent's dynamic
    instructions (None when there are no active goals — the block is then
    excluded from the request entirely, same contract as
    todo_instructions).

    Registered as DYNAMIC instructions (evaluated per model request), so a
    goal created or updated mid-run by this very agent (create_goal /
    update_goal) is visible to the next request of the same activation —
    run-level instructions freeze at `agent.iter` start and would miss it.
    Only status=active goals are listed: done/archived ones leave the
    context (and the agent's planning surface) as soon as they are closed.
    """
    if not active:
        return None
    lines = [
        "# Product goals (current roadmap)",
        "",
        "Long-lived goals the user is developing this project towards. Plan",
        "any roadmap-adjacent work AGAINST them; details via read_goal:",
        "",
    ]
    lines.extend(f"- {g.summary_line(_GOAL_PROMPT_CAP)}" for g in active)
    lines.append(
        "\nWhen your work serves one of these goals, say so explicitly in "
        "the answer (a reference to a specific goal) and link any task you "
        "create to that goal via its goal_id."
    )
    lines.extend(_goal_landing_instructions())
    return "\n".join(lines)


def _goal_landing_instructions() -> list[str]:
    """The "iterative goal landing" subsection of the goals block.

    Documents the wave pattern for goals a single research run cannot
    land (milestones, multi-part features): first wave of development
    tasks, then a closing research task that depends on the whole wave
    and carries the retrospective brief for the next wave. The whole
    chain rides on ordinary mechanics — pending_input promotion, the
    dependency gate and the 30 s unblock poll — so this is policy, not
    a new code path. The stop criterion (no closing task) is what
    closes the goal, hence it is stated as a hard rule.
    """
    return [
        "",
        "## Iterative goal landing (waves)",
        "",
        "A goal too large for one iteration (a milestone, a multi-part",
        "feature) is advanced in WAVES; the train wires itself with",
        "ordinary dependencies and promotes automatically. When the user",
        "explicitly asked you to land/achieve a goal, the task creation",
        "below is part of that request, not freelancing:",
        "1. Create the first wave of development tasks",
        "   (create_bug_report / create_feature_request), each with the",
        "   goal's goal_id, chained via depends_on where order/overlap",
        "   matters.",
        "2. Last, create a closing create_research_task on the SAME goal",
        "   with depends_on on EVERY wave task; its description is the",
        '   retrospective brief: "Continue goal <goal_id>: read the goal',
        "   (read_goal), the status and results of the completed tasks",
        "   (search_task_history, read_file their transcripts), assess how",
        "   far the goal advanced, form the next wave of tasks that became",
        "   clear/available after this iteration, and again close the chain",
        "   with the same kind of research task. If the goal is achieved or",
        '   the next wave is not needed — do NOT create the closing task."',
        "Rules: each wave is a separate research task with a FRESH context",
        "— the closing brief must itself order state restoration (read_goal",
        "+ search_task_history + reading the completed tasks), never rely",
        "on the previous run's memory. Stop criterion: when the goal is",
        "achieved, do NOT create the closing task — the chain and the goal",
        "close by themselves; keep a wave counter in the brief/title and",
        "cap the waves (e.g. 5) to rule out an endless conveyor. With the",
        "agent_creates_drafts setting ON every created task is a DRAFT and",
        "never enters the queue by itself — the train does not close",
        "automatically; say explicitly that each draft needs the user's",
        "manual confirmation.",
    ]


def task_goal_block(goal: Goal) -> str:
    """The compact per-task goal block injected into a coding agent's
    dynamic instructions when its task has a linked goal (`task.goal_id`).

    Context discipline mirrors goals_instructions: the `description` (the
    short 1–2-line summary) enters the block IN FULL, but the detailed
    `notes` markdown never does — that stays behind the read_goal tool,
    which the coder's variant serves for exactly this one goal."""
    lines = [
        "# Task goal",
        "",
        "This task is linked to a product goal — keep the work aligned",
        "with it (its id lets you reference the goal in the answer):",
        "",
        f"- #{goal.id} ({goal.type.value}, {goal.status.value}): {goal.title}",
    ]
    if goal.description.strip():
        lines.append(f"  {goal.description.strip()}")
    lines.append(
        "\nFull details of this goal (the detailed `notes`, sub-goals, the"
        "\nother linked tasks) are available via the read_goal tool — call"
        "\nit with no arguments before planning against the goal."
    )
    return "\n".join(lines)


def goals_dynamic_instructions(ctx: RunContext[AgentDeps]) -> str | None:
    """Dynamic instructions hook, registered on the coding agent for ALL
    kinds and recomputed for every model request:

    - RESEARCH tasks get the roadmap-wide active-goals block
      (goals_instructions) — the task's own goal, if any, is visible
      there already, so no per-task duplication.
    - BUG/FEATURE tasks with a linked goal get the compact per-task
      "Task goal" block (task_goal_block); without a linked goal they
      yield None — a coding agent without a goal stays goal-free.
      `task.goal_id` is fixed at activation, so the block is stable
      within a run and the prefix cache is untouched.
    """
    task = ctx.deps.manager.get(ctx.deps.task_id)
    if task.kind is TaskKind.RESEARCH:
        return goals_instructions(ctx.deps.manager.goals.active())
    if task.goal_id is None:
        return None
    goal = ctx.deps.manager.goals.goals.get(task.goal_id)
    if goal is None:
        # Linked goal deleted mid-flight: degrade silently to no block
        # (the link is stale metadata, never worth crashing a run).
        return None
    return task_goal_block(goal)


def _list_goals(deps: AgentDeps, include_done: bool = False) -> str:
    """Compact listing of the goal registry for the research agent.

    Active goals first; done/archived ones only on explicit request (the
    caller usually plans forward, not backward). One line per goal — the
    same summary_line primitive the system prompt uses, so the listing
    stays cheap even when the registry grows."""
    goals = sorted(
        deps.manager.goals.goals.values(), key=lambda g: ensure_aware(g.created_at)
    )
    if not include_done:
        goals = [g for g in goals if g.status is GoalStatus.ACTIVE]
    if not goals:
        return "No goals in the registry yet (create one with create_goal)."
    lines = [g.summary_line(160) for g in goals]
    if include_done:
        return "All goals:\n" + "\n".join(lines)
    hidden = len(deps.manager.goals.goals) - len(goals)
    suffix = (
        f"\n(+{hidden} done/archived not shown; call list_goals again with include_done=True.)"
        if hidden
        else ""
    )
    return "\n".join(lines) + suffix


def _read_goal(deps: AgentDeps, goal_id: str) -> str:
    """Full goal details for the research agent: description (untruncated),
    the detailed notes, decomposition (parent/children), linked tasks with
    their live status. Raises ValueError (→ ModelRetry via _run_tool) on an
    unknown id."""
    try:
        goal = deps.manager.goals.get(goal_id.strip())
    except KeyError:
        known = ", ".join(sorted(deps.manager.goals.goals)) or "(none)"
        raise ValueError(f"unknown goal id: {goal_id}. Known goals: {known}") from None
    store = deps.manager.goals
    lines = [
        f"Goal #{goal.id} ({goal.type.value}, {goal.status.value}): {goal.title}",
        f"Created {goal.created_at:%Y-%m-%d}, updated {goal.updated_at:%Y-%m-%d}",
    ]
    if goal.description.strip():
        lines += ["", "Description:", goal.description.strip()]
    if goal.notes.strip():
        lines += ["", "Notes:", goal.notes.strip()]
    if goal.parent_id is not None:
        parent = store.goals.get(goal.parent_id)
        label = (
            f"#{parent.id} {parent.title_display}"
            if parent
            else f"#{goal.parent_id} (deleted)"
        )
        lines.append(f"\nParent goal: {label}")
    children = store.children(goal.id)
    if children:
        lines.append("\nSub-goals:")
        lines.extend(f"- {c.summary_line()}" for c in children)
    linked = sorted(
        (t for t in deps.manager.tasks.values() if t.goal_id == goal.id),
        key=lambda t: ensure_aware(t.created_at),
    )
    if linked:
        lines.append("\nLinked tasks:")
        for t in linked:
            lines.append(
                f"- #{t.id} ({t.kind.value}, {t.status.value}): {t.title_display}"
            )
    return "\n".join(lines)


def _read_linked_goal(deps: AgentDeps, goal_id: str | None = None) -> str:
    """Body of the CODING agent's read_goal tool: the full detail of the
    goal linked to THIS task — the same rendering as the research agent's
    _read_goal (description, notes, decomposition, linked tasks), but
    deliberately SCOPED. Without arguments it reads `task.goal_id`; an
    explicitly passed goal_id must MATCH it. Raises ValueError (→
    ModelRetry via _run_tool) when the task has no linked goal or when a
    foreign goal id is passed — a coding agent never browses the goal
    registry (no list_goals) and never reads other goals."""
    task = deps.manager.get(deps.task_id)
    if task.goal_id is None:
        raise ValueError(
            "this task has no linked goal — read_goal serves only the goal"
            " attached to the current task (see the Task goal block); there"
            " is no goal registry access from a coding task."
        )
    if goal_id is not None and goal_id.strip() and goal_id.strip() != task.goal_id:
        raise ValueError(
            f"goal_id {goal_id.strip()!r} does not match this task's linked"
            f" goal ({task.goal_id}) — a coding agent can only read its own"
            " task's goal (call read_goal with no arguments)."
        )
    return _read_goal(deps, task.goal_id)


# The rule every principle tool carries — in the description AND in the tool
# output, so it survives even when the model never re-reads its schema.
# Status is a HUMAN decision (see PrincipleStatus/PrincipleStore): an agent
# never moves a status on its own initiative, only as a verbatim
# transcription of the user's explicit answer.
_PRINCIPLE_STATUS_RULE = (
    "Status rule: a principle's status changes ONLY as a verbatim"
    " transcription of the user's explicit answer — the user's own words"
    " and decision. Never propose, choose or apply a status change on your"
    " own initiative, and never infer one from your own analysis."
)


def _list_principles(
    deps: AgentDeps | TesterDeps, include_deprecated: bool = False
) -> str:
    """Compact listing of the architecture-principle registry for the
    research agent: one `summary_line` per principle (id / status /
    title), creation order. Deprecated ones only on explicit request.
    Raises nothing: an empty registry is a normal answer, a vanished or
    corrupted file just does not list."""
    store = deps.manager.principles
    principles = store.listing(include_deprecated=include_deprecated)
    if not principles:
        return "No architecture principles in the registry yet."
    lines = [p.summary_line() for p in principles]
    if include_deprecated:
        text = "All architecture principles:\n" + "\n".join(lines)
    else:
        hidden = len(store.principles) - len(principles)
        suffix = (
            f"\n(+{hidden} deprecated not shown; call list_principles again"
            " with include_deprecated=True.)"
            if hidden
            else ""
        )
        text = "\n".join(lines) + suffix
    return text + "\n\n" + _PRINCIPLE_STATUS_RULE


def _read_principle(deps: AgentDeps | TesterDeps, principle_id: str) -> str:
    """Full principle details for a run agent (research / coding / tester):
    status, dates and the complete body text (markdown — the rule, its
    rationale, the exceptions). Raises ValueError (→ ModelRetry via
    _run_tool) on an unknown id; a hand-deleted file has already dropped
    out of the store at load, so it reads here as an unknown id, never a
    crash."""
    store = deps.manager.principles
    try:
        principle = store.get(principle_id.strip())
    except KeyError:
        known = ", ".join(sorted(store.principles)) or "(none)"
        raise ValueError(
            f"unknown principle id: {principle_id}. Known principles: {known}"
        ) from None
    lines = [
        f"Principle #{principle.id} ({principle.status.value}): {principle.title}",
        f"Created {principle.created_at:%Y-%m-%d}, updated {principle.updated_at:%Y-%m-%d}",
    ]
    if principle.body.strip():
        lines += ["", principle.body.strip()]
    else:
        lines += ["", "(no body recorded yet — the principle is title-only)"]
    lines.append("")
    lines.append(_PRINCIPLE_STATUS_RULE)
    return "\n".join(lines)


def _parse_principle_status(value: str) -> PrincipleStatus:
    """Parse a principle status coming from the model; a bad value raises
    ValueError (→ ModelRetry via _run_tool) naming the valid ones — the
    same fixable-mistake contract as the goal-status parser above."""
    normalized = value.strip().lower()
    try:
        return PrincipleStatus(normalized)
    except ValueError:
        valid = ", ".join(s.value for s in PrincipleStatus)
        raise ValueError(
            f"invalid principle status: {value!r} — expected one of: {valid}"
        ) from None


#: The refusal _update_principle returns (as ValueError → ModelRetry) when
#: the call carries no verbatim user answer: a status/wording move is a
#: HUMAN decision (see PrincipleStatus / PrincipleStore.update_status) —
#: the agent proposes (via ask_clarifying_question), the user decides, the
#: agent transcribes. Never the other way round.
_PRINCIPLE_TRANSCRIPTION_REFUSAL = (
    "update_principle refused: a principle's status or wording changes"
    " ONLY as a verbatim transcription of the user's explicit answer."
    " First ask the user via ask_clarifying_question (or act on their"
    " direct instruction), then call update_principle again with their"
    " answer — their own words and decision — in `user_answer`."
    " Your own analysis, proposal or recommendation never justifies a"
    " change."
)


def _update_principle(
    deps: AgentDeps,
    principle_id: str,
    *,
    user_answer: str,
    status: str | None = None,
    title: str | None = None,
    body: str | None = None,
) -> str:
    """Agent-side change of ONE principle's lifecycle state and/or wording
    (research role only, stage 3 of the principles feature — the review
    cycle).

    The TRANSCRIPTION RULE is structural here, not just prose: `user_answer`
    (the verbatim user answer to the agent's ask_clarifying_question or the
    user's direct instruction) is REQUIRED and must be non-empty — an
    otherwise-valid call without it is refused (ValueError → ModelRetry),
    so the agent can never move a status on its own initiative. The
    intended moves are proposed→accepted (the user confirms a proposal),
    accepted→under_review (the user opens a revision) and →deprecated (the
    user retires the rule); any explicit user decision is transcribed as
    given — the store itself never second-guesses.

    `status`/`title`/`body` are optional; a blank `title` is treated as
    absent (the same no-op guard as _update_goal). Raises ValueError (→
    ModelRetry via _run_tool) for an unknown id, a bad status, a missing
    user answer and a no-op call. Content goes through PrincipleStore.update
    (the tracked file), status through update_status (the gitignored
    sidecar) — a status move never dirties a team's checkout. Every change
    is logged as a service event with the user's answer excerpt — the user
    sees every agent-made principle change, never silently."""
    answer = (user_answer or "").strip()
    if not answer:
        raise ValueError(_PRINCIPLE_TRANSCRIPTION_REFUSAL)
    store = deps.manager.principles
    principle_id = principle_id.strip()
    try:
        store.get(principle_id)
    except KeyError:
        known = ", ".join(sorted(store.principles)) or "(none)"
        raise ValueError(
            f"unknown principle id: {principle_id}. Known principles: {known}"
        ) from None
    parsed_status = _parse_principle_status(status) if status is not None else None
    new_title = title.strip() if isinstance(title, str) and title.strip() else None
    new_body = body if isinstance(body, str) and body.strip() else None
    if parsed_status is None and new_title is None and new_body is None:
        raise ValueError(
            "update_principle: nothing to change — pass a status and/or"
            " title/body, plus the user's verbatim answer in `user_answer`."
        )
    changes: list[str] = []
    if new_title is not None or new_body is not None:
        fields: dict[str, object] = {}
        if new_title is not None:
            fields["title"] = new_title
            changes.append("формулировка")
        if new_body is not None:
            fields["body"] = new_body
            changes.append("текст")
        store.update(principle_id, **fields)
    if parsed_status is not None:
        store.update_status(principle_id, parsed_status)
        changes.append(f"статус → {parsed_status.value}")
    principle = store.get(principle_id)
    excerpt = answer if len(answer) <= 120 else answer[:119] + "…"
    log_service_event(
        deps,
        "principle",
        f"принцип [{principle.id}] «{principle.title_display}»: "
        f"{', '.join(changes)} (по ответу пользователя: «{excerpt}»)",
    )
    return (
        f"Principle [{principle.id}] updated ({', '.join(changes)}); "
        f"current state: ({principle.status.value}) {principle.title_display}."
        f" Transcribed from the user's answer: «{excerpt}»"
    )


#: The refusal _create_principle returns (as ValueError → ModelRetry) when
#: the call carries no verbatim user request: creating a registry entry is
#: a HUMAN decision, exactly like a status move (see
#: _PRINCIPLE_TRANSCRIPTION_REFUSAL) — the agent proposes, the user
#: decides, the agent transcribes. Never the other way round.
_PRINCIPLE_CREATION_REFUSAL = (
    "create_principle refused: a principle is CREATED only on the user's"
    " explicit request. First ask the user via ask_clarifying_question"
    " (or act on their direct instruction), then call create_principle"
    " again with their request — verbatim — in `user_request`. Your own"
    " analysis, proposal or recommendation never justifies a creation."
)


def _create_principle(
    deps: AgentDeps,
    *,
    title: str,
    user_request: str,
    body: str | None = None,
) -> str:
    """Agent-side creation of ONE new principle in the team registry
    (research role only, alongside update_principle's review cycle).

    Two structural guards mirror _update_principle's transcription rule:

    - `user_request` (the user's verbatim request for a new principle)
      is REQUIRED and must be non-empty — an otherwise-valid call
      without it is refused (ValueError → ModelRetry), so the agent can
      never grow the registry on its own initiative.
    - `title` is REQUIRED and non-empty — a blank title is a fixable
      mistake, not a silent "Untitled principle" fallback.

    The write goes through `deps.manager.principles.create(...)` — the
    LIVE store of the TUI manager's checkout, never the agent's own
    file operations in a worktree (a worktree-local registry file is
    lost on merge; only the real store persists). The new principle
    starts PROPOSED (the store's default) and is NOT in force until the
    user confirms it — that confirmation stays with update_principle
    (status=accepted), this tool never automates it. A duplicate title
    is NOT an error (the registry enforces no uniqueness), but the
    result lists every existing principle with the same title (id +
    title) so the agent can notice and surface the duplication to the
    user. Every creation is logged as a service event with the user's
    request excerpt — the user sees every agent-made principle change,
    never silently."""
    request = (user_request or "").strip()
    if not request:
        raise ValueError(_PRINCIPLE_CREATION_REFUSAL)
    store = deps.manager.principles
    new_title = (title or "").strip()
    if not new_title:
        raise ValueError(
            "create_principle: a non-empty `title` is required — a new"
            " principle cannot be created untitled. Pass the principle's"
            " rule as a short imperative title (the full text goes to"
            " `body`)."
        )
    new_body = body if isinstance(body, str) and body.strip() else ""
    duplicates = [p for p in store.principles.values() if p.title == new_title]
    principle = store.create(new_title, body=new_body)
    excerpt = request if len(request) <= 120 else request[:119] + "…"
    log_service_event(
        deps,
        "principle",
        f"создан принцип [{principle.id}] «{principle.title_display}» "
        f"(статус: proposed, по запросу пользователя: «{excerpt}»)",
    )
    result = (
        f"Principle [{principle.id}] created with status `proposed`: "
        f"«{principle.title_display}». It is NOT in force yet — the user "
        f"confirms it through update_principle (status=accepted) as an "
        f"explicit decision."
    )
    if duplicates:
        listing = "; ".join(f"[{p.id}] «{p.title_display}»" for p in duplicates)
        result += (
            f" WARNING — existing principle(s) with the same title: "
            f"{listing}. Surface this duplication to the user: they may "
            f"want to update the existing principle instead."
        )
    return result


_GOAL_TYPES = ", ".join(t.value for t in GoalType)
_GOAL_STATUSES = ", ".join(s.value for s in GoalStatus)


def _parse_goal_type(value: str) -> GoalType:
    normalized = value.strip().lower()
    try:
        return GoalType(normalized)
    except ValueError:
        raise ValueError(
            f"invalid goal type: {value!r} — expected one of: {_GOAL_TYPES}"
        ) from None


def _parse_goal_status(value: str) -> GoalStatus:
    normalized = value.strip().lower()
    try:
        return GoalStatus(normalized)
    except ValueError:
        raise ValueError(
            f"invalid goal status: {value!r} — expected one of: {_GOAL_STATUSES}"
        ) from None


def _create_goal(
    deps: AgentDeps,
    title: str,
    description: str = "",
    notes: str = "",
    goal_type: str = GoalType.IDEA.value,
    parent_id: str | None = None,
) -> str:
    """Agent-side goal creation (research role only).

    `description` is the SHORT 1–2-line summary injected into the system
    prompt (trimmed to _GOAL_PROMPT_CAP=160 chars there); `notes` is the
    detailed free-form (markdown) description the agent reads ONLY via
    read_goal — it never enters the system prompt. Raises ValueError
    (→ ModelRetry via _run_tool) for a bad type or an unknown parent id.
    Every agent-made change is logged as a service event in the task's
    chat — never silent."""
    parsed_type = _parse_goal_type(goal_type)
    goal = deps.manager.goals.create(
        title,
        description=description,
        notes=notes,
        parent_id=parent_id,
        origin="agent",
    )
    goal.type = parsed_type
    goal.touch()
    deps.manager.goals.save(goal)
    note = f"цель {goal.title_display} ({goal.id}) создана агентом: {goal.type.value}"
    if parent_id:
        note += f", подцель #{parent_id}"
    log_service_event(deps, "goals", note)
    return (
        f"Goal #{goal.id} ({goal.type.value}) created: {goal.title_display}.\n"
        "Link the tasks that serve it via create_bug_report / "
        "create_feature_request / create_research_task with goal_id."
    )


def _update_goal(
    deps: AgentDeps,
    goal_id: str,
    *,
    title: str | None = None,
    description: str | None = None,
    notes: str | None = None,
    goal_type: str | None = None,
    status: str | None = None,
    parent_id: str | None = None,
) -> str:
    """Agent-side partial goal update (research role only).

    Only the explicitly passed fields change; `parent_id=""` detaches the
    goal from its parent. `description` is the SHORT 1–2-line summary that
    enters the system prompt (trimmed to 160 chars there); `notes` is the
    detailed free-form (markdown) description the agent reads ONLY via
    read_goal — it never enters the system prompt. Raises ValueError
    (→ ModelRetry via _run_tool) for an unknown goal id, bad enum values,
    unknown parent or a cycle in the decomposition. The change is logged
    as a service event — never silent."""
    goal_id = goal_id.strip()
    if goal_id not in deps.manager.goals:
        raise ValueError(f"unknown goal id: {goal_id}")
    fields: dict[str, object] = {}
    changes: list[str] = []
    if title is not None and title.strip():
        fields["title"] = title.strip()
        changes.append("название")
    if description is not None:
        fields["description"] = description.strip()
        changes.append("описание")
    if notes is not None:
        fields["notes"] = notes.strip()
        changes.append("заметки")
    if goal_type is not None:
        parsed_type = _parse_goal_type(goal_type)
        fields["type"] = parsed_type
        changes.append(f"тип → {parsed_type.value}")
    if status is not None:
        parsed_status = _parse_goal_status(status)
        fields["status"] = parsed_status
        changes.append(f"статус → {parsed_status.value}")
    if parent_id is not None:
        fields["parent_id"] = parent_id
        changes.append(
            "привязана к родителю #" + parent_id.strip()
            if parent_id.strip()
            else "отделена от родителя"
        )
    if not fields:
        raise ValueError(
            "update_goal: nothing to change — pass at least one field "
            "(title, description, notes, goal_type, status, parent_id)."
        )
    goal = deps.manager.goals.update(goal_id, **fields)
    log_service_event(
        deps,
        "goals",
        f"цель {goal.title_display} ({goal.id}) уточнена агентом: {', '.join(changes)}",
    )
    return (
        f"Goal #{goal.id} updated ({', '.join(changes)}). "
        f"Current state: ({goal.type.value}, {goal.status.value}) "
        f"{goal.title_display}."
    )


#: Turns (model requests of the run) that still get the FULL notice text.
SUBAGENT_NOTICE_FULL_TURNS = 3
#: Last turn (model request of the run) that gets ANY notice text; after
#: it the block disappears entirely — both states, including "slots used".
SUBAGENT_NOTICE_LAST_TURN = 8


def subagent_notice(
    limit: int, used: int = 0, *, role: AgentRole, turn: int = 1
) -> str | None:
    """The run's delegation note as a prompt block, STATE- and TURN-aware.

    `limit` is the run's TOTAL delegate_research budget (the project's
    `subagents_coder`/`subagents_researcher` setting) and `used` how many
    of its slots the run has currently spent (`SubagentGate.used`, read
    per request by the supplier `build_agent` wires) — a refund for a
    failed spawn lowers `used` again, so the standing reminder can
    reappear mid-run. `turn` is the run's request counter (ONE supplier
    call = ONE outgoing model request; `build_agent` counts it in its
    closure) — the DECAY PROFILE is keyed on it:

    - turns 1–3 → the FULL text (the standing "N calls left this run"
      reminder, or the "slots used" note when the budget is already
      spent). The early turns are where delegation actually happens:
      an archive analysis (1321 tasks, 27 delegations) put 52% of the
      calls on turn 1 and ~90% within the first three turns.
    - turns 4–8 → a SHORT one-line version with the same meaning
      (remaining slots / budget spent). Past turn 3 the reminder has
      done its job — the tool has been either used or consciously
      skipped — and the full text started to read as nagging (the
      #9c5b23de transcript: the agent re-argued "delegation not needed"
      against the constant ~76-token block on every request).
    - turn > 8 → None for BOTH states, including "slots used — further
      delegation is unavailable": after the window the repeated
      extinguisher is deliberate noise (a late retry attempt gets the
      plain-text refusal from `run_delegate_tool` itself, which damps
      further attempts), so no permanent reminder is kept.

    Text states within a turn:

    - limit <= 0 → None: the feature is off, no block at all (the
      TailInjectionModel passes the request through untouched).
    - used < limit → the "N calls left this run" reminder (N =
      remaining; the wording names the PER-RUN BUDGET explicitly — an
      earlier "you have N available" phrasing read as a renewable
      resource and the agent of the a7be0f94 transcript burned real
      reasoning reconciling it with the budget semantics). Without it
      the feature is effectively invisible: a tool
      that merely EXISTS in the schema went uncalled across a whole
      119-task benchmark run (drcode-bench, slots enabled), while a
      standing reminder of the real budget in the live context does get
      acted on.
    - used >= limit → the "slots used" note. Once the budget is spent,
      the standing reminder is pure noise: the model kept
      re-discussing it on every remaining request of a 78-message run
      (the a7be0f94 transcript — both calls spent by message 4, the
      reminder re-acknowledged in thinking for 50+ more requests, part
      of it leaking into visible output). The explicit "further
      delegation is unavailable" line is preferred over dropping the
      block entirely while still inside the window: it visibly
      extinguishes retry attempts and matches the plain-text refusal
      `run_delegate_tool` returns.

    All texts go to the TAIL of every model request
    (`agent_model.TailInjectionModel`, wired by `build_agent`), never
    into the leading system zone — that zone is the cached prefix, and a
    per-request reminder there would invalidate it on every request. The
    decay profile changes the tail a few times per run (full → short →
    gone, plus the state flips), but each change still invalidates only
    the small trailing zone. The refund flicker stays as before: a
    FAILED spawn refunds its slot (capped, see
    `subagents.MAX_SLOT_REFUNDS_PER_RUN`), lowering `used` again — the
    note flips BACK to the "N calls left" text within whatever turn
    window is still open. That flicker is the point (the model must
    hear the truthful budget after a refund); it is bounded by the
    refund cap.

    Both long texts stay SHORT on purpose — they are repeated on every
    request inside the window, so they buy their keep as a pointer to
    the triggers, not as a second copy of the tool description (which
    the model sees in the schema and the system prompt already). `role`
    picks the WRITE/GREP counterpart of the full text: the research role
    documents rather than edits."""
    if limit <= 0:
        return None
    if turn > SUBAGENT_NOTICE_LAST_TURN:
        return None
    if used >= limit:
        if turn <= SUBAGENT_NOTICE_FULL_TURNS:
            if limit == 1:
                return (
                    "The delegate_research slot of this run is used "
                    "— further delegation is unavailable. "
                    "Continue with direct reads."
                )
            return (
                f"All {limit} delegate_research slots of this run are used "
                "— further delegation is unavailable. Continue with direct reads."
            )
        return (
            "All delegate_research slots of this run are used "
            "— further delegation is unavailable."
        )
    remaining = limit - used
    call_word = "call" if remaining == 1 else "calls"
    if turn <= SUBAGENT_NOTICE_FULL_TURNS:
        verb = "document" if role is AgentRole.RESEARCH else "edit"
        return (
            f"You have {remaining} delegate_research {call_word} left this run "
            f"(of {limit} total) — a TOTAL budget per run; a FAILED call "
            "(error/timeout) returns its slot, max 2 refunds per run. Free "
            "context for wide-but-shallow reading (map call sites, recon over "
            f">3-5 files, survey a subsystem first). Read only the files you "
            f"will {verb} yourself."
        )
    return (
        f"You have {remaining} delegate_research {call_word} left this run "
        "— a TOTAL per-run budget."
    )


def todo_fingerprint(todos: list[TodoItem]) -> str:
    """A stable equality fingerprint of a checklist state (text + done flag
    per item, in order). Used by `todo_instructions` to detect "the list is
    unchanged since the last full injection" — the trigger for the
    degenerate-case stub. A plain deterministic string, not a hash: the
    lists are tiny and the comparison is per model request."""
    return repr([(item.text, item.done) for item in todos])


_TODO_COMPLETE_STUB = (
    "Your todo checklist is complete (all items checked off) — do not "
    "reopen items; finish the task."
)


def todo_instructions(task: Task) -> str | None:
    """The task's current checklist state as a prompt block (feature tasks
    with a non-empty list only — nothing else has todo tools or a
    checklist).

    This is the key anti-"forgot the list" measure. The block is injected
    at the TAIL of every model request of the coding agent (a synthetic
    last message, see `agent_model.TailInjectionModel` — the pipeline
    supplies the live supplier at activation), recomputed from the task's
    CURRENT state: the model sees the live list on the very first request
    after a `todo_create`/`todo_update` call within the same uninterrupted
    run, not only after a restart or a compaction.

    DEGENERATE CASE (the context-economy criterion): the FULL block is
    injected only while it can still buy something — unchecked items
    present, or the list changed since the last full injection (checked
    off, reopened, items added/removed — the fingerprint in
    `task.todos_injected_fingerprint` differs). Once the checklist is
    fully closed AND unchanged, the remaining requests of the run get a
    ONE-LINE "checklist complete — do not reopen items" stub instead: a
    constant ~50–150-token per-request spend for a list that will not
    change is work in the void, and a default-on mechanism must never
    burn context without a chance of a return. Reopening an item (or
    creating/replacing the list) changes the state, so the full block
    comes back immediately.

    Deliberately the TAIL, not dynamic instructions: those render into the
    leading system messages, and a mid-activation checklist mutation there
    would invalidate the server-side prefix cache almost entirely (the
    #a0a55d3d incident). The tail wrapper copies the outgoing request and
    appends the block as a synthetic message — the injected copy never
    reaches the persisted transcript (the "instructions never touch the
    transcript" rule). The list itself lives in `task.todos`; if it were
    only prompt material, an interrupted attempt or a compaction could
    drop it (the compaction summary carries it too — see
    `core/pipeline_compaction`)."""
    if task.kind is not TaskKind.FEATURE or not task.todos:
        return None
    unchecked = len(task.unchecked_todos)
    fingerprint = todo_fingerprint(task.todos)
    if unchecked == 0 and task.todos_injected_fingerprint == fingerprint:
        # Fully closed and unchanged since the last full injection: the
        # stub is all the model still needs.
        return _TODO_COMPLETE_STUB
    task.todos_injected_fingerprint = fingerprint
    lines = [
        "# Task checklist (current state)",
        "",
        "Your todo checklist for this task, as it stands right now:",
        "",
        render_todos(task.todos),
        "",
        (
            f"{unchecked} of {len(task.todos)} items are unchecked. Keep the "
            "list accurate with todo_update: check an item off immediately "
            "after finishing it, before starting the next one. Do not finish "
            "the task while items remain unchecked unless the user "
            "explicitly dropped them."
        ),
    ]
    return "\n".join(lines)


def load_agents_md(root: Path) -> str:
    """Return the project's AGENTS.md content, or an empty string if absent."""
    try:
        return (root / "AGENTS.md").read_text(encoding="utf-8")
    except OSError:
        return ""


# -- mark_unneeded: selective context eviction ---------------------------------


def _tool_calls_by_id(messages: list[ModelMessage]) -> dict[str, ToolCallPart]:
    """Every tool-call part of a (live) transcript, keyed by tool_call_id
    (insertion order preserved — callers pick the MOST RECENT match)."""
    calls: dict[str, ToolCallPart] = {}
    for msg in messages:
        if not isinstance(msg, ModelResponse):
            continue
        for part in msg.parts:
            if isinstance(part, ToolCallPart):
                calls[part.tool_call_id] = part
    return calls


def _returned_call_ids(messages: list[ModelMessage]) -> dict[str, str]:
    """tool_call_id -> tool_name for every completed tool return in the
    transcript (a call without a return has nothing to evict yet)."""
    returns: dict[str, str] = {}
    for msg in messages:
        if not isinstance(msg, ModelRequest):
            continue
        for part in msg.parts:
            if isinstance(part, ToolReturnPart):
                returns[part.tool_call_id] = part.tool_name
    return returns


def _call_args(part: ToolCallPart) -> dict[str, Any] | None:
    """The parsed args dict of a tool call (None when unparsable)."""
    args = part.args
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            return None
    return args if isinstance(args, dict) else None


def _call_path_arg(part: ToolCallPart) -> str | None:
    """The `path` argument of a tool call (None when it has none) — the
    args ride in the sibling part of the same ModelResponse, which is what
    makes the path-based selector possible (the model never has to quote
    tool_call_ids)."""
    args = _call_args(part)
    if not args:
        return None
    path = args.get("path")
    return path if isinstance(path, str) and path.strip() else None


def _call_label(part: ToolCallPart) -> str:
    """A short human/model-readable identification of a tool call: the
    tool name plus, when present, its path/pattern argument."""
    args = _call_args(part) or {}
    for key in ("path", "pattern", "query", "url", "command"):
        value = args.get(key)
        if isinstance(value, str) and value.strip():
            return f"{part.tool_name}({key}={value.strip()!r})"
    return part.tool_name


def _fmt_approx_tokens(n: int) -> str:
    """A short ≈figure for a token count: "420" below a thousand, "4.2k"
    above (the trailing ".0" is trimmed — 18000 renders as "18k")."""
    if n < 1000:
        return str(n)
    return f"{n / 1000:.1f}".rstrip("0").rstrip(".") + "k"


def _mark_unneeded(
    ctx: RunContext[AgentDeps],
    paths: list[str] | None = None,
    tool_name: str = "",
) -> str:
    """Record "this tool result's content is no longer needed" marks.

    Nothing is removed at mark time — the pipeline collapses all marked
    results in one batch later (see drcode.eviction). Selectors, freely
    combinable in one call:

    - ``paths`` given: for EACH listed path, the most recent tool call
      whose `path` argument matches (read_file re-reads included) —
      marks a whole reading session in one shot;
    - ``tool_name`` given: EVERY completed result of that tool (the
      "the grep hits are stale now" case); ``mark_unneeded`` itself is
      never a target — its own results are one-liners;
    - nothing given: the most recent completed tool result (the "read
      it, extracted what I needed, moving on" case).

    Per-item misses (a path with no completed result, an unknown tool
    name) are listed in the answer instead of failing the call; the call
    raises ValueError (→ ModelRetry) only when NOTHING matched at all,
    so the model corrects itself instead of silently marking nothing."""
    messages: list[ModelMessage] = list(ctx.messages)
    returns = _returned_call_ids(messages)
    calls = _tool_calls_by_id(messages)
    marked: list[tuple[str, str]] = []  # (tool_call_id, label)
    misses: list[str] = []

    def mark_path(wanted: str) -> None:
        for call_id, part in reversed(calls.items()):
            if _call_path_arg(part) != wanted:
                continue
            if call_id not in returns:
                continue
            marked.append((call_id, _call_label(part)))
            return
        misses.append(
            f"{wanted!r}: no completed tool result for this path in this "
            "session (paths mark the most recent tool call made with that "
            "exact path, and it must have a result already)"
        )

    def mark_tool(wanted: str) -> None:
        if wanted == "mark_unneeded":
            misses.append(
                "'mark_unneeded': its own results are never evictable "
                "targets (they are one-liners)"
            )
            return
        pairs = [
            (call_id, _call_label(calls[call_id]))
            for call_id, name in returns.items()
            if name == wanted and call_id in calls
        ]
        if not pairs:
            misses.append(
                f"{wanted!r}: no completed tool results of this tool in this session"
            )
            return
        marked.extend(pairs)

    # Per-item misses land in the answer, not in a raise; paths are
    # deduped preserving order, then the tool selector runs.
    seen: set[str] = set()
    for wanted in paths or []:
        wanted = wanted.strip()
        if wanted and wanted not in seen:
            seen.add(wanted)
            mark_path(wanted)
    wanted_tool = tool_name.strip()
    if wanted_tool:
        mark_tool(wanted_tool)
    if not marked and misses:
        raise ValueError("Nothing matched — " + "; ".join(misses))
    if not marked:
        # The most recent completed result that is not a mark_unneeded
        # call of this very session (its own results are never evictable
        # targets — they are one-liners anyway).
        for call_id, name in reversed(returns.items()):
            if name == "mark_unneeded":
                continue
            marked.append((call_id, name))
            break
        if not marked:
            raise ValueError("There is no completed tool result to mark yet.")
    assert marked
    # A call reachable through two selectors (path + tool_name) is one
    # mark, not two — dedupe preserving first-mention order.
    deduped: list[tuple[str, str]] = []
    seen_ids: set[str] = set()
    for call_id, label in marked:
        if call_id not in seen_ids:
            seen_ids.add(call_id)
            deduped.append((call_id, label))
    marked = deduped
    task = ctx.deps.manager.get(ctx.deps.task_id)
    new_ids = [call_id for call_id, _ in marked if call_id not in task.marked_unneeded]
    # ≈token accounting (chars/4, the same convention the eviction gates
    # use): what THIS call's marks weigh and what ALL pending marks weigh
    # together — the model sees the payoff of marking in numbers, not just
    # in words. `marked_tokens` over the serialized transcript is exactly
    # the input the pipeline gate compares against a third of the window.
    serialized = serialize_messages(messages)
    new_tokens = eviction.marked_tokens(serialized, new_ids)
    task.marked_unneeded.extend(new_ids)
    pending_tokens = eviction.marked_tokens(serialized, task.marked_unneeded)
    task.touch()
    ctx.deps.manager.storage.save(task)
    lines = [f"Marked {len(marked)} tool result(s) as no longer needed:"]
    lines.extend(f"- {label}" for _, label in marked)
    if misses:
        lines.append("Not marked:")
        lines.extend(f"- {miss}" for miss in misses)
    lines.append(
        f"Marked: ~{_fmt_approx_tokens(new_tokens)} ≈tokens; "
        f"total pending ≈{_fmt_approx_tokens(pending_tokens)}."
    )
    lines.append(
        "Nothing is removed right now — the pipeline will collapse the "
        "marked results (together with the other marked results, in one "
        "batch) at the next context unloading: when ≈1/3 of the context "
        "window is marked, or just before a full compaction. The stub "
        "left in place of the content will say how to re-run the tool."
    )
    return "\n".join(lines)


# -- eviction nudge: dynamic-instructions hint -----------------------------------
#
# A standing prompt block about mark_unneeded went unnoticed by models for
# entire runs (0 calls in ~59 archived runs): advice is only heard when it
# is relevant. These constants + `eviction_dynamic_instructions` turn the
# advice into a per-request nudge instead, injected ONLY when the context
# is actually getting full AND the transcript still holds heavy unmarked
# tool returns — with the real figures in the text. The text is FROZEN
# while the hint is active (per-task cache on the manager): the block
# rides in the SYSTEM zone, and a changing text there would invalidate
# the server-side prefix cache on every request (see the function
# docstring for the llama.cpp arithmetic).

# The nudge fires only ABOVE this fraction of the window (1/2): below it
# the dead weight rides along cheaply and a reminder would be noise. (The
# pipeline's own eviction gate sits lower, at EVICTION_WINDOW_FRACTION —
# the nudge is the earlier, advisory layer.)
EVICT_HINT_FILL_FRACTION = 2

# A tool-return is a nudge candidate only when it is at least this heavy
# (≈tokens, chars/4 — the same accounting the eviction gates use):
# smaller results are not worth a mark's wording.
EVICT_HINT_MIN_RESULT_TOKENS = 2000

# How many top candidates the nudge lists by label; the rest are summed
# into the total figure only.
EVICT_HINT_MAX_LISTED = 5


def _eviction_candidates(
    messages: list[ModelMessage], marked: Iterable[str]
) -> list[tuple[str, str, int]]:
    """Heavy, not-yet-marked, not-yet-evicted OLD tool returns, oldest
    first, as (tool_call_id, label, ≈tokens) triples.

    A candidate is a completed tool-return whose ≈token weight (chars/4)
    reaches `EVICT_HINT_MIN_RESULT_TOKENS` and whose content is still live
    (no eviction stub). Excluded: everything already on
    `Task.marked_unneeded`, `mark_unneeded`'s own results (one-liners, and
    never evictable targets), and the returns of the transcript's LAST
    model exchange (the ids of its tool calls) — the freshest results,
    which the model has not had a turn to act on yet, are not "old" by any
    reading."""
    marked_set = set(marked)
    fresh: set[str] = set()
    for msg in reversed(messages):
        if isinstance(msg, ModelResponse):
            fresh = {
                part.tool_call_id
                for part in msg.parts
                if isinstance(part, ToolCallPart)
            }
            break
    calls = _tool_calls_by_id(messages)
    candidates: list[tuple[str, str, int]] = []
    for msg in messages:
        if not isinstance(msg, ModelRequest):
            continue
        for part in msg.parts:
            if not isinstance(part, ToolReturnPart):
                continue
            call_id = part.tool_call_id
            if call_id in marked_set or call_id in fresh:
                continue
            if part.tool_name == "mark_unneeded":
                continue
            if eviction.is_evicted_stub(part.content):
                continue
            tokens = estimate_tokens(eviction._return_text(part.content))
            if tokens < EVICT_HINT_MIN_RESULT_TOKENS:
                continue
            call = calls.get(call_id)
            label = _call_label(call) if call is not None else part.tool_name
            candidates.append((call_id, label, tokens))
    return candidates


def eviction_dynamic_instructions(
    ctx: RunContext[AgentDeps], *, max_context_tokens: int
) -> str | None:
    """Dynamic-instructions nudge about `mark_unneeded` (coding agent only):
    on EVERY model request it
    measures the live context fill (`ctx_context_tokens`, the exact
    usage-based figure `context_status` reports) and scans the transcript
    for heavy unmarked old tool returns; only when BOTH the fill is above
    ~1/2 of the window AND candidates exist does it return a short reminder
    naming the total ≈volume and the per-result selectors. Otherwise None —
    nothing rides on the request. Purely advisory: it never marks anything
    and never touches the pipeline gates.

    The text is FROZEN while the hint is active (cached per task on
    `TaskManager._eviction_hints`): a dynamic-instructions block lives in
    the SYSTEM zone of the prompt, and any byte of divergence there
    invalidates the server-side prefix cache from the very top — on a
    local llama.cpp slot every request would then reprocess the whole
    history (minutes at slow prompt processing). The fill figure and the
    candidate list are therefore a snapshot from the moment the hint
    turned active; they go stale on purpose (the mark_unneeded tool
    results and context_status carry the live numbers), and the frozen
    text is dropped as soon as the conditions stop holding: no candidates
    left (everything marked and collapsed) or the fill fell back below
    the threshold. Carrying the frozen text across activations of the
    same task is deliberate — a stable system zone keeps the prefix
    cache valid across the activation boundary too."""
    window = max_context_tokens
    if window <= 0:
        return None
    tokens = ctx_context_tokens(ctx) or 0
    task = ctx.deps.manager.get(ctx.deps.task_id)
    hints: dict[str, str] = ctx.deps.manager._eviction_hints
    if tokens * EVICT_HINT_FILL_FRACTION <= window:
        hints.pop(task.id, None)
        return None
    frozen = hints.get(task.id)
    # The liveness gate (not the text) is recomputed per request: when the
    # candidates are gone — everything marked and collapsed away — the
    # hint must disappear instead of pointing at ghosts forever.
    candidates = _eviction_candidates(list(ctx.messages), task.marked_unneeded)
    if not candidates:
        hints.pop(task.id, None)
        return None
    if frozen is not None:
        # Byte-stable replay: the system zone must not change from request
        # to request while the hint is up (prefix-cache preservation).
        return frozen
    total = sum(weight for _, _, weight in candidates)
    pct = round(tokens * 100 / window)
    lines = [
        "# Context eviction hint",
        "",
        (
            f"Context fill is at {pct}% of the window, and ≈"
            f"{_fmt_approx_tokens(total)} ≈tokens of that are large "
            f"unmarked tool results (≥{_fmt_approx_tokens(EVICT_HINT_MIN_RESULT_TOKENS)} "
            "≈tokens each, older than the latest exchange):"
        ),
        "",
    ]
    for _, label, weight in candidates[:EVICT_HINT_MAX_LISTED]:
        lines.append(f"- {label} — ≈{_fmt_approx_tokens(weight)} ≈tokens")
    if len(candidates) > EVICT_HINT_MAX_LISTED:
        lines.append(f"- … and {len(candidates) - EVICT_HINT_MAX_LISTED} more")
    lines.extend(
        [
            "",
            (
                "If some of these are no longer needed, mark them with "
                'mark_unneeded: paths=["src/x.py"] marks the most recent '
                'result per path, tool_name="grep_search" marks every '
                "completed result of a tool, no args marks the most recent "
                "result — selectors combine in one call. Nothing is removed "
                "at mark time: the pipeline collapses marked results in one "
                "batch later (at ≈1/3 of the window marked, or right before "
                "a full compaction). context_status reports the exact "
                "current fill numbers."
            ),
        ]
    )
    text = "\n".join(lines)
    hints[task.id] = text
    return text


def _retry_failed_here(
    deps: TesterDeps, report: str, violated_principle: str = ""
) -> str:
    """Apply the tester's `retry_here` failure verdict (set_verification with
    success=False, retry_here=True): requeue the task into development with
    the failure report as its next input — unless the fix-round cap
    (project setting `max_dev_rounds`) is reached, in which case the task
    completes as FAILED and the tester must create the bug report. A stale
    verdict (the task is no longer TESTING — it already returned to
    development or was cancelled/re-queued while the call was in flight)
    changes nothing and is reported as ignored. The applied outcomes are
    logged into the task's service-event history by the manager
    (requeue_failed_fix); returns the tool-result text telling the
    model which path was taken.

    `violated_principle` (the tester's principles-digest check, stage 2):
    when the failure IS a violation of an accepted architecture principle,
    the verdict carries its id and a searchable service event
    "principle violation: <id> <title>" is recorded on the task — the
    machine-readable fact the violation-collection stage builds on. The
    report itself is persisted nowhere beyond the verdict mechanics (the
    queued input). An unknown id still records the event with the raw
    id — a principle deleted mid-session must not lose the violation."""
    task = deps.manager.get(deps.task_id)
    if task.status is not TaskStatus.TESTING:
        return (
            "Verification label ignored: the task is no longer being "
            "tested (it already returned to development) — do NOT call "
            "create_bug_report."
        )
    violation_text = ""
    if violated_principle.strip():
        pid = violated_principle.strip()
        title = ""
        try:
            title = deps.manager.principles.get(pid).title
        except KeyError:
            title = "(unknown principle)"
        violation_text = f"principle violation: {pid} {title}".rstrip()
    rounds_done = task.fix_rounds + 1
    max_rounds = max(1, deps.max_dev_rounds)
    deps.manager.requeue_failed_fix(deps.task_id, report, max_rounds=max_rounds)
    if violation_text:
        # The verdict applied (the TESTING check above passed): the
        # violation is a fact even when requeue_failed_fix completed the
        # task instead (the fix-round cap was reached).
        log_service_event(deps, "principle", violation_text)
    task = deps.manager.get(deps.task_id)
    if task.status is TaskStatus.QUEUED and task.fix_rounds == rounds_done:
        return (
            "Verification label set: failed. The failure is caused by this "
            "task's own changes: the task returns to development in its own "
            f"worktree (round {task.fix_rounds + 1}/{max_rounds} of its fix "
            "loop). The report was queued as the task's next input — do NOT "
            "call create_bug_report."
        )
    if (
        task.status is TaskStatus.COMPLETED
        and task.verification is VerificationStatus.FAILED
    ):
        return (
            "Verification label set: failed; task completed. The bug "
            f"survived {max_rounds} dedicated development rounds — call "
            "create_bug_report now with a clear title and a description of "
            "what still fails (the exact command and the error output)."
        )
    # Defensive fallback (e.g. the user cancelled the task in the tiny
    # window between the TESTING check above and the requeue): the stale
    # verdict changed nothing.
    return "Verification label ignored: the task is no longer being tested."


# Module names run_check accepts: dotted Python identifiers only — the name
# is spliced into `python -m <module>` for a resolved interpreter, never into
# a shell, so the check keeps the tool-selection out of the model's hands.
_MODULE_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*")


def _run_project_check(
    root: Path, module: str, args: list[str], timeout: float | None = None
) -> str:
    """Run a check tool from the project's OWN environment: `python -m
    <module> <args>` with the interpreter whose environment actually holds
    the project's tooling (the plan of `merge_resolver._project_python`:
    the worktree's synced .venv → `uv run` → the interpreter drcode runs
    under, the module must really import there).

    The tester is an LLM with a free-form run_bash, so nothing structural
    stops it from invoking a bare `ruff`/`pytest` and getting whichever
    binary PATH supplies — a different version with a different default
    ruleset, reporting phantom failures the project's own gate never
    produces (the 3ea596cb class: DTZ005 from an old PATH ruff). This
    helper takes the environment choice away from the shell entirely.
    Returns "exit=<code>" plus the output; when the project has no such
    tool the check is reported as unavailable — the model must treat it
    as skipped, never fall back to a PATH binary."""
    module = module.strip()
    if not _MODULE_NAME_RE.fullmatch(module):
        raise ValueError(
            f"Invalid module name {module!r}: expected a Python module "
            "(e.g. 'pytest', 'ruff'), run non-Python tooling via run_bash."
        )
    plan = _project_python(root, module)
    if plan is None:
        return (
            f"'{module}' is not available in the project's own environment "
            "(no .venv/uv environment there imports it) — the project does "
            "not have this tool installed. Treat the check as skipped; do "
            "NOT fall back to a bare PATH binary: a different version or "
            "default ruleset would report phantom failures."
        )
    cmd, fix_path = plan
    try:
        proc = subprocess.run(
            [*cmd, "-m", module, *args],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=tools.clamp_bash_timeout(timeout),
            stdin=subprocess.DEVNULL,
            # Some tools do their OWN environment discovery despite being
            # launched as `-m <tool>`: the pip pyright package is a node
            # wrapper that probes VIRTUAL_ENV/PATH and ignores the
            # interpreter it ran under — without the pin it lands on a
            # foreign python and reports phantom reportMissingImports
            # (the 9d29e63d class). Pin the plan's venv defensively for
            # every module.
            env=_venv_env(cmd, _worktree_pythonpath_env(root) if fix_path else None),
            check=False,
            **tools.child_priority_kwargs(),
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        return f"exit=-1\n({type(e).__name__}: {e})"
    out = tools.truncate_tool_output(
        tools.strip_malloc_stack_logging_noise(proc.stdout + "\n" + proc.stderr).strip()
    )
    return f"exit={proc.returncode}\n{out or '(no output)'}"


async def _git_push(deps: AgentDeps | TesterDeps, root: Path) -> str:
    """Best-effort `git push` after a successful commit.

    A push failure never fails the caller's flow: the error is written into
    the task's service-event log and reported back to the model as a note, so
    the tester still passes the task and the research agent still finishes
    its documentation assignment with the commit safe locally."""
    remotes = await tools.run_bash(root, "git remote", extra_writable=deps.scratch)
    names = remotes.removeprefix("exit=0").strip()
    if not remotes.startswith("exit=0") or not names or names == "(no output)":
        log_service_event(deps, "git", "git push skipped: no remote configured.")
        return "\ngit push skipped: no remote configured."
    push = await tools.run_bash(root, "git push", extra_writable=deps.scratch)
    if push.startswith("exit=0"):
        return "\nPushed successfully."
    if "no upstream" in push:
        # Fresh branch without tracking: retry once, setting the upstream.
        push = await tools.run_bash(
            root, "git push --set-upstream origin HEAD", extra_writable=deps.scratch
        )
        if push.startswith("exit=0"):
            return "\nPushed successfully (set upstream to origin/HEAD)."
    detail = push.removeprefix("exit=0").strip() or "(no output)"
    log_service_event(deps, "git", f"git push failed:\n{detail}")
    return (
        "\nPush failed (the commit is safe locally):\n"
        f"{detail}\n"
        "This is not a verification failure — proceed with "
        "set_verification(success=True) and mention the push problem "
        "in your summary."
    )


def _track_edited_file(deps: AgentDeps, resolved: Path) -> None:
    """Record a file the research agent created/edited on the task.

    Only research tasks are tracked: the coding agent's feature/bug changes
    are committed by the tester, not by the agent itself. Paths outside the
    project root (scratch files under /tmp/drcode/<task-id>) are ignored —
    they can never become commit candidates. The list persists with the
    task, so tracking survives
    restarts and the multi-turn loop of one run (a new AgentDeps is built per
    `agent.iter`, the task field is the shared accumulator). Duplicates are
    collapsed, keeping the first-seen order.
    """
    task = deps.manager.get(deps.task_id)
    if task.kind is not TaskKind.RESEARCH:
        return
    try:
        rel = resolved.relative_to(deps.root.resolve())
    except ValueError:
        return
    rel_posix = rel.as_posix()
    if rel_posix not in task.edited_files:
        task.edited_files.append(rel_posix)
        task.touch()
        deps.manager.storage.save(task)


async def _commit_tracked_files(
    deps: AgentDeps, root: Path, message: str, allow_push: bool = False
) -> str:
    """Commit EXACTLY the files the research agent created/edited itself.

    The stage list comes from `task.edited_files` (see `_track_edited_file`)
    — the model cannot widen it, so unrelated working-tree changes are never
    committed. Pushes via `_git_push` when `allow_push` (the project's
    research git policy: push) and a remote are configured; with
    `allow_push=False` the commit stays local and the tool result says so.
    The tracked list is cleared after a successful commit so a later call
    does not re-stage already-committed files.
    """
    message = message.strip().strip("'\"")
    if not message:
        return "Empty commit message — nothing committed."
    task = deps.manager.get(deps.task_id)
    files = list(dict.fromkeys(task.edited_files))
    if not files:
        return (
            "Nothing to commit — you have not created or edited any files in "
            "this task yourself. Only files you changed are ever committed; "
            "other project changes are never staged."
        )
    inside = await tools.run_bash(
        root, "git rev-parse --is-inside-work-tree", extra_writable=deps.scratch
    )
    if not inside.startswith("exit=0") or "true" not in inside:
        return "Not a git repository — nothing committed."
    quoted = " ".join(shlex.quote(f) for f in files)
    add = await tools.run_bash(
        root, f"git add -A -- {quoted}", extra_writable=deps.scratch
    )
    if not add.startswith("exit=0"):
        return f"Staging failed:\n{add}"
    staged = await tools.run_bash(
        root, "git diff --cached --name-only", extra_writable=deps.scratch
    )
    if staged.startswith("exit=0") and not staged.removeprefix("exit=0").strip():
        return (
            "Nothing to commit — the files you edited carry no changes "
            "against HEAD (already committed or untouched)."
        )
    commit = await tools.run_bash(
        root, f"git commit -m {shlex.quote(message)}", extra_writable=deps.scratch
    )
    if not commit.startswith("exit=0"):
        return f"Commit failed:\n{commit}"
    head = await tools.run_bash(
        root, "git log -1 --oneline", extra_writable=deps.scratch
    )
    task.edited_files.clear()
    task.touch()
    deps.manager.storage.save(task)
    result = f"Committed successfully.\n{head}"
    if allow_push:
        return result + await _git_push(deps, root)
    return result + "\nCommit is local — this project never pushes."
