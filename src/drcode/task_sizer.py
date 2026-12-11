"""LLM task sizing before the first development activation (project
setting ``task_sizer``, see `drcode.settings.TaskSizerMode`).

On a task's FIRST development activation — the same moment the title
generator fires (both run sequentially inside the exclusive agent-run
worker, so they never race) — the pipeline asks a model to estimate the
task's scope: independent deliverables, whether a verifiable acceptance
criterion exists, an estimated model-run count, and a recommendation
(``ok`` / ``split`` / ``clarify``). The motivation is the #def088db
incident: a dimensionless task consumed 2+ days and thousands of dollars;
the mechanical per-run limiters (request_limit / run_token_limit) bound
each RUN's losses but nothing stops an over-scoped task from entering
development at all. The sizer turns that judgment into an explicit,
user-visible verdict BEFORE the spend.

Built on the title generator's pattern (drcode.title_gen): a tool-less
one-shot mini-agent with a bounded prompt and a structured one-object
output. Unlike the title call it is served by the resolved CODING role's
model (providers.resolve(config, "coding") — the same connection the
parent coding run uses, per the sizing brief) and carries its own tiny
request cap instead of the run's token budget (the tester/resolver-round
profile: separate short calls run outside the run budget).

Exactly-once semantics come from ``Task.sizer_verdict``: set ONLY on a
successful, parseable call — a failed or unparseable one leaves it None
and the NEXT activation may retry (one bounded attempt per activation,
strictly on the activation's first ``run_agent`` entry — re-entries into
the same activation's run never re-attempt — never a loop within a run),
the ``Task.title_generated`` pattern.

The verdict is NEVER applied silently: ``ok`` continues the run,
``split``/``clarify`` park the task on an open question
(awaiting-clarification with clickable options — "accept as is" is always
among them), so a false positive costs the user one click, never a lost
task. The sizer itself never reformulates or splits anything (explicit
scope-out); the user decides. Its "clarify" questions are further
restricted to the task's SHAPE (scope-shape only) — environment facts the
coding agent can discover itself with its own tool calling (repo reads,
shell) are never a reason to ask. Research tasks and
``delegate_research`` subagents are never sized.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from . import agent_model
from .config import Config
from .models import Clarification, TaskSizerVerdict
from .prompts import load_sizer_prompt

if TYPE_CHECKING:
    from pydantic_ai import Agent

# The sizer is a strict one-shot call: the agent gets no tools, so a second
# request could only be a retry loop — the cap (belt-and-suspenders, the
# pydantic-ai UsageLimits guard) makes any such loop impossible. It is
# deliberately NOT the run's request_limit/run_token_limit: like the
# tester/resolver rounds, this short call runs outside the run budget.
SIZER_REQUEST_LIMIT = 2

# Input bounds: the sizer judges the SHAPE of the task, not every detail —
# the head of the text carries the intent (same rationale as title_gen's
# description cap).
_DESCRIPTION_CAP = 6_000
_SKELETON_PROMPT_CAP = 2_000
_NOTES_CAP = 2_000
_CRITERION_CAP = 600

# The one option a split verdict MUST always offer (the false-positive
# exit: the user accepts the task unsplit with a single click).
SPLIT_ACCEPT_OPTION = "Accept as is — run the task unsplit"

_RECOMMENDATIONS = ("ok", "split", "clarify")


def build_sizer_agent(
    config: Config, announce_wait: agent_model.WaitAnnouncer | None = None
) -> Agent[None, str]:
    """Tool-less sizer over the CODING role's config (the pipeline passes
    ``providers.resolve(config, "coding")`` — the same connection the
    parent coding run uses).

    System prompt comes from the bundled ``sizer.txt`` template; the task
    rides in the user prompt built by :func:`build_sizer_prompt`. No
    tools, no deps: the agent only reads the task text and returns one
    JSON object.

    ``announce_wait`` (the pipeline's per-task slot-wait announcer) is
    forwarded to :func:`agent_model.build_model`, so a sizer call queued
    behind the provider's ``max_parallel_requests`` cap says so in the
    task's chat instead of looking like a stalled activation.
    """
    from pydantic_ai import Agent

    return Agent(
        agent_model.build_model(config, announce_wait),
        instructions=load_sizer_prompt(),
        model_settings=agent_model.base_model_settings(config),
    )


def build_sizer_prompt(
    title: str, description: str, skeleton_prompts: list[str] | None = None
) -> str:
    """User prompt for the sizer: the (head-truncated) task title,
    description and — when the queued text is already consumed and only
    the search skeleton remembers it — the skeleton's stored user
    prompts."""
    parts: list[str] = []
    trimmed_title = " ".join(title.split())
    if trimmed_title:
        parts.append(f"<task-title>\n{trimmed_title}\n</task-title>")
    trimmed = description.strip()
    if len(trimmed) > _DESCRIPTION_CAP:
        trimmed = trimmed[:_DESCRIPTION_CAP] + "\n…[truncated]"
    parts.append(f"<task-description>\n{trimmed}\n</task-description>")
    for prompt in skeleton_prompts or []:
        extra = prompt.strip()
        if not extra or extra in trimmed:
            continue
        if len(extra) > _SKELETON_PROMPT_CAP:
            extra = extra[:_SKELETON_PROMPT_CAP] + "\n…[truncated]"
        parts.append(
            f"<task-description-excerpt>\n{extra}\n</task-description-excerpt>"
        )
    return (
        "Size the software-development task below.\n\n"
        + "\n\n".join(parts)
        + "\n\nReply with the JSON verdict object only."
    )


def parse_sizer_reply(raw: str | None) -> TaskSizerVerdict:
    """Parse the model's reply into a :class:`TaskSizerVerdict`.

    Tolerates markdown fences and prose around the object (the reply is
    cut at the outermost braces) but nothing else: a reply without a
    parseable JSON object, an unknown ``recommendation`` or non-integer
    counts raises ``ValueError`` — the caller degrades to "not sized"
    (the stamp stays off, the next activation retries), never to a
    silently wrong verdict.
    """
    if not raw:
        raise ValueError("empty sizer reply")
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"no JSON object in sizer reply: {raw[:120]!r}")
    try:
        data = json.loads(raw[start : end + 1])
    except json.JSONDecodeError as e:
        raise ValueError(f"unparseable sizer reply: {e}") from e
    if not isinstance(data, dict):
        raise TypeError("sizer reply is not a JSON object")
    recommendation = data.get("recommendation")
    if recommendation not in _RECOMMENDATIONS:
        raise ValueError(f"unknown sizer recommendation: {recommendation!r}")
    deliverables = _optional_count(data.get("deliverables"))
    estimated_runs = _optional_count(data.get("estimated_runs"))
    criterion = str(data.get("verification_criterion") or "").strip()
    notes = str(data.get("notes") or "").strip()
    return TaskSizerVerdict(
        recommendation=recommendation,
        deliverables=deliverables,
        estimated_runs=estimated_runs,
        verification_criterion=criterion[:_CRITERION_CAP],
        notes=notes[:_NOTES_CAP],
    )


def _optional_count(value: object) -> int | None:
    """A lenient positive-int field: missing/null/junk → None (the verdict
    stays valid without the number), a float-ish int (3.0) → int."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, int) and value >= 1:
        return value
    return None


def verdict_summary(verdict: TaskSizerVerdict) -> str:
    """The one-line service-event summary of a verdict (human-facing chat
    log, never the model context): the counts, the verification criterion
    and the recommendation."""
    parts: list[str] = []
    if verdict.deliverables is not None:
        parts.append(
            "1 deliverable"
            if verdict.deliverables == 1
            else f"{verdict.deliverables} independent deliverables"
        )
    if verdict.estimated_runs is not None:
        parts.append(f"~{verdict.estimated_runs} model runs")
    criterion = verdict.verification_criterion
    parts.append(
        f"verification: {criterion}"
        if criterion
        else "verification: no measurable criterion"
    )
    return f"Task sizing: {'; '.join(parts)} → {verdict.recommendation}."


def split_deliverables(verdict: TaskSizerVerdict) -> list[str]:
    """The per-deliverable lines of a `split` verdict's notes (the
    clickable split suggestions). Lines without the "- " prefix count
    too — a non-empty note line is a deliverable candidate."""
    lines: list[str] = []
    for line in (verdict.notes or "").splitlines():
        text = line.strip().lstrip("-•*").strip()
        if text and text not in lines:
            lines.append(text)
    return lines[:4]


def build_clarification(verdict: TaskSizerVerdict) -> Clarification:
    """The awaiting-clarification package a non-ok verdict parks the task
    on. Always user-decidable: the split package carries the mandatory
    "accept as is" option (a false positive must never block silently),
    the clarify package is answered free-form."""
    if verdict.recommendation == "split":
        counts = (
            "one coherent unit"
            if verdict.deliverables in (None, 1)
            else f"{verdict.deliverables} independent deliverables"
        )
        question = (
            "The task sizer recommends SPLITTING this task: it bundles "
            f"{counts} (each verifiable on its own)."
        )
        if verdict.estimated_runs is not None:
            question += f" Estimated cost: ~{verdict.estimated_runs} model runs."
        lines = split_deliverables(verdict)
        if lines:
            question += "\n\nIndependent deliverables:\n" + "\n".join(
                f"  • {line}" for line in lines
            )
        question += (
            "\n\nTake it as is, or tell the agent how to split it "
            "(you can also edit the task into a smaller first piece)."
        )
        return Clarification.single(
            question=question,
            options=[SPLIT_ACCEPT_OPTION],
            agent_proposals=[f"Split it: start with “{line}”" for line in lines],
        )
    # clarify: the sizer's formulated problems, answered free-form.
    question = "The task sizer could not judge this task as stated:\n\n" + (
        verdict.notes or "The acceptance criterion is not measurable."
    )
    if verdict.verification_criterion:
        question += (
            f"\n\nClosest thing to a criterion it found: "
            f"{verdict.verification_criterion}"
        )
    question += "\n\nAnswer the problems above (or tell the agent to proceed anyway)."
    return Clarification.single(question=question)
