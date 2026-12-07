"""The accepted-principles digest (stage 2 of the principles feature).

Builds the static prompt block injected next to AGENTS.md into the
coding agent's, the tester's and the research agent's system prompt:
the ACCEPTED and UNDER_REVIEW principles of the team's registry
(`.drcode/architecture/`, see `drcode.principles`). PROPOSED principles
are deliberately excluded — a proposal is not a rule yet — and so are
DEPRECATED ones (retired rules enforce nothing).

The digest is built ONCE per activation and frozen into the system
prompt (a static block: the server-side prefix cache sees it as part of
the leading instructions, exactly like AGENTS.md). The full text of a
principle stays behind the `read_principle` tool — the digest carries
the rule and its title, not the whole rationale.

Overflow policy: the total digest size is capped (`DIGEST_MAX_CHARS`,
≈6k tokens by the chars/4 heuristic). When the active principles do not
fit, the tail principles are OMITTED (whole entries, never mid-sentence
cuts — a half-principle is worse than a missing one) and the caller is
told the count so it can surface a service event to the user: a silently
unenforced accepted principle is exactly the failure this feature exists
to prevent.
"""

from __future__ import annotations

from dataclasses import dataclass

from .models import Principle, PrincipleStatus
from .principles import PrincipleStore

# Hard cap on the digest text (chars; ≈ tokens = chars/4 — the project's
# no-tokenizer heuristic). ~6k tokens of standing prompt per request is
# the agreed ceiling for a team's rule book.
DIGEST_MAX_CHARS = 24_000

# The tester's compliance-check instruction rides its digest block: the
# tester is the enforcement point — a violation requeues the task through
# the ordinary retry_here mechanics and is recorded as a searchable
# service event (the tester's report itself is NOT persisted anywhere
# beyond the verdict mechanics).
_TESTER_DIGEST_PREAMBLE = (
    "You verify the task against these principles like against any other "
    "acceptance criterion. If the task's own changes violate one, fail "
    "the task with set_verification(success=False, retry_here=True, "
    'violated_principle="<id>", report=...) — the same requeue mechanics '
    "as an ordinary failure (the violation is recorded automatically; "
    "mention the principle id and what exactly violates it in the "
    "report). A pre-existing violation this task did not introduce is "
    "NOT a failure of this task: pass it and file a separate bug report."
)

_CODING_DIGEST_PREAMBLE = (
    "These are the team's accepted architecture principles — follow them "
    "when planning and writing code. The digest carries the rule text; "
    "read_principle('<id>') returns the full body (rationale, exceptions) "
    "of one principle."
)


@dataclass(frozen=True)
class DigestBuild:
    """The outcome of a digest build: the entry text (without the
    preamble/header framing) and how many active principles did NOT fit
    under the cap (0 = complete)."""

    text: str
    omitted: int
    active: int


def _entry(principle: Principle) -> str:
    """One digest entry: the id, the title and the rule text. The body is
    included in full — the digest IS the rules, the full record (dates,
    rationale formatting) stays behind read_principle."""
    lines = [f"[{principle.id}] {principle.title}"]
    body = principle.body.strip()
    if body:
        lines.append(body)
    return "\n".join(lines)


def build_principles_digest(store: PrincipleStore) -> DigestBuild | None:
    """Build the digest entry text from the store's ACCEPTED and
    UNDER_REVIEW principles (creation order). None when there are no
    active principles — the caller injects nothing at all (an empty
    digest block would be pure noise). Principles that do not fit under
    `DIGEST_MAX_CHARS` are omitted whole and counted in
    `DigestBuild.omitted`."""
    active = [
        p
        for p in store.listing()
        if p.status in (PrincipleStatus.ACCEPTED, PrincipleStatus.UNDER_REVIEW)
    ]
    if not active:
        return None
    parts: list[str] = []
    total = 0
    omitted = 0
    for principle in active:
        entry = _entry(principle)
        addition = len(entry) + (2 if parts else 0)  # the "\n\n" separator
        if parts and total + addition > DIGEST_MAX_CHARS:
            omitted += 1
            continue
        # The very first entry always lands even when oversized on its
        # own — a one-principle registry must still be readable; the
        # entry is truncated only then, with a marker.
        if not parts and len(entry) > DIGEST_MAX_CHARS:
            entry = entry[:DIGEST_MAX_CHARS].rstrip() + "\n… (truncated)"
        parts.append(entry)
        total += addition
    return DigestBuild(text="\n\n".join(parts), omitted=omitted, active=len(active))


def digest_block(build: DigestBuild, *, tester: bool) -> str:
    """The full prompt block injected next to AGENTS.md: the header, the
    preamble (the tester gets the enforcement instruction, the coding /
    research agents the follow-the-rules one), the entries and the
    overflow note."""
    preamble = _TESTER_DIGEST_PREAMBLE if tester else _CODING_DIGEST_PREAMBLE
    lines = [
        "# Architecture principles (accepted digest)",
        "",
        preamble,
        "",
        build.text,
    ]
    if build.omitted:
        lines.append(
            f"\n(+{build.omitted} further accepted principle(s) omitted — "
            "the digest exceeded its size cap; read_principle still "
            "serves them.)"
        )
    return "\n".join(lines)
