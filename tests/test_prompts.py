"""Tests for drcode.prompts: bundled template loading and substitution."""

from __future__ import annotations

from pathlib import Path

from drcode.models import TaskKind
from drcode.prompts import (
    FEATURE_TASK_TEMPLATE_PLACEHOLDER,
    PROJECT_PATH_PLACEHOLDER,
    load_compaction_prompts,
    load_feature_task_template,
    load_init_repo_prompt,
    load_system_prompt,
    load_tester_prompt,
)
from drcode.settings import GitPolicy


def test_load_compaction_prompts_returns_two_nonempty_strings() -> None:
    system, template = load_compaction_prompts()
    assert system.strip()
    assert template.strip()


def test_compaction_prompts_are_distinct() -> None:
    system, template = load_compaction_prompts()
    assert system != template


def test_load_compaction_prompts_tester_template() -> None:
    """The tester variant shares the system prompt but ships its own output
    template with the "Verification evidence" section: the summary replaces
    the dropped tool results for a resumed testing round, so the checks
    already run (commands + exact outcomes) and the reviewed files/diffs
    (with verdicts) must be preserved verbatim."""
    dev_system, dev_template = load_compaction_prompts()
    system, template = load_compaction_prompts(tester=True)
    assert system == dev_system
    assert template.strip()
    assert template != dev_template
    assert "## Verification evidence" in template
    assert "### Reviewed files and diffs" in template
    assert "run_check" in template
    # The section is tester-only: the dev template stays free of it.
    assert "Verification evidence" not in dev_template


def test_tester_system_prompts_mention_compaction() -> None:
    """All three tester policy variants describe the mid-round compaction
    and scope step 2 to the checks without a recorded outcome."""
    from drcode.prompts import (
        TESTER_SYSTEM_PROMPT,
        TESTER_SYSTEM_PROMPT_COMMIT_NO_PUSH,
        TESTER_SYSTEM_PROMPT_NO_COMMIT,
    )

    for prompt in (
        TESTER_SYSTEM_PROMPT,
        TESTER_SYSTEM_PROMPT_NO_COMMIT,
        TESTER_SYSTEM_PROMPT_COMMIT_NO_PUSH,
    ):
        assert "Mid-round compaction" in prompt
        assert (
            "not already have a recorded outcome in the\nround's compaction "
            "summary" in prompt
        )


def test_init_repo_prompt_substitutes_project_path(tmp_path: Path) -> None:
    prompt = load_init_repo_prompt(tmp_path / "my repo")
    assert str((tmp_path / "my repo").resolve()) in prompt
    assert PROJECT_PATH_PLACEHOLDER not in prompt


def test_init_repo_prompt_not_empty(tmp_path: Path) -> None:
    assert load_init_repo_prompt(tmp_path).strip()


def test_system_prompt_substitutes_project_path(tmp_path: Path) -> None:
    prompt = load_system_prompt(TaskKind.FEATURE, project_root=tmp_path)
    assert str(tmp_path) in prompt
    assert PROJECT_PATH_PLACEHOLDER not in prompt


def test_system_prompt_without_root_substitutes_neutral_marker() -> None:
    prompt = load_system_prompt(TaskKind.BUG)
    assert "(unknown)" in prompt
    assert PROJECT_PATH_PLACEHOLDER not in prompt


def test_tester_prompt_substitutes_project_path(tmp_path: Path) -> None:
    for allow_commit in (True, False):
        prompt = load_tester_prompt(allow_commit, project_root=tmp_path)
        assert str(tmp_path) in prompt
        assert PROJECT_PATH_PLACEHOLDER not in prompt


def test_tester_prompts_teach_project_environment_checks() -> None:
    """All three tester templates must route Python tooling through the
    run_check tool (the project's own environment) and forbid falling back
    to a bare PATH binary — a PATH ruff of a different version reports
    phantom failures the project's own gate never produces (3ea596cb)."""
    from drcode.prompts import (
        TESTER_SYSTEM_PROMPT,
        TESTER_SYSTEM_PROMPT_COMMIT_NO_PUSH,
        TESTER_SYSTEM_PROMPT_NO_COMMIT,
    )

    for template in (
        TESTER_SYSTEM_PROMPT,
        TESTER_SYSTEM_PROMPT_NO_COMMIT,
        TESTER_SYSTEM_PROMPT_COMMIT_NO_PUSH,
    ):
        assert "run_check" in template
        assert "PATH binary" in template
        assert "phantom" in template
        # The old wording that never said whose tool runs the checks.
        assert "Run each detected check via run_bash" not in template


def test_tester_prompt_no_push_variant(tmp_path: Path) -> None:
    """The commit-without-push tester git policy selects the dedicated
    template: it teaches the commit flow but never promises a push — and
    the pushing template does."""
    from drcode.prompts import TESTER_SYSTEM_PROMPT_COMMIT_NO_PUSH

    pushy = load_tester_prompt(True, tmp_path, allow_push=True)
    no_push = load_tester_prompt(True, tmp_path, allow_push=False)
    no_commit = load_tester_prompt(False, tmp_path, allow_push=False)
    # The no-push prompt is its own template, distinct from both others.
    assert no_push == TESTER_SYSTEM_PROMPT_COMMIT_NO_PUSH.replace(
        "{project_path}", str(tmp_path)
    )
    assert no_push != pushy and no_push != no_commit
    assert "git_commit" in no_push
    assert "never push" in no_push
    # The no-push template must not promise a push anywhere.
    assert "it also pushes the branch" not in no_push
    # The default template keeps its push promise.
    assert "pushes the branch" in pushy


def test_tester_prompt_no_push_project_override(tmp_path: Path) -> None:
    """`.drcode/prompts/tester_commit_no_push.md` overrides the bundled
    no-push template, like the other tester variants."""
    override_dir = tmp_path / ".drcode" / "prompts"
    override_dir.mkdir(parents=True)
    (override_dir / "tester_commit_no_push.md").write_text(
        "Working directory (project root): {project_path}\nCustom no-push prompt."
    )
    prompt = load_tester_prompt(True, tmp_path, allow_push=False)
    assert "Custom no-push prompt." in prompt
    assert str(tmp_path) in prompt


def test_research_prompt_git_policy_push_default(tmp_path: Path) -> None:
    """The default research prompt (git policy push) appends the push
    fragment: git_commit_docs is taught with the push promise — and the
    base template itself carries no git section (so the OFF policy can
    drop it entirely)."""
    from drcode.prompts import RESEARCH_SYSTEM_PROMPT

    push = load_system_prompt(
        TaskKind.RESEARCH, project_root=tmp_path, research_git=GitPolicy.PUSH
    )
    base = load_system_prompt(
        TaskKind.RESEARCH, project_root=tmp_path, research_git=GitPolicy.OFF
    )
    # The base template has no commit section at all.
    assert "git_commit_docs" not in base
    assert "Documentation assignments" not in base
    assert "Never commit to git unless explicitly asked" in base
    # The push fragment rides after the base template.
    assert "git_commit_docs" in push
    assert "MUST finish the task by calling git_commit_docs" in push
    assert "pushes the branch when a remote is configured" in push
    assert "Never commit to git unless explicitly asked" in push
    assert push.startswith(base.rstrip("\n"))
    # The module constant is the RAW base template (placeholders intact):
    # expanding {project_path} and {feature_task_template} on it reproduces
    # the assembled base prompt exactly; the push fragment is its own
    # bundled file.
    expanded = RESEARCH_SYSTEM_PROMPT.replace(
        FEATURE_TASK_TEMPLATE_PLACEHOLDER, load_feature_task_template(tmp_path)
    ).replace("{project_path}", str(tmp_path))
    assert FEATURE_TASK_TEMPLATE_PLACEHOLDER in RESEARCH_SYSTEM_PROMPT
    assert base == expanded


def test_research_prompt_git_policy_local(tmp_path: Path) -> None:
    """The local research prompt teaches git_commit_docs but never
    promises a push — it explicitly forbids pushing instead."""
    local = load_system_prompt(
        TaskKind.RESEARCH, project_root=tmp_path, research_git=GitPolicy.LOCAL
    )
    push = load_system_prompt(
        TaskKind.RESEARCH, project_root=tmp_path, research_git=GitPolicy.PUSH
    )
    assert "git_commit_docs" in local
    assert "MUST finish the task by calling git_commit_docs" in local
    assert "never push" in local
    # The local template must not promise a push anywhere.
    assert "pushes the branch" not in local
    assert local != push


def test_research_prompt_git_fragment_project_override(tmp_path: Path) -> None:
    """`.drcode/prompts/research_git_local.md` overrides the bundled
    local fragment, mirroring the tester variants."""
    override_dir = tmp_path / ".drcode" / "prompts"
    override_dir.mkdir(parents=True)
    (override_dir / "research_git_local.md").write_text("Custom local fragment.")
    prompt = load_system_prompt(
        TaskKind.RESEARCH, project_root=tmp_path, research_git=GitPolicy.LOCAL
    )
    assert "Custom local fragment." in prompt
    # The base template (and its project override) is still there.
    assert str(tmp_path) in prompt


def test_research_prompt_initiative_boundary() -> None:
    """The research prompt carries the initiative-boundary section: answers
    separate what was asked from agent's proposals, ask_clarifying_question
    routes initiative items through the tool's `proposals` parameter (never
    textual markers in options), and filed task descriptions record only
    the user-confirmed scope."""
    from drcode.prompts import RESEARCH_SYSTEM_PROMPT

    # Whitespace-normalized: markdown line wrapping must not decide where
    # the assertions can look.
    research = " ".join(RESEARCH_SYSTEM_PROMPT.split())
    assert "# Initiative boundary" in research
    assert "SEPARATE `proposals` parameter" in research
    assert "create_bug_report / create_feature_request" in research
    assert "create_research_task" in research
    assert "#270dc9da" in research
    assert "at the implementer's discretion" in research
    # The old marker-text convention is DEAD: the phrase survives only as
    # an explicit ban, never as a positive instruction.
    assert "do NOT write textual markers" in research
    assert "the separation is structural" in research
    # The information-vs-decision fork: FYI notes stay in prose, verdict-
    # requiring proposals must go through ask_clarifying_question — with the
    # explicit anti-example against "say the word and I'll do it" endings.
    assert "REQUIRES a user verdict" in research
    assert "must NEVER be left as prose awaiting" in research
    assert "BAD:" in research
    assert "word and I'll create the task." in research
    assert "GOOD: the same question as a `proposals` item" in research
    # Brevity discipline: short imperative labels, context in the question.
    assert "~5–10-word imperative label" in research


def test_research_prompt_teaches_dependency_chaining() -> None:
    """The research prompt carries the physical-overlap rule next to the
    task-creation block: several created tasks touching the same files are
    chained with depends_on in implementation order even when functionally
    independent — "independent" is not "mergeable in parallel" (#260aa4b8:
    three file-identical features filed without deps conflicted on merge,
    the resolver cost more than the development)."""
    from drcode.prompts import RESEARCH_SYSTEM_PROMPT

    research = " ".join(RESEARCH_SYSTEM_PROMPT.split())
    assert "chain them with depends_on" in research
    assert "even when they are functionally independent" in research
    assert 'is NOT "mergeable in parallel"' in research
    assert "conflict on merge" in research
    # The rule sits in the task-creation section (next to the STRICT RULE
    # about when a task may be created at all), not in some other block.
    assert research.index("STRICT RULE: create a task only") < research.index(
        "chain them with depends_on"
    )


def test_research_prompt_teaches_task_decomposition() -> None:
    """The research prompt offers create_research_task as the decomposition
    tool: a branched investigation becomes separate research tasks (own
    transcript, own context window, own slot) instead of one crammed
    transcript. The STRICT RULE still governs it (explicit request or a
    clarification answer), and the brief must be self-contained — a research
    task is completed by its own agent's mark_done, no tester reviews it."""
    from drcode.prompts import RESEARCH_SYSTEM_PROMPT

    research = " ".join(RESEARCH_SYSTEM_PROMPT.split())
    # The tool is listed in the task-creation block next to its siblings.
    assert "create_research_task" in research
    assert "does not have to be crammed into this one transcript" in research
    assert "its own transcript, its own context window" in research
    # The discipline is unchanged: no silent decomposition.
    assert "The same STRICT RULE applies" in research
    assert "asking via ask_clarifying_question" in research
    # The self-contained brief requirement names the completion rule.
    assert "mark_done" in research
    assert "no tester reviews it" in research
    # It rides the task-creation section, after the STRICT RULE sentence.
    assert research.index("STRICT RULE: create a task only") < research.index(
        "does not have to be crammed"
    )


def test_bug_and_feature_prompts_mirror_options_discipline() -> None:
    """The coding agents' prompts (bug/feature) carry the same rule next to
    their ask_clarifying_question mention: options keep requested work
    separate from initiative (initiative rides the `proposals` parameter,
    never textual markers), and every option stays a short label."""
    from drcode.prompts import BUG_SYSTEM_PROMPT, FEATURE_SYSTEM_PROMPT

    for template in (BUG_SYSTEM_PROMPT, FEATURE_SYSTEM_PROMPT):
        normalized = " ".join(template.split())
        assert "keep the user's request separate from your" in normalized
        assert "`proposals` parameter" in normalized
        assert "do NOT write textual markers" in normalized
        # The mirror of the information-vs-decision fork: verdict-requiring
        # proposals ride the tool, never prose.
        assert "needs the user's verdict" in normalized
        assert "never as prose in the answer" in normalized
        # Brevity discipline.
        assert "~5–10-word imperative label" in normalized


def test_system_prompts_delegate_imperatively_with_triggers() -> None:
    """All three coding/research system prompts must carry an IMPERATIVE
    delegation section with hard triggers and the context economics.

    Regression: the section used to open with "If the delegation tool is
    available (it exists only when the project's subagents setting is
    enabled)" — a conditional framing models barely act on. A whole 119-task
    drcode-bench run with `subagents_coder`/`subagents_researcher` = 1 fired
    ZERO `delegate_research` calls while the tool was merely present."""
    from drcode.prompts import (
        BUG_SYSTEM_PROMPT,
        FEATURE_SYSTEM_PROMPT,
        RESEARCH_SYSTEM_PROMPT,
    )

    for template in (FEATURE_SYSTEM_PROMPT, BUG_SYSTEM_PROMPT, RESEARCH_SYSTEM_PROMPT):
        normalized = " ".join(template.split())
        assert "# Read-only subagents: delegate_research" in normalized
        # The conditional opening is gone (allow only the fallback guard at
        # the end, which is an "if ... not among your tools" clause).
        assert "If the delegation tool is available" not in normalized
        # Imperative + the concrete triggers.
        assert "Wide-but-shallow reading goes to a subagent" in normalized
        assert "Delegate when:" in normalized
        assert "MORE THAN 3–5 files" in normalized
        assert "surveying a subsystem" in normalized
        assert "Never delegate a single-file lookup" in normalized
        # The economics: the parent's reads are permanent context, a
        # subagent's are free.
        assert "moves you toward a compaction" in normalized
        assert "cost your context nothing" in normalized
        # The three-part brief example.
        assert "SELF-CONTAINED task in three parts" in normalized
        assert "GOAL" in normalized
        assert "STARTING POINTS" in normalized
        assert "REPORT" in normalized
        assert 'A good brief: "' in normalized
        # Graceful degradation when the project has subagents switched off.
        assert "If `delegate_research` is not among your tools" in normalized


def test_system_prompt_templates_carry_placeholder_header() -> None:
    from drcode.prompts import (
        BUG_SYSTEM_PROMPT,
        FEATURE_SYSTEM_PROMPT,
        RESEARCH_SYSTEM_PROMPT,
        TESTER_SYSTEM_PROMPT,
        TESTER_SYSTEM_PROMPT_COMMIT_NO_PUSH,
        TESTER_SYSTEM_PROMPT_NO_COMMIT,
    )

    # Every template names the task's ISOLATED worktree as its working
    # directory (otherwise the project root): under worktree isolation the
    # agent works — and the tester verifies — in `.drcode/worktrees/<id>`,
    # never in the user's main checkout (the #92194141 class: the tester
    # read the main checkout, found none of the task's uncommitted work and
    # returned a finished task to development).
    for template in (
        FEATURE_SYSTEM_PROMPT,
        BUG_SYSTEM_PROMPT,
        RESEARCH_SYSTEM_PROMPT,
        TESTER_SYSTEM_PROMPT,
        TESTER_SYSTEM_PROMPT_NO_COMMIT,
        TESTER_SYSTEM_PROMPT_COMMIT_NO_PUSH,
    ):
        assert template.startswith(
            "Working directory (under worktree isolation: the task's own "
            "isolated worktree\n"
            "`.drcode/worktrees/<task-id>`; otherwise the project root): "
            "{project_path}\n"
            "Relative tool paths resolve against it; run_bash starts there. "
            "Every\n"
            "run_bash call spawns a FRESH shell already in this directory — "
            "never\n"
            "prefix commands with `cd {project_path}` (it is a no-op); use "
            "relative\n"
            "paths. A `cd` inside one command does not persist to the next "
            "call.\n"
        )
    # The read-only subagent reads the parent's tree — same header, no shell.
    from drcode.prompts import SUBAGENT_SYSTEM_PROMPT

    assert SUBAGENT_SYSTEM_PROMPT.startswith(
        "Working directory (under worktree isolation: the task's own isolated "
        "worktree\n"
        "`.drcode/worktrees/<task-id>`; otherwise the project root): "
        "{project_path}\n"
        "Relative tool paths resolve against it. There is no persistent shell "
        "to\n"
        "`cd` around in — every tool call resolves relative paths against "
        "this\n"
        "directory, so never prefix paths with the project location.\n"
    )


def test_tester_prompts_pin_the_verified_tree() -> None:
    """Every tester variant must (a) say the working directory is the task's
    ISOLATED worktree, (b) forbid absolute paths / `cd` into the main
    checkout and (c) teach the grep-vs-read_file diagnostic — the #92194141
    incident: the tester read the main checkout by absolute paths, saw no
    diff there and failed a task whose work sat uncommitted in its worktree
    while grep_search (run in the worktree, where the old code was gone)
    returned nothing."""
    from drcode.prompts import (
        TESTER_SYSTEM_PROMPT,
        TESTER_SYSTEM_PROMPT_COMMIT_NO_PUSH,
        TESTER_SYSTEM_PROMPT_NO_COMMIT,
    )

    for template in (
        TESTER_SYSTEM_PROMPT,
        TESTER_SYSTEM_PROMPT_NO_COMMIT,
        TESTER_SYSTEM_PROMPT_COMMIT_NO_PUSH,
    ):
        normalized = " ".join(template.split())
        # (a) the isolated worktree is named, not just "project root".
        assert "the task's own isolated worktree" in normalized
        assert ".drcode/worktrees/<task-id>" in template
        assert "NOT the main project checkout" in normalized
        # (b) the hard prohibition on leaving the verified tree.
        assert "no absolute paths pointing into it" in normalized
        assert "no `cd` out of this working directory" in normalized
        assert "runs HERE, in this directory" in normalized
        # The wrong-tree conclusion is explicitly disarmed.
        assert "git diff main...drcode/<task-id>" in template
        assert "must never be reported as one" in template
        # (c) the contradiction diagnostic sits BEFORE step 1.
        assert "Steps:\n0. Pre-flight: confirm the tree" in template
        assert (
            "a read_file by an absolute path shows the old code while "
            "grep_search in the working directory cannot find the new one"
        ) in normalized
        assert "TWO different trees" in normalized
        assert "Never blame the tool" in normalized
        # The uncommitted-work fact is stated (each variant in its own words).
        assert "edits sit there UNCOMMITTED" in normalized


def test_templates_exist_in_package() -> None:
    from drcode.prompts import _PROMPTS_DIR

    for name in (
        "compaction.txt",
        "compaction.md",
        "compaction_tester.md",
        "feature_task_template.md",
        "init_repo.md",
    ):
        assert (_PROMPTS_DIR / name).is_file()


def test_feature_task_template_structure() -> None:
    """The bundled feature-request description template carries the four
    mandatory sections in order, the one-deliverable size rule (epic ->
    depends_on chain), the bounded-Verification rule (named suite + EXPECTED
    baseline, bare "tests are green" forbidden, pre-existing failures become
    separate bug reports) and the incident-#def088db worked example."""
    template = " ".join(load_feature_task_template().split())
    assert "## Deliverable" in template
    assert "## Files" in template
    assert "## Verification" in template
    assert "## Out of scope" in template
    # Section order.
    assert (
        template.index("## Deliverable")
        < template.index("## Files")
        < template.index("## Verification")
        < template.index("## Out of scope")
    )
    # Size rule: one independently committable step per task.
    assert "depends_on" in template
    assert "independently committable" in template
    # Bounded verification: named suite + baseline, bare criterion banned.
    assert "baseline" in template
    assert "tests are green" in template
    assert "FORBIDDEN" in template
    assert "create_bug_report" in template
    # The worked example (anti-pattern + correct 4-task slicing).
    assert "#def088db" in template
    assert "fp16/bf16" in template
    assert "depends_on chain of four" in template


def test_research_prompt_embeds_feature_task_template() -> None:
    """The research system prompt carries the feature-task template next to
    the task-creation rules; the feature and bug prompts do not carry it,
    and no placeholder leaks into any assembled prompt."""
    research = load_system_prompt(TaskKind.RESEARCH)
    template = load_feature_task_template()
    assert "## Deliverable" in research
    assert "#def088db" in research
    # Injected next to the task-creation block (after the STRICT RULE /
    # depends_on paragraph), before the later sections.
    assert research.index("STRICT RULE: create a task only") < research.index(
        "## Deliverable"
    )
    research_norm = " ".join(research.split())
    assert research_norm.index("chain them with depends_on") < research_norm.index(
        "## Deliverable"
    )
    # Scope: FEATURE/BUG prompts keep their own format.
    for kind in (TaskKind.FEATURE, TaskKind.BUG):
        prompt = load_system_prompt(kind)
        assert "## Deliverable" not in prompt
        assert "#def088db" not in prompt
    # The research prompt embeds the (possibly overridden) template text
    # verbatim; no placeholder survives anywhere.
    assert template.strip() in research
    assert FEATURE_TASK_TEMPLATE_PLACEHOLDER not in research


def test_feature_task_template_project_override(tmp_path: Path) -> None:
    """`.drcode/prompts/feature_task_template.md` overrides the bundled
    template in both the loader and the assembled research prompt."""
    override_dir = tmp_path / ".drcode" / "prompts"
    override_dir.mkdir(parents=True)
    (override_dir / "feature_task_template.md").write_text(
        "Custom feature template.\n## Deliverable\n- one thing\n"
    )
    assert "Custom feature template." in load_feature_task_template(tmp_path)
    research = load_system_prompt(TaskKind.RESEARCH, project_root=tmp_path)
    assert "Custom feature template." in research
    assert "#def088db" not in research
    # A research.md override WITHOUT the placeholder loses the template —
    # the override owns the whole base prompt (mirrors {web_fetch_note}).
    (override_dir / "research.md").write_text("Custom research prompt.")
    research = load_system_prompt(TaskKind.RESEARCH, project_root=tmp_path)
    assert "Custom research prompt." in research
    assert "Custom feature template." not in research


# Every behavioural rule the compressed static research prompt must keep
# (the prompt was trimmed ~30%: only duplication, worked BAD/GOOD examples and
# incident narratives may go — never a rule).
_RESEARCH_MUST_KEEP = (
    "HARD LIMIT: you NEVER change source code",
    "STRICT RULE: create a task only",
    "# Initiative boundary",
    "proposals",
    "{feature_task_template}",
    "search_task_history",
    "ask_clarifying_question",
    "transcription",
    "update_principle",
    "mark_unneeded",
    "delegate_research",
    "GOAL",
    "STARTING POINTS",
    "REPORT",
    "definitions of done",
    "## Deliverable",
    "## Out of scope",
    "tests are green",
)

# Size budget of the static research prompt: research.md + the inserted
# feature_task_template.md (bytes; was ~25 400 before the compression).
_RESEARCH_PROMPT_BYTE_BUDGET = 21_000


def test_research_prompt_keeps_all_key_phrases() -> None:
    from drcode.prompts import RESEARCH_SYSTEM_PROMPT

    assembled = RESEARCH_SYSTEM_PROMPT.replace(
        FEATURE_TASK_TEMPLATE_PLACEHOLDER, load_feature_task_template()
    )
    normalized = " ".join(assembled.split())
    for phrase in _RESEARCH_MUST_KEEP:
        assert phrase in RESEARCH_SYSTEM_PROMPT or phrase in normalized, phrase


def test_research_prompt_size_budget() -> None:
    from drcode.prompts import RESEARCH_SYSTEM_PROMPT

    assembled = RESEARCH_SYSTEM_PROMPT.replace(
        FEATURE_TASK_TEMPLATE_PLACEHOLDER, load_feature_task_template()
    )
    assert len(assembled.encode("utf-8")) <= _RESEARCH_PROMPT_BYTE_BUDGET
