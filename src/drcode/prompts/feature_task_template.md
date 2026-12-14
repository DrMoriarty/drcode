# Feature-request description template (create_feature_request ONLY)

A feature task is implemented and judged against its description ALONE: the
coding agent builds what it says, and the tester verifies by its Verification
section — nothing outside the description exists for either. Every
create_feature_request description therefore follows the four-section
structure below, with these exact headings in this order. Bug reports
(create_bug_report) and research tasks (create_research_task) keep their own
formats and must NOT use it.

Size rule — one deliverable per task. If the request contains MORE THAN ONE
independently committable step, it is an epic: split it into a chain of
create_feature_request calls (one four-section description each), chained with
depends_on in implementation order (also chain tasks touching the same files).
A task whose Verification cannot name a bounded check silently grows until
something unrelated breaks. The template:

## Deliverable
<ONE independently verifiable outcome, phrased so a tester can check it
without knowing any other task in the chain. If you need "and" to join two
independently committable outcomes, it is an epic — split and chain it.>

## Files
<Files/symbols this task touches, with paths — the concrete edit surface,
not "the storage subsystem".>

## Verification
<Bounded acceptance criterion — all three parts stated explicitly:
- WHAT is measured: the specific behaviour or property this deliverable
  adds (never "quality", never "the feature works");
- HOW it is measured: the exact command, suite or script — a named test
  file or `-k` selection; a bare "tests are green" / "all tests pass" is
  FORBIDDEN: it re-scopes the task to every failing test in the repository;
- WHICH baseline the result is judged against: the expected outcome of that
  same command on the pre-task state (e.g. "uv run pytest
  tests/test_storage.py -k 'fp16 or bf16' -n 4 — 9 passed, 0 failed;
  baseline on main: 7 passed, 0 failed").
Pre-existing unrelated failures are NOT fixed in this task: file each as its
own create_bug_report and list it under Out of scope.>

## Out of scope
<Explicit "do not do it here" list: adjacent problems, neighbouring
subsystems, failures filed separately, follow-up work. Never empty — at
minimum name the nearest adjacent temptation you are declining.>

Precedent (incident #def088db): a four-subproject fp16/bf16 feature (tensor
storage, GEMV, GEMM/KV-cache, accuracy validation) was filed as ONE task with
the criterion "tests are green" and ran for days on every failing test in the
repo. Correct: a depends_on chain of four single-deliverable tasks, each with
its own named test selection and baseline.
