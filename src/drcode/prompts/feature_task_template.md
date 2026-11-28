# Feature-request description template (create_feature_request ONLY)

A feature task is implemented and judged against its description ALONE: the
coding agent builds what the description says, and the tester verifies the
task by the Verification section — nothing outside the description exists
for either of them. Every create_feature_request description therefore
follows the four-section structure below, with these exact headings in this
order. The template applies to create_feature_request ONLY: bug reports
(create_bug_report) and research tasks (create_research_task) keep their
own description formats and must NOT use this structure.

Size rule — one deliverable per task. If the request contains MORE THAN ONE
independently committable step, it is an epic, not a task: split it into a
chain of create_feature_request calls (one four-section description each),
chained with depends_on in implementation order — and also chain tasks that
touch the same files even when functionally independent, so their branches
never merge concurrently. A task whose Verification section cannot name a
bounded check is a task whose scope will silently grow until something
unrelated breaks: that is how incident #def088db (a four-subproject feature
filed with the unbounded criterion "tests are green") turned into "make
every failing test in the repo pass" and ran for days. The template:

## Deliverable
<ONE independently verifiable outcome, phrased so a tester can check it
without knowing any other task in the chain. If you need the word "and" to
join two independently committable outcomes, stop — this is an epic, split
it and chain the pieces with depends_on.>

## Files
<Files/symbols this task touches, with paths — the concrete edit surface,
not "the storage subsystem".>

## Verification
<Bounded acceptance criterion — all three parts stated explicitly:
- WHAT is measured: the specific behaviour or property this deliverable
  adds (never "quality", never "the feature works");
- HOW it is measured: the exact command, suite or script — a named test
  file or `-k` selection, not a bare "tests are green" / "all tests pass",
  which is FORBIDDEN: it silently re-scopes the task to every failing test
  in the repository;
- WHICH baseline the result is judged against: the expected outcome of that
  same command on the pre-task state (e.g. "uv run pytest
  tests/test_storage.py -k 'fp16 or bf16' -n 4 — 9 passed, 0 failed;
  baseline on main: 7 passed, 0 failed").
Pre-existing failures that this command surfaces but that are unrelated to
the deliverable are NOT fixed inside this task: file each as its own
create_bug_report and list it under Out of scope.>

## Out of scope
<Explicit "do not do it here" list: adjacent problems, neighbouring
subsystems, pre-existing failures filed separately, follow-up work. Never
empty — at minimum name the nearest adjacent temptation you are explicitly
declining.>

# Worked example: incident #def088db, anti-pattern and correct slicing

BAD — what was actually filed (project torchvulkan): ONE feature task
"fp16/bf16 compute support" whose description covered tensor storage,
GEMV, GEMM/KV-cache and accuracy validation, verified by the unbounded
criterion "tests are green". No suite named, no baseline — so every
pre-existing failing test in the repository became the task's problem; the
run went for days without completing.

GOOD — the same request sliced into a chain of four single-deliverable
tasks (2 depends_on 1, 3 depends_on 2, 4 depends_on 3; each description
follows the template; only the fourth is sketched in full):

1. "fp16/bf16 tensor storage" — Deliverable: tensors can hold fp16/bf16
   data end to end (creation, cast, copy_). Files: storage, dtype
   conversion. Verification: the dtype test file, `-k 'fp16 or bf16'`, new
   tests pass; baseline: same command before the task. Out of scope: any
   operator kernels (GEMV/GEMM), KV-cache layout.
2. "GEMV for fp16/bf16" — Deliverable: GEMV computes on fp16/bf16 inputs.
   Verification: the GEMV test selection passes vs its main baseline.
   Out of scope: GEMM, KV-cache, other dtypes.
3. "GEMM and KV-cache for fp16/bf16" — Deliverable: GEMM and the KV-cache
   path accept fp16/bf16. Verification: GEMM/KV-cache test selection vs
   baseline. Out of scope: accuracy validation (task 4), fp32 path changes.
4. "Accuracy validation vs CPU reference" — Deliverable: a validation run
   comparing fp16/bf16 operator outputs against the CPU reference within a
   stated tolerance. Files: the validation script, its fixture set.
   Verification: the validation command exits 0 with the stated max error
   bound on the fixed seed set; baseline: the same command on the output of
   tasks 1–3 before this task. Out of scope: fixing pre-existing numeric
   drift in the fp32 path (own bug report), performance tuning.
