# drcode

Console AI coding agent (pydantic-ai + textual), inspired by opencode.
The center is not a chat session, but a **task** (feature request, bug report, or research question):

- work on a task looks like a dialog that starts with the task description; by default one task is *active* at a time, but with per-task worktree isolation up to **4 tasks develop in parallel**, each in its own worktree and on its own branch (`parallel_tasks`, see "Parallel development slots" below);
- while the agent works, you can create new tasks and put them in a **queue**;
- when a task finishes or a development slot frees up, the next queued task starts **automatically**;
- you can browse completed tasks and write into one — it re-enters the queue (or becomes active immediately if nothing is running).

## Appearance

![drcode TUI](screenshot.png)

## Install & run

From source (development):

```bash
uv sync
uv run drcode
```

Globally available from any project directory:

```bash
uv tool install .        # installs the `drcode` command into ~/.local/bin
# or, equivalently, with pipx:
pipx install .
# or plain pip (preferably into the user environment):
pip install .
```

Update after code changes: `uv tool install . --force` (pipx: `pipx upgrade .` or reinstall).
Uninstall: `uv tool uninstall drcode`.

The TUI operates on the **current directory** (`Path.cwd()`).

Voice I/O (push-to-talk dictation and spoken announcements, see below) is
built in — the `sounddevice` dependency ships with the package; its wheels
bundle PortAudio (on Linux install `libportaudio2`).

## Standalone binary

A self-contained bundle that ships its own Python interpreter and all
dependencies — no Python installation and no library versions required on the
target machine. Build it on each target OS/architecture (cross-compilation is
not supported):

```bash
bash scripts/build-binary.sh
# → dist/drcode/            (onedir bundle, run it as dist/drcode/drcode)
# → dist/drcode-<version>-<os>-<arch>.tar.gz   (distributable archive)
```

Install from a release archive:

```bash
tar -xzf drcode-<version>-<os>-<arch>.tar.gz
./drcode/drcode --version
```

The build produces an **onedir** bundle rather than a single-file executable
on purpose: a one-file PyInstaller binary unpacks its whole payload into a
fresh temp directory on every start, and on hardened macOS setups each
freshly written binary/dylib is then re-verified by the OS (hundreds of ms
per file), which made even `drcode --version` take 10+ seconds. With onedir
the payload is written once at unpack time and subsequent starts are fast
(~0.4s). Set `DRCODE_ONEFILE=1` to build a legacy single-file executable
anyway.

PyInstaller is provisioned automatically via the `build` dependency group
(`uv sync --group build --extra voice`). The bundle carries the voice
features on every platform: macOS/Windows via the PortAudio binary shipped
in the `sounddevice` wheel, Linux via an ALSA-only `libportaudio.so.2`
built from source during the build (`scripts/fetch-portaudio.sh`; needs the
ALSA headers — Debian/Ubuntu `libasound2-dev`). The binary reads the same
configuration (env vars,
`~/.config/drcode/drcode.json`, per-project `.env` / `.drcode/drcode.json`) as the
installed package.

## Desktop shells: DrCodeDesktop and DrCodeApp

Two desktop shells are built from the same `desktop/` tree around the same
unmodified onedir payload (above) — neither contains any drcode logic;
functional parity with the TUI holds by construction. The bundle's version
inside a desktop build is the repo root `version` file (same `v*` tag).

- **DrCodeDesktop** (current) — a thin pywebview client of the `drcode serve`
  core: it spawns the bundle as a headless REST+WS server with your chosen
  project folder as its working directory and loads the webui served by the
  core itself (the OpenCode pattern — a client of the core's surface, not a
  terminal emulator). A serve exit closes the window; closing the window
  terminates the serve process. Launching without `--project` (double-click)
  shows a native folder dialog first; the pick is recorded in the
  recent-projects list (`~/.config/drcode-desktop.json`).
- **DrCodeApp** (legacy) — the previous PTY-bridge client, kept buildable as
  a separate target: a pywebview window whose webview loads an xterm.js page
  served by the shell's own ws/pty server, with every tab spawning the
  payload as the plain TUI in a PTY — byte-for-byte the same TUI in a real
  terminal (bundled Nerd font, WebGL renderer, OSC 52 clipboard). One
  window, one tab per project.

Build (per platform; the drcode payload must exist first):

```bash
bash scripts/build-binary.sh                      # the payload: dist/drcode/
uv sync --group desktop --group build

# DrCodeDesktop (serve/webui shell):
# macOS: dist-desktop/DrCodeDesktop.app + dist/drcode-desktop-<v>-<target>.zip
uv run --group desktop --group build python -m desktop.packaging --target macos
# Linux: AppImage (bundles WebKitGTK) — needs libwebkit2gtk-4.1-dev etc.
uv run --group desktop --group build python -m desktop.packaging --target appimage
# Linux: .deb (depends on the distro's WebKitGTK instead of bundling it)
uv run --group desktop --group build python -m desktop.packaging --target deb

# DrCodeApp (legacy PTY shell) — the same targets with --legacy:
# macOS: dist-desktop/DrCodeApp.app + dist/drcode-app-<v>-<target>.zip
uv run --group desktop --group build python -m desktop.packaging --target macos --legacy
uv run --group desktop --group build python -m desktop.packaging --target appimage --legacy
# .deb installs as package `drcode-app` → /opt/drcode-app/ + /usr/bin/drcode-app
uv run --group desktop --group build python -m desktop.packaging --target deb --legacy
```

Both flavors land in `dist-desktop/`/`build-desktop/` (NOT the repo root
`dist/`): on macOS's case-insensitive filesystem, a shell output named like
the payload (`drcode`) would collide with it and corrupt it.

Run the shells from source (dev mode; the payload resolves from
`desktop/resources/` or `dist/`):

```bash
uv run --group desktop python desktop/app.py --project /path/to/project              # DrCodeDesktop
uv run --group desktop python desktop/app.py --dev --legacy-pty --project /path/to/project   # legacy PTY mode
```

Signing/notarization on macOS: local builds are ad-hoc signed (right-click →
Open on first launch); release builds pass `DRCODE_CODESIGN_IDENTITY` with a
Developer ID Application certificate, then notarize the zip. Tag-driven
releases (push a `v*` tag) build the desktop artifacts in CI alongside the
terminal bundles and attach them to the same GitHub Release — see
`desktop/README.md` for architecture notes and the "Legacy shell (DrCodeApp)"
section for the legacy flavor's mechanics.

## Configuration

Model selection is two-level:

- **User level** (`~/.config/drcode/`) — the provider/model catalog `models.json`, edited via Settings → **Provider catalog…**: OpenAI-compatible endpoints with their API keys, auto-discovered or hand-entered models (with context sizes and optional per-model compaction limits) and per-role defaults. A provider can also carry an `extra_body` — an arbitrary JSON object merged into every request body of that provider's models, for the vendor-specific options the plain OpenAI-compatible field set doesn't cover. The catalog is shared by every project.
- **Project level** (`.drcode/drcode.json`) — a model per agent role (coding / research / tester / compaction / resolver), chosen in Settings ("Coding model: …", "Resolver model: …" etc.) either from the catalog or as a **custom model** (a free-form connection stored under `custom_models[role]`, one independent entry per role). Switching a role to a catalog model parks its custom model — the picker offers it back as "Custom: <model-id>" without re-entering anything. The research and resolver roles need no explicit pick: when nothing is selected for them anywhere, they transparently run on the coding model — pin a dedicated model only if you want a cheaper one for the read-heavy analysis load (research) or the conflict-resolution rounds (resolver).

Each role can also have an ordered **availability fallback chain**: the project's picked model is tried first, then the user-level chain for the role (`defaults[role]` in `models.json` — a primary plus up to two fallbacks, built in the catalog from the models you mark as favorites with a tier 1–3). At run start the distinct providers of the chain are probed (bounded by one short timeout in total, so the delay never scales with the chain length) and the first reachable one serves the request. Env overrides and per-role custom models skip the probing entirely, exactly as before.

A plain env override still wins over both levels (or a `.env` file in the project root):

```bash
DRCODE_MODEL=gpt-4o
DRCODE_BASE_URL=https://api.openai.com/v1   # or your own endpoint
DRCODE_API_KEY=sk-...
DRCODE_MAX_CONTEXT_TOKENS=200000            # context window of the model
DRCODE_MAX_TOKENS=8192                      # per-response output cap
DRCODE_COMPACTION_THRESHOLD=80              # % fill at which history is compacted
```

Non-provider settings (`DRCODE_COMPACTION_THRESHOLD`, `DRCODE_REQUEST_LIMIT`) may also live in `~/.config/drcode/drcode.json` or `<project>/.drcode/drcode.json` (env > project json > user json > defaults).

If nothing anywhere provides a model (no env vars, an empty catalog and no project selection), the TUI opens a **first-start setup dialog**: model and endpoint are required, the API key and context size are optional; Save probes the endpoint live (the verified availability endpoint is cached for cheaper later checks) and stores the model as a custom model for the coding, tester and compaction roles into `<project>/.drcode/drcode.json` (research keeps its coding fallback). ESC skips it — the app stays usable without a model (tasks can be created and browsed, nothing runs). Projects/configs from older versions with flat model keys in their drcode.json files are migrated automatically on startup (user flat config → catalog with all role defaults; project flat config → three per-role custom models), and the flat keys are then ignored.

Without a configured model every message fails with "Model is not configured". If the project root contains an **AGENTS.md**, its content is appended to the agent's instructions — and if it doesn't, the app offers on startup to create one with a pre-filled research task (the same one the Settings palette's "Update/create AGENTS.md" entry runs).

## External MCP servers

Agents can use tools from **external MCP servers** (stdio processes or HTTP
endpoints) alongside the built-in tools. Servers are configured in a separate
`mcp-servers.json` file — not in `drcode.json` or `settings.json`, because the
file carries secrets (env vars, auth headers):

- **User level**: `~/.config/drcode/mcp-servers.json` — servers useful in every
  project (e.g. an SSH execution server);
- **Project level**: `<project>/.drcode/mcp-servers.json` — servers of one
  project. This file is gitignored and written with mode `0600`.

The two layers merge on load (union by the record `id`, the project record
wins; a per-file `roles`/`tool_budget_tokens` key from the project layer
overrides the user layer's). A corrupted file is skipped whole with a warning
in the task's chat, never fatal; a junk record inside a valid file is dropped
without invalidating the others.

An annotated template covering every field — stdio (`command`/`args`/`env`),
http (`url`/`headers`), tool allow/deny filters, prefixes, timeouts — is
scaffolded into every project on first start as
`.drcode/mcp-servers.json.example` (shipped with drcode itself as package
data): copy it to one of the two locations, drop the `_`-prefixed comment
keys and edit.

Key rules:

- **The `roles` matrix is the only switch.** A server only reaches an agent
  when its `id` is listed under that role (`coding`, `tester`, `research`,
  `resolver`); an empty/absent matrix means no role gets any MCP tools. The
  compaction summarizer and the read-only research subagents never receive
  external tools.
- **Tool names are prefixed**: a server's tools appear to the agent as
  `<prefix>_<tool>` (the prefix defaults to the record's `id`), so they can
  never collide with the native tools or with another server's.
- **Nothing from MCP can kill a run**: an unavailable server degrades to a
  warning and an empty tool set; a failing tool call becomes a model retry;
  every output is wrapped in an explicit UNTRUSTED-data frame. A server whose
  tool list is estimated above `tool_budget_tokens` (default 10000) does not
  attach — narrow it with the record's `tools_allow`.
- **MCP tools bypass drcode's own safety policies** (the write jail and the
  `run_bash` network rules are checks inside the native tools): an MCP tool is
  the external server's code acting with the server's authority — only connect
  servers you trust.

## Task pipeline

Tasks flow through a pipeline, mirrored by the sidebar: QUEUE → NEEDS CLARIFICATION → ACTIVE → TESTING → COMPLETED, plus ON HOLD.

- **Kinds** — every task is a `feature` (F), `bug` (B) or `research` (R). Each kind has a dedicated system prompt: feature tasks are encouraged to refactor and restructure, bug tasks must keep changes minimal, research tasks answer questions or update docs. A research agent can also file new tasks on the user's behalf (`create_bug_report` / `create_feature_request` / `create_research_task`, placed by the ordinary queue rules — the last one lets a branched investigation be decomposed into separate research tasks instead of one transcript), commit its documentation edits (`git_commit_docs`) and search/browse the task archive (`search_task_history` — see "Task archive search" below — and `recent_tasks`, the newest-created tasks with an optional kind filter).
- **Todo checklist** — feature agents plan multi-step work with `todo_create` / `todo_update` (registered for feature tasks only — bug tasks, research tasks and the tester get no todo tools, which structurally prevents the one-item-list-on-a-small-bugfix anti-pattern; a checklist requires 3+ items). The list lives on the task and is shown as a read-only panel between the chat log and the input. Feeding it back to the model is opt-in (`todo_tail` in `.drcode/settings.json`, default off): when on, every model request of the run carries a synthetic tail message with the current checklist state — recomputed per request and appended at the tail of the prompt, so a mid-run checklist mutation never invalidates the server-side prefix cache; when off, the checklist is TUI-only. The toggle is read at activation, so it applies to the next activation of each task.
- **Product goals** — a long-lived roadmap registry (`idea` / `goal` / `milestone`, decomposable into sub-goals) lives per project, separate from the task backlog: `ctrl+y` (or "Create goal…" in the Settings palette) captures one, the sidebar shows a GOALS block, and a task can be linked to a goal (the goal screen's `T` preset, or the research agent's goal tools — which change the roadmap only on your explicit request). The coding agent sees a compact "Task goal" block in its context for a linked task; the full detail (notes, decomposition, linked tasks' live statuses) stays behind its scoped `read_goal` tool, so planned work is planned against the roadmap instead of being reinvented.
- **Context management (`mark_unneeded`)** — the agent can mark its own stale tool results (a huge file it has already digested, a grep superseded by a later one) as unneeded; marked results collapse to short stubs in ONE batched unload — a single prompt-cache invalidation — at a third of the model's window, and forcibly right before a full compaction. Call/return pairs always survive. The dynamic hint reminding the model of the tool when the fill passes half the window is opt-in (`eviction_hint` in `.drcode/settings.json`, default off).
- **File-overlap scan** — when a new task is created (form, headless CLI or the research agent's reports), path-like tokens from its description are compared against the descriptions and edited files of the unfinished tasks; an overlap not covered by a declared dependency appends a warning to the task's chat and is reported back to the creating research agent, which is expected to chain the tasks with an explicit `depends_on` instead of leaving the collision to the merge stage.
- **Degenerate tool-batch guard** — a model response that emits the same tool call several times in parallel gets the duplicates deduplicated, and at most `tool_batch_limit` (default 8) distinct calls of a response actually run; the degradation is logged as a service event instead of confusing the transcript.
- **Auto-completion** — when the agent finishes a run with nothing pending, the task moves on by itself (as if you pressed done). Documentation tasks skip testing and complete right away.
- **Tester agent** — after every completed task a separate QA agent verifies the project: it detects available linters/tests/build commands, runs them, and labels the task ✅ passed or ❌ failed (only the tester can complete a task after testing). It receives the whole conversation — the original task plus any mid-flight clarifications — not just the first message. On success, in a git repository, it stages the changes, commits them with a message paraphrasing the original task (appending `Fixes #N` for tasks imported from GitHub issues) and best-effort pushes them to the remote. On failure it creates a **bug report task** at the head of the queue. Failed tester runs are retried automatically with capped exponential backoff.
- **Context compaction** — when the conversation fill reaches `DRCODE_COMPACTION_THRESHOLD` (80 % of the context window by default), a tool-less summarizer rewrites the transcript into a structured summary before the next turn; the original user prompts stay verbatim, so long-running tasks never hit the context ceiling. The compaction cycle is guarded against livelocks: if a compaction stops making progress (the transcript's context floor exceeds the hard limit, or per-turn growth keeps re-crossing the threshold — 3 consecutive useless compactions), the pause→compact→resume loop stops with a diagnostic service event instead of spinning until the stall timeout. On top of that, the project setting `compaction_resume_min_tokens` (default off) force-compacts an idle-resumed transcript before its first turn when its estimated fill exceeds the value — a cold re-read then happens over a compact history instead of the full one (a threshold below 20000 keeps the feature off). A **model switch between runs** (including across a drcode restart: the run-start model key is persisted on the task) always strips the previous model's thinking parts from the transcript — a cross-provider resume would otherwise fold the foreign raw reasoning into the new model's assistant content — and additionally force-compacts a transcript over ≈20000 tokens, plus a short takeover note so the new model knows it inherited the task mid-way.
- **Pipeline gate** — while any task is awaiting verification, no new development starts: testing always has priority over the queue.
- **Parallel development slots** — with per-task worktree isolation on (`task_isolation: worktree` in `.drcode/settings.json`), several independent tasks develop at once, each in its own worktree and on its own `drcode/<id>` branch. The limit (`parallel_tasks`, 1–4, default 1 — also in `.drcode/settings.json`, changeable from the Settings palette) fills from the queue automatically; lowering it never kills running tasks, it only stops new promotions until the slots drain. New task branches are forked from the `isolation_start_branch` setting (Task settings → "Isolation start branch"; empty = the main checkout's current branch) — pinning a named branch keeps the forks stable even while your main checkout is mid-rebase on a detached HEAD (a detached HEAD with no pinned branch refuses the isolation for that activation). The tester stays **single** by design: testing never occupies a development slot, and while any task is awaiting verification nothing new starts — concurrent tasks each run their own linters/tests, so pick slots to match what your machine (and the projects' ports/services) can take. Sibling tasks sharing a dependency still edit different worktrees, but if they touch the same files their merges can conflict — when that happens drcode takes over the cleanup (see "Merge conflict resolution" below). Without worktree isolation the setting is dormant (behaves as 1, with a warning at startup).
- **Clarifying questions** — the agent can pause a task with a question (optionally with suggested answers rendered as clickable options). An answered task re-enters the pipeline at the head of the queue.
- **Interrupted work is never lost** — aborting (Esc) or an agent error leaves the partial work in the transcript; the next activation resumes the attempt without re-sending the prompt. A task whose run crashed is demoted to the queue and retried, while a dead gateway can't loop the whole queue through the error.
- **Transient network failures are retried in place** — a run that dies with a transport error (connection refused, timeout, DNS failure) or HTTP 429 rate limiting is retried without changing the task's status, after a 5 s doubling backoff capped at 60 s, at most 5 times; the retry budget resets after any successful model call. When the budget is exhausted by a **sustained outage** (every retry failed, no success in between — e.g. the machine slept through the gateway's downtime), the run switches to **outage mode** instead of failing: the task keeps its status and keeps retrying in place on the same doubling backoff capped at 15 minutes, gated by a cheap TCP probe to the gateway (while the host is unreachable, full model requests fire at most once a minute). Any successful model call clears the outage and resets the counters; only a run that exhausts its budget *without* a sustained outage falls to the ordinary failure path (requeue + session exclusion).
- **Stall watchdog** — a run that stops showing any sign of life (no stream deltas, no tool events) is aborted and restarted automatically after the configured stall limit (15/30 min, 1/2 hours, or never; 30 min by default, per project in `.drcode/settings.json`): the agent resumes via a continuation turn, the tester gets a fresh round. With parallel slots every running task has its own deadline — a nudge touches only the stalled run, healthy siblings keep working. The same nudge is available manually with `ctrl+r` on an active or testing task. Every automatic nudge is logged into the task's service events.
- **Restart-safe** — on startup, stale active tasks are re-queued, and tasks stuck in TESTING are re-tested first, before any queued task is taken into development.
- **Failed-queue rescue** — a task whose run crashed with a non-retryable error (a broken/unconfigured model; network outages are absorbed by outage mode above, so they never reach this path) is excluded from promotion for the rest of the session, so one broken task can't loop the queue. But when *every* queued task is failed and nothing is running, the exclusion is forcibly lifted and the backlog re-runs (with capped exponential backoff between rescue rounds, reset by any successful model call) — the queue keeps working instead of dead-ending until restart. A **deterministic gateway rejection** (HTTP 400 repeated on a re-sent request that already failed the same way) also marks the task dead: retrying is guaranteed to reproduce the error, so the rescue carousel never starts.
- **Queue ordering** — bug reports always come first (newest at the head, so tester-created bugs are picked up immediately); answered clarifications follow, then creation order; tasks blocked by dependencies sink below every runnable one. The kind of a still-queued task can be changed: re-typing to bug moves it to the head, to feature — to the tail.
- **Dependencies** — a task can wait for other tasks: click the cyan `+` next to the dependency list in the task header (second row, offered for queued and held tasks) and pick the blocking task in the filtered picker, or press `ctrl+g` in the new-task form and enter comma-separated task ids. Dropping a dependency of a queued/held task is done with the small red ✕ next to its `#id` in the task header — the force-start: clicking it asks for confirmation, the task stops waiting for it and the manual override is logged into its service events. A dependency is satisfied only when it is **completed AND merged**: its task reached COMPLETED and — when per-task worktree isolation is on — its `drcode/<id>` branch is gone or fully merged into your base branch. The check is dynamic (fresh git state at every promotion attempt, re-polled by a 30 s tick even while the pipeline is otherwise idle): merging a dependency by hand unblocks the dependents immediately, and a deleted dependency is judged by its surviving branch. Blocked tasks show a 🔒 marker in the sidebar; the task bar lists each dependency with its state. Without worktree isolation (the default) there is nothing to merge — the gate degenerates to "COMPLETED"; the merge guarantee only means something under isolation (or when your workflow hooks merge). For a queued or held task every listed dependency also carries a small red ✕ next to its `#id`: clicking it asks for confirmation and then drops **that one** dependency — the manual force-start (the task stops waiting and becomes eligible for development immediately, the override is logged into the task's service events).
- **Hold / delete / cancel** — park a queued task out of the backlog (input keeps accumulating while held, and an unanswered clarification is preserved), delete a held task entirely, or cancel a task (queued or already in TESTING): pending input is dropped and it completes immediately, skipping the tester.
- **Auto-cleanup** — completed tasks older than the retention period are deleted at startup. The setting (7/30/90 days or never) is per project, stored in `.drcode/settings.json`.
- **Keep computer awake** — while the pipeline has work (any task queued/active/testing or a run in flight, `keep_awake` in `.drcode/settings.json`, toggle in Settings → Task settings), drcode holds a system-sleep assertion: macOS runs `caffeinate -i -s`, Windows holds `SetThreadExecutionState`, Linux is a no-op. This keeps the network alive through long queues — a machine that dozes mid-run tears every concurrent connection down, and the retry budget doesn't survive a full sleep. When the queue empties, the assertion is released and the machine may sleep as usual. Note: the assertion does **not** stop the macOS clamshell sleep (lid closed on battery) — that's a separate power mode no user-land assertion can override.

## Custom team workflow

A team can give the pipeline its own branching / merge / review process — including an **external code review** that can send a task back for rework — without changing the UI and without new task statuses. The workflow is enabled by the mere presence of the files (a solo developer without them keeps the default behaviour):

- **`.drcode/git-workflow.md`** — the team's process rules in plain prose: injected into the coding agents' prompts (replacing the built-in "Never commit to git" sentence) and appended to the tester's, so commits/pushes/PRs follow the same rules.
- **`.drcode/workflow.py`** — hard gates: optional Python hooks (`on_task_start`, `on_development_done`, `on_tester_passed`, `on_review`, `on_accepted`, `on_research_accepted`) run in an isolated subprocess with a JSON contract. `on_tester_passed` is the unconditional post-verification hook (e.g. `uv tool install . --force` after every PASSED task). `on_review` is the external review: a *reject* re-queues the task with the reviewer's comment (the agent reworks it in the same transcript), an *accept* completes it and runs `on_accepted` (merge the PR, delete the branch), a *pending* verdict releases the pipeline and the verdict is polled later; after 3 consecutive rejects the task is parked on hold for a human. A failing review is fail-closed — the task waits, nothing is waved through. In frozen bundles the hooks run through the binary's hidden `--run-hook` flag, so the custom workflow works in the standalone binary and DrCode Desktop too. `on_accepted` fires for coding tasks; `on_research_accepted` is its counterpart for research tasks (their documentation commits need merging, not code — the hook payload uniquely carries the project path and base branch).

`.drcode/git-workflow.md`, `.drcode/workflow.py` and `.drcode/drcode.json` are committable (drcode's `.gitignore` management covers only the private state: tasks, settings with secrets, sync bookkeeping). **Security:** `.drcode/workflow.py` is arbitrary code running with your user permissions — never trust it from a repository you did not author. Full format description: [docs/workflow.md](docs/workflow.md).

#### Example: automated dependency chains

drcode itself never merges — but the `on_accepted` hook can. Combined with task dependencies this builds fully automated chains: each task of a chain waits for its predecessor to be **completed and merged**, then starts on a fresh base.

```python
# .drcode/workflow.py — merge each accepted task's branch into the base
# branch (requires the project setting task_isolation: worktree, which
# gives every task its own branch drcode/<task-id>).
import subprocess
from pathlib import Path


def on_accepted(task) -> None:
    branch = task["worktree"]["branch"]  # drcode/<task-id>
    # With isolation on the hook's cwd IS the task's worktree
    # (<project>/.drcode/worktrees/<id>): the main checkout is two
    # levels up.
    project = Path.cwd().parent.parent
    subprocess.run(
        ["git", "-C", str(project), "merge", "--no-ff", "-q", branch],
        check=True,
    )
    # Optional housekeeping once the work is reachable from the base:
    subprocess.run(["git", "-C", str(project), "branch", "-d", branch], check=True)
    return {"text": f"merged {branch} into the base branch"}
```

With this hook, chaining tasks in the form (`ctrl+g`, e.g. `depends on: ab12cd34`) runs them strictly one after another, each merging before the next one is eligible — without the hook, drcode keeps the branches unmerged and reminds you, and you merge by hand whenever you decide the work is ready.

## Merge conflict resolution

Everything below applies under worktree isolation (`task_isolation: worktree`), where each task lives on its own `drcode/<id>` branch. drcode still never merges into your checkout on its own — but when an automated merge of a task branch fails with conflicts (typically your `on_accepted` hook), drcode takes over the cleanup instead of leaving you a broken checkout:

- **Parked conflict** — the failed merge is reversed into the task's worktree (the base branch is merged INTO `drcode/<id>`, where the task is the only writer): the conflict lives on the task branch, your main checkout stays untouched and clean.
- **Merge engine (LLM-free)** — the conflict is triaged into a structured JSON report (`.drcode/merge_reports/<task-id>.json`; kinds: content, add-add, modify-delete, rename-rename, rename-delete, delete-delete) and only provably-safe auto-resolvers are applied: byte-identical both-sides content, zdiff3 markers and rerere replay. Anything else stays conflicted for the next stage.
- **Agent resolver round** — when auto-resolution cannot finish, a dedicated resolver agent attacks the parked conflict in an isolated transcript round (its own model role, falling back to the coding model — see Configuration). It receives the triage report, the task's intent and both sides' changes, then must pass a full verification funnel: mechanical checks (compile / ruff / pyright, run from the project's own environment — `uv sync` is allowed when needed), the project's test suite, and an intent-preservation review of `diff(resolved, ours)` + `diff(resolved, theirs)` — the guard against silently losing a piece of someone else's feature; the review is window-aware and chunked (the diff budget comes from the reviewer model's context window, large diffs go through per-chunk reviewer passes with folded verdicts), and the reviewer itself retries on its own backoff budget so an infrastructure hiccup doesn't kill the round. A **lost** intent verdict — or a mechanical-check failure — triggers a bounded targeted-repair round on the parked conflict instead of an immediate rollback; only when the repair budget is exhausted does the worktree roll back to the pristine conflict, marking the task **needs_human** (a ✋ marker in the sidebar) and logging the funnel report into the service events. The resolver's edits are confined to the triage report's paths — anything outside the set is blocked and logged. Nothing is ever committed on a partial pass.
- **Manual resolution** — `ctrl+m` (or the ⎇ counter in the header) opens the conflict screen for the viewed task — or the first task that carries one (`needs_human` first, then unmerged completed branches). With more than one candidate a compact task list opens first: each row shows the branch and its freshly computed merge state (conflict / ff-ready / staged / unmerged), `enter` opens the per-task screen, `a` hands the task to the automatic resolver and `m` acts on a ready branch directly (fast-forward the base, commit a staged resolution, or prepare a plain unmerged branch); `r` refreshes the states. It shows a per-file zdiff3 hunk view with per-hunk decisions (`o` = ours, `t` = theirs, `b` = both, `e` = open the file in an external editor), the same verification funnel rendered in-screen (`v` to run it), failing-check details (`d`, then `[` / `]` to step through the raw outputs; `E` opens the full report file), an armed second-press commit (`s`) that is only possible after a full funnel pass (`a` aborts the merge), plus `A` (launch the automatic agent resolver from the screen), `f` (fast-forward the base branch when nothing is left to resolve) and `r` (re-read the merge state). When the agent resolver gives up on a task, the screen offers itself with a toast — a modal never steals focus mid-run.

## GitHub Issues integration

drcode can turn a repository's GitHub issues into local tasks automatically. Configure it in the TUI (Settings → "GitHub integration"): enable switch, personal access token (needs repo read access), repository name (a pasted URL is normalized to `owner/repo`), and the sync interval (1/2/4 hours). The first cycle runs shortly after startup, then on schedule.

- Open issues labeled `bug` become local **bug reports**, labeled `enhancement` — **feature requests**.
- Issues labeled `invalid`/`wontfix`, or with neither actionable label, are dismissed: recorded as seen and never reconsidered (an unlabeled issue is picked up if it gets a label later).
- Every imported task carries the issue number; on success the tester appends `Fixes #N` to its commit message so GitHub links the commit back to the issue.
- Very long issue bodies are capped (8000 chars) so one pathological issue can't blow the agent's context.
- Sync results (including failures) are logged to the task history / service events and reported via push notifications.

A sync cycle can also be run headlessly, e.g. from cron: `drcode --git-hub-sync` (see below).

## Push notifications (ntfy.sh)

Per-project push notifications about pipeline events via the public [ntfy.sh](https://ntfy.sh) service — handy for overnight runs. Enable in the TUI (Settings → "Notifications") by picking an unguessable topic and subscribing to it in the ntfy app; messages carry the project folder name in the title.

Reported events:

- task status changes — except those directly caused by the user sitting at the computer (typing, cancelling, holding, pressing Done);
- GitHub sync cycles, with imported/skipped counts;
- settled pipeline states — the queue is empty, or tasks remain but none can be developed (all on hold, awaiting clarification or failed); these are deduplicated, so repeated pipeline re-evaluations never spam identical messages.

Delivery is fire-and-forget and can never stall the UI or an agent run: it happens in a short-lived daemon thread and every failure is swallowed (surfaced as an in-app toast). A notification that couldn't be sent (network down, timeout) is **not lost**: it is persisted in `.drcode/pending_notifications.json` and re-delivered in strict FIFO order, retrying every 15 minutes; a re-sent notification says so, with the moment it originally arose.

## Voice I/O

Speech features over an OpenAI-compatible audio API (`POST /audio/transcriptions` for ASR, `POST /audio/speech` for TTS), configured per project via Settings → **"Voice: …"** (the `sounddevice` audio backend ships with the package; off by default — everything empty = the features are off):

- **Push-to-talk dictation** — `ctrl+b` in a chat input or the new-task form starts the microphone; a second press uploads the recording and inserts the recognized text at the cursor (you edit before sending), `escape` discards it. Everything audio/network runs in worker threads, so the UI never freezes; any failure (no config, no microphone, network) is a readable toast.
- **TTS announcements** — the same events that drive push notifications can be spoken aloud (per-event checkboxes in the dialog: task completed, tester failed, queue became empty). Phrases are synthesized and played one at a time by a background worker with a bounded queue, so a burst of events never stacks up minutes of speech; user-caused events (typing, pressing Done) are never voiced.

Configuration: audio API base URL (the dialog is prefilled with the default gateway), API key — leave it empty to reuse the token of the user-catalog provider whose host matches the audio URL's host —, the ASR and TTS model ids, the speaker voice (`alloy` by default) and the announcement checkboxes. Everything empty = the features are off. The models are stored in `.drcode/settings.json` (`voice_*` fields), not in the model catalog — their ids contain `/`, which would collide with the `<provider>/<model-id>` reference format.

## Headless CLI

One-shot commands without the TUI (the pipeline itself is left to the next interactive start):

```bash
drcode --bug-report DESC          # create a bug report task
drcode --feature-request DESC     # create a feature request task
drcode --git-hub-sync             # run one GitHub Issues sync cycle and exit
```

`--bug-report` / `--feature-request` store the description as the task's first queued message (the title is derived from its first line) and print the created task's id. `--git-hub-sync` prints the cycle summary; exit codes: 0 success, 1 integration not configured, 2 sync failed.

## Tools & safety

The agent has filesystem and shell tools: `read_file`, `write_file`, `edit_file`, `glob_files`, `grep_search`, `run_bash`, `ask_clarifying_question`. Feature agents additionally get the todo checklist tools `todo_create` / `todo_update`; research agents get `create_bug_report`, `create_feature_request`, `create_research_task` and `git_commit_docs` (which commits only the files the task itself edited and pushes when a remote is configured). Coding and research agents can also spawn **read-only research subagents** (`delegate_research`): a wide-but-shallow reading job (survey a subsystem, map call sites, scan many files) is delegated to a short-lived nested agent whose toolset is strictly read_file/grep/glob/task-search — no writes, no shell, so it can never race the parent's edits. Enabled per project in Task settings → "Subagents (coder)" / "Subagents (researcher)" (the concurrent cap, off by default); the parent receives only the subagent's final report. A failed call (model/network error or timeout) does not spend the run's budget — its slot is returned, up to two refunds per run; an empty answer does spend it. It is worth using because the parent's own reads are permanent context (each one moves it toward a compaction that summarizes and loses detail), while a subagent's reads cost it nothing.

- Reading and searching work anywhere; writing is jailed to the project root and the task's personal scratch directory `/tmp/drcode/<task-id>` (symlink-aware, so `/private/tmp` on macOS counts too) — the rest of `/tmp`, including other tasks' scratch directories, is off-limits. Violations are refused, logged into the task's service-event history and returned to the model as a retry prompt. The scratch directory is created lazily on first use, removed when the task completes or is deleted, and `run_bash` points the child process's `TMPDIR` at it.
- `run_bash` inspects the command first and refuses `rm`/`mv`/`cp` whose path arguments escape the writable area.
- The tester runs with read-only tools; its single write exception is `git_commit`, allowed only after all checks passed.

## TUI

- Streaming chat: assistant answers and model reasoning render live in the chat log (markdown for answers, collapsible gray blocks for reasoning and tool calls, showing the tool name plus its primary argument).
- Sidebar grouped by pipeline stage with per-task markers: kind letter, status icon, verification label, viewed highlight. Sections collapse/expand via click, Enter or Space on the section header.
- Task status bar (top) with kind, id, creation date, status — and the **context fill** in the right corner: tokens and percent of the model's context window (amber near the limit, red at it; the final value is restored from the saved transcript for finished tasks). Clicking the 🧠 token figure opens the **context layout dialog**: the ≈ breakdown of what is actually inside the context slot (system-prompt parts, tool descriptions, transcript parts by kind) for both the development and the latest testing transcript, alongside the exact API-reported figures — last context fill, cache split and cumulative usage. The estimate uses the chars/4 heuristic (no tokenizer — the model is any OpenAI-compatible endpoint), so every estimated figure is marked ≈ and its sum is not normalized to the exact fill. The second header row carries the clickable task metadata: the dependency list (`#id` opens that task, and for a queued/held task every `#id` is followed by its own red ✕ — the confirmed dependency removal, i.e. the manual force-start), the goal link with its ✏/✕ icons, the GitHub issue number and the worktree branch (click copies it).
- Activity indicator: whether the agent/tester is making progress or has gone silent (hung request, long tool), with the currently running tool, its age and a live tok/s streaming-rate figure.
- Model connection status, checked every 30 s; recovery from an outage un-blocks the tasks whose runs died with it. The expandable header shows the endpoint URL, probe latency, the consecutive-failure and network-retry counters, and the session's exact cumulative token usage (`in` / `cache read/write` / `out`, summed over every model call of the session — main agent, tester and compaction summarizer alike).
- Working-agent badge in the terminal tab title (`F`/`B`/`R`/`T` for feature/bug/research/tester) — visible at a glance when drcode sits in a background tab.
- Copy on select: selecting text in the chat copies it to the clipboard (with a toast; `pbcopy` fallback on macOS).
- Multi-line chat input (Enter sends, Shift/Alt+Enter inserts a newline) that grows with the draft; the new-task form (Tab toggles the type, Ctrl+Enter creates). Shift+Enter reaching the app as a distinct key requires a terminal with the kitty keyboard protocol (iTerm2, Ghostty, kitty, DrCode Desktop, …); Terminal.app can't report it — use Alt+Enter there (sent as the legacy ESC+Enter sequence and decoded back to `alt+enter` by a drcode parser fix; stock textual 8.2.8 would collapse it to a plain Enter). Between the chat log and the input sits the todo checklist panel of the viewed task (hidden while empty).
- **Task archive search** (`ctrl+f`, or "Find task…" in the Settings palette): a keyword search dialog over the whole task archive in every status (queued, hold, active, testing, completed, awaiting clarification). Case-insensitive substring matching over task titles, user prompts, pending input, edited file paths, the agent's final summary and service events — several keywords combine with AND, with an OR fallback under an explicit preamble; light trailing-stem matching lets word forms hit each other. Results are ranked by keyword occurrences and shown two per row (id, status, date, prompt snippet); `c` copies the task id, Enter opens the task. The same index backs the research agent's `search_task_history` tool, so the agent itself can answer "has this been worked on / broken / planned before?" without reading raw task JSONs.
- Settings palette (`ctrl+s`): system commands, themes, "Update/create AGENTS.md" service task (a pre-filled research task that writes or refreshes AGENTS.md), and the "Task settings…" modal with the project preferences grouped into three sections: Workflow ("Workflow preset" — one-pick combos like Local sandbox (everything commits locally, worktree per task), Team / PR flow (both agents commit + push) or Minimal (no tester, no git), plus "Task isolation", "Isolation start branch", "Parallel tasks", "Worktree removal" / "Worktree snapshot" and "Subagents (coder)" / "Subagents (researcher)" — the read-only `delegate_research` caps, see "Tools & safety"), Testing ("Verification" — whether the tester round runs at all, "Max development rounds", "Nudge stalled agent after", "ESC stop behavior" — double-press confirm by default or instant abort, see the Keys table) and Git ("Git (tester)" and "Git (research)" — per-role policies: `commit + push`, `commit locally` or `off`, "Auto-delete completed tasks" and "Keep computer awake"). Nothing is persisted until Apply; coupling conflicts show up as live hints with fix buttons, and the bottom of the dialog shows the status of the optional custom team workflow (`.drcode/git-workflow.md` / `.drcode/workflow.py`). The tester policy is dormant while Verification is none (a startup warning says so). "Parallel tasks" (1–4) is effective only with "Task isolation: worktree" (the picker refuses a value above 1 otherwise). The main palette also holds the "Model settings…" sub-palette (the provider catalog and a model picker per agent role), the "GitHub integration: on/off" entry (token, repository, sync interval), "Notifications: on/off" (ntfy.sh topic) and the "Voice: …" entry (dictation and announcements; the announcement phrases speak Russian or English — selectable in the voice dialog, defaults to the terminal locale). The read-only entries sit at the bottom, right before Quit: "Screenshot", "Statistics…" and "Token usage…".
- Chat history is one chronological timeline: agent messages, tester rounds behind a "testing" separator, and service events (failures, skips, permission violations) with timestamps. None of the service lines ever reach the model context.
- **Keystroke lag in iTerm2 3.7.x**: iTerm2 buffers textual's synchronized-output (DEC 2026) wrapped redraws, which shows up as a constant 0.5–1.0 s input lag (reproduced on macOS 14.3.1; iTerm2 has no setting to disable DEC 2026). Set `DRCODE_DISABLE_SYNC_OUTPUT=1` to opt out: drcode then never sends the DEC 2026 capability probe and ignores any "supported" answer, so frames are drawn unwrapped. Unset (default), the stock textual behavior is kept (probe sent, sync mode used when the terminal offers it).

## Keys

| Key | Action |
| --- | --- |
| `ctrl+n` | New task (title + description, Tab toggles the type) |
| `ctrl+d` | Mark viewed task done → next queued starts |
| `ctrl+x` | Cancel viewed task (queued or testing): drop pending input, complete without testing |
| `ctrl+t` | Change type of a queued task (bug → head, feature → tail) |
| `ctrl+up` | Move a queued task one step up the backlog (away from execution) |
| `ctrl+down` | Move a queued task one step down the backlog (closer to execution) |
| `ctrl+h` | Hold / resume viewed task |
| `ctrl+e` | Edit a held task (reopen the task form with its text and queued comments merged; on save it stays on hold or re-enters the queue) |
| `ctrl+f` | Find task: keyword search over the task archive, all statuses (`c` copies the id, Enter opens the task) |
| `ctrl+y` | New goal: capture a product-goal entry (idea/goal/milestone) into the roadmap registry |
| `ctrl+delete` | Delete viewed held or completed task (from the sidebar and disk) |
| `ctrl+s` | Settings palette (themes, AGENTS.md refresh, auto-cleanup, GitHub integration, notifications, voice) |
| `ctrl+m` | Merge conflicts: the single keyboard entry to the conflict-resolution screen — for the viewed task, or the first task with a parked conflict (`needs_human` first, then unmerged completed). With more than one candidate a task list opens instead (`enter` opens the per-task screen, `a` hands it to the resolver, `m` merges/commits a ready branch) |
| `ctrl+o` | Focus task sidebar (↑/↓ + Enter to switch tasks) |
| `ctrl+i` | Focus chat input |
| `ctrl+b` | Push-to-talk voice dictation in the focused input (press again to insert the recognized text, `escape` cancels) |
| `escape` | Stop the running agent/tester — with parallel slots (≥ 2, worktree isolation): only the viewed task's run; otherwise every running task. By default the first ESC only arms the stop (a toast asks for a second press within 2 s); the "ESC stop behavior" entry in the Settings palette switches to instant one-press abort |
| `ctrl+r` | Nudge viewed task: abort its hung run and restart it (agent continues, tester re-verifies) |
| `ctrl+q` | Quit |

The task header's second row is a set of **click targets** (no key needed): the dependency `#id` opens that task, the red `✕` right next to it removes exactly that one dependency — behind a yes/no confirmation, because the removal is the manual **force-start** (a queued/held task stops waiting and becomes eligible for development at once, and the override is logged into the task's service events). The same row carries the goal ✏/✕ icons (re-assign / detach), the `+` dependency picker, the GitHub issue number and the branch name (click copies it).

## Storage

Tasks and full transcripts (including tool calls) are stored as JSON under
`.drcode/tasks/` in the project root (atomic writes; corrupted files are
moved to `.json.bak`, not deleted). Tester runs are persisted separately from
the coding agent's transcript, so they never leak into its model history.
drcode's `.gitignore` management ignores exactly the private subset of
`.drcode/` (`tasks/`, `settings.json`, `github_state.json`, `worktrees/`); the
team-shared files (`git-workflow.md`, `workflow.py`, `drcode.json`) stay
committable (a legacy broad `.drcode/` entry is migrated to the specific set).
Alongside the tasks it holds the per-project
`settings.json` (retention, verification, per-role git policies, stall nudge,
GitHub integration,
notifications, voice), `github_state.json` (sync bookkeeping: last cycle, seen
issues — imported issues are never reconsidered), `merge_reports/`
(structured merge-conflict triage and verification-funnel reports) and
`pending_notifications.json` (deferred ntfy.sh deliveries).
