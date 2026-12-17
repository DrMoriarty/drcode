# AGENTS.md

drcode: a task-centric coding agent (pydantic-ai + Textual), single package `src/drcode/` (src layout, Python 3.12, uv). Module docstrings are detailed and authoritative — read the module before changing it; this file only lists what is easy to get wrong.

## Commands

```bash
uv sync                                   # deps into .venv
uv run drcode                             # TUI — operates on Path.cwd(); try it in a scratch dir
uv run ruff check src && uv run ruff format src   # lint/format (ruff defaults, no config)
uv run pyright                            # typecheck (no config; also checks desktop/)
uv run pytest tests/test_task_manager.py -k hold -n 0 -q   # focused, serial
uv run pytest -n 12                       # broad regression (full suite ~2.5–3 min)
uv run pytest tests/test_desktop.py -n 0  # headless desktop-shell tests
```

- No CI runs tests, no pre-commit hooks: local `ruff` + `pyright` + `pytest` is the only gate.
- pytest has `addopts = "-n auto"` (xdist): a bare `uv run pytest` spawns one ~150 MB worker per core. Inside drcode you share the machine with the TUI, other slots and the tester — use `-n 0` for focused checks, `-n 12` for broad runs, never the implicit `-n auto`; run the full suite only when the change spans many modules or before handoff. `-p no:xdist` alone errors (unknown `-n`) — add `-o addopts=""`.
- Slow machine: raise `DRCODE_TEST_WAIT_TIMEOUT` (seconds, default 30, used by `tests/network_mocks.wait_until`) instead of editing per-test timeouts.

## Version, packaging, releases

- App version lives ONLY in the bare root `version` file (hatchling pattern) — never bump `pyproject.toml`.
- Every dependency (runtime and every group) needs `==` or an upper bound (accepted principle 6286f01b); keep the "verified at X" comments style.
- Prompts are package data in `src/drcode/prompts/` (read at import by `prompts.py`); a same-named file in a project's `.drcode/prompts/` overrides any of them. Per-role extra rules: `.drcode/instructions/{coder,researcher,tester}.md` (appended, nothing replaced).
- Binary: `bash scripts/build-binary.sh` → onedir `dist/drcode/` (`DRCODE_ONEFILE=1` = legacy single-file). `drcode_entry.py` sets `PYDANTIC_DISABLE_PLUGINS` (logfire crashes frozen). `drcode.spec` explicitly collects `textual.widgets` submodules and fastmcp — keep that when editing the spec. Linux: run `scripts/fetch-portaudio.sh` before the build.
- Releases are tag-driven: a `v*` tag runs `.github/workflows/build-binaries.yml` (build only, no tests).
- Desktop (`desktop/`, see `desktop/README.md`): pywebview shell around the UNMODIFIED onedir bundle — zero drcode logic there. `uv sync --group build` drops the `desktop` group: after a payload build re-run `uv sync --group desktop --group build`. Package with `uv run --group desktop --group build python -m desktop.packaging --target macos|appimage|deb`; never modify the payload at packaging time.
- Headless CLI: `drcode --bug-report DESC` / `--feature-request DESC` / `--git-hub-sync`. `drcode-mcp` is the stdio→HTTP shim for the built-in MCP server.

## Config & safety gotchas

- Models are two-level (`providers.py`): user catalog `~/.config/drcode/models.json` (written only by the TUI "Provider catalog…" screen) + project `.drcode/drcode.json` `models[role]` = `"provider/model-id"` or `"custom"` (→ `custom_models[role]`). `Config` json layers NEVER supply model fields (`_PROVIDER_FIELDS`); legacy flat keys are eaten by startup migrations. Resolve via `providers.resolve(config, role)`; the TUI uses `resolve_effective` (research/resolver fall back to the coding model). Pseudo-role `subagent`: absent = inherit the parent run's model.
- Non-provider settings layer env > project `.drcode/drcode.json` > user `drcode.json` > defaults. Project preferences (isolation, parallel tasks, web fetch, voice, GitHub, ntfy, subagents, …) live in `.drcode/settings.json` (`settings.py`, `ProjectSettings`) — a validator error resets the whole file, so normalize/drop junk instead of raising.
- New user-configurable field without a sensible default → add a placeholder to `_EXAMPLE_PLACEHOLDERS` in `config.py`.
- Verification snippets run LIVE python (no conftest sandbox): always pass explicit tmp paths (`UserModelsStore(path=...)`, `ProjectSettingsStore(root=tmp)`). A default store writes the real `~/.config/drcode/models.json` (incident ebe6ba15 wiped the catalog). `run_bash` exports `DRCODE_USER_CONFIG_DIR` to a sandbox copy as a backstop — don't rely on it.
- Stores of user/project state never crash on corrupt files (degrade/`.bak`) and write atomically (tmp + `os.replace`) — principle 0c5910b6.
- Context-economy defaults (compaction, eviction, read cache, todo tail, subagents, auto unloading, task sizer, …) follow the criterion and table in `docs/context-defaults.md`; changing any such default means re-walking it and updating the table.
- Custom skills (SKILL.md folders, `docs/skills.md`): discovered by `skills.py` from `.drcode/skills` (project, shadows global) and `~/.config/drcode/skills`; enablement is `skills_enabled[role]` in `.drcode/settings.json` and EVERYTHING is OFF by default — never put a skill into a prompt the user did not enable for that role. Discovery degrades, never raises (invalid `Skill` entry + service event; symlinked escapes refused).

## Architecture rules that bite

- `core/` is the UI-neutral pipeline: importing `textual` or `drcode.tui` there is forbidden — enforced by `tests/test_core_purity.py`. Frontend calls go through `core/host.py` / `core/worker_runtime.work`. `tui/pipeline.py` is a re-export shim.
- Cold start is kept free of pydantic_ai/openai, tree-sitter, PortAudio and MCP: `drcode.agent` is a LAZY facade (`_EXPORTS` map + module `__getattr__`; keep `__all__` in sync), `agent_model.py` is httpx-only (openai half in `agent_model_openai.py`), `voice/` is lazy. Startup-path modules must import these inside functions or via the lazy-seam pattern (`_ensure_*_names()` in `core/pipeline_agent_run.py`) so tests can still `monkeypatch.setattr(module, "build_agent", …)`.
- Task state machine (`task_manager.py`): queued → active → testing → completed (+ awaiting-clarification, hold). Only the tester sets COMPLETED; research tasks complete via `mark_done` and skip testing. Never edit another task's `.drcode/tasks/<id>.json` behind the live manager (use `send_task_input`).
- Task storage: `<id>.json` metadata + `<id>.transcript.json` sidecar, loaded lazily via `Task.messages`/`tester_messages`/`resolver_messages`; tester/resolver transcripts never leak into the coding agent's history.
- Tools (`tools.py`): reads anywhere, writes jailed to project root + `/tmp/drcode/<task-id>`. `run_bash` (`check_command`) refuses escaping rm/mv/cp, out-of-root filesystem scans, and non-loopback curl/wget unless web fetch is `unrestricted`. Add new cache dirs to `IGNORED_DIRS`. Blocking tools run in daemon threads via `tool_runtime._run_tool` (never `asyncio.to_thread`).
- Tool/hook/MCP failures degrade (fixable error → `ModelRetry`, else plain tool result + service event), never kill a run (principle 717651f7). External content (web_fetch, MCP output) always gets the UNTRUSTED frame (principle 70de7caf). MCP tools bypass every `tools.py` guard.
- Worktree isolation (`task_env/`): branch `drcode/<id>` under `.drcode/worktrees/<id>`. drcode NEVER merges into the base branch itself (principle 04bee106) — merging is the `.drcode/workflow.py` hook's or the user's job. `merge_engine` calls mutate git state; diagnostics must pass `dry_run=True`.
- Optional team layers, enabled by file presence: `.drcode/git-workflow.md` (replaces the "never commit" sentence in coder prompts), `.drcode/workflow.py` hooks (subprocess, JSON contract; `on_review` fails closed).
- Skill installation: `skill_install.py` is the deterministic (LLM-free) installer (TUI dialog + `--install-skill`); `skill_session.py` is the agent-driven install session for sources it cannot mine — a SHORT-LIVED dialog, NOT a task-queue entry (no `TaskManager`, no branch/worktree): every side effect goes through per-action `propose_action` UI confirmation, `skills_enabled` is never touched, an installed skill starts OFF.
- Settings palette holds only app-level settings and global commands; project/agent/model settings go to their own dialogs (principle 0368257c).

## Testing quirks

- `tests/conftest.py` autouse fixture sandboxes every test: user config dir monkeypatched to tmp, dotenv disabled (repo `.env` must not leak), all `DRCODE_*` env stripped — account for this in config-layering tests. Fixtures: `project_root`, `manager`, `user_config_dir`.
- `asyncio_mode = "auto"`. Model/network failures are tested only through stubs in `tests/network_mocks.py` — no real API access anywhere.
