"""Layered configuration for drcode.

Sources, from highest to lowest priority (a higher layer wins):

1. process environment (`DRCODE_*` variables),
2. project-level files: `<project>/.env` (dotenv) and
   `<project>/.drcode/drcode.json`,
3. user-level file: `~/.config/drcode/drcode.json` (XDG_CONFIG_HOME-aware,
   relocatable as a whole via `DRCODE_USER_CONFIG_DIR` — run_bash uses that
   to point task children at a per-task sandbox copy),
4. built-in defaults.

On first start `ensure_user_config_dir()` creates the user config directory
and seeds it with a `drcode.json.example` listing the user-configurable
non-provider parameters (compaction_threshold, request_limit, …) with their
defaults. The per-model connection settings deliberately live elsewhere: in
the user-level model catalog (`~/.config/drcode/models.json`, see
`drcode.providers`), in the project's per-role selections
(`.drcode/drcode.json`) or in `DRCODE_*` environment variables.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from pydantic import PrivateAttr, field_validator
from pydantic.fields import FieldInfo
from pydantic_settings import (
    BaseSettings,
    JsonConfigSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)
from pydantic_settings.sources import ConfigFileSourceType

# env_file в pydantic-settings резолвится относительно cwd, а TUI может быть
# запущен из любой директории — якоримся на корень репозитория через __file__.
# Последний файл в кортеже побеждает: локальный .env переопределяет репозиторный.
# Файл учитывается только для запуска из исходников (рядом pyproject.toml):
# у pip-установленной или замороженной копии parents[2] — это site-packages
# или временный каталог распаковки, искать там .env бессмысленно.
_REPO_ENV_PATH = Path(__file__).resolve().parents[2] / ".env"
_REPO_ENV_FILES: tuple[Path | str, ...] = (
    (_REPO_ENV_PATH, ".env")
    if (_REPO_ENV_PATH.parent / "pyproject.toml").is_file()
    else (".env",)
)


def _resolve_user_config_dir() -> Path:
    """Resolve the user-level config directory at import time.

    Priority: `DRCODE_USER_CONFIG_DIR` (a drcode-specific override, set by
    run_bash for task children — see drcode.tools) > `$XDG_CONFIG_HOME`
    (honored so Linux packagers/redirectors can move the config tree) >
    `~/.config`. Only the drcode variable is redirected, never XDG as a
    whole — a sandboxed child's git/gh and other XDG-reading tools must
    keep seeing the real user config tree.
    """
    override = os.environ.get("DRCODE_USER_CONFIG_DIR")
    if override:
        return Path(override)
    return Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "drcode"


def env_max_tokens_set() -> bool:
    """Whether DRCODE_MAX_TOKENS is explicitly present in any env source
    `Config` reads — the process environment first, then the dotenv files
    (the same `_REPO_ENV_FILES` the dotenv settings source uses, read from
    `Config.model_config` so a test sandbox that disables the source —
    `env_file = ()` — disables this check too).

    The value alone cannot serve: an env-set 8192 is indistinguishable
    from the class default by `Config.max_tokens`, yet the providers
    resolver must treat the two differently (an explicit 8192 beats the
    reasoning-effort-derived default, the class default does not — see
    `Config.max_tokens`)."""
    if os.environ.get("DRCODE_MAX_TOKENS") is not None:
        return True
    env_files = Config.model_config.get("env_file") or ()
    if isinstance(env_files, (str, Path)):
        env_files = (env_files,)
    from dotenv import dotenv_values

    for path in env_files:
        try:
            values = dotenv_values(path)
        except Exception:  # noqa: BLE001, S112 - unreadable dotenv never breaks resolution
            continue
        if values.get("DRCODE_MAX_TOKENS") is not None:
            return True
    return False


# User-level config directory/file, resolved once at import. Child processes
# re-import the module with the sandboxing DRCODE_USER_CONFIG_DIR already in
# their environment, so a per-task sandbox redirect needs no lazy lookup.
_USER_CONFIG_DIR = _resolve_user_config_dir()
USER_CONFIG_FILE = _USER_CONFIG_DIR / "drcode.json"
USER_CONFIG_EXAMPLE_FILE = _USER_CONFIG_DIR / "drcode.json.example"

# Project-level json file, resolved per instance (the TUI passes the project
# root, which is normally the cwd the app was started in). It lives inside
# `.drcode/` together with the task storage, so a single gitignore entry
# covers both (see `drcode.gitignore`).
PROJECT_STATE_DIRNAME = ".drcode"
PROJECT_CONFIG_FILENAME = "drcode.json"
# Configs written by older versions sat in the project root; they are still
# read (and migrated on save) so an upgrade doesn't lose the model settings.
_LEGACY_PROJECT_CONFIG_FILENAME = "drcode.json"

# !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
# NOTE for maintainers: whenever you add/change a user-configurable field of
# `Config` below, ALSO check the example-file generation in
# `ensure_user_config_dir` (fields without a sensible default need a fake
# placeholder in `_EXAMPLE_PLACEHOLDERS`) — the generated
# `drcode.json.example` is built from the model fields.
# !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
# Fake/placeholder values for example-file fields that have no meaningful
# default; fields not listed here get their built-in default in the example.
# The model/provider fields are not part of the user-level example at all
# (see `_PROVIDER_FIELDS`): models live in the user catalog
# (~/.config/drcode/models.json) or in the project's per-role selections.
_EXAMPLE_PLACEHOLDERS: dict[str, str] = {}

# Fields that are written ONLY by the resolver (`drcode.providers.resolve`
# over a Config copy) and are deliberately NOT read from any json layer.
#
# The first block is the per-model CONNECTION: the model selection lives in
# the user-level catalog and the project's `models` / `custom_models` keys,
# so a drcode.json cannot set them. Legacy flat keys inside a drcode.json
# are consumed by the startup migrations
# (`drcode.providers.migrate_user_config` / `migrate_project_config`).
#
# `request_timeout` is NOT a connection field — it is a per-role request
# budget — but it shares the layering rule for the same reason: its value is
# per ROLE (project settings `role_request_timeout`, see
# `drcode.settings.ProjectSettings`), which a flat json key cannot express;
# the resolver writes the role's value over the Config copy.
_PROVIDER_FIELDS: frozenset[str] = frozenset(
    {
        "model",
        "base_url",
        "api_key",
        "health_check_url",
        "max_context_tokens",
        "max_tokens",
        "reasoning_effort",
        "thinking_budget",
        "provider_extra_body",
        "provider_max_parallel_requests",
        "provider_api",
        "request_timeout",
    }
)


class Config(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=_REPO_ENV_FILES, env_prefix="DRCODE_", extra="ignore"
    )

    # Root of the project this config belongs to (private, not a setting).
    _project_root: Path = PrivateAttr(default_factory=Path.cwd)

    model: str = ""  # e.g. "gpt-4o", "qwen3-coder-30b", model id of your provider
    base_url: str = "https://api.openai.com/v1"
    api_key: str = ""
    # A verified availability/metadata endpoint (no generation) found by the
    # first-start probe, cached for cheaper availability checks on later runs.
    health_check_url: str = ""
    # Context window of the model, tokens: the task status bar shows context
    # fill as a percentage of this. Providers rarely report it — set via
    # DRCODE_MAX_CONTEXT_TOKENS when the default doesn't match the model.
    max_context_tokens: int = 200_000
    # Per-response output token cap (tokens): the `max_tokens` model setting of
    # pydantic-ai's OpenAIChatModel, distinct from max_context_tokens (the whole
    # context window). It caps a single model response's output length. The
    # DEFAULT (when no explicit source sets it) is derived from the role's
    # FINAL reasoning_effort by `drcode.providers.resolve` — a thinking model
    # burns the output budget on reasoning before any content, so a higher
    # effort gets a proportionally higher cap (minimal/low → 8192,
    # medium → 16384, high → 32768; None/"off" → 8192). An EXPLICIT source
    # always wins, even when it equals 8192: DRCODE_MAX_TOKENS, the catalog
    # entry's `max_tokens`, the role's custom model `max_tokens` and the
    # project setting `role_max_tokens[role]`. Without any of them the flat
    # provider default applies, which for many gateways is far too small and
    # fails with
    # "Model token limit (provider default) exceeded before any response was
    # generated." Set via DRCODE_MAX_TOKENS when the default doesn't match the
    # model; keep it at or below max_context_tokens (the derived default is
    # clamped to the window; an explicit value is not).
    max_tokens: int = 8192
    # Whether an EXPLICIT max_tokens source (catalog entry / role custom
    # model / per-role project override) was applied during
    # `drcode.providers` resolution — the flag that separates "the user set
    # 8192" from "8192 is just the class default" (a value comparison cannot,
    # both are 8192). Set only by the resolver's apply helpers; the flat
    # default and the env layer (detected separately via `env_max_tokens_set`)
    # leave it False.
    _max_tokens_explicit: bool = PrivateAttr(default=False)
    # Reasoning-effort knob of the resolved connection ("minimal" / "low" /
    # "medium" / "high"; the special "off" = never send the field — the
    # escape hatch for gateways that reject it; None = not set). NEVER read
    # from any json layer (see `_PROVIDER_FIELDS`): written over a Config
    # copy by `drcode.providers._apply_provider` from the model entry's
    # `reasoning_effort` (models.json) or the role's custom model, then
    # overlaid by the per-role project setting
    # (`ProjectSettings.role_reasoning_effort`) — with the built-in role
    # default (`providers.ROLE_DEFAULT_REASONING_EFFORT`) as the bottom
    # layer when nothing above set it. Consumed by
    # `agent_model.base_model_settings` (extra_body) — and by
    # `providers.utility_effort_config`, which defaults the tool-less
    # utility agents to "low" when this is None.
    reasoning_effort: str | None = None
    # Anthropic-style thinking budget (tokens) of the resolved connection:
    # sent as extra_body {"thinking": {"type": "enabled",
    # "budget_tokens": N}}. NEVER read from any json layer (see
    # `_PROVIDER_FIELDS`): written from the model entry / the custom model
    # only. No per-role override, no utility default — an explicit
    # per-model choice.
    thinking_budget: int | None = None
    # Extra JSON fields merged into the body of EVERY request to the
    # resolved provider's models (pydantic-ai ModelSettings `extra_body`).
    # NEVER read from any json layer (see `_PROVIDER_FIELDS`): the value is
    # written over a Config copy by `drcode.providers._apply_provider` from
    # the provider's `extra_body` in the user-level catalog (models.json).
    # Empty dict = nothing is added to the request bodies.
    provider_extra_body: dict[str, Any] = {}
    # Cap on CONCURRENT outgoing HTTP requests to the resolved provider's
    # connection (0 = unlimited, the default). NEVER read from any json
    # layer (see `_PROVIDER_FIELDS`): the value is written over a Config
    # copy by `drcode.providers._apply_provider` from the provider's
    # `max_parallel_requests` in the user-level catalog (models.json), or
    # from the project's `custom_models[role].max_parallel_requests` when
    # the role runs on a custom connection. Consumed by
    # `agent_model.build_model`, which wraps the model in a
    # `ThrottledModel` keyed by (base_url, api_key) — the same provider
    # reached through different roles shares ONE pool of slots.
    provider_max_parallel_requests: int = 0
    # Which OpenAI wire API the resolved connection's requests use: "chat"
    # — POST /chat/completions via `OpenAIChatModel` (the historical
    # behavior), "responses" — POST /responses via `OpenAIResponsesModel`
    # (required by models that reject tools over Chat Completions while
    # reasoning is on), "auto" — decide by the model name's pydantic-ai
    # profile (Responses only for models flagged
    # `openai_chat_function_tools_require_reasoning_off`). NEVER read from
    # any json layer (see `_PROVIDER_FIELDS`): written over a Config copy
    # by `drcode.providers._apply_provider` from the model entry's `api`
    # (models.json) or from the role's custom model. Consumed by
    # `agent_model.build_model` / `agent_model.base_model_settings`
    # (via `agent_model_openai.uses_responses_api`). Junk from a
    # hand-edited catalog degrades to "auto" at the entry validator, and
    # any junk here degrades to "auto" again at consumption — never fatal.
    provider_api: str = "auto"
    # Per-request read/write timeout (SECONDS) of the OpenAI client serving
    # this role's model; 0 (the default) = the OpenAI SDK default
    # (600 s read/write). Set only through the project's per-role override
    # (`ProjectSettings.role_request_timeout`, project model settings
    # dialog); `providers.resolve` writes the role's value over a Config
    # copy, so `agent_model.build_model` needs no role knowledge. Currently
    # only the COMPACTION role gets a non-default value — the ui exposes
    # exactly that field — but the plumbing is role-generic.
    request_timeout: float = 0
    # Context fill (percent of max_context_tokens) at which the agent's
    # history is compacted before the next turn: a tool-less summarizer
    # agent rewrites the transcript into a structured summary while the
    # original user prompt(s) stay verbatim. Also drives the status-bar
    # colors: red from this fill, yellow from half the remaining headroom
    # (2 * threshold - 100, e.g. 60% at the default 80). A model entry in
    # the user-level catalog (models.json, see drcode.providers) may carry
    # its own `compaction_threshold`, which overrides this value for every
    # agent role the model is assigned to.
    compaction_threshold: int = 80

    @field_validator("compaction_threshold", mode="before")
    @classmethod
    def _compaction_threshold_fallback(cls, value: object) -> object:
        """None / garbage in a hand-edited json degrades to the default 80
        instead of failing the whole config load (principle 0c5910b6): the
        models.json.example seed shows a null `compaction_threshold` inside
        a model entry, and the key is easily copied to the top level of
        drcode.json. Every consumer clamps the value with
        min(max(..., 1), 100), so out-of-range ints stay legal here."""
        if isinstance(value, bool):
            return 80
        if isinstance(value, int):
            return value
        if isinstance(value, str):
            try:
                return int(value)
            except ValueError:
                return 80
        return 80

    # Cap on model turns (model responses acted upon) per agent/tester run —
    # pydantic-ai's UsageLimits.request_limit. Its built-in default of 50 is
    # too low for coding tasks, so drcode raises it; set to null to disable
    # the cap entirely. The counter is per run: a new user message starts
    # from zero again.
    request_limit: int | None = 500
    # Per-run token budget (≈tokens): the cumulative `total_tokens` (input +
    # output, pydantic-ai's RunUsage) an agent run may spend before pydantic-ai
    # raises UsageLimitExceeded and the run stops GRACEFULLY — the attempt is
    # kept unfinished (like an abort, resumable with a new message) and a
    # service event reports the spent amount. The safety net against a runaway
    # run (a looping tool, endless retries) burning money: request_limit caps
    # the number of turns, this caps their cost. Applies to coding/research
    # agent runs and to delegate_research subagents; None (the default) = no
    # token budget. Layered like every non-provider setting: env
    # (DRCODE_RUN_TOKEN_LIMIT) > project drcode.json > user drcode.json >
    # defaults.
    run_token_limit: int | None = None
    # Cap on tool calls executed per ONE model response (a "batch"): the
    # first `tool_batch_limit` distinct calls of a response run, the rest get
    # a plain tool result telling the model to re-issue them. Exact
    # duplicates (same tool + same args) within one response execute only
    # once — the twins get the same result under their own tool_call_ids.
    # Both defenses reset on every model response: repeating the same call in
    # a LATER response is legitimate (e.g. re-reading a file after an edit)
    # and always executes. Guards against degenerate parallel batches some
    # models emit (xiaomi/mimo-v2.6-flash: 31 identical greps in one answer).
    # 0 disables the guard entirely.
    tool_batch_limit: int = 8

    def __init__(self, project_root: Path | None = None, **data: object) -> None:
        # Scaffold the user config dir (idempotent, no-op when it exists)
        # before the sources read from it.
        ensure_user_config_dir()
        # Settings sources are class-level callables with no access to the
        # instance, so publish the project root for them before loading.
        # Single-threaded TUI startup — no locking needed.
        global _pending_project_root
        _pending_project_root = project_root or Path.cwd()
        super().__init__(**data)  # type: ignore[arg-type]
        # AFTER super().__init__(): pydantic initializes private attributes
        # to their defaults during model construction, which would wipe a
        # value assigned before it (the default is Path.cwd() — wrong for
        # the TUI operating on another directory).
        self._project_root = _pending_project_root

    @property
    def project_config_file(self) -> Path:
        return self._project_root / PROJECT_STATE_DIRNAME / PROJECT_CONFIG_FILENAME

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # Earlier sources win. Project files override the user-level file;
        # env/dotenv override both; defaults come last. A corrupted json
        # file must not keep the app from starting — it's skipped instead.
        # The json sources deliberately never provide the model/provider
        # fields (see `_PROVIDER_FIELDS`): the model selection lives in the
        # user catalog / project slots / env, not in drcode.json.
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            _NonProviderJsonSource(
                settings_cls, json_file=_parsable_or_none(_project_json_file())
            ),
            _NonProviderJsonSource(
                settings_cls, json_file=_parsable_or_none(USER_CONFIG_FILE)
            ),
            file_secret_settings,
        )

    @property
    def is_ready(self) -> bool:
        """Model and endpoint are known. The API key is deliberately NOT
        required here: local/OpenAI-compatible gateways often work without
        one — the setup dialog asks for it as optional."""
        return bool(self.model and self.base_url)


class _NonProviderJsonSource(JsonConfigSettingsSource):
    """Json settings source that never provides the model/provider fields.

    The per-model connection keys of a legacy drcode.json are ignored as
    settings (they are consumed by the startup migrations in
    `drcode.providers` instead); only the non-provider fields
    (compaction_threshold, request_limit, …) flow through.
    """

    def _read_files(
        self, files: ConfigFileSourceType | None, deep_merge: bool = False
    ) -> dict[str, Any]:
        data = super()._read_files(files, deep_merge=deep_merge)
        if not isinstance(data, dict):
            # Defense in depth for the non-object root case (see
            # _parsable_or_none): an empty layer, never a crash.
            return {}
        return {k: v for k, v in data.items() if k not in _PROVIDER_FIELDS}


def _parsable_or_none(path: Path) -> Path | None:
    """Return `path` when it holds valid JSON with an OBJECT root, else
    None (source skipped).

    Corrupted config files must never crash the startup; the file is left
    untouched so the user can fix it, and lower layers provide the values.
    A syntactically valid JSON whose root is not an object (a list, a
    string, a number, null) is equally unusable for a settings source —
    the pydantic-settings json reader would raise on it (a string root
    becomes a bogus dict-update ValueError, null a TypeError), so it is
    filtered here, at the same choke point."""
    try:
        parsed = json.loads(path.read_text())
    except FileNotFoundError:
        return path  # absent file is fine — the source yields nothing
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return path if isinstance(parsed, dict) else None


def _project_json_file() -> Path:
    """Project-level drcode.json for the config currently being built.

    The value comes from `_pending_project_root`, which `Config.__init__`
    publishes right before `super().__init__()` runs the settings sources
    (defaults to cwd for bare `Config()` calls). When the current
    `.drcode/drcode.json` does not exist, a legacy root-level `drcode.json`
    left by an older version is read instead, so pre-migration projects
    keep their settings until the file is re-saved.
    """
    root = _pending_project_root
    current = root / PROJECT_STATE_DIRNAME / PROJECT_CONFIG_FILENAME
    if current.is_file():
        return current
    legacy = root / _LEGACY_PROJECT_CONFIG_FILENAME
    return legacy if legacy.is_file() else current


# Set by `Config.__init__` just before `super().__init__()` so the
# class-level settings sources can resolve the project-level json file.
_pending_project_root: Path = Path.cwd()


def _example_value(name: str, field: FieldInfo) -> object:
    placeholder = _EXAMPLE_PLACEHOLDERS.get(name)
    if placeholder is not None:
        return placeholder
    return field.get_default(call_default_factory=True)


def ensure_user_config_dir() -> None:
    """Create `~/.config/drcode` (or `$XDG_CONFIG_HOME/drcode`) and the
    `drcode.json.example` seed file on first start. Never fails the app:
    an unwritable home just means no user-level config file."""

    example = {
        name: _example_value(name, field)
        for name, field in Config.model_fields.items()
        # The provider/model fields are not user-level json settings:
        # models live in the catalog / project selections / env.
        if name not in _PROVIDER_FIELDS
    }
    payload = json.dumps(example, indent=2, ensure_ascii=False) + "\n"
    try:
        _USER_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        if not USER_CONFIG_EXAMPLE_FILE.exists():
            # First start (or the user deleted the template): drop it next
            # to where the user config would live, so it's discoverable.
            USER_CONFIG_EXAMPLE_FILE.write_text(payload)
        # One-line hint for the user-level model catalog (written/managed
        # exclusively by the main TUI's "Provider catalog…" screen —
        # never by hand).
        if not (_USER_CONFIG_DIR / "models.json.example").exists():
            (_USER_CONFIG_DIR / "models.json.example").write_text(
                json.dumps(
                    {
                        "providers": [
                            {
                                "name": "local-swap",
                                "base_url": "http://localhost:8080/v1",
                                "api_key": "",
                                "health_check_url": "",
                                "models": [
                                    {
                                        "id": "qwen3-coder-30b",
                                        "max_context_tokens": 200000,
                                        "max_tokens": None,
                                        "compaction_threshold": None,
                                        # Per-token USD prices, edited only
                                        # by hand here (no UI); None/absent
                                        # = the cost is not computed.
                                        "price_prompt": None,
                                        "price_completion": None,
                                        "price_cache_read": None,
                                    }
                                ],
                            }
                        ],
                        "defaults": {
                            "coding": "local-swap/qwen3-coder-30b",
                            "tester": None,
                            "compaction": None,
                        },
                    },
                    indent=2,
                    ensure_ascii=False,
                )
                + "\n"
            )
    except OSError:
        # Read-only home or exotic sandbox — user-level config is optional.
        pass


def save_user_non_provider_settings(values: dict[str, Any]) -> Path:
    """Merge non-provider settings into the user-level drcode.json.

    The user-level file so far had no programmatic writer (only the
    read path — `_NonProviderJsonSource` — and the example seed above).
    The first-start setup wizard needs one for its global-limits step
    (request_limit / run_token_limit / compaction_threshold): it merges
    the given values into the EXISTING file, keeping every other key
    (and every foreign key a user may have added by hand). Provider /
    model keys are refused — models live in the catalog
    (`UserModelsStore`) or the project selections, never here.

    Returns the written path; raises OSError when the home directory is
    unwritable (the caller decides whether that is fatal).
    """
    allowed = {name for name in Config.model_fields if name not in _PROVIDER_FIELDS}
    data: dict[str, Any] = {}
    if USER_CONFIG_FILE.is_file():
        try:
            loaded = json.loads(USER_CONFIG_FILE.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            # A corrupted user file is skipped, never fatal (same policy
            # as the json sources): the merge starts from scratch.
            loaded = None
        if isinstance(loaded, dict):
            data = loaded
    for key, value in values.items():
        if key in allowed:
            data[key] = value
    _USER_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    fd, tmp = tempfile.mkstemp(dir=_USER_CONFIG_DIR, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(payload)
        os.replace(tmp, USER_CONFIG_FILE)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return USER_CONFIG_FILE
