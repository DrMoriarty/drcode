"""User-level model catalog and per-role model resolution.

While `config.Config` remains the flat, env-driven container of ONE model
connection (the json layers no longer provide its model fields — see
`drcode.config._PROVIDER_FIELDS`), this module adds two more layers:

1. A user-level catalog of OpenAI-compatible providers
   (`~/.config/drcode/models.json`, XDG_CONFIG_HOME-aware), each with its
   base URL, API key, cached health-check endpoint and a list of models
   (auto-discovered via `agent_model.fetch_models` or entered by hand).
   The file is written exclusively by the catalog screen mounted inside
   the main TUI ("Provider catalog…" in Settings) — never by hand. When the
   file does not exist yet but the user-level drcode.json (legacy flat
   config) or the project's `custom_models` already describe models, the
   catalog screen pre-fills itself from that data (`load_seeded_catalog`)
   — in memory only, until the user saves.
2. A project-level selection of the model per agent role (coding / research /
   tester / compaction) stored under the optional `models` key of
   `<project>/.drcode/drcode.json`: either a catalog reference of the form
   `"<provider-name>/<model-id>"` (provider names must not contain `/`;
   model ids may — a reference is always split at the FIRST slash) or the
   string `"custom"` — use the per-role free-form model
   stored under the sibling `custom_models[role]` key (all seven connection
   fields: model/base_url/api_key/health_check_url/max_context_tokens/
   max_tokens/max_parallel_requests). A `null` / absent slot means "use the
   user-level default".
   A `"custom"` slot without a valid `custom_models[role]` entry is treated
   as "nothing selected" (the same as `null`).

Resolution precedence for a role (`resolve`):

1. `DRCODE_MODEL` / `DRCODE_BASE_URL` environment variables — when either
   is set, they win globally for ALL roles (the existing "env > everything"
   contract and the simple single-model scenario stay intact; note that
   project `.env` files flow through the ordinary Config layering and do
   NOT trigger this branch).
2. the project `models[role]` slot (catalog reference or `"custom"`);
3. the user-level ordered chain `UserModelsConfig.defaults[role]` — the
   PRIMARY model (the historical single default) first, then the
   availability fallbacks in order; the first reference that resolves to
   a catalog provider wins;
4. nothing — the role resolves to "model not set" (an empty `model` in the
   returned config): the header shows "not configured" and the pipeline
   stays idle. The flat config's model fields are deliberately NOT a
   fallback anymore; on startup `migrate_user_config` /
   `migrate_project_config` move any legacy flat keys into the catalog /
   project custom models and remove them from the json files.

A reference resolves to its provider in two steps (`_match_ref`): the
exact `<provider>/<model-id>` match first; when the named provider does
not exist on this machine, a match BY MODEL ID across the catalog —
project drcode.json files stay portable between machines whose user
catalogs name the same gateways differently. No notification is emitted
for such a cross-provider match: it is a legitimate way of working, not
an anomaly.

`resolve` stays a SYNCHRONOUS, pure config resolution (network-free).
Availability-aware selection — probing each candidate provider's health
endpoint at run start and taking the first AVAILABLE candidate by
priority — is the separate async `resolve_available` (see below); the
pipeline applies it once per run start, never mid-run.

Independently of the model connection, two per-role REQUEST overrides are
overlaid on the result of every path (including the env shortcut), from
`<project>/.drcode/settings.json` (see `drcode.settings.ProjectSettings`) —
the most specific layer, beating the catalog entry and the flat config:

- `role_max_tokens[role]` — the per-response output cap (beats the catalog
  entry's `max_tokens` and the flat config default 8192 / DRCODE_MAX_TOKENS);
- `role_request_timeout[role]` — the role's OpenAI client timeout in
  seconds (`Config.request_timeout`, consumed by
  `agent_model.build_model`); absent = the SDK default 600 s. The UI
  exposes it for the COMPACTION role only.

The resolver returns a `config.model_copy(update={...})` so
`agent_model.build_model(config)` keeps working unchanged — `announce_wait`
(the provider slot-wait announcer) is an optional second argument, so the
historical single-argument call sites stay valid.

When NO explicit max_tokens source applied on any path (DRCODE_MAX_TOKENS,
the catalog entry, the role's custom model, `role_max_tokens[role]`), the
final step of every resolution derives the cap from the role's FINAL
reasoning effort (`_apply_default_max_tokens`): minimal/low → 8192,
medium → 16384, high → 32768, None/"off" → 8192 — a thinking model burns
the output budget on reasoning before any content. An explicit value
always wins, even when it equals 8192.

The catalog deliberately does NOT ride on `Config`: `Config` is a flat
BaseSettings whose corrupted json layer is silently skipped, which is the
wrong behavior for a hand-curated catalog — here a corrupted file falls
back to the `.bak` copy of the previous version and only ever warns.
"""

from __future__ import annotations

import asyncio
import enum
import json
import math
import os
import shutil
import ssl
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any, NamedTuple
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, ValidationError, field_serializer, field_validator

from . import config as _config
from .config import (
    _LEGACY_PROJECT_CONFIG_FILENAME,
    PROJECT_CONFIG_FILENAME,
    PROJECT_STATE_DIRNAME,
    Config,
    env_max_tokens_set,
)
from .gitignore import ensure_drcode_gitignored
from .settings import ProjectSettings, ProjectSettingsStore
from .version import APP_VERSION

# User-level catalog file, next to the user-level drcode.json. The
# directory is read dynamically from the config module (not bound at
# import time) so tests can redirect the whole user config dir by
# monkeypatching `config._USER_CONFIG_DIR`.
USER_MODELS_FILENAME = "models.json"

# Legacy flat model keys of a drcode.json: after the migrations (see
# `migrate_user_config` / `migrate_project_config`) these are no longer
# read as settings from any json layer — the model comes from the user
# catalog, the project slots/custom models or the DRCODE_* env instead.
_FLAT_MODEL_KEYS: tuple[str, ...] = (
    "model",
    "base_url",
    "api_key",
    "health_check_url",
    "max_context_tokens",
    "max_tokens",
)


def user_models_file() -> Path:
    """Path of the user-level model catalog (XDG_CONFIG_HOME-aware)."""
    return _config._USER_CONFIG_DIR / USER_MODELS_FILENAME


def coerce_price(value: object) -> float | None:
    """Tolerant per-token price coercion shared by the catalog validator
    and the `fetch_models` pricing parser: numbers pass through, numeric
    strings (what gateways actually send) are parsed, everything else —
    None, bools, junk strings, negatives, non-finite values — is dropped
    to None (= "the price is unknown"), never a validation error."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        price = float(value)
    elif isinstance(value, str):
        try:
            price = float(value.strip())
        except ValueError:
            return None
    else:
        return None
    return price if math.isfinite(price) and price >= 0 else None


REASONING_EFFORT_LEVELS: tuple[str, ...] = ("minimal", "low", "medium", "high")
# The special "never send the field" value: an explicit opt-OUT that also
# suppresses the tool-less utility agents' default ("low",
# `utility_effort_config`) — for gateways that reject `reasoning_effort`
# outright. "none" is accepted as a synonym (the GPT-5.1-era spelling).
REASONING_EFFORT_OFF = "off"


def coerce_reasoning_effort(value: object) -> str | None:
    """Tolerant reasoning-effort coercion shared by the catalog validator
    and the settings map cleaner: case-insensitive match against
    `REASONING_EFFORT_LEVELS` plus the "off" sentinel ("none" as a
    synonym); everything else — junk, numbers, empty strings — degrades to
    None (= "not set"), never a validation error."""
    if not isinstance(value, str):
        return None
    normalized = value.strip().lower()
    if not normalized:
        return None
    if normalized in ("off", "none", "disabled"):
        return REASONING_EFFORT_OFF
    if normalized in REASONING_EFFORT_LEVELS:
        return normalized
    return None


def coerce_thinking_budget(value: object) -> int | None:
    """Tolerant thinking-budget coercion: ints pass through, numeric
    strings are parsed, everything else — junk, bools, non-positive
    values — degrades to None (= "not set"), never a validation error."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        budget = value
    elif isinstance(value, float):
        budget = int(value)
    elif isinstance(value, str):
        try:
            budget = int(value.strip())
        except ValueError:
            return None
    else:
        return None
    return budget if budget > 0 else None


# The wire-API choices of a model entry (`ModelEntry.api` /
# `CustomModelEntry.api`): "chat" — POST /chat/completions
# (`OpenAIChatModel`), "responses" — POST /responses
# (`OpenAIResponsesModel`), "auto" (default) — decided at model
# construction from the model name's pydantic-ai profile (see
# `agent_model_openai.uses_responses_api`).
API_CHOICES: tuple[str, ...] = ("chat", "responses", "auto")


def coerce_api_choice(value: object) -> str:
    """Tolerant wire-API-choice coercion shared by the catalog and custom
    model validators: case-insensitive match against `API_CHOICES`,
    everything else — junk, numbers, empty strings, None — degrades to
    "auto" (= decide by the model name's pydantic-ai profile), never a
    validation error."""
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in API_CHOICES:
            return normalized
    return "auto"


def _reject_slash(value: str) -> str:
    """Shared validator body: `/` is the separator of the
    "<provider>/<model-id>" reference format and is forbidden in provider
    NAMES (its head). Model ids may contain `/` — a reference is split at
    the first slash, so the id is everything after it."""
    if "/" in value:
        raise ValueError("must not contain '/'")
    return value


class ModelEntry(BaseModel):
    """One model of a provider: its id at the provider plus the token caps."""

    # Unique id at the provider, e.g. "qwen3-coder-30b"; may contain "/"
    # (it is the tail of the "<provider>/<model-id>" reference format,
    # which is split at the FIRST slash).
    id: str
    # Context window of the model, tokens: drives the context-fill display
    # and the compaction threshold. Gateways rarely report it — when
    # auto-discovery cannot find it, the default below is used (adjust by
    # hand in the catalog UI if needed).
    max_context_tokens: int = 200_000
    # Per-response output cap; None = keep whatever the flat config / the
    # provider default says.
    max_tokens: int | None = None
    # Context fill (percent of max_context_tokens) at which THIS model's
    # transcript is compacted; None = inherit the flat config's
    # `compaction_threshold`. Stored on the model entry (not per role) so
    # the model–context–compaction-limit triple is one indivisible unit:
    # assigning the model to an agent role brings all three with it.
    compaction_threshold: int | None = None
    # Favorite level: 0 = not a favorite, 1..3 = favorite priority tier.
    # The MEANING of the tiers is the user's own (cheap/expensive,
    # fast/quality — any criterion); drcode only uses the ordering: the
    # availability fallback chain of a role is built from favorite models
    # first (see the role-default lists and `resolve_available`), and the
    # catalog UI (a separate task) will sort favorites to the top. Stored
    # on the model entry in the user-level models.json.
    favorite: int = 0
    # Reasoning-effort knob sent to the model as `reasoning_effort` in the
    # request body (extra_body; see `agent_model.base_model_settings`).
    # Values: "minimal" / "low" / "medium" / "high" (the OpenAI-compatible
    # scale), the special value "off" = NEVER send the field (the escape
    # hatch for gateways that reject it — the tool-less utility agents
    # default to "low", see `utility_effort_config`), None/absent = nothing
    # is set: the provider's own default applies, and the utility agents
    # (compaction summarizer, resolver reviewer, title generator) run at
    # "low". Tolerantly coerced: junk in models.json degrades to None.
    reasoning_effort: str | None = None
    # Anthropic-style thinking budget (tokens): sent as
    # `extra_body["thinking"] = {"type": "enabled", "budget_tokens": N}`
    # for gateways that translate it (OpenAI-compatible front-ends of
    # reasoning APIs). None/absent = nothing is sent. For a model whose
    # effort is controlled via `reasoning_effort` set ONE of the two —
    # both present means both are sent and the gateway picks. Junk
    # degrades to None, a non-positive value too.
    thinking_budget: int | None = None
    # Per-token prices in USD (per ONE token, not per 1k): prompt (plain
    # input AND cache writes — the gateways rarely price cache writes
    # separately, and the usage store's `input` counter already includes
    # them), completion (output) and cache reads. None/absent = the price
    # is unknown: the entry then shows no cost in the statistics dialog.
    # Filled automatically from the gateway's pricing block when
    # `agent_model.fetch_models` discovers the models; edited only BY HAND
    # in models.json (no UI fields — the catalog screen's model editing
    # touches other fields in place and never rebuilds the entry, so the
    # prices survive every catalog edit).
    price_prompt: float | None = None
    price_completion: float | None = None
    price_cache_read: float | None = None
    # Which OpenAI wire API this model's requests go to: "chat" — POST
    # /chat/completions via `OpenAIChatModel` (the historical behavior),
    # "responses" — POST /responses via `OpenAIResponsesModel` (required
    # by models that reject function tools over Chat Completions while
    # reasoning is on — gpt-5.4/5.6, the gpt-6 family — the requests die
    # with a bare ModelRequestRejectedError before anything is sent),
    # "auto" (default) — decided at model construction: Responses when
    # pydantic-ai's model-name profile flags the model as
    # chat+tools-incompatible (`openai_chat_function_tools_require_reasoning_off`),
    # Chat for everything else — no behavior change for existing models.
    # Tolerantly coerced: junk in models.json degrades to "auto".
    api: str = "auto"

    @field_validator("favorite")
    @classmethod
    def _favorite_range(cls, value: int) -> int:
        if not 0 <= value <= 3:
            raise ValueError("favorite must be 0..3 (0 = not a favorite)")
        return value

    @field_validator("reasoning_effort", mode="before")
    @classmethod
    def _coerce_effort(cls, value: object) -> str | None:
        return coerce_reasoning_effort(value)

    @field_validator("thinking_budget", mode="before")
    @classmethod
    def _coerce_budget(cls, value: object) -> int | None:
        return coerce_thinking_budget(value)

    @field_validator("api", mode="before")
    @classmethod
    def _coerce_api(cls, value: object) -> str:
        return coerce_api_choice(value)

    @field_validator(
        "price_prompt", "price_completion", "price_cache_read", mode="before"
    )
    @classmethod
    def _coerce_price(cls, value: object) -> float | None:
        """Tolerant price coercion — a garbage price in models.json must
        never invalidate the whole catalog (the `.bak` fallback is far too
        coarse a hammer for one bad field): numbers pass through, numeric
        strings (what gateways actually send, e.g. "0.000007346057") are
        parsed, everything else — junk, negatives, non-finite — is dropped
        to None (= the price is simply unknown)."""
        return coerce_price(value)


class Provider(BaseModel):
    """One OpenAI-compatible endpoint and the models served by it."""

    # Unique key, e.g. "local-swap"; must not contain "/" (it is the head
    # of the "<provider>/<model-id>" reference format).
    name: str
    base_url: str
    api_key: str = ""
    # Cached verified availability endpoint (same idea as
    # Config.health_check_url): probed first on later availability checks.
    health_check_url: str = ""
    # Extra JSON fields merged into the body of EVERY request to this
    # provider's models (pydantic-ai ModelSettings `extra_body` → POST
    # /chat/completions), e.g. {"cache_prompt": true} for vLLM or gateway
    # routing knobs. Edited only by hand in models.json (no UI); merging
    # into the requests happens in `agent_model.base_model_settings`.
    # Must be a JSON object; empty = nothing is added.
    extra_body: dict[str, Any] = {}
    # Cap on CONCURRENT outgoing HTTP requests to this provider from THIS
    # drcode process (0 = unlimited, the historical behavior). Providers
    # commonly limit parallelism per CLIENT — regardless of the model — and
    # answer the excess with 429s or stalled reads; the cap is therefore
    # keyed by the provider (base_url + api_key), never by model or role.
    # Every model call of every role served by the same connection draws
    # from ONE process-wide pool of slots (see
    # `agent_model.ThrottledModel`); the cap is per HTTP request, so a
    # streaming response holds its slot until the stream is fully read.
    # `probe_model` / `fetch_models` (cheap non-generating GETs) are
    # deliberately exempt. Cross-process coordination (the desktop shell
    # runs one process per tab) is out of scope on purpose.
    max_parallel_requests: int = 0
    models: list[ModelEntry] = []

    @field_validator("max_parallel_requests")
    @classmethod
    def _max_parallel_non_negative(cls, value: int) -> int:
        if value < 0:
            raise ValueError("max_parallel_requests must be 0 (unlimited) or more")
        return value

    @field_validator("name")
    @classmethod
    def _name_no_slash(cls, value: str) -> str:
        return _reject_slash(value)


class AgentRole(str, enum.Enum):
    """Agent roles a model can be selected for.

    RESEARCH serves research tasks (analysis/docs load profile: read-heavy,
    long tool chains — a cheap-input large-window model beats the best
    codegen model there). When nothing is selected for it anywhere, research
    tasks fall back to the coding model (`resolve_effective`), so existing
    configs keep working unchanged.

    RESOLVER serves the automatic merge-conflict resolver rounds (a
    conflicted merge parked in the task's worktree by the merge engine):
    same fallback to the coding model when nothing is selected for it.

    SUBAGENT is a pseudo-role: it is never the serving role of a task run,
    it only keys the project slot (`models["subagent"]` /
    `custom_models["subagent"]`) that the read-only `delegate_research`
    subagents run on when one is set — with no slot they inherit the
    PARENT run's role model (see `resolve_subagent`). No user-level
    default chain exists for it on purpose: the inheritance IS the
    fallback, and it is dynamic (a research parent's subagents inherit
    the research model, a coding parent's — the coding model).
    """

    CODING = "coding"
    RESEARCH = "research"
    TESTER = "tester"
    COMPACTION = "compaction"
    RESOLVER = "resolver"
    SUBAGENT = "subagent"


class ModelRef(BaseModel):
    """Reference to a catalog model: provider name + model id."""

    provider: str
    model: str

    def __str__(self) -> str:  # pragma: no cover - trivial
        return f"{self.provider}/{self.model}"


class CustomModelEntry(BaseModel):
    """A project-level free-form ("custom") model of one agent role.

    The full connection description lives in the project's drcode.json
    under `custom_models[role]`; the role's `models[role]` slot holds the
    string "custom" to activate it. Unlike catalog entries, custom models
    are per-role: the tester's and the coding agent's custom models never
    mix. `compaction_threshold` is deliberately absent — a non-provider
    setting, it stays with the ordinary Config layering.
    """

    model: str
    base_url: str
    api_key: str = ""
    health_check_url: str = ""
    max_context_tokens: int = 200_000
    # None = keep whatever the flat config / env provides.
    max_tokens: int | None = None
    # Reasoning-effort / thinking-budget knobs — same semantics as the
    # catalog `ModelEntry` fields (see the coercion helpers above): junk
    # degrades to None, "off" suppresses the field entirely.
    reasoning_effort: str | None = None
    thinking_budget: int | None = None
    # Cap on concurrent HTTP requests to this connection (0 = unlimited);
    # a custom model is its own connection, so it carries its own cap —
    # see `Provider.max_parallel_requests`.
    max_parallel_requests: int = 0
    # Wire-API choice — same semantics as the catalog `ModelEntry.api`
    # ("chat" / "responses" / "auto", junk degrades to "auto").
    api: str = "auto"

    @field_validator("api", mode="before")
    @classmethod
    def _coerce_api(cls, value: object) -> str:
        return coerce_api_choice(value)

    @field_validator("reasoning_effort", mode="before")
    @classmethod
    def _coerce_effort(cls, value: object) -> str | None:
        return coerce_reasoning_effort(value)

    @field_validator("thinking_budget", mode="before")
    @classmethod
    def _coerce_budget(cls, value: object) -> int | None:
        return coerce_thinking_budget(value)

    @field_validator("model", "base_url")
    @classmethod
    def _required(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be empty")
        return value

    @field_validator("max_parallel_requests")
    @classmethod
    def _max_parallel_non_negative(cls, value: int) -> int:
        if value < 0:
            raise ValueError("max_parallel_requests must be 0 (unlimited) or more")
        return value


# Maximum length of a role's ordered user-level reference list: the
# primary model plus up to two availability fallbacks. The list lives on
# the user level because the three availability tiers (works behind a
# VPN / works without a VPN, needs the internet / works offline, local)
# are a property of the USER'S MACHINE, not of any project.
MAX_ROLE_DEFAULTS = 3

# The roles the user-level fallback chains are edited for: every agent
# role but the SUBAGENT pseudo-role (it has no user-level chain by
# design — its empty slot means "inherit the parent run's model", see
# `AgentRole`). The single definition the catalog UI (TUI and web)
# consumes, so the two frontends cannot drift apart on the role set.
CHAIN_ROLES: tuple[AgentRole, ...] = tuple(
    role for role in AgentRole if role is not AgentRole.SUBAGENT
)


def _normalize_role_refs(value: object) -> list[ModelRef]:
    """Normalize one persisted defaults slot into an ordered ModelRef list.

    Accepts the CURRENT list form (strings "provider/model" and/or
    `{"provider": …, "model": …}` objects), the LEGACY single-ref forms
    (the same string or object, or an already-parsed ModelRef) and
    None/absent (= no default). Unparsable items are dropped silently;
    the list is capped at `MAX_ROLE_DEFAULTS` entries.
    """
    items: list[object]
    if isinstance(value, (str, dict, ModelRef)):
        # Legacy single-ref slot (or a list forgotten by an old writer).
        items = [value]
    elif isinstance(value, list):
        items = list(value)
    else:
        return []
    refs: list[ModelRef] = []
    for item in items:
        ref = item if isinstance(item, ModelRef) else _parse_ref(item)
        if ref is not None and ref not in refs:
            refs.append(ref)
        if len(refs) >= MAX_ROLE_DEFAULTS:
            break
    return refs


class UserModelsConfig(BaseModel):
    """The whole user-level catalog as persisted in models.json."""

    providers: list[Provider] = []
    # Per-role ordered fallback chain for when the project does not pin a
    # model itself: defaults[role][0] is the PRIMARY model of the role
    # (the historical single default), the remaining entries are
    # availability fallbacks tried in order (see `resolve_available`).
    # Persisted as a list of "provider/model" strings per role; the
    # LEGACY single-string form ("defaults": {"coding": "p/m"}) is
    # normalized on load into a one-element list.
    defaults: dict[AgentRole, list[ModelRef]] = {}

    @field_validator("defaults", mode="before")
    @classmethod
    def _parse_default_slots(cls, value: object) -> object:
        """Accept the persisted per-role list (and the legacy single-ref
        string / `{"provider": …, "model": …}` object / null) instead of
        the list-of-ModelRef in-memory form."""
        if not isinstance(value, dict):
            return value
        normalized = {key: _normalize_role_refs(slot) for key, slot in value.items()}
        # Empty chains are absence: don't keep null/empty slots around.
        return {key: refs for key, refs in normalized.items() if refs}

    @field_serializer("defaults", when_used="json")
    def _serialize_default_slots(
        self, value: dict[AgentRole, list[ModelRef]]
    ) -> dict[str, list[str]]:
        return {
            role.value: [str(ref) for ref in refs]
            for role, refs in value.items()
            if refs
        }

    def role_refs(self, role: AgentRole) -> list[ModelRef]:
        """The role's ordered reference chain (empty when unset)."""
        return list(self.defaults.get(role, ()))

    def default_ref(self, role: AgentRole) -> ModelRef | None:
        """The role's PRIMARY reference (the historical single default)."""
        refs = self.defaults.get(role)
        return refs[0] if refs else None

    def set_default(self, role: AgentRole, ref: ModelRef | None) -> None:
        """Set (ref) or clear (None) the role's PRIMARY reference — the
        single-slot API the catalog screen used before the ordered lists;
        it replaces the whole chain of the role."""
        if ref is None:
            self.defaults.pop(role, None)
        else:
            self.defaults[role] = [ref]

    def all_refs(self) -> list[ModelRef]:
        """Every reference of every role, roles in enum order (used by the
        catalog UI to keep references pointing at renamed providers/models)."""
        return [ref for role in AgentRole for ref in self.role_refs(role)]


# -- project-level selection (.drcode/drcode.json "models" key) --------------


def _project_config_path(project_root: Path) -> Path:
    """The project's drcode.json, with the legacy root-level fallback."""
    current = project_root / PROJECT_STATE_DIRNAME / "drcode.json"
    if current.is_file():
        return current
    legacy = project_root / _LEGACY_PROJECT_CONFIG_FILENAME
    return legacy if legacy.is_file() else current


def _read_json(path: Path) -> dict[str, object]:
    """Read a json object; missing/corrupt file → {} (never fatal)."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _parse_ref(value: object) -> ModelRef | None:
    """Parse one `models[role]` / `defaults[role]` slot: "provider/model"
    (string — provider = the head up to the FIRST slash, model = the rest,
    slashes allowed), a {"provider": …, "model": …} object (legacy), or
    None."""
    if value is None:
        return None
    if isinstance(value, str):
        provider, sep, model = value.partition("/")
        if not sep or not provider or not model:
            return None
        return ModelRef(provider=provider, model=model)
    if isinstance(value, dict):
        try:
            return ModelRef.model_validate(value)
        except ValidationError:
            return None
    return None


def load_project_model_slots(
    project_root: Path,
) -> dict[AgentRole, ModelRef | str]:
    """The per-role model selection of the project (absent slots omitted).

    A slot is either a `ModelRef` (a catalog reference "provider/model")
    or the string "custom" (use `custom_models[role]`). Anything else
    (null, unparsable) is omitted — the same as "nothing selected".
    """
    models = _read_json(_project_config_path(project_root)).get("models")
    if not isinstance(models, dict):
        return {}
    out: dict[AgentRole, ModelRef | str] = {}
    for role in AgentRole:
        raw = models.get(role.value)
        if raw == "custom":
            out[role] = "custom"
            continue
        ref = _parse_ref(raw)
        if ref is not None:
            out[role] = ref
    return out


def load_project_model_refs(project_root: Path) -> dict[AgentRole, ModelRef]:
    """The per-role catalog references of the project (absent slots and
    "custom" slots omitted)."""
    return {
        role: slot
        for role, slot in load_project_model_slots(project_root).items()
        if isinstance(slot, ModelRef)
    }


def load_project_custom_models(
    project_root: Path,
) -> dict[AgentRole, CustomModelEntry]:
    """The per-role custom models of the project (`custom_models` key).

    Broken entries (missing model/base_url, wrong types) are silently
    skipped here — they read as "nothing selected"; the UI surfaces a
    warning when the user tries to select such a role.
    """
    customs = _read_json(_project_config_path(project_root)).get("custom_models")
    if not isinstance(customs, dict):
        return {}
    out: dict[AgentRole, CustomModelEntry] = {}
    for role in AgentRole:
        try:
            out[role] = CustomModelEntry.model_validate(customs.get(role.value))
        except ValidationError:
            continue
    return out


def project_has_model_selection(project_root: Path) -> bool:
    """Whether the project has at least one ACTIVE model entry: a catalog
    reference in `models[role]` or a VALID `custom_models[role]`. Drives
    the first-start setup dialog condition."""
    slots = load_project_model_slots(project_root)
    customs = load_project_custom_models(project_root)
    return bool(customs) or any(isinstance(s, ModelRef) for s in slots.values())


def _write_project_json(project_root: Path, data: dict[str, object]) -> Path:
    """Atomically persist `data` as the project's drcode.json (the legacy
    root-level file is left alone — migrated data always lands in
    `.drcode/`)."""
    path = project_root / PROJECT_STATE_DIRNAME / PROJECT_CONFIG_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(payload)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    # `.drcode/` also holds task storage — make sure git ignores it
    # (no-op outside a git repository).
    ensure_drcode_gitignored(project_root)
    return path


def _apply_project_slot(data: dict[str, object], role: AgentRole, raw: object) -> None:
    """Write one `models[role]` slot into a raw json dict, keeping the
    "no non-null slots → drop the key" invariant."""
    models_raw = data.get("models")
    models = dict(models_raw) if isinstance(models_raw, dict) else {}
    models[role.value] = raw
    if any(v is not None for v in models.values()):
        data["models"] = models
    else:
        # Every slot is null: drop the key entirely (absence == null).
        data.pop("models", None)


def set_project_model(
    project_root: Path, role: AgentRole, ref: ModelRef | None
) -> Path:
    """Persist one role's model selection into `.drcode/drcode.json`.

    Only the role's own slot is touched; every other key (including the
    other two role slots and the custom_models entries) is preserved.
    `ref=None` clears the slot (null = user-level default); a saved
    custom model of the role survives — it can be re-activated from the
    picker. Returns the written path.
    """
    path = _project_config_path(project_root)
    data = _read_json(path)
    _apply_project_slot(
        data, role, None if ref is None else f"{ref.provider}/{ref.model}"
    )
    return _write_project_json(project_root, data)


def set_project_custom_active(project_root: Path, role: AgentRole) -> Path:
    """Activate the role's saved custom model (`models[role] = "custom"`),
    without touching the stored `custom_models[role]` entry."""
    data = _read_json(_project_config_path(project_root))
    _apply_project_slot(data, role, "custom")
    return _write_project_json(project_root, data)


def set_project_custom_model(
    project_root: Path, role: AgentRole, entry: CustomModelEntry
) -> Path:
    """Store (or overwrite) the role's custom model AND activate it
    (`models[role] = "custom"`) in one atomic write."""
    data = _read_json(_project_config_path(project_root))
    _apply_project_slot(data, role, "custom")
    customs_raw = data.get("custom_models")
    customs = dict(customs_raw) if isinstance(customs_raw, dict) else {}
    customs[role.value] = json.loads(entry.model_dump_json())
    data["custom_models"] = customs
    return _write_project_json(project_root, data)


def apply_project_model_settings(
    project_root: Path,
    settings: ProjectSettings,
    settings_store: ProjectSettingsStore,
    *,
    slots: Mapping[AgentRole, ModelRef | str | None] | None = None,
    customs: Mapping[AgentRole, CustomModelEntry] | None = None,
    role_max_tokens: Mapping[AgentRole, int] | None = None,
    role_request_timeout: Mapping[AgentRole, int] | None = None,
    role_reasoning_effort: Mapping[AgentRole, str] | None = None,
    split_giant_prompt: bool | None = None,
) -> None:
    """Apply a "Project model settings" draft: the per-role model slots
    and the per-role settings overrides, in the exact shape (and order)
    the project-model-settings dialog applies them on Apply.

    This is the UI-neutral half of
    ``tui.actions_models.ModelSelectionLayer._project_model_settings_done``
    (the TUI method keeps only its own side effects — snapshots,
    invalidation, notifications); the server's ``PUT /settings/models``
    is the second caller. Every argument is OPTIONAL — ``None`` means
    "leave that group untouched" (the dialog always passes all of them;
    a REST client may send a subset) — so the caller never needs to know
    which of the two stores each group lives in:

    - `customs`: each entry is stored AND activated
      (:func:`set_project_custom_model` — the slot flips to "custom");
    - `slots`: applied for every role NOT covered by `customs` and only
      when the slot actually differs from the persisted one — a `ModelRef`
      via :func:`set_project_model`, the ``"custom"`` string via
      :func:`set_project_custom_active`, ``None`` clears the slot (back
      to the user-level default). A saved custom model survives a clear
      and can be re-activated later;
    - `role_max_tokens` / `role_reasoning_effort`: RE-DERIVED maps — the
      caller is expected to send EVERY role's override (as the dialog
      does), so the stored keys of all roles are replaced by the given
      ones (an absent role drops its key = inherit again);
    - `role_request_timeout`: the same re-derivation for the COMPACTION
      role only — its key alone is re-derived, hand-set timeouts of the
      other roles (no UI anywhere) survive an apply untouched;
    - `split_giant_prompt`: the ``compaction_split_giant_prompt`` flag.

    The settings maps are merged against the STORED file (not just the
    live object — it may predate an external edit), assigned onto the
    LIVE `settings` instance in place (the pipeline / TaskEnvironment
    hold the same object) and persisted only when something actually
    changed. The project drcode.json writes go first: an OSError from
    them (unwritable project config) propagates BEFORE any settings
    state is touched, so the caller can refuse the whole apply atomically.
    """
    if customs:
        for role, entry in customs.items():
            set_project_custom_model(project_root, role, entry)
    if slots:
        current_slots = load_project_model_slots(project_root)
        for role, slot in slots.items():
            if role in (customs or {}) or slot == current_slots.get(role):
                continue  # already activated / untouched
            if isinstance(slot, ModelRef):
                set_project_model(project_root, role, slot)
            elif slot == "custom":
                set_project_custom_active(project_root, role)
            else:
                set_project_model(project_root, role, None)
    stored = settings_store.load()
    merged_tokens = dict(stored.role_max_tokens)
    merged_timeouts = dict(stored.role_request_timeout)
    merged_efforts = dict(stored.role_reasoning_effort)
    if role_max_tokens is not None:
        # The dialog edits EVERY role's max_tokens, so all keys are
        # re-derived from the given map.
        for role in AgentRole:
            merged_tokens.pop(role.value, None)
        merged_tokens.update(
            {role.value: value for role, value in role_max_tokens.items()}
        )
    if role_request_timeout is not None:
        merged_timeouts.pop(AgentRole.COMPACTION.value, None)
        merged_timeouts.update(
            {role.value: value for role, value in role_request_timeout.items()}
        )
    if role_reasoning_effort is not None:
        for role in AgentRole:
            merged_efforts.pop(role.value, None)
        merged_efforts.update(
            {role.value: value for role, value in role_reasoning_effort.items()}
        )
    settings.role_max_tokens = merged_tokens
    settings.role_request_timeout = merged_timeouts
    settings.role_reasoning_effort = merged_efforts
    split_changed = (
        split_giant_prompt is not None
        and split_giant_prompt != stored.compaction_split_giant_prompt
    )
    if split_giant_prompt is not None:
        settings.compaction_split_giant_prompt = split_giant_prompt
    if (
        merged_tokens != stored.role_max_tokens
        or merged_timeouts != stored.role_request_timeout
        or merged_efforts != stored.role_reasoning_effort
        or split_changed
    ):
        settings_store.save(settings)


# -- user-level catalog store -------------------------------------------------


def _validate_catalog(data: object) -> tuple[UserModelsConfig | None, str | None]:
    try:
        return UserModelsConfig.model_validate(data), None
    except ValidationError as e:
        msgs = [str(err.get("msg", "")) for err in e.errors()]
        return None, msgs[0] if msgs else type(e).__name__


class UserModelsStore:
    """Loads/saves the user-level model catalog with a `.bak` fallback.

    A corrupted models.json must never crash the startup: the load falls
    back to the `.bak` copy of the previous version, else to defaults, and
    records a warning in `last_warning` for the UI to surface.
    """

    def __init__(self, path: Path | None = None) -> None:
        # Whether the path was passed explicitly matters for the agent-guard
        # in `save` (incident ebe6ba15): a verification snippet default-
        # constructed inside a drcode agent's run_bash child must never
        # resolve to the real user catalog.
        self._explicit_path = path is not None
        self.path = path or user_models_file()
        self.last_warning: str | None = None

    def load(self) -> UserModelsConfig:
        try:
            data: object = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return UserModelsConfig()
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
            data = None
            detail = f"{type(e).__name__}: {e}"
        else:
            parsed, detail = _validate_catalog(data)
            if parsed is not None:
                return parsed
        # The primary file is absent or unreadable — try the backup of the
        # previous version before giving up.
        parsed, bak_detail = None, None
        try:
            bak_data: object = json.loads(
                self.path.with_suffix(".json.bak").read_text(encoding="utf-8")
            )
        except FileNotFoundError:
            bak_data = None
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
            bak_data = None
            bak_detail = f"{type(e).__name__}: {e}"
        if bak_data is not None:
            parsed, bak_detail = _validate_catalog(bak_data)
        if parsed is not None:
            self.last_warning = (
                f"{self.path.name} is unreadable ({detail}); using the .bak backup"
            )
            return parsed
        if detail is not None:
            self.last_warning = f"{self.path.name} ignored ({detail})" + (
                f"; backup also unreadable ({bak_detail})" if bak_detail else ""
            )
        return UserModelsConfig()

    def save(self, catalog: UserModelsConfig) -> Path:
        """Atomically persist the catalog, backing up the previous version."""
        if os.environ.get("DRCODE_TASK_ID") and not self._explicit_path:
            # Defense in depth (incident ebe6ba15): a default-constructed
            # store inside a run_bash child resolves to the REAL
            # ~/.config/drcode/models.json. The error reaches the agent as
            # the snippet's output (same mechanism as ModelRetry /
            # PathViolation) and the agent fixes itself by passing an
            # explicit tmp path. The TUI runs without
            # DRCODE_TASK_ID and are unaffected.
            raise ValueError(
                "UserModelsStore: running under a drcode agent (DRCODE_TASK_ID "
                "is set); writing to the real user catalog is forbidden — "
                "pass an explicit path (a tmp directory) to UserModelsStore()."
            )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            try:
                shutil.copyfile(self.path, self.path.with_suffix(".json.bak"))
            except OSError:
                pass  # backup is best-effort
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(catalog.model_dump_json(indent=2) + "\n")
            os.replace(tmp, self.path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        return self.path


# -- one-time seeding from legacy flat configs --------------------------------


def _provider_name_for(base_url: str) -> str:
    """Derive a provider name from the endpoint: its host (without port,
    credentials or path), e.g. `https://api.openai.com/v1` → `api.openai.com`.
    Falls back to a generic name for unparseable URLs."""
    netloc = urlsplit(base_url).netloc
    # Drop userinfo ("user:pass@host") and the port ("host:8080").
    host = netloc.rsplit("@", 1)[-1].rsplit(":", 1)[0].strip()
    return host or "provider"


def _provider_from_flat(
    data: dict[str, object], *, carry_compaction: bool = True
) -> Provider | None:
    """Build one provider/model from a legacy flat-config dict (the model
    keys of an old drcode.json), or None when it describes no model."""
    model = str(data.get("model") or "").strip()
    if not model:
        return None
    base_url = str(data.get("base_url") or "").strip() or str(
        Config.model_fields["base_url"].default
    )
    max_context = data.get("max_context_tokens")
    if not isinstance(max_context, int) or max_context <= 0:
        max_context = ModelEntry.model_fields["max_context_tokens"].default
    max_tokens = data.get("max_tokens")
    if not isinstance(max_tokens, int) or max_tokens <= 0:
        max_tokens = None
    # The compaction limit is only carried over when the user set it
    # explicitly; otherwise the entry stays `None` (= inherit), so the
    # flat config / project setting keeps applying until the user pins a
    # per-model value in the catalog UI. The startup migrations pass
    # carry_compaction=False: the setting stays in the json files there,
    # so baking it into the catalog entry would freeze it.
    compaction_threshold = data.get("compaction_threshold")
    if (
        not carry_compaction
        or not isinstance(compaction_threshold, int)
        or not (1 <= compaction_threshold <= 100)
    ):
        compaction_threshold = None
    return Provider(
        name=_provider_name_for(base_url),
        base_url=base_url,
        api_key=str(data.get("api_key") or ""),
        health_check_url=str(data.get("health_check_url") or ""),
        models=[
            ModelEntry(
                id=model,
                max_context_tokens=max_context,
                max_tokens=max_tokens,
                compaction_threshold=compaction_threshold,
            )
        ],
    )


def _providers_from_custom_models(project_root: Path) -> list[Provider]:
    """Build catalog providers from the project's `custom_models` entries
    (used to seed an empty catalog): one provider per distinct connection
    (base_url/api_key/health_check_url), named after the base URL host;
    same-connection models are merged into one provider. Role defaults
    are NOT derived — the seeding only lists what exists."""
    out: list[Provider] = []
    for entry in load_project_custom_models(project_root).values():
        for provider in out:
            if (
                provider.base_url == entry.base_url
                and provider.api_key == entry.api_key
                and provider.health_check_url == entry.health_check_url
            ):
                if not any(m.id == entry.model for m in provider.models):
                    provider.models.append(ModelEntry(id=entry.model))
                break
        else:
            name = _provider_name_for(entry.base_url)
            base = name
            n = 2
            while any(p.name == name for p in out):
                name = f"{base}-{n}"
                n += 1
            out.append(
                Provider(
                    name=name,
                    base_url=entry.base_url,
                    api_key=entry.api_key,
                    health_check_url=entry.health_check_url,
                    models=[ModelEntry(id=entry.model)],
                )
            )
    return out


def load_seeded_catalog(
    store: UserModelsStore, project_root: Path | None = None
) -> tuple[UserModelsConfig, str | None]:
    """Load the catalog, pre-filling it from legacy flat model data.

    Migration convenience for the main TUI's catalog screen: when the
    catalog file does not exist yet but the user-level
    drcode.json and/or the project's `custom_models` already describe
    models, an in-memory catalog with the corresponding providers is built
    from that data (the provider name is derived from the base URL host).

    Nothing is persisted here — models.json appears only when the user
    explicitly saves the catalog screen; quitting without saving discards
    the seed. Role defaults are never derived from the seed (the startup
    migration `migrate_user_config` sets them when it creates the file).

    Returns the catalog plus an optional human-readable note for the UI
    (set when the seed actually happened).
    """
    catalog = store.load()
    if store.path.exists():
        # A catalog already exists — it is the source of truth, never reseed.
        return catalog, None
    seeded: list[Provider] = []
    notes: list[str] = []
    data = _read_json(_config.USER_CONFIG_FILE)
    flat = _provider_from_flat(data)
    if flat is not None:
        seeded.append(flat)
        notes.append(
            f"provider “{flat.name}”, model “{flat.models[0].id}” (from drcode.json)"
        )
    if project_root is not None:
        for provider in _providers_from_custom_models(project_root):
            seeded.append(provider)
            notes.append(f"provider “{provider.name}” (from project custom models)")
    if not seeded:
        return catalog, None
    catalog.providers.extend(seeded)
    note = (
        f"Pre-filled: {'; '.join(notes)}. Not saved yet — press Save to "
        f"write {USER_MODELS_FILENAME}."
    )
    return catalog, note


# -- resolution ---------------------------------------------------------------


def _apply_role_overrides(config: Config, role: AgentRole) -> Config:
    """Overlay the project's per-role overrides over the resolved role
    config — the LAST resolution layer (the role — the most specific scope
    — beats the catalog entry and the flat config / env):

    - `role_max_tokens[role]` beats the catalog entry's `max_tokens` and
      the flat config's default / DRCODE_MAX_TOKENS (explicit even when it
      equals the current value — it must beat the effort-derived default);
    - `role_request_timeout[role]` sets the role's `request_timeout`
      (seconds; the OpenAI client timeout of `agent_model.build_model`).
      Only roles present in the map get a value — every other role keeps
      0 = the SDK default (600 s).
    - `role_reasoning_effort[role]` beats the model entry's
      `reasoning_effort` (the same "off" sentinel is accepted, so a role
      can opt out of even the utility agents' "low" default).

    The reasoning-effort layering (each next layer beats the previous):
    the BUILT-IN role default (`ROLE_DEFAULT_REASONING_EFFORT` — applied
    here as the bottom layer, only when the resolved connection carries
    no explicit effort) → the catalog entry's / custom model's
    `reasoning_effort` → `role_reasoning_effort[role]`. An explicit "off"
    on either upper layer suppresses the field entirely and beats the
    default.

    See `ProjectSettings.role_max_tokens` / `role_request_timeout` /
    `role_reasoning_effort`. One settings read for the maps (they are
    edited in the same dialogs)."""
    # Bottom layer: the built-in role default. The catalog entry / custom
    # model already wrote their explicit effort into the config (None =
    # nothing set); COMPACTION and SUBAGENT have no entry in the map and
    # keep None (the utility agents' "low" default / the inheritance
    # apply downstream).
    default_effort = ROLE_DEFAULT_REASONING_EFFORT.get(role)
    if default_effort is not None and config.reasoning_effort is None:
        config = config.model_copy(update={"reasoning_effort": default_effort})
    settings = ProjectSettingsStore(config._project_root).load()
    update: dict[str, object] = {}
    tokens = settings.role_max_tokens.get(role.value)
    if tokens is not None:
        # Explicit even when it equals the current value: a role pinned to
        # 8192 must beat the reasoning-effort-derived default below.
        update["max_tokens"] = tokens
    timeout = settings.role_request_timeout.get(role.value)
    if timeout is not None and timeout != config.request_timeout:
        update["request_timeout"] = float(timeout)
    effort = settings.role_reasoning_effort.get(role.value)
    if effort is not None and effort != config.reasoning_effort:
        update["reasoning_effort"] = effort
    if not update:
        return config
    resolved = config.model_copy(update=update)
    if tokens is not None:
        resolved._max_tokens_explicit = True
    return resolved


# The reasoning-effort-derived default output cap (see
# `Config.max_tokens`): a thinking model spends the per-response output
# budget on reasoning before any content, so a higher final effort gets a
# proportionally higher cap. Effort None / "off" (and any unknown value —
# fail safe) degenerate to the historical flat 8192.
DEFAULT_MAX_TOKENS_BY_EFFORT: dict[str, int] = {
    "minimal": 8192,
    "low": 8192,
    "medium": 16384,
    "high": 32768,
}
_DEFAULT_MAX_TOKENS = 8192


def _default_max_tokens_for_effort(effort: str | None) -> int:
    """The default per-response output cap for a role whose FINAL
    reasoning effort is `effort` (after all overrides)."""
    if effort is None:
        return _DEFAULT_MAX_TOKENS
    return DEFAULT_MAX_TOKENS_BY_EFFORT.get(effort, _DEFAULT_MAX_TOKENS)


def _apply_default_max_tokens(config: Config, role: AgentRole) -> Config:
    """Derive the role's `max_tokens` from its FINAL reasoning effort when
    NO explicit source set one — the last resolution step, shared by
    `resolve` and the availability chain (`_resolve_available_chain`).

    Explicit sources always win, even when they equal 8192: DRCODE_MAX_TOKENS
    (`config.env_max_tokens_set` — the env value cannot be told apart from
    the class default by value), the catalog entry's `max_tokens`, the role
    custom model's `max_tokens` and `ProjectSettings.role_max_tokens[role]`
    (all three tracked in `Config._max_tokens_explicit`). The derived value
    is clamped to the model's context window (`max_tokens ≤
    max_context_tokens`); an explicit value is left alone.

    The tool-less utility agents (`utility_effort_config`) default to
    effort "low" AFTER resolution — and low maps to 8192, the same value
    None maps to, so their derived cap is consistent either way. The
    serving roles carry the built-in role default (`ROLE_DEFAULT_
    REASONING_EFFORT`, applied by `_apply_role_overrides`), so their
    derived cap follows it when no explicit source set one (high → 32768
    for coding, medium → 16384 for tester/research/resolver).

    A "model not set" outcome (empty `model`, `is_ready` False) keeps the
    flat value: the role is not runnable anyway and the flat cap is the
    documented pass-through of the not-configured case."""
    if not config.is_ready or config._max_tokens_explicit or env_max_tokens_set():
        return config
    derived = min(
        _default_max_tokens_for_effort(config.reasoning_effort),
        config.max_context_tokens,
    )
    if derived == config.max_tokens:
        return config
    return config.model_copy(update={"max_tokens": derived})


def preview_max_tokens(
    config: Config,
    role: AgentRole,
    draft_slot: ModelRef | str | None = None,
    draft_custom: CustomModelEntry | None = None,
    *,
    role_max_tokens: dict[str, int] | None = None,
    role_reasoning_effort: dict[str, str] | None = None,
    fallback_max_tokens: int | None = None,
    catalog: UserModelsConfig | None = None,
) -> int | None:
    """Preview of the effective `max_tokens` for a DRAFT role selection —
    the exact mirror of the tail of `resolve()` (`_apply_role_overrides`
    + `_apply_default_max_tokens`) applied to a slot that exists only in
    memory. The project-model-settings dialog recomputes the max_tokens
    placeholder on every model change
    without persisting anything; feeding the draft through this helper
    keeps the preview and the real resolution from drifting apart.

    `draft_slot` / `draft_custom` mirror the project slot forms (a
    ModelRef / "custom" with the draft custom entry / None = the
    user-level default chain); the walk mirrors `_resolve_connection`
    INCLUDING the fall-throughs (a dangling reference or a "custom" slot
    without an entry falls through to the chain). The saved override maps
    are the caller's already-loaded `ProjectSettings` values (the same
    data `_apply_role_overrides` would re-read). `fallback_max_tokens`
    carries the CODING role's own draft preview for the pseudo-role
    inheritances: an empty SUBAGENT slot inherits the parent role's model
    (`resolve_subagent` semantics) and empty RESEARCH/RESOLVER fall back
    to CODING (`resolve_effective`).

    Returns None when the draft resolves to nothing anywhere ("model not
    set" — the dialog shows an empty placeholder). The env override
    (DRCODE_MODEL / DRCODE_BASE_URL) makes every ready role the flat env
    config, so the flat cap is previewed even with no catalog entry."""
    tokens_map = role_max_tokens or {}
    efforts_map = role_reasoning_effort or {}

    def _tail(entry: ModelEntry | CustomModelEntry | None) -> int:
        # Explicit sources win in resolve()'s precedence: the role
        # override (the last, most specific layer) first, then the
        # entry's cap, then the env value — only when none applied is the
        # cap derived from the FINAL effort, clamped to the selected
        # model's context window.
        saved = tokens_map.get(role.value)
        if saved is not None:
            return saved
        if entry is not None and entry.max_tokens is not None:
            return entry.max_tokens
        if env_max_tokens_set():
            return config.max_tokens
        effort = efforts_map.get(role.value)
        if effort is None and entry is not None:
            effort = entry.reasoning_effort
        if effort is None:
            effort = config.reasoning_effort
        if effort is None:
            # The built-in role default — the bottom layer of
            # `_apply_role_overrides`' effort chain, mirrored here so the
            # preview and the real resolution cannot drift apart.
            effort = ROLE_DEFAULT_REASONING_EFFORT.get(role)
        context = (
            entry.max_context_tokens if entry is not None else config.max_context_tokens
        )
        return min(_default_max_tokens_for_effort(effort), context)

    if os.environ.get("DRCODE_MODEL") or os.environ.get("DRCODE_BASE_URL"):
        # The env model wins globally for every role (resolve()'s early
        # return): no entry caps apply, the flat env config IS the answer.
        return _tail(None) if config.is_ready else None

    catalog = catalog if catalog is not None else UserModelsStore().load()
    entry: ModelEntry | CustomModelEntry | None = None
    ready = False
    if isinstance(draft_slot, ModelRef):
        provider = _match_ref(catalog, draft_slot)
        if provider is not None:
            entry = next((m for m in provider.models if m.id == draft_slot.model), None)
            ready = True
    elif draft_slot == "custom" and draft_custom is not None:
        entry = draft_custom
        ready = True
    # a "custom" slot without an entry falls through, like resolve()
    if not ready and role is not AgentRole.SUBAGENT:
        for ref in catalog.role_refs(role):
            provider = _match_ref(catalog, ref)
            if provider is not None:
                entry = next((m for m in provider.models if m.id == ref.model), None)
                ready = True
                break
    if not ready:
        # Nothing selected anywhere: only the RESEARCH/RESOLVER fallback
        # to the CODING model (resolve_effective) and the SUBAGENT
        # inheritance (resolve_subagent) surface as the caller-provided
        # CODING draft preview; every other role is plain "model not set"
        # → None (empty placeholder).
        if role in (AgentRole.RESEARCH, AgentRole.RESOLVER, AgentRole.SUBAGENT):
            return fallback_max_tokens
        return None
    return _tail(entry)


def preview_reasoning_effort(
    config: Config,
    role: AgentRole,
    draft_slot: ModelRef | str | None = None,
    draft_custom: CustomModelEntry | None = None,
    *,
    role_reasoning_effort: dict[str, str] | None = None,
    catalog: UserModelsConfig | None = None,
    fallback_effort: str | None = None,
) -> str | None:
    """Preview of the effective `reasoning_effort` for a DRAFT role
    selection — the exact mirror of the effort chain of `_apply_role_
    overrides` applied to a slot that exists only in memory (the same
    relationship to `resolve()` as `preview_max_tokens` has, one layer
    earlier in the tail). The project-model-settings dialog recomputes
    the effort field's placeholder on
    every model change / keystroke without persisting anything; feeding
    the draft through this helper keeps the preview and the real
    resolution from drifting apart.

    Chain (each next layer beats the previous, mirrored from
    `_apply_role_overrides`): the caller-supplied `role_reasoning_effort`
    map (the dialog passes its DRAFT field values — the field is the
    editor of that map) → the resolved entry's / custom model's
    `reasoning_effort` → the flat config's value (env-baked) → the
    built-in `ROLE_DEFAULT_REASONING_EFFORT` (None for COMPACTION and
    SUBAGENT — no built-in default). An explicit "off" on any layer wins
    as-is.

    `draft_slot` / `draft_custom` / the catalog walk mirror
    `preview_max_tokens` exactly (same fall-throughs). Unlike the token
    cap, the effort chain applies even to a "model not set" outcome
    (`_apply_role_overrides` runs unconditionally), so a role selected
    nowhere still previews its built-in default. `fallback_effort`
    carries the CODING role's own draft effort for the pseudo-role
    inheritances: empty RESEARCH/RESOLVER fall back to CODING
    (`resolve_effective`), an empty SUBAGENT slot inherits the parent
    role's model (`resolve_subagent`)."""
    efforts_map = role_reasoning_effort or {}

    def _tail(entry: ModelEntry | CustomModelEntry | None) -> str | None:
        saved = efforts_map.get(role.value)
        if saved is not None:
            return saved
        if entry is not None and entry.reasoning_effort is not None:
            return entry.reasoning_effort
        if config.reasoning_effort is not None:
            return config.reasoning_effort
        return ROLE_DEFAULT_REASONING_EFFORT.get(role)

    if os.environ.get("DRCODE_MODEL") or os.environ.get("DRCODE_BASE_URL"):
        # The env model wins globally for every role (resolve()'s early
        # return): the flat env config IS the answer, no entry effort.
        return _tail(None)

    catalog = catalog if catalog is not None else UserModelsStore().load()
    entry: ModelEntry | CustomModelEntry | None = None
    ready = False
    if isinstance(draft_slot, ModelRef):
        provider = _match_ref(catalog, draft_slot)
        if provider is not None:
            entry = next((m for m in provider.models if m.id == draft_slot.model), None)
            ready = True
    elif draft_slot == "custom" and draft_custom is not None:
        entry = draft_custom
        ready = True
    # a "custom" slot without an entry falls through, like resolve()
    if not ready and role is not AgentRole.SUBAGENT:
        for ref in catalog.role_refs(role):
            provider = _match_ref(catalog, ref)
            if provider is not None:
                entry = next((m for m in provider.models if m.id == ref.model), None)
                ready = True
                break
    if not ready:
        # Nothing selected anywhere: the RESEARCH/RESOLVER fallback and
        # the SUBAGENT inheritance surface the caller-provided CODING
        # draft effort; every other role still walks its own chain over
        # the flat config — the built-in role default applies even to a
        # "model not set" outcome, exactly as in `_apply_role_overrides`.
        if role in (AgentRole.RESEARCH, AgentRole.RESOLVER, AgentRole.SUBAGENT):
            return fallback_effort
        return _tail(None)
    return _tail(entry)


def resolve(config: Config, role: AgentRole) -> Config:
    """Resolve the effective model connection for one agent role.

    See the module docstring for the precedence. Always returns a `Config`
    (the input unchanged when only the env layer applies), so callers can
    feed it straight into `agent_model.build_model`. A role with no
    selection anywhere resolves to "model not set": an empty `model` in
    the returned config (`is_ready` is False). The project's per-role
    overrides (`ProjectSettings.role_max_tokens` /
    `role_request_timeout`) are applied to every outcome — they are the
    most specific layer. When no explicit max_tokens source applied
    anywhere, the cap is finally derived from the role's FINAL
    reasoning effort (`_apply_default_max_tokens`) — which itself is
    layered: built-in role default (`ROLE_DEFAULT_REASONING_EFFORT`) →
    catalog entry / custom model → `role_reasoning_effort[role]`.
    """
    return _apply_default_max_tokens(
        _apply_role_overrides(_resolve_connection(config, role), role), role
    )


def _match_ref(catalog: UserModelsConfig, ref: ModelRef) -> Provider | None:
    """Resolve a reference to a catalog provider.

    1. The exact provider-name match: the provider whose name is the
       reference's head wins even when it does not list the model id
       (a hand-entered reference to an unlisted model stays usable — the
       historical behavior).
    2. When the named provider does not exist on THIS machine, match BY
       MODEL ID across the catalog (catalog order): the portable way for
       a project drcode.json committed to git to keep working on machines
       whose user catalog names the same gateway differently. Legitimate,
       never notified.
    """
    provider = next((p for p in catalog.providers if p.name == ref.provider), None)
    if provider is not None:
        return provider
    return next(
        (p for p in catalog.providers if any(m.id == ref.model for m in p.models)),
        None,
    )


def _apply_provider(config: Config, ref: ModelRef, provider: Provider) -> Config:
    """Write the provider's connection (and the catalog entry's token
    caps, when one is listed) over `config`."""
    update: dict[str, object] = {
        "model": ref.model,
        "base_url": provider.base_url,
        "api_key": provider.api_key,
        "health_check_url": provider.health_check_url,
        # The provider-wide extra request-body fields ride with the
        # connection (consumed by `agent_model.base_model_settings`).
        "provider_extra_body": dict(provider.extra_body),
        # The provider-wide concurrency cap rides with the connection too
        # (consumed by `agent_model.build_model`); 0 = unlimited.
        "provider_max_parallel_requests": provider.max_parallel_requests,
    }
    entry = next((m for m in provider.models if m.id == ref.model), None)
    explicit_tokens = False
    if entry is not None:
        update["max_context_tokens"] = entry.max_context_tokens
        if entry.max_tokens is not None:
            update["max_tokens"] = entry.max_tokens
            explicit_tokens = True
        # The compaction limit rides with the model: an entry-level
        # value overrides the flat config, None keeps it (project/user
        # setting).
        if entry.compaction_threshold is not None:
            update["compaction_threshold"] = entry.compaction_threshold
        # The reasoning knobs ride with the model like the token caps:
        # None = nothing is set (the built-in role default, then the
        # utility agents' "low" default apply downstream), "off" =
        # suppress the field everywhere (including the defaults).
        if entry.reasoning_effort is not None:
            update["reasoning_effort"] = entry.reasoning_effort
        if entry.thinking_budget is not None:
            update["thinking_budget"] = entry.thinking_budget
        # The wire-API choice rides with the model like the reasoning
        # knobs: "auto" (the default and the coerced junk value) keeps the
        # name-profile decision in `agent_model.build_model`.
        update["provider_api"] = entry.api
    resolved = config.model_copy(update=update)
    if explicit_tokens:
        resolved._max_tokens_explicit = True
    return resolved


def _resolve_connection(config: Config, role: AgentRole) -> Config:
    """Resolve the role's model CONNECTION (without the per-role
    max_tokens overlay) — the body of the historical `resolve`."""
    # 1. Env override: DRCODE_MODEL / DRCODE_BASE_URL win globally for all
    #    roles — they are already baked into `config` by the ordinary
    #    Config layering, so nothing to resolve here.
    if os.environ.get("DRCODE_MODEL") or os.environ.get("DRCODE_BASE_URL"):
        return config

    project_root = config._project_root
    catalog = UserModelsStore().load()

    # 2. Project-level selection: a catalog reference (resolved via the
    #    exact → cross-provider id match) or the role's custom model.
    slot = load_project_model_slots(project_root).get(role)
    if isinstance(slot, ModelRef):
        provider = _match_ref(catalog, slot)
        if provider is not None:
            return _apply_provider(config, slot, provider)
    elif slot == "custom":
        custom = load_project_custom_models(project_root).get(role)
        if custom is not None:
            update: dict[str, object] = {
                "model": custom.model,
                "base_url": custom.base_url,
                "api_key": custom.api_key,
                "health_check_url": custom.health_check_url,
                "max_context_tokens": custom.max_context_tokens,
                # A custom model is an independent connection: its own
                # concurrency cap (0 = unlimited), never the catalog's.
                "provider_max_parallel_requests": custom.max_parallel_requests,
            }
            explicit_tokens = False
            if custom.max_tokens is not None:
                update["max_tokens"] = custom.max_tokens
                explicit_tokens = True
            if custom.reasoning_effort is not None:
                update["reasoning_effort"] = custom.reasoning_effort
            if custom.thinking_budget is not None:
                update["thinking_budget"] = custom.thinking_budget
            # A custom model is a full connection: its wire-API choice too
            # (see `ModelEntry.api` for the semantics).
            update["provider_api"] = custom.api
            resolved = config.model_copy(update=update)
            if explicit_tokens:
                resolved._max_tokens_explicit = True
            return resolved

    # 3. The user-level ordered chain: primary first, then the availability
    #    fallbacks; the first reference resolving to a catalog provider
    #    wins (dangling ones fall through to the next candidate). Skipped
    #    for the SUBAGENT pseudo-role: its fallback is the PARENT run's
    #    model, decided by the caller (`resolve_subagent`) — a user-level
    #    default chain for it is deliberately not consulted.
    if role is not AgentRole.SUBAGENT:
        for ref in catalog.role_refs(role):
            provider = _match_ref(catalog, ref)
            if provider is not None:
                return _apply_provider(config, ref, provider)

    # 4. Nothing selected for this role: "model not set".
    return config.model_copy(update={"model": ""})


# The built-in per-role reasoning-effort defaults — the BOTTOM layer of
# the effort resolution (see `_apply_role_overrides`): a role whose
# catalog entry and `role_reasoning_effort` setting both stay silent runs
# at these levels instead of sending no field at all (coding shapes code
# and benefits from deep reasoning; tester/research/resolver are
# verification/analysis passes where the model's default depth suffices).
# COMPACTION and SUBAGENT are deliberately absent: the utility agents
# keep their own "low" default (`utility_effort_config`) and the subagent
# inherits whichever role's model it inherited. An explicit value on
# either upper layer — including the "off" sentinel — beats the default.
ROLE_DEFAULT_REASONING_EFFORT: dict[AgentRole, str] = {
    AgentRole.CODING: "high",
    AgentRole.TESTER: "medium",
    AgentRole.RESEARCH: "medium",
    AgentRole.RESOLVER: "medium",
}

UTILITY_REASONING_EFFORT = "low"


def utility_effort_config(config: Config) -> Config:
    """The config for a TOOL-LESS utility agent (the compaction summarizer,
    the resolver reviewer, the title generator): these read a prompt and
    return text — deep reasoning buys nothing there, and on reasoning
    models the thinking output tokens are the most expensive kind.

    The default is `UTILITY_REASONING_EFFORT` ("low") whenever the
    resolved connection carries no explicit `reasoning_effort`; an
    explicit value (including the "off" sentinel — the escape hatch for
    gateways that reject the field) always wins, so both the catalog
    entry and the per-role project override outrank this default.
    `thinking_budget` is untouched: it is an explicit per-model choice,
    never defaulted from here."""
    if config.reasoning_effort is not None:
        return config
    return config.model_copy(update={"reasoning_effort": UTILITY_REASONING_EFFORT})


def resolve_model_key(config: Config, role: AgentRole) -> str:
    """The usage-accounting model id of the role's EFFECTIVE model: the
    catalog's "<provider>/<model-id>" reference format when the model
    comes from the catalog; the bare model id when it comes from a
    custom slot or the DRCODE_* env override (neither carries a provider
    name). Empty when nothing is selected for the role.

    Mirrors `resolve`/`resolve_effective` precedence — env override, the
    project slot (exact → cross-provider id match, same as
    `_resolve_connection`), the user-level ordered chain — including the
    research/resolver fallback to the coding model. The SUBAGENT
    pseudo-role is the exception: no user-level chain and no env key —
    only a project slot yields an own key, otherwise "" (the inheritance
    is the caller's business, see `subagent_usage_key`). The provider name in
    the key is the one the reference ACTUALLY resolved to (after a
    cross-provider id match), not the one written in the slot. Feeds the
    TUI's usage-accounting key ("<role>/<model-id>", see
    `drcode.usage_store`); kept in sync with `_resolve_connection` by
    construction (same walk, same fall-throughs). Note: this is the
    THEORETICAL resolution — after an availability fallback at run start
    the pipeline pins the factually chosen key over it (see
    `resolve_available`).
    """
    resolved = resolve(config, role)
    if role in (AgentRole.RESEARCH, AgentRole.RESOLVER) and not resolved.is_ready:
        return resolve_model_key(config, AgentRole.CODING)
    if role is AgentRole.SUBAGENT:
        # The subagent pseudo-role has no user-level chain: only a project
        # slot (catalog reference or custom model) yields an OWN key —
        # with no slot (or a dangling one) the subagent inherits the
        # parent run's model and the accounting stays there (see
        # `subagent_usage_key`). The env override makes every role — the
        # parent's included — the env model, which counts as inheritance.
        if os.environ.get("DRCODE_MODEL") or os.environ.get("DRCODE_BASE_URL"):
            return ""
        catalog = UserModelsStore().load()
        slot = load_project_model_slots(config._project_root).get(role)
        if isinstance(slot, ModelRef):
            provider = _match_ref(catalog, slot)
            if provider is not None:
                return f"{provider.name}/{slot.model}"
        elif slot == "custom":
            custom = load_project_custom_models(config._project_root).get(role)
            if custom is not None:
                return custom.model
        return ""
    if os.environ.get("DRCODE_MODEL") or os.environ.get("DRCODE_BASE_URL"):
        # The env layer wins for all roles and carries no provider name.
        return resolved.model
    catalog = UserModelsStore().load()
    project_root = config._project_root
    slot = load_project_model_slots(project_root).get(role)
    if isinstance(slot, ModelRef):
        provider = _match_ref(catalog, slot)
        if provider is not None:
            return f"{provider.name}/{slot.model}"
    elif slot == "custom":
        custom = load_project_custom_models(project_root).get(role)
        if custom is not None:
            return custom.model
    for ref in catalog.role_refs(role):
        provider = _match_ref(catalog, ref)
        if provider is not None:
            return f"{provider.name}/{ref.model}"
    return resolved.model


def resolve_effective(config: Config, role: AgentRole) -> Config:
    """Resolve the effective model for a role, with the fallback roles.

    The RESEARCH and RESOLVER roles have no default of their own: when
    nothing is selected for them (project slot, custom model, catalog
    default — all unset), they fall back to the resolved CODING model, so
    research tasks and conflict-resolver rounds transparently run on
    whatever the coding role uses and existing configs keep working.
    The env override (`DRCODE_MODEL` / `DRCODE_BASE_URL`) applies to every
    role exactly the same — and makes the fallbacks unreachable, since the
    env layer leaves every role ready. Every other role resolves as usual
    (`resolve`).
    """
    resolved = resolve(config, role)
    if role in (AgentRole.RESEARCH, AgentRole.RESOLVER) and not resolved.is_ready:
        return resolve(config, AgentRole.CODING)
    return resolved


def resolve_subagent(config: Config) -> Config:
    """The model connection the read-only `delegate_research` subagents
    (see `drcode.subagents`) run on: the project's `models["subagent"]`
    slot when one resolves — a catalog reference or the "subagent" custom
    model (`custom_models["subagent"]`, `models["subagent"] = "custom"`).

    With NO slot (or a dangling reference / an invalid custom entry) the
    PARENT role's model is inherited: the input `config` is returned
    unchanged — the historical behavior, so existing configs keep working
    (empty/absent = inherit). The user-level default chain is deliberately
    not consulted for this pseudo-role: the inheritance IS the fallback,
    and it is dynamic — a research parent's subagents inherit the research
    model, a coding parent's the coding model.

    The env override (`DRCODE_MODEL` / `DRCODE_BASE_URL`) wins globally as
    everywhere: with it set every role — the parent's included — IS the
    env model, which here means plain inheritance (the input returned).

    The catalog entry's token caps (max_context_tokens / max_tokens /
    compaction_threshold) ride with the resolved connection like for any
    other role, so a subagent run is measured against ITS model's window.
    """
    if os.environ.get("DRCODE_MODEL") or os.environ.get("DRCODE_BASE_URL"):
        return config
    resolved = resolve(config, AgentRole.SUBAGENT)
    return resolved if resolved.is_ready else config


def subagent_usage_key(
    config: Config, parent_role: AgentRole, parent_key: str
) -> tuple[AgentRole, str]:
    """The usage-accounting (role, model key) a nested `delegate_research`
    run's tokens are recorded under: the subagent's OWN slot
    ("subagent/<model-id>", bare id for a custom model) when the project
    pinned one, else the PARENT run's role/key — the historical accounting
    for the inherited model. `parent_key` is the caller's pinned/effective
    key (`resolved_model_key(parent_role)`), passed in rather than
    re-resolved so a run-start availability fallback is honored. Mirrors
    `resolve_subagent` by construction (same slot walk, same env rule)."""
    own = resolve_model_key(config, AgentRole.SUBAGENT)
    if own:
        return AgentRole.SUBAGENT, own
    return parent_role, parent_key


# -- availability-aware resolution (run start) ---------------------------------

# Per-probe timeout, seconds: every candidate provider of a role's chain is
# probed IN PARALLEL with this timeout, so the total run-start delay is
# bounded by ONE timeout — never the sum over the chain. Short on purpose:
# a hanging health endpoint must not stall the run start.
AVAILABILITY_PROBE_TIMEOUT = 2.5


def _probe_ssl_verify() -> ssl.SSLContext | bool:
    """System certificate store when available (same rationale as
    `agent_model._ssl_verify` — duplicated here because agent_model imports
    this module, not the other way round)."""
    try:
        import truststore

        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except ImportError:
        return True


async def provider_available(
    provider: Provider, *, timeout: float = AVAILABILITY_PROBE_TIMEOUT
) -> bool:
    """Probe one provider's availability via a cheap GET.

    Endpoint: the cached `health_check_url` when the provider defines one,
    else the canonical OpenAI-compatible `{base_url}/models`. Any answer
    below 500 (except 401/403 — an auth failure is a configuration error,
    not a reachability signal) counts as available; a transport error or a
    5xx means unavailable.

    Graceful degrade for providers WITHOUT a cached health endpoint: an
    unreachable /models probe is not proof of unavailability (some
    gateways only serve /chat/completions), so such a provider is assumed
    available and the run's own network-retry layer deals with a dead
    endpoint. A provider with a health_check_url that does not answer IS
    unavailable (that is the whole point of caching a verified endpoint).
    Never raises.
    """
    base = provider.base_url.strip()
    if not base:
        return False
    health = provider.health_check_url.strip()
    url = health or f"{base.rstrip('/')}/models"
    headers = {"User-Agent": f"drcode/{APP_VERSION}"}
    if provider.api_key:
        headers["Authorization"] = f"Bearer {provider.api_key}"
    try:
        async with httpx.AsyncClient(
            timeout=timeout, verify=_probe_ssl_verify()
        ) as client:
            resp = await client.get(url, headers=headers)
    except httpx.HTTPError:
        return not health
    if resp.status_code in (401, 403):
        return False
    return resp.status_code < 500


def _availability_candidates(
    config: Config, role: AgentRole
) -> list[tuple[ModelRef, Provider]]:
    """The role's ordered candidate chain: the project slot reference
    (when one is set) first, then the user-level ordered list (primary +
    availability fallbacks). Duplicate references dropped; each reference
    matched to its provider via `_match_ref`; references resolving to no
    provider are dropped."""
    catalog = UserModelsStore().load()
    refs: list[ModelRef] = []
    slot = load_project_model_slots(config._project_root).get(role)
    if isinstance(slot, ModelRef):
        refs.append(slot)
    for ref in catalog.role_refs(role):
        if ref not in refs:
            refs.append(ref)
    out: list[tuple[ModelRef, Provider]] = []
    for ref in refs:
        provider = _match_ref(catalog, ref)
        if provider is not None:
            out.append((ref, provider))
    return out


class AvailableResolution(NamedTuple):
    """The outcome of an availability-aware run-start resolution."""

    # The connection to serve the run with (already overlaid with the
    # role's max_tokens / request-timeout overrides, same as `resolve`).
    config: Config
    # Usage-accounting key of the FACTUALLY chosen model
    # ("<provider>/<model-id>", bare id for custom/env).
    model_key: str
    # True when the chosen provider answered its availability probe — or
    # when no probing applied (env override, custom slot, empty chain).
    # False means the whole candidate chain was probed and every provider
    # is unreachable.
    available: bool
    # Providers probed and found unreachable, in chain priority order
    # (empty when nothing was probed or everything answered).
    unavailable: list[str]


async def _resolve_available_chain(
    config: Config, role: AgentRole, *, timeout: float
) -> AvailableResolution:
    """Availability-aware resolution over the role's candidate chain
    (env/custom shortcuts already handled by the caller)."""
    theoretical_config = resolve(config, role)
    theoretical_key = resolve_model_key(config, role)
    # A "custom" project slot pins one exact connection: the user-level
    # chain (built for availability portability) is deliberately not
    # consulted — and no probing either.
    if load_project_model_slots(config._project_root).get(role) == "custom":
        return AvailableResolution(theoretical_config, theoretical_key, True, [])
    candidates = _availability_candidates(config, role)
    if not candidates:
        return AvailableResolution(theoretical_config, theoretical_key, True, [])
    # Distinct providers in chain-priority order — the availability TIER
    # is the provider as a whole, so two references on one provider are
    # probed (and judged) together.
    unique: dict[str, Provider] = {}
    for _, provider in candidates:
        unique.setdefault(provider.name, provider)
    names = list(unique)
    results = await asyncio.gather(
        *(provider_available(p, timeout=timeout) for p in unique.values())
    )
    up = {name for name, ok in zip(names, results) if ok}
    down = [name for name in names if name not in up]
    chosen = next(((r, p) for r, p in candidates if p.name in up), None)
    if chosen is None:
        # Every candidate is unreachable: degrade — hand back the
        # theoretical primary with the failure list (never crash; the
        # caller decides whether to start anyway).
        return AvailableResolution(theoretical_config, theoretical_key, False, down)
    ref, provider = chosen
    cfg = _apply_default_max_tokens(
        _apply_role_overrides(_apply_provider(config, ref, provider), role), role
    )
    return AvailableResolution(cfg, f"{provider.name}/{ref.model}", True, down)


async def resolve_available(
    config: Config, role: AgentRole, *, timeout: float = AVAILABILITY_PROBE_TIMEOUT
) -> AvailableResolution:
    """Resolve the role's model with availability taken into account —
    the async step the pipeline applies ONCE at every run start (never
    mid-run: there is no fallback inside a run, only between attempts).

    Semantics:

    1. `DRCODE_MODEL` / `DRCODE_BASE_URL` env — no probing, no fallback
       chain: the env layer wins over everything exactly as before.
    2. A "custom" project slot — the project pinned one exact connection;
       no alternatives are consulted (the user-level chain exists for
       availability portability, which a pinned custom connection
       deliberately opts out of).
    3. Otherwise the candidate chain (project reference first, then the
       user-level primary and fallbacks) is probed in parallel and the
       FIRST AVAILABLE candidate by priority wins; its provider name (not
       the reference's — a cross-provider id match may have been used)
       names the model key.
    4. RESEARCH/RESOLVER with nothing usable fall back to the CODING
       chain (the `resolve_effective` inheritance, availability edition).

    All probes run concurrently with a short per-probe timeout: the
    run-start delay is bounded by one timeout, not the chain length.
    Failures degrade (an `available=False` resolution), never raise.
    """
    if os.environ.get("DRCODE_MODEL") or os.environ.get("DRCODE_BASE_URL"):
        return AvailableResolution(
            resolve(config, role), resolve_model_key(config, role), True, []
        )
    result = await _resolve_available_chain(config, role, timeout=timeout)
    if role in (AgentRole.RESEARCH, AgentRole.RESOLVER) and not result.config.is_ready:
        return await resolve_available(config, AgentRole.CODING, timeout=timeout)
    return result


# -- one-time migrations of legacy flat configs --------------------------------


def migrate_user_config() -> bool:
    """Move the user-level flat model config into the catalog.

    When `~/.config/drcode/drcode.json` still carries the legacy flat
    model keys and `models.json` does not exist yet, a catalog with one
    provider/model built from the flat data is written, with every role
    default (coding, research, tester, compaction) pointed at it
    (otherwise the roles would end up without a model after the flat
    fallback was removed; research additionally falls back to the coding
    model via `resolve_effective`, so its default is a convenience, not
    a requirement). The flat model keys are
    then stripped from the user drcode.json (non-provider settings like
    compaction_threshold/request_limit stay).

    Idempotent (a second run is a no-op); every write failure is swallowed
    — the worst case is that the legacy keys stay and are simply ignored
    by the new resolution scheme.
    """
    data = _read_json(_config.USER_CONFIG_FILE)
    if "model" not in data:
        return False
    store = UserModelsStore()
    if not store.path.exists():
        flat = _provider_from_flat(data, carry_compaction=False)
        if flat is not None:
            catalog = UserModelsConfig(providers=[flat])
            ref = ModelRef(provider=flat.name, model=flat.models[0].id)
            # The SUBAGENT pseudo-role stays unpinned: its empty slot means
            # "inherit the parent role's model", and right after this
            # migration the parent runs on the migrated model anyway.
            catalog.defaults = {
                role: [ref] for role in AgentRole if role is not AgentRole.SUBAGENT
            }
            try:
                store.save(catalog)
            except OSError:
                # Could not write the catalog: keep the flat keys so
                # nothing the user configured is lost.
                return False
    _strip_flat_model_keys(_config.USER_CONFIG_FILE, data)
    return True


def migrate_project_config(project_root: Path) -> bool:
    """Move the project's legacy flat model config into per-role custom
    models.

    When the project's drcode.json (or the legacy root-level one) carries
    the flat model keys, they are converted into `custom_models[role]` for
    every role (coding, research, tester, compaction) with
    `models[role] = "custom"` — independent
    copies. A slot that already holds a catalog reference stays active;
    the converted flat config is parked in `custom_models[role]` without
    activation. The flat keys are then removed from the json file
    (non-provider settings survive). The legacy root-level `drcode.json`
    is migrated into `.drcode/drcode.json` and deleted, as before.

    Idempotent; write failures are swallowed (never fatal at startup).
    """
    current = project_root / PROJECT_STATE_DIRNAME / PROJECT_CONFIG_FILENAME
    legacy = project_root / _LEGACY_PROJECT_CONFIG_FILENAME
    if current.is_file():
        path, legacy_only = current, False
    elif legacy.is_file():
        path, legacy_only = legacy, True
    else:
        return False
    data = _read_json(path)
    has_flat = "model" in data or "base_url" in data
    if has_flat:
        flat = _provider_from_flat(data)
        if flat is not None:
            entry = CustomModelEntry(
                model=flat.models[0].id,
                base_url=flat.base_url,
                api_key=flat.api_key,
                health_check_url=flat.health_check_url,
                max_context_tokens=flat.models[0].max_context_tokens,
                max_tokens=flat.models[0].max_tokens,
            )
            customs_raw = data.get("custom_models")
            customs = dict(customs_raw) if isinstance(customs_raw, dict) else {}
            models_raw = data.get("models")
            for role in AgentRole:
                if role is AgentRole.SUBAGENT:
                    # No subagent copy: an empty slot = inherit the parent
                    # role's model (the slot's documented fallback), and
                    # pinning one here would freeze it against later
                    # changes of the coding model.
                    continue
                customs[role.value] = json.loads(entry.model_dump_json())
                # A catalog reference already in the slot stays active;
                # only an unpinned slot activates the migrated custom
                # model.
                existing = (
                    models_raw.get(role.value) if isinstance(models_raw, dict) else None
                )
                if _parse_ref(existing) is None:
                    _apply_project_slot(data, role, "custom")
            data["custom_models"] = customs
        _strip_flat_model_keys(path, data)
    if legacy_only:
        # The legacy root-level file moves into `.drcode/` wholesale (the
        # same transfer the old save path performed), so the root copy
        # can't shadow anything.
        try:
            _write_project_json(project_root, data)
            legacy.unlink()
        except OSError:
            pass
    return has_flat or legacy_only


def _strip_flat_model_keys(path: Path, data: dict[str, object]) -> None:
    """Remove the legacy flat model keys from a drcode.json (best-effort;
    all other keys are preserved)."""
    changed = False
    for key in _FLAT_MODEL_KEYS:
        if key in data:
            del data[key]
            changed = True
    if not changed:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(payload)
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
    except OSError:
        pass  # never fatal: the flat keys are simply ignored by resolve
