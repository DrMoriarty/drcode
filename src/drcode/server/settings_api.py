"""REST surface of the project settings (S1 of the settings/merge wave,
§5 of ``docs/serve-design.md``).

The HTTP counterpart of the project settings dialogs
(:mod:`drcode.tui.task_settings_dialog` — ProjectEnvironmentDialog,
AgentRuntimeDialog — plus the GitHub / notifications / voice dialogs of
:mod:`drcode.tui.actions_settings`): a read of the whole
:class:`~drcode.settings.ProjectSettings` and partial updates over the
SAME store (``<project>/.drcode/settings.json``) the TUI dialogs write.

====================================  ======================================
`GET /settings`                       the full ProjectSettings dump
                                      (``model_dump(mode="json")``), with
                                      the secret fields (`github_token`,
                                      `voice_api_key`) masked to ``***``
`PATCH /settings`                     a partial update: the body is a JSON
                                      object of ProjectSettings fields,
                                      merged over the live settings and
                                      validated as a WHOLE (so the
                                      field-level degrade-validators of
                                      :mod:`drcode.settings` apply), then
                                      applied IN PLACE to the live object
                                      and persisted through
                                      ``ProjectSettingsStore.save`` (the
                                      atomic tmp+``os.replace`` write)
`GET /settings/models`                the project MODEL settings (S2):
                                      the per-role slots of
                                      ``.drcode/drcode.json`` (all six
                                      roles, ``null`` = unset) + the
                                      stored custom models (``api_key``
                                      masked) + the per-role override
                                      fields of the live settings
`GET /statusbar`                      the one-row status-bar
                                      projection (tts / notifications /
                                      github + last_sync / mcp + the
                                      loopback address) — the boot
                                      seed; the live updates ride the
                                      ``settings_changed`` frames
`PUT /settings/models`                an apply of the same draft the
                                      project-model-settings dialog
                                      applies: custom models stored and
                                      activated, differing slots written,
                                      the role override maps re-derived
                                      (each map REPLACES its stored
                                      counterpart when present in the
                                      body; an absent key leaves the
                                      group untouched) — through
                                      :func:`drcode.providers.
                                      apply_project_model_settings`
`POST /settings/voice/check`          the audio-API availability probe
                                      over the DRAFT voice field values
                                      (the TUI voice dialog's Check, the
                                      ASR-probe half; the masked
                                      ``voice_api_key`` sentinel resolves
                                      to the stored key)
`POST /settings/voice/tts-test`       the test voicing: the check-passed
                                      confirmation phrase synthesized on
                                      the draft TTS model, base64 WAV
                                      back (the browser plays it)
====================================  ======================================

Secret round-trip: GET masks a NON-EMPTY secret to ``***`` (an empty
secret stays ``""`` so a client can tell "unset" from "hidden"); a PATCH
that carries the mask sentinel is IGNORED for that field — a client that
echoes the GET dump back must not clobber the secret it cannot see. Any
other value (including ``""``, i.e. a deliberate clear) is written.

The update mutates the LIVE ``ProjectSettings`` instance in place (the
``TaskEnvironment`` and the ``Notifier`` hold the same object — the
``copy_task_settings`` discipline of the TUI dialogs), then saves. Every
successful PATCH broadcasts a ``settings_changed`` WS frame with the
fresh masked dump, so a second web client follows the edits without
polling the read surface.

The goals & principles registry (S3) lives on its own sub-surface of
this module too (:func:`register_registry_routes`): ``GET|POST /goals``
+ ``PATCH /goals/{id}`` and ``GET /principles`` + ``PATCH
/{id}``. Unlike the settings half, no wiring is needed: the live
stores are the ``TaskManager``'s own (``manager.goals`` /
``manager.principles`` — the very instances the TUI and the research
agent read), so every handler reaches them through the context's
manager and a bare ``WebContext`` serves the surface as is.

``principles_mode`` and ``skills_enabled`` themselves are ordinary
ProjectSettings fields and are covered by the /settings PATCH above.

The project MODEL settings (S2) live on their own sub-surface,
``GET|PUT /settings/models`` (:func:`get_model_settings` /
:func:`put_model_settings`): the per-role model slots of
``.drcode/drcode.json`` (a named catalog reference / the ``"custom"``
slot / an empty slot — the tri-state of
``tui.project_model_settings_dialog``) plus the per-role override
fields of ``ProjectSettings`` (``role_max_tokens``,
``role_request_timeout``, ``role_reasoning_effort``,
``compaction_split_giant_prompt``). The PUT applies through the SAME
persistence function the TUI dialog applies through
(:func:`drcode.providers.apply_project_model_settings`), so both
frontends cannot drift.

The user-level PROVIDER CATALOG (``~/.config/drcode/models.json``) and
the per-role fallback chains live on their own sub-surface too (the
web counterpart of the TUI's ModelCatalogScreen / AgentChainsScreen):
``GET|PUT /settings/providers`` (the whole provider list, wholesale —
the same whole-catalog save the TUI screen performs through
:class:`drcode.providers.UserModelsStore`, chains untouched),
``POST /settings/providers/check`` (the connection probe over the
DRAFT field values — unsaved edits are checkable, exactly like the
TUI's Check connection button) and ``POST
/settings/providers/fetch-models`` (the ``/models`` auto-discovery;
the returned list is merged client-side, the merge semantics — fresh
ids appended, prices overwritten — are the client's job, the server
stays stateless), plus ``GET|PUT /settings/chains`` for the per-role
ordered fallback chains (≤ ``MAX_ROLE_DEFAULTS`` references per role,
the SUBAGENT pseudo-role excluded — it has no user-level chain).
Both stores ride the SAME ``UserModelsStore`` the TUI writes — one
file, one owner, no new store; the atomic tmp+``os.replace`` write and
the corrupt-file ``.bak`` degradation are inherited, not reimplemented.

Custom-model secrets: a GET masks a non-empty custom entry's
``api_key`` to ``SECRET_MASK`` (the same sentinel discipline as the
settings secrets above); a PUT carrying the sentinel for a custom
entry keeps the STORED key (an empty string is a deliberate clear).
The SAME discipline covers the catalog providers: a GET masks every
non-empty provider ``api_key``; a PUT (or a check/fetch body) carrying
the sentinel for a provider name keeps the STORED key — a client
echoing the GET dump back must not clobber the plaintext key it
cannot see. The keys live in the user-level file in PLAINTEXT (the
TUI's trust model, outside this server's scope) — the masking is the
transport's only: the web client must not become the way a keystored
page exfiltrates them.

Degradation, not failure: a server shell without the settings
infrastructure (tests over a bare ``WebContext``) refuses both endpoints
with 501 and never touches the store. Validation failures (unknown
fields, a value no validator accepts) are ValueErrors → 400, nothing is
written.
"""

from __future__ import annotations

import asyncio
import base64
from pathlib import Path
from typing import Any

from aiohttp import web
from pydantic import ValidationError

from ..github import GitHubSyncStateStore
from ..goals import Goal, GoalStore
from ..mcp.endpoint import LOOPBACK_HOST, load_endpoint
from ..models import GoalType, Principle, PrincipleStatus
from ..principles import PrincipleStore
from ..providers import (
    CHAIN_ROLES,
    MAX_ROLE_DEFAULTS,
    REASONING_EFFORT_LEVELS,
    REASONING_EFFORT_OFF,
    AgentRole,
    CustomModelEntry,
    ModelRef,
    Provider,
    UserModelsConfig,
    UserModelsStore,
    apply_project_model_settings,
    coerce_reasoning_effort,
    load_project_custom_models,
    load_project_model_slots,
)
from ..settings import GitPolicySetting, ProjectSettings, ProjectSettingsStore
from ..voice.config import (
    CHECK_PASSED_PHRASES,
    DEFAULT_TTS_VOICE,
    VoiceConfig,
    catalog_api_key_for_host,
    terminal_voice_language,
)
from .web import CTX_KEY, ShellUnavailable, WebContext, _json_body, _json_errors

__all__ = [
    "dump_model_settings",
    "get_chains",
    "get_goals",
    "get_model_settings",
    "get_principles",
    "get_providers",
    "get_settings",
    "get_statusbar",
    "mask_settings",
    "patch_goal",
    "patch_principle",
    "patch_settings",
    "post_goals",
    "post_providers_check",
    "post_providers_fetch_models",
    "post_voice_check",
    "post_voice_tts_test",
    "put_chains",
    "put_model_settings",
    "put_providers",
    "register_registry_routes",
    "register_settings_routes",
    "statusbar_payload",
]

#: The ProjectSettings fields that hold credentials. A GET masks them; a
#: PATCH carrying only the mask sentinel leaves them untouched.
SECRET_FIELDS: frozenset[str] = frozenset({"github_token", "voice_api_key"})
#: The mask sentinel returned by GET (and ignored by PATCH).
SECRET_MASK = "***"


def mask_settings(settings: ProjectSettings) -> dict[str, Any]:
    """The JSON dump of the settings with the secrets masked. A non-empty
    secret becomes ``***``; an empty one stays ``""`` (the client must be
    able to tell "unset" from "hidden")."""
    dump = settings.model_dump(mode="json")
    for field in SECRET_FIELDS:
        if dump.get(field):
            dump[field] = SECRET_MASK
    return dump


def apply_settings_patch(live: ProjectSettings, patch: dict[str, Any]) -> None:
    """Merge `patch` into the LIVE settings object in place (raising on
    a patch that no valid ProjectSettings could accept; nothing is
    written before the validation passes).

    The merge is whole-model: the live dump is taken as the base, the
    patch keys override it, and the result is validated as a complete
    ``ProjectSettings`` — the field-level degrade-validators of
    :mod:`drcode.settings` (junk → default, never a broken file) apply
    exactly as they do for a hand-edited settings.json. Unknown fields
    are refused (400) instead of silently ignored: a typo in a client
    must not look like a successful no-op.

    The validated values are assigned onto `live` field-by-field (never
    object replacement — the TaskEnvironment / Notifier hold this very
    instance); the nested ``git_policy`` sub-model and the mapping
    fields are copied fresh so the patch never aliases the live state.
    """
    unknown = sorted(set(patch) - set(ProjectSettings.model_fields))
    if unknown:
        raise ValueError(
            "unknown settings field(s): "
            + ", ".join(unknown)
            + f"; known fields are: {', '.join(ProjectSettings.model_fields)}"
        )
    merged = live.model_dump()
    merged.update(patch)
    try:
        validated = ProjectSettings.model_validate(merged)
    except ValidationError as e:
        # Pydantic's ValidationError IS a ValueError, but the message it
        # carries alone is cryptic — re-raise plain with the loci named.
        loci = "; ".join(
            ".".join(str(part) for part in err["loc"]) + ": " + err["msg"]
            for err in e.errors()
        )
        raise ValueError(f"invalid settings update: {loci}") from None
    for field in patch:
        new = getattr(validated, field)
        if isinstance(new, GitPolicySetting):
            # In-place like copy_task_settings: the sub-object may be
            # held elsewhere (the tester gate reads settings.git_policy).
            live.git_policy.tester = new.tester
            live.git_policy.research = new.research
        elif field == "skills_enabled":
            live.skills_enabled = {role: list(names) for role, names in new.items()}
        else:
            setattr(live, field, new)


def _require_settings_ctx(
    request: web.Request,
) -> tuple[WebContext, ProjectSettings, ProjectSettingsStore]:
    """The (context, live settings, store) triple, or a 501 refusal when
    the shell carries no settings infrastructure at all."""
    ctx: WebContext = request.app[CTX_KEY]
    if ctx.settings is None or ctx.settings_store is None:
        raise ShellUnavailable(
            "the project settings are not available in this server shell"
        )
    return ctx, ctx.settings, ctx.settings_store


@_json_errors
async def get_settings(request: web.Request) -> web.Response:
    """GET /settings — the full masked dump (the projection every
    settings dialog of the web client renders from)."""
    _ctx, live, _store = _require_settings_ctx(request)
    return web.json_response(mask_settings(live))


@_json_errors
async def patch_settings(request: web.Request) -> web.Response:
    """PATCH /settings — a partial update (see the module docstring for
    the merge / masking / broadcast contract)."""
    ctx, live, store = _require_settings_ctx(request)
    patch = await _json_body(request)
    # The mask sentinel is the GET round-trip marker, never a value the
    # user typed: drop it before the merge so the secret survives.
    patch = {k: v for k, v in patch.items() if v != SECRET_MASK}
    if not patch:
        # Nothing left to apply — still answer with the fresh dump so a
        # client round-trip stays uniform.
        return web.json_response(mask_settings(live))
    apply_settings_patch(live, patch)
    store.save(live)
    frame: dict[str, Any] = {"event": "settings_changed", "origin": ctx.origin}
    masked = mask_settings(live)
    if ctx.stream_hub is not None:
        # The payload rides along: a second web client re-renders its
        # dialogs without a follow-up GET. The status-bar projection
        # rides too — the one row of setting indicators re-renders on
        # the same frame.
        ctx.stream_hub.broadcast_frame(
            {**frame, "settings": masked, "statusbar": statusbar_payload(ctx)}
        )
    return web.json_response(masked)


# -- the status bar (one projection of the toggle-ish settings) -----------------------


def statusbar_payload(ctx: WebContext) -> dict[str, Any]:
    """The one-row projection the web client's status bar renders: the
    on/off state of the TTS announcements, the ntfy notifications, the
    GitHub sync (with the last successful sync time) and the embedded
    MCP server (with its loopback address when it is up).

    One LIGHT read, no polling: the projection rides every
    ``settings_changed`` broadcast (see :func:`patch_settings` /
    :func:`put_model_settings`), so a connected client re-renders the
    bar without a follow-up GET; :func:`get_statusbar` is the boot
    seed. Deliberately secret-free: the MCP bearer token NEVER leaves
    ``.drcode/mcp.json`` — only the ``host:port`` pair is published
    here (the same discipline the TUI follows).

    TTS is on when the audio endpoint is configured AND at least one
    TTS announcement is enabled (an api url alone announces nothing);
    the GitHub time comes from the sync-state sidecar
    (``.drcode/github_state.json``, a degraded/corrupt file reads as
    "never synced"); the MCP address only appears while the setting is
    on AND the descriptor file describes a live-looking endpoint (a
    stale descriptor is simply "on, address unknown").
    """
    live = ctx.settings
    assert live is not None  # the callers gate through _require_settings_ctx
    tts_on = bool(live.voice_api_url) and any(
        (
            live.voice_tts_completed,
            live.voice_tts_tester_failed,
            live.voice_tts_queue_empty,
            live.voice_tts_clarification,
        )
    )
    # The project root is where both sidecars live: the sync state the
    # TUI's periodic cycles stamp and the MCP descriptor the server
    # lifecycle writes on every (re)start.
    project_root = ctx.manager.storage.root
    endpoint = load_endpoint(project_root) if live.mcp_enabled else None
    last_sync = GitHubSyncStateStore(project_root).load().last_sync
    return {
        "tts": {"on": tts_on},
        "notifications": {"on": live.notifications_enabled},
        "github": {
            "on": live.github_enabled,
            "last_sync": last_sync.isoformat() if last_sync is not None else None,
        },
        "mcp": {
            "on": live.mcp_enabled,
            "addr": f"{LOOPBACK_HOST}:{endpoint.port}" if endpoint else None,
        },
    }


@_json_errors
async def get_statusbar(request: web.Request) -> web.Response:
    """GET /statusbar — the boot seed of the status-bar projection
    (the live updates ride the ``settings_changed`` frames, so the
    client never polls this)."""
    ctx, _live, _store = _require_settings_ctx(request)
    return web.json_response(statusbar_payload(ctx))


# -- the project model settings (S2: GET|PUT /settings/models) ------------------------

#: The body keys ``PUT /settings/models`` accepts; anything else is a 400
#: (the same typo-refusal discipline as the /settings PATCH above).
MODEL_SETTING_KEYS: frozenset[str] = frozenset(
    {
        "slots",
        "customs",
        "role_max_tokens",
        "role_request_timeout",
        "role_reasoning_effort",
        "split_giant_prompt",
    }
)


def _parse_role(value: Any) -> AgentRole:
    try:
        return AgentRole(str(value))
    except ValueError:
        allowed = ", ".join(role.value for role in AgentRole)
        raise ValueError(
            f"unknown agent role {value!r}; expected one of: {allowed}"
        ) from None


def _parse_slot(role: AgentRole, value: Any) -> ModelRef | str | None:
    """One ``slots[role]`` body value → the tri-state the apply function
    takes: a ModelRef (a ``{"provider", "model"}`` object or the flat
    ``"provider/model"`` string), the ``"custom"`` slot, or ``None``
    (clear the project override)."""
    if value is None:
        return None
    if value == "custom":
        return "custom"
    if isinstance(value, str):
        provider, sep, model = value.partition("/")
        if not sep or not provider or not model:
            raise ValueError(
                f"invalid model slot for {role.value}: {value!r} "
                '(expected "provider/model", "custom" or null)'
            )
        return ModelRef(provider=provider, model=model)
    if isinstance(value, dict):
        try:
            ref = ModelRef.model_validate(value)
        except ValidationError:
            ref = None
        if ref is None or not ref.provider or not ref.model:
            raise ValueError(
                f"invalid model slot for {role.value}: expected an object "
                'with non-empty "provider" and "model"'
            )
        return ref
    raise ValueError(
        f'invalid model slot for {role.value}: expected "provider/model", '
        '"custom" or null'
    )


def _parse_int_map(
    value: Any,
    what: str,
    *,
    roles: tuple[AgentRole, ...] = tuple(AgentRole),
) -> dict[AgentRole, int]:
    """A per-role positive-int override map of the body (``role_max_tokens``
    / ``role_request_timeout``): keys must be agent roles, values positive
    ints (bools refused — a JSON ``true`` is not a token count)."""
    if not isinstance(value, dict):
        raise ValueError(  # noqa: TRY004 - 400 transport mapping
            f"{what} must be an object keyed by agent role"
        )
    out: dict[AgentRole, int] = {}
    for raw_role, raw_value in value.items():
        role = _parse_role(raw_role)
        if role not in roles:
            raise ValueError(f"{what} accepts the {roles[0].value} role only")
        if (
            isinstance(raw_value, bool)
            or not isinstance(raw_value, int)
            or raw_value <= 0
        ):
            raise ValueError(f"{what}[{role.value}] must be a positive integer")
        out[role] = raw_value
    return out


def _parse_effort_map(value: Any) -> dict[AgentRole, str]:
    """The per-role reasoning-effort override map: the same value set the
    model catalog's effort editor offers (`REASONING_EFFORT_LEVELS` plus
    the "off" sentinel, "none" as a synonym — the tolerant
    ``coerce_reasoning_effort`` spelling); junk is a 400, not a silent
    degrade — a typo'd effort must not look like a successful no-op."""
    if not isinstance(value, dict):
        raise ValueError(  # noqa: TRY004 - 400 transport mapping
            "role_reasoning_effort must be an object keyed by agent role"
        )
    out: dict[AgentRole, str] = {}
    for raw_role, raw_value in value.items():
        role = _parse_role(raw_role)
        normalized = coerce_reasoning_effort(raw_value)
        if normalized is None:
            allowed = ", ".join(REASONING_EFFORT_LEVELS) + f", {REASONING_EFFORT_OFF}"
            raise ValueError(
                f"role_reasoning_effort[{role.value}] must be one of: {allowed}"
            )
        out[role] = normalized
    return out


def _parse_customs(project_root: Path, value: Any) -> dict[AgentRole, CustomModelEntry]:
    """The ``customs`` body map: full custom-model entries per role
    (validated like the setup dialog's result). The ``api_key`` mask
    sentinel keeps the STORED key — a client echoing the GET dump back
    must not clobber the key it cannot see (an empty string IS a
    deliberate clear)."""
    if not isinstance(value, dict):
        raise ValueError(  # noqa: TRY004 - 400 transport mapping
            "customs must be an object keyed by agent role"
        )
    stored = load_project_custom_models(project_root)
    out: dict[AgentRole, CustomModelEntry] = {}
    for raw_role, raw_entry in value.items():
        role = _parse_role(raw_role)
        if not isinstance(raw_entry, dict):
            raise ValueError(  # noqa: TRY004 - 400 transport mapping
                f"customs[{role.value}] must be a model-entry object"
            )
        try:
            entry = CustomModelEntry.model_validate(raw_entry)
        except ValidationError as e:
            loci = "; ".join(
                ".".join(str(part) for part in err["loc"]) + ": " + err["msg"]
                for err in e.errors()
            )
            raise ValueError(f"invalid custom model for {role.value}: {loci}") from None
        if entry.api_key == SECRET_MASK:
            existing = stored.get(role)
            entry = entry.model_copy(
                update={"api_key": existing.api_key if existing else ""}
            )
        out[role] = entry
    return out


def dump_model_settings(
    project_root: Path, settings: ProjectSettings
) -> dict[str, Any]:
    """The JSON projection ``GET /settings/models`` returns (and the PUT
    body round-trips through): every role's slot (``null`` = the user
    default), the stored custom models (``api_key`` masked) and the
    per-role override fields of the live settings."""
    slots = load_project_model_slots(project_root)
    customs = load_project_custom_models(project_root)
    slot_dump: dict[str, Any] = {}
    for role in AgentRole:
        slot = slots.get(role)
        if isinstance(slot, ModelRef):
            slot_dump[role.value] = {"provider": slot.provider, "model": slot.model}
        elif slot == "custom":
            slot_dump[role.value] = "custom"
        else:
            slot_dump[role.value] = None
    custom_dump: dict[str, Any] = {}
    for role, entry in customs.items():
        dump = entry.model_dump(mode="json")
        if dump.get("api_key"):
            dump["api_key"] = SECRET_MASK
        custom_dump[role.value] = dump
    return {
        "slots": slot_dump,
        "customs": custom_dump,
        "role_max_tokens": dict(settings.role_max_tokens),
        "role_request_timeout": dict(settings.role_request_timeout),
        "role_reasoning_effort": dict(settings.role_reasoning_effort),
        "split_giant_prompt": settings.compaction_split_giant_prompt,
    }


@_json_errors
async def get_model_settings(request: web.Request) -> web.Response:
    """GET /settings/models — the project model settings projection (the
    per-role slot / custom / override state the web client's model
    dialog renders from)."""
    _ctx, live, store = _require_settings_ctx(request)
    return web.json_response(dump_model_settings(store.project_root, live))


@_json_errors
async def put_model_settings(request: web.Request) -> web.Response:
    """PUT /settings/models — apply a project-model-settings draft (see
    the module docstring). The body keys are optional: a group absent
    from the body is left untouched, a group present REPLACES its stored
    counterpart wholesale (the re-derivation semantics of the TUI
    dialog's Apply, which always sends every role)."""
    ctx, live, store = _require_settings_ctx(request)
    body = await _json_body(request)
    unknown = sorted(set(body) - MODEL_SETTING_KEYS)
    if unknown:
        raise ValueError(
            "unknown model-setting field(s): "
            + ", ".join(unknown)
            + f"; known fields are: {', '.join(sorted(MODEL_SETTING_KEYS))}"
        )
    project_root = store.project_root
    slots: dict[AgentRole, ModelRef | str | None] | None = None
    if "slots" in body:
        raw_slots = body["slots"]
        if not isinstance(raw_slots, dict):
            raise ValueError("slots must be an object keyed by agent role")
        slots = {}
        for raw_role, raw_slot in raw_slots.items():
            role = _parse_role(raw_role)
            slots[role] = _parse_slot(role, raw_slot)
    customs = (
        _parse_customs(project_root, body["customs"]) if "customs" in body else None
    )
    tokens = (
        _parse_int_map(body["role_max_tokens"], "role_max_tokens")
        if "role_max_tokens" in body
        else None
    )
    timeouts = (
        _parse_int_map(
            body["role_request_timeout"],
            "role_request_timeout",
            roles=(AgentRole.COMPACTION,),
        )
        if "role_request_timeout" in body
        else None
    )
    efforts = (
        _parse_effort_map(body["role_reasoning_effort"])
        if "role_reasoning_effort" in body
        else None
    )
    split = body.get("split_giant_prompt")
    if split is not None and not isinstance(split, bool):
        raise ValueError("split_giant_prompt must be a boolean")
    apply_project_model_settings(
        project_root,
        live,
        store,
        slots=slots,
        customs=customs,
        role_max_tokens=tokens,
        role_request_timeout=timeouts,
        role_reasoning_effort=efforts,
        split_giant_prompt=split,
    )
    dumped = dump_model_settings(project_root, live)
    frame: dict[str, Any] = {"event": "settings_changed", "origin": ctx.origin}
    if ctx.stream_hub is not None:
        # The role override fields are ordinary ProjectSettings fields —
        # the frame carries the fresh masked settings dump (the S1 shape)
        # PLUS the models projection, so a second web client re-renders
        # both the settings and the model dialogs without a follow-up GET.
        ctx.stream_hub.broadcast_frame(
            {
                **frame,
                "settings": mask_settings(live),
                "models": dumped,
                "statusbar": statusbar_payload(ctx),
            }
        )
    return web.json_response(dumped)


# -- the user-level provider catalog (the webui models tab's catalog +
#    chains sections; the web counterpart of the TUI ModelCatalogScreen
#    and AgentChainsScreen) ---------------------------------------------


def _catalog() -> tuple[UserModelsStore, UserModelsConfig]:
    """The user-level store + its current content (the corrupt-file
    ``.bak`` degradation is the store's own — a broken models.json reads
    as an empty catalog plus ``last_warning``, never a 500)."""
    store = UserModelsStore()
    return store, store.load()


def _mask_provider(dump: dict[str, Any]) -> dict[str, Any]:
    """One provider's JSON dump with the plaintext key masked (a
    non-empty key becomes ``***``, an empty one stays ``""``)."""
    if dump.get("api_key"):
        dump["api_key"] = SECRET_MASK
    return dump


def dump_providers(
    catalog: UserModelsConfig, warning: str | None = None
) -> dict[str, Any]:
    """The JSON projection ``GET /settings/providers`` returns: the whole
    provider list (models included, keys masked) plus the store's load
    warning (a corrupt-file degradation must be visible, not silent)."""
    return {
        "providers": [
            _mask_provider(p.model_dump(mode="json")) for p in catalog.providers
        ],
        "warning": warning,
    }


def _resolve_body_key(
    raw_name: Any, raw_key: Any, stored_by_name: dict[str, Provider]
) -> str:
    """The api_key of a check / fetch / PUT body: the mask sentinel means
    "the STORED key of this provider" — the client echoes what the GET
    gave it and must not clobber the plaintext it cannot see. An unknown
    (or absent) name degrades to an empty key: a brand-new provider has
    nothing stored yet, and a garbage sentinel must not 500."""
    if raw_key != SECRET_MASK:
        return str(raw_key) if raw_key is not None else ""
    name = str(raw_name) if raw_name is not None else ""
    stored = stored_by_name.get(name)
    return stored.api_key if stored is not None else ""


def _parse_providers(value: Any, stored_by_name: dict[str, Provider]) -> list[Provider]:
    """The ``providers`` body list → validated Provider objects. Each
    entry goes through the SAME pydantic model the store persists (the
    name-slash / non-negative-parallel validators apply verbatim); a
    validation failure is phrased for the transport (400), nothing is
    written before the WHOLE list validates."""
    if not isinstance(value, list):
        raise ValueError(  # noqa: TRY004 - 400 transport mapping
            "providers must be a list of provider objects"
        )
    out: list[Provider] = []
    for i, raw in enumerate(value):
        if not isinstance(raw, dict):
            raise ValueError(  # noqa: TRY004 - 400 transport mapping
                f"providers[{i}] must be a provider object"
            )
        raw = dict(raw)
        raw["api_key"] = _resolve_body_key(
            raw.get("name"), raw.get("api_key"), stored_by_name
        )
        try:
            provider = Provider.model_validate(raw)
        except ValidationError as e:
            loci = "; ".join(
                ".".join(str(part) for part in err["loc"]) + ": " + err["msg"]
                for err in e.errors()
            )
            raise ValueError(
                f"invalid provider {i} ({raw.get('name')!r}): {loci}"
            ) from None
        if not provider.name.strip() or not provider.base_url.strip():
            raise ValueError("provider name and base_url must not be empty")
        out.append(provider)
    names = [p.name for p in out]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise ValueError("duplicate provider name(s): " + ", ".join(duplicates))
    return out


@_json_errors
async def get_providers(request: web.Request) -> web.Response:
    """GET /settings/providers — the masked catalog dump (the webui
    catalog section renders from it); the store's load warning (a
    corrupt-file degradation) rides along so the client can surface it."""
    store, catalog = _catalog()
    return web.json_response(dump_providers(catalog, warning=store.last_warning))


@_json_errors
async def put_providers(request: web.Request) -> web.Response:
    """PUT /settings/providers — a WHOLESALE replacement of the provider
    list (the TUI catalog screen's save: the user edits the whole file,
    the chains ride along untouched). The body is ``{"providers":
    [...]}``; every provider validates as the store's own ``Provider``
    model, names must be unique, the mask sentinel keeps the stored key
    of the same-named provider. The save is the store's atomic
    tmp+``os.replace`` write with the previous version backed up to
    ``.json.bak``."""
    store, catalog = _catalog()
    body = await _json_body(request)
    unknown = sorted(set(body) - {"providers"})
    if unknown:
        raise ValueError(
            "unknown provider field(s): "
            + ", ".join(unknown)
            + "; known fields are: providers"
        )
    stored_by_name = {p.name: p for p in catalog.providers}
    providers = _parse_providers(body.get("providers"), stored_by_name)
    # The chains are NOT editable here (PUT /settings/chains owns them):
    # the stored defaults survive the wholesale provider replacement.
    updated = catalog.model_copy(update={"providers": providers})
    store.save(updated)
    dumped = dump_providers(updated)
    ctx: WebContext = request.app[CTX_KEY]
    _broadcast_changed(ctx, "providers_changed", {"providers": dumped["providers"]})
    return web.json_response(dumped)


@_json_errors
async def post_providers_check(request: web.Request) -> web.Response:
    """POST /settings/providers/check — the connection probe over the
    DRAFT field values (the web counterpart of the TUI's Check
    connection button: unsaved edits are checkable). Body: ``base_url``
    (required), optional ``name`` / ``api_key`` (the sentinel resolves
    to the stored key) / ``health_check_url`` / ``model``. With a model
    id the probe runs :func:`drcode.agent_model.probe_model` (the
    endpoint ladder + the generation-ping fallback); without one it
    falls back to a :func:`drcode.agent_model.fetch_models` reachability
    check (the TUI's "no models yet" branch). A failed check is a
    RESULT (``ok: false`` + detail, HTTP 200), not an error."""
    from ..agent_model import ModelFetchError, fetch_models, probe_model

    body = await _json_body(request)
    base_url = str(body.get("base_url") or "").strip()
    if not base_url:
        raise ValueError("base_url is required (a non-empty string)")
    _store, catalog = _catalog()
    stored_by_name = {p.name: p for p in catalog.providers}
    api_key = _resolve_body_key(body.get("name"), body.get("api_key"), stored_by_name)
    health = str(body.get("health_check_url") or "").strip()
    model = str(body.get("model") or "").strip()
    if model:
        ok, detail, checked = await probe_model(
            model, base_url, api_key, health_check_url=health
        )
        return web.json_response(
            {"ok": ok, "detail": detail, "checked_url": checked, "models": None}
        )
    try:
        entries = await fetch_models(base_url, api_key)
    except ModelFetchError as e:
        return web.json_response(
            {"ok": False, "detail": str(e), "checked_url": "", "models": None}
        )
    return web.json_response(
        {
            "ok": True,
            "detail": "",
            "checked_url": "",
            "models": len(entries),
        }
    )


@_json_errors
async def post_providers_fetch_models(request: web.Request) -> web.Response:
    """POST /settings/providers/fetch-models — the ``/models``
    auto-discovery over the DRAFT field values (the web counterpart of
    the TUI's Fetch models button). Body: ``base_url`` (required),
    optional ``name`` / ``api_key`` (the sentinel resolves to the
    stored key). Returns the discovered ``ModelEntry`` list; the client
    merges it into its draft (fresh ids appended, hand edits and prices
    preserved — the TUI merge semantics live client-side here, the
    server stays stateless). A failed discovery is a 400 with the
    fetcher's detail (nothing was changed)."""
    from ..agent_model import ModelFetchError, fetch_models

    body = await _json_body(request)
    base_url = str(body.get("base_url") or "").strip()
    if not base_url:
        raise ValueError("base_url is required (a non-empty string)")
    _store, catalog = _catalog()
    stored_by_name = {p.name: p for p in catalog.providers}
    api_key = _resolve_body_key(body.get("name"), body.get("api_key"), stored_by_name)
    try:
        entries = await fetch_models(base_url, api_key)
    except ModelFetchError as e:
        raise ValueError(f"fetch failed: {e}") from None
    return web.json_response(
        {"models": [entry.model_dump(mode="json") for entry in entries]}
    )


def dump_chains(catalog: UserModelsConfig) -> dict[str, Any]:
    """The JSON projection ``GET /settings/chains`` returns: every
    chain-editable role's ordered reference list (empty = unset) plus
    the per-role length cap."""
    return {
        "chains": {
            role.value: [str(ref) for ref in catalog.role_refs(role)]
            for role in CHAIN_ROLES
        },
        "max": MAX_ROLE_DEFAULTS,
    }


@_json_errors
async def get_chains(request: web.Request) -> web.Response:
    """GET /settings/chains — the per-role ordered fallback chains (the
    webui chains section renders from it)."""
    _store, catalog = _catalog()
    return web.json_response(dump_chains(catalog))


@_json_errors
async def put_chains(request: web.Request) -> web.Response:
    """PUT /settings/chains — a per-role update of the ordered fallback
    chains (the web counterpart of the AgentChainsScreen save). Body:
    ``{"chains": {role: [refs...]}}`` — every role PRESENT in the map
    replaces its stored chain (an empty list = clear the chain, absence
    = untouched), every reference is a ``"provider/model"`` string (or a
    ``{"provider", "model"}`` object). A chain longer than
    ``MAX_ROLE_DEFAULTS`` is a 400 — the TUI refuses a full chain, so
    must the API; references to providers missing from the catalog are
    accepted (the resolution degrades and project files stay portable
    between machines, the same policy the loader applies)."""
    store, catalog = _catalog()
    body = await _json_body(request)
    unknown = sorted(set(body) - {"chains"})
    if unknown:
        raise ValueError(
            "unknown chain field(s): "
            + ", ".join(unknown)
            + "; known fields are: chains"
        )
    raw_chains = body.get("chains")
    if not isinstance(raw_chains, dict):
        raise ValueError(  # noqa: TRY004 - 400 transport mapping
            "chains must be an object keyed by agent role"
        )
    updates: dict[AgentRole, list[ModelRef]] = {}
    for raw_role, raw_refs in raw_chains.items():
        try:
            role = AgentRole(str(raw_role))
        except ValueError:
            allowed = ", ".join(role.value for role in CHAIN_ROLES)
            raise ValueError(
                f"unknown agent role {raw_role!r}; the chains are edited for: {allowed}"
            ) from None
        if role not in CHAIN_ROLES:
            raise ValueError(
                f"the {role.value} role has no user-level chain "
                "(it inherits the parent run's model)"
            )
        if not isinstance(raw_refs, list):
            raise ValueError(  # noqa: TRY004 - 400 transport mapping
                f"chains[{role.value}] must be a list of references"
            )
        if len(raw_refs) > MAX_ROLE_DEFAULTS:
            raise ValueError(
                f"chains[{role.value}] is full: at most {MAX_ROLE_DEFAULTS} "
                "models per role (the primary + the fallbacks)"
            )
        refs: list[ModelRef] = []
        for i, raw_ref in enumerate(raw_refs):
            if isinstance(raw_ref, (str, dict)):
                ref = _parse_slot(role, raw_ref)
            else:
                ref = None
            if not isinstance(ref, ModelRef):
                raise ValueError(  # noqa: TRY004 - 400 transport mapping
                    f'chains[{role.value}][{i}] must be a "provider/model" reference'
                )
            if ref not in refs:
                refs.append(ref)
        updates[role] = refs
    defaults = dict(catalog.defaults)
    for role, refs in updates.items():
        if refs:
            defaults[role] = refs
        else:
            defaults.pop(role, None)
    updated = catalog.model_copy(update={"defaults": defaults})
    store.save(updated)
    dumped = dump_chains(updated)
    ctx: WebContext = request.app[CTX_KEY]
    _broadcast_changed(
        ctx,
        "chains_changed",
        {"chains": dumped["chains"], "max": dumped["max"]},
    )
    return web.json_response(dumped)


# -- the voice check surface (the TUI voice dialog's Check, web form) -----------------

#: The body keys both voice check routes accept (the DRAFT field values
#: of the webui voice section — unsaved edits are checkable, exactly like
#: the TUI dialog's Check button and the provider catalog's check).
VOICE_CHECK_KEYS: frozenset[str] = frozenset(
    {"api_url", "api_key", "asr_model", "tts_model", "tts_voice", "language"}
)


def _voice_client(config: VoiceConfig) -> Any:
    """The audio-API client for the check routes. A test seam (the
    network-mock discipline: the suite monkeypatches this factory to
    hand back a :class:`VoiceClient` over an ``httpx.MockTransport`` —
    the routes never open a real connection in tests)."""
    from ..voice.client import VoiceClient

    return VoiceClient(config)


def _draft_voice_config(ctx: WebContext, body: dict[str, Any]) -> VoiceConfig:
    """The DRAFT voice config from a check body. The masked sentinel
    resolves to the STORED ``voice_api_key`` (the GET round-trip
    discipline — a client echoing the masked dump back must not send the
    sentinel as a literal); an EMPTY key falls back to the user-catalog
    host match (the same resolution the announcements run through,
    :func:`drcode.voice.config.resolve_api_key`)."""
    api_url = str(body.get("api_url") or "").strip()
    if not api_url:
        raise ValueError("api_url is required (a non-empty string)")
    api_key = str(body.get("api_key") or "").strip()
    if api_key == SECRET_MASK and ctx.settings is not None:
        api_key = ctx.settings.voice_api_key.strip()
    if not api_key:
        api_key = catalog_api_key_for_host(api_url)
    return VoiceConfig(
        base_url=api_url,
        api_key=api_key,
        asr_model=str(body.get("asr_model") or "").strip(),
        tts_model=str(body.get("tts_model") or "").strip(),
        tts_voice=str(body.get("tts_voice") or "").strip() or DEFAULT_TTS_VOICE,
    )


@_json_errors
async def post_voice_check(request: web.Request) -> web.Response:
    """POST /settings/voice/check — the availability probe over the DRAFT
    field values (the web counterpart of the TUI voice dialog's Check
    button, its ASR-probe half): a ``GET /models`` on the draft base URL
    with the resolved key. A failed probe is a RESULT (``ok: false`` +
    detail, HTTP 200), not an error — the same shape
    :func:`post_providers_check` answers with."""
    ctx, _live, _store = _require_settings_ctx(request)
    body = await _json_body(request)
    config = _draft_voice_config(ctx, body)

    def _probe() -> tuple[bool, str]:
        try:
            return True, str(_voice_client(config).check())
        except Exception as e:  # noqa: BLE001 - the probe reports, never raises
            return False, str(e)

    ok, detail = await asyncio.to_thread(_probe)
    return web.json_response({"ok": ok, "detail": detail})


@_json_errors
async def post_voice_tts_test(request: web.Request) -> web.Response:
    """POST /settings/voice/tts-test — the test-voicing half of the check
    button: the check-passed confirmation phrase
    (:data:`~drcode.voice.config.CHECK_PASSED_PHRASES`, in the body's
    ``language`` — "" = the terminal-derived default) is synthesized on
    the DRAFT TTS model and returned as base64 WAV inside the JSON. The
    server has no speakers — playing the sample is the browser's job (an
    ``Audio`` element over the data URL). A synthesis failure is a RESULT
    (``ok: false`` + detail, HTTP 200); a body without a TTS model is a
    400."""
    ctx, _live, _store = _require_settings_ctx(request)
    body = await _json_body(request)
    config = _draft_voice_config(ctx, body)
    if not config.tts_model:
        raise ValueError("tts_model is required for the test voicing")
    language = str(body.get("language") or "").strip().lower()
    phrase = CHECK_PASSED_PHRASES.get(
        language, CHECK_PASSED_PHRASES[terminal_voice_language()]
    )

    def _synth() -> bytes:
        return _voice_client(config).speech(phrase)

    try:
        wav = await asyncio.to_thread(_synth)
    except Exception as e:  # noqa: BLE001 - a failed voicing never masks
        # the probe result: the client shows it in the status line
        return web.json_response(
            {"ok": False, "detail": str(e), "phrase": phrase, "audio": None}
        )
    return web.json_response(
        {
            "ok": True,
            "detail": "",
            "phrase": phrase,
            "audio": base64.b64encode(wav).decode("ascii"),
        }
    )


def register_settings_routes(app: web.Application) -> None:
    """The /settings surface. Called from ``web.make_app`` (lazy import
    there keeps the settings_api → web import cycle away)."""
    app.router.add_get("/settings", get_settings)
    app.router.add_patch("/settings", patch_settings)
    # The project-model-settings surface (S2) — the same store family,
    # the drcode.json slots + the per-role override fields.
    app.router.add_get("/settings/models", get_model_settings)
    app.router.add_put("/settings/models", put_model_settings)
    # The user-level provider catalog + fallback chains (the webui
    # models tab's second and third sections): the UserModelsStore
    # needs no wiring (it resolves the user config dir dynamically, so
    # every shell serves it as is).
    app.router.add_get("/settings/providers", get_providers)
    app.router.add_put("/settings/providers", put_providers)
    app.router.add_post("/settings/providers/check", post_providers_check)
    app.router.add_post("/settings/providers/fetch-models", post_providers_fetch_models)
    app.router.add_get("/settings/chains", get_chains)
    app.router.add_put("/settings/chains", put_chains)
    # The voice check surface (the TUI voice dialog's Check button, the
    # webui github/notify tab's voice section): the availability probe
    # + the test voicing over the DRAFT values.
    app.router.add_post("/settings/voice/check", post_voice_check)
    app.router.add_post("/settings/voice/tts-test", post_voice_tts_test)
    # The status-bar projection: one light read, the boot seed of the
    # row of setting indicators (the live updates ride the
    # settings_changed frames above).
    app.router.add_get("/statusbar", get_statusbar)


# -- the goals & principles registry (S3: /goals, /principles) ------------------------

#: The body keys ``POST /goals`` accepts; anything else is a 400 (the
#: same typo-refusal discipline as the /settings PATCH).
GOAL_CREATE_KEYS: frozenset[str] = frozenset(
    {"title", "description", "notes", "type", "parent_id"}
)
#: The body keys ``PATCH /goals/{id}`` accepts. Deletion is deliberately
#: absent — a goal is never deleted, only archived (the GoalScreen's A).
GOAL_PATCH_KEYS: frozenset[str] = frozenset(
    {"title", "description", "notes", "type", "status", "parent_id", "move"}
)
#: The body keys ``PATCH /principles/{id}`` accepts — content only plus
#: the lifecycle status; creation stays with the agent/TUI (a status is
#: a user decision transcribed verbatim, never a web form).
PRINCIPLE_PATCH_KEYS: frozenset[str] = frozenset({"title", "body", "status"})


def _broadcast_changed(ctx: WebContext, event: str, payload: dict[str, Any]) -> None:
    """The WS change frame of the registry surface — the
    ``settings_changed`` precedent: the fresh projection rides along so
    a second web client re-renders without a follow-up GET. A shell
    without a hub (tests over a bare context) skips silently."""
    if ctx.stream_hub is not None:
        ctx.stream_hub.broadcast_frame(
            {"event": event, "origin": ctx.origin, **payload}
        )


def _require_goal(store: GoalStore, goal_id: str) -> Goal:
    """The goal by id, with a KeyError message phrased for the transport
    (``_json_errors`` maps KeyError → 404 and passes an already-phrased
    message through verbatim)."""
    try:
        return store.get(goal_id)
    except KeyError:
        raise KeyError(f"unknown goal id {goal_id!r}") from None


def _require_principle(store: PrincipleStore, principle_id: str) -> Principle:
    try:
        return store.get(principle_id)
    except KeyError:
        raise KeyError(f"unknown principle id {principle_id!r}") from None


def _require_str(body: dict[str, Any], key: str, *, required: bool = False) -> str:
    """An optional (or required) plain-string body field."""
    if key not in body:
        if required:
            raise ValueError(f"{key} is required (a non-empty string)")
        return ""
    value = body[key]
    if not isinstance(value, str):
        raise ValueError(f"{key} must be a string")  # noqa: TRY004 - 400 transport mapping
    return value


def _parse_goal_type(value: Any) -> GoalType:
    """The ``type`` body value → GoalType, case-insensitively (the same
    matching GoalStore._validated_enum applies on the update path)."""
    if isinstance(value, GoalType):
        return value
    if isinstance(value, str):
        try:
            return GoalType(value.strip().lower())
        except ValueError:
            pass
    allowed = ", ".join(member.value for member in GoalType)
    raise ValueError(f"unknown goal type {value!r}; expected one of: {allowed}")


def _parse_principle_status(value: Any) -> PrincipleStatus:
    """The ``status`` body value → PrincipleStatus, case-insensitively.
    The whole four-value lifecycle is accepted — the statuses ARE the
    lifecycle (proposed/accepted/under_review/deprecated); a web client
    moves a principle only between them, there is nothing outside."""
    if isinstance(value, PrincipleStatus):
        return value
    if isinstance(value, str):
        try:
            return PrincipleStatus(value.strip().lower())
        except ValueError:
            pass
    allowed = ", ".join(member.value for member in PrincipleStatus)
    raise ValueError(f"unknown principle status {value!r}; expected one of: {allowed}")


def _principle_dump(principle: Principle) -> dict[str, Any]:
    return principle.model_dump(mode="json")


def _goal_dump(goal: Goal) -> dict[str, Any]:
    """One goal's flat JSON projection (the create/edit answer)."""
    return goal.model_dump(mode="json")


def goals_tree(store: GoalStore) -> list[dict[str, Any]]:
    """The goals registry as the display tree the GoalScreen renders
    (``top_level()`` + recursive ``display_children()``, display order
    everywhere, every status included — the client filters). Each node
    carries its ``children`` nested; a defensively-visited set keeps a
    hand-crafted parent_id cycle from looping the walk (the same guard
    GoalStore.flattened carries)."""
    seen: set[str] = set()

    def dump_with_children(goal: Goal) -> dict[str, Any]:
        seen.add(goal.id)
        dump = _goal_dump(goal)
        dump["children"] = [
            dump_with_children(child)
            for child in store.display_children(goal.id)
            if child.id not in seen
        ]
        return dump

    return [dump_with_children(goal) for goal in store.top_level()]


@_json_errors
async def get_goals(request: web.Request) -> web.Response:
    """GET /goals — the display tree of the whole registry (every
    status; deprecated-free principles are the /principles concern)."""
    ctx: WebContext = request.app[CTX_KEY]
    return web.json_response({"goals": goals_tree(ctx.manager.goals)})


@_json_errors
async def post_goals(request: web.Request) -> web.Response:
    """POST /goals — the web analog of ``create_goal_from_capture``
    (tui/actions_goals.py): title (+ optional description/notes/type/
    parent) → ``GoalStore.create``, the type applied right after so a
    captured item starts its lifecycle exactly like a TUI capture. The
    type is validated BEFORE the create so a bad value cannot leave a
    half-created goal behind. 201 with the flat goal dump."""
    ctx: WebContext = request.app[CTX_KEY]
    body = await _json_body(request)
    unknown = sorted(set(body) - GOAL_CREATE_KEYS)
    if unknown:
        raise ValueError(
            "unknown goal field(s): "
            + ", ".join(unknown)
            + f"; known fields are: {', '.join(sorted(GOAL_CREATE_KEYS))}"
        )
    title = _require_str(body, "title", required=True)
    if not title.strip():
        # The store would tolerate a blank title ("Untitled goal"); the
        # capture surface refuses it, exactly like POST /tasks refuses
        # an empty text — a blank form submit is a client mistake, not
        # an untitled roadmap item.
        raise ValueError("goal title is required (a non-empty string)")
    description = _require_str(body, "description")
    notes = _require_str(body, "notes")
    goal_type = _parse_goal_type(body["type"]) if "type" in body else None
    parent_id = body.get("parent_id")
    if parent_id is not None and not isinstance(parent_id, str):
        raise ValueError("parent_id must be a goal id string or null")
    store = ctx.manager.goals
    goal = store.create(
        title, description=description, notes=notes, parent_id=parent_id
    )
    if goal_type is not None:
        store.update(goal.id, type=goal_type)
        goal = store.get(goal.id)
    _broadcast_changed(ctx, "goals_changed", {"goals": goals_tree(store)})
    return web.json_response(_goal_dump(goal), status=201)


@_json_errors
async def patch_goal(request: web.Request) -> web.Response:
    """PATCH /goals/{id} — the edit surface (no delete: archiving IS the
    way out, the GoalScreen's A). Body groups: the plain fields
    (title/description/notes/type/status) go through ``GoalStore.update``
    (its enum/acyclicity validation → 400 on junk), an explicit
    ``parent_id`` is a reparent (``GoalStore.reparent`` — the goal lands
    at the end of the new sibling group, ``null`` = top-level),
    ``"move": "up"|"down"`` is the Ctrl+Up/Down nudge
    (``GoalStore.move``). ``move`` and ``parent_id`` are mutually
    exclusive — one edit, one intent."""
    ctx: WebContext = request.app[CTX_KEY]
    goal_id = request.match_info["goal_id"]
    store = ctx.manager.goals
    goal = _require_goal(store, goal_id)
    body = await _json_body(request)
    unknown = sorted(set(body) - GOAL_PATCH_KEYS)
    if unknown:
        raise ValueError(
            "unknown goal field(s): "
            + ", ".join(unknown)
            + f"; known fields are: {', '.join(sorted(GOAL_PATCH_KEYS))}"
        )
    if "move" in body and "parent_id" in body:
        raise ValueError(
            "move and parent_id are mutually exclusive — "
            "reparent with parent_id, reorder siblings with move"
        )
    move = body.get("move")
    if move is not None and move not in ("up", "down"):
        raise ValueError('move must be "up" or "down"')
    parent_id = body.get("parent_id")
    if parent_id is not None and not isinstance(parent_id, str):
        raise ValueError("parent_id must be a goal id string or null")
    changed = False
    plain = {
        key: body[key]
        for key in ("title", "description", "notes", "type", "status")
        if key in body
    }
    if plain:
        store.update(goal_id, **plain)
        changed = True
    if "parent_id" in body:
        store.reparent(goal_id, parent_id)
        changed = True
    if move is not None:
        store.move(goal_id, up=move == "up")
        changed = True
    if changed:
        _broadcast_changed(ctx, "goals_changed", {"goals": goals_tree(store)})
        goal = store.get(goal_id)
    return web.json_response(_goal_dump(goal))


@_json_errors
async def get_principles(request: web.Request) -> web.Response:
    """GET /principles — the registry listing in creation order. Unlike
    the agent-facing ``PrincipleStore.listing`` default (rules in force
    only) the MANAGEMENT surface includes the deprecated ones by
    default — a web client must be able to see a retired principle to
    restore it; ``?include_deprecated=false`` narrows to the rules in
    force."""
    ctx: WebContext = request.app[CTX_KEY]
    include_deprecated = request.query.get(
        "include_deprecated", ""
    ).strip().lower() not in ("false", "0", "no")
    listing = ctx.manager.principles.listing(include_deprecated=include_deprecated)
    return web.json_response({"principles": [_principle_dump(p) for p in listing]})


@_json_errors
async def patch_principle(request: web.Request) -> web.Response:
    """PATCH /principles/{id} — the content edit (title/body through
    ``PrincipleStore.update``) plus the lifecycle status move (through
    ``update_status`` — the volatile sidecar path, the tracked file
    stays untouched). There is deliberately NO delete and NO create
    here: retiring is the deprecated status, creation is a user
    decision transcribed by the agent/TUI."""
    ctx: WebContext = request.app[CTX_KEY]
    principle_id = request.match_info["principle_id"]
    store = ctx.manager.principles
    principle = _require_principle(store, principle_id)
    body = await _json_body(request)
    unknown = sorted(set(body) - PRINCIPLE_PATCH_KEYS)
    if unknown:
        raise ValueError(
            "unknown principle field(s): "
            + ", ".join(unknown)
            + f"; known fields are: {', '.join(sorted(PRINCIPLE_PATCH_KEYS))}"
        )
    content = {key: body[key] for key in ("title", "body") if key in body}
    status = _parse_principle_status(body["status"]) if "status" in body else None
    if content:
        store.update(principle_id, **content)
    if status is not None:
        store.update_status(principle_id, status)
    if content or status is not None:
        _broadcast_changed(
            ctx,
            "principles_changed",
            {
                "principles": [
                    _principle_dump(p) for p in store.listing(include_deprecated=True)
                ]
            },
        )
        principle = store.get(principle_id)
    return web.json_response(_principle_dump(principle))


def register_registry_routes(app: web.Application) -> None:
    """The /goals + /principles surface (S3). Called from
    ``web.make_app`` next to :func:`register_settings_routes`."""
    app.router.add_get("/goals", get_goals)
    app.router.add_post("/goals", post_goals)
    app.router.add_patch("/goals/{goal_id}", patch_goal)
    app.router.add_get("/principles", get_principles)
    app.router.add_patch("/principles/{principle_id}", patch_principle)
