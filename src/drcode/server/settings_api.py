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

Fields out of scope here (S2/S3): the goals and the architecture-
principles registry — the REST surface of those lands with their own
tasks; ``principles_mode`` and ``skills_enabled`` themselves are
ordinary ProjectSettings fields and are covered here.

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
frontends cannot drift. Deliberately out of the models surface: the
user-level catalog (``~/.config/drcode/models.json`` — plaintext api
keys, outside this server's trust model), the agent chains and any
provider connection test (network calls with keys — TUI-only).

Custom-model secrets: a GET masks a non-empty custom entry's
``api_key`` to ``SECRET_MASK`` (the same sentinel discipline as the
settings secrets above); a PUT carrying the sentinel for a custom
entry keeps the STORED key (an empty string is a deliberate clear).

Degradation, not failure: a server shell without the settings
infrastructure (tests over a bare ``WebContext``) refuses both endpoints
with 501 and never touches the store. Validation failures (unknown
fields, a value no validator accepts) are ValueErrors → 400, nothing is
written.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from aiohttp import web
from pydantic import ValidationError

from ..providers import (
    REASONING_EFFORT_LEVELS,
    REASONING_EFFORT_OFF,
    AgentRole,
    CustomModelEntry,
    ModelRef,
    apply_project_model_settings,
    coerce_reasoning_effort,
    load_project_custom_models,
    load_project_model_slots,
)
from ..settings import GitPolicySetting, ProjectSettings, ProjectSettingsStore
from .web import CTX_KEY, ShellUnavailable, WebContext, _json_body, _json_errors

__all__ = [
    "dump_model_settings",
    "get_model_settings",
    "get_settings",
    "mask_settings",
    "patch_settings",
    "put_model_settings",
    "register_settings_routes",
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
        # dialogs without a follow-up GET.
        ctx.stream_hub.broadcast_frame({**frame, "settings": masked})
    return web.json_response(masked)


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
            {**frame, "settings": mask_settings(live), "models": dumped}
        )
    return web.json_response(dumped)


def register_settings_routes(app: web.Application) -> None:
    """The /settings surface. Called from ``web.make_app`` (lazy import
    there keeps the settings_api → web import cycle away)."""
    app.router.add_get("/settings", get_settings)
    app.router.add_patch("/settings", patch_settings)
    # The project-model-settings surface (S2) — the same store family,
    # the drcode.json slots + the per-role override fields.
    app.router.add_get("/settings/models", get_model_settings)
    app.router.add_put("/settings/models", put_model_settings)
