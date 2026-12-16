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

Fields out of scope here (S2/S3): the project MODEL settings (the
``models[role]`` catalog of ``.drcode/drcode.json``), the goals and the
architecture-principles registry — the REST surface of those lands with
their own tasks; ``principles_mode`` and ``skills_enabled`` themselves
are ordinary ProjectSettings fields and are covered here.

Degradation, not failure: a server shell without the settings
infrastructure (tests over a bare ``WebContext``) refuses both endpoints
with 501 and never touches the store. Validation failures (unknown
fields, a value no validator accepts) are ValueErrors → 400, nothing is
written.
"""

from __future__ import annotations

from typing import Any

from aiohttp import web
from pydantic import ValidationError

from ..settings import GitPolicySetting, ProjectSettings, ProjectSettingsStore
from .web import CTX_KEY, ShellUnavailable, WebContext, _json_body, _json_errors

__all__ = [
    "get_settings",
    "mask_settings",
    "patch_settings",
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


def register_settings_routes(app: web.Application) -> None:
    """The /settings surface. Called from ``web.make_app`` (lazy import
    there keeps the settings_api → web import cycle away)."""
    app.router.add_get("/settings", get_settings)
    app.router.add_patch("/settings", patch_settings)
