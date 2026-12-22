"""User-level model catalog and per-role resolution (drcode.providers)."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

import drcode.config as config_module
from drcode.agent_model import ModelFetchError, fetch_models
from drcode.config import Config
from drcode.providers import (
    AgentRole,
    CustomModelEntry,
    ModelEntry,
    ModelRef,
    Provider,
    UserModelsConfig,
    UserModelsStore,
    _parse_ref,
    load_project_custom_models,
    load_project_model_refs,
    load_project_model_slots,
    load_seeded_catalog,
    migrate_project_config,
    migrate_user_config,
    project_has_model_selection,
    resolve,
    resolve_effective,
    resolve_model_key,
    set_project_custom_active,
    set_project_custom_model,
    set_project_model,
)


def make_config(project_root: Path, **data: object) -> Config:
    return Config(project_root=project_root, **data)


def write_user_catalog(cfg: UserModelsConfig, user_config_dir: Path) -> None:
    UserModelsStore().save(cfg)


@pytest.fixture
def catalog(user_config_dir: Path) -> UserModelsConfig:
    cfg = UserModelsConfig(
        providers=[
            Provider(
                name="local-swap",
                base_url="http://localhost:8080/v1",
                api_key="key-1",
                health_check_url="http://localhost:8080/v1/models",
                models=[
                    ModelEntry(
                        id="qwen3-coder-30b",
                        max_context_tokens=131072,
                        max_tokens=4096,
                    ),
                    ModelEntry(id="small"),
                ],
            ),
            Provider(name="cloud", base_url="https://api.example.com/v1"),
        ]
    )
    write_user_catalog(cfg, user_config_dir)
    return cfg


# -- provider extra_body ------------------------------------------------------


def test_provider_extra_body_roundtrip(user_config_dir: Path) -> None:
    """`Provider.extra_body` survives a catalog save/load, and a provider
    without the field serializes the visible default `{}` — so re-saving
    the catalog through the UI never loses the hand-entered value and the
    structure stays visible for hand editing."""
    cfg = UserModelsConfig(
        providers=[
            Provider(
                name="local-swap",
                base_url="http://localhost:8080/v1",
                extra_body={"cache_prompt": True},
            ),
            Provider(name="cloud", base_url="https://api.example.com/v1"),
        ]
    )
    write_user_catalog(cfg, user_config_dir)

    raw = json.loads((user_config_dir / "models.json").read_text())
    by_name = {p["name"]: p for p in raw["providers"]}
    assert by_name["local-swap"]["extra_body"] == {"cache_prompt": True}
    assert by_name["cloud"]["extra_body"] == {}

    loaded = UserModelsStore().load()
    assert loaded.providers[0].extra_body == {"cache_prompt": True}
    assert loaded.providers[1].extra_body == {}


def test_provider_extra_body_must_be_an_object() -> None:
    with pytest.raises(ValidationError):
        Provider(name="p", base_url="http://x/v1", extra_body=[1, 2])  # type: ignore[arg-type]


def test_resolve_carries_provider_extra_body(
    project_root: Path, user_config_dir: Path
) -> None:
    """A catalog reference applies the provider's extra_body to the
    resolved Config (`provider_extra_body`), alongside the connection."""
    write_user_catalog(
        UserModelsConfig(
            providers=[
                Provider(
                    name="local-swap",
                    base_url="http://localhost:8080/v1",
                    api_key="key-1",
                    extra_body={"top_p": 0.5},
                    models=[ModelEntry(id="qwen3-coder-30b")],
                )
            ]
        ),
        user_config_dir,
    )
    set_project_model(
        project_root,
        AgentRole.CODING,
        ModelRef(provider="local-swap", model="qwen3-coder-30b"),
    )
    config = make_config(project_root, model="flat-m", base_url="http://flat/v1")
    resolved = resolve(config, AgentRole.CODING)
    assert resolved.provider_extra_body == {"top_p": 0.5}


def test_resolve_custom_slot_has_no_provider_extra_body(
    project_root: Path,
) -> None:
    """Project-level custom models deliberately carry no extra_body: the
    feature is scoped to user-catalog providers only."""
    set_project_custom_model(
        project_root,
        AgentRole.TESTER,
        CustomModelEntry(model="custom-m", base_url="http://custom/v1"),
    )
    config = make_config(project_root, model="flat-m", base_url="http://flat/v1")
    resolved = resolve(config, AgentRole.TESTER)
    assert resolved.provider_extra_body == {}


def test_provider_extra_body_never_read_from_json_layers(
    project_root: Path,
) -> None:
    """`provider_extra_body` is a _PROVIDER_FIELDS member: no json layer of
    Config provides it — the only writer is the catalog resolver."""
    cfg_dir = project_root / ".drcode"
    cfg_dir.mkdir()
    (cfg_dir / "drcode.json").write_text(
        json.dumps({"provider_extra_body": {"injected": True}})
    )
    config = make_config(project_root)
    assert config.provider_extra_body == {}


# -- model entry wire-api choice -----------------------------------------------


def test_model_entry_api_coercion() -> None:
    """The `api` field accepts the three choices case-insensitively; junk
    degrades to "auto" (never a validation error — a corrupt field must
    not invalidate the whole catalog, principle 0c5910b6)."""
    assert ModelEntry(id="m", api="responses").api == "responses"
    assert ModelEntry(id="m", api="Chat").api == "chat"
    assert ModelEntry(id="m", api=" AUTO ").api == "auto"
    for junk in (None, 42, "", "websocket", True, ["chat"]):
        assert ModelEntry(id="m", api=junk).api == "auto"  # type: ignore[arg-type]
    assert ModelEntry(id="m").api == "auto"


def test_model_entry_api_survives_catalog_roundtrip(user_config_dir: Path) -> None:
    """A hand-set `api` survives a catalog save/load, and an entry without
    the field serializes the visible default "auto" — the same
    "never lose a hand-entered value on a UI re-save" rule as extra_body."""
    cfg = UserModelsConfig(
        providers=[
            Provider(
                name="openai",
                base_url="https://api.openai.com/v1",
                models=[
                    ModelEntry(id="gpt-6-luna", api="responses"),
                    ModelEntry(id="gpt-4o"),
                ],
            )
        ]
    )
    write_user_catalog(cfg, user_config_dir)

    raw = json.loads((user_config_dir / "models.json").read_text())
    entries = {m["id"]: m for m in raw["providers"][0]["models"]}
    assert entries["gpt-6-luna"]["api"] == "responses"
    assert entries["gpt-4o"]["api"] == "auto"

    loaded = UserModelsStore().load()
    assert loaded.providers[0].models[0].api == "responses"
    assert loaded.providers[0].models[1].api == "auto"


def test_resolve_carries_provider_api(
    project_root: Path, user_config_dir: Path
) -> None:
    """A catalog reference applies the entry's wire-API choice to the
    resolved Config (`provider_api`), and an entry without one pins the
    default "auto"."""
    write_user_catalog(
        UserModelsConfig(
            providers=[
                Provider(
                    name="openai",
                    base_url="https://api.openai.com/v1",
                    models=[
                        ModelEntry(id="gpt-6-luna", api="responses"),
                        ModelEntry(id="small"),
                    ],
                )
            ]
        ),
        user_config_dir,
    )
    set_project_model(
        project_root,
        AgentRole.CODING,
        ModelRef(provider="openai", model="gpt-6-luna"),
    )
    config = make_config(project_root, model="flat-m", base_url="http://flat/v1")
    resolved = resolve(config, AgentRole.CODING)
    assert resolved.provider_api == "responses"

    set_project_model(
        project_root,
        AgentRole.CODING,
        ModelRef(provider="openai", model="small"),
    )
    assert resolve(config, AgentRole.CODING).provider_api == "auto"


def test_resolve_custom_slot_carries_provider_api(project_root: Path) -> None:
    """A custom model is a full connection: its own wire-API choice too,
    with junk degrading to "auto" at the validator."""
    set_project_custom_model(
        project_root,
        AgentRole.TESTER,
        CustomModelEntry(
            model="gpt-6-luna", base_url="http://custom/v1", api="responses"
        ),
    )
    config = make_config(project_root, model="flat-m", base_url="http://flat/v1")
    resolved = resolve(config, AgentRole.TESTER)
    assert resolved.provider_api == "responses"
    coding = resolve(config, AgentRole.CODING)
    assert coding.provider_api == "auto"


def test_provider_api_never_read_from_json_layers(project_root: Path) -> None:
    """`provider_api` is a _PROVIDER_FIELDS member: no json layer of Config
    provides it — the catalog resolver is the only writer."""
    cfg_dir = project_root / ".drcode"
    cfg_dir.mkdir()
    (cfg_dir / "drcode.json").write_text(json.dumps({"provider_api": "responses"}))
    config = make_config(project_root)
    assert config.provider_api == "auto"


# -- provider max_parallel_requests --------------------------------------------


def test_provider_max_parallel_requests_roundtrip(user_config_dir: Path) -> None:
    """`Provider.max_parallel_requests` survives a catalog save/load, and a
    provider without it serializes the visible default 0 (unlimited) — the
    same "never lose a hand-entered value on a UI re-save" rule as
    extra_body."""
    cfg = UserModelsConfig(
        providers=[
            Provider(
                name="capped",
                base_url="http://localhost:8080/v1",
                max_parallel_requests=2,
            ),
            Provider(name="cloud", base_url="https://api.example.com/v1"),
        ]
    )
    write_user_catalog(cfg, user_config_dir)

    raw = json.loads((user_config_dir / "models.json").read_text())
    by_name = {p["name"]: p for p in raw["providers"]}
    assert by_name["capped"]["max_parallel_requests"] == 2
    assert by_name["cloud"]["max_parallel_requests"] == 0

    loaded = UserModelsStore().load()
    assert loaded.providers[0].max_parallel_requests == 2
    assert loaded.providers[1].max_parallel_requests == 0


@pytest.mark.parametrize("bad", [-1, -100])
def test_provider_max_parallel_requests_rejects_negatives(bad: int) -> None:
    """Only 0 (unlimited) or a positive cap is storable — a negative value
    would silently mean "unlimited" at the consumer."""
    with pytest.raises(ValidationError):
        Provider(name="p", base_url="http://x/v1", max_parallel_requests=bad)


def test_custom_model_entry_max_parallel_requests_rejects_negatives() -> None:
    with pytest.raises(ValidationError):
        CustomModelEntry(model="m", base_url="http://x/v1", max_parallel_requests=-2)


def test_resolve_carries_provider_max_parallel_requests(
    project_root: Path, user_config_dir: Path
) -> None:
    """A catalog reference applies the provider's cap to the resolved
    Config (`provider_max_parallel_requests`) — the value
    `agent_model.build_model` reads to decide whether to wrap the model."""
    write_user_catalog(
        UserModelsConfig(
            providers=[
                Provider(
                    name="local-swap",
                    base_url="http://localhost:8080/v1",
                    api_key="key-1",
                    max_parallel_requests=3,
                    models=[ModelEntry(id="qwen3-coder-30b")],
                )
            ]
        ),
        user_config_dir,
    )
    set_project_model(
        project_root,
        AgentRole.CODING,
        ModelRef(provider="local-swap", model="qwen3-coder-30b"),
    )
    config = make_config(project_root, model="flat-m", base_url="http://flat/v1")
    resolved = resolve(config, AgentRole.CODING)
    assert resolved.provider_max_parallel_requests == 3


def test_resolve_cap_is_per_provider_not_per_model(
    project_root: Path, user_config_dir: Path
) -> None:
    """Two models of one provider carry the SAME cap (the limit belongs to
    the connection); a model of another provider keeps its own."""
    write_user_catalog(
        UserModelsConfig(
            providers=[
                Provider(
                    name="capped",
                    base_url="http://capped/v1",
                    api_key="k",
                    max_parallel_requests=2,
                    models=[ModelEntry(id="a"), ModelEntry(id="b")],
                ),
                Provider(
                    name="free",
                    base_url="http://free/v1",
                    api_key="k2",
                    models=[ModelEntry(id="a")],
                ),
            ]
        ),
        user_config_dir,
    )
    config = make_config(project_root, model="flat-m", base_url="http://flat/v1")
    set_project_model(
        project_root, AgentRole.CODING, ModelRef(provider="capped", model="a")
    )
    set_project_model(
        project_root, AgentRole.TESTER, ModelRef(provider="capped", model="b")
    )
    set_project_model(
        project_root, AgentRole.RESOLVER, ModelRef(provider="free", model="a")
    )
    assert resolve(config, AgentRole.CODING).provider_max_parallel_requests == 2
    assert resolve(config, AgentRole.TESTER).provider_max_parallel_requests == 2
    assert resolve(config, AgentRole.RESOLVER).provider_max_parallel_requests == 0


def test_resolve_custom_slot_carries_its_own_cap(project_root: Path) -> None:
    """A custom model is an independent connection: its own cap is applied,
    and a role without one stays unlimited."""
    set_project_custom_model(
        project_root,
        AgentRole.TESTER,
        CustomModelEntry(
            model="custom-m", base_url="http://custom/v1", max_parallel_requests=1
        ),
    )
    config = make_config(project_root, model="flat-m", base_url="http://flat/v1")
    resolved = resolve(config, AgentRole.TESTER)
    assert resolved.provider_max_parallel_requests == 1
    coding = resolve(config, AgentRole.CODING)
    assert coding.provider_max_parallel_requests == 0


def test_provider_max_parallel_requests_never_read_from_json_layers(
    project_root: Path,
) -> None:
    """`provider_max_parallel_requests` is a _PROVIDER_FIELDS member: no json
    layer of Config provides it — the catalog resolver is the only writer."""
    cfg_dir = project_root / ".drcode"
    cfg_dir.mkdir()
    (cfg_dir / "drcode.json").write_text(
        json.dumps({"provider_max_parallel_requests": 7})
    )
    config = make_config(project_root)
    assert config.provider_max_parallel_requests == 0


# -- resolve -----------------------------------------------------------------


def test_resolve_without_selection_is_not_set(project_root: Path) -> None:
    """No catalog/project/env selection: the role resolves to "model not
    set" — the flat config's model fields are NOT a fallback anymore."""
    config = make_config(project_root, model="m", base_url="http://x/v1")
    resolved = resolve(config, AgentRole.CODING)
    assert resolved.model == ""
    assert not resolved.is_ready


def test_resolve_project_slot_wins(
    project_root: Path, catalog: UserModelsConfig
) -> None:
    set_project_model(
        project_root,
        AgentRole.CODING,
        ModelRef(provider="local-swap", model="qwen3-coder-30b"),
    )
    config = make_config(
        project_root, model="flat-m", base_url="http://flat/v1", api_key="flat-key"
    )
    resolved = resolve(config, AgentRole.CODING)
    assert resolved.model == "qwen3-coder-30b"
    assert resolved.base_url == "http://localhost:8080/v1"
    assert resolved.api_key == "key-1"
    assert resolved.max_context_tokens == 131072
    assert resolved.max_tokens == 4096
    assert resolved.health_check_url == "http://localhost:8080/v1/models"
    # Other roles have no selection: "not set".
    tester = resolve(config, AgentRole.TESTER)
    assert tester.model == ""


def test_resolve_custom_slot_applies_all_six_fields(project_root: Path) -> None:
    set_project_custom_model(
        project_root,
        AgentRole.TESTER,
        CustomModelEntry(
            model="custom-m",
            base_url="http://custom/v1",
            api_key="custom-key",
            health_check_url="http://custom/v1/health",
            max_context_tokens=32000,
            max_tokens=2048,
        ),
    )
    config = make_config(project_root, model="flat-m", base_url="http://flat/v1")
    resolved = resolve(config, AgentRole.TESTER)
    assert resolved.model == "custom-m"
    assert resolved.base_url == "http://custom/v1"
    assert resolved.api_key == "custom-key"
    assert resolved.health_check_url == "http://custom/v1/health"
    assert resolved.max_context_tokens == 32000
    assert resolved.max_tokens == 2048
    # The coding role's custom model is a different, independent slot.
    coding = resolve(config, AgentRole.CODING)
    assert coding.model == ""


def test_resolve_custom_slot_without_entry_is_not_selected(
    project_root: Path,
) -> None:
    """`models[role]="custom"` without a valid custom_models[role] entry
    reads as "nothing selected" (no model, and the file is not rewritten)."""
    cfg_file = project_root / ".drcode" / "drcode.json"
    cfg_file.parent.mkdir(parents=True)
    cfg_file.write_text(
        json.dumps(
            {
                "models": {"tester": "custom"},
                "custom_models": {"tester": {"model": "", "base_url": ""}},
            }
        )
    )
    config = make_config(project_root, model="flat-m")
    assert resolve(config, AgentRole.TESTER).model == ""
    data = json.loads(cfg_file.read_text())
    assert data["custom_models"]["tester"] == {"model": "", "base_url": ""}


def test_resolve_custom_slot_max_tokens_none_keeps_flat(
    project_root: Path,
) -> None:
    set_project_custom_model(
        project_root,
        AgentRole.COMPACTION,
        CustomModelEntry(model="m", base_url="http://c/v1"),
    )
    config = make_config(project_root, max_tokens=1234)
    resolved = resolve(config, AgentRole.COMPACTION)
    assert resolved.model == "m"
    # The custom entry sets no max_tokens: no explicit source exists, so
    # the cap is derived from the (unset) effort — 8192, not the flat 1234.
    assert resolved.max_tokens == 8192


def test_resolve_user_default_when_project_slot_absent(
    project_root: Path, catalog: UserModelsConfig
) -> None:
    catalog.defaults[AgentRole.COMPACTION] = [
        ModelRef(provider="local-swap", model="small")
    ]
    UserModelsStore().save(catalog)
    config = make_config(project_root, model="flat-m", base_url="http://flat/v1")
    resolved = resolve(config, AgentRole.COMPACTION)
    assert resolved.model == "small"
    assert resolved.max_context_tokens == 200_000


def test_resolve_dangling_project_ref_falls_through_to_default(
    project_root: Path, catalog: UserModelsConfig
) -> None:
    set_project_model(
        project_root, AgentRole.TESTER, ModelRef(provider="gone", model="x")
    )
    catalog.defaults[AgentRole.TESTER] = [
        ModelRef(provider="local-swap", model="small")
    ]
    UserModelsStore().save(catalog)
    config = make_config(project_root, model="flat-m", base_url="http://flat/v1")
    assert resolve(config, AgentRole.TESTER).model == "small"


def test_resolve_dangling_refs_leave_role_not_set(
    project_root: Path, catalog: UserModelsConfig
) -> None:
    set_project_model(
        project_root, AgentRole.TESTER, ModelRef(provider="gone", model="x")
    )
    config = make_config(project_root, model="flat-m", base_url="http://flat/v1")
    assert resolve(config, AgentRole.TESTER).model == ""


def test_resolve_env_override_wins_for_all_roles(
    project_root: Path, catalog: UserModelsConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    set_project_model(
        project_root,
        AgentRole.CODING,
        ModelRef(provider="local-swap", model="qwen3-coder-30b"),
    )
    set_project_custom_model(
        project_root,
        AgentRole.TESTER,
        CustomModelEntry(model="custom-m", base_url="http://custom/v1"),
    )
    monkeypatch.setenv("DRCODE_MODEL", "env-model")
    monkeypatch.setenv("DRCODE_BASE_URL", "http://env/v1")
    config = make_config(project_root)
    assert config.model == "env-model"
    for role in AgentRole:
        resolved = resolve(config, role)
        assert resolved.model == "env-model"
        assert resolved.base_url == "http://env/v1"


def test_resolve_carries_per_model_compaction_threshold(
    project_root: Path, catalog: UserModelsConfig
) -> None:
    set_project_model(
        project_root,
        AgentRole.CODING,
        ModelRef(provider="local-swap", model="qwen3-coder-30b"),
    )
    catalog.providers[0].models[0].compaction_threshold = 60
    UserModelsStore().save(catalog)
    config = make_config(project_root, model="flat-m", base_url="http://flat/v1")
    resolved = resolve(config, AgentRole.CODING)
    assert resolved.compaction_threshold == 60


def test_resolve_threshold_none_inherits_flat_config(
    project_root: Path, catalog: UserModelsConfig
) -> None:
    set_project_model(
        project_root,
        AgentRole.CODING,
        ModelRef(provider="local-swap", model="qwen3-coder-30b"),
    )
    # Model entry without a compaction override: the flat config's value
    # (default 80, or whatever the project/user files set) must survive.
    config = make_config(project_root, model="flat-m", base_url="http://flat/v1")
    assert resolve(config, AgentRole.CODING).compaction_threshold == 80
    config = make_config(
        project_root,
        model="flat-m",
        base_url="http://flat/v1",
        compaction_threshold=90,
    )
    assert resolve(config, AgentRole.CODING).compaction_threshold == 90


# -- per-role max_tokens override ------------------------------------------------


def _set_role_max_tokens(project_root: Path, role: AgentRole, value: int) -> None:
    from drcode.settings import ProjectSettingsStore

    store = ProjectSettingsStore(project_root)
    settings = store.load()
    settings.role_max_tokens[role.value] = value
    store.save(settings)


def test_resolve_role_max_tokens_beats_entry_max_tokens(
    project_root: Path, catalog: UserModelsConfig
) -> None:
    """The role override is the most specific layer: it beats the catalog
    entry's max_tokens; other roles keep the entry's value."""
    set_project_model(
        project_root,
        AgentRole.TESTER,
        ModelRef(provider="local-swap", model="qwen3-coder-30b"),
    )
    config = make_config(project_root, model="flat-m", max_tokens=1234)
    assert resolve(config, AgentRole.TESTER).max_tokens == 4096  # entry
    _set_role_max_tokens(project_root, AgentRole.TESTER, 32768)
    assert resolve(config, AgentRole.TESTER).max_tokens == 32768
    # Only the tester role is overridden.
    assert resolve(config, AgentRole.COMPACTION).max_tokens == 1234


def test_resolve_role_max_tokens_beats_config_default(
    project_root: Path, catalog: UserModelsConfig
) -> None:
    """With no entry-level max_tokens (None), the override still wins
    over the flat config default (8192 / DRCODE_MAX_TOKENS)."""
    set_project_model(
        project_root,
        AgentRole.TESTER,
        ModelRef(provider="local-swap", model="small"),
    )
    config = make_config(project_root, model="flat-m")
    # No explicit effort anywhere: the tester's built-in default (medium)
    # drives the derived cap.
    assert resolve(config, AgentRole.TESTER).max_tokens == 16384
    _set_role_max_tokens(project_root, AgentRole.TESTER, 24576)
    assert resolve(config, AgentRole.TESTER).max_tokens == 24576


def test_resolve_role_max_tokens_on_custom_slot(
    project_root: Path,
) -> None:
    set_project_custom_model(
        project_root,
        AgentRole.TESTER,
        CustomModelEntry(model="custom-m", base_url="http://c/v1", max_tokens=1024),
    )
    config = make_config(project_root, model="flat-m")
    assert resolve(config, AgentRole.TESTER).max_tokens == 1024
    _set_role_max_tokens(project_root, AgentRole.TESTER, 16384)
    assert resolve(config, AgentRole.TESTER).max_tokens == 16384


def test_resolve_role_max_tokens_applies_when_nothing_selected(
    project_root: Path,
) -> None:
    """The override applies to every resolve outcome — including the env
    shortcut and the "model not set" case (the flat config fields are
    not a model fallback, but the cap still rides the config)."""
    config = make_config(project_root, model="flat-m", max_tokens=1234)
    _set_role_max_tokens(project_root, AgentRole.RESEARCH, 9000)
    resolved = resolve(config, AgentRole.RESEARCH)
    assert resolved.model == ""  # still "not set"
    assert resolved.max_tokens == 9000


def test_resolve_role_max_tokens_beats_env_layer(
    project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DRCODE_MODEL", "env-model")
    monkeypatch.setenv("DRCODE_MAX_TOKENS", "7000")
    config = make_config(project_root)
    assert config.max_tokens == 7000
    _set_role_max_tokens(project_root, AgentRole.CODING, 28000)
    assert resolve(config, AgentRole.CODING).max_tokens == 28000


def test_resolve_role_max_tokens_does_not_mutate_original(
    project_root: Path, catalog: UserModelsConfig
) -> None:
    set_project_model(
        project_root,
        AgentRole.TESTER,
        ModelRef(provider="local-swap", model="qwen3-coder-30b"),
    )
    _set_role_max_tokens(project_root, AgentRole.TESTER, 32768)
    config = make_config(project_root, model="flat-m", max_tokens=1234)
    resolve(config, AgentRole.TESTER)
    assert config.max_tokens == 1234


# -- effort-derived default max_tokens -----------------------------------------
# When NO explicit source sets max_tokens (env DRCODE_MAX_TOKENS, the catalog
# entry, the role's custom model, role_max_tokens[role]), the cap is derived
# from the role's FINAL reasoning effort: minimal/low → 8192, medium → 16384,
# high → 32768, "off" → 8192 (providers._apply_default_max_tokens); None
# resolves to the role's built-in default effort first (tester=medium).


def test_resolve_default_max_tokens_by_effort(
    project_root: Path, catalog: UserModelsConfig
) -> None:
    """The full effort → default table on an entry without an explicit
    max_tokens ("small"): None now means the tester's built-in medium
    default (16384); an explicit "off" keeps the historical 8192."""
    set_project_model(
        project_root, AgentRole.TESTER, ModelRef(provider="local-swap", model="small")
    )
    config = make_config(project_root)
    # No entry effort: the tester's built-in default (medium) → 16384.
    assert resolve(config, AgentRole.TESTER).max_tokens == 16384
    for effort, expected in (
        ("minimal", 8192),
        ("low", 8192),
        ("medium", 16384),
        ("high", 32768),
        ("off", 8192),
    ):
        catalog.providers[0].models[1].reasoning_effort = effort
        write_user_catalog(catalog, project_root)
        assert resolve(config, AgentRole.TESTER).max_tokens == expected, effort


def test_resolve_entry_max_tokens_beats_effort_default(
    project_root: Path, catalog: UserModelsConfig
) -> None:
    """An explicit entry max_tokens wins even when it equals the flat
    default 8192 — and 4096 stays 4096 on a high-effort entry."""
    entry = catalog.providers[0].models[1]  # "small": no max_tokens
    entry.reasoning_effort = "high"
    write_user_catalog(catalog, project_root)
    set_project_model(
        project_root, AgentRole.TESTER, ModelRef(provider="local-swap", model="small")
    )
    config = make_config(project_root)
    assert resolve(config, AgentRole.TESTER).max_tokens == 32768
    entry.max_tokens = 8192  # explicit, equal to the flat default
    write_user_catalog(catalog, project_root)
    assert resolve(config, AgentRole.TESTER).max_tokens == 8192
    # The other entry keeps its explicit 4096.
    set_project_model(
        project_root,
        AgentRole.TESTER,
        ModelRef(provider="local-swap", model="qwen3-coder-30b"),
    )
    assert resolve(config, AgentRole.TESTER).max_tokens == 4096


def test_resolve_custom_model_max_tokens_beats_effort_default(
    project_root: Path,
) -> None:
    """The role's custom model: an explicit max_tokens wins over the
    effort-derived default; without one the default is derived."""
    set_project_custom_model(
        project_root,
        AgentRole.TESTER,
        CustomModelEntry(
            model="custom-m", base_url="http://c/v1", reasoning_effort="high"
        ),
    )
    config = make_config(project_root)
    assert resolve(config, AgentRole.TESTER).max_tokens == 32768
    set_project_custom_model(
        project_root,
        AgentRole.TESTER,
        CustomModelEntry(
            model="custom-m",
            base_url="http://c/v1",
            reasoning_effort="high",
            max_tokens=8192,
        ),
    )
    assert resolve(config, AgentRole.TESTER).max_tokens == 8192


def test_resolve_env_max_tokens_beats_effort_default(
    project_root: Path, catalog: UserModelsConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DRCODE_MAX_TOKENS=8192 is EXPLICIT (the env value cannot be told
    apart from the class default by value): it beats the high-effort
    default of 32768; without the env var the default is derived."""
    _set_role_reasoning_effort(project_root, AgentRole.CODING, "high")
    set_project_model(
        project_root, AgentRole.CODING, ModelRef(provider="local-swap", model="small")
    )
    config = make_config(project_root)
    assert resolve(config, AgentRole.CODING).max_tokens == 32768
    monkeypatch.setenv("DRCODE_MAX_TOKENS", "8192")
    assert resolve(config, AgentRole.CODING).max_tokens == 8192


def test_resolve_role_effort_override_changes_default(
    project_root: Path, catalog: UserModelsConfig
) -> None:
    """The per-role effort override is part of the FINAL effort the
    default is derived from: tester=high → 32768 while coding (same model,
    no override) runs on its built-in high default — the same 32768 by
    coincidence of the two layers."""
    set_project_model(
        project_root, AgentRole.TESTER, ModelRef(provider="local-swap", model="small")
    )
    set_project_model(
        project_root, AgentRole.CODING, ModelRef(provider="local-swap", model="small")
    )
    _set_role_reasoning_effort(project_root, AgentRole.TESTER, "high")
    config = make_config(project_root)
    assert resolve(config, AgentRole.TESTER).max_tokens == 32768
    # Coding has no override — its BUILT-IN default (high) applies.
    assert resolve(config, AgentRole.CODING).reasoning_effort == "high"
    assert resolve(config, AgentRole.CODING).max_tokens == 32768


def test_resolve_role_max_tokens_8192_beats_effort_default(
    project_root: Path, catalog: UserModelsConfig
) -> None:
    """role_max_tokens[role] = 8192 is explicit even though it equals the
    flat default: it pins the cap against the high-effort default."""
    catalog.providers[0].models[1].reasoning_effort = "high"
    write_user_catalog(catalog, project_root)
    set_project_model(
        project_root, AgentRole.TESTER, ModelRef(provider="local-swap", model="small")
    )
    config = make_config(project_root)
    assert resolve(config, AgentRole.TESTER).max_tokens == 32768
    _set_role_max_tokens(project_root, AgentRole.TESTER, 8192)
    assert resolve(config, AgentRole.TESTER).max_tokens == 8192


def test_resolve_derived_max_tokens_clamped_to_window(
    project_root: Path, catalog: UserModelsConfig
) -> None:
    """The derived value never exceeds the model's context window."""
    entry = catalog.providers[0].models[1]
    entry.reasoning_effort = "high"
    entry.max_context_tokens = 10000
    write_user_catalog(catalog, project_root)
    set_project_model(
        project_root, AgentRole.TESTER, ModelRef(provider="local-swap", model="small")
    )
    config = make_config(project_root)
    assert resolve(config, AgentRole.TESTER).max_tokens == 10000


def test_resolve_derived_default_skipped_when_model_not_set(
    project_root: Path,
) -> None:
    """The "model not set" outcome keeps the flat max_tokens pass-through:
    the role is not runnable, no derived value is invented for it."""
    config = make_config(project_root, model="flat-m", max_tokens=1234)
    resolved = resolve(config, AgentRole.COMPACTION)
    assert resolved.model == ""
    assert resolved.max_tokens == 1234


def test_resolve_effective_fallback_derives_default(
    project_root: Path, catalog: UserModelsConfig
) -> None:
    """RESEARCH with nothing selected falls back to the resolved CODING
    model — including the effort-derived default cap."""
    set_project_model(
        project_root, AgentRole.CODING, ModelRef(provider="local-swap", model="small")
    )
    catalog.providers[0].models[1].reasoning_effort = "high"
    write_user_catalog(catalog, project_root)
    config = make_config(project_root)
    resolved = resolve_effective(config, AgentRole.RESEARCH)
    assert resolved.model == "small"
    assert resolved.max_tokens == 32768


def test_utility_role_gets_low_effort_default_tokens(
    project_root: Path, catalog: UserModelsConfig
) -> None:
    """A utility agent (effort None at resolve time → utility default
    "low") derives 8192 — the same value None maps to, so the cap is
    consistent before and after `utility_effort_config`."""
    from drcode.providers import utility_effort_config

    set_project_model(
        project_root,
        AgentRole.COMPACTION,
        ModelRef(provider="local-swap", model="small"),
    )
    config = make_config(project_root)
    resolved = resolve(config, AgentRole.COMPACTION)
    assert resolved.reasoning_effort is None
    assert resolved.max_tokens == 8192
    forced = utility_effort_config(resolved)
    assert forced.reasoning_effort == "low"
    assert forced.max_tokens == 8192


def test_env_max_tokens_set_detects_env_and_dotenv(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """`env_max_tokens_set` sees the process environment AND the dotenv
    files `Config` reads; with neither it is False."""
    from drcode.config import env_max_tokens_set

    monkeypatch.delenv("DRCODE_MAX_TOKENS", raising=False)
    assert not env_max_tokens_set()
    monkeypatch.setenv("DRCODE_MAX_TOKENS", "8192")
    assert env_max_tokens_set()
    monkeypatch.delenv("DRCODE_MAX_TOKENS", raising=False)
    dotenv = tmp_path / ".env"
    dotenv.write_text("DRCODE_MAX_TOKENS=8192\n", encoding="utf-8")
    monkeypatch.setitem(Config.model_config, "env_file", (dotenv,))
    assert env_max_tokens_set()
    # A dotenv file without the variable keeps the flag False.
    other = tmp_path / "other.env"
    other.write_text("DRCODE_MODEL=m\n", encoding="utf-8")
    monkeypatch.setitem(Config.model_config, "env_file", (other,))
    assert not env_max_tokens_set()


# -- per-role request timeout override -----------------------------------------------


def _set_role_request_timeout(project_root: Path, role: AgentRole, value: int) -> None:
    from drcode.settings import ProjectSettingsStore

    store = ProjectSettingsStore(project_root)
    settings = store.load()
    settings.role_request_timeout[role.value] = value
    store.save(settings)


def test_resolve_role_request_timeout_lands_on_the_role(
    project_root: Path, catalog: UserModelsConfig
) -> None:
    """The project's per-role request timeout rides the resolved config of
    EXACTLY that role: only the compaction summarizer gets a non-default
    `Config.request_timeout` (0 = the OpenAI SDK default), every other
    role keeps 0 — `agent_model.build_model` needs no role knowledge."""
    set_project_model(
        project_root,
        AgentRole.COMPACTION,
        ModelRef(provider="local-swap", model="qwen3-coder-30b"),
    )
    config = make_config(project_root, model="flat-m")
    assert resolve(config, AgentRole.COMPACTION).request_timeout == 0
    _set_role_request_timeout(project_root, AgentRole.COMPACTION, 900)
    resolved = resolve(config, AgentRole.COMPACTION)
    assert resolved.request_timeout == 900.0
    assert resolved.model == "qwen3-coder-30b"
    # The other roles keep the SDK default.
    for role in AgentRole:
        if role is not AgentRole.COMPACTION:
            assert resolve(config, role).request_timeout == 0


def test_resolve_role_request_timeout_does_not_mutate_original(
    project_root: Path,
) -> None:
    _set_role_request_timeout(project_root, AgentRole.COMPACTION, 900)
    config = make_config(project_root, model="flat-m")
    resolve(config, AgentRole.COMPACTION)
    assert config.request_timeout == 0


def test_resolve_does_not_mutate_original(
    project_root: Path, catalog: UserModelsConfig
) -> None:
    set_project_model(
        project_root, AgentRole.CODING, ModelRef(provider="local-swap", model="small")
    )
    config = make_config(project_root, model="flat-m", base_url="http://flat/v1")
    resolve(config, AgentRole.CODING)
    assert config.model == "flat-m"


# -- resolve_effective (research fallback) --------------------------------------


def test_resolve_effective_research_falls_back_to_coding(
    project_root: Path, catalog: UserModelsConfig
) -> None:
    """Nothing selected for the research role anywhere: it inherits the
    resolved CODING model — existing configs keep working unchanged."""
    set_project_model(
        project_root,
        AgentRole.CODING,
        ModelRef(provider="local-swap", model="qwen3-coder-30b"),
    )
    config = make_config(project_root, model="flat-m", base_url="http://flat/v1")
    assert resolve(config, AgentRole.RESEARCH).model == ""  # plain resolve: unset
    resolved = resolve_effective(config, AgentRole.RESEARCH)
    assert resolved.model == "qwen3-coder-30b"
    assert resolved.base_url == "http://localhost:8080/v1"
    assert resolved.max_context_tokens == 131072
    assert resolved.max_tokens == 4096


def test_resolve_effective_research_uses_own_selection(
    project_root: Path, catalog: UserModelsConfig
) -> None:
    """A dedicated research selection wins over the coding fallback — the
    whole point of the role: a different load profile, a different model."""
    set_project_model(
        project_root,
        AgentRole.CODING,
        ModelRef(provider="local-swap", model="qwen3-coder-30b"),
    )
    set_project_custom_model(
        project_root,
        AgentRole.RESEARCH,
        CustomModelEntry(
            model="research-m",
            base_url="http://research/v1",
            max_context_tokens=400_000,
        ),
    )
    config = make_config(project_root, model="flat-m", base_url="http://flat/v1")
    resolved = resolve_effective(config, AgentRole.RESEARCH)
    assert resolved.model == "research-m"
    assert resolved.base_url == "http://research/v1"
    assert resolved.max_context_tokens == 400_000


# -- resolve_model_key (usage-accounting keys) ---------------------------------------


def test_model_key_catalog_slot_and_default(
    project_root: Path, catalog: UserModelsConfig
) -> None:
    """Catalog selections produce the "<provider>/<model-id>" reference
    format — for both the project slot and the user-level default."""
    set_project_model(
        project_root,
        AgentRole.CODING,
        ModelRef(provider="local-swap", model="qwen3-coder-30b"),
    )
    catalog.defaults[AgentRole.TESTER] = [
        ModelRef(provider="local-swap", model="small")
    ]
    UserModelsStore().save(catalog)
    config = make_config(project_root)
    assert resolve_model_key(config, AgentRole.CODING) == "local-swap/qwen3-coder-30b"
    assert resolve_model_key(config, AgentRole.TESTER) == "local-swap/small"


def test_model_key_custom_slot_and_env_have_no_provider(
    project_root: Path, catalog: UserModelsConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Custom models and the DRCODE_* env override carry no provider
    name: the key is the bare model id."""
    set_project_custom_model(
        project_root,
        AgentRole.TESTER,
        CustomModelEntry(model="custom-m", base_url="http://custom/v1"),
    )
    config = make_config(project_root)
    assert resolve_model_key(config, AgentRole.TESTER) == "custom-m"
    monkeypatch.setenv("DRCODE_MODEL", "env-model")
    monkeypatch.setenv("DRCODE_BASE_URL", "http://env/v1")
    config = make_config(project_root)
    assert resolve_model_key(config, AgentRole.CODING) == "env-model"


def test_model_key_dangling_ref_falls_through(
    project_root: Path, catalog: UserModelsConfig
) -> None:
    """A dangling project reference falls through to the user default —
    exactly like `_resolve_connection` does for the connection itself."""
    set_project_model(
        project_root, AgentRole.TESTER, ModelRef(provider="gone", model="x")
    )
    catalog.defaults[AgentRole.TESTER] = [ModelRef(provider="cloud", model="cloud-m")]
    UserModelsStore().save(catalog)
    config = make_config(project_root)
    assert resolve_model_key(config, AgentRole.TESTER) == "cloud/cloud-m"


def test_model_key_research_falls_back_to_coding(
    project_root: Path, catalog: UserModelsConfig
) -> None:
    """The research/resolver fallback of `resolve_effective` applies to
    the key too: unset roles inherit the coding role's key."""
    set_project_model(
        project_root,
        AgentRole.CODING,
        ModelRef(provider="local-swap", model="qwen3-coder-30b"),
    )
    config = make_config(project_root)
    assert resolve_model_key(config, AgentRole.RESEARCH) == (
        "local-swap/qwen3-coder-30b"
    )


def test_model_key_nothing_selected_is_empty(project_root: Path) -> None:
    config = make_config(project_root)
    assert resolve_model_key(config, AgentRole.CODING) == ""


def test_resolve_effective_research_fallback_tracks_coding_changes(
    project_root: Path, catalog: UserModelsConfig
) -> None:
    """The fallback is live: changing the coding selection changes what
    research runs on (unlike custom models, which never mix)."""
    config = make_config(project_root, model="flat-m", base_url="http://flat/v1")
    set_project_model(
        project_root, AgentRole.CODING, ModelRef(provider="local-swap", model="small")
    )
    assert resolve_effective(config, AgentRole.RESEARCH).model == "small"
    set_project_model(
        project_root,
        AgentRole.CODING,
        ModelRef(provider="local-swap", model="qwen3-coder-30b"),
    )
    assert resolve_effective(config, AgentRole.RESEARCH).model == "qwen3-coder-30b"


def test_resolve_effective_other_roles_have_no_fallback(
    project_root: Path, catalog: UserModelsConfig
) -> None:
    """Only research inherits coding: tester/compaction stay "not set" so
    the header shows the truth and the pipeline idles for them."""
    set_project_model(
        project_root,
        AgentRole.CODING,
        ModelRef(provider="local-swap", model="qwen3-coder-30b"),
    )
    config = make_config(project_root, model="flat-m", base_url="http://flat/v1")
    for role in (AgentRole.TESTER, AgentRole.COMPACTION):
        assert not resolve_effective(config, role).is_ready


def test_resolve_effective_research_env_override_still_wins(
    project_root: Path, catalog: UserModelsConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The env layer applies to research exactly as to every role (and
    makes the coding fallback unreachable — every role is ready)."""
    monkeypatch.setenv("DRCODE_MODEL", "env-model")
    monkeypatch.setenv("DRCODE_BASE_URL", "http://env/v1")
    config = make_config(project_root)
    resolved = resolve_effective(config, AgentRole.RESEARCH)
    assert resolved.model == "env-model"
    assert resolved.base_url == "http://env/v1"


# -- project models key --------------------------------------------------------


def test_set_project_model_roundtrip_and_preserves_other_keys(
    project_root: Path,
) -> None:
    cfg_file = project_root / ".drcode" / "drcode.json"
    cfg_file.parent.mkdir(parents=True)
    cfg_file.write_text(
        json.dumps(
            {
                "model": "flat-m",
                "base_url": "http://flat/v1",
                "compaction_threshold": 90,
                "models": {"tester": "cloud/gpt-x"},
            }
        )
    )
    set_project_model(
        project_root, AgentRole.CODING, ModelRef(provider="local-swap", model="q")
    )
    data = json.loads(cfg_file.read_text())
    assert data["model"] == "flat-m"
    assert data["compaction_threshold"] == 90
    assert data["models"]["tester"] == "cloud/gpt-x"
    assert data["models"]["coding"] == "local-swap/q"
    refs = load_project_model_refs(project_root)
    assert refs[AgentRole.CODING] == ModelRef(provider="local-swap", model="q")
    assert refs[AgentRole.TESTER] == ModelRef(provider="cloud", model="gpt-x")

    # Clearing one slot keeps the other.
    set_project_model(project_root, AgentRole.CODING, None)
    data = json.loads(cfg_file.read_text())
    assert "coding" not in data["models"] or data["models"]["coding"] is None
    assert data["models"]["tester"] == "cloud/gpt-x"

    # Clearing the last slot removes the whole key.
    set_project_model(project_root, AgentRole.TESTER, None)
    data = json.loads(cfg_file.read_text())
    assert "models" not in data


def test_set_project_custom_model_roundtrip(project_root: Path) -> None:
    entry = CustomModelEntry(
        model="custom-m",
        base_url="http://custom/v1",
        api_key="k",
        health_check_url="http://custom/health",
        max_context_tokens=100000,
        max_tokens=512,
    )
    set_project_custom_model(project_root, AgentRole.TESTER, entry)
    data = json.loads((project_root / ".drcode" / "drcode.json").read_text())
    assert data["models"]["tester"] == "custom"
    assert data["custom_models"]["tester"]["model"] == "custom-m"
    loaded = load_project_custom_models(project_root)
    assert loaded[AgentRole.TESTER] == entry
    assert load_project_model_slots(project_root) == {AgentRole.TESTER: "custom"}

    # Overwriting one role's entry leaves the others untouched.
    set_project_custom_model(
        project_root,
        AgentRole.CODING,
        CustomModelEntry(model="coding-m", base_url="http://c2/v1"),
    )
    set_project_custom_active(project_root, AgentRole.CODING)
    data = json.loads((project_root / ".drcode" / "drcode.json").read_text())
    assert data["models"]["tester"] == "custom"
    assert data["models"]["coding"] == "custom"
    assert data["custom_models"]["tester"]["model"] == "custom-m"
    assert data["custom_models"]["coding"]["model"] == "coding-m"

    # set_project_model (catalog ref) preserves the custom entry ("parked").
    set_project_model(project_root, AgentRole.CODING, ModelRef(provider="p", model="m"))
    data = json.loads((project_root / ".drcode" / "drcode.json").read_text())
    assert data["models"]["coding"] == "p/m"
    assert data["custom_models"]["coding"]["model"] == "coding-m"

    # Clearing the catalog ref re-activates nothing automatically, but the
    # custom entry survives.
    set_project_model(project_root, AgentRole.CODING, None)
    data = json.loads((project_root / ".drcode" / "drcode.json").read_text())
    assert "coding" not in data["models"] or data["models"]["coding"] is None
    assert data["custom_models"]["coding"]["model"] == "coding-m"


def test_broken_custom_entries_ignored(project_root: Path) -> None:
    cfg_file = project_root / ".drcode" / "drcode.json"
    cfg_file.parent.mkdir(parents=True)
    cfg_file.write_text(
        json.dumps(
            {
                "custom_models": {
                    "coding": {"base_url": "http://x/v1"},  # no model
                    "tester": {"model": "m"},  # no base_url
                    "compaction": "garbage",
                }
            }
        )
    )
    assert load_project_custom_models(project_root) == {}
    assert not project_has_model_selection(project_root)


def test_project_has_model_selection(project_root: Path) -> None:
    assert not project_has_model_selection(project_root)
    # A custom entry counts as a selection...
    set_project_custom_model(
        project_root,
        AgentRole.COMPACTION,
        CustomModelEntry(model="m", base_url="http://c/v1"),
    )
    assert project_has_model_selection(project_root)
    # ...but a broken one does not.
    cfg_file = project_root / ".drcode" / "drcode.json"
    cfg_file.write_text(json.dumps({"custom_models": {"coding": {"model": ""}}}))
    assert not project_has_model_selection(project_root)
    # A catalog reference does.
    set_project_model(project_root, AgentRole.CODING, ModelRef(provider="p", model="m"))
    assert project_has_model_selection(project_root)


# -- migrations ------------------------------------------------------------------


def _project_config_file(project_root: Path) -> Path:
    return project_root / ".drcode" / "drcode.json"


def test_migrate_user_config_creates_catalog_with_role_defaults(
    user_config_dir: Path,
) -> None:
    config_module.USER_CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    config_module.USER_CONFIG_FILE.write_text(
        json.dumps(
            {
                "model": "qwen3-coder-30b",
                "base_url": "http://localhost:8080/v1",
                "api_key": "key-1",
                "health_check_url": "http://localhost:8080/v1/models",
                "max_context_tokens": 131072,
                "max_tokens": 4096,
                "compaction_threshold": 65,
                "request_limit": 100,
            }
        )
    )
    assert migrate_user_config() is True
    # The catalog file was created with one provider and ALL three role
    # defaults pointed at the migrated model...
    catalog = UserModelsStore().load()
    assert len(catalog.providers) == 1
    provider = catalog.providers[0]
    assert provider.name == "localhost"
    assert provider.base_url == "http://localhost:8080/v1"
    assert provider.api_key == "key-1"
    assert provider.models == [
        ModelEntry(id="qwen3-coder-30b", max_context_tokens=131072, max_tokens=4096)
    ]
    for role in AgentRole:
        if role is AgentRole.SUBAGENT:
            # The subagent pseudo-role stays unpinned: an empty slot means
            # "inherit the parent role's model" (its fallback is dynamic —
            # the parent run's role model — see providers.resolve_subagent).
            assert AgentRole.SUBAGENT not in catalog.defaults
            continue
        assert catalog.defaults[role] == [
            ModelRef(provider="localhost", model="qwen3-coder-30b")
        ]
    # ...and the flat model keys are gone from the user drcode.json, while
    # the non-provider settings survive.
    data = json.loads(config_module.USER_CONFIG_FILE.read_text())
    for key in (
        "model",
        "base_url",
        "api_key",
        "health_check_url",
        "max_context_tokens",
        "max_tokens",
    ):
        assert key not in data
    assert data["compaction_threshold"] == 65
    assert data["request_limit"] == 100

    # Idempotent: a second run is a no-op.
    assert migrate_user_config() is False
    assert UserModelsStore().load() == catalog


def test_migrate_user_config_without_flat_model_is_noop(
    user_config_dir: Path,
) -> None:
    config_module.USER_CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    config_module.USER_CONFIG_FILE.write_text(json.dumps({"compaction_threshold": 70}))
    assert migrate_user_config() is False
    assert not UserModelsStore().path.exists()
    assert json.loads(config_module.USER_CONFIG_FILE.read_text()) == {
        "compaction_threshold": 70
    }


def test_migrate_user_config_keeps_keys_when_catalog_write_fails(
    user_config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unwritable models.json keeps the flat keys (nothing is lost)."""
    config_module.USER_CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    config_module.USER_CONFIG_FILE.write_text(
        json.dumps({"model": "m", "base_url": "http://x/v1"})
    )

    def fail_save(self: UserModelsStore, catalog: UserModelsConfig) -> Path:
        raise OSError("read-only")

    monkeypatch.setattr(UserModelsStore, "save", fail_save)
    assert migrate_user_config() is False
    data = json.loads(config_module.USER_CONFIG_FILE.read_text())
    assert data["model"] == "m"


def test_migrate_project_config_moves_flat_keys_to_custom_models(
    project_root: Path,
) -> None:
    cfg_file = _project_config_file(project_root)
    cfg_file.parent.mkdir(parents=True)
    cfg_file.write_text(
        json.dumps(
            {
                "model": "flat-m",
                "base_url": "http://flat/v1",
                "api_key": "flat-key",
                "health_check_url": "http://flat/health",
                "max_context_tokens": 64000,
                "max_tokens": 2048,
                "compaction_threshold": 90,
                "models": {"tester": "cloud/gpt-x"},
            }
        )
    )
    assert migrate_project_config(project_root) is True
    data = json.loads(cfg_file.read_text())
    # Three independent per-role copies...
    for role in AgentRole:
        if role is AgentRole.SUBAGENT:
            # No subagent copy: the slot stays empty (= inherit the parent
            # role's model) — see providers.resolve_subagent.
            assert "subagent" not in data["custom_models"]
            assert "subagent" not in data["models"]
            continue
        assert data["custom_models"][role.value]["model"] == "flat-m"
        assert data["custom_models"][role.value]["base_url"] == "http://flat/v1"
    assert data["models"]["coding"] == "custom"
    assert data["models"]["compaction"] == "custom"
    # ...but a slot that already held a catalog reference stays active,
    # with the flat config parked (not activated) in custom_models.
    assert data["models"]["tester"] == "cloud/gpt-x"
    # Flat keys removed, non-provider settings preserved.
    for key in ("model", "base_url", "api_key"):
        assert key not in data
    assert data["compaction_threshold"] == 90
    # The migrated custom models resolve for their roles.
    config = make_config(project_root)
    for role in (AgentRole.CODING, AgentRole.COMPACTION):
        resolved = resolve(config, role)
        assert resolved.model == "flat-m"
        assert resolved.base_url == "http://flat/v1"
    # The kept catalog reference is dangling (no user catalog here) and
    # there is no user default: the role reads as "not selected".
    assert resolve(config, AgentRole.TESTER).model == ""

    # Idempotent.
    assert migrate_project_config(project_root) is False
    assert json.loads(cfg_file.read_text()) == data


def test_migrate_project_config_legacy_root_file(project_root: Path) -> None:
    """A legacy root-level drcode.json is migrated into .drcode/ (flat
    model keys converted, the stale root copy removed)."""
    legacy = project_root / "drcode.json"
    legacy.write_text(json.dumps({"model": "old-m", "base_url": "http://old/v1"}))
    assert migrate_project_config(project_root) is True
    assert not legacy.exists()
    data = json.loads(_project_config_file(project_root).read_text())
    assert data["custom_models"]["coding"]["model"] == "old-m"
    assert data["models"]["coding"] == "custom"
    assert "model" not in data


def test_migrate_project_config_no_flat_keys_is_noop(project_root: Path) -> None:
    cfg_file = _project_config_file(project_root)
    cfg_file.parent.mkdir(parents=True)
    cfg_file.write_text(json.dumps({"compaction_threshold": 55}))
    assert migrate_project_config(project_root) is False
    assert json.loads(cfg_file.read_text()) == {"compaction_threshold": 55}


def test_migrate_project_config_transfers_legacy_without_model_keys(
    project_root: Path,
) -> None:
    """A legacy root-level drcode.json with only non-provider settings is
    still transferred into .drcode/ (the old save-path behavior)."""
    legacy = project_root / "drcode.json"
    legacy.write_text(json.dumps({"compaction_threshold": 33}))
    assert migrate_project_config(project_root) is True
    assert not legacy.exists()
    assert json.loads(_project_config_file(project_root).read_text()) == {
        "compaction_threshold": 33
    }
    # Idempotent: nothing left to transfer.
    assert migrate_project_config(project_root) is False


def test_migrations_run_before_resolution(
    project_root: Path, user_config_dir: Path
) -> None:
    """Full legacy startup: user flat config → catalog defaults, project
    flat config → three custom models; resolution then works as before."""
    config_module.USER_CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    config_module.USER_CONFIG_FILE.write_text(
        json.dumps({"model": "user-m", "base_url": "http://user/v1"})
    )
    cfg_file = _project_config_file(project_root)
    cfg_file.parent.mkdir(parents=True)
    cfg_file.write_text(json.dumps({"model": "flat-m", "base_url": "http://flat/v1"}))
    migrate_user_config()
    migrate_project_config(project_root)
    config = make_config(project_root)
    # The project's custom models beat the fresh catalog defaults.
    for role in AgentRole:
        if role is AgentRole.SUBAGENT:
            continue  # unpinned on purpose — inherits the parent role
        resolved = resolve(config, role)
        assert resolved.model == "flat-m"
        assert resolved.base_url == "http://flat/v1"
    # Without the project migration the catalog defaults would apply.
    cfg_file.unlink()
    config = make_config(project_root)
    for role in AgentRole:
        if role is AgentRole.SUBAGENT:
            continue
        assert resolve(config, role).model == "user-m"


# -- seeding from the project custom models --------------------------------------


def test_seed_from_project_custom_models(project_root: Path) -> None:
    set_project_custom_model(
        project_root,
        AgentRole.CODING,
        CustomModelEntry(
            model="qwen3-coder-30b",
            base_url="http://localhost:8080/v1",
            api_key="key-1",
        ),
    )
    set_project_custom_model(
        project_root,
        AgentRole.TESTER,
        CustomModelEntry(
            model="tester-m",
            base_url="http://localhost:8080/v1",
            api_key="key-1",
        ),
    )
    set_project_custom_model(
        project_root,
        AgentRole.COMPACTION,
        CustomModelEntry(model="cloud-m", base_url="https://api.example.com/v1"),
    )
    store = UserModelsStore()
    catalog, note = load_seeded_catalog(store, project_root=project_root)
    assert not store.path.exists()  # nothing persisted by loading alone
    assert note is not None
    # Same connection → one provider with both models; the other connection
    # → its own provider.
    by_name = {p.name: p for p in catalog.providers}
    local = by_name["localhost"]
    assert {m.id for m in local.models} == {"qwen3-coder-30b", "tester-m"}
    assert local.base_url == "http://localhost:8080/v1"
    assert local.api_key == "key-1"
    cloud = by_name["api.example.com"]
    assert [m.id for m in cloud.models] == ["cloud-m"]
    # Role defaults are never derived from the seed.
    assert catalog.defaults == {}


def test_seed_name_collision_disambiguated(project_root: Path) -> None:
    set_project_custom_model(
        project_root,
        AgentRole.CODING,
        CustomModelEntry(model="m1", base_url="http://host/v1", api_key="a"),
    )
    set_project_custom_model(
        project_root,
        AgentRole.TESTER,
        CustomModelEntry(model="m2", base_url="http://host:9000/v1", api_key="b"),
    )
    catalog, _ = load_seeded_catalog(UserModelsStore(), project_root=project_root)
    names = {p.name for p in catalog.providers}
    assert len(names) == 2
    assert any(name.startswith("host") for name in names)
    # Distinct connections never merge.
    assert {p.api_key for p in catalog.providers} == {"a", "b"}


def test_seed_skipped_without_project_or_flat(project_root: Path) -> None:
    catalog, note = load_seeded_catalog(UserModelsStore())
    assert note is None
    assert catalog.providers == []


def test_provider_and_model_names_reject_slash() -> None:
    """Provider NAMES must not contain '/' (the head of the
    "provider/model" reference format); model ids MAY — a reference is
    split at the first slash, so the id keeps the rest verbatim."""
    with pytest.raises(ValidationError):
        Provider(name="a/b", base_url="http://x/v1")
    # A model id with slashes is legal now.
    ModelEntry(id="a/b")
    Provider(
        name="openrouter", base_url="http://x/v1", models=[ModelEntry(id="llama-3")]
    )


def test_parse_ref_splits_at_first_slash() -> None:
    """The reference format is parsed at the FIRST slash: provider = the
    head, model = the whole tail (slashes allowed)."""
    ref = _parse_ref("prov/deepseek/deepseek-v4-flash-0731")
    assert ref == ModelRef(provider="prov", model="deepseek/deepseek-v4-flash-0731")
    assert str(ref) == "prov/deepseek/deepseek-v4-flash-0731"
    # Degenerate forms still fail.
    assert _parse_ref("no-slash") is None
    assert _parse_ref("/model") is None
    assert _parse_ref("prov/") is None


def test_composite_model_id_roundtrip_and_key(
    project_root: Path, user_config_dir: Path
) -> None:
    """A model id with '/' survives a catalog save/load roundtrip and
    `resolve_model_key` reassembles the full reference."""
    COMPOSITE = "deepseek/deepseek-v4-flash-0731"
    cfg = UserModelsConfig(
        providers=[
            Provider(
                name="prov",
                base_url="http://prov/v1",
                models=[ModelEntry(id=COMPOSITE, max_context_tokens=131072)],
            )
        ],
        defaults={AgentRole.CODING: [ModelRef(provider="prov", model=COMPOSITE)]},
    )
    UserModelsStore().save(cfg)
    loaded = UserModelsStore().load()
    assert loaded == cfg
    assert loaded.providers[0].models[0].id == COMPOSITE
    assert loaded.defaults[AgentRole.CODING] == [
        ModelRef(provider="prov", model=COMPOSITE)
    ]
    # Project slot with the composite id roundtrips through the json too.
    set_project_model(
        project_root, AgentRole.TESTER, ModelRef(provider="prov", model=COMPOSITE)
    )
    slots = load_project_model_slots(project_root)
    assert slots[AgentRole.TESTER] == ModelRef(provider="prov", model=COMPOSITE)
    # Both key paths assemble "<provider>/<composite-id>".
    config = make_config(project_root)
    assert resolve_model_key(config, AgentRole.CODING) == f"prov/{COMPOSITE}"
    assert resolve_model_key(config, AgentRole.TESTER) == f"prov/{COMPOSITE}"
    resolved = resolve(config, AgentRole.TESTER)
    assert resolved.model == COMPOSITE
    assert resolved.base_url == "http://prov/v1"


# -- user catalog store ----------------------------------------------------------


def test_store_save_load_roundtrip(user_config_dir: Path) -> None:
    store = UserModelsStore()
    cfg = UserModelsConfig(
        providers=[
            Provider(name="p", base_url="http://p/v1", models=[ModelEntry(id="m")])
        ],
        defaults={AgentRole.CODING: [ModelRef(provider="p", model="m")]},
    )
    store.save(cfg)
    loaded = UserModelsStore().load()
    assert loaded == cfg
    assert loaded.defaults[AgentRole.CODING] == [ModelRef(provider="p", model="m")]
    assert UserModelsStore().last_warning is None


def test_store_defaults_saved_as_string_lists(user_config_dir: Path) -> None:
    """Each defaults slot is persisted as a list of "provider/model"
    strings (the ordered primary + fallback chain)."""
    store = UserModelsStore()
    cfg = UserModelsConfig(
        providers=[
            Provider(name="p", base_url="http://p/v1", models=[ModelEntry(id="m")])
        ],
        defaults={AgentRole.CODING: [ModelRef(provider="p", model="m")]},
    )
    store.save(cfg)
    data = json.loads(store.path.read_text())
    assert data["defaults"]["coding"] == ["p/m"]


def test_store_loads_legacy_string_defaults(user_config_dir: Path) -> None:
    """The LEGACY single-string per-slot form parses back into a
    one-element ordered chain (backwards-compatible load)."""
    store = UserModelsStore()
    store.path.parent.mkdir(parents=True, exist_ok=True)
    store.path.write_text(
        json.dumps(
            {
                "providers": [
                    {"name": "p", "base_url": "http://p/v1", "models": [{"id": "m"}]}
                ],
                "defaults": {"coding": "p/m", "tester": None},
            }
        )
    )
    loaded = UserModelsStore().load()
    assert loaded.defaults[AgentRole.CODING] == [ModelRef(provider="p", model="m")]
    # A null slot reads as "no chain".
    assert loaded.defaults.get(AgentRole.TESTER) is None
    assert loaded.role_refs(AgentRole.TESTER) == []
    assert UserModelsStore().last_warning is None


def test_store_loads_legacy_object_defaults(user_config_dir: Path) -> None:
    """The pre-string format ({"provider": …, "model": …} objects) still
    loads, so an old models.json survives the format change."""
    store = UserModelsStore()
    store.path.parent.mkdir(parents=True, exist_ok=True)
    store.path.write_text(
        json.dumps(
            {
                "providers": [
                    {"name": "p", "base_url": "http://p/v1", "models": [{"id": "m"}]}
                ],
                "defaults": {
                    "coding": {"provider": "p", "model": "m"},
                },
            }
        )
    )
    loaded = UserModelsStore().load()
    assert loaded.defaults[AgentRole.CODING] == [ModelRef(provider="p", model="m")]
    assert UserModelsStore().last_warning is None


def test_store_corrupt_falls_back_to_bak(user_config_dir: Path) -> None:
    store = UserModelsStore()
    cfg = UserModelsConfig(
        providers=[
            Provider(name="p", base_url="http://p/v1", models=[ModelEntry(id="m")])
        ]
    )
    store.save(cfg)
    # The .bak copy of the previous version only exists from the second
    # save on (nothing to back up on the very first one).
    store.save(cfg)
    store.path.write_text("{corrupted")
    loader = UserModelsStore()
    loaded = loader.load()
    assert loaded.providers[0].name == "p"
    assert loader.last_warning is not None


def test_store_corrupt_without_bak_returns_defaults(
    user_config_dir: Path,
) -> None:
    store = UserModelsStore()
    store.path.parent.mkdir(parents=True, exist_ok=True)
    store.path.write_text("{corrupted")
    loader = UserModelsStore()
    loaded = loader.load()
    assert loaded.providers == []
    assert loaded.defaults == {}
    assert loader.last_warning is not None


def test_store_missing_file_is_empty(user_config_dir: Path) -> None:
    loader = UserModelsStore()
    loaded = loader.load()
    assert loaded.providers == []
    assert loaded.defaults == {}
    assert loader.last_warning is None


# -- seeding from the user-level flat config -------------------------------------


def _write_user_drcode_json(user_config_dir: Path, data: dict[str, object]) -> None:
    import drcode.config as config_module

    config_module.USER_CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    config_module.USER_CONFIG_FILE.write_text(json.dumps(data))


def test_seed_from_user_config_when_models_json_missing(
    user_config_dir: Path,
) -> None:
    _write_user_drcode_json(
        user_config_dir,
        {
            "model": "qwen3-coder-30b",
            "base_url": "http://localhost:8080/v1",
            "api_key": "key-1",
            "health_check_url": "http://localhost:8080/v1/models",
            "max_context_tokens": 131072,
            "max_tokens": 4096,
        },
    )
    store = UserModelsStore()
    catalog, note = load_seeded_catalog(store)
    assert not store.path.exists()  # nothing persisted by loading alone
    assert note is not None
    assert len(catalog.providers) == 1
    provider = catalog.providers[0]
    assert provider.name == "localhost"
    assert provider.base_url == "http://localhost:8080/v1"
    assert provider.api_key == "key-1"
    assert provider.health_check_url == "http://localhost:8080/v1/models"
    assert provider.models == [
        ModelEntry(
            id="qwen3-coder-30b",
            max_context_tokens=131072,
            max_tokens=4096,
        )
    ]


def test_seed_fills_defaults_for_omitted_fields(user_config_dir: Path) -> None:
    _write_user_drcode_json(user_config_dir, {"model": "gpt-4o"})
    catalog, note = load_seeded_catalog(UserModelsStore())
    assert note is not None
    provider = catalog.providers[0]
    assert provider.name == "api.openai.com"
    assert provider.base_url == "https://api.openai.com/v1"
    assert provider.api_key == ""
    assert provider.models[0].max_context_tokens == 200_000
    assert provider.models[0].max_tokens is None


def test_seed_carries_explicit_compaction_threshold(user_config_dir: Path) -> None:
    _write_user_drcode_json(
        user_config_dir,
        {"model": "m1", "compaction_threshold": 65},
    )
    catalog, note = load_seeded_catalog(UserModelsStore())
    assert note is not None
    assert catalog.providers[0].models[0].compaction_threshold == 65


def test_seed_leaves_compaction_threshold_unset_when_absent(
    user_config_dir: Path,
) -> None:
    _write_user_drcode_json(user_config_dir, {"model": "m1"})
    catalog, _ = load_seeded_catalog(UserModelsStore())
    # None = inherit: the flat config keeps applying until the user pins
    # a per-model value in the catalog UI.
    assert catalog.providers[0].models[0].compaction_threshold is None


def test_seed_survives_save(user_config_dir: Path) -> None:
    _write_user_drcode_json(
        user_config_dir, {"model": "m1", "base_url": "http://x:9000/v1"}
    )
    store = UserModelsStore()
    catalog, _ = load_seeded_catalog(store)
    store.save(catalog)
    reloaded = UserModelsStore().load()
    assert reloaded == catalog
    # The seeded provider name has no "/" so it is a valid reference head.
    assert "/" not in reloaded.providers[0].name


def test_seed_skipped_when_models_json_exists(user_config_dir: Path) -> None:
    _write_user_drcode_json(user_config_dir, {"model": "flat-m"})
    store = UserModelsStore()
    # Even an empty-but-existing catalog file is the source of truth.
    store.save(UserModelsConfig())
    catalog, note = load_seeded_catalog(store)
    assert note is None
    assert catalog.providers == []


def test_seed_skipped_without_user_drcode_json(user_config_dir: Path) -> None:
    catalog, note = load_seeded_catalog(UserModelsStore())
    assert note is None
    assert catalog.providers == []


def test_seed_skipped_when_user_config_has_no_model(user_config_dir: Path) -> None:
    _write_user_drcode_json(user_config_dir, {"base_url": "http://x/v1"})
    catalog, note = load_seeded_catalog(UserModelsStore())
    assert note is None
    assert catalog.providers == []


# -- agent guard on save (incident ebe6ba15) ----------------------------------------


def test_save_under_agent_without_explicit_path_raises(
    user_config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DRCODE_TASK_ID", "t1")
    with pytest.raises(ValueError, match="explicit path"):
        UserModelsStore().save(UserModelsConfig())
    # Nothing was written anywhere.
    assert not UserModelsStore().path.exists()


def test_save_under_agent_with_explicit_path_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DRCODE_TASK_ID", "t1")
    target = tmp_path / "models.json"
    catalog = UserModelsConfig(providers=[Provider(name="p", base_url="http://x/v1")])
    written = UserModelsStore(path=target).save(catalog)
    assert written == target
    assert UserModelsStore(path=target).load() == catalog


def test_save_without_agent_marker_unchanged(user_config_dir: Path) -> None:
    # No DRCODE_TASK_ID (conftest strips it): implicit path behaves as before.
    catalog = UserModelsConfig(providers=[Provider(name="p", base_url="http://x/v1")])
    UserModelsStore().save(catalog)
    assert UserModelsStore().load() == catalog


# -- fetch_models ------------------------------------------------------------------


def _transport(handler) -> httpx.MockTransport:
    return httpx.MockTransport(handler)


async def test_fetch_models_canonical_payload() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/models"
        assert request.headers["Authorization"] == "Bearer k"
        return httpx.Response(
            200,
            json={
                "data": [
                    {"id": "a", "max_model_len": 4096},
                    {"id": "b", "context_window": "not-a-number"},
                    {"id": "c", "meta": {"n_ctx": 8192}},
                    {"id": "d"},
                    {"no_id": True},
                ]
            },
        )

    entries = await fetch_models("http://x/v1", "k", _transport=_transport(handler))
    assert [e.id for e in entries] == ["a", "b", "c", "d"]
    assert entries[0].max_context_tokens == 4096
    assert entries[1].max_context_tokens == 200_000
    assert entries[2].max_context_tokens == 8192
    assert entries[3].max_context_tokens == 200_000


async def test_fetch_models_v1_fallback() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        if request.url.path == "/models":
            return httpx.Response(404)
        return httpx.Response(200, json={"data": [{"id": "m"}]})

    entries = await fetch_models("http://x", "", _transport=_transport(handler))
    assert [e.id for e in entries] == ["m"]
    assert seen == ["/models", "/v1/models"]


async def test_fetch_models_auth_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401)

    with pytest.raises(ModelFetchError, match="auth failed"):
        await fetch_models("http://x/v1", "bad", _transport=_transport(handler))


async def test_fetch_models_no_models() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": []})

    with pytest.raises(ModelFetchError):
        await fetch_models("http://x/v1", "", _transport=_transport(handler))


async def test_fetch_models_parses_pricing_block() -> None:
    """A zveno.ai-style `pricing` block (per-token USD, values as strings)
    fills the entry's price fields; entries without pricing keep them
    None — discovery never fails on prices."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": "priced",
                        "pricing": {
                            "prompt": "0.000007346057",
                            "completion": "0.00002",
                            "input_cache_read": "0.000001",
                            "web_search": "0.01",
                        },
                    },
                    {
                        "id": "per-1k",
                        "price_in_per_1k": 10,
                        "price_out_per_1k": "30.5",
                    },
                    {"id": "junk", "pricing": {"prompt": "free", "completion": None}},
                    {"id": "bare"},
                ]
            },
        )

    entries = await fetch_models("http://x/v1", "k", _transport=_transport(handler))
    by_id = {e.id: e for e in entries}
    priced = by_id["priced"]
    assert priced.price_prompt == pytest.approx(0.000007346057)
    assert priced.price_completion == pytest.approx(0.00002)
    assert priced.price_cache_read == pytest.approx(0.000001)
    # Per-1k keys are the fallback, divided by 1000; no cache-read price.
    per_1k = by_id["per-1k"]
    assert per_1k.price_prompt == pytest.approx(0.01)
    assert per_1k.price_completion == pytest.approx(0.0305)
    assert per_1k.price_cache_read is None
    # Junk values drop to None, never break the discovery.
    for entry in (by_id["junk"], by_id["bare"]):
        assert entry.price_prompt is None
        assert entry.price_completion is None
        assert entry.price_cache_read is None


# -- model entry prices --------------------------------------------------------


def test_model_entry_prices_roundtrip(user_config_dir: Path) -> None:
    """Prices survive a catalog save/load and are visible in the json for
    hand editing; an unpriced entry serializes explicit nulls."""
    cfg = UserModelsConfig(
        providers=[
            Provider(
                name="zveno",
                base_url="https://zveno.ai/v1",
                models=[
                    ModelEntry(
                        id="m1",
                        price_prompt=0.000002,
                        price_completion=0.000008,
                        price_cache_read=0.0000005,
                    ),
                    ModelEntry(id="m2"),
                ],
            )
        ]
    )
    UserModelsStore().save(cfg)

    raw = json.loads((user_config_dir / "models.json").read_text())
    m1 = raw["providers"][0]["models"][0]
    assert m1["price_prompt"] == 0.000002
    assert m1["price_completion"] == 0.000008
    assert m1["price_cache_read"] == 0.0000005
    assert raw["providers"][0]["models"][1]["price_prompt"] is None

    loaded = UserModelsStore().load()
    assert loaded == cfg


def test_model_entry_price_junk_does_not_invalidate_catalog(
    user_config_dir: Path,
) -> None:
    """A garbage price in a hand-edited models.json is dropped to None
    (never a ValidationError — that would send the whole catalog to the
    .bak fallback); valid sibling prices load unchanged."""
    user_config_dir.mkdir(parents=True, exist_ok=True)
    (user_config_dir / "models.json").write_text(
        json.dumps(
            {
                "providers": [
                    {
                        "name": "zveno",
                        "base_url": "https://zveno.ai/v1",
                        "models": [
                            {
                                "id": "bad",
                                "price_prompt": "abc",
                                "price_completion": -1,
                                "price_cache_read": [1],
                            },
                            {
                                "id": "good",
                                "price_prompt": "0.000002",
                                "price_completion": 8e-6,
                            },
                        ],
                    }
                ]
            }
        )
    )
    store = UserModelsStore()
    loaded = store.load()
    assert store.last_warning is None
    bad, good = loaded.providers[0].models
    assert bad.price_prompt is None
    assert bad.price_completion is None
    assert bad.price_cache_read is None
    assert good.price_prompt == pytest.approx(0.000002)
    assert good.price_completion == pytest.approx(8e-6)
    assert good.price_cache_read is None


# -- reasoning effort / thinking budget knobs -----------------------------------


def test_model_entry_reasoning_knobs_coercion() -> None:
    """The knob fields are TOLERANT: case-insensitive levels, the "off"
    sentinel ("none" as a synonym), numeric-string budgets; junk degrades
    to None — never a ValidationError (a bad hand-edited models.json must
    not invalidate the whole catalog)."""
    entry = ModelEntry(id="m", reasoning_effort="  HIGH ")
    assert entry.reasoning_effort == "high"
    assert (
        ModelEntry.model_validate(
            {"id": "m", "thinking_budget": " 8192 "}
        ).thinking_budget
        == 8192
    )
    assert ModelEntry(id="m", reasoning_effort="none").reasoning_effort == "off"
    assert ModelEntry(id="m", reasoning_effort="OFF").reasoning_effort == "off"
    # Runtime-junk must be fed through model_validate: the field types are
    # int | None / str | None, so the before-coercers' tolerance is only
    # observable for values pyright would reject as constructor kwargs.
    junk = ModelEntry.model_validate(
        {
            "id": "m",
            "reasoning_effort": "yolo",
            "thinking_budget": " 8192 ",
        }
    )
    assert junk.reasoning_effort is None
    assert junk.thinking_budget == 8192
    assert (
        ModelEntry.model_validate(
            {"id": "m", "reasoning_effort": 42, "thinking_budget": "junk"}
        ).reasoning_effort
        is None
    )
    assert (
        ModelEntry.model_validate({"id": "m", "thinking_budget": True}).thinking_budget
        is None
    )
    assert ModelEntry(id="m", reasoning_effort="").reasoning_effort is None
    assert ModelEntry(id="m", thinking_budget=0).thinking_budget is None
    assert ModelEntry(id="m", thinking_budget=-5).thinking_budget is None
    assert ModelEntry(id="m").reasoning_effort is None
    assert ModelEntry(id="m").thinking_budget is None


def test_custom_model_entry_reasoning_knobs_coercion() -> None:
    """The custom-model copies coerce the same way."""
    custom = CustomModelEntry(
        model="m", base_url="http://localhost:9/v1", reasoning_effort="Low"
    )
    assert custom.reasoning_effort == "low"
    assert custom.thinking_budget is None


def test_resolve_entry_reasoning_knobs_ride_with_the_model(
    project_root: Path, catalog: UserModelsConfig
) -> None:
    """The entry's effort/budget land in the resolved config of EVERY role
    the model serves — like the token caps."""
    entry = catalog.providers[0].models[0]
    entry.reasoning_effort = "medium"
    entry.thinking_budget = 4096
    write_user_catalog(catalog, project_root)
    set_project_model(
        project_root,
        AgentRole.TESTER,
        ModelRef(provider="local-swap", model="qwen3-coder-30b"),
    )
    config = make_config(project_root, model="flat-m")
    resolved = resolve(config, AgentRole.TESTER)
    assert resolved.reasoning_effort == "medium"
    assert resolved.thinking_budget == 4096
    # A model without the knobs keeps thinking_budget unset; the effort
    # falls back to the role's built-in default (research=medium).
    set_project_model(
        project_root, AgentRole.RESEARCH, ModelRef(provider="local-swap", model="small")
    )
    bare = resolve(config, AgentRole.RESEARCH)
    assert bare.reasoning_effort == "medium"
    assert bare.thinking_budget is None


def test_resolve_custom_model_reasoning_knobs(project_root: Path) -> None:
    """A custom connection carries its own knobs into the resolution."""
    set_project_custom_model(
        project_root,
        AgentRole.CODING,
        CustomModelEntry(
            model="m",
            base_url="http://localhost:9/v1",
            reasoning_effort="low",
            thinking_budget=2048,
        ),
    )
    resolved = resolve(make_config(project_root), AgentRole.CODING)
    assert resolved.reasoning_effort == "low"
    assert resolved.thinking_budget == 2048


def _set_role_reasoning_effort(project_root: Path, role: AgentRole, value: str) -> None:
    from drcode.settings import ProjectSettingsStore

    store = ProjectSettingsStore(project_root)
    settings = store.load()
    settings.role_reasoning_effort[role.value] = value
    store.save(settings)


def test_resolve_role_reasoning_effort_beats_entry(
    project_root: Path, catalog: UserModelsConfig
) -> None:
    """The per-role project setting is the most specific layer: it beats
    the catalog entry's effort; the "off" sentinel works as the explicit
    opt-out; other roles keep the entry's value."""
    catalog.providers[0].models[0].reasoning_effort = "high"
    write_user_catalog(catalog, project_root)
    set_project_model(
        project_root,
        AgentRole.TESTER,
        ModelRef(provider="local-swap", model="qwen3-coder-30b"),
    )
    config = make_config(project_root)
    assert resolve(config, AgentRole.TESTER).reasoning_effort == "high"
    _set_role_reasoning_effort(project_root, AgentRole.TESTER, "LOW")
    assert resolve(config, AgentRole.TESTER).reasoning_effort == "low"
    _set_role_reasoning_effort(project_root, AgentRole.TESTER, "off")
    assert resolve(config, AgentRole.TESTER).reasoning_effort == "off"
    # Only the tester role is overridden; coding falls back to its
    # built-in default (the tester's project override doesn't leak).
    set_project_model(
        project_root, AgentRole.CODING, ModelRef(provider="local-swap", model="small")
    )
    assert resolve(config, AgentRole.CODING).reasoning_effort == "high"


def test_role_reasoning_effort_validator_drops_junk(project_root: Path) -> None:
    """A stray key or an unknown value in settings.json is dropped, the
    rest of the map survives."""
    from drcode.settings import ProjectSettingsStore

    path = ProjectSettingsStore(project_root).path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "role_reasoning_effort": {
                    "coding": "low",
                    "typo_role": "high",
                    "tester": "banana",
                    "resolver": 3,
                }
            }
        ),
        encoding="utf-8",
    )
    settings = ProjectSettingsStore(project_root).load()
    assert settings.role_reasoning_effort == {"coding": "low"}


def test_role_default_reasoning_effort_bottom_layer(
    project_root: Path, catalog: UserModelsConfig
) -> None:
    """With no catalog entry effort and no role_reasoning_effort, each
    serving role resolves to its built-in default (coding=high,
    tester/research/resolver=medium) and the derived max_tokens follows
    (high → 32768, medium → 16384); COMPACTION stays unset (the utility
    agents' "low" default applies downstream)."""
    for role in (
        AgentRole.CODING,
        AgentRole.TESTER,
        AgentRole.RESEARCH,
        AgentRole.RESOLVER,
        AgentRole.COMPACTION,
    ):
        set_project_model(
            project_root, role, ModelRef(provider="local-swap", model="small")
        )
    config = make_config(project_root)
    coding = resolve(config, AgentRole.CODING)
    assert coding.reasoning_effort == "high"
    assert coding.max_tokens == 32768
    for role in (AgentRole.TESTER, AgentRole.RESEARCH, AgentRole.RESOLVER):
        resolved = resolve(config, role)
        assert resolved.reasoning_effort == "medium", role
        assert resolved.max_tokens == 16384, role
    compaction = resolve(config, AgentRole.COMPACTION)
    assert compaction.reasoning_effort is None
    assert compaction.max_tokens == 8192


def test_role_default_effort_beaten_by_upper_layers(
    project_root: Path, catalog: UserModelsConfig
) -> None:
    """The layering above the built-in default: the catalog entry's effort
    beats it, the project role setting beats both, and an explicit "off"
    on either upper layer suppresses the field entirely (the derived cap
    falls back to 8192)."""
    set_project_model(
        project_root, AgentRole.CODING, ModelRef(provider="local-swap", model="small")
    )
    config = make_config(project_root)
    # The entry's explicit "off" also beats the default.
    catalog.providers[0].models[1].reasoning_effort = "off"
    write_user_catalog(catalog, project_root)
    assert resolve(config, AgentRole.CODING).reasoning_effort == "off"
    catalog.providers[0].models[1].reasoning_effort = "low"
    write_user_catalog(catalog, project_root)
    resolved = resolve(config, AgentRole.CODING)
    assert resolved.reasoning_effort == "low"
    assert resolved.max_tokens == 8192
    _set_role_reasoning_effort(project_root, AgentRole.CODING, "high")
    assert resolve(config, AgentRole.CODING).reasoning_effort == "high"
    _set_role_reasoning_effort(project_root, AgentRole.CODING, "off")
    resolved = resolve(config, AgentRole.CODING)
    assert resolved.reasoning_effort == "off"
    assert resolved.max_tokens == 8192


def test_role_default_effort_inheritance_and_subagent(
    project_root: Path, catalog: UserModelsConfig
) -> None:
    """The RESEARCH→CODING fallback (`resolve_effective`) carries the
    coding role's built-in default; an own SUBAGENT slot gets NO built-in
    default (the pseudo-role is absent from the map — the inherited case
    rides the ordinary resolve of the parent role)."""
    set_project_model(
        project_root, AgentRole.CODING, ModelRef(provider="local-swap", model="small")
    )
    config = make_config(project_root)
    fallback = resolve_effective(config, AgentRole.RESEARCH)
    assert fallback.model == "small"
    assert fallback.reasoning_effort == "high"
    assert fallback.max_tokens == 32768
    set_project_model(
        project_root, AgentRole.SUBAGENT, ModelRef(provider="local-swap", model="small")
    )
    sub = resolve(config, AgentRole.SUBAGENT)
    assert sub.reasoning_effort is None
    assert sub.max_tokens == 8192


def test_utility_effort_config_defaults_low() -> None:
    """Tool-less utility agents default to "low"; an explicit value
    (including "off") always wins; the budget is never touched."""
    from drcode.providers import utility_effort_config

    config = make_config(Path("/tmp/unused"))
    forced = utility_effort_config(config)
    assert forced.reasoning_effort == "low"
    assert forced.thinking_budget is None
    # The input config is not mutated.
    assert config.reasoning_effort is None
    assert (
        utility_effort_config(
            make_config(Path("/tmp/unused"), reasoning_effort="high")
        ).reasoning_effort
        == "high"
    )
    assert (
        utility_effort_config(
            make_config(Path("/tmp/unused"), reasoning_effort="off")
        ).reasoning_effort
        == "off"
    )


# -- the shared chain-role set -------------------------------------------------


def test_chain_roles_excludes_subagent() -> None:
    """The fallback chains are edited for every agent role but the
    SUBAGENT pseudo-role (it inherits the parent run's model) — the
    single definition the TUI chains dialog and the web chains editor
    both consume."""
    from drcode.providers import CHAIN_ROLES, MAX_ROLE_DEFAULTS

    assert [role.value for role in CHAIN_ROLES] == [
        "coding",
        "research",
        "tester",
        "compaction",
        "resolver",
    ]
    assert MAX_ROLE_DEFAULTS == 3
