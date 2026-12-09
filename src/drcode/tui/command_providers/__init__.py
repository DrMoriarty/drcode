"""Command-palette providers, split by domain.

Re-exports the full public surface of the former single-module
``tui/command_providers.py`` so existing imports
(``from drcode.tui.command_providers import X``) keep working unchanged.

Modules:
- ``base`` — SpacedCommandList, the shared widgets and the declarative
  ``CommandListProvider`` base (``CommandEntry`` lists);
- ``settings`` — the Settings palette, its sub-menus, main-menu entry
  providers and per-preference option providers;
- ``models`` — per-role model pickers;
- ``themes`` — the theme picker.
"""

from .base import CommandEntry, CommandListProvider, SpacedCommandList
from .models import ProjectModelSettingsCommandProvider, role_model_options_provider
from .settings import (
    WORKFLOW_PRESETS,
    AgentChainsCommandProvider,
    AgentRuntimeCommandProvider,
    ModelCatalogCommandProvider,
    ModelSettingsCommandProvider,
    ModelSettingsPalette,
    ProjectEnvironmentCommandProvider,
    ProjectSettingsCommandsProvider,
    ServiceCommandsProvider,
    SettingsPalette,
    WorkflowPreset,
    workflow_preset_for,
)
from .themes import ThemeOptionsProvider

__all__ = [
    "WORKFLOW_PRESETS",
    "AgentChainsCommandProvider",
    "AgentRuntimeCommandProvider",
    "CommandEntry",
    "CommandListProvider",
    "ModelCatalogCommandProvider",
    "ModelSettingsCommandProvider",
    "ModelSettingsPalette",
    "ProjectEnvironmentCommandProvider",
    "ProjectModelSettingsCommandProvider",
    "ProjectSettingsCommandsProvider",
    "ServiceCommandsProvider",
    "SettingsPalette",
    "SpacedCommandList",
    "ThemeOptionsProvider",
    "WorkflowPreset",
    "role_model_options_provider",
    "workflow_preset_for",
]
