"""Settings actions layer — navigation and project preferences.

The navigation actions (focus sidebar/input, archive search), the
"Project environment…" / "Agent runtime…" dialogs and the atomic
application of their drafts (workflow preset fields, task isolation,
worktrees, retention, the per-role git policies, dev rounds, stall
nudge, keep-awake, subagents, web fetch, ESC-stop behavior), the
custom-workflow status, the GitHub/notifications/voice dialogs plus the
GitHub sync scheduler, and the theme picker.

Split out of :mod:`drcode.tui.actions` — see the composition in
``ActionsLayer``.
"""

from __future__ import annotations

import time

from textual.command import (
    CommandPalette,
)

from ..github import (
    GitHubClient,
    GitHubError,
    sync_issues,
)
from ..settings import (
    PrinciplesRegistrySummary,
    ProjectSettings,
    SubagentUsageSummary,
)
from ..workflow import (
    CODER_INSTRUCTIONS_FILE,
    RESEARCHER_INSTRUCTIONS_FILE,
    TESTER_INSTRUCTIONS_FILE,
    load_git_workflow,
    load_role_instructions,
)
from .command_providers import (
    SettingsPalette,
    ThemeOptionsProvider,
)
from .github_dialog import GitHubSettingsDialog, GitHubSetup
from .notifications_dialog import NotificationsDialog, NotificationsSetup
from .state import DrCodeState
from .voice_dialog import VoiceSettingsDialog, VoiceSetup


class SettingsLayer(DrCodeState):
    def action_focus_sidebar(self) -> None:
        self.sidebar.focus()

    def action_focus_input(self) -> None:
        # The new-task form replaces the chat input while it is open: the
        # hidden chat editor must not steal focus (a focused display:none
        # widget swallows typing into nowhere).
        if self._new_task_mode:
            self.new_task_input.focus()
        else:
            self.chat_input.focus()

    def action_search_tasks(self) -> None:
        """Open the task-archive search dialog (Ctrl+F).

        The dialog receives the MAIN checkout's task storage root
        (`manager.storage.root`) — under worktree isolation the task files
        live in the main checkout's `.drcode/tasks/`, never in a task
        worktree (see the note in drcode.task_search's docstring)."""
        if (
            self.package_drift_guard()
        ):  # lazy import below, see action_open_project_environment
            return
        from .search_dialog import SearchDialog

        self.push_screen(SearchDialog(self.manager.storage.root))

    def action_task_statistics(self) -> None:
        """Open the combined statistics dialog (Ctrl+G, Settings →
        "Statistics…").

        Reads `<main checkout>/.drcode/stats.json` fresh in the dialog's
        own worker thread — the manager's in-memory store is deliberately
        not consulted, a pure read must not race the pipeline's writes.
        The token-usage tab shares the app's single UsageStore instance
        (the pipeline's write side) as a read-only viewer."""
        if (
            self.package_drift_guard()
        ):  # lazy import below, see action_open_project_environment
            return
        from .stats_dialog import StatsDialog

        self.push_screen(StatsDialog(self.manager.storage.root, self._usage_store))

    def action_settings(self) -> None:
        """Open the Settings modal (the command palette, Ctrl+S)."""
        if isinstance(self.screen, CommandPalette):
            return
        self.push_screen(SettingsPalette(id="--command-palette"))

    def _apply_settings_side_effects(self) -> None:
        """The shared tail of EVERY task-settings mutation — run after
        the atomic dialog application (``action_apply_task_settings``)
        or any direct settings flip (e.g. the keep-awake toggle in
        tests): re-run the pipeline gate (verification / preset changes
        can complete tasks waiting for testing, a raised parallel limit
        can start waiting tasks) and re-evaluate the keep-awake
        assertion."""
        self._advance()
        self._update_keepawake()

    def action_apply_task_settings(self, draft: ProjectSettings) -> None:
        """Apply an accepted task-settings draft ATOMICALLY (either
        dialog — ProjectEnvironmentDialog or AgentRuntimeDialog — hands
        back the same shape): persist once, then run the shared side
        effects (see `_apply_settings_side_effects`). The draft is a
        deep copy made by
        the dialog; it is merged into the LIVE settings object in place
        (TaskEnvironment holds the same instance)."""
        from .task_settings_dialog import copy_task_settings

        copy_task_settings(self.settings, draft)
        self.settings_store.save(self.settings)
        if self.task_env.active:
            # The dialog can switch task isolation ON mid-session — make
            # the header's unmerged-work counter work without a restart:
            # at mount it may still have been off, so on_mount skipped the
            # registration (idempotent, see _ensure_unmerged_tracking).
            self._ensure_unmerged_tracking()
        self.notify(
            "Task settings applied",
            title="Project settings",
            timeout=4,
        )
        self._apply_settings_side_effects()
        # The dialog can flip the MCP server toggle — reconcile the
        # embedded service (a no-op when the setting is unchanged).
        self._sync_mcp_server()

    def _task_settings_done(self, result: ProjectSettings | None) -> None:
        if result is None:
            return  # ESC / Cancel — nothing persisted, nothing replayed.
        self.action_apply_task_settings(result)

    def _subagent_usage_summary(self) -> SubagentUsageSummary | None:
        """delegate_research usage counts for the "enabled but never
        used" hint — read once at dialog-open time (they cannot change
        mid-dialog); None when the stats are not readable."""
        try:
            total, recent = self.manager.stats.subagent_usage()
        except Exception:  # noqa: BLE001 - a stats problem must not block settings
            return None
        return SubagentUsageSummary(total_spawns=total, recent_spawns=recent)

    def action_open_project_environment(self) -> None:
        """Open the "Project environment…" dialog: the project
        INFRASTRUCTURE preferences (workflow preset, task isolation,
        worktrees, retention, git policies, keep-awake, the MCP server
        and the principles digest) in one modal form with live coupling
        hints and atomic Apply. Runs as the callback of a palette entry —
        the palette has already dismissed itself by the time this
        executes, so pushing the dialog is safe."""
        if isinstance(self.screen, CommandPalette):
            return
        # Lazy import below: after an on-disk rebuild/upgrade it would
        # read the replaced files (zlib.error in a frozen bundle) — the
        # guard toasts the drift and refuses instead of crashing the app.
        if self.package_drift_guard():
            return
        from .task_settings_dialog import ProjectEnvironmentDialog

        self.push_screen(
            ProjectEnvironmentDialog(
                self.settings,
                principles_registry=self._principles_registry_summary(),
            ),
            self._task_settings_done,
        )

    def action_open_agent_runtime(self) -> None:
        """Open the "Agent runtime…" dialog: the RUNTIME behavior
        preferences (subagents, web fetch, code index, context
        management, testing, agent behavior) plus the per-role skills
        enablement tab, in one modal form with live coupling hints and
        atomic Apply. Runs as the callback of a palette entry — the
        palette has already dismissed itself by the time this executes,
        so pushing the dialog is safe."""
        if isinstance(self.screen, CommandPalette):
            return
        if self.package_drift_guard():  # see action_open_project_environment
            return
        from .task_settings_dialog import AgentRuntimeDialog

        self.push_screen(
            AgentRuntimeDialog(
                self.settings,
                subagent_usage=self._subagent_usage_summary(),
            ),
            self._task_settings_done,
        )

    def _principles_registry_summary(self) -> PrinciplesRegistrySummary:
        """Per-status counts of the live principle registry for the
        Project-environment dialog's principles hints (a read-only view
        of `manager.principles`)."""
        from ..models import PrincipleStatus

        counts = dict.fromkeys(PrincipleStatus, 0)
        for principle in self.manager.principles.principles.values():
            counts[principle.status] += 1
        return PrinciplesRegistrySummary(
            proposed=counts[PrincipleStatus.PROPOSED],
            accepted=counts[PrincipleStatus.ACCEPTED],
            under_review=counts[PrincipleStatus.UNDER_REVIEW],
            deprecated=counts[PrincipleStatus.DEPRECATED],
        )

    def workflow_info_lines(self) -> list[str]:
        """The lines describing the custom team workflow's state: which
        layers are active and where their files live. Shown in the
        Task-settings dialog's bottom info block. The workflow is enabled
        by file presence alone; there is nothing to toggle."""
        parts: list[str] = []
        # Custom layers are shown only when their files actually exist —
        # absent files would just be noise ("not present" lines for
        # nothing the team set up).
        if load_git_workflow(self.project_root) is not None:
            parts.append("Git rules: .drcode/git-workflow.md — present")
        for role_file in (
            CODER_INSTRUCTIONS_FILE,
            RESEARCHER_INSTRUCTIONS_FILE,
            TESTER_INSTRUCTIONS_FILE,
        ):
            if load_role_instructions(self.project_root, role_file) is not None:
                parts.append(
                    f"Instructions: .drcode/instructions/{role_file} — present"
                )
        hooks = self.workflow
        if hooks is None:
            # The workflow layer is off entirely — nothing to show, and
            # the security warning is only relevant when the file exists.
            pass
        elif hooks.load_error:
            parts.append(
                f"Hooks: .drcode/workflow.py — unparseable ({hooks.load_error})"
            )
            parts.append(
                "Security: .drcode/workflow.py is arbitrary code running with "
                "your user permissions — never trust it from a repository you "
                "did not author."
            )
        else:
            defined = ", ".join(hooks.defined_hooks()) or "no hook functions defined"
            parts.append(f"Hooks: .drcode/workflow.py — {defined}")
            parts.append(
                "Security: .drcode/workflow.py is arbitrary code running with "
                "your user permissions — never trust it from a repository you "
                "did not author."
            )
        return parts

    def action_change_github(self) -> None:
        """GitHub-integration dialog, opened from the Settings entry
        ("GitHub integration: on/off"). Collects the token, repository,
        sync interval and the enable switch; Save persists the values into
        the project settings regardless of the connection status shown in
        the dialog."""
        if isinstance(self.screen, CommandPalette):
            return
        self.push_screen(
            GitHubSettingsDialog(
                enabled=self.settings.github_enabled,
                token=self.settings.github_token,
                repo=self.settings.github_repo,
                interval=self.settings.github_sync_interval,
            ),
            self._github_settings_done,
        )

    def _github_settings_done(self, setup: GitHubSetup | None) -> None:
        if setup is None:
            return
        self.settings.github_enabled = setup.enabled
        self.settings.github_token = setup.token
        self.settings.github_repo = setup.repo
        self.settings.github_sync_interval = setup.interval
        self.settings_store.save(self.settings)
        self.notify(
            f"GitHub integration: {'on' if setup.enabled else 'off'}"
            + (
                f" ({setup.repo}, every {setup.interval.label})"
                if setup.enabled and setup.repo
                else ""
            ),
            title="Project settings",
            timeout=4,
        )
        if setup.enabled:
            # A fresh save (or just turning it on) triggers a sync cycle
            # right away; the schedule then continues by the interval.
            self._github_next_sync = time.monotonic()
            self._poll_github_sync()
        self.refresh_status()

    # -- notifications (ntfy.sh) -----------------------------------------------

    def action_change_notifications(self) -> None:
        """Notifications dialog, opened from the Settings entry
        ("Notifications: on/off"). Collects the enable switch and the
        ntfy.sh topic; Save persists the values into the project settings
        and fires a test notification when the feature is turned on, so the
        user can immediately check the subscription on the phone."""
        if isinstance(self.screen, CommandPalette):
            return
        self.push_screen(
            NotificationsDialog(
                enabled=self.settings.notifications_enabled,
                topic=self.settings.ntfy_topic,
            ),
            self._notifications_settings_done,
        )

    def _notifications_settings_done(self, setup: NotificationsSetup | None) -> None:
        if setup is None:
            return
        self.settings.notifications_enabled = setup.enabled
        self.settings.ntfy_topic = setup.topic
        self.settings_store.save(self.settings)
        self.notify(
            f"Notifications: {'on' if setup.enabled else 'off'}"
            + (f" (ntfy.sh/{setup.topic})" if setup.enabled and setup.topic else ""),
            title="Project settings",
            timeout=4,
        )
        if setup.enabled and setup.topic:
            # A test push right away: the user sees the channel works (or
            # that the topic is wrong) without waiting for a real event.
            self.notifier.notify(
                "DrCode: notifications enabled",
                f'Project "{self.project_root.name}": test '
                "notification — the channel works.",
                tags=["bell"],
            )

    # -- voice (ASR dictation + TTS announcements) ------------------------------

    @property
    def voice_dictation_configured(self) -> bool:
        """Whether push-to-talk (ctrl+b) actually works: an audio-API base
        URL and an ASR model are set (everything empty = voice off). Drives
        the hint lines under the inputs: a dictation that can only answer
        with the "not configured" toast is not advertised."""
        s = self.settings
        return bool(s.voice_api_url.strip() and s.voice_asr_model.strip())

    def voice_status_label(self) -> str:
        """Short status of the voice features for the Settings entry:
        which halves are configured (dictation needs an ASR model,
        announcements a TTS model; an empty base URL switches everything
        off)."""
        s = self.settings
        if not s.voice_api_url.strip():
            return "off"
        parts: list[str] = []
        if s.voice_asr_model.strip():
            parts.append("dictation")
        if s.voice_tts_model.strip():
            parts.append("announcements")
        return ", ".join(parts) if parts else "not configured"

    def action_change_voice(self) -> None:
        """Voice settings dialog, opened from the Settings entry
        ("Voice…"). Collects the audio-API connection, the ASR/TTS models
        and the announcement checkboxes; Save persists the values into the
        project settings. The API key field is pre-filled from the
        user-catalog provider whose host matches the audio URL."""
        if isinstance(self.screen, CommandPalette):
            return
        if (
            self.package_drift_guard()
        ):  # PEP 562 attr import reads voice/config.py from disk
            return
        from ..voice import catalog_api_key_for_host

        settings = self.settings
        api_url = settings.voice_api_url
        self.push_screen(
            VoiceSettingsDialog(
                api_url=api_url,
                api_key=settings.voice_api_key,
                # Prefill the key only while the user has not stored their
                # own: after that the explicit value wins on every open.
                catalog_api_key=(
                    "" if settings.voice_api_key else catalog_api_key_for_host(api_url)
                ),
                asr_model=settings.voice_asr_model,
                tts_model=settings.voice_tts_model,
                tts_voice=settings.voice_tts_voice,
                tts_completed=settings.voice_tts_completed,
                tts_tester_failed=settings.voice_tts_tester_failed,
                tts_queue_empty=settings.voice_tts_queue_empty,
                tts_clarification=settings.voice_tts_clarification,
                language=settings.voice_language,
            ),
            self._voice_settings_done,
        )

    def _voice_settings_done(self, setup: VoiceSetup | None) -> None:
        if setup is None:
            return
        self.settings.voice_api_url = setup.api_url
        self.settings.voice_api_key = setup.api_key
        self.settings.voice_asr_model = setup.asr_model
        self.settings.voice_tts_model = setup.tts_model
        self.settings.voice_tts_voice = setup.tts_voice
        self.settings.voice_tts_completed = setup.tts_completed
        self.settings.voice_tts_tester_failed = setup.tts_tester_failed
        self.settings.voice_tts_queue_empty = setup.tts_queue_empty
        self.settings.voice_tts_clarification = setup.tts_clarification
        self.settings.voice_language = setup.language
        self.settings_store.save(self.settings)
        enabled = bool(setup.api_url and (setup.asr_model or setup.tts_model))
        self.notify(
            f"Voice: {'on' if enabled else 'off'}",
            title="Project settings",
            timeout=4,
        )
        # The input hint lines advertise ctrl+b only while dictation is
        # configured — refresh both of them after a settings change.
        self._render_chat_hint()

    # -- GitHub Issues sync ----------------------------------------------------

    def _poll_github_sync(self) -> None:
        """Scheduler tick (every 30s): when the integration is enabled and
        the configured interval has elapsed, run one sync cycle. The next
        slot is stamped at attempt time, so a failing cycle (bad token,
        unreachable GitHub) retries on the next interval instead of
        hammering the API."""
        if not (
            self.settings.github_enabled
            and self.settings.github_token
            and self.settings.github_repo
        ):
            return
        if time.monotonic() < self._github_next_sync:
            return
        self._github_next_sync = (
            time.monotonic() + self.settings.github_sync_interval.hours * 3600
        )
        self.run_worker(self._github_sync(), exclusive=True, group="github-sync")

    async def _github_sync(self) -> None:
        client = GitHubClient(self.settings.github_token, self.settings.github_repo)
        self._github_syncing = True
        try:
            try:
                imported, skipped = await sync_issues(
                    self.manager, client, self._github_state
                )
            except GitHubError as e:
                self._github_last_error = str(e)
                self.notify(
                    f"GitHub sync failed: {e}",
                    title="GitHub integration",
                    severity="warning",
                    timeout=8,
                )
                return
            self._github_last_error = None
            self._github_state_store.save(self._github_state)
            # Every successful cycle is reported (with the counts of what
            # was taken into the local task store), not only the cycles
            # that imported something: a silent "nothing new" sync is also
            # an event the user asked to be told about.
            self.notifier.github_sync(imported, skipped)
            if imported or skipped:
                self.notify(
                    f"GitHub sync: {imported} new task(s) imported, {skipped} skipped",
                    title="GitHub integration",
                    timeout=6,
                )
                if imported:
                    self.refresh_sidebar()
                    # New tasks enter the pipeline (testing backlog first).
                    self._advance()
        finally:
            self._github_syncing = False

    def action_change_theme(self) -> None:
        """Theme picker, opened from the Settings palette ("Theme" command).

        The stock App.action_change_theme pushes a full-width CommandPalette;
        reuse the narrowed SettingsPalette instead so the theme list has the
        same width as the Settings modal.
        """
        if isinstance(self.screen, CommandPalette):
            return
        self.push_screen(
            SettingsPalette(
                id="--theme-palette",
                providers=[ThemeOptionsProvider],
                placeholder="Search for themes…",
                classes="theme-palette",
            )
        )
