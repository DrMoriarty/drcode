"""Voice settings dialog (ASR dictation + TTS announcements).

Opened from the Settings palette ("Voice…"). The form collects:

- the OpenAI-compatible audio-API base URL (default:
  ``https://provider.ru/v1`` — deliberately NOT the chat provider's
  base URL, gateways serve audio on their own route),
- the API key (pre-filled from the user-catalog provider whose host
  matches the audio URL; can be overridden),
- the ASR model id (full id, e.g. ``gigaam_rnnt_v3_e2e``),
- the TTS model id + speaker voice,
- the announcement language (Russian/English; the dialog preselects the
  stored value, or the terminal locale's language when nothing is stored),
- four boolean toggles (the shared flat ``ToggleRow`` — the Task-settings
  look): which events to voice-announce (task completed,
  tester failure, needs clarification, empty queue).

"Check" probes ``GET /models`` in a worker thread; when it succeeds and a
TTS model is set, the confirmation phrase (from
:data:`CHECK_PASSED_PHRASES`) is synthesized and played in a background
thread. Save persists everything
into the project settings (``<project>/.drcode/settings.json``); ESC — close
without saving. Everything empty = the voice features are off.
"""

from __future__ import annotations

import asyncio
import sys
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Input, RadioButton, Select, Static

if TYPE_CHECKING:
    from ..voice.client import VoiceClient  # noqa: TC004
    from ..voice.playback import play_wav  # noqa: TC004
    from ..voice.synth import VoiceConfig
from .changed_highlight import CHANGED_CSS, ChangedHighlightMixin
from .toggle_row import ToggleRow

# Voice names resolve lazily (the voice package must not pull the native
# PortAudio lib at import time). They are module attributes via PEP 562 and
# cached as globals — a test monkeypatching `voice_dialog.VoiceClient` /
# `voice_dialog.play_wav` keeps working, provided the methods call
# `_ensure_voice_names()` first (a local import would bypass the
# monkeypatched attribute).
_LAZY_VOICE_NAMES = ("VoiceClient", "play_wav")


def __getattr__(name: str) -> Any:
    if name in _LAZY_VOICE_NAMES:
        from .. import voice

        value = getattr(voice, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _ensure_voice_names() -> None:
    for _name in _LAZY_VOICE_NAMES:
        if _name not in globals():
            __getattr__(_name)


def _voice():
    from .. import voice

    return voice


_VOICE_URLS = {
    "transcriptions": "/audio/transcriptions",
    "speech": "/audio/speech",
}

# The announcement-language dropdown: exactly two options ("ru" and "en";
# a stored empty value reads as the terminal-derived default).
LANGUAGE_OPTIONS: list[tuple[str, str]] = [
    ("Russian", "ru"),
    ("English", "en"),
]

# Spoken on a successful connection check when a TTS model is present:
# the same phrase the pipeline announcements use, so the user hears the
# familiar announcer voice confirming the setup — in the language picked
# in the dialog.
CHECK_PASSED_PHRASES: dict[str, str] = {
    "ru": "Проверка голосового соединения пройдена, всё хорошо",
    "en": "Voice connection check passed, everything is fine",
}

# Kept for backwards compatibility (the Russian default phrase).
CHECK_PASSED_PHRASE = CHECK_PASSED_PHRASES["ru"]


@dataclass
class VoiceSetup:
    """Values collected by the dialog (handed back to the app on Save)."""

    api_url: str
    api_key: str
    asr_model: str
    tts_model: str
    tts_voice: str
    tts_completed: bool
    tts_tester_failed: bool
    tts_queue_empty: bool
    tts_clarification: bool
    language: str


class VoiceSettingsDialog(ChangedHighlightMixin, ModalScreen[VoiceSetup | None]):
    """Modal form: audio API connection, ASR/TTS models, announcement
    checkboxes, connection check, Save / ESC-to-cancel."""

    BINDINGS: ClassVar = [
        Binding("escape", "cancel", "Close", priority=True),
    ]

    DEFAULT_CSS = (
        CHANGED_CSS
        + """
    VoiceSettingsDialog {
        align: center middle;
    }
    #voice-dialog {
        width: 78;
        max-width: 95%;
        height: auto;
        max-height: 90%;
        padding: 1 2;
        background: $panel;
        border: thick $accent;
        overflow-y: auto;
    }
    #voice-title { color: $text; margin-bottom: 1; text-style: bold; }
    #voice-note { color: $text-disabled; }
    .voice-label {
        width: auto;
        margin-top: 0; /* compact widgets need no border-spacing */
        color: $text-muted;
        text-style: bold;
    }
    /* Compact form widgets are 1 line tall (see DrCodeApp.CSS). */
    #voice-url, #voice-key, #voice-asr, #voice-tts-model, #voice-tts-voice {
        height: 1;
    }
    #voice-lang {
        height: auto;
        width: 30;
    }
    /* TTS voice + announcement language share one row to save vertical
       space; each half is a label-above-widget column. */
    .voice-pair { height: auto; }
    .voice-pair > Vertical { width: auto; height: auto; }
    .voice-pair .voice-label { margin-top: 0; }
    #voice-tts-voice { width: 30; }
    /* Pinned footer (dock survives the dialog's scroll): a right-aligned
       vertical column — status line, esc hint, then Check with Save at the
       very bottom (pressed to the window's bottom edge) — all always
       visible even when the form above is clipped/scrolling. Same shape
       as #mc-btn-col in model_setup_app. */
    #voice-footer {
        dock: bottom;
        height: auto;
        margin-top: 1;
        background: $panel;
        align-horizontal: right;
    }
    #voice-status {
        width: 1fr;
        height: auto;
        min-height: 1;
        color: $text-muted;
    }
    #voice-status.ok { color: $success; }
    #voice-status.error { color: $error; }
    #voice-buttons { height: auto; align-horizontal: right; }
    #voice-hint {
        height: auto;
        color: $text-disabled;
    }
    #voice-check { width: auto; }
    #voice-save { width: auto; min-width: 10; }
    """
    )

    def __init__(
        self,
        *,
        api_url: str = "",
        api_key: str = "",
        catalog_api_key: str = "",
        asr_model: str = "",
        tts_model: str = "",
        tts_voice: str = "",
        tts_completed: bool = False,
        tts_tester_failed: bool = False,
        tts_queue_empty: bool = False,
        tts_clarification: bool = False,
        language: str = "",
    ) -> None:
        super().__init__()
        self._initial = {
            "api_url": api_url or _voice().DEFAULT_VOICE_API_URL,
            "api_key": api_key or catalog_api_key,
            "asr_model": asr_model,
            "tts_model": tts_model,
            "tts_voice": tts_voice,
        }
        # The dropdown preselects the stored language; an empty setting
        # (never saved yet) falls back to the terminal locale's language —
        # the same value the announcements would use without a save.
        self._language = (
            language if language in ("ru", "en") else _voice().terminal_voice_language()
        )
        self._initial_tts = {
            "completed": tts_completed,
            "tester_failed": tts_tester_failed,
            "queue_empty": tts_queue_empty,
            "clarification": tts_clarification,
        }
        self._checking = False

    def compose(self) -> ComposeResult:
        with Vertical(id="voice-dialog"):
            yield Static("Voice", id="voice-title")
            yield Static(
                "Speech recognition (dictation into the input fields, "
                "push-to-talk) and spoken announcements, via an "
                "OpenAI-compatible audio API. Leave everything empty to "
                "keep the voice features off.",
                id="voice-note",
            )
            yield Static("Audio API base URL", classes="voice-label")
            yield Input(
                placeholder=_voice().DEFAULT_VOICE_API_URL,
                value=self._initial["api_url"],
                id="voice-url",
            )
            yield Static("API key", classes="voice-label")
            yield Input(
                placeholder="reused from the provider catalog by host",
                value=self._initial["api_key"],
                password=True,
                id="voice-key",
            )
            yield Static("ASR model (full id)", classes="voice-label")
            yield Input(
                placeholder="gigaam_rnnt_v3_e2e",
                value=self._initial["asr_model"],
                id="voice-asr",
            )
            yield Static("TTS model (full id)", classes="voice-label")
            yield Input(
                placeholder="higgs-tts-3-4b",
                value=self._initial["tts_model"],
                id="voice-tts-model",
            )
            with Horizontal(classes="voice-pair"):
                with Vertical():
                    yield Static("TTS voice", classes="voice-label")
                    yield Input(
                        placeholder=_voice().DEFAULT_TTS_VOICE,
                        value=self._initial["tts_voice"],
                        id="voice-tts-voice",
                    )
                with Vertical():
                    yield Static("Announcement language", classes="voice-label")
                    yield Select(
                        LANGUAGE_OPTIONS,
                        value=self._language,
                        allow_blank=False,
                        id="voice-lang",
                    )
            yield Static("Announce (TTS)", classes="voice-label")
            yield ToggleRow(
                "task completed",
                value=self._initial_tts["completed"],
                toggle_id="voice-tts-completed",
            )
            yield ToggleRow(
                "tester failure (bug / back to queue)",
                value=self._initial_tts["tester_failed"],
                toggle_id="voice-tts-tester-failed",
            )
            yield ToggleRow(
                "queue empty",
                value=self._initial_tts["queue_empty"],
                toggle_id="voice-tts-queue-empty",
            )
            yield ToggleRow(
                "needs clarification",
                value=self._initial_tts["clarification"],
                toggle_id="voice-tts-clarification",
            )
            with Vertical(id="voice-footer"):
                yield Static("", id="voice-status")
                with Vertical(id="voice-buttons"):
                    yield Static("esc — close without saving", id="voice-hint")
                    yield Button("Check", variant="default", id="voice-check")
                    yield Button("Save", variant="primary", id="voice-save")

    def on_mount(self) -> None:
        self.query_one("#voice-url", Input).focus()

    def action_cancel(self) -> None:
        self.dismiss(None)

    # -- changed markers ----------------------------------------------------------

    @on(Input.Changed)
    def _input_changed(self, event: Input.Changed) -> None:
        if event.input.id and event.input.id.startswith("voice-"):
            self._sync_changed()

    @on(Select.Changed, "#voice-lang")
    def _language_changed(self, event: Select.Changed) -> None:
        self._sync_changed()

    @on(RadioButton.Changed)
    def _toggle_changed(self, event: RadioButton.Changed) -> None:
        # Only the four ToggleRow toggles emit this here.
        self._sync_changed()

    def _sync_changed(self) -> None:
        """Mark every field whose live value differs from the saved one
        (the shared "changed" highlight)."""
        self._apply_changed(
            {
                self.query_one("#voice-url", Input): (
                    self.query_one("#voice-url", Input).value.strip()
                    != self._initial["api_url"]
                ),
                self.query_one("#voice-key", Input): (
                    self.query_one("#voice-key", Input).value.strip()
                    != self._initial["api_key"]
                ),
                self.query_one("#voice-asr", Input): (
                    self.query_one("#voice-asr", Input).value.strip()
                    != self._initial["asr_model"]
                ),
                self.query_one("#voice-tts-model", Input): (
                    self.query_one("#voice-tts-model", Input).value.strip()
                    != self._initial["tts_model"]
                ),
                self.query_one("#voice-tts-voice", Input): (
                    self.query_one("#voice-tts-voice", Input).value.strip()
                    != self._initial["tts_voice"]
                ),
                self.query_one("#voice-lang", Select): (
                    str(self.query_one("#voice-lang", Select).value) != self._language
                ),
                self.query_one("#voice-tts-completed", RadioButton): (
                    self.query_one("#voice-tts-completed", RadioButton).value
                    != self._initial_tts["completed"]
                ),
                self.query_one("#voice-tts-tester-failed", RadioButton): (
                    self.query_one("#voice-tts-tester-failed", RadioButton).value
                    != self._initial_tts["tester_failed"]
                ),
                self.query_one("#voice-tts-queue-empty", RadioButton): (
                    self.query_one("#voice-tts-queue-empty", RadioButton).value
                    != self._initial_tts["queue_empty"]
                ),
                self.query_one("#voice-tts-clarification", RadioButton): (
                    self.query_one("#voice-tts-clarification", RadioButton).value
                    != self._initial_tts["clarification"]
                ),
            }
        )

    # -- values -----------------------------------------------------------------

    def _config(self) -> VoiceConfig:
        from ..voice import VoiceConfig

        return VoiceConfig(
            base_url=self.query_one("#voice-url", Input).value.strip(),
            api_key=self.query_one("#voice-key", Input).value.strip(),
            asr_model=self.query_one("#voice-asr", Input).value.strip(),
            tts_model=self.query_one("#voice-tts-model", Input).value.strip(),
            tts_voice=(
                self.query_one("#voice-tts-voice", Input).value.strip()
                or _voice().DEFAULT_TTS_VOICE
            ),
        )

    def _collect(self) -> VoiceSetup:
        return VoiceSetup(
            api_url=self.query_one("#voice-url", Input).value.strip(),
            api_key=self.query_one("#voice-key", Input).value.strip(),
            asr_model=self.query_one("#voice-asr", Input).value.strip(),
            tts_model=self.query_one("#voice-tts-model", Input).value.strip(),
            tts_voice=self.query_one("#voice-tts-voice", Input).value.strip(),
            tts_completed=self.query_one("#voice-tts-completed", RadioButton).value,
            tts_tester_failed=self.query_one(
                "#voice-tts-tester-failed", RadioButton
            ).value,
            tts_queue_empty=self.query_one("#voice-tts-queue-empty", RadioButton).value,
            tts_clarification=self.query_one(
                "#voice-tts-clarification", RadioButton
            ).value,
            language=str(self.query_one("#voice-lang", Select).value),
        )

    # -- connection check ---------------------------------------------------------

    @on(Button.Pressed, "#voice-check")
    async def _check_clicked(self) -> None:
        """Probe ``GET /models`` in a worker thread (asyncio.to_thread —
        the network call must never freeze the modal).

        The probe and the confirmation lazily import voice.client/playback
        (`_ensure_voice_names`) — after an on-disk upgrade that reads the
        replaced files, so the drift guard refuses first."""
        guard = getattr(self.app, "package_drift_guard", None)
        if guard is not None and guard():
            return
        config = self._config()
        status = self.query_one("#voice-status", Static)
        status.remove_class("ok", "error")
        if not config.base_url:
            status.add_class("error")
            status.update("✗ No base URL given.")
            return
        if self._checking:
            return
        self._checking = True
        status.update("checking…")
        try:
            ok, detail = await asyncio.to_thread(self._probe, config)
        finally:
            self._checking = False
        if not self.is_running:
            return
        status.remove_class("ok", "error")
        status.add_class("ok" if ok else "error")
        hint = "" if ok else f" (endpoints: {', '.join(_VOICE_URLS.values())})"
        status.update(f"{'✓' if ok else '✗'} {detail}{hint}")
        if ok and config.tts_model:
            language = str(self.query_one("#voice-lang", Select).value)
            self._announce_check(
                config,
                CHECK_PASSED_PHRASES.get(language, CHECK_PASSED_PHRASE),
            )

    # -- check-passed confirmation ---------------------------------------------

    def _announce_check(self, config: VoiceConfig, phrase: str) -> None:
        """Voice the check-passed confirmation when a TTS model is set.

        Fire-and-forget daemon thread: both the network synthesis and the
        blocking playback must never touch the UI event loop (the module
        PortAudio lock in voice.py serializes it with any concurrent
        dictation recording)."""
        threading.Thread(
            target=self._announce_run,
            args=(config, phrase),
            daemon=True,
            name="drcode-voice-check",
        ).start()

    def _announce_run(self, config: VoiceConfig, phrase: str) -> None:
        try:
            _ensure_voice_names()
            wav = VoiceClient(config).speech(phrase)
            play_wav(wav)
        except Exception as e:  # noqa: BLE001 - a failed confirmation never
            # masks the check result: it is only appended to the status line
            self._report_announce_error(str(e))

    def _report_announce_error(self, message: str) -> None:
        """Show the playback/synthesis failure as a note in the status line
        (thread-safe: hops back onto the UI loop)."""
        if not self.is_running:
            print(
                f"drcode voice: check confirmation failed: {message}",
                file=sys.stderr,
            )
            return
        self.app.call_from_thread(self._show_announce_note, message)

    def _show_announce_note(self, message: str) -> None:
        if not self.is_running:
            return
        status = self.query_one("#voice-status", Static)
        status.update(f"{status.content} — озвучка не удалась: {message}")

    @staticmethod
    def _probe(config: VoiceConfig) -> tuple[bool, str]:
        try:
            _ensure_voice_names()
            return True, VoiceClient(config).check()
        except Exception as e:  # noqa: BLE001 - the probe reports, never raises
            return False, str(e)

    # -- save ---------------------------------------------------------------------

    @on(Button.Pressed, "#voice-save")
    def _save_clicked(self) -> None:
        self.dismiss(self._collect())
