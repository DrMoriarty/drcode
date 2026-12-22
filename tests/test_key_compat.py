"""Alt+Enter decoding in Terminal.app (tui/key_compat.py).

macOS Terminal.app ("Use Option as Meta key") sends Alt+Enter as the legacy
ESC+CR sequence. Textual 8.2.8's ``XTermParser`` drops the Alt modifier when
the sequence maps to a tuple of ``Keys`` (``'\\r'`` → ``(Keys.Enter,)``),
so the key arrived as plain ``enter`` — ChatInput's submit binding SENT the
draft instead of inserting a newline. The parser patch must restore
``alt+enter`` without changing any unmodified key.
"""

from __future__ import annotations

import time
from typing import Any

from textual import events
from textual._xterm_parser import XTermParser

from drcode.tui.key_compat import apply_alt_enter_fix, apply_layout_translit_fix


def _parse_events(data: str) -> list[events.Key]:
    """Feed bytes to the parser and return the decoded Key events.

    Same tick-until-pending logic as :func:`_parse_keys`, but keeps the full
    event so tests can inspect ``character`` too.
    """
    parser = XTermParser()
    tokens = list(parser.feed(data))
    deadline = time.monotonic() + 5
    while not any(isinstance(t, events.Key) for t in tokens):
        if time.monotonic() > deadline:
            break
        time.sleep(0.01)
        tokens.extend(parser.tick())
    return [event for event in tokens if isinstance(event, events.Key)]


def _parse_keys(data: str) -> list[str]:
    """Feed bytes to the parser and wait for the escape timeout to elapse,
    then tick, and return the decoded key names.

    No fixed sleep past textual's ESCAPE_DELAY (100 ms default): tick() is
    polled until it yields the pending key (feed() returns the unambiguous
    keys immediately, so the common case pays no delay at all), bounded by
    a deadline so a regression can hang only briefly.
    """
    # No debug flag: a truthy second argument makes textual open keys.log
    # in the CWD and write a line per token.
    parser = XTermParser()
    tokens = list(parser.feed(data))
    deadline = time.monotonic() + 5
    while not any(isinstance(t, events.Key) for t in tokens):
        if time.monotonic() > deadline:
            break
        time.sleep(0.01)
        tokens.extend(parser.tick())
    return [event.key for event in tokens if isinstance(event, events.Key)]


def test_esc_cr_decodes_as_alt_enter() -> None:
    apply_alt_enter_fix()
    assert _parse_keys("\x1b\r") == ["alt+enter"]


def test_plain_enter_unchanged() -> None:
    apply_alt_enter_fix()
    assert _parse_keys("\r") == ["enter"]


def test_esc_letter_still_alt_prefixed() -> None:
    # The single-character branch was never broken — must stay intact.
    apply_alt_enter_fix()
    assert _parse_keys("\x1ba") == ["alt+a"]


def test_kitty_alt_enter_unchanged() -> None:
    # Terminals with the kitty keyboard protocol already report alt+enter.
    apply_alt_enter_fix()
    assert _parse_keys("\x1b[13;3u") == ["alt+enter"]


def test_esc_control_char_gets_alt_prefix() -> None:
    # The fix covers every tuple-mapped character on the reissue path,
    # not just Enter (kitty encoding would report "alt+ctrl+a" too).
    apply_alt_enter_fix()
    assert _parse_keys("\x1b\x01") == ["alt+ctrl+a"]


def test_patch_is_idempotent(monkeypatch: Any) -> None:
    apply_alt_enter_fix()
    wrapped = XTermParser._sequence_to_key_events
    apply_alt_enter_fix()
    assert XTermParser._sequence_to_key_events is wrapped


# --- Russian (ЙЦУКЕН) layout transliteration (apply_layout_translit_fix) ---


def test_cyrillic_ctrl_s_decodes_as_ctrl_s() -> None:
    # Kitty protocol: Ы is the physical S key (codepoint 1099).
    apply_layout_translit_fix()
    assert _parse_keys("\x1b[1099;5u") == ["ctrl+s"]


def test_cyrillic_ctrl_m_decodes_as_ctrl_m() -> None:
    # Ь is the physical M key (codepoint 1100) — the ctrl+m binding worked
    # only via code_callers-style Latin sequences before the fix.
    apply_layout_translit_fix()
    assert _parse_keys("\x1b[1100;5u") == ["ctrl+m"]


def test_cyrillic_unmodified_stays_character() -> None:
    # Plain Cyrillic typing must be untouched: key and character both stay.
    apply_layout_translit_fix()
    (event,) = _parse_events("\x1b[1099u")
    assert event.key == "ы"
    assert event.character == "ы"


def test_latin_ctrl_m_unchanged() -> None:
    apply_layout_translit_fix()
    assert _parse_keys("\x1b[109;5u") == ["ctrl+m"]


def test_cyrillic_alt_combo_transliterated() -> None:
    apply_layout_translit_fix()
    assert _parse_keys("\x1b[1099;3u") == ["alt+s"]


def test_cyrillic_ctrl_shift_combo_transliterated() -> None:
    apply_layout_translit_fix()
    assert _parse_keys("\x1b[1099;6u") == ["ctrl+shift+s"]


def test_cyrillic_symbol_keys_map_to_punctuation_names() -> None:
    # х/ъ/ж/э sit on [ ] ; ' — textual names those via unicodedata.
    apply_layout_translit_fix()
    assert _parse_keys("\x1b[1093;5u") == ["ctrl+left_square_bracket"]
    assert _parse_keys("\x1b[1098;5u") == ["ctrl+right_square_bracket"]
    assert _parse_keys("\x1b[1078;5u") == ["ctrl+semicolon"]
    assert _parse_keys("\x1b[1101;5u") == ["ctrl+apostrophe"]


def test_cyrillic_combo_character_matches_baseline() -> None:
    # Unpatched textual gives modifier combos character=None (no text) —
    # the rewrite must not invent one.
    apply_layout_translit_fix()
    (event,) = _parse_events("\x1b[1099;5u")
    assert event.key == "ctrl+s"
    assert event.character is None


def test_functional_keys_unchanged() -> None:
    apply_layout_translit_fix()
    assert _parse_keys("\x1b[13;5u") == ["ctrl+enter"]
    assert _parse_keys("\x1b[27;5u") == ["ctrl+escape"]


def test_translit_patch_is_idempotent() -> None:
    apply_layout_translit_fix()
    wrapped = XTermParser._parse_extended_key
    apply_layout_translit_fix()
    assert XTermParser._parse_extended_key is wrapped


def test_both_patches_compose() -> None:
    # The alt-enter wrapper (legacy ESC path) and the translit wrapper
    # (kitty path) hook different methods and must not interfere.
    apply_alt_enter_fix()
    apply_layout_translit_fix()
    assert _parse_keys("\x1b\r") == ["alt+enter"]
    assert _parse_keys("\x1b[1099;5u") == ["ctrl+s"]
