"""App-level fix for textual's parser dropping the Alt modifier on
"tuple-mapped" keys (textual 8.2.8).

Background: macOS Terminal.app (with "Use Option as Meta key") sends
Alt+Enter as the legacy two-byte sequence ESC+CR (``\\x1b\\r``). Textual's
``XTermParser`` buffers the ESC, times out, and reissues the sequence with
``alt=True`` — but the tuple branch of ``_sequence_to_key_events``
(``ANSI_SEQUENCES_KEYS['\\r']`` maps to ``(Keys.Enter,)`` — a tuple)
ignores the ``alt`` flag and yields a plain ``enter``. Alt+Enter therefore
reached drcode's ChatInput as Enter and SENT the draft instead of inserting
a newline (the single-character branch of the same method handles ESC+a →
``alt+a`` correctly; only the tuple branch is broken). Upstream defect —
8.2.8 is the newest release at the time of writing, so there is no upgrade
path; this module patches the parser the way ``sync_output.py`` patches the
DEC 2026 probe.

The fix is general, not Enter-specific: every tuple-mapped character that
the parser reissues after the escape timeout — the legacy Alt encoding is
always ESC + a single character — now reports ``alt+<key>`` (e.g. ESC+\x01
→ ``alt+ctrl+a``), matching what terminals with the kitty keyboard protocol
already report. Whole-sequence matches (ESC+arrows, ESC+Tab, …) and plain
keys take other branches and are untouched.

Second defect, same parser (``_parse_extended_key``): with the kitty keyboard
protocol active, the key name is built from the codepoint of the *current*
layout — ``_character_to_key(chr(codepoint))`` — so on a Russian (ЙЦУКЕН)
layout every ctrl/alt binding arrives transliterated (Ctrl+S → ``ctrl+ы``,
Ctrl+M → ``ctrl+ь``) and matches no Latin binding. ``apply_layout_translit_fix``
rewrites such names to their physical QWERTY equivalent — but only for
modifier combos (ctrl/alt/super/hyper/meta + one Cyrillic letter). Unmodified
Cyrillic input (plain typing in chat) and Latin/functional keys pass through
untouched, and the event's ``character`` is preserved.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from textual import events
from textual._ansi_sequences import ANSI_SEQUENCES_KEYS
from textual._xterm_parser import XTermParser

_patched = False
_translit_patched = False


def apply_alt_enter_fix() -> None:
    """Make ``XTermParser`` honor the Alt modifier for tuple-mapped keys.

    Idempotent; wraps (does not replace) the original
    ``_sequence_to_key_events`` so every other branch keeps its behavior.
    """
    global _patched
    if _patched:
        return
    _patched = True
    original: Any = XTermParser._sequence_to_key_events

    def _sequence_to_key_events(
        self: XTermParser, sequence: str, alt: bool = False
    ) -> Iterable[events.Key]:
        if alt:
            keys = ANSI_SEQUENCES_KEYS.get(sequence)
            if isinstance(keys, tuple):
                for key in keys:
                    # Same shape as the unpatched tuple branch, plus the
                    # alt prefix the single-character branch already adds.
                    name: str = key.value
                    yield events.Key(
                        f"alt+{name}",
                        sequence if len(sequence) == 1 else None,
                    )
                return
        yield from original(self, sequence, alt)

    _sequence_to_key_events.__name__ = original.__name__
    _sequence_to_key_events.__qualname__ = getattr(
        original, "__qualname__", original.__name__
    )
    XTermParser._sequence_to_key_events = _sequence_to_key_events  # type: ignore[method-assign]


# ЙЦУКЕН → QWERTY, keyed by the *key-name token* textual builds from the
# Cyrillic codepoint. Cyrillic letters are alnum, so ``_character_to_key``
# returns them verbatim — except that four QWERTY letters sit on symbol keys,
# and their Latin counterparts get unicodedata names instead of themselves:
# х→'[' ъ→']' ж→';' э→"'" (see textual.keys._character_to_key).
_CYRILLIC_KEY_TO_LATIN: dict[str, str] = {
    "й": "q",
    "ц": "w",
    "у": "e",
    "к": "r",
    "е": "t",
    "н": "y",
    "г": "u",
    "ш": "i",
    "щ": "o",
    "з": "p",
    "х": "left_square_bracket",
    "ъ": "right_square_bracket",
    "ф": "a",
    "ы": "s",
    "в": "d",
    "а": "f",
    "п": "g",
    "р": "h",
    "о": "j",
    "л": "k",
    "д": "l",
    "ж": "semicolon",
    "э": "apostrophe",
    "я": "z",
    "ч": "x",
    "с": "c",
    "м": "v",
    "и": "b",
    "т": "n",
    "ь": "m",
}
# Modifier tokens that make an event a "combo" worth transliterating. Plain
# shift is deliberately absent: shift+letter arrives with text set and is
# ordinary typing, never a binding.
_MODIFIER_TOKENS = frozenset({"ctrl", "alt", "super", "hyper", "meta"})


def _transliterate_key_event(event: events.Key) -> events.Key:
    """Rewrite a ЙЦУКЕН key name to its physical QWERTY equivalent.

    Only names made of modifiers plus ONE Cyrillic letter are rewritten
    (``ctrl+ы`` → ``ctrl+s``); everything else — plain Cyrillic typing,
    Latin keys, functional keys — is returned unchanged. The event's
    ``character`` is preserved as-is.
    """
    tokens = event.key.split("+")
    if len(tokens) < 2:
        return event
    name = tokens[-1].lower()
    latin = _CYRILLIC_KEY_TO_LATIN.get(name)
    if latin is None or not _MODIFIER_TOKENS.intersection(tokens[:-1]):
        return event
    return events.Key("+".join(tokens[:-1] + [latin]), event.character)


def apply_layout_translit_fix() -> None:
    """Make ``XTermParser`` report physical (QWERTY) names for Cyrillic combos.

    Textual 8.2.8 builds kitty-protocol key names from the codepoint of the
    active layout, so on a Russian layout Ctrl+S arrives as ``ctrl+ы`` and
    matches no binding. The wrapper transliterates the name of every
    modifier+letter event the kitty branch produces; unmodified (character)
    events never reach it and stay untouched.

    Idempotent; wraps (does not replace) the original ``_parse_extended_key``
    — the only patch point, so kitty events pass through a single wrapper
    even with ``apply_alt_enter_fix`` also installed.
    """
    global _translit_patched
    if _translit_patched:
        return
    _translit_patched = True
    original: Any = XTermParser._parse_extended_key

    def _parse_extended_key(
        self: XTermParser, sequence: str
    ) -> list[events.Key] | None:
        key_events = original(self, sequence)
        if key_events is None:
            return None
        return [_transliterate_key_event(key) for key in key_events]

    _parse_extended_key.__name__ = original.__name__
    _parse_extended_key.__qualname__ = getattr(
        original, "__qualname__", original.__name__
    )
    XTermParser._parse_extended_key = _parse_extended_key  # type: ignore[method-assign]
