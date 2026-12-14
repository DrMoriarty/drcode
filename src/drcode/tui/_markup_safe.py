"""Markup-safe helpers shared by TUI views that render dynamic text."""

from __future__ import annotations


def literal(text: str) -> str:
    """Escape *text* for textual's console markup so it renders literally.

    rich.markup.escape is NOT enough: it leaves a bracket that does not
    form a valid rich tag ("[1]", "[DEBUG]", "foo[") untouched, but
    textual's stricter parser glues it to the next structural tag and the
    paired "[/]" then raises MarkupError. Escape every "[" (and backslashes
    so a trailing "\\" cannot escape the next tag).
    """
    return text.replace("\\", "\\\\").replace("[", "\\[")
