"""Packaging smoke for the `drcode serve` bundle (epic E2 handoff).

The headless REST/WS server ships inside the frozen PyInstaller bundle:
`drcode.spec` collects the `drcode.server` package explicitly (same
pattern as the textual.widgets/fastmcp collections) together with
aiohttp — its transport — and aiohttp's own runtime dependencies.
Verified here, statically, without running PyInstaller:

1. the spec contains the explicit `drcode.server` collection covering
   every server module on disk;
2. the spec's hiddenimports cover aiohttp and every runtime dependency
   of the installed aiohttp (read from its dist metadata, import names
   resolved through importlib.metadata.packages_distributions).

The real frozen-bundle check (build + `drcode serve` + authenticated
`GET /tasks`) is a manual release step — no CI runs builds.
"""

from __future__ import annotations

import re
from importlib.metadata import packages_distributions, requires
from pathlib import Path

import pytest
from packaging.requirements import Requirement

SPEC_PATH = Path(__file__).resolve().parent.parent / "drcode.spec"


def _spec_text() -> str:
    return SPEC_PATH.read_text(encoding="utf-8")


def _quoted_names(text: str) -> set[str]:
    """Every double-quoted dotted module name in the spec."""
    return set(re.findall(r'"([A-Za-z_][A-Za-z0-9_.]*)"', text))


def _collect_targets(text: str) -> set[str]:
    """Roots of every `collect_submodules("...")` call in the spec."""
    return set(re.findall(r'collect_submodules\("([A-Za-z0-9_.]+)"\)', text))


def _is_covered(name: str, quoted: set[str], collected: set[str]) -> bool:
    if name in quoted:
        return True
    return any(name == root or name.startswith(root + ".") for root in collected)


def test_spec_collects_drcode_server_explicitly() -> None:
    text = _spec_text()
    quoted = _quoted_names(text)
    collected = _collect_targets(text)

    # The explicit collection itself (not just the blanket
    # collect_submodules("drcode") that would pick it up incidentally):
    # the point of the explicit entry is to survive a future lazy-seam
    # refactor of the drcode.* collection.
    assert "drcode.server" in quoted
    assert "drcode.server" in collected

    # And it covers every server module actually on disk (no imports —
    # the mapping is purely filesystem-based, like _mcp_submodules).
    server_dir = Path(__file__).resolve().parent.parent / "src" / "drcode" / "server"
    modules = {
        f"drcode.server{('.' + f.stem) if f.stem != '__init__' else ''}"
        for f in server_dir.glob("*.py")
    }
    assert modules, "drcode/server disappeared? wrong layout"
    missing = {m for m in modules if not _is_covered(m, quoted, collected)}
    assert not missing, f"server modules not collected into the bundle: {missing}"


def _aiohttp_runtime_dep_names() -> list[str]:
    """Distribution names of aiohttp's non-extra runtime dependencies."""
    reqs = requires("aiohttp")
    assert reqs is not None, "aiohttp dist metadata not found"
    deps: list[str] = []
    for raw in reqs:
        req = Requirement(raw)
        if req.marker is not None and not req.marker.evaluate({"extra": ""}):
            # Not applicable here: either an optional extra (extra ==
            # "speedups" with our empty extra) or a python-version gate
            # that this interpreter does not satisfy.
            continue
        deps.append(req.name)
    return deps


def test_spec_hiddenimports_cover_aiohttp_and_dependencies() -> None:
    text = _spec_text()
    quoted = _quoted_names(text)
    collected = _collect_targets(text)

    assert _is_covered("aiohttp", quoted, collected), (
        "aiohttp (the drcode.server transport) is not in the bundle"
    )

    dep_import_names: set[str] = set()
    dist_to_imports: dict[str, list[str]] = {}
    for import_name, dists in packages_distributions().items():
        for dist in dists:
            dist_to_imports.setdefault(dist, []).append(import_name)
    for dep in _aiohttp_runtime_dep_names():
        names = dist_to_imports.get(dep)
        assert names, f"aiohttp dep {dep!r} is not installed in the test env"
        dep_import_names.update(names)

    missing = {n for n in dep_import_names if not _is_covered(n, quoted, collected)}
    assert not missing, f"aiohttp deps not collected into the bundle: {missing}"


@pytest.mark.parametrize(
    "module",
    ["aiohappyeyeballs", "aiosignal", "frozenlist", "multidict", "propcache", "yarl"],
)
def test_spec_names_aiohttp_companions_explicitly(module: str) -> None:
    # The metadata-driven test above is version-dependent (a new aiohttp
    # dep would need a spec edit anyway) — pin the current companion list
    # so a silent removal from the spec is caught even if aiohttp's
    # metadata changes shape.
    assert module in _quoted_names(_spec_text())
