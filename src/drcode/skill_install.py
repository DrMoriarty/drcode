"""Deterministic (LLM-free) skill installer — "way 2" of getting a skill in.

The user hands over a LINK (or a local git repository path); this module
figures out what the link is, downloads it, finds the skill folders
inside and copies them into a skills catalog — all without a single
model call. It is the programmatic backbone of the TUI "Install skill"
dialog and of the headless ``drcode --install-skill URL`` command; being
UI-neutral it imports no ``textual`` (the ``core/`` purity rule applies
to it the same way).

Source kinds (parsed purely from the string, no network):

- a git repository: ``https://host/owner/repo[.git]`` (optional ``#ref``
  fragment), a GitHub ``/tree/<ref>/<subpath>`` URL, or a LOCAL
  filesystem path that looks like a git repository (a bare repo's
  ``HEAD`` counts — this is also the test/manual-verification path);
- a direct link to a ``SKILL.md`` (including a GitHub ``/blob/`` URL,
  which is rewritten to its ``raw.githubusercontent.com`` form);
- a link to an archive (``.zip``, ``.tar.gz``, ``.tgz``);
- a plain-text instruction file (``llms.txt``-like): a git URL or an
  ``npx skills[@version] add <repo>`` command is extracted from its
  text. When nothing (or more than one distinct repository) is found
  the outcome is :class:`AgentNeeded` — the NORMAL "cannot do it
  without an agent" result of stage 4 (never an application error;
  principle 717651f7), not a crash.

Safety:

- downloads go through httpx with the web_fetch network policy reused
  (same scheme/port rules and the same SSRF address guard, re-checked
  on every redirect hop) plus a streamed byte cap;
- git clones run through ``subprocess`` WITHOUT a shell, with a
  timeout, ``GIT_TERMINAL_PROMPT=0`` and the user's global/system git
  config disabled (a hostile repository cannot prompt, hang or reuse
  the user's ``insteadOf`` rewrites; cloning runs no repository code);
- archive extraction rejects path traversal (zip-slip), absolute
  paths and symlinks (tar via the stdlib ``filter="data"``, zip by a
  manual per-entry check);
- installation copies REGULAR files only (never symlinks), atomically
  (staging folder next to the target + ``os.replace``), with a
  rollback of the whole plan when any step fails, and NEVER touches
  ``skills_enabled`` — an installed skill stays OFF for every role
  until the user enables it (stage 2's Skills tab). After a successful
  PROJECT-scope install the project's ``.gitignore`` is idempotently
  ensured to ignore ``.drcode/skills/`` (a degrading best effort).

Every failure is a :class:`SkillInstallError` (a ``ValueError``
subclass) or an :class:`AgentNeeded` — both catchable by the caller;
nothing here is allowed to kill the application.

Cold start: the module is imported lazily (dialog / CLI flag only) and
top-level imports only stdlib + httpx, which is already a dependency
of the web layer.
"""

from __future__ import annotations

import ipaddress
import os
import re
import shutil
import stat
import subprocess
import tarfile
import tempfile
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import unquote, urlparse

import httpx

from . import config
from .skills import SKILL_FILENAME, _parse_frontmatter, ensure_skills_gitignored
from .web_fetch import (
    WebFetchError,
    _forbidden_address_reason,
    _parse_url,
    _port_of,
    resolve_addresses,
)

__all__ = [
    "AGENT_INSTALL_HINT",
    "MAX_DEPTH",
    "MAX_DOWNLOAD_BYTES",
    "MAX_TEXT_BYTES",
    "AgentNeeded",
    "AppliedSkill",
    "FileSource",
    "GitSource",
    "InstallPlan",
    "PlanFile",
    "SkillInstallError",
    "SkillPlan",
    "apply_plan",
    "build_plan",
    "format_plan",
]

# Where staging downloads land: the shared /tmp/drcode scratch area (the
# tools' jail for temporary writes — same root, different prefix).
SCRATCH_ROOT = Path("/tmp/drcode")

# A single downloaded file may not exceed this (archives included):
# a skill is markdown plus a handful of scripts, not a model checkpoint.
MAX_DOWNLOAD_BYTES = 64 * 1024 * 1024
# The instruction-file (llms.txt-like) text cap: it is only scanned for
# a repository link, never stored.
MAX_TEXT_BYTES = 2 * 1024 * 1024
# How deep below the downloaded root skill folders are searched for.
MAX_DEPTH = 4
# git clone / archive download wall-clock budget.
GIT_TIMEOUT = 120.0
HTTP_TIMEOUT = 30.0
# Redirect hops for a file download (same spirit as web_fetch).
MAX_REDIRECTS = 5

SCOPES = ("project", "global")

AGENT_INSTALL_HINT = (
    "This source cannot be installed deterministically. Use the AGENT "
    "install instead: ask the coding agent to fetch the skill and put "
    "it into .drcode/skills/ (stage 4)."
)


class SkillInstallError(ValueError):
    """A failed skill-install step (bad source, network, archive,
    conflict, ...). A ValueError subclass so every caller — TUI dialog,
    CLI — can catch one type and degrade gracefully."""


class AgentNeeded(SkillInstallError):
    """The source is fine but deterministic extraction is impossible —
    an agent install (stage 4) is the right way. A DISTINCT subclass:
    for the caller this is a normal outcome with a hint, not a failure
    of the machinery."""


# ---------------------------------------------------------------------------
# Source parsing (pure string work, no network)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GitSource:
    """A git repository to clone (``url`` may be an https URL or a local
    path; ``ref`` is an optional branch/tag; ``subfolder`` an optional
    path inside the repository to search skills in)."""

    url: str
    ref: str | None = None
    subfolder: str = ""


@dataclass(frozen=True)
class FileSource:
    """An http(s) file to download: a single SKILL.md, an archive, or a
    plain-text instruction file to mine for a repository link."""

    url: str
    kind: str  # "skill_md" | "archive" | "instructions"


Source = GitSource | FileSource


def _looks_like_git_repo(path: Path) -> bool:
    """Whether a local directory is a git repository (a working tree's
    ``.git`` entry or a bare repository's ``HEAD`` file)."""
    if not path.is_dir():
        return False
    return (path / ".git").exists() or (path / "HEAD").is_file()


def parse_source(text: str) -> Source:
    """Classify a user-provided link / path (raises SkillInstallError on
    syntactic garbage; the "needs an agent" verdict happens later, when
    the instruction text is actually fetched)."""
    raw = (text or "").strip().strip('"').strip("'")
    if not raw:
        raise SkillInstallError("the source is empty — pass a link or a path.")
    if len(raw) > 2000:
        raise SkillInstallError("the source is too long to be a link.")

    # A local filesystem path: a git repository is clonable as-is (an
    # optional `#ref` fragment names the branch/tag).
    if not raw.startswith(("http://", "https://")):
        local, _, fragment = raw.partition("#")
        candidate = Path(local).expanduser()
        if _looks_like_git_repo(candidate):
            return GitSource(url=str(candidate), ref=fragment.strip() or None)
        raise SkillInstallError(
            f"{raw} is not a git repository, an http(s) link, nor a "
            "SKILL.md/archive/instruction-file link."
        )

    # Split off the #fragment: for git URLs it names a ref.
    url, _, fragment = raw.partition("#")
    fragment = fragment.strip() or None

    # Structural validation via the web_fetch parser (scheme, port,
    # credentials, length) — one policy for every outbound URL.
    try:
        _parse_url(url)
    except WebFetchError as e:
        raise SkillInstallError(str(e)) from e

    path = unquote(urlparse(url).path).rstrip("/")
    segments = [s for s in path.split("/") if s]

    # A GitHub /tree/<ref>/... (or /blob/.../SKILL.md) URL encodes the
    # ref and a subfolder.
    if len(segments) >= 4 and segments[2] in ("tree", "blob"):
        host = urlparse(url).netloc.lower()
        if "github.com" in host:
            rest = segments[3:]
            if segments[2] == "tree":
                ref = rest[0]
                subfolder = "/".join(rest[1:])
                repo_url = f"https://github.com/{segments[0]}/{segments[1]}.git"
                return GitSource(url=repo_url, ref=ref, subfolder=subfolder)
            # /blob/<ref>/<path>: a file inside a repo — only meaningful
            # here when it is a SKILL.md; rewrite to the raw form.
            if segments[-1] == SKILL_FILENAME and len(rest) >= 2:
                ref = rest[0]
                file_path = "/".join(rest[1:])
                raw_url = (
                    f"https://raw.githubusercontent.com/{segments[0]}/"
                    f"{segments[1]}/{ref}/{file_path}"
                )
                return FileSource(url=raw_url, kind="skill_md")

    lowered = path.lower()
    if lowered.endswith((".zip", ".tar.gz", ".tgz")):
        return FileSource(url=url, kind="archive")
    if (
        lowered.endswith(f"/{SKILL_FILENAME.lower()}")
        or lowered == SKILL_FILENAME.lower()
    ):
        return FileSource(url=url, kind="skill_md")
    if lowered.endswith(".git"):
        return GitSource(url=url, ref=fragment)
    if len(segments) == 2:
        # github/gitlab-style owner/repo shorthand.
        return GitSource(url=url, ref=fragment)

    # Everything else is treated as a text instruction file (llms.txt
    # and friends) and mined for a repository link after download.
    return FileSource(url=url, kind="instructions")


# ---------------------------------------------------------------------------
# Instruction-file mining (the llms.txt-like case)
# ---------------------------------------------------------------------------

# `npx skills add <repo>` / `npx skills@latest add <repo>` — the command
# shape the skills ecosystem documents; the operand is owner/repo or a
# full git URL.
_NPX_SKILLS_RE = re.compile(
    r"npx\s+skills(?:@[^\s]+)?\s+add\s+([^\s`'\"]+)", re.IGNORECASE
)
# An explicit git clone URL anywhere in the text.
_GIT_URL_RE = re.compile(r"https?://[^\s`'\")\]>]+\.git\b", re.IGNORECASE)
# A github owner/repo mention (page links, badges, shields).
_GITHUB_REPO_RE = re.compile(
    r"https?://github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)", re.IGNORECASE
)


def _normalize_repo(operand: str) -> str | None:
    """A git clone URL for an `npx skills add` operand (owner/repo or a
    full URL); None when the operand is not repo-shaped."""
    operand = operand.strip().strip("`'\"").rstrip(".,;:")
    if not operand or operand.startswith("-"):
        return None
    if operand.startswith(("http://", "https://")):
        parsed = urlparse(operand)
        parts = [s for s in parsed.path.split("/") if s]
        if len(parts) == 2:
            return f"https://{parsed.netloc}/{parts[0]}/{parts[1]}.git"
        return None
    if re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", operand):
        return f"https://github.com/{operand}.git"
    return None


def extract_repo_from_instructions(text: str) -> GitSource | None:
    """The ONE repository an instruction text deterministically points
    to, or None (→ AgentNeeded).

    Both link shapes (an `npx skills add` command and bare git/github
    URLs) are collected; agreement on a single repository wins,
    disagreement or absence means "not deterministic".
    """
    found: set[str] = set()
    for match in _NPX_SKILLS_RE.finditer(text):
        repo = _normalize_repo(match.group(1))
        if repo:
            found.add(repo)
    for match in _GIT_URL_RE.finditer(text):
        repo = _normalize_repo(match.group(0))
        if repo:
            found.add(repo)
    if not found:
        for match in _GITHUB_REPO_RE.finditer(text):
            repo = _normalize_repo(match.group(1))
            if repo:
                found.add(repo)
    if len(found) == 1:
        url = next(iter(found))
        return GitSource(url=url)
    return None


# ---------------------------------------------------------------------------
# Downloading (HTTP with the web_fetch network policy; git via subprocess)
# ---------------------------------------------------------------------------


def _scratch_dir() -> Path:
    """The staging root: /tmp/drcode, created on demand (best effort —
    a failure surfaces as a SkillInstallError, not a crash)."""
    try:
        SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise SkillInstallError(
            f"cannot create the staging dir {SCRATCH_ROOT}: {e}"
        ) from e
    return SCRATCH_ROOT


def _resolve(host: str, port: int) -> list[str]:
    """The DNS seam (tests monkeypatch this): re-exported here so the
    SSRF check has ONE indirection point."""
    return resolve_addresses(host, port)


def _check_url_public(url: str) -> None:
    """The web_fetch SSRF guard for one URL: resolve the host and refuse
    every non-public address (loopback, LAN, link-local/metadata, ...).
    The host literal is judged without DNS, the numeric-form tricks
    included."""
    try:
        parsed = _parse_url(url)
        host = (parsed.host or "").lower()
        literal = host.split("%", 1)[0]
        if literal:
            try:
                ipaddress.ip_address(literal)
            except ValueError:
                pass
            else:
                reason = _forbidden_address_reason(literal)
                if reason is not None:
                    raise SkillInstallError(
                        f"refused: {url} points at a non-public address "
                        f"({reason}) — skills are only installed from the "
                        "public internet."
                    )
        for address in _resolve(host, _port_of(parsed)):
            reason = _forbidden_address_reason(address)
            if reason is not None:
                raise SkillInstallError(
                    f"refused: {url} resolves to a non-public address "
                    f"({reason}) — skills are only installed from the "
                    "public internet."
                )
    except WebFetchError as e:
        raise SkillInstallError(str(e)) from e


def _unique_suffix() -> str:
    """A short unique-enough suffix for staging folder names."""
    return os.urandom(4).hex()


def _http_get(
    url: str, max_bytes: int, transport: httpx.BaseTransport | None = None
) -> bytes:
    """Download a file with the web_fetch policy: http(s), default ports
    only, no credentials, every redirect hop re-validated, streamed and
    cut at ``max_bytes``. ``transport`` is the test seam
    (``httpx.MockTransport``) — the production default goes through the
    real network stack with the same SSRF policy."""
    hops = 0
    while True:
        _check_url_public(url)
        try:
            with (
                httpx.Client(
                    follow_redirects=False,
                    timeout=HTTP_TIMEOUT,
                    headers={"User-Agent": "drcode-skill-install"},
                    transport=transport,
                ) as client,
                client.stream("GET", url) as response,
            ):
                if response.is_redirect:
                    location = response.headers.get("location", "")
                    if not location:
                        raise SkillInstallError(
                            f"{url} returned a redirect without a target."
                        )
                    hops += 1
                    if hops > MAX_REDIRECTS:
                        raise SkillInstallError(
                            f"{url} redirected more than {MAX_REDIRECTS} times."
                        )
                    url = (
                        str(response.next_request.url)
                        if response.next_request
                        else location
                    )
                    continue
                if response.status_code != 200:
                    raise SkillInstallError(
                        f"{url} answered HTTP {response.status_code}."
                    )
                chunks: list[bytes] = []
                total = 0
                for chunk in response.iter_bytes():
                    total += len(chunk)
                    if total > max_bytes:
                        raise SkillInstallError(
                            f"{url} exceeds the "
                            f"{max_bytes // (1024 * 1024)} MiB download "
                            "cap — this is not a skill-sized file."
                        )
                    chunks.append(chunk)
                return b"".join(chunks)
        except httpx.HTTPError as e:
            raise SkillInstallError(f"download of {url} failed: {e}") from e


def _run_git_clone(source: GitSource, dest: Path) -> None:
    """`git clone --depth 1` into ``dest`` — subprocess WITHOUT a shell,
    a hard timeout, no prompting and no user git config (so neither the
    user's hooks templates nor insteadOf rewrites apply; cloning a
    repository executes none of its code)."""
    cmd = ["git", "clone", "--depth", "1", "--single-branch", "--no-recurse-submodules"]
    if source.ref:
        cmd += ["--branch", source.ref]
    cmd += [source.url, str(dest)]
    env = dict(os.environ)
    env.update(
        GIT_TERMINAL_PROMPT="0",
        GIT_ASKPASS="echo",
        GIT_CONFIG_GLOBAL=os.devnull,
        GIT_CONFIG_SYSTEM=os.devnull,
    )
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            timeout=GIT_TIMEOUT,
            env=env,
            check=False,
        )
    except subprocess.TimeoutExpired as e:
        raise SkillInstallError(
            f"git clone timed out after {int(GIT_TIMEOUT)}s."
        ) from e
    except OSError as e:
        raise SkillInstallError(f"cannot run git: {e}") from e
    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", "replace").strip().splitlines()
        tail = stderr[-1] if stderr else "no output"
        raise SkillInstallError(f"git clone failed: {tail}")


def _download_source(
    source: Source, staging: Path, *, transport: httpx.BaseTransport | None = None
) -> Path:
    """Materialize a source into ``staging`` and return the directory
    the skill search starts at."""
    if isinstance(source, GitSource):
        dest = staging / "repo"
        _run_git_clone(source, dest)
        root = dest
        if source.subfolder:
            sub = (dest / source.subfolder).resolve()
            if not sub.is_relative_to(dest.resolve()) or not sub.is_dir():
                raise SkillInstallError(
                    f"the repository has no subfolder {source.subfolder!r}."
                )
            root = sub
        return root

    assert isinstance(source, FileSource)
    cap = MAX_TEXT_BYTES if source.kind == "instructions" else MAX_DOWNLOAD_BYTES
    payload = _http_get(source.url, cap, transport=transport)

    if source.kind == "instructions":
        text = payload.decode("utf-8", "replace")
        repo = extract_repo_from_instructions(text)
        if repo is None:
            raise AgentNeeded(
                "no single git repository could be extracted from the "
                "instruction file — " + AGENT_INSTALL_HINT
            )
        dest = staging / "repo"
        _run_git_clone(repo, dest)
        return dest

    if source.kind == "archive":
        archive = staging / "download.bin"
        archive.write_bytes(payload)
        dest = staging / "extracted"
        dest.mkdir()
        is_zip = source.url.lower().rstrip("/").endswith(".zip")
        _extract_archive(archive, dest, is_zip=is_zip)
        return dest

    # A single SKILL.md: wrap it in a minimal skill folder so the same
    # discovery/validation code path serves every source kind.
    text = payload.decode("utf-8", "replace")
    if _parse_frontmatter(text) is None:
        raise SkillInstallError(
            "the downloaded file has no SKILL.md frontmatter — a skill "
            "must start with a `---` YAML block carrying name and "
            "description."
        )
    dest = staging / "skill"
    dest.mkdir()
    (dest / SKILL_FILENAME).write_text(text, encoding="utf-8")
    return dest


def _extract_archive(archive: Path, dest: Path, *, is_zip: bool) -> None:
    """Extract a downloaded archive with traversal protection: tar goes
    through the stdlib ``filter="data"`` (refuses absolute paths,
    ``..`` escapes and links pointing outside); zip is checked entry by
    entry (absolute paths, ``..`` parts, symlink entries)."""
    try:
        if is_zip:
            with zipfile.ZipFile(archive) as zf:
                infos = zf.infolist()
                for info in infos:
                    _check_zip_entry(info)
                for info in infos:
                    zf.extract(info, dest)
                    # zipfile.extractall drops the Unix mode — restore
                    # the executable bit (and only that) from the entry
                    # so the plan can flag scripts honestly.
                    mode = (info.external_attr >> 16) & 0xFFFF
                    if mode and not info.is_dir() and stat.S_IMODE(mode) & 0o111:
                        parts = [
                            p
                            for p in info.filename.replace("\\", "/").split("/")
                            if p not in ("", ".", "..")
                        ]
                        os.chmod(dest.joinpath(*parts), stat.S_IMODE(mode))
        else:
            with tarfile.open(archive, mode="r:*") as tf:
                tf.extractall(dest, filter="data")
    except (tarfile.TarError, zipfile.BadZipFile, OSError, ValueError) as e:
        raise SkillInstallError(f"cannot extract the archive: {e}") from e


def _check_zip_entry(info: zipfile.ZipInfo) -> None:
    """Zip-slip / symlink guard for one archive entry."""
    name = info.filename.replace("\\", "/")
    if name.startswith("/") or (len(name) > 1 and name[1] == ":"):
        raise SkillInstallError(
            f"the archive holds an absolute path entry ({name!r}) — refused."
        )
    parts = [p for p in name.split("/") if p not in ("", ".")]
    if any(p == ".." for p in parts):
        raise SkillInstallError(
            f"the archive holds a path-traversal entry ({name!r}) — refused."
        )
    mode = (info.external_attr >> 16) & 0xFFFF
    if stat.S_ISLNK(mode):
        raise SkillInstallError(
            f"the archive holds a symlink entry ({name!r}) — refused."
        )


# ---------------------------------------------------------------------------
# Skill discovery + validation inside the downloaded tree
# ---------------------------------------------------------------------------


def normalize_name(raw: str) -> str:
    """A skill's folder name: lowercase, only [a-z0-9-_] (runs of other
    characters collapse into '-', edges trimmed); never empty, never
    '..'."""
    cleaned = re.sub(r"[^a-z0-9_-]+", "-", raw.strip().lower())
    cleaned = re.sub(r"-{2,}", "-", cleaned).strip("-")
    return cleaned or "skill"


@dataclass
class PlanFile:
    """One regular file to copy (symlinks never become plan files)."""

    relpath: str
    size: int
    executable: bool


@dataclass
class SkillPlan:
    """One validated skill found in the downloaded tree."""

    name: str  # normalized install folder name
    title: str  # the frontmatter name (may differ from `name`)
    description: str
    source_dir: Path  # inside the staging tree, alive until cleanup()
    files: list[PlanFile] = field(default_factory=list)
    has_scripts: bool = False
    skipped_symlinks: int = 0
    warnings: list[str] = field(default_factory=list)

    @property
    def total_bytes(self) -> int:
        return sum(f.size for f in self.files)


def _collect_files(folder: Path) -> tuple[list[PlanFile], int]:
    """The regular files of a folder (relative paths, sizes, executable
    flags) and the number of symlinks skipped — the copy list is built
    from this, so a symlink can never sneak into the installation."""
    files: list[PlanFile] = []
    skipped = 0
    for dirpath, _dirnames, filenames in os.walk(folder, followlinks=False):
        for filename in sorted(filenames):
            path = Path(dirpath) / filename
            if path.is_symlink():
                skipped += 1
                continue
            if not path.is_file():
                skipped += 1
                continue
            try:
                st = path.stat()
            except OSError:
                skipped += 1
                continue
            rel = path.relative_to(folder).as_posix()
            files.append(
                PlanFile(
                    relpath=rel,
                    size=st.st_size,
                    executable=bool(st.st_mode & 0o111),
                )
            )
    return files, skipped


def _scan_candidate(folder: Path, taken: set[str]) -> SkillPlan:
    """Validate one folder holding a SKILL.md into a SkillPlan."""
    skill_md = folder / SKILL_FILENAME
    warnings: list[str] = []
    title = folder.name
    description = ""
    try:
        raw = skill_md.read_bytes()
        if len(raw) > 64 * 1024:
            raise SkillInstallError(
                f"{SKILL_FILENAME} exceeds 64 KiB — not a skill-sized file."
            )
        fields = _parse_frontmatter(raw.decode("utf-8", "replace"))
        if fields is None:
            raise SkillInstallError(
                f"{SKILL_FILENAME} has no (or an unclosed) YAML frontmatter."
            )
        title = (fields.get("name") or "").strip() or folder.name
        description = (fields.get("description") or "").strip()
        if not description:
            warnings.append("the frontmatter has no description")
    except (OSError, UnicodeDecodeError) as e:
        raise SkillInstallError(f"cannot read {skill_md}: {e}") from e

    name = normalize_name(title)
    if name != title:
        warnings.append(f"installed as {name!r} (normalized from {title!r})")
    if name in taken:
        raise SkillInstallError(
            f"two skills normalize to the same folder name {name!r} — "
            "rename one in its SKILL.md frontmatter."
        )
    taken.add(name)

    files, skipped = _collect_files(folder)
    if skipped:
        warnings.append(f"{skipped} symlink/irregular file(s) skipped")
    has_scripts = any(not f.relpath.lower().endswith(".md") for f in files)
    if has_scripts:
        warnings.append(
            "contains scripts (non-markdown files) — review them before "
            "enabling: the agent will be able to run them via run_bash"
        )
    return SkillPlan(
        name=name,
        title=title,
        description=description,
        source_dir=folder,
        files=files,
        has_scripts=has_scripts,
        skipped_symlinks=skipped,
        warnings=warnings,
    )


def find_skills(root: Path) -> tuple[list[SkillPlan], list[tuple[str, str]]]:
    """Every folder up to :data:`MAX_DEPTH` below (and including)
    ``root`` holding a (non-symlink) ``SKILL.md`` — outermost wins (a
    skill folder is not descended into). Returns the validated plans and
    the (folder, reason) pairs that failed validation — an invalid skill
    never aborts the whole source; the caller decides when NOTHING
    valid remains."""
    found: list[Path] = []

    def walk(dir_path: Path, depth: int) -> None:
        if depth > MAX_DEPTH:
            return
        if (dir_path / SKILL_FILENAME).is_file() and not (
            dir_path / SKILL_FILENAME
        ).is_symlink():
            found.append(dir_path)
            return  # a skill is self-contained: do not descend
        try:
            entries = sorted(os.scandir(dir_path), key=lambda e: e.name)
        except OSError:
            return
        for entry in entries:
            if entry.is_symlink() or not entry.is_dir():
                continue
            walk(Path(entry.path), depth + 1)

    walk(root, 0)
    taken: set[str] = set()
    plans: list[SkillPlan] = []
    skipped: list[tuple[str, str]] = []
    for folder in found:
        try:
            plans.append(_scan_candidate(folder, taken))
        except SkillInstallError as e:
            skipped.append((folder.name, str(e)))
    return plans, skipped


# ---------------------------------------------------------------------------
# The plan (dry-run) and its application
# ---------------------------------------------------------------------------


def skills_dir_for(
    project_root: Path, scope: str, user_config_dir: Path | None = None
) -> Path:
    """The skills catalog of a scope: ``<project>/.drcode/skills`` or
    ``<user-config-dir>/skills`` (the config seam read dynamically, the
    same way :mod:`drcode.skills` does)."""
    if scope == "project":
        return Path(project_root) / ".drcode" / "skills"
    if scope == "global":
        base = (
            Path(user_config_dir)
            if user_config_dir is not None
            else config._USER_CONFIG_DIR
        )
        return base / "skills"
    raise SkillInstallError(f"unknown scope {scope!r} (use 'project' or 'global').")


@dataclass
class InstallPlan:
    """The dry-run result: what would be installed where."""

    scope: str
    target_dir: Path
    skills: list[SkillPlan]
    staging: Path  # the temp tree holding the downloads; cleanup() it
    skipped: list[tuple[str, str]] = field(default_factory=list)
    project_root: Path | None = None  # the gitignore guarantee for project scope

    def cleanup(self) -> None:
        shutil.rmtree(self.staging, ignore_errors=True)

    @property
    def conflicts(self) -> list[str]:
        """Installed-name collisions with the target catalog (existing
        folders are NOT overwritten unless the user confirms)."""
        return [s.name for s in self.skills if (self.target_dir / s.name).exists()]


def build_plan(
    source_text: str,
    project_root: Path,
    scope: str = "project",
    *,
    user_config_dir: Path | None = None,
    transport: httpx.BaseTransport | None = None,
) -> InstallPlan:
    """Parse → download → extract → scan: everything short of writing
    into the skills catalog. Raises SkillInstallError on any failure and
    AgentNeeded when the source is an instruction file with no
    determinable repository. ``transport`` is the test-only httpx
    transport seam. The caller MUST call :meth:`InstallPlan.cleanup`
    when done with the plan."""
    if scope not in SCOPES:
        raise SkillInstallError(f"unknown scope {scope!r} (use 'project' or 'global').")
    source = parse_source(source_text)
    staging = Path(tempfile.mkdtemp(prefix="skill-install-", dir=_scratch_dir()))
    try:
        root = _download_source(source, staging, transport=transport)
        skills, skipped = find_skills(root)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    if not skills:
        shutil.rmtree(staging, ignore_errors=True)
        detail = ""
        if skipped:
            name, reason = skipped[0]
            detail = f" The only candidate ({name}) was rejected: {reason}"
        raise SkillInstallError(
            "no skills found in the source — a skill is a folder holding "
            f"a {SKILL_FILENAME} with a YAML frontmatter (searched up to "
            f"{MAX_DEPTH} levels deep)." + detail
        )
    target = skills_dir_for(project_root, scope, user_config_dir)
    return InstallPlan(
        scope=scope,
        target_dir=target,
        skills=skills,
        staging=staging,
        skipped=skipped,
        project_root=Path(project_root),
    )


@dataclass(frozen=True)
class AppliedSkill:
    """One skill actually installed."""

    name: str
    path: Path
    files: int


def _copy_plan_files(plan: SkillPlan, dest: Path) -> None:
    """Copy the planned REGULAR files of one skill into ``dest`` —
    re-checked to still be regular files (a TOCTOU symlink swap between
    the scan and the copy is refused, not followed)."""
    dest.mkdir(parents=True, exist_ok=True)
    for entry in plan.files:
        src = plan.source_dir / entry.relpath
        if src.is_symlink() or not src.is_file():
            raise SkillInstallError(
                f"{src} changed since the plan was built — installation aborted."
            )
        target = dest / entry.relpath
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, target)
        if entry.executable:
            target.chmod(0o755)


def apply_plan(
    plan: InstallPlan,
    *,
    replace: bool = False,
    on_event: Callable[[str], None] | None = None,
) -> list[AppliedSkill]:
    """Atomically copy every planned skill into the catalog — all or
    nothing.

    A staging folder is created NEXT TO the target and ``os.replace``d
    into place; when a skill folder already exists, ``replace`` must be
    explicit (the existing folder is backed up first and restored on any
    failure — a failed install never leaves a half-written catalog).
    ``skills_enabled`` is deliberately NOT touched: the skill is
    installed OFF for every role.

    After a successful PROJECT-scope install the project's
    ``.gitignore`` is (idempotently) ensured to ignore
    ``.drcode/skills/`` — :func:`drcode.skills.ensure_skills_gitignored`.
    This is degrading, never fatal (principle 717651f7): a failure is
    reported through ``on_event`` and the installed skills stand;
    ``on_event`` may be None (then a gitignore problem stays silent).
    """
    conflicts = plan.conflicts
    if conflicts and not replace:
        raise SkillInstallError(
            "skill folder(s) already exist: "
            + ", ".join(sorted(conflicts))
            + " — confirm the replacement to overwrite them."
        )
    try:
        plan.target_dir.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise SkillInstallError(f"cannot create {plan.target_dir}: {e}") from e

    installed: list[AppliedSkill] = []
    backups: dict[Path, Path] = {}
    tmps: list[Path] = []

    def _rollback() -> None:
        for applied in installed:
            shutil.rmtree(applied.path, ignore_errors=True)
        for final, backup in backups.items():
            if not final.exists():
                try:
                    os.replace(backup, final)
                except OSError:
                    pass
        for tmp in tmps:
            shutil.rmtree(tmp, ignore_errors=True)

    try:
        for skill in plan.skills:
            final = plan.target_dir / skill.name
            tmp = plan.target_dir / f".install-{skill.name}-{_unique_suffix()}"
            tmps.append(tmp)
            _copy_plan_files(skill, tmp)
            if final.exists():
                backup = plan.target_dir / f".backup-{skill.name}-{_unique_suffix()}"
                os.replace(final, backup)
                backups[final] = backup
            os.replace(tmp, final)
            installed.append(
                AppliedSkill(name=skill.name, path=final, files=len(skill.files))
            )
    except OSError as e:
        _rollback()
        raise SkillInstallError(f"installation failed, rolled back: {e}") from e
    except SkillInstallError:
        _rollback()
        raise
    finally:
        for backup in backups.values():
            shutil.rmtree(backup, ignore_errors=True)
    if plan.scope == "project" and plan.project_root is not None:
        try:
            ensure_skills_gitignored(plan.project_root, on_event=on_event)
        except OSError as exc:  # belt and suspenders: never kill an install
            if on_event is not None:
                on_event(f"Skills: .gitignore check failed: {exc}")
    return installed


def format_plan(plan: InstallPlan) -> str:
    """A human-readable dry-run report (the dialog and the CLI share
    this rendering)."""
    lines = [f"Scope: {plan.scope} — {plan.target_dir}"]
    for name, reason in plan.skipped:
        lines.append(f"SKIPPED {name}: {reason}")
    for skill in plan.skills:
        lines.append(
            f"\n{skill.name} ({skill.total_bytes} bytes in {len(skill.files)} files):"
        )
        if skill.description:
            lines.append(f"  {skill.description}")
        for warning in skill.warnings:
            lines.append(f"  warning: {warning}")
        for entry in skill.files:
            mark = " [executable]" if entry.executable else ""
            lines.append(f"  - {entry.relpath} ({entry.size} B){mark}")
    existing = plan.conflicts
    if existing:
        lines.append(
            f"\nCONFLICT: existing folder(s) will be replaced: "
            f"{', '.join(sorted(existing))}"
        )
    return "\n".join(lines)
