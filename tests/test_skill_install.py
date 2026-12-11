"""Tests of the deterministic skill installer (drcode.skill_install).

No real network anywhere: HTTP is served either through the module's
``transport`` seam (``httpx.MockTransport``) or by monkeypatching
``_http_get``; git sources are LOCAL repositories (working and bare)
built in tmp. The DNS seam (``skill_install._resolve``) is stubbed to a
public address so the SSRF guard runs without touching the resolver.
The .gitignore guarantee for project-scope installs is covered too:
entry appended, failures degrading to on_event, global scope untouched.
"""

from __future__ import annotations

import os
import stat
import subprocess
import zipfile
from io import BytesIO
from pathlib import Path

import httpx
import pytest

from drcode import skill_install
from drcode.settings import ProjectSettingsStore
from drcode.skill_install import (
    AgentNeeded,
    SkillInstallError,
    apply_plan,
    build_plan,
    extract_repo_from_instructions,
    find_skills,
    format_plan,
    normalize_name,
    parse_source,
)
from drcode.skills import discover_skills

PUBLIC_IP = "93.184.216.34"


@pytest.fixture(autouse=True)
def _no_dns(monkeypatch: pytest.MonkeyPatch) -> None:
    """The SSRF guard must not do real DNS lookups in tests: every host
    resolves to a fixed public address."""
    monkeypatch.setattr(skill_install, "_resolve", lambda host, port: [PUBLIC_IP])


# -- helpers ------------------------------------------------------------------


def _git(*args: str, cwd: Path | None = None) -> None:
    cmd = ["git", *args]
    env = dict(os.environ, GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_SYSTEM=os.devnull)
    subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        check=True,
        capture_output=True,
    )


def _write_skill(
    repo: Path,
    name: str,
    description: str = "A demo skill",
    *,
    scripts: bool = False,
    frontmatter: str | None = None,
) -> Path:
    folder = repo / name
    folder.mkdir(parents=True)
    if frontmatter is None:
        frontmatter = f"name: {name}\ndescription: {description}"
    (folder / "SKILL.md").write_text(f"---\n{frontmatter}\n---\n\nBody of {name}.")
    if scripts:
        (folder / "bin").mkdir()
        (folder / "bin" / "run.py").write_text("print('hi')\n")
    return folder


def _init_repo(path: Path) -> Path:
    path.mkdir(parents=True)
    _git("init", "-b", "main", cwd=path)
    _git("-C", str(path), "add", "-A")
    _commit_all(path, "init")
    return path


def _commit_all(path: Path, message: str) -> None:
    _git("-C", str(path), "add", "-A")
    _git(
        "-C",
        str(path),
        "-c",
        "user.email=t@example.com",
        "-c",
        "user.name=t",
        "commit",
        "--allow-empty",
        "-m",
        message,
    )


def _zip_bytes(entries: dict[str, bytes]) -> bytes:
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, payload in entries.items():
            zf.writestr(name, payload)
    return buf.getvalue()


def _http_transport(
    body: bytes, status: int = 200, headers: dict[str, str] | None = None
) -> httpx.BaseTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status,
            content=body,
            headers=headers or {"content-type": "application/octet-stream"},
            request=request,
        )

    return httpx.MockTransport(handler)


# -- source parsing ------------------------------------------------------------


def test_parse_git_urls(tmp_path: Path) -> None:
    assert parse_source("https://github.com/tt-a1i/archify") == skill_install.GitSource(
        url="https://github.com/tt-a1i/archify"
    )
    assert parse_source(
        "https://github.com/tt-a1i/archify.git#main"
    ) == skill_install.GitSource(
        url="https://github.com/tt-a1i/archify.git", ref="main"
    )
    assert parse_source(
        "https://github.com/tt-a1i/archify/tree/v2/skills/pack"
    ) == skill_install.GitSource(
        url="https://github.com/tt-a1i/archify.git",
        ref="v2",
        subfolder="skills/pack",
    )


def test_parse_file_urls() -> None:
    assert parse_source(
        "https://example.com/skills/writer/SKILL.md"
    ) == skill_install.FileSource(
        url="https://example.com/skills/writer/SKILL.md", kind="skill_md"
    )
    # A GitHub /blob/ SKILL.md link is rewritten to its raw form.
    parsed = parse_source(
        "https://github.com/tt-a1i/archify/blob/main/skills/writer/SKILL.md"
    )
    assert isinstance(parsed, skill_install.FileSource) and parsed.kind == "skill_md"
    assert parsed.url == (
        "https://raw.githubusercontent.com/tt-a1i/archify/main/skills/writer/SKILL.md"
    )
    for suffix in (".zip", ".tar.gz", ".tgz"):
        parsed = parse_source(f"https://example.com/pack{suffix}")
        assert isinstance(parsed, skill_install.FileSource) and parsed.kind == "archive"
    parsed = parse_source("https://example.com/llms.txt")
    assert (
        isinstance(parsed, skill_install.FileSource) and parsed.kind == "instructions"
    )


def test_parse_local_git_repo(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "repo")
    parsed = parse_source(str(repo))
    assert parsed == skill_install.GitSource(url=str(repo))
    # A bare repository (HEAD file, no .git) counts too.
    bare = tmp_path / "bare.git"
    _git("clone", "--bare", "-q", str(repo), str(bare))
    assert parse_source(str(bare)) == skill_install.GitSource(url=str(bare))


def test_parse_rejects_garbage(tmp_path: Path) -> None:
    with pytest.raises(SkillInstallError):
        parse_source("")
    with pytest.raises(SkillInstallError):
        parse_source("ftp://example.com/x.zip")
    plain = tmp_path / "plain"
    plain.mkdir()
    with pytest.raises(SkillInstallError):
        parse_source(str(plain))


# -- instruction-file mining ---------------------------------------------------


ARCHIFY_LLMSTXT = """# Archify

Archify turns chat transcripts into structured project notes.

## Install

```
npx skills@latest add tt-a1i/archify
```

See https://github.com/tt-a1i/archify for the source.
"""


def test_extract_repo_from_archify_llms_txt() -> None:
    repo = extract_repo_from_instructions(ARCHIFY_LLMSTXT)
    assert repo is not None
    assert repo.url == "https://github.com/tt-a1i/archify.git"


def test_extract_repo_none_and_ambiguous() -> None:
    assert extract_repo_from_instructions("just text, no links") is None
    # Two different repositories — not deterministic.
    ambiguous = "npx skills add one/first\nand also npx skills add two/second\n"
    assert extract_repo_from_instructions(ambiguous) is None


def test_instructions_source_needs_agent(
    project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        skill_install, "_http_get", lambda url, cap, transport=None: b"just text"
    )
    with pytest.raises(AgentNeeded) as excinfo:
        build_plan("https://example.com/llms.txt", project_root)
    assert "AGENT" in str(excinfo.value)


def test_instructions_source_with_npx_command_installs(
    project_root: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The Archify-style instruction file: the `npx skills@latest add`
    command is extracted and the repository cloned from a LOCAL mirror
    (the clone target is redirected to a local repo to keep the test
    offline)."""
    monkeypatch.setattr(
        skill_install,
        "_http_get",
        lambda url, cap, transport=None: ARCHIFY_LLMSTXT.encode(),
    )
    repo = _init_repo(tmp_path / "archify")
    _write_skill(repo, "archify-core")
    _commit_all(repo, "skill")
    monkeypatch.setattr(
        skill_install,
        "_run_git_clone",
        lambda source, dest: _git("clone", "-q", str(repo), str(dest)),
    )
    plan = build_plan("https://example.com/llms.txt", project_root)
    try:
        assert [s.name for s in plan.skills] == ["archify-core"]
        applied = apply_plan(plan)
        assert applied[0].name == "archify-core"
        assert (
            project_root / ".drcode" / "skills" / "archify-core" / "SKILL.md"
        ).is_file()
    finally:
        plan.cleanup()


# -- git source end-to-end -------------------------------------------------------


def test_install_from_local_git_repo(project_root: Path, tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "repo")
    _write_skill(repo, "demo", scripts=True)
    _commit_all(repo, "skill")
    plan = build_plan(str(repo), project_root, "project")
    try:
        assert plan.staging.is_relative_to(Path("/tmp/drcode"))
        assert [s.name for s in plan.skills] == ["demo"]
        skill = plan.skills[0]
        assert skill.has_scripts
        assert any("run.py" in f.relpath for f in skill.files)
        assert not plan.conflicts
        applied = apply_plan(plan)
        assert applied == [
            skill_install.AppliedSkill(
                name="demo",
                path=project_root / ".drcode" / "skills" / "demo",
                files=len(skill.files),
            )
        ]
    finally:
        plan.cleanup()

    installed_md = project_root / ".drcode" / "skills" / "demo" / "SKILL.md"
    assert installed_md.is_file()
    assert (project_root / ".drcode" / "skills" / "demo" / "bin" / "run.py").is_file()
    # The installed skill stays OFF for every role: skills_enabled is
    # never touched, and there is nothing to enable automatically.
    settings = ProjectSettingsStore(project_root).load()
    assert settings.skills_enabled == {}
    discovered = discover_skills(project_root)
    assert [s.name for s in discovered] == ["demo"]
    assert discovered[0].valid


def test_install_from_bare_repo_global_scope(
    project_root: Path, tmp_path: Path, user_config_dir: Path
) -> None:
    repo = _init_repo(tmp_path / "repo")
    _write_skill(repo, "greeting")
    _commit_all(repo, "skill")
    bare = tmp_path / "bare.git"
    _git("clone", "--bare", "-q", str(repo), str(bare))
    plan = build_plan(
        str(bare), project_root, "global", user_config_dir=user_config_dir
    )
    try:
        apply_plan(plan)
    finally:
        plan.cleanup()
    assert (user_config_dir / "skills" / "greeting" / "SKILL.md").is_file()
    # Nothing was written into the project.
    assert not (project_root / ".drcode" / "skills").exists()


def test_install_with_ref_and_subfolder(project_root: Path, tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "repo")
    _write_skill(repo, "top-level")  # exists, but outside the subfolder
    _write_skill(repo / "skills", "nested")
    _commit_all(repo, "nested")
    _git("-C", str(repo), "tag", "v1")
    plan = build_plan(f"{repo}#v1", project_root, "project")
    try:
        names = [s.name for s in plan.skills]
        assert "top-level" in names and "nested" in names
    finally:
        plan.cleanup()


# -- .gitignore guarantee ---------------------------------------------------------


def test_project_install_ensures_gitignore_entry(
    project_root: Path, tmp_path: Path
) -> None:
    repo = _init_repo(tmp_path / "repo")
    _write_skill(repo, "demo")
    _commit_all(repo, "skill")
    plan = build_plan(str(repo), project_root, "project")
    try:
        events: list[str] = []
        apply_plan(plan, on_event=events.append)
    finally:
        plan.cleanup()
    gitignore = project_root / ".gitignore"
    assert gitignore.is_file()
    text = gitignore.read_text(encoding="utf-8")
    assert text.endswith(".drcode/skills/\n")
    assert any(".gitignore" in event for event in events)


def test_project_install_gitignore_failure_degrades(
    project_root: Path, tmp_path: Path
) -> None:
    """An unwritable .gitignore must not fail the install (principle
    717651f7): the skill lands, the problem goes to on_event."""
    gitignore = project_root / ".gitignore"
    gitignore.write_text("build/\n", encoding="utf-8")
    gitignore.chmod(0o444)
    repo = _init_repo(tmp_path / "repo")
    _write_skill(repo, "demo")
    _commit_all(repo, "skill")
    plan = build_plan(str(repo), project_root, "project")
    try:
        events: list[str] = []
        applied = apply_plan(plan, on_event=events.append)
    finally:
        plan.cleanup()
        gitignore.chmod(0o644)
    assert [a.name for a in applied] == ["demo"]
    assert (project_root / ".drcode" / "skills" / "demo" / "SKILL.md").is_file()
    assert any("gitignore" in event for event in events)
    # The user's content was not clobbered by a partial write.
    assert (project_root / ".gitignore").read_text(encoding="utf-8") == "build/\n"


def test_global_install_leaves_project_gitignore_alone(
    project_root: Path, tmp_path: Path, user_config_dir: Path
) -> None:
    original = "build/\n"
    (project_root / ".gitignore").write_text(original, encoding="utf-8")
    repo = _init_repo(tmp_path / "repo")
    _write_skill(repo, "greeting")
    _commit_all(repo, "skill")
    plan = build_plan(
        str(repo), project_root, "global", user_config_dir=user_config_dir
    )
    try:
        apply_plan(plan)
    finally:
        plan.cleanup()
    assert (project_root / ".gitignore").read_text(encoding="utf-8") == original


def test_subfolder_restricts_the_search(project_root: Path, tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "repo")
    _write_skill(repo, "top-level")  # exists, but outside the subfolder
    _write_skill(repo / "skills", "nested")
    _commit_all(repo, "nested")
    staging = tmp_path / "staging"
    staging.mkdir()
    root = skill_install._download_source(
        skill_install.GitSource(url=str(repo), subfolder="skills"), staging
    )
    assert root == (staging / "repo" / "skills").resolve()
    assert [s.name for s in find_skills(root)[0]] == ["nested"]


def test_no_skills_found_is_an_error(project_root: Path, tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "repo")
    (repo / "readme.md").write_text("no skills here")
    _git("-C", str(repo), "add", "-A")
    _git(
        "-C",
        str(repo),
        "-c",
        "user.email=t@example.com",
        "-c",
        "user.name=t",
        "commit",
        "-m",
        "readme",
    )
    with pytest.raises(SkillInstallError, match="no skills found"):
        build_plan(str(repo), project_root)


def test_invalid_frontmatter_is_rejected(project_root: Path, tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "repo")
    (repo / "bad" / "SKILL.md").parent.mkdir(parents=True)
    (repo / "bad" / "SKILL.md").write_text("no frontmatter at all\n")
    _git("-C", str(repo), "add", "-A")
    _git(
        "-C",
        str(repo),
        "-c",
        "user.email=t@example.com",
        "-c",
        "user.name=t",
        "commit",
        "-m",
        "bad",
    )
    with pytest.raises(SkillInstallError, match="no skills found"):
        build_plan(str(repo), project_root)


# -- archives ------------------------------------------------------------------


def test_zip_archive_download_and_install(
    project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            "pack/writer/SKILL.md",
            b"---\nname: writer\ndescription: Writes text\n---\n\nBody",
        )
        script = zipfile.ZipInfo("pack/writer/tools/gen.sh")
        script.create_system = 3  # Unix — extraction preserves the mode
        script.external_attr = 0o755 << 16
        zf.writestr(script, b"#!/bin/sh\necho hi\n")
    payload = buf.getvalue()
    monkeypatch.setattr(
        skill_install, "_http_get", lambda url, cap, transport=None: payload
    )
    plan = build_plan("https://example.com/pack.zip", project_root)
    try:
        assert [s.name for s in plan.skills] == ["writer"]
        assert plan.skills[0].has_scripts
        text = format_plan(plan)
        assert "[executable]" in text
        assert "run them via run_bash" in text
        apply_plan(plan)
    finally:
        plan.cleanup()
    assert (
        project_root / ".drcode" / "skills" / "writer" / "tools" / "gen.sh"
    ).is_file()


def test_zip_slip_refused(
    project_root: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    payload = _zip_bytes({"pack/../../evil.txt": b"x"})
    monkeypatch.setattr(
        skill_install, "_http_get", lambda url, cap, transport=None: payload
    )
    with pytest.raises(SkillInstallError, match="traversal|absolute"):
        build_plan("https://example.com/pack.zip", project_root)
    assert not (tmp_path.parent / "evil.txt").exists()


def test_zip_symlink_entry_refused(
    project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("pack/writer/SKILL.md", b"---\nname: writer\n---\n")
        info = zipfile.ZipInfo("pack/writer/escape")
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(info, "/etc/passwd")
    payload = buf.getvalue()
    monkeypatch.setattr(
        skill_install, "_http_get", lambda url, cap, transport=None: payload
    )
    with pytest.raises(SkillInstallError, match="symlink"):
        build_plan("https://example.com/pack.zip", project_root)


def test_tar_symlink_escape_refused(
    project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tarfile

    buf = BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        info = tarfile.TarInfo("pack/writer/SKILL.md")
        data = b"---\nname: writer\n---\n"
        info.size = len(data)
        tf.addfile(info, BytesIO(data))
        link = tarfile.TarInfo("pack/writer/passwd")
        link.type = tarfile.SYMTYPE
        link.linkname = "/etc/passwd"
        tf.addfile(link)
    monkeypatch.setattr(
        skill_install, "_http_get", lambda url, cap, transport=None: buf.getvalue()
    )
    with pytest.raises(SkillInstallError, match="extract|archive"):
        build_plan("https://example.com/pack.tar.gz", project_root)


def test_download_size_cap(project_root: Path) -> None:
    with pytest.raises(SkillInstallError, match="cap"):
        skill_install._http_get(
            "https://example.com/big.zip",
            64,
            transport=_http_transport(b"x" * 128),
        )


def test_http_error_is_install_error(project_root: Path) -> None:
    with pytest.raises(SkillInstallError, match="404"):
        skill_install._http_get(
            "https://example.com/none.zip",
            64,
            transport=_http_transport(b"", status=404),
        )


def test_private_address_refused(project_root: Path) -> None:
    with pytest.raises(SkillInstallError, match="non-public"):
        skill_install._http_get(
            "http://127.0.0.1/skill.zip", 64, transport=_http_transport(b"x")
        )


# -- plans, conflicts, rollback --------------------------------------------------


def test_name_normalization() -> None:
    assert normalize_name("My Skill!!") == "my-skill"
    assert normalize_name("  Up and__Running  ") == "up-and__running"
    assert normalize_name("..") == "skill"
    assert normalize_name("") == "skill"


def test_conflict_requires_explicit_replace(project_root: Path, tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "repo")
    _write_skill(repo, "demo")
    _commit_all(repo, "skill")
    plan = build_plan(str(repo), project_root, "project")
    try:
        existing = project_root / ".drcode" / "skills" / "demo"
        existing.mkdir(parents=True)
        (existing / "SKILL.md").write_text("OLD")
        assert plan.conflicts == ["demo"]
        with pytest.raises(SkillInstallError, match="already exist"):
            apply_plan(plan)
        # Nothing was touched by the refusal.
        assert (existing / "SKILL.md").read_text() == "OLD"
        apply_plan(plan, replace=True)
        assert "Body of demo" in (existing / "SKILL.md").read_text()
    finally:
        plan.cleanup()


def test_rollback_on_failure(
    project_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = _init_repo(tmp_path / "repo")
    _write_skill(repo, "alpha")
    _write_skill(repo, "beta")
    _commit_all(repo, "skills")
    plan = build_plan(str(repo), project_root, "project")
    try:
        existing = project_root / ".drcode" / "skills" / "alpha"
        existing.mkdir(parents=True)
        (existing / "SKILL.md").write_text("OLD ALPHA")

        real_copy = skill_install._copy_plan_files

        def failing_copy(skill, dest: Path) -> None:
            if skill.name == "beta":
                raise OSError("disk exploded")
            real_copy(skill, dest)

        monkeypatch.setattr(skill_install, "_copy_plan_files", failing_copy)
        with pytest.raises(SkillInstallError, match="rolled back"):
            apply_plan(plan, replace=True)
        # alpha restored, beta absent, no staging leftovers in the catalog.
        assert (existing / "SKILL.md").read_text() == "OLD ALPHA"
        assert not (project_root / ".drcode" / "skills" / "beta").exists()
        leftovers = [
            p.name
            for p in (project_root / ".drcode" / "skills").iterdir()
            if p.name.startswith((".install-", ".backup-"))
        ]
        assert leftovers == []
    finally:
        plan.cleanup()


def test_find_skills_depth_and_outermost_win(tmp_path: Path) -> None:
    root = tmp_path / "tree"
    outer = _write_skill(root, "outer")
    inner = _write_skill(outer / "deep" / "deeper", "inner")
    assert [s.name for s in find_skills(root)[0]] == ["outer"]
    # The downloaded root itself may BE a skill folder (the SKILL.md
    # download case).
    assert [s.name for s in find_skills(inner)[0]] == ["inner"]


def test_plan_cleanup_removes_staging(project_root: Path, tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "repo")
    _write_skill(repo, "demo")
    _commit_all(repo, "skill")
    plan = build_plan(str(repo), project_root)
    staging = plan.staging
    assert staging.exists()
    plan.cleanup()
    assert not staging.exists()
