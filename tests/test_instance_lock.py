"""`drcode.instance_lock` — the `.drcode/tui.json` instance descriptor."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from drcode import instance_lock
from drcode.gitignore import GITIGNORE_ENTRIES
from drcode.instance_lock import (
    InstanceInfo,
    claim,
    find_live_instance,
    foreign_host_instance,
    instance_path,
    local_hostname,
    release,
)
from drcode.version import app_version


def _write(root: Path, **fields: object) -> Path:
    descriptor = {
        "pid": os.getpid(),
        "started_at": "2025-01-01T00:00:00+00:00",
        "hostname": local_hostname(),
        "version": "1.0.0",
    }
    descriptor.update(fields)
    path = instance_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(descriptor), encoding="utf-8")
    return path


@pytest.fixture
def sleeper():
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        yield proc
    finally:
        proc.kill()
        proc.wait()


def _dead_pid() -> int:
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


def test_path_and_gitignore(tmp_path: Path) -> None:
    assert instance_path(tmp_path) == tmp_path / ".drcode" / "tui.json"
    assert ".drcode/tui.json" in GITIGNORE_ENTRIES


def test_claim_writes_valid_descriptor(tmp_path: Path) -> None:
    info = claim(tmp_path)
    path = instance_path(tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["pid"] == os.getpid()
    assert data["hostname"] == local_hostname()
    assert data["version"] == app_version()
    assert data["started_at"]
    assert InstanceInfo.model_validate(data) == info
    # no temp leftovers
    assert [p.name for p in path.parent.iterdir()] == ["tui.json"]


def test_claim_overwrites_corrupted_file(tmp_path: Path) -> None:
    path = instance_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text("{broken", encoding="utf-8")
    claim(tmp_path)
    assert json.loads(path.read_text(encoding="utf-8"))["pid"] == os.getpid()


def test_find_sees_live_foreign_pid(tmp_path: Path, sleeper) -> None:
    _write(tmp_path, pid=sleeper.pid)
    found = find_live_instance(tmp_path)
    assert found is not None
    assert found.pid == sleeper.pid


def test_own_pid_is_not_a_conflict(tmp_path: Path) -> None:
    claim(tmp_path)
    assert find_live_instance(tmp_path) is None


def test_dead_pid_is_free(tmp_path: Path) -> None:
    _write(tmp_path, pid=_dead_pid())
    assert find_live_instance(tmp_path) is None


def test_missing_file_is_free(tmp_path: Path) -> None:
    assert find_live_instance(tmp_path) is None


@pytest.mark.parametrize(
    "raw",
    [
        "{not json",
        "",
        "[1, 2]",
        '{"pid": 1}',
        '{"pid": "x", "hostname": "h"}',
        '{"pid": -5, "hostname": "h"}',
    ],
)
def test_corrupted_descriptor_is_no_descriptor(tmp_path: Path, raw: str) -> None:
    path = instance_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text(raw, encoding="utf-8")
    assert find_live_instance(tmp_path) is None
    assert foreign_host_instance(tmp_path) is None
    assert release(tmp_path) is False
    assert path.exists()


def test_undecodable_bytes_do_not_crash(tmp_path: Path) -> None:
    path = instance_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"\xff\xfe\x00garbage")
    assert find_live_instance(tmp_path) is None


def test_foreign_hostname_is_not_a_conflict(tmp_path: Path, sleeper) -> None:
    path = _write(tmp_path, pid=sleeper.pid, hostname="some-other-host.invalid")
    assert find_live_instance(tmp_path) is None
    # not erased by the check, and reported separately
    assert path.exists()
    foreign = foreign_host_instance(tmp_path)
    assert foreign is not None
    assert foreign.hostname == "some-other-host.invalid"


def test_hostname_comparison_ignores_case(
    tmp_path: Path, sleeper, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(instance_lock.socket, "gethostname", lambda: "MyHost")
    _write(tmp_path, pid=sleeper.pid, hostname="myhost")
    assert find_live_instance(tmp_path) is not None


def test_release_removes_own_descriptor(tmp_path: Path) -> None:
    claim(tmp_path)
    assert release(tmp_path) is True
    assert not instance_path(tmp_path).exists()
    assert release(tmp_path) is False  # already gone


def test_release_keeps_foreign_descriptor(tmp_path: Path, sleeper) -> None:
    path = _write(tmp_path, pid=sleeper.pid)
    assert release(tmp_path) is False
    assert path.exists()
    assert json.loads(path.read_text(encoding="utf-8"))["pid"] == sleeper.pid


def test_release_keeps_own_pid_from_foreign_host(tmp_path: Path) -> None:
    path = _write(tmp_path, hostname="some-other-host.invalid")
    assert release(tmp_path) is False
    assert path.exists()
