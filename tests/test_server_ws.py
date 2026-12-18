"""The /ws stream channel of `drcode serve` (epic E3).

The tests drive the full stack: the assembled headless pipeline
(``ServerAppState``) behind the aiohttp app (``make_app`` with the
host's ``StreamHub``), a scripted stub model (``tests/network_mocks`` —
no network anywhere) and aiohttp's WS test client. Verified here: the
token gate of the handshake, the live block lifecycle with the §3
addressing (task/epoch/block), the replay of the current run on
reconnect (and its per-run reset), ``view_reset`` on a view switch,
the task-status broadcasts from the TaskManager listeners, the
append-delta coalescing and the REST transcript endpoint.
"""

from __future__ import annotations

import asyncio
import io
import json
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

import pytest
from aiohttp import WSMsgType, WSServerHandshakeError
from aiohttp.test_utils import TestClient, TestServer

from drcode import agent_model
from drcode.models import TaskKind, TaskStatus
from drcode.server import ServerAppState, ServerHost
from drcode.server.blocks import StreamHub
from drcode.server.web import CTX_KEY, WebContext, make_app
from tests.network_mocks import ScriptedState, text_response, wait_until

TOKEN = "test-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


@pytest.fixture
def configured_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DRCODE_MODEL", "mock-model")
    monkeypatch.setenv("DRCODE_API_KEY", "mock-key")
    monkeypatch.setenv("DRCODE_BASE_URL", "http://127.0.0.1:1/v1")


@pytest.fixture
def scripted(monkeypatch: pytest.MonkeyPatch) -> ScriptedState:
    state = ScriptedState()
    monkeypatch.setattr(
        agent_model, "build_model", lambda cfg, announce_wait=None: state.model()
    )
    return state


@pytest.fixture
async def client(manager: Any) -> AsyncGenerator[TestClient, None]:
    """The plain server over the conftest manager + a fresh hub (the
    tests that need the LIVE pipeline build their own server inline)."""
    ctx = WebContext(token=TOKEN, manager=manager, stream_hub=StreamHub())
    server = TestServer(make_app(ctx))
    client = TestClient(server)
    await client.start_server()
    yield client
    await client.close()


def make_app_state(project_root: Path) -> ServerAppState:
    return ServerAppState(project_root, host=ServerHost(out=io.StringIO()))


async def serve(app: ServerAppState) -> TestClient:
    """The server over the live pipeline's own hub, wired the way
    ``run_serve`` wires it."""
    ctx = WebContext(
        token=TOKEN, manager=app.manager, stream_hub=app.server_host.stream_hub
    )
    client = TestClient(TestServer(make_app(ctx)))
    await client.start_server()
    return client


async def ws_connect(client: TestClient, token: str | None = TOKEN) -> Any:
    params = {"token": token} if token is not None else None
    return await client.ws_connect("/ws", params=params)


class FrameReader:
    """Background collector of the WS text frames (parsed JSON dicts)."""

    def __init__(self, ws: Any) -> None:
        self.frames: list[dict[str, Any]] = []
        self._task = asyncio.create_task(self._read(ws))

    async def _read(self, ws: Any) -> None:
        async for msg in ws:
            if msg.type is WSMsgType.TEXT:
                self.frames.append(json.loads(msg.data))
            elif msg.type in (WSMsgType.CLOSED, WSMsgType.CLOSE, WSMsgType.ERROR):
                break

    async def stop(self) -> None:
        self._task.cancel()
        try:
            await self._task
        except asyncio.CancelledError:
            pass


def of(frames: list[dict[str, Any]], event: str) -> list[dict[str, Any]]:
    return [f for f in frames if f.get("event") == event]


async def start_research_run(
    app: ServerAppState,
    scripted: ScriptedState,
    text: str,
    title: str = "demo",
) -> Any:
    task = app.manager.create(title, "do it", kind=TaskKind.RESEARCH)
    task.status = TaskStatus.ACTIVE
    app.manager.storage.save(task)
    scripted.steps = [text_response(text)]
    app.start_task_run(task.id)
    await asyncio.wait_for(app.wait_task_run(task.id), 30)
    return task


# -- the handshake gate ------------------------------------------------------------


async def test_ws_without_or_bad_token_is_refused(client: TestClient) -> None:
    with pytest.raises(WSServerHandshakeError) as no_token:
        await ws_connect(client, token=None)
    assert no_token.value.status == 401
    with pytest.raises(WSServerHandshakeError) as bad_token:
        await ws_connect(client, token="wrong")
    assert bad_token.value.status == 401


# -- the live block lifecycle -------------------------------------------------------


async def test_ws_streams_block_lifecycle(
    project_root: Path,
    configured_env: None,
    scripted: ScriptedState,
) -> None:
    app = make_app_state(project_root)
    client = await serve(app)
    try:
        ws = await ws_connect(client)
        reader = FrameReader(ws)
        task = await start_research_run(app, scripted, "ws says hi")

        await wait_until(
            lambda: any(f.get("event") == "block_finish" for f in reader.frames),
            what="block_finish frame",
        )
        await reader.stop()

        # block_new first, addressed task/epoch/block/kind.
        news = of(reader.frames, "block_new")
        assert news, "no block_new received"
        first = news[0]
        assert first["kind"] == "assistant"
        assert first["task"] == task.id
        assert first["epoch"] == 0
        block_id = first["block"]
        assert block_id.startswith("b")

        # Appends carry the streamed text under the same addressing.
        appends = of(reader.frames, "block_append")
        assert "".join(a["text"] for a in appends) == "ws says hi"
        assert all(a["task"] == task.id for a in appends)
        assert all(a["epoch"] == 0 for a in appends)
        assert all(a["block"] == block_id for a in appends)

        # Strict order: new → appends → finish.
        order = [f["event"] for f in reader.frames]
        assert order.index("block_new") < order.index("block_append")
        assert order.index("block_append") < order.index("block_finish")
        assert of(reader.frames, "block_finish")[0]["block"] == block_id
    finally:
        await client.close()


async def test_ws_replays_current_run_on_reconnect(
    project_root: Path,
    configured_env: None,
    scripted: ScriptedState,
) -> None:
    app = make_app_state(project_root)
    client = await serve(app)
    try:
        task = await start_research_run(app, scripted, "replayed text")

        # Connect only AFTER the run completed: everything received is
        # the replay built from the hub's accumulated blocks.
        ws = await ws_connect(client)
        reader = FrameReader(ws)
        await wait_until(
            lambda: any(f.get("event") == "block_finish" for f in reader.frames),
            what="replayed block_finish",
        )
        await reader.stop()
        await ws.close()

        # The assistant block never `begin()`s on the server (the
        # pipeline starts only reasoning blocks) — the replay carries
        # new → full content → finish.
        sequence = [(f["event"], f.get("kind")) for f in reader.frames]
        assert sequence == [
            ("block_new", "assistant"),
            ("block_content", "assistant"),
            ("block_finish", "assistant"),
        ]
        content = of(reader.frames, "block_content")[0]
        assert content["text"] == "replayed text"
        assert content["task"] == task.id
        assert content["epoch"] == 0

        # A NEW RUN of the SAME task resets the replay history (the
        # reset fires at the new run's worker spawn): a fresh
        # connection replays ONLY the current run's blocks.
        app.manager.send(task.id, "second run")
        task = app.manager.get(task.id)
        task.status = TaskStatus.ACTIVE
        app.manager.storage.save(task)
        scripted.steps = [text_response("second run")]
        app.start_task_run(task.id)
        await asyncio.wait_for(app.wait_task_run(task.id), 30)
        task2 = task
        ws2 = await ws_connect(client)
        reader2 = FrameReader(ws2)
        await wait_until(
            lambda: any(f.get("event") == "block_finish" for f in reader2.frames),
            what="second run's replayed block_finish",
        )
        await reader2.stop()
        await ws2.close()
        assert {f.get("kind") for f in of(reader2.frames, "block_new")} == {"assistant"}
        contents = [f["text"] for f in of(reader2.frames, "block_content")]
        assert "replayed text" not in contents
        assert any("second run" in c for c in contents)
        assert all(f["task"] == task2.id for f in reader2.frames)
    finally:
        await client.close()


async def test_ws_view_reset_carries_epoch(project_root: Path) -> None:
    app = make_app_state(project_root)
    client = await serve(app)
    try:
        ws = await ws_connect(client)
        reader = FrameReader(ws)
        other = app.manager.create("other", "other body", kind=TaskKind.RESEARCH)
        app.view_task(other.id)
        await wait_until(
            lambda: any(f.get("event") == "view_reset" for f in reader.frames),
            what="view_reset frame",
        )
        await reader.stop()
        reset = of(reader.frames, "view_reset")[0]
        assert reset["task"] == other.id
        assert reset["epoch"] == 1
    finally:
        await client.close()


async def test_ws_task_status_events_from_listeners(
    client: TestClient,
    manager: Any,
) -> None:
    """The TaskManager listeners (creation / status) reach the WS
    subscribers as task_created / task_status frames."""
    ws = await ws_connect(client)
    reader = FrameReader(ws)
    resp = await client.post(
        "/tasks", headers=AUTH, json={"text": "status me", "kind": "bug"}
    )
    assert resp.status == 201
    task_id = (await resp.json())["task"]["id"]
    await wait_until(
        lambda: any(f.get("event") == "task_created" for f in reader.frames),
        what="task_created frame",
    )
    resp = await client.post(f"/tasks/{task_id}/hold", headers=AUTH, json={"on": True})
    assert resp.status == 200
    await wait_until(
        lambda: any(f.get("event") == "task_status" for f in reader.frames),
        what="task_status frame",
    )
    await reader.stop()
    created = of(reader.frames, "task_created")[0]
    assert created["task"] == task_id
    assert created["kind"] == "bug"
    status = of(reader.frames, "task_status")[0]
    assert status["task"] == task_id
    assert status["status"] == "hold"
    assert status["old"] == "queued"


# -- append-delta coalescing --------------------------------------------------------


async def test_ws_coalesces_consecutive_appends_of_one_block(
    client: TestClient,
) -> None:
    hub: StreamHub = client.app[CTX_KEY].stream_hub  # type: ignore[attr-defined]
    ws = await ws_connect(client)
    reader = FrameReader(ws)
    await asyncio.sleep(0)  # let the subscription land

    # A firehose of deltas lands in the queue in one synchronous burst;
    # the pump must wake once and ship ONE merged frame.
    for i in range(100):
        hub.broadcast_frame(
            {
                "event": "block_append",
                "task": "t1",
                "epoch": 0,
                "block": "b1",
                "kind": "reasoning",
                "text": f"{i};",
            }
        )
    await wait_until(
        lambda: any(
            f.get("event") == "block_append" and f.get("text", "").endswith("99;")
            for f in reader.frames
        ),
        what="fully coalesced append",
    )
    await asyncio.sleep(0.05)  # let any straggler frames arrive too
    appends = of(reader.frames, "block_append")
    assert len(appends) == 1
    assert appends[0]["text"] == ";".join(str(i) for i in range(100)) + ";"
    assert appends[0]["block"] == "b1"

    # Order is preserved: a later frame never jumps before the
    # coalesced append.
    hub.broadcast_frame(
        {
            "event": "block_finish",
            "task": "t1",
            "epoch": 0,
            "block": "b1",
            "kind": "reasoning",
        }
    )
    await wait_until(
        lambda: any(f.get("event") == "block_finish" for f in reader.frames),
        what="finish after merged append",
    )
    await reader.stop()
    order = [f["event"] for f in reader.frames]
    assert order.index("block_append") < order.index("block_finish")


async def test_ws_coalescing_never_merges_different_blocks(
    client: TestClient,
) -> None:
    hub: StreamHub = client.app[CTX_KEY].stream_hub  # type: ignore[attr-defined]
    ws = await ws_connect(client)
    reader = FrameReader(ws)
    await asyncio.sleep(0)

    # Two consecutive bursts of different blocks: each block's appends
    # coalesce into ONE frame; blocks never merge with each other.
    for i in range(10):
        hub.broadcast_frame(
            {
                "event": "block_append",
                "task": "t1",
                "epoch": 0,
                "block": "b1",
                "kind": "assistant",
                "text": f"b1-{i}",
            }
        )
    for i in range(10):
        hub.broadcast_frame(
            {
                "event": "block_append",
                "task": "t1",
                "epoch": 0,
                "block": "b2",
                "kind": "assistant",
                "text": f"b2-{i}",
            }
        )
    await wait_until(
        lambda: len(of(reader.frames, "block_append")) >= 2,
        what="appends for both blocks",
    )
    await asyncio.sleep(0.05)
    await reader.stop()
    appends = of(reader.frames, "block_append")
    assert len(appends) == 2
    by_block = {a["block"]: a["text"] for a in appends}
    assert by_block["b1"] == "".join(f"b1-{i}" for i in range(10))
    assert by_block["b2"] == "".join(f"b2-{i}" for i in range(10))


# -- the REST transcript endpoint ----------------------------------------------------


async def test_get_task_messages_serves_persistent_transcript(
    client: TestClient,
    manager: Any,
) -> None:
    task = manager.create("history", "body", kind=TaskKind.RESEARCH)
    task.messages = [
        {"role": "user", "parts": [{"kind": "prompt", "content": "go"}]},
        {"role": "assistant", "parts": [{"kind": "text", "content": "done"}]},
    ]
    manager.storage.save(task)
    resp = await client.get(f"/tasks/{task.id}/messages", headers=AUTH)
    assert resp.status == 200
    payload = await resp.json()
    assert payload["task"] == task.id
    assert payload["messages"][0]["parts"][0]["content"] == "go"
    assert payload["messages"][1]["role"] == "assistant"


# -- the merge_state frame (M2) -------------------------------------------------------


@pytest.fixture
def merge_ws_env(project_root: Path, manager: Any) -> tuple[str, Any, Path]:
    """The merge-aware git sandbox of the frame test (a compact twin of
    ``test_server_web.git_env`` — a task branch in a real worktree,
    diverged so `prepare` parks a conflict)."""
    import subprocess as sp

    from drcode.settings import ProjectSettings, TaskIsolation
    from drcode.task_env import TaskEnvironment

    def git(cwd: Path, *args: str) -> None:
        proc = sp.run(
            ["git", *args], cwd=cwd, capture_output=True, text=True, check=False
        )
        assert proc.returncode == 0, f"git {args}: {proc.stderr}"

    git(project_root, "init", "-q", "-b", "main")
    git(project_root, "config", "user.email", "test@example.com")
    git(project_root, "config", "user.name", "test")
    git(project_root, "config", "merge.conflictstyle", "zdiff3")
    (project_root / "shared.txt").write_text("line1\nline2\nline3\n")
    git(project_root, "add", "-A")
    git(project_root, "commit", "-q", "-m", "base")
    task = manager.create("merge me", "body")
    worktree = project_root / ".drcode" / "worktrees" / task.id
    git(project_root, "worktree", "add", "-q", "-b", f"drcode/{task.id}", str(worktree))
    (worktree / "shared.txt").write_text("line1\ntask line\nline3\n")
    git(worktree, "commit", "-qam", "task side")
    (project_root / "shared.txt").write_text("line1\nmain line\nline3\n")
    git(project_root, "commit", "-qam", "main side")
    env = TaskEnvironment(
        project_root, ProjectSettings(task_isolation=TaskIsolation.WORKTREE)
    )
    return task.id, env, worktree


async def test_ws_merge_state_frame_after_mutation(
    merge_ws_env: Any,
    manager: Any,
) -> None:
    """Every merge mutation broadcasts a `merge_state` frame carrying the
    FRESH snapshot (mode / in_progress / report / needs_human) — the WS
    client follows the transitions without polling."""
    task_id, env, _worktree = merge_ws_env
    ctx = WebContext(
        token=TOKEN,
        manager=manager,
        stream_hub=StreamHub(),
        task_env=env,
    )
    server = TestServer(make_app(ctx))
    ws_client = TestClient(server)
    await ws_client.start_server()
    try:
        ws = await ws_connect(ws_client)
        reader = FrameReader(ws)
        resp = await ws_client.post(
            f"/tasks/{task_id}/merge/prepare", headers=AUTH, json={}
        )
        assert resp.status == 200
        await wait_until(
            lambda: any(f.get("event") == "merge_state" for f in reader.frames),
            what="merge_state frame",
        )
        frame = of(reader.frames, "merge_state")[0]
        assert frame["task"] == task_id
        assert frame["mode"] == "conflict"
        assert frame["in_progress"] is True
        assert frame["report"] is not None
        assert frame["needs_human"] is False

        # The commit mutation's frame carries the conclusion: no merge
        # in progress anymore and the report gone.
        resp = await ws_client.post(
            f"/tasks/{task_id}/merge/resolve",
            headers=AUTH,
            json={"path": "shared.txt", "hunks": [0], "choice": "theirs"},
        )
        assert resp.status == 200
        await wait_until(
            lambda: len(of(reader.frames, "merge_state")) >= 2,
            what="resolve's merge_state frame",
        )
        resp = await ws_client.post(
            f"/tasks/{task_id}/merge/commit", headers=AUTH, json={}
        )
        assert resp.status == 200
        await wait_until(
            lambda: len(of(reader.frames, "merge_state")) >= 3,
            what="commit's merge_state frame",
        )
        await reader.stop()
        last = of(reader.frames, "merge_state")[-1]
        assert last["in_progress"] is False
        assert last["report"] is None
        await ws.close()
    finally:
        await ws_client.close()


async def test_ws_merge_progress_frames_stream_the_op_stages(
    merge_ws_env: Any,
    manager: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The long ops stream their stage boundaries as ``merge_progress``
    frames: prepare emits one frame per engine step (plus the finished
    one), the checks funnel one per stage — the TUI progress panel's WS
    transport, no polling on the client side."""
    from drcode import merge_resolver

    task_id, env, _worktree = merge_ws_env

    def fake_check(name: str, ok: bool) -> Any:
        def run(_worktree: Any) -> merge_resolver.CheckResult:
            return merge_resolver.CheckResult(name=name, ok=ok, output=f"{name} out")

        return run

    monkeypatch.setattr(merge_resolver, "compile_check", fake_check("compile", True))
    monkeypatch.setattr(merge_resolver, "ruff_check", fake_check("ruff", True))
    monkeypatch.setattr(merge_resolver, "pyright_check", fake_check("pyright", True))
    monkeypatch.setattr(
        merge_resolver, "run_test_suite", fake_check("test suite", False)
    )

    ctx = WebContext(
        token=TOKEN,
        manager=manager,
        stream_hub=StreamHub(),
        task_env=env,
    )
    server = TestServer(make_app(ctx))
    ws_client = TestClient(server)
    await ws_client.start_server()
    try:
        ws = await ws_connect(ws_client)
        reader = FrameReader(ws)
        resp = await ws_client.post(
            f"/tasks/{task_id}/merge/prepare", headers=AUTH, json={}
        )
        assert resp.status == 200
        await wait_until(
            lambda: any(
                f.get("event") == "merge_progress" and f.get("finished")
                for f in reader.frames
            ),
            what="the final prepare frame",
        )
        prep = of(reader.frames, "merge_progress")
        assert all(f["task"] == task_id for f in prep)
        assert all(f["phase"] == "prepare" for f in prep)
        first = prep[0]
        assert first["current"] == "worktree"
        assert first["finished"] is False
        assert [s["key"] for s in first["stages"]] == [
            "worktree",
            "merge",
            "triage",
            "auto-resolve",
        ]
        assert first["percent"] < 100
        final = prep[-1]
        assert final["finished"] is True
        assert final["ok"] is True
        assert final["current"] is None
        assert final["percent"] == 100
        assert all(s["status"] == "done" for s in final["stages"])

        # The funnel streams its four stages too (stubs — no toolchain).
        resp = await ws_client.post(
            f"/tasks/{task_id}/merge/checks", headers=AUTH, json={}
        )
        assert resp.status == 200
        await wait_until(
            lambda: any(
                f.get("event") == "merge_progress"
                and f.get("phase") == "checks"
                and f.get("finished")
                for f in reader.frames
            ),
            what="the final checks frame",
        )
        checks = [
            f for f in of(reader.frames, "merge_progress") if f["phase"] == "checks"
        ]
        started = {f["current"] for f in checks if not f["finished"] and f["current"]}
        assert started == {"compile", "ruff", "pyright", "pytest"}
        checks_final = checks[-1]
        assert checks_final["finished"] is True
        assert checks_final["ok"] is False
        rows = {s["key"]: s for s in checks_final["stages"]}
        assert rows["compile"]["ok"] is True
        assert rows["pytest"]["ok"] is False
        await reader.stop()
        await ws.close()
    finally:
        await ws_client.close()
