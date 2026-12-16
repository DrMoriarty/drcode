"""The bundled web client of `drcode serve` (wave W1): the ``webui``
assets, the static route of ``server/web.py`` and the client's §3 frame
rendering.

Two layers are verified:

- **Static smoke** — the aiohttp app serves ``/``, ``/app.js`` and
  ``/style.css`` from the bundled ``drcode/webui`` directory with the
  right content types, under the UNIFORM guard (a request without the
  token is still a 401 — the client carries it in the query string) and
  with ``Cache-Control: no-store``.

- **Frame rendering, without a browser** — ``app.js`` is written so its
  frame reducer (``createState`` / ``applyFrame``) touches the DOM only
  through one adapter (``browserDom``) with a deliberately minimal
  element surface. The tests load the REAL file in node (``shutil.which``
  gate — the suite has no JS toolchain dependency, the static layer
  above stands alone) over a ~40-line DOM shim implementing exactly that
  surface, feed it §3 protocol frames and assert on the rendered tree:
  the block lifecycle (``block_new``/``begin``/``append``/``thinking``/
  ``finish``), the one-frame tool-call block, the replay shape the
  server sends on connect, ``view_reset`` wiping the timeline and
  dropping stale-generation frames, and the notify/model_status/ticker
  side channels.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

import pytest
from aiohttp.test_utils import TestClient, TestServer

import drcode
from drcode.server.web import WebContext, make_app
from drcode.task_manager import TaskManager

TOKEN = "test-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}

#: The bundled client assets, resolved through the installed package
#: (editable install → src/, frozen bundle → the packaged data).
WEBUI_DIR = Path(drcode.__file__).resolve().parent / "webui"

NODE = shutil.which("node")


# -- static smoke -----------------------------------------------------------------


@pytest.fixture
async def client(manager: TaskManager) -> AsyncGenerator[TestClient, None]:
    ctx = WebContext(token=TOKEN, manager=manager)
    server = TestServer(make_app(ctx))
    tc = TestClient(server)
    await tc.start_server()
    yield tc
    await tc.close()


async def test_index_served(client: TestClient) -> None:
    resp = await client.get("/", params={"token": TOKEN})
    assert resp.status == 200
    assert resp.content_type == "text/html"
    assert resp.headers["Cache-Control"] == "no-store"
    body = await resp.text()
    assert 'id="timeline"' in body
    assert 'id="conn"' in body


async def test_app_js_served(client: TestClient) -> None:
    resp = await client.get("/app.js", params={"token": TOKEN})
    assert resp.status == 200
    assert "javascript" in resp.content_type
    body = await resp.text()
    # The testable reducer surface and the §3 events it speaks.
    for marker in ("applyFrame", "view_reset", "block_append", "block_thinking"):
        assert marker in body


async def test_style_css_served(client: TestClient) -> None:
    resp = await client.get("/style.css", params={"token": TOKEN})
    assert resp.status == 200
    assert resp.content_type == "text/css"


async def test_static_without_token_is_401(client: TestClient) -> None:
    # The uniform-guard invariant: no unauthenticated endpoint, static
    # assets included (the client passes the token via the query string).
    for path in ("/", "/app.js", "/style.css"):
        resp = await client.get(path)
        assert resp.status == 401, path


async def test_unknown_asset_is_404(client: TestClient) -> None:
    resp = await client.get("/secrets.js", params={"token": TOKEN})
    assert resp.status == 404


# -- frame rendering (node + minimal DOM shim) --------------------------------------

NODE_HARNESS = """\
"use strict";
const fs = require("fs");

global.__DR_NO_AUTOBOOT__ = true; // no browser boot, no WebSocket side effects
global.window = global;

// A minimal DOM: exactly the element surface drcode/webui/app.js uses
// (createElement / appendChild / removeChild / className / textContent /
// children / parentNode) — enough to assert on the rendered tree.
class El {
  constructor(tag) {
    this.tagName = tag.toUpperCase();
    this.children = [];
    this.parentNode = null;
    this._cls = "";
    this._text = "";
  }
  get className() { return this._cls; }
  set className(v) { this._cls = String(v); }
  get textContent() { return this._text; }
  set textContent(v) { this._text = String(v); }
  appendChild(c) {
    if (c.parentNode) { c.parentNode.removeChild(c); }
    c.parentNode = this;
    this.children.push(c);
    return c;
  }
  removeChild(c) {
    const i = this.children.indexOf(c);
    if (i >= 0) { this.children.splice(i, 1); }
    c.parentNode = null;
    return c;
  }
}

const els = {
  app: new El("div"),
  timeline: new El("main"),
  conn: new El("span"),
  "model-status": new El("span"),
  taskline: new El("span"),
  toasts: new El("div"),
};
global.document = {
  getElementById: (id) => els[id] || null,
  createElement: (tag) => new El(tag),
};

const app = require(process.argv[2]);
const frames = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
const st = app.createState(app.browserDom());
for (const f of frames) { app.applyFrame(st, f); }

function dump(el) {
  return {
    tag: el.tagName,
    class: el.className,
    text: el.textContent,
    children: el.children.map(dump),
  };
}
process.stdout.write(JSON.stringify({
  timeline: dump(els.timeline),
  conn: { text: els.conn.textContent, class: els.conn.className },
  modelStatus: {
    text: els["model-status"].textContent,
    class: els["model-status"].className,
  },
  taskline: els.taskline.textContent,
  toasts: dump(els.toasts).children,
  state: {
    task: st.task,
    epoch: st.epoch,
    blocks: st.blocks.map((b) => ({
      id: b.id, kind: b.kind, text: b.text,
      begun: b.begun, finished: b.finished, thinking: b.thinking,
    })),
  },
}));
"""


def frame(event: str, **fields: Any) -> dict[str, Any]:
    return {"event": event, **fields}


def run_webui(tmp_path: Path, frames: list[dict[str, Any]]) -> dict[str, Any]:
    """Load the REAL app.js in node over the DOM shim, feed the frames,
    dump the rendered tree + the reducer state as JSON."""
    assert NODE is not None
    harness = tmp_path / "harness.js"
    harness.write_text(NODE_HARNESS, encoding="utf-8")
    frames_file = tmp_path / "frames.json"
    frames_file.write_text(json.dumps(frames), encoding="utf-8")
    proc = subprocess.run(
        [NODE, str(harness), str(WEBUI_DIR / "app.js"), str(frames_file)],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    return json.loads(proc.stdout)


def blocks_of(dom: dict[str, Any]) -> list[dict[str, Any]]:
    return dom["timeline"]["children"]


requires_node = pytest.mark.skipif(NODE is None, reason="node is not installed")


@requires_node
async def test_block_lifecycle_renders_reasoning_stream(tmp_path: Path) -> None:
    dom = run_webui(
        tmp_path,
        [
            frame("view_reset", task="t1", epoch=2),
            frame(
                "block_new",
                task="t1",
                epoch=2,
                block="b7",
                kind="reasoning",
                at="2026-12-16T10:00:00+00:00",
            ),
            frame("block_begin", task="t1", epoch=2, block="b7"),
            frame("block_append", task="t1", epoch=2, block="b7", text="think"),
            frame("block_append", task="t1", epoch=2, block="b7", text="ing"),
            frame("block_thinking", task="t1", epoch=2, block="b7", on=True),
            frame("block_finish", task="t1", epoch=2, block="b7"),
        ],
    )
    assert dom["state"]["epoch"] == 2
    assert dom["state"]["task"] == "t1"
    assert dom["state"]["blocks"] == [
        {
            "id": "b7",
            "kind": "reasoning",
            "text": "thinking",
            "begun": True,
            "finished": True,
            "thinking": True,
        }
    ]
    (article,) = blocks_of(dom)
    assert article["tag"] == "ARTICLE"
    assert article["class"] == "block reasoning begun finished thinking"
    head, body = article["children"]
    assert head["class"] == "block-head"
    assert head["text"] == "reasoning"
    assert body["class"] == "block-text"
    assert body["text"] == "thinking"


@requires_node
async def test_tool_call_block_is_one_frame(tmp_path: Path) -> None:
    dom = run_webui(
        tmp_path,
        [
            frame("view_reset", task="t1", epoch=1),
            frame(
                "block_new",
                task="t1",
                epoch=1,
                block="b3",
                kind="tool_call",
                text="run_bash(ls -la)",
            ),
        ],
    )
    (article,) = blocks_of(dom)
    assert article["class"] == "block tool_call"
    assert article["children"][0]["text"] == "tool call"
    assert article["children"][1]["text"] == "run_bash(ls -la)"
    assert dom["state"]["blocks"][0]["text"] == "run_bash(ls -la)"


@requires_node
async def test_replay_frames_render_history(tmp_path: Path) -> None:
    # The exact shape StreamHub.replay_frames() sends on connect: per
    # block new → begin → full content → finish (as far as it got). No
    # view_reset precedes it — the first block frame adopts the view.
    dom = run_webui(
        tmp_path,
        [
            frame("block_new", task="t9", epoch=5, block="b1", kind="assistant"),
            frame("block_begin", task="t9", epoch=5, block="b1"),
            frame(
                "block_content", task="t9", epoch=5, block="b1", text="the answer is 42"
            ),
            frame("block_finish", task="t9", epoch=5, block="b1"),
            frame(
                "block_new",
                task="t9",
                epoch=5,
                block="b2",
                kind="tool_call",
                text="run_bash(pytest)",
            ),
        ],
    )
    first, second = blocks_of(dom)
    assert first["class"] == "block assistant begun finished"
    assert first["children"][1]["text"] == "the answer is 42"
    assert second["class"] == "block tool_call"
    assert second["children"][1]["text"] == "run_bash(pytest)"
    assert [b["id"] for b in dom["state"]["blocks"]] == ["b1", "b2"]
    assert dom["state"]["blocks"][0]["finished"] is True
    assert dom["state"]["blocks"][1]["finished"] is False


@requires_node
async def test_view_reset_wipes_timeline_and_drops_stale_frames(
    tmp_path: Path,
) -> None:
    dom = run_webui(
        tmp_path,
        [
            frame("view_reset", task="t1", epoch=2),
            frame("block_new", task="t1", epoch=2, block="b1", kind="reasoning"),
            frame("block_append", task="t1", epoch=2, block="b1", text="old run"),
            # The view switches generation: the timeline is wiped...
            frame("view_reset", task="t1", epoch=3),
            # ...a late delta of the OLD generation is dropped...
            frame("block_append", task="t1", epoch=2, block="b1", text=" stale"),
            # ...and the new generation renders from its own blocks.
            frame("block_new", task="t1", epoch=3, block="b2", kind="assistant"),
            frame("block_begin", task="t1", epoch=3, block="b2"),
            frame("block_append", task="t1", epoch=3, block="b2", text="new run"),
        ],
    )
    assert dom["state"]["epoch"] == 3
    assert [b["text"] for b in dom["state"]["blocks"]] == ["new run"]
    (article,) = blocks_of(dom)
    assert article["class"] == "block assistant begun"
    assert article["children"][1]["text"] == "new run"


@requires_node
async def test_side_channel_frames_render(tmp_path: Path) -> None:
    dom = run_webui(
        tmp_path,
        [
            frame("model_status", label="mock-model", state="probe"),
            frame("task_created", task="t1", title="Fix it", kind="bug", origin="rest"),
            frame(
                "task_status",
                task="t1",
                status="completed",
                old="active",
                origin="tester",
            ),
            frame(
                "notify", title="merge", message="conflict ahead", severity="warning"
            ),
        ],
    )
    assert dom["modelStatus"]["text"] == "mock-model"
    assert dom["modelStatus"]["class"] == "model-status probe"
    assert dom["taskline"] == "task #t1: active → completed"
    (toast,) = dom["toasts"]
    assert toast["class"] == "toast warning"
    title, message = toast["children"]
    assert title["text"] == "merge"
    assert message["text"] == "conflict ahead"
