"""The bundled web client of `drcode serve` (waves W1+W2): the ``webui``
assets, the static route of ``server/web.py``, the client's §3 frame
rendering and its W2 task-management surface.

Four layers are verified:

- **Static smoke** — the aiohttp app serves ``/``, ``/app.js`` and
  ``/style.css`` from the bundled ``drcode/webui`` directory with the
  right content types, under the UNIFORM guard (a request without the
  token is still a 401 — the client carries it in the query string) and
  with ``Cache-Control: no-store``; the W2 page carries the task panel
  (list, create form, input form) and ``app.js`` the control surface.

- **Frame rendering, without a browser** — ``app.js`` is written so its
  frame reducer (``createState`` / ``applyFrame``) touches the DOM only
  through one adapter (``browserDom``) with a deliberately minimal
  element surface. The tests load the REAL file in node (``shutil.which``
  gate — the suite has no JS toolchain dependency, the static layer
  above stands alone) over a ~50-line DOM shim implementing exactly that
  surface, feed it §3 protocol frames and assert on the rendered tree:
  the block lifecycle (``block_new``/``begin``/``append``/``thinking``/
  ``finish``), the one-frame tool-call block, the replay shape the
  server sends on connect, ``view_reset`` wiping the timeline and
  dropping stale-generation frames, and the notify/model_status/ticker
  side channels.

- **Task panel, live (W2)** — the same reducer keeps the task list in
  sync from the WS task events alone: ``task_created`` appends a row,
  ``task_status`` moves its status (the queue progression after any
  mutation is visible without a refetch), ``task_removed`` drops it and
  clears the selection.

- **Management scenarios, via REST-mocked server (W2)** — the control
  layer (``restClient`` + ``loadTasks``/``createTask``/``sendInput``/
  ``setHold``/``cancelTask``/``markDone``/``setKind``/``setDeps`` — plus
  the ``addDep``/``removeDep`` wrappers that recompute the FULL
  ``depends_on`` array from the merged summary) is driven against
  a canned transport that
  imitates the §5 endpoints (``test_server_web.py`` covers the real
  ones): the requests hit the right method/path with the right body,
  every response summary merges back into the panel, and a failed
  mutation (400/409) degrades into an error toast — never an exception.

- **Confirm dialog (destructive lifecycle ops)** — cancel and mark done
  abort the task's active run on the server, so their buttons go through
  a modal confirm (``askConfirm``/``confirmResolve`` over the
  ``#confirm-layer`` skeleton of ``index.html``): opening the dialog
  sends NOTHING, only an explicit confirm issues the deferred POST, and
  Escape (a document keydown wired by ``wireForms``) plus the cancel
  button close it without any request. The same node harness drives the
  real wiring — clicks and keys are dispatched against the listeners
  the exported ``wireForms`` attaches.

- **Activity panel (the dev-transcript feed)** — the selected task's
  recorded history over the EXISTING ``GET /tasks/{id}/messages``
  endpoint (no new server surface): the ``#task-activity`` button opens
  the panel and fetches the transcript ON DEMAND (never per tick), the
  feed renders user prompts / thinking / assistant text / tool calls
  (``extractActivity``, the client-side mirror of
  ``transcript.extract_display``), a task with no history shows the
  empty state, a failed fetch degrades into an error toast, an explicit
  toggle collapses without a refetch, a selection change while open
  re-targets the panel, and a ``block_finish`` / ``task_status`` WS
  frame of the open task triggers ONE deduped refetch — no timer
  polling.

- **Todo panel (the selected task's checklist, read-only)** — the
  ``Task.todos`` checklist over the EXISTING ``GET /tasks/{id}``
  endpoint (the full payload already carries ``"todos"``): fetched on
  selection (``selectTask`` fires it through the wiring's rest seam)
  and cheaply refreshed by any block / ``task_status`` frame of the
  selected task (a todo mutation is an agent ``todo_create`` /
  ``todo_update`` tool call, i.e. it arrives as block/tool_call
  frames) — one deduped refetch per burst, no timer polling. Rows
  render done/undone (``.done`` struck-through-dim, the TUI sidebar
  panel's discipline), a task with an empty checklist shows the
  explicit empty state, a removed task clears the panel, a failed
  fetch degrades into an error toast, and a slow response for a
  superseded selection is discarded by the request ordinal. No
  interactive toggle: the agent owns the list.

- **Merge screen (M3, ``webui/merge.js``)** — the HTTP counterpart of
  the TUI merge screens over the W7+M2 merge API: a per-task row button
  routes to the screen (``openMerge``), the snapshot + file list render
  from the two reads, a file row opens the hunk detail (ours/base/
  theirs sections, one choice button per hunk → ``POST …/merge/
  resolve`` with ``hunks:[i]``, whole-file ``side: true`` buttons for
  the markerless kinds), the manual-edit mode of the file detail (M4,
  the web counterpart of the TUI's external editor: an edit button
  opens a textarea seeded from the GET content, save PUTs it to
  ``PUT …/merge/files/{path}`` — the server stages marker-free content
  and refuses markers with a 400, which leaves the editor open with
  the user's text intact — cancel discards, and a save refreshes the
  file detail and the file list), the checks funnel runs from the ``checks``
  button and renders its stages, the ff/staged numstat modes show the
  per-file unified diff, and an unavailable merge (``mode: null``)
  greys every action out. The screen lives by the ``merge_state`` WS
  frame (``applyMergeFrame`` patches the open screen in place — no
  refetch, no polling), and its irreversible mains (commit / abort /
  ff) go through the SAME confirm dialog as cancel/mark-done (the
  ``merge-*`` kinds of ``askConfirm``/``confirmResolve``): opening
  sends nothing, Escape/cancel dismiss without a request, only an
  explicit confirm issues the POST. No git call exists anywhere in the
  client — REST/WS only.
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


async def test_index_carries_the_w2_task_panel(client: TestClient) -> None:
    # The W2 page: task list, create form (text/title/kind), the input
    # form of the selected task.
    resp = await client.get("/", params={"token": TOKEN})
    assert resp.status == 200
    body = await resp.text()
    for marker in (
        'id="tasks"',
        'id="task-form"',
        'id="task-text"',
        'id="task-title"',
        'id="task-kind"',
        'id="task-input-text"',
        'id="task-input-send"',
        'id="task-retype-kind"',
        'id="task-retype"',
        'id="task-done"',
        'id="task-deps"',
        'id="task-deps-list"',
        'id="task-dep-add"',
        'id="task-dep-add-btn"',
        # the task-list filters (search + status/kind + reset)
        'id="task-filter-text"',
        'id="task-filter-status"',
        'id="task-filter-kind"',
        'id="task-filter-clear"',
        # the confirm-dialog layer over the destructive lifecycle ops
        'id="confirm-layer"',
        'id="confirm-text"',
        'id="confirm-ok"',
        'id="confirm-cancel"',
    ):
        assert marker in body, marker


async def test_app_js_carries_the_w2_control_surface(client: TestClient) -> None:
    resp = await client.get("/app.js", params={"token": TOKEN})
    assert resp.status == 200
    body = await resp.text()
    for marker in (
        "restClient",
        "loadTasks",
        "createTask",
        "sendInput",
        "setHold",
        "cancelTask",
        "markDone",
        "setKind",
        "setDeps",
        "addDep",
        "removeDep",
        "setTaskFilter",
        "clearTaskFilters",
        "visibleTasks",
        "askConfirm",
        "confirmResolve",
        "wireForms",
        "renderTasks",
        "task_status",
    ):
        assert marker in body, marker


async def test_app_js_carries_the_activity_surface(client: TestClient) -> None:
    resp = await client.get("/app.js", params={"token": TOKEN})
    assert resp.status == 200
    body = await resp.text()
    for marker in (
        "toggleActivity",
        "closeActivity",
        "loadActivity",
        "extractActivity",
        "/messages",
        "maybeRefreshActivity",
    ):
        assert marker in body, marker


async def test_index_carries_the_activity_panel(client: TestClient) -> None:
    resp = await client.get("/", params={"token": TOKEN})
    assert resp.status == 200
    body = await resp.text()
    for marker in (
        'id="task-activity"',
        'id="activity-panel"',
        'id="activity-title"',
        'id="activity-list"',
        'id="activity-refresh"',
        'id="activity-close"',
    ):
        assert marker in body, marker


async def test_index_carries_the_todo_panel(client: TestClient) -> None:
    resp = await client.get("/", params={"token": TOKEN})
    assert resp.status == 200
    body = await resp.text()
    for marker in (
        'id="todo-panel"',
        'id="todo-head"',
        'id="todo-title"',
        'id="todo-list"',
    ):
        assert marker in body, marker


async def test_app_js_carries_the_todo_surface(client: TestClient) -> None:
    resp = await client.get("/app.js", params={"token": TOKEN})
    assert resp.status == 200
    body = await resp.text()
    for marker in (
        "loadTodos",
        "extractTodos",
        "maybeRefreshTodos",
        "renderTodos",
        "/tasks/",
    ):
        assert marker in body, marker


async def test_merge_js_served(client: TestClient) -> None:
    # The merge screen's module (M3) is a third bundled asset, under the
    # same uniform guard as app.js/style.css.
    resp = await client.get("/merge.js", params={"token": TOKEN})
    assert resp.status == 200
    assert "javascript" in resp.content_type
    body = await resp.text()
    for marker in (
        "openMerge",
        "closeMerge",
        "loadMerge",
        "loadMergeFile",
        "resolveHunks",
        "prepareMerge",
        "runChecks",
        "commitMerge",
        "abortMerge",
        "ffMerge",
        "runResolver",
        "applyMergeFrame",
        "mergeActions",
        "saveMergeFile",
        "startEdit",
        "cancelEdit",
        'rest("PUT"',
        "/merge/files",
        "/merge/resolve",
        "/merge/checks",
        "/merge/commit",
        "/merge/abort",
        "/merge/ff",
        "/merge/resolver",
    ):
        assert marker in body, marker


async def test_merge_js_without_token_is_401(client: TestClient) -> None:
    resp = await client.get("/merge.js")
    assert resp.status == 401


async def test_index_carries_the_merge_screen(client: TestClient) -> None:
    resp = await client.get("/", params={"token": TOKEN})
    assert resp.status == 200
    body = await resp.text()
    for marker in (
        'id="merge-panel"',
        'id="merge-title"',
        'id="merge-refresh"',
        'id="merge-close"',
        'id="merge-summary"',
        'id="merge-actions"',
        'id="merge-prepare"',
        'id="merge-resolver"',
        'id="merge-checks"',
        'id="merge-commit"',
        'id="merge-abort"',
        'id="merge-ff"',
        'id="merge-checks-result"',
        'id="merge-files"',
        'id="merge-file-view"',
        'id="merge-file-path"',
        'id="merge-file-close"',
        'id="merge-file-edit"',
        'id="merge-file-editor"',
        'id="merge-file-edit-ops"',
        'id="merge-file-save"',
        'id="merge-file-cancel"',
        'id="merge-hunks"',
        # the boot shim loads merge.js BEFORE app.js (app.js resolves the
        # screen through window.DRMerge at evaluation time)
        '"merge.js"',
    ):
        assert marker in body, marker


async def test_app_js_carries_the_merge_surface(client: TestClient) -> None:
    resp = await client.get("/app.js", params={"token": TOKEN})
    assert resp.status == 200
    body = await resp.text()
    for marker in (
        "merge_state",
        "applyMergeFrame",
        "openMerge",
        "closeMerge",
        "renderMerge",
        # the confirm-gate kinds of the screen's irreversible mains
        "merge-commit",
        "merge-abort",
        "merge-ff",
    ):
        assert marker in body, marker


NODE_HARNESS = """\
"use strict";
const fs = require("fs");

global.__DR_NO_AUTOBOOT__ = true; // no browser boot, no WebSocket side effects
global.window = global;

// A minimal DOM: exactly the element surface drcode/webui/app.js uses
// (createElement / appendChild / removeChild / className / textContent /
// children / parentNode, plus free-form properties for the W2 `.action`
// op stamps) — enough to assert on the rendered tree. Event listeners
// (addEventListener + a manual dispatch) exist ONLY for the confirm
// dialog wiring the harness attaches through the exported wireForms.
// `focus()`/`document.activeElement` back the confirm-dialog focus
// discipline (a click focuses the target, like a real browser).
let activeEl = null;
class El {
  constructor(tag) {
    this.tagName = tag.toUpperCase();
    this.children = [];
    this.parentNode = null;
    this._cls = "";
    this._text = "";
    this._listeners = {};
  }
  get className() { return this._cls; }
  set className(v) { this._cls = String(v); }
  get textContent() { return this._text; }
  set textContent(v) { this._text = String(v); }
  focus() { activeEl = this; }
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
  addEventListener(type, fn) {
    (this._listeners[type] = this._listeners[type] || []).push(fn);
  }
  fire(type, ev) {
    ev = ev || {};
    ev.target = ev.target || this;
    ev.preventDefault = ev.preventDefault || (() => {});
    if (type === "click") {
      // a browser click focuses the actual target (the walk passes it)
      (ev.target && ev.target.focus ? ev.target : this).focus();
    }
    (this._listeners[type] || []).forEach((fn) => fn(ev));
  }
}

const els = {
  app: new El("div"),
  timeline: new El("main"),
  conn: new El("span"),
  "model-status": new El("span"),
  taskline: new El("span"),
  toasts: new El("div"),
  tasks: new El("ul"),
  "task-input-row": new El("form"),
  "task-deps": new El("div"),
  "task-deps-list": new El("ul"),
  "task-dep-add": new El("select"),
  "task-done": new El("button"),
  // the create + input forms and their fields (wireForms submit handlers)
  "task-form": new El("form"),
  "task-text": new El("textarea"),
  "task-title": Object.assign(new El("input"), { value: "" }),
  "task-kind": Object.assign(new El("select"), { value: "feature" }),
  "task-input-form": new El("div"),
  "task-input-text": Object.assign(new El("input"), { value: "" }),
  // the confirm-dialog layer (index.html skeleton; the static `hidden`
  // attribute starts it closed, exactly like the served page)
  "confirm-layer": Object.assign(new El("div"), { hidden: true }),
  "confirm-text": new El("p"),
  "confirm-ok": Object.assign(new El("button"), { textContent: "confirm" }),
  "confirm-cancel": Object.assign(new El("button"), { textContent: "cancel" }),
  // the activity panel (the selected task's dev-transcript feed): the
  // toggle button in the selected-task ops + the collapsible section
  "task-activity": new El("button"),
  "activity-panel": Object.assign(new El("div"), { hidden: true }),
  "activity-title": new El("span"),
  "activity-list": new El("ul"),
  "activity-refresh": new El("button"),
  "activity-close": new El("button"),
  // the todo panel (the selected task's read-only checklist)
  "todo-panel": Object.assign(new El("div"), { hidden: true }),
  "todo-title": new El("span"),
  "todo-list": new El("ul"),
  // the task-list filters (search box + status/kind selects + reset)
  "task-filter-text": Object.assign(new El("input"), { value: "" }),
  "task-filter-status": Object.assign(new El("select"), { value: "" }),
  "task-filter-kind": Object.assign(new El("select"), { value: "" }),
  "task-filter-clear": new El("button"),
  // the merge screen (M3): the panel, its static action buttons, the
  // summary/checks/files/hunks containers
  "merge-panel": Object.assign(new El("div"), { hidden: true }),
  "merge-title": new El("span"),
  "merge-summary": new El("div"),
  "merge-prepare": new El("button"),
  "merge-resolver": new El("button"),
  "merge-checks": new El("button"),
  "merge-commit": new El("button"),
  "merge-abort": new El("button"),
  "merge-ff": new El("button"),
  "merge-checks-result": new El("div"),
  "merge-files": new El("ul"),
  "merge-file-view": Object.assign(new El("div"), { hidden: true }),
  "merge-file-path": new El("span"),
  "merge-file-close": new El("button"),
  // the manual-edit mode (M4): the edit toggle in the file head, the
  // textarea over the content and its save/cancel ops (all start
  // hidden, like the served page)
  "merge-file-edit": Object.assign(new El("button"), { hidden: true }),
  "merge-file-editor": Object.assign(new El("textarea"), {
    hidden: true,
    value: "",
  }),
  "merge-file-edit-ops": Object.assign(new El("div"), { hidden: true }),
  "merge-file-save": new El("button"),
  "merge-file-cancel": new El("button"),
  "merge-hunks": new El("ul"),
  "merge-refresh": new El("button"),
  "merge-close": new El("button"),
};

const docListeners = {};
global.document = {
  get activeElement() { return activeEl; },
  getElementById: (id) => els[id] || null,
  createElement: (tag) => new El(tag),
  addEventListener: (type, fn) => {
    (docListeners[type] = docListeners[type] || []).push(fn);
  },
};

// The merge screen's static action buttons (their disabled state is
// carried in the className — the dump reports it per id).
const MERGE_ACTION_IDS = [
  "merge-prepare", "merge-resolver", "merge-checks",
  "merge-commit", "merge-abort", "merge-ff",
];

const app = require(process.argv[2]);
const spec = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
const calls = [];

// The body runs inside an async IIFE (NOT top-level await: that would
// make Node ≥22 detect this file as ESM and break the CJS require of
// app.js, which is CommonJS by construction — module.exports).
(async () => {
const st = app.createState(app.browserDom());
// The scenario (frames, or the interleaved sequence) runs below.

// The REST-mock transport: canned §5 responses per method + path regex,
// every request recorded for the assertions. Route extras: `delayMs` —
// the response lands after a real timer (slow-server scenarios), `nth` —
// the route applies only to the nth request matching its method+path
// family (distinct responses for consecutive requests to one endpoint).
let pathMatchCount = 0;
async function transport(method, path, body) {
  calls.push({ method, path, body });
  const routes = spec.routes || [];
  const matching = routes.filter(
    (r) => r.method === method && new RegExp(r.pathRe).test(path)
  );
  if (matching.length) { pathMatchCount += 1; }
  for (const r of matching) {
    if (r.nth && pathMatchCount !== r.nth) { continue; }
    if (r.delayMs) { await new Promise((res) => setTimeout(res, r.delayMs)); }
    return {
      status: r.status === undefined ? 200 : r.status,
      json: r.json === undefined ? null : r.json,
    };
  }
  return { status: 404, json: { error: "no route" } };
}
const rest = app.restClient(transport);
// Every wired handler may kick off async REST work — one macrotask
// flushes the whole microtask chain before the next step observes it.
const tick = () => new Promise((resolve) => setTimeout(resolve, 0));
// A not-yet-settled control op, for the interleaved scenarios: `start`
// launches an op WITHOUT awaiting it, `settle` waits for it to finish.
let pending = null;
// REST control ops take (state, rest, …); the pure state ops of the
// panel (selection, summary merge) take (state, …).
const STATE_OPS = { selectTask: true, mergeTask: true };
// The scenario: either frames-then-ops (the common shape) or one
// interleaved `sequence` of {frame: …} / {op: …} steps.
const seq = spec.sequence || [
  ...(spec.frames || []).map((f) => ({ frame: f })),
  ...(spec.ops || []).map((o) => ({ op: o })),
];
for (const step of seq) {
  if (step.frame !== undefined) {
    app.applyFrame(st, step.frame);
  } else if (step.op !== undefined) {
    const o = step.op;
    if (STATE_OPS[o.op]) {
      app[o.op](st, ...(o.args || []));
    } else {
      await app[o.op](st, rest, ...(o.args || []));
    }
  } else if (step.click !== undefined) {
    // A click on one of the static wired elements (confirm buttons,
    // the selected-task ops…). The handler may kick off an async REST
    // op — flush the microtask chain before the next step.
    els[step.click].fire("click");
    await tick();
  } else if (step.set !== undefined) {
    els[step.set.id].value = step.set.value;
  } else if (step.filter !== undefined) {
    // A filter-control interaction: set the value and fire BOTH events
    // the controls listen to (the search box applies per-keystroke on
    // "input", the selects commit on "change") — a select has no input
    // listener, a text field's change handler does not exist, so the
    // extra event is always a no-op for the other control kind.
    const f = step.filter;
    els[f.id].value = f.value;
    els[f.id].fire("input");
    els[f.id].fire("change");
    await tick();
  } else if (step.submit !== undefined) {
    // A form submit against one of the wired forms (create / input).
    els[step.submit].fire("submit");
    await tick();
  } else if (step.start !== undefined) {
    // Launch a control op WITHOUT awaiting it (the in-flight window).
    const o = step.start;
    if (STATE_OPS[o.op]) {
      pending = Promise.resolve(app[o.op](st, ...(o.args || [])));
    } else {
      pending = Promise.resolve(app[o.op](st, rest, ...(o.args || [])));
    }
  } else if (step.settle) {
    // Wait for the `start`-ed op to fully settle.
    try { if (pending) { await pending; } } catch (e) { /* op already toasted */ }
    await tick();
  } else if (step.wait !== undefined) {
    // Real-time pause: lets a delayed route's timer fire while the
    // handlers' un-awaited promise chains run to completion.
    await new Promise((resolve) => setTimeout(resolve, step.wait));
    await tick();
  } else if (step.clickRow !== undefined) {
    // A click on a per-row op button of the task list: the handler sits
    // on #tasks and walks `.action` up from e.target (the same walk the
    // real browser does).
    let found = null;
    (function walk(node) {
      if (found) { return; }
      if (node.action && node.action.op === step.clickRow) { found = node; return; }
      node.children.forEach(walk);
    })(els.tasks);
    if (found) { els.tasks.fire("click", { target: found }); }
    await tick();
  } else if (step.clickIn !== undefined) {
    // A click on a per-row op button inside ANY wired container (the
    // merge screen's file rows / hunk choice buttons): the same
    // walk-up-the-.action dispatch, rooted at the named element.
    const ci = step.clickIn;
    let found = null;
    (function walk(node) {
      if (found) { return; }
      if (node.action && node.action.op === ci.op) { found = node; return; }
      node.children.forEach(walk);
    })(els[ci.id]);
    if (found) { els[ci.id].fire("click", { target: found }); }
    await tick();
  } else if (step.key !== undefined) {
    (docListeners.keydown || []).forEach((fn) =>
      fn({ key: step.key, shiftKey: !!step.shift, preventDefault() {} })
    );
    await tick();
  }
}

function dump(el) {
  return {
    tag: el.tagName,
    class: el.className,
    text: el.textContent,
    action: el.action || null,
    value: el.value === undefined ? null : el.value,
    children: el.children.map(dump),
  };
}
process.stdout.write(JSON.stringify({
  timeline: dump(els.timeline),
  tasks: dump(els.tasks),
  conn: { text: els.conn.textContent, class: els.conn.className },
  modelStatus: {
    text: els["model-status"].textContent,
    class: els["model-status"].className,
  },
  taskline: els.taskline.textContent,
  inputRowClass: els["task-input-row"].className,
  depsVisible: els["task-deps"].className,
  deps: dump(els["task-deps-list"]),
  depAddOptions: dump(els["task-dep-add"]).children,
  activity: {
    visible: !els["activity-panel"].hidden,
    title: els["activity-title"].textContent,
    list: dump(els["activity-list"]),
  },
  todos: {
    visible: !els["todo-panel"].hidden,
    title: els["todo-title"].textContent,
    list: dump(els["todo-list"]),
  },
  confirm: {
    visible: !els["confirm-layer"].hidden,
    text: els["confirm-text"].textContent,
  },
  // where the focus sits (the confirm-dialog focus discipline)
  active: activeEl
    ? {
        tag: activeEl.tagName,
        class: activeEl.className,
        text: activeEl.textContent,
        action: activeEl.action || null,
      }
    : null,
  toasts: dump(els.toasts).children,
  merge: {
    visible: !els["merge-panel"].hidden,
    title: els["merge-title"].textContent,
    summary: dump(els["merge-summary"]),
    actions: MERGE_ACTION_IDS.reduce((acc, id) => {
      acc[id] = els[id].className;
      return acc;
    }, {}),
    checks: dump(els["merge-checks-result"]),
    files: dump(els["merge-files"]),
    fileView: {
      visible: !els["merge-file-view"].hidden,
      path: els["merge-file-path"].textContent,
      // the manual-edit mode (M4): the editor + its toggle/ops states
      edit: { visible: !els["merge-file-edit"].hidden },
      editor: {
        visible: !els["merge-file-editor"].hidden,
        value: els["merge-file-editor"].value,
      },
      editOps: { visible: !els["merge-file-edit-ops"].hidden },
      hunks: dump(els["merge-hunks"]),
    },
  },
  state: {
    task: st.task,
    epoch: st.epoch,
    selected: st.selected,
    view: st.view || "run",
    mergeTask: st.mergeTask || null,
    merge: st.merge || null,
    confirm: st.confirm,
    inflight: st.inflight || {},
    taskRev: st.taskRev || 0,
    blocks: st.blocks.map((b) => ({
      id: b.id, kind: b.kind, text: b.text,
      begun: b.begun, finished: b.finished, thinking: b.thinking,
    })),
    tasks: st.tasks,
    filters: st.filters || null,
    activityOpen: st.activityOpen || false,
    activityTask: st.activityTask || null,
    activityEntries: st.activityEntries || [],
    todosTask: st.todosTask || null,
    todos: st.todos || [],
  },
  calls: calls,
}));
})();
"""


def frame(event: str, **fields: Any) -> dict[str, Any]:
    return {"event": event, **fields}


def run_webui(
    tmp_path: Path,
    frames: list[dict[str, Any]] | None = None,
    ops: list[dict[str, Any]] | None = None,
    routes: list[dict[str, Any]] | None = None,
    sequence: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Load the REAL app.js in node over the DOM shim, feed the WS
    frames, run the control ops against the REST-mock transport, dump
    the rendered tree + the reducer state + the recorded requests.
    `sequence` interleaves {frame: …} / {op: …} steps in exact order."""
    assert NODE is not None
    harness = tmp_path / "harness.js"
    harness.write_text(NODE_HARNESS, encoding="utf-8")
    spec_file = tmp_path / "spec.json"
    spec_file.write_text(
        json.dumps(
            {
                "frames": frames or [],
                "ops": ops or [],
                "routes": routes or [],
                # None → JSON null → falsy in JS: the harness then falls
                # back to frames-then-ops (an empty list would win the
                # `||` fallback and silently drop every op).
                "sequence": sequence,
            }
        ),
        encoding="utf-8",
    )
    proc = subprocess.run(
        [NODE, str(harness), str(WEBUI_DIR / "app.js"), str(spec_file)],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    return json.loads(proc.stdout)


def blocks_of(dom: dict[str, Any]) -> list[dict[str, Any]]:
    return dom["timeline"]["children"]


def rows_of(dom: dict[str, Any]) -> list[dict[str, Any]]:
    """The rendered task-panel rows (the `#tasks` children)."""
    return dom["tasks"]["children"]


def task_summary_payload(
    task_id: str, title: str = "A task", status: str = "queued", **over: Any
) -> dict[str, Any]:
    """A §5 `task_summary` payload as GET/POST /tasks returns it."""
    payload: dict[str, Any] = {
        "id": task_id,
        "title": title,
        "kind": "feature",
        "status": status,
        "hold": status == "hold",
        "verification": None,
        "unfinished": False,
        "needs_human": False,
        "cancelled": False,
        "review_pending": False,
        "github_issue": None,
        "goal_id": None,
        "depends_on": [],
        "blocking_dependencies": [],
        "queue_seq": 0,
        "queue_head": False,
        "created_at": None,
        "updated_at": None,
        "pending_input_count": 0,
        "has_clarification": False,
    }
    payload.update(over)
    return payload


def route(
    method: str,
    path_re: str,
    status: int = 200,
    json_: Any = None,
    delay_ms: int = 0,
    nth: int | None = None,
) -> dict[str, Any]:
    """One canned §5 response of the REST-mock transport. `delay_ms`
    holds the response back (slow-server scenarios), `nth` makes the
    route apply only to the nth request matching its method+path family
    (distinct responses for consecutive requests to one endpoint)."""
    return {
        "method": method,
        "pathRe": path_re,
        "status": status,
        "json": json_,
        "delayMs": delay_ms,
        "nth": nth,
    }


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


# -- task panel, live (W2): the WS task events drive the list ------------------------


@requires_node
async def test_task_created_and_status_frames_drive_panel(tmp_path: Path) -> None:
    # No REST at all: the WS task events alone build and advance the
    # panel — the schedule_advance broadcasts the queue progression.
    dom = run_webui(
        tmp_path,
        frames=[
            frame("task_created", task="t1", title="Fix it", kind="bug", origin="rest"),
            frame(
                "task_created",
                task="t2",
                title="Research",
                kind="research",
                origin="rest",
            ),
        ],
    )
    first, second = rows_of(dom)
    assert first["class"] == "task status-queued"
    assert first["children"][0]["text"] == "#t1"
    assert first["children"][1]["text"] == "Fix it"
    assert first["children"][2]["text"] == "queued"
    assert second["class"] == "task status-queued"
    # Every row carries the select op stamp and the four action buttons
    # (the merge screen router included since M3).
    assert first["action"] == {"op": "select", "task": "t1"}
    ops = [c["action"] for c in first["children"][3]["children"]]
    assert ops == [
        {"op": "input", "task": "t1"},
        {"op": "hold", "task": "t1"},
        {"op": "merge", "task": "t1"},
        {"op": "cancel", "task": "t1"},
    ]
    assert [t["id"] for t in dom["state"]["tasks"]] == ["t1", "t2"]
    # The status transition (a mutation elsewhere advanced the queue)…
    dom = run_webui(
        tmp_path,
        frames=[
            frame("task_created", task="t1", title="Fix it", kind="bug", origin="rest"),
            frame(
                "task_status", task="t1", status="active", old="queued", origin="server"
            ),
        ],
    )
    (row,) = rows_of(dom)
    assert row["class"] == "task status-active"
    assert row["children"][2]["text"] == "active"
    # …including into hold (the hold flag follows the status).
    dom = run_webui(
        tmp_path,
        frames=[
            frame("task_created", task="t1", title="Fix it", kind="bug", origin="rest"),
            frame("task_status", task="t1", status="hold", old="queued", origin="rest"),
        ],
    )
    (row,) = rows_of(dom)
    assert row["class"] == "task status-hold hold"
    assert row["children"][2]["text"] == "hold"
    assert row["children"][3]["children"][1]["action"] == {"op": "hold", "task": "t1"}
    assert row["children"][3]["children"][1]["text"] == "resume"


@requires_node
async def test_task_event_badges_clarification_and_pending_input(
    tmp_path: Path,
) -> None:
    # A clarification waiting for the user is THE W2 input scenario: the
    # merged summary badges the row `needs input`.
    merged = run_webui(
        tmp_path,
        ops=[
            {
                "op": "mergeTask",
                "args": [
                    task_summary_payload(
                        "t1", status="clarification", has_clarification=True
                    )
                ],
            },
        ],
    )
    (row,) = rows_of(merged)
    assert "needs-input" in row["class"]
    (badge,) = [c for c in row["children"] if c["class"] == "badge"]
    assert badge["text"] == "needs input"
    # Pending (not-yet-consumed) input counts as the warning badge.
    merged = run_webui(
        tmp_path,
        ops=[
            {
                "op": "mergeTask",
                "args": [task_summary_payload("t2", pending_input_count=2)],
            },
        ],
    )
    (row,) = rows_of(merged)
    assert "pending-input" in row["class"]
    assert row["children"][3]["text"] == "2 queued"


@requires_node
async def test_task_removed_frame_drops_row_and_clears_selection(
    tmp_path: Path,
) -> None:
    dom = run_webui(
        tmp_path,
        frames=[
            frame("task_created", task="t1", title="Fix it", kind="bug", origin="rest"),
        ],
        ops=[{"op": "selectTask", "args": ["t1"]}],
    )
    assert dom["state"]["selected"] == "t1"
    (row,) = rows_of(dom)
    assert "selected" in row["class"]
    # The interleaved sequence: select, THEN the removal arrives — the
    # selection clears with the row.
    dom = run_webui(
        tmp_path,
        sequence=[
            {
                "frame": frame(
                    "task_created", task="t1", title="Fix it", kind="bug", origin="rest"
                )
            },
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"frame": frame("task_removed", task="t1")},
        ],
    )
    assert rows_of(dom) == []
    assert dom["state"]["selected"] is None
    assert dom["state"]["tasks"] == []


# -- management scenarios via the REST-mocked server (W2) -----------------------------


@requires_node
async def test_load_tasks_populates_panel(tmp_path: Path) -> None:
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks$",
                json_={
                    "tasks": [
                        task_summary_payload("t2", "Research stream", status="hold"),
                        task_summary_payload("t1", "Fix it", status="active"),
                    ],
                    "total": 2,
                },
            )
        ],
        ops=[{"op": "loadTasks", "args": []}],
    )
    held, active = rows_of(dom)
    assert held["children"][0]["text"] == "#t2"
    assert held["children"][1]["text"] == "Research stream"
    assert "status-hold" in held["class"] and "hold" in held["class"].split()
    assert active["children"][2]["text"] == "active"
    assert [t["id"] for t in dom["state"]["tasks"]] == ["t2", "t1"]
    (call,) = dom["calls"]
    assert call == {"method": "GET", "path": "/tasks", "body": None}


@requires_node
async def test_create_task_posts_and_merges(tmp_path: Path) -> None:
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "POST",
                r"^/tasks$",
                status=201,
                json_={"task": task_summary_payload("t3", "Fresh one")},
            )
        ],
        ops=[{"op": "createTask", "args": [{"text": "do the thing", "kind": "bug"}]}],
    )
    (call,) = dom["calls"]
    assert call == {
        "method": "POST",
        "path": "/tasks",
        "body": {"text": "do the thing", "kind": "bug"},
    }
    (row,) = rows_of(dom)
    assert row["children"][0]["text"] == "#t3"
    assert row["children"][1]["text"] == "Fresh one"
    assert row["class"] == "task status-queued"
    (toast,) = dom["toasts"]
    assert toast["class"] == "toast information"
    assert toast["children"][0]["text"] == "task created"


@requires_node
async def test_create_task_validation_error_degrades_to_error_toast(
    tmp_path: Path,
) -> None:
    # 400 from the server (empty text / bad kind): no task added, the
    # server's message surfaces in an error toast — the panel survives.
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "POST", r"^/tasks$", status=400, json_={"error": "unknown kind 'nope'"}
            )
        ],
        ops=[{"op": "createTask", "args": [{"text": "do the thing", "kind": "nope"}]}],
    )
    assert dom["calls"][0]["method"] == "POST"
    assert rows_of(dom) == []
    assert dom["state"]["tasks"] == []
    (toast,) = dom["toasts"]
    assert toast["class"] == "toast error"
    assert toast["children"][0]["text"] == "create failed"
    assert toast["children"][1]["text"] == "unknown kind 'nope'"


@requires_node
async def test_send_input_targets_awaiting_clarification(tmp_path: Path) -> None:
    # The §6 input scenario: the task sits in awaiting-clarification,
    # the answer goes to POST /tasks/{id}/input and re-queues it (the
    # returned summary merges back into the panel).
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "POST",
                r"^/tasks/t7/input$",
                json_={
                    "task": task_summary_payload(
                        "t7", "Fix it", status="queued", has_clarification=False
                    )
                },
            )
        ],
        frames=[
            frame("task_created", task="t7", title="Fix it", kind="bug", origin="rest"),
        ],
        ops=[{"op": "sendInput", "args": ["t7", "the answer is 42"]}],
    )
    (call,) = dom["calls"]
    assert call == {
        "method": "POST",
        "path": "/tasks/t7/input",
        "body": {"text": "the answer is 42"},
    }
    (row,) = rows_of(dom)
    assert row["children"][2]["text"] == "queued"  # re-queued by the input
    (toast,) = dom["toasts"]
    assert toast["class"] == "toast information"
    assert toast["children"][0]["text"] == "input sent"


@requires_node
async def test_send_input_error_degrades_to_error_toast(tmp_path: Path) -> None:
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "POST",
                r"^/tasks/missing/input$",
                status=404,
                json_={"error": "unknown task id 'missing'"},
            )
        ],
        ops=[{"op": "sendInput", "args": ["missing", "hello"]}],
    )
    assert rows_of(dom) == []
    (toast,) = dom["toasts"]
    assert toast["class"] == "toast error"
    assert toast["children"][1]["text"] == "unknown task id 'missing'"


@requires_node
async def test_hold_resume_and_cancel_hit_their_endpoints(tmp_path: Path) -> None:
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "POST",
                r"^/tasks/t1/hold$",
                json_={"task": task_summary_payload("t1", status="hold", hold=True)},
            ),
            route(
                "POST",
                r"^/tasks/t1/cancel$",
                json_={
                    "task": task_summary_payload(
                        "t1", status="completed", cancelled=True
                    )
                },
            ),
        ],
        frames=[
            frame("task_created", task="t1", title="Fix it", kind="bug", origin="rest"),
        ],
        ops=[
            {"op": "setHold", "args": ["t1", True]},
            {"op": "setHold", "args": ["t1", False]},
            {"op": "cancelTask", "args": ["t1"]},
        ],
    )
    park, resume, cancel = dom["calls"]
    assert park["path"] == "/tasks/t1/hold" and park["body"] == {"on": True}
    assert resume["path"] == "/tasks/t1/hold" and resume["body"] == {"on": False}
    assert cancel["method"] == "POST" and cancel["path"] == "/tasks/t1/cancel"
    # After parking, the row's hold button becomes `resume` (re-park =
    # resume by the same op stamp).
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "POST",
                r"^/tasks/t1/hold$",
                json_={"task": task_summary_payload("t1", status="hold", hold=True)},
            ),
        ],
        frames=[
            frame("task_created", task="t1", title="Fix it", kind="bug", origin="rest"),
        ],
        ops=[{"op": "setHold", "args": ["t1", True]}],
    )
    (row,) = rows_of(dom)
    assert row["class"] == "task status-hold hold"
    assert row["children"][3]["children"][1]["text"] == "resume"
    # And the cancel merge completes the row.
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "POST",
                r"^/tasks/t1/cancel$",
                json_={
                    "task": task_summary_payload(
                        "t1", status="completed", cancelled=True
                    )
                },
            ),
        ],
        frames=[
            frame("task_created", task="t1", title="Fix it", kind="bug", origin="rest"),
        ],
        ops=[{"op": "cancelTask", "args": ["t1"]}],
    )
    (row,) = rows_of(dom)
    assert row["class"] == "task status-completed"
    (toast,) = dom["toasts"]
    assert toast["children"][0]["text"] == "task cancelled"


@requires_node
async def test_select_task_marks_row_selected(tmp_path: Path) -> None:
    dom = run_webui(
        tmp_path,
        frames=[
            frame("task_created", task="t1", title="One", kind="bug", origin="rest"),
            frame("task_created", task="t2", title="Two", kind="bug", origin="rest"),
        ],
        ops=[{"op": "selectTask", "args": ["t2"]}],
    )
    first, second = rows_of(dom)
    assert "selected" not in first["class"].split()
    assert "selected" in second["class"].split()
    assert dom["state"]["selected"] == "t2"
    # The selected row opens the input form (the send row activates).
    assert dom["inputRowClass"] == "active"


@requires_node
async def test_mark_done_hits_the_done_endpoint(tmp_path: Path) -> None:
    # The §6 done scenario: the hand-finish of the selected task goes to
    # POST /tasks/{id}/done; the returned summary (already in testing —
    # research completes right away) merges back into the panel.
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "POST",
                r"^/tasks/t1/done$",
                json_={"task": task_summary_payload("t1", status="testing")},
            )
        ],
        frames=[
            frame("task_created", task="t1", title="Fix it", kind="bug", origin="rest"),
        ],
        ops=[{"op": "markDone", "args": ["t1"]}],
    )
    (call,) = dom["calls"]
    assert call == {"method": "POST", "path": "/tasks/t1/done", "body": None}
    (row,) = rows_of(dom)
    assert row["children"][2]["text"] == "testing"
    (toast,) = dom["toasts"]
    assert toast["class"] == "toast information"
    assert toast["children"][0]["text"] == "task done"


@requires_node
async def test_mark_done_error_degrades_to_error_toast(tmp_path: Path) -> None:
    # 409 from the server (already completed / a draft): no state
    # change, the server's message surfaces in an error toast.
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "POST",
                r"^/tasks/t1/done$",
                status=409,
                json_={"error": "it is already completed"},
            )
        ],
        frames=[
            frame("task_created", task="t1", title="Fix it", kind="bug", origin="rest"),
        ],
        ops=[{"op": "markDone", "args": ["t1"]}],
    )
    (row,) = rows_of(dom)
    assert row["children"][2]["text"] == "queued"  # untouched
    (toast,) = dom["toasts"]
    assert toast["class"] == "toast error"
    assert toast["children"][0]["text"] == "done failed"
    assert toast["children"][1]["text"] == "it is already completed"


@requires_node
async def test_set_kind_patches_the_task(tmp_path: Path) -> None:
    # The re-type scenario: PATCH /tasks/{id} {"kind": …} on a
    # not-yet-started task; the merged summary carries the new kind.
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "PATCH",
                r"^/tasks/t1$",
                json_={"task": task_summary_payload("t1", kind="research")},
            )
        ],
        frames=[
            frame("task_created", task="t1", title="Dig in", kind="bug", origin="rest"),
        ],
        ops=[{"op": "setKind", "args": ["t1", "research"]}],
    )
    (call,) = dom["calls"]
    assert call == {
        "method": "PATCH",
        "path": "/tasks/t1",
        "body": {"kind": "research"},
    }
    assert dom["state"]["tasks"][0]["kind"] == "research"
    (toast,) = dom["toasts"]
    assert toast["class"] == "toast information"
    assert toast["children"][0]["text"] == "task re-typed"
    assert toast["children"][1]["text"] == "#t1 → research"


@requires_node
async def test_set_kind_validation_error_degrades_to_error_toast(
    tmp_path: Path,
) -> None:
    # 400 from the server (unknown kind / the task already started):
    # the summary stays as it was, the message lands in an error toast.
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "PATCH",
                r"^/tasks/t1$",
                status=400,
                json_={"error": "unknown kind 'nope'"},
            )
        ],
        frames=[
            frame("task_created", task="t1", title="Dig in", kind="bug", origin="rest"),
        ],
        ops=[{"op": "setKind", "args": ["t1", "nope"]}],
    )
    assert dom["state"]["tasks"][0]["kind"] == "bug"  # untouched
    (toast,) = dom["toasts"]
    assert toast["class"] == "toast error"
    assert toast["children"][0]["text"] == "retype failed"
    assert toast["children"][1]["text"] == "unknown kind 'nope'"


# -- deps editor (PATCH /tasks/{id} {"depends_on": […]}) -----------------------------


@requires_node
async def test_deps_block_renders_rows_and_filtered_picker(tmp_path: Path) -> None:
    # The selected task's panel: one row per current depends_on id (with
    # a remove button stamped with the drop action) and an add-picker
    # built from the already-loaded list — self and already-listed deps
    # excluded. Unselected → the block is hidden and the picker empty.
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks$",
                json_={
                    "tasks": [
                        task_summary_payload("t1", title="Alpha", depends_on=["t2"]),
                        task_summary_payload("t2", title="Beta"),
                        task_summary_payload("t3", title="Gamma"),
                    ]
                },
            )
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
        ],
    )
    assert dom["depsVisible"] == "active"
    # The list was rebuilt on selection: only the real dep rows remain
    # (the pre-selection "(no dependencies)" stub was wiped).
    (dep_row,) = dom["deps"]["children"]
    assert dep_row["class"] == "dep-row"
    label, btn = dep_row["children"]
    assert label["class"] == "dep-label"
    assert label["text"] == "#t2 Beta"
    assert btn["class"] == "task-op dep-remove"
    assert btn["action"] == {"op": "dep-remove", "task": "t1", "dep": "t2"}
    # The picker: a placeholder plus ONLY t3 (self t1 and the listed t2
    # are excluded).
    placeholder, option = dom["depAddOptions"]
    assert placeholder["tag"] == "OPTION"
    assert placeholder["value"] == ""
    assert option["tag"] == "OPTION"
    assert option["value"] == "t3"
    assert option["text"] == "#t3 Gamma"

    # A second run with nothing selected: the block stays hidden.
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks$",
                json_={"tasks": [task_summary_payload("t1", title="Alpha")]},
            )
        ],
        ops=[{"op": "loadTasks"}],
    )
    assert dom["depsVisible"] == ""
    (row,) = dom["deps"]["children"]
    assert row["class"] == "dep-empty"
    (placeholder,) = dom["depAddOptions"]
    assert placeholder["value"] == ""


@requires_node
async def test_add_dep_patches_the_full_depends_on_array(tmp_path: Path) -> None:
    # Adding to a task that ALREADY depends on t2: the PATCH carries the
    # full replacement array ["t2", "t3"] (the endpoint's contract, not
    # a delta), and the returned summary merges back into the panel.
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks$",
                json_={
                    "tasks": [
                        task_summary_payload("t1", title="Alpha", depends_on=["t2"]),
                        task_summary_payload("t2", title="Beta"),
                        task_summary_payload("t3", title="Gamma"),
                        task_summary_payload("t4", title="Delta"),
                    ]
                },
            ),
            route(
                "PATCH",
                r"^/tasks/t1$",
                json_={
                    "task": task_summary_payload(
                        "t1", title="Alpha", depends_on=["t2", "t3"]
                    )
                },
            ),
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"op": {"op": "addDep", "args": ["t1", "t3"]}},
        ],
    )
    patch_calls = [c for c in dom["calls"] if c["method"] == "PATCH"]
    assert patch_calls == [
        {
            "method": "PATCH",
            "path": "/tasks/t1",
            "body": {"depends_on": ["t2", "t3"]},
        }
    ]
    assert dom["state"]["tasks"][0]["depends_on"] == ["t2", "t3"]
    (toast,) = dom["toasts"]
    assert toast["class"] == "toast information"
    assert toast["children"][0]["text"] == "deps updated"
    assert toast["children"][1]["text"] == "#t1 depends on #t2, #t3"
    # The picker no longer offers t3 — it is now a listed dependency;
    # the untouched t4 remains.
    values = [o["value"] for o in dom["depAddOptions"]]
    assert values == ["", "t4"]


@requires_node
async def test_remove_dep_patches_the_full_depends_on_array(
    tmp_path: Path,
) -> None:
    # Dropping ONE id of ["t2", "t3"]: the PATCH still carries the full
    # remaining array; the summary merge updates the panel.
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks$",
                json_={
                    "tasks": [
                        task_summary_payload(
                            "t1", title="Alpha", depends_on=["t2", "t3"]
                        ),
                        task_summary_payload("t2", title="Beta"),
                        task_summary_payload("t3", title="Gamma"),
                    ]
                },
            ),
            route(
                "PATCH",
                r"^/tasks/t1$",
                json_={
                    "task": task_summary_payload("t1", title="Alpha", depends_on=["t3"])
                },
            ),
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"op": {"op": "removeDep", "args": ["t1", "t2"]}},
        ],
    )
    patch_calls = [c for c in dom["calls"] if c["method"] == "PATCH"]
    assert patch_calls == [
        {
            "method": "PATCH",
            "path": "/tasks/t1",
            "body": {"depends_on": ["t3"]},
        }
    ]
    assert dom["state"]["tasks"][0]["depends_on"] == ["t3"]
    (toast,) = dom["toasts"]
    assert toast["class"] == "toast information"
    assert toast["children"][0]["text"] == "deps updated"
    assert toast["children"][1]["text"] == "#t1 depends on #t3"
    (dep_row,) = [r for r in dom["deps"]["children"] if r["class"] == "dep-row"]
    assert dep_row["children"][0]["text"] == "#t3 Gamma"
    # t2 stopped being a dependency — the picker offers it again.
    values = [o["value"] for o in dom["depAddOptions"]]
    assert values == ["", "t2"]


@requires_node
async def test_add_dep_ignores_self_and_duplicate_ids(tmp_path: Path) -> None:
    # The belt-to-the-braces guard: no PATCH is sent for a self- or
    # already-listed dependency (the picker filters them, this covers
    # the direct op).
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks$",
                json_={
                    "tasks": [
                        task_summary_payload("t1", title="Alpha", depends_on=["t2"]),
                        task_summary_payload("t2", title="Beta"),
                    ]
                },
            )
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "addDep", "args": ["t1", "t1"]}},
            {"op": {"op": "addDep", "args": ["t1", "t2"]}},
        ],
    )
    assert [c for c in dom["calls"] if c["method"] == "PATCH"] == []
    assert dom["state"]["tasks"][0]["depends_on"] == ["t2"]
    assert dom["toasts"] == []


@requires_node
async def test_deps_validation_error_degrades_to_error_toast(
    tmp_path: Path,
) -> None:
    # 400 (unknown dependency id): the summary stays as it was, the
    # server's message lands in an error toast.
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks$",
                json_={
                    "tasks": [
                        task_summary_payload("t1", title="Alpha"),
                        task_summary_payload("t2", title="Beta"),
                    ]
                },
            ),
            route(
                "PATCH",
                r"^/tasks/t1$",
                status=400,
                json_={"error": "unknown dependency '#zz'"},
            ),
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "addDep", "args": ["t1", "zz"]}},
        ],
    )
    assert dom["state"]["tasks"][0]["depends_on"] == []  # untouched
    (toast,) = dom["toasts"]
    assert toast["class"] == "toast error"
    assert toast["children"][0]["text"] == "deps failed"
    assert toast["children"][1]["text"] == "unknown dependency '#zz'"


@requires_node
async def test_deps_cycle_conflict_degrades_to_error_toast(
    tmp_path: Path,
) -> None:
    # 409 (a dependency cycle the manager refuses): same degradation —
    # no state change, the message in an error toast, the panel usable.
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks$",
                json_={
                    "tasks": [
                        task_summary_payload("t1", title="Alpha"),
                        task_summary_payload("t2", title="Beta"),
                    ]
                },
            ),
            route(
                "PATCH",
                r"^/tasks/t1$",
                status=409,
                json_={"error": "dependency cycle: t1 → t2 → t1"},
            ),
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "addDep", "args": ["t1", "t2"]}},
        ],
    )
    assert dom["state"]["tasks"][0]["depends_on"] == []  # untouched
    (toast,) = dom["toasts"]
    assert toast["class"] == "toast error"
    assert toast["children"][0]["text"] == "deps failed"
    assert toast["children"][1]["text"] == "dependency cycle: t1 → t2 → t1"


# -- confirm dialog over the destructive lifecycle ops --------------------------------


@requires_node
async def test_cancel_button_opens_confirm_without_post(tmp_path: Path) -> None:
    # The contract: the cancel button (a destructive op -- it aborts the
    # active run on the server) opens the modal confirm and sends
    # NOTHING; no POST /cancel exists before an explicit confirm.
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks$",
                json_={"tasks": [task_summary_payload("t1", title="Alpha")]},
            ),
            route(
                "POST",
                r"^/tasks/t1/cancel$",
                json_={"task": task_summary_payload("t1", status="completed")},
            ),
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "wireForms"}},
            {"clickRow": "cancel"},
        ],
    )
    assert [c["method"] for c in dom["calls"]] == ["GET"]
    assert dom["confirm"]["visible"] is True
    assert (
        dom["confirm"]["text"] == "Cancel task #t1 (Alpha)? This aborts its active run"
    )
    assert dom["state"]["confirm"] == {"kind": "cancel", "task": "t1"}
    assert dom["toasts"] == []  # nothing happened yet


@requires_node
async def test_cancel_confirm_sends_post_and_merges(tmp_path: Path) -> None:
    # Only the dialog's confirm button issues the deferred POST; the
    # response summary merges into the panel and the dialog closes.
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks$",
                json_={"tasks": [task_summary_payload("t1", title="Alpha")]},
            ),
            route(
                "POST",
                r"^/tasks/t1/cancel$",
                json_={
                    "task": task_summary_payload(
                        "t1", title="Alpha", status="completed", cancelled=True
                    )
                },
            ),
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "wireForms"}},
            {"clickRow": "cancel"},
            {"click": "confirm-ok"},
        ],
    )
    cancel_calls = [c for c in dom["calls"] if c["method"] == "POST"]
    assert cancel_calls == [
        {"method": "POST", "path": "/tasks/t1/cancel", "body": None}
    ]
    assert dom["state"]["tasks"][0]["status"] == "completed"
    assert dom["state"]["tasks"][0]["cancelled"] is True
    assert dom["confirm"]["visible"] is False
    (toast,) = dom["toasts"]
    assert toast["children"][0]["text"] == "task cancelled"


@requires_node
async def test_confirm_dialog_escape_and_cancel_close_without_action(
    tmp_path: Path,
) -> None:
    # Escape closes the dialog without any request (wired as a document
    # keydown); other keys leave it open, the cancel button dismisses
    # too, and a late confirm click after a dismissal sends nothing.
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks$",
                json_={"tasks": [task_summary_payload("t1", title="Alpha")]},
            ),
            route(
                "POST",
                r"^/tasks/t1/cancel$",
                json_={"task": task_summary_payload("t1", status="completed")},
            ),
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "wireForms"}},
            {"clickRow": "cancel"},
            {"key": "Enter"},  # not the dismiss key -- dialog stays open
            {"key": "Escape"},
            {"clickRow": "cancel"},  # reopen...
            {"click": "confirm-cancel"},  # ...and dismiss with the button
            {"click": "confirm-ok"},  # late confirm on a closed dialog
        ],
    )
    assert [c["method"] for c in dom["calls"]] == ["GET"]
    assert dom["confirm"]["visible"] is False
    assert dom["state"]["confirm"] is None
    assert dom["toasts"] == []


@requires_node
async def test_done_button_opens_confirm_without_post(tmp_path: Path) -> None:
    # Mark done aborts the active run too (the task goes to testing) --
    # the same gate: the #task-done button opens the dialog, sends
    # nothing.
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks$",
                json_={"tasks": [task_summary_payload("t1", title="Alpha")]},
            ),
            route(
                "GET",
                r"^/tasks/t1$",
                json_=task_detail_payload("t1", []),
            ),
            route(
                "POST",
                r"^/tasks/t1/done$",
                json_={"task": task_summary_payload("t1", status="testing")},
            ),
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "wireForms"}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"click": "task-done"},
        ],
    )
    # loadTasks's list GET + the todo panel's detail GET; NO post yet.
    assert [(c["method"], c["path"]) for c in dom["calls"]] == [
        ("GET", "/tasks"),
        ("GET", "/tasks/t1"),
    ]
    assert dom["confirm"]["visible"] is True
    assert (
        dom["confirm"]["text"]
        == "Mark task #t1 (Alpha) done? Its active run will be aborted"
    )
    assert dom["state"]["confirm"] == {"kind": "done", "task": "t1"}


@requires_node
async def test_done_confirm_sends_post_and_merges(tmp_path: Path) -> None:
    # Escape dismissed the first attempt; the second confirm issues
    # exactly one deferred POST /tasks/{id}/done.
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks$",
                json_={"tasks": [task_summary_payload("t1", title="Alpha")]},
            ),
            route(
                "GET",
                r"^/tasks/t1$",
                json_=task_detail_payload("t1", []),
            ),
            route(
                "POST",
                r"^/tasks/t1/done$",
                json_={
                    "task": task_summary_payload("t1", title="Alpha", status="testing")
                },
            ),
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "wireForms"}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"click": "task-done"},
            {"key": "Escape"},
            {"click": "task-done"},
            {"click": "confirm-ok"},
        ],
    )
    done_calls = [c for c in dom["calls"] if c["method"] == "POST"]
    assert done_calls == [{"method": "POST", "path": "/tasks/t1/done", "body": None}]
    assert dom["state"]["tasks"][0]["status"] == "testing"
    assert dom["confirm"]["visible"] is False
    # the ONLY toast is the successful "task done" (the todo fetch is canned)
    (toast,) = dom["toasts"]
    assert toast["children"][0]["text"] == "task done"


@requires_node
async def test_hold_stays_instant_and_ignores_confirm(tmp_path: Path) -> None:
    # hold/resume and input are reversible -- no dialog, the POST goes
    # out immediately even while a confirm dialog happens to be open
    # for another op.
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks$",
                json_={"tasks": [task_summary_payload("t1", title="Alpha")]},
            ),
            route(
                "POST",
                r"^/tasks/t1/hold$",
                json_={"task": task_summary_payload("t1", status="hold", hold=True)},
            ),
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "wireForms"}},
            {"clickRow": "cancel"},  # dialog open...
            {"op": {"op": "setHold", "args": ["t1", True]}},  # ...hold still instant
        ],
    )
    hold_calls = [c for c in dom["calls"] if c["method"] == "POST"]
    assert hold_calls == [
        {"method": "POST", "path": "/tasks/t1/hold", "body": {"on": True}}
    ]
    assert dom["confirm"]["visible"] is True  # untouched pending dialog


# -- hardening: double clicks, focus trap, stale loadTasks ---------------------------


@requires_node
async def test_double_click_hold_sends_one_request(tmp_path: Path) -> None:
    # A second click on the same action button while the first POST is
    # still in flight is swallowed by the op's in-flight claim — one
    # click, one request, no duplicate.
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks$",
                json_={"tasks": [task_summary_payload("t1", title="Alpha")]},
            ),
            route(
                "POST",
                r"^/tasks/t1/hold$",
                delay_ms=40,
                json_={"task": task_summary_payload("t1", status="hold", hold=True)},
            ),
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "wireForms"}},
            {"clickRow": "hold"},  # request #1 goes out, 40 ms in flight
            {"wait": 5},
            {"clickRow": "hold"},  # in flight -> claimed, nothing sent
            {"wait": 80},
        ],
    )
    hold_calls = [c for c in dom["calls"] if c["method"] == "POST"]
    assert hold_calls == [
        {"method": "POST", "path": "/tasks/t1/hold", "body": {"on": True}}
    ]
    assert dom["state"]["tasks"][0]["hold"] is True
    assert dom["state"]["inflight"] == {}


@requires_node
async def test_double_submit_create_form_sends_one_post(tmp_path: Path) -> None:
    # Same guard for the create form: a double submit (Enter twice)
    # produces a single POST /tasks.
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "POST",
                r"^/tasks$",
                delay_ms=40,
                json_={"task": task_summary_payload("t9", title="New")},
            ),
        ],
        sequence=[
            {"op": {"op": "wireForms"}},
            {"set": {"id": "task-text", "value": "do a thing"}},
            {"submit": "task-form"},
            {"wait": 5},
            {"submit": "task-form"},  # in flight -> swallowed
            {"wait": 80},
        ],
    )
    create_calls = [c for c in dom["calls"] if c["method"] == "POST"]
    assert create_calls == [
        {
            "method": "POST",
            "path": "/tasks",
            "body": {"text": "do a thing", "kind": "feature"},
        }
    ]
    assert dom["state"]["inflight"] == {}


@requires_node
async def test_confirm_dialog_focus_trap_and_return(tmp_path: Path) -> None:
    # Opening the dialog moves focus to its first button (cancel, the
    # safe action); Tab cycles within the dialog instead of leaking to
    # the page; closing (Escape) returns the focus to the initiating
    # element.
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks$",
                json_={"tasks": [task_summary_payload("t1", title="Alpha")]},
            ),
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "wireForms"}},
            {"clickRow": "cancel"},  # opener click focuses the row button…
            # …then confirmShow moves focus to the dialog's first button
            {"key": "Tab"},  # cancel -> confirm (still inside the dialog)
            {"key": "Tab"},  # confirm -> cancel (wrapped)
            {"key": "Tab", "shift": True},  # shift wraps backwards
            {"key": "Escape"},
        ],
    )
    # on open: focus sits on the first dialog button (no .action stamp —
    # the static #confirm-cancel, unlike the dynamically stamped rows)
    assert dom["confirm"]["visible"] is False  # closed by Escape at the end
    assert dom["state"]["confirm"] is None
    # the focus returned to the initiating row button (op-cancel, t1)
    assert dom["active"] is not None
    assert dom["active"]["action"] == {"op": "cancel", "task": "t1"}


@requires_node
async def test_confirm_dialog_tab_stays_inside_while_open(tmp_path: Path) -> None:
    # While the dialog is open, Tab never leaves its two buttons: from
    # confirm-cancel it moves to confirm-ok and wraps back.
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks$",
                json_={"tasks": [task_summary_payload("t1", title="Alpha")]},
            ),
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "wireForms"}},
            {"clickRow": "cancel"},
            {"key": "Tab"},  # cancel -> confirm-ok
        ],
    )
    assert dom["confirm"]["visible"] is True
    assert dom["active"] is not None
    assert dom["active"]["action"] is None  # the static confirm button
    assert dom["active"]["text"] == "confirm"


@requires_node
async def test_stale_load_tasks_response_is_discarded(tmp_path: Path) -> None:
    # A slow GET /tasks whose snapshot left BEFORE a WS task_status
    # frame must not clobber the fresher WS state when it lands.
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks$",
                nth=1,
                json_={"tasks": [task_summary_payload("t1", title="Alpha")]},
            ),
            route(
                "GET",
                r"^/tasks$",
                nth=2,
                delay_ms=40,
                json_={
                    "tasks": [
                        task_summary_payload("t1", title="Alpha", status="completed"),
                        task_summary_payload("t2", title="Beta"),
                    ]
                },
            ),
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},  # fast, populates the list
            {"start": {"op": "loadTasks"}},  # slow snapshot in flight
            {"frame": frame("task_status", task="t1", old="queued", status="active")},
            {"settle": True},
        ],
    )
    # the WS status survived; the stale snapshot (completed + t2) was
    # discarded silently — no toast, no second row
    assert [t["id"] for t in dom["state"]["tasks"]] == ["t1"]
    assert dom["state"]["tasks"][0]["status"] == "active"
    assert [c["method"] for c in dom["calls"]] == ["GET", "GET"]
    assert dom["toasts"] == []


@requires_node
async def test_superseded_load_tasks_response_is_discarded(tmp_path: Path) -> None:
    # When two loadTasks overlap, only the NEWER response may apply: the
    # late arrival of the first (slower) request is ignored.
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks$",
                nth=1,
                delay_ms=40,
                json_={"tasks": [task_summary_payload("t1", title="Alpha")]},
            ),
            route(
                "GET",
                r"^/tasks$",
                nth=2,
                json_={
                    "tasks": [
                        task_summary_payload("t1", title="Alpha"),
                        task_summary_payload("t2", title="Beta"),
                    ]
                },
            ),
        ],
        sequence=[
            {"start": {"op": "loadTasks"}},  # slow request #1
            {"op": {"op": "loadTasks"}},  # request #2 lands first, applies
            {"settle": True},  # request #1 lands late -> discarded
        ],
    )
    assert [t["id"] for t in dom["state"]["tasks"]] == ["t1", "t2"]
    assert [c["method"] for c in dom["calls"]] == ["GET", "GET"]
    assert dom["toasts"] == []


# -- task-list filters (search + status/kind params + reset) -------------------------


async def test_text_filter_is_client_side_and_instant(tmp_path: Path) -> None:
    # The search box filters the ALREADY-LOADED list per keystroke: a
    # case-insensitive substring over "#<id> <title>", no refetch, the
    # underlying state keeps every task (a filter reset reveals them).
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks$",
                json_={
                    "tasks": [
                        task_summary_payload("t1", title="Alpha cache"),
                        task_summary_payload("t2", title="Beta router"),
                    ]
                },
            ),
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "wireForms"}},
            {"filter": {"id": "task-filter-text", "value": "ALP"}},
        ],
    )
    assert [r["children"][0]["text"] for r in rows_of(dom)] == ["#t1"]
    # client-side only: no second request, the full list stays in state
    assert [c["path"] for c in dom["calls"]] == ["/tasks"]
    assert [t["id"] for t in dom["state"]["tasks"]] == ["t1", "t2"]
    assert dom["state"]["filters"]["text"] == "ALP"
    # the reset button clears the box and the filter in one click
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks$",
                json_={
                    "tasks": [
                        task_summary_payload("t1", title="Alpha cache"),
                        task_summary_payload("t2", title="Beta router"),
                    ]
                },
            ),
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "wireForms"}},
            {"filter": {"id": "task-filter-text", "value": "zzz"}},
            {"click": "task-filter-clear"},
        ],
    )
    assert dom["state"]["filters"] == {"text": "", "status": "", "kind": ""}
    assert [r["children"][0]["text"] for r in rows_of(dom)] == ["#t1", "#t2"]
    # the reset with nothing active is a no-op (no spurious refetch)
    assert [c["path"] for c in dom["calls"]] == ["/tasks"]


async def test_status_kind_filters_travel_as_query_params(tmp_path: Path) -> None:
    # The status/kind selects re-issue GET /tasks with the EXISTING
    # query parameters (?status=, ?kind=) — the server does the
    # filtering, the response replaces the list.
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks$",
                json_={
                    "tasks": [
                        task_summary_payload("t1", title="Alpha", kind="feature"),
                        task_summary_payload("t2", title="Beta", kind="bug"),
                    ]
                },
            ),
            route(
                "GET",
                r"^/tasks\?status=queued$",
                json_={"tasks": [task_summary_payload("t1", title="Alpha")]},
            ),
            route(
                "GET",
                r"^/tasks\?status=queued&kind=feature$",
                json_={"tasks": [task_summary_payload("t1", title="Alpha")]},
            ),
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "wireForms"}},
            {"filter": {"id": "task-filter-status", "value": "queued"}},
            {"filter": {"id": "task-filter-kind", "value": "feature"}},
        ],
    )
    assert [c["path"] for c in dom["calls"]] == [
        "/tasks",
        "/tasks?status=queued",
        "/tasks?status=queued&kind=feature",
    ]
    assert [r["children"][0]["text"] for r in rows_of(dom)] == ["#t1"]
    assert dom["state"]["filters"] == {
        "text": "",
        "status": "queued",
        "kind": "feature",
    }


async def test_ws_events_patch_a_filtered_list(tmp_path: Path) -> None:
    # With status+kind filters active, the live WS feed still patches
    # the list correctly: a task_created OUTSIDE the filter is merged
    # into the state but NOT rendered; a task_status that moves an
    # existing task OUT of the filter hides it; a matching one keeps
    # updating in place. A filter reset reveals the hidden/merged ones.
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks$",
                json_={
                    "tasks": [
                        task_summary_payload("t1", title="Alpha", kind="bug"),
                        task_summary_payload("t2", title="Beta", kind="bug"),
                        task_summary_payload("t3", title="Gamma", kind="feature"),
                    ]
                },
            ),
            route(
                "GET",
                r"^/tasks\?status=queued$",
                json_={
                    "tasks": [
                        task_summary_payload("t1", title="Alpha", kind="bug"),
                        task_summary_payload("t2", title="Beta", kind="bug"),
                        task_summary_payload("t3", title="Gamma", kind="feature"),
                    ]
                },
            ),
            route(
                "GET",
                r"^/tasks\?status=queued&kind=bug$",
                json_={
                    "tasks": [
                        task_summary_payload("t1", title="Alpha", kind="bug"),
                        task_summary_payload("t2", title="Beta", kind="bug"),
                    ]
                },
            ),
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "wireForms"}},
            {"filter": {"id": "task-filter-status", "value": "queued"}},
            {"filter": {"id": "task-filter-kind", "value": "bug"}},
            # a new BUG task: matches the filters → appears
            {"frame": frame("task_created", task="t4", title="Delta", kind="bug")},
            # a new FEATURE task: outside the kind filter → merged, not rendered
            {
                "frame": frame(
                    "task_created", task="t5", title="Epsilon", kind="feature"
                )
            },
            # t2 leaves the filter (queued → active) → hidden
            {"frame": frame("task_status", task="t2", old="queued", status="active")},
        ],
    )
    assert [r["children"][0]["text"] for r in rows_of(dom)] == ["#t1", "#t4"]
    # everything the last server response returned plus the WS merges
    # stays in the state — the filters are a VIEW, not a prune (t3 was
    # pruned by the SERVER-refetched kind-filtered snapshot itself)
    assert [t["id"] for t in dom["state"]["tasks"]] == ["t1", "t2", "t4", "t5"]
    # resetting the filters reveals the hidden and the merged tasks
    dom2 = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks\?status=queued$",
                json_={"tasks": []},
            ),
            route(
                "GET",
                r"^/tasks\?status=queued&kind=bug$",
                json_={
                    "tasks": [
                        task_summary_payload("t1", title="Alpha", kind="bug"),
                        task_summary_payload("t2", title="Beta", kind="bug"),
                    ]
                },
            ),
            route(
                "GET",
                r"^/tasks$",
                json_={
                    "tasks": [
                        task_summary_payload("t1", title="Alpha", kind="bug"),
                        task_summary_payload("t2", title="Beta", kind="bug"),
                        task_summary_payload("t3", title="Gamma", kind="feature"),
                    ]
                },
            ),
        ],
        sequence=[
            {"op": {"op": "wireForms"}},
            {"filter": {"id": "task-filter-status", "value": "queued"}},
            {"filter": {"id": "task-filter-kind", "value": "bug"}},
            {"click": "task-filter-clear"},
        ],
    )
    assert [r["children"][0]["text"] for r in rows_of(dom2)] == ["#t1", "#t2", "#t3"]
    assert [c["path"] for c in dom2["calls"]] == [
        "/tasks?status=queued",
        "/tasks?status=queued&kind=bug",
        "/tasks",
    ]


async def test_filtered_empty_result_shows_empty_state(tmp_path: Path) -> None:
    # An empty FILTERED result renders an explicit empty-state row; a
    # plain empty backlog (no filters) stays silent, as before.
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks$",
                json_={"tasks": [task_summary_payload("t1", title="Alpha")]},
            ),
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "wireForms"}},
            {"filter": {"id": "task-filter-text", "value": "zzz"}},
        ],
    )
    (empty,) = rows_of(dom)
    assert empty["class"] == "tasks-empty"
    assert empty["text"] == "no tasks match the filters"
    # clearing the only task with no filters active: no empty-state row
    dom = run_webui(
        tmp_path,
        routes=[
            route("GET", r"^/tasks$", json_={"tasks": []}),
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "wireForms"}},
        ],
    )
    assert rows_of(dom) == []


# -- activity panel (the selected task's dev-transcript feed) ------------------------


def transcript_payload(task_id: str, messages: list[dict[str, Any]]) -> dict[str, Any]:
    """A §5 `GET /tasks/{id}/messages` payload: the serialized
    ModelMessages exactly as the transcript sidecar stores them."""
    return {"task": task_id, "messages": messages}


def serialized_transcript() -> list[dict[str, Any]]:
    """A small serialized ModelMessages transcript (pydantic-ai 2.x
    shapes): a user request, then a response with thinking + text + a
    tool call — the four part kinds the feed renders."""
    return [
        {
            "kind": "request",
            "role": "user",
            "timestamp": "2026-12-16T10:00:00+00:00",
            "parts": [
                {
                    "part_kind": "user-prompt",
                    "content": "fix the bug",
                    "timestamp": "2026-12-16T10:00:00+00:00",
                }
            ],
        },
        {
            "kind": "response",
            "role": "model",
            "timestamp": "2026-12-16T10:01:00+00:00",
            "parts": [
                {"part_kind": "thinking", "content": "let me look"},
                {"part_kind": "text", "content": "Looking into it"},
                {
                    "part_kind": "tool-call",
                    "tool_name": "read_file",
                    "args": {"path": "src/x.py"},
                },
            ],
        },
    ]


def activity_entries(dom: dict[str, Any]) -> list[dict[str, Any]]:
    return dom["activity"]["list"]["children"]


@requires_node
async def test_activity_open_fetches_messages_of_selected_task(
    tmp_path: Path,
) -> None:
    # The #task-activity button opens the panel for the SELECTED task and
    # fetches its history once, over the existing messages endpoint; the
    # serialized transcript renders as a flat feed of labeled entries.
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks/t1/messages$",
                json_=transcript_payload("t1", serialized_transcript()),
            )
        ],
        sequence=[
            {"op": {"op": "mergeTask", "args": [task_summary_payload("t1", "Alpha")]}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"op": {"op": "wireForms"}},
            {"click": "task-activity"},
        ],
    )
    assert dom["calls"] == [
        {"method": "GET", "path": "/tasks/t1/messages", "body": None}
    ]
    assert dom["activity"]["visible"] is True
    assert dom["activity"]["title"] == "activity #t1"
    assert dom["state"]["activityOpen"] is True
    assert dom["state"]["activityTask"] == "t1"
    entries = activity_entries(dom)
    assert [(e["class"], e["children"][1]["text"]) for e in entries] == [
        ("act act-user", "fix the bug"),
        ("act act-reasoning", "let me look"),
        ("act act-assistant", "Looking into it"),
        ("act act-tool-call", 'read_file({"path":"src/x.py"})'),
    ]
    # the clock times ride along on the row headers
    assert entries[0]["children"][0]["text"] == "user · 10:00"
    assert entries[2]["children"][0]["text"] == "assistant · 10:01"
    assert dom["toasts"] == []


@requires_node
async def test_activity_toggle_collapses_without_refetch(tmp_path: Path) -> None:
    # Clicking the button again collapses the panel; collapsing sends
    # NOTHING (no second GET — the feed is fetched only when opening).
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks/t1/messages$",
                json_=transcript_payload("t1", serialized_transcript()),
            )
        ],
        sequence=[
            {"op": {"op": "mergeTask", "args": [task_summary_payload("t1")]}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"op": {"op": "wireForms"}},
            {"click": "task-activity"},
            {"click": "task-activity"},
        ],
    )
    assert [c["path"] for c in dom["calls"]] == ["/tasks/t1/messages"]
    assert dom["activity"]["visible"] is False
    assert dom["activity"]["list"]["children"] == []
    assert dom["state"]["activityOpen"] is False


@requires_node
async def test_activity_empty_state_for_task_without_history(
    tmp_path: Path,
) -> None:
    dom = run_webui(
        tmp_path,
        routes=[
            route("GET", r"^/tasks/t1/messages$", json_={"task": "t1", "messages": []})
        ],
        sequence=[
            {"op": {"op": "mergeTask", "args": [task_summary_payload("t1")]}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"op": {"op": "wireForms"}},
            {"click": "task-activity"},
        ],
    )
    assert dom["activity"]["visible"] is True
    entries = activity_entries(dom)
    assert len(entries) == 1
    assert entries[0]["class"] == "act act-empty"
    assert entries[0]["text"] == "(no activity)"
    assert dom["toasts"] == []


@requires_node
async def test_activity_fetch_error_degrades_into_error_toast(
    tmp_path: Path,
) -> None:
    # A failed GET never kills the panel: the error lands in the toast
    # channel, the panel stays open (showing the empty feed).
    dom = run_webui(
        tmp_path,
        routes=[
            route("GET", r"^/tasks/t1/messages$", status=500, json_={"error": "boom"})
        ],
        sequence=[
            {"op": {"op": "mergeTask", "args": [task_summary_payload("t1")]}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"op": {"op": "wireForms"}},
            {"click": "task-activity"},
        ],
    )
    assert dom["activity"]["visible"] is True
    assert len(dom["toasts"]) == 1
    assert dom["toasts"][0]["class"] == "toast error"
    assert dom["toasts"][0]["children"][0]["text"] == "activity failed"


@requires_node
async def test_activity_refresh_button_refetches(tmp_path: Path) -> None:
    # The explicit refresh button issues a fresh GET; the panel shows the
    # new feed (the wireForms close button works too).
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks/t1/messages$",
                nth=1,
                json_=transcript_payload("t1", serialized_transcript()),
            ),
            route(
                "GET",
                r"^/tasks/t1/messages$",
                nth=2,
                json_=transcript_payload(
                    "t1",
                    serialized_transcript()
                    + [
                        {
                            "kind": "response",
                            "role": "model",
                            "parts": [{"part_kind": "text", "content": "final answer"}],
                        }
                    ],
                ),
            ),
        ],
        sequence=[
            {"op": {"op": "mergeTask", "args": [task_summary_payload("t1")]}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"op": {"op": "wireForms"}},
            {"click": "task-activity"},
            {"click": "activity-refresh"},
        ],
    )
    assert [c["path"] for c in dom["calls"] if c["method"] == "GET"] == [
        "/tasks/t1/messages",
        "/tasks/t1/messages",
    ]
    # the panel shows the SECOND (refreshed) feed
    assert dom["activity"]["visible"] is True
    texts = [e["children"][1]["text"] for e in activity_entries(dom)]
    assert "final answer" in texts
    assert dom["state"]["activityOpen"] is True


@requires_node
async def test_activity_block_finish_frame_refreshes_open_panel_deduped(
    tmp_path: Path,
) -> None:
    # The cheap live update WITHOUT polling: while the panel is open, a
    # block_finish WS frame of the selected task refetches its feed — and
    # a BURST of such frames collapses into ONE in-flight request
    # (opClaim), the second fetch shows the grown transcript.
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks/t1/messages$",
                nth=1,
                json_=transcript_payload("t1", serialized_transcript()),
            ),
            route(
                "GET",
                r"^/tasks/t1/messages$",
                nth=2,
                json_=transcript_payload(
                    "t1",
                    serialized_transcript()
                    + [
                        {
                            "kind": "response",
                            "role": "model",
                            "parts": [{"part_kind": "text", "content": "final answer"}],
                        }
                    ],
                ),
            ),
            # the todo panel's detail GET (its cheap refresh rides the
            # same block_finish frames)
            route("GET", r"^/tasks/t1$", json_=task_detail_payload("t1", [])),
        ],
        sequence=[
            {"op": {"op": "mergeTask", "args": [task_summary_payload("t1")]}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"op": {"op": "wireForms"}},
            {"click": "task-activity"},
            {"frame": frame("block_finish", task="t1", epoch=1, block="b1")},
            {"frame": frame("block_finish", task="t1", epoch=1, block="b2")},
            {"wait": 1},
        ],
    )
    gets = [c for c in dom["calls"] if c["method"] == "GET"]
    assert [c["path"] for c in gets if c["path"].endswith("/messages")] == [
        "/tasks/t1/messages",
        "/tasks/t1/messages",
    ]
    assert dom["activity"]["visible"] is True
    texts = [e["children"][1]["text"] for e in activity_entries(dom)]
    assert "final answer" in texts
    assert dom["toasts"] == []


@requires_node
async def test_activity_panel_follows_selection_and_task_removal(
    tmp_path: Path,
) -> None:
    # A selection change while the panel is open re-targets it: the feed
    # clears immediately and the new task's history is fetched. Removing
    # the open task closes the panel (nothing left to show).
    dom = run_webui(
        tmp_path,
        routes=[
            route("GET", r"^/tasks/t1/messages$", json_={"task": "t1", "messages": []}),
            route(
                "GET",
                r"^/tasks/t2/messages$",
                json_={"task": "t2", "messages": serialized_transcript()},
            ),
        ],
        sequence=[
            # t2 merged first so the clickRow walk hits ITS row (the
            # harness's clickRow finds the FIRST matching op row)
            {"op": {"op": "mergeTask", "args": [task_summary_payload("t2", "Beta")]}},
            {"op": {"op": "mergeTask", "args": [task_summary_payload("t1", "Alpha")]}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"op": {"op": "wireForms"}},
            {"click": "task-activity"},
            {"clickRow": "select"},
        ],
    )
    paths = [c["path"] for c in dom["calls"] if c["method"] == "GET"]
    assert [p for p in paths if p.endswith("/messages")] == [
        "/tasks/t1/messages",
        "/tasks/t2/messages",
    ]
    assert "/tasks/t2" in paths  # the todo detail GET of the NEW selection
    assert dom["state"]["selected"] == "t2"
    assert dom["state"]["activityTask"] == "t2"
    assert dom["activity"]["title"] == "activity #t2"
    assert dom["activity"]["visible"] is True
    entries = activity_entries(dom)
    assert entries[0]["children"][1]["text"] == "fix the bug"

    # task_removed for the open task closes the panel and clears it
    dom = run_webui(
        tmp_path,
        routes=[
            route("GET", r"^/tasks/t1/messages$", json_={"task": "t1", "messages": []}),
        ],
        sequence=[
            {"op": {"op": "mergeTask", "args": [task_summary_payload("t1")]}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"op": {"op": "wireForms"}},
            {"click": "task-activity"},
            {"frame": frame("task_removed", task="t1")},
        ],
    )
    assert dom["activity"]["visible"] is False
    assert dom["state"]["activityOpen"] is False
    assert dom["state"]["activityTask"] is None
    assert dom["state"]["selected"] is None


# -- todo panel (the selected task's checklist, read-only) ----------------------------


def task_detail_payload(
    task_id: str, todos: list[dict[str, Any] | str]
) -> dict[str, Any]:
    """A §5 `get_task` payload as GET /tasks/{id} returns it — only the
    fields the todo panel consumes (the rest is ignored by the client).
    `todos` accepts junk entries too: the client's extractTodos drops
    them, and the tests feed them to prove it."""
    return {"id": task_id, "todos": todos}


def todo_rows(dom: dict[str, Any]) -> list[dict[str, Any]]:
    """The rendered todo rows (the `#todo-list` children)."""
    return dom["todos"]["list"]["children"]


@requires_node
async def test_todo_panel_renders_checklist_of_selected_task(
    tmp_path: Path,
) -> None:
    # Selecting a task fetches GET /tasks/{id} and renders its "todos"
    # read-only: done rows struck through (.done + ✓), open ones normal
    # (○); junk payload entries are dropped by extractTodos.
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks/t1$",
                json_=task_detail_payload(
                    "t1",
                    [
                        {"text": "plan the change", "done": True},
                        {"text": "write the code", "done": False},
                        "junk",
                        {},
                        {"text": 42, "done": True},
                    ],
                ),
            )
        ],
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"wait": 0},
        ],
    )
    (call,) = [c for c in dom["calls"] if c["method"] == "GET"]
    assert call["path"] == "/tasks/t1"
    assert dom["todos"]["visible"] is True
    assert dom["todos"]["title"] == "todos 1/2"
    assert dom["state"]["todosTask"] == "t1"
    assert dom["state"]["todos"] == [
        {"text": "plan the change", "done": True},
        {"text": "write the code", "done": False},
    ]
    first, second = todo_rows(dom)
    assert first["class"] == "todo done"
    assert [c["text"] for c in first["children"]] == ["✓", "plan the change"]
    assert second["class"] == "todo"
    assert [c["text"] for c in second["children"]] == ["○", "write the code"]


@requires_node
async def test_todo_panel_empty_state_for_task_without_todos(
    tmp_path: Path,
) -> None:
    # A task with an empty checklist (e.g. a non-feature kind that never
    # got todos) shows the explicit empty state, not a hidden panel.
    dom = run_webui(
        tmp_path,
        routes=[route("GET", r"^/tasks/t2$", json_=task_detail_payload("t2", []))],
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "selectTask", "args": ["t2"]}},
            {"wait": 0},
        ],
    )
    assert dom["todos"]["visible"] is True
    assert dom["todos"]["title"] == "todos 0/0"
    (row,) = todo_rows(dom)
    assert row["class"] == "todo todo-empty"
    assert row["text"] == "(no todos)"


@requires_node
async def test_todo_panel_hidden_without_selection(tmp_path: Path) -> None:
    # No selection — no panel (the empty page state).
    dom = run_webui(tmp_path)
    assert dom["todos"]["visible"] is False
    assert todo_rows(dom) == []


@requires_node
async def test_todo_panel_refetches_on_block_frame_of_selected_task(
    tmp_path: Path,
) -> None:
    # The cheap live update WITHOUT polling: a todo mutation is an agent
    # tool call, so it arrives as block/tool_call frames — any block
    # frame of the selected task refetches GET /tasks/{id} (deduped: a
    # BURST of frames collapses into ONE in-flight request). A frame of
    # ANOTHER task does not.
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks/t1$",
                nth=1,
                json_=task_detail_payload(
                    "t1", [{"text": "plan the change", "done": False}]
                ),
            ),
            route(
                "GET",
                r"^/tasks/t1$",
                nth=2,
                json_=task_detail_payload(
                    "t1",
                    [
                        {"text": "plan the change", "done": True},
                        {"text": "write the code", "done": False},
                    ],
                ),
            ),
        ],
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"wait": 0},
            # the todo_update tool call of the feature agent, as frames
            {"frame": frame("view_reset", task="t1", epoch=1)},
            {
                "frame": frame(
                    "block_new",
                    task="t1",
                    epoch=1,
                    block="b1",
                    kind="tool_call",
                    text="todo_update(…)",
                )
            },
            {"frame": frame("block_finish", task="t1", epoch=1, block="b1")},
            {"wait": 1},
        ],
    )
    gets = [c for c in dom["calls"] if c["method"] == "GET"]
    assert [c["path"] for c in gets] == ["/tasks/t1", "/tasks/t1"]
    assert dom["todos"]["title"] == "todos 1/2"
    first, _second = todo_rows(dom)
    assert first["class"] == "todo done"
    assert dom["toasts"] == []

    # A block frame of a DIFFERENT task triggers nothing: still two gets.
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks/t1$",
                json_=task_detail_payload(
                    "t1", [{"text": "plan the change", "done": False}]
                ),
            )
        ],
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"wait": 0},
            {
                "frame": frame(
                    "block_new", task="t9", epoch=1, block="b1", kind="tool_call"
                )
            },
            {"wait": 0},
        ],
    )
    gets = [c for c in dom["calls"] if c["method"] == "GET"]
    assert [c["path"] for c in gets] == ["/tasks/t1"]


@requires_node
async def test_todo_panel_task_status_frame_refreshes(tmp_path: Path) -> None:
    # A status transition of the selected task refetches the checklist
    # too (the same deduped cheap update).
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks/t1$",
                nth=1,
                json_=task_detail_payload(
                    "t1", [{"text": "plan the change", "done": False}]
                ),
            ),
            route(
                "GET",
                r"^/tasks/t1$",
                nth=2,
                json_=task_detail_payload(
                    "t1", [{"text": "plan the change", "done": True}]
                ),
            ),
        ],
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"wait": 0},
            {"frame": frame("task_status", task="t1", status="active", old="queued")},
            {"wait": 0},
        ],
    )
    gets = [c for c in dom["calls"] if c["method"] == "GET"]
    assert [c["path"] for c in gets] == ["/tasks/t1", "/tasks/t1"]
    assert dom["todos"]["title"] == "todos 1/1"
    (row,) = todo_rows(dom)
    assert row["class"] == "todo done"


@requires_node
async def test_todo_panel_superseded_fetch_is_discarded(tmp_path: Path) -> None:
    # A slow GET for the OLD selection lands after the selection moved
    # on: the response is discarded (request ordinal), the panel shows
    # the NEW task's checklist.
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks/t1$",
                delay_ms=40,
                json_=task_detail_payload(
                    "t1", [{"text": "stale checklist", "done": False}]
                ),
            ),
            route(
                "GET",
                r"^/tasks/t2$",
                json_=task_detail_payload(
                    "t2", [{"text": "fresh checklist", "done": True}]
                ),
            ),
        ],
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"op": {"op": "selectTask", "args": ["t2"]}},
            {"wait": 80},
        ],
    )
    assert dom["state"]["todosTask"] == "t2"
    assert dom["state"]["todos"] == [{"text": "fresh checklist", "done": True}]
    assert dom["todos"]["title"] == "todos 1/1"
    (row,) = todo_rows(dom)
    assert row["children"][1]["text"] == "fresh checklist"


@requires_node
async def test_todo_panel_task_removal_clears_panel(tmp_path: Path) -> None:
    # Removing the selected task clears the selection AND the todo panel.
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks/t1$",
                json_=task_detail_payload(
                    "t1", [{"text": "plan the change", "done": False}]
                ),
            )
        ],
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "mergeTask", "args": [task_summary_payload("t1")]}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"wait": 0},
            {"frame": frame("task_removed", task="t1")},
        ],
    )
    assert dom["state"]["selected"] is None
    assert dom["state"]["todosTask"] is None
    assert dom["state"]["todos"] == []
    assert dom["todos"]["visible"] is False


@requires_node
async def test_todo_panel_fetch_error_degrades_into_error_toast(
    tmp_path: Path,
) -> None:
    # A failed GET never kills the panel: the error lands in the toast
    # channel, the panel stays visible (showing the empty state).
    dom = run_webui(
        tmp_path,
        routes=[route("GET", r"^/tasks/t1$", status=500, json_={"error": "boom"})],
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"wait": 0},
        ],
    )
    assert dom["todos"]["visible"] is True
    (toast,) = dom["toasts"]
    assert toast["class"] == "toast error"
    assert toast["children"][0]["text"] == "todos failed"
    assert toast["children"][1]["text"] == "boom"


# -- merge screen (M3) ----------------------------------------------------------------


def merge_snapshot(task_id: str = "t1", **over: Any) -> dict[str, Any]:
    """A GET /tasks/{id}/merge snapshot payload (server/merge_api.py)."""
    payload: dict[str, Any] = {
        "task": task_id,
        "available": True,
        "branch": "drcode/t1",
        "base_branch": "main",
        "mode": "conflict",
        "reason": None,
        "in_progress": True,
        "is_fast_forward": False,
        "report": {
            "message": "1 conflicted path remains",
            "ok": True,
            "conflicted": True,
        },
    }
    payload.update(over)
    return payload


def merge_file_row(path: str = "shared.txt", **over: Any) -> dict[str, Any]:
    """A worktree-mode row of GET …/merge/files (ConflictWorktree.file_states)."""
    row: dict[str, Any] = {
        "path": path,
        "kind": "both modified",
        "unmerged": True,
        "has_markers": True,
        "hunks": 1,
        "resolved": False,
    }
    row.update(over)
    return row


MERGE_HUNK = {
    "start": 1,
    "end": 5,
    "ours": ["task line"],
    "base": ["line2"],
    "theirs": ["main line"],
    "head_label": "drcode/t1",
    "tail_label": "main",
}


def merge_file_payload(
    task_id: str = "t1", path: str = "shared.txt", **over: Any
) -> dict[str, Any]:
    """A GET …/merge/files/{path} payload: content + parsed hunks."""
    payload: dict[str, Any] = {
        "task": task_id,
        "path": path,
        "content": "<<<<<<< drcode/t1\ntask line\n||||||| base\nline2\n"
        "=======\nmain line\n>>>>>>> main\n",
        "hunks": [dict(MERGE_HUNK)],
        "diff": None,
    }
    payload.update(over)
    return payload


MERGE_ROUTES = [
    route("GET", r"^/tasks/t1/merge$", json_=merge_snapshot()),
    route(
        "GET",
        r"^/tasks/t1/merge/files$",
        json_={
            **merge_snapshot(),
            "source": "worktree",
            "files": [merge_file_row(), merge_file_row("other.py", hunks=0)],
        },
    ),
    route("GET", r"^/tasks/t1/merge/files/shared\.txt$", json_=merge_file_payload()),
    route(
        "GET",
        r"^/tasks/t1/merge/files/other\.py$",
        json_=merge_file_payload(path="other.py", hunks=[]),
    ),
]


def merge_actions_of(dom: dict[str, Any]) -> dict[str, bool]:
    """id → enabled (the `disabled` marker class is the off switch)."""
    return {
        id_: "disabled" not in cls.split()
        for id_, cls in dom["merge"]["actions"].items()
    }


def open_merge_seq(*extra: dict[str, Any]) -> list[dict[str, Any]]:
    """wireForms + the screen open — the prefix every merge scenario runs."""
    return [
        {"op": {"op": "wireForms"}},
        {"op": {"op": "openMerge", "args": ["t1"]}},
        *extra,
    ]


@requires_node
async def test_merge_screen_opens_and_renders_unmerged_files(tmp_path: Path) -> None:
    # The row button routes to the screen; the snapshot + the file list
    # render from the two reads; no POST ever happens on the way in.
    dom = run_webui(
        tmp_path,
        routes=MERGE_ROUTES,
        sequence=open_merge_seq(),
    )
    assert dom["merge"]["visible"] is True
    assert dom["merge"]["title"] == "merge #t1"
    assert dom["state"]["view"] == "merge"
    assert dom["state"]["mergeTask"] == "t1"
    summary = dom["merge"]["summary"]["children"]
    assert summary[0]["text"] == "#t1: drcode/t1 ← main"
    assert "mode: conflict" in summary[1]["text"]
    assert "merge in progress" in summary[1]["text"]
    files = dom["merge"]["files"]["children"]
    assert [row["children"][0]["text"] for row in files] == [
        "shared.txt",
        "other.py",
    ]
    assert files[0]["children"][1]["text"] == "1 hunk(s)"
    # in_progress → the funnel/commit/abort mains are live, ff is not.
    actions = merge_actions_of(dom)
    assert actions["merge-checks"] and actions["merge-commit"]
    assert actions["merge-abort"] and actions["merge-prepare"]
    assert not actions["merge-ff"]
    methods = [c["method"] for c in dom["calls"]]
    assert methods == ["GET", "GET"]  # the snapshot + the file list, no POST


@requires_node
async def test_merge_file_detail_renders_hunks_and_choice_buttons(
    tmp_path: Path,
) -> None:
    dom = run_webui(
        tmp_path,
        routes=MERGE_ROUTES,
        sequence=open_merge_seq(
            {"op": {"op": "loadMergeFile", "args": ["t1", "shared.txt"]}},
        ),
    )
    assert dom["merge"]["fileView"]["visible"] is True
    assert dom["merge"]["fileView"]["path"] == "shared.txt"
    (hunk,) = dom["merge"]["fileView"]["hunks"]["children"]
    assert hunk["children"][0]["text"] == "hunk 1"
    labels = [s["children"][0]["text"] for s in hunk["children"][1:4]]
    assert labels == ["ours", "base", "theirs"]
    buttons = hunk["children"][4]["children"]
    assert [b["text"] for b in buttons] == ["ours", "theirs", "both"]
    assert [b["action"]["choice"] for b in buttons] == ["ours", "theirs", "both"]
    assert all(b["action"]["op"] == "merge-hunk" for b in buttons)
    assert all(b["action"]["hunk"] == 0 for b in buttons)
    assert all(b["action"]["path"] == "shared.txt" for b in buttons)


@requires_node
async def test_hunk_choice_button_posts_resolve_and_refreshes(tmp_path: Path) -> None:
    dom = run_webui(
        tmp_path,
        routes=[
            *MERGE_ROUTES,
            route(
                "POST",
                r"^/tasks/t1/merge/resolve$",
                json_={
                    "task": "t1",
                    "path": "shared.txt",
                    "resolved": True,
                    "results": [{"hunk": 0, "ok": True, "message": "resolved"}],
                },
            ),
        ],
        sequence=open_merge_seq(
            {"op": {"op": "loadMergeFile", "args": ["t1", "shared.txt"]}},
            {"clickIn": {"id": "merge-hunks", "op": "merge-hunk"}},
        ),
    )
    posts = [c for c in dom["calls"] if c["method"] == "POST"]
    assert posts == [
        {
            "method": "POST",
            "path": "/tasks/t1/merge/resolve",
            "body": {"path": "shared.txt", "choice": "ours", "hunks": [0]},
        }
    ]
    # The screen refreshes the open file AND the snapshot afterwards.
    gets = [c["path"] for c in dom["calls"] if c["method"] == "GET"]
    assert gets.count("/tasks/t1/merge/files/shared.txt") == 2
    assert gets.count("/tasks/t1/merge") == 2
    (toast,) = dom["toasts"]
    assert toast["children"][0]["text"] == "hunk resolved"


@requires_node
async def test_markerless_file_offers_whole_file_side_decision(tmp_path: Path) -> None:
    # A markerless unmerged kind (modify/delete family) has no hunks —
    # the detail offers take-ours / take-theirs (side: true) instead.
    dom = run_webui(
        tmp_path,
        routes=[
            *MERGE_ROUTES,
            route(
                "POST",
                r"^/tasks/t1/merge/resolve$",
                json_={
                    "task": "t1",
                    "path": "other.py",
                    "resolved": True,
                    "results": [{"hunk": None, "ok": True, "message": "theirs"}],
                },
            ),
        ],
        sequence=open_merge_seq(
            {"op": {"op": "loadMergeFile", "args": ["t1", "other.py"]}},
            # the walk clicks the FIRST side button (take ours)
            {"clickIn": {"id": "merge-hunks", "op": "merge-side"}},
        ),
    )
    posts = [c for c in dom["calls"] if c["method"] == "POST"]
    assert posts == [
        {
            "method": "POST",
            "path": "/tasks/t1/merge/resolve",
            "body": {"path": "other.py", "choice": "ours", "side": True},
        }
    ]


@requires_node
async def test_merge_state_frame_updates_the_open_screen(tmp_path: Path) -> None:
    # The live feed: a merge_state WS frame (the server's post-mutation
    # broadcast) patches the open screen in place — no refetch, no
    # polling; frames of other tasks never touch it.
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks/t1/merge$",
                json_=merge_snapshot(mode="unmerged", in_progress=False),
            ),
            route(
                "GET",
                r"^/tasks/t1/merge/files$",
                json_={
                    **merge_snapshot(mode="unmerged", in_progress=False),
                    "source": "worktree",
                    "files": [merge_file_row()],
                },
            ),
        ],
        sequence=open_merge_seq(
            # the server's post-mutation broadcast: the fresh snapshot at
            # the top level (merge_snapshot already carries task: "t1")
            {
                "frame": frame(
                    "merge_state", **merge_snapshot(mode="conflict", in_progress=True)
                )
            },
            # a frame of ANOTHER task — ignored by the open screen
            {"frame": frame("merge_state", **merge_snapshot("t2"))},
        ),
    )
    snap = dom["state"]["merge"]["snap"]
    assert snap["mode"] == "conflict"
    assert snap["in_progress"] is True
    summary = dom["merge"]["summary"]["children"]
    assert "merge in progress" in summary[1]["text"]
    assert merge_actions_of(dom)["merge-commit"] is True
    methods = [c["method"] for c in dom["calls"]]
    assert methods == ["GET", "GET"]  # the frame refetched NOTHING


@requires_node
async def test_commit_is_gated_behind_the_confirm_dialog(tmp_path: Path) -> None:
    # The irreversible main: the button opens the dialog and sends
    # NOTHING; only the dialog's confirm issues the POST.
    dom = run_webui(
        tmp_path,
        routes=[
            *MERGE_ROUTES,
            route(
                "POST",
                r"^/tasks/t1/merge/commit$",
                json_={
                    "task": "t1",
                    "committed": True,
                    "branch": "drcode/t1",
                    "base_branch": "main",
                    "output": "",
                },
            ),
        ],
        sequence=open_merge_seq(
            {"click": "merge-commit"},
            {"click": "confirm-ok"},
        ),
    )
    posts = [c for c in dom["calls"] if c["method"] == "POST"]
    assert posts == [{"method": "POST", "path": "/tasks/t1/merge/commit", "body": None}]
    assert dom["confirm"]["visible"] is False
    (toast,) = dom["toasts"]
    assert toast["children"][0]["text"] == "merge committed"


@requires_node
async def test_commit_dialog_text_names_branches(tmp_path: Path) -> None:
    dom = run_webui(
        tmp_path,
        routes=MERGE_ROUTES,
        sequence=open_merge_seq({"click": "merge-commit"}),
    )
    assert [c["method"] for c in dom["calls"]] == ["GET", "GET"]
    assert dom["confirm"]["visible"] is True
    assert dom["confirm"]["text"] == (
        "Commit the resolved merge of task #t1 on drcode/t1? "
        "The merge into main stays a fast-forward for you"
    )
    assert dom["state"]["confirm"] == {"kind": "merge-commit", "task": "t1"}


@requires_node
async def test_abort_dialog_escape_dismisses_without_post(tmp_path: Path) -> None:
    dom = run_webui(
        tmp_path,
        routes=[
            *MERGE_ROUTES,
            route("POST", r"^/tasks/t1/merge/abort$", json_={"aborted": True}),
        ],
        sequence=open_merge_seq(
            {"click": "merge-abort"},
            {"key": "Escape"},
            {"click": "merge-abort"},
            {"click": "confirm-cancel"},
            {"click": "merge-abort"},
            {"click": "confirm-ok"},
        ),
    )
    posts = [c for c in dom["calls"] if c["method"] == "POST"]
    assert posts == [{"method": "POST", "path": "/tasks/t1/merge/abort", "body": None}]
    (toast,) = dom["toasts"]
    assert toast["children"][0]["text"] == "merge aborted"


@requires_node
async def test_ff_merge_is_gated_and_needs_fast_forward(tmp_path: Path) -> None:
    # The ff main is only live for a fast-forwardable snapshot and goes
    # through the same dialog.
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks/t1/merge$",
                json_=merge_snapshot(
                    mode="ff", in_progress=False, is_fast_forward=True, report=None
                ),
            ),
            route(
                "GET",
                r"^/tasks/t1/merge/files$",
                json_={
                    **merge_snapshot(
                        mode="ff", in_progress=False, is_fast_forward=True, report=None
                    ),
                    "source": "numstat",
                    "files": [
                        {
                            "path": "shared.txt",
                            "added": 2,
                            "deleted": 1,
                            "binary": False,
                        }
                    ],
                },
            ),
            route(
                "POST",
                r"^/tasks/t1/merge/ff$",
                json_={
                    "task": "t1",
                    "merged": True,
                    "branch": "drcode/t1",
                    "base_branch": "main",
                    "removed_untracked": [],
                    "output": "",
                },
            ),
        ],
        sequence=open_merge_seq(
            {"click": "merge-ff"},
            {"click": "confirm-ok"},
        ),
    )
    assert merge_actions_of(dom)["merge-ff"] is True
    posts = [c for c in dom["calls"] if c["method"] == "POST"]
    assert posts == [{"method": "POST", "path": "/tasks/t1/merge/ff", "body": None}]
    files = dom["merge"]["files"]["children"]
    assert files[0]["children"][1]["text"] == "+2 −1"
    (toast,) = dom["toasts"]
    assert toast["children"][0]["text"] == "fast-forwarded"


@requires_node
async def test_checks_button_runs_funnel_and_renders_stages(tmp_path: Path) -> None:
    dom = run_webui(
        tmp_path,
        routes=[
            *MERGE_ROUTES,
            route(
                "POST",
                r"^/tasks/t1/merge/checks$",
                json_={
                    "task": "t1",
                    "ok": False,
                    "failed": ["pytest"],
                    "report_path": "/tmp/verify.txt",
                    "checks": [
                        {
                            "name": "compile",
                            "ok": True,
                            "skipped": False,
                            "failed_tests": [],
                            "output": "",
                        },
                        {
                            "name": "pytest",
                            "ok": False,
                            "skipped": False,
                            "failed_tests": ["test_a", "test_b"],
                            "output": "…",
                        },
                    ],
                },
            ),
        ],
        sequence=open_merge_seq({"click": "merge-checks"}),
    )
    posts = [c for c in dom["calls"] if c["method"] == "POST"]
    assert posts == [{"method": "POST", "path": "/tasks/t1/merge/checks", "body": None}]
    lines = dom["merge"]["checks"]["children"]
    assert lines[0]["text"] == "checks failed"
    assert [line["text"] for line in lines[1:]] == [
        "✓ compile",
        "✗ pytest (2 failed)",
    ]


@requires_node
async def test_unavailable_merge_disables_every_action(tmp_path: Path) -> None:
    # A merged task: mode null + reason — the summary names it, every
    # action button is greyed out and clicks send nothing.
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks/t1/merge$",
                json_=merge_snapshot(
                    available=False,
                    mode=None,
                    reason="merged",
                    in_progress=False,
                    report=None,
                ),
            ),
        ],
        sequence=open_merge_seq(
            {"click": "merge-prepare"},
            {"click": "merge-checks"},
            {"click": "merge-commit"},
            {"click": "merge-abort"},
            {"click": "merge-ff"},
            {"click": "merge-resolver"},
        ),
    )
    assert dom["merge"]["visible"] is True
    summary = dom["merge"]["summary"]["children"]
    assert summary[-1]["text"] == "already merged"
    assert not any(merge_actions_of(dom).values())
    files = dom["merge"]["files"]["children"]
    assert files[0]["text"] == "(no files)"
    assert [c["method"] for c in dom["calls"]] == ["GET"]


@requires_node
async def test_merge_close_returns_to_the_run_view(tmp_path: Path) -> None:
    dom = run_webui(
        tmp_path,
        routes=MERGE_ROUTES,
        sequence=open_merge_seq({"click": "merge-close"}),
    )
    assert dom["merge"]["visible"] is False
    assert dom["state"]["view"] == "run"
    assert dom["state"]["mergeTask"] is None


@requires_node
async def test_merge_load_failure_degrades_into_error_toast(tmp_path: Path) -> None:
    dom = run_webui(
        tmp_path,
        routes=[
            route("GET", r"^/tasks/t1/merge$", status=500, json_={"error": "boom"}),
        ],
        sequence=open_merge_seq(),
    )
    assert dom["merge"]["visible"] is True  # the screen stays usable
    (toast,) = dom["toasts"]
    assert toast["class"] == "toast error"
    assert toast["children"][0]["text"] == "merge failed"


@requires_node
async def test_merge_file_edit_mode_renders_editor_and_cancels(tmp_path: Path) -> None:
    # The M4 manual-edit mode: the edit button (worktree mode, readable
    # content) opens the textarea seeded with the GET content; cancel
    # closes it again — neither sends any request.
    dom = run_webui(
        tmp_path,
        routes=MERGE_ROUTES,
        sequence=open_merge_seq(
            {"op": {"op": "loadMergeFile", "args": ["t1", "shared.txt"]}},
            {"click": "merge-file-edit"},
            {"click": "merge-file-cancel"},
        ),
    )
    fv = dom["merge"]["fileView"]
    # Before the edit click the editor was closed; afterwards — open and
    # seeded from the GET payload; after the cancel — closed again.
    assert fv["editor"]["visible"] is False
    assert fv["edit"]["visible"] is True
    assert fv["editOps"]["visible"] is False
    dom2 = run_webui(
        tmp_path,
        routes=MERGE_ROUTES,
        sequence=open_merge_seq(
            {"op": {"op": "loadMergeFile", "args": ["t1", "shared.txt"]}},
            {"click": "merge-file-edit"},
        ),
    )
    fv2 = dom2["merge"]["fileView"]
    assert fv2["edit"]["visible"] is False  # the toggle flips off
    assert fv2["editor"]["visible"] is True
    assert fv2["editor"]["value"] == merge_file_payload()["content"]
    assert fv2["editOps"]["visible"] is True
    # No request beyond the three reads (snapshot + list + file).
    assert [c["method"] for c in dom2["calls"]] == ["GET", "GET", "GET"]


@requires_node
async def test_merge_file_edit_save_puts_content_and_refreshes(tmp_path: Path) -> None:
    # Saving PUTs the textarea's content verbatim, closes the editor and
    # refetches the file detail AND the file list (where the file's
    # resolved/unmerged badge moves).
    dom = run_webui(
        tmp_path,
        routes=[
            *MERGE_ROUTES,
            route(
                "PUT",
                r"^/tasks/t1/merge/files/shared\.txt$",
                json_={
                    "task": "t1",
                    "path": "shared.txt",
                    "saved": True,
                    "staged": True,
                    "message": "resolved and staged",
                },
            ),
        ],
        sequence=open_merge_seq(
            {"op": {"op": "loadMergeFile", "args": ["t1", "shared.txt"]}},
            {"click": "merge-file-edit"},
            {
                "set": {
                    "id": "merge-file-editor",
                    "value": "line1\nmerged by hand\nline3\n",
                }
            },
            {"click": "merge-file-save"},
        ),
    )
    puts = [c for c in dom["calls"] if c["method"] == "PUT"]
    assert puts == [
        {
            "method": "PUT",
            "path": "/tasks/t1/merge/files/shared.txt",
            "body": {"content": "line1\nmerged by hand\nline3\n"},
        }
    ]
    fv = dom["merge"]["fileView"]
    assert fv["editor"]["visible"] is False
    assert fv["edit"]["visible"] is True  # back to the read-only detail
    gets = [c["path"] for c in dom["calls"] if c["method"] == "GET"]
    assert gets.count("/tasks/t1/merge/files/shared.txt") == 2
    assert gets.count("/tasks/t1/merge/files") == 2
    (toast,) = dom["toasts"]
    assert toast["children"][0]["text"] == "file saved"


@requires_node
async def test_merge_file_edit_save_refusal_keeps_editor_open(tmp_path: Path) -> None:
    # The server's marker refusal (400) degrades into an error toast —
    # the editor stays open with the user's text intact, nothing closes.
    dom = run_webui(
        tmp_path,
        routes=[
            *MERGE_ROUTES,
            route(
                "PUT",
                r"^/tasks/t1/merge/files/shared\.txt$",
                status=400,
                json_={
                    "error": "the submitted content still contains 1 conflict "
                    "hunk(s) — nothing was written and the file stays unstaged"
                },
            ),
        ],
        sequence=open_merge_seq(
            {"op": {"op": "loadMergeFile", "args": ["t1", "shared.txt"]}},
            {"click": "merge-file-edit"},
            {"set": {"id": "merge-file-editor", "value": "still <<<<<<< markers"}},
            {"click": "merge-file-save"},
        ),
    )
    (toast,) = dom["toasts"]
    assert toast["class"] == "toast error"
    assert toast["children"][0]["text"] == "save failed"
    assert "conflict hunk" in toast["children"][1]["text"]
    fv = dom["merge"]["fileView"]
    assert fv["editor"]["visible"] is True
    assert fv["editor"]["value"] == "still <<<<<<< markers"
