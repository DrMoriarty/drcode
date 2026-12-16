/* drcode web client (wave W1): a READ-ONLY viewer of one run's stream.
 *
 * Connects to `/ws?token=…` of the `drcode serve` transport and renders
 * the §3 block protocol of docs/serve-design.md live:
 *
 *   block_new / block_begin / block_append / block_thinking /
 *   block_content / block_finish — one rendered block per stream block
 *   (kind: reasoning | assistant | tool_call), addressed task/epoch/block;
 *   view_reset   — the chat view switched generation: the timeline is
 *                  wiped and re-addressed by the new epoch;
 *   notify / model_status / task_status / task_created / task_removed —
 *                  toasts, the header indicator, the task ticker.
 *
 * Nothing is ever SENT over the socket: client → server messages are
 * reserved by the server and ignored, and this client creates no tasks
 * and sends no input — observation only (the control surface is wave W2).
 *
 * Structure, kept loadable OUTSIDE a browser (the headless smoke tests
 * drive the exact same code through a minimal DOM shim):
 *
 *   createState(dom) / applyFrame(state, frame) — the frame reducer; it
 *     touches the DOM ONLY through the adapter passed to createState;
 *   browserDom() — the real-DOM adapter;
 *   boot() / connect() — browser-only wiring (WebSocket + reconnect),
 *     gated on `window.__DR_NO_AUTOBOOT__` so a JS engine that merely
 *     require()s the file gets no side effects;
 *   module.exports / window.DRWebUI — the testable surface.
 */

(function () {
  "use strict";

  // -- helpers -----------------------------------------------------------------

  function kindLabel(kind) {
    if (kind === "tool_call") { return "tool call"; }
    return kind || "assistant";
  }

  function blockClass(block) {
    var cls = "block " + (block.kind || "assistant");
    if (block.begun) { cls += " begun"; }
    if (block.finished) { cls += " finished"; }
    if (block.thinking) { cls += " thinking"; }
    return cls;
  }

  // -- state (frame reducer) ---------------------------------------------------

  function createState(dom) {
    var state = {
      dom: dom,
      task: null,
      epoch: null,
      blocks: [],
      byId: {},
    };
    dom.setConn("connecting");
    return state;
  }

  function resetView(state, task, epoch) {
    state.task = task !== undefined ? task : state.task;
    state.epoch = epoch;
    state.blocks = [];
    state.byId = {};
    state.dom.clear();
  }

  function viewReset(state, frame) {
    resetView(state, frame.task, frame.epoch);
    return state;
  }

  function mutate(state, blockId, fn, withText) {
    var block = state.byId[blockId];
    if (!block) { return state; } // frame for a block this view never saw
    fn(block);
    state.dom.paint(block);
    if (withText) { state.dom.setText(block); }
    return state;
  }

  function blockNew(state, frame) {
    if (state.byId[frame.block]) { return state; } // replay idempotency
    var block = {
      id: frame.block,
      kind: frame.kind || "assistant",
      at: frame.at || null,
      text: frame.text || "",
      begun: false,
      finished: false,
      thinking: false,
    };
    state.blocks.push(block);
    state.byId[frame.block] = block;
    state.dom.addBlock(block);
    if (block.text) { state.dom.setText(block); }
    return state;
  }

  function applyFrame(state, frame) {
    if (!frame || typeof frame !== "object" || !frame.event) { return state; }
    var ev = frame.event;
    if (ev === "view_reset") { return viewReset(state, frame); }
    if (ev === "notify") { state.dom.toast(frame); return state; }
    if (ev === "model_status") { state.dom.setModelStatus(frame); return state; }
    if (ev === "task_status" || ev === "task_created" || ev === "task_removed") {
      state.dom.ticker(frame);
      return state;
    }
    // Block lifecycle frames are addressed task/epoch/block: frames of a
    // superseded generation (a view_reset the client has not yet seen) are
    // dropped. The FIRST block frame of a connection adopts its view — the
    // server's replay arrives before anything else.
    if (state.epoch === null) {
      state.epoch = frame.epoch;
      state.task = frame.task !== undefined ? frame.task : state.task;
    } else if (frame.epoch !== state.epoch) {
      return state;
    }
    switch (ev) {
      case "block_new":
        return blockNew(state, frame);
      case "block_begin":
        return mutate(state, frame.block, function (b) { b.begun = true; });
      case "block_append":
        return mutate(state, frame.block, function (b) { b.text += frame.text || ""; }, true);
      case "block_content":
        return mutate(state, frame.block, function (b) { b.text = frame.text || ""; }, true);
      case "block_thinking":
        return mutate(state, frame.block, function (b) { b.thinking = !!frame.on; });
      case "block_finish":
        return mutate(state, frame.block, function (b) { b.finished = true; });
      default:
        return state; // unknown event — ignored, forward-compatible
    }
  }

  // -- the real-DOM adapter ------------------------------------------------------

  /* The ONLY place that touches `document`. The element surface is kept
   * minimal on purpose (createElement / appendChild / removeChild /
   * className / textContent / children): the headless tests substitute a
   * tiny shim with exactly these members and assert on the rendered tree. */

  function browserDom() {
    var timeline = document.getElementById("timeline");
    var connEl = document.getElementById("conn");
    var modelEl = document.getElementById("model-status");
    var taskEl = document.getElementById("taskline");
    var toastsEl = document.getElementById("toasts");
    var handles = {};

    function el(tag, cls, text) {
      var node = document.createElement(tag);
      if (cls) { node.className = cls; }
      if (text) { node.textContent = text; }
      return node;
    }

    function handle(block) {
      var hd = handles[block.id];
      if (!hd) {
        var root = el("article", blockClass(block));
        root.appendChild(el("div", "block-head", kindLabel(block.kind)));
        var body = el("div", "block-text");
        root.appendChild(body);
        timeline.appendChild(root);
        hd = handles[block.id] = { root: root, body: body };
      }
      return hd;
    }

    return {
      clear: function () {
        handles = {};
        while (timeline.children.length) {
          timeline.removeChild(timeline.children[timeline.children.length - 1]);
        }
      },
      addBlock: function (block) { handle(block); },
      paint: function (block) { handle(block).root.className = blockClass(block); },
      setText: function (block) { handle(block).body.textContent = block.text; },
      setConn: function (state) {
        if (!connEl) { return; }
        connEl.textContent = state === "live" ? "live"
          : state === "closed" ? "reconnecting…"
          : "connecting…";
        connEl.className = "conn " + state;
      },
      setModelStatus: function (frame) {
        if (!modelEl) { return; }
        modelEl.textContent = frame.label || "";
        modelEl.className = "model-status " + (frame.state || "ok");
      },
      ticker: function (frame) {
        if (!taskEl) { return; }
        if (frame.event === "task_created") {
          taskEl.textContent = "task #" + frame.task + " created (" + (frame.kind || "?") + ")";
        } else if (frame.event === "task_removed") {
          taskEl.textContent = "task #" + frame.task + " removed";
        } else {
          taskEl.textContent = "task #" + frame.task + ": " + (frame.old || "?") +
            " → " + (frame.status || "?");
        }
      },
      toast: function (frame) {
        if (!toastsEl) { return; }
        var t = el("div", "toast " + (frame.severity || "information"));
        if (frame.title) { t.appendChild(el("b", "toast-title", frame.title)); }
        t.appendChild(el("span", "toast-msg", frame.message || ""));
        toastsEl.appendChild(t);
        while (toastsEl.children.length > 4) {
          toastsEl.removeChild(toastsEl.children[0]);
        }
      },
    };
  }

  // -- browser wiring ------------------------------------------------------------

  function tokenFromLocation() {
    try {
      return new URLSearchParams(window.location.search).get("token") || "";
    } catch (e) {
      return "";
    }
  }

  function connect(state, token) {
    var proto = window.location.protocol === "https:" ? "wss://" : "ws://";
    var url = proto + window.location.host + "/ws?token=" + encodeURIComponent(token);
    var ws;
    try {
      ws = new WebSocket(url);
    } catch (e) {
      state.dom.setConn("closed");
      scheduleReconnect(state, token);
      return;
    }
    state.dom.setConn("connecting");
    ws.onopen = function () {
      // A fresh connection always replays the current run from scratch
      // (the server snapshots its block registry at handshake time), so
      // the client re-renders instead of trying to merge generations.
      resetView(state, null, null);
      state.dom.setConn("live");
    };
    ws.onmessage = function (e) {
      var frame;
      try { frame = JSON.parse(e.data); } catch (err) { return; }
      applyFrame(state, frame);
    };
    ws.onclose = function () {
      state.dom.setConn("closed");
      scheduleReconnect(state, token);
    };
    ws.onerror = function () {
      try { ws.close(); } catch (err) { /* already closing */ }
    };
  }

  function scheduleReconnect(state, token) {
    setTimeout(function () { connect(state, token); }, 2000);
  }

  function boot() {
    var state = createState(browserDom());
    connect(state, window.__DR_TOKEN__ || tokenFromLocation());
    return state;
  }

  // -- exports / auto-boot ---------------------------------------------------------

  var api = {
    createState: createState,
    applyFrame: applyFrame,
    browserDom: browserDom,
    boot: boot,
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = api; // headless harness (no side effects)
  }
  if (typeof window !== "undefined") {
    window.DRWebUI = api;
    // __DR_NO_AUTOBOOT__ is set ONLY by the headless harness; a browser
    // never carries it and boots as soon as the script evaluates.
    if (window.__DR_NO_AUTOBOOT__ !== true && document.getElementById("app")) {
      boot();
    }
  }
})();
