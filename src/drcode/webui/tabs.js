/* tabs.js — the desktop shell's tab strip (one project per tab).
 *
 * Loaded by index.html's boot shim (before app.js, like merge.js /
 * settings.js) and driven entirely by the DESKTOP SHELL's pywebview
 * bridge (window.pywebview.api.desktop_*): every tab of the shell is a
 * separate `drcode serve` session with its own token, so this page is
 * always the ACTIVE tab's session — the strip reads the tab list from
 * the shell (desktop_state) and acts on it:
 *
 *   - click a tab      → desktop_activate_tab(id): the shell loads that
 *                        session's webui URL into the window (a full
 *                        page swap — history, sidebar and header change
 *                        with the project, as the fresh boot re-fetches
 *                        everything from that session);
 *   - '×' on a tab     → desktop_close_tab(id): the shell terminates
 *                        that session (the window lives while at least
 *                        one tab is open);
 *   - '+'              → desktop_open_tab(): the shell's native folder
 *                        dialog picks the project, a new session spawns
 *                        and the window navigates to it;
 *   - Cmd/Ctrl-T / -W  → open / close the active tab (the shell un-
 *                        blocks Cmd-W from the native close for exactly
 *                        this).
 *
 * The strip exists ONLY inside the desktop shell: without the bridge
 * (plain browser, headless harness) tabs.js initializes nothing and the
 * page is exactly the pre-tabs webui. The shell pushes tab-state
 * updates into window.__drcodeDesktop.onTabs(state) when a background
 * session dies or a tab changes under us.
 *
 * When the strip mounts it also ADOPTS the header's service row: the
 * live indicator (#conn), the settings gear, the deps toggle AND the
 * transient notes (#taskline / #model-status) all move onto the strip's
 * single row — tabs left, the notes in the middle, the live/closed pill
 * followed by the two icon buttons at the strip's right end. The nodes
 * MOVE (no clones), so app.js's cached references keep working; if the
 * strip is torn down (the shell's push says "no longer supported") the
 * whole group is released back to #hdr.
 *
 * Where the strip sits is the shell's titlebar decision (desktop/tabs.py):
 * state.titlebar === "custom" → the page renders UNDER the system title
 * bar (macOS full-size content view: the strip is the title bar, the
 * native traffic lights overlay its left edge, empty areas drag the
 * window via pywebview's .pywebview-drag-region); otherwise ("system")
 * the strip is a row under the native frame. The body class switches
 * the grid rows in style.css accordingly.
 */
(function () {
  "use strict";

  var RETRY_MS = 250;
  var RETRY_ATTEMPTS = 40; // same 250ms × 40 pattern as the legacy shell

  var state = null; // last desktop_state payload from the shell
  var els = null; // rendered strip elements
  var busy = false; // a session-spawning round trip is in flight
  var msgTimer = null;
  var connAdopted = false; // the header's service row currently lives in the strip

  function api(name) {
    var bridge = window.pywebview && window.pywebview.api;
    if (!bridge || typeof bridge[name] !== "function") return null;
    return function () {
      return bridge[name].apply(bridge, arguments);
    };
  }

  /* The bridge call with a watchdog: pywebview's promise has no
   * timeout, a wedged native round trip must not freeze the strip
   * forever — it degrades to an error message instead. Extra args are
   * forwarded positionally (the bridge methods' signatures: e.g.
   * desktop_activate_tab(tab_id)). */
  function call(name, timeoutMs) {
    var fn = api(name);
    if (!fn) return Promise.reject(new Error("no bridge"));
    var args = Array.prototype.slice.call(arguments, 2);
    return Promise.race([
      Promise.resolve(fn.apply(null, args)).catch(function (err) {
        throw err instanceof Error ? err : new Error(String(err));
      }),
      new Promise(function (_, reject) {
        setTimeout(function () {
          reject(new Error(name + " timed out"));
        }, timeoutMs || 60000);
      }),
    ]);
  }

  // -- DOM ---------------------------------------------------------------

  function el(tag, cls, text) {
    var node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined && text !== null) node.textContent = text;
    return node;
  }

  function buildStrip() {
    var strip = el("div", "drc-tabs");
    strip.id = "drc-tabs";
    var items = el("div", "drc-tabs-items");
    items.setAttribute("role", "tablist");
    var plus = el("button", "drc-tab-new", "+");
    plus.type = "button";
    plus.title = "open a project in a new tab";
    plus.addEventListener("click", onOpen);
    var msg = el("span", "drc-tabs-msg");
    msg.setAttribute("role", "status");
    // The empty area right of the '+' drags the window (pywebview's
    // drag region): tab rows stay plain so tab dragging never fights
    // with clicks.
    var drag = el("div", "drc-tabs-drag pywebview-drag-region");
    strip.appendChild(items);
    strip.appendChild(plus);
    strip.appendChild(msg);
    strip.appendChild(drag);
    return { strip: strip, items: items, plus: plus, msg: msg, drag: drag };
  }

  function render() {
    if (!state || !els || !els.strip.parentNode) return;
    var active = state.active;
    var items = els.items;
    while (items.firstChild) items.removeChild(items.firstChild);
    var tabs = Array.isArray(state.tabs) ? state.tabs : [];
    tabs.forEach(function (tab) {
      if (!tab || typeof tab.id !== "string") return;
      var isActive = tab.active || tab.id === active;
      var row = el("div", "drc-tab" + (isActive ? " active" : ""));
      row.setAttribute("role", "tab");
      row.setAttribute("data-tab-id", tab.id);
      var title = el("span", "drc-tab-title", tab.title || tab.project || tab.id);
      row.appendChild(title);
      var close = el("button", "drc-tab-close", "×");
      close.type = "button";
      close.setAttribute("aria-label", "close tab " + (tab.title || tab.id));
      close.title = "close tab";
      close.addEventListener("click", function (ev) {
        ev.stopPropagation();
        onClose(tab.id);
      });
      row.addEventListener("click", function () {
        onActivate(tab.id);
      });
      row.appendChild(close);
      items.appendChild(row);
    });
  }

  function showMessage(text, isError, stickyMs) {
    if (!els) return;
    els.msg.textContent = text || "";
    els.msg.classList.toggle("error", !!isError);
    if (msgTimer) {
      clearTimeout(msgTimer);
      msgTimer = null;
    }
    if (text && !isError && stickyMs) {
      msgTimer = setTimeout(function () {
        if (els) els.msg.textContent = "";
      }, stickyMs);
    }
  }

  // -- header service-row adoption -------------------------------------------

  /* With the strip present the header's whole service row moves onto
   * the strip's single row: the live pill (#conn) opens the trailing
   * group at the strip's right end, the settings gear and the deps
   * toggle follow it, the transient notes (#taskline / #model-status)
   * sit before the drag filler. The nodes themselves move — no clones —
   * so the references app.js cached at boot stay live. The emptied
   * #hdr row is retired via the body class (see style.css). */
  function adoptConn(strip, drag) {
    var conn = document.getElementById("conn");
    if (!conn) return;
    ["taskline", "model-status"].forEach(function (id) {
      var node = document.getElementById(id);
      if (node) strip.insertBefore(node, drag);
    });
    strip.appendChild(conn);
    ["settings-open", "deps-toggle"].forEach(function (id) {
      var node = document.getElementById(id);
      if (node) strip.appendChild(node);
    });
    connAdopted = true;
    document.body.classList.add("drc-strip-live");
  }

  /* The strip is going away (the shell's push said "not supported"
   * anymore): the service row returns to #hdr in its original order —
   * the notes, then the trailing group (#conn → #settings-open →
   * #deps-toggle). */
  function releaseConn() {
    if (!connAdopted) return;
    connAdopted = false;
    document.body.classList.remove("drc-strip-live");
    var hdr = document.getElementById("hdr");
    if (!hdr) return;
    ["taskline", "model-status", "conn", "settings-open", "deps-toggle"].forEach(
      function (id) {
        var node = document.getElementById(id);
        if (node) hdr.appendChild(node);
      }
    );
  }

  // -- actions -----------------------------------------------------------

  function onActivate(tabId) {
    if (!state || busy) return;
    if (state.active === tabId) return;
    busy = true;
    call("desktop_activate_tab", 15000, tabId)
      .then(function (result) {
        if (result && result.state) {
          state = result.state;
          render();
        }
        // The shell navigates the window to the other session's URL —
        // this page (and this script) dies with the navigation.
      })
      .catch(function () {
        showMessage("could not switch tabs", true);
      })
      .then(function () {
        busy = false;
      });
  }

  function onClose(tabId) {
    if (!state || busy) return;
    busy = true;
    call("desktop_close_tab", 15000, tabId)
      .then(function (result) {
        if (result && result.state) {
          state = result.state;
          render();
        }
        // Closing the ACTIVE tab navigates to a neighbor; closing the
        // LAST one destroys the window — both are the shell's moves.
      })
      .catch(function () {
        showMessage("could not close the tab", true);
      })
      .then(function () {
        busy = false;
      });
  }

  function onOpen() {
    if (!state || busy) return;
    busy = true;
    els.plus.classList.add("busy");
    els.plus.disabled = true;
    showMessage("choose a project folder…");
    // No watchdog on purpose: the native folder dialog can stay open
    // as long as the user likes.
    call("desktop_open_tab")
      .then(function (result) {
        if (result && result.ok && result.state) {
          state = result.state;
          render();
          return; // the shell navigates to the new tab's session
        }
        var error = result && result.error;
        if (error && error !== "cancelled") {
          showMessage(error, true);
        } else {
          showMessage("");
        }
      })
      .catch(function () {
        showMessage("could not open a new tab", true);
      })
      .then(function () {
        busy = false;
        if (els) {
          els.plus.classList.remove("busy");
          els.plus.disabled = false;
        }
      });
  }

  // -- keyboard (Cmd/Ctrl-T / -W; the shell un-blocks Cmd-W) -------------

  function onKeydown(ev) {
    if (!ev || !state) return;
    var mod = ev.metaKey || ev.ctrlKey;
    if (!mod) return;
    var key = String(ev.key || "").toLowerCase();
    if (key === "t") {
      ev.preventDefault();
      onOpen();
    } else if (key === "w" && state.active) {
      ev.preventDefault();
      onClose(state.active);
    }
  }

  // -- boot ----------------------------------------------------------------

  function apply(state0) {
    state = state0 && state0.supported ? state0 : null;
    if (!state) return; // browser mode / legacy shell: no strip at all
    var app = document.getElementById("app");
    if (!app) return;
    if (document.getElementById("drc-tabs")) {
      // The strip already exists (re-apply after boot): don't build a
      // duplicate — just re-render from the fresh state.
      render();
      return;
    }
    els = buildStrip();
    app.insertBefore(els.strip, app.firstChild);
    adoptConn(els.strip, els.drag);
    if (state.titlebar === "custom") {
      document.body.classList.add("drc-tb-custom");
      els.strip.classList.add("drc-tb-custom");
    } else {
      document.body.classList.add("drc-tb-system");
    }
    document.addEventListener("keydown", onKeydown, true);
    render();
  }

  function init() {
    var attempts = 0;
    var timer = setInterval(function () {
      attempts += 1;
      if (document.getElementById("drc-tabs")) {
        clearInterval(timer); // already initialized (reconnect/push race)
        return;
      }
      var getState = api("desktop_state");
      if (getState) {
        clearInterval(timer);
        Promise.resolve(getState())
          .then(function (state0) {
            apply(state0);
          })
          .catch(function () {
            /* no tabs surface: stay a plain webui page */
          });
      } else if (attempts > RETRY_ATTEMPTS) {
        clearInterval(timer); // bridge never arrives: browser mode
      }
    }, RETRY_MS);
  }

  // The shell's push channel (background session exit, external close).
  if (typeof window !== "undefined") {
    window.__drcodeDesktop = {
      onTabs: function (next) {
        if (next && typeof next === "object") {
          state = next.supported ? next : null;
          if (!state && els && els.strip.parentNode) {
            var strip = els.strip;
            if (strip.parentNode) strip.parentNode.removeChild(strip);
            releaseConn();
          }
          render();
        }
      },
    };
  }

  if (typeof module !== "undefined" && module.exports) {
    module.exports = {
      init: init,
      apply: apply,
      render: render,
      onKeydown: onKeydown,
    }; // headless harness (no side effects)
  } else if (typeof document !== "undefined") {
    if (document.readyState === "loading") {
      document.addEventListener("DOMContentLoaded", init);
    } else {
      init();
    }
  }
})();
