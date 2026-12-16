/* drcode web client — the merge screen (M3), the HTTP counterpart of
 * the TUI's merge screens (tui/merge/screen.py, tui/unmerged_screen.py).
 *
 * Everything here runs over the REST/WS layer ONLY — no git call ever
 * happens in the client (principle 04bee106: drcode never merges on its
 * own, every mutation below is an explicit human click):
 *
 *   GET  /tasks/{id}/merge            — the snapshot: branch/base, mode
 *                                       (conflict|ff|staged|unmerged|null),
 *                                       in_progress, is_fast_forward,
 *                                       the triage report
 *   GET  /tasks/{id}/merge/files      — the file list (worktree file
 *                                       states or numstat rows)
 *   GET  /tasks/{id}/merge/files/{p}  — one file: content + hunks and/or
 *                                       the per-file unified diff
 *   PUT  /tasks/{id}/merge/files/{p}  — the manual-edit save: {content}
 *                                       replaces the file, staged when
 *                                       marker-free (markers → refusal)
 *   POST /tasks/{id}/merge/prepare    — deploy/re-triage the merge
 *   POST /tasks/{id}/merge/resolve    — one decision: {path, choice,
 *                                       hunks:[i]} or {path, choice,
 *                                       side:true}
 *   POST /tasks/{id}/merge/checks     — the verify funnel (GET serves
 *                                       the persisted report)
 *   POST /tasks/{id}/merge/commit     — commit the resolved merge
 *   POST /tasks/{id}/merge/abort      — roll the worktree back
 *   POST /tasks/{id}/merge/ff         — ff-only merge into the base
 *   POST /tasks/{id}/merge/resolver   — one automatic resolver round
 *
 * Live updates follow the server's `merge_state` WS frame (broadcast
 * after every successful mutation): applyMergeFrame patches the open
 * screen's snapshot in place — NO timer polling anywhere.
 *
 * The screen keeps the webui disciplines:
 *   - the DOM is touched ONLY through the mergeDom() adapter with the
 *     same minimal element surface the headless tests shim;
 *   - every op claims an in-flight key (the app.js opClaim semantics —
 *     the helpers are duplicated here because app.js requires THIS
 *     module, never the reverse);
 *   - a failed request degrades into an error toast, the screen stays
 *     usable;
 *   - superseded loads are discarded by request ordinals;
 *   - commit / abort / ff go through the app.js confirm gate
 *     (askConfirm/confirmResolve kinds "merge-commit"/"merge-abort"/
 *     "merge-ff") — this module only ever fires them from the
 *     confirmResolve dispatch.
 *
 * Structure:
 *   initMergeState(state)            — the screen's state slice
 *   openMerge / closeMerge           — the routing (state.view = "merge")
 *   loadMerge / loadMergeFile        — the read surface
 *   startEdit / cancelEdit /         — the manual-edit mode (the web
 *   saveMergeFile                      counterpart of the TUI's external
 *                                      editor): a textarea over the file
 *                                      content, saved through the PUT
 *   resolveHunks / prepareMerge /    — the mutation surface (each a
 *   runChecks / commitMerge /          thin wrapper over mergeMutation
 *   abortMerge / ffMerge / runResolver + a loadMerge refresh)
 *   applyMergeFrame(state, frame)    — the `merge_state` WS reducer
 *   mergeActions(snap)               — the pure action-enablement map
 *   mergeDom()                       — the real-DOM adapter (renderMerge)
 *   wireMerge(state, rest)           — the browser wiring (listeners)
 */

(function () {
  "use strict";

  // -- helpers -----------------------------------------------------------------

  /* Same tiny element factory as app.js's — duplicated, not imported:
   * app.js requires THIS module, so this file must never require back. */
  function el(tag, cls, text) {
    var node = document.createElement(tag);
    if (cls) { node.className = cls; }
    if (text) { node.textContent = text; }
    return node;
  }

  /* The in-flight guard, same semantics as app.js (per-op keys on the
   * shared state.inflight map). */
  function opClaim(state, key) {
    if (!state.inflight) { state.inflight = {}; }
    if (state.inflight[key]) { return false; }
    state.inflight[key] = true;
    return true;
  }

  function opRelease(state, key) {
    if (state.inflight) { delete state.inflight[key]; }
  }

  function toast(state, severity, title, message) {
    state.dom.toast({ severity: severity, title: title, message: message || "" });
  }

  function mergePath(taskId) {
    return "/tasks/" + taskId + "/merge";
  }

  function mergeFilesPath(taskId) {
    return mergePath(taskId) + "/files";
  }

  function mergeFilePath(taskId, path) {
    // Slashes are structural for the server route ({path:.+}) — only
    // the segments carry escaping.
    return mergePath(taskId) + "/files/" +
      encodeURIComponent(path).split("%2F").join("/");
  }

  function mergeOpenFor(state, taskId) {
    return state.view === "merge" && state.mergeTask === taskId;
  }

  // -- state ---------------------------------------------------------------------

  function initMergeState(state) {
    state.view = "run"; // "run" (the stream) | "merge" (this screen)
    state.mergeTask = null;
    state.merge = {
      snap: null,        // the GET …/merge snapshot payload (or a frame's)
      files: [],         // the GET …/merge/files rows
      filesSource: null, // "worktree" | "numstat"
      file: null,        // the open file-detail payload (path/content/hunks/diff)
      editing: false,    // the file-detail editor mode (textarea over content)
      checks: null,      // the last POST …/merge/checks payload
      loadReq: 0,        // superseded-response ordinals
      fileReq: 0,
    };
    return state;
  }

  // -- routing ---------------------------------------------------------------------

  function openMerge(state, rest, taskId) {
    if (!taskId) { return Promise.resolve(null); }
    state.view = "merge";
    state.mergeTask = taskId;
    state.merge.snap = null;
    state.merge.files = [];
    state.merge.filesSource = null;
    state.merge.file = null;
    state.merge.editing = false;
    state.merge.checks = null;
    state.dom.renderMerge(state);
    return loadMerge(state, rest, taskId);
  }

  function closeMerge(state) {
    state.view = "run";
    state.mergeTask = null;
    state.dom.renderMerge(state);
    return state;
  }

  // -- the read surface --------------------------------------------------------------

  async function loadMerge(state, rest, taskId) {
    /* GET …/merge → the snapshot; an available one also pulls the file
     * list. The open file detail survives the refresh (a resolve refetch
     * must not close the view the user is working in). Ordinal +
     * open-screen guards discard superseded responses. */
    if (!taskId || !rest) { return null; }
    if (!opClaim(state, "merge-load:" + taskId)) { return null; }
    var req = state.merge.loadReq = (state.merge.loadReq || 0) + 1;
    try {
      var snap = await rest("GET", mergePath(taskId), null);
      if (state.merge.loadReq !== req || !mergeOpenFor(state, taskId)) { return null; }
      state.merge.snap = snap || null;
      state.merge.files = [];
      state.merge.filesSource = null;
      if (snap && snap.available) {
        var files = await rest("GET", mergeFilesPath(taskId), null);
        if (state.merge.loadReq !== req || !mergeOpenFor(state, taskId)) { return null; }
        state.merge.filesSource = files ? files.source : null;
        state.merge.files = (files && files.files) || [];
      }
      state.dom.renderMerge(state);
      return state.merge;
    } catch (e) {
      toast(state, "error", "merge failed", e.message || String(e));
      return null;
    } finally {
      opRelease(state, "merge-load:" + taskId);
    }
  }

  async function loadMergeFile(state, rest, taskId, path) {
    if (!taskId || !path || !rest) { return null; }
    var key = "merge-file:" + taskId + ":" + path;
    if (!opClaim(state, key)) { return null; }
    var req = state.merge.fileReq = (state.merge.fileReq || 0) + 1;
    try {
      var payload = await rest("GET", mergeFilePath(taskId, path), null);
      if (state.merge.fileReq !== req || !mergeOpenFor(state, taskId)) { return null; }
      state.merge.file = payload || null;
      state.dom.renderMerge(state);
      return state.merge.file;
    } catch (e) {
      toast(state, "error", "file failed", e.message || String(e));
      return null;
    } finally {
      opRelease(state, key);
    }
  }

  function closeFile(state) {
    state.merge.file = null;
    state.merge.editing = false;
    state.dom.renderMerge(state);
    return state;
  }

  // -- the manual-edit mode (the web external editor) --------------------------------

  /* The TUI opens $VISUAL/$EDITOR on the worktree file (screen.py:1369);
   * over HTTP that becomes a textarea seeded from the GET content and
   * saved through the PUT — which stages the file when the new text is
   * marker-free and REFUSES (400, nothing written) when markers remain.
   * The editor state is one boolean on the screen slice: the textarea
   * keeps the user's typing between renders (the renderer never
   * clobbers `.value` while editing). */

  function worktreeMode(snap) {
    var mode = snap ? snap.mode : null;
    return mode === "conflict" || mode === "unmerged";
  }

  function editableFile(state) {
    var file = state.merge.file;
    return !!file
      && worktreeMode(state.merge.snap)
      && file.content !== null && file.content !== undefined;
  }

  function startEdit(state) {
    if (state.merge.editing || !editableFile(state)) { return state; }
    var editor = document.getElementById("merge-file-editor");
    if (editor) { editor.value = state.merge.file.content; }
    state.merge.editing = true;
    state.dom.renderMerge(state);
    return state;
  }

  function cancelEdit(state) {
    if (!state.merge.editing) { return state; }
    state.merge.editing = false;
    state.dom.renderMerge(state);
    return state;
  }

  async function saveMergeFile(state, rest, taskId, path) {
    /* One PUT with the textarea's content; on success the editor closes
     * and the file detail + the file list refetch (the list is where
     * the file's resolved/unmerged badge moves). A refusal (markers
     * left, 400) degrades into an error toast, the editor stays open
     * with the user's text intact. */
    if (!taskId || !path || !rest) { return null; }
    var editor = document.getElementById("merge-file-editor");
    var content = editor ? editor.value : null;
    if (content === null) { return null; }
    var key = "merge-save:" + taskId + ":" + path;
    if (!opClaim(state, key)) { return null; }
    try {
      var res = await rest("PUT", mergeFilePath(taskId, path), { content: content });
      state.merge.editing = false;
      toast(state, "information", "file saved",
        (res && res.message) || path);
      await loadMergeFile(state, rest, taskId, path);
      await loadMerge(state, rest, taskId);
      return res;
    } catch (e) {
      toast(state, "error", "save failed", e.message || String(e));
      return null;
    } finally {
      opRelease(state, key);
    }
  }

  // -- the mutation surface -------------------------------------------------------------

  /* Every mutation is a POST under …/merge/{op}; the body carries the
   * decision where the endpoint takes one. A failure degrades into an
   * error toast (409 MergeBusy included — the server's single-flight
   * lock is the authoritative guard, the client's opClaim only debounces
   * double clicks). */

  async function mergeMutation(state, rest, taskId, op, body) {
    if (!taskId || !rest) { return null; }
    var key = "merge-" + op + ":" + taskId;
    if (!opClaim(state, key)) { return null; }
    try {
      return await rest("POST", mergePath(taskId) + "/" + op, body || null);
    } catch (e) {
      toast(state, "error", "merge " + op + " failed", e.message || String(e));
      return null;
    } finally {
      opRelease(state, key);
    }
  }

  async function prepareMerge(state, rest, taskId) {
    var res = await mergeMutation(state, rest, taskId, "prepare");
    if (res) {
      toast(state, res.prepared === false ? "warning" : "information",
        res.fast_path ? "fast-forward state" : "merge prepared",
        res.message || "#" + taskId);
    }
    await loadMerge(state, rest, taskId);
    return res;
  }

  async function resolveHunks(state, rest, taskId, path, choice, hunkIndex) {
    /* One decision on one file: hunkIndex === null is the whole-file
     * side decision (markerless kinds), otherwise a 0-based hunk index
     * into the file's CURRENT hunks. The screen refetches the file
     * detail + the snapshot afterwards (the WS merge_state frame carries
     * the snapshot too — the explicit refetch covers the headless and
     * slow-socket paths). */
    var body = (hunkIndex === null || hunkIndex === undefined)
      ? { path: path, choice: choice, side: true }
      : { path: path, choice: choice, hunks: [hunkIndex] };
    var res = await mergeMutation(state, rest, taskId, "resolve", body);
    if (res && res.resolved === false) {
      var why = ((res.results || []).filter(function (r) { return r && r.message; })
        .map(function (r) { return r.message; })[0]) || "";
      toast(state, "error", "resolve failed", why);
    } else if (res) {
      toast(state, "information",
        hunkIndex === null || hunkIndex === undefined ? "side taken" : "hunk resolved",
        path + " → " + choice);
    }
    await loadMergeFile(state, rest, taskId, path);
    await loadMerge(state, rest, taskId);
    return res;
  }

  async function runChecks(state, rest, taskId) {
    var res = await mergeMutation(state, rest, taskId, "checks");
    if (res) {
      state.merge.checks = res;
      toast(state, res.ok ? "information" : "warning",
        res.ok ? "checks passed" : "checks failed",
        (res.failed || []).join(", "));
      state.dom.renderMerge(state);
    }
    return res;
  }

  async function commitMerge(state, rest, taskId) {
    var res = await mergeMutation(state, rest, taskId, "commit");
    if (res && res.committed) {
      toast(state, "information", "merge committed",
        (res.branch || "?") + " — the merge into " + (res.base_branch || "?") +
        " is now a fast-forward");
    }
    await loadMerge(state, rest, taskId);
    return res;
  }

  async function abortMerge(state, rest, taskId) {
    var res = await mergeMutation(state, rest, taskId, "abort");
    if (res && res.aborted) {
      toast(state, "warning", "merge aborted", "#" + taskId);
    }
    state.merge.checks = null;
    state.merge.file = null;
    await loadMerge(state, rest, taskId);
    return res;
  }

  async function ffMerge(state, rest, taskId) {
    var res = await mergeMutation(state, rest, taskId, "ff");
    if (res && res.merged) {
      toast(state, "information", "fast-forwarded",
        (res.base_branch || "?") + " → " + (res.branch || "?"));
    }
    await loadMerge(state, rest, taskId);
    return res;
  }

  async function runResolver(state, rest, taskId) {
    var res = await mergeMutation(state, rest, taskId, "resolver");
    if (res && res.started) {
      toast(state, "information", "auto-resolver started", "#" + taskId);
    }
    await loadMerge(state, rest, taskId);
    return res;
  }

  // -- the merge_state WS frame -------------------------------------------------------

  function applyMergeFrame(state, frame) {
    /* The server broadcasts one merge_state frame per successful
     * mutation, carrying the FRESH snapshot at the top level. The open
     * screen patches in place — report / needs_human / in-progress
     * transitions land without any refetch. Frames of other tasks (and
     * frames arriving while the screen is closed) are ignored. */
    if (!state.merge) { initMergeState(state); }
    if (!frame || frame.task !== state.mergeTask) { return state; }
    state.merge.snap = {
      task: frame.task,
      available: !!frame.available,
      branch: frame.branch !== undefined ? frame.branch : null,
      base_branch: frame.base_branch !== undefined ? frame.base_branch : null,
      mode: frame.mode !== undefined ? frame.mode : null,
      reason: frame.reason !== undefined ? frame.reason : null,
      in_progress: !!frame.in_progress,
      is_fast_forward: !!frame.is_fast_forward,
      report: frame.report || null,
      needs_human: !!frame.needs_human,
    };
    state.dom.renderMerge(state);
    return state;
  }

  // -- the pure action-enablement map ------------------------------------------------

  function mergeActions(snap) {
    /* Which of the screen's buttons are live for the current snapshot —
     * the client-side mirror of the server's gates (the server re-checks
     * everything anyway; this only greys out what cannot apply). */
    var mode = snap ? snap.mode : null;
    var available = !!(snap && snap.available);
    var inProgress = !!(snap && snap.in_progress);
    var worktree = mode === "conflict" || mode === "unmerged";
    // "staged" = resolved but uncommitted: the commit (and the funnel
    // over it) is exactly what the state asks for next.
    var committable = inProgress || mode === "staged";
    return {
      prepare: available,
      checks: committable,
      commit: committable,
      abort: committable,
      ff: available && !inProgress && !!(snap && snap.is_fast_forward),
      resolver: worktree && !inProgress,
    };
  }

  // -- the real-DOM adapter -----------------------------------------------------------

  /* The ONLY place that touches the merge elements. Same minimal
   * element surface as app.js's browserDom (createElement / appendChild /
   * removeChild / className / textContent / children + free-form
   * `.action` stamps for the delegated clicks). */

  var MODE_LABEL = {
    conflict: "conflict",
    unmerged: "unmerged",
    ff: "fast-forward",
    staged: "resolved · staged",
  };

  var REASON_LABEL = {
    no_task_environment: "no task environment",
    isolation_off: "isolation off",
    no_branch: "no task branch",
    merged: "already merged",
    up_to_date: "up to date",
  };

  var TEXT_CAP = 2000;

  function clip(text) {
    var body = String(text == null ? "" : text);
    return body.length > TEXT_CAP ? body.slice(0, TEXT_CAP) + " …[truncated]" : body;
  }

  function setEnabled(btn, enabled) {
    if (!btn) { return; }
    var cls = btn.className || "";
    var base = cls.replace(/\s*\bdisabled\b/g, "").trim();
    btn.className = enabled ? base : (base ? base + " disabled" : "disabled");
  }

  function mergeDom() {
    var panelEl = document.getElementById("merge-panel");
    var titleEl = document.getElementById("merge-title");
    var summaryEl = document.getElementById("merge-summary");
    var checksEl = document.getElementById("merge-checks-result");
    var filesEl = document.getElementById("merge-files");
    var fileViewEl = document.getElementById("merge-file-view");
    var filePathEl = document.getElementById("merge-file-path");
    var editBtnEl = document.getElementById("merge-file-edit");
    var editorEl = document.getElementById("merge-file-editor");
    var editOpsEl = document.getElementById("merge-file-edit-ops");
    var hunksEl = document.getElementById("merge-hunks");
    var actionIds = ["merge-prepare", "merge-checks", "merge-commit",
      "merge-abort", "merge-ff", "merge-resolver"];

    function renderSummary(state) {
      if (!summaryEl) { return; }
      while (summaryEl.children.length) {
        summaryEl.removeChild(summaryEl.children[summaryEl.children.length - 1]);
      }
      var snap = state.merge.snap;
      if (!snap) {
        summaryEl.appendChild(el("div", "merge-line muted", "loading merge state…"));
        return;
      }
      var head = "#" + state.mergeTask +
        (snap.branch ? ": " + snap.branch : "") +
        (snap.base_branch ? " ← " + snap.base_branch : "");
      summaryEl.appendChild(el("div", "merge-line merge-branch", head));
      if (!snap.available) {
        var why = REASON_LABEL[snap.reason] || snap.reason || "nothing to merge";
        summaryEl.appendChild(el("div", "merge-line muted", why));
        return;
      }
      var bits = [];
      bits.push("mode: " + (MODE_LABEL[snap.mode] || snap.mode || "?"));
      if (snap.in_progress) { bits.push("merge in progress"); }
      if (snap.is_fast_forward) { bits.push("fast-forwardable"); }
      if (snap.needs_human) { bits.push("needs human"); }
      summaryEl.appendChild(el("div", "merge-line", bits.join(" · ")));
      var report = snap.report;
      if (report && report.message) {
        summaryEl.appendChild(el("div", "merge-line muted", clip(report.message)));
      }
    }

    function renderChecks(state) {
      if (!checksEl) { return; }
      while (checksEl.children.length) {
        checksEl.removeChild(checksEl.children[checksEl.children.length - 1]);
      }
      var checks = state.merge.checks;
      if (!checks) { return; }
      var head = el("div", "merge-line merge-checks-head",
        "checks " + (checks.ok ? "passed" : "failed"));
      checksEl.appendChild(head);
      (checks.checks || []).forEach(function (c) {
        var mark = c.skipped ? "− skipped" : (c.ok ? "✓" : "✗");
        var line = mark + " " + c.name;
        if (!c.ok && c.failed_tests && c.failed_tests.length) {
          line += " (" + c.failed_tests.length + " failed)";
        }
        checksEl.appendChild(el("div", "merge-line merge-check" + (c.ok ? "" : " bad"), line));
      });
    }

    function fileBadge(f) {
      if (f.resolved) { return "✓ resolved"; }
      if (typeof f.hunks === "number" && f.hunks > 0) { return f.hunks + " hunk(s)"; }
      if (f.has_markers) { return "markers"; }
      return f.kind || "unmerged";
    }

    function renderFiles(state) {
      if (!filesEl) { return; }
      while (filesEl.children.length) {
        filesEl.removeChild(filesEl.children[filesEl.children.length - 1]);
      }
      var files = state.merge.files || [];
      if (!files.length) {
        filesEl.appendChild(el("li", "merge-file-row muted", "(no files)"));
        return;
      }
      files.forEach(function (f) {
        var row = el("li", "merge-file-row");
        row.action = { op: "merge-file", task: state.mergeTask, path: f.path };
        row.appendChild(el("span", "merge-file-path", f.path));
        var badge = state.merge.filesSource === "numstat"
          ? (f.binary ? "binary" : "+" + (f.added || 0) + " −" + (f.deleted || 0))
          : fileBadge(f);
        row.appendChild(el("span",
          "badge merge-badge" + (f.resolved ? " resolved" : ""), badge));
        filesEl.appendChild(row);
      });
    }

    function sideButton(state, path, choice, label) {
      var btn = el("button", "merge-side-btn", label);
      btn.action = { op: "merge-side", task: state.mergeTask, path: path, choice: choice };
      return btn;
    }

    function hunkRow(state, path, hunk, index) {
      var row = el("li", "merge-hunk");
      row.appendChild(el("div", "merge-hunk-head", "hunk " + (index + 1)));
      [["ours", hunk.ours], ["base", hunk.base], ["theirs", hunk.theirs]]
        .forEach(function (pair) {
          var name = pair[0];
          var lines = pair[1] || [];
          var section = el("div", "merge-section merge-" + name);
          section.appendChild(el("div", "merge-section-label", name));
          section.appendChild(el("pre", "merge-section-text", clip(lines.join("\n"))));
          row.appendChild(section);
        });
      var ops = el("div", "merge-hunk-ops");
      ["ours", "theirs", "both"].forEach(function (choice) {
        var btn = el("button", "merge-choice op-" + choice, choice);
        btn.action = {
          op: "merge-hunk", task: state.mergeTask,
          path: path, hunk: index, choice: choice,
        };
        ops.appendChild(btn);
      });
      row.appendChild(ops);
      return row;
    }

    function renderFileDetail(state) {
      if (!fileViewEl || !hunksEl) { return; }
      var file = state.merge.file;
      fileViewEl.hidden = !file;
      if (!file) { return; }
      if (filePathEl) { filePathEl.textContent = file.path || ""; }
      // The manual-edit mode: the edit button only for a worktree-mode
      // file with readable content, the editor + its ops only while
      // editing (the textarea's live value is never clobbered then).
      var editing = !!state.merge.editing;
      if (editBtnEl) { editBtnEl.hidden = !editableFile(state) || editing; }
      if (editorEl) {
        editorEl.hidden = !editing;
        if (!editing) {
          editorEl.value = file.content === null || file.content === undefined
            ? "" : file.content;
        }
      }
      if (editOpsEl) { editOpsEl.hidden = !editing; }
      while (hunksEl.children.length) {
        hunksEl.removeChild(hunksEl.children[hunksEl.children.length - 1]);
      }
      var path = file.path || "";
      var hunks = file.hunks || [];
      if (state.merge.snap && (state.merge.snap.mode === "ff" ||
          state.merge.snap.mode === "staged")) {
        // The diff-backed modes: the per-file unified diff is the view.
        var diff = el("li", "merge-diff");
        diff.appendChild(el("pre", "merge-section-text", clip(file.diff || "(no diff)")));
        hunksEl.appendChild(diff);
        return;
      }
      if (hunks.length) {
        hunks.forEach(function (h, i) { hunksEl.appendChild(hunkRow(state, path, h, i)); });
        return;
      }
      // No hunks left: a markerless unmerged kind (modify-delete /
      // rename family) offers the whole-file side decision, a resolved
      // file just says so.
      var row = el("li", "merge-hunk");
      if (file.content !== null && file.content !== undefined) {
        row.appendChild(el("pre", "merge-section-text", clip(file.content)));
      } else {
        row.appendChild(el("div", "merge-line muted",
          "(file has no conflict hunks left)"));
      }
      var ops = el("div", "merge-hunk-ops");
      ops.appendChild(sideButton(state, path, "ours", "take ours"));
      ops.appendChild(sideButton(state, path, "theirs", "take theirs"));
      row.appendChild(ops);
      hunksEl.appendChild(row);
    }

    function renderMerge(state) {
      if (!panelEl) { return; }
      panelEl.hidden = state.view !== "merge";
      if (titleEl) {
        titleEl.textContent = state.view === "merge"
          ? "merge #" + state.mergeTask
          : "merge";
      }
      renderSummary(state);
      var enabled = mergeActions(state.merge.snap);
      actionIds.forEach(function (id) {
        setEnabled(document.getElementById(id), enabled[id.replace("merge-", "")]);
      });
      renderChecks(state);
      renderFiles(state);
      renderFileDetail(state);
    }

    return { renderMerge: renderMerge };
  }

  // -- browser wiring -------------------------------------------------------------------

  function wireMerge(state, rest, gate) {
    /* `gate` is app.js's askConfirm(state, kind, taskId): the three
     * irreversible mains (commit / abort / ff) open the dialog instead
     * of POSTing — the request itself is issued by confirmResolve. */
    // The delegated clicks: the file list (open a detail) and the hunk
    // list (the choice / side buttons) share the same .action walk.
    function delegated(container) {
      container.addEventListener("click", function (e) {
        var node = e.target;
        while (node && node !== container && !node.action) { node = node.parentNode; }
        if (!node || !node.action) { return; }
        var a = node.action;
        if (a.op === "merge-file" && a.task && a.path) {
          loadMergeFile(state, rest, a.task, a.path);
        } else if (a.op === "merge-hunk" && a.task && a.path) {
          resolveHunks(state, rest, a.task, a.path, a.choice, a.hunk);
        } else if (a.op === "merge-side" && a.task && a.path) {
          resolveHunks(state, rest, a.task, a.path, a.choice, null);
        }
      });
    }
    var filesEl = document.getElementById("merge-files");
    if (filesEl) { delegated(filesEl); }
    var hunksEl = document.getElementById("merge-hunks");
    if (hunksEl) { delegated(hunksEl); }

    function staticBtn(id, fn) {
      var btn = document.getElementById(id);
      if (!btn) { return; }
      btn.addEventListener("click", function (e) {
        e.preventDefault();
        if (/\bdisabled\b/.test(btn.className || "")) { return; }
        if (!state.mergeTask) { return; }
        fn(state.mergeTask);
      });
    }

    staticBtn("merge-close", function () { closeMerge(state); });
    staticBtn("merge-refresh", function (t) { loadMerge(state, rest, t); });
    staticBtn("merge-prepare", function (t) { prepareMerge(state, rest, t); });
    staticBtn("merge-checks", function (t) { runChecks(state, rest, t); });
    // The three irreversible mains go through the app.js confirm gate —
    // the buttons open the dialog and send nothing themselves.
    staticBtn("merge-commit", function (t) { gate("merge-commit", t); });
    staticBtn("merge-abort", function (t) { gate("merge-abort", t); });
    staticBtn("merge-ff", function (t) { gate("merge-ff", t); });
    staticBtn("merge-resolver", function (t) { runResolver(state, rest, t); });
    staticBtn("merge-file-close", function () { closeFile(state); });
    // The manual-edit mode: edit/cancel are pure client-side state, the
    // save PUTs the textarea's content (the server stages/refuses).
    staticBtn("merge-file-edit", function () { startEdit(state); });
    staticBtn("merge-file-cancel", function () { cancelEdit(state); });
    staticBtn("merge-file-save", function () {
      var file = state.merge.file;
      if (file && file.path) {
        saveMergeFile(state, rest, state.mergeTask, file.path);
      }
    });
  }

  // -- exports -------------------------------------------------------------------------

  var api = {
    initMergeState: initMergeState,
    openMerge: openMerge,
    closeMerge: closeMerge,
    loadMerge: loadMerge,
    loadMergeFile: loadMergeFile,
    closeFile: closeFile,
    startEdit: startEdit,
    cancelEdit: cancelEdit,
    saveMergeFile: saveMergeFile,
    resolveHunks: resolveHunks,
    prepareMerge: prepareMerge,
    runChecks: runChecks,
    commitMerge: commitMerge,
    abortMerge: abortMerge,
    ffMerge: ffMerge,
    runResolver: runResolver,
    applyMergeFrame: applyMergeFrame,
    mergeActions: mergeActions,
    mergeDom: mergeDom,
    wireMerge: wireMerge,
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = api; // headless harness (no side effects)
  }
  if (typeof window !== "undefined") {
    window.DRMerge = api; // browser: app.js resolves the screen through this
  }
})();
