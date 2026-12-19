/* drcode web client (waves W1+W2): the run-stream viewer plus the task
 * management panel over the `drcode serve` transport.
 *
 * W1 — the `/ws?token=…` stream, rendered per the §3 block protocol of
 * docs/serve-design.md:
 *
 *   block_new / block_begin / block_append / block_thinking /
 *   block_content / block_finish — one rendered block per stream block
 *   (kind: reasoning | assistant | tool_call), addressed task/epoch/block;
 *   view_reset   — the chat view switched generation: the timeline is
 *                  wiped and re-addressed by the new epoch;
 *   notify / model_status — toasts, the header indicator.
 *
 * W2 — the task control surface (§6 core: list / create / input /
 * hold / cancel / done / re-type; ~80% of the management scenarios).
 * The task panel is
 * kept live by TWO independent feeds converging on one reducer:
 *
 *   - the WS task events (task_created / task_status / task_removed)
 *     patch the list in place — after a mutation the client sees the
 *     queue advance without a refetch (the server's schedule_advance
 *     broadcasts the transitions);
 *   - the REST control layer (`restClient` over an injectable
 *     transport) — POST /tasks, POST /tasks/{id}/input, hold, cancel,
 *     done, PATCH /tasks/{id} (re-type, dependencies) — merges every
 *     response summary back into the same list.
 *
 * Task ids NEVER travel over the socket: client → server messages are
 * reserved by the server and ignored.
 *
 * Structure, kept loadable OUTSIDE a browser (the headless smoke tests
 * drive the exact same code through a minimal DOM shim):
 *
 *   createState(dom) / applyFrame(state, frame) — the frame reducer; it
 *     touches the DOM ONLY through the adapter passed to createState;
 *   mergeTask / taskEvent / selectTask — the task-panel state ops;
 *   setTaskFilter / clearTaskFilters / visibleTasks — the task-list
 *     filters (the SEARCH DIALOG's engine, see openTaskSearch): the
 *     text query is a SERVER full-text search — GET /tasks/search?q=
 *     (drcode.task_search, the TUI Ctrl-F dialog's engine: title,
 *     prompts, edited files, final summary) — debounced per keystroke
 *     and DIALOG-PRIVATE: it never narrows the sidebar (only
 *     searchHits applies it); with an EMPTY text box the dialog falls
 *     back to the client-side status/kind filter over the loaded list.
 *     The kind AND status selects re-issue GET /tasks with the query
 *     param (the status select is the deliberate web-over-TUI
 *     extension — the TUI Ctrl-F dialog has no status filter; the
 *     sidebar's collapsible categories remain the sidebar's own status
 *     grouping); a task merged by a WS event / REST summary that no
 *     longer matches the active filters stays in the state but is not
 *     rendered (a filtered-out task hides, a matching one updates); an
 *     empty result renders an explicit empty-state row;
 *   openTaskSearch / closeTaskSearch — the task-search dialog (the
 *     magnifier button's modal, the #goal-picker pattern): the text +
 *     status + kind controls live IN the dialog over a scrollable
 *     results list
 *     (the same per-row info as the TUI Ctrl-F dialog: #id,
 *     [status/kind], markers, date, first-prompt snippet), a row click
 *     selects the task and closes the dialog; closing ALSO clears the
 *     active filters — a closed dialog never leaves the sidebar
 *     silently filtered (the old inline filter block is gone). The
 *     dialog sits in the document-level Escape ladder (wireForms):
 *     Escape closes it exactly like the × button;
 *   restClient(transport) + loadTasks / createTask / sendInput /
 *     setHold / moveInQueue / cancelTask / markDone / deleteTask /
 *     setKind / setDeps (+ the
 *     addDep / removeDep wrappers computing the FULL depends_on array
 *     from the merged summary before the PATCH) — the REST control
 *     layer, transport-injected (browser wiring passes fetchTransport,
 *     the tests a canned mock). The SELECTED task's dependency editor
 *     (renderDeps) lives in the task header strip (#th-deps) — chips
 *     only while dependencies exist, plus the dep button opening the
 *     dep-picker modal (openDepPicker / closeDepPicker / saveDepPicker,
 *     the goal-picker pattern; renderDepPicker over the eligible
 *     candidates); the
 *     CREATE panel carries its own client-side picker (renderCreateDeps
 *     over state.createDeps) whose selection rides the POST /tasks
 *     payload as `depends_on`, plus the goal binding select
 *     (renderCreateGoal over state.createGoalId — the TUI Ctrl+L
 *     fresh-creation parity) riding it as `goal_id`;
 *   browserDom() — the real-DOM adapter (including the confirm-dialog
 *     layer of index.html, with the modal's focus discipline);
 *   askConfirm / confirmResolve — the client-side confirm gate over the
 *     DESTRUCTIVE lifecycle ops (cancel, mark done — both abort the
 *     active run): the button opens the dialog and sends nothing, only
 *     an explicit confirm issues the deferred POST; Escape/cancel just
 *     closes it (wired in wireForms); hold/resume and input are
 *     reversible and skip the dialog;
 *   extractActivity / feedFromPayload — the client-side shaper of the
 *     GET /tasks/{id}/messages payload (the serialized transcript plus
 *     the task's recorded service/lifecycle events — Task.events, the
 *     payload's "events" array — merged into one chronological feed)
 *     that feeds the MAIN TIMELINE's history view (loadViewedTranscript).
 *     The old sidebar activity panel (#activity-panel / the
 *     #task-activity toggle) is REMOVED — it duplicated the timeline's
 *     history; the payload shapers stay because the timeline consumes
 *     the same endpoint;
 *   loadTodos / extractTodos / maybeRefreshTodos — the todo panel of
 *     the selected task over the EXISTING GET /tasks/{id} endpoint
 *     (the full payload already carries "todos"): read-only rendering
 *     of Task.todos (text + done), always on while a task is selected
 *     (an empty checklist renders an explicit empty-state row); the
 *     panel is rendered in the MAIN area — a horizontal block between
 *     the history timeline and the input row, never in the sidebar. Loaded
 *     on selection and refreshed the cheap live way: any block frame
 *     (todo_create / todo_update tool calls arrive as block/tool_call
 *     frames) or task_status frame of the selected task triggers ONE
 *     deduped refetch (opClaim + request ordinal), NO timer polling;
 *     the done/undone toggle is deliberately absent — the agent owns
 *     the list (same read-only discipline as the TUI sidebar panel);
 *   loadSidebarGoals / renderGoals — the sidebar's read-only
 *     «Goals» section over the EXISTING GET /goals surface (the
 *     display tree: top_level + nested display_children). Loaded once
 *     at boot and kept live by the goals_changed WS frames the server
 *     already broadcasts per goal mutation (no polling); the rows show
 *     title/type/status only — a click routes to the STANDALONE goals
 *     window (openGoalsModal — the only goals editing surface, the
 *     settings modal has no goals tab), where the editing lives;
 *   loadSidebarPrinciples / renderPrinciples — the sidebar's
 *     read-only «Principles» section over the EXISTING GET /principles
 *     surface (titles + lifecycle status badges, no op buttons).
 *     Loaded once at boot and kept live by the principles_changed WS
 *     frames (no polling); editing lives in the standalone principles
 *     window (openPrinciplesModal / closePrinciplesModal — the «→ all
 *     principles…» utility row opens it; the logic lives in
 *     settings.js, shared with that screen's principles tab);
 *   the sidebar CATEGORY COLLAPSE — the task list is grouped into
 *     collapsible status categories (renderTasks) and the goals /
 *     principles sections are collapsible too: every visible header
 *     carries a ▾/▸ chevron, a header click flips the SESSION-scoped
 *     state.catsCollapsed (nothing persisted to the settings), and an
 *     EMPTY category is absent from the DOM entirely;
 *   loadViewedTranscript / reloadTimeline — the MAIN timeline as the
 *     SELECTED task's history view (the fix for the click-a-task bug:
 *     #timeline used to render only the current run's WS frames, so a
 *     selection never showed anything). The persistent history comes
 *     from the EXISTING GET /tasks/{id}/messages endpoint (rendered as
 *     settled blocks; the payload's "events" — the task's recorded
 *     service/lifecycle events — join the feed as muted "system" blocks
 *     in chronological order); the live continuation is the WS frames the hub
 *     already fans out to every client, filtered by the reducer to the
 *     viewed task and appended below the transcript (no server-side
 *     subscription, no duplication: the transcript persists at node
 *     boundaries, so the in-flight node arrives live). The view
 *     reloads on the viewed task's status transitions and run
 *     generation switches (view_reset); switching the selection swaps
 *     the whole view; a failed history fetch degrades silently;
 *   openCreate / closeCreate — the CREATE-TASK panel over the MAIN
 *     area (the sidebar hosts only the always-available "+ new task"
 *     button): a state.view overlay like merge/settings (opening one
 *     collapses the others); a successful submit closes it and selects
 *     the created task, so the same area turns into that task's run
 *     view; clicking a task in the sidebar collapses it too;
 *   openMerge / openMergeList / closeMerge / applyMergeFrame — the
 *     routing seams to the MERGE SCREEN (M3) and its unmerged-branches
 *     list, whose logic lives in merge.js (window.DRMerge
 *     in the browser, require("./merge.js") in the headless harness):
 *     the header toolbar's "merge" button runs the candidate sweep (one
 *     candidate → its screen, several → the list, none → a toast), the
 *     reducer's `merge_state` case patches the open screen from the
 *     server's post-mutation frames and its `merge_progress` case feeds
 *     the live per-stage panel of the long ops (no polling), and the
 *     screen's irreversible mains (commit / abort / ff) go through the
 *     SAME confirm gate — confirmResolve dispatches the merge-* kinds
 *     back into merge.js;
 *   openSettings / closeSettings / applySettingsFrame — the routing
 *     seams to the SETTINGS SCREEN (S4), whose logic lives in
 *     settings.js (window.DRSettings / require("./settings.js")): the
 *     header "settings" button routes to the six-tab screen, and the
 *     reducer's settings_changed / goals_changed / principles_changed
 *     cases patch the open screen from the server's post-mutation
 *     frames (no polling);
 *   openStatsModal / closeStatsModal / setStatsTab / setStatsPeriod —
 *     the STATISTICS modal (the header's chart button; the TUI Ctrl+G
 *     dialog's web counterpart) over GET /stats: the «Проект» tab (the
 *     per-day funnel table + the created/completed SVG sparklines + the
 *     14/30-day window toggle refetching ?days=) and the «Токены» tab
 *     (the per-day/per-model usage table + the frozen-cost average
 *     session cost by agent); a re-open refetches, a failed fetch
 *     degrades into an error toast;
 *
 * Hardening (the interaction-defect pass):
 *
 *   - in-flight guard — every control op claims a per-op+task key for
 *     the duration of its request (opClaim/opRelease); a second click
 *     or submit arriving while the request is in flight is swallowed,
 *     so a double click never sends a duplicate POST/PATCH;
 *   - confirm focus trap — opening the dialog focuses its first button
 *     and remembers the initiating element, Tab/Shift+Tab cycle within
 *     the dialog (trapConfirmFocus), closing restores the focus;
 *   - loadTasks sequence guard — a slow GET /tasks response whose list
 *     was mutated mid-flight by a WS event or a REST summary, or that
 *     was superseded by a newer loadTasks, is discarded instead of
 *     clobbering the fresher state (taskRev / loadReq).
 *   boot() / connect() — browser-only wiring (WebSocket + reconnect +
 *     form handlers), gated on `window.__DR_NO_AUTOBOOT__` so a JS
 *     engine that merely require()s the file gets no side effects;
 *   module.exports / window.DRWebUI — the testable surface.
 */

(function () {
  "use strict";

  // -- the merge screen (M3) ----------------------------------------------------
  /* The merge screen lives in merge.js (a sibling module): in the
   * browser it is loaded as window.DRMerge (the boot shim of index.html
   * loads it BEFORE app.js, with async=false preserving the order), in
   * the headless node harness it comes in through the CommonJS require.
   * app.js only hosts the seams: the state slice, the `merge_state` /
   * `merge_progress` frame cases of the reducer, the confirm-gate kinds
   * and the exports. */
  var mergeMod = (function () {
    try {
      if (typeof require === "function") { return require("./merge.js"); }
    } catch (e) { /* not a CommonJS loader — fall through to the window */ }
    return typeof window !== "undefined" ? window.DRMerge : null;
  })();

  // -- the settings screen (S4) ----------------------------------------------------
  /* The settings screen lives in settings.js (a sibling module, the
   * same discipline as merge.js): window.DRSettings in the browser (the
   * boot shim loads it BEFORE app.js), require("./settings.js") in the
   * headless harness. app.js hosts the seams: the state slice, the
   * settings_changed / goals_changed / principles_changed frame cases
   * of the reducer, the routing helper and the exports. */
  var settingsMod = (function () {
    try {
      if (typeof require === "function") { return require("./settings.js"); }
    } catch (e) { /* not a CommonJS loader — fall through to the window */ }
    return typeof window !== "undefined" ? window.DRSettings : null;
  })();

  // -- helpers -----------------------------------------------------------------

  function kindLabel(kind) {
    if (kind === "tool_call") { return "tool call"; }
    return kind || "assistant";
  }

  var TRANSCRIPT_KIND = {
    /* extractActivity role → the block kind the timeline renders. An
     * unknown role falls back to "assistant" (headless plain text) —
     * forward compatible with server-side feed additions. */
    user: "user",
    reasoning: "reasoning",
    assistant: "assistant",
    "tool-call": "tool_call",
    system: "system",
  };

  /* Collapsible timeline blocks (thinking / tool calling): collapsed by
   * default, the head click toggles. blockOpen remembers the toggle by
   * block id across renderTimeline rebuilds (the DOM is recreated, the
   * ids are not); live block_new/begin/append/... updates reuse the same
   * handle, so a toggle survives streaming content untouched. */
  var COLLAPSIBLE_KIND = { reasoning: true, tool_call: true };
  var blockOpen = {};

  function isCollapsible(block) {
    return !!COLLAPSIBLE_KIND[block.kind || ""];
  }

  function blockClass(block) {
    var cls = "block " + (block.kind || "assistant");
    if (block.begun) { cls += " begun"; }
    if (block.finished) { cls += " finished"; }
    if (block.thinking) { cls += " thinking"; }
    if (isCollapsible(block)) {
      cls += " collapsible " + (blockOpen[block.id] ? "open" : "collapsed");
    }
    return cls;
  }

  var PREVIEW_MAX = 90;

  function blockPreview(block) {
    /* The collapsed-state preview between the block name and the
     * timestamp: the first non-empty line of the text (the thinking
     * opening or the tool command), clipped. */
    var line = (block.text || "").replace(/^[ \t\r\n]+/, "").split("\n")[0];
    if (line.length > PREVIEW_MAX) { line = line.slice(0, PREVIEW_MAX - 1) + "…"; }
    return line;
  }

  function syncPreview(block, node) {
    /* The preview text lives in the DOM only while the block is
     * COLLAPSED: an open block shows the full text in its body, and
     * the head row stays visible in both states — a filled preview
     * node would render the same content twice. Called on every
     * open/collapsed restamp (creation, head click, paint,
     * setText, renderTimeline). */
    if (node) {
      node.textContent = blockOpen[block.id] ? "" : blockPreview(block);
    }
  }

  // -- state (frame reducer) ---------------------------------------------------

  function createState(dom) {
    var state = {
      dom: dom,
      task: null,
      epoch: null,
      blocks: [],
      byId: {},
      // -- image attachments (the TUI staged-chips parity) --
      // createStaged: the create form's staged images (ride POST /tasks
      // inline — fresh creation only); chatStaged: the chat input's
      // staged images (uploaded before the next send, references only).
      createStaged: [],
      chatStaged: [],
      // -- W2 task panel --
      tasks: [],
      tasksById: {},
      selected: null,
      // -- W2 task-list filters (search substring + status/kind params) --
      filters: { text: "", status: "", kind: "" },
      // -- task-search dialog (the magnifier button's modal) --
      // hits: the server hits of the active text query (null = the
      // no-text fallback mode — the client-side status/kind filter);
      // shown: the display cursor (30-row pages over the fetched hits);
      // req: the superseded-response guard; timer: the debounce timer.
      taskSearch: freshTaskSearch(false),
      // -- confirm dialog (destructive lifecycle ops) --
      confirm: null,
      // -- hardening: in-flight op claims + task-list revision --
      inflight: {},
      taskRev: 0,
      // -- todo panel (the selected task's checklist, read-only) --
      todosTask: null,
      todos: [],
      todosReq: 0,
      // -- deps column (the right placeholder column next to the
      // timeline; the dependency editor itself moved into the task
      // header strip) --
      // depsHidden: the SESSION-scoped toggle of the header's
      // #deps-toggle button — never persisted to the settings, a fresh
      // page starts with the column revealed.
      depsHidden: false,
      // -- sidebar «Goals» section (the read-only goal display tree) --
      goals: [],
      // -- sidebar «Principles» section (the read-only registry listing) --
      principles: [],
      // -- sidebar category collapse (SESSION-scoped, like depsHidden) --
      // catsCollapsed: per-category-key map (the task status categories
      // plus the «goals» / «principles» section keys) → collapsed bool.
      // Never persisted to the settings — a fresh page expands everything.
      catsCollapsed: {},
      // -- status bar (the bottom row of setting indicators) --
      // statusbar: the GET /statusbar payload (the boot seed) or the
      // statusbar object riding a settings_changed WS frame; null =
      // nothing rendered yet (the bar stays empty).
      statusbar: null,
      // -- task header (the selected task's summary strip) --
      // header: the GET /tasks/{id}/header payload of headerTask (or a
      // same-shaped fallback built from the sidebar summary while the
      // fetch is in flight); headerReq discards superseded responses.
      headerTask: null,
      header: null,
      headerReq: 0,
      // -- pending clarification (the interactive answer block) --
      // clarify: the pending package of clarifyTask (the structured
      // {questions: [...]} payload of the /header read, live-patched by
      // the `clarification` WS frame); clarifyPicks: the per-question
      // manual answers (option text / typed override), clarifyMulti:
      // the per-question selected combined-option indices of the
      // multiple-choice toggles — the webui mirror of the TUI's
      // _clarification_picks / _clarification_multi click bookkeeping.
      clarifyTask: null,
      clarify: null,
      clarifyPicks: {},
      clarifyMulti: {},
      // -- context modal (one modal, one tab per agent of the task) --
      ctxModal: { open: false, task: null, data: null, tab: null, req: 0 },
      // -- statistics modal (the header's chart button; the TUI Ctrl+G
      // dialog): tab "project"|"tokens", period 14|30 (the window of
      // the project tab), data the GET /stats payload (null = fetch in
      // flight), req the request ordinal discarding stale responses.
      statsModal: { open: false, tab: "project", period: 14, data: null, req: 0 },
      // -- goal picker (the header's assign/change-goal dialog) --
      goalPicker: { open: false, task: null },
      // -- dependency picker (the header's add-dependency dialog, the
      // goal-picker pattern) --
      depPicker: { open: false, task: null },
      // -- task-condition editor (the header's Edit dialog, the TUI
      // Ctrl+E analog; hold/draft only — the toolbarPlan gate) --
      // taskEdit: { open, task, text } while the #task-edit-modal is
      // up (text = the seeded ORIGINAL condition).
      taskEdit: { open: false, task: null, text: "" },
      // -- principles window (the sidebar's «→ all principles…» modal;
      // the registry + editing state live in state.settings) --
      prinModal: { open: false },
      // -- goals window (the sidebar's Goals section modal; the
      // registry + editing state live in state.settings) --
      goalsModal: { open: false },
      // -- main timeline (the selected task's history view) --
      // viewTask: the task whose history #timeline shows (null = the
      // default current-run view). transcript: the persistent dev
      // transcript of viewTask, fetched over GET /tasks/{id}/messages
      // (extractActivity-shaped entries); live WS frames of viewTask
      // append below it.
      viewTask: null,
      transcript: [],
      transcriptReq: 0,
      // -- the create-task panel (the MAIN area overlay) --
      // The routing key is state.view ("run" | "merge" | "settings" |
      // "create"), shared with the merge/settings screens — opening
      // one collapses the others. createDeps: the dependency ids
      // picked BEFORE the POST /tasks (the form's local selection,
      // sent as the `depends_on` field and cleared on success/open).
      // createGoalId: the goal binding picked before the POST (the
      // TUI Ctrl+L parity — fresh creation only), sent as `goal_id`
      // and cleared on success/open.
      view: "run",
      createDeps: [],
      createGoalId: "",
    };
    if (mergeMod) { mergeMod.initMergeState(state); }
    if (settingsMod) { settingsMod.initSettingsState(state); }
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
    if (state.viewTask !== null) {
      // The VIEWED task's run switched generation: the streamed blocks
      // are gone — rebuild the timeline on the transcript base and
      // refresh it (the fresh transcript covers every node persisted
      // so far; the new generation's frames append below).
      state.dom.renderTimeline(state);
      loadViewedTranscript(state);
    }
    return state;
  }

  function mutate(state, frame, fn, withText) {
    if (!frame.block) { return state; }
    var block = state.byId[frame.block];
    if (!block) {
      // A block this view never saw a block_new for (a selection or a
      // reconnect landed mid-node): synthesize it from the frame. The
      // transcript base below covers every persisted node; the deltas
      // rebuild the in-flight node's tail from where the view joined.
      block = {
        id: frame.block,
        kind: frame.kind || "assistant",
        at: null,
        text: "",
        begun: false,
        finished: false,
        thinking: false,
      };
      state.blocks.push(block);
      state.byId[block.id] = block;
      state.dom.addBlock(block);
    }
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
    if (ev === "view_reset") {
      // A run generation switch of a task whose history view is NOT
      // open must not wipe the open view (each run start / compaction
      // view switch broadcasts one).
      if (state.viewTask !== null && frame.task !== state.viewTask) {
        return state;
      }
      return viewReset(state, frame);
    }
    if (ev === "notify") { state.dom.toast(frame); return state; }
    if (ev === "model_status") { state.dom.setModelStatus(frame); return state; }
    if (ev === "task_status" || ev === "task_created" || ev === "task_removed") {
      return taskEvent(state, frame);
    }
    // The merge screen's live feed: one merge_state frame per successful
    // merge mutation (the FRESH snapshot). Like notify/task events it is
    // NOT addressed to the block view — handled before the epoch logic.
    if (ev === "merge_state" && mergeMod) {
      return mergeMod.applyMergeFrame(state, frame);
    }
    // The long merge ops' stage stream (prepare / checks): one
    // merge_progress frame per stage boundary feeds the live per-stage
    // panel — same non-block addressing as merge_state.
    if (ev === "merge_progress" && mergeMod) {
      return mergeMod.applyMergeProgressFrame(state, frame);
    }
    // The settings screen's live feed (S4): settings_changed carries the
    // fresh masked settings (+ the models projection after a PUT),
    // goals_changed / principles_changed the fresh registries. Like the
    // merge/task events they are NOT addressed to the block view —
    // handled before the epoch logic. The status-bar projection rides
    // the same frame (the server attaches it to every settings
    // broadcast): patch + re-render even without the settings module —
    // the bar is part of the run view, not of the settings screen.
    if (ev === "settings_changed") {
      if (frame.statusbar) {
        state.statusbar = frame.statusbar;
        state.dom.renderStatusbar(state);
      }
      if (settingsMod) { return settingsMod.applySettingsFrame(state, frame); }
      return state;
    }
    // The provider catalog + chains live feed: a PUT (this or another
    // web client) carries the fresh projection — the same untouched-
    // draft discipline as settings_changed above.
    if ((ev === "providers_changed" || ev === "chains_changed") && settingsMod) {
      return settingsMod.applySettingsFrame(state, frame);
    }
    if (ev === "goals_changed") {
      // The sidebar's «Goals» section first: the frame carries the
      // fresh display tree — patch the read-only tree in place (no
      // refetch). Then let the settings screen (if its module loaded)
      // patch its own editable copy — the reducer case it owns.
      if (frame.goals) {
        state.goals = frame.goals;
        state.dom.renderGoals(state);
      }
      if (settingsMod) { return settingsMod.applyGoalsFrame(state, frame); }
      return state;
    }
    if (ev === "principles_changed") {
      // The sidebar's «Principles» section first: the frame carries
      // the fresh listing — patch the read-only rows in place (no
      // refetch). Then let the settings screen (if its module loaded)
      // patch its own editable copy — the reducer case it owns.
      if (frame.principles) {
        state.principles = frame.principles;
        state.dom.renderPrinciples(state);
      }
      if (settingsMod) { return settingsMod.applyPrinciplesFrame(state, frame); }
      return state;
    }
    // The pending clarification's live feed: the frame carries the
    // structured package of the task that just asked (the same payload
    // the /header read serves). Like the task events it is NOT
    // addressed to the block view — handled before the epoch logic;
    // the answering transition is an ordinary task_status frame whose
    // header refetch carries `clarification: null` (the block hides).
    if (ev === "clarification") {
      if (frame.task && frame.task === state.selected && frame.clarification) {
        state.clarifyTask = frame.task;
        state.clarify = frame.clarification;
        state.clarifyPicks = {};
        state.clarifyMulti = {};
        state.dom.renderClarify(state);
      }
      return state;
    }
    // Block lifecycle frames are addressed task/epoch/block: frames of a
    // superseded generation (a view_reset the client has not yet seen) are
    // dropped. The FIRST block frame of a connection adopts its view — the
    // server's replay arrives before anything else.
    // While a task's history view is open, frames of any OTHER task are
    // dropped too: the hub broadcasts every task's run to every client,
    // the viewed timeline renders only the selected task's stream.
    if (state.viewTask !== null && frame.task !== state.viewTask) {
      return state;
    }
    if (state.epoch === null) {
      state.epoch = frame.epoch;
      state.task = frame.task !== undefined ? frame.task : state.task;
    } else if (frame.epoch !== state.epoch) {
      return state;
    }
    switch (ev) {
      case "block_new":
        var fresh = blockNew(state, frame);
        maybeRefreshTodos(state, frame);
        return fresh;
      case "block_begin":
        return mutate(state, frame, function (b) { b.begun = true; });
      case "block_append":
        return mutate(state, frame, function (b) { b.text += frame.text || ""; }, true);
      case "block_content":
        return mutate(state, frame, function (b) { b.text = frame.text || ""; }, true);
      case "block_thinking":
        return mutate(state, frame, function (b) { b.thinking = !!frame.on; });
      case "block_finish":
        var finished = mutate(state, frame, function (b) { b.finished = true; });
        maybeRefreshTodos(state, frame);
        return finished;
      default:
        return state; // unknown event — ignored, forward-compatible
    }
  }

  // -- confirm dialog (destructive lifecycle ops) ---------------------------------

  /* Cancel and mark-done ABORT the task's active run on the server
   * (server/web.py cancel/done handlers) — irreversible from the
   * client's point of view, so both go through a modal confirm before
   * any REST call is made. The gate is pure client-side state:
   *
   *   askConfirm(state, kind, taskId)  — opens the dialog, sends NOTHING;
   *   confirmResolve(state, rest, ok)  — closes it; only ok=true issues
   *                                      the deferred POST (cancelTask /
   *                                      markDone below).
   *
   * hold/resume and input are reversible and skip the dialog. This is
   * NOT the pipeline approval flow (human-in-the-loop tool approve) —
   * just a client-side confirm over already-available REST actions. */

  function confirmText(kind, taskId, state) {
    var t = state.tasksById[taskId];
    var label = "#" + taskId + (t && t.title ? " (" + t.title + ")" : "");
    if (kind === "cancel") {
      return "Cancel task " + label + "? This aborts its active run";
    }
    if (kind === "delete") {
      // The Ctrl+Delete analog: the removal is from the list AND from
      // disk (.drcode/tasks/<id>.json) — nothing reconstructs it.
      return "Delete task " + label + "? It is removed from the list and disk";
    }
    if (kind === "merge-commit" || kind === "merge-abort" || kind === "merge-ff") {
      // The merge screen's irreversible mains — the branch/base names
      // come from the screen's snapshot when it is loaded.
      var snap = state.merge && state.merge.snap;
      var branch = (snap && snap.branch) || "the task branch";
      var base = (snap && snap.base_branch) || "the base branch";
      if (kind === "merge-commit") {
        return "Commit the resolved merge of task " + label + " on " + branch +
          "? The merge into " + base + " stays a fast-forward for you";
      }
      if (kind === "merge-abort") {
        return "Abort the merge of task " + label + "? " + branch +
          " rolls back to the pre-merge state";
      }
      return "Fast-forward " + base + " to " + branch + " in the main checkout?";
    }
    return "Mark task " + label + " done? Its active run will be aborted";
  }

  function askConfirm(state, kind, taskId) {
    state.confirm = { kind: kind, task: taskId };
    state.dom.confirmShow({ text: confirmText(kind, taskId, state) });
    return state.confirm;
  }

  function confirmResolve(state, rest, ok) {
    var pending = state.confirm;
    state.dom.confirmHide();
    state.confirm = null;
    if (!pending || !ok) { return Promise.resolve(null); } // dismissed — no request
    if (pending.kind === "cancel") { return cancelTask(state, rest, pending.task); }
    if (pending.kind === "done") { return markDone(state, rest, pending.task); }
    if (pending.kind === "delete") { return deleteTask(state, rest, pending.task); }
    // The merge screen's irreversible mains, dispatched back into the
    // merge module (only an explicit confirm reaches the POST).
    if (mergeMod) {
      if (pending.kind === "merge-commit") {
        return mergeMod.commitMerge(state, rest, pending.task);
      }
      if (pending.kind === "merge-abort") {
        return mergeMod.abortMerge(state, rest, pending.task);
      }
      if (pending.kind === "merge-ff") {
        return mergeMod.ffMerge(state, rest, pending.task);
      }
    }
    return Promise.resolve(null);
  }

  // -- task panel (wave W2): state ops ------------------------------------------

  function openMergeVia(mod, state, rest, taskId) {
    /* The routing seam to the merge screen (merge.js): a no-op when the
     * module did not load (the run stream keeps working without it).
     * Opening re-renders the settings screen too — both are overlays
     * driven by state.view, the loser must collapse. */
    var p = mod && mod.openMerge ? mod.openMerge(state, rest, taskId) : Promise.resolve(null);
    renderOverlays(state);
    return p;
  }

  function openMergeListVia(mod, state, rest) {
    /* The routing seam to the unmerged-branches list (merge.js): the
     * candidate sweep decides the route — one candidate opens its merge
     * screen directly, several open the list, none toasts. The overlay
     * re-render collapses the losers (settings/create) like every
     * open. */
    var p = mod && mod.openMergeList
      ? mod.openMergeList(state, rest)
      : Promise.resolve(null);
    renderOverlays(state);
    return p;
  }

  function openSettingsVia(mod, state, rest) {
    /* The routing seam to the settings screen (settings.js): a no-op
     * when the module did not load. */
    if (mod && mod.openSettings) { return mod.openSettings(state, rest); }
    return Promise.resolve(null);
  }

  // -- the create-task panel (the MAIN area) --------------------------------------

  /* The sidebar's "+ new task" button opens an in-main overlay over
   * the timeline (pinned to #main-col — NOT the fixed modal family of
   * merge/settings; state.view = "create" collapses the others through
   * their renderers). Submitting the form closes the panel and SELECTS
   * the created task, so the same main area turns into that task's run
   * view (history + live stream + the bottom input row). Clicking a
   * task in the sidebar while the panel is open also collapses it. */

  function renderOverlays(state) {
    /* Re-render every overlay from the shared state.view key: the
     * winners show, the losers collapse. */
    if (state.dom.renderMerge) { state.dom.renderMerge(state); }
    if (state.dom.renderMergeCandidates) { state.dom.renderMergeCandidates(state); }
    if (state.dom.renderSettings) { state.dom.renderSettings(state); }
    state.dom.renderCreate(state);
    return state;
  }

  function openCreate(state, preset) {
    // Every open starts the dependency selection and the goal binding
    // from scratch: the panel is a fresh task, not a resumable draft —
    // UNLESS the caller presets a goal (the goals window's editor
    // «new task» button, the TUI GoalScreen's R/T parity): the edited
    // goal rides in as the binding and kind=research is preselected.
    // The «Цель: … Задание:» stub TEXT is deliberately NOT pre-filled
    // (the TUI's R pre-loads the chat input; the web form stays empty —
    // the user writes the task text themselves).
    state.createDeps = [];
    state.createGoalId = (preset && preset.goalId) || "";
    // The staged attachments are the fresh task's too: every open starts
    // from an empty bucket (the TUI's form-scoped staging).
    clearStagedAttachments(state, "create");
    state.view = "create";
    renderOverlays(state);
    if (preset && preset.kind) {
      var kindEl = document.getElementById("task-kind");
      if (kindEl) { kindEl.value = preset.kind; }
    }
    return state;
  }

  function closeCreate(state) {
    state.view = "run";
    return renderOverlays(state);
  }

  // -- image attachments (the TUI staged-chips parity) -----------------------------
  //
  // The FR #407e1959 staging contract over the web client: images staged
  // under the two editors (the create form and the chat input) ride the
  // NEXT message of their surface — the creation form's set goes out
  // INLINE on POST /tasks (the TUI's fresh-creation-only rule), the chat
  // input's set is uploaded through POST /tasks/{id}/attachments and its
  // references ride the next POST /tasks/{id}/input. The limits mirror
  // the TUI's stage_attachment (5 MB per image, 6 per message) so a
  // violation is refused at staging time with a toast — never a failed
  // submit.

  var ATTACH_MAX_BYTES = 5 * 1024 * 1024;
  var ATTACH_MAX_IMAGES = 6;
  var ATTACH_MEDIA = {
    png: "image/png",
    jpg: "image/jpeg",
    jpeg: "image/jpeg",
    webp: "image/webp",
    gif: "image/gif"
  };

  function attachMediaTypeOf(name) {
    /* The media type by filename extension (the same extension table the
       server's _attachment_media_type falls back to). */
    var m = /\.([a-z0-9]+)$/i.exec(name || "");
    return m ? (ATTACH_MEDIA[m[1].toLowerCase()] || null) : null;
  }

  function attachSizeLabel(n) {
    if (n >= 1048576) { return (Math.round((n / 1048576) * 10) / 10) + " MB"; }
    if (n >= 1024) { return Math.round(n / 1024) + " KB"; }
    return n + " B";
  }

  function stagedBucket(state, bucket) {
    return bucket === "chat" ? state.chatStaged : state.createStaged;
  }

  function stageAttachment(state, bucket, entry) {
    /* Validate + stage one image for `bucket` ("create" | "chat"). A
       "file" entry carries {name, size, file?, data_base64?} (the picker /
       drop / paste source), a "path" entry a project image path (the
       server loads the file itself — the TUI AttachPathScreen parity).
       A violation is a toast, never an exception (the TUI's stage-time
       refusal: the composed text stays untouched); returns whether the
       entry was staged. */
    var list = stagedBucket(state, bucket);
    var name, media, key, i;
    if (entry && entry.kind === "path") {
      name = String(entry.path || "").trim();
      media = attachMediaTypeOf(name);
      if (!name || !media) {
        state.dom.toast({
          severity: "error",
          title: "attach file",
          message: "not a supported image path: " + (name || "?"),
        });
        return false;
      }
      key = "path:" + name;
      entry = { kind: "path", path: name, name: name, media_type: media };
    } else {
      name = (entry && (entry.name || (entry.file && entry.file.name))) || "image";
      media = (entry && entry.media_type) || attachMediaTypeOf(name);
      if (!media) {
        state.dom.toast({
          severity: "error",
          title: "attach file",
          message: name + ": unsupported image type — png/jpg/webp/gif only",
        });
        return false;
      }
      var size = entry && entry.size != null ? entry.size : (entry && entry.file ? entry.file.size : 0);
      if (size > ATTACH_MAX_BYTES) {
        state.dom.toast({
          severity: "error",
          title: "attach file",
          message: name + " is too large (" + attachSizeLabel(size) + ") — the limit is 5 MB",
        });
        return false;
      }
      key = "file:" + name + ":" + size;
      entry = {
        kind: "file",
        name: name,
        size: size,
        media_type: media,
        file: (entry && entry.file) || null,
        data_base64: (entry && entry.data_base64) || null,
      };
    }
    for (i = 0; i < list.length; i++) {
      if (list[i].key === key) {
        state.dom.toast({
          severity: "warning",
          title: "attach file",
          message: "already staged: " + name,
        });
        return false;
      }
    }
    if (list.length >= ATTACH_MAX_IMAGES) {
      state.dom.toast({
        severity: "error",
        title: "attach file",
        message: "at most " + ATTACH_MAX_IMAGES + " images per message",
      });
      return false;
    }
    entry.key = key;
    list.push(entry);
    renderAttachChips(state);
    return true;
  }

  function removeStagedAttachment(state, bucket, idx) {
    /* A chip click un-stages (the TUI's chip-removal parity). */
    var list = stagedBucket(state, bucket);
    if (idx >= 0 && idx < list.length) {
      list.splice(idx, 1);
      renderAttachChips(state);
    }
    return state;
  }

  function clearStagedAttachments(state, bucket) {
    /* The bucket resets when its surface resets (the create panel is a
       fresh task on every open; the chat bucket follows the selection). */
    if (bucket === "chat") { state.chatStaged = []; } else { state.createStaged = []; }
    return renderAttachChips(state);
  }

  function renderAttachChips(state) {
    /* The staged chips under the two editors: one chip per entry, a
       click un-stages (the .action op the delegated handlers walk). The
       chat bucket's strip hides entirely while empty (the create form's
       strip keeps its hint row). */
    [["create", "task-create-chips"], ["chat", "task-input-chips"]].forEach(
      function (pair) {
        var box = document.getElementById(pair[1]);
        if (!box) { return; }
        var kids = box.children;
        var k;
        for (k = kids.length - 1; k >= 0; k--) { box.removeChild(kids[k]); }
        var list = stagedBucket(state, pair[0]);
        if (pair[0] === "chat" && "hidden" in box) { box.hidden = !list.length; }
        list.forEach(function (entry, idx) {
          var chip = document.createElement("span");
          chip.className = "attach-chip";
          chip.title = "click to remove " + entry.name;
          chip.action = { op: "attach-remove", bucket: pair[0], idx: idx };
          chip.textContent = entry.name + " · " + (
            entry.kind === "path" ? "path" : attachSizeLabel(entry.size || 0)
          );
          box.appendChild(chip);
        });
      }
    );
    return state;
  }

  function fileToBase64(file) {
    /* The FileReader seam: a picked/dropped/pasted File becomes the
       data-URL-stripped base64 the JSON upload body carries. */
    return new Promise(function (resolve, reject) {
      var r = new FileReader();
      r.onload = function () {
        resolve(String(r.result).replace(/^[^,]*,/, ""));
      };
      r.onerror = function () {
        reject(new Error("cannot read " + (file && file.name)));
      };
      r.readAsDataURL(file);
    });
  }

  function resolveStagedB64(staged) {
    /* Fill in the data_base64 of the file entries that still carry a
       live File (the harness presets data_base64 and skips FileReader). */
    return Promise.all(staged.map(function (e) {
      if (e.kind === "file" && !e.data_base64 && e.file) {
        return fileToBase64(e.file).then(function (b64) {
          e.data_base64 = b64;
          return e;
        });
      }
      return e;
    }));
  }

  function stagedCreateFields(staged) {
    /* The creation form's staged set as POST /tasks payload fields: files
       ride `attachments` (base64), project paths ride `attachment_paths`
       (the server loads them — it owns the filesystem the TUI reads). */
    var files = [];
    var paths = [];
    staged.forEach(function (e) {
      if (e.kind === "path") {
        paths.push(e.path);
      } else {
        files.push({
          filename: e.name,
          media_type: e.media_type,
          data_base64: e.data_base64,
        });
      }
    });
    var fields = {};
    if (files.length) { fields.attachments = files; }
    if (paths.length) { fields.attachment_paths = paths; }
    return fields;
  }

  async function stagedUploadRefs(state, rest, taskId, staged) {
    /* The chat flow's upload leg (the TUI's save_staged-before-send
       order): every staged entry goes through POST /tasks/{id}/attachments
       (base64 JSON — the same transport as every other call; files and
       paths may take one request each) and the returned references ride
       the next POST /tasks/{id}/input. */
    var files = [];
    var paths = [];
    var refs = [];
    staged.forEach(function (e) {
      if (e.kind === "path") {
        paths.push(e.path);
      } else {
        files.push({
          filename: e.name,
          media_type: e.media_type,
          data_base64: e.data_base64,
        });
      }
    });
    if (files.length) {
      var payload = await rest("POST", "/tasks/" + taskId + "/attachments", {
        files: files,
      });
      refs = refs.concat((payload && payload.attachments) || []);
    }
    if (paths.length) {
      var payload2 = await rest("POST", "/tasks/" + taskId + "/attachments", {
        paths: paths,
      });
      refs = refs.concat((payload2 && payload2.attachments) || []);
    }
    return refs;
  }

  /* The list state lives in the SAME reducer state as the stream: two
   * feeds (WS task events, REST summaries) converge on mergeTask and the
   * adapter's renderTasks is the only renderer. */

  function emptyTaskSummary(id) {
    /* The shape a WS `task_created` frame can build without a refetch —
     * every field the panel renders, defaulted like the server's
     * task_summary. */
    return {
      id: id,
      title: "",
      kind: "feature",
      status: "queued",
      hold: false,
      verification: null,
      unfinished: false,
      needs_human: false,
      cancelled: false,
      review_pending: false,
      github_issue: null,
      goal_id: null,
      depends_on: [],
      blocking_dependencies: [],
      queue_seq: 0,
      queue_head: false,
      created_at: null,
      updated_at: null,
      pending_input_count: 0,
      has_clarification: false,
      unmerged: null,
    };
  }

  function mergeTask(state, summary) {
    /* Insert-or-replace by id, keeping the list order (server creation
     * order; new tasks append). The `unmerged` flag is the list
     * refetch's batched git probe — the mutation summaries do not
     * carry it (null), so a replacing summary keeps the last known
     * value until the next GET /tasks refreshes it. */
    if (!summary || !summary.id) { return state; }
    bumpTaskRev(state);
    var existing = state.tasksById[summary.id];
    if (existing) {
      if (summary.unmerged == null && existing.unmerged != null) {
        summary.unmerged = existing.unmerged;
      }
      state.tasks[state.tasks.indexOf(existing)] = summary;
    } else {
      state.tasks.push(summary);
    }
    state.tasksById[summary.id] = summary;
    state.dom.renderTasks(state);
    return state;
  }

  function removeTaskLocally(state, taskId) {
    /* The shared removal half of the task_removed WS frame and the
     * DELETE op: drop the row from the loaded list and clear every
     * selected/viewed reference to it. Idempotent (an unknown id is a
     * no-op) — the WS frame may arrive on top of an already-merged
     * local removal. */
    var gone = state.tasksById[taskId];
    if (gone) {
      state.tasks.splice(state.tasks.indexOf(gone), 1);
      delete state.tasksById[taskId];
      if (state.selected === taskId) { state.selected = null; }
      if (state.todosTask === taskId) { clearTodos(state, taskId); }
      if (state.headerTask === taskId) { clearHeader(state, taskId); }
    }
    return state;
  }

  function taskEvent(state, frame) {
    /* The WS task-lifecycle events: the panel advances without any
     * refetch (the server broadcasts the transitions its
     * schedule_advance produced). Still feeds the header ticker.
     * Every frame bumps the list revision — the server state has moved,
     * any loadTasks snapshot that left before this frame is stale. */
    bumpTaskRev(state);
    if (frame.event === "task_created") {
      if (!state.tasksById[frame.task]) {
        var summary = emptyTaskSummary(frame.task);
        summary.title = frame.title || "";
        summary.kind = frame.kind || "feature";
        mergeTask(state, summary);
      }
    } else if (frame.event === "task_status") {
      var task = state.tasksById[frame.task];
      var before = task ? task.status : null;
      if (task) {
        task.status = frame.status || task.status;
        task.hold = task.status === "hold";
      }
      // The viewed task changed state: rebuild its timeline on a fresh
      // transcript (a run started or settled — the transcript now
      // covers nodes the live view showed as blocks). The transition
      // check falls back to the frame's `old` when the task is not in
      // the loaded list yet.
      var prevStatus = task ? before : frame.old;
      if (
        state.viewTask === frame.task &&
        frame.status &&
        frame.status !== prevStatus
      ) {
        reloadTimeline(state);
      }
    } else if (frame.event === "task_removed") {
      removeTaskLocally(state, frame.task);
      if (state.viewTask === frame.task) {
        // The viewed task is gone: back to the default current-run
        // view (empty until the next frame adopts it).
        state.viewTask = null;
        state.transcript = [];
        state.transcriptReq = (state.transcriptReq || 0) + 1;
        resetView(state, null, null);
      }
    }
    state.dom.ticker(frame);
    state.dom.renderTasks(state);
    maybeRefreshTodos(state, frame);
    maybeRefreshHeader(state, frame);
    return state;
  }

  // -- task-list filters (server text search + server param filters) ----------

  /* Over the EXISTING GET /tasks?status=&kind= surface (web.py
   * list_tasks) plus the NEW GET /tasks/search?q= surface (web.py
   * search_task_archive, the task_search engine behind the TUI Ctrl-F
   * dialog):
   *
   *   - the search box issues a SERVER full-text search: debounced
   *     GET /tasks/search?q= (&status=&kind= when the selects hold a
   *     value) — matching covers title, user prompts, edited files and
   *     the agent's final summary, far beyond the loaded sidebar list;
   *     it is the DIALOG's private dimension: the sidebar behind the
   *     dialog never applies the text query (visibleTasks vs the
   *     dialog's server hits);
   *   - an EMPTY text box keeps the pre-server behavior: the dialog
   *     shows the loaded list under the client-side status/kind filter
   *     (searchHits) — the status select alone must not demand a query;
   *   - the status/kind selects re-issue GET /tasks with the query
   *     params (tasksPath) for the SIDEBAR and re-run the server search
   *     for the DIALOG's results when a text query is active;
   *   - the loaded list still patches from the live WS feed (a
   *     matching task updates in place, a non-matching one hides);
   *   - an empty result renders an explicit empty-state row (a plain
   *     empty backlog stays silent, as before);
   *   - one reset (the dialog close, clearTaskFilters) drops all three
   *     at once, cancels the pending debounced search and refetches the
   *     unfiltered list.
   */

  function filtersActive(state) {
    var f = state.filters;
    return !!(f.text || f.status || f.kind);
  }

  function sidebarFiltersActive(state) {
    /* The SIDEBAR's own filter dimensions: the server-side status/kind
     * params only — the search dialog's text query never narrows the
     * sidebar (typing in the dialog must not filter the task list
     * behind it; the sidebar has no text control of its own). */
    var f = state.filters;
    return !!(f.status || f.kind);
  }

  function taskMatchesFilters(f, t) {
    /* One task against a filter object ({text, status, kind}) — the
     * caller picks which dimensions to include. */
    if (f.status && (t.status || "") !== f.status) { return false; }
    if (f.kind && (t.kind || "") !== f.kind) { return false; }
    var q = (f.text || "").toLowerCase();
    if (q) {
      // The haystack mirrors the TUI Ctrl-F dialog: #id, the title AND
      // the first-prompt snippet (the server's task_summary snippet —
      // a task whose brief mentions the needle but whose title does
      // not is still a hit).
      var hay = ("#" + t.id + " " + (t.title || "") + " " +
        (t.first_prompt || "")).toLowerCase();
      if (hay.indexOf(q) < 0) { return false; }
    }
    return true;
  }

  function visibleTasks(state) {
    /* The SIDEBAR view: the status/kind dimensions only — the search
     * dialog's text query is its own private dimension (searchHits). */
    if (!sidebarFiltersActive(state)) { return state.tasks; }
    return state.tasks.filter(function (t) { return taskMatchesFilters(state.filters, t); });
  }

  function searchHits(state) {
    /* The NO-TEXT fallback of the search dialog's results: the loaded
     * list under the status/kind dimensions (a text query active means
     * the SERVER hits render instead — see runTaskSearch). */
    if (!filtersActive(state)) { return state.tasks; }
    return state.tasks.filter(function (t) { return taskMatchesFilters(state.filters, t); });
  }

  function tasksPath(state) {
    /* GET /tasks with the active status/kind filters as query params
     * (the text filter NEVER travels — it is purely client-side). */
    var f = state.filters;
    var params = [];
    if (f.status) { params.push("status=" + encodeURIComponent(f.status)); }
    if (f.kind) { params.push("kind=" + encodeURIComponent(f.kind)); }
    return params.length ? "/tasks?" + params.join("&") : "/tasks";
  }

  function setTaskFilter(state, rest, patch) {
    /* Merge the patch into the filter state; a status/kind change
     * re-fetches the sidebar list with the new query params AND re-runs
     * the dialog's server search (the params ride the /tasks/search
     * query too), a text change re-renders ONLY the dialog's results
     * and schedules the debounced server search: the text is the
     * dialog's private dimension — visibleTasks ignores it, so the
     * sidebar's visible set cannot change and the full rebuild per
     * keystroke would make it flash and drop its scroll position
     * behind the open modal. */
    var f = state.filters;
    var serverChanged =
      (patch.status !== undefined && patch.status !== f.status) ||
      (patch.kind !== undefined && patch.kind !== f.kind);
    if (patch.text !== undefined) { f.text = patch.text; }
    if (patch.status !== undefined) { f.status = patch.status; }
    if (patch.kind !== undefined) { f.kind = patch.kind; }
    if (serverChanged) {
      state.dom.renderTasks(state);
      if (rest) { loadTasks(state, rest); }
      if (state.taskSearch && state.taskSearch.open) {
        scheduleTaskSearch(state, rest);
      }
    } else if (patch.text !== undefined) {
      state.dom.renderTaskSearch(state);
      scheduleTaskSearch(state, rest);
    }
    return state;
  }

  function clearTaskFilters(state, rest) {
    if (!filtersActive(state)) { return state; } // nothing to reset — no refetch
    return setTaskFilter(state, rest, { text: "", status: "", kind: "" });
  }

  // -- task-search dialog (the magnifier button's modal) ----------------------------

  /* The sidebar carries no filter controls anymore: the magnifier button
   * opens a modal dialog (the #goal-picker pattern) holding the text +
   * status + kind controls over a scrollable results list — the same
   * per-row info as the TUI Ctrl-F dialog (search_dialog._hit_line):
   * #id, [status/kind], the markers (❌ failed verification /
   * unfinished / merge-failed / the last error event), the date
   * (completion when present, else creation) and the snippet.
   * The dialog's engine is the SERVER search: a debounced
   * GET /tasks/search?q= (&status=&kind= when the selects hold a
   * value) — drcode.task_search, the TUI dialog's own engine (title,
   * user prompts, edited file paths, the agent's final summary; AND
   * semantics with an OR fallback, ranked by occurrences). The server
   * may return more than the dialog shows: the first page is 30 rows
   * (the TUI's cap) and a "show more" cursor paginates the rest
   * without a refetch. With an EMPTY text box the dialog falls back to
   * the client-side status/kind filter over the loaded list
   * (searchHits) — a status-only filter must not demand a query. Every
   * sidebar render keeps the results live (a re-render shows the
   * current hits; new fetches happen only on a filter change). A row
   * click selects the task and closes the dialog; ANY close (row pick,
   * ×, backdrop) cancels the pending debounced search, clears the
   * active filters and drops the fetched hits — the dialog owns them
   * for its lifetime, a closed dialog never leaves the sidebar
   * silently filtered. The status select is the deliberate
   * web-over-TUI extension (the TUI dialog has no status filter; the
   * server's ?status= already supports it). */

  var SEARCH_SNIPPET_CAP = 200;
  var SEARCH_ERROR_CAP = 50;
  // Keystroke debounce before the server search fires (the TUI dialog's
  // _SEARCH_DEBOUNCE — wait for a typing pause, one request per pause).
  var SEARCH_DEBOUNCE_MS = 300;
  // Rows shown per page: the TUI dialog's display cap (search_dialog.
  // _DIALOG_LIMIT); the server is allowed to return more.
  var SEARCH_PAGE = 30;

  function searchCap(text, cap) {
    /* The flattened, hard-capped one-liner (the TUI dialog's snippet
     * shape: whitespace flattened, a tail ellipsis over the cap). */
    var flat = String(text || "").replace(/\s+/g, " ").trim();
    return flat.length > cap ? flat.slice(0, cap) + "…" : flat;
  }

  function freshTaskSearch(open) {
    /* The dialog's state slice (hits + the display cursor + the
     * in-flight request ordinal + the debounce timer). A fresh slice
     * on every open/close keeps any stale timer/request ordinal from
     * leaking across dialog lifetimes. */
    return {
      open: !!open,
      hits: null, // server hits (null = the no-text fallback mode)
      shown: 0, // the display cursor over the fetched hits
      req: 0, // the superseded-response guard (loadReq discipline)
      loading: false,
      timer: null,
    };
  }

  function searchQueryString(state) {
    /* GET /tasks/search with the dialog's full filter state: the text
     * query always travels; the status/kind params only when set. */
    var f = state.filters;
    var params = ["q=" + encodeURIComponent((f.text || "").trim())];
    if (f.status) { params.push("status=" + encodeURIComponent(f.status)); }
    if (f.kind) { params.push("kind=" + encodeURIComponent(f.kind)); }
    return "/tasks/search?" + params.join("&");
  }

  function scheduleTaskSearch(state, rest) {
    /* The debounced keystroke path: one pending timer per dialog, a
     * new keystroke replaces it (the TUI's set_timer debounce). */
    var search = state.taskSearch;
    if (!search || !search.open || !rest) { return; }
    if (search.timer) { clearTimeout(search.timer); }
    search.timer = setTimeout(function () {
      search.timer = null;
      runTaskSearch(state, rest);
    }, SEARCH_DEBOUNCE_MS);
  }

  async function runTaskSearch(state, rest) {
    /* The dialog's server round-trip: GET /tasks/search, the response
     * stored with a fresh display cursor. A superseded response (a
     * newer request, or the dialog closed mid-flight) is discarded
     * silently — the loadTasks sequence-guard discipline. A query
     * failure degrades into an error toast, the previous hits stay. */
    if (!rest) { return state; }
    var search = state.taskSearch;
    if (!search || !search.open) { return state; }
    if (!(state.filters.text || "").trim()) {
      // No text query: back to the client-side fallback mode (the
      // status/kind filter over the loaded list).
      search.hits = null;
      search.loading = false;
      state.dom.renderTaskSearch(state);
      return state;
    }
    var req = search.req = (search.req || 0) + 1;
    search.loading = true;
    state.dom.renderTaskSearch(state);
    try {
      var payload = await rest("GET", searchQueryString(state), null);
      if (!state.taskSearch.open || state.taskSearch.req !== req) {
        return state; // superseded mid-flight — silently dropped
      }
      search.hits = (payload && payload.hits) || [];
      search.shown = Math.min(SEARCH_PAGE, search.hits.length);
      search.loading = false;
    } catch (e) {
      if (!state.taskSearch.open || state.taskSearch.req !== req) {
        return state;
      }
      search.loading = false;
      state.dom.toast({
        severity: "error",
        title: "search",
        message: e.message || String(e),
      });
    }
    state.dom.renderTaskSearch(state);
    return state;
  }

  function openTaskSearch(state) {
    state.taskSearch = freshTaskSearch(true);
    state.dom.renderTaskSearch(state);
    return state;
  }

  function closeTaskSearch(state, rest) {
    var wasOpen = state.taskSearch && state.taskSearch.open;
    if (state.taskSearch && state.taskSearch.timer) {
      clearTimeout(state.taskSearch.timer);
    }
    state.taskSearch = freshTaskSearch(false);
    if (!wasOpen) { return state; }
    // The dialog owns its filters: a close resets them (a kind change
    // re-fetches the unfiltered list through the same setTaskFilter
    // path the old inline reset button used).
    clearTaskFilters(state, rest);
    state.dom.renderTaskSearch(state);
    return state;
  }

  function searchPick(state, rest, taskId) {
    /* A result-row click: select the task (opens it in the main area)
     * and close the dialog. */
    if (!taskId) { return state; }
    selectTask(state, taskId);
    return closeTaskSearch(state, rest);
  }

  // -- the transcript feed shapers (the main timeline's history base) --------------

  /* The serialized transcript of GET /tasks/{id}/messages shaped into
   * flat feed entries (the client-side mirror of
   * transcript.extract_display): user prompts, thinking, assistant text
   * and tool calls — the roles the main timeline renders as settled
   * blocks (loadViewedTranscript). The task's recorded
   * service/lifecycle events (the payload's "events" array) merge in
   * chronologically. These helpers used to feed the sidebar activity
   * panel too; the panel is gone (it duplicated the timeline's
   * history), the shapers stay. */

  var ACT_TEXT_CAP = 4000;

  function hhmm(iso) {
    /* The clock time of an ISO stamp, or null for anything that is not
     * one (legacy transcripts without timestamps). */
    return typeof iso === "string" && iso.length >= 16 && iso[10] === "T"
      ? iso.slice(11, 16)
      : null;
  }

  function actEntry(entries, iso, role, text) {
    var body = String(text == null ? "" : text);
    if (body.length > ACT_TEXT_CAP) {
      body = body.slice(0, ACT_TEXT_CAP) + " …[truncated]";
    }
    entries.push({ at: hhmm(iso), role: role, text: body });
  }

  function promptText(content) {
    /* Multimodal user prompts serialize to a list of content items:
     * their text elements joined, images become a one-line placeholder
     * (the base64 never reaches the feed). */
    if (typeof content === "string") { return content; }
    if (!Array.isArray(content)) { return ""; }
    var lines = [];
    content.forEach(function (item) {
      if (typeof item === "string") {
        lines.push(item);
      } else if (item && typeof item === "object") {
        if (typeof item.text === "string") { lines.push(item.text); }
        else if (item.kind === "binary" || item.media_type) {
          lines.push("[image " + (item.media_type || "?") + "]");
        }
      }
    });
    return lines.join("\n");
  }

  function extractActivity(messages) {
    /* Serialized ModelMessages → flat feed entries (at/role/text), the
     * client-side mirror of transcript.extract_display, kept to the
     * parts a history feed needs: user prompts, thinking, assistant
     * text and tool calls. Tool RESULTS are deliberately skipped (the
     * megabyte payloads); unknown part kinds are ignored — forward
     * compatible with server-side transcript-format changes. */
    var out = [];
    (messages || []).forEach(function (msg) {
      if (!msg || typeof msg !== "object") { return; }
      var isRequest = msg.kind === "request" || msg.role === "request" || msg.role === "user";
      var at = typeof msg.timestamp === "string" ? msg.timestamp : null;
      var parts = Array.isArray(msg.parts) ? msg.parts : [];
      parts.forEach(function (part) {
        if (!part || typeof part !== "object") { return; }
        var kind = part.part_kind;
        var atP = typeof part.timestamp === "string" ? part.timestamp : at;
        if (isRequest) {
          if (kind === "user-prompt") {
            actEntry(out, atP, "user", promptText(part.content));
          }
          return;
        }
        if (kind === "thinking" && part.content) {
          actEntry(out, atP, "reasoning", part.content);
        } else if (kind === "text" && part.content) {
          actEntry(out, atP, "assistant", part.content);
        } else if (kind === "tool-call") {
          var args = typeof part.args === "string"
            ? part.args
            : JSON.stringify(part.args || {});
          actEntry(out, atP, "tool-call", (part.tool_name || "?") + "(" + args + ")");
        }
      });
    });
    return out;
  }

  function eventEntries(events) {
    /* TaskEvent dicts (the "events" array of GET /tasks/{id}/messages
     * — the task's recorded service/lifecycle events) → feed entries
     * with the dedicated "system" role. Same actEntry path as the
     * transcript roles (truncation cap included); malformed items are
     * skipped, never fatal. */
    var out = [];
    (events || []).forEach(function (ev) {
      if (!ev || typeof ev !== "object") { return; }
      if (typeof ev.text !== "string" || !ev.text) { return; }
      actEntry(out, ev.at, "system", ev.text);
    });
    return out;
  }

  function mergeFeed(entries, events) {
    /* Transcript entries + task events → ONE chronological feed: a
     * stable sort over the clock-time stamps ("HH:MM", lexically
     * ordered — the same granularity the feed displays). Entries
     * without a stamp keep their position (the comparator is a no-op
     * for them), so legacy transcripts without timestamps interleave
     * undisturbed. */
    var merged = entries.concat(eventEntries(events));
    merged.sort(function (a, b) {
      if (!a.at || !b.at) { return 0; }
      return a.at < b.at ? -1 : a.at > b.at ? 1 : 0;
    });
    return merged;
  }

  function feedFromPayload(payload) {
    /* The GET /tasks/{id}/messages payload → the full feed: the
     * serialized transcript entries merged with the task's recorded
     * events. Missing/legacy payloads (no "events" key) degrade to
     * the transcript-only feed. */
    if (!payload || typeof payload !== "object") { return []; }
    return mergeFeed(extractActivity(payload.messages), payload.events);
  }

  // -- todo panel (the selected task's checklist, read-only) ------------------------

  /* The Task.todos checklist of the selected task, over the EXISTING
   * GET /tasks/{id} endpoint — the full payload already carries
   * "todos" ([{text, done}]), no new server surface. Read-only like
   * the TUI sidebar panel (tui/sidebar_view.refresh_todo_panel): the
   * agent owns the list (todo_create / todo_update are agent tools),
   * the webui only renders it — in the MAIN area, as a horizontal
   * block between the history timeline and the input row, never in
   * the sidebar.
   *
   * The feed is fetched
   *
   *   - when a task is SELECTED (selectTask — the panel is always on
   *     for a selection, an empty checklist shows the empty state),
   *   - and — cheaply, live — on ANY block frame (a todo mutation is
   *     a todo_create / todo_update tool call, i.e. it arrives as a
   *     block/tool_call frame) or task_status frame of the selected
   *     task (maybeRefreshTodos): one deduped refetch per burst
   *     (opClaim + request ordinal), NO timer polling.
   *
   * A failed fetch degrades into an error toast (the same discipline
   * as every other control op) — the panel keeps whatever it showed. */

  function extractTodos(raw) {
    /* The payload's "todos" → normalized [{text, done}] rows: text
     * coerced to a string, done to a boolean, junk entries dropped —
     * forward-compatible with server-side TodoItem changes. */
    if (!Array.isArray(raw)) { return []; }
    var out = [];
    raw.forEach(function (item) {
      if (!item || typeof item !== "object") { return; }
      if (typeof item.text !== "string" || !item.text) { return; }
      out.push({ text: item.text, done: !!item.done });
    });
    return out;
  }

  async function loadTodos(state, rest, taskId) {
    /* GET /tasks/{id} → the checklist. The request ordinal
     * (todosReq) discards a superseded response (a selection that
     * moved on mid-flight); opClaim collapses overlapping refreshes
     * (a WS frame burst, a re-selection) into ONE in-flight request. */
    if (!taskId || !rest) { return null; }
    if (!opClaim(state, "todos:" + taskId)) { return null; }
    var req = state.todosReq = (state.todosReq || 0) + 1;
    try {
      var payload = await rest("GET", "/tasks/" + taskId, null);
      if (state.todosReq !== req) { return null; } // superseded by a newer fetch
      if (state.todosTask === taskId) {
        state.todos = extractTodos(payload && payload.todos);
        state.dom.renderTodos(state);
      }
      return state.todos;
    } catch (e) {
      state.dom.toast({
        severity: "error",
        title: "todos failed",
        message: e.message || String(e),
      });
      return null;
    } finally {
      opRelease(state, "todos:" + taskId);
    }
  }

  function maybeRefreshTodos(state, frame) {
    /* The cheap live update: a block frame (the tool_call frames a
     * todo mutation produces among them) or a status transition of
     * the selected task refetches its checklist (deduped by opClaim;
     * a no-op without the wiring's rest seam). */
    if (!state.rest || !state.todosTask) { return state; }
    if (frame.task !== state.selected) { return state; }
    loadTodos(state, state.rest, state.selected);
    return state;
  }

  function clearTodos(state, taskId) {
    /* Drop the panel content (a removed task, or the selection moved
     * on): the next selection refetches from scratch. */
    if (taskId !== undefined && state.todosTask !== taskId) { return state; }
    state.todosTask = null;
    state.todos = [];
    state.dom.renderTodos(state);
    return state;
  }

  // -- task header (the selected task's summary strip) -----------------------------

  /* One GET /tasks/{id}/header per selection (plus a deduped refresh on
   * the task's own frames — a status transition re-anchors the ticking
   * status timer, a finished node moves the cost/round counters), kept
   * ticking locally between fetches by the 1 s tickHeader(). The strip
   * renders from the fallback summary the moment a selection happens,
   * then swaps to the full payload when the fetch lands. A failed fetch
   * degrades SILENTLY: the strip is a viewer (like the history timeline),
   * the stale/fallback chips stay. The strip also carries the selected
   * task's ACTION TOOLBAR (#task-toolbar — renderToolbar / the pure
   * toolbarPlan matrix): the context-dependent ops that replaced the
   * sidebar's per-row buttons and the bottom ops panel's lifecycle half,
   * each button hidden unless the task's current status allows it. */

  function pad2(n) {
    return (n < 10 ? "0" : "") + n;
  }

  function fmtAge(seconds) {
    /* The compact live duration the timer chip shows (the TUI statusbar's
     * _fmt_age shape): "45s", "3m 05s", "2h 14m". */
    var s = Math.max(0, Math.floor(seconds));
    if (s < 60) { return s + "s"; }
    if (s < 3600) { return Math.floor(s / 60) + "m " + pad2(s % 60) + "s"; }
    return Math.floor(s / 3600) + "h " + pad2(Math.floor((s % 3600) / 60)) + "m";
  }

  function fmtTokens(n) {
    /* The ≈ token counter format of the TUI context dialog (45k, 1.2M). */
    if (typeof n !== "number" || !isFinite(n) || n <= 0) { return "—"; }
    if (n >= 1000000) {
      return (n / 1000000).toFixed(1).replace(/\.0$/, "") + "M";
    }
    if (n >= 1000) {
      return (n / 1000).toFixed(1).replace(/\.0$/, "") + "k";
    }
    return String(n);
  }

  function fmtCost(usd) {
    if (typeof usd !== "number" || !isFinite(usd)) { return null; }
    if (usd <= 0) { return "$0.00"; }
    if (usd < 0.01) { return "$" + usd.toFixed(4); }
    return "$" + usd.toFixed(2);
  }

  function fmtStamp(iso) {
    /* ISO stamp → local "YYYY-MM-DD HH:MM" (the creation-date chip), or
     * null for anything unparsable (the chip then hides). */
    if (typeof iso !== "string" || !iso) { return null; }
    var d = new Date(iso);
    if (isNaN(d.getTime())) { return null; }
    return d.getFullYear() + "-" + pad2(d.getMonth() + 1) + "-" + pad2(d.getDate()) +
      " " + pad2(d.getHours()) + ":" + pad2(d.getMinutes());
  }

  var TIMER_STATUSES = { active: true, testing: true };

  function toolbarPlan(header) {
    /* The status → visible-actions matrix of the header toolbar (the
     * server's transition semantics of task_manager.py, mirrored
     * client-side — every button hides when its action cannot apply):
     *
     * - hold: "hold" for queued / awaiting-clarification (set_hold's
     *   holdable statuses), "resume" for a held task, hidden otherwise;
     * - merge: completed (and not cancelled) AND an unmerged branch — the header payload's
     *   `branch` chip survives completion only while the task's
     *   drcode/<id> branch holds unmerged commits (worktree removal
     *   keeps it on purpose), so its presence IS the mergedness signal;
     * - stop / nudge: active / testing ONLY — the run controls (the
     *   TUI's ESC stop and Ctrl+R nudge): a soft stop aborts the run
     *   while the task keeps its status, a nudge restarts a hung or
     *   stalled run in place; no other status has a run to stop;
     * - cancel / mark done: every status except a finished one
     *   (completed, or cancelled — a completed status with the
     *   cancelled marker);
     * - retype: queued / hold / draft — the statuses set_kind accepts.
     * - edit: hold / draft ONLY — the TUI Ctrl+E gate of action_edit_task
     *   (a queued condition still grows through the input row; a started
     *   task has nothing editable left).
     * - delete: hold / draft / completed ONLY — the TUI Ctrl+Delete gate
     *   of action_delete_task (nothing runs for those, so no worker
     *   state is left behind); a completed task with an open review
     *   (review_pending — an open PR) is EXCLUDED: a verdict arriving
     *   later must not find the task gone.
     * A missing header (no selection) hides everything. */
    var status = header ? header.status || "?" : null;
    var cancelled = !!(header && header.cancelled);
    var finished = status === "completed" || cancelled;
    var running = status === "active" || status === "testing";
    var deletable = status === "hold" || status === "draft" ||
      (status === "completed" && !header.review_pending);
    return {
      hold: status === "queued" || status === "clarification"
        ? "hold"
        : status === "hold" ? "resume" : null,
      merge: status === "completed" && !cancelled && !!(header && header.branch),
      stop: running,
      nudge: running,
      cancel: !!status && !finished,
      done: !!status && !finished,
      retype: status === "queued" || status === "hold" || status === "draft",
      edit: status === "hold" || status === "draft",
      delete: deletable,
    };
  }

  function headerAgeSeconds(header) {
    /* Seconds in the CURRENT status — live only for the statuses where
     * the stay is meaningful (active/testing, the TUI timer's rule) and
     * anchored on the server's status_changed_at stamp (re-fetched on
     * every transition, so restarts and re-queues stay honest). */
    if (!header || !TIMER_STATUSES[header.status]) { return null; }
    var stamp = header.status_changed_at;
    if (typeof stamp !== "string" || !stamp) { return null; }
    var then = Date.parse(stamp);
    if (isNaN(then)) { return null; }
    return Math.max(0, (Date.now() - then) / 1000);
  }

  function findGoal(state, goalId) {
    /* One goal node of the loaded sidebar tree by id (the fallback
     * header's goal label before the header fetch lands). */
    var hit = null;
    (function walk(nodes) {
      (nodes || []).forEach(function (g) {
        if (hit) { return; }
        if (g.id === goalId) { hit = g; return; }
        walk(g.children);
      });
    })(state.goals);
    return hit;
  }

  function fallbackHeader(state, taskId) {
    /* The same-shaped minimal payload the sidebar summary already
     * covers: shown instantly on selection, replaced by the real
     * /header payload when it lands. */
    var t = state.tasksById[taskId];
    var goal = t && t.goal_id ? findGoal(state, t.goal_id) : null;
    return {
      task: taskId,
      kind: t ? t.kind : "feature",
      title: t ? t.title : "",
      status: t ? t.status : "queued",
      verification: t ? t.verification || null : null,
      created_at: t ? t.created_at || null : null,
      status_changed_at: t ? t.status_changed_at || null : null,
      cost_usd: t && typeof t.cost_usd === "number" ? t.cost_usd : 0,
      rounds: { tester: 0, resolver: 0, fix: t ? t.fix_rounds || 0 : 0 },
      goal: goal ? { id: goal.id, title: goal.title } : null,
      hold: t ? !!t.hold : false,
      cancelled: t ? !!t.cancelled : false,
      // the delete button's gate input (the sidebar summary carries it)
      review_pending: t ? !!t.review_pending : false,
      branch: null,
      context: null,
    };
  }

  async function loadHeader(state, rest, taskId) {
    /* GET /tasks/{id}/header → the strip's payload. The request ordinal
     * (headerReq) discards a superseded response; opClaim collapses
     * overlapping refreshes (a WS frame burst) into ONE request. */
    if (!taskId || !rest) { return null; }
    if (!opClaim(state, "header:" + taskId)) { return null; }
    var req = state.headerReq = (state.headerReq || 0) + 1;
    try {
      var payload = await rest("GET", "/tasks/" + taskId + "/header", null);
      if (state.headerReq !== req) { return null; } // superseded mid-flight
      if (state.headerTask === taskId && payload) {
        state.header = payload;
        // The clarification package rides the header read: a fresh
        // payload replaces the block's state wholesale (stale click
        // picks from a previous package must not leak into the new
        // one — the TUI's _write_clarification reset rule).
        state.clarifyTask = taskId;
        state.clarify = payload.clarification || null;
        state.clarifyPicks = {};
        state.clarifyMulti = {};
        state.dom.renderHeader(state);
        state.dom.renderClarify(state);
      }
      return payload;
    } catch (e) {
      return null; // silent: the strip keeps its last honest content
    } finally {
      opRelease(state, "header:" + taskId);
    }
  }

  function maybeRefreshHeader(state, frame) {
    /* The cheap live update: a status transition re-anchors the timer's
     * stamp, a finished node (block_finish) moves the cost/rounds — one
     * deduped refetch per burst of the selected task's frames. */
    if (!state.rest || !state.headerTask) { return state; }
    if (frame.task !== state.selected) { return state; }
    if (frame.event !== "task_status" && frame.event !== "block_finish") {
      return state;
    }
    loadHeader(state, state.rest, state.selected);
    return state;
  }

  function clearHeader(state, taskId) {
    /* Drop the strip (a removed task, or the selection moved on). */
    if (taskId !== undefined && state.headerTask !== taskId) { return state; }
    state.headerTask = null;
    state.header = null;
    state.clarifyTask = null;
    state.clarify = null;
    state.clarifyPicks = {};
    state.clarifyMulti = {};
    state.dom.renderHeader(state);
    state.dom.renderClarify(state);
    return state;
  }

  function tickHeader(state) {
    /* The 1 s heartbeat: re-render only while the timer chip is live
     * (active/testing) — a static header has nothing to tick. */
    if (!state.header || headerAgeSeconds(state.header) === null) { return state; }
    state.dom.renderHeader(state);
    return state;
  }

  // -- context modal (one modal, one tab per agent of the task) ---------------------

  /* Click on the header's context counter → GET /tasks/{id}/context and
   * the modal opens: one tab per agent that took part in the task
   * (development / testing / resolver — agents without a transcript are
   * hidden, the tab of the agent the header counter measures is
   * selected by default), each showing the ≈ token
   * layout of that agent's transcript (system prompt pieces when the
   * server could reconstruct them, user prompts, tool results, …), the
   * exact API usage and the heaviest tool results. Escape/backdrop/×
   * close it; a failed fetch degrades into an error toast. */

  function openCtxModal(state, rest) {
    if (!state.selected) { return state; }
    state.ctxModal = { open: true, task: state.selected, data: null, tab: null, req: 0 };
    state.dom.renderCtxModal(state);
    loadCtx(state, rest, state.selected);
    return state;
  }

  function closeCtxModal(state) {
    var wasOpen = state.ctxModal && state.ctxModal.open;
    state.ctxModal = { open: false, task: null, data: null, tab: null, req: 0 };
    if (wasOpen) { state.dom.renderCtxModal(state); }
    return state;
  }

  function setCtxTab(state, agent) {
    if (state.ctxModal.open && state.ctxModal.data && agent) {
      state.ctxModal.tab = agent;
      state.dom.renderCtxModal(state);
    }
    return state;
  }

  async function loadCtx(state, rest, taskId) {
    if (!taskId || !rest) { return null; }
    if (!opClaim(state, "ctx:" + taskId)) { return null; }
    var modal = state.ctxModal;
    var req = modal.req = (modal.req || 0) + 1;
    try {
      var payload = await rest("GET", "/tasks/" + taskId + "/context", null);
      var fresh = state.ctxModal;
      if (!fresh.open || fresh.task !== taskId || fresh.req !== req) { return null; }
      fresh.data = payload;
      if (!fresh.tab) {
        // Default tab: the agent the header counter measures (the last
        // one that ran), else the first agent that actually has a
        // transcript, else the first tab.
        var hint = state.header && state.header.context
          ? state.header.context.agent
          : null;
        var agents = (payload && payload.agents) || [];
        var withData = agents.filter(function (a) { return a.message_count > 0; });
        var pick = null;
        // Only agents WITH a transcript are tab candidates (tabs without
        // data are hidden), so the header hint counts only then too.
        withData.forEach(function (a) { if (pick === null && a.agent === hint) { pick = a.agent; } });
        if (pick === null && withData.length) { pick = withData[0].agent; }
        if (pick === null && agents.length) { pick = agents[0].agent; }
        fresh.tab = pick;
      }
      state.dom.renderCtxModal(state);
      return payload;
    } catch (e) {
      closeCtxModal(state);
      state.dom.toast({
        severity: "error",
        title: "context failed",
        message: e.message || String(e),
      });
      return null;
    } finally {
      opRelease(state, "ctx:" + taskId);
    }
  }

  // -- statistics modal (the header's chart button; the TUI Ctrl+G dialog) -----------

  /* The web counterpart of tui/stats_dialog.py: one modal, two tabs
   * over GET /stats — «Проект» (the per-day funnel table + the two SVG
   * sparklines + the 14/30-day window toggle) and «Токены» (the
   * per-day/per-model usage table + the per-day average session cost
   * by agent). The dialog is a pure reader like its TUI original: a
   * re-open refetches (no live updating — reload on open is the
   * contract), the period switch refetches the wider window, a failed
   * fetch degrades into an error toast and closes the modal. Escape /
   * backdrop / × close it. */

  function openStatsModal(state, rest) {
    /* A fresh dialog every time: the TUI constructs a new StatsDialog
     * per open (the period back at 14, both tables empty until the
     * load lands) — the web modal mirrors that by resetting the slice. */
    state.statsModal = { open: true, tab: "project", period: 14, data: null, req: 0 };
    state.dom.renderStatsModal(state);
    loadStats(state, rest);
    return state;
  }

  function closeStatsModal(state) {
    var wasOpen = state.statsModal && state.statsModal.open;
    state.statsModal = { open: false, tab: "project", period: 14, data: null, req: 0 };
    if (wasOpen) { state.dom.renderStatsModal(state); }
    return state;
  }

  function setStatsTab(state, tab) {
    if (state.statsModal.open && state.statsModal.data &&
        (tab === "project" || tab === "tokens")) {
      state.statsModal.tab = tab;
      state.dom.renderStatsModal(state);
    }
    return state;
  }

  async function setStatsPeriod(state, rest, days) {
    /* The «p» toggle's web face: one click per window size (the TUI
     * toggles 14↔30 with a key). A different window needs a fresh
     * snapshot — clear the data, re-render (the loading row) and
     * refetch with ?days=; the usage half is window-independent and
     * just rides along. */
    var modal = state.statsModal;
    if (!modal.open || days !== 14 && days !== 30 || days === modal.period) {
      return state;
    }
    modal.period = days;
    modal.data = null;
    state.dom.renderStatsModal(state);
    await loadStats(state, rest);
    return state;
  }

  async function loadStats(state, rest) {
    if (!rest) { return null; }
    var modal = state.statsModal;
    var req = modal.req = (modal.req || 0) + 1;
    try {
      var payload = await rest("GET", "/stats?days=" + modal.period, null);
      var fresh = state.statsModal;
      // A stale response (the modal closed or a period switch raced it)
      // is dropped by the ordinal — the same discipline as loadCtx.
      if (!fresh.open || fresh.req !== req) { return null; }
      fresh.data = payload;
      state.dom.renderStatsModal(state);
      return payload;
    } catch (e) {
      closeStatsModal(state);
      state.dom.toast({
        severity: "error",
        title: "stats failed",
        message: e.message || String(e),
      });
      return null;
    }
  }

  // -- goal picker (the header's assign/change-goal dialog) -------------------------

  /* The header's goal button opens a small modal listing the loaded
   * goal registry (the sidebar's GET /goals tree) with the current
   * assignment preselected; "assign" PATCHes /tasks/{id} {goal_id} —
   * the same link/unlink the TUI palette commands run — and the header
   * refetches. */

  function openGoalPicker(state) {
    if (!state.selected) { return state; }
    state.goalPicker = { open: true, task: state.selected };
    state.dom.renderGoalPicker(state);
    return state;
  }

  function closeGoalPicker(state) {
    var wasOpen = state.goalPicker && state.goalPicker.open;
    state.goalPicker = { open: false, task: null };
    if (wasOpen) { state.dom.renderGoalPicker(state); }
    return state;
  }

  async function setGoal(state, rest, taskId, goalId) {
    /* PATCH /tasks/{id} {"goal_id": id|null} — the picker's save. The
     * returned summary merges back into the sidebar, the header
     * refetches, the picker closes; a failure (unknown goal id, the
     * transport down) degrades into an error toast. */
    if (!taskId || !rest) { return null; }
    if (!opClaim(state, "goal:" + taskId)) { return null; }
    try {
      var payload = await rest("PATCH", "/tasks/" + taskId, { goal_id: goalId || null });
      mergeTask(state, payload && payload.task);
      state.dom.toast({
        severity: "information",
        title: "goal updated",
        message: "#" + taskId + (goalId ? " → " + goalId : " → no goal"),
      });
      closeGoalPicker(state);
      loadHeader(state, rest, taskId);
      return payload && payload.task;
    } catch (e) {
      state.dom.toast({
        severity: "error",
        title: "goal failed",
        message: e.message || String(e),
      });
      return null;
    } finally {
      opRelease(state, "goal:" + taskId);
    }
  }

  function saveGoalPicker(state, rest) {
    /* The picker's save: the select's current value ("" = unlink). */
    var pick = state.goalPicker;
    if (!pick.open || !pick.task) { return null; }
    var select = document.getElementById("goal-picker-select");
    var goalId = select ? select.value : "";
    return setGoal(state, rest, pick.task, goalId);
  }

  // -- main timeline (the selected task's history view) -----------------------------

  /* #timeline used to render ONLY the WS frames of the current run, so
   * clicking a task in the sidebar never showed its history. Now a
   * selection switches the timeline to that task's own view:
   *
   *   - the persistent history comes from the EXISTING GET
   *     /tasks/{id}/messages endpoint (extractActivity shapes it),
   *     rendered as settled blocks;
   *   - the live continuation is the WS stream the client ALREADY
   *     receives: the hub fans every task's frames out to every
     *     subscriber, so the reducer just filters them to viewTask and
   *     appends the run blocks below the transcript. No server-side
   *     subscription is needed — and no duplication either: the
   *     transcript is persisted at node boundaries, so the node
   *     streaming at selection time is not in it yet; its blocks (and
   *     every later node's) arrive live.
   *
   * The view reloads (fresh transcript, blocks dropped — the fresh
   * transcript covers every persisted node) when the selected task
   * moves status or its run switches generation (view_reset).
   * Re-selecting the task whose timeline is already shown is a no-op.
   * A failed history fetch degrades SILENTLY (the timeline is a
   * viewer, not a control op — nothing to confirm, nothing to retry
   * from here). */

  async function loadViewedTranscript(state) {
    /* GET /tasks/{id}/messages → the transcript base of the viewed
     * task's timeline. The request ordinal (transcriptReq) discards a
     * superseded response (a selection that moved on mid-flight). */
    var taskId = state.viewTask;
    if (!taskId || !state.rest) { return null; }
    var req = state.transcriptReq = (state.transcriptReq || 0) + 1;
    try {
      var payload = await state.rest("GET", "/tasks/" + taskId + "/messages", null);
      if (state.transcriptReq !== req || state.viewTask !== taskId) { return null; }
      state.transcript = feedFromPayload(payload);
      state.dom.renderTimeline(state);
      return state.transcript;
    } catch (e) {
      return null; // silent: leave whatever the view already shows
    }
  }

  function reloadTimeline(state) {
    /* Fresh base for the viewed task's timeline: drop the live blocks
     * (the fresh transcript covers every node persisted so far) and
     * refetch; frames arriving meanwhile render below and survive the
     * rebuild only if the transcript has not outgrown them. */
    if (state.viewTask === null) { return state; }
    state.epoch = null;
    state.blocks = [];
    state.byId = {};
    state.dom.renderTimeline(state);
    loadViewedTranscript(state);
    return state;
  }

  function selectTask(state, taskId) {
    state.selected = taskId;
    // A selection collapses the create panel: the main area becomes
    // the task's run view (the selection IS the intent to watch it).
    if (state.view === "create") { closeCreate(state); }
    // The chat staging bucket is the selected task's: a new selection
    // starts it empty (staged images of another task must never ride).
    clearStagedAttachments(state, "chat");
    state.dom.renderTasks(state);
    // The todo panel is ALWAYS on for a selection: clear + render the
    // empty state now, then (with the wiring's rest seam in place)
    // fetch the new task's checklist.
    state.todosTask = taskId;
    state.todos = [];
    state.dom.renderTodos(state);
    if (state.rest && taskId) { loadTodos(state, state.rest, taskId); }
    // The header strip follows the selection too: an instant fallback
    // render from the sidebar summary, then the full /header fetch.
    state.headerTask = taskId || null;
    state.header = taskId ? fallbackHeader(state, taskId) : null;
    // The clarify block follows the header: nothing shows until the
    // fetch lands with a pending package (the sidebar summary carries
    // no structure).
    state.clarifyTask = taskId || null;
    state.clarify = null;
    state.clarifyPicks = {};
    state.clarifyMulti = {};
    state.dom.renderHeader(state);
    state.dom.renderClarify(state);
    if (state.rest && taskId) { loadHeader(state, state.rest, taskId); }
    // The main timeline follows the selection (a no-op when the task's
    // view is already open — its transcript + live tail is complete).
    if (taskId !== state.viewTask) {
      state.viewTask = taskId || null;
      state.transcript = [];
      state.transcriptReq = (state.transcriptReq || 0) + 1;
      state.task = taskId || state.task;
      state.epoch = null; // the task's next frame re-adopts the epoch
      state.blocks = [];
      state.byId = {};
      state.dom.renderTimeline(state);
      if (state.rest && taskId) { loadViewedTranscript(state); }
    }
    return state;
  }

  // -- task panel (wave W2): the REST control layer -------------------------------

  /* One transport seam, injected: the browser passes fetchTransport
   * (token header inside), the headless tests a canned mock of the same
   * signature — `transport(method, path, body) -> {status, json}`.
   * The control ops throw nothing outward: a failed mutation degrades
   * into an error toast (the same discipline as the run itself — the
   * panel stays usable after a 409/400). */

  function RestError(status, message) {
    this.name = "RestError";
    this.status = status;
    this.message = message || "HTTP " + status;
  }

  function restClient(transport) {
    return async function (method, path, body) {
      var res = await transport(method, path, body || null);
      var json = res && res.json !== undefined ? res.json : null;
      if (!res || res.status >= 400) {
        throw new RestError(res ? res.status : 0, json && json.error);
      }
      return json;
    };
  }

  // -- in-flight guard (double-click hardening) ------------------------------------

  /* Every control op CLAIMS a key for the duration of its request and
   * releases it when the request settles (success OR failure). A second
   * click/submit arriving while the first request is still in flight is
   * swallowed — one click, one request, no duplicate POST/PATCH. The
   * key is per op+task ("hold:t1"), so independent tasks never block
   * each other; the debounce lives in the ops themselves, so EVERY
   * entry point (row buttons, form submits, the confirm gate) inherits
   * it without extra wiring. */

  function opClaim(state, key) {
    if (!state.inflight) { state.inflight = {}; }
    if (state.inflight[key]) { return false; }
    state.inflight[key] = true;
    return true;
  }

  function opRelease(state, key) {
    if (state.inflight) { delete state.inflight[key]; }
  }

  // -- task-list revision (stale-response hardening) --------------------------------

  /* A monotonic revision of the task-list state: bumped by EVERYTHING
   * that mutates the list outside loadTasks — the WS task events and
   * the REST mutation summaries (mergeTask) alike. A slow GET /tasks
   * response may land AFTER such a mutation; the revision captured at
   * request time tells loadTasks the snapshot is stale and must not
   * clobber the fresher state (see loadTasks). */

  function bumpTaskRev(state) {
    state.taskRev = (state.taskRev || 0) + 1;
  }

  function applyQueueOrder(state, queue) {
    /* Lay the QUEUED rows out in the server's queue order (the `queue`
     * id array of GET /tasks and POST /tasks/{id}/move — the manager's
     * queued() sort, INDEX 0 = NEXT TO RUN: bugs first, then rework,
     * then the stamped order with the blocked tier sunk). The queue
     * section DISPLAYS the reversed run — top = farthest from
     * execution, bottom = next to run, exactly the TUI sidebar (so a
     * row's ▲ "away from execution" points up). Only the queued
     * entries are permuted among their own list positions (the other
     * categories keep their creation order); ids unknown to the loaded
     * list are skipped, a queued task missing from the array keeps its
     * relative place at the end of the group (a WS-born row before the
     * next refetch). An absent/empty array is a no-op (an older
     * server, nothing queued). */
    if (!queue || !queue.length) { return state; }
    var pos = {};
    for (var i = 0; i < queue.length; i++) {
      // First occurrence wins; the display position REVERSES the
      // execution order (index 0 = next to run renders at the bottom).
      if (pos[queue[i]] === undefined) { pos[queue[i]] = queue.length - 1 - i; }
    }
    var ordered = state.tasks.filter(function (t) {
      return t.status === "queued" && pos[t.id] !== undefined;
    }).sort(function (a, b) { return pos[a.id] - pos[b.id]; });
    var rest = state.tasks.filter(function (t) {
      return t.status === "queued" && pos[t.id] === undefined;
    });
    var merged = ordered.concat(rest);
    var mi = 0;
    state.tasks = state.tasks.map(function (t) {
      return t.status === "queued" ? merged[mi++] : t;
    });
    bumpTaskRev(state);
    state.dom.renderTasks(state);
    return state;
  }

  function applyTaskList(state, tasks, queue) {
    state.tasks = tasks || [];
    state.tasksById = {};
    state.tasks.forEach(function (t) { state.tasksById[t.id] = t; });
    bumpTaskRev(state);
    state.dom.renderTasks(state);
    // The queued category follows the server's queue order (see
    // applyQueueOrder): the sidebar's queue section reads top = farthest,
    // bottom = next to run, like the TUI's.
    return applyQueueOrder(state, queue).tasks;
  }

  async function loadTasks(state, rest) {
    /* Sequence guard: the revision at request time + the request
     * ordinal decide whether the response may still be applied. A
     * response is DISCARDED (silently — no toast, the situation is not
     * an error) when a newer loadTasks is in flight (its response is
     * the authoritative one) or when the list was mutated mid-flight by
     * a WS event / REST summary — the live state is fresher than the
     * snapshot. */
    var req = state.loadReq = (state.loadReq || 0) + 1;
    var rev = state.taskRev || 0;
    try {
      var payload = await rest("GET", tasksPath(state), null);
      if (state.loadReq !== req) { return null; } // superseded by a newer request
      if ((state.taskRev || 0) !== rev) { return null; } // the list moved on mid-flight
      return applyTaskList(state, payload && payload.tasks, payload && payload.queue);
    } catch (e) {
      state.dom.toast({
        severity: "error",
        title: "tasks",
        message: e.message || String(e),
      });
      return null;
    }
  }

  async function loadSidebarGoals(state, rest) {
    /* The sidebar's «Goals» section: GET /goals once (boot), the
     * display tree stored verbatim and rendered by the adapter's
     * renderGoals. Live updates ride the goals_changed WS frames (the
     * reducer case) — this fetch is the initial seed only. A failed
     * fetch degrades into an error toast like every other REST read;
     * the section keeps whatever it had (an empty tree at boot). */
    if (!rest) { return null; }
    try {
      var dump = await rest("GET", "/goals", null);
      state.goals = (dump && dump.goals) || [];
      state.dom.renderGoals(state);
      return state.goals;
    } catch (e) {
      state.dom.toast({
        severity: "error",
        title: "goals",
        message: e.message || String(e),
      });
      return null;
    }
  }

  async function loadSidebarPrinciples(state, rest) {
    /* The sidebar's «Principles» section: GET /principles once (boot),
     * the registry listing stored verbatim and rendered by the
     * adapter's renderPrinciples (titles + lifecycle status, read
     * only). Live updates ride the principles_changed WS frames (the
     * reducer case) — this fetch is the initial seed only. A failed
     * fetch degrades into an error toast like every other REST read;
     * the section stays hidden (an empty listing is a hidden
     * category). */
    if (!rest) { return null; }
    try {
      var dump = await rest("GET", "/principles", null);
      state.principles = (dump && dump.principles) || [];
      state.dom.renderPrinciples(state);
      return state.principles;
    } catch (e) {
      state.dom.toast({
        severity: "error",
        title: "principles",
        message: e.message || String(e),
      });
      return null;
    }
  }

  // -- status bar (the bottom row of setting indicators) -------------------------

  function sbOnOff(v) {
    return v ? "on" : "off";
  }

  function sbTime(iso) {
    /* The "12:34" of a last-sync stamp: the local HH:MM of the ISO
     * datetime the server sends. An absent/unparseable stamp reads as
     * absent (the chip then just skips the "last sync" part) — a
     * corrupt sidecar must not break the bar. NOTE: `new Date(null)`
     * parses as the epoch, so the falsy check comes FIRST. */
    if (!iso) { return null; }
    var d = new Date(iso);
    if (isNaN(d.getTime())) { return null; }
    function two(n) { return n < 10 ? "0" + n : "" + n; }
    return two(d.getHours()) + ":" + two(d.getMinutes());
  }

  function renderStatusbarParts(sb) {
    /* The chip texts of one statusbar payload, in render order (the
     * adapter interleaves the " · " separators). A missing group reads
     * as off — a payload from an older server degrades, never breaks. */
    var gh = "GitHub: " + sbOnOff(sb.github && sb.github.on);
    var sync = sbTime(sb.github && sb.github.last_sync);
    if (sync) { gh += " · last sync " + sync; }
    var mcp = "MCP: " + sbOnOff(sb.mcp && sb.mcp.on);
    if (sb.mcp && sb.mcp.addr) { mcp += " " + sb.mcp.addr; }
    return [
      { cls: "sb-chip sb-tts", text: "TTS: " + sbOnOff(sb.tts && sb.tts.on) },
      {
        cls: "sb-chip sb-notifications",
        text: "Notifications: " + sbOnOff(sb.notifications && sb.notifications.on),
      },
      { cls: "sb-chip sb-github", text: gh },
      { cls: "sb-chip sb-mcp", text: mcp },
    ];
  }

  async function loadStatusbar(state, rest) {
    /* The status bar's boot seed: GET /statusbar once, the projection
     * stored verbatim and rendered by the adapter's renderStatusbar.
     * Live updates ride the settings_changed WS frames (the payload
     * the server attaches) — this fetch is the initial seed only, no
     * second poller. A failed fetch degrades SILENTLY (no toast): a
     * server shell without the settings surface (501) must not toast
     * at every boot — the bar just keeps its empty state. */
    if (!rest) { return null; }
    try {
      var payload = await rest("GET", "/statusbar", null);
      state.statusbar = payload;
      state.dom.renderStatusbar(state);
      return payload;
    } catch (e) {
      return null;
    }
  }

  async function createTask(state, rest, fields) {
    if (!opClaim(state, "create")) { return null; }
    try {
      var payload = await rest("POST", "/tasks", fields || {});
      mergeTask(state, payload.task);
      state.dom.toast({
        title: "task created",
        message: "#" + payload.task.id + " " + (payload.warning || ""),
        severity: payload.warning ? "warning" : "information",
      });
      return payload.task;
    } catch (e) {
      state.dom.toast({
        severity: "error",
        title: "create failed",
        message: e.message || String(e),
      });
      return null;
    } finally {
      opRelease(state, "create");
    }
  }

  async function sendInput(state, rest, taskId, text, attachments) {
    if (!opClaim(state, "input:" + taskId)) { return null; }
    try {
      var body = { text: text };
      // The staged images' references (from POST /tasks/{id}/attachments)
      // ride the message being queued — the TUI's save_staged → send order.
      if (attachments && attachments.length) { body.attachments = attachments; }
      var payload = await rest("POST", "/tasks/" + taskId + "/input", body);
      mergeTask(state, payload.task);
      state.dom.toast({
        title: "input sent",
        message: "#" + taskId,
        severity: "information",
      });
      return payload.task;
    } catch (e) {
      state.dom.toast({
        severity: "error",
        title: "input failed",
        message: e.message || String(e),
      });
      return null;
    } finally {
      opRelease(state, "input:" + taskId);
    }
  }

  function clarifyCombined(q) {
    /* options + agent_proposals — the clickable list in render order
     * (the ClarificationItem.combined_options mirror; the proposals'
     * indices CONTINUE after the plain options). */
    return ((q && q.options) || []).concat((q && q.agent_proposals) || []);
  }

  function joinedClarify(q, multi) {
    /* The "; "-joined rendering of a multiple question's accumulated
     * toggle set (the TUI's _joined rendering of the draft line — the
     * set's texts in index order). */
    var opts = clarifyCombined(q);
    return (multi || []).slice()
      .sort(function (a, b) { return a - b; })
      .map(function (j) { return opts[j]; })
      .join("; ");
  }

  function clarifyLineEl(panel, qi) {
 /* The per-question free-text input of the rendered block (dynamic
    * element, found over the panel by its id stamp). */
    var found = null;
    (function walk(node) {
      if (found) { return; }
      if (node.id === "clarify-line-" + qi) { found = node; return; }
      Array.from(node.children || []).forEach(walk);
    })(panel);
    return found;
  }

  function harvestClarify(state) {
    /* Adopt the currently typed per-question lines into clarifyPicks
     * BEFORE a click mutates the draft (the TUI's action_pick_option
     * rule — free-text answers typed alongside survive a click):
     * a multiple question's line keeps its override only when it is
     * non-empty and NOT the click set's own joined rendering; a plain
     * question's line is adopted as-is (the picked option text is
     * rendered into the line, so the harvest round-trips it). */
    var questions = state.clarify && state.clarify.questions;
    var panel = questions ? document.getElementById("clarify-panel") : null;
    if (!panel) { return; }
    questions.forEach(function (q, i) {
      var input = clarifyLineEl(panel, i);
      if (!input) { return; }
      var typed = String(input.value == null ? "" : input.value);
      if (q.multiple) {
        if (!typed.trim() || typed === joinedClarify(q, state.clarifyMulti[i])) {
          delete state.clarifyPicks[i];
        } else {
          state.clarifyPicks[i] = typed;
        }
      } else {
        state.clarifyPicks[i] = typed;
      }
    });
  }

  function clarifyDraft(state) {
    /* The package's answer text: one line per question (the TUI's
     * Enter-over-the-draft submission) — a multiple question's line is
     * its typed override or the joined toggle set, a plain question's
     * its typed/picked text; trailing empty lines pop. An ALL-empty
     * draft returns "" — the caller decides (an open MULTIPLE question
     * makes the empty answer a valid "(nothing)", otherwise it is a
     * no-op). */
    var questions = state.clarify && state.clarify.questions;
    if (!questions) { return ""; }
    var draft = [];
    questions.forEach(function (q, i) {
      if (q.multiple) {
        var manual = state.clarifyPicks[i];
        draft.push(manual != null ? manual : joinedClarify(q, state.clarifyMulti[i]));
      } else {
        draft.push(state.clarifyPicks[i] || "");
      }
    });
    while (draft.length && !String(draft[draft.length - 1]).trim()) { draft.pop(); }
    return draft.join("\n");
  }

  function resetClarifyDraft(state) {
    /* The package was answered (or replaced): the click bookkeeping
     * resets — the fresh render (post-answer header refetch) starts
     * clean. */
    state.clarifyPicks = {};
    state.clarifyMulti = {};
  }

  async function setHold(state, rest, taskId, on) {
    if (!opClaim(state, "hold:" + taskId)) { return null; }
    try {
      var payload = await rest("POST", "/tasks/" + taskId + "/hold", { on: !!on });
      mergeTask(state, payload.task);
      state.dom.toast({
        title: on ? "task parked" : "task resumed",
        message: "#" + taskId,
        severity: "information",
      });
      return payload.task;
    } catch (e) {
      state.dom.toast({
        severity: "error",
        title: on ? "hold failed" : "resume failed",
        message: e.message || String(e),
      });
      return null;
    } finally {
      opRelease(state, "hold:" + taskId);
    }
  }

  async function moveInQueue(state, rest, taskId, up) {
    /* POST /tasks/{id}/move?dir=up|down — the manual queue reorder of
     * the TUI's Ctrl+Up/Ctrl+Down: `up` moves the queued task one step
     * AWAY from execution (up the sidebar's queue section), `down` —
     * one step closer. The server runs the TUI's own manager move, so
     * every guard travels with it: an impossible move (the queue edge,
     * the bug block, the blocked/rework tiers) is a 409 whose body is
     * the TUI toast's reason — surfaced here as an error toast, the
     * order untouched. Success merges the moved summary and re-lays the
     * queued category from the response's authoritative `queue` order
     * (the manager re-stamps the whole queue on a manual move). */
    if (!opClaim(state, "move:" + taskId)) { return null; }
    try {
      var payload = await rest(
        "POST", "/tasks/" + taskId + "/move?dir=" + (up ? "up" : "down"), null
      );
      mergeTask(state, payload.task);
      applyQueueOrder(state, payload.queue);
      state.dom.toast({
        title: "queue updated",
        message: "#" + taskId + " moved " + (up ? "up" : "down"),
        severity: "information",
      });
      return payload.task;
    } catch (e) {
      state.dom.toast({
        severity: "error",
        title: "move failed",
        message: e.message || String(e),
      });
      return null;
    } finally {
      opRelease(state, "move:" + taskId);
    }
  }

  async function cancelTask(state, rest, taskId) {
    if (!opClaim(state, "cancel:" + taskId)) { return null; }
    try {
      var payload = await rest("POST", "/tasks/" + taskId + "/cancel", null);
      mergeTask(state, payload.task);
      state.dom.toast({
        title: "task cancelled",
        message: "#" + taskId,
        severity: "warning",
      });
      return payload.task;
    } catch (e) {
      state.dom.toast({
        severity: "error",
        title: "cancel failed",
        message: e.message || String(e),
      });
      return null;
    } finally {
      opRelease(state, "cancel:" + taskId);
    }
  }

  async function markDone(state, rest, taskId) {
    /* POST /tasks/{id}/done — the Ctrl+D semantics: the run is aborted,
     * the task goes to testing (research completes right away); the WS
     * task_status frames carry the rest of the progression. */
    if (!opClaim(state, "done:" + taskId)) { return null; }
    try {
      var payload = await rest("POST", "/tasks/" + taskId + "/done", null);
      mergeTask(state, payload.task);
      state.dom.toast({
        title: "task done",
        message: "#" + taskId,
        severity: "information",
      });
      return payload.task;
    } catch (e) {
      state.dom.toast({
        severity: "error",
        title: "done failed",
        message: e.message || String(e),
      });
      return null;
    } finally {
      opRelease(state, "done:" + taskId);
    }
  }

  async function deleteTask(state, rest, taskId) {
    /* DELETE /tasks/{id} — the Ctrl+Delete analog (the TUI's
     * action_delete_task over the same manager delete): the confirm
     * dialog has already gated it (hold / draft / completed only, an
     * open review refuses server-side with a 409). On success the row
     * is dropped LOCALLY (the WS task_removed frame — fired by the
     * manager's removal listener — merges as an idempotent no-op on
     * top) and the selection/view collapse with it. */
    if (!opClaim(state, "delete:" + taskId)) { return null; }
    try {
      await rest("DELETE", "/tasks/" + taskId, null);
      bumpTaskRev(state);
      removeTaskLocally(state, taskId);
      state.dom.toast({
        title: "task deleted",
        message: "#" + taskId,
        severity: "warning",
      });
      return taskId;
    } catch (e) {
      state.dom.toast({
        severity: "error",
        title: "delete failed",
        message: e.message || String(e),
      });
      return null;
    } finally {
      opRelease(state, "delete:" + taskId);
    }
  }

  async function setKind(state, rest, taskId, kind) {
    /* PATCH /tasks/{id} {"kind": …} — re-type a not-yet-started task
     * (the MCP set_kind rule: no re-advance, only the queue position
     * may change). */
    if (!opClaim(state, "kind:" + taskId)) { return null; }
    try {
      var payload = await rest("PATCH", "/tasks/" + taskId, { kind: kind });
      mergeTask(state, payload.task);
      state.dom.toast({
        title: "task re-typed",
        message: "#" + taskId + " → " + kind,
        severity: "information",
      });
      return payload.task;
    } catch (e) {
      state.dom.toast({
        severity: "error",
        title: "retype failed",
        message: e.message || String(e),
      });
      return null;
    } finally {
      opRelease(state, "kind:" + taskId);
    }
  }

  async function stopRun(state, rest, taskId) {
    /* POST /tasks/{id}/stop — the soft ESC stop: the run is aborted,
     * the task KEEPS its active/testing status (not a cancel) and the
     * "press Ctrl+R to resume" service event lands in its chat. The
     * server response carries the refreshed summary (unfinished: true). */
    if (!opClaim(state, "stop:" + taskId)) { return null; }
    try {
      var payload = await rest("POST", "/tasks/" + taskId + "/stop", null);
      mergeTask(state, payload.task);
      state.dom.toast({
        title: "run stopped",
        message: "#" + taskId + " — nudge to resume",
        severity: "warning",
      });
      return payload.task;
    } catch (e) {
      state.dom.toast({
        severity: "error",
        title: "stop failed",
        message: e.message || String(e),
      });
      return null;
    } finally {
      opRelease(state, "stop:" + taskId);
    }
  }

  async function nudgeRun(state, rest, taskId) {
    /* POST /tasks/{id}/nudge — the Ctrl+R semantics: the hung or
     * stalled run is aborted and restarted in place (the server's
     * `_nudge_run`, the stall-watchdog move); the task's status does
     * not change. A 409 ("nothing to restart") degrades into an error
     * toast like every other control op. */
    if (!opClaim(state, "nudge:" + taskId)) { return null; }
    try {
      var payload = await rest("POST", "/tasks/" + taskId + "/nudge", null);
      mergeTask(state, payload.task);
      state.dom.toast({
        title: "run restarted",
        message: "#" + taskId + " — resuming from where it stopped",
        severity: "information",
      });
      return payload.task;
    } catch (e) {
      state.dom.toast({
        severity: "error",
        title: "nudge failed",
        message: e.message || String(e),
      });
      return null;
    } finally {
      opRelease(state, "nudge:" + taskId);
    }
  }

  async function setDeps(state, rest, taskId, deps) {
    /* PATCH /tasks/{id} {"depends_on": […]} — the FULL replacement
     * array (the endpoint's contract, shared with the MCP edit_task):
     * the manager validates existence and cycle-freedom, a 400/409
     * degrades into an error toast like every other control op. */
    if (!opClaim(state, "deps:" + taskId)) { return null; }
    try {
      var payload = await rest("PATCH", "/tasks/" + taskId, {
        depends_on: deps || [],
      });
      mergeTask(state, payload.task);
      var shown = (payload.task.depends_on || [])
        .map(function (d) { return "#" + d; })
        .join(", ");
      state.dom.toast({
        title: "deps updated",
        message: "#" + taskId + " depends on " + (shown || "(nothing)"),
        severity: "information",
      });
      return payload.task;
    } catch (e) {
      state.dom.toast({
        severity: "error",
        title: "deps failed",
        message: e.message || String(e),
      });
      return null;
    } finally {
      opRelease(state, "deps:" + taskId);
    }
  }

  function addDep(state, rest, taskId, depId) {
    /* The picker's add: the full array is recomputed from the merged
     * summary — self and already-listed ids never reach the PATCH
     * (the picker filters them out too, this is the belt to the
     * braces). */
    var t = state.tasksById[taskId];
    if (!t || !depId || depId === taskId) { return Promise.resolve(null); }
    var deps = (t.depends_on || []).slice();
    if (deps.indexOf(depId) >= 0) { return Promise.resolve(null); }
    deps.push(depId);
    return setDeps(state, rest, taskId, deps);
  }

  // -- dep picker (the header's add-dependency dialog) ------------------------------

  /* The header's dep button opens a small modal listing the loaded
   * task list MINUS the ineligible candidates: the task itself, the
   * already-listed dependencies, and every completed or on-hold task
   * (a dependency on a finished or held task would stall the chain).
   * "add" runs the SAME addDep path the old inline combobox used —
   * one PATCH with the full recomputed depends_on array. */

  function openDepPicker(state) {
    if (!state.selected) { return state; }
    state.depPicker = { open: true, task: state.selected };
    state.dom.renderDepPicker(state);
    return state;
  }

  function closeDepPicker(state) {
    var wasOpen = state.depPicker && state.depPicker.open;
    state.depPicker = { open: false, task: null };
    if (wasOpen) { state.dom.renderDepPicker(state); }
    return state;
  }

  async function saveDepPicker(state, rest) {
    /* The picker's save: the select's current value ("" = nothing
     * picked, no request). A successful add closes the picker, a
     * failure leaves it open over the error toast. */
    var pick = state.depPicker;
    if (!pick.open || !pick.task) { return null; }
    var select = document.getElementById("dep-picker-select");
    var depId = select ? select.value : "";
    if (!depId) { return null; }
    var added = await addDep(state, rest, pick.task, depId);
    if (added) { closeDepPicker(state); }
    return added;
  }

  function removeDep(state, rest, taskId, depId) {
    /* The per-row × button: drop ONE id, PATCH the rest. */
    var t = state.tasksById[taskId];
    if (!t) { return Promise.resolve(null); }
    var deps = (t.depends_on || []).filter(function (d) { return d !== depId; });
    return setDeps(state, rest, taskId, deps);
  }

  // -- the task-condition editor (the header's Edit dialog) -------------------------

  /* The TUI Ctrl+E analog (action_edit_task): the toolbar's edit button
   * (hold/draft ONLY — the toolbarPlan gate) opens the #task-edit-modal
   * seeded from GET /tasks/{id}: the ORIGINAL condition is the first
   * still-queued pending_input entry (the TUI's merged view of every
   * queued comment is deliberately not reproduced — the web edit
   * rewrites the source text). Save PATCHes /tasks/{id} {"text": …} —
   * the server's edit_task replaces the whole condition and re-derives
   * the title, so a success also refetches the header strip. Cancel /
   * × / backdrop discard without a request. */

  function originalCondition(payload) {
    /* The first non-empty pending_input text of the GET /tasks/{id}
     * detail payload — the task's source condition. The MCP get_task
     * shape (the detail surface reuses it wholesale) nests the entries
     * under `items` ({count, items: [{at, text}, …]}); a flat array
     * (defensive: older/odd payloads) is read as-is. */
    var pending = (payload && payload.pending_input) || [];
    var entries = Array.isArray(pending) ? pending : pending.items || [];
    for (var i = 0; i < entries.length; i++) {
      if (entries[i] && typeof entries[i].text === "string" && entries[i].text) {
        return entries[i].text;
      }
    }
    return "";
  }

  function openEditTask(state, rest, taskId) {
    /* Fetch the detail, then open the modal seeded with the original
     * condition. A failed fetch degrades into an error toast (no
     * half-open dialog); a superseded selection (the user moved on
     * mid-flight) discards the response. */
    if (!taskId || !rest) { return Promise.resolve(state); }
    return rest("GET", "/tasks/" + taskId, null).then(
      function (payload) {
        if (state.selected !== taskId) { return state; }
        state.taskEdit = {
          open: true,
          task: taskId,
          text: originalCondition(payload),
        };
        state.dom.renderTaskEdit(state);
        return state;
      },
      function (e) {
        state.dom.toast({
          severity: "error",
          title: "edit failed",
          message: e.message || String(e),
        });
        return state;
      }
    );
  }

  function closeEditTask(state) {
    var wasOpen = state.taskEdit && state.taskEdit.open;
    state.taskEdit = { open: false, task: null, text: "" };
    if (wasOpen) { state.dom.renderTaskEdit(state); }
    return state;
  }

  async function setCondition(state, rest, taskId, text) {
    /* PATCH /tasks/{id} {"text": …} — the condition rewrite of
     * edit_task (the whole condition is replaced; the title is
     * re-derived server-side → the header strip refetches). */
    if (!opClaim(state, "edit:" + taskId)) { return null; }
    try {
      var payload = await rest("PATCH", "/tasks/" + taskId, { text: text });
      mergeTask(state, payload.task);
      state.dom.toast({
        title: "condition updated",
        message: "#" + taskId + " condition rewritten",
        severity: "information",
      });
      loadHeader(state, rest, taskId);
      return payload.task;
    } catch (e) {
      state.dom.toast({
        severity: "error",
        title: "edit failed",
        message: e.message || String(e),
      });
      return null;
    } finally {
      opRelease(state, "edit:" + taskId);
    }
  }

  async function saveEditTask(state, rest) {
    /* The editor's save: the textarea's current value (blank = keep the
     * dialog open — edit_task's empty-text no-op rule, the caller never
     * wipes the condition by accident). A successful save closes the
     * dialog, a failure leaves it open over the error toast. */
    var ed = state.taskEdit;
    if (!ed || !ed.open || !ed.task) { return null; }
    var box = document.getElementById("task-edit-text");
    var text = box ? String(box.value || "").trim() : "";
    if (!text) { return null; }
    var saved = await setCondition(state, rest, ed.task, text);
    if (saved) { closeEditTask(state); }
    return saved;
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
    var tasksEl = document.getElementById("tasks");
    var inputRowEl = document.getElementById("task-input-row");
    var depsEl = document.getElementById("task-deps");
    var depsListEl = document.getElementById("task-deps-list");
    var depPickerEl = document.getElementById("dep-picker");
    var depPickerSelectEl = document.getElementById("dep-picker-select");
    var createDepsListEl = document.getElementById("task-create-deps-list");
    var createDepAddEl = document.getElementById("task-create-dep-add");
    // The create panel's goal binding select (the fresh new-task form's
    // Ctrl+L parity — the id rides the POST /tasks payload).
    var createGoalSelectEl = document.getElementById("task-create-goal-select");
    var confirmLayerEl = document.getElementById("confirm-layer");
    var confirmTextEl = document.getElementById("confirm-text");
    var confirmOkEl = document.getElementById("confirm-ok");
    var confirmCancelEl = document.getElementById("confirm-cancel");
    var todoPanelEl = document.getElementById("todo-panel");
    var todoTitleEl = document.getElementById("todo-title");
    var todoListEl = document.getElementById("todo-list");
    // The pending clarification's answer block (above the input row;
    // everything inside renders fresh per renderClarify — only the
    // shell is static markup).
    var clarifyPanelEl = document.getElementById("clarify-panel");
    var goalsEl = document.getElementById("goals");
    // The «Goals» / «Principles» sections' shells (the static section +
    // head elements renderGoals / renderPrinciples keep synced: the
    // empty/collapsed classes and the head chevron).
    var goalsSectionEl = document.getElementById("goals-section");
    var goalsHeadEl = document.getElementById("goals-head");
    var principlesSectionEl = document.getElementById("principles-section");
    var principlesHeadEl = document.getElementById("principles-head");
    var principlesEl = document.getElementById("principles");
    // The status bar: the bottom grid row of #app (one line of setting
    // indicators; the chips + separators are rendered fresh per update).
    var statusbarEl = document.getElementById("statusbar");
    var createPanelEl = document.getElementById("task-create-panel");
    var newOpenBtnEl = document.getElementById("task-new-open");
    // The task-header strip + the context/goal modals (every lookup
    // tolerates a missing element — the node DOM shim simply omits what
    // a scenario does not exercise).
    var headerEl = document.getElementById("task-header");
    var thKindEl = document.getElementById("th-kind");
    var thIdEl = document.getElementById("th-id");
    var thTitleEl = document.getElementById("th-title");
    var thCreatedEl = document.getElementById("th-created");
    var thStatusEl = document.getElementById("th-status");
    var thTimerEl = document.getElementById("th-timer");
    var thCtxEl = document.getElementById("th-ctx");
    var thGoalRowEl = document.getElementById("th-goal-row");
    var thGoalEl = document.getElementById("th-goal");
    var thGoalDotEl = document.getElementById("th-goal-dot");
    var thBranchEl = document.getElementById("th-branch");
    var thRoundsEl = document.getElementById("th-rounds");
    var thCostEl = document.getElementById("th-cost");
    // The header strip's action toolbar (the context-dependent ops that
    // replaced the sidebar's per-row buttons + the bottom ops panel).
    var tbHoldEl = document.getElementById("tb-hold");
    var tbMergeEl = document.getElementById("tb-merge");
    var tbStopEl = document.getElementById("tb-stop");
    var tbNudgeEl = document.getElementById("tb-nudge");
    var tbCancelEl = document.getElementById("tb-cancel");
    var tbDoneEl = document.getElementById("task-done");
    var tbDeleteEl = document.getElementById("task-delete");
    var tbRetypeEl = document.getElementById("task-retype");
    var tbRetypeKindEl = document.getElementById("task-retype-kind");
    var tbEditEl = document.getElementById("task-edit");
    var taskEditEl = document.getElementById("task-edit-modal");
    var taskEditTextEl = document.getElementById("task-edit-text");
    var ctxModalEl = document.getElementById("ctx-modal");
    var ctxTitleEl = document.getElementById("ctx-modal-title");
    var ctxTabsEl = document.getElementById("ctx-tabs");
    var ctxBodyEl = document.getElementById("ctx-body");
    // The statistics modal (the header's chart button): the shell +
    // the tab strip + the body the two tab renderers rebuild.
    var statsModalEl = document.getElementById("stats-modal");
    var statsTitleEl = document.getElementById("stats-modal-title");
    var statsTabsEl = document.getElementById("stats-tabs");
    var statsBodyEl = document.getElementById("stats-body");
    var goalPickerEl = document.getElementById("goal-picker");
    var goalPickerSelectEl = document.getElementById("goal-picker-select");
    // The task-search dialog (the magnifier button's modal): the shell +
    // the results list, plus the filter controls the dialog hosts (the
    // same ids the old inline #task-filters block carried).
    var taskSearchModalEl = document.getElementById("task-search-modal");
    var taskSearchResultsEl = document.getElementById("task-search-results");
    var searchTextInputEl = document.getElementById("task-filter-text");
    var searchStatusSelEl = document.getElementById("task-filter-status");
    var searchKindSelEl = document.getElementById("task-filter-kind");
    var confirmReturnFocus = null;
    var handles = {};
    // The merge screen's adapter (merge.js owns its elements and its
    // renderer; a missing module degrades to a no-op render).
    var mergeAdapter = mergeMod ? mergeMod.mergeDom() : null;
    // The settings screen's adapter (settings.js, same discipline).
    var settingsAdapter = settingsMod ? settingsMod.settingsDom() : null;

    function el(tag, cls, text) {
      var node = document.createElement(tag);
      if (cls) { node.className = cls; }
      if (text) { node.textContent = text; }
      return node;
    }

    /* Stick-to-bottom: streaming blocks append/extend under the view,
     * so a reader parked at the bottom of the #timeline must stay
     * there; a reader scrolled up must NOT be yanked down. All three
     * geometry reads tolerate a DOM shim without scroll properties
     * (headless tests): unknown numbers simply report "not pinned". */
    function timelinePinned() {
      var sh = timeline.scrollHeight;
      var st = timeline.scrollTop;
      var ch = timeline.clientHeight;
      if (typeof sh !== "number" || typeof st !== "number" || typeof ch !== "number") {
        return false;
      }
      return sh - st - ch < 40;
    }

    function timelinePinToBottom() {
      if (typeof timeline.scrollTop !== "number") { return; }
      timeline.scrollTop = timeline.scrollHeight;
    }

    /* Runs a DOM mutation, then restores the bottom pin if the user
     * was at (or near) the bottom before it. */
    function withTimelinePin(fn) {
      var pinned = timelinePinned();
      fn();
      if (pinned) { timelinePinToBottom(); }
    }

    function handle(block) {
      var hd = handles[block.id];
      if (!hd) {
        var collapsible = isCollapsible(block);
        var root = el("article", blockClass(block));
        /* Assistant blocks are PLAIN TEXT (live stream and history
         * alike): no head strip at all — the label row serves nothing
         * on a non-collapsible block. The user block KEEPS a head row,
         * minus the "USER" label (dropped in 74383cc): the timestamp
         * chip always, plus the task title on the feed's starter
         * message only (renderTimeline stamps block.head there); no
         * title AND no timestamp in the data → no row at all. Only
         * collapsible kinds (thinking / tool call) keep the full
         * labeled head. */
        var kind = block.kind || "assistant";
        var body = null;
        if (kind === "user") {
          if (block.head || block.at) {
            var uhead = el("div", "block-head");
            if (block.head) {
              uhead.appendChild(el("span", "block-title", block.head));
            }
            if (block.at) {
              uhead.appendChild(el("span", "block-time", block.at));
            }
            root.appendChild(uhead);
          }
        } else if (kind !== "assistant") {
          var head = el("div", "block-head");
          /* System event blocks carry NO title text: the "event" label
           * read as noise in the timeline (the block's look already
           * separates it — headless tone, near-invisible border). The
           * timestamp chip, when present, still fills the head row;
           * with neither a label nor a clock the row is skipped. */
          if (kind !== "system") {
            head.appendChild(
              el("span", "block-title", block.head || kindLabel(block.kind))
            );
          }
          var preview = null;
          if (collapsible) {
            preview = el("span", "block-preview");
            syncPreview(block, preview);
            head.appendChild(preview);
            head.addEventListener("click", function () {
              blockOpen[block.id] = !blockOpen[block.id];
              root.className = blockClass(block);
              syncPreview(block, preview);
            });
          }
          if (block.at) { head.appendChild(el("span", "block-time", block.at)); }
          if (kind !== "system" || block.at) { root.appendChild(head); }
        }
        body = el("div", "block-text");
        root.appendChild(body);
        timeline.appendChild(root);
        hd = handles[block.id] = { root: root, body: body, preview: preview };
      }
      return hd;
    }

    function renderDeps(state) {
      /* The selected task's dependency editor, living IN the task
       * header strip (#th-deps): one chip per current depends_on id
       * ("#id title" + a × remove button stamped with the op action).
       * The LIST is visible only while dependencies exist (an empty
       * strip carries just the dep button — no placeholder row); the
       * add flow moved into the #dep-picker modal (renderDepPicker).
       * Candidates come from the already-loaded list, same source as
       * before, no extra fetch. */
      if (!depsListEl) { return; }
      var t = state.tasksById[state.selected];
      while (depsListEl.children.length) {
        depsListEl.removeChild(depsListEl.children[depsListEl.children.length - 1]);
      }
      var hasDeps = !!(t && t.depends_on && t.depends_on.length);
      depsListEl.hidden = !hasDeps;
      if (hasDeps) {
        t.depends_on.forEach(function (dep) {
          var depTask = state.tasksById[dep];
          var chip = el("li", "th-dep-chip");
          chip.appendChild(el("span", "dep-label",
            "#" + dep + (depTask && depTask.title ? " " + depTask.title : "")));
          var btn = el("button", "task-op dep-remove", "×");
          btn.action = { op: "dep-remove", task: t.id, dep: dep };
          chip.appendChild(btn);
          depsListEl.appendChild(chip);
        });
      }
      if (depsEl) {
        // The right column (#task-deps) is an ALWAYS-EMPTY placeholder
        // under the future «running task info» block, but it keeps the
        // old show/hide discipline: .active = a task is selected
        // (renderDeps's own rule), .hidden = the header's #deps-toggle
        // collapsed the column — a re-render preserves it, the toggle
        // is the only writer.
        var cls = [];
        if (t) { cls.push("active"); }
        if (state.depsHidden) { cls.push("hidden"); }
        depsEl.className = cls.join(" ");
      }
    }

    function renderCreateDeps(state) {
      /* The create panel's dependency picker: the local selection list
       * (state.createDeps — ids chosen BEFORE the POST /tasks, one row
       * per id with a × remove button) plus an add-picker over the
       * already-loaded task list (the picked ids excluded). Rendered
       * on view switches (renderCreate) and task-list updates
       * (renderTasks) — the options always mirror the freshest list.
       * Same minimal element surface as every other renderer here. */
      if (createDepsListEl) {
        while (createDepsListEl.children.length) {
          createDepsListEl.removeChild(
            createDepsListEl.children[createDepsListEl.children.length - 1]
          );
        }
        var picked = state.createDeps || [];
        if (!picked.length) {
          createDepsListEl.appendChild(
            el("li", "dep-empty", "(no dependencies)")
          );
        }
        picked.forEach(function (dep) {
          var depTask = state.tasksById[dep];
          var row = el("li", "dep-row");
          row.appendChild(el("span", "dep-label",
            "#" + dep + (depTask && depTask.title ? " " + depTask.title : "")));
          var btn = el("button", "task-op dep-remove", "×");
          btn.action = { op: "create-dep-remove", dep: dep };
          row.appendChild(btn);
          createDepsListEl.appendChild(row);
        });
      }
      if (createDepAddEl) {
        while (createDepAddEl.children.length) {
          createDepAddEl.removeChild(
            createDepAddEl.children[createDepAddEl.children.length - 1]
          );
        }
        var placeholder = el("option", "", "add dependency…");
        placeholder.value = "";
        createDepAddEl.appendChild(placeholder);
        var chosen = state.createDeps || [];
        state.tasks.forEach(function (c) {
          if (chosen.indexOf(c.id) >= 0) { return; }
          var opt = el("option", "",
            "#" + c.id + " " + (c.title || "(untitled)"));
          opt.value = c.id;
          createDepAddEl.appendChild(opt);
        });
      }
    }

    function renderCreateGoal(state) {
      /* The create panel's goal binding (the TUI Ctrl+L parity — a
       * goal can be picked only on the FRESH new-task form, never
       * re-linked on an existing task): one select over the loaded
       * sidebar goal tree, "(no goal)" first. Candidates mirror the
       * TUI's GoalAssignPicker: every goal except ARCHIVED (a done
       * goal stays pickable — creating a task under it re-opens the
       * goal). The selection lives in state.createGoalId (set by the
       * select's change listener, cleared on open/success); a re-render
       * clamps it when the goal has disappeared from the tree. A
       * missing select (the DOM shim of a scenario that does not
       * exercise the panel) degrades to a no-op. */
      if (!createGoalSelectEl) { return; }
      while (createGoalSelectEl.children.length) {
        createGoalSelectEl.removeChild(
          createGoalSelectEl.children[createGoalSelectEl.children.length - 1]
        );
      }
      var none = el("option", "", "(no goal)");
      none.value = "";
      createGoalSelectEl.appendChild(none);
      flattenGoals(state.goals, []).forEach(function (g) {
        if (g.status === "archived") { return; }
        var opt = el("option", "", "#" + g.id + " " + (g.title || "(untitled)"));
        opt.value = g.id;
        createGoalSelectEl.appendChild(opt);
      });
      var chosen = state.createGoalId || "";
      var ids = Array.prototype.map.call(createGoalSelectEl.children, function (o) {
        return o.value;
      });
      if (chosen && ids.indexOf(chosen) < 0) { chosen = ""; }
      createGoalSelectEl.value = chosen;
      state.createGoalId = chosen;
    }

    function goalRows(nodes, depth, out) {
      /* The display tree → flat rows with their nesting depth (the
       * same walk settings.js's flattenGoals does for the editable
       * copy; children arrive nested from GET /goals). */
      (nodes || []).forEach(function (g) {
        out.push({ goal: g, depth: depth });
        goalRows(g.children, depth + 1, out);
      });
      return out;
    }

    function syncCatHead(headEl, collapsed) {
      /* The ▾/▸ chevron of a section head (the goals/principles heads
       * are STATIC markup; the task-category heads are rebuilt each
       * render and carry their chevron inline). A missing head or a
       * head without the chevron span (older markup) degrades to a
       * no-op. */
      if (!headEl) { return; }
      var ch = headEl.getElementsByClassName("cat-chevron")[0];
      if (ch) { ch.textContent = collapsed ? "▸" : "▾"; }
    }

    function sideUtilRow(cls, text, op) {
      /* A TUI-parity utility row of a sidebar registry section («→ all
       * goals…» / «+ add goal» / «→ all principles…»): a dim action
       * line, no badges — the click dispatches through the shared
       * .action walk in the section's wiring. */
      var li = el("li", cls);
      li.action = { op: op };
      li.appendChild(el("span", "goal-util-label", text));
      return li;
    }

    function renderGoals(state) {
      /* The sidebar's «Goals» section: one read-only row per goal of
       * the display tree (title + type/status badges, depth-classes
       * for the nesting indentation). No op buttons — editing lives
       * on the settings screen; the row carries a `goal-open` action
       * the wiring routes there. The section is NEVER hidden (the
       * TUI's never-hidden GOALS block — sidebar_view.py): an EMPTY
       * registry keeps the head + the "+ add goal" row visible, so
       * the first goal is creatable from the sidebar; the collapsed
       * state comes from the session-scoped state.catsCollapsed.
       *
       * Under the tree — the TUI-parity utility rows (the
       * sidebar_view's "→ all goals…" / "+ add goal" pair): "all
       * goals" routes to the settings screen's goals tab (the full
       * registry list), "add goal" opens the same tab focused on the
       * creation form. The tree rows render first, exactly as
       * before; "→ all goals…" is gated on a non-empty tree (the
       * TUI gates it on the registry), "+ add goal" renders ALWAYS. */
      if (!goalsEl) { return; }
      while (goalsEl.children.length) {
        goalsEl.removeChild(goalsEl.children[goalsEl.children.length - 1]);
      }
      var rows = goalRows(state.goals, 0, []);
      var collapsed = !!state.catsCollapsed.goals;
      if (goalsSectionEl) {
        goalsSectionEl.className = collapsed ? "collapsed" : "";
      }
      syncCatHead(goalsHeadEl, collapsed);
      rows.forEach(function (row) {
        var g = row.goal;
        var li = el("li", "goal depth-" + row.depth);
        li.action = { op: "goal-open" };
        li.appendChild(el("span", "goal-title",
          "#" + g.id + " " + (g.title || "(untitled)")));
        li.appendChild(el("span", "badge", g.type || "idea"));
        li.appendChild(el("span", "badge goal-status", g.status || "active"));
        goalsEl.appendChild(li);
      });
      // The utility rows sit under the tree (the TUI layout: both are
      // members of the expanded section, below the goal lines).
      // "→ all goals…" is gated on a non-empty tree exactly like the
      // TUI (sidebar_view gates it on the registry); "+ add goal"
      // renders ALWAYS — otherwise the first goal would be
      // uncreatable from the sidebar (the GoalScreen would be
      // unreachable with an empty registry).
      if (rows.length) {
        goalsEl.appendChild(
          sideUtilRow("goal-util goal-open-row", "→ all goals…", "goal-open"));
      }
      goalsEl.appendChild(
        sideUtilRow("goal-util goal-add-row", "+ add goal", "goal-add"));
      // The create panel's goal select mirrors the fresh tree too (a
      // goals_changed frame must not leave a stale option list in the
      // open form).
      renderCreateGoal(state);
    }

    function renderPrinciples(state) {
      /* The sidebar's «Principles» section: one read-only row per
       * principle of the registry (title + lifecycle status badge, no
       * op buttons — editing lives in the principles window, opened
       * by the «→ all principles…» utility row under the listing).
       * Seeded by loadSidebarPrinciples (GET
       * /principles at boot) and kept live by the principles_changed
       * WS frames. An EMPTY listing hides the whole section (the
       * utility row is gated on the registry, exactly like the goals'
       * «→ all goals…»); the collapsed state comes from
       * state.catsCollapsed. */
      if (!principlesEl) { return; }
      while (principlesEl.children.length) {
        principlesEl.removeChild(
          principlesEl.children[principlesEl.children.length - 1]
        );
      }
      var list = state.principles || [];
      var collapsed = !!state.catsCollapsed.principles;
      if (principlesSectionEl) {
        principlesSectionEl.className =
          (list.length ? "" : "empty") + (collapsed ? " collapsed" : "");
      }
      syncCatHead(principlesHeadEl, collapsed);
      list.forEach(function (p) {
        var li = el("li", "principle");
        li.appendChild(el("span", "prin-title", p.title || p.id));
        li.appendChild(el("span", "badge prin-status", p.status || "proposed"));
        principlesEl.appendChild(li);
      });
      if (list.length) {
        principlesEl.appendChild(
          sideUtilRow("principle-util prin-open-row",
            "→ all principles…", "principles-open"));
      }
    }

    // The status categories of the sidebar task list, in display order
    // (the set mirrors the old status filter select); a task whose
    // status is not in the set falls into the trailing «other»
    // category so nothing ever silently disappears.
    var TASK_CATS = [
      "queued", "draft", "hold", "active",
      "testing", "completed", "clarification",
    ];

    function taskCat(t) {
      /* The category key of one task row: the display status (the hold
       * flag wins, same as the row's status chip) mapped onto
       * TASK_CATS, «other» for anything unknown. */
      var s = t.hold ? "hold" : (t.status || "?");
      return TASK_CATS.indexOf(s) >= 0 ? s : "other";
    }

    function renderTasks(state) {
      /* The sidebar's task list as collapsible STATUS CATEGORIES: one
       * .side-cat section per category that has tasks after the
       * filters — an EMPTY category is absent from the DOM entirely.
       * Each header (a .cat-head) stamps a `cat-toggle` action the
       * #tasks delegation routes to the shared collapse state
       * (state.catsCollapsed, session-scoped) and carries the ▾/▸
       * chevron. The rows themselves are unchanged. */
      if (!tasksEl) { return; }
      while (tasksEl.children.length) {
        tasksEl.removeChild(tasksEl.children[tasksEl.children.length - 1]);
      }
      var shown = visibleTasks(state);
      if (!shown.length && sidebarFiltersActive(state)) {
        // Explicit empty-state: the sidebar's own filters (the
        // server-side status/kind params) hid everything — the search
        // dialog's text query never empties the sidebar (a plain empty
        // backlog stays silent, as before the filters existed).
        tasksEl.appendChild(el("div", "tasks-empty", "no tasks match the filters"));
      }
      var groups = {};
      shown.forEach(function (t) {
        var cat = taskCat(t);
        (groups[cat] = groups[cat] || []).push(t);
      });
      TASK_CATS.concat(["other"]).forEach(function (cat) {
        var list = groups[cat];
        if (!list || !list.length) { return; } // empty → no section at all
        var collapsed = !!state.catsCollapsed[cat];
        var sec = el("section", "side-cat cat-" + cat +
          (collapsed ? " collapsed" : ""));
        var head = el("div", "side-sec-head cat-head");
        head.action = { op: "cat-toggle", cat: cat };
        head.appendChild(el("span", "cat-chevron", collapsed ? "▸" : "▾"));
        head.appendChild(el("span", "cat-title", cat));
        var ul = el("ul", "cat-list");
        list.forEach(function (t) { ul.appendChild(taskRow(state, t)); });
        sec.appendChild(head);
        sec.appendChild(ul);
        tasksEl.appendChild(sec);
      });
      if (inputRowEl) {
        inputRowEl.className = state.selected ? "active" : "";
      }
      renderDeps(state);
      renderCreateDeps(state);
    }

    function taskRow(state, t) {
      /* One task row (id, title, status chip, the clarification/pending
       * badges) — moved out of renderTasks when the flat list became
       * categories. The context-dependent action buttons live in the
       * header strip's #task-toolbar now; the ONE per-row exception is
       * the queued task's move pair (▲/▼): the manual queue reorder is
       * positional — it must sit ON the row it moves (the TUI's
       * Ctrl+Up/Down over the same manager move; a click never selects
       * the row). */
      var cls = "task status-" + (t.status || "?") +
        (t.hold ? " hold" : "") +
        (t.has_clarification ? " needs-input" : "") +
        (t.pending_input_count ? " pending-input" : "") +
        (t.blocking_dependencies && t.blocking_dependencies.length ? " blocked" : "") +
        (t.id === state.selected ? " selected" : "");
      var row = el("li", cls);
      row.action = { op: "select", task: t.id };
      /* Two-line layout: line 1 = kind letter + #id + status chip +
       * badges, line 2 = the title. Kind letter before the #id (R/F/B),
       * colored like the TUI search dialog palette: bug red, research
       * yellow, feature (and any other kind) green. */
      var line = el("div", "task-line");
      var kind = t.kind || "feature";
      var kindLetter = kind === "bug" ? "B" : kind === "research" ? "R" : "F";
      line.appendChild(el("span", "task-kind kind-" + kind, kindLetter));
      line.appendChild(el("span", "task-id", "#" + t.id));
      line.appendChild(el("span", "task-status", t.hold ? "hold" : (t.status || "?")));
      if (t.has_clarification) {
        line.appendChild(el("span", "badge", "needs input"));
      } else if (t.pending_input_count) {
        line.appendChild(el("span", "badge", t.pending_input_count + " queued"));
      }
      if (t.status === "queued") {
        // The move pair (the TUI Ctrl+Up/Down parity): up = away from
        // execution (up the queue section), down = closer to it. Both
        // stay rendered at the queue edges — an impossible move is the
        // server's 409 with the TUI toast's reason (the MCP discipline:
        // the refusal explains itself instead of hiding the button).
        var upBtn = el("button", "task-op row-move", "▲");
        upBtn.title = "Move up (away from execution)";
        upBtn.action = { op: "move-up", task: t.id };
        line.appendChild(upBtn);
        var downBtn = el("button", "task-op row-move", "▼");
        downBtn.title = "Move down (closer to execution)";
        downBtn.action = { op: "move-down", task: t.id };
        line.appendChild(downBtn);
      }
      row.appendChild(line);
      row.appendChild(el("span", "task-title", t.title || "(untitled)"));
      return row;
    }

    var ACT_ROLE_LABEL = {
      user: "user",
      assistant: "assistant",
      reasoning: "thinking",
      "tool-call": "tool call",
      system: "event",
    };

    function renderTodos(state) {
      /* The selected task's checklist: visibility (hidden without a
       * selection AND with an empty checklist — no "todos 0/0" shell
       * for a task that never got todos), the "todos N/N" counter
       * header and one row per item — done items in the .done class
       * (strike-through-dim, the TUI panel's rendering), open ones
       * normal. Same minimal element surface as every other renderer
       * here. */
      if (!todoPanelEl) { return; }
      var todos = state.todos || [];
      var on = !!state.todosTask && todos.length > 0;
      todoPanelEl.hidden = !on;
      var done = 0;
      todos.forEach(function (t) { if (t.done) { done += 1; } });
      if (todoTitleEl) {
        todoTitleEl.textContent = on
          ? "todos " + done + "/" + todos.length
          : "todos";
      }
      if (!todoListEl) { return; }
      while (todoListEl.children.length) {
        todoListEl.removeChild(todoListEl.children[todoListEl.children.length - 1]);
      }
      if (!on) { return; }
      todos.forEach(function (item) {
        var row = el("li", "todo" + (item.done ? " done" : ""));
        row.appendChild(el("span", "todo-mark", item.done ? "✓" : "○"));
        row.appendChild(el("span", "todo-text", item.text));
        todoListEl.appendChild(row);
      });
    }

    function renderClarify(state) {
      /* The pending clarification's interactive answer block (the
       * structured-answers surface over the /header payload + the
       * `clarification` WS frame): one row per question — the clickable
       * options (pick/fill buttons, checkbox-like toggles for the
       * multiple-choice questions), one free-text line per
       * package/multiple question and the send button for
       * package/multiple submissions. A single non-multiple question
       * keeps the TUI's flat flow: the click sends the answer
       * immediately (the plain input row below stays for the free-text
       * override). Same minimal element surface as every other
       * renderer here. */
      if (!clarifyPanelEl) { return; }
      while (clarifyPanelEl.children.length) {
        clarifyPanelEl.removeChild(
          clarifyPanelEl.children[clarifyPanelEl.children.length - 1]
        );
      }
      var questions = state.clarify && state.clarify.questions;
      var on = !!(
        state.clarifyTask &&
        state.clarifyTask === state.selected &&
        questions &&
        questions.length
      );
      clarifyPanelEl.hidden = !on;
      if (!on) { return; }
      var packaged = questions.length > 1;
      questions.forEach(function (q, qi) {
        var opts = clarifyCombined(q);
        var row = el("div", "clarify-q");
        row.appendChild(el("div", "clarify-qtext",
          (packaged ? qi + 1 + ". " : "") + q.question +
          (q.multiple ? " (any number apply)" : "")));
        opts.forEach(function (opt, oi) {
          // The agent's own proposals render after the plain options,
          // with a ★ — indices continue (the TUI's starred block).
          var star = oi >= (q.options || []).length;
          if (q.multiple) {
            var selected = (state.clarifyMulti[qi] || []).indexOf(oi) >= 0;
            var cb = el("label",
              "clarify-opt clarify-check" + (selected ? " checked" : "") +
              (star ? " proposal" : ""));
            cb.action = { op: "clarify-check", q: qi, o: oi };
            cb.appendChild(el("span", "clarify-box", selected ? "☑" : "☐"));
            cb.appendChild(el("span", "clarify-opt-text",
              (star ? "★ " : "") + opt));
            row.appendChild(cb);
          } else {
            var btn = el("button", "clarify-opt" + (star ? " proposal" : ""),
              (star ? "★ " : "▸ ") + opt);
            // A package's click fills the question's line (the send
            // button submits all the lines as ONE input); a single
            // question's click sends the answer NOW.
            btn.action = {
              op: packaged ? "clarify-fill" : "clarify-pick",
              q: qi, o: oi,
            };
            row.appendChild(btn);
          }
        });
        if (q.multiple) {
          row.appendChild(el("div", "clarify-hint",
            "multiple choices allowed — toggle every option you need " +
            "(click again to unselect); nothing selected means " +
            "\u201cnone of them\u201d"));
        }
        if (packaged || q.multiple) {
          var input = document.createElement("input");
          input.className = "clarify-line";
          input.id = "clarify-line-" + qi;
          input.placeholder = q.multiple
            ? "free text overrides the toggles…"
            : "or type the answer…";
          input.value =
            state.clarifyPicks[qi] != null ? state.clarifyPicks[qi] : "";
          row.appendChild(input);
        }
        clarifyPanelEl.appendChild(row);
      });
      if (packaged || questions.some(function (q) { return q.multiple; })) {
        var sendBtn = el("button", "clarify-send", "send answers");
        sendBtn.action = { op: "clarify-send", task: state.clarifyTask };
        clarifyPanelEl.appendChild(sendBtn);
      }
    }

    function renderToolbar(header) {
      /* The action toolbar of the header strip: visibility per the
       * toolbarPlan matrix, the hold button's label swap and the
       * .action stamps (the confirm-dialog focus discipline + the
       * headless tests' dispatch walk — every visible button carries
       * its op + task). */
      if (!header) { return; }
      var plan = toolbarPlan(header);
      if (tbHoldEl) {
        tbHoldEl.hidden = !plan.hold;
        tbHoldEl.textContent = plan.hold || "hold";
        tbHoldEl.action = plan.hold
          ? { op: "tb-hold", task: header.task } : null;
      }
      if (tbMergeEl) {
        tbMergeEl.hidden = !plan.merge;
        tbMergeEl.action = plan.merge
          ? { op: "tb-merge", task: header.task } : null;
      }
      if (tbStopEl) {
        tbStopEl.hidden = !plan.stop;
        tbStopEl.action = plan.stop
          ? { op: "tb-stop", task: header.task } : null;
      }
      if (tbNudgeEl) {
        tbNudgeEl.hidden = !plan.nudge;
        tbNudgeEl.action = plan.nudge
          ? { op: "tb-nudge", task: header.task } : null;
      }
      if (tbCancelEl) {
        tbCancelEl.hidden = !plan.cancel;
        tbCancelEl.action = plan.cancel
          ? { op: "tb-cancel", task: header.task } : null;
      }
      if (tbDoneEl) {
        tbDoneEl.hidden = !plan.done;
        tbDoneEl.action = plan.done
          ? { op: "tb-done", task: header.task } : null;
      }
      if (tbDeleteEl) {
        tbDeleteEl.hidden = !plan.delete;
        tbDeleteEl.action = plan.delete
          ? { op: "tb-delete", task: header.task } : null;
      }
      if (tbRetypeKindEl) { tbRetypeKindEl.hidden = !plan.retype; }
      if (tbRetypeEl) {
        tbRetypeEl.hidden = !plan.retype;
        tbRetypeEl.action = plan.retype
          ? { op: "tb-retype", task: header.task } : null;
      }
      if (tbEditEl) {
        tbEditEl.hidden = !plan.edit;
        tbEditEl.action = plan.edit
          ? { op: "tb-edit", task: header.task } : null;
      }
    }

    function renderHeader(state) {
      /* The selected task's header strip: one chip per datum, each
       * hiding itself when its value is absent (no branch, zero
       * rounds, unknown cost…). The timer chip ticks via tickHeader()
       * between the /header refetches. No selection → the strip hides
       * entirely. */
      if (!headerEl) { return; }
      var header = state.header;
      if (!state.headerTask || !header) {
        headerEl.hidden = true;
        return;
      }
      headerEl.hidden = false;
      if (thKindEl) {
        thKindEl.textContent = header.kind || "?";
        thKindEl.className = "th-chip th-kind kind-" + (header.kind || "?");
      }
      if (thIdEl) { thIdEl.textContent = "#" + header.task; }
      if (thTitleEl) {
        // Full whitespace-normalized title; the CSS ellipsis cuts it
        // under the strip's available space (flex: the title shrinks,
        // the chips keep their natural width).
        thTitleEl.textContent = String(header.title || "").split(/\s+/).join(" ");
        thTitleEl.title = thTitleEl.textContent;
      }
      var created = fmtStamp(header.created_at);
      if (thCreatedEl) {
        thCreatedEl.textContent = created || "";
        thCreatedEl.hidden = !created;
      }
      if (thStatusEl) {
        thStatusEl.textContent = header.status || "?";
        thStatusEl.className = "th-chip th-status status-" + (header.status || "?");
      }
      var age = headerAgeSeconds(header);
      if (thTimerEl) {
        thTimerEl.hidden = age === null;
        if (age !== null) { thTimerEl.textContent = "⏱ " + fmtAge(age); }
      }
      if (thCtxEl) {
        var tokens = header.context ? header.context.tokens : 0;
        thCtxEl.textContent = "🧠 " + fmtTokens(tokens);
        thCtxEl.title = header.context
          ? "context breakdown (≈ " + header.context.agent + ")"
          : "context breakdown (no model request yet)";
      }
      if (thGoalRowEl) {
        thGoalRowEl.hidden = false;
        if (thGoalEl) {
          /* No goal → no text at all: the grey dot span takes the
           * chip's content (the «no goal» placeholder is gone). */
          thGoalEl.textContent = header.goal
            ? "◎ " + header.goal.title
            : "";
        }
        if (thGoalDotEl) { thGoalDotEl.hidden = !!header.goal; }
      }
      if (thBranchEl) {
        thBranchEl.textContent = header.branch ? "⎇ " + header.branch.name : "";
        thBranchEl.hidden = !header.branch;
      }
      if (thRoundsEl) {
        var r = header.rounds || {};
        var parts = [];
        if (r.tester) { parts.push("test " + r.tester); }
        if (r.resolver) { parts.push("res " + r.resolver); }
        if (r.fix) { parts.push("fix " + r.fix); }
        thRoundsEl.textContent = parts.length ? "⟳ " + parts.join(" · ") : "";
        thRoundsEl.hidden = !parts.length;
      }
      var cost = fmtCost(header.cost_usd);
      if (thCostEl) {
        thCostEl.textContent = cost || "";
        thCostEl.hidden = !cost;
      }
      renderToolbar(header);
    }

    function ctxRow(label, tokens, count) {
      /* One breakdown row: "label …… 12.3k · N pcs" (the count part is
       * omitted when null — generation is a flowing bucket, not a set
       * of items). */
      var row = el("div", "ctx-row");
      row.appendChild(el("span", "ctx-row-label", label));
      row.appendChild(el("span", "ctx-row-fill"));
      var right = tokens > 0 ? fmtTokens(tokens) : "0";
      if (typeof count === "number") {
        right += " · " + count + " pcs";
      }
      row.appendChild(el("span", "ctx-row-tokens", right));
      return row;
    }

    function renderCtxModal(state) {
      /* The context modal: visibility, the task-titled head, one tab
       * button per agent of the /context payload that actually has a
       * transcript (agents without data — the task's untouched agents —
       * are hidden; the delegated clicks land on #ctx-tabs) and the
       * selected agent's report body. No data yet (the fetch is in
       * flight) → the explicit loading row. */
      if (!ctxModalEl) { return; }
      var modal = state.ctxModal || { open: false };
      ctxModalEl.hidden = !modal.open;
      if (!modal.open) { return; }
      if (ctxTitleEl) { ctxTitleEl.textContent = "context · #" + modal.task; }
      var data = modal.data;
      var agents = ((data && data.agents) || []).filter(function (a) {
        return a.message_count > 0;
      });
      if (ctxTabsEl) {
        while (ctxTabsEl.children.length) {
          ctxTabsEl.removeChild(ctxTabsEl.children[ctxTabsEl.children.length - 1]);
        }
        agents.forEach(function (agent) {
          var tab = el(
            "button",
            "ctx-tab" + (agent.agent === modal.tab ? " active" : ""),
            agent.label
          );
          tab.action = { op: "ctx-tab", agent: agent.agent };
          ctxTabsEl.appendChild(tab);
        });
      }
      if (!ctxBodyEl) { return; }
      while (ctxBodyEl.children.length) {
        ctxBodyEl.removeChild(ctxBodyEl.children[ctxBodyEl.children.length - 1]);
      }
      if (!data) {
        ctxBodyEl.appendChild(el("div", "ctx-loading", "loading…"));
        return;
      }
      var report = null;
      agents.forEach(function (a) { if (!report && a.agent === modal.tab) { report = a; } });
      if (!report) {
        ctxBodyEl.appendChild(el(
          "div",
          "ctx-empty",
          agents.length ? "(no agent selected)" : "(no transcript yet)"
        ));
        return;
      }
      var head = el("div", "ctx-head");
      head.appendChild(el(
        "span",
        "ctx-model",
        "model: " + (report.model_key || "—")
      ));
      head.appendChild(el(
        "span",
        "ctx-meta",
        report.message_count + " msg · " + report.requests + " req" +
          (report.compacted ? " · compacted" : "")
      ));
      ctxBodyEl.appendChild(head);
      if (report.system && report.system.pieces && report.system.pieces.length) {
        var sysSec = el("div", "ctx-section");
        sysSec.appendChild(el("div", "ctx-sec-title",
          "system prompt ≈ " + fmtTokens(report.system.total)));
        report.system.pieces.forEach(function (piece) {
          sysSec.appendChild(ctxRow(piece.label, piece.tokens, null));
        });
        ctxBodyEl.appendChild(sysSec);
      }
      var transSec = el("div", "ctx-section");
      transSec.appendChild(el("div", "ctx-sec-title", "transcript ≈"));
      (report.components || []).forEach(function (c) {
        transSec.appendChild(ctxRow(c.label, c.tokens, c.count));
      });
      ctxBodyEl.appendChild(transSec);
      var usage = report.usage || {};
      var usageLine = el("div", "ctx-usage");
      usageLine.appendChild(el("span", "ctx-sec-title", "exact usage"));
      usageLine.appendChild(el(
        "span",
        "ctx-usage-body",
        fmtTokens(usage.input_tokens) + " in · " +
          fmtTokens(usage.output_tokens) + " out · " +
          fmtTokens(usage.cache_read_tokens) + " cache read · " +
          fmtTokens(usage.cache_write_tokens) + " cache write"
      ));
      ctxBodyEl.appendChild(usageLine);
      if (report.heaviest && report.heaviest.length) {
        var heavySec = el("div", "ctx-section");
        heavySec.appendChild(el("div", "ctx-sec-title", "heaviest tool results"));
        report.heaviest.forEach(function (tool) {
          heavySec.appendChild(ctxRow(tool.label, tool.tokens, null));
        });
        ctxBodyEl.appendChild(heavySec);
      }
    }

    // -- statistics modal (the TUI Ctrl+G dialog's web counterpart) --

    var SVG_NS = "http://www.w3.org/2000/svg";

    function svgEl(tag) {
      /* An SVG-namespaced element in the browser; the headless shim
       * (no createElementNS) degrades to a plain element — the dump
       * assertions only need the tree shape. */
      return document.createElementNS
        ? document.createElementNS(SVG_NS, tag)
        : document.createElement(tag);
    }

    function fmtInt(n) {
      /* Thousands-separated counter — the TUI usage table's f"{n:,}"
       * cells. */
      return String(n).replace(/\B(?=(\d{3})+(?!\d))/g, ",");
    }

    function fmtCostUsd(cost) {
      /* The mirror of drcode.cost.fmt_cost: the precision scales down
       * with the value (cents → 4 decimals, sub-cent → 6), trailing
       * zeros trimmed ("$0.023", "$1,234.50"). */
      var text;
      if (cost >= 1) {
        var parts = cost.toFixed(2).split(".");
        parts[0] = parts[0].replace(/\B(?=(\d{3})+(?!\d))/g, ",");
        text = parts.join(".");
      } else if (cost >= 0.01) {
        text = cost.toFixed(4);
      } else {
        text = cost.toFixed(6);
      }
      text = text.replace(/0+$/, "").replace(/\.$/, "");
      return "$" + (text || "0");
    }

    function fmtSecondsHuman(seconds) {
      /* The mirror of drcode.stats.format_seconds: "45 с", "3 мин 20 с",
       * "1 ч 10 мин". */
      var total = Math.floor(seconds);
      if (total < 60) { return total + " с"; }
      var minutes = Math.floor(total / 60);
      var sec = total % 60;
      if (minutes < 60) {
        return sec ? minutes + " мин " + sec + " с" : minutes + " мин";
      }
      var hours = Math.floor(minutes / 60);
      minutes = minutes % 60;
      return minutes ? hours + " ч " + minutes + " мин" : hours + " ч";
    }

    function fmtRate(rate) {
      /* Hit-rate cell: a percent figure, or an empty cell when the row
       * has no input tokens (an undefined ratio must not read as "0%"
       * — the TUI's _fmt_rate discipline). */
      return rate === null || rate === undefined ? "" : Math.round(rate * 100) + "%";
    }

    function sparkline(values) {
      /* The TUI Sparkline's web face: one inline SVG polyline over the
       * window (oldest → newest left → right), viewBox-stretched to
       * the row width; an all-zero window is a flat bottom line. */
      var svg = svgEl("svg");
      svg.setAttribute("class", "stats-spark");
      svg.setAttribute("viewBox", "0 0 100 20");
      svg.setAttribute("preserveAspectRatio", "none");
      var max = 0;
      values.forEach(function (v) { if (v > max) { max = v; } });
      var pts = values.map(function (v, i) {
        var x = values.length > 1 ? (i * 100) / (values.length - 1) : 50;
        var y = max > 0 ? 19 - (v / max) * 17 : 19;
        return x.toFixed(2) + "," + y.toFixed(2);
      }).join(" ");
      var poly = svgEl("polyline");
      poly.setAttribute("points", pts);
      poly.setAttribute("fill", "none");
      poly.setAttribute("stroke", "currentColor");
      poly.setAttribute("stroke-width", "1.5");
      svg.appendChild(poly);
      return svg;
    }

    function statsTable(cls, headers) {
      var table = el("table", cls);
      var thead = el("thead");
      var headRow = el("tr");
      headers.forEach(function (h) { headRow.appendChild(el("th", null, h)); });
      thead.appendChild(headRow);
      table.appendChild(thead);
      var tbody = el("tbody");
      table.appendChild(tbody);
      table._tbody = tbody;
      return table;
    }

    function renderStatsProjectBody(modal, payload) {
      /* The «Проект» tab: the window toggle (14/30 — the TUI "p" key's
       * web face), the per-day funnel table (newest day on top, the
       * on-the-fly averages "—" when nothing finished that day) and
       * the two sparklines over the same window (created/completed,
       * oldest → newest left → right). */
      var proj = (payload && payload.project) || {};
      var days = proj.days || [];
      var periodRow = el("div", "stats-period-row");
      [14, 30].forEach(function (d) {
        var btn = el(
          "button",
          "stats-period-btn" + (d === modal.period ? " active" : ""),
          d + " дн."
        );
        btn.action = { op: "stats-period", days: d };
        periodRow.appendChild(btn);
      });
      statsBodyEl.appendChild(periodRow);
      var table = statsTable("stats-table", [
        "Дата", "Создано", "Выполнено", "Отменено", "Провалено",
        "Разработка", "Тесты", "Резолв",
      ]);
      var tbody = table._tbody;
      days.slice().reverse().forEach(function (day) {
        var row = el("tr");
        [
          day.date,
          String(day.created),
          String(day.completed),
          String(day.cancelled),
          String(day.failed),
          day.avg_dev_seconds === null || day.avg_dev_seconds === undefined
            ? "—" : fmtSecondsHuman(day.avg_dev_seconds),
          day.avg_testing_seconds === null || day.avg_testing_seconds === undefined
            ? "—" : fmtSecondsHuman(day.avg_testing_seconds),
          day.avg_resolver_seconds === null || day.avg_resolver_seconds === undefined
            ? "—" : fmtSecondsHuman(day.avg_resolver_seconds),
        ].forEach(function (cell) { row.appendChild(el("td", null, cell)); });
        tbody.appendChild(row);
      });
      statsBodyEl.appendChild(table);
      var sparks = el("div", "stats-sparklines");
      [
        ["Создано", "created"],
        ["Выполнено", "completed"],
      ].forEach(function (pair) {
        var rowEl = el("div", "stats-spark-row");
        rowEl.appendChild(el("span", "stats-spark-label", pair[0]));
        rowEl.appendChild(sparkline(days.map(function (d) {
          return d[pair[1]];
        })));
        sparks.appendChild(rowEl);
      });
      statsBodyEl.appendChild(sparks);
    }

    function renderStatsTokensBody(payload) {
      /* The «Токены» tab: one table over the whole usage history —
       * each day opens with a full-width date header row its model
       * rows group under (the TUI's day-header discipline; the day is
       * NOT a column), the row's class carries the agent role so rows
       * of different roles stay distinguishable, and a Σ-period row
       * closes the table. Below it — the frozen-cost per-day average
       * session cost by agent. */
      var usage = (payload && payload.usage) || {};
      var columns = 7;
      if (!(usage.days || []).length) {
        statsBodyEl.appendChild(el(
          "div", "stats-empty", "Записей об использовании пока нет."
        ));
        return;
      }
      var table = statsTable("stats-table stats-usage-table", [
        "Модель", "Запросы", "Input", "Output", "Cache read", "Hit-rate",
        "Стоимость",
      ]);
      var tbody = table._tbody;
      (usage.days || []).forEach(function (day) {
        var headRow = el("tr", "stats-day-row");
        var headCell = el("td", "stats-day-head", day.date);
        headCell.setAttribute("colspan", String(columns));
        headRow.appendChild(headCell);
        tbody.appendChild(headRow);
        (day.models || []).forEach(function (m) {
          var role = String(m.key || "").split("/")[0] || "other";
          var row = el("tr", "stats-model-row stats-role-" + role);
          [
            m.key,
            fmtInt(m.requests),
            fmtInt(m.input),
            fmtInt(m.output),
            fmtInt(m.cache_read),
            fmtRate(m.hit_rate),
            m.cost_usd === null || m.cost_usd === undefined
              ? "" : fmtCostUsd(m.cost_usd),
          ].forEach(function (cell) {
            row.appendChild(el("td", null, String(cell)));
          });
          tbody.appendChild(row);
        });
      });
      var t = usage.totals || {};
      if (t.requests) {
        var totalRow = el("tr", "stats-total-row");
        var label = el("td", "stats-day-head", "Σ период");
        totalRow.appendChild(label);
        [
          fmtInt(t.requests),
          fmtInt(t.input),
          fmtInt(t.output),
          fmtInt(t.cache_read),
          fmtRate(t.hit_rate),
          t.cost_usd === null || t.cost_usd === undefined
            ? "" : fmtCostUsd(t.cost_usd),
        ].forEach(function (cell) {
          totalRow.appendChild(el("td", null, String(cell)));
        });
        tbody.appendChild(totalRow);
      }
      statsBodyEl.appendChild(table);
      if ((usage.agents || []).length) {
        statsBodyEl.appendChild(el(
          "div",
          "stats-sec-title",
          "Средняя стоимость сессии по агентам (цены на момент запроса)"
        ));
        var agentsTable = statsTable("stats-table stats-agents-table", [
          "День", "Агент", "Сессий", "Средняя", "Всего",
        ]);
        var agentsBody = agentsTable._tbody;
        usage.agents.forEach(function (a) {
          var row = el("tr");
          [
            a.date,
            a.role,
            fmtInt(a.sessions),
            fmtCostUsd(a.avg_cost_usd),
            fmtCostUsd(a.total_cost_usd),
          ].forEach(function (cell) {
            row.appendChild(el("td", null, String(cell)));
          });
          agentsBody.appendChild(row);
        });
        statsBodyEl.appendChild(agentsTable);
      }
    }

    function renderStatsModal(state) {
      /* The statistics modal: visibility, the two-tab strip and the
       * selected tab's body (rebuilt per render, the ctx-modal
       * discipline; no data yet — the explicit loading row). */
      if (!statsModalEl) { return; }
      var modal = state.statsModal || { open: false };
      statsModalEl.hidden = !modal.open;
      if (!modal.open) { return; }
      if (statsTitleEl) { statsTitleEl.textContent = "statistics"; }
      if (statsTabsEl) {
        while (statsTabsEl.children.length) {
          statsTabsEl.removeChild(statsTabsEl.children[statsTabsEl.children.length - 1]);
        }
        [
          ["project", "Проект"],
          ["tokens", "Токены"],
        ].forEach(function (pair) {
          var tab = el(
            "button",
            "stats-tab" + (pair[0] === modal.tab ? " active" : ""),
            pair[1]
          );
          tab.action = { op: "stats-tab", tab: pair[0] };
          statsTabsEl.appendChild(tab);
        });
      }
      if (!statsBodyEl) { return; }
      while (statsBodyEl.children.length) {
        statsBodyEl.removeChild(statsBodyEl.children[statsBodyEl.children.length - 1]);
      }
      if (!modal.data) {
        statsBodyEl.appendChild(el("div", "ctx-loading", "loading…"));
        return;
      }
      if (modal.tab === "tokens") {
        renderStatsTokensBody(modal.data);
      } else {
        renderStatsProjectBody(modal, modal.data);
      }
    }

    function flattenGoals(nodes, out) {
      (nodes || []).forEach(function (g) {
        out.push({ id: g.id, title: g.title, type: g.type, status: g.status });
        flattenGoals(g.children, out);
      });
      return out;
    }

    function renderGoalPicker(state) {
      /* The goal picker: visibility + the option list from the loaded
       * sidebar goal tree, the task's current assignment preselected
       * ("" = the "(no goal)" unlink option). */
      if (!goalPickerEl) { return; }
      var pick = state.goalPicker || { open: false };
      goalPickerEl.hidden = !pick.open;
      if (!pick.open || !goalPickerSelectEl) { return; }
      var current = state.header && state.header.goal ? state.header.goal.id : "";
      while (goalPickerSelectEl.children.length) {
        goalPickerSelectEl.removeChild(
          goalPickerSelectEl.children[goalPickerSelectEl.children.length - 1]
        );
      }
      var none = document.createElement("option");
      none.value = "";
      none.textContent = "(no goal)";
      goalPickerSelectEl.appendChild(none);
      flattenGoals(state.goals, []).forEach(function (g) {
        var opt = document.createElement("option");
        opt.value = g.id;
        opt.textContent = "#" + g.id + " " + (g.title || "");
        if (g.id === current) { opt.selected = true; }
        goalPickerSelectEl.appendChild(opt);
      });
      goalPickerSelectEl.value = current;
    }

    function renderDepPicker(state) {
      /* The dependency picker: visibility + the option list over the
       * loaded task list — the picker task itself, its already-listed
       * dependencies and every completed / on-hold / cancelled task
       * excluded (a dep on a finished, held or cancelled task would
       * stall the chain; the TUI picker applies the same filter). No
       * placeholder option: the save with an empty selection is a
       * no-op. A missing shell (the DOM shim of a scenario that does
       * not exercise the dialog) degrades to a no-op. */
      if (!depPickerEl) { return; }
      var pick = state.depPicker || { open: false };
      depPickerEl.hidden = !pick.open;
      if (!pick.open || !depPickerSelectEl) { return; }
      while (depPickerSelectEl.children.length) {
        depPickerSelectEl.removeChild(
          depPickerSelectEl.children[depPickerSelectEl.children.length - 1]
        );
      }
      var t = state.tasksById[pick.task];
      if (!t) { return; }
      state.tasks.forEach(function (c) {
        if (c.id === t.id) { return; }
        if (t.depends_on && t.depends_on.indexOf(c.id) >= 0) { return; }
        if (c.status === "completed" || c.hold || c.cancelled) { return; }
        var opt = document.createElement("option");
        opt.value = c.id;
        opt.textContent = "#" + c.id + " " + (c.title || "(untitled)");
        depPickerSelectEl.appendChild(opt);
      });
      depPickerSelectEl.value = "";
    }

    function renderTaskEdit(state) {
      /* The task-condition editor: the shell's visibility + the
       * textarea seeded from state.taskEdit.text (an opening dialog
       * shows the fetched original condition). A missing shell (the
       * DOM shim of a scenario that does not exercise the dialog)
       * degrades to a no-op. */
      if (!taskEditEl) { return; }
      var ed = state.taskEdit || { open: false };
      taskEditEl.hidden = !ed.open;
      if (ed.open && taskEditTextEl) { taskEditTextEl.value = ed.text || ""; }
    }

    function renderTaskSearch(state) {
      /* The task-search dialog: the shell's visibility, the controls
       * synced back from the filter state (an opening dialog shows the
       * active filters) and the results list — one row per matching
       * task, the TUI Ctrl-F row shape (#id, [status/kind], markers,
       * date, snippet). The rows come from the SERVER search when a
       * text query is active (state.taskSearch.hits), else from the
       * client-side status/kind filter over the loaded list. A missing
       * shell (the DOM shim of a scenario that does not exercise the
       * dialog) degrades to a no-op. */
      if (!taskSearchModalEl) { return; }
      var search = state.taskSearch || { open: false };
      taskSearchModalEl.hidden = !search.open;
      if (!search.open) {
        if (taskSearchResultsEl) {
          while (taskSearchResultsEl.children.length) {
            taskSearchResultsEl.removeChild(
              taskSearchResultsEl.children[taskSearchResultsEl.children.length - 1]
            );
          }
        }
        return;
      }
      if (searchTextInputEl) { searchTextInputEl.value = state.filters.text || ""; }
      if (searchStatusSelEl) { searchStatusSelEl.value = state.filters.status || ""; }
      if (searchKindSelEl) { searchKindSelEl.value = state.filters.kind || ""; }
      if (!taskSearchResultsEl) { return; }
      while (taskSearchResultsEl.children.length) {
        taskSearchResultsEl.removeChild(
          taskSearchResultsEl.children[taskSearchResultsEl.children.length - 1]
        );
      }
      var q = (state.filters.text || "").trim();
      var search = state.taskSearch || freshTaskSearch(false);
      if (q) {
        // The SERVER-search mode: the fetched hits (a "searching…" row
        // while the request is in flight), paged by the display cursor.
        if (search.loading) {
          taskSearchResultsEl.appendChild(
            el("li", "task-search-empty", "searching…")
          );
          return;
        }
        var found = search.hits || [];
        var hits = found.slice(0, search.shown || 0);
        if (!hits.length) {
          taskSearchResultsEl.appendChild(
            el("li", "task-search-empty", "no tasks match the filters")
          );
          return;
        }
        hits.forEach(function (t) {
          taskSearchResultsEl.appendChild(renderSearchRow(state, t));
        });
        if ((search.shown || 0) < found.length) {
          // The cursor: the server may hold more than the 30-row page —
          // one click reveals the next page without a refetch.
          var more = el(
            "li",
            "task-search-empty task-search-more",
            "show " +
              Math.min(SEARCH_PAGE, found.length - (search.shown || 0)) +
              " more…"
          );
          more.action = { op: "search-more" };
          taskSearchResultsEl.appendChild(more);
        }
        return;
      }
      // The NO-TEXT fallback: the loaded list under the client-side
      // status/kind filter (the pre-server behavior — a status-only
      // filter never demanded a query).
      var local = searchHits(state);
      if (!local.length) {
        taskSearchResultsEl.appendChild(
          el("li", "task-search-empty", "no tasks match the filters")
        );
        return;
      }
      local.forEach(function (t) {
        taskSearchResultsEl.appendChild(renderSearchRow(state, t));
      });
    }

    function renderSearchRow(state, t) {
      /* One result row — the TUI Ctrl-F dialog's row shape (#id,
       * [status/kind], the markers, the date, the snippet), shared by
       * the server-hit rows and the client-side fallback rows. */
      var row = el("li", "task-search-row" +
        (t.id === state.selected ? " selected" : ""));
      row.action = { op: "search-select", task: t.id };
      var kind = t.kind || "feature";
      row.appendChild(el("span", "task-id sr-id", "#" + t.id));
      row.appendChild(el("span", "sr-status",
        "[" + (t.hold ? "hold" : (t.status || "?")) + "/" + kind + "]"));
      // The markers, in the TUI dialog's order: a failed verification,
      // an unfinished run, a failed hook merge, an unmerged branch,
      // the last error event.
      if (t.verification === "failed") {
        row.appendChild(el("span", "sr-marker sr-err", "❌"));
      }
      if (t.unfinished) {
        row.appendChild(el("span", "sr-marker sr-err", "unfinished"));
      }
      if (t.hook_merge_failed) {
        row.appendChild(el("span", "sr-marker sr-err", "merge-failed"));
      }
      if (t.unmerged) {
        row.appendChild(el("span", "sr-marker sr-warn", "⎇ unmerged"));
      }
      if (t.last_error) {
        row.appendChild(el("span", "sr-marker sr-err",
          "· " + searchCap(t.last_error, SEARCH_ERROR_CAP)));
      }
      // The date: the server hit's bare ISO date (completion when
      // present, else creation), else the fallback row's stamps.
      var stamp = t.date || t.completed_at || t.created_at || "";
      if (stamp) {
        row.appendChild(el("span", "sr-date", String(stamp).slice(0, 10)));
      }
      // The snippet: the server hit's match snippet (the context
      // around the most informative keyword occurrence), else the
      // capped first prompt — the fallback rows' shape.
      var body = t.snippet || searchCap(t.first_prompt, SEARCH_SNIPPET_CAP);
      if (body) {
        row.appendChild(el("span", "sr-snippet", body));
      }
      return row;
    }

    function renderTasksWrapper(state) {
      renderTasks(state);
      // An open search dialog follows the list: every sidebar re-render
      // (a WS merge, a REST refetch, a filter change) re-renders the
      // results too, so the dialog shows the live queue.
      renderTaskSearch(state);
    }

    return {
      clear: function () {
        handles = {};
        while (timeline.children.length) {
          timeline.removeChild(timeline.children[timeline.children.length - 1]);
        }
      },
      renderTimeline: function (state) {
        /* Full rebuild of the main timeline: the selected task's
         * persistent transcript entries first (as settled blocks,
         * collapsible kinds headed with role label + clock time, the
         * assistant kind plain text, the user kind headed with the
         * clock time — plus the task title on the feed's FIRST user
         * block, the task's starter message), then the live run blocks
         * of the current view. Without a selection this is exactly the
         * old blocks-only render; an open view with no (yet) fetched
         * history shows the explicit empty state. A rebuild that
         * started from the bottom (or from an empty timeline — i.e.
         * a fresh selection) lands back at the bottom, on the newest
         * block; a rebuild from a scrolled-up position keeps it. */
        var pinned = timeline.children.length === 0 || timelinePinned();
        handles = {};
        while (timeline.children.length) {
          timeline.removeChild(timeline.children[timeline.children.length - 1]);
        }
        var starterSeen = false;
        if (state.viewTask) {
          var entries = state.transcript || [];
          if (!entries.length) {
            /* The explicit empty state: kind "assistant" → it renders
             * as plain text too (no head strip), the message itself
             * carries the meaning. */
            var empty = {
              id: "h:" + state.viewTask + ":empty",
              kind: "assistant",
              text: "(no recorded history)",
              begun: true,
              finished: true,
              thinking: false,
            };
            handle(empty).body.textContent = empty.text;
          } else {
            /* The feed's FIRST user block is the task's starter
             * message: its head carries the task title (small font —
             * the .block-head styling) above the text. Every later
             * user block stays textless: timestamp chip only. An
             * unknown title (the task list not loaded yet) degrades
             * to the timestamp-only head. */
            var starterTitle =
              (state.tasksById[state.viewTask] || {}).title || "";
            entries.forEach(function (entry, i) {
              var kind = TRANSCRIPT_KIND[entry.role] || "assistant";
              var pb = {
                // task-scoped: blockOpen keys the collapse toggle by id
                id: "h:" + state.viewTask + ":" + i,
                kind: kind,
                at: entry.at || null,
                text: entry.text,
                begun: true,
                finished: true,
                thinking: false,
              };
              if (kind === "user") {
                if (!starterSeen) {
                  pb.head = starterTitle;
                  starterSeen = true;
                }
              } else {
                pb.head = ACT_ROLE_LABEL[entry.role] || entry.role;
              }
              handle(pb).body.textContent = pb.text;
            });
          }
        }
        state.blocks.forEach(function (b) {
          if (
            (b.kind || "assistant") === "user" &&
            !starterSeen &&
            state.viewTask
          ) {
            /* A live user block with no user history above it: the
             * starter of a feed whose transcript is still empty. */
            b.head = (state.tasksById[state.viewTask] || {}).title || "";
            starterSeen = true;
          }
          var hd = handle(b);
          hd.root.className = blockClass(b);
          syncPreview(b, hd.preview);
          hd.body.textContent = b.text;
        });
        if (pinned) { timelinePinToBottom(); }
      },
      addBlock: function (block) { withTimelinePin(function () { handle(block); }); },
      paint: function (block) {
        withTimelinePin(function () {
          var hd = handle(block);
          hd.root.className = blockClass(block);
          syncPreview(block, hd.preview);
        });
      },
      setText: function (block) {
        withTimelinePin(function () {
          var hd = handle(block);
          hd.body.textContent = block.text;
          syncPreview(block, hd.preview);
        });
      },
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
      // -- confirm dialog (the modal layer of index.html) --
      // Focus discipline: opening the dialog remembers the initiating
      // element and moves focus to the dialog's FIRST button (cancel —
      // the safe action); closing it restores focus to the initiator.
      // While open, wireForms traps Tab inside these two buttons.
      confirmFocusables: function () {
        var list = [];
        if (confirmCancelEl) { list.push(confirmCancelEl); }
        if (confirmOkEl) { list.push(confirmOkEl); }
        return list;
      },
      confirmShow: function (spec) {
        if (!confirmLayerEl) { return; }
        if (confirmTextEl) { confirmTextEl.textContent = spec.text || ""; }
        confirmReturnFocus = document.activeElement || null;
        confirmLayerEl.hidden = false;
        var first = confirmCancelEl || confirmOkEl;
        if (first && first.focus) { first.focus(); }
      },
      confirmHide: function () {
        if (!confirmLayerEl) { return; }
        confirmLayerEl.hidden = true;
        var back = confirmReturnFocus;
        confirmReturnFocus = null;
        if (back && back.focus) { back.focus(); }
      },
      renderTasks: renderTasksWrapper,
      renderGoals: renderGoals,
      renderPrinciples: renderPrinciples,
      renderStatusbar: function (state) {
        /* The full rebuild of the status bar: clear the footer, then
         * lay out the four chips with their " · " separator spans, so
         * the footer's textContent IS the full line both in the
         * browser and in the headless shim. Null state = empty bar
         * (nothing fetched yet). */
        if (!statusbarEl) { return; }
        while (statusbarEl.children.length) {
          statusbarEl.removeChild(
            statusbarEl.children[statusbarEl.children.length - 1]
          );
        }
        if (!state.statusbar) { return; }
        var parts = renderStatusbarParts(state.statusbar);
        parts.forEach(function (p, i) {
          if (i > 0) { statusbarEl.appendChild(el("span", "sb-sep", " · ")); }
          statusbarEl.appendChild(el("span", p.cls, p.text));
        });
      },
      renderTodos: renderTodos,
      renderClarify: renderClarify,
      renderHeader: renderHeader,
      renderCtxModal: renderCtxModal,
      renderStatsModal: renderStatsModal,
      renderGoalPicker: renderGoalPicker,
      renderDepPicker: renderDepPicker,
      renderTaskEdit: renderTaskEdit,
      renderTaskSearch: renderTaskSearch,
      renderCreateDeps: renderCreateDeps,
      renderCreateGoal: renderCreateGoal,
      renderCreate: function (state) {
        /* The create-task overlay: shown only while state.view is
         * "create" (the merge/settings renderers own the other views).
         * The sidebar entry button carries the .active state. The
         * panel's dependency picker re-renders with the overlay (the
         * fresh open has cleared the selection), the goal select with
         * it (the fresh open has reset state.createGoalId). */
        if (createPanelEl) { createPanelEl.hidden = state.view !== "create"; }
        if (newOpenBtnEl) {
          newOpenBtnEl.className = state.view === "create" ? "active" : "";
        }
        renderCreateDeps(state);
        renderCreateGoal(state);
      },
      renderMerge: function (state) {
        if (mergeAdapter) { mergeAdapter.renderMerge(state); }
      },
      renderMergeCandidates: function (state) {
        if (mergeAdapter) { mergeAdapter.renderMergeCandidates(state); }
      },
      renderSettings: function (state) {
        if (settingsAdapter) { settingsAdapter.renderSettings(state); }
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
      if (state.viewTask) {
        // The selection survives the reconnect: rebuild its history
        // view on a fresh transcript (the reducer filters the replay
        // to the viewed task).
        reloadTimeline(state);
      }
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

  // -- W2 browser wiring: the REST transport + form handlers ----------------------

  function fetchTransport(token) {
    return function (method, path, body) {
      return window.fetch(path, {
        method: method,
        headers: {
          Authorization: "Bearer " + token,
          "Content-Type": "application/json",
        },
        body: body ? JSON.stringify(body) : undefined,
      }).then(function (res) {
        return res.text().then(function (raw) {
          var json = null;
          try { json = raw ? JSON.parse(raw) : null; } catch (e) { json = null; }
          return { status: res.status, json: json };
        });
      });
    };
  }

  function wireForms(state, rest) {
    // The rest seam for the frame-driven paths (the cheap todo/header
    // refreshes have no rest argument of their own).
    state.rest = rest;
    var createForm = document.getElementById("task-form");
    if (createForm) {
      createForm.addEventListener("submit", function (e) {
        e.preventDefault();
        var textEl = document.getElementById("task-text");
        var titleEl = document.getElementById("task-title");
        var kindEl = document.getElementById("task-kind");
        var text = textEl ? textEl.value.trim() : "";
        if (!text) { return; }
        var fields = { text: text };
        if (titleEl && titleEl.value.trim()) { fields.title = titleEl.value.trim(); }
        if (kindEl && kindEl.value) { fields.kind = kindEl.value; }
        // The create-on-hold toggle (the TUI's Ctrl+H parity): when
        // checked the POST carries hold=true and the task is born HOLD
        // (out of the pipeline until the user resumes it). Unchecked
        // sends nothing (the server defaults to false).
        var holdEl = document.getElementById("task-create-hold");
        if (holdEl && holdEl.checked) { fields.hold = true; }
        // The pre-submit dependency selection rides the POST (the
        // endpoint's overlap-prevention contract: `depends_on` at
        // creation). An empty selection sends nothing (the server
        // defaults to []).
        if (state.createDeps && state.createDeps.length) {
          fields.depends_on = state.createDeps.slice();
        }
        // The pre-submit goal binding rides the POST too (the TUI's
        // Ctrl+L parity: fresh creation only). "(no goal)" — the empty
        // selection — sends nothing (the server defaults to no goal).
        if (state.createGoalId) {
          fields.goal_id = state.createGoalId;
        }
        // The staged image attachments ride the POST INLINE (the TUI's
        // _submit_new_form order: the references fold into the FIRST
        // message before the advance is scheduled — no window where the
        // run could consume the first message unattached). An empty
        // staged bucket sends nothing.
        var staged = (state.createStaged || []).slice();
        var createPromise = staged.length
          ? resolveStagedB64(staged).then(function (ready) {
              var more = stagedCreateFields(ready);
              Object.keys(more).forEach(function (k) { fields[k] = more[k]; });
              return createTask(state, rest, fields);
            })
          : createTask(state, rest, fields);
        // The success path turns the main area into the created task's
        // run view: close the panel, select the task (the reducer
        // switches the timeline to its history + live stream and the
        // bottom input row follows the selection). A null result (the
        // in-flight guard refused a double submit, or the POST failed)
        // leaves the panel open — and the dependency selection intact.
        createPromise.then(function (created) {
          if (created) {
            closeCreate(state);
            selectTask(state, created.id);
            if (textEl) { textEl.value = ""; }
            if (titleEl) { titleEl.value = ""; }
            if (holdEl) { holdEl.checked = false; }
            state.createDeps = [];
            state.createGoalId = "";
            clearStagedAttachments(state, "create");
          }
        });
      });
    }
    // The sidebar's "+ new task" entry button (always available) and
    // the panel's × close.
    var newOpenBtn = document.getElementById("task-new-open");
    if (newOpenBtn) {
      newOpenBtn.addEventListener("click", function (e) {
        e.preventDefault();
        openCreate(state);
      });
    }
    var createCloseBtn = document.getElementById("task-create-close");
    if (createCloseBtn) {
      createCloseBtn.addEventListener("click", function (e) {
        e.preventDefault();
        closeCreate(state);
      });
    }
    var tasksEl = document.getElementById("tasks");
    if (tasksEl) {
      tasksEl.addEventListener("click", function (e) {
        var node = e.target;
        while (node && node !== tasksEl && !node.action) { node = node.parentNode; }
        if (!node || !node.action) { return; }
        var a = node.action;
        if (a.op === "cat-toggle") {
          // A status-category header: flip the SESSION-scoped collapse
          // flag and re-render (the empty categories are absent from
          // the DOM, the collapsed ones keep their rows but hide the
          // list via the .collapsed class).
          state.catsCollapsed[a.cat] = !state.catsCollapsed[a.cat];
          state.dom.renderTasks(state);
        } else if (a.op === "select") {
          selectTask(state, a.task);
        } else if (a.op === "move-up" || a.op === "move-down") {
          // A queued row's ▲/▼: the manual queue reorder (the TUI
          // Ctrl+Up/Down parity). The click is consumed here — it never
          // falls through to the row's select (the button's .action
          // wins the walk-up).
          moveInQueue(state, rest, a.task, a.op === "move-up");
        }
      });
    }
    var inputForm = document.getElementById("task-input-form");
    if (inputForm) {
      inputForm.addEventListener("submit", function (e) {
        e.preventDefault();
        if (!state.selected) { return; }
        var box = document.getElementById("task-input-text");
        var text = box ? box.value.trim() : "";
        var staged = (state.chatStaged || []).slice();
        if (!text) {
          // The TUI's empty-Enter rule: over an open MULTIPLE-choice
          // clarification an empty input IS a valid answer — the tool
          // docstring tells the agent so ("(nothing)"); without one the
          // empty submit stays a no-op. Staged images with no text are
          // refused with a hint (the server requires a message text).
          var qs = state.clarify && state.clarify.questions;
          if (!qs || !qs.some(function (q) { return q.multiple; })) {
            if (staged.length) {
              state.dom.toast({
                severity: "error",
                title: "input failed",
                message: "enter a message text — the staged images ride it",
              });
            }
            return;
          }
          text = "(nothing)";
        }
        // The staged images take the two-step chat flow (the TUI's
        // save_staged → manager.send order): upload through
        // POST /tasks/{id}/attachments, then the references ride the
        // input POST. A cleared bucket on success (a failed send keeps
        // the staged set for a retry, like the TUI keeps its chips).
        var sendPromise = staged.length
          ? resolveStagedB64(staged)
              .then(function (ready) {
                return stagedUploadRefs(state, rest, state.selected, ready);
              })
              .then(function (refs) {
                return sendInput(state, rest, state.selected, text, refs);
              })
          : sendInput(state, rest, state.selected, text);
        sendPromise.then(function (task) {
          if (task) {
            if (box) { box.value = ""; }
            clearStagedAttachments(state, "chat");
          }
        });
      });
    }
    // The staged-image chips under both editors: one delegated click
    // surface per strip — a chip click un-stages its entry (the TUI's
    // chip-removal parity).
    ["task-create-chips", "task-input-chips"].forEach(function (stripId) {
      var strip = document.getElementById(stripId);
      if (!strip) { return; }
      strip.addEventListener("click", function (e) {
        var node = e.target;
        while (node && node !== strip && !node.action) { node = node.parentNode; }
        if (!node || node === strip || !node.action) { return; }
        var a = node.action;
        if (a.op === "attach-remove") {
          removeStagedAttachment(state, a.bucket, a.idx);
        }
      });
    });
    // The attach buttons open their hidden file inputs (the picker flow).
    [["task-create-attach-btn", "task-create-attach-file", "create"],
     ["task-input-attach-btn", "task-input-attach-file", "chat"]].forEach(
      function (pair) {
        var btn = document.getElementById(pair[0]);
        var file = document.getElementById(pair[1]);
        if (btn && file) {
          btn.addEventListener("click", function (e) {
            e.preventDefault();
            file.click();
          });
        }
        if (file) {
          file.addEventListener("change", function () {
            var files = (file.files && file.files.length) ? Array.prototype.slice.call(file.files) : [];
            files.forEach(function (f) {
              stageAttachment(state, pair[2], { kind: "file", file: f });
            });
            file.value = "";
          });
        }
      }
    );
    // Drag-n-drop of image files onto either editor (the deliverable's
    // drop flow): only image files stage, the drop never navigates.
    [["task-text", "create"], ["task-input-text", "chat"]].forEach(
      function (pair) {
        var zone = document.getElementById(pair[0]);
        if (!zone) { return; }
        zone.addEventListener("dragover", function (e) {
          e.preventDefault();
        });
        zone.addEventListener("drop", function (e) {
          e.preventDefault();
          var files = e.dataTransfer && e.dataTransfer.files;
          if (!files || !files.length) { return; }
          Array.prototype.slice.call(files).forEach(function (f) {
            stageAttachment(state, pair[1], { kind: "file", file: f });
          });
        });
      }
    );
    // Paste staging (the clipboard flow): image data on the clipboard
    // stages INSTEAD of the default paste; a pasted TEXT that is exactly
    // a supported image path stages as a path chip (the server loads the
    // project file — the TUI's load_staged_from_path_text parity). Any
    // other paste stays the browser's default.
    [["task-text", "create"], ["task-input-text", "chat"]].forEach(
      function (pair) {
        var zone = document.getElementById(pair[0]);
        if (!zone) { return; }
        zone.addEventListener("paste", function (e) {
          var items = e.clipboardData && e.clipboardData.items;
          if (items && items.length) {
            for (var i = 0; i < items.length; i++) {
              if (String(items[i].type || "").indexOf("image/") === 0) {
                e.preventDefault();
                var f = items[i].getAsFile && items[i].getAsFile();
                stageAttachment(state, pair[1], {
                  kind: "file",
                  file: f,
                  name: (f && f.name) || "clipboard." + String(items[i].type).slice(6),
                  size: f ? f.size : 0,
                });
                return;
              }
            }
          }
          var text = e.clipboardData && e.clipboardData.getData
            ? String(e.clipboardData.getData("text/plain") || "")
            : "";
          if (/^[\w./~-]+\.(png|jpe?g|webp|gif)$/i.test(text.trim())) {
            e.preventDefault();
            stageAttachment(state, pair[1], { kind: "path", path: text.trim() });
          }
        });
      }
    );
    // The clarification block's delegated click dispatch (the options /
    // checkboxes / send button carry .action ops — the same walk the
    // task list and the merge screen use). The op handlers mirror the
    // TUI's action_pick_option semantics.
    var clarifyWire = document.getElementById("clarify-panel");
    if (clarifyWire) {
      clarifyWire.addEventListener("click", function (e) {
        var node = e.target;
        while (node && node !== clarifyWire && !node.action) {
          node = node.parentNode;
        }
        if (!node || node === clarifyWire || !node.action) { return; }
        var a = node.action;
        var qs = state.clarify && state.clarify.questions;
        if (!qs || !state.selected) { return; }
        if (a.op === "clarify-pick") {
          // The flat single-question flow: `q` is 0, `o` the option —
          // validated against the combined list, then the option's
          // text goes out as the answer in ONE request.
          var flat = qs.length === 1 && !qs[0].multiple ? qs[0] : null;
          var flatOpts = clarifyCombined(flat);
          if (typeof flatOpts[a.o] !== "string") { return; }
          sendInput(state, rest, state.selected, flatOpts[a.o]).then(
            function (task) {
              if (task) { resetClarifyDraft(state); }
            }
          );
        } else if (a.op === "clarify-fill") {
          // A package's option click: the typed lines are adopted
          // first (free-text answers survive a click), then the
          // question's line is filled with the option's text — Enter
          // over the input row is NOT needed: the send button submits
          // all the lines as ONE pending_input.
          if (!(a.q >= 0 && a.q < qs.length) || qs[a.q].multiple) { return; }
          var pkgOpts = clarifyCombined(qs[a.q]);
          if (typeof pkgOpts[a.o] !== "string") { return; }
          harvestClarify(state);
          state.clarifyPicks[a.q] = pkgOpts[a.o];
          state.dom.renderClarify(state);
        } else if (a.op === "clarify-check") {
          // A multiple question's toggle: NEVER submits or replaces on
          // click — the click drops the question's typed override (it
          // expresses "use the click set") and flips the option in the
          // accumulated set.
          if (!(a.q >= 0 && a.q < qs.length) || !qs[a.q].multiple) { return; }
          var multiOpts = clarifyCombined(qs[a.q]);
          if (!(a.o >= 0 && a.o < multiOpts.length)) { return; }
          harvestClarify(state);
          delete state.clarifyPicks[a.q];
          var set = state.clarifyMulti[a.q] || [];
          var at = set.indexOf(a.o);
          if (at >= 0) { set.splice(at, 1); } else { set.push(a.o); }
          state.clarifyMulti[a.q] = set;
          state.dom.renderClarify(state);
        } else if (a.op === "clarify-send") {
          // The package/multiple submission: the harvested draft goes
          // out as ONE input (one line per question). An ALL-empty
          // draft is a valid "nothing selected" ONLY when a MULTIPLE
          // question is open (the TUI's empty-Enter rule); a plain
          // empty draft stays a no-op.
          harvestClarify(state);
          var text = clarifyDraft(state);
          if (!text.trim()) {
            if (!qs.some(function (q) { return q.multiple; })) { return; }
            text = "(nothing)";
          }
          sendInput(state, rest, a.task || state.selected, text).then(
            function (task) {
              if (task) { resetClarifyDraft(state); }
            }
          );
        }
      });
    }
    // The selected task's action toolbar (#task-toolbar in the header
    // strip): the context-dependent ops that replaced the sidebar's
    // per-row buttons and the bottom ops panel. Every button acts on
    // `state.selected` (the toolbar only shows for a selected task) and
    // degrades into error toasts like every other control op; the
    // destructive ones (cancel, mark done) go through the confirm
    // dialog. Visibility per status is renderHeader's job (the
    // toolbarPlan matrix) — the handlers fire only from a visible
    // button.
    var tbHoldBtn = document.getElementById("tb-hold");
    if (tbHoldBtn) {
      tbHoldBtn.addEventListener("click", function (e) {
        e.preventDefault();
        if (!state.selected) { return; }
        var task = state.tasksById[state.selected];
        setHold(state, rest, state.selected, !(task && task.hold));
      });
    }
    var tbMergeBtn = document.getElementById("tb-merge");
    if (tbMergeBtn) {
      tbMergeBtn.addEventListener("click", function (e) {
        e.preventDefault();
        // The merge entry (the TUI Ctrl+M parity): the candidate sweep
        // routes — one candidate straight into its merge screen, several
        // into the unmerged list, none toasts. An explicit open — never
        // fired on its own.
        openMergeListVia(mergeMod, state, rest);
      });
    }
    var tbCancelBtn = document.getElementById("tb-cancel");
    if (tbCancelBtn) {
      tbCancelBtn.addEventListener("click", function (e) {
        e.preventDefault();
        // Destructive: opens the confirm dialog, sends nothing yet.
        if (state.selected) { askConfirm(state, "cancel", state.selected); }
      });
    }
    // The run controls (active / testing only, per the toolbarPlan
    // matrix): neither is destructive — the stop keeps the task's
    // status (no confirm dialog, like the TUI's armed-ESC flow minus
    // the double-press), the nudge is the Ctrl+R restart.
    var tbStopBtn = document.getElementById("tb-stop");
    if (tbStopBtn) {
      tbStopBtn.addEventListener("click", function (e) {
        e.preventDefault();
        if (state.selected) { stopRun(state, rest, state.selected); }
      });
    }
    var tbNudgeBtn = document.getElementById("tb-nudge");
    if (tbNudgeBtn) {
      tbNudgeBtn.addEventListener("click", function (e) {
        e.preventDefault();
        if (state.selected) { nudgeRun(state, rest, state.selected); }
      });
    }
    // Mark done is destructive (aborts the active run) → confirm
    // dialog; re-type reads the picker's current value.
    var doneBtn = document.getElementById("task-done");
    if (doneBtn) {
      doneBtn.addEventListener("click", function (e) {
        e.preventDefault();
        if (state.selected) { askConfirm(state, "done", state.selected); }
      });
    }
    // Delete is destructive in the strongest sense (the task is gone
    // from the list AND disk) → the same confirm dialog, the
    // Ctrl+Delete analog. Visibility per status is renderToolbar's job
    // (the toolbarPlan hold/draft/completed gate; an open review
    // refuses server-side with a 409 even if a stale button fired).
    var deleteBtn = document.getElementById("task-delete");
    if (deleteBtn) {
      deleteBtn.addEventListener("click", function (e) {
        e.preventDefault();
        if (state.selected) { askConfirm(state, "delete", state.selected); }
      });
    }
    var retypeBtn = document.getElementById("task-retype");
    var retypeKind = document.getElementById("task-retype-kind");
    if (retypeBtn && retypeKind) {
      retypeBtn.addEventListener("click", function (e) {
        e.preventDefault();
        if (state.selected && retypeKind.value) {
          setKind(state, rest, state.selected, retypeKind.value);
        }
      });
    }
    // The condition editor (the Edit button's dialog, the TUI Ctrl+E
    // analog): open fetches the detail and seeds the textarea, save
    // PATCHes {"text": …}, ×/cancel/backdrop discard without a request.
    // Visibility per status stays renderToolbar's job (the toolbarPlan
    // hold/draft gate) — the handlers fire only from a visible button.
    var editBtn = document.getElementById("task-edit");
    if (editBtn) {
      editBtn.addEventListener("click", function (e) {
        e.preventDefault();
        if (state.selected) { openEditTask(state, rest, state.selected); }
      });
    }
    var editCloseBtn = document.getElementById("task-edit-close");
    if (editCloseBtn) {
      editCloseBtn.addEventListener("click", function (e) {
        e.preventDefault();
        closeEditTask(state);
      });
    }
    var editCancelBtn = document.getElementById("task-edit-cancel");
    if (editCancelBtn) {
      editCancelBtn.addEventListener("click", function (e) {
        e.preventDefault();
        closeEditTask(state);
      });
    }
    var editBackdropEl = document.getElementById("task-edit-backdrop");
    if (editBackdropEl) {
      editBackdropEl.addEventListener("click", function () {
        closeEditTask(state);
      });
    }
    var editSaveBtn = document.getElementById("task-edit-save");
    if (editSaveBtn) {
      editSaveBtn.addEventListener("click", function (e) {
        e.preventDefault();
        saveEditTask(state, rest);
      });
    }
    // The deps editor of the selected task lives in the task header
    // strip (#th-deps): delegated clicks on the chips' × buttons
    // (action stamps, same discipline as #tasks) rooted at the chip
    // list, and the dep button opening the #dep-picker modal — the
    // goal-picker pattern (open/close/save, Escape + backdrop close).
    var depsListWireEl = document.getElementById("task-deps-list");
    if (depsListWireEl) {
      depsListWireEl.addEventListener("click", function (e) {
        var node = e.target;
        while (node && node !== depsListWireEl && !node.action) { node = node.parentNode; }
        if (!node || !node.action) { return; }
        var a = node.action;
        if (a.op === "dep-remove" && a.task && a.dep) {
          removeDep(state, rest, a.task, a.dep);
        }
      });
    }
    var depOpenBtn = document.getElementById("th-dep-add-btn");
    if (depOpenBtn) {
      depOpenBtn.addEventListener("click", function (e) {
        e.preventDefault();
        openDepPicker(state);
      });
    }
    var depPickerCloseBtn = document.getElementById("dep-picker-close");
    if (depPickerCloseBtn) {
      depPickerCloseBtn.addEventListener("click", function (e) {
        e.preventDefault();
        closeDepPicker(state);
      });
    }
    var depPickerCancelBtn = document.getElementById("dep-picker-cancel");
    if (depPickerCancelBtn) {
      depPickerCancelBtn.addEventListener("click", function (e) {
        e.preventDefault();
        closeDepPicker(state);
      });
    }
    var depPickerBackdrop = document.getElementById("dep-picker-backdrop");
    if (depPickerBackdrop) {
      depPickerBackdrop.addEventListener("click", function () {
        closeDepPicker(state);
      });
    }
    var depPickerSaveBtn = document.getElementById("dep-picker-save");
    if (depPickerSaveBtn) {
      depPickerSaveBtn.addEventListener("click", function (e) {
        e.preventDefault();
        saveDepPicker(state, rest);
      });
    }
    // The create panel's dependency picker: purely CLIENT-side state
    // (state.createDeps) until the form is submitted — add pushes the
    // picker's current value, the rows' × buttons drop one id, and the
    // whole selection rides the POST /tasks payload as `depends_on`.
    var createDepAddBtn = document.getElementById("task-create-dep-add-btn");
    var createDepAddSel = document.getElementById("task-create-dep-add");
    var createDepsListWireEl = document.getElementById("task-create-deps-list");
    if (createDepAddBtn && createDepAddSel) {
      createDepAddBtn.addEventListener("click", function (e) {
        e.preventDefault();
        if (!createDepAddSel.value) { return; }
        if (!state.createDeps) { state.createDeps = []; }
        if (state.createDeps.indexOf(createDepAddSel.value) < 0) {
          state.createDeps.push(createDepAddSel.value);
          state.dom.renderCreateDeps(state);
        }
        createDepAddSel.value = "";
      });
    }
    if (createDepsListWireEl) {
      // The remove delegation sits on the LIST element (the rows'
      // parent — the same discipline as #tasks): the walk-up-the-.action
      // dispatch from e.target.
      createDepsListWireEl.addEventListener("click", function (e) {
        var node = e.target;
        while (node && node !== createDepsListWireEl && !node.action) {
          node = node.parentNode;
        }
        if (!node || !node.action || node.action.op !== "create-dep-remove") {
          return;
        }
        if (!state.createDeps) { return; }
        state.createDeps = state.createDeps.filter(function (d) {
          return d !== node.action.dep;
        });
        state.dom.renderCreateDeps(state);
      });
    }
    // The create panel's goal binding: the select's current value is
    // the pre-submit goal_id (the TUI Ctrl+L parity). The selection
    // lives in state.createGoalId — the change listener mirrors it so
    // the re-renders (goals_changed frames, panel re-opens) can clamp
    // or reset it; the submit reads the state, "(no goal)" sends
    // nothing.
    var createGoalSel = document.getElementById("task-create-goal-select");
    if (createGoalSel) {
      createGoalSel.addEventListener("change", function () {
        state.createGoalId = createGoalSel.value;
      });
    }
    // The sidebar's «Goals» section: read-only rows — a click routes
    // to the STANDALONE goals window (where the editing lives), through
    // the same walk-up-the-.action dispatch as the task ops. The
    // utility rows share the dispatch: "→ all goals…" carries the same
    // `goal-open` op as the tree rows (the full registry list),
    // "+ add goal" carries `goal-add` — the same window focused on the
    // creation form's title input (the TUI's GoalScreen add mode).
    var goalsListEl = document.getElementById("goals");
    if (goalsListEl) {
      goalsListEl.addEventListener("click", function (e) {
        var node = e.target;
        while (node && node !== goalsListEl && !node.action) { node = node.parentNode; }
        if (!node || !node.action) { return; }
        if (node.action.op !== "goal-open" && node.action.op !== "goal-add") {
          return;
        }
        if (!settingsMod) { return; }
        settingsMod.openGoalsModal(state, rest);
        if (node.action.op === "goal-add") {
          var newTitle = document.getElementById("goal-new-title");
          if (newTitle) { newTitle.focus(); }
        }
      });
    }
    // The sidebar's «Principles» section: the read-only rows carry no
    // action (stays that way), the «→ all principles…» utility row
    // opens the STANDALONE principles window (the full registry list +
    // the editor) — the same walk-up-the-.action dispatch, and the
    // same fresh GET /principles reseed the settings screen's open
    // performs.
    var principlesListEl = document.getElementById("principles");
    if (principlesListEl) {
      principlesListEl.addEventListener("click", function (e) {
        var node = e.target;
        while (node && node !== principlesListEl && !node.action) {
          node = node.parentNode;
        }
        if (!node || !node.action || node.action.op !== "principles-open") {
          return;
        }
        if (!settingsMod) { return; }
        settingsMod.openPrinciplesModal(state, rest);
      });
    }
    // The sidebar's «Goals» / «Principles» section heads: a click
    // toggles the SESSION-scoped collapse (state.catsCollapsed, the
    // same map the task status categories use); the re-render syncs
    // the section class and the head chevron.
    var goalsHeadBtn = document.getElementById("goals-head");
    if (goalsHeadBtn) {
      goalsHeadBtn.addEventListener("click", function (e) {
        e.preventDefault();
        state.catsCollapsed.goals = !state.catsCollapsed.goals;
        state.dom.renderGoals(state);
      });
    }
    var principlesHeadBtn = document.getElementById("principles-head");
    if (principlesHeadBtn) {
      principlesHeadBtn.addEventListener("click", function (e) {
        e.preventDefault();
        state.catsCollapsed.principles = !state.catsCollapsed.principles;
        state.dom.renderPrinciples(state);
      });
    }
    // The task-search dialog (the magnifier button's modal): open
    // focuses the text box; the box applies INSTANTLY (per keystroke,
    // client-side over the already-loaded list), the kind AND status
    // selects re-issue GET /tasks with the query param (the status
    // select is the deliberate web-over-TUI extension — the TUI Ctrl-F
    // dialog has no status filter). A result-row click selects the
    // task and closes the dialog; every other close (×, backdrop) just
    // clears the filters. The results list carries the delegated
    // .action walk (the #tasks discipline).
    var searchOpenBtn = document.getElementById("task-search-open");
    var filterText = document.getElementById("task-filter-text");
    if (searchOpenBtn) {
      searchOpenBtn.addEventListener("click", function (e) {
        e.preventDefault();
        openTaskSearch(state);
        if (filterText) { filterText.focus(); }
      });
    }
    if (filterText) {
      filterText.addEventListener("input", function () {
        setTaskFilter(state, rest, { text: filterText.value });
      });
    }
    var filterKind = document.getElementById("task-filter-kind");
    if (filterKind) {
      filterKind.addEventListener("change", function () {
        setTaskFilter(state, rest, { kind: filterKind.value });
      });
    }
    // The status select: the deliberate web-over-TUI extension — the
    // option set mirrors the sidebar's TASK_CATS and a change re-issues
    // GET /tasks with ?status= (the same setTaskFilter path the kind
    // select takes; the dialog's close still resets it).
    var filterStatus = document.getElementById("task-filter-status");
    if (filterStatus) {
      filterStatus.addEventListener("change", function () {
        setTaskFilter(state, rest, { status: filterStatus.value });
      });
    }
    var searchCloseBtn = document.getElementById("task-search-close");
    if (searchCloseBtn) {
      searchCloseBtn.addEventListener("click", function (e) {
        e.preventDefault();
        closeTaskSearch(state, rest);
      });
    }
    var searchBackdrop = document.getElementById("task-search-backdrop");
    if (searchBackdrop) {
      searchBackdrop.addEventListener("click", function () {
        closeTaskSearch(state, rest);
      });
    }
    var searchResultsEl = document.getElementById("task-search-results");
    if (searchResultsEl) {
      searchResultsEl.addEventListener("click", function (e) {
        var node = e.target;
        while (node && node !== searchResultsEl && !node.action) {
          node = node.parentNode;
        }
        if (!node || !node.action) { return; }
        var a = node.action;
        if (a.op === "search-select" && a.task) {
          searchPick(state, rest, a.task);
        } else if (a.op === "search-more") {
          // The display cursor: reveal the next page of the ALREADY
          // fetched hits (no refetch — the server sent them all).
          var s = state.taskSearch;
          if (s && s.hits) {
            s.shown = Math.min(s.hits.length, (s.shown || 0) + SEARCH_PAGE);
            state.dom.renderTaskSearch(state);
          }
        }
      });
    }
    // The confirm dialog itself: confirm issues the deferred destructive
    // request, cancel/Escape just close it (confirmResolve with ok=false).
    var confirmOkBtn = document.getElementById("confirm-ok");
    var confirmCancelBtn = document.getElementById("confirm-cancel");
    if (confirmOkBtn) {
      confirmOkBtn.addEventListener("click", function (e) {
        e.preventDefault();
        confirmResolve(state, rest, true);
      });
    }
    if (confirmCancelBtn) {
      confirmCancelBtn.addEventListener("click", function (e) {
        e.preventDefault();
        confirmResolve(state, rest, false);
      });
    }
    document.addEventListener("keydown", function (e) {
      // The Cmd-N / Ctrl-N, Cmd-F / Ctrl-F and Cmd-S / Ctrl-S shortcuts
      // (the parity of the #task-new-open, #task-search-open and
      // #settings-open buttons): every branch preventDefaults — both to
      // keep the browser's own bindings (Cmd-S save, Cmd-F find) out of
      // the way and to silence the WebKit unhandled-key beep in the
      // pywebview shell. Cmd/Ctrl-T / -W stay in tabs.js's capture
      // listener — this bubble-phase handler never touches them.
      var mod = e.metaKey || e.ctrlKey;
      if (mod) {
        var mkey = String(e.key || "").toLowerCase();
        if (mkey === "n") {
          e.preventDefault();
          openCreate(state);
          return;
        }
        if (mkey === "f") {
          e.preventDefault();
          openTaskSearch(state);
          var filterTextKb = document.getElementById("task-filter-text");
          if (filterTextKb) { filterTextKb.focus(); }
          return;
        }
        if (mkey === "s") {
          e.preventDefault();
          openSettingsVia(settingsMod, state, rest);
          renderOverlays(state);
          return;
        }
        // Any other mod-combo is not ours: leave it to the browser /
        // the other listeners (tabs.js handled it on the capture phase).
        return;
      }
      if (e.key === "Escape") {
        // Every Escape (handled rung or not) preventDefaults: without
        // it WebKit (the pywebview shell) plays the system
        // unhandled-key beep when the modal closes.
        e.preventDefault();
        // The Escape ladder: the topmost modal wins — the rungs follow
        // the served markup's stacking order (all .modal layers share
        // one z-index, so the later #confirm-layer sits above the
        // #task-search-modal, which sits above the dep/goal/ctx pickers,
        // which sit above the settings panel). Every rung is the
        // modal's own cancel semantics (the ×/Cancel button): the
        // search dialog closes AND resets its filters (closeTaskSearch),
        // the settings modal closes WITHOUT saving (closeSettings —
        // the drafts are discarded, a re-open re-seeds them from the
        // fresh GET dump).
        if (state.confirm) {
          confirmResolve(state, rest, false);
          return;
        }
        if (state.taskSearch && state.taskSearch.open) {
          closeTaskSearch(state, rest);
          return;
        }
        // The statistics modal (the header's chart button) — the same
        // rung discipline: Escape is the modal's own cancel.
        if (state.statsModal && state.statsModal.open) {
          closeStatsModal(state);
          return;
        }
        if (state.depPicker && state.depPicker.open) {
          closeDepPicker(state);
          return;
        }
        if (state.goalPicker && state.goalPicker.open) {
          closeGoalPicker(state);
          return;
        }
        if (state.ctxModal && state.ctxModal.open) {
          closeCtxModal(state);
          return;
        }
        // The principles window sits above the settings modal (the
        // served markup's stacking order — though the two cannot be
        // open at once: the sidebar entry is reachable only over the
        // run view), so its rung comes before the settings one.
        if (state.prinModal && state.prinModal.open && settingsMod) {
          settingsMod.closePrinciplesModal(state);
          return;
        }
        // The goals window — same rung discipline as the principles
        // window (a standalone modal over the run view).
        if (state.goalsModal && state.goalsModal.open && settingsMod) {
          settingsMod.closeGoalsModal(state);
          return;
        }
        // The settings modal is the bottommost overlay layer (the first
        // .modal-box of the served markup), so it sits last in the
        // ladder: with any other modal open Escape closes THAT one.
        if (state.view === "settings" && settingsMod) {
          settingsMod.closeSettings(state);
        }
      } else if (e.key === "Tab" && state.confirm) {
        // Focus trap: while the modal is open, Tab/Shift+Tab cycle
        // within the dialog's buttons instead of leaking into the page
        // behind the backdrop.
        trapConfirmFocus(state, e);
      }
    });
    // The task header's interactive chips: the context counter opens
    // the per-agent context modal, the goal button the goal picker.
    var ctxBtn = document.getElementById("th-ctx");
    if (ctxBtn) {
      ctxBtn.addEventListener("click", function (e) {
        e.preventDefault();
        openCtxModal(state, rest);
      });
    }
    var ctxCloseBtn = document.getElementById("ctx-modal-close");
    if (ctxCloseBtn) {
      ctxCloseBtn.addEventListener("click", function (e) {
        e.preventDefault();
        closeCtxModal(state);
      });
    }
    var ctxBackdrop = document.getElementById("ctx-backdrop");
    if (ctxBackdrop) {
      ctxBackdrop.addEventListener("click", function () {
        closeCtxModal(state);
      });
    }
    var ctxTabsEl = document.getElementById("ctx-tabs");
    if (ctxTabsEl) {
      // Delegated: one listener serves every tab button (they are
      // re-rendered per payload, each carrying an {op: "ctx-tab"} action).
      ctxTabsEl.addEventListener("click", function (e) {
        var target = e.target;
        if (target && target.action && target.action.op === "ctx-tab") {
          e.preventDefault();
          setCtxTab(state, target.action.agent);
        }
      });
    }
    // The statistics modal (the header's chart button → #stats-modal):
    // the open/close trio, the delegated tab strip and the delegated
    // body (the 14/30 period buttons carry {op: "stats-period"}).
    var statsOpenBtn = document.getElementById("stats-open");
    if (statsOpenBtn) {
      statsOpenBtn.addEventListener("click", function (e) {
        e.preventDefault();
        openStatsModal(state, rest);
      });
    }
    var statsCloseBtn = document.getElementById("stats-modal-close");
    if (statsCloseBtn) {
      statsCloseBtn.addEventListener("click", function (e) {
        e.preventDefault();
        closeStatsModal(state);
      });
    }
    var statsBackdrop = document.getElementById("stats-backdrop");
    if (statsBackdrop) {
      statsBackdrop.addEventListener("click", function () {
        closeStatsModal(state);
      });
    }
    var statsTabsWireEl = document.getElementById("stats-tabs");
    if (statsTabsWireEl) {
      statsTabsWireEl.addEventListener("click", function (e) {
        var target = e.target;
        if (target && target.action && target.action.op === "stats-tab") {
          e.preventDefault();
          setStatsTab(state, target.action.tab);
        }
      });
    }
    var statsBodyWireEl = document.getElementById("stats-body");
    if (statsBodyWireEl) {
      statsBodyWireEl.addEventListener("click", function (e) {
        var target = e.target;
        if (target && target.action && target.action.op === "stats-period") {
          e.preventDefault();
          setStatsPeriod(state, rest, target.action.days);
        }
      });
    }
    var goalBtn = document.getElementById("th-goal-btn");
    if (goalBtn) {
      goalBtn.addEventListener("click", function (e) {
        e.preventDefault();
        openGoalPicker(state);
      });
    }
    var goalPickerCloseBtn = document.getElementById("goal-picker-close");
    if (goalPickerCloseBtn) {
      goalPickerCloseBtn.addEventListener("click", function (e) {
        e.preventDefault();
        closeGoalPicker(state);
      });
    }
    var goalPickerCancelBtn = document.getElementById("goal-picker-cancel");
    if (goalPickerCancelBtn) {
      goalPickerCancelBtn.addEventListener("click", function (e) {
        e.preventDefault();
        closeGoalPicker(state);
      });
    }
    var goalPickerBackdrop = document.getElementById("goal-picker-backdrop");
    if (goalPickerBackdrop) {
      goalPickerBackdrop.addEventListener("click", function () {
        closeGoalPicker(state);
      });
    }
    var goalPickerSaveBtn = document.getElementById("goal-picker-save");
    if (goalPickerSaveBtn) {
      goalPickerSaveBtn.addEventListener("click", function (e) {
        e.preventDefault();
        saveGoalPicker(state, rest);
      });
    }
    // The merge screen's wiring (its own elements + the delegated
    // clicks of the file/hunk lists); the confirm gate is passed in so
    // the irreversible mains open the dialog instead of POSTing.
    if (mergeMod && mergeMod.wireMerge) {
      mergeMod.wireMerge(state, rest, function (kind, taskId) {
        askConfirm(state, kind, taskId);
      }, function () { renderOverlays(state); });
    }
    // The settings screen's wiring (its static fields, tab buttons,
    // save buttons and the delegated clicks of the dynamic lists). The
    // hook seam hands the goals window's editor «new task» button back
    // to THIS module (the create panel's owner): settings.js must never
    // require app.js, so the click travels as a callback.
    if (settingsMod && settingsMod.wireSettings) {
      settingsMod.wireSettings(state, rest, {
        openCreateFromGoal: function (goalId) {
          if (!goalId) { return; }
          if (settingsMod.closeGoalsModal) {
            settingsMod.closeGoalsModal(state);
          }
          openCreate(state, { goalId: goalId, kind: "research" });
        },
      });
    }
    // The header entry point into the settings screen. Opening one
    // overlay collapses the others (the create panel included).
    var settingsOpenBtn = document.getElementById("settings-open");
    if (settingsOpenBtn) {
      settingsOpenBtn.addEventListener("click", function (e) {
        e.preventDefault();
        openSettingsVia(settingsMod, state, rest);
        renderOverlays(state);
      });
    }
    // The header's deps-column toggle: flips the SESSION-scoped
    // state.depsHidden flag and mirrors it as the .hidden class on
    // #task-deps (the CSS rule that beats .active). Nothing is
    // persisted — a fresh page reveals the column again.
    var depsToggleBtn = document.getElementById("deps-toggle");
    if (depsToggleBtn) {
      depsToggleBtn.addEventListener("click", function (e) {
        e.preventDefault();
        state.depsHidden = !state.depsHidden;
        var depsEl = document.getElementById("task-deps");
        if (depsEl) {
          var parts = String(depsEl.className || "").split(" ")
            .filter(function (s) { return s && s !== "hidden"; });
          if (state.depsHidden) { parts.push("hidden"); }
          depsEl.className = parts.join(" ");
        }
      });
    }
  }

  function trapConfirmFocus(state, e) {
    var list = state.dom.confirmFocusables ? state.dom.confirmFocusables() : [];
    if (!list.length) { return; }
    var cur = typeof document !== "undefined" ? document.activeElement : null;
    var idx = list.indexOf(cur);
    var next;
    if (idx < 0) {
      next = list[0]; // focus wandered out (or never entered) — pull it back
    } else {
      var dir = e.shiftKey ? -1 : 1;
      next = list[(idx + dir + list.length) % list.length];
    }
    if (next && next.focus) { next.focus(); }
    if (e.preventDefault) { e.preventDefault(); }
  }

  function boot() {
    var token = window.__DR_TOKEN__ || tokenFromLocation();
    var state = createState(browserDom());
    connect(state, token);
    var rest = restClient(fetchTransport(token));
    wireForms(state, rest);
    loadTasks(state, rest);
    loadSidebarGoals(state, rest);
    loadSidebarPrinciples(state, rest);
    loadStatusbar(state, rest);
    // The header's ticking status timer (active/testing only — see
    // tickHeader): one cheap re-render a second, no fetches.
    setInterval(function () { tickHeader(state); }, 1000);
    return state;
  }

  // -- exports / auto-boot ---------------------------------------------------------

  var api = {
    createState: createState,
    applyFrame: applyFrame,
    browserDom: browserDom,
    boot: boot,
    // W2 task panel
    restClient: restClient,
    loadTasks: loadTasks,
    createTask: createTask,
    sendInput: sendInput,
    setHold: setHold,
    moveInQueue: moveInQueue,
    cancelTask: cancelTask,
    markDone: markDone,
    deleteTask: deleteTask,
    setKind: setKind,
    stopRun: stopRun,
    nudgeRun: nudgeRun,
    setDeps: setDeps,
    setCondition: setCondition,
    addDep: addDep,
    removeDep: removeDep,
    // confirm dialog over the destructive lifecycle ops
    askConfirm: askConfirm,
    confirmResolve: confirmResolve,
    // the transcript feed shapers of GET /tasks/{id}/messages (the main
    // timeline's history base)
    extractActivity: extractActivity,
    feedFromPayload: feedFromPayload,
    // todo panel (the selected task's checklist, read-only)
    loadTodos: loadTodos,
    extractTodos: extractTodos,
    maybeRefreshTodos: maybeRefreshTodos,
    // task header (the selected task's summary strip)
    loadHeader: loadHeader,
    tickHeader: tickHeader,
    maybeRefreshHeader: maybeRefreshHeader,
    clearHeader: clearHeader,
    // the strip's action toolbar (the pure visibility matrix — the
    // headless tests' introspection seam)
    toolbarPlan: toolbarPlan,
    // context modal (one modal, one tab per agent)
    openCtxModal: openCtxModal,
    closeCtxModal: closeCtxModal,
    setCtxTab: setCtxTab,
    loadCtx: loadCtx,
    // statistics modal (the TUI Ctrl+G dialog's web counterpart)
    openStatsModal: openStatsModal,
    closeStatsModal: closeStatsModal,
    setStatsTab: setStatsTab,
    setStatsPeriod: setStatsPeriod,
    loadStats: loadStats,
    // goal picker (the header's assign/change-goal dialog)
    openGoalPicker: openGoalPicker,
    closeGoalPicker: closeGoalPicker,
    setGoal: setGoal,
    // dep picker (the header's add-dependency dialog)
    openDepPicker: openDepPicker,
    closeDepPicker: closeDepPicker,
    saveGoalPicker: saveGoalPicker,
    // the task-condition editor (the header's Edit dialog, Ctrl+E analog)
    openEditTask: openEditTask,
    closeEditTask: closeEditTask,
    saveEditTask: saveEditTask,
    originalCondition: originalCondition,
    // sidebar «Goals» section (read-only goal tree)
    loadSidebarGoals: loadSidebarGoals,
    loadSidebarPrinciples: loadSidebarPrinciples,
    // status bar (the bottom row of setting indicators)
    loadStatusbar: loadStatusbar,
    // the create-task panel (the MAIN area overlay)
    openCreate: openCreate,
    closeCreate: closeCreate,
    // staged image attachments (the TUI chips parity): the staging
    // rules + the payload shapers (the headless tests' introspection seam)
    stageAttachment: stageAttachment,
    removeStagedAttachment: removeStagedAttachment,
    clearStagedAttachments: clearStagedAttachments,
    renderAttachChips: renderAttachChips,
    stagedCreateFields: stagedCreateFields,
    stagedUploadRefs: stagedUploadRefs,
    attachMediaTypeOf: attachMediaTypeOf,
    // main timeline (the selected task's history view)
    loadViewedTranscript: loadViewedTranscript,
    reloadTimeline: reloadTimeline,
    // merge screen (M3 — the logic lives in merge.js)
    openMerge: function (state, rest, taskId) {
      return openMergeVia(mergeMod, state, rest, taskId);
    },
    openMergeList: function (state, rest) {
      return openMergeListVia(mergeMod, state, rest);
    },
    closeMerge: function (state) {
      if (mergeMod) { return mergeMod.closeMerge(state); }
      return state;
    },
    loadMerge: function (state, rest, taskId) {
      return mergeMod ? mergeMod.loadMerge(state, rest, taskId) : Promise.resolve(null);
    },
    loadMergeFile: function (state, rest, taskId, path) {
      return mergeMod
        ? mergeMod.loadMergeFile(state, rest, taskId, path)
        : Promise.resolve(null);
    },
    resolveHunks: function (state, rest, taskId, path, choice, hunk) {
      return mergeMod
        ? mergeMod.resolveHunks(state, rest, taskId, path, choice, hunk)
        : Promise.resolve(null);
    },
    prepareMerge: function (state, rest, taskId) {
      return mergeMod ? mergeMod.prepareMerge(state, rest, taskId) : Promise.resolve(null);
    },
    runChecks: function (state, rest, taskId) {
      return mergeMod ? mergeMod.runChecks(state, rest, taskId) : Promise.resolve(null);
    },
    commitMerge: function (state, rest, taskId) {
      return mergeMod ? mergeMod.commitMerge(state, rest, taskId) : Promise.resolve(null);
    },
    abortMerge: function (state, rest, taskId) {
      return mergeMod ? mergeMod.abortMerge(state, rest, taskId) : Promise.resolve(null);
    },
    ffMerge: function (state, rest, taskId) {
      return mergeMod ? mergeMod.ffMerge(state, rest, taskId) : Promise.resolve(null);
    },
    runResolver: function (state, rest, taskId) {
      return mergeMod ? mergeMod.runResolver(state, rest, taskId) : Promise.resolve(null);
    },
    applyMergeFrame: function (state, frame) {
      return mergeMod ? mergeMod.applyMergeFrame(state, frame) : state;
    },
    mergeActions: function (snap) {
      return mergeMod ? mergeMod.mergeActions(snap) : {};
    },
    // settings screen (S4 — the logic lives in settings.js)
    openSettings: function (state, rest) {
      return openSettingsVia(settingsMod, state, rest);
    },
    closeSettings: function (state) {
      if (settingsMod) { return settingsMod.closeSettings(state); }
      return state;
    },
    setSettingsTab: function (state, tab) {
      if (settingsMod) { return settingsMod.setSettingsTab(state, tab); }
      return state;
    },
    loadSettings: function (state, rest) {
      return settingsMod ? settingsMod.loadSettings(state, rest) : Promise.resolve(null);
    },
    loadModels: function (state, rest) {
      return settingsMod ? settingsMod.loadModels(state, rest) : Promise.resolve(null);
    },
    loadGoals: function (state, rest) {
      return settingsMod ? settingsMod.loadGoals(state, rest) : Promise.resolve(null);
    },
    loadPrinciples: function (state, rest) {
      return settingsMod ? settingsMod.loadPrinciples(state, rest) : Promise.resolve(null);
    },
    saveSettingsTab: function (state, rest, tab) {
      return settingsMod
        ? settingsMod.saveSettingsTab(state, rest, tab)
        : Promise.resolve(null);
    },
    saveModels: function (state, rest) {
      return settingsMod ? settingsMod.saveModels(state, rest) : Promise.resolve(null);
    },
    // the provider catalog + chains (the models tab's user-level
    // sections — the logic lives in settings.js)
    loadCatalog: function (state, rest) {
      return settingsMod ? settingsMod.loadCatalog(state, rest) : Promise.resolve(null);
    },
    saveProviders: function (state, rest) {
      return settingsMod ? settingsMod.saveProviders(state, rest) : Promise.resolve(null);
    },
    saveChains: function (state, rest) {
      return settingsMod ? settingsMod.saveChains(state, rest) : Promise.resolve(null);
    },
    providersDraftDiffers: function (state) {
      return settingsMod ? settingsMod.providersDraftDiffers(state) : false;
    },
    chainsDraftDiffers: function (state) {
      return settingsMod ? settingsMod.chainsDraftDiffers(state) : false;
    },
    addProvider: function (state, name) {
      if (settingsMod) { return settingsMod.addProvider(state, name); }
      return state;
    },
    removeProvider: function (state, pi) {
      if (settingsMod) { return settingsMod.removeProvider(state, pi); }
      return state;
    },
    addProviderModel: function (state, pi, modelId) {
      if (settingsMod) { return settingsMod.addProviderModel(state, pi, modelId); }
      return state;
    },
    removeProviderModel: function (state, pi, mi) {
      if (settingsMod) { return settingsMod.removeProviderModel(state, pi, mi); }
      return state;
    },
    checkProvider: function (state, rest, pi) {
      return settingsMod ? settingsMod.checkProvider(state, rest, pi) : Promise.resolve(null);
    },
    fetchProviderModels: function (state, rest, pi) {
      return settingsMod
        ? settingsMod.fetchProviderModels(state, rest, pi)
        : Promise.resolve(null);
    },
    addChainRef: function (state, role, ref) {
      if (settingsMod) { return settingsMod.addChainRef(state, role, ref); }
      return state;
    },
    removeChainRef: function (state, role, index) {
      if (settingsMod) { return settingsMod.removeChainRef(state, role, index); }
      return state;
    },
    addSkill: function (state, role, name) {
      if (settingsMod) { return settingsMod.addSkill(state, role, name); }
      return state;
    },
    removeSkill: function (state, role, name) {
      if (settingsMod) { return settingsMod.removeSkill(state, role, name); }
      return state;
    },
    startGoalEdit: function (state, goalId) {
      if (settingsMod) { return settingsMod.startGoalEdit(state, goalId); }
      return state;
    },
    cancelGoalEdit: function (state) {
      if (settingsMod) { return settingsMod.cancelGoalEdit(state); }
      return state;
    },
    saveGoalEdit: function (state, rest) {
      return settingsMod ? settingsMod.saveGoalEdit(state, rest) : Promise.resolve(null);
    },
    reparentGoal: function (state, rest, goalId, parentId) {
      return settingsMod
        ? settingsMod.reparentGoal(state, rest, goalId, parentId)
        : Promise.resolve(null);
    },
    archiveGoal: function (state, rest, goalId) {
      return settingsMod
        ? settingsMod.archiveGoal(state, rest, goalId)
        : Promise.resolve(null);
    },
    createGoal: function (state, rest, fields) {
      return settingsMod
        ? settingsMod.createGoal(state, rest, fields)
        : Promise.resolve(null);
    },
    startPrincipleEdit: function (state, id) {
      if (settingsMod) { return settingsMod.startPrincipleEdit(state, id); }
      return state;
    },
    cancelPrincipleEdit: function (state) {
      if (settingsMod) { return settingsMod.cancelPrincipleEdit(state); }
      return state;
    },
    savePrincipleEdit: function (state, rest) {
      return settingsMod
        ? settingsMod.savePrincipleEdit(state, rest)
        : Promise.resolve(null);
    },
    // the standalone principles window (the sidebar's «→ all
    // principles…» entry — the logic lives in settings.js)
    openPrinciplesModal: function (state, rest) {
      return settingsMod
        ? settingsMod.openPrinciplesModal(state, rest)
        : Promise.resolve(null);
    },
    closePrinciplesModal: function (state) {
      if (settingsMod) { return settingsMod.closePrinciplesModal(state); }
      return state;
    },
    // the standalone goals window (the sidebar's Goals section entries
    // — the logic lives in settings.js)
    openGoalsModal: function (state, rest) {
      return settingsMod
        ? settingsMod.openGoalsModal(state, rest)
        : Promise.resolve(null);
    },
    closeGoalsModal: function (state) {
      if (settingsMod) { return settingsMod.closeGoalsModal(state); }
      return state;
    },
    applySettingsFrame: function (state, frame) {
      return settingsMod ? settingsMod.applySettingsFrame(state, frame) : state;
    },
    applyGoalsFrame: function (state, frame) {
      return settingsMod ? settingsMod.applyGoalsFrame(state, frame) : state;
    },
    applyPrinciplesFrame: function (state, frame) {
      return settingsMod ? settingsMod.applyPrinciplesFrame(state, frame) : state;
    },
    selectTask: selectTask,
    mergeTask: mergeTask,
    // task-list filters (search + status/kind params + reset)
    setTaskFilter: setTaskFilter,
    clearTaskFilters: clearTaskFilters,
    visibleTasks: visibleTasks,
    // the task-search dialog (the magnifier button's modal)
    openTaskSearch: openTaskSearch,
    closeTaskSearch: closeTaskSearch,
    searchPick: searchPick,
    runTaskSearch: runTaskSearch,
    wireForms: wireForms,
    RestError: RestError,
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
