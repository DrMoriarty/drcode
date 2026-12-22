/* drcode web client — the settings screen (S4), the HTTP counterpart of
 * the TUI project-settings dialogs over the S1–S3 REST surface:
 *
 *   GET   /settings              — the full ProjectSettings dump, secrets
 *                                  (github_token / voice_api_key) masked
 *                                  to "***"
 *   PATCH /settings              — a PARTIAL update: only the fields the
 *                                  user actually changed travel in the
 *                                  body (the server merges over the live
 *                                  settings and validates as a whole)
 *   GET   /settings/models       — the per-role model slots + customs
 *                                  (api_key masked) + the role overrides
 *   PUT   /settings/models       — the TUI-dialog Apply shape: every
 *                                  group present in the body REPLACES
 *                                  its stored counterpart
 *   GET/PUT /settings/providers  — the user-level provider catalog
 *                                  (~/.config/drcode/models.json), the
 *                                  WHOLESALE save (api_key masked; the
 *                                  "***" sentinel keeps the stored key)
 *   POST /settings/providers/check        — the connection probe over
 *                                  the DRAFT values (no save needed)
 *   POST /settings/providers/fetch-models — the /models auto-discovery
 *                                  over the DRAFT values (merged
 *                                  client-side: fresh ids appended,
 *                                  hand edits and prices preserved)
 *   GET/PUT /settings/chains     — the per-role ordered fallback chains
 *                                  (at most 3 references per role, no
 *                                  subagent chain)
 *   POST /settings/voice/check   — the audio-API availability probe over
 *                                  the DRAFT voice field values (the
 *                                  masked api_key sentinel resolves to
 *                                  the stored key server-side)
 *   POST /settings/voice/tts-test — the test voicing: the check-passed
 *                                  phrase synthesized on the draft TTS
 *                                  model, base64 WAV back (the browser
 *                                  plays it)
 *   GET/POST /goals, PATCH /goals/{id}      — the goals registry
 *   GET /principles, PATCH /principles/{id} — the principles registry
 *
 * The screen is organized as TWELVE sidebar groups (tasks / git /
 * limits / subagents / context / skills / github / notify / voice /
 * models-roles / providers / chains) — a vertical nav left, the group's
 * content right; a click is a pure client-side switch (setSettingsTab).
 * The ONE common footer (no per-group save buttons) saves them:
 * saveAllSettings PATCHes every PATCH family (project / agents /
 * github — the groups sharing the draft) that carries a real
 * draft-vs-base diff and PUTs the models / providers / chains drafts
 * when they differ — «apply» then stays open, «save» closes the modal.
 * Every field whose draft value differs from its loaded base carries
 * the .set-dirty highlight (one accent frame for text/checkbox/select
 * and the dynamically rendered inputs; toggled live in the field
 * listeners — returning a value to its original clears the class at
 * once — and recomputed on every render, so a successful apply/save
 * re-seed clears them all naturally).
 * The goals registry has NO tab here — editing lives in the standalone
 * goals window (the sidebar's Goals section entries, below);
 * loadGoals serves that window and its WS frames. The principles
 * registry likewise has NO tab — editing lives in the standalone
 * principles window (the sidebar's «→ all principles…» entry, below);
 * loadPrinciples serves that window and its WS frames. Live updates
 * follow the server's WS frames —
 * settings_changed (its payload carries the fresh masked settings and,
 * for a models PUT, the models projection), goals_changed (the display
 * tree) and principles_changed (the listing) patch the screen in place,
 * NO polling anywhere.
 *
 * Editing model — one draft per surface:
 *
 *   - the project / agents / github PATCH families' groups share ONE
 *     draft seeded from the GET dump (secrets stay masked in the
 *     draft); every input listener writes back into it, every render
 *     fills the fields FROM it, so a re-render (a frame, a group
 *     switch) never clobbers typing;
 *   - a save diffs the draft against its seed and sends ONLY the
 *     changed fields — the PATCH form of one family never clobbers
 *     the other families' fields (and a masked secret is NEVER echoed
 *     back: "***" in an input is the GET sentinel, not a value);
 *   - the models family (the models-roles / providers / chains groups)
 *     has its own drafts: the slots draft (as "unset"/"custom"/
 *     "named:provider/model" strings + full custom entries with the
 *     masked key) saves with one PUT carrying every group — the exact
 *     draft shape the TUI dialog applies; the user-level provider
 *     catalog is one draft list saved WHOLESALE by the common footer
 *     (its model lists render into fixed-height scroll containers and
 *     narrow live under a case-insensitive substring filter — view
 *     state only, never saved), the chains are one draft map
 *     (role → ordered refs) saved in one PUT; check / fetch act on the
 *     draft values without saving; a masked api_key ("***") is echoed
 *     back as the sentinel and the server keeps the stored plaintext
 *     key.
 *   - the goal/principle editors are one static block each, seeded on
 *     open (state.settings.goalDraft / prinDraft) and diffed on save.
 *
 * A save re-seeds the drafts from the response (the authoritative fresh
 * masked dump); a settings_changed frame arriving while the user is
 * mid-edit updates the underlying data but deliberately leaves the
 * drafts alone — the user's typing wins until save or refresh.
 *
 * The screen keeps the webui disciplines (the same ones merge.js lives
 * by): the DOM is touched ONLY through the settingsDom() adapter with
 * the minimal element surface the headless tests shim; every op claims
 * an in-flight key (app.js's opClaim semantics, helpers duplicated —
 * app.js requires THIS module, never the reverse); a failed request
 * degrades into an error toast; superseded loads are discarded by
 * request ordinals.
 *
 * Structure:
 *   initSettingsState(state)         — the screen's state slice
 *   openSettings / closeSettings     — the routing (state.view = "settings")
 *   setSettingsTab(state, group)     — the sidebar group switch (pure
 *                                      client-side)
 *   loadSettings / loadModels /      — the read surface (one ordinal per
 *   loadGoals / loadPrinciples         resource; loadGoals serves the
 *                                      goals window and loadPrinciples
 *                                      the principles window — not a
 *                                      settings tab)
 *   saveSettingsTab(state, rest, family, patch?)
 *                                    — the PATCH (diffed draft → 400s
 *                                      degrade into toasts; a staged
 *                                      patch may be passed by the
 *                                      saveAll chain)
 *   saveAllSettings(state, rest, close)
 *                                    — the common footer's engine
 *                                      (per-family PATCHes over the
 *                                      real diffs + the conditional
 *                                      models/providers/chains PUTs;
 *                                      close=true exits the modal)
 *   modelsDraftDiffers(state)        — the models PUT gate (draft vs base)
 *   saveModels(state, rest)          — the PUT (validated draft)
 *   addSkill / removeSkill           — the skills_enabled editor
 *   startGoalEdit / saveGoalEdit /   — the goal editor + create +
 *   reparentGoal / moveGoal /         reparent / sibling reorder /
 *   archiveGoal / createGoal /        archive (PATCHes)
 *   cancelGoalEdit
 *   openGoalsModal / closeGoalsModal — the standalone goals window
 *                                      (the sidebar's Goals section
 *                                      entries; the ONLY goals surface
 *                                      — it owns the editing state + the
 *                                      render path)
 *   startPrincipleEdit /             — the principle editor (body/status;
 *   savePrincipleEdit / cancelPrincipleEdit   the principles window's)
 *   openPrinciplesModal /            — the standalone principles window
 *   closePrinciplesModal               (the sidebar's «→ all principles…»
 *                                      entry; the ONLY principles surface
 *                                      — it owns the editing state + the
 *                                      render path)
 *   applySettingsFrame /             — the three WS frame reducers
 *   applyGoalsFrame /
 *   applyPrinciplesFrame
 *   settingsDom()                    — the real-DOM adapter (renderSettings)
 *   wireSettings(state, rest, hooks) — the browser wiring (listeners);
 *                                      hooks.openCreateFromGoal(goalId)
 *                                      is the app-level seam the goal
 *                                      editor's «new task» button fires
 *                                      (the create panel lives in app.js)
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

  // -- the static field tables ---------------------------------------------------

  var SECRET_MASK = "***";
  var ROLES = ["coding", "research", "tester", "compaction", "resolver", "subagent"];
  var SKILL_ROLES = ["coder", "researcher", "tester"];
  var EFFORTS = ["minimal", "low", "medium", "high", "off"];
  var GOAL_TYPES = ["idea", "goal", "milestone"];
  /* The fallback-chain roles (the TUI AgentChainsScreen's CHAIN_ROLES —
   * the server's providers.py owns the definition; no subagent chain) */
  var CHAIN_ROLES = ["coding", "research", "tester", "compaction", "resolver"];
  var CHAIN_MAX = 3;

  /* The settings screen's GROUP table: the sidebar's twelve groups,
   * each a { title, family, fields } triple. `family` names the draft
   * family the group's fields edit — the PATCH surface of
   * saveAllSettings (project/agents/github families share the one
   * GET /settings dump draft; the "models" family has no static
   * fields, its three groups render dynamically over the models /
   * providers / chains drafts). The three project-family groups mirror
   * the TUI's Project-environment dialog, subagents/context the
   * Agent-runtime one (tui/task_settings_dialog.py); the github /
   * notify / voice groups carry the VOICE section (the TUI
   * voice_dialog's web parity — the audio-API fields, the four
   * announcement toggles, the language and the check button over the
   * two voice routes above); the models-roles / providers / chains
   * groups are the exact web mirror of the three TUI model windows
   * (ProjectModelSettingsDialog / ModelCatalogScreen /
   * AgentChainsScreen). The skills editor, the model slots and the
   * catalogs render dynamically (see the renderers) — they are not
   * part of this table. */
  var GROUPS = {
    tasks: {
      title: "Выполнение задач",
      family: "project",
      fields: [
        { id: "set-completed_retention", key: "completed_retention", kind: "text" },
        { id: "set-verification", key: "verification", kind: "text" },
        { id: "set-max_dev_rounds", key: "max_dev_rounds", kind: "num" },
        { id: "set-agent_creates_drafts", key: "agent_creates_drafts", kind: "bool" },
        { id: "set-generate_task_titles", key: "generate_task_titles", kind: "bool" },
        { id: "set-esc_abort", key: "esc_abort", kind: "text" },
      ],
    },
    git: {
      title: "Git и репозиторий",
      family: "project",
      fields: [
        { id: "set-gp-tester", key: "git_policy.tester", kind: "text" },
        { id: "set-gp-research", key: "git_policy.research", kind: "text" },
        { id: "set-task_isolation", key: "task_isolation", kind: "boolenum", on: "worktree" },
        { id: "set-isolation_start_branch", key: "isolation_start_branch", kind: "text" },
        { id: "set-worktree_removal", key: "worktree_removal", kind: "text" },
        { id: "set-worktree_snapshot", key: "worktree_snapshot", kind: "text" },
      ],
    },
    limits: {
      title: "Ограничения и среда",
      family: "project",
      fields: [
        { id: "set-parallel_tasks", key: "parallel_tasks", kind: "num" },
        { id: "set-parallel_testers", key: "parallel_testers", kind: "num" },
        { id: "set-keep_awake", key: "keep_awake", kind: "bool" },
        { id: "set-mcp_enabled", key: "mcp_enabled", kind: "bool" },
        { id: "set-hard_sandbox", key: "hard_sandbox", kind: "bool" },
        { id: "set-principles_mode", key: "principles_mode", kind: "text" },
      ],
    },
    subagents: {
      title: "Субагенты",
      family: "agents",
      fields: [
        { id: "set-subagents_coder", key: "subagents_coder", kind: "num" },
        { id: "set-subagents_researcher", key: "subagents_researcher", kind: "num" },
        { id: "set-task_sizer", key: "task_sizer", kind: "boolenum", on: "on" },
      ],
    },
    context: {
      title: "Контекст и инструменты",
      family: "agents",
      fields: [
        { id: "set-code_index_mode", key: "code_index_mode", kind: "boolenum", on: "on" },
        { id: "set-eviction_hint", key: "eviction_hint", kind: "bool" },
        { id: "set-auto_context_unloading", key: "auto_context_unloading", kind: "bool" },
        { id: "set-todo_tail", key: "todo_tail", kind: "bool" },
        { id: "set-background_compaction", key: "background_compaction", kind: "bool" },
        { id: "set-thinking_keep_recent_turns", key: "thinking_keep_recent_turns", kind: "num" },
        { id: "set-compaction_resume_min_tokens", key: "compaction_resume_min_tokens", kind: "num" },
        { id: "set-stall_nudge", key: "stall_nudge", kind: "text" },
        { id: "set-tool_batch_limit", key: "tool_batch_limit", kind: "num" },
        { id: "set-redact_secrets_on_completion", key: "redact_secrets_on_completion", kind: "bool" },
        // the web-fetch cage (a tool's network gating — "инструменты"):
        // the mode, the allow/block host lists and the local-network
        // exception (comma text ⇄ arrays)
        { id: "set-web_fetch_mode", key: "web_fetch_mode", kind: "text" },
        { id: "set-web_fetch_allow_hosts", key: "web_fetch_allow_hosts", kind: "hosts" },
        { id: "set-web_fetch_block_hosts", key: "web_fetch_block_hosts", kind: "hosts" },
        { id: "set-local_network_allow", key: "local_network_allow", kind: "hosts" },
      ],
    },
    skills: { title: "Skills", family: "agents", fields: [] },
    github: {
      title: "GitHub",
      family: "github",
      fields: [
        { id: "set-github_enabled", key: "github_enabled", kind: "bool" },
        { id: "set-github_token", key: "github_token", kind: "secret" },
        { id: "set-github_repo", key: "github_repo", kind: "text" },
        { id: "set-github_sync_interval", key: "github_sync_interval", kind: "text" },
      ],
    },
    notify: {
      title: "Уведомления",
      family: "github",
      fields: [
        { id: "set-notifications_enabled", key: "notifications_enabled", kind: "bool" },
        { id: "set-ntfy_topic", key: "ntfy_topic", kind: "text" },
      ],
    },
    voice: {
      title: "Голос",
      family: "github",
      fields: [
        { id: "set-voice_api_url", key: "voice_api_url", kind: "text" },
        { id: "set-voice_api_key", key: "voice_api_key", kind: "secret" },
        { id: "set-voice_asr_model", key: "voice_asr_model", kind: "text" },
        { id: "set-voice_tts_model", key: "voice_tts_model", kind: "text" },
        { id: "set-voice_tts_voice", key: "voice_tts_voice", kind: "text" },
        { id: "set-voice_tts_completed", key: "voice_tts_completed", kind: "bool" },
        { id: "set-voice_tts_tester_failed", key: "voice_tts_tester_failed", kind: "bool" },
        { id: "set-voice_tts_queue_empty", key: "voice_tts_queue_empty", kind: "bool" },
        { id: "set-voice_tts_clarification", key: "voice_tts_clarification", kind: "bool" },
        { id: "set-voice_language", key: "voice_language", kind: "text" },
      ],
    },
    "models-roles": { title: "Модели по ролям", family: "models", fields: [] },
    providers: { title: "Провайдеры", family: "models", fields: [] },
    chains: { title: "Fallback-цепочки", family: "models", fields: [] },
  };

  /* The sidebar order (Object key order is the definition order —
   * pinned here for clarity). */
  var GROUP_IDS = [
    "tasks", "git", "limits", "subagents", "context", "skills",
    "github", "notify", "voice", "models-roles", "providers", "chains",
  ];

  /* The PATCH families of saveAllSettings (the "models" family saves
   * through the conditional PUTs, not a PATCH). */
  var PATCH_FAMILIES = ["project", "agents", "github"];

  function groupFields(group) {
    return (GROUPS[group] || {}).fields || [];
  }

  function familyDefs(family) {
    /* Every static field def of one PATCH family: the groups sharing
     * the family's draft, concatenated in sidebar order. */
    var out = [];
    GROUP_IDS.forEach(function (g) {
      if ((GROUPS[g].family) === family) {
        out = out.concat(GROUPS[g].fields);
      }
    });
    return out;
  }

  function allDefs() {
    return familyDefs("project").concat(familyDefs("agents"), familyDefs("github"));
  }

  function draftGet(src, def) {
    var key = def.key;
    if (key.indexOf("git_policy.") === 0) {
      return src && src.git_policy ? src.git_policy[key.slice(11)] : undefined;
    }
    return src ? src[key] : undefined;
  }

  function dumpGet(dump, key) {
    /* The same dotted-key read against a raw API dump. */
    if (key.indexOf("git_policy.") === 0) {
      return dump && dump.git_policy ? dump.git_policy[key.slice(11)] : undefined;
    }
    return dump ? dump[key] : undefined;
  }

  function draftSet(dst, def, value) {
    var key = def.key;
    if (key.indexOf("git_policy.") === 0) {
      if (!dst.git_policy) { dst.git_policy = {}; }
      dst.git_policy[key.slice(11)] = value;
      return;
    }
    dst[key] = value;
  }

  /* The canonical form a diff compares: numbers through Number (an
   * empty / junk input counts as UNCHANGED — the int fields have no
   * "cleared" state on the server), host lists as arrays, booleans
   * strict, boolenums as checked-vs-on. */
  function canon(def, v) {
    var kind = def.kind;
    if (kind === "bool") { return !!v; }
    if (kind === "boolenum") { return v === def.on; }
    if (kind === "num") {
      var n = typeof v === "number" ? v : parseInt(v, 10);
      return isNaN(n) ? null : n;
    }
    if (kind === "hosts") {
      return String(v == null ? "" : v)
        .split(",").map(function (s) { return s.trim(); })
        .filter(function (s) { return !!s; });
    }
    return String(v == null ? "" : v);
  }

  /* The int fields' codec: the numeric value when the input parses
   * (the strict before-validators — tool_batch_limit's offered-options
   * guard, the compaction/thinking coercion — reject strings, so a
   * select/number field must travel as a NUMBER, not "16"), the raw
   * string otherwise (an empty/cleared input stays "" — canon maps it
   * to null, the unchanged marker). */
  function numDraft(raw) {
    if (raw === "" || raw == null) { return ""; }
    var n = Number(raw);
    return isNaN(n) ? raw : n;
  }

  function eq(a, b) {
    return JSON.stringify(a) === JSON.stringify(b);
  }

  function copy(v) {
    return JSON.parse(JSON.stringify(v === undefined ? null : v));
  }

  /* -- the dirty-field highlight ------------------------------------------------
   * Any field whose draft value differs from its loaded base gets ONE
   * class (.set-dirty — the same accent frame for text/checkbox/select
   * and the dynamic models-tab inputs). The comparison reuses the
   * canon buildPatch diffs with, so a field is highlighted exactly
   * when it would travel in a PATCH/PUT. The class is toggled in the
   * render path (fillStatic / renderModels / renderSkills) AND
   * directly in the field listeners (bind), so returning a field to
   * its original value clears the highlight at once; a successful
   * save/apply re-seeds the drafts from the server dump and the
   * re-render clears every class naturally. */
  var DIRTY_CLASS = "set-dirty";

  function setDirty(node, on) {
    var tokens = String(node.className || "")
      .split(/\s+/)
      .filter(function (t) { return t && t !== DIRTY_CLASS; });
    if (on) { tokens.push(DIRTY_CLASS); }
    node.className = tokens.join(" ");
  }

  function fieldChanged(state, def) {
    /* The static GROUPS comparison: draft vs base through the
     * same canon the PATCH diff uses; a masked secret never counts as
     * changed ("***" is the GET sentinel, not a value). */
    var s = state.settings;
    if (!s.draft || !s.base) { return false; }
    var v = draftGet(s.draft, def);
    if (def.kind === "secret" && v === SECRET_MASK) { return false; }
    return !eq(canon(def, v), canon(def, draftGet(s.base, def)));
  }

  function modelsFieldChanged(state, fname, role) {
    /* The models tab's per-field comparison against the mBase
     * snapshot (the same groups modelsDraftDiffers compares, one
     * field at a time). */
    var s = state.settings;
    if (!s.mDraft || !s.mBase) { return false; }
    var d = s.mDraft;
    var b = s.mBase;
    if (fname === "slot" || fname === "named") {
      return d.slots[role] !== b.slots[role];
    }
    if (fname === "cmodel" || fname === "cbase" || fname === "ckey") {
      var f = fname === "cmodel" ? "model"
        : fname === "cbase" ? "base_url" : "api_key";
      var dv = d.customs[role] || {};
      var bv = b.customs[role] || {};
      return (dv[f] || "") !== (bv[f] || "");
    }
    if (fname === "tok") {
      return String(d.tokens[role] || "") !== String(b.tokens[role] || "");
    }
    if (fname === "to") {
      return String(d.timeouts[role] || "") !== String(b.timeouts[role] || "");
    }
    if (fname === "eff") {
      return String(d.efforts[role] || "") !== String(b.efforts[role] || "");
    }
    return false;
  }

  function provFieldChanged(state, node) {
    /* The catalog section's per-field comparison against the pBase
     * snapshot: one provider field (fname → key) or one model-entry
     * field (fmodel set). A provider/model with no base counterpart
     * (freshly added) is dirty by definition. */
    var s = state.settings;
    if (!s.pDraft || !s.pBase) { return false; }
    var cur = s.pDraft[node.fprov];
    var base = s.pBase[node.fprov];
    if (!cur) { return false; }
    if (!base) { return true; }
    if (node.fmodel !== undefined) {
      var cm = (cur.models || [])[node.fmodel];
      var bm = (base.models || [])[node.fmodel];
      if (!cm || !bm) { return true; }
      var key = node.fname === "pmid" ? "id"
        : node.fname === "pmctx" ? "max_context_tokens"
        : node.fname === "pmpct" ? "compaction_threshold"
        : node.fname === "pmeff" ? "reasoning_effort"
        : node.fname === "pmfav" ? "favorite" : null;
      if (!key) { return false; }
      return String(cm[key] == null ? "" : cm[key])
        !== String(bm[key] == null ? "" : bm[key]);
    }
    var pkey = node.fname === "pname" ? "name"
      : node.fname === "purl" ? "base_url"
      : node.fname === "pkey" ? "api_key"
      : node.fname === "phealth" ? "health_check_url"
      : node.fname === "ppar" ? "max_parallel_requests" : null;
    if (!pkey) { return false; }
    return String(cur[pkey] == null ? "" : cur[pkey])
      !== String(base[pkey] == null ? "" : base[pkey]);
  }

  // -- state ---------------------------------------------------------------------

  function initSettingsState(state) {
    if (state.settings) { return state; }
    state.settings = {
      tab: "tasks",          // the active sidebar group
      provFilter: "",        // the providers group's model-id filter
      loaded: false,
      settings: null,        // the masked ProjectSettings dump
      models: null,          // the GET /settings/models projection
      goals: [],             // the goals display tree
      principles: [],        // the principles listing
      draft: null,           // the three settings tabs' editable draft
      base: null,            // the seed the diffs compare against
      skills: {},            // skills_enabled working copy
      skillsBase: {},
      mDraft: null,          // the models tab's editable draft
      pDraft: null,          // the provider catalog's editable draft
      pBase: null,           // its seed (the masked dump, deep-copied)
      chains: null,          // the chains draft {role: ["p/m", …]}
      chainsBase: null,      // its seed
      provStatus: null,      // the last check/fetch status line
      provWarning: null,     // the store's load warning (corrupt file)
      provReq: 0,            // the catalog/chains loads' ordinal
      voiceStatus: null,     // the voice section's last check status line
      editingGoal: null,     // the goal open in the static editor
      goalDraft: null,
      editingPrinciple: null,
      prinDraft: null,
      setReq: 0, modelReq: 0, goalReq: 0, prinReq: 0,
    };
    return state;
  }

  function seedSettingsDrafts(state, dump) {
    var s = state.settings;
    var draft = {};
    var base = {};
    allDefs().forEach(function (def) {
      var v;
      if (def.kind === "secret") {
        v = dumpGet(dump, def.key) ? SECRET_MASK : "";
      } else {
        v = copy(dumpGet(dump, def.key));
      }
      draftSet(draft, def, copy(v));
      draftSet(base, def, copy(v));
    });
    s.draft = draft;
    s.base = base;
    s.skills = {};
    s.skillsBase = {};
    Object.keys(dump.skills_enabled || {}).forEach(function (role) {
      s.skills[role] = (dump.skills_enabled[role] || []).slice();
      s.skillsBase[role] = (dump.skills_enabled[role] || []).slice();
    });
  }

  function seedModelsDraft(state, models) {
    var d = { slots: {}, customs: {}, tokens: {}, timeouts: {}, efforts: {} };    ROLES.forEach(function (role) {
      var slot = models.slots ? models.slots[role] : null;
      if (!slot) { d.slots[role] = "unset"; }
      else if (slot === "custom") { d.slots[role] = "custom"; }
      else { d.slots[role] = "named:" + slot.provider + "/" + slot.model; }
    });
    Object.keys(models.customs || {}).forEach(function (role) {
      d.customs[role] = copy(models.customs[role]);
    });
    Object.keys(models.role_max_tokens || {}).forEach(function (role) {
      d.tokens[role] = String(models.role_max_tokens[role]);
    });
    var to = models.role_request_timeout || {};
    Object.keys(to).forEach(function (role) {
      d.timeouts[role] = String(to[role]);
    });
    Object.keys(models.role_reasoning_effort || {}).forEach(function (role) {
      d.efforts[role] = String(models.role_reasoning_effort[role]);
    });
    d.split = !!models.split_giant_prompt;
    state.settings.mDraft = d;
    state.settings.mBase = copy({
      slots: d.slots, customs: d.customs, tokens: d.tokens,
      timeouts: d.timeouts, efforts: d.efforts, split: d.split,
    });
  }

  // -- routing ---------------------------------------------------------------------

  function openSettings(state, rest) {
    if (!state.settings) { initSettingsState(state); }
    state.view = "settings";
    // The merge screen (if open) must collapse — both screens are
    // overlays over the same run view.
    if (state.dom.renderMerge) { state.dom.renderMerge(state); }
    state.dom.renderSettings(state);
    var chain = Promise.resolve(null);
    chain = chain.then(function () { return loadSettings(state, rest); });
    chain = chain.then(function () { return loadModels(state, rest); });
    chain = chain.then(function () { return loadCatalog(state, rest); });
    return chain;
  }

  function closeSettings(state) {
    state.view = "run";
    state.dom.renderSettings(state);
    return state;
  }

  function setSettingsTab(state, tab) {
    if (!state.settings) { initSettingsState(state); }
    state.settings.tab = tab;
    state.dom.renderSettings(state);
    return state;
  }

  // -- the read surface --------------------------------------------------------------

  async function loadSettings(state, rest) {
    if (!rest) { return null; }
    if (!opClaim(state, "settings-load")) { return null; }
    var req = state.settings.setReq = (state.settings.setReq || 0) + 1;
    try {
      var dump = await rest("GET", "/settings", null);
      if (state.settings.setReq !== req || state.view !== "settings") { return null; }
      state.settings.settings = dump || null;
      if (dump) { seedSettingsDrafts(state, dump); }
      state.dom.renderSettings(state);
      return dump;
    } catch (e) {
      toast(state, "error", "settings failed", e.message || String(e));
      return null;
    } finally {
      opRelease(state, "settings-load");
    }
  }

  async function loadModels(state, rest) {
    if (!rest) { return null; }
    if (!opClaim(state, "models-load")) { return null; }
    var req = state.settings.modelReq = (state.settings.modelReq || 0) + 1;
    try {
      var dump = await rest("GET", "/settings/models", null);
      if (state.settings.modelReq !== req || state.view !== "settings") { return null; }
      state.settings.models = dump || null;
      if (dump) { seedModelsDraft(state, dump); }
      state.dom.renderSettings(state);
      return dump;
    } catch (e) {
      toast(state, "error", "models failed", e.message || String(e));
      return null;
    } finally {
      opRelease(state, "models-load");
    }
  }

  async function loadGoals(state, rest) {
    if (!rest) { return null; }
    if (!opClaim(state, "goals-load")) { return null; }
    var req = state.settings.goalReq = (state.settings.goalReq || 0) + 1;
    try {
      var dump = await rest("GET", "/goals", null);
      if (state.settings.goalReq !== req) { return null; }
      state.settings.goals = (dump && dump.goals) || [];
      state.dom.renderSettings(state);
      return state.settings.goals;
    } catch (e) {
      toast(state, "error", "goals failed", e.message || String(e));
      return null;
    } finally {
      opRelease(state, "goals-load");
    }
  }

  async function loadPrinciples(state, rest) {
    if (!rest) { return null; }
    if (!opClaim(state, "principles-load")) { return null; }
    var req = state.settings.prinReq = (state.settings.prinReq || 0) + 1;
    try {
      var dump = await rest("GET", "/principles", null);
      if (state.settings.prinReq !== req) { return null; }
      state.settings.principles = (dump && dump.principles) || [];
      state.dom.renderSettings(state);
      return state.settings.principles;
    } catch (e) {
      toast(state, "error", "principles failed", e.message || String(e));
      return null;
    } finally {
      opRelease(state, "principles-load");
    }
  }

  // -- the settings PATCH (the three ProjectSettings families) ------------------------

  function buildPatch(state, family) {
    /* Diff the draft against its seed → the partial PATCH body. The
     * git_policy sub-fields always travel TOGETHER (the server's whole-
     * model merge replaces the nested object) and only when either
     * changed; skills_enabled is a mapping field — replaced wholesale,
     * so it travels only when the map actually differs. A masked secret
     * never travels: "***" is the GET sentinel, not a value. */
    var s = state.settings;
    var patch = {};
    var gp = null;
    var gpChanged = false;
    familyDefs(family).forEach(function (def) {
      var value = draftGet(s.draft, def);
      if (def.kind === "secret" && value === SECRET_MASK) { return; }
      var dotted = def.key.indexOf("git_policy.") === 0;
      if (!eq(canon(def, value), canon(def, draftGet(s.base, def)))) {
        if (dotted) { gpChanged = true; }
        else { patch[def.key] = value; }
      }
      if (dotted) {
        gp = gp || {};
        gp[def.key.slice(11)] = String(value == null ? "" : value);
      }
    });
    if (gpChanged && gp) { patch.git_policy = gp; }
    if (family === "agents" && !eq(s.skills, s.skillsBase)) {
      patch.skills_enabled = copy(s.skills);
    }
    return patch;
  }

  function modelsDraftDiffers(state) {
    /* The models PUT fires only on a real diff: the mBase snapshot
     * taken at seed time is compared field group by field group (the
     * draft keeps the same string-typed token/timeout values, so a
     * shallow deep-equality over the same shape is exact). */
    var s = state.settings;
    if (!s.mDraft || !s.mBase) { return false; }
    return !eq(copy({
      slots: s.mDraft.slots,
      customs: s.mDraft.customs,
      tokens: s.mDraft.tokens,
      timeouts: s.mDraft.timeouts,
      efforts: s.mDraft.efforts,
      split: s.mDraft.split,
    }), s.mBase);
  }

  async function saveAllSettings(state, rest, close) {
    /* The common footer's engine: PATCH /settings for every PATCH
     * family whose groups carry a REAL draft-vs-base diff (an
     * unchanged family sends nothing) + the models / providers /
     * chains PUTs only when their drafts differ from their bases —
     * then either stays open (apply) or closes the modal (save). Every
     * patch is staged UP FRONT: each saveSettingsTab re-seeds the
     * drafts from the server dump, which would otherwise wipe the
     * edits staged for the families saved later. A failed save aborts
     * the rest (the error toast is already up) and keeps the modal
     * open either way. */
    var s = state.settings;
    if (!rest || !s || !s.draft) { return; }
    var staged = PATCH_FAMILIES.map(function (family) {
      return { family: family, patch: buildPatch(state, family) };
    });
    var putModels = modelsDraftDiffers(state);
    var putProviders = providersDraftDiffers(state);
    var putChains = chainsDraftDiffers(state);
    for (var i = 0; i < staged.length; i++) {
      var item = staged[i];
      if (!Object.keys(item.patch).length) { continue; }
      var dump = await saveSettingsTab(state, rest, item.family, item.patch);
      if (!dump) { return; }
    }
    if (putModels && !(await saveModels(state, rest))) { return; }
    if (putProviders && !(await saveProviders(state, rest))) { return; }
    if (putChains && !(await saveChains(state, rest))) { return; }
    if (close) { closeSettings(state); }
  }

  async function saveSettingsTab(state, rest, family, patch) {
    if (!rest || PATCH_FAMILIES.indexOf(family) < 0) { return null; }
    if (!state.settings.draft) { return null; }
    patch = patch || buildPatch(state, family);
    var key = "settings-save:" + family;
    if (!opClaim(state, key)) { return null; }
    try {
      var dump = await rest("PATCH", "/settings", patch);
      if (dump) {
        state.settings.settings = dump;
        seedSettingsDrafts(state, dump);
      }
      toast(state, "information", "settings saved", family);
      state.dom.renderSettings(state);
      return dump;
    } catch (e) {
      toast(state, "error", "save failed", e.message || String(e));
      return null;
    } finally {
      opRelease(state, key);
    }
  }

  // -- the models PUT ------------------------------------------------------------------

  function modelsPutBody(state) {
    /* The draft → the PUT body, TUI-Apply shape: every group travels.
     * A "custom" slot without model+base_url is refused client-side
     * (the server would 400) — the return of null means "abort". The
     * masked api_key rides along and the server keeps the STORED key
     * (the sentinel discipline). */
    var d = state.settings.mDraft;
    var slots = {};
    var customs = {};
    var bad = null;
    ROLES.forEach(function (role) {
      var sv = d.slots[role] || "unset";
      if (sv === "custom") {
        slots[role] = "custom";
        var entry = d.customs[role];
        if (!entry || !entry.model || !entry.base_url) {
          bad = role;
          return;
        }
        customs[role] = copy(entry);
      } else if (sv === "unset") {
        slots[role] = null;
      } else if (sv.indexOf("named:") === 0) {
        var ref = sv.slice(6);
        if (ref.indexOf("/") < 1) { bad = role; return; }
        slots[role] = ref; // the flat "provider/model" ModelRef form
      }
    });
    if (bad) {
      toast(state, "error", "invalid custom model",
        bad + ": a custom slot needs model and base_url");
      return null;
    }
    var tokens = {};
    Object.keys(d.tokens).forEach(function (role) {
      var n = parseInt(d.tokens[role], 10);
      if (!isNaN(n) && n > 0) { tokens[role] = n; }
    });
    var timeouts = {};
    Object.keys(d.timeouts).forEach(function (role) {
      var n = parseInt(d.timeouts[role], 10);
      if (!isNaN(n) && n > 0) { timeouts[role] = n; }
    });
    var efforts = {};
    Object.keys(d.efforts).forEach(function (role) {
      if (d.efforts[role]) { efforts[role] = d.efforts[role]; }
    });
    var body = {
      slots: slots,
      customs: customs,
      role_max_tokens: tokens,
      role_reasoning_effort: efforts,
      split_giant_prompt: !!d.split,
    };
    if (Object.keys(timeouts).length) { body.role_request_timeout = timeouts; }
    return body;
  }

  async function saveModels(state, rest) {
    if (!rest || !state.settings.mDraft) { return null; }
    var body = modelsPutBody(state);
    if (!body) { return null; }
    if (!opClaim(state, "models-save")) { return null; }
    try {
      var dump = await rest("PUT", "/settings/models", body);
      if (dump) {
        state.settings.models = dump;
        seedModelsDraft(state, dump);
      }
      toast(state, "information", "models applied", "");
      state.dom.renderSettings(state);
      return dump;
    } catch (e) {
      toast(state, "error", "apply failed", e.message || String(e));
      return null;
    } finally {
      opRelease(state, "models-save");
    }
  }

  // -- the provider catalog + fallback chains (the webui models tab's
  //    second and third sections; the TUI ModelCatalogScreen /
  //    AgentChainsScreen counterparts) ---------------------------------

  function seedCatalogDrafts(state, provDump, chainsDump) {
    var s = state.settings;
    if (provDump) {
      s.pDraft = copy(provDump.providers || []);
      s.pBase = copy(provDump.providers || []);
      s.provWarning = provDump.warning || null;
    }
    if (chainsDump) {
      var chains = {};
      CHAIN_ROLES.forEach(function (role) {
        chains[role] = copy((chainsDump.chains || {})[role] || []);
      });
      s.chains = chains;
      s.chainsBase = copy(chains);
    }
  }

  async function loadCatalog(state, rest) {
    /* The two reads behind the catalog + chains sections (one ordinal
     * for the pair — they load together or not at all). */
    if (!rest) { return null; }
    if (!opClaim(state, "catalog-load")) { return null; }
    var req = state.settings.provReq = (state.settings.provReq || 0) + 1;
    try {
      var prov = await rest("GET", "/settings/providers", null);
      var chains = await rest("GET", "/settings/chains", null);
      if (state.settings.provReq !== req || state.view !== "settings") { return null; }
      seedCatalogDrafts(state, prov, chains);
      state.dom.renderSettings(state);
      return prov;
    } catch (e) {
      toast(state, "error", "catalog failed", e.message || String(e));
      return null;
    } finally {
      opRelease(state, "catalog-load");
    }
  }

  function providersDraftDiffers(state) {
    var s = state.settings;
    return !!s.pDraft && !eq(s.pDraft, s.pBase);
  }

  function chainsDraftDiffers(state) {
    var s = state.settings;
    return !!s.chains && !eq(s.chains, s.chainsBase);
  }

  function providersPutBody(state) {
    /* The catalog draft → the PUT body: the WHOLE list travels (the
     * TUI catalog screen's save). A provider without name or base_url
     * is refused client-side (the server would 400) — null = abort.
     * The masked api_key travels AS the sentinel: the server resolves
     * "***" to the STORED key of the same-named provider. */
    var s = state.settings;
    var bad = null;
    var providers = (s.pDraft || []).map(function (p) {
      var name = String(p.name || "").trim();
      var url = String(p.base_url || "").trim();
      if (!name || !url) { bad = name || "(unnamed)"; }
      var models = (p.models || []).filter(function (m) {
        return String(m.id || "").trim();
      }).map(function (m) {
        /* The typed draft fields are coerced back into the shapes the
         * server's pydantic validators accept: an unparsable context
         * size falls back to the ModelEntry default, an empty compact %
         * / effort is the explicit "inherit" (null), the favorite is
         * clamped into its 0..3 tier scale. */
        var out = copy(m);
        var ctx = parseInt(m.max_context_tokens, 10);
        out.max_context_tokens = isNaN(ctx) || ctx <= 0 ? 200000 : ctx;
        out.compaction_threshold =
          m.compaction_threshold === "" || m.compaction_threshold == null
            ? null
            : (parseInt(m.compaction_threshold, 10) || null);
        out.reasoning_effort = m.reasoning_effort || null;
        var fav = parseInt(m.favorite, 10);
        out.favorite = isNaN(fav) ? 0 : (fav < 0 ? 0 : fav > 3 ? 3 : fav);
        return out;
      });
      return {
        name: name,
        base_url: url,
        api_key: p.api_key || "",
        health_check_url: p.health_check_url || "",
        max_parallel_requests:
          parseInt(p.max_parallel_requests, 10) || 0,
        models: models,
      };
    });
    if (bad) {
      toast(state, "error", "invalid provider",
        bad + ": a provider needs name and base_url");
      return null;
    }
    return { providers: providers };
  }

  async function saveProviders(state, rest) {
    if (!rest || !state.settings.pDraft) { return null; }
    var body = providersPutBody(state);
    if (!body) { return null; }
    if (!opClaim(state, "providers-save")) { return null; }
    try {
      var dump = await rest("PUT", "/settings/providers", body);
      if (dump) {
        seedCatalogDrafts(state, dump, null);
        state.settings.provStatus = null;
      }
      toast(state, "information", "catalog saved", "");
      state.dom.renderSettings(state);
      return dump;
    } catch (e) {
      toast(state, "error", "catalog save failed", e.message || String(e));
      return null;
    } finally {
      opRelease(state, "providers-save");
    }
  }

  async function saveChains(state, rest) {
    if (!rest || !state.settings.chains) { return null; }
    if (!opClaim(state, "chains-save")) { return null; }
    try {
      var dump = await rest("PUT", "/settings/chains", {
        chains: copy(state.settings.chains),
      });
      if (dump) { seedCatalogDrafts(state, null, dump); }
      toast(state, "information", "chains saved", "");
      state.dom.renderSettings(state);
      return dump;
    } catch (e) {
      toast(state, "error", "chains save failed", e.message || String(e));
      return null;
    } finally {
      opRelease(state, "chains-save");
    }
  }

  function addProvider(state, name) {
    var n = String(name || "").trim();
    var s = state.settings;
    if (!n) { return state; }
    if (!s.pDraft) { return state; }
    if (s.pDraft.some(function (p) { return p.name === n; })) {
      toast(state, "error", "duplicate provider", n);
      return state;
    }
    s.pDraft.push({
      name: n, base_url: "", api_key: "", health_check_url: "",
      max_parallel_requests: 0, models: [],
    });
    state.dom.renderSettings(state);
    return state;
  }

  function removeProvider(state, pi) {
    var s = state.settings;
    if (!s.pDraft || !s.pDraft[pi]) { return state; }
    s.pDraft.splice(pi, 1);
    state.dom.renderSettings(state);
    return state;
  }

  function addProviderModel(state, pi, modelId) {
    var id = String(modelId || "").trim();
    var p = state.settings.pDraft && state.settings.pDraft[pi];
    if (!p || !id) { return state; }
    if ((p.models || []).some(function (m) { return m.id === id; })) {
      toast(state, "error", "duplicate model", p.name + "/" + id);
      return state;
    }
    p.models.push({ id: id, max_context_tokens: 200000 });
    state.dom.renderSettings(state);
    return state;
  }

  function removeProviderModel(state, pi, mi) {
    var p = state.settings.pDraft && state.settings.pDraft[pi];
    if (!p || !p.models[mi]) { return state; }
    p.models.splice(mi, 1);
    state.dom.renderSettings(state);
    return state;
  }

  async function checkProvider(state, rest, pi) {
    /* The connection probe over the DRAFT values (no save): the web
     * counterpart of the TUI's Check connection — with a model id the
     * endpoint ladder runs, without one the /models reachability. */
    var p = state.settings.pDraft && state.settings.pDraft[pi];
    if (!p || !rest) { return null; }
    var body = {
      name: p.name || "",
      base_url: p.base_url || "",
      api_key: p.api_key || "",
      health_check_url: p.health_check_url || "",
    };
    var model = (p.models || []).map(function (m) { return m.id; })
      .filter(function (id) { return !!String(id || "").trim(); })[0];
    if (model) { body.model = model; }
    if (!opClaim(state, "prov-check")) { return null; }
    try {
      var res = await rest("POST", "/settings/providers/check", body);
      state.settings.provStatus = res && res.ok
        ? "✓ connection ok" +
          (res.checked_url ? " (via " + res.checked_url + ")" : "") +
          (res.models != null ? " — " + res.models + " models available" : "")
        : "✗ connection failed: " + ((res && res.detail) || "unknown");
    } catch (e) {
      state.settings.provStatus = "✗ connection failed: " + (e.message || String(e));
    } finally {
      opRelease(state, "prov-check");
    }
    state.dom.renderSettings(state);
    return state.settings.provStatus;
  }

  async function fetchProviderModels(state, rest, pi) {
    /* The /models auto-discovery over the DRAFT values: the fetched
     * list is merged into the draft — fresh ids appended, existing
     * entries NEVER replaced except the price fields (a gateway that
     * reports a price overwrites; a fetched None keeps the stored one)
     * — the exact merge semantics of the TUI's Fetch models button. */
    var p = state.settings.pDraft && state.settings.pDraft[pi];
    if (!p || !rest) { return null; }
    var body = {
      name: p.name || "",
      base_url: p.base_url || "",
      api_key: p.api_key || "",
    };
    if (!opClaim(state, "prov-fetch")) { return null; }
    try {
      var res = await rest("POST", "/settings/providers/fetch-models", body);
      var entries = (res && res.models) || [];
      var fresh = 0;
      entries.forEach(function (entry) {
        var existing = (p.models || []).filter(function (m) {
          return m.id === entry.id;
        })[0];
        if (!existing) {
          p.models.push(entry);
          fresh += 1;
          return;
        }
        ["price_prompt", "price_completion", "price_cache_read"]
          .forEach(function (field) {
            if (entry[field] !== null && entry[field] !== undefined) {
              existing[field] = entry[field];
            }
          });
      });
      state.settings.provStatus =
        "✓ fetched " + entries.length + " models (" + fresh + " new)";
    } catch (e) {
      state.settings.provStatus = "✗ fetch failed: " + (e.message || String(e));
    } finally {
      opRelease(state, "prov-fetch");
    }
    state.dom.renderSettings(state);
    return state.settings.provStatus;
  }

  function playVoiceSample(b64) {
    /* The browser-only half of the test voicing: the base64 WAV the
     * tts-test route returned is decoded into an Audio element over the
     * data URL. Fire-and-forget: a playback failure never masks the
     * check result (and the headless harness has no Audio — skipped). */
    if (typeof Audio === "undefined") { return; }
    try {
      new Audio("data:audio/wav;base64," + b64).play();
    } catch (e) { /* degrade: the status line already says "voiced" */ }
  }

  async function checkVoice(state, rest) {
    /* The voice section's «check» button — the TUI voice dialog's Check
     * over the DRAFT values (no save): POST /settings/voice/check
     * probes the audio API (the ASR probe, GET /models), and with a TTS
     * model set the follow-up POST /settings/voice/tts-test synthesizes
     * the check-passed confirmation phrase and the browser plays the
     * returned WAV. The masked api_key ("***") travels as the sentinel
     * and the server resolves the STORED key. The status line mirrors
     * the TUI dialog's ✓/✗ shape. */
    var s = state.settings;
    if (!rest || !s.draft) { return null; }
    var body = {
      api_url: s.draft.voice_api_url || "",
      api_key: s.draft.voice_api_key || "",
      asr_model: s.draft.voice_asr_model || "",
      tts_model: s.draft.voice_tts_model || "",
      tts_voice: s.draft.voice_tts_voice || "",
      language: s.draft.voice_language || "",
    };
    if (!String(body.api_url).trim()) {
      s.voiceStatus = "✗ no audio api url given";
      state.dom.renderSettings(state);
      return s.voiceStatus;
    }
    if (!opClaim(state, "voice-check")) { return null; }
    s.voiceStatus = "checking…";
    state.dom.renderSettings(state);
    try {
      var res = await rest("POST", "/settings/voice/check", body);
      if (!res || !res.ok) {
        s.voiceStatus = "✗ check failed: " + ((res && res.detail) || "unknown") +
          " (/audio/transcriptions, /audio/speech)";
      } else {
        s.voiceStatus = "✓ " + (res.detail || "connection ok");
        if (String(body.tts_model || "").trim()) {
          var tts = await rest("POST", "/settings/voice/tts-test", body);
          if (tts && tts.ok && tts.audio) {
            s.voiceStatus += " — test phrase voiced: " + (tts.phrase || "");
            playVoiceSample(tts.audio);
          } else {
            s.voiceStatus += " — ✗ voicing failed: " +
              ((tts && tts.detail) || "unknown");
          }
        }
      }
    } catch (e) {
      s.voiceStatus = "✗ check failed: " + (e.message || String(e));
    } finally {
      opRelease(state, "voice-check");
    }
    state.dom.renderSettings(state);
    return s.voiceStatus;
  }

  function addChainRef(state, role, ref) {
    var s = state.settings;
    if (!s.chains || !ref) { return state; }
    var list = s.chains[role] || [];
    if (list.length >= CHAIN_MAX) {
      toast(state, "error", "the " + role + " chain is full",
        "at most " + CHAIN_MAX + " models per role");
      return state;
    }
    if (list.indexOf(ref) >= 0) { return state; }
    s.chains[role] = list.concat([ref]);
    state.dom.renderSettings(state);
    return state;
  }

  function removeChainRef(state, role, index) {
    var s = state.settings;
    var list = s.chains && s.chains[role];
    if (!list || index < 0 || index >= list.length) { return state; }
    s.chains[role] = list.slice(0, index).concat(list.slice(index + 1));
    state.dom.renderSettings(state);
    return state;
  }

  // -- the skills_enabled editor -------------------------------------------------------

  function addSkill(state, role, name) {
    var n = String(name || "").trim();
    if (!n || SKILL_ROLES.indexOf(role) < 0) { return state; }
    var list = state.settings.skills[role] || [];
    if (list.indexOf(n) >= 0) { return state; }
    list = list.concat([n]);
    state.settings.skills[role] = list;
    state.dom.renderSettings(state);
    return state;
  }

  function removeSkill(state, role, name) {
    var list = state.settings.skills[role] || [];
    var idx = list.indexOf(name);
    if (idx < 0) { return state; }
    list = list.slice(0, idx).concat(list.slice(idx + 1));
    state.settings.skills[role] = list;
    state.dom.renderSettings(state);
    return state;
  }

  // -- the goals surface ---------------------------------------------------------------

  function flattenGoals(tree, depth, out) {
    (tree || []).forEach(function (g) {
      out.push({ goal: g, depth: depth });
      flattenGoals(g.children, depth + 1, out);
    });
    return out;
  }

  function findGoal(tree, id) {
    var flat = flattenGoals(tree, 0, []);
    for (var i = 0; i < flat.length; i += 1) {
      if (flat[i].goal.id === id) { return flat[i].goal; }
    }
    return null;
  }

  function startGoalEdit(state, goalId) {
    var goal = findGoal(state.settings.goals, goalId);
    if (!goal) { return state; }
    state.settings.editingGoal = goalId;
    state.settings.goalDraft = {
      description: goal.description || "",
      notes: goal.notes || "",
      parentId: goal.parent_id || "",
    };
    state.dom.renderSettings(state);
    return state;
  }

  function cancelGoalEdit(state) {
    state.settings.editingGoal = null;
    state.settings.goalDraft = null;
    state.dom.renderSettings(state);
    return state;
  }

  async function saveGoalEdit(state, rest) {
    var s = state.settings;
    if (!s.editingGoal || !s.goalDraft || !rest) { return null; }
    var id = s.editingGoal;
    if (!opClaim(state, "goal-patch:" + id)) { return null; }
    try {
      var goal = await rest("PATCH", "/goals/" + id, {
        description: s.goalDraft.description,
        notes: s.goalDraft.notes,
      });
      s.editingGoal = null;
      s.goalDraft = null;
      toast(state, "information", "goal updated", "#" + id);
      await loadGoals(state, rest);
      return goal;
    } catch (e) {
      toast(state, "error", "goal save failed", e.message || String(e));
      return null;
    } finally {
      opRelease(state, "goal-patch:" + id);
    }
  }

  async function reparentGoal(state, rest, goalId, parentId) {
    if (!goalId || !rest) { return null; }
    if (!opClaim(state, "goal-patch:" + goalId)) { return null; }
    try {
      var goal = await rest("PATCH", "/goals/" + goalId, {
        parent_id: parentId || null,
      });
      toast(state, "information", "goal moved",
        "#" + goalId + (parentId ? " → #" + parentId : " → top level"));
      await loadGoals(state, rest);
      return goal;
    } catch (e) {
      toast(state, "error", "move failed", e.message || String(e));
      return null;
    } finally {
      opRelease(state, "goal-patch:" + goalId);
    }
  }

  async function moveGoal(state, rest, goalId, up) {
    /* The sibling reorder (the TUI goal tree's Ctrl+Up/Down): a PATCH
     * {move: "up"|"down"} — the server's GoalStore.move swaps the goal
     * with its NEIGHBOR within the same parent group (past-the-end is a
     * server-side no-op) and the refetched registry re-renders the
     * modal's flat list in the new order. Reparenting stays the parent
     * selector's job — move and parent_id are mutually exclusive at the
     * API, so a reorder body NEVER carries a parent_id. */
    if (!goalId || !rest) { return null; }
    if (!opClaim(state, "goal-patch:" + goalId)) { return null; }
    try {
      var goal = await rest("PATCH", "/goals/" + goalId, {
        move: up ? "up" : "down",
      });
      toast(state, "information", up ? "goal moved up" : "goal moved down",
        "#" + goalId);
      await loadGoals(state, rest);
      return goal;
    } catch (e) {
      toast(state, "error", "move failed", e.message || String(e));
      return null;
    } finally {
      opRelease(state, "goal-patch:" + goalId);
    }
  }

  async function archiveGoal(state, rest, goalId) {
    /* Archiving IS the way out — the registry has no delete (the S3
     * contract), so the archive button is the only lifecycle exit. */
    if (!goalId || !rest) { return null; }
    if (!opClaim(state, "goal-patch:" + goalId)) { return null; }
    try {
      var goal = await rest("PATCH", "/goals/" + goalId, { status: "archived" });
      toast(state, "information", "goal archived", "#" + goalId);
      await loadGoals(state, rest);
      return goal;
    } catch (e) {
      toast(state, "error", "archive failed", e.message || String(e));
      return null;
    } finally {
      opRelease(state, "goal-patch:" + goalId);
    }
  }

  async function toggleGoalDone(state, rest, goalId) {
    /* done/undone is a TOGGLE (the TUI goal tree's D key): an active
     * goal is marked done, a done one returns to active (an undo for
     * a mis-strike). Archive stays a separate lifecycle exit — done
     * means "achieved", archived means "shelved". The registry is
     * refetched after the PATCH; the sidebar's read-only tree follows
     * the server's goals_changed broadcast. */
    if (!goalId || !rest) { return null; }
    var goal = findGoal(
      (state.settings && state.settings.goals) || [], goalId);
    var toDone = !goal || goal.status !== "done";
    if (!opClaim(state, "goal-patch:" + goalId)) { return null; }
    try {
      var updated = await rest("PATCH", "/goals/" + goalId, {
        status: toDone ? "done" : "active",
      });
      toast(state, "information",
        toDone ? "goal marked done" : "goal returned to active",
        "#" + goalId);
      await loadGoals(state, rest);
      return updated;
    } catch (e) {
      toast(state, "error", "goal status failed", e.message || String(e));
      return null;
    } finally {
      opRelease(state, "goal-patch:" + goalId);
    }
  }

  async function createGoal(state, rest, fields) {
    if (!rest || !fields || !String(fields.title || "").trim()) {
      return null;
    }
    if (!opClaim(state, "goal-create")) { return null; }
    var body = { title: String(fields.title).trim() };
    if (fields.description) { body.description = fields.description; }
    if (fields.notes) { body.notes = fields.notes; }
    if (fields.type) { body.type = fields.type; }
    if (fields.parent_id) { body.parent_id = fields.parent_id; }
    try {
      var goal = await rest("POST", "/goals", body);
      toast(state, "information", "goal created",
        "#" + (goal && goal.id));
      await loadGoals(state, rest);
      return goal;
    } catch (e) {
      toast(state, "error", "create failed", e.message || String(e));
      return null;
    } finally {
      opRelease(state, "goal-create");
    }
  }

  // -- the principles surface ------------------------------------------------------------

  function startPrincipleEdit(state, principleId) {
    var p = null;
    (state.settings.principles || []).forEach(function (cand) {
      if (cand.id === principleId) { p = cand; }
    });
    if (!p) { return state; }
    state.settings.editingPrinciple = principleId;
    state.settings.prinDraft = { body: p.body || "", status: p.status || "proposed" };
    state.dom.renderSettings(state);
    return state;
  }

  function cancelPrincipleEdit(state) {
    state.settings.editingPrinciple = null;
    state.settings.prinDraft = null;
    state.dom.renderSettings(state);
    return state;
  }

  async function savePrincipleEdit(state, rest) {
    var s = state.settings;
    if (!s.editingPrinciple || !s.prinDraft || !rest) { return null; }
    var id = s.editingPrinciple;
    /* Only the changed fields travel (the endpoint is partial). */
    var patch = {};
    var seed = null;
    (s.principles || []).forEach(function (p) {
      if (p.id === id) { seed = p; }
    });
    if (s.prinDraft.body !== (seed ? seed.body || "" : "")) {
      patch.body = s.prinDraft.body;
    }
    if (s.prinDraft.status !== (seed ? seed.status || "proposed" : "proposed")) {
      patch.status = s.prinDraft.status;
    }
    if (!Object.keys(patch).length) {
      cancelPrincipleEdit(state);
      return null;
    }
    if (!opClaim(state, "prin-patch:" + id)) { return null; }
    try {
      var p = await rest("PATCH", "/principles/" + id, patch);
      s.editingPrinciple = null;
      s.prinDraft = null;
      toast(state, "information", "principle updated", id);
      await loadPrinciples(state, rest);
      return p;
    } catch (e) {
      toast(state, "error", "principle save failed", e.message || String(e));
      return null;
    } finally {
      opRelease(state, "prin-patch:" + id);
    }
  }

  // -- the principles window ----------------------------------------------------------

  function openPrinciplesModal(state, rest) {
    /* The standalone principles window (the sidebar's «→ all
     * principles…» entry): the full registry list + the editor, over
     * the run view — the ONLY principles editing surface since the
     * settings modal's principles tab was removed. The window renders
     * from the shared state slice (state.settings.principles +
     * editingPrinciple/prinDraft), so opening just flips
     * state.prinModal.open and re-renders; a fresh
     * GET /principles follows (the sidebar's boot seed may be stale —
     * the loadPrinciples ordinal governs the race). A leftover edit of
     * a previous session starts cancelled. */
    if (!state.settings) { initSettingsState(state); }
    state.settings.editingPrinciple = null;
    state.settings.prinDraft = null;
    state.prinModal = { open: true };
    state.dom.renderSettings(state);
    return loadPrinciples(state, rest);
  }

  function closePrinciplesModal(state) {
    /* The window's own cancel (×/backdrop/Escape): closes WITHOUT
     * saving — an in-progress edit is discarded (a re-open re-seeds
     * from the fresh GET dump). Pure client-side. */
    state.prinModal = { open: false };
    if (state.settings) {
      state.settings.editingPrinciple = null;
      state.settings.prinDraft = null;
    }
    state.dom.renderSettings(state);
    return state;
  }

  // -- the goals window ---------------------------------------------------------------

  function openGoalsModal(state, rest) {
    /* The standalone goals window (the sidebar's Goals section
     * entries): the creation form + the full registry tree + the
     * editor, over the run view — the ONLY goals editing surface since
     * the settings modal's goals tab was removed. Mirrors
     * openPrinciplesModal: the window renders from the shared state
     * slice (state.settings.goals + editingGoal/goalDraft), so opening
     * just flips state.goalsModal.open and re-renders; a fresh
     * GET /goals follows (the sidebar's boot seed may be stale — the
     * loadGoals ordinal governs the race). A leftover edit of a
     * previous session starts cancelled. */
    if (!state.settings) { initSettingsState(state); }
    state.settings.editingGoal = null;
    state.settings.goalDraft = null;
    state.goalsModal = { open: true };
    state.dom.renderSettings(state);
    return loadGoals(state, rest);
  }

  function closeGoalsModal(state) {
    /* The window's own cancel (×/backdrop/Escape): closes WITHOUT
     * saving — an in-progress edit is discarded (a re-open re-seeds
     * from the fresh GET dump). Pure client-side. */
    state.goalsModal = { open: false };
    if (state.settings) {
      state.settings.editingGoal = null;
      state.settings.goalDraft = null;
    }
    state.dom.renderSettings(state);
    return state;
  }

  // -- the WS frames -----------------------------------------------------------------

  function applySettingsFrame(state, frame) {
    /* settings_changed: the payload carries the fresh masked settings
     * dump (and, for a models PUT, the models projection). The drafts
     * are re-seeded ONLY while the user has made no edits (draft ==
     * seed) — a screen mid-edit keeps its typing; the fresh data
     * lands on save or refresh either way. */
    if (!state.settings) { initSettingsState(state); }
    var s = state.settings;
    if (frame.settings) {
      s.settings = frame.settings;
      var untouched = !!s.draft && !!s.base
        && eq(s.draft, s.base) && eq(s.skills, s.skillsBase);
      if (untouched) { seedSettingsDrafts(state, frame.settings); }
    }
    if (frame.models) {
      s.models = frame.models;
      var mUntouched = !!s.mDraft && !!s.mBase && eq(s.mDraft, s.mBase);
      if (mUntouched) { seedModelsDraft(state, frame.models); }
    }
    if (frame.providers) {
      /* A providers PUT (this or another client) — re-seeded only while
       * the catalog draft is untouched (mid-edit typing wins). */
      var pUntouched = !!s.pDraft && !!s.pBase && eq(s.pDraft, s.pBase);
      if (pUntouched) { seedCatalogDrafts(state, { providers: frame.providers }, null); }
    }
    if (frame.chains) {
      var cUntouched = !!s.chains && !!s.chainsBase && eq(s.chains, s.chainsBase);
      if (cUntouched) {
        seedCatalogDrafts(state, null, { chains: frame.chains });
      }
    }
    state.dom.renderSettings(state);
    return state;
  }

  function applyGoalsFrame(state, frame) {
    if (!state.settings) { initSettingsState(state); }
    if (frame.goals) { state.settings.goals = frame.goals; }
    state.dom.renderSettings(state);
    return state;
  }

  function applyPrinciplesFrame(state, frame) {
    if (!state.settings) { initSettingsState(state); }
    if (frame.principles) { state.settings.principles = frame.principles; }
    state.dom.renderSettings(state);
    return state;
  }

  // -- the real-DOM adapter -----------------------------------------------------------

  /* The ONLY place that touches the settings elements. Same minimal
   * element surface as app.js's browserDom; the dynamically rendered
   * inputs stamp themselves (fname/frole) and bind their own listener
   * so an edit reaches the draft even when the event is fired straight
   * at the element (no event bubbling in the headless shim — and no
   * need for delegation here). */

  function bind(elNode, state) {
    function update() {
      var s = state.settings;
      if (!elNode.fname) { return; }
      if (elNode.fname === "skill") { return; } // chips carry no draft value
      if (elNode.fprov !== undefined) {
        // A dynamically rendered provider-catalog field (the models
        // tab's catalog section): writes into the pDraft list.
        var pd = s.pDraft && s.pDraft[elNode.fprov];
        if (!pd) { return; }
        var pf = elNode.fname;
        if (pf === "pname") { pd.name = elNode.value; }
        else if (pf === "purl") { pd.base_url = elNode.value; }
        else if (pf === "pkey") { pd.api_key = elNode.value; }
        else if (pf === "phealth") { pd.health_check_url = elNode.value; }
        else if (pf === "ppar") { pd.max_parallel_requests = numDraft(elNode.value); }
        else if (elNode.fmodel !== undefined) {
          // A model-entry field of the provider.
          var pm = pd.models && pd.models[elNode.fmodel];
          if (!pm) { return; }
          if (pf === "pmid") { pm.id = elNode.value; }
          else if (pf === "pmctx") { pm.max_context_tokens = numDraft(elNode.value); }
          else if (pf === "pmpct") {
            pm.compaction_threshold = elNode.value === "" ? null : numDraft(elNode.value);
          }
          else if (pf === "pmeff") { pm.reasoning_effort = elNode.value || null; }
          else if (pf === "pmfav") { pm.favorite = numDraft(elNode.value) || 0; }
        }
        setDirty(elNode, provFieldChanged(state, elNode));
        return;
      }
      if (elNode.frole !== undefined) {
        // A dynamically rendered models-tab field.
        var d = s.mDraft;
        if (!d) { return; }
        var f = elNode.fname;
        var role = elNode.frole;
        if (f === "slot") {
          // Switching to "named" keeps an already-typed ref; any other
          // value lands verbatim (unset/custom).
          var prev = d.slots[role];
          d.slots[role] = elNode.value === "named" && /^named:./.test(prev)
            ? prev
            : (elNode.value || "unset");
          // The slot kind swaps the row's inputs (named ref / custom
          // entry) — re-render immediately (the fresh inputs carry
          // their own dirty classes from renderModels).
          state.dom.renderSettings(state);
          return;
        }
        else if (f === "named") { d.slots[role] = "named:" + elNode.value; }
        else if (f === "cmodel" || f === "cbase" || f === "ckey") {
          // A custom entry is created on demand — a role with no stored
          // custom model gets its entry from the first typed field.
          if (!d.customs[role]) {
            d.customs[role] = { model: "", base_url: "", api_key: "" };
          }
          if (f === "cmodel") { d.customs[role].model = elNode.value; }
          else if (f === "cbase") { d.customs[role].base_url = elNode.value; }
          else { d.customs[role].api_key = elNode.value; }
        }
        else if (f === "tok") { d.tokens[role] = elNode.value; }
        else if (f === "to") { d.timeouts[role] = elNode.value; }
        else if (f === "eff") { d.efforts[role] = elNode.value; }
        setDirty(elNode, modelsFieldChanged(state, f, role));
        return;
      }
      var def = null;
      allDefs().forEach(function (cand) {
        if (cand.id === elNode.fname) { def = cand; }
      });
      if (!def || !s.draft) { return; }
      draftSet(s.draft, def,
        def.kind === "bool" ? !!elNode.checked
          : def.kind === "boolenum" ? (elNode.checked ? def.on : "off")
          : def.kind === "num" ? numDraft(elNode.value)
          : elNode.value);
      // The immediate highlight: toggled right here, so returning a
      // field to its original value clears the class without waiting
      // for a render.
      setDirty(elNode, fieldChanged(state, def));
    }
    elNode.addEventListener("input", update);
    elNode.addEventListener("change", update);
    return elNode;
  }

  function settingsDom() {
    var panelEl = document.getElementById("settings-panel");
    var titleEl = document.getElementById("settings-title");
    var groupIds = GROUP_IDS;
    var provFilterEl = document.getElementById("settings-prov-filter");
    var skillsEl = document.getElementById("settings-skills");
    var modelRolesEl = document.getElementById("settings-model-roles");
    var roleMapsEl = document.getElementById("settings-role-maps");
    var goalsModalEl = document.getElementById("goals-modal");
    var goalsEl = document.getElementById("goals-modal-list");
    var goalEditorEl = document.getElementById("goal-editor");
    var goalTitleEl = document.getElementById("goal-edit-title");
    var goalDescEl = document.getElementById("goal-edit-desc");
    var goalNotesEl = document.getElementById("goal-edit-notes");
    var goalParentEl = document.getElementById("goal-edit-parent");
    var goalDoneEl = document.getElementById("goal-done");
    var prinModalEl = document.getElementById("principles-modal");
    var prinModalListEl = document.getElementById("principles-modal-list");
    var prinModalEditorEl = document.getElementById("prin-modal-editor");
    var prinModalTitleEl = document.getElementById("prin-modal-title");
    var prinModalBodyEl = document.getElementById("prin-modal-body");
    var prinModalStatusEl = document.getElementById("prin-modal-status");
    var goalNewParentEl = document.getElementById("goal-new-parent");
    var splitEl = document.getElementById("set-split_giant_prompt");
    var provEl = document.getElementById("settings-providers");
    var chainsEl = document.getElementById("settings-chains");
    var voiceStatusEl = document.getElementById("settings-voice-status");

    function fillStatic(state) {
      var s = state.settings;
      GROUP_IDS.forEach(function (group) {
        groupFields(group).forEach(function (def) {
          var node = document.getElementById(def.id);
          if (!node || !s.draft) { return; }
          var v = draftGet(s.draft, def);
          if (def.kind === "bool") { node.checked = !!v; }
          else if (def.kind === "boolenum") { node.checked = v === def.on; }
          else { node.value = v == null ? "" : String(v); }
          setDirty(node, fieldChanged(state, def));
        });
      });
      if (splitEl && s.mDraft) {
        splitEl.checked = !!s.mDraft.split;
        setDirty(splitEl,
          !!s.mBase && !!s.mDraft.split !== !!s.mBase.split);
      }
    }

    function renderSkills(state) {
      if (!skillsEl) { return; }
      while (skillsEl.children.length) {
        skillsEl.removeChild(skillsEl.children[skillsEl.children.length - 1]);
      }
      var skills = state.settings.skills || {};
      var any = false;
      SKILL_ROLES.forEach(function (role) {
        (skills[role] || []).forEach(function (name) {
          any = true;
          var row = el("li", "skill-chip");
          row.appendChild(el("span", "skill-label", role + ": " + name));
          var btn = el("button", "skill-remove", "×");
          btn.action = { op: "skill-remove", role: role, name: name };
          row.appendChild(btn);
          skillsEl.appendChild(row);
        });
      });
      if (!any) {
        skillsEl.appendChild(el("li", "muted", "(no skills enabled)"));
      }
      // The skills editor is a block, not a single field: the dirty
      // highlight lands on its .set-block row (the skills map is
      // replaced wholesale, so it is dirty as a unit). The headless
      // shim keeps the static elements detached — no parentNode there.
      if (skillsEl.parentNode) {
        setDirty(skillsEl.parentNode, !eq(skills, state.settings.skillsBase || {}));
      }
    }

    function renderModels(state) {
      if (!modelRolesEl || !roleMapsEl) { return; }
      var s = state.settings;
      [modelRolesEl, roleMapsEl].forEach(function (c) {
        while (c.children.length) {
          c.removeChild(c.children[c.children.length - 1]);
        }
      });
      if (!s.mDraft) {
        modelRolesEl.appendChild(el("li", "muted", "(models not loaded)"));
        return;
      }
      var d = s.mDraft;
      ROLES.forEach(function (role) {
        var row = el("li", "set-role-row");
        row.appendChild(el("span", "set-role-label", role));
        var kind = (d.slots[role] || "unset").split(":")[0];
        var sel = el("select", "set-slot");
        sel.id = "slot-" + role;
        sel.fname = "slot";
        sel.frole = role;
        [["unset", "user default"], ["custom", "custom"], ["named", "named"]]
          .forEach(function (pair) {
            var opt = el("option", "", pair[1]);
            opt.value = pair[0];
            sel.appendChild(opt);
          });
        sel.value = kind;
        bind(sel, state);
        setDirty(sel, modelsFieldChanged(state, "slot", role));
        row.appendChild(sel);
        if (kind === "named") {
          var named = el("input", "set-named");
          named.id = "slot-named-" + role;
          named.fname = "named";
          named.frole = role;
          named.value = d.slots[role].slice(6);
          bind(named, state);
          setDirty(named, modelsFieldChanged(state, "named", role));
          row.appendChild(named);
        }
        if (kind === "custom") {
          var entry = d.customs[role] || {};
          var box = el("div", "set-custom");
          [["cmodel", "model", entry.model || "", "custom-model-" + role],
            ["cbase", "base_url", entry.base_url || "", "custom-base-" + role],
            ["ckey", "api_key", entry.api_key || "", "custom-key-" + role]]
            .forEach(function (quad) {
              var inp = el("input", "set-custom-field");
              inp.id = quad[3];
              inp.fname = quad[0];
              inp.frole = role;
              inp.value = quad[2];
              inp.placeholder = quad[1];
              bind(inp, state);
              setDirty(inp, modelsFieldChanged(state, quad[0], role));
              box.appendChild(inp);
            });
          row.appendChild(box);
        }
        modelRolesEl.appendChild(row);
      });
      ROLES.forEach(function (role) {
        var row = el("li", "set-map-row");
        row.appendChild(el("span", "set-role-label", "tokens · " + role));
        var inp = el("input", "set-tok");
        inp.id = "tok-" + role;
        inp.fname = "tok";
        inp.frole = role;
        inp.value = d.tokens[role] || "";
        inp.placeholder = "inherit";
        bind(inp, state);
        setDirty(inp, modelsFieldChanged(state, "tok", role));
        row.appendChild(inp);
        roleMapsEl.appendChild(row);
      });
      var toRow = el("li", "set-map-row");
      toRow.appendChild(el("span", "set-role-label", "timeout · compaction"));
      var toInp = el("input", "set-tok");
      toInp.id = "to-compaction";
      toInp.fname = "to";
      toInp.frole = "compaction";
      toInp.value = d.timeouts.compaction || "";
      toInp.placeholder = "default";
      bind(toInp, state);
      setDirty(toInp, modelsFieldChanged(state, "to", "compaction"));
      toRow.appendChild(toInp);
      roleMapsEl.appendChild(toRow);
      ROLES.forEach(function (role) {
        var row = el("li", "set-map-row");
        row.appendChild(el("span", "set-role-label", "effort · " + role));
        var sel = el("select", "set-eff");
        sel.id = "eff-" + role;
        sel.fname = "eff";
        sel.frole = role;
        var none = el("option", "", "inherit");
        none.value = "";
        sel.appendChild(none);
        EFFORTS.forEach(function (lv) {
          var opt = el("option", "", lv);
          opt.value = lv;
          sel.appendChild(opt);
        });
        sel.value = d.efforts[role] || "";
        bind(sel, state);
        setDirty(sel, modelsFieldChanged(state, "eff", role));
        row.appendChild(sel);
        roleMapsEl.appendChild(row);
      });
    }

    function fillGoalEditor(state) {
      if (!goalEditorEl) { return; }
      var s = state.settings;
      var goal = s.editingGoal ? findGoal(s.goals, s.editingGoal) : null;
      goalEditorEl.hidden = !goal;
      if (!goal) { return; }
      if (goalTitleEl) { goalTitleEl.textContent = "#" + goal.id + " " + goal.title; }
      if (goalDoneEl) {
        goalDoneEl.textContent = goal.status === "done" ? "undone" : "done";
      }
      if (goalDescEl && s.goalDraft) { goalDescEl.value = s.goalDraft.description; }
      if (goalNotesEl && s.goalDraft) { goalNotesEl.value = s.goalDraft.notes; }
      if (goalParentEl) {
        while (goalParentEl.children.length) {
          goalParentEl.removeChild(goalParentEl.children[goalParentEl.children.length - 1]);
        }
        var top = el("option", "", "(top level)");
        top.value = "";
        goalParentEl.appendChild(top);
        flattenGoals(s.goals, 0, []).forEach(function (row) {
          if (row.goal.id === s.editingGoal) { return; }
          var opt = el("option", "", "#" + row.goal.id + " " + row.goal.title);
          opt.value = row.goal.id;
          goalParentEl.appendChild(opt);
        });
        if (s.goalDraft) { goalParentEl.value = s.goalDraft.parentId || ""; }
      }
    }

    function fillPrinEditor(state) {
      /* The principles window's editor: the seed row comes from the
       * registry copy, the fields from the draft. */
      var s = state.settings;
      var p = null;
      (s.principles || []).forEach(function (cand) {
        if (cand.id === s.editingPrinciple) { p = cand; }
      });
      if (prinModalEditorEl) {
        prinModalEditorEl.hidden = !p;
        if (p) {
          if (prinModalTitleEl) {
            prinModalTitleEl.textContent = p.id + " " + p.title;
          }
          if (prinModalBodyEl && s.prinDraft) {
            prinModalBodyEl.value = s.prinDraft.body;
          }
          if (prinModalStatusEl && s.prinDraft) {
            prinModalStatusEl.value = s.prinDraft.status;
          }
        }
      }
    }

    function renderGoals(state) {
      /* The registry's only surface: the standalone goals window
       * (visible only while state.goalsModal.open — the window's own
       * show/hide flag). */
      if (goalsModalEl) {
        goalsModalEl.hidden = !(state.goalsModal && state.goalsModal.open);
      }
      if (!goalsEl) { return; }
      while (goalsEl.children.length) {
        goalsEl.removeChild(goalsEl.children[goalsEl.children.length - 1]);
      }
      var flat = flattenGoals(state.settings.goals, 0, []);
      if (!flat.length) {
        goalsEl.appendChild(el("li", "muted", "(no goals yet)"));
        return;
      }
      flat.forEach(function (row) {
        var g = row.goal;
        var li = el("li", "set-goal-row depth-" + row.depth);
        li.appendChild(el("span", "set-goal-title",
          "#" + g.id + " " + (g.title || "(untitled)")));
        li.appendChild(el("span", "badge", g.type || "idea"));
        li.appendChild(el("span", "badge set-status", g.status || "active"));
        var ops = el("span", "set-goal-ops");
        var editBtn = el("button", "set-goal-btn", "edit");
        editBtn.action = { op: "goal-edit", goal: g.id };
        ops.appendChild(editBtn);
        // The done/undone toggle: the label mirrors the row's status
        // (a done goal reads "undone"), the op is the same toggle.
        var doneBtn = el("button", "set-goal-btn",
          g.status === "done" ? "undone" : "done");
        doneBtn.action = { op: "goal-done", goal: g.id };
        ops.appendChild(doneBtn);
        var archBtn = el("button", "set-goal-btn", "archive");
        archBtn.action = { op: "goal-archive", goal: g.id };
        ops.appendChild(archBtn);
        li.appendChild(ops);
        goalsEl.appendChild(li);
      });
      fillGoalEditor(state);
    }

    function renderPrinRows(listEl, state) {
      /* One editable registry row per principle, into the standalone
       * principles window's list (#principles-modal-list) — one
       * `prin-edit` op the delegated dispatch routes to
       * startPrincipleEdit. */
      if (!listEl) { return; }
      while (listEl.children.length) {
        listEl.removeChild(listEl.children[listEl.children.length - 1]);
      }
      var list = state.settings.principles || [];
      if (!list.length) {
        listEl.appendChild(el("li", "muted", "(no principles)"));
        return;
      }
      list.forEach(function (p) {
        var li = el("li", "set-prin-row");
        li.appendChild(el("span", "set-prin-title",
          p.id + " " + (p.title || "(untitled)")));
        li.appendChild(el("span", "badge set-status", p.status || "proposed"));
        var btn = el("button", "set-goal-btn", "edit");
        btn.action = { op: "prin-edit", principle: p.id };
        li.appendChild(btn);
        listEl.appendChild(li);
      });
    }

    function renderPrinciples(state) {
      /* The registry's only surface: the standalone principles window
       * (visible only while state.prinModal.open — the window's own
       * show/hide flag). */
      if (prinModalEl) {
        prinModalEl.hidden = !(state.prinModal && state.prinModal.open);
      }
      renderPrinRows(prinModalListEl, state);
      fillPrinEditor(state);
    }

    function fillGoalCreate(state) {
      if (!goalNewParentEl) { return; }
      while (goalNewParentEl.children.length) {
        goalNewParentEl.removeChild(goalNewParentEl.children[goalNewParentEl.children.length - 1]);
      }
      var top = el("option", "", "no parent");
      top.value = "";
      goalNewParentEl.appendChild(top);
      flattenGoals(state.settings.goals, 0, []).forEach(function (row) {
        var opt = el("option", "", "#" + row.goal.id + " " + row.goal.title);
        opt.value = row.goal.id;
        goalNewParentEl.appendChild(opt);
      });
    }

    function clearList(listEl) {
      while (listEl.children.length) {
        listEl.removeChild(listEl.children[listEl.children.length - 1]);
      }
    }

    function renderProviders(state) {
      /* The catalog section: one draft row per provider (the
       * connection fields + the check / fetch / delete ops) with its
       * model entries (id / context / compaction % / effort /
       * favorite) and an add-model row. The masked key travels as the
       * sentinel; the whole list saves wholesale from the footer. */
      if (!provEl) { return; }
      clearList(provEl);
      var s = state.settings;
      var statusEl = document.getElementById("settings-prov-status");
      if (statusEl) {
        statusEl.textContent = s.provStatus || s.provWarning || "";
        statusEl.className = "set-hint" +
          ((s.provStatus || "").indexOf("✗") === 0 || s.provWarning
            ? " err" : "");
      }
      if (!s.pDraft) {
        provEl.appendChild(el("li", "muted", "(catalog not loaded)"));
        return;
      }
      if (!s.pDraft.length) {
        provEl.appendChild(el("li", "muted", "(no providers yet)"));
      }
      // The case-insensitive substring filter over the model ids (the
      // TUI #mc-model-filter parity): empty → every row, non-empty →
      // only the matching ones (the original mi indices survive, so
      // the delete/add ops stay correct on the filtered view).
      var filter = (s.provFilter || "").toLowerCase();
      s.pDraft.forEach(function (p, pi) {
        var li = el("li", "prov-row");
        var head = el("div", "prov-head");
        var name = el("input", "prov-name");
        name.id = "prov-" + pi + "-name";
        name.fname = "pname"; name.fprov = pi;
        name.value = p.name || ""; name.placeholder = "name";
        bind(name, state);
        setDirty(name, provFieldChanged(state, name));
        head.appendChild(name);
        var url = el("input", "prov-url");
        url.id = "prov-" + pi + "-url";
        url.fname = "purl"; url.fprov = pi;
        url.value = p.base_url || ""; url.placeholder = "base_url";
        bind(url, state);
        setDirty(url, provFieldChanged(state, url));
        head.appendChild(url);
        var key = el("input", "prov-key");
        key.id = "prov-" + pi + "-key";
        key.fname = "pkey"; key.fprov = pi;
        key.value = p.api_key || ""; key.placeholder = "api key";
        bind(key, state);
        setDirty(key, provFieldChanged(state, key));
        head.appendChild(key);
        var par = el("input", "prov-par");
        par.id = "prov-" + pi + "-par";
        par.fname = "ppar"; par.fprov = pi;
        par.value = p.max_parallel_requests == null ? "" : String(p.max_parallel_requests);
        par.placeholder = "0 = ∞";
        bind(par, state);
        setDirty(par, provFieldChanged(state, par));
        head.appendChild(par);
        var checkBtn = el("button", "set-goal-btn", "check");
        checkBtn.action = { op: "prov-check", pi: pi };
        head.appendChild(checkBtn);
        var fetchBtn = el("button", "set-goal-btn", "fetch");
        fetchBtn.action = { op: "prov-fetch", pi: pi };
        head.appendChild(fetchBtn);
        var delBtn = el("button", "skill-remove", "×");
        delBtn.action = { op: "prov-del", pi: pi };
        head.appendChild(delBtn);
        li.appendChild(head);
        var modelsUl = el("ul", "prov-models");
        var shown = 0;
        (p.models || []).forEach(function (m, mi) {
          if (filter && String(m.id || "").toLowerCase().indexOf(filter) < 0) {
            return;
          }
          shown += 1;
          var mrow = el("li", "prov-model-row");
          var idInp = el("input", "prov-model-id");
          idInp.id = "prov-" + pi + "-model-" + mi + "-id";
          idInp.fname = "pmid"; idInp.fprov = pi; idInp.fmodel = mi;
          idInp.value = m.id || ""; idInp.placeholder = "model id";
          bind(idInp, state);
          setDirty(idInp, provFieldChanged(state, idInp));
          mrow.appendChild(idInp);
          var ctxInp = el("input", "prov-model-ctx");
          ctxInp.id = "prov-" + pi + "-model-" + mi + "-ctx";
          ctxInp.fname = "pmctx"; ctxInp.fprov = pi; ctxInp.fmodel = mi;
          ctxInp.value = m.max_context_tokens == null ? "" : String(m.max_context_tokens);
          ctxInp.placeholder = "context";
          bind(ctxInp, state);
          setDirty(ctxInp, provFieldChanged(state, ctxInp));
          mrow.appendChild(ctxInp);
          var pctInp = el("input", "prov-model-pct");
          pctInp.id = "prov-" + pi + "-model-" + mi + "-pct";
          pctInp.fname = "pmpct"; pctInp.fprov = pi; pctInp.fmodel = mi;
          pctInp.value = m.compaction_threshold == null ? "" : String(m.compaction_threshold);
          pctInp.placeholder = "compact %";
          bind(pctInp, state);
          setDirty(pctInp, provFieldChanged(state, pctInp));
          mrow.appendChild(pctInp);
          var effSel = el("select", "prov-model-eff");
          effSel.id = "prov-" + pi + "-model-" + mi + "-eff";
          effSel.fname = "pmeff"; effSel.fprov = pi; effSel.fmodel = mi;
          var inherit = el("option", "", "effort");
          inherit.value = "";
          effSel.appendChild(inherit);
          EFFORTS.forEach(function (lv) {
            var opt = el("option", "", lv);
            opt.value = lv;
            effSel.appendChild(opt);
          });
          effSel.value = m.reasoning_effort || "";
          bind(effSel, state);
          setDirty(effSel, provFieldChanged(state, effSel));
          mrow.appendChild(effSel);
          var favSel = el("select", "prov-model-fav");
          favSel.id = "prov-" + pi + "-model-" + mi + "-fav";
          favSel.fname = "pmfav"; favSel.fprov = pi; favSel.fmodel = mi;
          [["0", "—"], ["1", "★"], ["2", "★★"], ["3", "★★★"]]
            .forEach(function (pair) {
              var opt = el("option", "", pair[1]);
              opt.value = pair[0];
              favSel.appendChild(opt);
            });
          favSel.value = String(m.favorite == null ? 0 : m.favorite);
          bind(favSel, state);
          setDirty(favSel, provFieldChanged(state, favSel));
          mrow.appendChild(favSel);
          var mDel = el("button", "skill-remove", "×");
          mDel.action = { op: "prov-model-del", pi: pi, mi: mi };
          mrow.appendChild(mDel);
          modelsUl.appendChild(mrow);
        });
        if (filter && (p.models || []).length && !shown) {
          modelsUl.appendChild(el("li", "muted",
            "(no models match \u00ab" + filter + "\u00bb)"));
        }
        li.appendChild(modelsUl);
        var addRow = el("div", "dep-add-row");
        var newModel = el("input", "prov-new-model");
        newModel.id = "prov-" + pi + "-newmodel";
        newModel.placeholder = "new model id";
        addRow.appendChild(newModel);
        var addBtn = el("button", "set-goal-btn", "add model");
        addBtn.action = { op: "prov-model-add", pi: pi };
        addRow.appendChild(addBtn);
        li.appendChild(addRow);
        provEl.appendChild(li);
      });
    }

    function renderChains(state) {
      /* The chains section: one row per role — the ordered refs as
       * removable chips plus an add picker over every catalog ref. */
      if (!chainsEl) { return; }
      clearList(chainsEl);
      var s = state.settings;
      if (!s.chains) {
        chainsEl.appendChild(el("li", "muted", "(chains not loaded)"));
        return;
      }
      var allRefs = [];
      (s.pDraft || []).forEach(function (p) {
        (p.models || []).forEach(function (m) {
          if (p.name && m.id) { allRefs.push(p.name + "/" + m.id); }
        });
      });
      CHAIN_ROLES.forEach(function (role) {
        var list = s.chains[role] || [];
        var li = el("li", "chain-row");
        li.appendChild(el("span", "set-role-label chain-label",
          role + " · " + list.length + "/" + CHAIN_MAX));
        list.forEach(function (ref, i) {
          var chip = el("span", "skill-chip chain-ref");
          chip.appendChild(el("span", "chain-ref-name", ref));
          var btn = el("button", "skill-remove", "×");
          btn.action = { op: "chain-remove", role: role, index: i };
          chip.appendChild(btn);
          li.appendChild(chip);
        });
        var sel = el("select", "chain-add-sel");
        sel.id = "chain-" + role + "-sel";
        var blank = el("option", "", "(add model)");
        blank.value = "";
        sel.appendChild(blank);
        allRefs.forEach(function (ref) {
          var opt = el("option", "", ref);
          opt.value = ref;
          sel.appendChild(opt);
        });
        li.appendChild(sel);
        var addBtn = el("button", "set-goal-btn", "+");
        addBtn.action = { op: "chain-add", role: role };
        li.appendChild(addBtn);
        chainsEl.appendChild(li);
      });
    }

    function renderSettings(state) {
      if (!panelEl) { return; }
      var open = state.view === "settings";
      panelEl.hidden = !open;
      if (titleEl) { titleEl.textContent = "settings"; }
      groupIds.forEach(function (group) {
        var btn = document.getElementById("tab-" + group);
        if (btn) {
          btn.className = group === state.settings.tab ? "active" : "";
        }
        var pane = document.getElementById("settings-tab-" + group);
        if (pane) { pane.hidden = !open || group !== state.settings.tab; }
      });
      fillStatic(state);
      renderSkills(state);
      renderModels(state);
      renderProviders(state);
      renderChains(state);
      renderGoals(state);
      renderPrinciples(state);
      fillGoalCreate(state);
      if (voiceStatusEl) {
        // The voice section's check status line (the provStatus
        // pattern: ✓ plain, ✗ carries the err class).
        var vs = state.settings.voiceStatus || "";
        voiceStatusEl.textContent = vs;
        voiceStatusEl.className = "set-hint" + (vs.indexOf("✗") === 0 ? " err" : "");
      }
    }

    return { renderSettings: renderSettings };
  }

  // -- browser wiring -------------------------------------------------------------------

  function wireSettings(state, rest, hooks) {
    var s = state.settings;

    function staticBtn(id, fn) {
      var btn = document.getElementById(id);
      if (!btn) { return; }
      btn.addEventListener("click", function (e) {
        e.preventDefault();
        fn(e);
      });
    }

    // The static ProjectSettings fields write straight into the draft.
    allDefs().forEach(function (def) {
      var node = document.getElementById(def.id);
      if (node) {
        node.fname = def.id;
        bind(node, state);
      }
    });
    var splitEl = document.getElementById("set-split_giant_prompt");
    if (splitEl) {
      splitEl.fname = "split";
      splitEl.addEventListener("input", function () {
        if (s.mDraft) { s.mDraft.split = !!splitEl.checked; }
      });
      splitEl.addEventListener("change", function () {
        if (s.mDraft) {
          s.mDraft.split = !!splitEl.checked;
          setDirty(splitEl,
            !!s.mBase && s.mDraft.split !== s.mBase.split);
        }
      });
    }

    // The goal/principle editor fields bind into their drafts.
    var goalDescEl = document.getElementById("goal-edit-desc");
    if (goalDescEl) {
      goalDescEl.addEventListener("input", function () {
        if (s.goalDraft) { s.goalDraft.description = goalDescEl.value; }
      });
    }
    var goalNotesEl = document.getElementById("goal-edit-notes");
    if (goalNotesEl) {
      goalNotesEl.addEventListener("input", function () {
        if (s.goalDraft) { s.goalDraft.notes = goalNotesEl.value; }
      });
    }
    var prinModalBodyEl = document.getElementById("prin-modal-body");
    if (prinModalBodyEl) {
      prinModalBodyEl.addEventListener("input", function () {
        if (s.prinDraft) { s.prinDraft.body = prinModalBodyEl.value; }
      });
    }
    var prinModalStatusEl = document.getElementById("prin-modal-status");
    if (prinModalStatusEl) {
      prinModalStatusEl.addEventListener("change", function () {
        if (s.prinDraft) { s.prinDraft.status = prinModalStatusEl.value; }
      });
    }

    // Tab buttons + the panel head.
    GROUP_IDS.forEach(function (group) {
      staticBtn("tab-" + group, function () { setSettingsTab(state, group); });
    });
    staticBtn("settings-close", function () { closeSettings(state); });
    // The modal backdrop click closes too (the ctx-modal discipline):
    // the backdrop sits behind the modal box, so any click on it is a
    // deliberate "dismiss" — no state changes, just the run view back.
    var backdropEl = document.getElementById("settings-backdrop");
    if (backdropEl) {
      backdropEl.addEventListener("click", function () {
        closeSettings(state);
      });
    }
    // The ONE common footer: «apply» persists every changed family
    // and stays open, «save» persists the same and closes the modal.
    staticBtn("settings-apply", function () {
      saveAllSettings(state, rest, false);
    });
    staticBtn("settings-save", function () {
      saveAllSettings(state, rest, true);
    });

    // The skills editor: the add row + the delegated chip removals.
    staticBtn("settings-skill-add", function () {
      var roleEl = document.getElementById("settings-skill-role");
      var nameEl = document.getElementById("settings-skill-name");
      if (roleEl && nameEl) {
        addSkill(state, roleEl.value, nameEl.value);
        nameEl.value = "";
      }
    });

    // The provider catalog: the static add row (the per-provider ops
    // are delegated over #settings-providers below).
    staticBtn("settings-prov-add", function () {
      var nameEl = document.getElementById("settings-prov-name");
      if (nameEl) {
        addProvider(state, nameEl.value);
        nameEl.value = "";
      }
    });

    // The providers group's model filter (the TUI #mc-model-filter
    // parity): a case-insensitive substring over every provider's
    // model ids, applied per keystroke by a re-render. Pure VIEW
    // state — it lives outside every draft and never travels in a
    // request body; the input is static markup, so a re-render never
    // clobbers the typing focus.
    var provFilterNode = document.getElementById("settings-prov-filter");
    if (provFilterNode) {
      provFilterNode.addEventListener("input", function () {
        s.provFilter = String(provFilterNode.value || "").toLowerCase();
        state.dom.renderSettings(state);
      });
    }

    // The voice section's check button (the draft values are probed,
    // no save — the TUI dialog's Check parity).
    staticBtn("settings-voice-check", function () {
      checkVoice(state, rest);
    });

    // The goals pane: the create row, the editor buttons and the
    // delegated tree-row actions (edit / archive).
    staticBtn("goal-create-btn", function () {
      var titleEl = document.getElementById("goal-new-title");
      var typeEl = document.getElementById("goal-new-type");
      var parentEl = document.getElementById("goal-new-parent");
      var descEl = document.getElementById("goal-new-desc");
      var notesEl = document.getElementById("goal-new-notes");
      createGoal(state, rest, {
        title: titleEl ? titleEl.value : "",
        type: typeEl ? typeEl.value : "",
        parent_id: parentEl && parentEl.value ? parentEl.value : "",
        description: descEl ? descEl.value : "",
        notes: notesEl ? notesEl.value : "",
      }).then(function (goal) {
        if (goal && titleEl) {
          titleEl.value = "";
          if (descEl) { descEl.value = ""; }
          if (notesEl) { notesEl.value = ""; }
          if (parentEl) { parentEl.value = ""; }
        }
      });
    });
    staticBtn("goal-save", function () { saveGoalEdit(state, rest); });
    staticBtn("goal-edit-cancel", function () { cancelGoalEdit(state); });
    staticBtn("goal-reparent", function () {
      if (!s.editingGoal) { return; }
      var parentEl = document.getElementById("goal-edit-parent");
      reparentGoal(state, rest, s.editingGoal, parentEl ? parentEl.value : "");
    });
    staticBtn("goal-archive", function () {
      if (s.editingGoal) { archiveGoal(state, rest, s.editingGoal); }
    });
    // The editor's done/undone toggle (the row button's mirror for the
    // goal already opened in the editor).
    staticBtn("goal-done", function () {
      if (s.editingGoal) { toggleGoalDone(state, rest, s.editingGoal); }
    });
    // The editor's sibling reorder (the TUI goal tree's Ctrl+Up/Down
    // counterpart): the same op the row-less editor drives for the
    // goal it holds — {move: up/down}, never a reparent.
    staticBtn("goal-move-up", function () {
      if (s.editingGoal) { moveGoal(state, rest, s.editingGoal, true); }
    });
    staticBtn("goal-move-down", function () {
      if (s.editingGoal) { moveGoal(state, rest, s.editingGoal, false); }
    });
    // The editor's «new task» exit (the TUI GoalScreen's R/T parity):
    // hands the edited goal to the app-level hook — app.js owns the
    // create panel (and this module must never require app.js), so the
    // hook closes this window and opens the panel with the goal
    // binding + kind=research preset. No goal in the editor → no-op.
    staticBtn("goal-task-btn", function () {
      if (s.editingGoal && hooks && hooks.openCreateFromGoal) {
        hooks.openCreateFromGoal(s.editingGoal);
      }
    });
    // The goals window's own dismissers (the ctx-modal discipline):
    // × and the backdrop close WITHOUT saving (an in-progress edit is
    // discarded — the same semantics as the settings modal's Escape).
    staticBtn("goals-modal-close", function () { closeGoalsModal(state); });
    var goalsBackdropEl = document.getElementById("goals-backdrop");
    if (goalsBackdropEl) {
      goalsBackdropEl.addEventListener("click", function () {
        closeGoalsModal(state);
      });
    }

    // The principles window's editor buttons (the only principles
    // editing surface — the settings modal has no principles tab).
    staticBtn("prin-modal-save", function () { savePrincipleEdit(state, rest); });
    staticBtn("prin-modal-cancel", function () { cancelPrincipleEdit(state); });
    // The window's own dismissers (the ctx-modal discipline): × and
    // the backdrop close WITHOUT saving (an in-progress edit is
    // discarded — the same semantics as the settings modal's Escape).
    staticBtn("principles-modal-close", function () { closePrinciplesModal(state); });
    var prinBackdropEl = document.getElementById("principles-backdrop");
    if (prinBackdropEl) {
      prinBackdropEl.addEventListener("click", function () {
        closePrinciplesModal(state);
      });
    }

    // The delegated clicks over the dynamic lists (same .action walk
    // the merge screen uses).
    function delegated(id) {
      var container = document.getElementById(id);
      if (!container) { return; }
      container.addEventListener("click", function (e) {
        var node = e.target;
        while (node && node !== container && !node.action) {
          node = node.parentNode;
        }
        if (!node || !node.action) { return; }
        var a = node.action;
        if (a.op === "skill-remove") { removeSkill(state, a.role, a.name); }
        else if (a.op === "goal-edit") { startGoalEdit(state, a.goal); }
        else if (a.op === "goal-archive") { archiveGoal(state, rest, a.goal); }
        else if (a.op === "goal-done") { toggleGoalDone(state, rest, a.goal); }
        else if (a.op === "prin-edit") { startPrincipleEdit(state, a.principle); }
        else if (a.op === "prov-del") { removeProvider(state, a.pi); }
        else if (a.op === "prov-check") { checkProvider(state, rest, a.pi); }
        else if (a.op === "prov-fetch") { fetchProviderModels(state, rest, a.pi); }
        else if (a.op === "prov-model-add") {
          var nm = document.getElementById("prov-" + a.pi + "-newmodel");
          if (nm) {
            addProviderModel(state, a.pi, nm.value);
            nm.value = "";
          }
        }
        else if (a.op === "prov-model-del") { removeProviderModel(state, a.pi, a.mi); }
        else if (a.op === "chain-remove") { removeChainRef(state, a.role, a.index); }
        else if (a.op === "chain-add") {
          var selEl = document.getElementById("chain-" + a.role + "-sel");
          if (selEl) {
            addChainRef(state, a.role, selEl.value);
            selEl.value = "";
          }
        }
      });
    }
    delegated("settings-skills");
    delegated("settings-providers");
    delegated("settings-chains");
    delegated("goals-modal-list");
    delegated("principles-modal-list");
  }

  // -- exports -------------------------------------------------------------------------

  var api = {
    initSettingsState: initSettingsState,
    openSettings: openSettings,
    closeSettings: closeSettings,
    setSettingsTab: setSettingsTab,
    loadSettings: loadSettings,
    loadModels: loadModels,
    loadGoals: loadGoals,
    loadPrinciples: loadPrinciples,
    saveSettingsTab: saveSettingsTab,
    saveModels: saveModels,
    saveAllSettings: saveAllSettings,
    loadCatalog: loadCatalog,
    saveProviders: saveProviders,
    saveChains: saveChains,
    providersDraftDiffers: providersDraftDiffers,
    chainsDraftDiffers: chainsDraftDiffers,
    addProvider: addProvider,
    removeProvider: removeProvider,
    addProviderModel: addProviderModel,
    removeProviderModel: removeProviderModel,
    checkProvider: checkProvider,
    fetchProviderModels: fetchProviderModels,
    checkVoice: checkVoice,
    playVoiceSample: playVoiceSample,
    addChainRef: addChainRef,
    removeChainRef: removeChainRef,
    addSkill: addSkill,
    removeSkill: removeSkill,
    startGoalEdit: startGoalEdit,
    cancelGoalEdit: cancelGoalEdit,
    saveGoalEdit: saveGoalEdit,
    reparentGoal: reparentGoal,
    moveGoal: moveGoal,
    archiveGoal: archiveGoal,
    toggleGoalDone: toggleGoalDone,
    createGoal: createGoal,
    startPrincipleEdit: startPrincipleEdit,
    cancelPrincipleEdit: cancelPrincipleEdit,
    savePrincipleEdit: savePrincipleEdit,
    openPrinciplesModal: openPrinciplesModal,
    closePrinciplesModal: closePrinciplesModal,
    openGoalsModal: openGoalsModal,
    closeGoalsModal: closeGoalsModal,
    applySettingsFrame: applySettingsFrame,
    applyGoalsFrame: applyGoalsFrame,
    applyPrinciplesFrame: applyPrinciplesFrame,
    settingsDom: settingsDom,
    wireSettings: wireSettings,
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = api; // headless harness (no side effects)
  }
  if (typeof window !== "undefined") {
    window.DRSettings = api; // browser: app.js resolves the screen through this
  }
})();
