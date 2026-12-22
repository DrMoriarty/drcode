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

- **The main timeline's history base (the transcript feed shapers)** —
  the selected task's recorded history over the EXISTING
  ``GET /tasks/{id}/messages`` endpoint (no new server surface):
  ``loadViewedTranscript`` renders it as settled timeline blocks, shaped
  by ``extractActivity`` (the client-side mirror of
  ``transcript.extract_display``) plus the task's recorded
  service/lifecycle events (the payload's ``"events"`` array —
  ``Task.events`` — as ``"system"`` entries, chronologically merged by
  ``feedFromPayload``). The old sidebar activity panel (the
  ``#task-activity`` toggle + ``#activity-panel`` transcript
  duplicate) is REMOVED — the central timeline already shows the same
  history.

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

- **The pending clarification's answer block (the structured-answers
  surface)** — the webui counterpart of the TUI's clickable options
  (``actions_lifecycle.action_pick_option``): the pending package
  travels STRUCTURALLY — the ``clarification`` key of the
  ``GET /tasks/{id}/header`` payload (the MCP get_task projection) plus
  the live ``clarification`` WS frame (translated from the pipeline
  shell's task-stamped JSONL event in ``StreamHub.observe``) — and
  ``#clarify-panel`` (above the input row) renders one row per
  question: plain options are buttons (a single non-multiple question
  sends on ONE click; a package's click FILLS the question's line),
  multiple-choice questions render checkbox-like toggles accumulating
  a set (typed free text overrides the set, a click drops the
  override), every package/multiple question carries a free-text line
  and the send button submits all the lines as ONE input — the TUI's
  Enter-over-the-draft semantics, including the trailing-empty-line
  pop and the valid "(nothing)" empty answer over an open MULTIPLE
  question (the plain input row's empty submit obeys the same rule;
  the row stays for the free-text override). The block hides when the
  answer lands (the task_status frame's header refetch carries
  ``clarification: null``).

- **Task-search dialog (the magnifier button's modal)** — the sidebar
  carries no inline filter block anymore: one icon button opens the
  ``#task-search-modal`` (the shared ``.modal-backdrop``/``.modal-box``
  chrome), holding the text box (a debounced SERVER search —
  ``GET /tasks/search?q=`` over ``drcode.task_search``, the TUI Ctrl-F
  engine), the kind select (the ``GET /tasks?kind=`` refetch) and a
  scrollable results list rendering
  the SAME per-row info as the TUI Ctrl-F dialog (``#id``,
  ``[status/kind]``, the ❌/unfinished/merge-failed/⎇-unmerged/error
  markers, the completion-or-creation date, the snippet — server hits
  carry the match snippet, the no-text client-side fallback rows feed
  from the ``task_summary`` keys). The engine: the text query is the
  DIALOG's private dimension (the sidebar behind the dialog never
  applies it — typing re-searches only the dialog's results; an EMPTY
  box falls back to the client-side status/kind filter over the loaded
  list), the kind select server-refetches
  the shared list, a row click selects the task and
  closes the dialog, and ANY close (row pick, ×, backdrop) clears the
  filters — a closed dialog never leaves the sidebar silently filtered.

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

- **Task header + context/goal modals (the selected task's summary strip)** —
  the header strip above the history band (``#task-header``: kind, #id,
  ellipsized title, creation stamp, status, the ticking ⏱ status timer for
  active/testing, the 🧠 context counter, the goal chip with its
  assign/change button (no goal → the grey dot placeholder instead of
  the «no goal» text), the ⎇ branch, the ⟳ rounds, the $ cost) fed by the
  NEW ``GET /tasks/{id}/header`` endpoint (one read per selection, deduped
  refresh on the selected task's ``task_status``/``block_finish`` frames,
  locally ticked by ``tickHeader`` between fetches; the strip renders from a
  same-shaped sidebar-summary fallback while the fetch is in flight and
  hides without a selection).

- **Action toolbar (the selected task's context-dependent ops)** — the
  strip's ``#task-toolbar`` (input / hold / merge / cancel / mark done /
  re-type + the kind picker, and the destructive delete), replacing the
  sidebar's per-row buttons and
  the bottom ops panel's lifecycle half: the visibility matrix
  (``toolbarPlan``) mirrors the server's transition semantics — input
  everywhere but a draft, hold/resume for queued / awaiting-clarification /
  held, merge only for a completed task whose branch survived unmerged
  (the header payload's ``branch`` chip), cancel / mark done everywhere but
  a finished task, retype for the not-yet-started statuses (queued / hold /
  draft), edit for hold / draft ONLY (the TUI Ctrl+E gate — a queued
  condition still grows through the input row), delete for hold / draft /
  completed ONLY (the TUI Ctrl+Delete gate over DELETE /tasks/{id}; an open
  review hides it — the header payload's additive ``review_pending``);
  the destructive ops keep
  the confirm dialog, the hold button
  acts on the selected task, and every visible button carries the ``.action``
  op stamp for the focus-return discipline. The header payload gained the
  additive ``hold`` / ``cancelled`` markers the matrix reads. The Edit
  button opens the task-condition editor (``#task-edit-modal``, the
  dep-picker chrome): a dialog seeded with the task's ORIGINAL condition
  (the first still-queued ``pending_input`` entry of ``GET /tasks/{id}`` —
  the TUI's merged-comments view is not reproduced), save PATCHes
  ``/tasks/{id}`` ``{"text": …}`` (the server's ``edit_task`` rewrite),
  ×/cancel/backdrop discard without a request, a failed seed fetch
  degrades into an error toast. The counter click opens ONE context modal
  (``#ctx-modal``) over the NEW ``GET /tasks/{id}/context`` — one tab per
  agent (development / testing / resolver; the header counter's agent
  selected by default), each showing the ≈ transcript layout, the exact API
  usage and the heaviest tool results; Escape/×/backdrop close it, a failed
  fetch degrades into an error toast. The goal button opens the goal picker
  (``#goal-picker``) over the loaded sidebar goal tree; saving PATCHes
  ``/tasks/{id}`` ``{"goal_id": …}`` (the NEW link/unlink field of the
  endpoint — the TUI palette's Link/Unlink analog, valid in every status),
  merges the returned summary and refetches the header; failures degrade
  into error toasts. On the server side the ``task_summary`` list payload
  gained the additive header fields (``status_changed_at``, ``cost_usd``,
  ``fix_rounds``, ``model_request_count``, ``isolation_pinned``).

- **Settings screen (S4, ``webui/settings.js``)** — the four-tab settings
  surface (project / agents / github / models) over
  the S1–S3 REST API: the header "settings" button opens the MODAL
  (the ctx-modal discipline: backdrop + centered box over the run view;
  (``openSettings`` fetches the three reads — /settings, /settings/models,
  /goals), a backdrop or × click closes it, the tabs are
  pure client-side switches. Every
  edit lands in a DRAFT seeded from the loaded dump (one draft for the
  three ProjectSettings tabs, one for the models tab, one per
  goal/principle editor); a save diffs the draft against its seed and
  sends ONLY the changed fields — a one-field PATCH never clobbers the
  other tabs' settings, the nested git_policy travels whole when either
  role changed, skills_enabled (a wholesale-replaced mapping) only when
  the map differs, and a masked secret ("***" in the input) is NEVER
  echoed back (a typed value is). The models tab saves with one PUT in
  the TUI-Apply shape (every group travels; slots as null / "custom" /
  flat "provider/model", custom entries on demand with the masked key
  kept server-side; a custom slot without model+base_url is refused
  client-side). The modal carries ONE common footer — no per-tab save
  buttons: «apply» persists every tab with a real diff (per-tab PATCH
  + the models PUT only when the models draft differs) and stays open,
  «save» persists the same set and closes the modal. Goals have NO tab
  here — editing lives in the
  standalone goals window (the sidebar's Goals section entries):
  create (POST), edit description/notes, reparent, the done/undone
  status toggle (PATCH {status}), archive (the
  registry's only lifecycle exit — no delete). Principles likewise have
  NO tab — editing lives in the standalone principles window
  (the sidebar's «→ all principles…» entry): edit body/status, closing
  without changes sends nothing. Live updates
  follow the WS frames — settings_changed re-seeds an UNTOUCHED screen
  (in-progress edits win), goals_changed / principles_changed patch the
  open lists. Failures degrade into error toasts everywhere.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from collections.abc import AsyncGenerator
from datetime import UTC, datetime, timedelta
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


async def test_index_header_is_one_service_row(client: TestClient) -> None:
    """The header's redesign contract (one coherent service line):

    - no wordy brand label: #title is gone from the markup entirely;
    - the settings entry is an ICON-ONLY gear button (an svg named via
      aria-label/title, never a text label);
    - the live indicator #conn stays in the STATIC header: tabs.js
      moves the node into the strip only when the desktop bridge is
      present (see the node harness), the plain browser keeps it here.
    """
    resp = await client.get("/", params={"token": TOKEN})
    assert resp.status == 200
    body = await resp.text()
    assert 'id="title"' not in body
    start = body.index('id="settings-open"')
    btn_start = body.rindex("<button", 0, start)
    btn = body[btn_start : body.index("</button>", start) + len("</button>")]
    assert "<svg" in btn, "settings entry must render the gear icon"
    assert 'aria-label="settings"' in btn
    assert "title=" in btn
    assert ">settings<" not in btn, "no text label on the icon-only button"
    hdr = body[body.index('id="hdr"') : body.index("</header>")]
    assert 'id="conn"' in hdr
    assert 'class="conn ' in hdr


async def test_index_header_carries_the_deps_toggle(client: TestClient) -> None:
    """The right-column toggle lives in the header, RIGHT of the live
    indicator #conn, and is icon-only like the gear."""
    resp = await client.get("/", params={"token": TOKEN})
    assert resp.status == 200
    body = await resp.text()
    hdr = body[body.index('id="hdr"') : body.index("</header>")]
    assert 'id="deps-toggle"' in hdr
    assert body.index('id="conn"') < body.index('id="deps-toggle"')
    start = body.index('id="deps-toggle"')
    btn_start = body.rindex("<button", 0, start)
    btn = body[btn_start : body.index("</button>", start) + len("</button>")]
    assert "<svg" in btn, "the toggle must render the panel icon"
    assert 'aria-label="toggle dependencies column"' in btn
    assert "title=" in btn


async def test_index_header_trailing_group_order(client: TestClient) -> None:
    """The header's trailing group is right-aligned as one unit: the
    live indicator #conn opens it, then the settings gear, then the
    deps toggle — the .conn margin-left:auto pushes the whole trio to
    the right edge (see .conn in style.css)."""
    resp = await client.get("/", params={"token": TOKEN})
    assert resp.status == 200
    body = await resp.text()
    hdr = body[body.index('id="hdr"') : body.index("</header>")]
    assert 'id="conn"' in hdr
    assert 'id="settings-open"' in hdr
    assert 'id="deps-toggle"' in hdr
    assert (
        hdr.index('id="conn"')
        < hdr.index('id="settings-open"')
        < hdr.index('id="deps-toggle"')
    )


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


def test_style_css_settings_box_hugs_the_pane() -> None:
    """The settings modal is a FIXED-SIZE two-column layout: the box is
    min(64rem, 94vw) wide and min(90vh, 52rem) high, the main part is
    the only scroll container (overflow-y on #settings-main) and the
    sidebar scrolls independently (#settings-sidebar's own overflow) —
    the head and the footer stay put at every scroll position. A plain
    text scan of the real stylesheet, the same file the server ships."""
    css = (WEBUI_DIR / "style.css").read_text(encoding="utf-8")

    box = css_rules(css, ".settings-box")
    assert box, "no .settings-box rule"
    assert any("width: min(64rem, 94vw)" in r for r in box), box
    assert any("height: min(90vh, 52rem)" in r for r in box), box

    main = css_rules(css, "#settings-main")
    assert main, "no #settings-main rule"
    assert any("overflow-y: auto" in r for r in main), main

    side = css_rules(css, "#settings-sidebar")
    assert side, "no #settings-sidebar rule"
    assert any("overflow-y: auto" in r for r in side), side

    pane = css_rules(css, ".settings-pane")
    assert pane, "no .settings-pane rule"
    for rule in pane:
        if "max-width" in rule:
            value = rule.split("max-width:")[1].split(";")[0].strip()
            assert value == "none" or float(value.rstrip("rem")) >= 34, value


def test_style_css_provider_models_scroll_container() -> None:
    """The provider catalog's model lists are fixed-height scroll
    containers (the TUI catalog's fixed-dialog-table parity): .prov-
    models carries a max-height cap + its own overflow-y, so a provider
    with hundreds of models never grows the page."""
    css = (WEBUI_DIR / "style.css").read_text(encoding="utf-8")

    rules = css_rules(css, ".prov-models")
    assert rules, "no .prov-models rule"
    assert any("max-height" in r for r in rules), rules
    assert any("overflow-y: auto" in r for r in rules), rules


def css_rules(css: str, selector: str) -> list[str]:
    """The bodies of every top-level `selector { … }` rule — a plain
    text scan of the stylesheet (a node DOM shim cannot compute CSS
    layout, so stylesheet contracts are asserted textually)."""
    out = []
    start = css.find(selector + " {")
    while start >= 0:
        body = css[start + len(selector) + 1 :]
        out.append(body[: body.index("}")])
        start = css.find(selector + " {", start + 1)
    return out


def test_style_css_timeline_scroll_discipline() -> None:
    """The #timeline scroll geometry contract (the desktop-shell "no
    scroll / squashed blocks" bug): scrolling is confined to #timeline,
    and the .block flex items of its column-flex scroll container must
    never shrink — with overflow:hidden their automatic minimum size is
    0, so the flex shrink pass squashes every block flat (content
    invisible, no usable scrollbar) once the history outgrows the
    viewport instead of overflowing it. Regression guard: a plain
    text scan of the real stylesheet, the same file the server ships
    (a node DOM shim cannot compute flex layout)."""
    css = (WEBUI_DIR / "style.css").read_text(encoding="utf-8")

    # The named-scroller discipline of the b10277c fix stays in place.
    timeline = [r for r in css_rules(css, "#timeline") if "overflow-y" in r]
    assert timeline, "no #timeline scroll rule"
    assert all("overflow-y: auto" in r and "min-height: 0" in r for r in timeline)
    # ...and the block items opt out of the shrink pass.
    block = css_rules(css, ".block")
    assert block, "no .block rule"
    assert all("flex-shrink: 0" in r for r in block)


def test_style_css_assistant_block_is_plain_text() -> None:
    """Assistant timeline blocks render as PLAIN TEXT: the
    .block.assistant override strips the panel chrome (no border, no
    panel background) — including the streaming left edge — and the
    head-color rule for the no-longer-built .block-head is gone."""
    css = (WEBUI_DIR / "style.css").read_text(encoding="utf-8")

    override = css_rules(css, ".block.assistant")
    assert override, "no .block.assistant plain-text override"
    assert all("border: none" in r and "background: transparent" in r for r in override)
    # the streaming left edge is suppressed too: no visible border at all
    streaming = css_rules(css, ".block.assistant.begun:not(.finished)")
    assert streaming and all("border-left: none" in r for r in streaming)
    # the head is not built for assistant blocks (app.js) — no stale
    # label-color rule may survive for it
    assert not css_rules(css, ".block.assistant > .block-head")


def test_style_css_user_block_keeps_frame_head_in_accent() -> None:
    """User timeline blocks keep their panel frame (no .block.user
    override touches border/background) — but their head row (timestamp
    chip, the starter message's task title) is styled: accent color,
    the title keeps its casing (a name, not a label)."""
    css = (WEBUI_DIR / "style.css").read_text(encoding="utf-8")
    assert not css_rules(css, ".block.user")
    head_rules = css_rules(css, ".block.user > .block-head")
    assert any("--accent" in r for r in head_rules)
    title_rules = css_rules(css, ".block.user > .block-head .block-title")
    assert any("text-transform" in r for r in title_rules)


def test_style_css_reasoning_block_melts_into_timeline() -> None:
    """The thinking block recolors to match the scroll surface: its
    background is the #timeline dark background (--bg, not the .block
    --panel chip) and its head + body text use the muted grey — no
    var(--reasoning) head color left. Toggle mechanics (collapsible
    head click, .open hides the preview) are verified elsewhere; this
    is a plain scan of the real stylesheet the server ships."""
    css = (WEBUI_DIR / "style.css").read_text(encoding="utf-8")

    override = css_rules(css, ".block.reasoning")
    assert override, "no .block.reasoning recolor override"
    assert all("background: var(--bg)" in r for r in override)
    for selector in (
        ".block.reasoning > .block-head",
        ".block.reasoning > .block-text",
    ):
        rules = css_rules(css, selector)
        assert rules, f"no {selector} color rule"
        assert all("color: var(--muted)" in r for r in rules)
    # the reasoning accent survives only where it is not the timeline
    # block head color (activity feed edges, testing status, …)
    head_rules = css_rules(css, ".block.reasoning > .block-head") + [
        r for r in css_rules(css, ".block.reasoning") if "block-head" in r
    ]
    assert all("var(--reasoning)" not in r for r in head_rules)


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
        # the sidebar's named sections: the collapsible status-category
        # container (renderTasks builds the .side-cat sections), the
        # read-only «Goals» tree and the read-only «Principles» section
        'id="goals-section"',
        'id="goals-head"',
        'id="goals"',
        'id="principles-section"',
        'id="principles-head"',
        'id="principles"',
        'id="task-form"',
        'id="task-text"',
        'id="task-title"',
        'id="task-kind"',
        # the staged-image attach surface (the TUI chips parity): the
        # chips strips + attach pickers under BOTH editors
        'id="task-create-attach"',
        'id="task-create-chips"',
        'id="task-create-attach-btn"',
        'id="task-create-attach-file"',
        'id="task-input-chips"',
        'id="task-input-attach-btn"',
        'id="task-input-attach-file"',
        'id="task-input-text"',
        'id="task-input-send"',
        'id="task-retype-kind"',
        'id="task-retype"',
        'id="task-edit"',
        'id="task-done"',
        'id="task-toolbar"',
        'id="task-deps"',
        'id="task-deps-list"',
        'id="th-dep-add-btn"',
        'id="dep-picker"',
        'id="dep-picker-select"',
        'id="dep-picker-save"',
        # the task-condition editor (the header Edit button's modal)
        'id="task-edit-modal"',
        'id="task-edit-text"',
        'id="task-edit-save"',
        # the task-search dialog (the magnifier button + the modal that
        # hosts the filter controls; the old inline #task-filters block
        # is gone)
        'id="task-search-open"',
        'id="task-search-modal"',
        'id="task-search-close"',
        'id="task-search-backdrop"',
        'id="task-search-results"',
        'id="task-filter-text"',
        'id="task-filter-status"',
        'id="task-filter-kind"',
        'id="side-new"',
        # the confirm-dialog layer over the destructive lifecycle ops
        'id="confirm-layer"',
        'id="confirm-text"',
        'id="confirm-ok"',
        'id="confirm-cancel"',
    ):
        assert marker in body, marker
    # the old filter UI is gone with the search-dialog redesign —
    # EXCEPT #task-filter-status: the id lives again, but inside the
    # search modal (the deliberate web-over-TUI status filter) — the
    # old inline #task-filters block stays gone
    for stale in (
        'id="queue-section"',
        'id="queue-head"',
        'id="task-filters"',
        'id="task-filter-clear"',
        'class="filter-row"',
    ):
        assert stale not in body, stale


async def test_index_carries_the_create_panel_in_the_main_area(
    client: TestClient,
) -> None:
    # The create form lives in the MAIN area now (an overlay over the
    # timeline), the sidebar hosts only the always-available entry
    # button.
    resp = await client.get("/", params={"token": TOKEN})
    assert resp.status == 200
    body = await resp.text()
    for marker in (
        'id="task-new-open"',
        'id="task-create-panel"',
        'id="task-create-title"',
        'id="task-create-close"',
        'id="task-form"',
        'id="task-text"',
        'id="task-title"',
        'id="task-kind"',
        'id="task-create-hold"',
        'id="task-create-attach"',
        'id="task-create-chips"',
        'id="task-create-goal"',
        'id="task-create-goal-select"',
        'id="task-create"',
    ):
        assert marker in body, marker
    # The form is no longer inside the sidebar aside: the panel's
    # markup must come after the aside closes — and it must live
    # INSIDE #main-col (its absolute-positioning containing block), not
    # as a direct child of #app (which would cover the whole window:
    # header, sidebar and statusbar).
    aside_end = body.index("</aside>")
    main_col_start = body.index('id="main-col"')
    main_col_end = body.index('id="statusbar"')
    panel_start = body.index('id="task-create-panel"')
    assert panel_start > aside_end
    assert main_col_start < panel_start < main_col_end


async def test_create_form_kind_select_offers_only_the_tui_kinds(
    client: TestClient,
) -> None:
    # The #task-kind selector of the create form mirrors the TUI's
    # new-task kind cycle (actions_forms.py): exactly bug / feature /
    # research. The internal kinds (idea / goal / milestone) stay
    # server-side (goal creation, the agent's service tasks) and are
    # NOT offered at creation; the #task-retype-kind picker is a
    # separate surface and keeps its own option set.
    resp = await client.get("/", params={"token": TOKEN})
    assert resp.status == 200
    body = await resp.text()
    select = re.search(r'<select id="task-kind".*?</select>', body, re.DOTALL)
    assert select is not None
    options = re.findall(r'<option value="([a-z]+)">', select.group(0))
    assert options == ["bug", "feature", "research"]


async def test_create_task_accepts_every_form_kind(client: TestClient) -> None:
    # Submitting the create form with each of the three kinds the web
    # form offers is accepted by the server (POST /tasks, 201) and the
    # task is born with that kind.
    for kind in ("bug", "feature", "research"):
        resp = await client.post(
            "/tasks", json={"text": f"a {kind} task", "kind": kind}, headers=AUTH
        )
        assert resp.status == 201, kind
        summary = (await resp.json())["task"]
        assert summary["kind"] == kind, kind


async def test_index_deps_editor_lives_in_the_main_area(client: TestClient) -> None:
    # The selected task's dependency editor lives IN the task header
    # strip (#th-deps, before the right-pinned #th-ctx): the chips list
    # (hidden while the task has no dependencies) + the dep button and
    # the #dep-picker modal it opens. The right
    # column #task-deps remains in the markup but ALWAYS EMPTY — a
    # placeholder under the future «running task info» block.
    resp = await client.get("/", params={"token": TOKEN})
    assert resp.status == 200
    body = await resp.text()
    for marker in (
        'id="task-deps"',
        'id="task-deps-list"',
        'id="th-dep-add-btn"',
        'id="dep-picker"',
    ):
        assert marker in body, marker
    # The old inline combobox (select + add button) is gone.
    for stale in ('id="task-dep-add"', 'id="task-dep-add-btn"'):
        assert stale not in body, stale
    hdr_start = body.index('id="task-header"')
    ctx_pos = body.index('id="th-ctx"')
    for marker in (
        'id="task-deps-list"',
        'id="th-dep-add-btn"',
    ):
        # Inside the strip, LEFT of the right-pinned context counter.
        assert hdr_start < body.index(marker) < ctx_pos, marker
    # The modal is a sibling of the other overlays, outside the strip.
    assert body.index('id="dep-picker"') > body.index('id="th-ctx"')
    # The right column: present after the aside, but empty (a bare div
    # with no editor leftovers inside).
    aside_end = body.index("</aside>")
    assert body.index('id="task-deps"') > aside_end
    col = body[body.index('id="task-deps"') :]
    col = col[: col.index("</div>")]
    for marker in ("task-deps-list", "task-dep-add", "task-deps-head"):
        assert marker not in col, marker


async def test_index_toolbar_lives_in_the_header_strip(client: TestClient) -> None:
    # The context-dependent op buttons (input / hold / merge / cancel /
    # mark done / re-type + the kind picker) are the header strip's
    # #task-toolbar now: inside #task-header, before the right-pinned
    # #th-ctx counter. The bottom ops panel (#task-selected-ops) is gone
    # together with its last occupant (the activity toggle).
    resp = await client.get("/", params={"token": TOKEN})
    assert resp.status == 200
    body = await resp.text()
    hdr_start = body.index('id="task-header"')
    ctx_pos = body.index('id="th-ctx"')
    toolbar_start = body.index('id="task-toolbar"')
    for marker in (
        'id="tb-hold"',
        'id="tb-merge"',
        'id="tb-stop"',
        'id="tb-nudge"',
        'id="tb-cancel"',
        'id="task-done"',
        'id="task-retype-kind"',
        'id="task-retype"',
        'id="task-edit"',
        'id="task-delete"',
    ):
        pos = body.index(marker)
        assert hdr_start < toolbar_start < pos < ctx_pos, marker
    # The bottom ops panel is gone entirely (its only occupant — the
    # activity toggle — was removed with the panel).
    assert 'id="task-selected-ops"' not in body
    for gone in (
        "task-activity",
        "activity-panel",
        "activity-title",
        "activity-list",
        "activity-refresh",
        "activity-close",
    ):
        assert f'id="{gone}"' not in body, gone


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
        "deleteTask",
        "setKind",
        "stopRun",
        "nudgeRun",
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
        # the staged-image attach surface (the TUI chips parity)
        "stageAttachment",
        "removeStagedAttachment",
        "renderAttachChips",
        "stagedCreateFields",
        "stagedUploadRefs",
        "ATTACH_MAX_BYTES",
    ):
        assert marker in body, marker


async def test_webui_carries_no_activity_panel(client: TestClient) -> None:
    # The activity panel + its toggle button are REMOVED: the central
    # timeline already renders the task's history (the transcript feed
    # shapers live on, feeding loadViewedTranscript only).
    page = await client.get("/", params={"token": TOKEN})
    assert page.status == 200
    body = await page.text()
    for marker in (
        'id="task-activity"',
        'id="activity-panel"',
        'id="activity-title"',
        'id="activity-list"',
        'id="activity-refresh"',
        'id="activity-close"',
    ):
        assert marker not in body, marker
    js = await client.get("/app.js", params={"token": TOKEN})
    assert js.status == 200
    code = await js.text()
    for gone in (
        "toggleActivity",
        "closeActivity",
        "loadActivity",
        "maybeRefreshActivity",
        "renderActivity",
    ):
        assert gone not in code, gone
    # the payload shapers stay (the timeline's history base)
    for kept in ("extractActivity", "feedFromPayload", "/messages"):
        assert kept in code, kept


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
    # Layout contract: the todo checklist is a horizontal block in
    # #main-col BETWEEN the history band (#main-row) and the input
    # row — not a side column inside #main-row.
    row_end = body.index('</div>\n    <div id="todo-panel"')
    assert body.index('id="main-row"') < row_end
    assert row_end < body.index('id="task-input-row"')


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


async def test_index_carries_the_clarify_surface(client: TestClient) -> None:
    """The structured-answers surface: the static #clarify-panel shell
    sits in #main-col between #todo-panel and the input row (the block
    renders ABOVE the plain input row — the row stays for the free-text
    override), app.js carries the block's renderer + the op vocabulary
    and the `clarification` WS frame case."""
    resp = await client.get("/", params={"token": TOKEN})
    assert resp.status == 200
    body = await resp.text()
    assert 'id="clarify-panel"' in body
    todo_end = body.index('id="todo-list"')
    panel = body.index('id="clarify-panel"')
    row = body.index('id="task-input-row"')
    assert todo_end < panel < row

    resp = await client.get("/app.js", params={"token": TOKEN})
    assert resp.status == 200
    body = await resp.text()
    for marker in (
        "renderClarify",
        "clarify-pick",
        "clarify-fill",
        "clarify-check",
        "clarify-send",
        "clarifyCombined",
        "joinedClarify",
        "harvestClarify",
        "clarifyDraft",
        # the live feed: the reducer's `clarification` frame case
        'ev === "clarification"',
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


async def test_tabs_js_served(client: TestClient) -> None:
    # The desktop shell's tab strip (one `drcode serve` session per
    # project): a fourth bundled asset, under the same uniform guard.
    resp = await client.get("/tabs.js", params={"token": TOKEN})
    assert resp.status == 200
    assert "javascript" in resp.content_type
    body = await resp.text()
    for marker in (
        "desktop_state",
        "desktop_activate_tab",
        "desktop_close_tab",
        "desktop_open_tab",
        "pywebview-drag-region",
        "__drcodeDesktop",
    ):
        assert marker in body, marker


async def test_tabs_js_without_token_is_401(client: TestClient) -> None:
    resp = await client.get("/tabs.js")
    assert resp.status == 401


async def test_index_carries_the_tabs_shim(client: TestClient) -> None:
    resp = await client.get("/", params={"token": TOKEN})
    assert resp.status == 200
    body = await resp.text()
    # The boot shim loads tabs.js with the same token-carrying scheme as
    # the other assets (src = "tabs.js" + suffix).
    assert '"tabs.js"' in body
    assert 'tabsScript.src = "tabs.js" + suffix' in body


# -- GET /stats (the statistics modal's payload; the TUI Ctrl+G dialog's
#    web counterpart) ---------------------------------------------------------------


def _seed_usage(cost: float | None = None) -> None:
    """Seed the SANDBOXED user-level usage file (conftest redirects
    `config._USER_CONFIG_DIR` to tmp — the handler's `usage_file()`
    resolves to the sandbox dynamically) with one coding and one tester
    record for today."""
    from pydantic_ai.usage import RunUsage

    from drcode.providers import AgentRole
    from drcode.usage_store import UsageStore, usage_file

    store = UsageStore(path=usage_file())
    store.record(
        AgentRole.CODING,
        "openai/gpt-5",
        RunUsage(
            input_tokens=3_000,
            output_tokens=200,
            cache_read_tokens=1_500,
            cache_write_tokens=0,
            requests=2,
        ),
        cost=cost,
    )
    store.record(
        AgentRole.TESTER,
        "openai/gpt-5",
        RunUsage(
            input_tokens=4_000,
            output_tokens=100,
            cache_read_tokens=0,
            cache_write_tokens=0,
            requests=1,
        ),
    )


async def test_stats_endpoint_matches_stats_store(
    client: TestClient, project_root: Path
) -> None:
    """GET /stats serves the per-day aggregates over the SAME store the
    TUI dialog reads: every payload day equals the StatsStore snapshot's
    DayStats (counters verbatim, the on-the-fly averages seconds/rounds,
    ``null`` when nothing finished that day) — and the usage half folds
    the sandboxed usage file's records (counters + hit-rate; no catalog
    → every cost is null, never zero)."""
    from drcode.stats import StatsStore

    store = StatsStore(project_root)
    store.record_created()
    store.record_completion(cancelled=False, failed=False)
    store.add_time("dev", 120.0, rounds=2)
    store.add_time("testing", 61.0, rounds=1)
    _seed_usage()

    resp = await client.get("/stats", params={"token": TOKEN, "days": 14})
    assert resp.status == 200
    payload = await resp.json()

    expected = StatsStore(project_root).snapshot(14)
    assert [d["date"] for d in payload["project"]["days"]] == [k for k, _ in expected]
    for day, (_, snap) in zip(payload["project"]["days"], expected):
        assert day["created"] == snap.created
        assert day["completed"] == snap.completed
        assert day["cancelled"] == snap.cancelled
        assert day["failed"] == snap.failed
        assert day["avg_dev_seconds"] == (
            snap.dev_seconds / snap.dev_rounds if snap.dev_rounds else None
        )
        assert day["avg_testing_seconds"] == (
            snap.testing_seconds / snap.testing_rounds if snap.testing_rounds else None
        )
        assert day["avg_resolver_seconds"] is None  # nothing resolved that day
    # Sparkline-friendly shape: the window is zero-filled, oldest first.
    assert len(payload["project"]["days"]) == 14

    usage = payload["usage"]
    today = expected[-1][0]
    assert [d["date"] for d in usage["days"]] == [today]
    models = {m["key"]: m for m in usage["days"][0]["models"]}
    coding = models["coding/openai/gpt-5"]
    assert coding["requests"] == 2
    assert coding["input"] == 3_000
    assert coding["output"] == 200
    assert coding["cache_read"] == 1_500
    assert coding["cache_write"] == 0
    assert coding["hit_rate"] == 0.5
    assert coding["cost_usd"] is None  # empty sandbox catalog = unpriced
    tester = models["tester/openai/gpt-5"]
    # Input without cache reads → a defined 0% hit-rate.
    assert tester["hit_rate"] == 0.0
    assert usage["totals"]["requests"] == 3
    assert usage["totals"]["input"] == 7_000
    assert usage["totals"]["output"] == 300
    assert usage["totals"]["cache_read"] == 1_500
    assert usage["totals"]["hit_rate"] == 1_500 / 7_000
    assert usage["totals"]["cost_usd"] is None
    assert usage["agents"] == []  # no priced sessions → no agent rows


async def test_stats_endpoint_period_window_switches(
    client: TestClient, project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """?days= is the project window: a 20-day-old bucket falls outside
    the 14-day window but inside the 30-day one (the TUI "p" toggle's
    server face)."""
    from drcode.stats import StatsStore

    old = (datetime.now(UTC) - timedelta(days=20)).date().isoformat()
    monkeypatch.setattr("drcode.stats._utc_today", lambda: old)
    StatsStore(project_root).record_created()
    monkeypatch.setattr(
        "drcode.stats._utc_today",
        lambda: datetime.now(UTC).date().isoformat(),
    )
    StatsStore(project_root).record_created()

    narrow = await (
        await client.get("/stats", params={"token": TOKEN, "days": 14})
    ).json()
    wide = await (
        await client.get("/stats", params={"token": TOKEN, "days": 30})
    ).json()
    assert len(narrow["project"]["days"]) == 14
    assert len(wide["project"]["days"]) == 30
    assert sum(d["created"] for d in narrow["project"]["days"]) == 1
    assert sum(d["created"] for d in wide["project"]["days"]) == 2
    # The old bucket appears in the wide window only, at its
    # chronological spot (20 days back of the last day).
    wide_dates = [d["date"] for d in wide["project"]["days"]]
    narrow_dates = [d["date"] for d in narrow["project"]["days"]]
    assert old in wide_dates
    assert old not in narrow_dates
    assert wide_dates[-1] == narrow_dates[-1]
    assert wide_dates.index(old) == len(wide_dates) - 1 - 20


async def test_stats_endpoint_usage_costs_and_agents(
    client: TestClient, project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With priced catalog entries the per-row cost computes per CURRENT
    prices (the recomputed column), while the agents table reads the
    FROZEN costs recorded at request time — the TUI dialog's two money
    sources, unmerged."""
    from drcode.stats import StatsStore

    monkeypatch.setattr(
        "drcode.server.web.price_index",
        lambda: {"openai/gpt-5": (0.001, 0.002, 0.0005)},
    )
    StatsStore(project_root).record_created()
    _seed_usage(cost=0.5)

    payload = await (
        await client.get("/stats", params={"token": TOKEN, "days": 14})
    ).json()
    usage = payload["usage"]
    (day,) = usage["days"]
    models = {m["key"]: m for m in day["models"]}
    coding = models["coding/openai/gpt-5"]
    # row_cost: (3000-1500) * 0.001 + 1500 * 0.0005 + 200 * 0.002
    assert coding["cost_usd"] == pytest.approx(1.5 + 0.75 + 0.4)
    tester = models["tester/openai/gpt-5"]
    # 4000 * 0.001 + 100 * 0.002 — the zero cache reads need no
    # cache-read price.
    assert tester["cost_usd"] == pytest.approx(4.0 + 0.2)
    assert usage["totals"]["cost_usd"] == pytest.approx(
        coding["cost_usd"] + tester["cost_usd"]
    )
    # The frozen ledger: only the priced session recorded a cost.
    today = day["date"]
    assert [(a["date"], a["role"]) for a in usage["agents"]] == [(today, "coding")]
    agent = usage["agents"][0]
    assert agent["sessions"] == 1
    assert agent["avg_cost_usd"] == pytest.approx(0.5)
    assert agent["total_cost_usd"] == pytest.approx(0.5)


async def test_stats_endpoint_rejects_foreign_periods(client: TestClient) -> None:
    """Only the two window sizes of the TUI toggle (14/30) — anything
    else is a 400, not a silently clamped read."""
    resp = await client.get("/stats", params={"token": TOKEN, "days": 7})
    assert resp.status == 400
    resp = await client.get("/stats", params={"token": TOKEN, "days": "junk"})
    assert resp.status == 400
    # Default = 14, the toggle's first size.
    resp = await client.get("/stats", params={"token": TOKEN})
    assert resp.status == 200
    assert len((await resp.json())["project"]["days"]) == 14


TABS_NODE_HARNESS = """\
"use strict";
const fs = require("fs");

// A minimal DOM: exactly the surface drcode/webui/tabs.js uses
// (createElement / getElementById / body.classList / the element
// property set of the strip builder) plus click dispatch for the tab
// actions. No pywebview bridge: the actions record the rejection path.
// Elements register under their `id` so getElementById resolves the
// strip (like a real DOM) and the #hdr / #conn pair the strip's
// live-indicator adoption moves around.
function classListOf(el) {
  return {
    add: (c) => { const s = new Set(el._cls.split(/\\s+/).filter(Boolean)); s.add(c); el._cls = [...s].join(" "); },
    remove: (c) => { const s = new Set(el._cls.split(/\\s+/).filter(Boolean)); s.delete(c); el._cls = [...s].join(" "); },
    toggle: (c, on) => { const s = new Set(el._cls.split(/\\s+/).filter(Boolean)); if (on === undefined) { on = !s.has(c); } if (on) { s.add(c); } else { s.delete(c); } el._cls = [...s].join(" "); },
    contains: (c) => el._cls.split(/\\s+/).filter(Boolean).includes(c),
  };
}
const registry = {};
class El {
  constructor(tag) {
    this.tagName = tag.toUpperCase();
    this.children = [];
    this.parentNode = null;
    this._cls = "";
    this.textContent = "";
    this.attrs = {};
    this.disabled = false;
    this._listeners = {};
    const self = this;
    this.classList = classListOf(self);
  }
  get className() { return this._cls; }
  set className(v) { this._cls = String(v); }
  get id() { return this.attrs.id || ""; }
  set id(v) { this.attrs.id = String(v); registry[String(v)] = this; }
  setAttribute(k, v) { this.attrs[k] = v; }
  appendChild(c) { if (c.parentNode) { c.parentNode.removeChild(c); } c.parentNode = this; this.children.push(c); return c; }
  insertBefore(c, ref) {
    if (c.parentNode) { c.parentNode.removeChild(c); }
    c.parentNode = this;
    const i = ref ? this.children.indexOf(ref) : -1;
    if (i < 0) { this.children.push(c); } else { this.children.splice(i, 0, c); }
    return c;
  }
  removeChild(c) { const i = this.children.indexOf(c); if (i >= 0) { this.children.splice(i, 1); } c.parentNode = null; return c; }
  get firstChild() { return this.children[0] || null; }
  addEventListener(type, fn) { (this._listeners[type] = this._listeners[type] || []).push(fn); }
  fire(type, ev) {
    ev = ev || {};
    ev.target = ev.target || this;
    ev.stopPropagation = ev.stopPropagation || (() => {});
    ev.preventDefault = ev.preventDefault || (() => {});
    (this._listeners[type] || []).forEach((fn) => fn(ev));
  }
}

const app = new El("div");
app.id = "app";
const hdr = new El("header");
hdr.id = "hdr";
// The static markup order: the transient notes, then the trailing
// group (#conn → #settings-open → #deps-toggle).
const taskline = new El("span");
taskline.id = "taskline";
hdr.appendChild(taskline);
const modelStatus = new El("span");
modelStatus.id = "model-status";
hdr.appendChild(modelStatus);
const conn = new El("span");
conn.id = "conn";
hdr.appendChild(conn);
const settings = new El("button");
settings.id = "settings-open";
hdr.appendChild(settings);
const depsToggle = new El("button");
depsToggle.id = "deps-toggle";
hdr.appendChild(depsToggle);
function connHost() {
  if (!conn.parentNode) return null;
  return conn.parentNode.id || "anonymous";
}
global.document = {
  readyState: "complete",
  getElementById: (id) => registry[id] || null,
  createElement: (tag) => new El(tag),
  addEventListener: () => {},
  body: new El("body"),
};
global.window = { setTimeout, clearTimeout };

const tabs = require(process.argv[2]);

// 1. Browser mode / legacy shell: nothing is rendered, the live
//    indicator stays where the static markup put it (#hdr).
tabs.apply({ supported: false });
const afterUnsupported = app.children.length;
const connHostBrowser = connHost();

// 2. Supported state (the shell's desktop_state payload): the strip is
//    the FIRST child of #app, custom-titlebar classes are applied, each
//    tab renders its row with a close button, the active one marked.
tabs.apply({
  supported: true,
  active: "t1",
  titlebar: "custom",
  tabs: [
    { id: "t1", title: "alpha", project: "/tmp/alpha", active: true },
    { id: "t2", title: "beta", project: "/tmp/beta", active: false },
  ],
});
const strip = app.children[0];
const tabRows = strip.children[0].children;
const report = {
  afterUnsupported,
  connHostBrowser,
  stripFirst: !!strip && strip.id === "drc-tabs",
  stripClass: strip._cls,
  bodyClass: global.document.body._cls,
  tabCount: tabRows.length,
  activeIdx: tabRows.findIndex((r) => r.classList.contains("active")),
  titles: tabRows.map((r) => r.children[0].textContent),
  hasClose: tabRows.every((r) => r.children[1].tagName === "BUTTON"),
  hasPlus: strip.children[1].tagName === "BUTTON" && strip.children[1]._cls.includes("drc-tab-new"),
  hasDragFiller: strip.children.some((c) => c._cls.includes("pywebview-drag-region")),
  // The strip ADOPTED the header's service row: the transient notes
  // sit before the drag filler, then the live pill opens the trailing
  // group (gear, deps toggle) at the strip's right end.
  connHostStrip: connHost(),
  stripTailIds: strip.children.slice(-3).map(function (c) { return c.id; }),
  notesBeforeDrag: (function () {
    var idx = strip.children.findIndex(function (c) {
      return String(c._cls).indexOf("drc-tabs-drag") >= 0;
    });
    return idx > 0 && strip.children[idx - 1].id === "model-status" &&
      strip.children[idx - 2].id === "taskline";
  })(),
  hdrRetired: document.body._cls.indexOf("drc-strip-live") >= 0,
  connSameNode: conn.tagName === "SPAN",
};

// 3. The shell's push channel re-renders (a background tab died).
global.window.__drcodeDesktop.onTabs({
  supported: true,
  active: "t1",
  titlebar: "custom",
  tabs: [{ id: "t1", title: "alpha", project: "/tmp/alpha", active: true }],
});
report.afterPushTabs = strip.children[0].children.length;

// 4. Clicks route to the (absent) bridge WITHOUT throwing: the reject
//    path degrades into the strip's error message.
tabRows[0].fire("click");
strip.children[1].fire("click");

// 5. WITH a fake bridge mimicking the Python signatures (the js_api
//    methods take a REQUIRED positional tab_id and would raise
//    TypeError on an empty arg list): a click on tab t2 must forward
//    the id to desktop_activate_tab, the × of t1 to desktop_close_tab,
//    and the resolved states re-render the strip.
setTimeout(function () {
  var calls = [];
  var twoTabs = [
    { id: "t1", title: "alpha", project: "/tmp/alpha", active: false },
    { id: "t2", title: "beta", project: "/tmp/beta", active: true },
  ];
  var onlyT2 = [twoTabs[1]];
  global.window.pywebview = { api: {
    desktop_activate_tab: function (tabId) {
      if (arguments.length < 1) {
        return Promise.reject(new TypeError("missing 1 required positional argument: 'tab_id'"));
      }
      calls.push({ m: "desktop_activate_tab", args: Array.prototype.slice.call(arguments) });
      return Promise.resolve({ ok: true, state: { supported: true, active: "t2", titlebar: "custom", tabs: twoTabs } });
    },
    desktop_close_tab: function (tabId) {
      if (arguments.length < 1) {
        return Promise.reject(new TypeError("missing 1 required positional argument: 'tab_id'"));
      }
      calls.push({ m: "desktop_close_tab", args: Array.prototype.slice.call(arguments) });
      return Promise.resolve({ ok: true, state: { supported: true, active: "t2", titlebar: "custom", tabs: onlyT2 } });
    },
  } };
  tabs.apply({
    supported: true,
    active: "t1",
    titlebar: "custom",
    tabs: [
      { id: "t1", title: "alpha", project: "/tmp/alpha", active: true },
      { id: "t2", title: "beta", project: "/tmp/beta", active: false },
    ],
  });
  var strip2 = app.children[0];
  strip2.children[0].children[1].fire("click"); // switch to t2
  setTimeout(function () {
    var rows2 = strip2.children[0].children; // re-rendered from the resolved state
    report.activeAfterSwitch = rows2.findIndex(function (r) {
      return r.classList.contains("active");
    });
    rows2[0].children[1].fire("click"); // close t1 via its ×
    setTimeout(function () {
      report.msgAfterClicks = strip.children[2].textContent;
      report.bridgeCalls = calls;
      report.tabsAfterClose = strip2.children[0].children.length;
      // The shell's push says the strip is gone (no tabs anymore): the
      // service row returns to #hdr in its original order.
      global.window.__drcodeDesktop.onTabs({ supported: false });
      report.connHostAfterRelease = connHost();
      report.stripGoneAfterRelease = app.children.indexOf(strip) < 0;
      report.hdrOrderAfterRelease = hdr.children.map(function (c) { return c.id; });
      report.hdrUnretired = document.body._cls.indexOf("drc-strip-live") < 0;
      console.log(JSON.stringify(report));
    }, 20);
  }, 20);
}, 30);
"""


@pytest.mark.skipif(NODE is None, reason="node not available")
def test_tabs_js_node_harness(tmp_path: Path) -> None:
    """The REAL tabs.js over a DOM shim: the strip renders from the
    shell's desktop_state payload (active marking, close buttons, the
    drag filler, the custom-titlebar classes), the push channel
    re-renders, and actions against an absent bridge degrade into the
    strip's message instead of throwing."""
    harness = tmp_path / "tabs_harness.js"
    harness.write_text(TABS_NODE_HARNESS, encoding="utf-8")
    assert NODE is not None
    proc = subprocess.run(
        [NODE, str(harness), str(WEBUI_DIR / "tabs.js")],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    report = json.loads(proc.stdout)
    assert report["afterUnsupported"] == 0
    # Browser mode: the live indicator was NOT adopted — it stays in
    # #hdr, exactly where the static markup has it.
    assert report["connHostBrowser"] == "hdr"
    assert report["stripFirst"] is True
    assert "drc-tabs" in report["stripClass"]
    assert "drc-tb-custom" in report["stripClass"]
    assert "drc-tb-custom" in report["bodyClass"]
    assert report["tabCount"] == 2
    assert report["activeIdx"] == 0
    assert report["titles"] == ["alpha", "beta"]
    assert report["hasClose"] is True
    assert report["hasPlus"] is True
    assert report["hasDragFiller"] is True
    # With the strip present the header's service row is ADOPTED onto
    # the strip's row: the live pill opens the trailing group (gear,
    # deps toggle) at the strip's right end — the same nodes app.js
    # keeps updating, not clones. The transient notes sit before the
    # drag filler; the emptied #hdr row is retired via the body class.
    assert report["connHostStrip"] == "drc-tabs"
    assert report["stripTailIds"] == ["conn", "settings-open", "deps-toggle"]
    assert report["notesBeforeDrag"] is True
    assert report["hdrRetired"] is True
    assert report["connSameNode"] is True
    # The push removed the dead tab.
    assert report["afterPushTabs"] == 1
    # Bridge-less clicks: degrade, never throw.
    assert "could not" in report["msgAfterClicks"]
    # With a bridge, the click actions FORWARD the tab id (the Python
    # js_api methods take it as a required positional argument) and the
    # resolved states re-render the strip.
    assert report["bridgeCalls"] == [
        {"m": "desktop_activate_tab", "args": ["t2"]},
        {"m": "desktop_close_tab", "args": ["t1"]},
    ]
    assert report["activeAfterSwitch"] == 1
    assert report["tabsAfterClose"] == 1
    # The strip torn down by the push: the service row is released
    # back to #hdr in its original order so nothing disappears with
    # the strip's row.
    assert report["stripGoneAfterRelease"] is True
    assert report["connHostAfterRelease"] == "hdr"
    assert report["hdrOrderAfterRelease"] == [
        "taskline",
        "model-status",
        "conn",
        "settings-open",
        "deps-toggle",
    ]
    assert report["hdrUnretired"] is True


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
    # The panel must live INSIDE #main-col (its absolute-positioning
    # containing block), not as a direct child of #app (which would
    # cover the whole window: header, sidebar and statusbar) — the same
    # in-main overlay contract as #task-create-panel.
    main_col_start = body.index('id="main-col"')
    main_col_end = body.index('id="statusbar"')
    panel_start = body.index('id="merge-panel"')
    panel_end = body.index('id="merge-hunks"')
    assert main_col_start < panel_start < panel_end < main_col_end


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
// Faithful-to-the-DOM snapshot of an Element.children read: the real
// browser returns a live HTMLCollection — indexable and carrying
// .length, but with NO array methods (forEach/map/… belong to NodeList
// and arrays). app.js must not call array methods on it; this shape
// keeps the harness from masking that class of bug.
function kidSnapshot(kids) {
  const list = { length: kids.length };
  kids.forEach((c, i) => { list[i] = c; });
  return list;
}
class El {  constructor(tag) {
    this.tagName = tag.toUpperCase();
    this._kids = [];
    this.parentNode = null;
    this._cls = "";
    this._text = "";
    this._attrs = {};
    this._listeners = {};
  }
  setAttribute(n, v) { this._attrs[n] = String(v); }
  getAttribute(n) { return n in this._attrs ? this._attrs[n] : null; }
  get children() { return kidSnapshot(this._kids); }
  getElementsByClassName(cls) {
    // HTMLCollection-shaped (no array methods), like the real thing
    return kidSnapshot(
      this._kids.filter((c) => (" " + c._cls + " ").indexOf(" " + cls + " ") >= 0)
    );
  }
  get className() { return this._cls; }
  set className(v) { this._cls = String(v); }
  get textContent() { return this._text; }
  set textContent(v) { this._text = String(v); }
  focus() { activeEl = this; }
  appendChild(c) {
    if (c.parentNode) { c.parentNode.removeChild(c); }
    c.parentNode = this;
    this._kids.push(c);
    return c;
  }
  removeChild(c) {
    const i = this._kids.indexOf(c);
    if (i >= 0) { this._kids.splice(i, 1); }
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

// A static sidebar category head (the served markup's chevron + title
// spans — renderGoals / renderPrinciples sync the chevron text).
function makeHead(title) {
  const h = new El("div");
  h.className = "side-sec-head cat-head";
  const ch = new El("span");
  ch.className = "cat-chevron";
  ch.textContent = "▾";
  const t = new El("span");
  t.className = "cat-title";
  t.textContent = title;
  h.appendChild(ch);
  h.appendChild(t);
  return h;
}

const els = {
  app: new El("div"),
  timeline: new El("main"),
  conn: new El("span"),
  "model-status": new El("span"),
  taskline: new El("span"),
  toasts: new El("div"),
  tasks: new El("div"),
  // the sidebar's read-only «Goals» section (the goal display tree)
  goals: new El("ul"),
  // the «Goals» section shell + head (renderGoals syncs the
  // collapsed class and the head chevron) and the «Principles»
  // section (the read-only registry listing). The heads carry the
  // chevron + title spans of the served markup (index.html); the
  // principles section starts .empty like the page, the GOALS one
  // never hides (renderGoals / renderPrinciples recompute the class
  // from the data).
  "goals-section": Object.assign(new El("section"), { _cls: "" }),
  "goals-head": makeHead("Goals"),
  "principles-section": Object.assign(new El("section"), { _cls: "empty" }),
  "principles-head": makeHead("Principles"),
  principles: new El("ul"),
  "task-input-row": new El("form"),
  "task-deps": new El("div"),
  "task-deps-list": Object.assign(new El("ul"), { hidden: true }),
  // the dep button (the goal-button styling) + the #dep-picker modal it
  // opens (the goal-picker pattern: backdrop/head/close/select/actions)
  "th-dep-add-btn": new El("button"),
  "dep-picker": Object.assign(new El("div"), { hidden: true }),
  "dep-picker-title": new El("span"),
  "dep-picker-close": new El("button"),
  "dep-picker-backdrop": new El("div"),
  "dep-picker-select": Object.assign(new El("select"), { value: "" }),
  "dep-picker-cancel": new El("button"),
  "dep-picker-save": new El("button"),
  // the task-condition editor (the header's Edit dialog, the TUI
  // Ctrl+E analog): the dep-picker chrome + the seeded textarea
  "task-edit": new El("button"),
  "task-edit-modal": Object.assign(new El("div"), { hidden: true }),
  "task-edit-title": new El("span"),
  "task-edit-close": new El("button"),
  "task-edit-backdrop": new El("div"),
  "task-edit-text": Object.assign(new El("textarea"), { value: "" }),
  "task-edit-cancel": new El("button"),
  "task-edit-save": new El("button"),
  // the principles window (the sidebar's «→ all principles…» modal):
  // the shared modal chrome + the registry list + the editor block
  // (the settings tab's editor mirror — one shared draft)
  "principles-modal": Object.assign(new El("div"), { hidden: true }),
  "principles-backdrop": new El("div"),
  "principles-modal-close": new El("button"),
  "principles-modal-list": new El("ul"),
  "prin-modal-editor": Object.assign(new El("div"), { hidden: true }),
  "prin-modal-title": new El("span"),
  "prin-modal-body": new El("textarea"),
  "prin-modal-status": Object.assign(new El("select"), { value: "proposed" }),
  "prin-modal-save": new El("button"),
  "prin-modal-cancel": new El("button"),
  // the goals window (the sidebar's Goals section modal): the shared
  // modal chrome + the create form + the registry tree + the editor
  // block (the removed goals tab's mirror — one shared draft)
  "goals-modal": Object.assign(new El("div"), { hidden: true }),
  "goals-backdrop": new El("div"),
  "goals-modal-close": new El("button"),
  "goals-modal-list": new El("ul"),
  "task-done": new El("button"),
  "task-delete": new El("button"),
  // the header strip's action toolbar (the context-dependent ops that
  // replaced the per-row buttons + the bottom ops panel; the done /
  // retype ids are the ones the strip carries now)
  "task-toolbar": Object.assign(new El("span"), { hidden: true }),
  "tb-hold": new El("button"),
  "tb-merge": new El("button"),
  "tb-stop": new El("button"),
  "tb-nudge": new El("button"),
  "tb-cancel": new El("button"),
  "task-retype-kind": Object.assign(new El("select"), { value: "feature" }),
  "task-retype": new El("button"),
  // the create + input forms and their fields (wireForms submit handlers)
  "task-form": new El("form"),
  "task-text": new El("textarea"),
  "task-title": Object.assign(new El("input"), { value: "" }),
  "task-kind": Object.assign(new El("select"), { value: "feature" }),
  // the create-on-hold toggle (the TUI Ctrl+H parity): a checkbox — no
  // value semantics, only .checked
  "task-create-hold": Object.assign(new El("input"), { checked: false }),
  "task-input-form": new El("div"),
  "task-input-text": Object.assign(new El("input"), { value: "" }),
  // the staged-image attach surface (the TUI chips parity): the chips
  // strips under both editors + the attach buttons and hidden file
  // inputs (the pickers are never driven in the harness — staging goes
  // through the exported stageAttachment)
  "task-create-attach-btn": new El("button"),
  "task-create-attach-file": Object.assign(new El("input"), { value: "" }),
  "task-create-chips": new El("div"),
  "task-input-attach-btn": new El("button"),
  "task-input-attach-file": Object.assign(new El("input"), { value: "" }),
  "task-input-chips": Object.assign(new El("div"), { hidden: true }),
  // the pending clarification's answer block (everything inside renders
  // fresh per renderClarify)
  "clarify-panel": Object.assign(new El("div"), { hidden: true }),
  // the confirm-dialog layer (index.html skeleton; the static `hidden`
  // attribute starts it closed, exactly like the served page)
  "confirm-layer": Object.assign(new El("div"), { hidden: true }),
  "confirm-text": new El("p"),
  "confirm-ok": Object.assign(new El("button"), { textContent: "confirm" }),
  "confirm-cancel": Object.assign(new El("button"), { textContent: "cancel" }),
  // the todo panel (the selected task's read-only checklist)
  "todo-panel": Object.assign(new El("div"), { hidden: true }),
  "todo-title": new El("span"),
  "todo-list": new El("ul"),
  // the create-task panel (the MAIN area overlay over the timeline):
  // the sidebar entry button, the panel + its head/close
  "task-new-open": new El("button"),
  "task-create-panel": Object.assign(new El("div"), { hidden: true }),
  "task-create-title": new El("span"),
  "task-create-close": new El("button"),
  // the create panel's dependency picker (the client-side pre-submit
  // selection; rides the POST /tasks payload as depends_on)
  "task-create-deps": new El("div"),
  "task-create-deps-list": new El("ul"),
  "task-create-dep-add": Object.assign(new El("select"), { value: "" }),
  "task-create-dep-add-btn": new El("button"),
  // the create panel's goal binding (the TUI Ctrl+L parity — the
  // pre-submit goal binding; rides the POST /tasks payload as goal_id)
  "task-create-goal": new El("div"),
  "task-create-goal-select": Object.assign(new El("select"), { value: "" }),
  // the task-search dialog (the magnifier button's modal over the
  // task list): the shell + close/backdrop, the results list, and the
  // filter controls the dialog hosts (the old inline filter ids)
  "task-search-open": new El("button"),
  "task-search-modal": Object.assign(new El("div"), { hidden: true }),
  "task-search-title": new El("span"),
  "task-search-close": new El("button"),
  "task-search-backdrop": new El("div"),
  "task-search-results": new El("ul"),
  "task-filter-text": Object.assign(new El("input"), { value: "" }),
  "task-filter-status": Object.assign(new El("select"), { value: "" }),
  // the status bar (the bottom row of setting indicators; the chips +
  // separators are rendered fresh by the adapter, so the footer starts
  // empty, exactly like the served page)
  statusbar: new El("footer"),
  "task-filter-kind": Object.assign(new El("select"), { value: "" }),
  // the task-header strip (the selected task's summary chips; the
  // strip + every chip start hidden, like the served page)
  "task-header": Object.assign(new El("div"), { hidden: true }),
  "th-kind": new El("span"),
  "th-id": new El("span"),
  "th-title": new El("span"),
  "th-created": Object.assign(new El("span"), { hidden: true }),
  "th-status": new El("span"),
  "th-timer": Object.assign(new El("span"), { hidden: true }),
  "th-ctx": new El("button"),
  "th-goal-row": new El("span"),
  "th-goal-dot": Object.assign(new El("span"), { hidden: true }),
  "th-goal": new El("span"),
  "th-goal-btn": new El("button"),
  "th-branch": Object.assign(new El("span"), { hidden: true }),
  "th-rounds": Object.assign(new El("span"), { hidden: true }),
  "th-cost": Object.assign(new El("span"), { hidden: true }),
  // the context modal (one modal, one tab per agent) + its head/backdrop
  "ctx-modal": Object.assign(new El("div"), { hidden: true }),
  "ctx-modal-title": new El("span"),
  "ctx-modal-close": new El("button"),
  "ctx-backdrop": new El("div"),
  "ctx-tabs": new El("div"),
  "ctx-body": new El("div"),
  // the statistics modal (the header's chart button; the TUI Ctrl+G
  // dialog): the shell + the tab strip + the body (the active tab's
  // tables + SVG sparklines rebuild inside it per render)
  "stats-open": new El("button"),
  "stats-modal": Object.assign(new El("div"), { hidden: true }),
  "stats-modal-title": new El("span"),
  "stats-modal-close": new El("button"),
  "stats-backdrop": new El("div"),
  "stats-tabs": new El("div"),
  "stats-body": new El("div"),
  // the goal picker (the header's assign/change-goal dialog)
  "goal-picker": Object.assign(new El("div"), { hidden: true }),
  "goal-picker-title": new El("span"),
  "goal-picker-close": new El("button"),
  "goal-picker-backdrop": new El("div"),
  "goal-picker-select": Object.assign(new El("select"), { value: "" }),
  "goal-picker-cancel": new El("button"),
  "goal-picker-save": new El("button"),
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
  // the live progress panel (the merge_progress WS frames' view) and
  // the check-details viewer (one check's raw output)
  "merge-progress": Object.assign(new El("div"), { hidden: true }),
  "merge-check-details": Object.assign(new El("div"), { hidden: true }),
  "merge-check-details-title": new El("span"),
  "merge-check-details-output": new El("pre"),
  "merge-check-details-close": new El("button"),
  // the unmerged-branches list (the Ctrl+M sweep's ≥2-candidates face)
  "merge-candidates": Object.assign(new El("div"), { hidden: true }),
  "merge-candidates-title": new El("span"),
  "merge-candidates-close": new El("button"),
  "merge-candidates-list": new El("ul"),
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
  // the settings screen (S4): the panel, the header entry button, the
  // TWELVE sidebar-group buttons + panes, the static fields per pane,
  // the providers model filter, the dynamic containers and the goal
  // editor (the principles registry renders into the standalone
  // window's list, not a settings group)
  "settings-panel": Object.assign(new El("div"), { hidden: true }),
  "settings-backdrop": new El("div"),
  "settings-title": new El("span"),
  "settings-open": new El("button"),
  // the header's deps-column toggle (the session-scoped hide of
  // #task-deps; the click handler flips state.depsHidden)
  "deps-toggle": new El("button"),
  "settings-close": new El("button"),
  "tab-tasks": new El("button"),
  "tab-git": new El("button"),
  "tab-limits": new El("button"),
  "tab-subagents": new El("button"),
  "tab-context": new El("button"),
  "tab-skills": new El("button"),
  "tab-github": new El("button"),
  "tab-notify": new El("button"),
  "tab-voice": new El("button"),
  "tab-models-roles": new El("button"),
  "tab-providers": new El("button"),
  "tab-chains": new El("button"),
  "settings-tab-tasks": Object.assign(new El("form"), { hidden: true }),
  "settings-tab-git": Object.assign(new El("form"), { hidden: true }),
  "settings-tab-limits": Object.assign(new El("form"), { hidden: true }),
  "settings-tab-subagents": Object.assign(new El("form"), { hidden: true }),
  "settings-tab-context": Object.assign(new El("form"), { hidden: true }),
  "settings-tab-skills": Object.assign(new El("form"), { hidden: true }),
  "settings-tab-github": Object.assign(new El("form"), { hidden: true }),
  "settings-tab-notify": Object.assign(new El("form"), { hidden: true }),
  "settings-tab-voice": Object.assign(new El("form"), { hidden: true }),
  "settings-tab-models-roles": Object.assign(new El("form"), { hidden: true }),
  "settings-tab-providers": Object.assign(new El("form"), { hidden: true }),
  "settings-tab-chains": Object.assign(new El("form"), { hidden: true }),
  "set-completed_retention": Object.assign(new El("select"), { value: "" }),
  "set-verification": Object.assign(new El("select"), { value: "" }),
  "set-gp-tester": Object.assign(new El("select"), { value: "" }),
  "set-gp-research": Object.assign(new El("select"), { value: "" }),
  "set-task_isolation": Object.assign(new El("input"), { checked: false }),
  "set-agent_creates_drafts": Object.assign(new El("input"), { checked: false }),
  "set-generate_task_titles": Object.assign(new El("input"), { checked: false }),
  "set-max_dev_rounds": Object.assign(new El("input"), { value: "" }),
  "set-parallel_tasks": Object.assign(new El("input"), { value: "" }),
  "set-esc_abort": Object.assign(new El("select"), { value: "" }),
  // the environment cluster (the TUI Project-environment parity)
  "set-isolation_start_branch": Object.assign(new El("input"), { value: "" }),
  "set-parallel_testers": Object.assign(new El("select"), { value: "" }),
  "set-worktree_removal": Object.assign(new El("select"), { value: "" }),
  "set-worktree_snapshot": Object.assign(new El("select"), { value: "" }),
  "set-keep_awake": Object.assign(new El("input"), { checked: false }),
  "set-mcp_enabled": Object.assign(new El("input"), { checked: false }),
  "set-hard_sandbox": Object.assign(new El("input"), { checked: false }),
  "set-principles_mode": Object.assign(new El("select"), { value: "" }),
  "settings-save": new El("button"),
  "settings-apply": new El("button"),
  "set-subagents_coder": Object.assign(new El("input"), { value: "" }),
  "set-subagents_researcher": Object.assign(new El("input"), { value: "" }),
  "set-web_fetch_mode": Object.assign(new El("select"), { value: "" }),
  "set-web_fetch_allow_hosts": Object.assign(new El("input"), { value: "" }),
  "set-web_fetch_block_hosts": Object.assign(new El("input"), { value: "" }),
  "set-code_index_mode": Object.assign(new El("input"), { checked: false }),
  // the runtime cluster (the TUI Agent-runtime parity)
  "set-local_network_allow": Object.assign(new El("input"), { value: "" }),
  "set-eviction_hint": Object.assign(new El("input"), { checked: false }),
  "set-auto_context_unloading": Object.assign(new El("input"), { checked: false }),
  "set-todo_tail": Object.assign(new El("input"), { checked: false }),
  "set-background_compaction": Object.assign(new El("input"), { checked: false }),
  "set-thinking_keep_recent_turns": Object.assign(new El("input"), { value: "" }),
  "set-compaction_resume_min_tokens": Object.assign(new El("input"), { value: "" }),
  "set-stall_nudge": Object.assign(new El("select"), { value: "" }),
  "set-tool_batch_limit": Object.assign(new El("select"), { value: "" }),
  "set-task_sizer": Object.assign(new El("input"), { checked: false }),
  "set-redact_secrets_on_completion": Object.assign(new El("input"), { checked: false }),
  "settings-skills": new El("ul"),
  // the skills editor's .set-block wrapper (the served markup's parent
  // of #settings-skills — renderSkills toggles the block's dirty class
  // through parentNode)
  "settings-skills-block": Object.assign(new El("div"),
    { className: "set-row set-block" }),
  "settings-skill-role": Object.assign(new El("select"), { value: "coder" }),
  "settings-skill-name": Object.assign(new El("input"), { value: "" }),
  "settings-skill-add": new El("button"),
  "set-github_enabled": Object.assign(new El("input"), { checked: false }),
  "set-github_token": Object.assign(new El("input"), { value: "" }),
  "set-github_repo": Object.assign(new El("input"), { value: "" }),
  "set-github_sync_interval": Object.assign(new El("select"), { value: "" }),
  "set-notifications_enabled": Object.assign(new El("input"), { checked: false }),
  "set-ntfy_topic": Object.assign(new El("input"), { value: "" }),
  // the providers group's model filter (the case-insensitive substring
  // over the model ids — the TUI #mc-model-filter parity; view state,
  // never saved)
  "settings-prov-filter": Object.assign(new El("input"), { value: "" }),
  // the voice section (the TUI voice-dialog parity, the github/notify
  // tab's block): the audio-API fields + the four announcement toggles
  // + the language select + the check button and its status line
  "set-voice_api_url": Object.assign(new El("input"), { value: "" }),
  "set-voice_api_key": Object.assign(new El("input"), { value: "" }),
  "set-voice_asr_model": Object.assign(new El("input"), { value: "" }),
  "set-voice_tts_model": Object.assign(new El("input"), { value: "" }),
  "set-voice_tts_voice": Object.assign(new El("input"), { value: "" }),
  "set-voice_tts_completed": Object.assign(new El("input"), { checked: false }),
  "set-voice_tts_tester_failed": Object.assign(new El("input"), { checked: false }),
  "set-voice_tts_queue_empty": Object.assign(new El("input"), { checked: false }),
  "set-voice_tts_clarification": Object.assign(new El("input"), { checked: false }),
  "set-voice_language": Object.assign(new El("select"), { value: "" }),
  "settings-voice-check": new El("button"),
  "settings-voice-status": new El("div"),
  "settings-model-roles": new El("ul"),
  "settings-role-maps": new El("ul"),
  "set-split_giant_prompt": Object.assign(new El("input"), { checked: false }),
  // the provider catalog + chains sections (the models tab's
  // user-level blocks): the static containers, the add row and the
  // status line (the provider rows themselves render dynamically —
  // found over DYNAMIC_ROOTS below)
  "settings-providers": new El("ul"),
  "settings-chains": new El("ul"),
  "settings-prov-name": Object.assign(new El("input"), { value: "" }),
  "settings-prov-add": new El("button"),
  "settings-prov-status": new El("div"),
  "goal-new-title": Object.assign(new El("input"), { value: "" }),
  "goal-new-type": Object.assign(new El("select"), { value: "idea" }),
  "goal-new-parent": Object.assign(new El("select"), { value: "" }),
  "goal-new-desc": Object.assign(new El("input"), { value: "" }),
  "goal-new-notes": Object.assign(new El("textarea"), { value: "" }),
  "goal-create-btn": new El("button"),
  "goal-editor": Object.assign(new El("div"), { hidden: true }),
  "goal-edit-title": new El("span"),
  "goal-edit-desc": Object.assign(new El("textarea"), { value: "" }),
  "goal-edit-notes": Object.assign(new El("textarea"), { value: "" }),
  "goal-edit-parent": Object.assign(new El("select"), { value: "" }),
  "goal-reparent": new El("button"),
  "goal-move-up": new El("button"),
  "goal-move-down": new El("button"),
  "goal-done": new El("button"),
  "goal-archive": new El("button"),
  // the editor's «new task» exit (the TUI GoalScreen R/T parity — the
  // create panel opens with the edited goal preset; wired in app.js
  // through the wireSettings hook seam)
  "goal-task-btn": new El("button"),
  "goal-save": new El("button"),
  "goal-edit-cancel": new El("button"),
};

const docListeners = {};
global.document = {
  get activeElement() { return activeEl; },
  getElementById: (id) => els[id] || null,
  createElement: (tag) => new El(tag),
  // the SVG namespace (the statistics modal's sparklines); the shim has
  // no namespaces — an element under either factory behaves alike.
  createElementNS: (ns, tag) => new El(tag),
  addEventListener: (type, fn) => {
    (docListeners[type] = docListeners[type] || []).push(fn);
  },
};

// The skills block wraps its list (the served markup's structure —
// the block is the dirty-highlight row of the skills editor).
els["settings-skills-block"].appendChild(els["settings-skills"]);

// The merge screen's static action buttons (their disabled state is
// carried in the className — the dump reports it per id).
const MERGE_ACTION_IDS = [
  "merge-prepare", "merge-resolver", "merge-checks",
  "merge-commit", "merge-abort", "merge-ff",
];

// The settings screen's TWELVE sidebar-group ids + the static field
// ids the dump reports.
const SETTINGS_TABS = [
  "tasks", "git", "limits", "subagents", "context", "skills",
  "github", "notify", "voice", "models-roles", "providers", "chains",
];
// The removed tabs: the dump reports whether their elements are gone
// from the DOM entirely (the removal tasks' regression probe —
// principles first, then goals).
const SETTINGS_REMOVED_IDS = [
  "tab-principles", "settings-tab-principles", "settings-principles",
  "prin-editor", "prin-edit-body", "prin-edit-status", "prin-save",
  "prin-edit-cancel",
  "tab-goals", "settings-tab-goals", "settings-goals",
  // the header's refresh button (removed — openSettings reloads
  // /settings, /settings/models and /goals on every open anyway)
  "settings-refresh",
];
const SETTINGS_FIELD_IDS = [
  "set-completed_retention", "set-verification", "set-gp-tester",
  "set-gp-research", "set-task_isolation", "set-agent_creates_drafts",
  "set-generate_task_titles", "set-max_dev_rounds", "set-parallel_tasks",
  "set-esc_abort", "set-subagents_coder", "set-subagents_researcher",
  "set-web_fetch_mode", "set-web_fetch_allow_hosts",
  "set-web_fetch_block_hosts", "set-code_index_mode",
  "set-github_enabled", "set-github_token", "set-github_repo",
  "set-github_sync_interval", "set-notifications_enabled", "set-ntfy_topic",
  // the voice section (the TUI voice-dialog parity)
  "set-voice_api_url", "set-voice_api_key", "set-voice_asr_model",
  "set-voice_tts_model", "set-voice_tts_voice", "set-voice_tts_completed",
  "set-voice_tts_tester_failed", "set-voice_tts_queue_empty",
  "set-voice_tts_clarification", "set-voice_language",
  // the environment cluster (the TUI Project-environment parity)
  "set-isolation_start_branch", "set-parallel_testers",
  "set-worktree_removal", "set-worktree_snapshot", "set-keep_awake",
  "set-mcp_enabled", "set-hard_sandbox", "set-principles_mode",
  // the runtime cluster (the TUI Agent-runtime parity)
  "set-local_network_allow", "set-eviction_hint",
  "set-auto_context_unloading", "set-todo_tail", "set-background_compaction",
  "set-thinking_keep_recent_turns", "set-compaction_resume_min_tokens",
  "set-stall_nudge", "set-tool_batch_limit", "set-task_sizer",
  "set-redact_secrets_on_completion",
];

const app = require(process.argv[2]);
const spec = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
const calls = [];

// Dynamic-element lookup: the settings screen renders its model-slot /
// role-map inputs fresh on every render — they carry .id stamps and are
// found over the dynamic containers (the static ones live in `els`).
const DYNAMIC_ROOTS = [
  "settings-model-roles", "settings-role-maps",
  "settings-providers", "settings-chains",
  "settings-skills", "goals-modal-list",
  // the clarify block's per-question free-text lines (dynamic inputs
  // with the clarify-line-<i> id stamps)
  "clarify-panel",
];
function findById(id) {
  if (els[id]) { return els[id]; }
  let found = null;
  for (const root of DYNAMIC_ROOTS) {
    (function walk(n) {
      if (found) { return; }
      if (n.id === id) { found = n; return; }
      Array.from(n.children).forEach(walk);
    })(els[root]);
    if (found) { return found; }
  }
  return null;
}

// The body runs inside an async IIFE (NOT top-level await: that would
// make Node ≥22 detect this file as ESM and break the CJS require of
// app.js, which is CommonJS by construction — module.exports).
(async () => {
const st = app.createState(app.browserDom());
// Render counters: the search dialog's keystrokes must re-render only
// the dialog (renderTaskSearch), never the sidebar (renderTasks) — a
// full sidebar rebuild per keystroke makes it flash and drop its scroll
// in a real browser. The wrappers are swapped in once, right after the
// state exists; the renderers are looked up on st.dom at call time.
const renders = { tasks: 0, taskSearch: 0 };
// The per-keydown dispatch log (the preventDefault probe lives in the
// key step driver below).
const keylog = [];
{
  const t = st.dom.renderTasks, s = st.dom.renderTaskSearch;
  st.dom.renderTasks = (x) => { renders.tasks += 1; return t(x); };
  st.dom.renderTaskSearch = (x) => { renders.taskSearch += 1; return s(x); };
}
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
// panel (selection, summary merge, the settings screen's client-side
// state) take (state, …).
const STATE_OPS = {
  selectTask: true, mergeTask: true,
  setSettingsTab: true, addSkill: true, removeSkill: true,
  startGoalEdit: true, cancelGoalEdit: true,
  startPrincipleEdit: true, cancelPrincipleEdit: true,
  closeSettings: true, openCreate: true, closeCreate: true,
  openTaskSearch: true, closePrinciplesModal: true,
  closeGoalsModal: true,
  // the statistics modal (pure state ops; open/period take rest)
  closeStatsModal: true, setStatsTab: true,
  // the provider catalog + chains editors (pure state ops)
  addProvider: true, removeProvider: true,
  addProviderModel: true, removeProviderModel: true,
  addChainRef: true, removeChainRef: true,
};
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
    // op — and the common footer's saveAll chain awaits SEVERAL
    // requests in sequence (per-tab PATCH, then the models PUT), so
    // flush the microtask chain a fixed handful of turns before the
    // next step (a fully settled click is the old single-turn behavior
    // plus no-ops).
    els[step.click].fire("click");
    for (let i = 0; i < 8; i++) { await tick(); }
  } else if (step.set !== undefined) {
    // Set a field's value AND fire the events the field listens to —
    // the settings drafts update through the same "input"/"change"
    // listeners a real browser's typing produces (the merge editor
    // reads .value directly, so the extra events are a no-op there).
    // The settings screen renders dynamic inputs (model slots, role
    // maps) that are NOT in `els` — those are found by their .id over
    // the dynamic containers.
    const target = findById(step.set.id);
    if (!target) { throw new Error("no element for set: " + step.set.id); }
    target.value = step.set.value;
    target.fire("input");
    target.fire("change");
    await tick();
  } else if (step.check !== undefined) {
    // A checkbox interaction: set .checked and fire the change/input
    // pair (a checkbox has no value semantics in the shim).
    const target = findById(step.check.id);
    if (!target) { throw new Error("no element for check: " + step.check.id); }
    target.checked = step.check.on;
    target.fire("input");
    target.fire("change");
    await tick();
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
  } else if (step.stage !== undefined) {
    // A staged-image interaction: app.stageAttachment validates + stages
    // (the same entry shape a picker / drop / paste produces; a preset
    // data_base64 skips the harness-less FileReader).
    const s = step.stage;
    app.stageAttachment(st, s.bucket, s.entry);
    await tick();
  } else if (step.stageRemove !== undefined) {
    // A chip-click removal (the same walk the delegated handler does):
    // removeStagedAttachment on the named bucket/index.
    const r = step.stageRemove;
    app.removeStagedAttachment(st, r.bucket, r.idx);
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
      Array.from(node.children).forEach(walk);
    })(els.tasks);
    if (found) { els.tasks.fire("click", { target: found }); }
    await tick();
  } else if (step.clickIn !== undefined) {
    // A click on a per-row op button inside ANY wired container (the
    // merge screen's file rows / hunk choice buttons): the same
    // walk-up-the-.action dispatch, rooted at the named element.
    // `match` (optional) narrows the target to the node whose action
    // ALSO carries these fields — two same-op buttons that differ in
    // their op payload (the clarify block's per-question options).
    const ci = step.clickIn;
    let found = null;
    (function walk(node) {
      if (found) { return; }
      if (node.action && node.action.op === ci.op &&
          Object.keys(ci.match || {}).every((k) => node.action[k] === ci.match[k])) {
        found = node; return;
      }
      Array.from(node.children).forEach(walk);
    })(els[ci.id]);
    if (found) { els[ci.id].fire("click", { target: found }); }
    await tick();
  } else if (step.clickBlock !== undefined) {
    // A click on a timeline block's head (the collapse toggle): find
    // the article whose class carries the named kind token and fire on
    // its .block-head (the click listener sits there).
    let target = null;
    (function walk(node) {
      if (target) { return; }
      if (node.tagName === "ARTICLE" &&
          (" " + node.className + " ").indexOf(" " + step.clickBlock + " ") >= 0) {
        target = Array.from(node.children).find((c) => c.className === "block-head") || null;
        return;
      }
      Array.from(node.children).forEach(walk);
    })(els.timeline);
    if (target) { target.fire("click"); }
    await tick();
  } else if (step.key !== undefined) {
    // The event stub records whether any listener preventDefaulted (the
    // silence contract: Escape / the Cmd+N-F-S shortcuts must swallow
    // the key so WebKit never plays the unhandled-key beep).
    let prevented = false;
    (docListeners.keydown || []).forEach((fn) =>
      fn({
        key: step.key,
        shiftKey: !!step.shift,
        metaKey: !!step.meta,
        ctrlKey: !!step.ctrl,
        preventDefault() { prevented = true; },
      })
    );
    keylog.push({
      key: step.key,
      meta: !!step.meta,
      ctrl: !!step.ctrl,
      shift: !!step.shift,
      prevented,
    });
    await tick();
  }
}

// A direct seed of the timeline's transcript base (bypasses the REST
// fetch): lets a spec render ARBITRARY feed entries — entry roles the
// extractActivity mirror cannot produce yet — straight through
// renderTimeline (the forward-compat contract of the renderer).
if (spec.finalTranscript) {
  st.viewTask = spec.viewTask || st.viewTask || "t1";
  st.transcript = spec.finalTranscript;
  st.dom.renderTimeline(st);
}

function dump(el) {
  return {
    tag: el.tagName,
    id: el.id || null,
    class: el.className,
    text: el.textContent,
    action: el.action || null,
    value: el.value === undefined ? null : el.value,
    attrs: Object.keys(el._attrs || {}).length ? Object.assign({}, el._attrs) : null,
    children: Array.from(el.children).map(dump),
  };
}
process.stdout.write(JSON.stringify({
  timeline: dump(els.timeline),
  tasks: dump(els.tasks),
  goals: dump(els.goals),
  principles: dump(els.principles),
  sideSections: {
    // the shells renderGoals / renderPrinciples stamp (.empty /
    // .collapsed) and the two static heads (chevron sync included)
    goals: els["goals-section"].className,
    goalsHead: dump(els["goals-head"]),
    principles: els["principles-section"].className,
    principlesHead: dump(els["principles-head"]),
  },
  statusbar: {
    // the real DOM derives a parent's textContent from the children;
    // the shim stores it per node, so the full line is reconstructed
    // from the rendered chips + separators.
    text: dump(els.statusbar).children.map((c) => c.text).join(""),
    chips: dump(els.statusbar).children,
  },
  conn: { text: els.conn.textContent, class: els.conn.className },
  modelStatus: {
    text: els["model-status"].textContent,
    class: els["model-status"].className,
  },
  taskline: els.taskline.textContent,
  inputRowClass: els["task-input-row"].className,
  depsVisible: els["task-deps"].className,
  // the chip list hides itself while the task has no dependencies
  // (renderDeps owns the [hidden] flag)
  depsListHidden: els["task-deps-list"].hidden,
  deps: dump(els["task-deps-list"]),
  createDeps: dump(els["task-create-deps-list"]),
  attach: {
    createChips: dump(els["task-create-chips"]),
    inputChips: dump(els["task-input-chips"]),
    inputHidden: els["task-input-chips"].hidden === true,
    createStaged: st.createStaged.map((e) => ({
      kind: e.kind,
      name: e.name,
      media_type: e.media_type,
      path: e.path || null,
      size: e.size === undefined ? null : e.size,
      b64: e.data_base64 || null,
    })),
    chatStaged: st.chatStaged.map((e) => ({
      kind: e.kind,
      name: e.name,
      media_type: e.media_type,
      path: e.path || null,
      size: e.size === undefined ? null : e.size,
      b64: e.data_base64 || null,
    })),
  },
  createDepAddOptions: dump(els["task-create-dep-add"]).children,
  createGoal: {
    options: dump(els["task-create-goal-select"]).children.map((o) => o.value),
    selected: els["task-create-goal-select"].value,
  },
  todos: {
    visible: !els["todo-panel"].hidden,
    title: els["todo-title"].textContent,
    list: dump(els["todo-list"]),
  },
  clarify: {
    visible: !els["clarify-panel"].hidden,
    panel: dump(els["clarify-panel"]),
  },
  create: {
    visible: !els["task-create-panel"].hidden,
    title: els["task-create-title"].textContent,
    newBtnClass: els["task-new-open"].className,
    holdChecked: els["task-create-hold"].checked === true,
    // the kind select's live value (the «new task from goal» flow
    // presets it to research — the POST body asserts the ride-through)
    kind: els["task-kind"].value,
    // the condition box (the «no stub text pre-filled» assertion of the
    // goal-preset flow reads it empty; undefined → null, JSON drops it)
    text: els["task-text"].value === undefined ? null : els["task-text"].value,
  },
  header: {
    visible: !els["task-header"].hidden,
    kind: els["th-kind"].textContent,
    kindClass: els["th-kind"].className,
    id: els["th-id"].textContent,
    title: els["th-title"].textContent,
    created: { text: els["th-created"].textContent, hidden: els["th-created"].hidden },
    status: els["th-status"].textContent,
    statusClass: els["th-status"].className,
    timer: { text: els["th-timer"].textContent, hidden: els["th-timer"].hidden },
    ctx: els["th-ctx"].textContent,
    goal: els["th-goal"].textContent,
    goalDot: { hidden: els["th-goal-dot"].hidden },
    branch: { text: els["th-branch"].textContent, hidden: els["th-branch"].hidden },
    rounds: { text: els["th-rounds"].textContent, hidden: els["th-rounds"].hidden },
    cost: { text: els["th-cost"].textContent, hidden: els["th-cost"].hidden },
  },
  toolbar: {
    hold: {
      hidden: els["tb-hold"].hidden,
      label: els["tb-hold"].textContent,
      action: els["tb-hold"].action || null,
    },
    merge: { hidden: els["tb-merge"].hidden, action: els["tb-merge"].action || null },
    stop: { hidden: els["tb-stop"].hidden, action: els["tb-stop"].action || null },
    nudge: { hidden: els["tb-nudge"].hidden, action: els["tb-nudge"].action || null },
    cancel: { hidden: els["tb-cancel"].hidden, action: els["tb-cancel"].action || null },
    done: { hidden: els["task-done"].hidden, action: els["task-done"].action || null },
    delete: { hidden: els["task-delete"].hidden, action: els["task-delete"].action || null },
    retype: {
      hidden: els["task-retype"].hidden,
      kindHidden: els["task-retype-kind"].hidden,
      kind: els["task-retype-kind"].value,
      action: els["task-retype"].action || null,
    },
    edit: { hidden: els["task-edit"].hidden, action: els["task-edit"].action || null },
  },
  ctxModal: {
    visible: !els["ctx-modal"].hidden,
    title: els["ctx-modal-title"].textContent,
    tabs: dump(els["ctx-tabs"]),
    body: dump(els["ctx-body"]),
  },
  statsModal: {
    // the statistics modal (the header's chart button): visibility,
    // the tab strip, the body (the active tab's tables + sparklines)
    // and the reducer's slice (the period the toggle drives)
    visible: !els["stats-modal"].hidden,
    title: els["stats-modal-title"].textContent,
    tabs: dump(els["stats-tabs"]),
    body: dump(els["stats-body"]),
    slice: st.statsModal || null,
  },
  goalPicker: {
    visible: !els["goal-picker"].hidden,
    options: dump(els["goal-picker-select"]).children.map((o) => o.value),
    selected: els["goal-picker-select"].value,
  },
  depPicker: {
    visible: !els["dep-picker"].hidden,
    options: dump(els["dep-picker-select"]).children.map((o) => o.value),
    selected: els["dep-picker-select"].value,
  },
  editModal: {
    visible: !els["task-edit-modal"].hidden,
    text: els["task-edit-text"].value,
  },
  taskSearch: {
    visible: !els["task-search-modal"].hidden,
    text: els["task-filter-text"].value,
    status: els["task-filter-status"] ? els["task-filter-status"].value : "",
    kind: els["task-filter-kind"].value,
    results: dump(els["task-search-results"]),
  },
  prinModal: {
    // the standalone principles window: the visibility flag, the
    // registry list (the editable rows) and the editor block (the
    // settings tab's editor mirror — one shared draft)
    visible: !els["principles-modal"].hidden,
    list: dump(els["principles-modal-list"]),
    editor: {
      visible: !els["prin-modal-editor"].hidden,
      title: els["prin-modal-title"].textContent,
      body: els["prin-modal-body"].value,
      status: els["prin-modal-status"].value,
    },
  },
  goalsModal: {
    // the standalone goals window: the visibility flag + the registry
    // tree (the create form / the editor live in the `settings` dump
    // below — the same shared draft as before)
    visible: !els["goals-modal"].hidden,
    list: dump(els["goals-modal-list"]),
  },
  confirm: {
    visible: !els["confirm-layer"].hidden,
    text: els["confirm-text"].textContent,
  },
  // where the focus sits (the confirm-dialog focus discipline); `ref`
  // names the els-registry key the focused element lives under (the
  // focus assertions of the keyboard shortcuts read it).
  active: activeEl
    ? {
        tag: activeEl.tagName,
        class: activeEl.className,
        text: activeEl.textContent,
        action: activeEl.action || null,
        ref: Object.keys(els).find((k) => els[k] === activeEl) || null,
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
    progress: {
      visible: !els["merge-progress"].hidden,
      lines: dump(els["merge-progress"]).children.map((c) => ({
        class: c.class,
        text: c.text,
      })),
    },
    checks: dump(els["merge-checks-result"]),
    checkDetails: {
      visible: !els["merge-check-details"].hidden,
      title: els["merge-check-details-title"].textContent,
      output: els["merge-check-details-output"].textContent,
    },
    candidates: {
      visible: !els["merge-candidates"].hidden,
      title: els["merge-candidates-title"].textContent,
      list: dump(els["merge-candidates-list"]),
    },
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
  settings: {
    visible: !els["settings-panel"].hidden,
    title: els["settings-title"].textContent,
    tabs: SETTINGS_TABS.reduce((acc, t) => {
      acc[t] = {
        btn: els["tab-" + t].className,
        paneVisible: !els["settings-tab-" + t].hidden,
      };
      return acc;
    }, {}),
    fields: SETTINGS_FIELD_IDS.reduce((acc, id) => {
      acc[id] = {
        value: els[id].value === undefined ? null : els[id].value,
        checked: !!els[id].checked,
        // the dirty-field highlight rides the className
        class: els[id].className,
      };
      return acc;
    }, {}),
    splitClass: els["set-split_giant_prompt"].className,
    skills: dump(els["settings-skills"]),
    skillsBlockClass: els["settings-skills"].parentNode
      ? els["settings-skills"].parentNode.className
      : null,
    skillAdd: {
      role: els["settings-skill-role"].value,
      name: els["settings-skill-name"].value,
    },
    modelRoles: dump(els["settings-model-roles"]),
    roleMaps: dump(els["settings-role-maps"]),
    providers: dump(els["settings-providers"]),
    chains: dump(els["settings-chains"]),
    provFilter: els["settings-prov-filter"].value,
    provStatus: els["settings-prov-status"].textContent,
    voiceStatus: els["settings-voice-status"].textContent,
    split: !!els["set-split_giant_prompt"].checked,
    goals: dump(els["goals-modal-list"]),
    goalCreate: {
      title: els["goal-new-title"].value,
      type: els["goal-new-type"].value,
      parent: els["goal-new-parent"].value,
      desc: els["goal-new-desc"].value,
      notes: els["goal-new-notes"].value,
      parentOptions: dump(els["goal-new-parent"]).children.map((o) => o.value),
    },
    goalEditor: {
      visible: !els["goal-editor"].hidden,
      title: els["goal-edit-title"].textContent,
      desc: els["goal-edit-desc"].value,
      notes: els["goal-edit-notes"].value,
      parent: els["goal-edit-parent"].value,
      parentOptions: dump(els["goal-edit-parent"]).children.map((o) => o.value),
      // the done/undone toggle's mirror label (flips with the seed
      // goal's status, the row button's parity)
      doneLabel: els["goal-done"].textContent,
    },
    // the removed principles tab's elements are gone from the DOM
    // entirely (the removal regression probe)
    removedTabGone: SETTINGS_REMOVED_IDS.every((id) => !els[id]),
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
    todosTask: st.todosTask || null,
    todos: st.todos || [],
    clarifyTask: st.clarifyTask || null,
    clarify: st.clarify || null,
    clarifyPicks: st.clarifyPicks || {},
    clarifyMulti: st.clarifyMulti || {},
    createDeps: st.createDeps || [],
    createGoalId: st.createGoalId || "",
    goals: st.goals || [],
    principles: st.principles || [],
    catsCollapsed: st.catsCollapsed || {},
    viewTask: st.viewTask || null,
    transcript: st.transcript || [],
    settings: st.settings || null,
  },
  calls: calls,
  renders: renders,
  // per-keydown dispatch log (in sequence order): which key fired and
  // whether a listener preventDefaulted it (the beep-silence probe).
  keylog: keylog,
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
    final_transcript: list[dict[str, Any]] | None = None,
    view_task: str | None = None,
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
                # The direct transcript-base seed (the harness renders it
                # through renderTimeline after the sequence; `viewTask`
                # seeds the viewed task when no selection ran).
                "finalTranscript": final_transcript,
                "viewTask": view_task,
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
    """The rendered task rows, flattened across the collapsible STATUS
    CATEGORIES (`#tasks` holds one .side-cat section per non-empty
    status, each section a header + a .cat-list ul): the walk collects
    the .task rows (plus the .tasks-empty filter empty-state) in
    category then row order."""
    out: list[dict[str, Any]] = []

    def walk(node: dict[str, Any]) -> None:
        cls = (node.get("class") or "").split()
        if "task" in cls or "tasks-empty" in cls:
            out.append(node)
        for c in node.get("children", []):
            walk(c)

    walk(dom["tasks"])
    return out


def line_of(row: dict[str, Any]) -> dict[str, Any]:
    """Line 1 of a task row: the .task-line wrapper holding the kind
    letter, the #id, the status chip and the badges (the title is the
    row's second line, outside the wrapper)."""
    return row["children"][0]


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


def task_header_payload(
    task_id: str, title: str = "A task", status: str = "queued", **over: Any
) -> dict[str, Any]:
    """A §5 `GET /tasks/{id}/header` payload (the toolbar tests' canned
    route body — the strip's chips plus the toolbar's visibility inputs:
    `hold` / `cancelled` markers and the `branch` mergedness signal)."""
    payload: dict[str, Any] = {
        "task": task_id,
        "title": title,
        "kind": "feature",
        "status": status,
        "verification": None,
        "created_at": None,
        "status_changed_at": None,
        "cost_usd": 0,
        "model_request_count": 0,
        "rounds": {"tester": 0, "resolver": 0, "fix": 0},
        "goal": None,
        "branch": None,
        "hold": status == "hold",
        "cancelled": False,
        "review_pending": False,
        "context": None,
    }
    payload.update(over)
    return payload


def search_hit_payload(
    task_id: str, title: str = "A task", status: str = "queued", **over: Any
) -> dict[str, Any]:
    """A `GET /tasks/search` hit (the server/web.py `_hit_payload`
    shape) as the search-dialog tests' canned route body."""
    payload: dict[str, Any] = {
        "id": task_id,
        "title": title,
        "status": status,
        "kind": "feature",
        "verification": None,
        "unfinished": False,
        "hook_merge_failed": False,
        "unmerged": False,
        "last_error": "",
        "date": "2025-06-03",
        "first_prompt": "",
        "snippet": "",
        "score": 1,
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
    assert article["class"] == (
        "block reasoning begun finished thinking collapsible collapsed"
    )
    head, body = article["children"]
    assert head["class"] == "block-head"
    title, preview, time = head["children"]
    assert title["class"] == "block-title"
    assert title["text"] == "reasoning"
    assert preview["class"] == "block-preview"
    assert preview["text"] == "thinking"
    assert time["class"] == "block-time"
    assert time["text"] == "2026-12-16T10:00:00+00:00"
    assert body["class"] == "block-text"
    assert body["text"] == "thinking"


@requires_node
async def test_open_thinking_block_does_not_render_preview(tmp_path: Path) -> None:
    """The open/collapsed preview contract of a collapsible block: a
    COLLAPSED block carries the one-line preview in its head; an OPEN
    block renders the full text in its body and the preview node must
    be EMPTY (the head row stays visible in both states, so a filled
    preview shows the same content twice — the earlier CSS-only fix
    missed because its selector assumed a direct .block child, while
    the span lives inside .block-head). Toggling back restores the
    preview."""
    frames = [
        frame("view_reset", task="t1", epoch=2),
        frame(
            "block_new",
            task="t1",
            epoch=2,
            block="b7",
            kind="reasoning",
            at="2026-12-16T10:00:00+00:00",
        ),
        frame("block_append", task="t1", epoch=2, block="b7", text="thinking"),
        frame("block_finish", task="t1", epoch=2, block="b7"),
    ]

    def preview_of(article: dict[str, Any]) -> dict[str, Any]:
        head = article["children"][0]
        assert head["class"] == "block-head"
        return head["children"][1]

    # One click opens the block: the class flips to .open, the preview
    # empties, the body keeps the full text.
    dom = run_webui(
        tmp_path,
        sequence=[{"frame": f} for f in frames] + [{"clickBlock": "reasoning"}],
    )
    (article,) = blocks_of(dom)
    assert "open" in article["class"].split()
    preview = preview_of(article)
    assert preview["class"] == "block-preview"
    assert preview["text"] == ""
    assert article["children"][1]["text"] == "thinking"

    # A second click collapses again: the preview is refilled.
    dom = run_webui(
        tmp_path,
        sequence=[{"frame": f} for f in frames]
        + [{"clickBlock": "reasoning"}, {"clickBlock": "reasoning"}],
    )
    (article,) = blocks_of(dom)
    assert "collapsed" in article["class"].split()
    assert preview_of(article)["text"] == "thinking"


def test_style_css_open_block_hides_preview() -> None:
    """The stylesheet backstop for the open-block preview: the hiding
    rule must match the ACTUAL DOM shape — the preview span lives
    inside .block-head, so a DESCENDANT selector is required (the
    earlier `.block.open > .block-preview` direct-child form never
    matched and the preview stayed visible in open blocks)."""
    css = (WEBUI_DIR / "style.css").read_text(encoding="utf-8")
    rules = css_rules(css, ".block.open .block-preview")
    assert rules, "no .block.open preview-hiding rule"
    assert all("display: none" in r for r in rules)
    # the never-matching direct-child form must not come back
    assert not css_rules(css, ".block.open > .block-preview")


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
    assert article["class"] == "block tool_call collapsible collapsed"
    title, preview = article["children"][0]["children"]
    assert title["text"] == "tool call"
    assert preview["text"] == "run_bash(ls -la)"
    assert article["children"][1]["text"] == "run_bash(ls -la)"
    assert dom["state"]["blocks"][0]["text"] == "run_bash(ls -la)"


@requires_node
async def test_collapsible_blocks_toggle_and_survive_live_updates(
    tmp_path: Path,
) -> None:
    # Thinking / tool-call blocks start collapsed (head only); a head
    # click expands the block, another click collapses it back; a live
    # append (block_new/begin/append/... reuse the same handle) keeps
    # the toggle and refreshes the collapsed preview.
    frames = [
        frame("block_new", task="t1", epoch=1, block="b1", kind="reasoning"),
        frame("block_append", task="t1", epoch=1, block="b1", text="let me look"),
        frame(
            "block_new",
            task="t1",
            epoch=1,
            block="b2",
            kind="tool_call",
            text="run_bash(pytest -q)",
        ),
    ]
    dom = run_webui(
        tmp_path,
        sequence=[*[{"frame": f} for f in frames], {"clickBlock": "reasoning"}],
    )
    reasoning, tool = blocks_of(dom)
    assert reasoning["class"] == "block reasoning collapsible open"
    # the OTHER block keeps its own collapsed state
    assert tool["class"] == "block tool_call collapsible collapsed"

    # a live append does not reset the toggle; while OPEN the preview
    # stays EMPTY (the full text lives in the body — the head row is
    # visible in both states, a filled preview would show it twice)
    dom = run_webui(
        tmp_path,
        sequence=[
            *[{"frame": f} for f in frames],
            {"clickBlock": "reasoning"},
            {
                "frame": frame(
                    "block_append", task="t1", epoch=1, block="b1", text=" more"
                )
            },
        ],
    )
    reasoning, tool = blocks_of(dom)
    assert reasoning["class"] == "block reasoning collapsible open"
    assert tool["class"] == "block tool_call collapsible collapsed"
    preview = reasoning["children"][0]["children"][1]
    assert preview["text"] == ""
    assert reasoning["children"][1]["text"] == "let me look more"

    # while COLLAPSED the preview follows the streamed text
    dom = run_webui(
        tmp_path,
        sequence=[
            *[{"frame": f} for f in frames],
            {
                "frame": frame(
                    "block_append", task="t1", epoch=1, block="b1", text=" more"
                )
            },
        ],
    )
    reasoning, tool = blocks_of(dom)
    assert reasoning["class"] == "block reasoning collapsible collapsed"
    preview = reasoning["children"][0]["children"][1]
    assert preview["text"] == "let me look more"

    # a second click collapses the block back
    dom = run_webui(
        tmp_path,
        sequence=[
            *[{"frame": f} for f in frames],
            {"clickBlock": "reasoning"},
            {"clickBlock": "reasoning"},
        ],
    )
    (reasoning, tool) = blocks_of(dom)
    assert reasoning["class"] == "block reasoning collapsible collapsed"
    assert tool["class"] == "block tool_call collapsible collapsed"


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
    # plain text: no head strip, the body is the only child
    assert first["children"][0]["class"] == "block-text"
    assert first["children"][0]["text"] == "the answer is 42"
    assert second["class"] == "block tool_call collapsible collapsed"
    assert second["children"][1]["text"] == "run_bash(pytest)"
    assert [b["id"] for b in dom["state"]["blocks"]] == ["b1", "b2"]
    assert dom["state"]["blocks"][0]["finished"] is True
    assert dom["state"]["blocks"][1]["finished"] is False


@requires_node
async def test_assistant_block_renders_as_plain_text(tmp_path: Path) -> None:
    # Assistant timeline blocks are plain text: no .block-head child at
    # all (the label row serves nothing on a non-collapsible block, and
    # the timestamp chip goes with the head) — the article carries
    # exactly one .block-text child, in the live stream...
    dom = run_webui(
        tmp_path,
        [
            frame("view_reset", task="t1", epoch=1),
            frame(
                "block_new",
                task="t1",
                epoch=1,
                block="b1",
                kind="assistant",
                at="2026-12-16T10:00:00+00:00",
            ),
            frame("block_begin", task="t1", epoch=1, block="b1"),
            frame("block_append", task="t1", epoch=1, block="b1", text="hello"),
            frame("block_finish", task="t1", epoch=1, block="b1"),
        ],
    )
    (article,) = blocks_of(dom)
    assert article["class"] == "block assistant begun finished"
    assert [c["class"] for c in article["children"]] == ["block-text"]
    assert article["children"][0]["text"] == "hello"

    # ...in the rendered history (transcript entries of role assistant)...
    dom = run_webui(
        tmp_path,
        routes=[
            route("GET", r"^/tasks/t1$", json_=task_detail_payload("t1", [])),
            route(
                "GET",
                r"^/tasks/t1/messages$",
                json_=transcript_payload("t1", serialized_transcript()),
            ),
        ],
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"wait": 0},
        ],
    )
    blocks = timeline_blocks(dom)
    assert [c["class"] for c in blocks[2]["children"]] == ["block-text"]

    # ...and in the empty-history placeholder (kind "assistant" too):
    # headless, but the message itself stays readable.
    dom = run_webui(
        tmp_path,
        routes=[
            route("GET", r"^/tasks/t1/messages$", json_={"task": "t1", "messages": []})
        ],
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"wait": 0},
        ],
    )
    (empty,) = timeline_blocks(dom)
    assert [c["class"] for c in empty["children"]] == ["block-text"]
    assert empty["children"][0]["text"] == "(no recorded history)"


@requires_node
async def test_user_block_head_timestamp_and_starter_title(
    tmp_path: Path,
) -> None:
    # User timeline blocks keep their frame (the .block class stays, so
    # the panel background/border survive) and their head row — minus
    # the "USER" label (dropped in 74383cc): the timestamp chip ALWAYS,
    # in the live stream...
    dom = run_webui(
        tmp_path,
        [
            frame("view_reset", task="t1", epoch=1),
            frame(
                "block_new",
                task="t1",
                epoch=1,
                block="b1",
                kind="user",
                at="2026-12-16T10:00:00+00:00",
            ),
            frame("block_begin", task="t1", epoch=1, block="b1"),
            frame("block_append", task="t1", epoch=1, block="b1", text="hello"),
            frame("block_finish", task="t1", epoch=1, block="b1"),
        ],
    )
    (article,) = blocks_of(dom)
    assert article["class"] == "block user begun finished"
    (head,) = [c for c in article["children"] if c["class"] == "block-head"]
    # a later user block: no title text, the clock chip only (live
    # blocks carry the raw ISO stamp — the same the other kinds show)
    assert [c["class"] for c in head["children"]] == ["block-time"]
    assert head["children"][0]["text"] == "2026-12-16T10:00:00+00:00"
    (text,) = [c for c in article["children"] if c["class"] == "block-text"]
    assert text["text"] == "hello"

    # ...and in the rendered history: the FIRST user block of the feed
    # (the task's starter message) additionally carries the task title
    # in its head — here the task list is not loaded, so the title
    # degrades to the timestamp-only head.
    dom = run_webui(
        tmp_path,
        routes=[
            route("GET", r"^/tasks/t1$", json_=task_detail_payload("t1", [])),
            route(
                "GET",
                r"^/tasks/t1/messages$",
                json_=transcript_payload("t1", serialized_transcript()),
            ),
        ],
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"wait": 0},
        ],
    )
    (user, *_rest) = timeline_blocks(dom)
    assert user["class"] == "block user begun finished"
    (uhead,) = [c for c in user["children"] if c["class"] == "block-head"]
    assert [c["class"] for c in uhead["children"]] == ["block-time"]
    assert uhead["children"][0]["text"] == "10:00"
    (utext,) = [c for c in user["children"] if c["class"] == "block-text"]
    assert utext["text"] == "fix the bug"


@requires_node
async def test_starter_user_block_head_carries_task_title(
    tmp_path: Path,
) -> None:
    # The feed's FIRST user block (the task's starter message) heads
    # with the task title in the small .block-head font + the clock
    # chip; the word "User" stays dropped.
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks$",
                json_={
                    "tasks": [
                        task_summary_payload("t1", title="Fix the login bug"),
                    ]
                },
            ),
            route("GET", r"^/tasks/t1$", json_=task_detail_payload("t1", [])),
            route(
                "GET",
                r"^/tasks/t1/messages$",
                json_=transcript_payload("t1", serialized_transcript()),
            ),
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "wireForms"}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"wait": 0},
        ],
    )
    (user, _reasoning, *_rest) = timeline_blocks(dom)
    assert user["class"] == "block user begun finished"
    head = user["children"][0]
    assert head["class"] == "block-head"
    title, stamp = head["children"]
    assert title["class"] == "block-title"
    assert title["text"] == "Fix the login bug"
    assert stamp["class"] == "block-time"
    assert stamp["text"] == "10:00"
    assert user["children"][1]["class"] == "block-text"
    assert user["children"][1]["text"] == "fix the bug"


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
    assert article["children"][0]["text"] == "new run"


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
    # Two-line row: line 1 = kind letter + #id + status, line 2 = title.
    (line,) = [c for c in first["children"] if c["class"] == "task-line"]
    assert line["children"][0]["text"] == "B"  # kind bug
    assert line["children"][1]["text"] == "#t1"
    assert line["children"][2]["text"] == "queued"
    (title,) = [c for c in first["children"] if c["class"] == "task-title"]
    assert title["text"] == "Fix it"
    assert second["class"] == "task status-queued"
    # Every row carries the select op stamp — and NO op buttons: the
    # context-dependent actions live in the header strip's #task-toolbar
    # (the row ends with the status chip / badge).
    assert first["action"] == {"op": "select", "task": "t1"}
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
    (line,) = [c for c in row["children"] if c["class"] == "task-line"]
    assert line["children"][2]["text"] == "active"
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
    (line,) = [c for c in row["children"] if c["class"] == "task-line"]
    assert line["children"][2]["text"] == "hold"


@requires_node
async def test_task_row_prefixes_id_with_colored_kind_letter(
    tmp_path: Path,
) -> None:
    # The sidebar row opens with the colored kind letter ahead of the
    # #id: R/F/B — the TUI search-dialog palette (bug red, research
    # yellow, feature and anything else green via .task-kind default).
    dom = run_webui(
        tmp_path,
        frames=[
            frame("task_created", task="t1", title="Bug", kind="bug", origin="rest"),
            frame(
                "task_created", task="t2", title="Feat", kind="feature", origin="rest"
            ),
            frame(
                "task_created", task="t3", title="Res", kind="research", origin="rest"
            ),
        ],
    )
    bug, feature, research = rows_of(dom)
    for row, letter, kind in (
        (bug, "B", "bug"),
        (feature, "F", "feature"),
        (research, "R", "research"),
    ):
        letter_el = row["children"][0]["children"][0]
        assert letter_el["class"] == "task-kind kind-" + kind
        assert letter_el["text"] == letter
        assert row["children"][0]["children"][1]["text"] == "#" + row["action"]["task"]


@requires_node
async def test_task_row_status_chip_right_aligns_on_id_line(
    tmp_path: Path,
) -> None:
    # The row is TWO lines: line 1 = kind letter + #id + status chip
    # (+ badges), pinned to the right edge by .task-status
    # { margin-left: auto } (the .conn pattern); line 2 = the
    # full-width title. The DOM shim cannot compute flex layout, so the
    # geometry is asserted as: the line wrapper + title among the row's
    # children + a textual scan of the shipped stylesheet.
    # A COMPLETED row (mergeTask — a task_created frame's summary is
    # always born queued): no move pair on the id line.
    dom = run_webui(
        tmp_path,
        ops=[
            {
                "op": "mergeTask",
                "args": [
                    task_summary_payload(
                        "t1", title="Bug", kind="bug", status="completed"
                    )
                ],
            },
        ],
    )
    (row,) = rows_of(dom)
    classes = [c["class"] for c in row["children"]]
    # Line 1 wrapper first, full-width title second — and NO ops
    # toolbar anywhere in the row.
    assert classes[0] == "task-line"
    assert classes[1] == "task-title"
    assert not [c for c in classes if c == "task-ops"], "rows carry no ops"
    line_classes = [c["class"] for c in row["children"][0]["children"]]
    assert line_classes == ["task-kind kind-bug", "task-id", "task-status"]
    css = (WEBUI_DIR / "style.css").read_text(encoding="utf-8")
    status_rules = css_rules(css, ".task-status")
    assert status_rules, "no .task-status rule"
    # `css_rules` also sweeps the descendant color overrides
    # (.task.status-active .task-status …), so ANY base rule carrying
    # the auto margin is the contract here.
    assert any("margin-left: auto" in r for r in status_rules)
    # The row toolbar's stylesheet block is gone with the buttons.
    assert not css_rules(css, ".task-ops")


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
    (line,) = [c for c in row["children"] if c["class"] == "task-line"]
    (badge,) = [c for c in line["children"] if c["class"] == "badge"]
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
    (line,) = [c for c in row["children"] if c["class"] == "task-line"]
    assert line["children"][3]["text"] == "2 queued"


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
    assert line_of(held)["children"][0]["text"] == "F"  # kind feature (default)
    assert line_of(held)["children"][1]["text"] == "#t2"
    (title,) = [c for c in held["children"] if c["class"] == "task-title"]
    assert title["text"] == "Research stream"
    assert "status-hold" in held["class"] and "hold" in held["class"].split()
    assert line_of(active)["children"][2]["text"] == "active"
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
    assert line_of(row)["children"][0]["text"] == "F"
    # the mocked summary's kind is the default feature
    assert line_of(row)["children"][1]["text"] == "#t3"
    (title,) = [c for c in row["children"] if c["class"] == "task-title"]
    assert title["text"] == "Fresh one"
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


# -- staged image attachments (the TUI chips parity) ---------------------------


@requires_node
async def test_stage_attachment_rules_and_chips(tmp_path: Path) -> None:
    """The staging rules mirror the TUI's stage_attachment: unsupported
    types and oversized images are refused with a toast (never staged),
    duplicates are a warning, valid files and project paths stage into
    chips under the editor — a chip click un-stages."""
    dom = run_webui(
        tmp_path,
        sequence=[
            {"op": {"op": "openCreate", "args": []}},
            # an unsupported type is refused
            {
                "stage": {
                    "bucket": "create",
                    "entry": {"kind": "file", "name": "notes.pdf", "size": 10},
                }
            },
            # an oversized image is refused (the 5 MB cap)
            {
                "stage": {
                    "bucket": "create",
                    "entry": {
                        "kind": "file",
                        "name": "big.png",
                        "size": 6 * 1024 * 1024,
                    },
                }
            },
            # a valid file and a project path stage
            {
                "stage": {
                    "bucket": "create",
                    "entry": {
                        "kind": "file",
                        "name": "shot.png",
                        "size": 2048,
                        "data_base64": "aGk=",
                    },
                }
            },
            {
                "stage": {
                    "bucket": "create",
                    "entry": {"kind": "path", "path": "docs/plan.jpg"},
                }
            },
            # the same file again is a warning, not a second chip
            {
                "stage": {
                    "bucket": "create",
                    "entry": {
                        "kind": "file",
                        "name": "shot.png",
                        "size": 2048,
                        "data_base64": "aGk=",
                    },
                }
            },
        ],
    )
    chips = dom["attach"]["createChips"]["children"]
    assert [c["text"] for c in chips] == ["shot.png · 2 KB", "docs/plan.jpg · path"]
    assert chips[0]["action"]["op"] == "attach-remove"
    assert [t["class"] for t in dom["toasts"]] == [
        "toast error",
        "toast error",
        "toast warning",
    ]
    assert [
        {"kind": e["kind"], "name": e["name"], "media_type": e["media_type"]}
        for e in dom["attach"]["createStaged"]
    ] == [
        {"kind": "file", "name": "shot.png", "media_type": "image/png"},
        {"kind": "path", "name": "docs/plan.jpg", "media_type": "image/jpeg"},
    ]

    # The chip click un-stages (the delegated click walk).
    dom = run_webui(
        tmp_path,
        sequence=[
            {"op": {"op": "openCreate", "args": []}},
            {"op": {"op": "wireForms"}},
            {
                "stage": {
                    "bucket": "create",
                    "entry": {
                        "kind": "file",
                        "name": "shot.png",
                        "size": 10,
                        "data_base64": "aGk=",
                    },
                }
            },
            {
                "clickIn": {
                    "id": "task-create-chips",
                    "op": "attach-remove",
                    "match": {"idx": 0},
                }
            },
        ],
    )
    assert dom["attach"]["createStaged"] == []
    assert dom["attach"]["createChips"]["children"] == []


@requires_node
async def test_stage_attachment_six_per_message_cap(tmp_path: Path) -> None:
    dom = run_webui(
        tmp_path,
        sequence=[
            {"op": {"op": "openCreate", "args": []}},
            *[
                {
                    "stage": {
                        "bucket": "create",
                        "entry": {
                            "kind": "file",
                            "name": f"i{n}.png",
                            "size": n + 1,
                            "data_base64": "aGk=",
                        },
                    }
                }
                for n in range(7)
            ],
        ],
    )
    assert len(dom["attach"]["createStaged"]) == 6
    assert dom["toasts"][-1]["class"] == "toast error"


@requires_node
async def test_create_submit_rides_staged_attachments_inline(tmp_path: Path) -> None:
    """The creation form's staged set rides the POST /tasks payload INLINE
    (base64 `attachments` + `attachment_paths`) — the TUI's
    fresh-creation-only first-message contract; the bucket clears on
    success and survives a failure for a retry."""
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "POST",
                r"^/tasks$",
                status=201,
                json_={"task": task_summary_payload("t9", "With images")},
            )
        ],
        sequence=[
            {"op": {"op": "openCreate", "args": []}},
            {
                "stage": {
                    "bucket": "create",
                    "entry": {
                        "kind": "file",
                        "name": "shot.png",
                        "size": 5,
                        "data_base64": "aGk=",
                    },
                }
            },
            {
                "stage": {
                    "bucket": "create",
                    "entry": {"kind": "path", "path": "docs/plan.png"},
                }
            },
            {"set": {"id": "task-text", "value": "do a thing"}},
            {"op": {"op": "wireForms"}},
            {"submit": "task-form"},
        ],
    )
    (call,) = [c for c in dom["calls"] if c["method"] == "POST"]
    assert call["path"] == "/tasks"
    assert call["body"]["text"] == "do a thing"
    assert call["body"]["attachments"] == [
        {"filename": "shot.png", "media_type": "image/png", "data_base64": "aGk="}
    ]
    assert call["body"]["attachment_paths"] == ["docs/plan.png"]
    assert dom["attach"]["createStaged"] == []

    # A failed create (400) keeps the staged set — the panel stays open.
    dom = run_webui(
        tmp_path,
        routes=[route("POST", r"^/tasks$", status=400, json_={"error": "bad kind"})],
        sequence=[
            {"op": {"op": "openCreate", "args": []}},
            {
                "stage": {
                    "bucket": "create",
                    "entry": {
                        "kind": "file",
                        "name": "shot.png",
                        "size": 5,
                        "data_base64": "aGk=",
                    },
                }
            },
            {"set": {"id": "task-text", "value": "do a thing"}},
            {"op": {"op": "wireForms"}},
            {"submit": "task-form"},
        ],
    )
    assert len(dom["attach"]["createStaged"]) == 1


@requires_node
async def test_chat_staged_uploads_then_rides_next_input(tmp_path: Path) -> None:
    """The chat flow: staged images upload through POST /tasks/{id}/attachments
    on send and the returned references ride the POST /tasks/{id}/input body
    (the TUI's save_staged → manager.send order); the bucket clears on
    success and follows the selection (a new selection starts empty)."""
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "POST",
                r"^/tasks/t1/attachments$",
                status=201,
                json_={
                    "attachments": [{"filename": "u1.png", "media_type": "image/png"}]
                },
            ),
            route(
                "POST",
                r"^/tasks/t1/input$",
                status=200,
                json_={"task": task_summary_payload("t1", "Chat task")},
            ),
            route("GET", r"^/tasks/t1$", json_={"todos": []}),
        ],
        sequence=[
            {
                "frame": frame(
                    "task_created",
                    task="t1",
                    title="Chat task",
                    kind="bug",
                    origin="rest",
                )
            },
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {
                "stage": {
                    "bucket": "chat",
                    "entry": {
                        "kind": "file",
                        "name": "clip.png",
                        "size": 5,
                        "data_base64": "aGk=",
                    },
                }
            },
            {"set": {"id": "task-input-text", "value": "look at this"}},
            {"op": {"op": "wireForms"}},
            {"submit": "task-input-form"},
        ],
    )
    calls = dom["calls"]
    upload = next(c for c in calls if c["path"].endswith("/attachments"))
    assert upload["method"] == "POST"
    assert upload["body"] == {
        "files": [
            {"filename": "clip.png", "media_type": "image/png", "data_base64": "aGk="}
        ]
    }
    sent = next(c for c in calls if c["path"].endswith("/input"))
    assert sent["body"]["text"] == "look at this"
    assert sent["body"]["attachments"] == [
        {"filename": "u1.png", "media_type": "image/png"}
    ]
    assert dom["attach"]["chatStaged"] == []

    # The chat bucket follows the selection: staging on t1, then
    # selecting t2 clears it.
    dom = run_webui(
        tmp_path,
        routes=[route("GET", r"^/tasks/t[12]$", json_={"todos": []})],
        sequence=[
            {
                "frame": frame(
                    "task_created",
                    task="t1",
                    title="One",
                    kind="bug",
                    origin="rest",
                )
            },
            {
                "frame": frame(
                    "task_created",
                    task="t2",
                    title="Two",
                    kind="bug",
                    origin="rest",
                )
            },
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {
                "stage": {
                    "bucket": "chat",
                    "entry": {
                        "kind": "file",
                        "name": "clip.png",
                        "size": 5,
                        "data_base64": "aGk=",
                    },
                }
            },
            {"op": {"op": "selectTask", "args": ["t2"]}},
        ],
    )
    assert dom["attach"]["chatStaged"] == []
    assert dom["attach"]["inputHidden"] is True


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
    assert line_of(row)["children"][2]["text"] == "queued"  # re-queued by the input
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
async def test_move_up_down_hit_the_move_endpoint_and_reorder_rows(
    tmp_path: Path,
) -> None:
    """The queued row's ▲/▼ drive POST /tasks/{id}/move?dir=up|down; the
    response's authoritative `queue` order re-lays the queued category
    REVERSED (top = farthest from execution — the TUI sidebar's
    direction; the server array runs index 0 = next to run)."""
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "POST",
                r"^/tasks/t2/move\?dir=up$",
                json_={
                    "task": task_summary_payload("t2"),
                    "queue": ["t1", "t3", "t2"],
                },
            )
        ],
        frames=[
            frame("task_created", task="t1", title="One", origin="rest"),
            frame("task_created", task="t2", title="Two", origin="rest"),
            frame("task_created", task="t3", title="Three", origin="rest"),
        ],
        ops=[{"op": "moveInQueue", "args": ["t2", True]}],
    )
    (call,) = dom["calls"]
    assert call["method"] == "POST"
    assert call["path"] == "/tasks/t2/move?dir=up"
    # Display order: reversed execution order — t2 (moved away from
    # execution) renders at the top of the queue section.
    queued_rows = [
        line_of(r)["children"][1]["text"]
        for r in rows_of(dom)
        if "status-queued" in r["class"].split()
    ]
    assert queued_rows == ["#t2", "#t3", "#t1"]
    (toast,) = dom["toasts"]
    assert toast["class"] == "toast information"
    assert toast["children"][0]["text"] == "queue updated"
    assert toast["children"][1]["text"] == "#t2 moved up"


@requires_node
async def test_move_refusal_toasts_the_reason_and_keeps_order(
    tmp_path: Path,
) -> None:
    """The эталон bug-block guard over the web surface: an impossible
    move is the server's 409 with the TUI toast's reason — surfaced as
    an error toast, the queue order untouched, no silent no-op."""
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "POST",
                r"^/tasks/t1/move\?dir=down$",
                status=409,
                json_={
                    "error": "bug reports always run first — the swap would"
                    " cross the bug block"
                },
            )
        ],
        frames=[
            frame("task_created", task="t1", title="One", kind="bug", origin="rest"),
            frame("task_created", task="t2", title="Two", origin="rest"),
        ],
        ops=[{"op": "moveInQueue", "args": ["t1", False]}],
    )
    (call,) = dom["calls"]
    assert call["path"] == "/tasks/t1/move?dir=down"
    queued_rows = [line_of(r)["children"][1]["text"] for r in rows_of(dom)]
    assert queued_rows == ["#t1", "#t2"]  # unchanged
    (toast,) = dom["toasts"]
    assert toast["class"] == "toast error"
    assert toast["children"][0]["text"] == "move failed"
    assert "bug" in toast["children"][1]["text"]


@requires_node
async def test_queued_rows_carry_move_buttons_and_click_dispatches(
    tmp_path: Path,
) -> None:
    """Only queued rows render the ▲/▼ pair (stamped with the row's
    task id); a click dispatches through the #tasks delegation to the
    move op WITHOUT selecting the row (the button's .action wins the
    walk-up over the row's select)."""
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "POST",
                r"^/tasks/t1/move\?dir=down$",
                json_={
                    "task": task_summary_payload("t1"),
                    "queue": ["t1"],
                },
            )
        ],
        sequence=[
            {"frame": frame("task_created", task="t1", title="One", origin="rest")},
            {"frame": frame("task_created", task="t2", title="Two", origin="rest")},
            {"frame": frame("task_status", task="t2", old="queued", status="active")},
            {"op": {"op": "wireForms"}},
            {"clickIn": {"id": "tasks", "op": "move-down", "match": {"task": "t1"}}},
        ],
    )
    (call,) = dom["calls"]
    assert call["path"] == "/tasks/t1/move?dir=down"
    # The click did NOT fall through to the row's select.
    assert dom["state"]["selected"] is None
    # Only the queued row carries the pair, stamped with its task id.
    rows = rows_of(dom)
    for row in rows:
        buttons = [
            c for c in line_of(row)["children"] if c.get("class") == "task-op row-move"
        ]
        if "status-queued" in row["class"].split():
            assert [b["action"] for b in buttons] == [
                {"op": "move-up", "task": "t1"},
                {"op": "move-down", "task": "t1"},
            ]
        else:
            assert buttons == []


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
    assert line_of(row)["children"][2]["text"] == "testing"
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
    assert line_of(row)["children"][2]["text"] == "queued"  # untouched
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
    # The selected task's dependency editor (living in the task header
    # strip, #th-deps): one chip per current depends_on id (with a
    # remove button stamped with the drop action). The chip LIST is
    # visible ONLY while dependencies exist — with none (or with no
    # task selected) it hides itself, the strip carries just the dep
    # button; the add flow lives in the #dep-picker modal now.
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
    assert dom["depsListHidden"] is False
    (dep_chip,) = dom["deps"]["children"]
    assert dep_chip["class"] == "th-dep-chip"
    label, btn = dep_chip["children"]
    assert label["class"] == "dep-label"
    assert label["text"] == "#t2 Beta"
    assert btn["class"] == "task-op dep-remove"
    assert btn["action"] == {"op": "dep-remove", "task": "t1", "dep": "t2"}

    # A second run with nothing selected: the strip's chip list is
    # HIDDEN (not just empty).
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
    assert dom["depsListHidden"] is True
    assert dom["deps"]["children"] == []

    # A selected task with NO dependencies hides the list too.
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
            )
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
        ],
    )
    assert dom["depsListHidden"] is True
    assert dom["deps"]["children"] == []


@requires_node
async def test_deps_chip_click_removes_the_dependency(tmp_path: Path) -> None:
    # The chip's × button: the delegated click (rooted at the header's
    # #task-deps-list) removes ONE id via the same removeDep op
    # ("dep-remove") — one PATCH with the remaining ids.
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
            {"op": {"op": "wireForms"}},
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"clickIn": {"id": "task-deps-list", "op": "dep-remove"}},
        ],
    )
    patches = [c for c in dom["calls"] if c["method"] == "PATCH"]
    assert [(c["path"], c["body"]["depends_on"]) for c in patches] == [
        ("/tasks/t1", ["t3"])
    ]


@requires_node
async def test_deps_add_button_click_rides_the_patch_path(tmp_path: Path) -> None:
    # The header's dep button opens the #dep-picker modal; picking a
    # candidate and clicking #dep-picker-save takes the SAME addDep
    # path the old inline combobox used — one PATCH with the appended
    # id — and the picker closes on success.
    routes = [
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
            json_={
                "task": task_summary_payload("t1", title="Alpha", depends_on=["t2"])
            },
        ),
    ]
    base = [
        {"op": {"op": "wireForms"}},
        {"op": {"op": "loadTasks"}},
        {"op": {"op": "selectTask", "args": ["t1"]}},
    ]

    # The button opens the modal over the eligible candidates.
    dom = run_webui(
        tmp_path, routes=routes, sequence=base + [{"click": "th-dep-add-btn"}]
    )
    assert dom["depPicker"]["visible"] is True
    assert dom["depPicker"]["options"] == ["t2"]
    assert dom["depPicker"]["selected"] == ""

    # Pick t2 and save: exactly one PATCH with the appended id, the
    # summary merged back, the picker closed.
    dom = run_webui(
        tmp_path,
        routes=routes,
        sequence=base
        + [
            {"click": "th-dep-add-btn"},
            {"set": {"id": "dep-picker-select", "value": "t2"}},
            {"click": "dep-picker-save"},
            {"wait": 0},
        ],
    )
    patches = [c for c in dom["calls"] if c["method"] == "PATCH"]
    assert [(c["path"], c["body"]["depends_on"]) for c in patches] == [
        ("/tasks/t1", ["t2"])
    ]
    assert dom["depPicker"]["visible"] is False


@requires_node
async def test_dep_picker_filters_completed_and_hold_tasks(tmp_path: Path) -> None:
    # The modal's candidate list: the picker task itself, the
    # already-listed dependencies and every COMPLETED, ON-HOLD or
    # CANCELLED task are excluded (a dep on a finished, held or
    # cancelled task would stall the chain); Escape and the empty
    # selection send nothing.
    routes = [
        route(
            "GET",
            r"^/tasks$",
            json_={
                "tasks": [
                    task_summary_payload("t1", title="Alpha", depends_on=["t2"]),
                    task_summary_payload("t2", title="Beta"),
                    task_summary_payload("t3", title="Gamma", status="completed"),
                    task_summary_payload("t4", title="Delta", status="hold"),
                    task_summary_payload("t5", title="Epsilon"),
                    task_summary_payload("t6", title="Zeta", status="active"),
                    task_summary_payload(
                        "t7", title="Eta", status="completed", cancelled=True
                    ),
                ]
            },
        ),
    ]
    base = [
        {"op": {"op": "wireForms"}},
        {"op": {"op": "loadTasks"}},
        {"op": {"op": "selectTask", "args": ["t1"]}},
    ]
    dom = run_webui(
        tmp_path,
        routes=routes,
        sequence=base + [{"click": "th-dep-add-btn"}],
    )
    # Only the eligible candidates: t5 and t6 (self t1, the listed t2,
    # the completed t3, the held t4 and the cancelled t7 are all
    # filtered out).
    assert dom["depPicker"]["visible"] is True
    assert dom["depPicker"]["options"] == ["t5", "t6"]

    # Escape closes the modal without any request.
    dom = run_webui(
        tmp_path,
        routes=routes,
        sequence=base + [{"click": "th-dep-add-btn"}, {"key": "Escape"}],
    )
    assert dom["depPicker"]["visible"] is False
    assert not [c for c in dom["calls"] if c["method"] == "PATCH"]

    # The cancel button is a close like Escape; a save with NOTHING
    # picked (the select starts empty) is a no-op too.
    dom = run_webui(
        tmp_path,
        routes=routes,
        sequence=base
        + [
            {"click": "th-dep-add-btn"},
            {"click": "dep-picker-cancel"},
            {"click": "th-dep-add-btn"},
            {"click": "dep-picker-save"},
            {"wait": 0},
        ],
    )
    assert dom["depPicker"]["visible"] is True
    assert not [c for c in dom["calls"] if c["method"] == "PATCH"]


@requires_node
async def test_deps_toggle_click_hides_and_reveals_the_column(tmp_path: Path) -> None:
    # The header's #deps-toggle: a click adds .hidden to #task-deps
    # (the CSS rule that beats .active), the next click removes it —
    # the SESSION-scoped state.depsHidden flag, nothing persisted.
    routes = [
        route(
            "GET",
            r"^/tasks$",
            json_={"tasks": [task_summary_payload("t1", title="Alpha")]},
        )
    ]
    sequence = [
        {"op": {"op": "wireForms"}},
        {"op": {"op": "loadTasks"}},
        {"op": {"op": "selectTask", "args": ["t1"]}},
    ]

    # Base: the selected task reveals the column…
    dom = run_webui(tmp_path, routes=routes, sequence=sequence)
    assert dom["depsVisible"] == "active"

    # …one click collapses it (…the class rides ALONG .active).
    dom = run_webui(
        tmp_path,
        routes=routes,
        sequence=sequence + [{"click": "deps-toggle"}],
    )
    assert dom["depsVisible"] == "active hidden"

    # …the second click reveals it again.
    dom = run_webui(
        tmp_path,
        routes=routes,
        sequence=sequence + [{"click": "deps-toggle"}, {"click": "deps-toggle"}],
    )
    assert dom["depsVisible"] == "active"

    # A re-render (re-selecting the task) PRESERVES the session choice:
    # renderDeps rebuilds the class from state.depsHidden.
    dom = run_webui(
        tmp_path,
        routes=routes,
        sequence=sequence
        + [
            {"click": "deps-toggle"},
            {"op": {"op": "selectTask", "args": ["t1"]}},
        ],
    )
    assert dom["depsVisible"] == "active hidden"

    # With nothing selected the toggle still works: the column is
    # hidden-only (no .active to beat).
    dom = run_webui(
        tmp_path,
        routes=routes,
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "loadTasks"}},
            {"click": "deps-toggle"},
        ],
    )
    assert dom["depsVisible"] == "hidden"


@requires_node
async def test_add_dep_patches_the_full_depends_on_array(tmp_path: Path) -> None:
    # Adding to a task that ALREADY depends on t2: the PATCH carries the
    # full replacement array ["t2", "t3"] (the endpoint's contract, not
    # a delta), and the returned summary merges back into the panel.
    routes = [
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
    ]
    base = [
        {"op": {"op": "loadTasks"}},
        {"op": {"op": "selectTask", "args": ["t1"]}},
    ]
    dom = run_webui(
        tmp_path,
        routes=routes,
        sequence=base + [{"op": {"op": "addDep", "args": ["t1", "t3"]}}],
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
    dom = run_webui(
        tmp_path,
        routes=routes,
        sequence=base
        + [
            {"op": {"op": "addDep", "args": ["t1", "t3"]}},
            {"op": {"op": "openDepPicker"}},
        ],
    )
    assert dom["depPicker"]["visible"] is True
    assert dom["depPicker"]["options"] == ["t4"]


@requires_node
async def test_remove_dep_patches_the_full_depends_on_array(
    tmp_path: Path,
) -> None:
    # Dropping ONE id of ["t2", "t3"]: the PATCH still carries the full
    # remaining array; the summary merge updates the panel.
    routes = [
        route(
            "GET",
            r"^/tasks$",
            json_={
                "tasks": [
                    task_summary_payload("t1", title="Alpha", depends_on=["t2", "t3"]),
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
    ]
    base = [
        {"op": {"op": "loadTasks"}},
        {"op": {"op": "selectTask", "args": ["t1"]}},
    ]
    dom = run_webui(
        tmp_path,
        routes=routes,
        sequence=base + [{"op": {"op": "removeDep", "args": ["t1", "t2"]}}],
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
    (dep_chip,) = [r for r in dom["deps"]["children"] if r["class"] == "th-dep-chip"]
    assert dep_chip["children"][0]["text"] == "#t3 Gamma"
    # t2 stopped being a dependency — the picker offers it again (the
    # remove is re-applied in this run, the canned GET still lists the
    # old depends_on).
    dom = run_webui(
        tmp_path,
        routes=routes,
        sequence=base
        + [
            {"op": {"op": "removeDep", "args": ["t1", "t2"]}},
            {"op": {"op": "openDepPicker"}},
        ],
    )
    assert dom["depPicker"]["options"] == ["t2"]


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
    # The contract: the toolbar's cancel button (a destructive op -- it
    # aborts the active run on the server) opens the modal confirm and
    # sends NOTHING; no POST /cancel exists before an explicit confirm.
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks$",
                json_={"tasks": [task_summary_payload("t1", title="Alpha")]},
            ),
            route("GET", r"^/tasks/t1$", json_={"todos": []}),
            route("GET", r"^/tasks/t1/messages$", json_={"messages": []}),
            route(
                "POST",
                r"^/tasks/t1/cancel$",
                json_={"task": task_summary_payload("t1", status="completed")},
            ),
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "wireForms"}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"click": "tb-cancel"},
        ],
    )
    assert {c["method"] for c in dom["calls"]} == {"GET"}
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
            route("GET", r"^/tasks/t1$", json_={"todos": []}),
            route("GET", r"^/tasks/t1/messages$", json_={"messages": []}),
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
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"click": "tb-cancel"},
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
            route("GET", r"^/tasks/t1$", json_={"todos": []}),
            route("GET", r"^/tasks/t1/messages$", json_={"messages": []}),
            route(
                "POST",
                r"^/tasks/t1/cancel$",
                json_={"task": task_summary_payload("t1", status="completed")},
            ),
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "wireForms"}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"click": "tb-cancel"},
            {"key": "Enter"},  # not the dismiss key -- dialog stays open
            {"key": "Escape"},
            {"click": "tb-cancel"},  # reopen...
            {"click": "confirm-cancel"},  # ...and dismiss with the button
            {"click": "confirm-ok"},  # late confirm on a closed dialog
        ],
    )
    assert {c["method"] for c in dom["calls"]} == {"GET"}
    assert dom["confirm"]["visible"] is False
    assert dom["state"]["confirm"] is None
    assert dom["toasts"] == []


@requires_node
async def test_delete_button_opens_confirm_without_post(tmp_path: Path) -> None:
    # The toolbar's delete button (the strongest destructive op — the
    # task is removed from the list AND disk) opens the modal confirm
    # and sends NOTHING; no DELETE exists before an explicit confirm.
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks$",
                json_={
                    "tasks": [task_summary_payload("t1", title="Alpha", status="hold")]
                },
            ),
            route("GET", r"^/tasks/t1$", json_={"todos": []}),
            route("GET", r"^/tasks/t1/messages$", json_={"messages": []}),
            route(
                "GET",
                r"^/tasks/t1/header$",
                json_=task_header_payload("t1", status="hold"),
            ),
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "wireForms"}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"click": "task-delete"},
        ],
    )
    assert {c["method"] for c in dom["calls"]} == {"GET"}
    assert dom["confirm"]["visible"] is True
    assert (
        dom["confirm"]["text"]
        == "Delete task #t1 (Alpha)? It is removed from the list and disk"
    )
    assert dom["state"]["confirm"] == {"kind": "delete", "task": "t1"}
    assert dom["toasts"] == []  # nothing happened yet


@requires_node
async def test_delete_confirm_sends_delete_and_drops_the_row(
    tmp_path: Path,
) -> None:
    # Only the dialog's confirm button issues the deferred DELETE; the
    # row is dropped from the sidebar LOCALLY (the manager's removal
    # listener fires the WS task_removed frame in production — the
    # reducer's removal branch merges on top as an idempotent no-op),
    # the selection/view collapse with it and the dialog closes.
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks$",
                json_={
                    "tasks": [task_summary_payload("t1", title="Alpha", status="hold")]
                },
            ),
            route("GET", r"^/tasks/t1$", json_={"todos": []}),
            route("GET", r"^/tasks/t1/messages$", json_={"messages": []}),
            route(
                "GET",
                r"^/tasks/t1/header$",
                json_=task_header_payload("t1", status="hold"),
            ),
            route("DELETE", r"^/tasks/t1$", json_={"deleted": "t1"}),
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "wireForms"}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"click": "task-delete"},
            {"click": "confirm-ok"},
        ],
    )
    deletes = [c for c in dom["calls"] if c["method"] == "DELETE"]
    assert deletes == [{"method": "DELETE", "path": "/tasks/t1", "body": None}]
    assert dom["state"]["tasks"] == []
    assert dom["state"]["selected"] is None
    assert dom["confirm"]["visible"] is False
    (toast,) = dom["toasts"]
    assert toast["children"][0]["text"] == "task deleted"


@requires_node
async def test_delete_confirm_failure_keeps_the_row(tmp_path: Path) -> None:
    # A refused deletion (the server's 409 — e.g. a completed task with
    # an open review that raced the button render) degrades into an
    # error toast; the task STAYS in the panel.
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks$",
                json_={
                    "tasks": [
                        task_summary_payload(
                            "t1",
                            title="Alpha",
                            status="completed",
                            review_pending=True,
                        )
                    ]
                },
            ),
            route("GET", r"^/tasks/t1$", json_={"todos": []}),
            route("GET", r"^/tasks/t1/messages$", json_={"messages": []}),
            route(
                "GET",
                r"^/tasks/t1/header$",
                json_=task_header_payload(
                    "t1",
                    status="completed",
                    review_pending=True,
                ),
            ),
            route(
                "DELETE",
                r"^/tasks/t1$",
                status=409,
                json_={
                    "error": "task #t1 is completed — it still awaits an "
                    "external review verdict (an open PR)"
                },
            ),
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "wireForms"}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"click": "task-delete"},
            {"click": "confirm-ok"},
        ],
    )
    deletes = [c for c in dom["calls"] if c["method"] == "DELETE"]
    assert deletes == [{"method": "DELETE", "path": "/tasks/t1", "body": None}]
    assert [t["id"] for t in dom["state"]["tasks"]] == ["t1"]
    (toast,) = dom["toasts"]
    assert toast["children"][0]["text"] == "delete failed"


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
    # loadTasks's list GET + the todo panel's detail GET + the main
    # timeline's transcript GET (the task-header read is excluded — a
    # viewer fetch beside the point here); NO post yet.
    assert [
        (c["method"], c["path"])
        for c in dom["calls"]
        if not c["path"].endswith("/header")
    ] == [
        ("GET", "/tasks"),
        ("GET", "/tasks/t1"),
        ("GET", "/tasks/t1/messages"),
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
            route("GET", r"^/tasks/t1$", json_={"todos": []}),
            route("GET", r"^/tasks/t1/messages$", json_={"messages": []}),
            route(
                "POST",
                r"^/tasks/t1/hold$",
                json_={"task": task_summary_payload("t1", status="hold", hold=True)},
            ),
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "wireForms"}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"click": "tb-cancel"},  # dialog open...
            {"op": {"op": "setHold", "args": ["t1", True]}},  # ...hold still instant
        ],
    )
    hold_calls = [c for c in dom["calls"] if c["method"] == "POST"]
    assert hold_calls == [
        {"method": "POST", "path": "/tasks/t1/hold", "body": {"on": True}}
    ]
    assert dom["confirm"]["visible"] is True  # untouched pending dialog


# -- the header strip's action toolbar: the visibility matrix -------------------------


def toolbar_scenario(
    tmp_path: Path, status: str, summary_over: dict[str, Any] | None = None
) -> dict[str, Any]:
    """One toolbar-matrix scenario: a single task with the given status,
    selected (loadTasks → wireForms → selectTask), the /header fetch
    canned with the same-shaped payload. Returns the harness dump — the
    toolbar block carries every button's hidden flag / label / action
    stamp."""
    summary = task_summary_payload("t1", title="Alpha", status=status)
    summary.update(summary_over or {})
    return run_webui(
        tmp_path,
        routes=[
            route("GET", r"^/tasks$", json_={"tasks": [summary]}),
            route("GET", r"^/tasks/t1$", json_={"todos": []}),
            route("GET", r"^/tasks/t1/messages$", json_={"messages": []}),
            route(
                "GET",
                r"^/tasks/t1/header$",
                json_=task_header_payload("t1", status=status, **(summary_over or {})),
            ),
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "wireForms"}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            # selectTask is a synchronous state op — the /header fetch it
            # fires must land before the dump (the toolbar's merge
            # visibility reads the payload's branch chip).
            {"wait": 1},
        ],
    )["toolbar"]


def assert_visible(tb: dict[str, Any], *ops: str) -> None:
    for op in (
        "hold",
        "merge",
        "stop",
        "nudge",
        "cancel",
        "done",
        "delete",
        "retype",
        "edit",
    ):
        assert tb[op]["hidden"] == (op not in ops), op
        if op not in ops:
            assert tb[op]["action"] is None, op


@requires_node
async def test_toolbar_matrix_queued_and_testing(tmp_path: Path) -> None:
    # queued: everything but merge and the condition editor applies
    # (hold, cancel, mark done, retype + the kind picker) — a queued
    # task's condition still grows through the input row, so Edit is
    # hidden (the TUI Ctrl+E gate: hold/draft only), and the run
    # controls (stop / nudge) have no run to act on. testing: the run
    # controls appear (the TUI's ESC stop and Ctrl+R nudge) next to
    # cancel / mark done — a testing task can neither be held
    # (set_hold's holdable statuses are queued/clarification) nor
    # re-typed, and the tester owns its completion (mark done is still
    # the user's skip-the-wait exit).
    tb = toolbar_scenario(tmp_path, "queued")
    assert_visible(tb, "hold", "cancel", "done", "retype")
    assert tb["hold"]["label"] == "hold"
    assert tb["retype"]["kindHidden"] is False

    tb = toolbar_scenario(tmp_path, "testing")
    assert_visible(tb, "stop", "nudge", "cancel", "done")
    assert tb["stop"]["action"] == {"op": "tb-stop", "task": "t1"}
    assert tb["nudge"]["action"] == {"op": "tb-nudge", "task": "t1"}

    # active: the same shape as testing — the run controls + the
    # destructive exits, the Edit button (the TUI Ctrl+E analog) never
    # renders for a started task either.
    tb = toolbar_scenario(tmp_path, "active")
    assert_visible(tb, "stop", "nudge", "cancel", "done")


@requires_node
async def test_toolbar_matrix_hold_and_clarification(tmp_path: Path) -> None:
    # A held task shows RESUME (the same button, flipped label — resume
    # returns to queued / awaiting-clarification); an awaiting-
    # clarification task is holdable again (set_hold's second holdable
    # status) but NOT re-typable (the not-started gate refuses a task
    # with a pending question — answer it first).
    tb = toolbar_scenario(tmp_path, "hold")
    assert_visible(tb, "hold", "cancel", "done", "delete", "retype", "edit")
    assert tb["hold"]["label"] == "resume"
    assert tb["edit"]["action"] == {"op": "tb-edit", "task": "t1"}
    assert tb["delete"]["action"] == {"op": "tb-delete", "task": "t1"}

    tb = toolbar_scenario(tmp_path, "clarification")
    assert_visible(tb, "hold", "cancel", "done")
    assert tb["hold"]["label"] == "hold"


@requires_node
async def test_toolbar_matrix_draft(tmp_path: Path) -> None:
    # A draft: the draft-conversion paths (retype AND the condition
    # editor — the TUI Ctrl+E gate accepts a draft too) and the
    # destructive exits stay.
    tb = toolbar_scenario(tmp_path, "draft")
    assert_visible(tb, "cancel", "done", "delete", "retype", "edit")
    assert tb["delete"]["action"] == {"op": "tb-delete", "task": "t1"}


@requires_node
async def test_toolbar_matrix_completed(tmp_path: Path) -> None:
    # A completed task: NOTHING lifecycle-wise stays (nothing to
    # hold/cancel/done/retype), but DELETE does — the early exit vs the
    # retention purge (the TUI Ctrl+Delete gate), and merge appears
    # ONLY when the task's branch survived completion unmerged (the
    # header payload's branch chip — worktree removal keeps the branch
    # exactly while it holds unmerged commits).
    tb = toolbar_scenario(tmp_path, "completed")
    assert_visible(tb, "delete")

    tb = toolbar_scenario(
        tmp_path, "completed", {"branch": {"name": "drcode/t1", "worktree": False}}
    )
    assert_visible(tb, "merge", "delete")
    assert tb["merge"]["action"] == {"op": "tb-merge", "task": "t1"}


@requires_node
async def test_toolbar_matrix_completed_with_open_review(tmp_path: Path) -> None:
    # A completed task with an open review (review_pending — the header
    # payload's additive gate input) keeps merge but LOSES delete: a
    # verdict arriving later must not find the task gone (the TUI
    # Ctrl+Delete rule; the server refuses with a 409 anyway).
    tb = toolbar_scenario(
        tmp_path,
        "completed",
        {
            "review_pending": True,
            "branch": {"name": "drcode/t1", "worktree": False},
        },
    )
    assert_visible(tb, "merge")


@requires_node
async def test_toolbar_matrix_cancelled_and_unmerged_elsewhere(tmp_path: Path) -> None:
    # A cancelled task (completed + the marker) never offers cancel /
    # mark done / merge, even with a surviving branch. And a branch on a
    # non-completed task does NOT unlock merge (the mergedness signal
    # counts only at completion).
    tb = toolbar_scenario(
        tmp_path,
        "completed",
        {
            "cancelled": True,
            "branch": {"name": "drcode/t1", "worktree": False},
        },
    )
    # A cancelled task is still a COMPLETED status without an open
    # review — deletable (the TUI gate), unlike cancel/done/merge.
    assert_visible(tb, "delete")

    tb = toolbar_scenario(
        tmp_path, "queued", {"branch": {"name": "drcode/t1", "worktree": True}}
    )
    assert_visible(tb, "hold", "cancel", "done", "retype")


@requires_node
async def test_toolbar_hold_button_resumes_via_selected(tmp_path: Path) -> None:
    # The toolbar's hold acts on the SELECTED task (no per-row task id
    # anymore): a held task's click sends POST hold {on: false} — the
    # resume transition (set_hold returns it to queued /
    # awaiting-clarification).
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks$",
                json_={"tasks": [task_summary_payload("t1", status="hold")]},
            ),
            route("GET", r"^/tasks/t1$", json_={"todos": []}),
            route("GET", r"^/tasks/t1/messages$", json_={"messages": []}),
            route(
                "GET",
                r"^/tasks/t1/header$",
                json_=task_header_payload("t1", status="hold"),
            ),
            route(
                "POST",
                r"^/tasks/t1/hold$",
                json_={"task": task_summary_payload("t1", status="queued")},
            ),
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "wireForms"}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"click": "tb-hold"},
        ],
    )
    hold_calls = [c for c in dom["calls"] if c["method"] == "POST"]
    assert hold_calls == [
        {"method": "POST", "path": "/tasks/t1/hold", "body": {"on": False}}
    ]


@requires_node
async def test_toolbar_stop_and_nudge_click_post_to_their_endpoints(
    tmp_path: Path,
) -> None:
    # The run controls (active/testing only) act on the SELECTED task:
    # stop POSTs /tasks/{id}/stop (the soft ESC stop — no confirm
    # dialog, the task keeps its status), nudge POSTs /tasks/{id}/nudge
    # (the Ctrl+R restart). Neither fires anything outside its own
    # endpoint.
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks$",
                json_={"tasks": [task_summary_payload("t1", status="active")]},
            ),
            route("GET", r"^/tasks/t1$", json_={"todos": []}),
            route("GET", r"^/tasks/t1/messages$", json_={"messages": []}),
            route(
                "GET",
                r"^/tasks/t1/header$",
                json_=task_header_payload("t1", status="active"),
            ),
            route(
                "POST",
                r"^/tasks/t1/stop$",
                json_={"task": task_summary_payload("t1", status="active")},
            ),
            route(
                "POST",
                r"^/tasks/t1/nudge$",
                json_={"task": task_summary_payload("t1", status="active")},
            ),
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "wireForms"}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"click": "tb-stop"},
            {"click": "tb-nudge"},
        ],
    )
    posts = [c for c in dom["calls"] if c["method"] == "POST"]
    assert posts == [
        {"method": "POST", "path": "/tasks/t1/stop", "body": None},
        {"method": "POST", "path": "/tasks/t1/nudge", "body": None},
    ]
    # Neither op opens the confirm dialog (the stop is NOT a cancel).
    assert dom["confirm"]["visible"] is False


@requires_node
async def test_toolbar_retype_uses_the_strip_picker(tmp_path: Path) -> None:
    # The retype button + the kind picker moved INTO the strip: the
    # click reads the picker's value and PATCHes the selected task's
    # kind (setKind), like the bottom-panel button it replaced.
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks$",
                json_={"tasks": [task_summary_payload("t1", title="Alpha")]},
            ),
            route("GET", r"^/tasks/t1$", json_={"todos": []}),
            route("GET", r"^/tasks/t1/messages$", json_={"messages": []}),
            route(
                "GET",
                r"^/tasks/t1/header$",
                json_=task_header_payload("t1"),
            ),
            route(
                "PATCH",
                r"^/tasks/t1$",
                json_={"task": task_summary_payload("t1", kind="bug")},
            ),
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "wireForms"}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"set": {"id": "task-retype-kind", "value": "bug"}},
            {"click": "task-retype"},
        ],
    )
    patches = [c for c in dom["calls"] if c["method"] == "PATCH"]
    assert patches == [
        {"method": "PATCH", "path": "/tasks/t1", "body": {"kind": "bug"}}
    ]


@requires_node
async def test_edit_button_opens_the_editor_seeded_with_the_original_text(
    tmp_path: Path,
) -> None:
    # The TUI Ctrl+E analog over the web: the strip's Edit button (a
    # HOLD task) opens the condition editor seeded with the task's
    # ORIGINAL text — the first still-queued pending_input entry of
    # GET /tasks/{id} (the TUI's merged view of the queued comments is
    # deliberately not reproduced).
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks$",
                json_={
                    "tasks": [task_summary_payload("t1", title="Alpha", status="hold")]
                },
            ),
            # the detail fetch (the todo panel's AND the editor's seed):
            # the REAL get_task shape — pending_input is the MCP
            # {count, items} OBJECT, the original condition + one extra
            # queued comment ride under `items`
            route(
                "GET",
                r"^/tasks/t1$",
                json_={
                    "todos": [],
                    "pending_input": {
                        "count": 2,
                        "items": [
                            {"at": None, "text": "original body"},
                            {"at": None, "text": "extra comment"},
                        ],
                    },
                },
            ),
            route("GET", r"^/tasks/t1/messages$", json_={"messages": []}),
            route(
                "GET",
                r"^/tasks/t1/header$",
                json_=task_header_payload("t1", status="hold"),
            ),
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "wireForms"}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"click": "task-edit"},  # the detail fetch lands within the flush
        ],
    )
    assert dom["editModal"]["visible"] is True
    assert dom["editModal"]["text"] == "original body"
    assert not [c for c in dom["calls"] if c["method"] == "PATCH"]


@requires_node
async def test_edit_save_patches_the_condition_of_a_hold_task(
    tmp_path: Path,
) -> None:
    # Saving the editor PATCHes /tasks/{id} {"text": …} — the server's
    # edit_task rewrites the whole condition — and closes the dialog.
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks$",
                json_={
                    "tasks": [task_summary_payload("t1", title="Alpha", status="hold")]
                },
            ),
            route(
                "GET",
                r"^/tasks/t1$",
                json_={
                    "todos": [],
                    "pending_input": {
                        "count": 1,
                        "items": [{"at": None, "text": "original body"}],
                    },
                },
            ),
            route("GET", r"^/tasks/t1/messages$", json_={"messages": []}),
            route(
                "GET",
                r"^/tasks/t1/header$",
                json_=task_header_payload("t1", status="hold"),
            ),
            route(
                "PATCH",
                r"^/tasks/t1$",
                json_={
                    "task": task_summary_payload(
                        "t1", title="rewritten body", status="hold"
                    )
                },
            ),
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "wireForms"}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"click": "task-edit"},
            {"set": {"id": "task-edit-text", "value": "rewritten body"}},
            {"click": "task-edit-save"},
        ],
    )
    patches = [c for c in dom["calls"] if c["method"] == "PATCH"]
    assert patches == [
        {"method": "PATCH", "path": "/tasks/t1", "body": {"text": "rewritten body"}}
    ]
    # a successful save closes the dialog; the edit toast is information
    assert dom["editModal"]["visible"] is False
    toasts = [t["children"][0]["text"] for t in dom["toasts"]]
    assert "condition updated" in toasts


@requires_node
async def test_edit_failed_seed_fetch_degrades_without_a_dialog(
    tmp_path: Path,
) -> None:
    # A failed detail fetch degrades into an error toast; the editor
    # never opens half-seeded, cancel/backdrop close without a request.
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks$",
                json_={
                    "tasks": [task_summary_payload("t1", title="Alpha", status="hold")]
                },
            ),
            # the first GET /tasks/t1 (the todo panel's, global request
            # #2 after loadTasks's /tasks) succeeds, the editor's seed
            # fetch (the second /tasks/t1 hit) fails
            route(
                "GET",
                r"^/tasks/t1$",
                nth=2,
                json_={"todos": [], "pending_input": {"count": 0, "items": []}},
            ),
            route("GET", r"^/tasks/t1$", status=500, json_={"error": "boom"}),
            route("GET", r"^/tasks/t1/messages$", json_={"messages": []}),
            route(
                "GET",
                r"^/tasks/t1/header$",
                json_=task_header_payload("t1", status="hold"),
            ),
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "wireForms"}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"click": "task-edit"},
        ],
    )
    assert dom["editModal"]["visible"] is False
    (toast,) = dom["toasts"]
    assert toast["children"][0]["text"] == "edit failed"
    assert not [c for c in dom["calls"] if c["method"] == "PATCH"]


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
            route("GET", r"^/tasks/t1$", json_={"todos": []}),
            route("GET", r"^/tasks/t1/messages$", json_={"messages": []}),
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
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"click": "tb-hold"},  # request #1 goes out, 40 ms in flight
            {"wait": 5},
            {"click": "tb-hold"},  # in flight -> claimed, nothing sent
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
            {"op": {"op": "wireForms"}},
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
async def test_create_panel_opens_from_sidebar_and_closes(tmp_path: Path) -> None:
    # The sidebar's "+ new task" button opens the MAIN-area overlay
    # (state.view = "create", the button carries .active); the × closes
    # it back to the run view.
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
            {"op": {"op": "wireForms"}},
            {"op": {"op": "loadTasks"}},
            {"click": "task-new-open"},
        ],
    )
    assert dom["create"]["visible"] is True
    assert dom["state"]["view"] == "create"
    assert dom["create"]["newBtnClass"] == "active"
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
            {"op": {"op": "wireForms"}},
            {"click": "task-new-open"},
            {"click": "task-create-close"},
        ],
    )
    assert dom["create"]["visible"] is False
    assert dom["state"]["view"] == "run"
    assert dom["create"]["newBtnClass"] == ""


@requires_node
async def test_create_submit_selects_the_created_task(tmp_path: Path) -> None:
    # A successful submit turns the main area into the created task's
    # run view: the panel closes, the task is selected (its history
    # view + todos follow the selection) and the form fields clear.
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "POST",
                r"^/tasks$",
                json_={"task": task_summary_payload("t9", title="New")},
            ),
            route("GET", r"^/tasks/t9$", json_={"todos": []}),
            route("GET", r"^/tasks/t9/messages$", json_={"messages": []}),
        ],
        sequence=[
            {"op": {"op": "wireForms"}},
            {"click": "task-new-open"},
            {"set": {"id": "task-text", "value": "do a thing"}},
            {"op": {"op": "wireForms"}},
            {"submit": "task-form"},
            {"wait": 50},
        ],
    )
    assert dom["create"]["visible"] is False
    assert dom["state"]["view"] == "run"
    assert dom["state"]["selected"] == "t9"
    assert dom["state"]["viewTask"] == "t9"
    assert dom["create"]["newBtnClass"] == ""
    # The draft clears only on success (a failed create keeps it) —
    # asserted through the recorded POST body.
    create_calls = [c for c in dom["calls"] if c["method"] == "POST"]
    assert create_calls == [
        {
            "method": "POST",
            "path": "/tasks",
            "body": {"text": "do a thing", "kind": "feature"},
        }
    ]


@requires_node
async def test_create_panel_deps_ride_the_post_payload(tmp_path: Path) -> None:
    # The create panel's dependency picker: add two ids, drop one via
    # the row's × button, submit — the POST /tasks body carries the
    # REMAINING selection as `depends_on` (the endpoint's
    # overlap-prevention contract), and a success clears the picker.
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
                "POST",
                r"^/tasks$",
                status=201,
                json_={
                    "task": task_summary_payload("t9", "With deps", depends_on=["t2"])
                },
            ),
        ],
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "loadTasks"}},
            {"click": "task-new-open"},
            {"filter": {"id": "task-create-dep-add", "value": "t1"}},
            {"click": "task-create-dep-add-btn"},
            {"filter": {"id": "task-create-dep-add", "value": "t2"}},
            {"click": "task-create-dep-add-btn"},
            {"clickIn": {"id": "task-create-deps-list", "op": "create-dep-remove"}},
            {"set": {"id": "task-text", "value": "do a thing"}},
            {"op": {"op": "wireForms"}},
            {"submit": "task-form"},
            {"wait": 50},
        ],
    )
    create_calls = [c for c in dom["calls"] if c["method"] == "POST"]
    assert create_calls == [
        {
            "method": "POST",
            "path": "/tasks",
            "body": {"text": "do a thing", "kind": "feature", "depends_on": ["t2"]},
        }
    ]
    # The picker cleared on success (fresh open starts from scratch).
    assert dom["state"]["createDeps"] == []


@requires_node
async def test_create_panel_goal_rides_the_post_payload(tmp_path: Path) -> None:
    # The create panel's goal binding (the TUI Ctrl+L parity — the goal
    # is pickable only on the FRESH new-task form): the select mirrors
    # the loaded sidebar goal tree minus the ARCHIVED goals (a done
    # goal stays pickable — creating a task under it re-opens the goal),
    # "(no goal)" first; the picked id rides the POST /tasks body as
    # `goal_id` and the selection clears on success (and on re-open).
    goals = [
        goal_payload("g1", "Road"),
        goal_payload("g2", "Done", status="done"),
        goal_payload("g3", "Old", status="archived"),
    ]
    dom = run_webui(
        tmp_path,
        routes=[
            route("GET", r"^/goals$", json_={"goals": goals}),
            route(
                "POST",
                r"^/tasks$",
                status=201,
                json_={"task": task_summary_payload("t9", "With goal", goal_id="g2")},
            ),
        ],
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "loadSidebarGoals"}},
            {"click": "task-new-open"},
            {"filter": {"id": "task-create-goal-select", "value": "g2"}},
            {"set": {"id": "task-text", "value": "do a thing"}},
            {"op": {"op": "wireForms"}},
            {"submit": "task-form"},
        ],
    )
    # The option list: "(no goal)" + the non-archived goals only.
    assert dom["createGoal"]["options"] == ["", "g1", "g2"]
    assert dom["createGoal"]["selected"] == "g2"
    create_calls = [c for c in dom["calls"] if c["method"] == "POST"]
    assert create_calls == [
        {
            "method": "POST",
            "path": "/tasks",
            "body": {"text": "do a thing", "kind": "feature", "goal_id": "g2"},
        }
    ]
    # The binding cleared on success (fresh open starts from scratch).
    assert dom["state"]["createGoalId"] == ""
    # A re-open of the panel keeps the "(no goal)" default selected.
    dom = run_webui(
        tmp_path,
        routes=[route("GET", r"^/goals$", json_={"goals": goals})],
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "loadSidebarGoals"}},
            {"click": "task-new-open"},
            {"filter": {"id": "task-create-goal-select", "value": "g1"}},
            {"click": "task-create-close"},
            {"click": "task-new-open"},
        ],
    )
    assert dom["state"]["createGoalId"] == ""
    assert dom["createGoal"]["selected"] == ""


@requires_node
async def test_create_submit_without_goal_sends_no_goal_id(tmp_path: Path) -> None:
    # "(no goal)" — the default empty selection — sends NO goal_id field
    # at all (the server defaults to an unbound task), same discipline
    # as the empty depends_on selection.
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "POST",
                r"^/tasks$",
                status=201,
                json_={"task": task_summary_payload("t9", title="New")},
            ),
        ],
        sequence=[
            {"op": {"op": "wireForms"}},
            {"click": "task-new-open"},
            {"set": {"id": "task-text", "value": "do a thing"}},
            {"op": {"op": "wireForms"}},
            {"submit": "task-form"},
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
    assert "goal_id" not in create_calls[0]["body"]


@requires_node
async def test_create_submit_with_hold_checkbox_sends_hold_true(
    tmp_path: Path,
) -> None:
    # The create-on-hold toggle (the TUI's Ctrl+H parity): a checked
    # #task-create-hold rides the POST /tasks body as hold=true — the
    # task is born HOLD (out of the pipeline until the user resumes it
    # via #tb-hold); the returned hold summary merges into the list.
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "POST",
                r"^/tasks$",
                status=201,
                json_={"task": task_summary_payload("t9", "On hold", status="hold")},
            ),
        ],
        sequence=[
            {"op": {"op": "wireForms"}},
            {"click": "task-new-open"},
            {"set": {"id": "task-text", "value": "park this"}},
            {"check": {"id": "task-create-hold", "on": True}},
            {"submit": "task-form"},
            {"wait": 50},
        ],
    )
    create_calls = [c for c in dom["calls"] if c["method"] == "POST"]
    assert create_calls == [
        {
            "method": "POST",
            "path": "/tasks",
            "body": {"text": "park this", "kind": "feature", "hold": True},
        }
    ]
    # The created task lands in the list in its HOLD status (the server
    # is the source of truth — the mocked summary echoes hold back).
    (row,) = rows_of(dom)
    assert row["class"] == "task status-hold hold selected"
    # Success clears the toggle: the next open starts unchecked.
    assert dom["create"]["holdChecked"] is False


@requires_node
async def test_create_submit_without_hold_sends_no_hold_field(
    tmp_path: Path,
) -> None:
    # The unchecked toggle (the default) sends NO hold field at all —
    # the server's POST /tasks defaults hold to false (queued birth),
    # same omission discipline as the empty depends_on/goal selections.
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "POST",
                r"^/tasks$",
                status=201,
                json_={"task": task_summary_payload("t9", title="New")},
            ),
        ],
        sequence=[
            {"op": {"op": "wireForms"}},
            {"click": "task-new-open"},
            {"set": {"id": "task-text", "value": "do a thing"}},
            {"op": {"op": "wireForms"}},
            {"submit": "task-form"},
            {"wait": 50},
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
    assert "hold" not in create_calls[0]["body"]


@requires_node
async def test_create_panel_dep_picker_excludes_picked_ids(tmp_path: Path) -> None:
    # The picker's options mirror the loaded list minus the already
    # picked ids; the picked rows render with the remove action stamps.
    # An empty selection renders the explicit empty-state row.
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
        ],
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "openCreate"}},
            {"filter": {"id": "task-create-dep-add", "value": "t2"}},
            {"click": "task-create-dep-add-btn"},
        ],
    )
    (row,) = dom["createDeps"]["children"]
    assert row["class"] == "dep-row"
    label, btn = row["children"]
    assert label["class"] == "dep-label"
    assert label["text"] == "#t2 Beta"
    assert btn["class"] == "task-op dep-remove"
    assert btn["action"] == {"op": "create-dep-remove", "dep": "t2"}
    placeholder, t1_opt = dom["createDepAddOptions"]
    assert placeholder["value"] == ""
    # t2 is picked (excluded from the picker); the untouched t1 remains.
    assert t1_opt["value"] == "t1"
    # A fresh open resets the selection (an empty list again).
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks$",
                json_={"tasks": [task_summary_payload("t1", title="Alpha")]},
            )
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "openCreate"}},
        ],
    )
    (row,) = dom["createDeps"]["children"]
    assert row["class"] == "dep-empty"


@requires_node
async def test_selecting_a_task_collapses_the_create_panel(tmp_path: Path) -> None:
    # Clicking a task in the sidebar while the create panel is open
    # collapses the panel — the main area becomes that task's view.
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks$",
                json_={"tasks": [task_summary_payload("t1", title="Alpha")]},
            ),
            route("GET", r"^/tasks/t1$", json_={"todos": []}),
            route("GET", r"^/tasks/t1/messages$", json_={"messages": []}),
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "wireForms"}},
            {"op": {"op": "openCreate"}},
            {"clickRow": "select"},
        ],
    )
    assert dom["create"]["visible"] is False
    assert dom["state"]["view"] == "run"
    assert dom["state"]["selected"] == "t1"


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
            route("GET", r"^/tasks/t1$", json_={"todos": []}),
            route("GET", r"^/tasks/t1/messages$", json_={"messages": []}),
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "wireForms"}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"click": "tb-cancel"},  # opener click focuses the toolbar button…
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
    # the focus returned to the initiating toolbar button (tb-cancel, t1)
    assert dom["active"] is not None
    assert dom["active"]["action"] == {"op": "tb-cancel", "task": "t1"}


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
            route("GET", r"^/tasks/t1$", json_={"todos": []}),
            route("GET", r"^/tasks/t1/messages$", json_={"messages": []}),
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "wireForms"}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"click": "tb-cancel"},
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


# -- task-search dialog (the magnifier button's modal) + the filters it hosts --------


def search_rows(dom: dict[str, Any]) -> list[dict[str, Any]]:
    """The rendered search-dialog result rows (an empty-state row
    included), flattened."""
    return dom["taskSearch"]["results"]["children"]


async def test_text_query_is_a_debounced_server_search(tmp_path: Path) -> None:
    # The dialog's search box no longer filters the loaded list: a
    # debounced GET /tasks/search?q= (the task_search engine) answers
    # with the server hits, and the sidebar keeps its full list (the
    # text dimension stays the dialog's private one). A query for
    # another word hits the endpoint again.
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
            route(
                "GET",
                r"^/tasks/search\?q=ALP$",
                json_={
                    "hits": [search_hit_payload("t1", title="Alpha cache")],
                    "total": 1,
                },
            ),
            route(
                "GET",
                r"^/tasks/search\?q=zzz$",
                json_={"hits": [], "total": 0},
            ),
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "wireForms"}},
            {"op": {"op": "openTaskSearch"}},
            {"filter": {"id": "task-filter-text", "value": "ALP"}},
            {"wait": 400},  # the debounce fires, the server answer lands
        ],
    )
    assert dom["taskSearch"]["visible"] is True
    assert [r["children"][0]["text"] for r in search_rows(dom)] == ["#t1"]
    # the sidebar is NOT filtered by the dialog's text query (the text
    # dimension is the dialog's private one — only the result list
    # narrows)
    assert [line_of(r)["children"][1]["text"] for r in rows_of(dom)] == ["#t1", "#t2"]
    # the full list stays in state; the query went to the SERVER
    assert [t["id"] for t in dom["state"]["tasks"]] == ["t1", "t2"]
    assert dom["state"]["filters"]["text"] == "ALP"
    assert [c["path"] for c in dom["calls"]] == [
        "/tasks",
        "/tasks/search?q=ALP",
    ]
    # a changed query re-searches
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
            route(
                "GET",
                r"^/tasks/search\?q=zzz$",
                json_={"hits": [], "total": 0},
            ),
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "wireForms"}},
            {"op": {"op": "openTaskSearch"}},
            {"filter": {"id": "task-filter-text", "value": "zzz"}},
            {"wait": 400},
        ],
    )
    assert search_rows(dom)[0]["class"] == "task-search-empty"
    assert search_rows(dom)[0]["text"] == "no tasks match the filters"
    assert [c["path"] for c in dom["calls"]] == [
        "/tasks",
        "/tasks/search?q=zzz",
    ]
    # closing the dialog (the × button) clears the box and the filter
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
            route(
                "GET",
                r"^/tasks/search\?q=zzz$",
                json_={"hits": [], "total": 0},
            ),
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "wireForms"}},
            {"op": {"op": "openTaskSearch"}},
            {"filter": {"id": "task-filter-text", "value": "zzz"}},
            {"wait": 400},
            {"click": "task-search-close"},
        ],
    )
    assert dom["taskSearch"]["visible"] is False
    assert dom["state"]["filters"] == {"text": "", "status": "", "kind": ""}
    # the sidebar is back to the full list; the close itself sent no
    # search (the reset happens with the dialog already closed)
    assert [c["path"] for c in dom["calls"]] == [
        "/tasks",
        "/tasks/search?q=zzz",
    ]


async def test_text_keystrokes_debounce_into_one_request(
    tmp_path: Path,
) -> None:
    # A typing pause collapses the keystrokes into ONE server request
    # (the TUI dialog's 300 ms debounce); the sidebar's DOM stays
    # untouched — the text is the dialog's private dimension (the node
    # harness cannot see the real-browser flash, hence the explicit
    # render counters).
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
            route(
                "GET",
                r"^/tasks/search\?q=ALP$",
                json_={
                    "hits": [search_hit_payload("t1", title="Alpha cache")],
                    "total": 1,
                },
            ),
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "wireForms"}},
            {"op": {"op": "openTaskSearch"}},
            {"filter": {"id": "task-filter-text", "value": "A"}},
            {"filter": {"id": "task-filter-text", "value": "ALP"}},
            {"wait": 400},
        ],
    )
    # exactly ONE sidebar render (the initial loadTasks) — the two
    # keystrokes went to the dialog only
    assert dom["renders"]["tasks"] == 1
    # the dialog re-rendered per keystroke + the in-flight + the result
    assert dom["renders"]["taskSearch"] == 5
    # the debounced query: ONE server search, carrying the LAST text
    assert [c["path"] for c in dom["calls"]] == [
        "/tasks",
        "/tasks/search?q=ALP",
    ]
    assert [r["children"][0]["text"] for r in search_rows(dom)] == ["#t1"]
    # the sidebar keeps the full, unfiltered row set
    assert [line_of(r)["children"][1]["text"] for r in rows_of(dom)] == ["#t1", "#t2"]


async def test_search_dialog_surfaces_the_server_match_snippet(
    tmp_path: Path,
) -> None:
    # The server engine matches far beyond the loaded list: a task
    # whose PROMPT BODY mentions the needle (its title does not) is a
    # hit, and the row shows the match snippet the server built.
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
                "GET",
                r"^/tasks/search\?q=redis$",
                json_={
                    "hits": [
                        search_hit_payload(
                            "t9",
                            title="Router revamp",
                            snippet="migrate the session store to redis",
                        )
                    ],
                    "total": 1,
                },
            ),
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "wireForms"}},
            {"op": {"op": "openTaskSearch"}},
            {"filter": {"id": "task-filter-text", "value": "redis"}},
            {"wait": 400},
        ],
    )
    (row,) = search_rows(dom)
    assert row["children"][0]["text"] == "#t9"
    assert (
        next(c["text"] for c in row["children"] if c["class"] == "sr-snippet")
        == "migrate the session store to redis"
    )


async def test_search_dialog_status_rides_the_server_query(tmp_path: Path) -> None:
    # With a text query active, the status select re-runs the SERVER
    # search carrying BOTH params (?q=&status=) — not just the sidebar's
    # GET /tasks refetch.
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
                r"^/tasks\?status=completed$",
                json_={
                    "tasks": [
                        task_summary_payload("t1", title="Alpha", status="completed")
                    ]
                },
            ),
            route(
                "GET",
                r"^/tasks/search\?q=alpha&status=completed$",
                json_={
                    "hits": [
                        search_hit_payload("t1", title="Alpha", status="completed")
                    ],
                    "total": 1,
                },
            ),
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "wireForms"}},
            {"op": {"op": "openTaskSearch"}},
            {"filter": {"id": "task-filter-text", "value": "alpha"}},
            {"wait": 400},
            {"filter": {"id": "task-filter-status", "value": "completed"}},
            {"wait": 400},
        ],
    )
    assert [c["path"] for c in dom["calls"]] == [
        "/tasks",
        "/tasks/search?q=alpha",
        "/tasks?status=completed",
        "/tasks/search?q=alpha&status=completed",
    ]
    assert [r["children"][0]["text"] for r in search_rows(dom)] == ["#t1"]


async def test_search_dialog_paginates_server_hits_with_a_cursor(
    tmp_path: Path,
) -> None:
    # The server may return more than the 30-row page (the TUI display
    # cap): the dialog shows the first page and a "show more" cursor —
    # one click reveals the rest WITHOUT a second request.
    hits = [search_hit_payload(f"t{i:02d}", title=f"Alpha {i}") for i in range(35)]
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
                r"^/tasks/search\?q=alpha$",
                json_={"hits": hits, "total": len(hits)},
            ),
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "wireForms"}},
            {"op": {"op": "openTaskSearch"}},
            {"filter": {"id": "task-filter-text", "value": "alpha"}},
            {"wait": 400},
        ],
    )
    rows = search_rows(dom)
    assert len(rows) == 31  # 30 hits + the cursor row
    assert rows[0]["children"][0]["text"] == "#t00"
    assert rows[29]["children"][0]["text"] == "#t29"
    cursor = rows[30]
    assert cursor["action"] == {"op": "search-more"}
    assert cursor["text"] == "show 5 more…"
    # one click reveals the tail — no second request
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
                r"^/tasks/search\?q=alpha$",
                json_={"hits": hits, "total": len(hits)},
            ),
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "wireForms"}},
            {"op": {"op": "openTaskSearch"}},
            {"filter": {"id": "task-filter-text", "value": "alpha"}},
            {"wait": 400},
            {"clickIn": {"id": "task-search-results", "op": "search-more"}},
        ],
    )
    rows = search_rows(dom)
    assert len(rows) == 35
    assert rows[34]["children"][0]["text"] == "#t34"
    assert [c["path"] for c in dom["calls"]] == [
        "/tasks",
        "/tasks/search?q=alpha",
    ]


async def test_kind_filter_travels_as_query_param(tmp_path: Path) -> None:
    # The kind select re-issues GET /tasks with the EXISTING query
    # parameter (?kind=) — the server does the filtering, the response
    # replaces the list. (The status select — a later web-over-TUI
    # extension — takes the same path; the sidebar's own status
    # dimension remains the collapsible category grouping.) Closing
    # the dialog resets the kind and re-fetches the unfiltered list.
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
                r"^/tasks\?kind=feature$",
                json_={"tasks": [task_summary_payload("t1", title="Alpha")]},
            ),
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "wireForms"}},
            {"op": {"op": "openTaskSearch"}},
            {"filter": {"id": "task-filter-kind", "value": "feature"}},
        ],
    )
    assert [c["path"] for c in dom["calls"]] == [
        "/tasks",
        "/tasks?kind=feature",
    ]
    assert [r["children"][0]["text"] for r in search_rows(dom)] == ["#t1"]
    assert dom["state"]["filters"] == {
        "text": "",
        "status": "",
        "kind": "feature",
    }
    # the close clears the kind filter and re-fetches the full list
    dom2 = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks\?kind=feature$",
                json_={"tasks": [task_summary_payload("t1", title="Alpha")]},
            ),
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
        ],
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "openTaskSearch"}},
            {"filter": {"id": "task-filter-kind", "value": "feature"}},
            {"op": {"op": "closeTaskSearch"}},
            {"settle": True},  # the close's unfiltered refetch lands
        ],
    )
    assert dom2["taskSearch"]["visible"] is False
    assert dom2["state"]["filters"]["kind"] == ""
    assert [c["path"] for c in dom2["calls"]] == [
        "/tasks?kind=feature",
        "/tasks",
    ]
    assert [line_of(r)["children"][1]["text"] for r in rows_of(dom2)] == ["#t1", "#t2"]


async def test_status_filter_travels_as_query_param(tmp_path: Path) -> None:
    # The status select (the DELIBERATE web-over-TUI extension — the
    # TUI Ctrl-F dialog has no status filter) re-issues GET /tasks
    # with the ?status= parameter — the server does the filtering, the
    # response replaces the list. The result rows keep the TUI row
    # shape unchanged.
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks$",
                json_={
                    "tasks": [
                        task_summary_payload("t1", title="Alpha", status="queued"),
                        task_summary_payload("t2", title="Beta", status="completed"),
                    ]
                },
            ),
            route(
                "GET",
                r"^/tasks\?status=completed$",
                json_={
                    "tasks": [
                        task_summary_payload("t2", title="Beta", status="completed")
                    ]
                },
            ),
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "wireForms"}},
            {"op": {"op": "openTaskSearch"}},
            {"filter": {"id": "task-filter-status", "value": "completed"}},
        ],
    )
    assert [c["path"] for c in dom["calls"]] == [
        "/tasks",
        "/tasks?status=completed",
    ]
    assert [r["children"][0]["text"] for r in search_rows(dom)] == ["#t2"]
    assert dom["state"]["filters"] == {
        "text": "",
        "status": "completed",
        "kind": "",
    }
    assert dom["taskSearch"]["status"] == "completed"
    # the close clears the status filter and re-fetches the full list
    # (the same close-owns-the-filters behaviour as the kind select)
    dom2 = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks\?status=completed$",
                json_={
                    "tasks": [
                        task_summary_payload("t2", title="Beta", status="completed")
                    ]
                },
            ),
            route(
                "GET",
                r"^/tasks$",
                json_={
                    "tasks": [
                        task_summary_payload("t1", title="Alpha", status="queued"),
                        task_summary_payload("t2", title="Beta", status="completed"),
                    ]
                },
            ),
        ],
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "openTaskSearch"}},
            {"filter": {"id": "task-filter-status", "value": "completed"}},
            {"op": {"op": "closeTaskSearch"}},
            {"settle": True},  # the close's unfiltered refetch lands
        ],
    )
    assert dom2["taskSearch"]["visible"] is False
    assert dom2["state"]["filters"]["status"] == ""
    assert [c["path"] for c in dom2["calls"]] == [
        "/tasks?status=completed",
        "/tasks",
    ]
    assert [line_of(r)["children"][1]["text"] for r in rows_of(dom2)] == ["#t1", "#t2"]
    # reopening the dialog re-seeds the controls from the (reset) state
    dom3 = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks$",
                json_={"tasks": [task_summary_payload("t1", title="Alpha")]},
            ),
        ],
        sequence=[
            {"op": {"op": "wireForms"}},
            {"filter": {"id": "task-filter-status", "value": "hold"}},
            {"op": {"op": "openTaskSearch"}},
            {"op": {"op": "closeTaskSearch"}},
            {"op": {"op": "openTaskSearch"}},
        ],
    )
    assert dom3["taskSearch"]["status"] == ""


async def test_status_and_kind_filters_combine_in_one_query(tmp_path: Path) -> None:
    # Both selects active → ONE refetch carrying BOTH query params
    # (tasksPath joins them in the stable status-then-kind order).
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
                r"^/tasks\?status=completed&kind=bug$",
                json_={
                    "tasks": [
                        task_summary_payload(
                            "t2", title="Beta", status="completed", kind="bug"
                        )
                    ]
                },
            ),
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "wireForms"}},
            {"op": {"op": "openTaskSearch"}},
            {"filter": {"id": "task-filter-status", "value": "completed"}},
            {"filter": {"id": "task-filter-kind", "value": "bug"}},
        ],
    )
    assert [c["path"] for c in dom["calls"]] == [
        "/tasks",
        "/tasks?status=completed",
        "/tasks?status=completed&kind=bug",
    ]
    assert [r["children"][0]["text"] for r in search_rows(dom)] == ["#t2"]


async def test_search_dialog_renders_the_tui_row_info(tmp_path: Path) -> None:
    # One result row carries the same info as the TUI Ctrl-F dialog's
    # line (search_dialog._hit_line): #id, [status/kind], the markers
    # (failed verification / unfinished / merge-failed / unmerged /
    # error), the date (completion when present, else creation) and the
    # capped first-prompt snippet.
    long_prompt = " ".join(["word"] * 60)  # 300+ chars → capped at 200 + …
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks$",
                json_={
                    "tasks": [
                        task_summary_payload(
                            "t1",
                            title="Broken",
                            status="completed",
                            kind="bug",
                            verification="failed",
                            unfinished=True,
                            hook_merge_failed=True,
                            unmerged=True,
                            last_error="tester failed: 3 checks red",
                            created_at="2025-06-01T10:30:00",
                            completed_at="2025-06-03T08:00:00",
                            first_prompt=long_prompt,
                        ),
                    ]
                },
            ),
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "wireForms"}},
            {"op": {"op": "openTaskSearch"}},
        ],
    )
    (row,) = search_rows(dom)
    texts = [c["text"] for c in row["children"]]
    assert texts[0] == "#t1"
    assert texts[1] == "[completed/bug]"
    assert "❌" in texts
    assert "unfinished" in texts
    assert "merge-failed" in texts
    assert "⎇ unmerged" in texts
    # the unmerged marker wears the warning color, not the error one
    unmerged_span = next(c for c in row["children"] if c["text"] == "⎇ unmerged")
    assert "sr-warn" in (unmerged_span["class"] or "")
    assert "· tester failed: 3 checks red" in texts
    # the completion stamp wins over the creation one, ISO date only
    assert "2025-06-03" in texts
    snippet = next(t for t in texts if t.startswith("word"))
    assert len(snippet) == 201 and snippet.endswith("…")
    assert row["action"] == {"op": "search-select", "task": "t1"}
    # the empty result renders the explicit empty state (the server
    # answered with no hits)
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
                r"^/tasks/search\?q=zzz$",
                json_={"hits": [], "total": 0},
            ),
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "wireForms"}},
            {"op": {"op": "openTaskSearch"}},
            {"filter": {"id": "task-filter-text", "value": "zzz"}},
            {"wait": 400},
        ],
    )
    (empty,) = search_rows(dom)
    assert empty["class"] == "task-search-empty"
    assert empty["text"] == "no tasks match the filters"


async def test_search_dialog_keeps_the_unmerged_marker_across_merges(
    tmp_path: Path,
) -> None:
    # The mutation responses' summaries do not carry the mergedness flag
    # (it is the list refetch's batched git probe): a mergeTask with an
    # `unmerged: null` summary keeps the last known value — the marker
    # only disappears when a fresh GET /tasks says so.
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks$",
                json_={
                    "tasks": [
                        task_summary_payload(
                            "t1",
                            title="Alpha",
                            status="completed",
                            unmerged=True,
                        ),
                    ]
                },
            ),
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {
                "op": {
                    "op": "mergeTask",
                    "args": [
                        task_summary_payload("t1", title="Alpha", status="completed")
                    ],
                }
            },
            {"op": {"op": "wireForms"}},
            {"op": {"op": "openTaskSearch"}},
        ],
    )
    (row,) = search_rows(dom)
    assert "⎇ unmerged" in [c["text"] for c in row["children"]]


async def test_search_pick_selects_task_and_closes(tmp_path: Path) -> None:
    # A result-row click selects the task (the full selection pipeline:
    # header strip, todos, timeline) and closes the dialog, clearing
    # the filters so the sidebar shows the full list again.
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
                r"GET",
                r"^/tasks/t1/header$",
                json_=task_header_payload("t1", title="Alpha"),
            ),
            route(
                "GET",
                r"^/tasks/t1$",
                json_={"todos": []},
            ),
            route(
                "GET",
                r"^/tasks/t1/messages$",
                json_={"messages": [], "events": []},
            ),
            route(
                "GET",
                r"^/tasks/search\?q=Alp$",
                json_={"hits": [search_hit_payload("t1", title="Alpha")], "total": 1},
            ),
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "wireForms"}},
            {"op": {"op": "openTaskSearch"}},
            {"filter": {"id": "task-filter-text", "value": "Alp"}},
            {"wait": 400},  # the debounced server search lands
            {"clickIn": {"id": "task-search-results", "op": "search-select"}},
        ],
    )
    assert dom["state"]["selected"] == "t1"
    assert dom["taskSearch"]["visible"] is False
    assert dom["state"]["filters"] == {"text": "", "status": "", "kind": ""}
    # the selection pipeline ran (the header strip + the todos fetch)
    assert dom["header"]["visible"] is True
    assert dom["header"]["id"] == "#t1"
    # the todos fetch rode the selection (GET /tasks/t1)
    assert any(c["path"] == "/tasks/t1" for c in dom["calls"])
    # the sidebar shows the FULL list again, with t1 selected
    assert [line_of(r)["children"][1]["text"] for r in rows_of(dom)] == ["#t1", "#t2"]
    assert rows_of(dom)[0]["class"].count("selected") == 1


async def test_search_dialog_backdrop_click_closes(tmp_path: Path) -> None:
    # The backdrop click is a close like the × (the #goal-picker
    # discipline): the dialog hides, the filters reset.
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
            {"op": {"op": "openTaskSearch"}},
            {"filter": {"id": "task-filter-kind", "value": "bug"}},
            {"click": "task-search-backdrop"},
        ],
    )
    assert dom["taskSearch"]["visible"] is False
    assert dom["state"]["filters"]["kind"] == ""


@requires_node
async def test_escape_closes_modals_and_preventdefaults(tmp_path: Path) -> None:
    # The silence contract: every Escape dispatch preventDefaults (an
    # unhandled key makes WebKit — the pywebview shell — play the
    # system unhandled-key beep) AND the topmost modal closes. Probed
    # over two ladder rungs: the confirm dialog and the task-search
    # modal. A plain (non-Escape, no-modifier) key stays unhandled.
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/tasks$",
                json_={"tasks": [task_summary_payload("t1", title="Alpha")]},
            ),
            route("GET", r"^/tasks/t1$", json_={"todos": []}),
            route("GET", r"^/tasks/t1/messages$", json_={"messages": []}),
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "wireForms"}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"click": "tb-cancel"},  # rung 1: the confirm dialog is open
            {"key": "Escape"},
            {"op": {"op": "openTaskSearch"}},  # rung 2: the search modal
            {"key": "Escape"},
            {"key": "a"},  # a plain key: NOT swallowed
        ],
    )
    assert dom["confirm"]["visible"] is False
    assert dom["state"]["confirm"] is None
    assert dom["taskSearch"]["visible"] is False
    kl = dom["keylog"]
    assert [k["key"] for k in kl] == ["Escape", "Escape", "a"]
    assert all(k["prevented"] for k in kl[:2])
    assert kl[2]["prevented"] is False


@requires_node
async def test_shortcuts_open_create_and_search_silently(tmp_path: Path) -> None:
    # Cmd-N / Ctrl-N opens the create panel, Cmd/Ctrl-F the task-search
    # dialog (with the text box focused, the #task-search-open parity)
    # — each branch preventDefaults (the beep-silence contract, and the
    # browser's own Cmd-F find binding stays out of the way).
    dom = run_webui(
        tmp_path,
        routes=settings_routes()
        + [
            route(
                "GET",
                r"^/tasks$",
                json_={"tasks": [task_summary_payload("t1", title="Alpha")]},
            ),
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "wireForms"}},
            {"key": "n", "meta": True},
            {"key": "f", "ctrl": True},  # the cross-platform modifier
        ],
    )
    kl = dom["keylog"]
    assert [(k["key"], k["meta"], k["ctrl"]) for k in kl] == [
        ("n", True, False),
        ("f", False, True),
    ]
    assert all(k["prevented"] for k in kl)
    # Cmd-N: the create panel is open (the #task-new-open parity).
    assert dom["create"]["visible"] is True
    assert dom["state"]["view"] == "create"
    # Ctrl-F: the search dialog open + the text box focused.
    assert dom["taskSearch"]["visible"] is True
    assert dom["active"]["ref"] == "task-filter-text"


@requires_node
async def test_shortcut_opens_settings_silently(tmp_path: Path) -> None:
    # Cmd/Ctrl-S opens the settings screen — the #settings-open parity,
    # preventDefaulted like every shortcut branch. (A run of its own:
    # opening one overlay collapses the others — the create panel
    # included — so the three surfaces cannot share one dump.)
    dom = run_webui(
        tmp_path,
        routes=settings_routes(),
        sequence=[
            {"op": {"op": "wireForms"}},
            {"key": "s", "meta": True},
            {"wait": 50},  # the settings screen's reads settle
        ],
    )
    kl = dom["keylog"]
    assert [(k["key"], k["meta"], k["ctrl"]) for k in kl] == [("s", True, False)]
    assert all(k["prevented"] for k in kl)
    assert dom["settings"]["visible"] is True
    for path in ("/settings", "/settings/models"):
        assert calls_to(dom, "GET", f"^{re.escape(path)}$")


@requires_node
async def test_shortcut_keys_do_not_hijack_other_mod_combos(tmp_path: Path) -> None:
    # Only n/f/s are ours: other Cmd-combos (Cmd-T/Cmd-W live in
    # tabs.js's capture listener) fall through unhandled — the webui
    # keydown handler neither preventDefaults nor opens anything.
    dom = run_webui(
        tmp_path,
        routes=settings_routes(),
        sequence=[
            {"op": {"op": "wireForms"}},
            {"key": "t", "meta": True},
            {"key": "w", "ctrl": True},
            {"key": "k", "meta": True},
        ],
    )
    kl = dom["keylog"]
    assert len(kl) == 3
    assert all(k["prevented"] is False for k in kl)
    assert dom["create"]["visible"] is False
    assert dom["taskSearch"]["visible"] is False
    assert dom["settings"]["visible"] is False


async def test_ws_events_patch_a_filtered_list(tmp_path: Path) -> None:
    # With a kind filter active, the live WS feed still patches the
    # list correctly: a task_created OUTSIDE the filter is merged into
    # the state but NOT rendered; a task_status that moves an existing
    # task OUT of the filter hides it; a matching one keeps updating in
    # place. A filter reset reveals the hidden/merged ones.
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
                r"^/tasks\?kind=bug$",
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
            {"op": {"op": "openTaskSearch"}},
            {"filter": {"id": "task-filter-kind", "value": "bug"}},
            # a new BUG task: matches the filter → appears
            {"frame": frame("task_created", task="t4", title="Delta", kind="bug")},
            # a new FEATURE task: outside the kind filter → merged, not rendered
            {
                "frame": frame(
                    "task_created", task="t5", title="Epsilon", kind="feature"
                )
            },
            # t2 moves queued → active: with the status dimension being
            # the category grouping now, it is NOT hidden — it re-renders
            # into the «active» category (only the kind filter hides).
            {"frame": frame("task_status", task="t2", old="queued", status="active")},
        ],
    )
    assert [line_of(r)["children"][1]["text"] for r in rows_of(dom)] == [
        "#t1",
        "#t4",
        "#t2",
    ]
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
                r"^/tasks\?kind=bug$",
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
            {"op": {"op": "openTaskSearch"}},
            {"filter": {"id": "task-filter-kind", "value": "bug"}},
            {"op": {"op": "closeTaskSearch"}},
            {"settle": True},  # the close's unfiltered refetch lands
        ],
    )
    assert [line_of(r)["children"][1]["text"] for r in rows_of(dom2)] == [
        "#t1",
        "#t2",
        "#t3",
    ]
    assert [c["path"] for c in dom2["calls"]] == [
        "/tasks?kind=bug",
        "/tasks",
    ]


async def test_filtered_empty_result_shows_empty_state(tmp_path: Path) -> None:
    # An empty SIDEBAR-filtered result (the server-side kind param)
    # renders an explicit empty-state row; the dialog's text query is
    # its private dimension — it empties only the dialog's result list,
    # never the sidebar; a plain empty backlog (no filters) stays
    # silent, as before.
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
                r"^/tasks\?kind=bug$",
                json_={"tasks": []},
            ),
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "wireForms"}},
            {"op": {"op": "openTaskSearch"}},
            {"filter": {"id": "task-filter-kind", "value": "bug"}},
        ],
    )
    (empty,) = rows_of(dom)
    assert empty["class"] == "tasks-empty"
    assert empty["text"] == "no tasks match the filters"
    # the text query never narrows the sidebar: no empty-state row, the
    # full list stays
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
            {"op": {"op": "openTaskSearch"}},
            {"filter": {"id": "task-filter-text", "value": "zzz"}},
        ],
    )
    (row,) = rows_of(dom)
    assert line_of(row)["children"][1]["text"] == "#t1"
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


# -- transcript feed fixtures (the main timeline's history base) ---------------------


def transcript_payload(
    task_id: str,
    messages: list[dict[str, Any]],
    events: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """A §5 `GET /tasks/{id}/messages` payload: the serialized
    ModelMessages exactly as the transcript sidecar stores them, plus
    the task's recorded service/lifecycle events (``Task.events``)."""
    payload: dict[str, Any] = {"task": task_id, "messages": messages}
    if events is not None:
        payload["events"] = events
    return payload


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


@requires_node
async def test_history_block_toggle_survives_timeline_rebuild(
    tmp_path: Path,
) -> None:
    # The history view renders the transcript as settled blocks; a
    # collapsed-state toggle of a history reasoning block survives a
    # renderTimeline rebuild (the blockOpen map keys it by block id —
    # transcript ids are task-scoped, so tasks don't cross-toggle).
    dom = run_webui(
        tmp_path,
        routes=[
            route("GET", r"^/tasks/t1$", json_={"todos": []}),
            route(
                "GET",
                r"^/tasks/t1/messages$",
                json_=transcript_payload("t1", serialized_transcript()),
            ),
        ],
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "mergeTask", "args": [task_summary_payload("t1", "Alpha")]}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"wait": 0},
            {"clickBlock": "reasoning"},
            # a refetch rebuilds the whole timeline (transcript + live tail)
            {"op": {"op": "loadViewedTranscript", "args": []}},
        ],
    )
    blocks = timeline_blocks(dom)
    reasoning = [b for b in blocks if " reasoning " in f" {b['class']} "]
    assert len(reasoning) == 1
    assert reasoning[0]["class"] == "block reasoning begun finished collapsible open"
    title, preview, stamp = reasoning[0]["children"][0]["children"]
    assert title["text"] == "thinking"
    # the block is OPEN: the preview stays empty (the full text lives
    # in the body — the head row is visible in both states)
    assert preview["text"] == ""
    # the timestamp sits in its own right-edge span
    assert stamp["class"] == "block-time"
    assert stamp["text"] == "10:01"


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
    (call,) = [
        c
        for c in dom["calls"]
        if c["method"] == "GET"
        and not c["path"].endswith("/messages")
        and not c["path"].endswith("/header")
    ]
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
async def test_todo_panel_hidden_for_task_without_todos(
    tmp_path: Path,
) -> None:
    # A task with an empty checklist (e.g. a non-feature kind that never
    # got todos) hides the panel entirely — no "todos 0/0" shell, no
    # empty-state row. The panel appears with the FIRST todo.
    dom = run_webui(
        tmp_path,
        routes=[route("GET", r"^/tasks/t2$", json_=task_detail_payload("t2", []))],
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "selectTask", "args": ["t2"]}},
            {"wait": 0},
        ],
    )
    assert dom["todos"]["visible"] is False
    assert todo_rows(dom) == []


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
    assert [
        c["path"]
        for c in gets
        if not c["path"].endswith("/messages") and not c["path"].endswith("/header")
    ] == [
        "/tasks/t1",
        "/tasks/t1",
    ]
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
    assert [
        c["path"]
        for c in gets
        if not c["path"].endswith("/messages") and not c["path"].endswith("/header")
    ] == ["/tasks/t1"]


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
    assert [
        c["path"]
        for c in gets
        if not c["path"].endswith("/messages") and not c["path"].endswith("/header")
    ] == [
        "/tasks/t1",
        "/tasks/t1",
    ]
    # the main timeline fetched its base on the selection and refetched
    # it on the status transition
    assert [c["path"] for c in gets if c["path"].endswith("/messages")] == [
        "/tasks/t1/messages",
        "/tasks/t1/messages",
    ]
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
    # A failed GET never kills the run: the error lands in the toast
    # channel; with the checklist unknown the panel stays hidden (the
    # empty-checklist visibility rule).
    dom = run_webui(
        tmp_path,
        routes=[route("GET", r"^/tasks/t1$", status=500, json_={"error": "boom"})],
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"wait": 0},
        ],
    )
    assert dom["todos"]["visible"] is False
    (toast,) = dom["toasts"]
    assert toast["class"] == "toast error"
    assert toast["children"][0]["text"] == "todos failed"
    assert toast["children"][1]["text"] == "boom"


# -- main timeline (the selected task's history view) ---------------------------------


def timeline_blocks(dom: dict[str, Any]) -> list[dict[str, Any]]:
    """The rendered main-timeline articles (#timeline children)."""
    return dom["timeline"]["children"]


@requires_node
async def test_select_task_shows_history_in_main_timeline(tmp_path: Path) -> None:
    # THE BUG: clicking a task in the sidebar used to leave #timeline
    # empty (or showing an unrelated run). Now the selection loads the
    # task's persistent transcript over the EXISTING messages endpoint
    # and renders it as settled blocks in the main window.
    dom = run_webui(
        tmp_path,
        routes=[
            route("GET", r"^/tasks/t1$", json_=task_detail_payload("t1", [])),
            route(
                "GET",
                r"^/tasks/t1/messages$",
                json_=transcript_payload("t1", serialized_transcript()),
            ),
        ],
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "mergeTask", "args": [task_summary_payload("t1", "Alpha")]}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"wait": 0},
        ],
    )
    assert dom["state"]["viewTask"] == "t1"
    blocks = timeline_blocks(dom)
    assert [b["class"] for b in blocks] == [
        "block user begun finished",
        "block reasoning begun finished collapsible collapsed",
        "block assistant begun finished",
        "block tool_call begun finished collapsible collapsed",
    ]
    # the head is now structured: name, (collapsed) preview, right-edge
    # stamp — for the collapsible kinds only; the assistant block is
    # headless plain text, the user block's head is the starter's:
    # task title + clock chip (still no "USER" label)
    titled = [
        b
        for b in blocks
        if not b["class"].startswith(("block assistant", "block user"))
    ]
    assert [b["children"][0]["children"][0]["text"] for b in titled] == [
        "thinking",
        "tool call",
    ]
    stamps = [b["children"][0]["children"][-1]["text"] for b in titled]
    assert stamps == ["10:01", "10:01"]
    # the user block's head: the task title (the starter message) + time
    (utitle, ustamp) = blocks[0]["children"][0]["children"]
    assert utitle["class"] == "block-title"
    assert utitle["text"] == "Alpha"
    assert ustamp["class"] == "block-time"
    assert ustamp["text"] == "10:00"
    assert blocks[0]["children"][1]["text"] == "fix the bug"
    assert blocks[2]["children"][0]["text"] == "Looking into it"
    assert blocks[2]["children"][0]["class"] == "block-text"
    # the failed-fetch paths of other panels stay quiet on success
    assert dom["toasts"] == []


@requires_node
async def test_transcript_system_events_render_in_timeline(tmp_path: Path) -> None:
    # The task's recorded service/lifecycle events (the "events" array
    # of GET /tasks/{id}/messages — Task.events) join the transcript
    # entries in the history timeline as muted "system" blocks with a
    # label-less head strip (clock chip only — the "event" title is
    # dropped, app.js handle()), interleaved chronologically with the
    # transcript roles.
    dom = run_webui(
        tmp_path,
        routes=[
            route("GET", r"^/tasks/t1$", json_=task_detail_payload("t1", [])),
            route(
                "GET",
                r"^/tasks/t1/messages$",
                json_=transcript_payload(
                    "t1",
                    serialized_transcript(),
                    events=[
                        {
                            "at": "2026-12-16T10:00:30+00:00",
                            "kind": "system",
                            "text": "run aborted",
                        },
                        {
                            "at": "2026-12-16T10:02:00+00:00",
                            "kind": "workflow",
                            "text": "merge prepared",
                        },
                    ],
                ),
            ),
        ],
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"wait": 0},
        ],
    )
    blocks = timeline_blocks(dom)
    kinds = [b["class"].split()[1] for b in blocks]
    # 10:00 user prompt → 10:00:30 event → 10:01 node → 10:02 event.
    assert kinds == [
        "user",
        "system",
        "reasoning",
        "assistant",
        "tool_call",
        "system",
    ]
    system = [b for b in blocks if b["class"] == "block system begun finished"]
    assert len(system) == 2
    # The head strip: no title text, only the clock-time chip (HH:MM,
    # the same granularity every other block shows).
    for block, (stamp, text) in zip(
        system,
        [
            ("10:00", "run aborted"),
            ("10:02", "merge prepared"),
        ],
    ):
        head = block["children"][0]
        assert head["class"] == "block-head"
        assert [c["class"] for c in head["children"]] == ["block-time"]
        assert head["children"][0]["text"] == stamp
        assert block["children"][-1]["text"] == text


@requires_node
async def test_timeline_unknown_entry_role_degrades_not_crashes(
    tmp_path: Path,
) -> None:
    # Forward compat: an entry role the renderer does not know (a future
    # server-side feed addition the extractActivity mirror has not
    # caught up with) must not crash the render — it degrades to the
    # plain assistant block via the TRANSCRIPT_KIND fallback, with the
    # raw role string as the head label.
    dom = run_webui(
        tmp_path,
        view_task="t1",
        final_transcript=[
            {"at": "10:00", "role": "hologram", "text": "from the future"},
            {"at": "10:01", "role": "system", "text": "a known system entry"},
        ],
    )
    blocks = timeline_blocks(dom)
    assert [b["class"] for b in blocks] == [
        "block assistant begun finished",
        "block system begun finished",
    ]
    # the unknown role renders headless plain text, body intact...
    assert blocks[0]["children"][0]["text"] == "from the future"
    # ...and the known system entry keeps its head strip — label-less
    # now (the "event" title is dropped), the clock chip is the sole
    # head child.
    head = blocks[1]["children"][0]
    assert [c["class"] for c in head["children"]] == ["block-time"]
    assert head["children"][0]["text"] == "10:01"
    assert blocks[1]["children"][-1]["text"] == "a known system entry"


@requires_node
async def test_select_task_without_history_shows_empty_state(tmp_path: Path) -> None:
    # A task with no recorded history renders the explicit empty state,
    # not a silent void (and a failed history fetch degrades silently —
    # the timeline is a viewer, not a control op).
    dom = run_webui(
        tmp_path,
        routes=[
            route("GET", r"^/tasks/t1/messages$", json_={"task": "t1", "messages": []})
        ],
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"wait": 0},
        ],
    )
    (block,) = timeline_blocks(dom)
    # the empty state is kind "assistant" → headless plain text; the
    # message itself stays readable without a "history" head
    assert block["class"].startswith("block assistant")
    assert block["children"][0]["text"] == "(no recorded history)"

    dom = run_webui(
        tmp_path,
        routes=[
            route("GET", r"^/tasks/t1$", json_=task_detail_payload("t1", [])),
            route("GET", r"^/tasks/t1/messages$", status=500, json_={"error": "boom"}),
        ],
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"wait": 0},
        ],
    )
    # the failed fetch degrades silently — the view keeps the empty
    # state the selection rendered (no error toast: the timeline is a
    # viewer, not a control op)
    (block,) = timeline_blocks(dom)
    assert block["children"][0]["text"] == "(no recorded history)"
    assert dom["toasts"] == []


@requires_node
async def test_viewed_task_live_frames_append_below_history(tmp_path: Path) -> None:
    # While the task's view is open its run streams live: block frames
    # render below the transcript (persist-at-node-boundary means the
    # in-flight node is not in the fetched transcript — no overlap).
    dom = run_webui(
        tmp_path,
        routes=[
            route("GET", r"^/tasks/t1$", json_=task_detail_payload("t1", [])),
            route(
                "GET",
                r"^/tasks/t1/messages$",
                json_=transcript_payload("t1", serialized_transcript()),
            ),
        ],
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"wait": 0},
            {
                "frame": frame(
                    "block_new", task="t1", epoch=7, block="b1", kind="reasoning"
                )
            },
            {
                "frame": frame(
                    "block_append", task="t1", epoch=7, block="b1", text="stream"
                )
            },
            {"wait": 0},
        ],
    )
    blocks = timeline_blocks(dom)
    assert [b["class"] for b in blocks[:4]] == [
        "block user begun finished",
        "block reasoning begun finished collapsible collapsed",
        "block assistant begun finished",
        "block tool_call begun finished collapsible collapsed",
    ]
    live = blocks[4]
    assert live["class"] == "block reasoning collapsible collapsed"
    assert live["children"][1]["text"] == "stream"
    assert dom["state"]["epoch"] == 7

    # Frames of ANOTHER task (a parallel run) are dropped: the viewed
    # timeline renders only the selected task's stream.
    dom = run_webui(
        tmp_path,
        routes=[
            route("GET", r"^/tasks/t1$", json_=task_detail_payload("t1", [])),
            route(
                "GET",
                r"^/tasks/t1/messages$",
                json_=transcript_payload("t1", serialized_transcript()),
            ),
        ],
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"wait": 0},
            {
                "frame": frame(
                    "block_new", task="t2", epoch=1, block="b9", kind="reasoning"
                )
            },
            {
                "frame": frame(
                    "block_append", task="t2", epoch=1, block="b9", text="foreign"
                )
            },
            {"wait": 0},
        ],
    )
    assert len(timeline_blocks(dom)) == 4
    assert dom["state"]["blocks"] == []


@requires_node
async def test_selection_switch_swaps_timeline_history(tmp_path: Path) -> None:
    # Selecting another task replaces the history (and each task's
    # transcript is fetched once per selection).
    dom = run_webui(
        tmp_path,
        routes=[
            route("GET", r"^/tasks/t1$", json_=task_detail_payload("t1", [])),
            route(
                "GET",
                r"^/tasks/t1/messages$",
                json_={"task": "t1", "messages": []},
            ),
            route(
                "GET",
                r"^/tasks/t2/messages$",
                json_=transcript_payload("t2", serialized_transcript()),
            ),
        ],
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"wait": 0},
            {"op": {"op": "selectTask", "args": ["t2"]}},
            {"wait": 0},
        ],
    )
    assert dom["state"]["viewTask"] == "t2"
    blocks = timeline_blocks(dom)
    assert len(blocks) == 4
    assert blocks[0]["children"][1]["text"] == "fix the bug"
    messages = [c["path"] for c in dom["calls"] if c["path"].endswith("/messages")]
    assert messages == ["/tasks/t1/messages", "/tasks/t2/messages"]

    # Re-selecting the task whose view is already open is a no-op (no
    # refetch — the transcript + live tail is already complete).
    dom = run_webui(
        tmp_path,
        routes=[
            route("GET", r"^/tasks/t1$", json_=task_detail_payload("t1", [])),
            route(
                "GET",
                r"^/tasks/t1/messages$",
                json_={"task": "t1", "messages": []},
            ),
        ],
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"wait": 0},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"wait": 0},
        ],
    )
    messages = [c["path"] for c in dom["calls"] if c["path"].endswith("/messages")]
    assert messages == ["/tasks/t1/messages"]


@requires_node
async def test_viewed_task_status_transition_reloads_timeline(tmp_path: Path) -> None:
    # A status transition of the viewed task (a run started or settled)
    # rebuilds the view on a FRESH transcript: the nodes the live view
    # showed as blocks are now persisted, so the blocks are dropped and
    # the history refetched — no duplicated nodes.
    dom = run_webui(
        tmp_path,
        routes=[
            route("GET", r"^/tasks/t1$", json_=task_detail_payload("t1", [])),
            route(
                "GET",
                r"^/tasks/t1/messages$",
                nth=1,
                json_={"task": "t1", "messages": []},
            ),
            route(
                "GET",
                r"^/tasks/t1/messages$",
                nth=2,
                json_=transcript_payload("t1", serialized_transcript()),
            ),
        ],
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"wait": 0},
            # the run streams a node while the view is open...
            {
                "frame": frame(
                    "block_new", task="t1", epoch=3, block="b1", kind="assistant"
                )
            },
            {
                "frame": frame(
                    "block_append", task="t1", epoch=3, block="b1", text="live"
                )
            },
            # ...then the run settles: fresh transcript replaces the block.
            {
                "frame": frame(
                    "task_status", task="t1", status="completed", old="active"
                )
            },
            {"wait": 0},
        ],
    )
    blocks = timeline_blocks(dom)
    assert [b["class"] for b in blocks] == [
        "block user begun finished",
        "block reasoning begun finished collapsible collapsed",
        "block assistant begun finished",
        "block tool_call begun finished collapsible collapsed",
    ]
    assert dom["state"]["blocks"] == []
    # a non-transition status frame (same status) does not reload
    dom = run_webui(
        tmp_path,
        routes=[
            route("GET", r"^/tasks/t1$", json_=task_detail_payload("t1", [])),
            route(
                "GET",
                r"^/tasks/t1/messages$",
                json_={"task": "t1", "messages": []},
            ),
        ],
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"wait": 0},
            {"frame": frame("task_status", task="t1", status="active", old="active")},
            {"wait": 0},
        ],
    )
    messages = [c["path"] for c in dom["calls"] if c["path"].endswith("/messages")]
    assert messages == ["/tasks/t1/messages"]


@requires_node
async def test_view_reset_of_viewed_task_rebuilds_history(tmp_path: Path) -> None:
    # The viewed task's run switched generation (view_reset): the streamed
    # blocks are wiped, the transcript base is restored and refreshed; a
    # view_reset of ANOTHER task does not touch the open view.
    dom = run_webui(
        tmp_path,
        routes=[
            route("GET", r"^/tasks/t1$", json_=task_detail_payload("t1", [])),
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
                json_=transcript_payload("t1", serialized_transcript()),
            ),
        ],
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"wait": 0},
            {"frame": frame("view_reset", task="t2", epoch=9)},
            {"wait": 0},
        ],
    )
    # the foreign view_reset left the view untouched (one fetch so far)
    messages = [c["path"] for c in dom["calls"] if c["path"].endswith("/messages")]
    assert messages == ["/tasks/t1/messages"]
    assert len(timeline_blocks(dom)) == 4

    dom = run_webui(
        tmp_path,
        routes=[
            route("GET", r"^/tasks/t1$", json_=task_detail_payload("t1", [])),
            route(
                "GET",
                r"^/tasks/t1/messages$",
                json_=transcript_payload("t1", serialized_transcript()),
            ),
        ],
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"wait": 0},
            {"frame": frame("view_reset", task="t1", epoch=9)},
            {
                "frame": frame(
                    "block_new", task="t1", epoch=9, block="b2", kind="assistant"
                )
            },
            {
                "frame": frame(
                    "block_append", task="t1", epoch=9, block="b2", text="new run"
                )
            },
            {"wait": 0},
        ],
    )
    blocks = timeline_blocks(dom)
    assert [b["class"] for b in blocks[:4]] == [
        "block user begun finished",
        "block reasoning begun finished collapsible collapsed",
        "block assistant begun finished",
        "block tool_call begun finished collapsible collapsed",
    ]
    live = blocks[4]
    assert live["children"][0]["text"] == "new run"
    messages = [c["path"] for c in dom["calls"] if c["path"].endswith("/messages")]
    assert messages == ["/tasks/t1/messages", "/tasks/t1/messages"]


@requires_node
async def test_removed_viewed_task_clears_timeline(tmp_path: Path) -> None:
    # Removing the viewed task drops its history view (the default
    # current-run view resumes on the next frame).
    dom = run_webui(
        tmp_path,
        routes=[
            route("GET", r"^/tasks/t1$", json_=task_detail_payload("t1", [])),
            route(
                "GET",
                r"^/tasks/t1/messages$",
                json_=transcript_payload("t1", serialized_transcript()),
            ),
        ],
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"wait": 0},
            {"frame": frame("task_removed", task="t1")},
        ],
    )
    assert dom["state"]["viewTask"] is None
    assert timeline_blocks(dom) == []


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


def merge_progress_payload(phase: str = "prepare", **over: Any) -> dict[str, Any]:
    """A server `merge_progress` WS frame's payload (the stage rows plus
    the percent/ETA footer, computed from the persisted rolling timings)."""
    stages: list[dict[str, Any]] = [
        {
            "key": "worktree",
            "label": "worktree",
            "status": "done",
            "duration": 1.2,
            "ok": None,
            "skipped": False,
        },
        {
            "key": "merge",
            "label": "merge",
            "status": "running",
            "duration": None,
            "ok": None,
            "skipped": False,
        },
        {
            "key": "triage",
            "label": "triage",
            "status": "pending",
            "duration": None,
            "ok": None,
            "skipped": False,
        },
        {
            "key": "auto-resolve",
            "label": "auto-resolve",
            "status": "pending",
            "duration": None,
            "ok": None,
            "skipped": False,
        },
    ]
    if phase == "checks":
        stages = [
            {
                "key": "compile",
                "label": "compile",
                "status": "done",
                "duration": 0.5,
                "ok": True,
                "skipped": False,
            },
            {
                "key": "ruff",
                "label": "ruff check",
                "status": "running",
                "duration": None,
                "ok": None,
                "skipped": False,
            },
            {
                "key": "pyright",
                "label": "pyright",
                "status": "pending",
                "duration": None,
                "ok": None,
                "skipped": False,
            },
            {
                "key": "pytest",
                "label": "test suite",
                "status": "pending",
                "duration": None,
                "ok": None,
                "skipped": False,
            },
        ]
    payload: dict[str, Any] = {
        "phase": phase,
        "stages": stages,
        "current": "merge" if phase == "prepare" else "ruff",
        "percent": 40,
        "eta_seconds": 35.0,
        "finished": False,
        "ok": None,
    }
    payload.update(over)
    return payload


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


def merge_checks_payload(**over: Any) -> dict[str, Any]:
    """A POST …/merge/checks result payload (the funnel's four stages)."""
    payload: dict[str, Any] = {
        "task": "t1",
        "ok": False,
        "failed": ["test suite"],
        "report_path": "/p/.drcode/merge_reports/t1-verify.txt",
        "checks": [
            {
                "name": "compile",
                "ok": True,
                "skipped": False,
                "failed_tests": [],
                "output": "compile out",
            },
            {
                "name": "ruff",
                "ok": True,
                "skipped": False,
                "failed_tests": [],
                "output": "ruff out",
            },
            {
                "name": "pyright",
                "ok": True,
                "skipped": False,
                "failed_tests": [],
                "output": "pyright out",
            },
            {
                "name": "test suite",
                "ok": False,
                "skipped": False,
                "failed_tests": ["t1::test_x"],
                "output": "pytest out",
            },
        ],
    }
    payload.update(over)
    return payload


def merge_candidate_row(task: str, **over: Any) -> dict[str, Any]:
    """One row of GET /merge/candidates (the unmerged-branches sweep)."""
    row: dict[str, Any] = {
        "task": task,
        "title": "Fix " + task,
        "branch": "drcode/" + task,
        "base_branch": "main",
        "mode": "ff",
        "in_progress": False,
        "is_fast_forward": True,
    }
    row.update(over)
    return row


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


# -- the live progress panel (the merge_progress WS frames) ----------------------------


@requires_node
async def test_merge_progress_frames_update_the_progress_panel(
    tmp_path: Path,
) -> None:
    # The prepare run's stage stream: a mid-run frame paints the done /
    # running / pending stage lines plus the percent/ETA footer; frames
    # of OTHER tasks never touch the open screen.
    dom = run_webui(
        tmp_path,
        routes=MERGE_ROUTES,
        sequence=open_merge_seq(
            {"frame": frame("merge_progress", task="t1", **merge_progress_payload())},
            # another task's frame — ignored by the open screen
            {"frame": frame("merge_progress", task="t2", **merge_progress_payload())},
        ),
    )
    progress = dom["merge"]["progress"]
    assert progress["visible"] is True
    lines = [ln["text"] for ln in progress["lines"]]
    assert lines[0] == "Preparing merge:"
    assert lines[1] == "[ok] worktree  (1s)"
    assert lines[2] == "▸ merge…"
    assert lines[3] == "[ ] triage"
    assert lines[4] == "[ ] auto-resolve"
    assert lines[5] == "Preparing: 1/4 · 40% · ETA ~35s"
    assert dom["state"]["merge"]["progress"]["current"] == "merge"
    methods = [c["method"] for c in dom["calls"]]
    assert methods == ["GET", "GET"]  # the frames refetched NOTHING


@requires_node
async def test_merge_progress_final_frame_freezes_the_marks(
    tmp_path: Path,
) -> None:
    # The final prepare frame (finished): the reached stages freeze with
    # their durations, the never-reached ones are dropped by the server,
    # the footer keeps the percent but drops the ETA.
    dom = run_webui(
        tmp_path,
        routes=MERGE_ROUTES,
        sequence=open_merge_seq(
            {
                "frame": frame(
                    "merge_progress",
                    task="t1",
                    **merge_progress_payload(
                        stages=[
                            {
                                "key": "worktree",
                                "label": "worktree",
                                "status": "done",
                                "duration": 0.4,
                                "ok": None,
                                "skipped": False,
                            },
                            {
                                "key": "merge",
                                "label": "merge",
                                "status": "done",
                                "duration": 12.0,
                                "ok": None,
                                "skipped": False,
                            },
                        ],
                        current=None,
                        percent=100,
                        eta_seconds=0.0,
                        finished=True,
                        ok=True,
                    ),
                )
            },
        ),
    )
    lines = [ln["text"] for ln in dom["merge"]["progress"]["lines"]]
    assert lines[1:] == [
        "[ok] worktree  (0s)",
        "[ok] merge  (12s)",
        "Preparing: 2/2 · 100%",
    ]


@requires_node
async def test_merge_progress_failed_prepare_marks_the_stages_failed(
    tmp_path: Path,
) -> None:
    # A failed prepare paints the done stages [FAILED] (the TUI panel's
    # prepare rule), the footer keeps the counts.
    dom = run_webui(
        tmp_path,
        routes=MERGE_ROUTES,
        sequence=open_merge_seq(
            {
                "frame": frame(
                    "merge_progress",
                    task="t1",
                    **merge_progress_payload(
                        stages=[
                            {
                                "key": "merge",
                                "label": "merge",
                                "status": "done",
                                "duration": 3.0,
                                "ok": None,
                                "skipped": False,
                            },
                        ],
                        current=None,
                        percent=100,
                        eta_seconds=0.0,
                        finished=True,
                        ok=False,
                    ),
                )
            },
        ),
    )
    lines = dom["merge"]["progress"]["lines"]
    assert lines[1]["text"] == "[FAILED] merge  (3s)"
    assert "done-failed" in lines[1]["class"]


@requires_node
async def test_merge_state_frame_clears_the_progress_panel(
    tmp_path: Path,
) -> None:
    # A snapshot transition (the post-mutation merge_state frame)
    # supersedes the live progress: the panel hides.
    dom = run_webui(
        tmp_path,
        routes=MERGE_ROUTES,
        sequence=open_merge_seq(
            {"frame": frame("merge_progress", task="t1", **merge_progress_payload())},
            {"frame": frame("merge_state", **merge_snapshot())},
        ),
    )
    assert dom["merge"]["progress"]["visible"] is False


# -- the check-details viewer (the TUI CheckDetailsScreen parity) ------------------------


@requires_node
async def test_check_details_open_close_and_select(tmp_path: Path) -> None:
    # The checks result's per-stage rows: clicking one opens its raw
    # output (title = [i/n] name: verdict), the × closes without
    # touching anything; another row's click re-points the viewer.
    dom = run_webui(
        tmp_path,
        routes=[
            *MERGE_ROUTES,
            route("POST", r"^/tasks/t1/merge/checks$", json_=merge_checks_payload()),
        ],
        sequence=open_merge_seq(
            {"op": {"op": "runChecks", "args": ["t1"]}},
            # the FIRST clickable check row (compile) — the walk order
            {"clickIn": {"id": "merge-checks-result", "op": "merge-check-open"}},
        ),
    )
    details = dom["merge"]["checkDetails"]
    assert details["visible"] is True
    assert details["title"] == "[1/4] compile: ok"
    assert details["output"] == "compile out"
    # Re-point to the failing last check, then close.
    dom = run_webui(
        tmp_path,
        routes=[
            *MERGE_ROUTES,
            route("POST", r"^/tasks/t1/merge/checks$", json_=merge_checks_payload()),
        ],
        sequence=open_merge_seq(
            {"op": {"op": "runChecks", "args": ["t1"]}},
            {
                "clickIn": {
                    "id": "merge-checks-result",
                    "op": "merge-check-open",
                    "match": {"index": 3},
                }
            },
            {"click": "merge-check-details-close"},
        ),
    )
    details = dom["merge"]["checkDetails"]
    assert details["visible"] is False
    # The rows carry the open actions (the mouse-driven screen's affordance).
    rows = dom["merge"]["checks"]["children"]
    assert [r["action"]["index"] for r in rows[1:]] == [0, 1, 2, 3]


@requires_node
async def test_run_checks_clears_the_streamed_progress(tmp_path: Path) -> None:
    # While the funnel streams its frames the progress panel shows; the
    # POST result replaces it (progress hidden, the result rows in).
    dom = run_webui(
        tmp_path,
        routes=[
            *MERGE_ROUTES,
            route("POST", r"^/tasks/t1/merge/checks$", json_=merge_checks_payload()),
        ],
        sequence=open_merge_seq(
            {
                "frame": frame(
                    "merge_progress", task="t1", **merge_progress_payload("checks")
                )
            },
            {"op": {"op": "runChecks", "args": ["t1"]}},
        ),
    )
    assert dom["merge"]["progress"]["visible"] is False
    checks = dom["merge"]["checks"]["children"]
    assert checks[0]["text"] == "checks failed"
    assert checks[1]["text"] == "✓ compile"
    assert checks[4]["text"] == "✗ test suite (1 failed)"


# -- the unmerged-branches list (the TUI Ctrl+M parity) --------------------------------


def candidates_seq(*extra: dict[str, Any]) -> list[dict[str, Any]]:
    """wireForms + the toolbar's merge entry click — the candidates
    sweep prefix."""
    return [
        {"op": {"op": "wireForms"}},
        {"click": "tb-merge"},
        *extra,
    ]


@requires_node
async def test_merge_entry_single_candidate_opens_the_screen(
    tmp_path: Path,
) -> None:
    # Exactly one candidate: straight into its merge screen — the list
    # would be a pointless extra click (the TUI Ctrl+M rule).
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/merge/candidates$",
                json_={"candidates": [merge_candidate_row("t7")]},
            ),
            route("GET", r"^/tasks/t7/merge$", json_=merge_snapshot("t7")),
            route(
                "GET",
                r"^/tasks/t7/merge/files$",
                json_={
                    **merge_snapshot("t7"),
                    "source": "worktree",
                    "files": [],
                },
            ),
        ],
        sequence=candidates_seq({"wait": 0}),
    )
    assert dom["merge"]["visible"] is True
    assert dom["merge"]["title"] == "merge #t7"
    assert dom["state"]["mergeTask"] == "t7"
    assert dom["merge"]["candidates"]["visible"] is False
    gets = [c["path"] for c in dom["calls"] if c["method"] == "GET"]
    assert gets[0] == "/merge/candidates"


@requires_node
async def test_merge_entry_two_candidates_open_the_list(tmp_path: Path) -> None:
    # Several candidates: the list screen — one row per task with its
    # branch pair and merge state; a row's click opens THAT task's
    # merge screen (and collapses the list).
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/merge/candidates$",
                json_={
                    "candidates": [
                        merge_candidate_row("t7"),
                        merge_candidate_row(
                            "t8", mode="conflict", is_fast_forward=False
                        ),
                    ]
                },
            ),
            route("GET", r"^/tasks/t8/merge$", json_=merge_snapshot("t8")),
            route(
                "GET",
                r"^/tasks/t8/merge/files$",
                json_={**merge_snapshot("t8"), "source": "worktree", "files": []},
            ),
        ],
        sequence=candidates_seq({"wait": 0}),
    )
    assert dom["merge"]["visible"] is False
    cands = dom["merge"]["candidates"]
    assert cands["visible"] is True
    rows = cands["list"]["children"]
    assert [r["action"]["task"] for r in rows] == ["t7", "t8"]
    assert rows[0]["children"][0]["text"] == "#t7 Fix t7"
    assert rows[0]["children"][1]["text"] == "drcode/t7 ← main"
    assert rows[0]["children"][2]["text"] == "ready — merge into main (ff-only)"
    assert rows[1]["children"][2]["text"] == "conflict — needs resolution"
    assert "conflict" in rows[1]["class"]

    # A row's click opens THAT task's screen.
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/merge/candidates$",
                json_={
                    "candidates": [
                        merge_candidate_row("t7"),
                        merge_candidate_row(
                            "t8", mode="conflict", is_fast_forward=False
                        ),
                    ]
                },
            ),
            route("GET", r"^/tasks/t8/merge$", json_=merge_snapshot("t8")),
            route(
                "GET",
                r"^/tasks/t8/merge/files$",
                json_={**merge_snapshot("t8"), "source": "worktree", "files": []},
            ),
        ],
        sequence=candidates_seq(
            {"wait": 0},
            {
                "clickIn": {
                    "id": "merge-candidates-list",
                    "op": "merge-candidate",
                    "match": {"task": "t8"},
                }
            },
            {"wait": 0},
        ),
    )
    assert dom["merge"]["visible"] is True
    assert dom["merge"]["title"] == "merge #t8"
    assert dom["state"]["mergeTask"] == "t8"
    assert dom["merge"]["candidates"]["visible"] is False


@requires_node
async def test_merge_entry_no_candidates_toasts(tmp_path: Path) -> None:
    dom = run_webui(
        tmp_path,
        routes=[
            route("GET", r"^/merge/candidates$", json_={"candidates": []}),
        ],
        sequence=candidates_seq({"wait": 0}),
    )
    assert dom["merge"]["visible"] is False
    assert dom["merge"]["candidates"]["visible"] is False
    (toast,) = dom["toasts"]
    assert toast["children"][0]["text"] == "nothing to merge"


@requires_node
async def test_merge_entry_candidates_close_returns_to_the_run_view(
    tmp_path: Path,
) -> None:
    dom = run_webui(
        tmp_path,
        routes=[
            route(
                "GET",
                r"^/merge/candidates$",
                json_={
                    "candidates": [
                        merge_candidate_row("t7"),
                        merge_candidate_row("t8"),
                    ]
                },
            ),
        ],
        sequence=candidates_seq(
            {"wait": 0},
            {"click": "merge-candidates-close"},
        ),
    )
    assert dom["merge"]["candidates"]["visible"] is False
    assert dom["state"]["view"] == "run"


# -- settings screen (S4) ---------------------------------------------------------------


def settings_payload(**over: Any) -> dict[str, Any]:
    """A masked GET /settings dump: the fields the settings screen edits
    (the token arrives pre-masked — the server masks a non-empty
    secret)."""
    payload: dict[str, Any] = {
        "completed_retention": "7",
        "verification": "tester",
        "git_policy": {"tester": "local", "research": "local"},
        "task_isolation": "off",
        "agent_creates_drafts": False,
        "generate_task_titles": False,
        "max_dev_rounds": 3,
        "parallel_tasks": 1,
        "esc_abort": "double_press",
        "subagents_coder": 0,
        "subagents_researcher": 0,
        "web_fetch_mode": "off",
        "web_fetch_allow_hosts": [],
        "web_fetch_block_hosts": [],
        "code_index_mode": "off",
        "principles_mode": "auto",
        "isolation_start_branch": "",
        "parallel_testers": 1,
        "worktree_removal": "on_delete",
        "worktree_snapshot": "only-if-no-commits",
        "keep_awake": True,
        "mcp_enabled": False,
        "hard_sandbox": False,
        "local_network_allow": [],
        "eviction_hint": False,
        "auto_context_unloading": False,
        "todo_tail": False,
        "background_compaction": False,
        "thinking_keep_recent_turns": 0,
        "compaction_resume_min_tokens": 0,
        "stall_nudge": "30",
        "tool_batch_limit": 8,
        "task_sizer": "off",
        "redact_secrets_on_completion": True,
        "skills_enabled": {"coder": ["review"]},
        "github_enabled": False,
        "github_token": "secret-token",
        "github_repo": "",
        "github_sync_interval": "1",
        "notifications_enabled": False,
        "ntfy_topic": "",
        "voice_api_key": "",
        # the voice section (the key is pre-masked server-side; empty
        # here = unset, the client must be able to tell)
        "voice_api_url": "https://provider.ru/v1",
        "voice_asr_model": "gigaam_rnnt_v3_e2e",
        "voice_tts_model": "",
        "voice_tts_voice": "",
        "voice_tts_completed": False,
        "voice_tts_tester_failed": True,
        "voice_tts_queue_empty": False,
        "voice_tts_clarification": False,
        "voice_language": "ru",
    }
    payload.update(over)
    return payload


def models_payload(**over: Any) -> dict[str, Any]:
    """A GET /settings/models projection: every role slot unset, no
    customs, no overrides."""
    payload: dict[str, Any] = {
        "slots": {
            role: None
            for role in (
                "coding",
                "research",
                "tester",
                "compaction",
                "resolver",
                "subagent",
            )
        },
        "customs": {},
        "role_max_tokens": {},
        "role_request_timeout": {},
        "role_reasoning_effort": {},
        "split_giant_prompt": False,
    }
    payload.update(over)
    return payload


def goal_payload(
    goal_id: str = "g1", title: str = "Road", **over: Any
) -> dict[str, Any]:
    """One goal of the /goals display tree (children nested)."""
    payload: dict[str, Any] = {
        "id": goal_id,
        "title": title,
        "description": "desc",
        "notes": "notes",
        "type": "goal",
        "status": "active",
        "parent_id": None,
        "created_at": None,
        "updated_at": None,
        "children": [],
    }
    payload.update(over)
    return payload


def principle_payload(pid: str = "0c5910b6", **over: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": pid,
        "title": "Principle",
        "body": "rule text",
        "status": "accepted",
        "updated_at": None,
    }
    payload.update(over)
    return payload


def providers_payload(**over: Any) -> dict[str, Any]:
    """A masked GET /settings/providers dump: one provider with one
    model (the key arrives pre-masked — the server masks a non-empty
    key)."""
    payload: dict[str, Any] = {
        "providers": [
            {
                "name": "local",
                "base_url": "http://localhost:8080/v1",
                "api_key": "***",
                "health_check_url": "",
                "extra_body": {},
                "max_parallel_requests": 0,
                "models": [
                    {
                        "id": "qwen3-coder-30b",
                        "max_context_tokens": 131072,
                        "max_tokens": None,
                        "compaction_threshold": None,
                        "favorite": 0,
                        "reasoning_effort": None,
                        "thinking_budget": None,
                        "price_prompt": None,
                        "price_completion": None,
                        "price_cache_read": None,
                    }
                ],
            }
        ],
        "warning": None,
    }
    payload.update(over)
    return payload


def chains_payload(**over: Any) -> dict[str, Any]:
    """A GET /settings/chains projection: every chain-editable role
    unset, the per-role cap."""
    payload: dict[str, Any] = {
        "chains": {
            role: []
            for role in ("coding", "research", "tester", "compaction", "resolver")
        },
        "max": 3,
    }
    payload.update(over)
    return payload


def settings_routes(
    settings: dict[str, Any] | None = None,
    models: dict[str, Any] | None = None,
    goals: list[dict[str, Any]] | None = None,
    principles: list[dict[str, Any]] | None = None,
    providers: dict[str, Any] | None = None,
    chains: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """The settings modal's read routes (the project settings, the model
    slots, the user-level provider catalog + chains) + GET /principles
    and GET /goals (the standalone windows' and the sidebar's fetch)."""
    return [
        route("GET", r"^/settings/models$", json_=models or models_payload()),
        route("GET", r"^/settings/providers$", json_=providers or providers_payload()),
        route("GET", r"^/settings/chains$", json_=chains or chains_payload()),
        route("GET", r"^/goals$", json_={"goals": goals or [goal_payload()]}),
        route(
            "GET",
            r"^/principles$",
            json_={"principles": principles or [principle_payload()]},
        ),
        route("GET", r"^/settings$", json_=settings or settings_payload()),
    ]


OPEN_SEQ = [
    {"op": {"op": "wireForms"}},
    {"op": {"op": "openSettings"}},
]


def calls_to(dom: dict[str, Any], method: str, path_re: str) -> list[dict[str, Any]]:
    return [
        c
        for c in dom["calls"]
        if c["method"] == method and re.search(path_re, c["path"])
    ]


def node_by_id(node: dict[str, Any], node_id: str) -> dict[str, Any] | None:
    """The dumped DOM is a nested dict tree (the harness's dump()); this
    walks it for the one node carrying the id — the dynamically
    rendered models-tab inputs live only there."""
    if node.get("id") == node_id:
        return node
    for child in node.get("children", []):
        found = node_by_id(child, node_id)
        if found is not None:
            return found
    return None


def tree_text(node: dict[str, Any]) -> str:
    """The concatenated text of a dumped subtree (the shim stores
    textContent per node — a parent's is NOT derived from its children,
    so the walk concatenates)."""
    parts = [node.get("text") or ""]
    for child in node.get("children", []):
        parts.append(tree_text(child))
    return "".join(parts)


def field_value(node: dict[str, Any], node_id: str) -> Any:
    """The dumped .value of one dynamically rendered input (the
    not-found case is a hard assert — a missing id is the failure)."""
    found = node_by_id(node, node_id)
    assert found is not None, f"no element for id: {node_id}"
    return found.get("value")


def dirty_fields(dom: dict[str, Any]) -> list[str]:
    """The settings screen's static field ids carrying the dirty
    highlight class."""
    return [
        fid
        for fid, f in dom["settings"]["fields"].items()
        if "set-dirty" in (f["class"] or "")
    ]


async def test_settings_screen_opens_and_renders_all_groups(tmp_path: Path) -> None:
    dom = run_webui(tmp_path, sequence=OPEN_SEQ, routes=settings_routes())
    s = dom["settings"]
    assert s["visible"] is True
    # The two reads happened (goals/principles are NOT fetched here —
    # the registries live in the standalone windows), the TWELVE
    # sidebar groups exist and only the first pane is visible.
    for path in ("/settings", "/settings/models"):
        assert calls_to(dom, "GET", f"^{re.escape(path)}$")
    for path in ("/goals", "/principles"):
        assert not calls_to(dom, "GET", f"^{re.escape(path)}$")
    for group in (
        "tasks",
        "git",
        "limits",
        "subagents",
        "context",
        "skills",
        "github",
        "notify",
        "voice",
        "models-roles",
        "providers",
        "chains",
    ):
        if group == "tasks":
            assert s["tabs"][group]["btn"] == "active"
        else:
            assert s["tabs"][group]["btn"] == ""
        if group != "tasks":
            assert s["tabs"][group]["paneVisible"] is False
    assert s["tabs"]["tasks"]["paneVisible"] is True
    # The removed tabs left NO markup behind (the buttons, the panes,
    # the registry lists and the editor blocks are gone).
    assert s["removedTabGone"] is True
    # The goals window is NOT part of the settings modal — it stays
    # closed over an open settings screen.
    assert dom["goalsModal"]["visible"] is False
    # The tasks-group fields render the loaded dump, the token is masked.
    assert s["fields"]["set-completed_retention"]["value"] == "7"
    assert s["fields"]["set-verification"]["value"] == "tester"
    assert s["fields"]["set-max_dev_rounds"]["value"] == "3"
    assert s["fields"]["set-gp-tester"]["value"] == "local"


async def test_settings_sidebar_switch_walks_the_groups(tmp_path: Path) -> None:
    """Sidebar clicks switch the main part's group: exactly one pane
    visible at any time, the clicked entry accented — across several
    groups of different families (the pure client-side switch, never a
    refetch)."""
    dom = run_webui(
        tmp_path,
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "openSettings"}},
            {"op": {"op": "setSettingsTab", "args": ["git"]}},
            {"op": {"op": "setSettingsTab", "args": ["voice"]}},
            {"op": {"op": "setSettingsTab", "args": ["providers"]}},
            {"op": {"op": "setSettingsTab", "args": ["chains"]}},
        ],
        routes=settings_routes(),
    )
    s = dom["settings"]
    assert s["tabs"]["chains"]["paneVisible"] is True
    assert s["tabs"]["chains"]["btn"] == "active"
    assert sum(1 for t in s["tabs"].values() if t["paneVisible"]) == 1
    # the switch never refetches — only the open's two reads
    assert len(calls_to(dom, "GET", r"^/settings$")) == 1
    assert len(calls_to(dom, "GET", r"^/settings/models$")) == 1


async def test_settings_sidebar_group_panes_render_their_fields(
    tmp_path: Path,
) -> None:
    """Per-group pane exclusivity + the fields rendering: spot-checked
    for the git group (a split of the old project tab) and the voice
    group (the extracted standalone github block)."""
    dom = run_webui(
        tmp_path,
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "openSettings"}},
            {"op": {"op": "setSettingsTab", "args": ["git"]}},
        ],
        routes=settings_routes(),
    )
    s = dom["settings"]
    assert s["tabs"]["git"]["paneVisible"] is True
    assert s["tabs"]["git"]["btn"] == "active"
    assert s["tabs"]["tasks"]["paneVisible"] is False
    assert s["tabs"]["limits"]["paneVisible"] is False
    # the git fields render the dump
    assert s["fields"]["set-worktree_removal"]["value"] == "on_delete"

    dom = run_webui(
        tmp_path,
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "openSettings"}},
            {"op": {"op": "setSettingsTab", "args": ["voice"]}},
        ],
        routes=settings_routes(),
    )
    s = dom["settings"]
    assert s["tabs"]["voice"]["paneVisible"] is True
    assert s["tabs"]["github"]["paneVisible"] is False
    assert s["tabs"]["notify"]["paneVisible"] is False
    # the voice fields render the dump (the flattened standalone group)
    assert s["fields"]["set-voice_api_url"]["value"] == "https://provider.ru/v1"
    assert s["fields"]["set-voice_tts_completed"]["checked"] is False


async def test_settings_model_filter_narrows_provider_models(
    tmp_path: Path,
) -> None:
    """The providers group's substring filter (the TUI #mc-model-filter
    parity): a case-insensitive substring over the model ids narrows
    every provider's list per keystroke; clearing it restores the full
    list. The filter is view state — it never travels in a request."""
    dump = providers_payload()
    dump["providers"][0]["models"] = [
        {"id": "gpt-5", "max_context_tokens": 400000, "favorite": 1},
        {"id": "Qwen3-Coder-30B", "max_context_tokens": 131072},
        {"id": "deepseek-v3", "max_context_tokens": 64000},
    ]
    routes = settings_routes(providers=dump)
    dom = run_webui(
        tmp_path,
        sequence=CATALOG_OPEN
        + [{"filter": {"id": "settings-prov-filter", "value": "GPT"}}],
        routes=routes,
    )
    s = dom["settings"]
    # case-insensitive: "GPT" matches gpt-5 only (Qwen3/DeepSeek don't)
    assert field_value(s["providers"], "prov-0-model-0-id") == "gpt-5"
    assert node_by_id(s["providers"], "prov-0-model-1-id") is None
    assert node_by_id(s["providers"], "prov-0-model-2-id") is None
    # no request fired by the filter keystroke
    assert not calls_to(dom, "PUT", r"^/settings/providers$")

    # clearing the filter restores every row
    dom = run_webui(
        tmp_path,
        sequence=CATALOG_OPEN
        + [
            {"filter": {"id": "settings-prov-filter", "value": "gpt"}},
            {"filter": {"id": "settings-prov-filter", "value": ""}},
        ],
        routes=routes,
    )
    s = dom["settings"]
    assert field_value(s["providers"], "prov-0-model-0-id") == "gpt-5"
    assert field_value(s["providers"], "prov-0-model-1-id") == "Qwen3-Coder-30B"
    assert field_value(s["providers"], "prov-0-model-2-id") == "deepseek-v3"


async def test_settings_model_filter_no_match_hint(tmp_path: Path) -> None:
    """A filter matching nothing renders the explicit no-match hint
    inside the provider's model list (the list never silently
    empties), and the provider row itself keeps its connection
    fields."""
    dom = run_webui(
        tmp_path,
        sequence=CATALOG_OPEN
        + [{"filter": {"id": "settings-prov-filter", "value": "nope"}}],
        routes=settings_routes(),
    )
    texts = [tree_text(c) for c in dom["settings"]["providers"]["children"]]
    assert any("no models match" in t for t in texts)
    assert field_value(dom["settings"]["providers"], "prov-0-name") == "local"


@requires_node
async def test_sidebar_renders_queue_and_goals_sections(tmp_path: Path) -> None:
    """The sidebar's two named sections: the read-only «Goals" tree
    seeds itself from GET /goals at boot (the loadSidebarGoals op),
    renders one row per goal of the display tree (depth classes for
    the nesting), and a goals_changed WS frame patches it live — the
    same update the settings screen's editable copy receives."""
    nested = goal_payload(
        "g1",
        "Road",
        children=[
            goal_payload("g2", "Phase", parent_id="g1"),
        ],
    )
    dom = run_webui(
        tmp_path,
        ops=[
            {"op": "wireForms"},
            {"op": "loadSidebarGoals"},
        ],
        routes=[route("GET", r"^/goals$", json_={"goals": [nested]})],
    )
    rows = dom["goals"]["children"]
    assert len(rows) == 4
    assert rows[0]["class"] == "goal depth-0"
    assert "#g1 Road" in rows[0]["children"][0]["text"]
    assert rows[0]["children"][1]["text"] == "goal"
    assert rows[0]["children"][2]["text"] == "active"
    assert rows[1]["class"] == "goal depth-1"
    assert "#g2 Phase" in rows[1]["children"][0]["text"]
    # the rows are read-only click targets, routed to the settings screen
    assert rows[0]["action"] == {"op": "goal-open"}
    assert dom["state"]["goals"][0]["id"] == "g1"
    # under the tree — the TUI-parity utility rows (both members of the
    # expanded section, dim action lines): "→ all goals…" carries the
    # same goal-open op as the tree rows, "+ add goal" carries goal-add.
    assert rows[2]["class"] == "goal-util goal-open-row"
    assert rows[2]["children"][0]["text"] == "→ all goals…"
    assert rows[2]["action"] == {"op": "goal-open"}
    assert rows[3]["class"] == "goal-util goal-add-row"
    assert rows[3]["children"][0]["text"] == "+ add goal"
    assert rows[3]["action"] == {"op": "goal-add"}

    # A goals_changed WS frame replaces the tree without a refetch.
    dom = run_webui(
        tmp_path,
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "loadSidebarGoals"}},
            {"frame": frame("goals_changed", goals=[goal_payload("g9", "New")])},
        ],
        routes=[route("GET", r"^/goals$", json_={"goals": [nested]})],
    )
    rows = dom["goals"]["children"]
    assert len(rows) == 3
    assert "#g9 New" in rows[0]["children"][0]["text"]
    # no second GET /goals after the frame
    assert len(calls_to(dom, "GET", r"^/goals$")) == 1
    # the settings screen's editable copy received the same patch
    assert dom["state"]["settings"]["goals"][0]["id"] == "g9"


@requires_node
async def test_sidebar_goal_click_opens_the_goals_window(tmp_path: Path) -> None:
    """A click on a sidebar goal row opens the STANDALONE goals window
    (the editor lives there) — via the same walk-up-the-.action
    dispatch the task ops use. The settings modal itself stays closed
    and a fresh GET /goals reseed follows the open (the sidebar's boot
    seed may be stale)."""
    dom = run_webui(
        tmp_path,
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "loadSidebarGoals"}},
            {"clickIn": {"id": "goals", "op": "goal-open"}},
        ],
        routes=settings_routes(),
    )
    assert dom["goalsModal"]["visible"] is True
    assert dom["settings"]["visible"] is False
    assert dom["state"]["view"] == "run"
    # the boot seed + the open's fresh reseed
    assert len(calls_to(dom, "GET", r"^/goals$")) == 2
    assert "Road" in dom["goalsModal"]["list"]["children"][0]["children"][0]["text"]


@requires_node
async def test_sidebar_goal_utility_rows_route_like_tui(tmp_path: Path) -> None:
    """The «Goals» section's TUI-parity utility rows: "→ all goals…"
    opens the standalone goals window (the full registry list — the
    same destination the tree rows share), "+ add goal" opens the same
    window with the focus on the creation form's title input (the
    GoalScreen add mode)."""
    dom = run_webui(
        tmp_path,
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "loadSidebarGoals"}},
            {"clickIn": {"id": "goals", "op": "goal-open"}},
        ],
        routes=settings_routes(),
    )
    assert dom["goalsModal"]["visible"] is True
    assert dom["settings"]["visible"] is False

    dom = run_webui(
        tmp_path,
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "loadSidebarGoals"}},
            {"clickIn": {"id": "goals", "op": "goal-add"}},
        ],
        routes=settings_routes(),
    )
    assert dom["goalsModal"]["visible"] is True
    # the creation form is focused, ready for the title (the TUI's add
    # mode drops the user straight into the input)
    assert dom["active"]["tag"] == "INPUT"
    assert dom["active"]["text"] == ""


@requires_node
async def test_sidebar_goals_empty_state_and_failed_fetch(tmp_path: Path) -> None:
    """An empty registry keeps the «Goals» section VISIBLE (the TUI's
    never-hidden GOALS block): the head + exactly one utility row
    ("+ add goal" — the first goal must be creatable from the
    sidebar), no tree rows, no "→ all goals…"; a failed GET /goals
    degrades into an error toast, the section stays empty."""
    dom = run_webui(
        tmp_path,
        ops=[{"op": "wireForms"}, {"op": "loadSidebarGoals"}],
        routes=[route("GET", r"^/goals$", json_={"goals": []})],
    )
    rows = dom["goals"]["children"]
    assert len(rows) == 1
    assert rows[0]["class"] == "goal-util goal-add-row"
    assert rows[0]["children"][0]["text"] == "+ add goal"
    assert rows[0]["action"] == {"op": "goal-add"}
    assert "empty" not in dom["sideSections"]["goals"].split()

    dom = run_webui(
        tmp_path,
        ops=[{"op": "wireForms"}, {"op": "loadSidebarGoals"}],
        routes=[route("GET", r"^/goals$", status=500, json_={"error": "boom"})],
    )
    assert dom["goals"]["children"] == []
    assert dom["toasts"][0]["children"][0]["text"] == "goals"

    # the empty-registry "add goal" row is WORKING: the click opens the
    # standalone goals window, focused on the creation form (the TUI's
    # add mode — the first goal is creatable from the sidebar).
    dom = run_webui(
        tmp_path,
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "loadSidebarGoals"}},
            {"clickIn": {"id": "goals", "op": "goal-add"}},
        ],
        routes=settings_routes(goals=[]),
    )
    assert dom["goalsModal"]["visible"] is True
    assert dom["active"]["tag"] == "INPUT"
    assert dom["active"]["text"] == ""


@requires_node
async def test_side_status_categories_group_and_toggle(tmp_path: Path) -> None:
    """The sidebar's task list as collapsible STATUS CATEGORIES:

    - one .side-cat section per status that has tasks, in the fixed
      category order (queued / draft / hold / active / testing /
      completed / clarification) — an EMPTY category is absent from
      the DOM entirely;
    - every visible header (a .cat-head) stamps a cat-toggle action
      and carries the ▾/▸ chevron;
    - a header click flips the SESSION-scoped state.catsCollapsed: the
      section gains the .collapsed class and the chevron flips to ▸,
      another click expands it back (nothing persisted)."""
    dom = run_webui(
        tmp_path,
        frames=[
            frame("task_created", task="t1", title="Fix it", kind="bug"),
            frame("task_created", task="t2", title="Run", kind="feature"),
            frame("task_status", task="t2", old="queued", status="active"),
        ],
    )
    cats = dom["tasks"]["children"]
    # only the two non-empty categories exist; draft/hold/testing/…
    # are absent from the DOM entirely
    assert [c["class"] for c in cats] == ["side-cat cat-queued", "side-cat cat-active"]
    head, ul = cats[0]["children"]
    assert head["class"] == "side-sec-head cat-head"
    # the row list is a .cat-list ul — the shared CSS reset
    # (style.css .cat-list) strips the browser's default ~40px
    # padding-inline-start so rows align flush-left with the heads
    assert ul["class"] == "cat-list"
    assert head["action"] == {"op": "cat-toggle", "cat": "queued"}
    assert head["children"][0]["class"] == "cat-chevron"
    assert head["children"][0]["text"] == "▾"
    assert head["children"][1]["text"] == "queued"
    assert [line_of(r)["children"][1]["text"] for r in ul["children"]] == ["#t1"]
    assert dom["state"]["catsCollapsed"] == {}

    # the header click collapses the category (chevron ▸, .collapsed
    # class; the section and its rows stay in the DOM)
    dom = run_webui(
        tmp_path,
        sequence=[
            {"frame": frame("task_created", task="t1", title="Fix it", kind="bug")},
            {"op": {"op": "wireForms"}},
            {"clickIn": {"id": "tasks", "op": "cat-toggle"}},
        ],
    )
    (sec,) = dom["tasks"]["children"]
    assert "collapsed" in sec["class"].split()
    assert sec["children"][0]["children"][0]["text"] == "▸"
    assert [
        line_of(r)["children"][1]["text"] for r in sec["children"][1]["children"]
    ] == ["#t1"]
    assert dom["state"]["catsCollapsed"] == {"queued": True}
    # a second click expands it back
    dom = run_webui(
        tmp_path,
        sequence=[
            {"frame": frame("task_created", task="t1", title="Fix it", kind="bug")},
            {"op": {"op": "wireForms"}},
            {"clickIn": {"id": "tasks", "op": "cat-toggle"}},
            {"clickIn": {"id": "tasks", "op": "cat-toggle"}},
        ],
    )
    (sec,) = dom["tasks"]["children"]
    assert "collapsed" not in sec["class"].split()
    assert sec["children"][0]["children"][0]["text"] == "▾"
    assert dom["state"]["catsCollapsed"] == {"queued": False}


@requires_node
async def test_sidebar_principles_section_and_failed_fetch(tmp_path: Path) -> None:
    """The sidebar's «Principles» section: the read-only registry
    listing over GET /principles (title + lifecycle status badge, no
    op actions — editing lives on the settings screen), an EMPTY
    listing hides the section, a failed fetch degrades into an error
    toast, and the head click toggles the session-scoped collapse."""
    payload = {
        "principles": [
            {"id": "0c5910b6", "title": "Corrupt data degrades", "status": "accepted"},
            {"id": "70de7caf", "title": "Untrusted frame", "status": "proposed"},
        ]
    }
    dom = run_webui(
        tmp_path,
        ops=[{"op": "wireForms"}, {"op": "loadSidebarPrinciples"}],
        routes=[route("GET", r"^/principles$", json_=payload)],
    )
    rows = dom["principles"]["children"]
    assert len(rows) == 3
    assert rows[0]["class"] == "principle"
    assert rows[0]["children"][0]["text"] == "Corrupt data degrades"
    assert rows[0]["children"][1]["text"] == "accepted"
    assert rows[1]["children"][1]["text"] == "proposed"
    # the principle rows stay READ-ONLY (no op action — editing lives
    # in the principles window, reached through the utility row)
    assert rows[0]["action"] is None
    assert rows[1]["action"] is None
    # the TUI-parity utility row under the listing: the principles
    # window's entry point (gated on a non-empty registry, like the
    # goals' «→ all goals…»)
    assert rows[2]["class"] == "principle-util prin-open-row"
    assert rows[2]["children"][0]["text"] == "→ all principles…"
    assert rows[2]["action"] == {"op": "principles-open"}
    assert "empty" not in dom["sideSections"]["principles"].split()
    assert dom["sideSections"]["principlesHead"]["children"][0]["text"] == "▾"
    assert dom["state"]["principles"][0]["id"] == "0c5910b6"

    # the head click toggles the collapse (the section keeps its rows;
    # the .collapsed class + the chevron flip)
    dom = run_webui(
        tmp_path,
        routes=[route("GET", r"^/principles$", json_=payload)],
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "loadSidebarPrinciples"}},
            {"click": "principles-head"},
        ],
    )
    assert "collapsed" in dom["sideSections"]["principles"].split()
    assert dom["sideSections"]["principlesHead"]["children"][0]["text"] == "▸"
    assert len(dom["principles"]["children"]) == 3

    # an empty listing hides the section entirely
    dom = run_webui(
        tmp_path,
        ops=[{"op": "wireForms"}, {"op": "loadSidebarPrinciples"}],
        routes=[route("GET", r"^/principles$", json_={"principles": []})],
    )
    assert dom["principles"]["children"] == []
    assert "empty" in dom["sideSections"]["principles"].split()

    # a failed fetch degrades into an error toast, the section stays hidden
    dom = run_webui(
        tmp_path,
        ops=[{"op": "wireForms"}, {"op": "loadSidebarPrinciples"}],
        routes=[route("GET", r"^/principles$", status=500, json_={"error": "boom"})],
    )
    assert dom["principles"]["children"] == []
    assert "empty" in dom["sideSections"]["principles"].split()
    assert dom["toasts"][0]["children"][0]["text"] == "principles"


@requires_node
async def test_sidebar_goals_head_toggles_collapse(tmp_path: Path) -> None:
    """The «Goals» head click toggles the session-scoped collapse: the
    section gains .collapsed and the chevron flips; the rows stay in
    the DOM (the CSS does the hiding)."""
    dom = run_webui(
        tmp_path,
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "loadSidebarGoals"}},
            {"click": "goals-head"},
        ],
        routes=[
            route(
                "GET",
                r"^/goals$",
                json_={"goals": [goal_payload("g1", "Road")]},
            )
        ],
    )
    assert "collapsed" in dom["sideSections"]["goals"].split()
    assert dom["sideSections"]["goalsHead"]["children"][0]["text"] == "▸"
    # the tree row + the two TUI-parity utility rows stay in the DOM
    # (the CSS does the hiding)
    assert len(dom["goals"]["children"]) == 3


def statusbar_payload(**over: Any) -> dict[str, Any]:
    """The GET /statusbar projection (and the ``statusbar`` object the
    server attaches to every settings_changed frame). The last_sync
    stamp is deliberately timezone-free: the client renders the LOCAL
    HH:MM, and a naive ISO parses as local in both the browser and node."""
    payload: dict[str, Any] = {
        "tts": {"on": False},
        "notifications": {"on": True},
        "github": {"on": True, "last_sync": "2026-12-16T12:34:00"},
        "mcp": {"on": True, "addr": "127.0.0.1:8765"},
    }
    payload.update(over)
    return payload


@requires_node
async def test_statusbar_renders_seed_and_frame(tmp_path: Path) -> None:
    """The status bar seeds itself from GET /statusbar at boot (the
    loadStatusbar op), renders the one indicator line «TTS: off ·
    Notifications: on · GitHub: on · last sync 12:34 · MCP: on
    127.0.0.1:8765», and a settings_changed frame carrying a fresh
    statusbar payload re-renders it live — WITHOUT a second fetch (the
    frame is the only update channel, no poller)."""
    dom = run_webui(
        tmp_path,
        ops=[{"op": "wireForms"}, {"op": "loadStatusbar"}],
        routes=[route("GET", r"^/statusbar$", json_=statusbar_payload())],
    )
    assert (
        dom["statusbar"]["text"]
        == "TTS: off · Notifications: on · GitHub: on · last sync 12:34"
        " · MCP: on 127.0.0.1:8765"
    )
    chips = dom["statusbar"]["chips"]
    assert [c["text"] for c in chips if c["class"] != "sb-sep"] == [
        "TTS: off",
        "Notifications: on",
        "GitHub: on · last sync 12:34",
        "MCP: on 127.0.0.1:8765",
    ]
    assert [c["text"] for c in chips if c["class"] == "sb-sep"] == [
        " · ",
        " · ",
        " · ",
    ]
    assert calls_to(dom, "GET", r"^/statusbar$") is not None
    assert len(calls_to(dom, "GET", r"^/statusbar$")) == 1

    # A settings_changed frame with a fresh payload re-renders the bar
    # without any follow-up GET.
    dom = run_webui(
        tmp_path,
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "loadStatusbar"}},
            {
                "frame": frame(
                    "settings_changed",
                    settings={},
                    statusbar=statusbar_payload(
                        tts={"on": True},
                        github={"on": False, "last_sync": None},
                        mcp={"on": False, "addr": None},
                    ),
                )
            },
        ],
        routes=[route("GET", r"^/statusbar$", json_=statusbar_payload())],
    )
    assert (
        dom["statusbar"]["text"]
        == "TTS: on · Notifications: on · GitHub: off · MCP: off"
    )
    assert len(calls_to(dom, "GET", r"^/statusbar$")) == 1


@requires_node
async def test_statusbar_degrades_silently_and_skips_absent_parts(
    tmp_path: Path,
) -> None:
    """A payload from an older server (missing groups) reads the
    missing parts as off / absent; a failed seed fetch (a server shell
    without the settings surface) degrades SILENTLY — no toast, the
    bar just stays empty."""
    dom = run_webui(
        tmp_path,
        ops=[{"op": "loadStatusbar"}],
        routes=[
            route(
                "GET",
                r"^/statusbar$",
                json_={"tts": {"on": True}, "notifications": {"on": False}},
            )
        ],
    )
    assert (
        dom["statusbar"]["text"]
        == "TTS: on · Notifications: off · GitHub: off · MCP: off"
    )

    dom = run_webui(
        tmp_path,
        ops=[{"op": "loadStatusbar"}],
        routes=[route("GET", r"^/statusbar$", status=501, json_={"error": "nope"})],
    )
    assert dom["statusbar"]["text"] == ""
    assert dom["toasts"] == []


async def test_settings_project_patch_sends_only_changed_fields(tmp_path: Path) -> None:
    dom = run_webui(
        tmp_path,
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "openSettings"}},
            {"set": {"id": "set-completed_retention", "value": "30"}},
            {"click": "settings-save"},
        ],
        routes=settings_routes()
        + [route("PATCH", r"^/settings$", json_=settings_payload())],
    )
    patches = calls_to(dom, "PATCH", r"^/settings$")
    assert len(patches) == 1
    assert patches[0]["body"] == {"completed_retention": "30"}
    # success toast
    toast = dom["toasts"][0]
    assert toast["children"][0]["text"] == "settings saved"


async def test_settings_git_policy_patch_carries_both_roles(tmp_path: Path) -> None:
    dom = run_webui(
        tmp_path,
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "openSettings"}},
            {"set": {"id": "set-gp-tester", "value": "push"}},
            {"click": "settings-save"},
        ],
        routes=settings_routes()
        + [route("PATCH", r"^/settings$", json_=settings_payload())],
    )
    patch = calls_to(dom, "PATCH", r"^/settings$")[0]["body"]
    # The nested object travels WHOLE (the server's whole-model merge
    # would otherwise reset research to its default).
    assert patch == {"git_policy": {"tester": "push", "research": "local"}}


async def test_settings_boolenum_checkboxes_patch_enum_strings(tmp_path: Path) -> None:
    """The two-valued enum settings (task_isolation off/worktree,
    code_index_mode off/on) render as CHECKBOXES, but the PATCH still
    travels in the server's enum vocabulary: checked → the on-value
    ("worktree" / "on"), unchecked → "off" — and an untouched checkbox
    sends nothing."""
    dom = run_webui(
        tmp_path,
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "openSettings"}},
            {"check": {"id": "set-task_isolation", "on": True}},
            {"op": {"op": "setSettingsTab", "args": ["context"]}},
            {"check": {"id": "set-code_index_mode", "on": True}},
            {"click": "settings-save"},
        ],
        routes=settings_routes()
        + [route("PATCH", r"^/settings$", json_=settings_payload())],
    )
    patches = calls_to(dom, "PATCH", r"^/settings$")
    # two tabs with real diffs → two PATCHes, each with its own field
    assert len(patches) == 2
    assert patches[0]["body"] == {"task_isolation": "worktree"}
    assert patches[1]["body"] == {"code_index_mode": "on"}

    # unchecking both back returns them to the base "off" — nothing
    # travels at all
    dom = run_webui(
        tmp_path,
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "openSettings"}},
            {"check": {"id": "set-task_isolation", "on": True}},
            {"check": {"id": "set-task_isolation", "on": False}},
            {"op": {"op": "setSettingsTab", "args": ["context"]}},
            {"check": {"id": "set-code_index_mode", "on": True}},
            {"check": {"id": "set-code_index_mode", "on": False}},
            {"click": "settings-save"},
        ],
        routes=settings_routes()
        + [route("PATCH", r"^/settings$", json_=settings_payload())],
    )
    assert calls_to(dom, "PATCH", r"^/settings$") == []


async def test_settings_environment_fields_patch(tmp_path: Path) -> None:
    """The environment cluster (the TUI Project-environment parity) in
    the project tab: the new selects/checkboxes patch the server's exact
    vocabulary — the int field travels as a NUMBER (the strict
    before-validators refuse strings), the enums as their stored
    strings, the toggles as booleans."""
    dom = run_webui(
        tmp_path,
        sequence=OPEN_SEQ
        + [
            {"set": {"id": "set-parallel_testers", "value": "3"}},
            {"set": {"id": "set-worktree_removal", "value": "on_completion"}},
            {"set": {"id": "set-worktree_snapshot", "value": "never"}},
            {"set": {"id": "set-isolation_start_branch", "value": "main"}},
            {"check": {"id": "set-keep_awake", "on": False}},
            {"check": {"id": "set-mcp_enabled", "on": True}},
            {"check": {"id": "set-hard_sandbox", "on": True}},
            {"set": {"id": "set-principles_mode", "value": "on"}},
            {"click": "settings-save"},
        ],
        routes=settings_routes()
        + [route("PATCH", r"^/settings$", json_=settings_payload())],
    )
    patches = calls_to(dom, "PATCH", r"^/settings$")
    assert len(patches) == 1
    assert patches[0]["body"] == {
        "parallel_testers": 3,
        "worktree_removal": "on_completion",
        "worktree_snapshot": "never",
        "isolation_start_branch": "main",
        "keep_awake": False,
        "mcp_enabled": True,
        "hard_sandbox": True,
        "principles_mode": "on",
    }


async def test_settings_runtime_fields_patch(tmp_path: Path) -> None:
    """The runtime cluster (the TUI Agent-runtime parity) in the agents
    tab: nudge/batch selects, the local-network allow list (comma text →
    array), the context-management toggles, the two numeric thresholds
    and the sizer/redact pair — one PATCH with every changed field."""
    dom = run_webui(
        tmp_path,
        sequence=OPEN_SEQ
        + [
            {"op": {"op": "setSettingsTab", "args": ["context"]}},
            {"set": {"id": "set-stall_nudge", "value": "60"}},
            {"set": {"id": "set-tool_batch_limit", "value": "16"}},
            {
                "set": {
                    "id": "set-local_network_allow",
                    "value": "orb.local, 192.168.97.0/24",
                }
            },
            {"check": {"id": "set-task_sizer", "on": True}},
            {"check": {"id": "set-eviction_hint", "on": True}},
            {"check": {"id": "set-auto_context_unloading", "on": True}},
            {"check": {"id": "set-todo_tail", "on": True}},
            {"check": {"id": "set-background_compaction", "on": True}},
            {"set": {"id": "set-thinking_keep_recent_turns", "value": "12"}},
            {"set": {"id": "set-compaction_resume_min_tokens", "value": "25000"}},
            {"check": {"id": "set-redact_secrets_on_completion", "on": False}},
            {"click": "settings-save"},
        ],
        routes=settings_routes()
        + [route("PATCH", r"^/settings$", json_=settings_payload())],
    )
    patch = calls_to(dom, "PATCH", r"^/settings$")[0]["body"]
    assert patch == {
        "stall_nudge": "60",
        # a NUMBER: tool_batch_limit's before-validator degrades a string
        # to the default — the select value must never travel as "16"
        "tool_batch_limit": 16,
        # the hosts codec keeps the raw comma text (the same shape the
        # web-fetch lists travel in; the server's before-validator
        # normalizes it)
        "local_network_allow": "orb.local, 192.168.97.0/24",
        "task_sizer": "on",
        "eviction_hint": True,
        "auto_context_unloading": True,
        "todo_tail": True,
        "background_compaction": True,
        "thinking_keep_recent_turns": 12,
        "compaction_resume_min_tokens": 25000,
        "redact_secrets_on_completion": False,
    }


async def test_settings_new_fields_render_the_dump(tmp_path: Path) -> None:
    """The new environment/runtime controls are filled FROM the GET dump
    (the same seed path as the older fields) — defaults included."""
    dom = run_webui(tmp_path, sequence=OPEN_SEQ, routes=settings_routes())
    f = dom["settings"]["fields"]
    assert f["set-parallel_testers"]["value"] == "1"
    assert f["set-worktree_removal"]["value"] == "on_delete"
    assert f["set-worktree_snapshot"]["value"] == "only-if-no-commits"
    assert f["set-isolation_start_branch"]["value"] == ""
    assert f["set-keep_awake"]["checked"] is True
    assert f["set-mcp_enabled"]["checked"] is False
    assert f["set-hard_sandbox"]["checked"] is False
    assert f["set-principles_mode"]["value"] == "auto"
    assert f["set-stall_nudge"]["value"] == "30"
    assert f["set-tool_batch_limit"]["value"] == "8"
    assert f["set-task_sizer"]["checked"] is False
    assert f["set-eviction_hint"]["checked"] is False
    assert f["set-thinking_keep_recent_turns"]["value"] == "0"
    assert f["set-compaction_resume_min_tokens"]["value"] == "0"
    assert f["set-redact_secrets_on_completion"]["checked"] is True


async def test_settings_masked_secret_is_never_sent_back(tmp_path: Path) -> None:
    dom = run_webui(
        tmp_path,
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "openSettings"}},
            {"op": {"op": "setSettingsTab", "args": ["github"]}},
            {"set": {"id": "set-github_repo", "value": "owner/repo"}},
            {"check": {"id": "set-github_enabled", "on": True}},
            {"click": "settings-save"},
        ],
        routes=settings_routes()
        + [route("PATCH", r"^/settings$", json_=settings_payload())],
    )
    patch = calls_to(dom, "PATCH", r"^/settings$")[0]["body"]
    # The two changed fields travel, the masked token does not.
    assert patch == {"github_enabled": True, "github_repo": "owner/repo"}
    assert "github_token" not in patch
    # And the "***" sentinel never rides along anywhere.
    assert "***" not in json.dumps(dom["calls"])


async def test_settings_new_secret_value_is_sent(tmp_path: Path) -> None:
    dom = run_webui(
        tmp_path,
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "openSettings"}},
            {"op": {"op": "setSettingsTab", "args": ["github"]}},
            {"set": {"id": "set-github_token", "value": "fresh-token"}},
            {"click": "settings-save"},
        ],
        routes=settings_routes()
        + [route("PATCH", r"^/settings$", json_=settings_payload())],
    )
    patch = calls_to(dom, "PATCH", r"^/settings$")[0]["body"]
    assert patch == {"github_token": "fresh-token"}


# -- the voice section (the TUI voice_dialog's web parity) ---------------------


async def test_settings_voice_fields_render_the_dump(tmp_path: Path) -> None:
    """The voice section renders from the GET dump: the audio-API fields,
    the four announcement toggles, the language — and a NON-EMPTY
    voice_api_key arrives masked (the sentinel the client never sends
    back)."""
    dom = run_webui(tmp_path, sequence=OPEN_SEQ, routes=settings_routes())
    f = dom["settings"]["fields"]
    assert f["set-voice_api_url"]["value"] == "https://provider.ru/v1"
    assert f["set-voice_api_key"]["value"] == ""
    assert f["set-voice_asr_model"]["value"] == "gigaam_rnnt_v3_e2e"
    assert f["set-voice_tts_model"]["value"] == ""
    assert f["set-voice_tts_voice"]["value"] == ""
    assert f["set-voice_tts_tester_failed"]["checked"] is True
    assert f["set-voice_tts_completed"]["checked"] is False
    assert f["set-voice_tts_queue_empty"]["checked"] is False
    assert f["set-voice_tts_clarification"]["checked"] is False
    assert f["set-voice_language"]["value"] == "ru"
    # a stored key arrives pre-masked by the server
    dom = run_webui(
        tmp_path,
        sequence=OPEN_SEQ,
        routes=settings_routes(settings=settings_payload(voice_api_key="sk-voice")),
    )
    assert dom["settings"]["fields"]["set-voice_api_key"]["value"] == "***"


async def test_settings_voice_fields_patch(tmp_path: Path) -> None:
    """The voice fields save through the common footer like every
    github-tab field: only the changed ones travel, the (empty) masked
    key never does."""
    dom = run_webui(
        tmp_path,
        sequence=OPEN_SEQ
        + [
            {"op": {"op": "setSettingsTab", "args": ["voice"]}},
            {"set": {"id": "set-voice_tts_model", "value": "higgs-tts-3-4b"}},
            {"check": {"id": "set-voice_tts_completed", "on": True}},
            {"set": {"id": "set-voice_language", "value": "en"}},
            {"click": "settings-save"},
        ],
        routes=settings_routes()
        + [route("PATCH", r"^/settings$", json_=settings_payload())],
    )
    patch = calls_to(dom, "PATCH", r"^/settings$")[0]["body"]
    assert patch == {
        "voice_tts_model": "higgs-tts-3-4b",
        "voice_tts_completed": True,
        "voice_language": "en",
    }
    assert "***" not in json.dumps(dom["calls"])


async def test_settings_voice_check_probes_draft_values(tmp_path: Path) -> None:
    """The «check» button runs the two voice routes over the DRAFT values
    (no PATCH anywhere): the probe first, then the test voicing when a
    TTS model is typed — the status line mirrors the TUI dialog's ✓."""
    dom = run_webui(
        tmp_path,
        sequence=OPEN_SEQ
        + [
            {"op": {"op": "setSettingsTab", "args": ["voice"]}},
            {"set": {"id": "set-voice_tts_model", "value": "higgs-tts-3-4b"}},
            {"click": "settings-voice-check"},
        ],
        routes=settings_routes()
        + [
            route(
                "POST",
                r"^/settings/voice/check$",
                json_={"ok": True, "detail": "OK — 12 models available"},
            ),
            route(
                "POST",
                r"^/settings/voice/tts-test$",
                json_={
                    "ok": True,
                    "phrase": "Проверка пройдена",
                    "audio": "UklGRg==",
                },
            ),
        ],
    )
    checks = calls_to(dom, "POST", r"^/settings/voice/check$")
    assert len(checks) == 1
    assert checks[0]["body"] == {
        "api_url": "https://provider.ru/v1",
        "api_key": "",
        "asr_model": "gigaam_rnnt_v3_e2e",
        "tts_model": "higgs-tts-3-4b",
        "tts_voice": "",
        "language": "ru",
    }
    voicings = calls_to(dom, "POST", r"^/settings/voice/tts-test$")
    assert len(voicings) == 1
    assert voicings[0]["body"] == checks[0]["body"]
    assert dom["settings"]["voiceStatus"] == (
        "✓ OK — 12 models available — test phrase voiced: Проверка пройдена"
    )
    assert not calls_to(dom, "PATCH", r"^/settings$")


async def test_settings_voice_check_masked_key_travels_as_sentinel(
    tmp_path: Path,
) -> None:
    """A STORED (masked) api_key rides to the check routes as the "***"
    sentinel — the server resolves the plaintext it holds; with no TTS
    model only the probe runs."""
    dom = run_webui(
        tmp_path,
        sequence=OPEN_SEQ
        + [
            {"op": {"op": "setSettingsTab", "args": ["voice"]}},
            {"click": "settings-voice-check"},
        ],
        routes=settings_routes(settings=settings_payload(voice_api_key="sk-voice"))
        + [
            route(
                "POST",
                r"^/settings/voice/check$",
                json_={"ok": True, "detail": "OK — endpoint answered"},
            ),
        ],
    )
    body = calls_to(dom, "POST", r"^/settings/voice/check$")[0]["body"]
    assert body["api_key"] == "***"
    assert calls_to(dom, "POST", r"^/settings/voice/tts-test$") == []
    assert dom["settings"]["voiceStatus"] == "✓ OK — endpoint answered"


async def test_settings_voice_check_failure_degrades_into_the_status_line(
    tmp_path: Path,
) -> None:
    """A failed probe (ok:false, HTTP 200) and a transport error both
    land in the voice status line — never an exception, never a save."""
    dom = run_webui(
        tmp_path,
        sequence=OPEN_SEQ
        + [
            {"op": {"op": "setSettingsTab", "args": ["voice"]}},
            {"click": "settings-voice-check"},
        ],
        routes=settings_routes()
        + [
            route(
                "POST",
                r"^/settings/voice/check$",
                status=503,
                json_={"error": "unavailable"},
            ),
        ],
    )
    assert dom["settings"]["voiceStatus"].startswith("✗ check failed:")
    assert not calls_to(dom, "POST", r"^/settings/voice/tts-test$")

    dom = run_webui(
        tmp_path,
        sequence=OPEN_SEQ
        + [
            {"op": {"op": "setSettingsTab", "args": ["voice"]}},
            {"click": "settings-voice-check"},
        ],
        routes=settings_routes()
        + [
            route(
                "POST",
                r"^/settings/voice/check$",
                json_={"ok": False, "detail": "HTTP 401"},
            ),
        ],
    )
    assert dom["settings"]["voiceStatus"] == (
        "✗ check failed: HTTP 401 (/audio/transcriptions, /audio/speech)"
    )


async def test_settings_voice_check_without_url_refuses_client_side(
    tmp_path: Path,
) -> None:
    """No audio api url in the draft → the TUI dialog's "No base URL
    given" parity: the status line says so, NOTHING is sent."""
    dom = run_webui(
        tmp_path,
        sequence=OPEN_SEQ
        + [
            {"op": {"op": "setSettingsTab", "args": ["voice"]}},
            {"set": {"id": "set-voice_api_url", "value": ""}},
            {"click": "settings-voice-check"},
        ],
        routes=settings_routes(),
    )
    assert calls_to(dom, "POST", r"^/settings/voice/") == []
    assert dom["settings"]["voiceStatus"] == "✗ no audio api url given"


async def test_settings_skills_editor_patches_the_wholesale_map(tmp_path: Path) -> None:
    dom = run_webui(
        tmp_path,
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "openSettings"}},
            {"op": {"op": "setSettingsTab", "args": ["skills"]}},
            {"set": {"id": "settings-skill-name", "value": "deploy"}},
            {"click": "settings-skill-add"},
            {"clickIn": {"id": "settings-skills", "op": "skill-remove"}},
            {"click": "settings-save"},
        ],
        routes=settings_routes()
        + [route("PATCH", r"^/settings$", json_=settings_payload())],
    )
    # After add (review + deploy) and the removal of the first chip
    # (review) the draft holds only "deploy".
    patch = calls_to(dom, "PATCH", r"^/settings$")[0]["body"]
    assert patch == {"skills_enabled": {"coder": ["deploy"]}}


async def test_models_named_slot_put_sends_every_group(tmp_path: Path) -> None:
    dom = run_webui(
        tmp_path,
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "openSettings"}},
            {"op": {"op": "setSettingsTab", "args": ["models-roles"]}},
            {"set": {"id": "slot-coding", "value": "named"}},
            {"set": {"id": "slot-named-coding", "value": "openai/gpt-5"}},
            {"click": "settings-save"},
        ],
        routes=settings_routes()
        + [route("PUT", r"^/settings/models$", json_=models_payload())],
    )
    puts = calls_to(dom, "PUT", r"^/settings/models$")
    assert len(puts) == 1
    body = puts[0]["body"]
    # The TUI-Apply shape: every group travels, slots as the flat
    # "provider/model" string for the named role, null for the unset.
    assert body["slots"]["coding"] == "openai/gpt-5"
    assert body["slots"]["research"] is None
    assert body["customs"] == {}
    assert body["role_max_tokens"] == {}
    assert body["role_reasoning_effort"] == {}
    assert body["split_giant_prompt"] is False
    assert "role_request_timeout" not in body


async def test_models_custom_slot_requires_entry_then_puts_it(tmp_path: Path) -> None:
    dom = run_webui(
        tmp_path,
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "openSettings"}},
            {"op": {"op": "setSettingsTab", "args": ["models-roles"]}},
            {"set": {"id": "slot-coding", "value": "custom"}},
            {"click": "settings-save"},
        ],
        routes=settings_routes(),
    )
    # A custom slot without an entry is refused client-side: no PUT,
    # an error toast instead.
    assert not calls_to(dom, "PUT", r"^/settings/models$")
    toast = dom["toasts"][0]
    assert toast["children"][0]["text"] == "invalid custom model"
    # Now fill the entry and apply.
    dom = run_webui(
        tmp_path,
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "openSettings"}},
            {"op": {"op": "setSettingsTab", "args": ["models-roles"]}},
            {"set": {"id": "slot-coding", "value": "custom"}},
            {"set": {"id": "custom-model-coding", "value": "my-model"}},
            {"set": {"id": "custom-base-coding", "value": "https://api.example.com"}},
            {"click": "settings-save"},
        ],
        routes=settings_routes()
        + [route("PUT", r"^/settings/models$", json_=models_payload())],
    )
    body = calls_to(dom, "PUT", r"^/settings/models$")[0]["body"]
    assert body["slots"]["coding"] == "custom"
    assert body["customs"]["coding"]["model"] == "my-model"
    assert body["customs"]["coding"]["base_url"] == "https://api.example.com"


async def test_settings_changed_frame_updates_untouched_screen(tmp_path: Path) -> None:
    dom = run_webui(
        tmp_path,
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "openSettings"}},
            {
                "frame": {
                    "event": "settings_changed",
                    "origin": "rest",
                    "settings": settings_payload(verification="none"),
                }
            },
        ],
        routes=settings_routes(),
    )
    # An untouched screen re-seeds from the frame: the fresh values
    # render, the fresh secret re-masks.
    assert dom["settings"]["fields"]["set-verification"]["value"] == "none"
    assert dom["settings"]["fields"]["set-github_token"]["value"] == "***"


async def test_settings_changed_frame_keeps_in_progress_edits(tmp_path: Path) -> None:
    dom = run_webui(
        tmp_path,
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "openSettings"}},
            {"set": {"id": "set-completed_retention", "value": "30"}},
            {
                "frame": {
                    "event": "settings_changed",
                    "origin": "rest",
                    "settings": settings_payload(completed_retention="90"),
                }
            },
        ],
        routes=settings_routes(),
    )
    # The user's edit wins over the external change (it lands on save).
    assert dom["settings"]["fields"]["set-completed_retention"]["value"] == "30"


async def test_goals_changed_frame_updates_the_open_window(tmp_path: Path) -> None:
    dom = run_webui(
        tmp_path,
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "openGoalsModal"}},
            {
                "frame": {
                    "event": "goals_changed",
                    "origin": "rest",
                    "goals": [
                        goal_payload("g1", children=[goal_payload("g2", "Beta")])
                    ],
                }
            },
        ],
        routes=settings_routes(),
    )
    assert dom["goalsModal"]["visible"] is True
    rows = dom["settings"]["goals"]["children"]
    assert len(rows) == 2
    assert (
        "g1" in rows[0]["children"][0]["text"]
        and "Road" in rows[0]["children"][0]["text"]
    )
    assert rows[1]["class"] == "set-goal-row depth-1"


async def test_principles_changed_frame_updates_the_open_window(tmp_path: Path) -> None:
    dom = run_webui(
        tmp_path,
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "loadSidebarPrinciples"}},
            {"op": {"op": "openPrinciplesModal"}},
            {
                "frame": {
                    "event": "principles_changed",
                    "origin": "rest",
                    "principles": [
                        principle_payload("p1"),
                        principle_payload("p2", status="deprecated"),
                    ],
                }
            },
        ],
        routes=settings_routes(),
    )
    rows = dom["prinModal"]["list"]["children"]
    assert len(rows) == 2
    assert "deprecated" in rows[1]["children"][1]["text"]


async def test_goal_create_posts_and_refetches_the_tree(tmp_path: Path) -> None:
    dom = run_webui(
        tmp_path,
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "openGoalsModal"}},
            {"set": {"id": "goal-new-title", "value": "Roadmap"}},
            {"set": {"id": "goal-new-type", "value": "goal"}},
            {"click": "goal-create-btn"},
        ],
        routes=[
            route("GET", r"^/settings/models$", json_=models_payload()),
            route(
                "GET",
                r"^/goals$",
                json_={"goals": [goal_payload(), goal_payload("g9", "Roadmap")]},
            ),
            route("GET", r"^/principles$", json_={"principles": []}),
            route("GET", r"^/settings$", json_=settings_payload()),
            route(
                "POST",
                r"^/goals$",
                status=201,
                json_=goal_payload("g9", "Roadmap"),
            ),
        ],
    )
    posts = calls_to(dom, "POST", r"^/goals$")
    assert len(posts) == 1
    assert posts[0]["body"] == {"title": "Roadmap", "type": "goal"}
    # The registry is refetched after the create (the display tree is
    # the source the rows render from) and the new goal appears.
    assert len(calls_to(dom, "GET", r"^/goals$")) == 2
    rows = dom["settings"]["goals"]["children"]
    assert any("g9" in r["children"][0]["text"] for r in rows)


async def test_goal_create_sends_notes_and_clears_the_form(tmp_path: Path) -> None:
    # The create form's multiline notes field rides the POST /goals
    # body (the TUI capture dialog's parity) and is cleared together
    # with the rest of the form after a successful create.
    dom = run_webui(
        tmp_path,
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "openGoalsModal"}},
            {"set": {"id": "goal-new-title", "value": "Web client"}},
            {"set": {"id": "goal-new-desc", "value": "serve + webui"}},
            {"set": {"id": "goal-new-notes", "value": "line one\nline two"}},
            {"click": "goal-create-btn"},
        ],
        routes=[
            route("GET", r"^/settings/models$", json_=models_payload()),
            route(
                "GET",
                r"^/goals$",
                json_={"goals": [goal_payload("g9", "Web client")]},
            ),
            route("GET", r"^/principles$", json_={"principles": []}),
            route("GET", r"^/settings$", json_=settings_payload()),
            route(
                "POST",
                r"^/goals$",
                status=201,
                json_=goal_payload("g9", "Web client"),
            ),
        ],
    )
    posts = calls_to(dom, "POST", r"^/goals$")
    assert len(posts) == 1
    assert posts[0]["body"] == {
        "title": "Web client",
        "type": "idea",
        "description": "serve + webui",
        "notes": "line one\nline two",
    }
    # The refetched registry shows the created goal, and the form —
    # notes included — is empty again.
    assert dom["settings"]["goalCreate"] == {
        "title": "",
        "type": "idea",
        "parent": "",
        "desc": "",
        "notes": "",
        "parentOptions": ["", "g9"],
    }


async def test_goal_edit_saves_description_and_notes(tmp_path: Path) -> None:
    dom = run_webui(
        tmp_path,
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "openGoalsModal"}},
            {"clickIn": {"id": "goals-modal-list", "op": "goal-edit"}},
            {"set": {"id": "goal-edit-desc", "value": "New desc"}},
            {"set": {"id": "goal-edit-notes", "value": "New notes"}},
            {"click": "goal-save"},
        ],
        routes=settings_routes()
        + [route("PATCH", r"^/goals/g1$", json_=goal_payload("g1"))],
    )
    patch = calls_to(dom, "PATCH", r"^/goals/g1$")[0]["body"]
    assert patch == {"description": "New desc", "notes": "New notes"}
    # The editor closed after the save.
    assert dom["settings"]["goalEditor"]["visible"] is False


async def test_goal_editor_seeds_and_closes_without_patch(tmp_path: Path) -> None:
    dom = run_webui(
        tmp_path,
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "openGoalsModal"}},
            {"clickIn": {"id": "goals-modal-list", "op": "goal-edit"}},
        ],
        routes=settings_routes(),
    )
    ge = dom["settings"]["goalEditor"]
    assert ge["visible"] is True
    assert ge["title"].startswith("#g1")
    assert ge["desc"] == "desc"
    assert ge["notes"] == "notes"
    dom = run_webui(
        tmp_path,
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "openGoalsModal"}},
            {"clickIn": {"id": "goals-modal-list", "op": "goal-edit"}},
            {"click": "goal-edit-cancel"},
        ],
        routes=settings_routes(),
    )
    assert dom["settings"]["goalEditor"]["visible"] is False
    assert not calls_to(dom, "PATCH", r"^/goals/")


async def test_goal_reparent_and_archive_patch(tmp_path: Path) -> None:
    tree = [goal_payload("g1", children=[goal_payload("g2", "Beta")])]
    dom = run_webui(
        tmp_path,
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "openGoalsModal"}},
            {"clickIn": {"id": "goals-modal-list", "op": "goal-edit"}},
            {"set": {"id": "goal-edit-parent", "value": "g2"}},
            {"click": "goal-reparent"},
            {"click": "goal-archive"},
        ],
        routes=settings_routes(goals=tree)
        + [route("PATCH", r"^/goals/g1$", json_=goal_payload("g1"))],
    )
    patches = calls_to(dom, "PATCH", r"^/goals/g1$")
    assert patches[0]["body"] == {"parent_id": "g2"}
    # Archiving IS the lifecycle exit — the registry has no delete.
    assert patches[1]["body"] == {"status": "archived"}


async def test_goal_done_toggle_patches_status(tmp_path: Path) -> None:
    """The row's done/undone button is a TOGGLE (the TUI goal tree's D
    key): an active goal PATCHes {status: "done"}, a done one PATCHes
    {status: "active"}. The server's goals_changed broadcast re-renders
    both the modal tree (the row's toggle label flips — the second
    PATCH reading the done status back proves the mid-run re-render)
    and the sidebar's read-only Goals section."""
    dom = run_webui(
        tmp_path,
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "openGoalsModal"}},
            {"clickIn": {"id": "goals-modal-list", "op": "goal-done"}},
            {
                "frame": {
                    "event": "goals_changed",
                    "origin": "rest",
                    "goals": [goal_payload("g1", status="done")],
                }
            },
            {"clickIn": {"id": "goals-modal-list", "op": "goal-done"}},
            {
                "frame": {
                    "event": "goals_changed",
                    "origin": "rest",
                    "goals": [goal_payload("g1")],
                }
            },
        ],
        routes=settings_routes()
        + [route("PATCH", r"^/goals/g1$", json_=goal_payload("g1"))],
    )
    patches = calls_to(dom, "PATCH", r"^/goals/g1$")
    assert [p["body"] for p in patches] == [
        {"status": "done"},
        {"status": "active"},
    ]
    # The final goals_changed frame re-rendered both surfaces: the
    # modal row's toggle label is back to "done" (row ops: edit,
    # done/undone, archive) and the sidebar's read-only badge reads
    # "active".
    row = dom["settings"]["goals"]["children"][0]
    assert row["children"][3]["children"][1]["text"] == "done"
    sidebar = dom["goals"]["children"][0]
    assert sidebar["children"][2]["text"] == "active"


async def test_goal_editor_done_button_mirrors_status(tmp_path: Path) -> None:
    """The editor's done/undone button (the row toggle's mirror for the
    goal opened in the editor) labels itself from the seed goal's
    status and PATCHes the flipped status."""
    dom = run_webui(
        tmp_path,
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "openGoalsModal"}},
            {"clickIn": {"id": "goals-modal-list", "op": "goal-edit"}},
            {"click": "goal-done"},
        ],
        routes=settings_routes()
        + [route("PATCH", r"^/goals/g1$", json_=goal_payload("g1"))],
    )
    assert dom["settings"]["goalEditor"]["doneLabel"] == "done"
    assert calls_to(dom, "PATCH", r"^/goals/g1$")[0]["body"] == {"status": "done"}
    # A done seed reads "undone" and the click returns it to active.
    dom = run_webui(
        tmp_path,
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "openGoalsModal"}},
            {"clickIn": {"id": "goals-modal-list", "op": "goal-edit"}},
            {"click": "goal-done"},
        ],
        routes=settings_routes(goals=[goal_payload("g1", status="done")])
        + [route("PATCH", r"^/goals/g1$", json_=goal_payload("g1"))],
    )
    assert dom["settings"]["goalEditor"]["doneLabel"] == "undone"
    assert calls_to(dom, "PATCH", r"^/goals/g1$")[0]["body"] == {"status": "active"}


@requires_node
async def test_goal_task_button_opens_create_form_with_goal_preset(
    tmp_path: Path,
) -> None:
    """The goals window's editor «new task» button (the TUI GoalScreen's
    R/T parity): closes the window and opens the EXISTING create panel
    with the edited goal preselected as the binding and kind=research —
    the form TEXT stays empty (the TUI's R pre-loads the «Цель: …
    Задание:» stub into the chat input; the web user writes it)."""
    dom = run_webui(
        tmp_path,
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "loadSidebarGoals"}},
            {"op": {"op": "openGoalsModal"}},
            {"clickIn": {"id": "goals-modal-list", "op": "goal-edit"}},
            {"click": "goal-task-btn"},
        ],
        routes=settings_routes(),
    )
    # The goals window closed, the create panel took the main area.
    assert dom["goalsModal"]["visible"] is False
    assert dom["create"]["visible"] is True
    assert dom["state"]["view"] == "create"
    # The edited goal is preselected as the binding (the sidebar tree
    # seeded the goal select — an unknown goal would be clamped away),
    # and kind=research is the preset (the TUI R parity).
    assert dom["createGoal"]["selected"] == "g1"
    assert dom["state"]["createGoalId"] == "g1"
    assert dom["create"]["kind"] == "research"
    # The condition box is empty — no stub text is pre-filled.
    assert not dom["create"]["text"]


@requires_node
async def test_goal_task_preset_rides_the_create_submit(tmp_path: Path) -> None:
    """The preset binding + kind survive to the POST: submitting the
    goal-preset form creates a research task attached to the goal (the
    server's fresh-creation goal_id contract), the panel closes and the
    created task is selected."""
    dom = run_webui(
        tmp_path,
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "loadSidebarGoals"}},
            {"op": {"op": "openGoalsModal"}},
            {"clickIn": {"id": "goals-modal-list", "op": "goal-edit"}},
            {"click": "goal-task-btn"},
            {"set": {"id": "task-text", "value": "Цель: Road\n\nЗадание: …"}},
            {"submit": "task-form"},
        ],
        routes=settings_routes()
        + [
            route(
                "POST",
                r"^/tasks$",
                json_={
                    "task": task_summary_payload("t9", kind="research", goal_id="g1")
                },
            ),
            route("GET", r"^/tasks/t9$", json_={"todos": []}),
            route("GET", r"^/tasks/t9/messages$", json_={"messages": []}),
        ],
    )
    posts = calls_to(dom, "POST", r"^/tasks$")
    assert posts == [
        {
            "method": "POST",
            "path": "/tasks",
            "body": {
                "text": "Цель: Road\n\nЗадание: …",
                "kind": "research",
                "goal_id": "g1",
            },
        }
    ]
    # The success path: the panel closed (the binding cleared with it —
    # the fresh-open discipline) and the created task is selected.
    assert dom["create"]["visible"] is False
    assert dom["state"]["view"] == "run"
    assert dom["state"]["createGoalId"] == ""
    assert dom["state"]["selected"] == "t9"


@requires_node
async def test_goal_task_button_without_goal_is_a_noop(tmp_path: Path) -> None:
    """With no goal opened in the editor (the button only renders inside
    the hidden editor block, but a stray click must stay harmless) the
    hook is not fired: no create panel, no modal flip."""
    dom = run_webui(
        tmp_path,
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "loadSidebarGoals"}},
            {"op": {"op": "openGoalsModal"}},
            {"click": "goal-task-btn"},
        ],
        routes=settings_routes(),
    )
    assert dom["create"]["visible"] is False
    assert dom["state"]["view"] == "run"
    assert dom["goalsModal"]["visible"] is True


@requires_node
async def test_goal_move_buttons_patch_sibling_reorder(tmp_path: Path) -> None:
    """The editor's up/down buttons are the web counterpart of the TUI
    goal tree's Ctrl+Up/Down: a PATCH {move: "up"|"down"} — the sibling
    reorder WITHIN one parent. The body never carries a parent_id (the
    API's mutual exclusion: reparent stays the parent selector's job),
    and the refetched registry re-renders the modal's flat list in the
    new sibling order (the same tree GET /goals serves)."""
    tree = [goal_payload("g1"), goal_payload("g3", "Beta")]
    moved = [goal_payload("g3", "Beta"), goal_payload("g1")]
    dom = run_webui(
        tmp_path,
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "openGoalsModal"}},
            {"clickIn": {"id": "goals-modal-list", "op": "goal-edit"}},
            {"click": "goal-move-up"},
            {"click": "goal-move-down"},
        ],
        # The refetches read the server's post-move truth: request #1 is
        # the open's reseed (original order), #3 and #5 land after the
        # up/down PATCHes (the moved sibling order) — the PATCHes are
        # the even counts in between.
        routes=[
            route("GET", r"^/settings/models$", json_=models_payload()),
            route("GET", r"^/principles$", json_={"principles": []}),
            route("GET", r"^/settings$", json_=settings_payload()),
            route("GET", r"^/goals$", nth=1, json_={"goals": tree}),
            route("GET", r"^/goals$", nth=3, json_={"goals": moved}),
            route("GET", r"^/goals$", nth=5, json_={"goals": moved}),
            route("PATCH", r"^/goals/g1$", json_=goal_payload("g1")),
        ],
    )
    patches = calls_to(dom, "PATCH", r"^/goals/g1$")
    assert [p["body"] for p in patches] == [{"move": "up"}, {"move": "down"}]
    # Neither body carries a parent_id — the buttons never reparent.
    for p in patches:
        assert "parent_id" not in p["body"]
    # The registry is refetched after each reorder (the display tree is
    # the source the rows render from) and the final rows carry the
    # server's post-move sibling order — the flat list reordered within
    # the one parent, #g3 now ahead of #g1.
    assert len(calls_to(dom, "GET", r"^/goals$")) == 3
    rows = dom["settings"]["goals"]["children"]
    assert rows[0]["children"][0]["text"].startswith("#g3")
    assert rows[1]["children"][0]["text"].startswith("#g1")


@requires_node
async def test_goal_move_buttons_without_a_selection_send_nothing(
    tmp_path: Path,
) -> None:
    """No goal opened in the editor — the up/down buttons are inert (the
    TUI binding's gate: the reorder applies to the SELECTED goal)."""
    dom = run_webui(
        tmp_path,
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "openGoalsModal"}},
            {"click": "goal-move-up"},
            {"click": "goal-move-down"},
        ],
        routes=settings_routes(),
    )
    assert not calls_to(dom, "PATCH", r"^/goals/")


@requires_node
async def test_principles_window_opens_from_sidebar_utility_row(
    tmp_path: Path,
) -> None:
    """The sidebar's «→ all principles…» opens the STANDALONE principles
    window over the run view: one editable row per principle (each row
    carries a `prin-edit` op), a row click seeds the
    window's editor (body + lifecycle status — the title line is the
    row's display, the server PATCHes body/status only). The settings
    modal itself stays closed and a fresh GET /principles reseed follows
    the open (the sidebar's boot seed may be stale)."""
    dom = run_webui(
        tmp_path,
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "loadSidebarPrinciples"}},
            {"clickIn": {"id": "principles", "op": "principles-open"}},
            {"clickIn": {"id": "principles-modal-list", "op": "prin-edit"}},
        ],
        routes=settings_routes(),
    )
    assert dom["prinModal"]["visible"] is True
    assert dom["settings"]["visible"] is False
    assert dom["state"]["view"] == "run"
    # the boot seed + the open's fresh reseed
    assert len(calls_to(dom, "GET", r"^/principles$")) == 2
    rows = dom["prinModal"]["list"]["children"]
    assert len(rows) == 1
    assert rows[0]["children"][0]["text"] == "0c5910b6 Principle"
    assert rows[0]["children"][1]["text"] == "accepted"
    # the edit op rides the row's button (the delegated dispatch walks
    # up from it to the list container)
    assert rows[0]["children"][2]["text"] == "edit"
    assert rows[0]["children"][2]["action"] == {
        "op": "prin-edit",
        "principle": "0c5910b6",
    }
    # the editor seeded from the clicked row (the shared draft)
    editor = dom["prinModal"]["editor"]
    assert editor["visible"] is True
    assert editor["title"] == "0c5910b6 Principle"
    assert editor["body"] == "rule text"
    assert editor["status"] == "accepted"


@requires_node
async def test_principles_window_edit_sends_patch(tmp_path: Path) -> None:
    """Editing in the window PATCHes /principles/{id} with ONLY the
    changed fields (the same diffed-save path the settings tab uses —
    one shared editing state), closes the editor, keeps the window open
    and refetches the registry."""
    dom = run_webui(
        tmp_path,
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "loadSidebarPrinciples"}},
            {"clickIn": {"id": "principles", "op": "principles-open"}},
            {"clickIn": {"id": "principles-modal-list", "op": "prin-edit"}},
            {"set": {"id": "prin-modal-body", "value": "new body"}},
            {"set": {"id": "prin-modal-status", "value": "deprecated"}},
            {"click": "prin-modal-save"},
        ],
        routes=settings_routes()
        + [route("PATCH", r"^/principles/0c5910b6$", json_=principle_payload())],
    )
    patch = calls_to(dom, "PATCH", r"^/principles/0c5910b6$")[0]["body"]
    assert patch == {"body": "new body", "status": "deprecated"}
    assert dom["prinModal"]["editor"]["visible"] is False
    assert dom["prinModal"]["visible"] is True
    # boot seed + open reseed + the save's refetch
    assert len(calls_to(dom, "GET", r"^/principles$")) == 3


@requires_node
async def test_principles_window_close_discards_the_edit(tmp_path: Path) -> None:
    """Every window dismissal is the modal's own cancel (×, backdrop,
    Escape — the ladder rung): the window closes WITHOUT saving, an
    in-progress edit is discarded, no PATCH ever travels."""
    base = [
        {"op": {"op": "wireForms"}},
        {"op": {"op": "loadSidebarPrinciples"}},
        {"clickIn": {"id": "principles", "op": "principles-open"}},
        {"clickIn": {"id": "principles-modal-list", "op": "prin-edit"}},
    ]
    routes = settings_routes()
    dom = run_webui(
        tmp_path,
        routes=routes,
        sequence=base
        + [
            {"set": {"id": "prin-modal-body", "value": "typed but unsent"}},
            {"click": "principles-modal-close"},
        ],
    )
    assert dom["prinModal"]["visible"] is False
    assert dom["prinModal"]["editor"]["visible"] is False
    assert not calls_to(dom, "PATCH", r"^/principles/")
    # the backdrop click closes too
    dom = run_webui(
        tmp_path, routes=routes, sequence=base + [{"click": "principles-backdrop"}]
    )
    assert dom["prinModal"]["visible"] is False
    # Escape closes (the ladder rung above the settings modal) — the
    # run view stays, no request travels
    dom = run_webui(tmp_path, routes=routes, sequence=base + [{"key": "Escape"}])
    assert dom["prinModal"]["visible"] is False
    assert dom["settings"]["visible"] is False
    assert not calls_to(dom, "PATCH", r"^/principles/")


async def test_settings_open_failure_degrades_into_error_toast(tmp_path: Path) -> None:
    dom = run_webui(
        tmp_path,
        sequence=OPEN_SEQ,
        routes=[
            route("GET", r"^/settings/models$", json_=models_payload()),
            route("GET", r"^/goals$", json_={"goals": []}),
            route("GET", r"^/principles$", json_={"principles": []}),
            route("GET", r"^/settings$", status=500, json_={"error": "boom"}),
        ],
    )
    # The screen still opens (the failed read degrades into a toast).
    assert dom["settings"]["visible"] is True
    toast = dom["toasts"][0]
    assert toast["class"] == "toast error"
    assert toast["children"][0]["text"] == "settings failed"


async def test_settings_save_error_degrades_into_error_toast(tmp_path: Path) -> None:
    dom = run_webui(
        tmp_path,
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "openSettings"}},
            {"set": {"id": "set-completed_retention", "value": "30"}},
            {"click": "settings-save"},
        ],
        routes=settings_routes()
        + [
            route(
                "PATCH",
                r"^/settings$",
                status=400,
                json_={"error": "unknown settings field(s): x"},
            )
        ],
    )
    toast = dom["toasts"][0]
    assert toast["children"][0]["text"] == "save failed"
    assert "unknown settings field" in toast["children"][1]["text"]
    # The edit survives the refusal (the field keeps the typed value).
    assert dom["settings"]["fields"]["set-completed_retention"]["value"] == "30"


async def test_settings_footer_save_closes_and_apply_stays_open(tmp_path: Path) -> None:
    # No diff anywhere: apply persists NOTHING and stays open, save
    # persists nothing either but STILL closes (the deliverable's
    # contract — save is the closing exit).
    base = [
        {"op": {"op": "wireForms"}},
        {"op": {"op": "openSettings"}},
    ]
    dom = run_webui(
        tmp_path,
        sequence=base + [{"click": "settings-apply"}],
        routes=settings_routes(),
    )
    assert dom["state"]["view"] == "settings"
    assert not calls_to(dom, "PATCH", r"^/settings$")
    assert not calls_to(dom, "PUT", r"^/settings/models$")
    dom = run_webui(
        tmp_path, sequence=base + [{"click": "settings-save"}], routes=settings_routes()
    )
    assert not calls_to(dom, "PATCH", r"^/settings$")
    assert not calls_to(dom, "PUT", r"^/settings/models$")
    assert dom["state"]["view"] == "run"


async def test_settings_apply_persists_all_changed_tabs_and_stays(
    tmp_path: Path,
) -> None:
    # Two project tabs carry a diff: one PATCH per tab (project first,
    # github second), the untouched agents tab sends nothing — and the
    # modal stays open.
    dom = run_webui(
        tmp_path,
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "openSettings"}},
            {"set": {"id": "set-completed_retention", "value": "30"}},
            {"op": {"op": "setSettingsTab", "args": ["github"]}},
            {"set": {"id": "set-github_repo", "value": "owner/repo"}},
            {"click": "settings-apply"},
        ],
        routes=settings_routes()
        + [route("PATCH", r"^/settings$", json_=settings_payload())],
    )
    patches = calls_to(dom, "PATCH", r"^/settings$")
    assert [p["body"] for p in patches] == [
        {"completed_retention": "30"},
        {"github_repo": "owner/repo"},
    ]
    assert not calls_to(dom, "PUT", r"^/settings/models$")
    assert dom["state"]["view"] == "settings"


async def test_settings_save_persists_all_changed_tabs_then_closes(
    tmp_path: Path,
) -> None:
    dom = run_webui(
        tmp_path,
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "openSettings"}},
            {"set": {"id": "set-completed_retention", "value": "30"}},
            {"op": {"op": "setSettingsTab", "args": ["github"]}},
            {"set": {"id": "set-github_repo", "value": "owner/repo"}},
            {"op": {"op": "setSettingsTab", "args": ["models-roles"]}},
            {"check": {"id": "set-split_giant_prompt", "on": True}},
            {"click": "settings-save"},
        ],
        routes=settings_routes()
        + [
            route("PATCH", r"^/settings$", json_=settings_payload()),
            route("PUT", r"^/settings/models$", json_=models_payload()),
        ],
    )
    patches = calls_to(dom, "PATCH", r"^/settings$")
    assert [p["body"] for p in patches] == [
        {"completed_retention": "30"},
        {"github_repo": "owner/repo"},
    ]
    puts = calls_to(dom, "PUT", r"^/settings/models$")
    assert len(puts) == 1
    assert puts[0]["body"]["split_giant_prompt"] is True
    # The closing exit: after the saves the run view is back.
    assert dom["state"]["view"] == "run"


async def test_settings_models_put_skipped_without_a_models_diff(
    tmp_path: Path,
) -> None:
    # A project-only change must not PUT the models (the PUT fires
    # only when the models draft differs from its seed).
    dom = run_webui(
        tmp_path,
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "openSettings"}},
            {"set": {"id": "set-completed_retention", "value": "30"}},
            {"click": "settings-apply"},
        ],
        routes=settings_routes()
        + [route("PATCH", r"^/settings$", json_=settings_payload())],
    )
    assert len(calls_to(dom, "PATCH", r"^/settings$")) == 1
    assert not calls_to(dom, "PUT", r"^/settings/models$")


async def test_settings_dirty_highlight_tracks_edits_per_field(
    tmp_path: Path,
) -> None:
    """The dirty-field highlight: any field edited against its loaded
    base carries .set-dirty (text, number and checkbox alike), an
    untouched neighbour stays clean, and RETURNING a field to its
    original value clears the class at once — no save needed."""
    # a text edit highlights exactly its own field
    dom = run_webui(
        tmp_path,
        sequence=OPEN_SEQ + [{"set": {"id": "set-completed_retention", "value": "30"}}],
        routes=settings_routes(),
    )
    fields = dom["settings"]["fields"]
    assert "set-dirty" in fields["set-completed_retention"]["class"]
    assert "set-dirty" not in fields["set-verification"]["class"]

    # the revert clears it immediately, another edit stays highlighted
    dom = run_webui(
        tmp_path,
        sequence=OPEN_SEQ
        + [
            {"set": {"id": "set-completed_retention", "value": "30"}},
            {"set": {"id": "set-completed_retention", "value": "7"}},
            {"set": {"id": "set-max_dev_rounds", "value": "5"}},
        ],
        routes=settings_routes(),
    )
    fields = dom["settings"]["fields"]
    assert "set-dirty" not in fields["set-completed_retention"]["class"]
    assert "set-dirty" in fields["set-max_dev_rounds"]["class"]

    # a checkbox: the same one class, cleared on uncheck
    dom = run_webui(
        tmp_path,
        sequence=OPEN_SEQ
        + [
            {"check": {"id": "set-agent_creates_drafts", "on": True}},
            {"check": {"id": "set-agent_creates_drafts", "on": False}},
            {"check": {"id": "set-generate_task_titles", "on": True}},
        ],
        routes=settings_routes(),
    )
    fields = dom["settings"]["fields"]
    assert "set-dirty" not in fields["set-agent_creates_drafts"]["class"]
    assert "set-dirty" in fields["set-generate_task_titles"]["class"]

    # the boolenum checkboxes (the enum-valued settings rendered as
    # checkboxes): the same one class, on while the checked state
    # differs from the base enum string
    dom = run_webui(
        tmp_path,
        sequence=OPEN_SEQ
        + [
            {"check": {"id": "set-task_isolation", "on": True}},
            {"check": {"id": "set-task_isolation", "on": False}},
            {"op": {"op": "setSettingsTab", "args": ["context"]}},
            {"check": {"id": "set-code_index_mode", "on": True}},
        ],
        routes=settings_routes(),
    )
    fields = dom["settings"]["fields"]
    assert "set-dirty" not in fields["set-task_isolation"]["class"]
    assert "set-dirty" in fields["set-code_index_mode"]["class"]


async def test_settings_dirty_highlight_clears_after_apply_and_save(
    tmp_path: Path,
) -> None:
    """A successful apply/save re-seeds the drafts from the server
    dump — the re-render recomputes every field against the fresh base
    and the highlight is gone naturally (the modal stays open on
    apply, closes on save)."""
    routes = settings_routes() + [
        route("PATCH", r"^/settings$", json_=settings_payload()),
    ]
    dom = run_webui(
        tmp_path,
        sequence=OPEN_SEQ
        + [
            {"set": {"id": "set-completed_retention", "value": "30"}},
            {"set": {"id": "set-verification", "value": "none"}},
            {"click": "settings-apply"},
        ],
        routes=routes,
    )
    fields = dom["settings"]["fields"]
    # the canned PATCH response is the seeded base again
    assert fields["set-completed_retention"]["value"] == "7"
    assert dirty_fields(dom) == []
    assert dom["state"]["view"] == "settings"

    dom = run_webui(
        tmp_path,
        sequence=OPEN_SEQ
        + [
            {"set": {"id": "set-completed_retention", "value": "30"}},
            {"click": "settings-save"},
        ],
        routes=routes,
    )
    assert dirty_fields(dom) == []
    assert dom["state"]["view"] == "run"


async def test_settings_dirty_highlight_masked_secret_and_skills_block(
    tmp_path: Path,
) -> None:
    """The masked token ("***" = the GET sentinel) is never dirty at
    load; a typed value is. The skills editor highlights as a WHOLE
    block (the map travels wholesale)."""
    dom = run_webui(
        tmp_path,
        sequence=OPEN_SEQ
        + [
            {"op": {"op": "setSettingsTab", "args": ["github"]}},
            {"set": {"id": "set-github_token", "value": "fresh"}},
        ],
        routes=settings_routes(),
    )
    assert "set-dirty" in dom["settings"]["fields"]["set-github_token"]["class"]
    assert dirty_fields(dom) == ["set-github_token"]

    dom = run_webui(
        tmp_path,
        sequence=OPEN_SEQ
        + [
            {"op": {"op": "setSettingsTab", "args": ["skills"]}},
            {"set": {"id": "settings-skill-name", "value": "deploy"}},
            {"click": "settings-skill-add"},
        ],
        routes=settings_routes(),
    )
    assert dom["settings"]["skillsBlockClass"] is not None
    assert "set-dirty" in dom["settings"]["skillsBlockClass"]
    assert dirty_fields(dom) == []


async def test_settings_models_fields_dirty_highlight_and_apply_clear(
    tmp_path: Path,
) -> None:
    """The models tab's dynamically rendered inputs highlight per field
    against the mBase snapshot (the slot select, the named ref, the
    split checkbox); a successful apply re-seeds the models draft from
    the PUT response and every class is gone."""
    dom = run_webui(
        tmp_path,
        sequence=OPEN_SEQ
        + [
            {"op": {"op": "setSettingsTab", "args": ["models-roles"]}},
            {"set": {"id": "slot-coding", "value": "named"}},
            {"set": {"id": "slot-named-coding", "value": "openai/gpt-5"}},
            {"check": {"id": "set-split_giant_prompt", "on": True}},
        ],
        routes=settings_routes(),
    )
    roles = dom["settings"]["modelRoles"]
    slot_coding = node_by_id(roles, "slot-coding")
    named_coding = node_by_id(roles, "slot-named-coding")
    slot_research = node_by_id(roles, "slot-research")
    assert slot_coding is not None
    assert named_coding is not None
    assert "set-dirty" in slot_coding["class"]
    assert "set-dirty" in named_coding["class"]
    assert slot_research is not None
    assert "set-dirty" not in slot_research["class"]
    assert "set-dirty" in dom["settings"]["splitClass"]

    dom = run_webui(
        tmp_path,
        sequence=OPEN_SEQ
        + [
            {"op": {"op": "setSettingsTab", "args": ["models-roles"]}},
            {"set": {"id": "slot-coding", "value": "named"}},
            {"set": {"id": "slot-named-coding", "value": "openai/gpt-5"}},
            {"check": {"id": "set-split_giant_prompt", "on": True}},
            {"click": "settings-apply"},
        ],
        routes=settings_routes()
        + [route("PUT", r"^/settings/models$", json_=models_payload())],
    )
    assert len(calls_to(dom, "PUT", r"^/settings/models$")) == 1
    assert dom["settings"]["splitClass"] is not None
    assert "set-dirty" not in dom["settings"]["splitClass"]
    roles = dom["settings"]["modelRoles"]
    assert node_by_id(roles, "slot-named-coding") is None  # back to unset
    slot_coding = node_by_id(roles, "slot-coding")
    assert slot_coding is not None
    assert "set-dirty" not in slot_coding["class"]


async def test_settings_close_returns_to_the_run_view(tmp_path: Path) -> None:
    dom = run_webui(
        tmp_path,
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "openSettings"}},
            {"op": {"op": "closeSettings"}},
        ],
        routes=settings_routes(),
    )
    assert dom["settings"]["visible"] is False
    assert dom["state"]["view"] == "run"


async def test_settings_open_click_shows_the_modal(tmp_path: Path) -> None:
    """The header gear button opens the settings MODAL: the panel is
    shown (hidden removed), the run view is routed away from and the
    three reads land (the same open op the direct op exercises)."""
    dom = run_webui(
        tmp_path,
        sequence=[
            {"op": {"op": "wireForms"}},
            {"click": "settings-open"},
        ],
        routes=settings_routes(),
    )
    assert dom["settings"]["visible"] is True
    assert dom["state"]["view"] == "settings"
    assert dom["settings"]["tabs"]["tasks"]["paneVisible"] is True
    for path in ("/settings", "/settings/models"):
        assert calls_to(dom, "GET", f"^{re.escape(path)}$")
    assert not calls_to(dom, "GET", r"^/goals$")
    assert not calls_to(dom, "GET", r"^/principles$")


async def test_settings_backdrop_and_close_clicks_hide_the_modal(
    tmp_path: Path,
) -> None:
    """Both modal dismissals — the backdrop click and the × button —
    hide the panel and return the run view (the ctx-modal discipline)."""
    dom = run_webui(
        tmp_path,
        sequence=[
            {"op": {"op": "wireForms"}},
            {"click": "settings-open"},
            {"click": "settings-backdrop"},
        ],
        routes=settings_routes(),
    )
    assert dom["settings"]["visible"] is False
    assert dom["state"]["view"] == "run"

    dom = run_webui(
        tmp_path,
        sequence=[
            {"op": {"op": "wireForms"}},
            {"click": "settings-open"},
            {"click": "settings-close"},
        ],
        routes=settings_routes(),
    )
    assert dom["settings"]["visible"] is False
    assert dom["state"]["view"] == "run"


async def test_opening_merge_collapses_the_settings_screen(tmp_path: Path) -> None:
    dom = run_webui(
        tmp_path,
        sequence=[
            {"op": {"op": "wireForms"}},
            {"op": {"op": "openSettings"}},
            {"op": {"op": "openMerge", "args": ["t1"]}},
        ],
        routes=settings_routes()
        + [route("GET", r"^/tasks/t1/merge$", json_=merge_snapshot("t1"))],
    )
    assert dom["settings"]["visible"] is False
    assert dom["merge"]["visible"] is True


async def test_settings_js_served(client: TestClient) -> None:
    resp = await client.get("/settings.js", params={"token": TOKEN})
    assert resp.status == 200
    assert "javascript" in resp.content_type
    body = await resp.text()
    for marker in (
        "initSettingsState",
        "openSettings",
        "closeSettings",
        "saveSettingsTab",
        "saveModels",
        "saveAllSettings",
        "modelsDraftDiffers",
        "applySettingsFrame",
        "applyGoalsFrame",
        "applyPrinciplesFrame",
        "moveGoal",
        "settings_changed",
        "goals_changed",
        "principles_changed",
        "SECRET_MASK",
    ):
        assert marker in body, marker


async def test_settings_js_without_token_is_401(client: TestClient) -> None:
    resp = await client.get("/settings.js")
    assert resp.status == 401


async def test_index_carries_the_settings_screen(client: TestClient) -> None:
    resp = await client.get("/", params={"token": TOKEN})
    assert resp.status == 200
    body = await resp.text()
    for marker in (
        'id="settings-panel"',
        # the modal chrome (the ctx-modal discipline): the backdrop
        # layer + the centered dialog box inside the panel
        'id="settings-backdrop"',
        'class="modal-box settings-box"',
        'aria-modal="true"',
        'aria-labelledby="settings-title"',
        'id="settings-open"',
        'id="settings-close"',
        # the TWELVE-GROUP sidebar: one nav button + one pane per group
        'id="settings-sidebar"',
        'id="settings-main"',
        'id="tab-tasks"',
        'id="tab-git"',
        'id="tab-limits"',
        'id="tab-subagents"',
        'id="tab-context"',
        'id="tab-skills"',
        'id="tab-github"',
        'id="tab-notify"',
        'id="tab-voice"',
        'id="tab-models-roles"',
        'id="tab-providers"',
        'id="tab-chains"',
        'id="settings-tab-tasks"',
        'id="settings-tab-git"',
        'id="settings-tab-limits"',
        'id="settings-tab-subagents"',
        'id="settings-tab-context"',
        'id="settings-tab-skills"',
        'id="settings-tab-github"',
        'id="settings-tab-notify"',
        'id="settings-tab-voice"',
        'id="settings-tab-models-roles"',
        'id="settings-tab-providers"',
        'id="settings-tab-chains"',
        # the old four-tab bar is gone
        # the tasks group's fields
        'id="set-completed_retention"',
        'id="set-verification"',
        'id="set-gp-tester"',
        # the environment cluster (the TUI Project-environment parity)
        'id="set-isolation_start_branch"',
        '<select id="set-parallel_testers">',
        '<select id="set-worktree_removal">',
        '<select id="set-worktree_snapshot">',
        'id="set-keep_awake"',
        'id="set-mcp_enabled"',
        'id="set-hard_sandbox"',
        '<select id="set-principles_mode">',
        # the two-valued enums render as checkboxes (checked = the
        # on-value: worktree / on)
        'id="set-task_isolation" type="checkbox"',
        'id="set-agent_creates_drafts"',
        # the agents tab
        'id="set-subagents_coder"',
        # the multi-valued enums STAY selects
        '<select id="set-web_fetch_mode">',
        'id="set-code_index_mode" type="checkbox"',
        # the runtime cluster (the TUI Agent-runtime parity)
        'id="set-local_network_allow"',
        'id="set-eviction_hint"',
        'id="set-auto_context_unloading"',
        'id="set-todo_tail"',
        'id="set-background_compaction"',
        'id="set-thinking_keep_recent_turns"',
        'id="set-compaction_resume_min_tokens"',
        '<select id="set-stall_nudge">',
        '<select id="set-tool_batch_limit">',
        'id="set-task_sizer"',
        'id="set-redact_secrets_on_completion"',
        'id="settings-skills"',
        # github / notifications
        'id="set-github_enabled"',
        'id="set-github_token"',
        'id="set-ntfy_topic"',
        # the models groups (roles / providers / chains) + the catalog
        # filter (the TUI #mc-model-filter parity)
        'id="settings-model-roles"',
        'id="settings-role-maps"',
        'id="set-split_giant_prompt"',
        'id="settings-prov-filter"',
        # the ONE common footer (apply persists + stays, save persists
        # + closes — the per-tab buttons are gone)
        'id="settings-footer"',
        'id="settings-apply"',
        'id="settings-save"',
        # the goals (the registries live in the standalone windows —
        # no settings-tab markup for either)
        'id="goal-new-title"',
        'id="goal-editor"',
        'id="goal-move-up"',
        'id="goal-move-down"',
        # the standalone goals window (the sidebar's Goals section
        # modal — the shared chrome + create form + tree + editor)
        'id="goals-modal"',
        'id="goals-backdrop"',
        'id="goals-modal-close"',
        'id="goals-modal-list"',
        # the standalone principles window (the sidebar's «→ all
        # principles…» modal — the shared chrome + list + editor)
        'id="principles-modal"',
        'id="principles-backdrop"',
        'id="principles-modal-close"',
        'id="principles-modal-list"',
        'id="prin-modal-editor"',
        'id="prin-modal-body"',
        'id="prin-modal-status"',
        'id="prin-modal-save"',
        'id="prin-modal-cancel"',
    ):
        assert marker in body, marker
    # the removed goals tab left NO markup behind (the removal task's
    # regression probe over the served page)
    for gone in (
        'id="tab-goals"',
        'id="settings-tab-goals"',
        'id="settings-goals"',
        # the header's refresh button (removed — openSettings reloads
        # /settings, /settings/models and /goals on every open anyway)
        'id="settings-refresh"',
        # the per-tab save buttons (replaced by the ONE common footer)
        'id="settings-save-project"',
        'id="settings-save-agents"',
        'id="settings-save-github"',
        'id="settings-save-models"',
    ):
        assert gone not in body, gone


async def test_app_js_carries_the_settings_surface(client: TestClient) -> None:
    resp = await client.get("/app.js", params={"token": TOKEN})
    assert resp.status == 200
    body = await resp.text()
    for marker in (
        "openSettings",
        "closeSettings",
        "setSettingsTab",
        "openGoalsModal",
        "closeGoalsModal",
        "renderSettings",
        "applySettingsFrame",
        "applyGoalsFrame",
        "applyPrinciplesFrame",
        "settings_changed",
        "goals_changed",
        "principles_changed",
        "DRSettings",
    ):
        assert marker in body, marker


# -- task header (the selected task's summary strip) + the context/goal modals ------


async def test_index_carries_the_task_header_and_modals(client: TestClient) -> None:
    # The header strip lives in the MAIN column ABOVE the history band
    # (#main-row); the context modal + the goal picker are modal layers
    # of their own, started hidden like every other one.
    resp = await client.get("/", params={"token": TOKEN})
    assert resp.status == 200
    body = await resp.text()
    for marker in (
        'id="task-header"',
        'id="th-kind"',
        'id="th-id"',
        'id="th-title"',
        'id="th-created"',
        'id="th-status"',
        'id="th-timer"',
        'id="th-ctx"',
        'id="th-goal-row"',
        'id="th-goal"',
        'id="th-goal-btn"',
        'id="th-branch"',
        'id="th-rounds"',
        'id="th-cost"',
        'id="ctx-modal"',
        'id="ctx-modal-title"',
        'id="ctx-modal-close"',
        'id="ctx-tabs"',
        'id="ctx-body"',
        'id="goal-picker"',
        'id="goal-picker-select"',
        'id="goal-picker-save"',
    ):
        assert marker in body, marker
    # Layout contract: the strip is a child of #main-col rendered BEFORE
    # the history band.
    main_col = body.index('id="main-col"')
    assert main_col < body.index('id="task-header"') < body.index('id="main-row"')


async def test_app_js_carries_the_header_surface(client: TestClient) -> None:
    resp = await client.get("/app.js", params={"token": TOKEN})
    assert resp.status == 200
    body = await resp.text()
    for marker in (
        "loadHeader",
        "fallbackHeader",
        "maybeRefreshHeader",
        "tickHeader",
        "renderHeader",
        "headerAgeSeconds",
        "/header",
        # the context modal
        "openCtxModal",
        "closeCtxModal",
        "setCtxTab",
        "loadCtx",
        "renderCtxModal",
        "/context",
        # the goal picker + the goal PATCH
        "openGoalPicker",
        "closeGoalPicker",
        "saveGoalPicker",
        "setGoal",
        "goal_id",
    ):
        assert marker in body, marker


async def test_index_carries_the_stats_modal(client: TestClient) -> None:
    """The statistics modal (the TUI Ctrl+G dialog's web counterpart):
    the header's icon-only bar-chart entry + the shared modal chrome
    (the body renders fresh per renderStatsModal)."""
    resp = await client.get("/", params={"token": TOKEN})
    assert resp.status == 200
    body = await resp.text()
    for marker in (
        'id="stats-open"',
        'id="stats-modal"',
        'id="stats-modal-title"',
        'id="stats-modal-close"',
        'id="stats-backdrop"',
        'id="stats-tabs"',
        'id="stats-body"',
    ):
        assert marker in body, marker
    # The entry is an icon-only header button (the gear/panel discipline),
    # trailing the deps toggle in the header's right group.
    hdr = body[body.index('id="hdr"') : body.index("</header>")]
    assert 'id="stats-open"' in hdr
    start = body.index('id="stats-open"')
    btn_start = body.rindex("<button", 0, start)
    btn = body[btn_start : body.index("</button>", start) + len("</button>")]
    assert "<svg" in btn, "the statistics entry must render the chart icon"
    assert 'aria-label="statistics"' in btn
    assert ">statistics<" not in btn, "no text label on the icon-only button"
    assert body.index('id="deps-toggle"') < body.index('id="stats-open"')


async def test_app_js_carries_the_stats_surface(client: TestClient) -> None:
    resp = await client.get("/app.js", params={"token": TOKEN})
    assert resp.status == 200
    body = await resp.text()
    for marker in (
        "openStatsModal",
        "closeStatsModal",
        "setStatsTab",
        "setStatsPeriod",
        "loadStats",
        "renderStatsModal",
        "renderStatsProjectBody",
        "renderStatsTokensBody",
        "sparkline",
        "createElementNS",
        "/stats?days=",
    ):
        assert marker in body, marker


async def test_task_header_endpoint_payload(client: TestClient) -> None:
    # GET /tasks/{id}/header: the identity fields + the ticking timer's
    # anchor (status_changed_at), the cost, the rounds and the goal —
    # linked through the same PATCH the header's goal button issues.
    created = await client.post(
        "/tasks",
        json={"text": "Fix the header strip", "kind": "bug"},
        headers=AUTH,
    )
    assert created.status == 201
    task_id = (await created.json())["task"]["id"]
    goal = await client.post(
        "/goals", json={"title": "Web UI", "type": "goal"}, headers=AUTH
    )
    assert goal.status == 201
    goal_id = (await goal.json())["id"]
    linked = await client.patch(
        f"/tasks/{task_id}", json={"goal_id": goal_id}, headers=AUTH
    )
    assert linked.status == 200
    assert (await linked.json())["task"]["goal_id"] == goal_id

    resp = await client.get(f"/tasks/{task_id}/header", headers=AUTH)
    assert resp.status == 200
    payload = await resp.json()
    assert payload["task"] == task_id
    assert payload["kind"] == "bug"
    assert payload["title"] == "Fix the header strip"
    assert payload["status"] == "queued"
    assert payload["created_at"] is not None
    assert payload["cost_usd"] == 0.0
    assert payload["rounds"] == {"tester": 0, "resolver": 0, "fix": 0}
    assert payload["goal"] == {"id": goal_id, "title": "Web UI", "type": "goal"}
    assert payload["context"] is None  # never run — nothing to count

    # The unlink half of the same surface.
    unlinked = await client.patch(
        f"/tasks/{task_id}", json={"goal_id": None}, headers=AUTH
    )
    assert unlinked.status == 200
    fresh = await client.get(f"/tasks/{task_id}/header", headers=AUTH)
    assert (await fresh.json())["goal"] is None


async def test_patch_task_goal_unknown_id_is_400(client: TestClient) -> None:
    created = await client.post("/tasks", json={"text": "x"}, headers=AUTH)
    task_id = (await created.json())["task"]["id"]
    resp = await client.patch(
        f"/tasks/{task_id}", json={"goal_id": "nope"}, headers=AUTH
    )
    assert resp.status == 400
    assert "unknown goal id" in (await resp.json())["error"]


async def test_task_summary_carries_the_header_fields(client: TestClient) -> None:
    # The list surface carries the additive header fields (the strip's
    # instant fallback render source).
    created = await client.post("/tasks", json={"text": "body"}, headers=AUTH)
    summary = (await created.json())["task"]
    for field in (
        "status_changed_at",
        "cost_usd",
        "fix_rounds",
        "model_request_count",
        "isolation_pinned",
    ):
        assert field in summary, field


async def test_task_summary_carries_the_search_fields(
    client: TestClient, manager: TaskManager
) -> None:
    # The task-search dialog's additive fields: the first-prompt
    # snippet (from the skeleton, pending_input fallback), the
    # hook-merge-failed marker, the last error-looking event and the
    # completion stamp. Plain additive keys — the older clients ignore
    # them.
    created = await client.post("/tasks", json={"text": "fix the login"}, headers=AUTH)
    summary = (await created.json())["task"]
    assert summary["first_prompt"] == "fix the login"
    assert summary["hook_merge_failed"] is False
    assert summary["last_error"] == ""
    assert summary["completed_at"] is None
    # the mergedness probe never runs for a non-completed task: the
    # flag stays None (the single-task responses never carry it)
    assert summary["unmerged"] is None
    # the skeleton + the event log drive the richer fields
    from drcode.models import TaskEvent, TaskStatus

    task_id = summary["id"]
    task = manager.get(task_id)
    task.skeleton = {"prompts": ["  a  very   long brief  "]}
    task.events = [
        TaskEvent(kind="system", text="run started"),
        TaskEvent(kind="system", text="tester FAILED: 2 checks red"),
    ]
    task.hook_merge_failed = True
    # a completed sibling: the list refetch runs the batched mergedness
    # probe (no git repo in the tmp project → degrades to "merged"),
    # the non-completed row keeps its None
    other = await client.post("/tasks", json={"text": "merge me"}, headers=AUTH)
    other_id = (await other.json())["task"]["id"]
    manager.get(other_id).status = TaskStatus.COMPLETED
    listed = await client.get("/tasks", headers=AUTH)
    row = next(t for t in (await listed.json())["tasks"] if t["id"] == task_id)
    assert row["first_prompt"] == "a very long brief"
    assert row["hook_merge_failed"] is True
    assert row["last_error"] == "tester FAILED: 2 checks red"
    assert row["unmerged"] is None
    done_row = next(t for t in (await listed.json())["tasks"] if t["id"] == other_id)
    assert done_row["unmerged"] is False


async def test_task_context_endpoint_breakdown(
    client: TestClient, manager: TaskManager
) -> None:
    # GET /tasks/{id}/context: one report per agent (dev / tester /
    # resolver), the ≈ part-kind layout over the persisted transcripts,
    # the exact usage and the run model keys.
    created = await client.post("/tasks", json={"text": "body"}, headers=AUTH)
    task_id = (await created.json())["task"]["id"]
    task = manager.get(task_id)
    task.messages = [
        {
            "kind": "request",
            "parts": [{"part_kind": "user-prompt", "content": "please fix it"}],
        },
        {
            "kind": "response",
            "parts": [
                {
                    "part_kind": "tool-call",
                    "tool_name": "run_bash",
                    "tool_call_id": "c1",
                    "args": {"command": "pytest"},
                },
                {"part_kind": "text", "content": "done"},
            ],
            "usage": {"input_tokens": 100, "output_tokens": 20},
        },
        {
            "kind": "request",
            "parts": [
                {
                    "part_kind": "tool-return",
                    "tool_call_id": "c1",
                    "tool_name": "run_bash",
                    "content": "1 passed " * 40,
                },
            ],
        },
        {
            "kind": "response",
            "parts": [{"part_kind": "text", "content": "green"}],
            "usage": {"input_tokens": 300, "output_tokens": 10},
        },
    ]
    task.tester_messages = [
        [
            {
                "kind": "response",
                "parts": [{"part_kind": "text", "content": "verified"}],
                "usage": {"input_tokens": 50, "output_tokens": 5},
            }
        ]
    ]
    resp = await client.get(f"/tasks/{task_id}/context", headers=AUTH)
    assert resp.status == 200
    payload = await resp.json()
    assert payload["task"] == task_id
    agents = [a["agent"] for a in payload["agents"]]
    assert agents == ["dev", "tester", "resolver"]
    dev, tester, resolver = payload["agents"]
    assert dev["requests"] == 2
    assert dev["usage"]["input_tokens"] == 400
    assert dev["usage"]["output_tokens"] == 30
    assert dev["message_count"] == 4
    assert dev["tool_calls"] == 1
    assert tester["requests"] == 1
    assert resolver["message_count"] == 0
    labels = {a["agent"]: a["label"] for a in payload["agents"]}
    assert labels == {
        "dev": "development",
        "tester": "testing",
        "resolver": "resolver",
    }
    # The ≈ component buckets exist for every agent, the tool result of
    # the dev transcript is counted (and listed among the heaviest).
    assert any(
        c["label"] == "tool results" and c["tokens"] > 0 for c in dev["components"]
    )
    assert any(h["tool_name"] == "run_bash" for h in dev["heaviest"])
    assert dev["components"][0]["label"] == "user prompts"


async def test_task_header_context_counter_reads_the_last_transcript(
    client: TestClient, manager: TaskManager
) -> None:
    # The header's counter measures the LAST agent's context fill (the
    # shared last_agent heuristic): a tester round after a dev run moves
    # the counter onto the tester transcript.
    created = await client.post("/tasks", json={"text": "body"}, headers=AUTH)
    task_id = (await created.json())["task"]["id"]
    task = manager.get(task_id)
    task.messages = [
        {
            "kind": "response",
            "parts": [],
            "usage": {"input_tokens": 100, "output_tokens": 10},
        }
    ]
    task.tester_messages = [
        [
            {
                "kind": "response",
                "parts": [],
                "usage": {"input_tokens": 500, "output_tokens": 25},
            }
        ]
    ]
    resp = await client.get(f"/tasks/{task_id}/header", headers=AUTH)
    payload = await resp.json()
    assert payload["context"] == {"agent": "tester", "tokens": 525}
    assert payload["rounds"]["tester"] == 1


def dump_texts(node: dict[str, Any]) -> list[str]:
    """Every textContent in a dumped subtree (the DOM shim does NOT fold
    children into the parent's textContent, so containers are read by
    walking their rendered children)."""
    out = [node["text"]] if node.get("text") else []
    for child in node.get("children", []):
        out.extend(dump_texts(child))
    return out


def ctx_body_text(dom: dict[str, Any]) -> str:
    """The rendered text of the context modal's body."""
    return "\n".join(dump_texts(dom["ctxModal"]["body"]))


def header_payload(status: str, **over: Any) -> dict[str, Any]:
    """A canned GET /tasks/{id}/header payload (the fields the strip
    renders)."""
    payload: dict[str, Any] = {
        "task": "t1",
        "kind": "feature",
        "title": "T",
        "status": status,
        "verification": None,
        "created_at": None,
        "status_changed_at": None,
        "cost_usd": 0.0,
        "model_request_count": 0,
        "rounds": {"tester": 0, "resolver": 0, "fix": 0},
        "goal": None,
        "branch": None,
        "context": None,
    }
    payload.update(over)
    return payload


@requires_node
async def test_task_header_renders_on_selection_and_status_frame(
    tmp_path: Path,
) -> None:
    # The strip renders the fallback summary the moment a selection
    # happens, then swaps to the /header payload; a task_status frame of
    # the selected task refetches it (the new anchor) and moves the
    # status chip; a frame of ANOTHER task fetches nothing.
    header_active = header_payload(
        "active",
        kind="bug",
        title="Fix  the  strip",
        created_at="2026-12-16T10:00:00+00:00",
        status_changed_at="2026-12-16T10:00:00+00:00",
        cost_usd=0.0123,
        rounds={"tester": 2, "resolver": 0, "fix": 1},
        goal={"id": "g1", "title": "Web UI", "type": "goal"},
        branch={"name": "drcode/t1", "worktree": True},
        context={"agent": "dev", "tokens": 12300},
    )
    routes = [
        route("GET", r"^/tasks$", json_={"tasks": [task_summary_payload("t1")]}),
        route("GET", r"^/tasks/t1/header$", json_=header_active),
    ]
    dom = run_webui(
        tmp_path,
        routes=routes,
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "wireForms"}},
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"wait": 0},
        ],
    )
    assert dom["header"]["visible"] is True
    assert dom["header"]["kind"] == "bug"
    assert dom["header"]["id"] == "#t1"
    # The whitespace-normalized title (the CSS ellipsis does the cutting).
    assert dom["header"]["title"] == "Fix the strip"
    assert dom["header"]["status"] == "active"
    # The timer is live on an active task; the created stamp is rendered.
    assert dom["header"]["timer"]["hidden"] is False
    assert dom["header"]["timer"]["text"].startswith("⏱ ")
    assert dom["header"]["created"]["hidden"] is False
    assert dom["header"]["cost"]["text"] == "$0.01"
    assert dom["header"]["rounds"]["text"] == "⟳ test 2 · fix 1"
    assert dom["header"]["branch"]["text"] == "⎇ drcode/t1"
    assert dom["header"]["goal"] == "◎ Web UI"
    assert dom["header"]["ctx"] == "🧠 12.3k"

    # A status transition of the SELECTED task refetches the header (one
    # deduped GET per burst).
    dom = run_webui(
        tmp_path,
        routes=routes,
        sequence=[
            {"op": {"op": "wireForms"}},
            {
                "frame": frame(
                    "task_created", task="t1", title="Fix", kind="bug", origin="rest"
                )
            },
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"wait": 0},
            {"frame": frame("task_status", task="t1", status="testing", old="active")},
            {"wait": 0},
        ],
    )
    header_gets = [
        c["path"]
        for c in dom["calls"]
        if c["method"] == "GET" and c["path"].endswith("/header")
    ]
    assert header_gets == ["/tasks/t1/header", "/tasks/t1/header"]

    # A frame of a DIFFERENT task refreshes nothing.
    dom = run_webui(
        tmp_path,
        routes=routes,
        sequence=[
            {"op": {"op": "wireForms"}},
            {
                "frame": frame(
                    "task_created", task="t1", title="Fix", kind="bug", origin="rest"
                )
            },
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"wait": 0},
            {"frame": frame("task_status", task="t9", status="active", old="queued")},
            {"wait": 0},
        ],
    )
    header_gets = [
        c["path"]
        for c in dom["calls"]
        if c["method"] == "GET" and c["path"].endswith("/header")
    ]
    assert header_gets == ["/tasks/t1/header"]


@requires_node
async def test_task_header_without_goal_shows_dot_not_text(tmp_path: Path) -> None:
    # A task with NO goal: the chip keeps its place in the strip but the
    # «no goal» placeholder text is gone — only the grey dot span (now
    # visible) and the assign/change button remain. A goal arriving
    # later (the real /header payload) hides the dot again.
    dot_header = header_payload("queued", goal=None)
    goal_header = header_payload(
        "queued", goal={"id": "g1", "title": "Web UI", "type": "goal"}
    )
    routes = [
        route("GET", r"^/tasks/t1/header$", json_=dot_header),
    ]
    base = [
        {"op": {"op": "wireForms"}},
        {
            "frame": frame(
                "task_created", task="t1", title="T", kind="feature", origin="rest"
            )
        },
        {"op": {"op": "selectTask", "args": ["t1"]}},
        {"wait": 0},
    ]
    dom = run_webui(tmp_path, routes=routes, sequence=base)
    assert dom["header"]["visible"] is True
    assert "no goal" not in dom["header"]["goal"]
    assert dom["header"]["goal"] == ""
    # the grey dot is the chip's only content; the goal button stays
    # clickable (the assign/change entry point).
    assert dom["header"]["goalDot"]["hidden"] is False
    assert dom["toolbar"]["hold"]["hidden"] is False  # the strip is alive
    assert dom["goalPicker"]["visible"] is False

    # The goal assigned: the dot hides, the title renders as before.
    dom = run_webui(
        tmp_path,
        routes=[
            route("GET", r"^/tasks/t1/header$", json_=goal_header),
        ],
        sequence=base,
    )
    assert dom["header"]["goal"] == "◎ Web UI"
    assert dom["header"]["goalDot"]["hidden"] is True


@requires_node
async def test_task_header_hides_without_selection_and_timer_for_static_statuses(
    tmp_path: Path,
) -> None:
    # No selection → the strip hides; a queued (timerless) header shows
    # the status chip but keeps the ⏱ chip hidden, and tickHeader() is a
    # no-op for it.
    routes = [
        route("GET", r"^/tasks/t1/header$", json_=header_payload("queued")),
    ]
    dom = run_webui(
        tmp_path,
        routes=routes,
        sequence=[
            {"op": {"op": "wireForms"}},
            {
                "frame": frame(
                    "task_created", task="t1", title="T", kind="feature", origin="rest"
                )
            },
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"wait": 0},
            {"op": {"op": "tickHeader"}},
        ],
    )
    assert dom["header"]["visible"] is True
    assert dom["header"]["timer"]["hidden"] is True
    # The zero rounds / null branch / zero cost chips hide themselves.
    assert dom["header"]["rounds"]["hidden"] is True
    assert dom["header"]["branch"]["hidden"] is True
    assert dom["header"]["cost"]["text"] == "$0.00"

    # Deselecting (a removed task) hides the strip again.
    dom = run_webui(
        tmp_path,
        routes=routes,
        sequence=[
            {"op": {"op": "wireForms"}},
            {
                "frame": frame(
                    "task_created", task="t1", title="T", kind="feature", origin="rest"
                )
            },
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"wait": 0},
            {"frame": frame("task_removed", task="t1")},
            {"wait": 0},
        ],
    )
    assert dom["header"]["visible"] is False


@requires_node
async def test_task_header_context_modal_opens_with_per_agent_tabs(
    tmp_path: Path,
) -> None:
    # The header's context counter opens ONE modal whose tabs are the
    # task's agents WITH a transcript (the resolver never ran → no tab);
    # the default tab is the agent the header counter measures; a tab
    # click swaps the body; ×/Escape close it.
    context = {
        "task": "t1",
        "cost_usd": 0.5,
        "agents": [
            {
                "agent": "dev",
                "label": "development",
                "model_key": None,
                "message_count": 4,
                "tool_calls": 1,
                "compacted": False,
                "requests": 2,
                "usage": {
                    "input_tokens": 400,
                    "output_tokens": 30,
                    "cache_read_tokens": 0,
                    "cache_write_tokens": 0,
                },
                "last_cache_read": 0,
                "last_cache_write": 0,
                "system": None,
                "components": [
                    {"label": "user prompts", "tokens": 120, "count": 1},
                    {"label": "retry prompts", "tokens": 0, "count": 0},
                    {"label": "compaction summary", "tokens": 0, "count": 0},
                    {"label": "generation", "tokens": 30, "count": None},
                    {"label": "tool results", "tokens": 400, "count": 1},
                ],
                "heaviest": [
                    {
                        "tool_name": "run_bash",
                        "label": "run_bash: pytest",
                        "tokens": 400,
                    }
                ],
            },
            {
                "agent": "tester",
                "label": "testing",
                "model_key": "openai/gpt",
                "message_count": 1,
                "tool_calls": 0,
                "compacted": False,
                "requests": 1,
                "usage": {
                    "input_tokens": 50,
                    "output_tokens": 5,
                    "cache_read_tokens": 0,
                    "cache_write_tokens": 0,
                },
                "last_cache_read": 0,
                "last_cache_write": 0,
                "system": None,
                "components": [
                    {"label": "user prompts", "tokens": 0, "count": 0},
                    {"label": "retry prompts", "tokens": 0, "count": 0},
                    {"label": "compaction summary", "tokens": 0, "count": 0},
                    {"label": "generation", "tokens": 5, "count": None},
                    {"label": "tool results", "tokens": 0, "count": 0},
                ],
                "heaviest": [],
            },
            {
                "agent": "resolver",
                "label": "resolver",
                "model_key": None,
                "message_count": 0,
                "tool_calls": 0,
                "compacted": False,
                "requests": 0,
                "usage": {
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "cache_read_tokens": 0,
                    "cache_write_tokens": 0,
                },
                "last_cache_read": 0,
                "last_cache_write": 0,
                "system": None,
                "components": [],
                "heaviest": [],
            },
        ],
    }
    routes = [
        route("GET", r"^/tasks/t1/context$", json_=context),
        route("GET", r"^/tasks/t1$", json_=task_detail_payload("t1", [])),
        route(
            "GET",
            r"^/tasks/t1/header$",
            json_=header_payload(
                "queued",
                cost_usd=0.5,
                rounds={"tester": 1, "resolver": 0, "fix": 0},
                context={"agent": "tester", "tokens": 55},
            ),
        ),
    ]
    dom = run_webui(
        tmp_path,
        routes=routes,
        sequence=[
            {"op": {"op": "wireForms"}},
            {
                "frame": frame(
                    "task_created", task="t1", title="T", kind="feature", origin="rest"
                )
            },
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"wait": 0},
            {"click": "th-ctx"},
            {"wait": 0},
        ],
    )
    assert dom["ctxModal"]["visible"] is True
    assert dom["ctxModal"]["title"] == "context · #t1"
    tabs = dom["ctxModal"]["tabs"]["children"]
    assert [t["text"] for t in tabs] == ["development", "testing"]
    # The default tab: the agent the header counter measures (tester).
    assert tabs[1]["class"] == "ctx-tab active"
    body_text = ctx_body_text(dom)
    assert "model: openai/gpt" in body_text
    assert "1 msg · 1 req" in body_text
    assert "exact usage" in body_text

    # A tab click swaps the active tab + the body (delegated dispatch,
    # the same walk-up-the-.action the merge screen's rows use).
    dom = run_webui(
        tmp_path,
        routes=routes,
        sequence=[
            {"op": {"op": "wireForms"}},
            {
                "frame": frame(
                    "task_created", task="t1", title="T", kind="feature", origin="rest"
                )
            },
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"wait": 0},
            {"click": "th-ctx"},
            {"wait": 0},
            {"clickIn": {"id": "ctx-tabs", "op": "ctx-tab"}},
        ],
    )
    tabs = dom["ctxModal"]["tabs"]["children"]
    assert tabs[0]["class"] == "ctx-tab active"
    body_text = ctx_body_text(dom)
    assert "model: —" in body_text
    assert "run_bash: pytest" in body_text
    assert "4 msg · 2 req" in body_text

    # Escape closes without any request; the × button too.
    for closer in ({"key": "Escape"}, {"click": "ctx-modal-close"}):
        dom = run_webui(
            tmp_path,
            routes=routes,
            sequence=[
                {"op": {"op": "wireForms"}},
                {
                    "frame": frame(
                        "task_created",
                        task="t1",
                        title="T",
                        kind="feature",
                        origin="rest",
                    )
                },
                {"op": {"op": "selectTask", "args": ["t1"]}},
                {"wait": 0},
                {"click": "th-ctx"},
                {"wait": 0},
                closer,
            ],
        )
        assert dom["ctxModal"]["visible"] is False


@requires_node
async def test_context_modal_without_any_transcript_shows_empty_note(
    tmp_path: Path,
) -> None:
    # A task no agent has worked on yet: every tab is hidden (no data),
    # the body degrades to an explicit empty note instead of a report.
    context = {
        "task": "t1",
        "cost_usd": 0.0,
        "agents": [
            {
                "agent": agent,
                "label": label,
                "model_key": None,
                "message_count": 0,
                "tool_calls": 0,
                "compacted": False,
                "requests": 0,
                "usage": {
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "cache_read_tokens": 0,
                    "cache_write_tokens": 0,
                },
                "last_cache_read": 0,
                "last_cache_write": 0,
                "system": None,
                "components": [],
                "heaviest": [],
            }
            for agent, label in (
                ("dev", "development"),
                ("tester", "testing"),
                ("resolver", "resolver"),
            )
        ],
    }
    dom = run_webui(
        tmp_path,
        routes=[
            route("GET", r"^/tasks/t1/context$", json_=context),
            route("GET", r"^/tasks/t1$", json_=task_detail_payload("t1", [])),
            route("GET", r"^/tasks/t1/header$", json_=header_payload("queued")),
        ],
        sequence=[
            {"op": {"op": "wireForms"}},
            {
                "frame": frame(
                    "task_created", task="t1", title="T", kind="feature", origin="rest"
                )
            },
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"wait": 0},
            {"click": "th-ctx"},
            {"wait": 0},
        ],
    )
    assert dom["ctxModal"]["visible"] is True
    assert dom["ctxModal"]["tabs"]["children"] == []
    assert "(no transcript yet)" in ctx_body_text(dom)


@requires_node
async def test_context_modal_failure_degrades_to_error_toast(
    tmp_path: Path,
) -> None:
    # A failed /context fetch closes the modal and lands an error toast
    # (the same degradation discipline as every other REST op).
    dom = run_webui(
        tmp_path,
        routes=[
            route("GET", r"^/tasks/t1/context$", status=500, json_={"error": "boom"}),
            route("GET", r"^/tasks/t1$", json_=task_detail_payload("t1", [])),
        ],
        sequence=[
            {"op": {"op": "wireForms"}},
            {
                "frame": frame(
                    "task_created", task="t1", title="T", kind="feature", origin="rest"
                )
            },
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"wait": 0},
            {"click": "th-ctx"},
            {"wait": 0},
        ],
    )
    assert dom["ctxModal"]["visible"] is False
    (toast,) = dom["toasts"]
    assert toast["class"] == "toast error"
    assert toast["children"][0]["text"] == "context failed"
    assert toast["children"][1]["text"] == "boom"


# -- the statistics modal (the header's chart button; the TUI Ctrl+G
#    dialog's web counterpart over GET /stats) --------------------------------------


def stats_payload_fixture() -> dict[str, Any]:
    """A canned GET /stats payload: two project days (one with finished
    stays, one empty), one usage day with two model keys + the period
    totals, one frozen-cost agent row."""
    return {
        "project": {
            "days": [
                {
                    "date": "2026-12-07",
                    "created": 0,
                    "completed": 0,
                    "cancelled": 0,
                    "failed": 0,
                    "avg_dev_seconds": None,
                    "avg_testing_seconds": None,
                    "avg_resolver_seconds": None,
                },
                {
                    "date": "2026-12-08",
                    "created": 2,
                    "completed": 1,
                    "cancelled": 1,
                    "failed": 0,
                    "avg_dev_seconds": 3720.0,
                    "avg_testing_seconds": None,
                    "avg_resolver_seconds": 90.0,
                },
            ],
        },
        "usage": {
            "days": [
                {
                    "date": "2026-12-08",
                    "models": [
                        {
                            "key": "coding/openai/gpt-5",
                            "requests": 2,
                            "input": 3000,
                            "output": 200,
                            "cache_read": 1500,
                            "cache_write": 0,
                            "hit_rate": 0.5,
                            "cost_usd": 1.9,
                        },
                        {
                            "key": "tester/openai/gpt-5",
                            "requests": 1,
                            "input": 4000,
                            "output": 100,
                            "cache_read": 0,
                            "cache_write": 0,
                            "hit_rate": 0.0,
                            "cost_usd": None,
                        },
                    ],
                },
            ],
            "totals": {
                "requests": 3,
                "input": 7000,
                "output": 300,
                "cache_read": 1500,
                "cache_write": 0,
                "hit_rate": 1500 / 7000,
                "cost_usd": 1.9,
            },
            "agents": [
                {
                    "date": "2026-12-08",
                    "role": "coding",
                    "sessions": 4,
                    "avg_cost_usd": 0.125,
                    "total_cost_usd": 0.5,
                },
            ],
        },
    }


def stats_routes() -> list[dict[str, Any]]:
    """The canned /stats transport: both window sizes answer with the
    same fixture (the period switch is asserted on the REQUEST path)."""
    return [
        route("GET", r"^/stats\?days=14$", json_=stats_payload_fixture()),
        route("GET", r"^/stats\?days=30$", json_=stats_payload_fixture()),
    ]


OPEN_STATS_SEQ = [
    {"op": {"op": "wireForms"}},
    {"click": "stats-open"},
    {"wait": 0},
]


@requires_node
async def test_stats_modal_project_tab_renders_table_and_sparklines(
    tmp_path: Path,
) -> None:
    dom = run_webui(tmp_path, routes=stats_routes(), sequence=OPEN_STATS_SEQ)
    assert dom["statsModal"]["visible"] is True
    assert dom["statsModal"]["title"] == "statistics"
    tabs = dom["statsModal"]["tabs"]["children"]
    assert [t["text"] for t in tabs] == ["Project", "Tokens"]
    assert tabs[0]["class"] == "stats-tab active"
    body = dom["statsModal"]["body"]["children"]
    # The window toggle opens the tab: the active 14 preselected.
    period = body[0]
    assert [c["text"] for c in period["children"]] == ["14 d", "30 d"]
    assert period["children"][0]["class"] == "stats-period-btn active"
    # The funnel table, newest day on top, the on-the-fly averages
    # human-formatted ("—" when nothing finished that day).
    table = body[1]
    assert table["tag"] == "TABLE"
    head = table["children"][0]["children"][0]["children"]
    assert [c["text"] for c in head] == [
        "Date",
        "Created",
        "Completed",
        "Cancelled",
        "Failed",
        "Dev",
        "Testing",
        "Resolve",
    ]
    rows = table["children"][1]["children"]
    assert [r["children"][0]["text"] for r in rows] == ["2026-12-08", "2026-12-07"]
    assert [c["text"] for c in rows[0]["children"]] == [
        "2026-12-08",
        "2",
        "1",
        "1",
        "0",
        "1 h 2 min",
        "—",
        "1 min 30 s",
    ]
    assert rows[1]["children"][5]["text"] == "—"
    # Two sparklines over the same window (created/completed, oldest →
    # newest left → right) — inline SVG polylines.
    sparks = body[2]
    assert [r["children"][0]["text"] for r in sparks["children"]] == [
        "Created",
        "Completed",
    ]
    poly = sparks["children"][0]["children"][1]["children"][0]
    assert poly["tag"] == "POLYLINE"
    assert poly["attrs"]["points"] == "0.00,19.00 100.00,2.00"


@requires_node
async def test_stats_modal_period_toggle_refetches_the_window(
    tmp_path: Path,
) -> None:
    dom = run_webui(
        tmp_path,
        routes=stats_routes(),
        sequence=OPEN_STATS_SEQ
        + [
            {
                "clickIn": {
                    "id": "stats-body",
                    "op": "stats-period",
                    "match": {"days": 30},
                }
            },
            {"wait": 0},
        ],
    )
    # The toggle refetched with the wider window (the TUI "p" key's web
    # face) and re-rendered from the fresh payload.
    stats_calls = [c for c in dom["calls"] if c["path"].startswith("/stats")]
    assert [c["path"] for c in stats_calls] == ["/stats?days=14", "/stats?days=30"]
    assert dom["statsModal"]["slice"]["period"] == 30
    period = dom["statsModal"]["body"]["children"][0]
    assert period["children"][1]["class"] == "stats-period-btn active"
    assert period["children"][0]["class"] == "stats-period-btn"


@requires_node
async def test_stats_modal_tokens_tab_renders_usage_and_agents(
    tmp_path: Path,
) -> None:
    dom = run_webui(
        tmp_path,
        routes=stats_routes(),
        sequence=OPEN_STATS_SEQ
        + [
            {
                "clickIn": {
                    "id": "stats-tabs",
                    "op": "stats-tab",
                    "match": {"tab": "tokens"},
                }
            },
            {"wait": 0},
        ],
    )
    tabs = dom["statsModal"]["tabs"]["children"]
    assert tabs[1]["class"] == "stats-tab active"
    body = dom["statsModal"]["body"]["children"]
    # One table: the day header row (the day is NOT a column), the model
    # rows (thousands-separated counters, hit-rate, cost — the unpriced
    # tester row an EMPTY cell), the Σ-period row.
    table = body[0]
    assert table["tag"] == "TABLE"
    rows = table["children"][1]["children"]
    assert rows[0]["class"] == "stats-day-row"
    day_head = rows[0]["children"][0]
    assert day_head["text"] == "2026-12-08"
    assert day_head["attrs"]["colspan"] == "7"
    assert [c["text"] for c in rows[1]["children"]] == [
        "coding/openai/gpt-5",
        "2",
        "3,000",
        "200",
        "1,500",
        "50%",
        "$1.9",
    ]
    assert rows[1]["class"] == "stats-model-row stats-role-coding"
    assert [c["text"] for c in rows[2]["children"]] == [
        "tester/openai/gpt-5",
        "1",
        "4,000",
        "100",
        "0",
        "0%",
        "",
    ]
    assert rows[2]["class"] == "stats-model-row stats-role-tester"
    assert rows[3]["class"] == "stats-total-row"
    assert [c["text"] for c in rows[3]["children"]] == [
        "Σ period",
        "3",
        "7,000",
        "300",
        "1,500",
        "21%",
        "$1.9",
    ]
    # The frozen-cost averages by agent under their own heading.
    heading = body[1]
    assert heading["text"] == ("Average session cost by agent (prices at request time)")
    agents = body[2]
    agent_rows = agents["children"][1]["children"]
    assert [c["text"] for c in agent_rows[0]["children"]] == [
        "2026-12-08",
        "coding",
        "4",
        "$0.125",
        "$0.5",
    ]


@requires_node
async def test_stats_modal_closes_via_escape_close_and_backdrop(
    tmp_path: Path,
) -> None:
    for closer in (
        {"key": "Escape"},
        {"click": "stats-modal-close"},
        {"click": "stats-backdrop"},
    ):
        dom = run_webui(
            tmp_path, routes=stats_routes(), sequence=OPEN_STATS_SEQ + [closer]
        )
        assert dom["statsModal"]["visible"] is False


@requires_node
async def test_stats_modal_failure_degrades_to_error_toast(
    tmp_path: Path,
) -> None:
    # A failed /stats fetch closes the modal and lands an error toast
    # (the same degradation discipline as every other REST op).
    dom = run_webui(
        tmp_path,
        routes=[
            route("GET", r"^/stats\?days=14$", status=500, json_={"error": "boom"})
        ],
        sequence=OPEN_STATS_SEQ,
    )
    assert dom["statsModal"]["visible"] is False
    (toast,) = dom["toasts"]
    assert toast["class"] == "toast error"
    assert toast["children"][0]["text"] == "stats failed"
    assert toast["children"][1]["text"] == "boom"


@requires_node
async def test_escape_closes_settings_modal_without_saving(tmp_path: Path) -> None:
    # The settings modal joins the Escape ladder: Escape is the modal's
    # own cancel (the × button) — it closes WITHOUT saving, the typed
    # edit is discarded and a re-open re-seeds the drafts from the
    # fresh GET dump.
    edit = [
        {"wait": 0},
        {"set": {"id": "set-max_dev_rounds", "value": "9"}},
        {"key": "Escape"},
    ]
    dom = run_webui(tmp_path, routes=settings_routes(), sequence=OPEN_SEQ + edit)
    assert dom["settings"]["visible"] is False
    assert dom["state"]["view"] == "run"
    # closed without saving: only the four open reads travelled, no
    # PATCH/PUT/POST was issued by the Escape close
    assert [c for c in dom["calls"] if c["method"] != "GET"] == []
    # a re-open seeds the drafts from the dump again (the "9" is gone)
    dom = run_webui(
        tmp_path,
        routes=settings_routes(),
        sequence=OPEN_SEQ + edit + [{"op": {"op": "openSettings"}}, {"wait": 0}],
    )
    assert dom["settings"]["visible"] is True
    assert dom["settings"]["fields"]["set-max_dev_rounds"]["value"] == "3"
    # Escape with NOTHING open below is a no-op on the run view
    dom = run_webui(tmp_path, routes=settings_routes(), sequence=[{"key": "Escape"}])
    assert dom["state"]["view"] == "run"
    assert dom["calls"] == []


@requires_node
async def test_escape_closes_task_search_modal(tmp_path: Path) -> None:
    # The task-search dialog joins the Escape ladder: Escape closes it
    # exactly like the × button — including the close's filter reset
    # (a closed dialog never leaves the sidebar silently filtered).
    tasks = {
        "tasks": [
            task_summary_payload("t1", title="Alpha cache"),
            task_summary_payload("t2", title="Beta router"),
        ]
    }
    routes = [route("GET", r"^/tasks$", json_=tasks)]
    dom = run_webui(
        tmp_path,
        routes=routes,
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "wireForms"}},
            {"op": {"op": "openTaskSearch"}},
            {"filter": {"id": "task-filter-text", "value": "ALP"}},
            {"key": "Escape"},
        ],
    )
    assert dom["taskSearch"]["visible"] is False
    assert dom["state"]["filters"] == {"text": "", "status": "", "kind": ""}
    # the sidebar is back to the full list
    assert [line_of(r)["children"][1]["text"] for r in rows_of(dom)] == ["#t1", "#t2"]
    # the client-side close issued no extra requests
    assert [c["path"] for c in dom["calls"]] == ["/tasks"]


@requires_node
async def test_escape_ladder_closes_only_the_topmost_modal(tmp_path: Path) -> None:
    # Two modals open at once: Escape goes to the TOPMOST one only —
    # the search dialog over the settings modal (the served markup's
    # stacking order), then the next Escape closes the one beneath.
    tasks = {
        "tasks": [
            task_summary_payload("t1", title="Alpha cache"),
            task_summary_payload("t2", title="Beta router"),
        ]
    }
    routes = [route("GET", r"^/tasks$", json_=tasks), *settings_routes()]
    both_open = [
        {"op": {"op": "wireForms"}},
        {"op": {"op": "loadTasks"}},
        {"op": {"op": "openSettings"}},
        {"wait": 0},
        {"op": {"op": "openTaskSearch"}},
    ]
    # one Escape: the search dialog closes, the settings modal stays
    dom = run_webui(tmp_path, routes=routes, sequence=both_open + [{"key": "Escape"}])
    assert dom["taskSearch"]["visible"] is False
    assert dom["settings"]["visible"] is True
    assert dom["state"]["view"] == "settings"
    # the second Escape reaches the settings modal
    dom = run_webui(
        tmp_path,
        routes=routes,
        sequence=both_open + [{"key": "Escape"}, {"key": "Escape"}],
    )
    assert dom["taskSearch"]["visible"] is False
    assert dom["settings"]["visible"] is False
    assert dom["state"]["view"] == "run"
    # the search dialog also sits ABOVE the dep picker (the same
    # stacking order): Escape closes the search first, the picker
    # stays open for the next Escape.
    base = [
        {"op": {"op": "wireForms"}},
        {"op": {"op": "loadTasks"}},
        {"op": {"op": "selectTask", "args": ["t1"]}},
        {"op": {"op": "openTaskSearch"}},
        {"click": "th-dep-add-btn"},
    ]
    dom = run_webui(tmp_path, routes=routes, sequence=base + [{"key": "Escape"}])
    assert dom["taskSearch"]["visible"] is False
    assert dom["depPicker"]["visible"] is True
    dom = run_webui(
        tmp_path,
        routes=routes,
        sequence=base + [{"key": "Escape"}, {"key": "Escape"}],
    )
    assert dom["taskSearch"]["visible"] is False
    assert dom["depPicker"]["visible"] is False


@requires_node
async def test_goal_picker_patches_goal_id(tmp_path: Path) -> None:
    # The header's goal button opens the picker over the loaded goal
    # tree (the current assignment preselected); "assign" PATCHes
    # /tasks/{id} {"goal_id": …}, merges the returned summary, refetches
    # the header and closes the picker; "(no goal)" sends null.
    goals = [
        {
            "id": "g1",
            "title": "Web UI",
            "type": "goal",
            "status": "active",
            "parent_id": None,
            "children": [],
        },
        {
            "id": "g2",
            "title": "Speed",
            "type": "idea",
            "status": "active",
            "parent_id": None,
            "children": [],
        },
    ]
    routes = [
        route("GET", r"^/goals$", json_={"goals": goals}),
        route("GET", r"^/tasks$", json_={"tasks": [task_summary_payload("t1")]}),
        route("GET", r"^/tasks/t1$", json_=task_detail_payload("t1", [])),
        route("GET", r"^/tasks/t1/header$", json_=header_payload("queued")),
        route(
            "PATCH",
            r"^/tasks/t1$",
            json_={"task": task_summary_payload("t1", goal_id="g2")},
        ),
    ]
    base = [
        {"op": {"op": "loadTasks"}},
        {"op": {"op": "loadSidebarGoals"}},
        {"op": {"op": "wireForms"}},
        {
            "frame": frame(
                "task_created", task="t1", title="A task", kind="feature", origin="rest"
            )
        },
        {"op": {"op": "selectTask", "args": ["t1"]}},
        {"wait": 0},
        {"click": "th-goal-btn"},
    ]
    dom = run_webui(tmp_path, routes=routes, sequence=base)
    assert dom["goalPicker"]["visible"] is True
    assert dom["goalPicker"]["options"] == ["", "g1", "g2"]
    assert dom["goalPicker"]["selected"] == ""

    # Pick g2 and save: exactly one PATCH with the picked id, the
    # summary merged back into the sidebar.
    dom = run_webui(
        tmp_path,
        routes=routes,
        sequence=base
        + [
            {"set": {"id": "goal-picker-select", "value": "g2"}},
            {"click": "goal-picker-save"},
            {"wait": 0},
        ],
    )
    (patch,) = [c for c in dom["calls"] if c["method"] == "PATCH"]
    assert patch == {"method": "PATCH", "path": "/tasks/t1", "body": {"goal_id": "g2"}}
    assert dom["goalPicker"]["visible"] is False
    (toast,) = dom["toasts"]
    assert toast["class"] == "toast information"
    assert toast["children"][1]["text"] == "#t1 → g2"
    assert dom["state"]["tasks"][0]["goal_id"] == "g2"

    # "(no goal)" sends the unlink null.
    dom = run_webui(
        tmp_path,
        routes=routes,
        sequence=base
        + [
            {"set": {"id": "goal-picker-select", "value": ""}},
            {"click": "goal-picker-save"},
            {"wait": 0},
        ],
    )
    (patch,) = [c for c in dom["calls"] if c["method"] == "PATCH"]
    assert patch["body"] == {"goal_id": None}

    # Escape closes the picker without any request.
    dom = run_webui(
        tmp_path,
        routes=routes,
        sequence=base + [{"key": "Escape"}],
    )
    assert dom["goalPicker"]["visible"] is False
    assert not [c for c in dom["calls"] if c["method"] == "PATCH"]


@requires_node
async def test_goal_picker_failure_degrades_to_error_toast(
    tmp_path: Path,
) -> None:
    dom = run_webui(
        tmp_path,
        routes=[
            route("GET", r"^/goals$", json_={"goals": []}),
            route("GET", r"^/tasks$", json_={"tasks": [task_summary_payload("t1")]}),
            route("GET", r"^/tasks/t1$", json_=task_detail_payload("t1", [])),
            route(
                "PATCH",
                r"^/tasks/t1$",
                status=400,
                json_={"error": "unknown goal id: 'nope'"},
            ),
        ],
        sequence=[
            {"op": {"op": "loadTasks"}},
            {"op": {"op": "loadSidebarGoals"}},
            {"op": {"op": "wireForms"}},
            {
                "frame": frame(
                    "task_created",
                    task="t1",
                    title="A task",
                    kind="feature",
                    origin="rest",
                )
            },
            {"op": {"op": "selectTask", "args": ["t1"]}},
            {"wait": 0},
            {"click": "th-goal-btn"},
            {"set": {"id": "goal-picker-select", "value": "nope"}},
            {"click": "goal-picker-save"},
            {"wait": 0},
        ],
    )
    (toast,) = dom["toasts"]
    assert toast["class"] == "toast error"
    assert toast["children"][0]["text"] == "goal failed"
    assert toast["children"][1]["text"] == "unknown goal id: 'nope'"


# -- the provider catalog + chains (the models tab's user-level sections) -------------
#
# The web counterpart of the TUI ModelCatalogScreen / AgentChainsScreen:
# the catalog renders as editable draft rows (the api_key masked, the
# sentinel echoed back verbatim — the server keeps the stored key), the
# check / fetch buttons POST the DRAFT values (no save needed), the
# whole catalog saves wholesale from the common footer, and the chains
# section edits the per-role ordered fallback chains with the ≤3 cap
# enforced client-side.

CATALOG_OPEN = [
    {"op": {"op": "wireForms"}},
    {"op": {"op": "openSettings"}},
    {"op": {"op": "setSettingsTab", "args": ["providers"]}},
]


@requires_node
async def test_models_tab_renders_catalog_and_chains(tmp_path: Path) -> None:
    dom = run_webui(tmp_path, sequence=CATALOG_OPEN, routes=settings_routes())
    s = dom["settings"]
    # The provider row renders the loaded dump; the key arrives masked.
    assert field_value(s["providers"], "prov-0-name") == "local"
    assert field_value(s["providers"], "prov-0-url") == "http://localhost:8080/v1"
    assert field_value(s["providers"], "prov-0-key") == "***"
    assert field_value(s["providers"], "prov-0-model-0-id") == "qwen3-coder-30b"
    assert field_value(s["providers"], "prov-0-model-0-ctx") == "131072"
    # The chains section: one row per chain role (no subagent row) with
    # the n/3 counter.
    texts = [tree_text(c) for c in s["chains"]["children"]]
    assert any(t.startswith("coding · 0/3") for t in texts)
    assert any(t.startswith("resolver · 0/3") for t in texts)
    assert not any("subagent" in t for t in texts)


@requires_node
async def test_provider_edit_and_save_puts_wholesale(tmp_path: Path) -> None:
    dom = run_webui(
        tmp_path,
        sequence=CATALOG_OPEN
        + [
            {"set": {"id": "prov-0-name", "value": "renamed"}},
            {"set": {"id": "prov-0-model-0-ctx", "value": "4096"}},
            {"op": {"op": "addProviderModel", "args": [0, "m2"]}},
            {"click": "settings-save"},
        ],
        routes=settings_routes()
        + [route("PUT", r"^/settings/providers$", json_=providers_payload())],
    )
    puts = calls_to(dom, "PUT", r"^/settings/providers$")
    assert len(puts) == 1
    body = puts[0]["body"]
    # The WHOLESALE save: the whole edited draft travels, the masked key
    # rides as the sentinel (the server resolves it to the stored key).
    assert body["providers"][0]["name"] == "renamed"
    assert body["providers"][0]["api_key"] == "***"
    assert body["providers"][0]["models"][0]["max_context_tokens"] == 4096
    assert [m["id"] for m in body["providers"][0]["models"]] == [
        "qwen3-coder-30b",
        "m2",
    ]
    # The chains draft is untouched → no chains PUT.
    assert not calls_to(dom, "PUT", r"^/settings/chains$")


@requires_node
async def test_provider_check_posts_draft_values(tmp_path: Path) -> None:
    dom = run_webui(
        tmp_path,
        sequence=CATALOG_OPEN
        + [{"clickIn": {"id": "settings-providers", "op": "prov-check"}}],
        routes=settings_routes()
        + [
            route(
                "POST",
                r"^/settings/providers/check$",
                json_={
                    "ok": True,
                    "detail": "",
                    "checked_url": "http://localhost:8080/v1/models",
                    "models": None,
                },
            )
        ],
    )
    checks = calls_to(dom, "POST", r"^/settings/providers/check$")
    assert len(checks) == 1
    # The DRAFT values travel (the masked sentinel included) — a check
    # never saves.
    assert checks[0]["body"] == {
        "name": "local",
        "base_url": "http://localhost:8080/v1",
        "api_key": "***",
        "health_check_url": "",
        "model": "qwen3-coder-30b",
    }
    assert dom["settings"]["provStatus"].startswith("✓ connection ok")
    assert not calls_to(dom, "PUT", r"^/settings/providers$")


@requires_node
async def test_provider_fetch_merges_fresh_ids_and_prices(tmp_path: Path) -> None:
    fetched_model = dict(providers_payload()["providers"][0]["models"][0])
    fetched_model["price_prompt"] = 0.5
    dom = run_webui(
        tmp_path,
        sequence=CATALOG_OPEN
        + [
            {"clickIn": {"id": "settings-providers", "op": "prov-fetch"}},
            {"click": "settings-save"},
        ],
        routes=settings_routes()
        + [
            route(
                "POST",
                r"^/settings/providers/fetch-models$",
                json_={"models": [fetched_model, {"id": "m-new"}]},
            ),
            route("PUT", r"^/settings/providers$", json_=providers_payload()),
        ],
    )
    fetches = calls_to(dom, "POST", r"^/settings/providers/fetch-models$")
    assert fetches[0]["body"]["api_key"] == "***"
    # The saved draft: the fresh id appended, the fetched price
    # overwritten onto the existing entry (the TUI merge semantics).
    body = calls_to(dom, "PUT", r"^/settings/providers$")[0]["body"]
    models = body["providers"][0]["models"]
    assert [m["id"] for m in models] == ["qwen3-coder-30b", "m-new"]
    assert models[0]["price_prompt"] == 0.5


@requires_node
async def test_chains_add_remove_cap_and_save(tmp_path: Path) -> None:
    ref = "local/qwen3-coder-30b"
    dom = run_webui(
        tmp_path,
        sequence=CATALOG_OPEN
        + [
            {"op": {"op": "addChainRef", "args": ["coding", ref]}},
            # A duplicate add is a no-op.
            {"op": {"op": "addChainRef", "args": ["coding", ref]}},
            {"op": {"op": "addChainRef", "args": ["coding", "local/m2"]}},
            {"op": {"op": "addChainRef", "args": ["coding", "local/m3"]}},
            # The 4th ref is refused client-side (the TUI's "chain is
            # full" toast).
            {"op": {"op": "addChainRef", "args": ["coding", "local/m4"]}},
            {"clickIn": {"id": "settings-chains", "op": "chain-remove"}},
            {"click": "settings-save"},
        ],
        routes=settings_routes()
        + [
            route(
                "PUT",
                r"^/settings/chains$",
                # The server answers with the fresh projection — the
                # canned response echoes the saved chains (the draft
                # re-seeds from it).
                json_={
                    "chains": {
                        "coding": ["local/m2", "local/m3"],
                        "research": [],
                        "tester": [],
                        "compaction": [],
                        "resolver": [],
                    },
                    "max": 3,
                },
            )
        ],
    )
    puts = calls_to(dom, "PUT", r"^/settings/chains$")
    assert len(puts) == 1
    body = puts[0]["body"]["chains"]
    # q + m2 + m3, the full-cap add refused, then the FIRST ref removed
    # → [m2, m3]; every chain role travels (the map REPLACES per role).
    assert body["coding"] == ["local/m2", "local/m3"]
    assert body["tester"] == []
    toasts = [t["children"][0]["text"] for t in dom["toasts"]]
    assert any("chain is full" in t for t in toasts)
    # The counter reflects the saved chain.
    assert any(
        "coding · 2/3" in tree_text(c) for c in dom["settings"]["chains"]["children"]
    )


@requires_node
async def test_provider_delete_and_add(tmp_path: Path) -> None:
    dom = run_webui(
        tmp_path,
        sequence=CATALOG_OPEN
        + [
            {"clickIn": {"id": "settings-providers", "op": "prov-del"}},
        ],
        routes=settings_routes(),
    )
    # The only provider is gone — the explicit empty state shows.
    assert any(
        c["text"] == "(no providers yet)"
        for c in dom["settings"]["providers"]["children"]
    )
    # Adding a provider with a duplicate name is refused with a toast;
    # a fresh name appends an empty editable row.
    dom = run_webui(
        tmp_path,
        sequence=CATALOG_OPEN
        + [
            {"set": {"id": "settings-prov-name", "value": "local"}},
            {"click": "settings-prov-add"},
        ],
        routes=settings_routes(),
    )
    toasts = [t["children"][0]["text"] for t in dom["toasts"]]
    assert any(t == "duplicate provider" for t in toasts)
    dom = run_webui(
        tmp_path,
        sequence=CATALOG_OPEN
        + [
            {"set": {"id": "settings-prov-name", "value": "cloud"}},
            {"click": "settings-prov-add"},
        ],
        routes=settings_routes(),
    )
    assert field_value(dom["settings"]["providers"], "prov-1-name") == "cloud"


# -- the pending clarification's interactive answer block --------------------------


def clarify_header(questions: list[dict[str, Any]]) -> dict[str, Any]:
    """A §5 `GET /tasks/{id}/header` payload with a pending clarification
    package (the structured answer surface's feed)."""
    return task_header_payload(
        "t1", status="clarification", clarification={"questions": questions}
    )


def clarify_routes(header_payload: dict[str, Any]) -> list[dict[str, Any]]:
    """The canned routes of a clarify scenario: the task list (the task
    awaiting clarification), the todos/transcript reads, ONE /header
    payload and the answer POST (the task re-queues on send)."""
    return [
        route(
            "GET",
            r"^/tasks$",
            json_={"tasks": [task_summary_payload("t1", status="clarification")]},
        ),
        route("GET", r"^/tasks/t1$", json_={"todos": []}),
        route("GET", r"^/tasks/t1/messages$", json_={"messages": []}),
        route("GET", r"^/tasks/t1/header$", json_=header_payload),
        route(
            "POST",
            r"^/tasks/t1/input$",
            json_={"task": task_summary_payload("t1", status="queued")},
        ),
    ]


CLARIFY_SELECT = [
    {"op": {"op": "loadTasks"}},
    {"op": {"op": "wireForms"}},
    {"op": {"op": "selectTask", "args": ["t1"]}},
    # selectTask is synchronous, the /header fetch it fires is not.
    {"wait": 1},
]


def posts(calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [c for c in calls if c["method"] == "POST"]


def options_of(clarify: dict[str, Any]) -> list[dict[str, Any]]:
    """The rendered option elements of the clarify block (flattened)."""
    out: list[dict[str, Any]] = []

    def walk(node: dict[str, Any]) -> None:
        if node.get("action") and str(node["action"].get("op", "")).startswith(
            "clarify-"
        ):
            out.append(node)
        for c in node.get("children", []):
            walk(c)

    walk(clarify["panel"])
    return out


@requires_node
async def test_clarify_single_question_click_sends_immediately(tmp_path: Path) -> None:
    """A single-question package of a NON-multiple question keeps the
    TUI's flat flow: the block renders the question with its options
    (plain ones first, the agent's ★ proposals after — indices
    continue), and ONE click sends the option's text as the answer —
    no draft, no second confirmation."""
    dom = run_webui(
        tmp_path,
        routes=clarify_routes(
            clarify_header(
                [
                    {
                        "question": "Which store?",
                        "options": ["redis", "sqlite"],
                        "agent_proposals": ["postgres"],
                        "multiple": False,
                    }
                ]
            )
        ),
        sequence=CLARIFY_SELECT,
    )
    clarify = dom["clarify"]
    assert clarify["visible"] is True
    opts = options_of(clarify)
    assert [o["action"] for o in opts] == [
        {"op": "clarify-pick", "q": 0, "o": 0},
        {"op": "clarify-pick", "q": 0, "o": 1},
        {"op": "clarify-pick", "q": 0, "o": 2},
    ]
    assert "★ postgres" in opts[2]["text"]
    assert posts(dom["calls"]) == []  # nothing sent before the click

    dom = run_webui(
        tmp_path,
        routes=clarify_routes(
            clarify_header(
                [
                    {
                        "question": "Which store?",
                        "options": ["redis", "sqlite"],
                        "agent_proposals": ["postgres"],
                        "multiple": False,
                    }
                ]
            )
        ),
        sequence=CLARIFY_SELECT
        + [
            {
                "clickIn": {
                    "id": "clarify-panel",
                    "op": "clarify-pick",
                    "match": {"o": 1},
                }
            }
        ],
    )
    assert posts(dom["calls"]) == [
        {"method": "POST", "path": "/tasks/t1/input", "body": {"text": "sqlite"}}
    ]


@requires_node
async def test_clarify_package_fills_lines_one_submit(tmp_path: Path) -> None:
    """A BATCHED package: an option click does NOT send — it fills the
    question's line (one line per question); typed free text in a
    question's line survives the other question's click (the harvest
    rule) and the send button submits ALL the lines as ONE input."""
    questions = [
        {"question": "Which store?", "options": ["redis", "sqlite"], "multiple": False},
        {"question": "Priority?", "options": ["high", "low"], "multiple": False},
    ]
    dom = run_webui(
        tmp_path,
        routes=clarify_routes(clarify_header(questions)),
        sequence=CLARIFY_SELECT
        + [
            {
                "clickIn": {
                    "id": "clarify-panel",
                    "op": "clarify-fill",
                    "match": {"q": 0, "o": 1},
                }
            },
            {"set": {"id": "clarify-line-1", "value": "custom prio"}},
        ],
    )
    # A package click never sends alone; the typed override is NOT yet
    # in the picks (the harvest adopts the typed lines on the NEXT
    # click/send — the TUI's rule): it is still in the line's value.
    assert posts(dom["calls"]) == []
    assert dom["state"]["clarifyPicks"] == {"0": "sqlite", "1": ""}
    send_btn = [
        o for o in options_of(dom["clarify"]) if o["action"]["op"] == "clarify-send"
    ]
    assert len(send_btn) == 1

    dom = run_webui(
        tmp_path,
        routes=clarify_routes(clarify_header(questions)),
        sequence=CLARIFY_SELECT
        + [
            {
                "clickIn": {
                    "id": "clarify-panel",
                    "op": "clarify-fill",
                    "match": {"q": 0, "o": 1},
                }
            },
            {"set": {"id": "clarify-line-1", "value": "custom prio"}},
            {"clickIn": {"id": "clarify-panel", "op": "clarify-send"}},
        ],
    )
    assert posts(dom["calls"]) == [
        {
            "method": "POST",
            "path": "/tasks/t1/input",
            "body": {"text": "sqlite\ncustom prio"},
        }
    ]


@requires_node
async def test_clarify_multiple_toggles_and_send(tmp_path: Path) -> None:
    """A MULTIPLE-choice question never submits or replaces on click:
    the click TOGGLES the option in the accumulated set (re-rendered as
    the '; '-joined draft line), the typed free text overrides the set,
    and a click on the question's options drops the override again (the
    TUI's _clarification_multi semantics). The package submission sends
    the joined set line + the other questions' answers."""
    questions = [
        {
            "question": "Which extras?",
            "options": ["metrics", "tracing"],
            "agent_proposals": ["profiling"],
            "multiple": True,
        },
        {"question": "Which store?", "options": ["redis"], "multiple": False},
    ]
    base = CLARIFY_SELECT + [
        {
            "clickIn": {
                "id": "clarify-panel",
                "op": "clarify-check",
                "match": {"q": 0, "o": 0},
            }
        },
        {
            "clickIn": {
                "id": "clarify-panel",
                "op": "clarify-check",
                "match": {"q": 0, "o": 2},
            }
        },
        {
            "clickIn": {
                "id": "clarify-panel",
                "op": "clarify-fill",
                "match": {"q": 1, "o": 0},
            }
        },
    ]
    dom = run_webui(
        tmp_path,
        routes=clarify_routes(clarify_header(questions)),
        sequence=base,
    )
    assert dom["state"]["clarifyMulti"] == {"0": [0, 2]}
    assert dom["state"]["clarifyPicks"] == {"1": "redis"}
    boxes = [
        "".join(c["text"] for c in o["children"])
        for o in options_of(dom["clarify"])
        if o["action"]["op"] == "clarify-check"
    ]
    # The shim stores textContent per node (no folding): the row's
    # text is the box glyph span + the option-text span.
    assert boxes == ["☑metrics", "☐tracing", "☑★ profiling"]

    dom = run_webui(
        tmp_path,
        routes=clarify_routes(clarify_header(questions)),
        sequence=base + [{"clickIn": {"id": "clarify-panel", "op": "clarify-send"}}],
    )
    assert posts(dom["calls"]) == [
        {
            "method": "POST",
            "path": "/tasks/t1/input",
            "body": {"text": "metrics; profiling\nredis"},
        }
    ]

    # The typed free text overrides the toggle set at submission…
    dom = run_webui(
        tmp_path,
        routes=clarify_routes(clarify_header(questions)),
        sequence=base
        + [
            {"set": {"id": "clarify-line-0", "value": "metrics and tracing, custom"}},
            {"clickIn": {"id": "clarify-panel", "op": "clarify-send"}},
        ],
    )
    assert posts(dom["calls"]) == [
        {
            "method": "POST",
            "path": "/tasks/t1/input",
            "body": {"text": "metrics and tracing, custom\nredis"},
        }
    ]

    # …and a click on the question's own options drops the override
    # (the click expresses "use the click set"), toggling again.
    dom = run_webui(
        tmp_path,
        routes=clarify_routes(clarify_header(questions)),
        sequence=base
        + [
            {"set": {"id": "clarify-line-0", "value": "custom"}},
            {
                "clickIn": {
                    "id": "clarify-panel",
                    "op": "clarify-check",
                    "match": {"q": 0, "o": 1},
                }
            },
        ],
    )
    assert dom["state"]["clarifyMulti"] == {"0": [0, 2, 1]}
    assert dom["state"]["clarifyPicks"] == {"1": "redis"}
    assert dom["clarify"]["panel"]  # re-rendered with the toggle set


@requires_node
async def test_clarify_empty_multi_answer_is_valid(tmp_path: Path) -> None:
    """An unanswered multiple question does not BLOCK a package
    submission (empty means “none of them”) — the other answers go out;
    a multiple question open ALONE turns the empty draft into the
    valid “(nothing)” answer; a plain empty draft is a no-op."""
    questions = [
        {"question": "Which store?", "options": ["redis"], "multiple": False},
        {"question": "Which extras?", "options": ["metrics"], "multiple": True},
    ]
    dom = run_webui(
        tmp_path,
        routes=clarify_routes(clarify_header(questions)),
        sequence=CLARIFY_SELECT
        + [
            {
                "clickIn": {
                    "id": "clarify-panel",
                    "op": "clarify-fill",
                    "match": {"q": 0, "o": 0},
                }
            },
            {"clickIn": {"id": "clarify-panel", "op": "clarify-send"}},
        ],
    )
    assert posts(dom["calls"]) == [
        {"method": "POST", "path": "/tasks/t1/input", "body": {"text": "redis"}}
    ]

    # A MULTIPLE question alone: nothing selected, nothing typed — the
    # empty answer is VALID ("(nothing)", the TUI's empty-Enter rule).
    dom = run_webui(
        tmp_path,
        routes=clarify_routes(
            clarify_header(
                [
                    {
                        "question": "Which extras?",
                        "options": ["metrics"],
                        "multiple": True,
                    }
                ]
            )
        ),
        sequence=CLARIFY_SELECT
        + [{"clickIn": {"id": "clarify-panel", "op": "clarify-send"}}],
    )
    assert posts(dom["calls"]) == [
        {"method": "POST", "path": "/tasks/t1/input", "body": {"text": "(nothing)"}}
    ]

    # The plain input row obeys the same rule: an empty submit over an
    # open MULTIPLE question sends "(nothing)" too; over a package with
    # NO multiple question it stays a no-op.
    dom = run_webui(
        tmp_path,
        routes=clarify_routes(
            clarify_header(
                [{"question": "Which store?", "options": ["redis"], "multiple": False}]
            )
        ),
        sequence=CLARIFY_SELECT + [{"submit": "task-input-form"}],
    )
    assert posts(dom["calls"]) == []


@requires_node
async def test_clarify_ws_frame_feeds_block_and_answer_hides_it(
    tmp_path: Path,
) -> None:
    """The live path without a header refetch: the `clarification` WS
    frame renders the block for the selected task (the header payload
    carries no package — the frame is the feed); after the answer the
    task_status frame triggers the header refetch whose payload has no
    package — the block hides."""
    dom = run_webui(
        tmp_path,
        routes=clarify_routes(task_header_payload("t1", status="clarification")),
        sequence=CLARIFY_SELECT
        + [
            {
                "frame": frame(
                    "clarification",
                    task="t1",
                    clarification={
                        "questions": [
                            {
                                "question": "Which store?",
                                "options": ["redis"],
                                "agent_proposals": [],
                                "multiple": False,
                            }
                        ]
                    },
                )
            },
        ],
    )
    assert dom["clarify"]["visible"] is True
    assert dom["state"]["clarifyTask"] == "t1"
    assert (
        dom["clarify"]["panel"]["children"][0]["children"][0]["text"] == "Which store?"
    )

    dom = run_webui(
        tmp_path,
        routes=clarify_routes(task_header_payload("t1", status="clarification")),
        sequence=CLARIFY_SELECT
        + [
            {
                "frame": frame(
                    "clarification",
                    task="t1",
                    clarification={
                        "questions": [
                            {
                                "question": "Q?",
                                "options": ["redis"],
                                "agent_proposals": [],
                                "multiple": False,
                            }
                        ]
                    },
                )
            },
            {
                "clickIn": {
                    "id": "clarify-panel",
                    "op": "clarify-pick",
                    "match": {"o": 0},
                }
            },
            # The answer re-queued the task; the status frame refetches
            # the header — no pending package anymore.
            {
                "frame": frame(
                    "task_status", task="t1", old="clarification", status="queued"
                )
            },
            {"wait": 1},
        ],
    )
    assert posts(dom["calls"]) == [
        {"method": "POST", "path": "/tasks/t1/input", "body": {"text": "redis"}}
    ]
    assert dom["clarify"]["visible"] is False
    assert dom["state"]["clarify"] is None
