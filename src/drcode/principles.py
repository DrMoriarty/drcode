"""Persistence of the team's architecture principles (see
drcode.models.Principle).

One JSON file per principle under `<project>/.drcode/architecture/`,
written atomically — the same pattern as the goals (`drcode.goals`) and
task storage (`drcode.storage.Storage`): a corrupted file is backed up
(`.json.bak`), never deleted and never fatal; a file deleted from disk by
hand simply stops being listed — no consumer can crash on it.

Unlike the rest of `.drcode/`, the principle files are COMMITTED to the
repository: the registry is team-shared knowledge, so every contributor's
agent reads the same rules (the gitignore carve-out lives in
`drcode.gitignore`). Two files per principle, split by mutability:

- `<id>.json` — the content (title/body), tracked by git and edited only
  on an explicit content change (create, the user's/agent's edit).
- `<id>.state.json` — the volatile lifecycle state (`status`,
  `updated_at`), gitignored (see GITIGNORE_ENTRIES). Status moves are
  human decisions (never automatic), but they must still not dirty a
  team's checkout — so they land in the sidecar exactly like the goals'
  auto-transitions do. On load the sidecar overrides the main file; a
  missing sidecar is seeded from whatever the main file carries.

The store knows nothing about tasks or the agent layer; the research
agent's list/read tools reach it through `TaskManager.principles`. There
is deliberately NO delete: a retired principle becomes DEPRECATED and
stays readable.
"""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime
from pathlib import Path

from pydantic import ValidationError

from .config import PROJECT_STATE_DIRNAME
from .gitignore import ensure_drcode_gitignored
from .models import Principle, PrincipleStatus, ensure_aware

# Suffix of the volatile-state sidecar (gitignored, see GITIGNORE_ENTRIES).
_STATE_SUFFIX = ".state.json"
# Fields of Principle that never enter the (git-tracked) main file: the
# lifecycle state lives in the sidecar only.
_VOLATILE_FIELDS: set[str] = {"status", "updated_at"}


class PrincipleStore:
    """Persists principles as JSON files under
    `<project>/.drcode/architecture/`."""

    def __init__(self, project_root: Path) -> None:
        self.root = project_root
        self.principles_dir = project_root / PROJECT_STATE_DIRNAME / "architecture"
        self.principles_dir.mkdir(parents=True, exist_ok=True)
        # The private-`.drcode/`-subset entries (including the architecture
        # state sidecars) are appended to .gitignore; the principle files
        # themselves stay committable. A no-op outside a git repository.
        ensure_drcode_gitignored(project_root)
        self.principles: dict[str, Principle] = {}
        self.load_all()

    def _state_path(self, principle_id: str) -> Path:
        return self.principles_dir / f"{principle_id}{_STATE_SUFFIX}"

    def _overlay_state(self, principle: Principle) -> None:
        """Apply the sidecar's lifecycle state over the principle freshly
        parsed from the main file (the sidecar wins — it is the write
        target of every status/touch mutation). A missing or corrupted
        sidecar (bad JSON, binary content, an out-of-enum status, an
        unparseable `updated_at`) is silently ignored: the main file's
        snapshot applies. A parseable-but-naive `updated_at` is
        normalized to aware (the #aeec08db contract) — a sidecar must not
        be able to smuggle a value the first date comparison trips on."""
        try:
            raw = json.loads(self._state_path(principle.id).read_text())
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            return
        if not isinstance(raw, dict):
            return
        status = raw.get("status")
        if isinstance(status, str):
            try:
                principle.status = PrincipleStatus(status)
            except ValueError:
                pass
        updated = raw.get("updated_at")
        if isinstance(updated, str):
            try:
                principle.updated_at = ensure_aware(datetime.fromisoformat(updated))
            except ValueError:
                pass

    def _load_one(self, path: Path) -> Principle | None:
        """Parse a single principle file; None on failure. Same resilience
        contract as Storage.load_one / GoalStore._load_one: a corrupted
        file (bad JSON, binary content, a ValidationError) is renamed to
        `.json.bak`, an unreadable/vanished file is silently skipped —
        startup and the agent tools run on the UI/pipeline hot paths, and
        a hand-deleted file must break nothing."""
        try:
            raw = json.loads(path.read_text())
            principle = Principle.model_validate(raw)
        except (json.JSONDecodeError, UnicodeDecodeError, ValidationError):
            try:
                os.replace(path, path.with_suffix(".json.bak"))
            except OSError:
                pass
            return None
        except OSError:
            return None
        self._overlay_state(principle)
        if not self._state_path(principle.id).exists():
            self._write_state(principle)
        return principle

    def load_all(self) -> list[Principle]:
        """Re-read the directory from disk and RESYNC the in-memory
        registry, returning the principles in creation order. The state
        sidecars are not listed. This is the missing-file tolerance
        point: a principle file deleted from the project by hand simply
        drops out of the dict — no consumer can crash on it — and a file
        that reappeared is picked back up."""
        paths = [
            p
            for p in sorted(self.principles_dir.glob("*.json"))
            if not p.name.endswith(_STATE_SUFFIX)
        ]
        principles = [
            p for p in (self._load_one(path) for path in paths) if p is not None
        ]
        # Defensive key: the model-level normalization (see
        # _NaiveDatetimeNormalization) already guarantees aware stamps,
        # but a sort is the one place a naive value can still sneak in
        # (an in-memory mutation bypasses validation) — normalize in the
        # key so no mix can ever raise here (#aeec08db).
        principles.sort(key=lambda p: ensure_aware(p.created_at))
        self.principles = {p.id: p for p in principles}
        return principles

    def _atomic_write(self, path: Path, data: str) -> None:
        # The state dir can vanish mid-session (deleted externally):
        # recreate instead of crashing the caller.
        self.principles_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.principles_dir, suffix=".tmp")
        try:
            with os.fdopen(fd, "w") as f:
                f.write(data)
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    @staticmethod
    def _main_text(principle: Principle) -> str:
        """The tracked file's content: the principle content only — the
        lifecycle state (status/updated_at) never lands here, so a status
        change never dirties a team's checkout."""
        payload = principle.model_dump(mode="json", exclude=_VOLATILE_FIELDS)
        return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"

    def _write_state(self, principle: Principle) -> None:
        payload = {
            "status": principle.status.value,
            "updated_at": principle.updated_at.isoformat(),
        }
        self._atomic_write(
            self._state_path(principle.id),
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        )

    def save(self, principle: Principle) -> None:
        """Persist a principle in full: the content into the tracked
        `<id>.json`, the lifecycle state into the gitignored sidecar. The
        explicit content-edit path (create/update) — a status change goes
        through `update_status` and leaves the tracked file untouched."""
        self._atomic_write(
            self.principles_dir / f"{principle.id}.json", self._main_text(principle)
        )
        self._write_state(principle)

    def save_state(self, principle: Principle) -> None:
        """Persist ONLY the volatile lifecycle state (the sidecar) — the
        tracked principle file is not touched."""
        self._write_state(principle)

    def update_status(self, principle_id: str, status: PrincipleStatus) -> Principle:
        """Apply a status change as a VOLATILE mutation: the in-memory
        status and `updated_at` are stamped and only the sidecar is
        rewritten — the tracked principle file never changes here. The
        caller (stage 3's update tool) must pass a status the USER
        actually decided on: a status move is a human decision, an agent
        may only transcribe the user's explicit answer verbatim."""
        principle = self.get(principle_id)
        principle.status = status
        principle.touch()
        self.save_state(principle)
        return principle

    # -- lookups -------------------------------------------------------------

    def get(self, principle_id: str) -> Principle:
        """The principle by id; KeyError when absent — callers turn it into
        a user/agent-facing message (an unknown id is a fixable mistake,
        never a crash)."""
        return self.principles[principle_id]

    def __contains__(self, principle_id: object) -> bool:
        return principle_id in self.principles

    def listing(self, *, include_deprecated: bool = False) -> list[Principle]:
        """Principles in creation order; deprecated ones only on explicit
        request (the caller usually wants the rules in force, not the
        retired ones)."""
        principles = sorted(
            self.principles.values(), key=lambda p: ensure_aware(p.created_at)
        )
        if not include_deprecated:
            principles = [
                p for p in principles if p.status is not PrincipleStatus.DEPRECATED
            ]
        return principles

    # -- mutations -----------------------------------------------------------

    def create(
        self,
        title: str,
        *,
        body: str = "",
        status: PrincipleStatus = PrincipleStatus.PROPOSED,
    ) -> Principle:
        """Create and persist a principle. A new entry starts PROPOSED
        unless the user's own words explicitly said otherwise — the store
        itself never second-guesses the caller."""
        principle = Principle(title=title.strip() or "Untitled principle", body=body)
        if status is not PrincipleStatus.PROPOSED:
            principle.status = status
        self.principles[principle.id] = principle
        self.save(principle)
        return principle

    def update(self, principle_id: str, **fields: object) -> Principle:
        """Apply partial updates to a principle's CONTENT (title/body) and
        persist it. Only the content fields are accepted — `status` is a
        volatile lifecycle field and moves exclusively through
        `update_status` (the caller there must honor the transcription
        rule: the new status is what the USER decided, in their own
        words, never the agent's initiative). Unknown fields and
        non-string content raise ValueError immediately instead of
        silently doing nothing."""
        principle = self.get(principle_id)
        allowed = set(Principle.model_fields) - _VOLATILE_FIELDS
        unknown = set(fields) - allowed
        if unknown:
            raise ValueError(f"unknown principle fields: {', '.join(sorted(unknown))}")
        for plain in ("title", "body"):
            if plain in fields and not isinstance(fields[plain], str):
                raise ValueError(f"principle {plain} must be a string")
        for key, value in fields.items():
            setattr(principle, key, value)
        principle.touch()
        # Status lives in the sidecar: a content-only edit rewrites the
        # tracked file byte-for-byte-identically, no git dirt.
        self.save(principle)
        return principle
