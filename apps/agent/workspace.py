"""
workspace.py -- per-user storage, and the reason it exists.

The requirement: anonymous users can drive the robot, but they do not get
anything written to disk. A logged-in user gets a workspace.

    workspaces/
      <username>/
        workspace.json     what this is, who owns it
        memory/            spatial memory (where this user's home has things in it)
        sessions/          conversation history
        files/             anything the user puts there
        programs/          scripts the agent writes for itself  (not wired up yet)

**Why memory is per-user and not shared.** Two people driving the same robot in
the same room genuinely have the same map, so sharing would be defensible. What
makes separation the right default is that a workspace is also a privacy boundary:
"where the door is in my house" and a transcript of everything said are the same
kind of data. Mixing them across accounts by default would be a decision nobody
asked for, and it is much easier to share later deliberately than to separate
after the fact.

**Directories are created lazily.** Asking for an anonymous workspace returns a
description with no path and writes nothing, so merely using the robot anonymously
leaves no trace on disk.

Storage is JSON, not a database. The data is small -- a few hundred sightings and
some conversation history -- and a file the user can open and read is worth more
here than query capability.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from threading import RLock
from typing import Any, Optional

log = logging.getLogger("go2.agent.workspace")

SCHEMA_VERSION = 1

# Usernames become directory names, so they are sanitised rather than trusted.
# Without this, an account called "../../etc" would escape the workspaces root.
_SAFE = re.compile(r"[^A-Za-z0-9_.\-]")


def safe_slug(name: str) -> str:
    """A directory-safe form of a username.

    Deliberately strict: anything that is not alphanumeric, underscore, dot or
    hyphen becomes an underscore. A username is user-supplied input that reaches
    the filesystem, so it must not be able to contain a path separator or `..`.
    """
    slug = _SAFE.sub("_", (name or "").strip())
    slug = slug.strip(".") or "unnamed"
    return slug[:64]


@dataclass
class WorkspacePaths:
    root: Path
    memory: Path
    sessions: Path
    files: Path
    programs: Path
    meta: Path

    def to_dict(self) -> dict[str, str]:
        return {
            "root": str(self.root),
            "memory": str(self.memory),
            "sessions": str(self.sessions),
            "files": str(self.files),
            "programs": str(self.programs),
        }


@dataclass
class Workspace:
    """A user's storage. `persistent=False` means nothing is written.

    The ephemeral case still gets a usable object so callers do not need to
    branch: it simply refuses to create directories or persist anything.
    """

    owner: Optional[str]
    persistent: bool
    paths: Optional[WorkspacePaths] = None
    created: bool = False
    notes: list[str] = field(default_factory=list)

    # -- reading ------------------------------------------------------------

    def describe(self) -> dict[str, Any]:
        return {
            "owner": self.owner,
            "persistent": self.persistent,
            "created": self.created,
            "paths": self.paths.to_dict() if self.paths else None,
            "notes": self.notes,
        }

    def read_json(self, relative: str, default: Any = None) -> Any:
        if not self.paths:
            return default
        p = self.paths.root / relative
        if not p.exists():
            return default
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            log.warning("workspace %s: could not read %s: %s",
                        self.owner, p, exc)
            return default

    # -- writing ------------------------------------------------------------

    def write_json(self, relative: str, data: Any) -> Optional[Path]:
        """Write atomically. Returns None (and writes nothing) if ephemeral.

        Atomic because a half-written memory file would be worse than a missing
        one: it would load as corrupt and take the spatial memory with it.
        """
        if not self.persistent or not self.paths:
            return None
        p = self.paths.root / relative
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2,
                                  default=str), encoding="utf-8")
        os.replace(tmp, p)
        return p

    def usage(self) -> dict[str, Any]:
        if not self.paths or not self.paths.root.exists():
            return {"files": 0, "bytes": 0}
        n = 0
        total = 0
        for f in self.paths.root.rglob("*"):
            if f.is_file():
                n += 1
                try:
                    total += f.stat().st_size
                except OSError:
                    pass
        return {"files": n, "bytes": total}


class WorkspaceManager:
    """Creates and hands out workspaces under one root."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._cache: dict[str, Workspace] = {}

    def root_for(self, owner: str) -> Path:
        return self.root / safe_slug(owner)

    def get(self, owner: Optional[str], *, create: bool = True) -> Workspace:
        """The workspace for `owner`, or an ephemeral one if owner is None.

        `create=False` inspects without touching the filesystem, which is what
        makes "is this user set up?" answerable without side effects.
        """
        if not owner:
            return Workspace(
                owner=None, persistent=False,
                notes=["未登录：不写入磁盘，重启后不保留。"])

        slug = safe_slug(owner)
        cached = self._cache.get(slug)
        if cached is not None:
            return cached

        root = self.root / slug
        paths = WorkspacePaths(
            root=root,
            memory=root / "memory",
            sessions=root / "sessions",
            files=root / "files",
            programs=root / "programs",
            meta=root / "workspace.json",
        )
        existed = root.exists()
        ws = Workspace(owner=owner, persistent=True, paths=paths,
                       created=not existed)

        if create:
            for d in (paths.memory, paths.sessions, paths.files, paths.programs):
                d.mkdir(parents=True, exist_ok=True)
            if not paths.meta.exists():
                self._write_meta(ws)
            log.info("workspace %s: %s", owner, "created" if not existed else "opened")
        self._cache[slug] = ws
        return ws

    def _write_meta(self, ws: Workspace) -> None:
        if not ws.paths:
            return
        meta = {
            "schema": SCHEMA_VERSION,
            "owner": ws.owner,
            "created_at": time.time(),
            "purpose": "Go2 agent workspace: memory, sessions, files, programs.",
            "layout": {
                "memory/": "空间记忆（地标、观测）",
                "sessions/": "对话历史",
                "files/": "用户放进去的资料",
                "programs/": "Agent 自己写的脚本（尚未接入执行）",
            },
        }
        ws.paths.meta.write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    def list_all(self) -> list[dict[str, Any]]:
        if not self.root.exists():
            return []
        out = []
        for d in sorted(self.root.iterdir()):
            if not d.is_dir():
                continue
            meta = {}
            mp = d / "workspace.json"
            if mp.exists():
                try:
                    meta = json.loads(mp.read_text(encoding="utf-8"))
                except Exception:  # noqa: BLE001
                    meta = {}
            size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
            files = sum(1 for f in d.rglob("*") if f.is_file())
            out.append({
                "slug": d.name,
                "owner": meta.get("owner", d.name),
                "created_at": meta.get("created_at"),
                "files": files,
                "bytes": size,
            })
        return out

    def delete(self, owner: str) -> bool:
        """Remove a user's workspace from disk.

        Sessions and memory only -- this does not delete the account.
        """
        import shutil

        root = self.root_for(owner)
        self._cache.pop(safe_slug(owner), None)
        if not root.exists():
            return False
        shutil.rmtree(root)
        log.warning("workspace %s: deleted from disk", owner)
        return True


# ==========================================================================
# The agent's memory of the user
# ==========================================================================
#
# Folded in from a separate `notes.py`. The user's reasoning: each user's memory is
# different, so it belongs with the rest of that user's storage rather than beside
# the agent.
#
# What this is, and what it is not:
#
#   * NOT conversation history. History records what happened, grows without limit,
#     and is read to continue a dialogue.
#   * NOT spatial memory. That records where objects are.
#   * THIS is what the agent carries about the USER: stated preferences and things
#     the user explicitly asked it to remember.
#
# Storage follows the workspace -- `notes.json` beside memory/ and sessions/ -- so a
# logged-in user's notes follow the account. Anonymous sessions keep theirs in
# memory, keyed by session, because anonymous use must not write to disk.
#
# Every note records where it came from. A memory the user cannot trace back to a
# conversation is a memory they will not trust.

MAX_NOTES = 200

# Kinds kept deliberately few. A free-form tag field invites a taxonomy nobody
# maintains.
KIND_PREFERENCE = "preference"   # how the user wants things done
KIND_FACT = "fact"               # something the user asked to be remembered
KINDS = (KIND_PREFERENCE, KIND_FACT)


@dataclass
class Note:
    id: str
    text: str
    kind: str = KIND_PREFERENCE
    created_at: float = field(default_factory=time.time)
    # Where it came from: the user's own words, so it can be traced back.
    source: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["created_at_iso"] = time.strftime(
            "%Y-%m-%d %H:%M", time.localtime(self.created_at))
        return d

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "Note":
        return Note(
            id=str(d.get("id") or uuid.uuid4().hex[:8]),
            text=str(d.get("text") or "").strip(),
            kind=str(d.get("kind") or KIND_PREFERENCE),
            created_at=float(d.get("created_at") or time.time()),
            source=str(d.get("source") or ""),
        )


@dataclass
class AddResult:
    ok: bool
    note: Optional[Note] = None
    reason: str = ""
    # True when the store is at capacity. The caller is expected to compress rather
    # than let anything be dropped.
    full: bool = False


class NoteStore:
    """Per-owner notes. Persistent for logged-in users, memory-only otherwise."""

    def __init__(self) -> None:
        # Anonymous notes live here, keyed by session. Cleared with the process.
        self._volatile: dict[str, list[Note]] = {}
        self._lock = RLock()

    # -- keys ---------------------------------------------------------------

    @staticmethod
    def _key(ident, session_id: str) -> str:
        """Which bucket a caller's notes belong to.

        A logged-in user's notes follow the account, so they survive a new browser
        session. An anonymous caller's notes follow the session, because there is no
        account to attach them to and writing them to disk is exactly what
        anonymous use must not do.
        """
        if getattr(ident, "workspace_id", None):
            return f"user:{ident.workspace_id}"
        return f"anon:{session_id or 'default'}"

    # -- persistence --------------------------------------------------------

    @staticmethod
    def _file_for(workspace) -> Optional[Path]:
        if workspace is None or not getattr(workspace, "persistent", False):
            return None
        if workspace.paths is None:
            return None
        return workspace.paths.root / "notes.json"

    def _load(self, ident, session_id: str, workspace) -> list[Note]:
        path = self._file_for(workspace)
        if path is None:
            return list(self._volatile.get(self._key(ident, session_id), []))
        if not path.exists():
            return []
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            log.warning("notes: could not read %s: %s", path, exc)
            return []
        rows = data.get("notes") if isinstance(data, dict) else data
        out = []
        for row in (rows or []):
            if isinstance(row, dict):
                n = Note.from_dict(row)
                if n.text:
                    out.append(n)
        return out

    def _save(self, ident, session_id: str, workspace, notes: list[Note]) -> None:
        path = self._file_for(workspace)
        if path is None:
            self._volatile[self._key(ident, session_id)] = list(notes)
            return
        payload = {
            "schema": 1,
            "owner": getattr(workspace, "owner", None),
            "purpose": "Agent 对这个用户的记忆：偏好 + 用户明确要求记住的事。少而精。",
            "max_notes": MAX_NOTES,
            "notes": [n.to_dict() for n in notes],
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        tmp.replace(path)

    # -- API ----------------------------------------------------------------

    def list(self, ident, session_id: str, workspace) -> list[Note]:
        with self._lock:
            return self._load(ident, session_id, workspace)

    def add(self, ident, session_id: str, workspace, text: str,
            kind: str = KIND_PREFERENCE, source: str = "") -> AddResult:
        text = (text or "").strip()
        if not text:
            return AddResult(False, reason="要记的内容是空的")
        if len(text) > 200:
            # A note is a reminder, not a document. Anything longer is a summary,
            # and summaries are exactly what this is not.
            return AddResult(False, reason="太长（超过 200 字），请说一句能记住的话")
        if kind not in KINDS:
            kind = KIND_PREFERENCE

        with self._lock:
            notes = self._load(ident, session_id, workspace)
            # Same text already known -> do not duplicate.
            low = text.lower()
            for n in notes:
                if n.text.lower() == low:
                    return AddResult(True, note=n, reason="这条已经记过了")

            if len(notes) >= MAX_NOTES:
                # Full. Do NOT drop anything: the oldest note is not necessarily the
                # least important one, and evicting it loses information the user
                # may have asked for explicitly. The caller compresses with the
                # model and writes the result back through `replace_all`.
                return AddResult(False, full=True,
                                 reason=f"记忆已满（{MAX_NOTES} 条），需要压缩")

            note = Note(id=uuid.uuid4().hex[:8], text=text, kind=kind, source=source[:200])
            notes.append(note)
            self._save(ident, session_id, workspace, notes)
            log.info("notes[%s]: added %r (kind=%s)", self._key(ident, session_id),
                     text[:40], kind)
        return AddResult(True, note=note)

    def forget(self, ident, session_id: str, workspace,
               needle: str) -> list[Note]:
        """Remove notes matching `needle` -- by id, or by substring.

        Substring matching is what makes "忘掉那条说话简短的" work without the user
        having to know an id. Returns what was removed so it can be confirmed.
        """
        needle = (needle or "").strip().lower()
        if not needle:
            return []
        with self._lock:
            notes = self._load(ident, session_id, workspace)
            keep, removed = [], []
            for n in notes:
                if n.id == needle or needle in n.text.lower():
                    removed.append(n)
                else:
                    keep.append(n)
            if removed:
                self._save(ident, session_id, workspace, keep)
                log.info("notes[%s]: removed %d note(s)", self._key(ident, session_id),
                         len(removed))
            return removed

    def replace_all(self, ident, session_id: str, workspace,
                    texts: list[tuple[str, str]]) -> int:
        """Replace every note with a compressed set.

        `texts` is (text, kind) pairs. Ids are regenerated, so a compression pass
        cannot accidentally keep a stale id. Returns how many were written.
        """
        with self._lock:
            notes: list[Note] = []
            for text, kind in texts:
                t = (text or "").strip()
                if not t:
                    continue
                notes.append(Note(id=uuid.uuid4().hex[:8], text=t[:200],
                                  kind=kind if kind in KINDS else KIND_PREFERENCE,
                                  source="压缩自多条较早的记忆"))
            notes = notes[:MAX_NOTES]
            self._save(ident, session_id, workspace, notes)
            log.info("notes[%s]: compressed to %d note(s)", self._key(ident, session_id),
                     len(notes))
            return len(notes)

    def clear(self, ident, session_id: str, workspace) -> int:
        with self._lock:
            n = len(self._load(ident, session_id, workspace))
            self._save(ident, session_id, workspace, [])
            return n

    def describe(self, ident, session_id: str, workspace) -> dict[str, Any]:
        notes = self.list(ident, session_id, workspace)
        return {
            "count": len(notes),
            "max": MAX_NOTES,
            "persistent": self._file_for(workspace) is not None,
            "notes": [n.to_dict() for n in notes],
        }


def format_for_context(notes: list[Note]) -> str:
    """The block injected into the model context each turn.

    Kept terse and clearly labelled as memory rather than instruction: these are
    things the user said before, and they should colour the reply, not override
    what the user is asking now.
    """
    if not notes:
        return ""
    lines = ["## 你记得这个用户的事（来自以前的对话，不是这次说的）"]
    for n in notes:
        tag = "偏好" if n.kind == KIND_PREFERENCE else "记住的事"
        lines.append(f"- [{tag}] {n.text}")
    lines.append("（这些是背景，用来调整你的做法；和用户这次说的话冲突时，以这次为准。）")
    return "\n".join(lines)


# ==========================================================================
# Conversation transcripts
# ==========================================================================
#
# Fills the `sessions/` directory the layout always reserved. One JSON file per
# conversation, human-readable, bounded in length.
#
# Not a checkpoint store: it is deliberately just the visible turns -- user text and
# agent replies -- rather than the graph's internal state. That keeps it readable,
# keeps it portable across library upgrades, and is everything needed to continue a
# conversation or refill the panel.

MAX_MESSAGES = 200


class SessionStore:
    """Per-user conversation transcripts, in the workspace."""

    def _file(self, workspace, session_id: str) -> Optional[Path]:
        if workspace is None or not getattr(workspace, "persistent", False):
            return None
        if workspace.paths is None:
            return None
        safe = safe_slug(session_id or "default")
        return workspace.paths.sessions / f"{safe}.json"

    def load(self, workspace, session_id: str) -> list[dict[str, Any]]:
        path = self._file(workspace, session_id)
        if path is None or not path.exists():
            return []
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            log.warning("sessions: could not read %s: %s", path, exc)
            return []
        msgs = data.get("messages") if isinstance(data, dict) else data
        return [m for m in (msgs or []) if isinstance(m, dict) and m.get("role")]

    def append(self, workspace, session_id: str, user_text: str,
               replies: list[str]) -> Optional[Path]:
        """Record one turn: the user's message and the agent's replies."""
        path = self._file(workspace, session_id)
        if path is None:
            return None
        msgs = self.load(workspace, session_id)
        now = time.time()
        msgs.append({"role": "user", "text": user_text, "at": now})
        for r in replies:
            if r and r.strip():
                msgs.append({"role": "assistant", "text": r, "at": now})
        if len(msgs) > MAX_MESSAGES:
            msgs = msgs[-MAX_MESSAGES:]
        payload = {
            "schema": 1,
            "session": session_id,
            "owner": getattr(workspace, "owner", None),
            "max_messages": MAX_MESSAGES,
            "messages": msgs,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        tmp.replace(path)
        return path

    def clear(self, workspace, session_id: str) -> bool:
        path = self._file(workspace, session_id)
        if path is None or not path.exists():
            return False
        path.unlink()
        return True

    def list_sessions(self, workspace) -> list[dict[str, Any]]:
        if workspace is None or workspace.paths is None:
            return []
        d = workspace.paths.sessions
        if not d.exists():
            return []
        out = []
        for f in sorted(d.glob("*.json")):
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                msgs = data.get("messages") or []
            except Exception:  # noqa: BLE001
                continue
            out.append({
                "session": f.stem,
                "messages": len(msgs),
                "updated_at": msgs[-1].get("at") if msgs else None,
            })
        return out
