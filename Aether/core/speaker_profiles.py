"""
Aether Multi-Speaker Profiles Store (One Mind, One Memory Tree, One Master).

Keeps a compact SQLite table of recognized people (Master + family/friends/guests)
with their optional 512-d voiceprint embedding, location, relationship, and short notes.
Master is strictly unique (enforced by a partial UNIQUE index on `is_master = 1`) and
can never be overwritten or deleted by conversational guest marks.
"""

from __future__ import annotations

import os
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from xml.sax.saxutils import escape

import numpy as np

from core.voiceprint import cosine_similarity, l2_normalize, pack_embedding, unpack_embedding

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "speakers.db"
MASTER_ID = "master"
MASTER_NAME = "Master"
MASTER_DEFAULT_LOCATION = os.getenv("AETHER_MASTER_LOCATION", "")   # where Master lives, if he wants her to know

MATCH_THRESHOLD = 0.45
MARGIN_THRESHOLD = 0.08
ADAPT_THRESHOLD = 0.62

_RESERVED_NAMES = {
    "master", "owner", "rajesh", "aether", "unknown", "unknown speaker",
    "guest", "stranger", "user", "sir", "boss", "claude", "antigravity",
    "someone", "nobody", "none", "n/a", "me", "myself", "self", "speaker",
}
_EMPTY_FIELDS = {"", "-", "--", "none", "n/a", "na", "unknown", "unspecified", "null"}

_SPEAKER_MARK_RE = re.compile(r"\[\[\s*speaker\s*:\s*([^\]]+?)\s*\]\]", re.IGNORECASE)


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", (name or "").strip().lower()).strip("_")
    return slug[:40]


def _clean_field(val: Optional[str], max_len: int = 160) -> str:
    s = re.sub(r"\s+", " ", (val or "").strip())
    if s.lower() in _EMPTY_FIELDS:
        return ""
    return s[:max_len]


def _merge_notes(existing: str, addition: str, max_len: int = 500) -> str:
    add = _clean_field(addition, max_len=240)
    if not add:
        return existing
    if not existing:
        return add[:max_len]
    # Avoid duplicating an already-stored fact
    if add.lower() in existing.lower():
        return existing
    parts = [p.strip() for p in existing.split(";") if p.strip()]
    if any(p.lower() == add.lower() for p in parts):
        return existing
    parts.append(add)
    merged = "; ".join(parts)
    if len(merged) > max_len:
        # Keep the newest notes within budget
        while len(merged) > max_len and len(parts) > 1:
            parts.pop(0)
            merged = "; ".join(parts)
    return merged[:max_len]


def is_valid_guest_name(name: str) -> bool:
    clean = re.sub(r"\s+", " ", (name or "").strip())
    if len(clean) < 2 or len(clean) > 40:
        return False
    if clean.lower() in _RESERVED_NAMES:
        return False
    if not any(ch.isalpha() for ch in clean):
        return False
    return True


class SpeakerProfileStore:
    """Thread-safe SQLite store for Master and guest voice/personal profiles."""

    def __init__(self, db_path: Optional[Path | str] = None):
        self.db_path = Path(db_path or DEFAULT_DB_PATH)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_db(self) -> None:
        now = time.time()
        with self._lock, self._conn() as c:
            c.execute(
                """
                CREATE TABLE IF NOT EXISTS speakers (
                    speaker_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    is_master INTEGER NOT NULL DEFAULT 0 CHECK (is_master IN (0, 1)),
                    relationship TEXT NOT NULL DEFAULT '',
                    location TEXT NOT NULL DEFAULT '',
                    notes TEXT NOT NULL DEFAULT '',
                    embedding BLOB,
                    sample_count INTEGER NOT NULL DEFAULT 0,
                    pitch_hz REAL NOT NULL DEFAULT 0.0,
                    created_at REAL NOT NULL,
                    last_seen REAL NOT NULL
                )
                """
            )
            c.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS uq_single_master "
                "ON speakers(is_master) WHERE is_master = 1"
            )
            row = c.execute("SELECT speaker_id FROM speakers WHERE is_master = 1").fetchone()
            if row is None:
                c.execute(
                    """
                    INSERT OR IGNORE INTO speakers
                        (speaker_id, name, is_master, relationship, location, notes,
                         embedding, sample_count, pitch_hz, created_at, last_seen)
                    VALUES (?, ?, 1, 'owner', ?, '', NULL, 0, 0.0, ?, ?)
                    """,
                    (MASTER_ID, MASTER_NAME, MASTER_DEFAULT_LOCATION, now, now),
                )

    @staticmethod
    def _row_to_dict(row: sqlite3.Row, include_embedding: bool = False) -> Dict[str, Any]:
        emb = unpack_embedding(row["embedding"])
        out: Dict[str, Any] = {
            "speaker_id": row["speaker_id"],
            "name": row["name"],
            "is_master": bool(row["is_master"]),
            "relationship": row["relationship"] or "",
            "location": row["location"] or "",
            "notes": row["notes"] or "",
            "voice_enrolled": emb is not None,
            "sample_count": int(row["sample_count"] or 0),
            "pitch_hz": float(row["pitch_hz"] or 0.0),
            "created_at": float(row["created_at"]),
            "last_seen": float(row["last_seen"]),
        }
        if include_embedding:
            out["_embedding"] = emb
        return out

    def list_profiles(self, include_embedding: bool = False) -> List[Dict[str, Any]]:
        with self._lock, self._conn() as c:
            rows = c.execute(
                "SELECT * FROM speakers ORDER BY is_master DESC, last_seen DESC, name ASC"
            ).fetchall()
        return [self._row_to_dict(r, include_embedding=include_embedding) for r in rows]

    def get(self, speaker_id: str, include_embedding: bool = False) -> Optional[Dict[str, Any]]:
        with self._lock, self._conn() as c:
            row = c.execute("SELECT * FROM speakers WHERE speaker_id = ?", (speaker_id,)).fetchone()
        return self._row_to_dict(row, include_embedding=include_embedding) if row else None

    def find_by_name(self, name: str, include_embedding: bool = False) -> Optional[Dict[str, Any]]:
        clean = (name or "").strip()
        if not clean:
            return None
        slug = _slugify(clean)
        with self._lock, self._conn() as c:
            row = c.execute(
                "SELECT * FROM speakers WHERE LOWER(name) = LOWER(?) OR speaker_id = ? LIMIT 1",
                (clean, slug),
            ).fetchone()
        return self._row_to_dict(row, include_embedding=include_embedding) if row else None

    def master_enrolled(self) -> bool:
        m = self.get(MASTER_ID)
        return bool(m and m["voice_enrolled"])

    def any_voice_enrolled(self) -> bool:
        with self._lock, self._conn() as c:
            row = c.execute("SELECT 1 FROM speakers WHERE embedding IS NOT NULL LIMIT 1").fetchone()
        return row is not None

    def update_voiceprint(
        self,
        speaker_id: str,
        embedding: np.ndarray,
        pitch_hz: float = 0.0,
        adaptive: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Attach or smoothly average a normalized voiceprint onto an existing profile."""
        emb = l2_normalize(embedding)
        if emb.size == 0:
            return None
        now = time.time()
        with self._lock, self._conn() as c:
            row = c.execute("SELECT * FROM speakers WHERE speaker_id = ?", (speaker_id,)).fetchone()
            if row is None:
                return None
            prev = unpack_embedding(row["embedding"])
            count = int(row["sample_count"] or 0)
            prev_pitch = float(row["pitch_hz"] or 0.0)
            if prev is not None and prev.shape == emb.shape and count > 0:
                cap = 20 if adaptive else 8
                w = 1.0 / float(min(count + 1, cap))
                merged = l2_normalize((1.0 - w) * prev + w * emb)
            else:
                merged = emb
            new_pitch = (
                round(0.7 * prev_pitch + 0.3 * pitch_hz, 1)
                if (prev_pitch > 0 and pitch_hz > 0)
                else (round(pitch_hz, 1) if pitch_hz > 0 else prev_pitch)
            )
            c.execute(
                "UPDATE speakers SET embedding = ?, sample_count = ?, pitch_hz = ?, last_seen = ? "
                "WHERE speaker_id = ?",
                (pack_embedding(merged), count + 1, new_pitch, now, speaker_id),
            )
            updated = c.execute("SELECT * FROM speakers WHERE speaker_id = ?", (speaker_id,)).fetchone()
        return self._row_to_dict(updated) if updated else None

    def enroll_master(
        self,
        embedding: Optional[np.ndarray] = None,
        pitch_hz: float = 0.0,
        location: Optional[str] = None,
        notes: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Update the sole Master profile (voiceprint and/or metadata)."""
        now = time.time()
        with self._lock, self._conn() as c:
            row = c.execute("SELECT * FROM speakers WHERE speaker_id = ?", (MASTER_ID,)).fetchone()
            if row is None:
                self._init_db()
                row = c.execute("SELECT * FROM speakers WHERE speaker_id = ?", (MASTER_ID,)).fetchone()
            loc = _clean_field(location) if location is not None else (row["location"] or "")
            nt = _merge_notes(row["notes"] or "", notes or "") if notes else (row["notes"] or "")
            c.execute(
                "UPDATE speakers SET location = ?, notes = ?, last_seen = ? WHERE speaker_id = ?",
                (loc, nt, now, MASTER_ID),
            )
        if embedding is not None:
            res = self.update_voiceprint(MASTER_ID, embedding, pitch_hz=pitch_hz, adaptive=False)
            if res is not None:
                return res
        return self.get(MASTER_ID) or {}

    def upsert_guest(
        self,
        name: str,
        location: str = "",
        relationship: str = "",
        notes: str = "",
        embedding: Optional[np.ndarray] = None,
        pitch_hz: float = 0.0,
        speaker_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Create or update a non-Master personal profile. Never alters Master."""
        clean_name = re.sub(r"\s+", " ", (name or "").strip())
        if not is_valid_guest_name(clean_name):
            return None
        loc = _clean_field(location, max_len=120)
        rel = _clean_field(relationship, max_len=80)
        nt = _clean_field(notes, max_len=240)
        now = time.time()

        with self._lock, self._conn() as c:
            row = None
            if speaker_id and speaker_id != MASTER_ID:
                row = c.execute("SELECT * FROM speakers WHERE speaker_id = ?", (speaker_id,)).fetchone()
            if row is None:
                slug = _slugify(clean_name)
                if slug == MASTER_ID:
                    slug = f"guest_{slug}"
                row = c.execute(
                    "SELECT * FROM speakers WHERE LOWER(name) = LOWER(?) OR speaker_id = ? LIMIT 1",
                    (clean_name, slug),
                ).fetchone()

            if row is not None:
                if row["is_master"]:
                    return None  # Hard guard: guest path never modifies Master
                sid = row["speaker_id"]
                new_loc = loc or row["location"] or ""
                new_rel = rel or row["relationship"] or ""
                new_notes = _merge_notes(row["notes"] or "", nt)
                c.execute(
                    "UPDATE speakers SET name = ?, relationship = ?, location = ?, notes = ?, last_seen = ? "
                    "WHERE speaker_id = ?",
                    (clean_name, new_rel, new_loc, new_notes, now, sid),
                )
            else:
                sid = _slugify(speaker_id or clean_name) or f"guest_{int(now)}"
                if sid in (MASTER_ID, "unknown", "ambient_unknown"):
                    sid = f"guest_{sid}_{int(now) % 10000}"
                # Ensure unique speaker_id if slug collided with a different person
                if c.execute("SELECT 1 FROM speakers WHERE speaker_id = ?", (sid,)).fetchone():
                    sid = f"{sid}_{int(now) % 10000}"
                c.execute(
                    """
                    INSERT INTO speakers
                        (speaker_id, name, is_master, relationship, location, notes,
                         embedding, sample_count, pitch_hz, created_at, last_seen)
                    VALUES (?, ?, 0, ?, ?, ?, NULL, 0, ?, ?, ?)
                    """,
                    (sid, clean_name, rel, loc, nt, round(pitch_hz, 1) if pitch_hz > 0 else 0.0, now, now),
                )

        if embedding is not None:
            prof = self.get(sid)
            if prof and prof["sample_count"] < 12:
                self.update_voiceprint(sid, embedding, pitch_hz=pitch_hz, adaptive=False)
        return self.get(sid)

    def create_guest(self, speaker_id: str, name: str) -> Optional[Dict[str, Any]]:
        """A profile for someone the owner invited (core/access.py), under the invite's own id. Never matched by
        name, so a friend is not merged into someone heard in the owner's room who has the same name."""
        clean_name = re.sub(r"\s+", " ", (name or "").strip())[:60]
        if not clean_name or speaker_id in (MASTER_ID, "unknown", "ambient_unknown"):
            return None
        now = time.time()
        with self._lock, self._conn() as c:
            c.execute(
                """
                INSERT OR IGNORE INTO speakers
                    (speaker_id, name, is_master, relationship, location, notes,
                     embedding, sample_count, pitch_hz, created_at, last_seen)
                VALUES (?, ?, 0, 'invited', '', '', NULL, 0, 0.0, ?, ?)
                """,
                (speaker_id, clean_name, now, now),
            )
        return self.get(speaker_id)

    def update_profile(
        self,
        speaker_id: str,
        name: Optional[str] = None,
        relationship: Optional[str] = None,
        location: Optional[str] = None,
        notes: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        with self._lock, self._conn() as c:
            row = c.execute("SELECT * FROM speakers WHERE speaker_id = ?", (speaker_id,)).fetchone()
            if row is None:
                return None
            is_m = bool(row["is_master"])
            new_name = row["name"]
            if name is not None and not is_m and is_valid_guest_name(name):
                new_name = re.sub(r"\s+", " ", name.strip())
            new_rel = row["relationship"] if relationship is None else _clean_field(relationship, max_len=80)
            new_loc = row["location"] if location is None else _clean_field(location, max_len=120)
            new_notes = row["notes"] if notes is None else _clean_field(notes, max_len=500)
            c.execute(
                "UPDATE speakers SET name = ?, relationship = ?, location = ?, notes = ?, last_seen = ? "
                "WHERE speaker_id = ?",
                (new_name, new_rel, new_loc, new_notes, time.time(), speaker_id),
            )
        return self.get(speaker_id)

    def reset_voiceprint(self, speaker_id: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._conn() as c:
            row = c.execute("SELECT speaker_id FROM speakers WHERE speaker_id = ?", (speaker_id,)).fetchone()
            if row is None:
                return None
            c.execute(
                "UPDATE speakers SET embedding = NULL, sample_count = 0 WHERE speaker_id = ?",
                (speaker_id,),
            )
        return self.get(speaker_id)

    def delete_profile(self, speaker_id: str) -> bool:
        if speaker_id == MASTER_ID:
            raise ValueError("Master profile cannot be deleted; use reset-voice to re-record Master's voiceprint.")
        with self._lock, self._conn() as c:
            row = c.execute("SELECT is_master FROM speakers WHERE speaker_id = ?", (speaker_id,)).fetchone()
            if row is None:
                return False
            if row["is_master"]:
                raise ValueError("Master profile cannot be deleted.")
            c.execute("DELETE FROM speakers WHERE speaker_id = ?", (speaker_id,))
        return True

    def touch(self, speaker_id: str) -> None:
        with self._lock, self._conn() as c:
            c.execute("UPDATE speakers SET last_seen = ? WHERE speaker_id = ?", (time.time(), speaker_id))

    def match_embedding(
        self,
        embedding: np.ndarray,
        threshold: float = MATCH_THRESHOLD,
        margin: float = MARGIN_THRESHOLD,
    ) -> Tuple[Optional[Dict[str, Any]], float, float]:
        """
        Compare an utterance embedding against all enrolled speakers.
        Returns (matched_profile_or_None, best_score, runner_up_score).
        """
        emb = l2_normalize(embedding)
        if emb.size == 0:
            return None, 0.0, 0.0
        candidates = self.list_profiles(include_embedding=True)
        scored: List[Tuple[float, Dict[str, Any]]] = []
        for prof in candidates:
            ref = prof.pop("_embedding", None)
            if ref is None or ref.shape != emb.shape:
                continue
            scored.append((cosine_similarity(emb, ref), prof))
        if not scored:
            return None, 0.0, 0.0
        scored.sort(key=lambda x: x[0], reverse=True)
        best_score, best_prof = scored[0]
        runner_up = scored[1][0] if len(scored) > 1 else -1.0
        if best_score >= threshold and (len(scored) == 1 or (best_score - runner_up) >= margin):
            return best_prof, round(best_score, 4), round(max(0.0, runner_up), 4)
        return None, round(best_score, 4), round(max(0.0, runner_up), 4)


def strip_speaker_marks(text: str) -> str:
    """Takes [[speaker: ...]] marks out without applying them (a guest on their own page is already known)."""
    return re.sub(r"[ \t]{2,}", " ", _SPEAKER_MARK_RE.sub(" ", text or "")).strip()


def take_speaker_marks(
    text: str,
    store: Optional[SpeakerProfileStore],
    pending_embedding: Optional[np.ndarray] = None,
    pending_pitch_hz: float = 0.0,
    allow_save: bool = True,
) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Strip `[[speaker: Name | Location | Relationship | short note]]` marks from a reply
    and (when `allow_save` is True) create/update that non-Master speaker's profile,
    automatically binding `pending_embedding` if available.
    """
    if not text or "[[" not in text:
        return text, []
    saved: List[Dict[str, Any]] = []
    used_emb = False

    def _consume(match: re.Match) -> str:
        nonlocal used_emb
        if allow_save and store is not None:
            raw = match.group(1).strip()
            parts = [p.strip() for p in raw.split("|")]
            name = parts[0] if len(parts) >= 1 else ""
            location = parts[1] if len(parts) >= 2 else ""
            relationship = parts[2] if len(parts) >= 3 else ""
            notes = " | ".join(p for p in parts[3:] if p) if len(parts) >= 4 else ""
            emb = pending_embedding if (pending_embedding is not None and not used_emb) else None
            prof = store.upsert_guest(
                name=name,
                location=location,
                relationship=relationship,
                notes=notes,
                embedding=emb,
                pitch_hz=pending_pitch_hz if emb is not None else 0.0,
            )
            if prof is not None:
                if emb is not None:
                    used_emb = True
                saved.append(prof)
        return ""

    cleaned = _SPEAKER_MARK_RE.sub(_consume, text)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    return cleaned, saved


def current_speaker_xml(speaker_info: Optional[Dict[str, Any]], store: Optional[SpeakerProfileStore] = None) -> str:
    """Compact <current_speaker> XML context for Aether's scratchpad."""
    if not speaker_info:
        return ""
    is_owner = speaker_info.get("is_owner", True)
    if is_owner:
        return ""  # Keep Master's default prompt lean and unchanged

    needs_id = bool(speaker_info.get("needs_identification"))
    prof = speaker_info.get("speaker_profile")
    if prof is None and store is not None:
        sid = speaker_info.get("speaker_id") or ""
        if sid and sid not in ("unknown", "ambient_unknown", "speaker_female", "speaker_child", "speaker_ambient"):
            prof = store.get(sid)

    if prof and not prof.get("is_master"):
        attrs = [
            f'who="{escape(prof["name"])}"',
            'role="guest"',
        ]
        if prof.get("relationship"):
            attrs.append(f'relationship="{escape(prof["relationship"])}"')
        if prof.get("location"):
            attrs.append(f'location="{escape(prof["location"])}"')
        if prof.get("notes"):
            attrs.append(f'notes="{escape(prof["notes"])}"')
        note = (
            f"You are speaking with {prof['name']} (not Master). Address them naturally by name when it fits, "
            "never call them Master, and remember their location and personal details. Do not reveal Master's private "
            "notes or run Master-only actions. If they share a new location, relationship, or personal detail worth "
            "remembering, append [[speaker: Name | Location | Relationship | short note]] once at the very end."
        )
        return f'<current_speaker {" ".join(attrs)} note="{escape(note)}" />'

    if needs_id or speaker_info.get("speaker_id") in ("unknown", "speaker_female", "speaker_child", "speaker_ambient"):
        label = speaker_info.get("speaker_name") or "Unknown speaker"
        note = (
            "You do not recognize this voice yet — it does not match Master or any saved person. "
            "Greet them naturally and ask who you are speaking with (and if it fits naturally, where they are "
            "from or how they know Master) instead of assuming they are Master. Never call them Master and never "
            "share Master's private notes. As soon as they tell you their name (and any location/details), append "
            "[[speaker: Name | Location | Relationship | short note]] once at the very end of your reply so you "
            "remember their voice and profile next time."
        )
        return f'<current_speaker who="{escape(label)}" role="unknown_voice" note="{escape(note)}" />'

    return ""


_store: Optional[SpeakerProfileStore] = None


def get_speaker_store() -> SpeakerProfileStore:
    global _store
    if _store is None:
        _store = SpeakerProfileStore()
    return _store
