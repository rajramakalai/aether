"""
Tasks and notes (design doc 05).

She remembers what she wants to do the way people do: as memories that come back to her, and as things written down.

- A note is written down in exact words (the `notes` table in data/mind_tree.db): what it says, what kind it is, who
  wrote it, Master's words at the time, and links to its memory and to the chain it came from.
- Every note has a memory (a goal node in her memory tree). The memory is the one source of truth for the note's
  status (assumed): each status change is a new version of that memory (doc 04's reshape), so the history is kept and
  a closed task's memory says it is closed. Every list view reads the status from the memory's versions; nothing else
  holds a status. A note whose memory is missing shows "unknown".
- Kinds and how much they weigh (a memory's mass; a fresh memory weighs 1.0):
    unanswered  Master asked and she couldn't answer        3.0
    promise     she promised Master something ("let me think about it")  2.5
    task        she took a task on                         2.0
    ask_master  a question only Master can answer, from a chain she paused   2.0
    idea        an idea worth exploring further (a wish to explore)          1.5
    unsaid      something Master didn't hear when her voice was cut off      1.2
    correction  (doc 06) she rechecked something she told Master and found it wrong   2.5
    note        a note Master asked her to keep (its memory is the episode _keep_note already writes)
- Statuses: open, ready (she has something to tell Master), stuck (she tried and couldn't work it out: she owes him an
  honest answer), done, dropped. Open, ready and stuck memories do not fade (MemoryTree.decay keeps them); once
  closed, they fade like any other memory.
- Only evidence closes a note. Recall moves a memory's mass and charge, never its status. Done or dropped needs
  evidence, and a promise, an unanswered question, a task or a question for Master can only be closed in
  conversation with Master (his words and her reply are the evidence) or by Master in the console. A chain of her own
  thought may close only an idea.
- Keeping promises is one of the four guards and stays outside her emotions (assumed): the idle check looks through
  open items whatever she feels, and the "nagging unease" behaviour (doc 02) is only a second way back to them.
- After MAX_ATTEMPTS chains on a note without getting anywhere, it is stuck, and she tells Master honestly that she
  couldn't work it out. An idea of her own is let go instead.

Switch: AETHER_TASKS_NOTES=0. Nothing is written, no block goes into her prompt, no idle check runs, and marks in her
replies are taken out without being acted on. The table and the memories stay.
"""
import json
import os
import difflib
import re
import sqlite3
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
from xml.sax.saxutils import escape, quoteattr

OPEN, READY, STUCK, NEEDS_DETAIL, DONE, DROPPED, KEPT = ("open", "ready", "stuck", "needs_detail", "done", "dropped", "kept")
OPEN_LIKE = (OPEN, READY, STUCK, NEEDS_DETAIL)
CLOSED = (DONE, DROPPED)

KINDS = {
    #  kind:        (memory text,                                                       mass)
    "unanswered": ("Master asked me something I couldn't answer: {w}", 3.0),
    "promise": ("I promised Master: {w}", 2.5),
    "task": ("A task I took on: {w}", 2.0),
    "ask_master": ("A question only Master can answer, from my own thinking: {w}", 2.0),
    "idea": ("An idea I wish to explore further: {w}", 1.5),
    "unsaid": ("Something I wanted to tell Master that he didn't hear: {w}", 1.2),
    "correction": ("I told Master something I now think was wrong: {w}", 2.5),   # doc 06: correcting it is a guard
    "note": ("Master asked me to keep a note: {w}", 1.0),
}
FOR_MASTER = ("unanswered", "promise", "task", "ask_master", "correction")   # closed only with Master
THOUGHT_OVER = ("unanswered", "promise", "task", "idea")       # the idle check thinks these over
CLOSERS = ("conversation", "console")                          # who may close what is owed to Master

# A note about one of her tools: it says tool (or tracker, checker, ...) or names one (her tools have snake_case
# names). Her workshop takes these up when she is free (explorer.py noted_tools), so her idle check leaves a new
# one alone until then (add: put off).
TOOL_NOTE = re.compile(r"\b(?:tools?|tracker|checker|scraper|parser|lookup)\b|\b[a-z][a-z0-9]*_[a-z0-9_]+\b", re.I)
TOOL_NOTE_KINDS = ("task", "idea")

ASKED_LOOKBACK = 300       # earlier questions compared, newest first
MAX_WORDS = 600            # one note, in her words
MAX_QUOTE = 400            # Master's words at the time
MAX_ATTEMPTS = 3           # chains on one note before she says she couldn't work it out (assumed)
CHECK_AFTER_S = 6 * 3600   # an open note is thought over again at most this often (assumed)
FIRST_CHECK_AFTER_S = 600  # and not in the first minutes after it was written (assumed)
MAX_UNSAID = 3             # open "unsaid" notes; a newer cut supersedes the oldest
UNSAID_STALE_S = 48 * 3600 # an unsaid point goes stale after this (assumed)
UNSAID_MIN_CHARS = 40      # a cut-off shorter than this is not worth a note (assumed)
IN_PROMPT = 4              # open notes shown in a reply's prompt, weightiest first (6 of 8 were her internals on
                           # 2026-12-10; the weightiest still show)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS notes (
    note_id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,
    words TEXT NOT NULL,             -- exact words, never rewritten
    quote TEXT NOT NULL DEFAULT '',  -- Master's words at the time, if any
    by TEXT NOT NULL,                -- who wrote it: aether | promise guard | heartbeat | what master heard | master | console
    node_id TEXT,                    -- its memory: the status lives in that memory's versions
    chain_id TEXT,                   -- the chain it came from, if any
    created_at REAL NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    last_checked_at REAL,
    last_chain_id TEXT
);
CREATE INDEX IF NOT EXISTS idx_notes_chain ON notes(chain_id);
"""


def notes_on() -> bool:
    return os.getenv("AETHER_TASKS_NOTES", "1") != "0"


def _clip(text: Any, n: int) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= n else text[:n].rstrip() + "…"


def _status_sentence(status: str, what: str = "", attempts: int = 0) -> str:
    if status == OPEN:
        return "It is still open." + (f" Latest: {what}" if what else "")
    if status == READY:
        return f"I have something to tell Master about it: {what}" if what else "I have something to tell Master about it."
    if status == STUCK:
        return (f"I thought it over {attempts} times and couldn't work it out. I owe Master an honest answer that I "
                f"couldn't." + (f" Latest: {what}" if what else ""))
    if status == NEEDS_DETAIL:
        return ("Pending requirements — needs clarity from Master before acting"
                + (f": {what}" if what else "."))
    if status == DONE:
        return f"Done: {what}" if what else "Done."
    if status == DROPPED:
        return f"Let go: {what}" if what else "Let go."
    return ""


_NOTE_STOP = {"the", "and", "for", "with", "that", "this", "what", "about", "have", "you", "your", "are",
              "from", "can", "could", "would", "should", "how", "why", "master", "aether", "whether", "into"}


def _same_question(a: str, b: str) -> bool:
    """The same words, or one question inside the other ("...or meat?" and "...or meat? I'm asking so I can ...")."""
    na = " ".join(re.findall(r"[a-z0-9]+", (a or "").lower()))
    nb = " ".join(re.findall(r"[a-z0-9]+", (b or "").lower()))
    short, long = (na, nb) if len(na) <= len(nb) else (nb, na)
    return bool(short) and (short == long or (len(short) >= 24 and long.startswith(short)))


def _near_duplicate_note(a: str, b: str) -> bool:
    """Catches paraphrased duplicate notes (ask_master, idea, correction) without extra embedding calls."""
    na = " ".join(re.findall(r"[a-z0-9]+", (a or "").lower()))
    nb = " ".join(re.findall(r"[a-z0-9]+", (b or "").lower()))
    if not na or not nb:
        return False
    if difflib.SequenceMatcher(None, na, nb).ratio() >= 0.82:
        return True
    ta = {w for w in na.split() if len(w) >= 3 and w not in _NOTE_STOP}
    tb = {w for w in nb.split() if len(w) >= 3 and w not in _NOTE_STOP}
    short, long = (na, nb) if len(na) <= len(nb) else (nb, na)
    if len(short) >= 24 and short in long:
        return True
    if len(ta) >= 3 and len(tb) >= 3:
        inter = len(ta & tb)
        union = len(ta | tb)
        smaller = min(len(ta), len(tb))
        if (union and (inter / union) >= 0.72) or (smaller >= 4 and (inter / smaller) >= 0.85):
            return True
    return False


class NoteBook:
    """Her written notes. The words live here; the status lives in each note's memory (MemoryTree versions)."""

    def __init__(self, tree, clock=time.time):
        self.tree, self.clock = tree, clock
        self.db_path = tree.db_path
        self._lock = threading.RLock()
        with self._conn() as c:                  # additive: one new table, nothing else touched
            c.executescript(_SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    # ---- reading: the status is derived from the memory ------------------------------------------------------
    def _status_of(self, c: sqlite3.Connection, row: sqlite3.Row) -> Dict[str, Any]:
        if not row["node_id"]:
            return {"status": "unknown", "why": "it has no memory"}
        if not c.execute("SELECT 1 FROM nodes WHERE node_id = ?", (row["node_id"],)).fetchone():
            return {"status": "unknown", "why": f"its memory {row['node_id']} is missing"}
        v = c.execute("SELECT change, at, outcome_text, reason, by, evidence, version FROM node_versions "
                      "WHERE node_id = ? AND change LIKE 'task %' ORDER BY version DESC, id DESC LIMIT 1",
                      (row["node_id"],)).fetchone()
        if v is None:
            return {"status": KEPT if row["kind"] == "note" else "unknown",
                    "why": "a note kept as a memory" if row["kind"] == "note" else "its memory has no status version"}
        return {"status": v["change"][5:], "at": v["at"], "line": v["outcome_text"] or "", "reason": v["reason"],
                "by": v["by"], "evidence": v["evidence"], "version": v["version"]}

    def _full(self, c: sqlite3.Connection, row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        d["written_by"] = row["by"]       # "by" below becomes whoever last changed its status
        d.update(self._status_of(c, row))
        d["weight"] = KINDS.get(row["kind"], ("", 1.0))[1]
        return d

    def get(self, note_id: int) -> Optional[Dict[str, Any]]:
        with self._conn() as c:
            r = c.execute("SELECT * FROM notes WHERE note_id = ?", (note_id,)).fetchone()
            return self._full(c, r) if r else None

    def all(self, limit: int = 200) -> List[Dict[str, Any]]:
        with self._conn() as c:
            return [self._full(c, r) for r in c.execute("SELECT * FROM notes ORDER BY note_id DESC LIMIT ?", (limit,))]

    def open_items(self) -> List[Dict[str, Any]]:
        """Open, ready and stuck notes, weightiest first, then the longest unchecked."""
        with self._conn() as c:
            rows = [self._full(c, r) for r in c.execute("SELECT * FROM notes ORDER BY note_id")]
        items = [n for n in rows if n["status"] in OPEN_LIKE]
        return sorted(items, key=lambda n: (-n["weight"], n.get("last_checked_at") or 0.0, n["note_id"]))

    def open_node_ids(self) -> set:
        """Memories that must not fade while their note is open."""
        if not notes_on():
            return set()
        return {n["node_id"] for n in self.open_items() if n.get("node_id")}

    def due_for_check(self, now: Optional[float] = None) -> Optional[Dict[str, Any]]:
        """The idle check: the weightiest open note she hasn't thought over lately (not ones waiting for Master)."""
        if not notes_on():
            return None
        now = self.clock() if now is None else now
        for n in self.open_items():
            if n["status"] != OPEN or n["kind"] not in THOUGHT_OVER or n["attempts"] >= MAX_ATTEMPTS:
                continue
            last = n.get("last_checked_at")
            if (last is None and now - n["created_at"] >= FIRST_CHECK_AFTER_S) or (last and now - last >= CHECK_AFTER_S):
                return n
        return None

    def by_chain(self, chain_id: str) -> Optional[Dict[str, Any]]:
        with self._conn() as c:
            r = c.execute("SELECT * FROM notes WHERE chain_id = ? ORDER BY note_id LIMIT 1", (chain_id,)).fetchone()
            return self._full(c, r) if r else None

    def written_before(self, kind: str, words: str) -> Optional[Dict[str, Any]]:
        """The first note of this kind with these words, whatever its status."""
        with self._conn() as c:
            r = c.execute("SELECT * FROM notes WHERE kind = ? AND lower(words) = lower(?) ORDER BY note_id LIMIT 1",
                          (kind, _clip(words, MAX_WORDS))).fetchone()
            return self._full(c, r) if r else None

    def _asked_before(self, words: str) -> Optional[Tuple[Dict[str, Any], str]]:
        """An earlier question for Master, open or closed, that asks the same thing: the same words, or the same question
        with words added. Like the heartbeat's own check (written_before): a question he answered or let go is not asked
        again. On 2026-12-11 she noted one question three times, each after the last was closed. Not the looser
        wording test open notes get (add): against closed ones it took "...desktop have?" for "...laptop have?". Not by meaning either: measured 2026-12-12 on her embedder, different questions
        (desktop or laptop, city or country, waking or sleeping) came as close as real repeats (0.89-0.98 against
        0.85-0.94), so her repeats in new words are let through rather than losing a real question."""
        with self._conn() as c:
            rows = c.execute("SELECT note_id, words FROM notes WHERE kind = 'ask_master' "
                             "ORDER BY note_id DESC LIMIT ?", (ASKED_LOOKBACK,)).fetchall()
        for r in rows:
            if _same_question(r["words"], words):
                return self.get(r["note_id"]), "asked before"
        return None

    # ---- writing ---------------------------------------------------------------------------------------------
    def add(self, kind: str, words: str, *, by: str, quote: str = "", chain_id: Optional[str] = None,
            node_id: Optional[str] = None, why: str = "", status: str = OPEN,
            what: str = "") -> Tuple[Optional[Dict[str, Any]], str]:
        """Writes a note and its memory. Returns (note, "") or (None or the existing note, why not)."""
        if not notes_on():
            return None, "switched off (AETHER_TASKS_NOTES=0)"
        words = _clip(words, MAX_WORDS)
        if kind not in KINDS or not words:
            return None, "empty or unknown kind"
        if status not in (OPEN, NEEDS_DETAIL):
            return None, f"unknown initial status {status}"
        with self._lock:
            for n in self.open_items():
                if n["kind"] == kind:
                    if n["words"].lower() == words.lower():
                        return n, "already written down"
                    if kind in ("ask_master", "idea", "correction") and _near_duplicate_note(n["words"], words):
                        return n, "already written down (paraphrase)"
            if kind == "ask_master":
                before = self._asked_before(words)
                if before is not None:
                    return before
            if kind == "unsaid":
                self._tidy_unsaid()
            text, mass = KINDS[kind]
            text = text.format(w=words)
            sent = _status_sentence(status, _clip(what, 300))
            if node_id is None:
                node_id = self.tree.add_task(text, f"{text} {sent}", mass, change=f"task {status}",
                                             reason=why or "written down", by=by, evidence=_clip(quote, MAX_QUOTE),
                                             outcome_text=sent)
            elif kind != "note":
                self.tree.reshape(node_id, outcome_text=sent, change=f"task {status}",
                                  reason=why or "written down", by=by)
            with self._conn() as c:
                cur = c.execute("INSERT INTO notes (kind, words, quote, by, node_id, chain_id, created_at) "
                                "VALUES (?,?,?,?,?,?,?)", (kind, words, _clip(quote, MAX_QUOTE), by, node_id, chain_id,
                                                           self.clock()))
                note_id = cur.lastrowid
                if status == OPEN and by == "aether" and kind in TOOL_NOTE_KINDS and TOOL_NOTE.search(words):
                    # for her workshop when she is free: her idle check would otherwise take it up after 10
                    # minutes and might settle it before her workshop ever sees it (review, 2026-12-11)
                    c.execute("UPDATE notes SET last_checked_at = ? WHERE note_id = ?", (self.clock(), note_id))
            self.tree.add_timeline(node_id, "note", f"Written down as note #{note_id} ({kind}) by {by}")
            return self.get(note_id), ""

    def set_status(self, note_id: int, status: str, *, by: str, evidence: str = "", what: str = "",
                   reason: str = "") -> Tuple[bool, str]:
        """Changes a note's status by adding a version to its memory. Closing needs evidence (see the module doc)."""
        if not notes_on():
            return False, "switched off (AETHER_TASKS_NOTES=0)"
        n = self.get(note_id)
        if n is None:
            return False, f"no note #{note_id}"
        if status not in OPEN_LIKE + CLOSED:
            return False, f"unknown status {status}"
        if n["status"] not in OPEN_LIKE:
            return False, f"note #{note_id} is {n['status']}, not open"
        if status in CLOSED:
            if not (evidence or "").strip():
                return False, "closing a note needs evidence"
            if n["kind"] in FOR_MASTER and by not in CLOSERS and not (n["kind"] == "correction" and by == "spoke up"):
                return False, "only Master can close this one, in conversation or in the console"
        line = _status_sentence(status, _clip(what, 300), n["attempts"])
        text = KINDS[n["kind"]][0].format(w=n["words"])
        self.tree.reshape(n["node_id"], outcome_text=line, essence=f"{text} {line}", change=f"task {status}",
                          reason=reason or status, by=by, evidence=_clip(evidence, 1200))
        if (n["status"] == NEEDS_DETAIL and status == OPEN and n["written_by"] == "aether"
                and n["kind"] in TOOL_NOTE_KINDS and TOOL_NOTE.search(f"{n['words']} {what}")):
            # freshly clarified tool task: give her workshop first shot when Master stops talking
            self.put_off(note_id)
        return True, ""

    def note_progress(self, note_id: int, what: str, *, by: str) -> Tuple[bool, str]:
        """Something moved on it, but its status stays: still a new version of its memory."""
        n = self.get(note_id)
        if n is None or n["status"] not in OPEN_LIKE:
            return False, "no such open note"
        return self.set_status(note_id, n["status"], by=by, what=what, reason=f"progress: {_clip(what, 200)}")

    def put_off(self, note_id: int) -> None:
        """Her idle thinking leaves this note alone for a while (CHECK_AFTER_S), with no attempt counted: something
        is under way on it (2026-12-11: her workhorse is building the tool it asks for)."""
        with self._lock, self._conn() as c:
            c.execute("UPDATE notes SET last_checked_at = ? WHERE note_id = ?", (self.clock(), note_id))

    def mark_checked(self, note_id: int, chain_id: str) -> None:
        with self._lock, self._conn() as c:
            c.execute("UPDATE notes SET attempts = attempts + 1, last_checked_at = ?, last_chain_id = ? WHERE note_id = ?",
                      (self.clock(), chain_id, note_id))

    def _tidy_unsaid(self) -> None:
        now = self.clock()
        unsaid = [n for n in self.open_items() if n["kind"] == "unsaid"]
        for n in unsaid:
            if now - n["created_at"] >= UNSAID_STALE_S:
                self.set_status(n["note_id"], DROPPED, by="time", evidence=f"unsaid for {int(UNSAID_STALE_S // 3600)} h",
                                what="it went stale", reason="stale")
        unsaid = [n for n in self.open_items() if n["kind"] == "unsaid"]
        for n in sorted(unsaid, key=lambda n: n["created_at"])[:max(0, len(unsaid) - MAX_UNSAID + 1)]:
            self.set_status(n["note_id"], DROPPED, by="time", evidence="a newer cut-off came after it",
                            what="superseded by a newer cut-off", reason="superseded")

    # ---- after a chain of thought on a note (the idle check) -------------------------------------------------
    def after_chain(self, note_id: int, chain_id: str, ending: str, ready: Optional[str], question: Optional[str],
                    what: str, surfaced: Optional[int] = None) -> str:
        """What a chain on this note changed. Returns a short outcome for the logs. `surfaced` (doc 06) is how many
        memories came up in the chain: a question she couldn't answer ("I can't place that") becomes ready only if a
        real memory turned up, so "it came back to me" is never said about nothing (assumed)."""
        n = self.get(note_id)
        if n is None or n["status"] != OPEN:
            return "nothing: the note is not open"
        self.tree.add_timeline(n["node_id"], "chain", f"Thought it over in chain {chain_id}: it ended {ending}")
        if ending == "done" and n["kind"] == "idea":
            ok, why = self.set_status(note_id, DONE, by="chain", evidence=f"chain {chain_id}: {what}", what=what,
                                      reason="explored it in a chain of thought")
            return "explored" if ok else f"not closed: {why}"
        if ending == "done" and n["kind"] == "unanswered" and surfaced == 0 and n["attempts"] < MAX_ATTEMPTS:
            self.note_progress(note_id, "thought it over, but no memory came back to answer it", by="chain")
            return "still open: nothing came back"
        if ending == "done" and not (n["kind"] == "unanswered" and surfaced == 0):
            self.set_status(note_id, READY, by="chain", what=what, reason=f"chain {chain_id} found something to tell Master")
            return "ready to tell Master"
        if ready == "ask_master" and question:
            self.set_status(note_id, READY, by="chain", what=f"I need to ask him: {question}",
                            reason=f"chain {chain_id}: only Master can answer it")
            return "a question for Master"
        if n["attempts"] >= MAX_ATTEMPTS:
            if n["kind"] == "idea":       # her own idea, owed to no one: let it rest and fade (15 stuck ones never did)
                ok, why = self.set_status(note_id, DROPPED, by="chain", what=what, reason="let it rest",
                                          evidence=f"{n['attempts']} chains without getting anywhere")
                return "let go: explored it enough" if ok else f"not closed: {why}"
            self.set_status(note_id, STUCK, by="chain", what=what,
                            reason=f"{n['attempts']} chains without working it out (the last {chain_id})")
            return "stuck: she owes Master an honest answer"
        self.note_progress(note_id, f"thought it over ({ending}): {what}" if what else f"thought it over ({ending})",
                           by="chain")
        return f"still open after {n['attempts']} of {MAX_ATTEMPTS} tries"

    def retire_stale_notes(self) -> Dict[str, int]:
        """One-pass hygiene (audit 2026-12-11 A2/A4):
        1. Close READY correction notes she already spoke up about (by == 'spoke up') as DONE.
        2. Drop legacy STUCK idea notes with attempts >= MAX_ATTEMPTS (matching the current after_chain rule)."""
        closed_corrections = 0
        dropped_stuck_ideas = 0
        for n in self.open_items():
            if n["kind"] == "correction" and n["status"] == READY and n.get("by") == "spoke up":
                ok, _ = self.set_status(
                    n["note_id"], DONE, by="spoke up",
                    what=n.get("line") or n["words"],
                    reason="correction already spoken unprompted",
                    evidence=n.get("line") or "already told Master unprompted",
                )
                if ok:
                    closed_corrections += 1
            elif n["kind"] == "idea" and n["status"] == STUCK and int(n.get("attempts") or 0) >= MAX_ATTEMPTS:
                ok, _ = self.set_status(
                    n["note_id"], DROPPED, by="hygiene",
                    what=n.get("line") or "",
                    reason="let it rest (stuck idea reached max attempts)",
                    evidence=f"{n.get('attempts')} chains without getting anywhere",
                )
                if ok:
                    dropped_stuck_ideas += 1
        return {"closed_corrections": closed_corrections, "dropped_stuck_ideas": dropped_stuck_ideas}


# ---- in conversation: marks in her reply, the promise guard and the prompt block ------------------------------------
MARK = re.compile(r"\s*\[\[\s*note\s+(promise|task|unanswered|idea|clarify|open|done|drop|progress)\b([^\]]*)\]\]\s*", re.I)
_ADD = re.compile(r"^\s*:\s*(.+?)\s*$", re.S)
_ID = re.compile(r"^\s*#?(\d+)\s*(?::\s*(.*?))?\s*$", re.S)
_NOT_DONE = re.compile(
    r"\b(?:not started|hasn['’]t started|has not started|skipped|refused|daily limit|no tests? ran"
    r"|didn['’]t run|did not run|could not start|couldn['’]t start)\b", re.I)
# "Let me think about it" and its kin: a promise to come back that must not vanish (the guard).
PROMISE = re.compile(
    r"\b(?:let me (?:think (?:about|on|it)|get back to you|look into|find out|check (?:on|into)|mull|sleep on)"
    r"|I(?:['’]ll| will) (?:think (?:about|it over|on)|get back to you|look into|find out|come back to (?:you|this|that|it)"
    r"|check (?:on|into)|work (?:it|that|this) out|figure (?:it|that|this) out|mull|sleep on))", re.I)

HOW_TO_NOTE = (
    "You can write things down so they don't slip away. When you promise Master something, take a task on, can't "
    "answer him, or have an idea worth exploring later, end your reply with [[note promise: ...]], [[note task: ...]], "
    "[[note unanswered: his question, in his words]] or [[note idea: ...]]. For a complex or open-ended ask whose "
    "goal isn't clear yet, mark it pending requirements with [[note clarify: what it's about and what still needs "
    "clarifying]] (or [[note clarify ID: what's still unclear]]); once Master's actual expectation is clear, promote "
    "it with [[note open ID: the clear requirement]] (or act on it right away). When you're not sure he wants it kept, "
    "say \"I'll note that down\" and write it, so he can correct you. When you have done what a note says, or told him "
    "what it holds, end with [[note done ID: what you did or said]]. If he tells you to drop, skip, or forget a note "
    "listed above, always close it at the very end of your reply with [[note drop ID: why]]. A note marked ready holds "
    "something to tell him. One marked needs_detail is waiting for Master's clarity — do not build or delegate it "
    "until you know what he actually wants. One marked stuck means you tried and couldn't work it out: tell him so "
    "plainly, then close it. One marked a correction means you found something you told him was wrong: tell him plainly "
    "what was wrong and what is right, then close it. Never close a note you haven't done."
)
KIND_WORDS = {"unanswered": "couldn't answer", "promise": "promise", "task": "task", "ask_master": "to ask Master",
              "idea": "idea to explore", "unsaid": "he didn't hear", "correction": "a correction"}


def prompt_block(book: Optional[NoteBook], may_change: bool) -> str:
    """Her open notes as they go into a reply's instruction, weightiest first, and how to keep them."""
    if not notes_on() or book is None:
        return ""
    from mind.stream import rough_age
    items = _shown(book)
    lines = []
    for n in items:
        line = n.get("line") or ""
        show_line = line if (line and (n["status"] != OPEN or "Latest:" in line)) else ""
        lines.append(f'  <note id="{n["note_id"]}" kind={quoteattr(KIND_WORDS[n["kind"]])} status="{n["status"]}" '
                     f'written={quoteattr(rough_age(n["created_at"]) or "just now")}>{escape(n["words"])}'
                     + (f" — {escape(show_line)}" if show_line else "") + "</note>")
    if not lines and not may_change:
        return ""
    head = ("<my_notes note='Things you wrote down yourself, in your own words. They stay until they are done or let "
            "go, and only you and Master close them.'>" if lines else "<my_notes>")
    return head + "\n" + "\n".join(lines or ["  (nothing written down)"]) + "\n" + \
        (f"  <how_to_keep_notes>{escape(HOW_TO_NOTE)}</how_to_keep_notes>\n" if may_change else "") + "</my_notes>"


def _shown(book: NoteBook) -> List[Dict[str, Any]]:
    """The notes put in front of her in a reply's prompt; only these can she close or move on.
    Prioritizes READY notes (something finished to tell Master, up to 2 slots, newest first) and notes written
    in the last 30 minutes (up to 2 slots, newest first) so completed workshop builds and fresh tasks are never
    buried behind older heavier open notes."""
    items = [n for n in book.open_items() if n["kind"] in KIND_WORDS]
    now = book.clock()
    ready = sorted((n for n in items if n["status"] == READY), key=lambda n: -(n.get("at") or n["created_at"]))[:2]
    seen = {n["note_id"] for n in ready}
    recent = sorted((n for n in items if n["note_id"] not in seen and now - n["created_at"] < 1800),
                    key=lambda n: -n["created_at"])[:2]
    seen.update(n["note_id"] for n in recent)
    rest = [n for n in items if n["note_id"] not in seen]
    return (ready + recent + rest)[:IN_PROMPT]


def take_marks(reply: str, transcript: str, may_change: bool, book: Optional[NoteBook]) -> Tuple[str, List[Dict[str, Any]]]:
    """Her reply without the note marks, and what each mark did. Acted on only when Master spoke to her."""
    found = list(MARK.finditer(reply or ""))
    if not found:
        return reply, []
    clean = MARK.sub(" ", reply).strip()
    if not may_change or not notes_on() or book is None:
        return clean, []
    done = []
    evidence = f'Master said: "{_clip(transcript, MAX_QUOTE)}". I replied: "{_clip(clean, 600)}"'
    # What was in front of her, before this reply's own adds take a slot (review R18).
    shown = {n["note_id"] for n in _shown(book)}
    for m in found:
        op, rest = m.group(1).lower(), m.group(2)
        try:
            if op in ("promise", "task", "unanswered", "idea") and (a := _ADD.match(rest)):
                note, why = book.add(op, a.group(1), by="aether", quote=transcript, why="she wrote it down in conversation")
                done.append({"op": op, "ok": bool(note) and not why, "id": note and note["note_id"], "reason": why})
            elif op == "clarify" and (a := _ADD.match(rest)):
                note, why = book.add("task", a.group(1), by="aether", quote=transcript, status=NEEDS_DETAIL,
                                     why="pending requirements from conversation")
                done.append({"op": "clarify", "ok": bool(note) and not why, "id": note and note["note_id"], "reason": why})
            elif op in ("done", "drop", "progress", "clarify", "open") and (i := _ID.match(rest)):
                nid, what = int(i.group(1)), (i.group(2) or "").strip()
                # A made-up ID or a bare mark must not close a real note she never did.
                if nid not in shown:
                    done.append({"op": op, "ok": False, "id": nid, "reason": "that note was not in front of her"})
                    continue
                if not what:
                    done.append({"op": op, "ok": False, "id": nid, "reason": "the mark did not say what was done"})
                    continue
                if op == "progress":
                    ok, why = book.note_progress(nid, what or "moved on", by="conversation")
                elif op == "clarify":
                    ok, why = book.set_status(nid, NEEDS_DETAIL, by="conversation", what=what,
                                              reason="in conversation: pending requirements")
                elif op == "open":
                    ok, why = book.set_status(nid, OPEN, by="conversation", what=what,
                                              reason="in conversation: requirements clarified")
                elif op == "done" and _NOT_DONE.search(what):
                    # Handover open bug (2026-12-11): do not close a note whose own words say it did not happen.
                    ok, why = book.note_progress(nid, what, by="conversation")
                    done.append({"op": "progress", "ok": ok, "id": nid,
                                 "reason": why or "kept open: wording says it has not happened yet"})
                    continue
                else:
                    ok, why = book.set_status(nid, DONE if op == "done" else DROPPED, by="conversation",
                                              evidence=evidence, what=what, reason=f"in conversation: {op}")
                done.append({"op": op, "ok": ok, "id": nid, "reason": why})
            else:
                done.append({"op": op, "ok": False, "id": None, "reason": "could not read the mark"})
        except Exception as e:
            done.append({"op": op, "ok": False, "id": None, "reason": f"{type(e).__name__}: {e}"})
    return clean, done


def promise_in(reply: str) -> Optional[str]:
    """The sentence in which she promises to come back to something. Offers and conditionals are not promises."""
    for sentence in re.split(r"(?<=[.!?])\s+", reply or ""):
        if PROMISE.search(sentence) and not sentence.rstrip().endswith("?") and not re.search(r"\bif\b", sentence, re.I):
            return sentence.strip()
    return None


def guard_promise(reply: str, transcript: str, marks: List[Dict[str, Any]], book: Optional[NoteBook]) -> Optional[Dict[str, Any]]:
    """The promise guard: a promise she made out loud is written down even if she didn't write it herself."""
    if not notes_on() or book is None or any(m.get("ok") and m["op"] in ("promise", "task", "unanswered", "clarify") for m in marks):
        return None
    sentence = promise_in(reply)
    if not sentence:
        return None
    asked = _clip(transcript, 300)
    note, why = book.add("promise", f'I told Master: "{sentence}"' + (f' (he had said: "{asked}")' if asked else ""),
                         by="promise guard", quote=transcript, why="she said it out loud; promises are kept outside her feelings")
    return {"op": "promise", "ok": bool(note) and not why, "id": note and note["note_id"], "reason": why or "the promise guard"}


def badge(changes: List[Dict[str, Any]]) -> str:
    ok = [c for c in changes if c.get("ok")]
    if not ok:
        return ""
    words = {"promise": "Wrote down a promise", "task": "Wrote down a task", "unanswered": "Wrote down what she couldn't answer",
             "idea": "Wrote down an idea", "clarify": "Noted (pending requirements)", "open": "Clarified a task",
             "done": "Closed a note", "drop": "Let a note go", "progress": "Updated a note"}
    return "📝 " + "; ".join(sorted({words.get(c["op"], c["op"]) for c in ok}))
