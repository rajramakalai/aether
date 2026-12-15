"""
User preferences (design doc 08): how Master likes her to talk to him, kept in a short list she manages herself.

- She picks a cue up herself ("keep things short", "get to the point") while answering him, and keeps it by ending her
  reply with a mark: [[pref add lasting: ...]], [[pref add today: ...]], [[pref change ID: ...]] or [[pref drop ID]].
  The mark is taken out before anything is shown or spoken. Master's own words of that turn are kept as the quote.
- The list goes into her system instruction on every reply. It is advisory: it shapes how she says things, never
  what is true, and the honesty rules come first.
- Only Master's words addressed to her can change it: never another speaker, overheard talk or a reply after noise.
- "today" items reset after TODAY_S; "lasting" ones stay until she drops them or Master purges them in the console.
- Every change is logged (data/preference_log.jsonl), and the list is apart from her memories (data/preferences.json).
- When Master asks for something different for one answer only ("more detail on this one"), she gives it once and
  leaves the list alone; a real change of mind drops or changes the item. She decides, and the overseer (doc 01)
  checks her: when it judges Master meant this one answer only, her mark is not acted on. When it gives no verdict
  an add is not kept; her other decisions stand.
"""
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from config import DATA_DIR, PREFERENCES

STORE_PATH = DATA_DIR / "preferences.json"
LOG_PATH = DATA_DIR / "preference_log.jsonl"
MAX_ITEMS = 6              # keep the list short
MAX_TEXT = 160             # one preference, in a few words
MAX_QUOTE = 300            # Master's words, as kept beside it
TODAY_S = 12 * 3600        # "today": about the rest of his day
DURATIONS = ("today", "lasting")
ADDRESSED = {"MASTER_DIRECT", "DIRECT_ADDRESS"}

MARK = re.compile(r"\s*\[\[\s*pref\s+(add|change|drop)\b([^\]]*)\]\]\s*", re.I)
_ADD = re.compile(r"^\s*(today|lasting)\s*:\s*(.+?)\s*$", re.I | re.S)
_CHANGE = re.compile(r"^\s*#?(\d+)\s*:\s*(.+?)\s*$", re.S)
_DROP = re.compile(r"^\s*#?(\d+)\s*$")

HOW_TO_KEEP = (
    "When Master's own words in this turn tell you how he wants you to talk to him (shorter, plainer, straight to the "
    "point, fewer questions), keep it: end your reply with [[pref add lasting: what he wants, in a few words]], or "
    "[[pref add today: ...]] if he meant only for now. If he changes his mind about one, end with "
    "[[pref change ID: the new wording]] or [[pref drop ID]]. If he wants something different for this one answer "
    "only, like more detail on this topic, just give it this once and leave the list as it is. Only how you talk "
    "belongs here, never what is true or what you may admit. When he corrects what you are talking about (\"I mean "
    "X, not Y\"), that is about this answer: answer about X and keep nothing. "
    "A repeated question, impatience or a topic is never a preference. "
    f"When you are not sure, leave it. It holds {MAX_ITEMS} at most."
)


def _clip(text: Any, n: int) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= n else text[:n].rstrip() + "…"


class PreferenceList:
    """The list and its change log. Small enough to read from disk on every reply, so a purge counts at once."""

    def __init__(self, path: Path = STORE_PATH, log_path: Path = LOG_PATH, clock: Callable[[], float] = time.time):
        self.path, self.log_path, self.clock = Path(path), Path(log_path), clock
        self._lock = threading.RLock()

    # ---- storage ---------------------------------------------------------------------------------------------
    def _read(self) -> Dict[str, Any]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data.get("items"), list):
                return {"next_id": int(data.get("next_id", 1)), "items": data["items"]}
        except (OSError, ValueError, TypeError):
            pass
        return {"next_id": 1, "items": []}

    def _write(self, data: Dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, self.path)

    def _log(self, op: str, by: str, item: Optional[Dict[str, Any]] = None, **extra) -> None:
        entry = {"at": self.clock(), "op": op, "by": by}
        if item:
            entry.update(id=item.get("id"), text=item.get("text"))
        entry.update({k: v for k, v in extra.items() if v is not None})
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def _live(self, data: Dict[str, Any]) -> bool:
        """Drops the "today" items whose time is up. True if any went."""
        now, keep = self.clock(), []
        for item in data["items"]:
            if item.get("expires_at") is not None and item["expires_at"] <= now:
                self._log("expire", "time", item)
            else:
                keep.append(item)
        changed = len(keep) != len(data["items"])
        data["items"] = keep
        return changed

    # ---- reading ---------------------------------------------------------------------------------------------
    def _fresh(self) -> Dict[str, Any]:
        data = self._read()
        if self._live(data):
            self._write(data)
        return data

    def items(self) -> List[Dict[str, Any]]:
        with self._lock:
            return self._fresh()["items"]

    def touch(self, ids: List[int]) -> None:
        """They were in a reply's instruction just now."""
        if not ids:
            return
        with self._lock:
            data = self._read()
            now = self.clock()
            for item in data["items"]:
                if item["id"] in ids:
                    item["last_used_at"] = now
            self._write(data)

    def log(self, limit: int = 30) -> List[Dict[str, Any]]:
        try:
            lines = self.log_path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return []
        out = []
        for line in reversed(lines):
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
            if len(out) >= limit:
                break
        return out

    # ---- changing --------------------------------------------------------------------------------------------
    def add(self, text: str, duration: str, quote: str, by: str = "aether") -> Tuple[Optional[Dict[str, Any]], str]:
        text, duration = _clip(text, MAX_TEXT), duration.lower()
        if not text or duration not in DURATIONS:
            return None, "empty or unknown duration"
        with self._lock:
            data = self._fresh()
            if any(i["text"].lower() == text.lower() for i in data["items"]):
                return None, "already kept"
            if len(data["items"]) >= MAX_ITEMS:
                self._log("refused", by, None, text=text, quote=_clip(quote, MAX_QUOTE), reason="the list is full")
                return None, "the list is full"
            now = self.clock()
            item = {"id": data["next_id"], "text": text, "quote": _clip(quote, MAX_QUOTE), "duration": duration,
                    "created_at": now, "expires_at": now + TODAY_S if duration == "today" else None,
                    "last_used_at": None}
            data["next_id"] += 1
            data["items"].append(item)
            self._write(data)
            self._log("add", by, item, duration=duration, quote=item["quote"])
            return item, ""

    def change(self, pref_id: int, text: str, quote: str, by: str = "aether") -> Tuple[Optional[Dict[str, Any]], str]:
        text = _clip(text, MAX_TEXT)
        if not text:
            return None, "empty"
        with self._lock:
            data = self._fresh()
            item = next((i for i in data["items"] if i["id"] == pref_id), None)
            if item is None:
                return None, "no such preference"
            old = item["text"]
            item.update(text=text, quote=_clip(quote, MAX_QUOTE), changed_at=self.clock())
            self._write(data)
            self._log("change", by, item, old_text=old, quote=item["quote"])
            return item, ""

    def remove(self, pref_id: int, by: str, quote: Optional[str] = None) -> Optional[Dict[str, Any]]:
        with self._lock:
            data = self._read()
            item = next((i for i in data["items"] if i["id"] == pref_id), None)
            if item is None:
                return None
            data["items"] = [i for i in data["items"] if i["id"] != pref_id]
            self._write(data)
            self._log("drop", by, item, quote=_clip(quote, MAX_QUOTE) if quote else None)
            return item


_default: Optional[PreferenceList] = None


def get_preferences() -> PreferenceList:
    global _default
    if _default is None:
        _default = PreferenceList()
    return _default


def addressed(is_owner: bool, after_noise: bool, decision_info: Optional[Dict[str, Any]]) -> bool:
    """Only Master, speaking to her, can change the list. Typed messages come with no decision."""
    if not PREFERENCES or not is_owner or after_noise:
        return False
    target = (decision_info or {}).get("target_address")
    return target is None or target in ADDRESSED


def prompt_block(may_change: bool, prefs: Optional[PreferenceList] = None, now: Optional[float] = None) -> str:
    """The list as it goes into her system instruction, worded as hers. Empty when switched off."""
    if not PREFERENCES:
        return ""
    prefs = prefs or get_preferences()
    from mind.stream import rough_age
    items = prefs.items()
    lines = []
    for i in items:
        when = rough_age(i["created_at"], now)
        how_long = "until he says otherwise" if i["duration"] == "lasting" else "for today"
        text = i["text"] if i["text"][-1:] in ".!?" else i["text"] + "."
        lines.append(f'- #{i["id"]} {text} He said: "{i["quote"]}". Since {when or "just now"}, {how_long}.')
    if not lines and not may_change:
        return ""
    prefs.touch([i["id"] for i in items])
    head = ("How Master likes you to talk to him. You picked these up from him yourself. They shape how you say "
            "things, never what is true; honesty above still comes first.")
    body = "\n".join(lines) if lines else "- Nothing yet."
    return f"{head}\n{body}" + (f"\n{HOW_TO_KEEP}" if may_change else "")


KEEP_CLAIM = re.compile(r"\b(?:got it|noted|will do|from now on|going forward|i['’]ll (?:keep|remember|stick|do that)|"
                        r"remember that|keep (?:that|it) in mind)\b", re.I)


def take_marks(reply: str, quote: str, may_change: bool, prefs: Optional[PreferenceList] = None,
               judge: Optional[Callable[..., Dict[str, Any]]] = None) -> Tuple[str, List[Dict[str, Any]]]:
    """Her reply without the marks, and what each mark did. Marks are only acted on when Master spoke to her."""
    found = list(MARK.finditer(reply or ""))
    if not found:
        return reply, []
    clean = MARK.sub(" ", reply).strip()
    if not may_change or not PREFERENCES:
        return clean, []
    prefs = prefs or get_preferences()
    scope = judge(quote, prefs.items(), [m.group(0).strip() for m in found]) if judge else None
    if scope and scope.get("verdict") in ("this_answer_only", "not_about_talking"):
        why = ("the overseer judged he was redirecting this answer, not saying how she should talk"
               if scope["verdict"] == "not_about_talking" else "the overseer judged it meant for this answer only")
        prefs._log("refused", "overseer", None, quote=_clip(quote, MAX_QUOTE), reason=why,
                   marks=[m.group(0).strip() for m in found], overseer=scope.get("reason"))
        return clean, [{"op": m.group(1).lower(), "ok": False, "id": None, "text": None, "reason": why,
                        "overseer": scope} for m in found]
    done = []
    # An add needs the overseer's yes: a lasting "straight to the point" was kept from a repeated news question it gave
    # no verdict on (2026-12-10). Drops and changes still stand on her word.
    unjudged = judge is not None and (not scope or scope.get("verdict") not in ("for_now", "lasting"))
    for m in found:
        op, rest = m.group(1).lower(), m.group(2)
        if op == "add" and unjudged and (a := _ADD.match(rest)):
            item, why = None, "the overseer gave no verdict, so nothing was kept"
            prefs._log("refused", "overseer", None, text=_clip(a.group(2), MAX_TEXT), quote=_clip(quote, MAX_QUOTE),
                       reason=why, overseer=(scope or {}).get("reason"))
        elif op == "add" and (a := _ADD.match(rest)):
            item, why = prefs.add(a.group(2), a.group(1), quote)
        elif op == "change" and (c := _CHANGE.match(rest)):
            item, why = prefs.change(int(c.group(1)), c.group(2), quote)
        elif op == "drop" and (d := _DROP.match(rest)):
            item = prefs.remove(int(d.group(1)), "aether", quote)
            why = "" if item else "no such preference"
        else:
            item, why = None, "could not read the mark"
        done.append({"op": op, "ok": item is not None, "id": item["id"] if item else None,
                     "text": item["text"] if item else None, "reason": why or None})
        if op == "add" and item is None and unjudged and (na := _ADD.match(rest)):
            done[-1]["not_kept"] = _clip(na.group(2), MAX_TEXT)
        if scope is not None:
            done[-1]["overseer"] = scope
    if any("not_kept" in d for d in done) and KEEP_CLAIM.search(clean):
        # Her reply says she will keep it, and it was not kept (review R19).
        clean = clean.rstrip() + " I couldn't save that for later just now, so tell me again if I slip."
    return clean, done


def badge(changes: List[Dict[str, Any]]) -> str:
    """One line for the chat when she changed the list."""
    words = {"add": "Kept", "change": "Changed", "drop": "Let go of"}
    done = [f'{words[c["op"]]} "{c["text"]}"' for c in changes if c["ok"]]
    done += [f'Could not keep "{c["not_kept"]}"' for c in changes if c.get("not_kept")]
    return ("📝 " + "; ".join(done)) if done else ""
