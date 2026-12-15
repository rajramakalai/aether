"""
Searches the YTDigest video summaries she reads every day, so a conversation turn can answer from them.
Read-only. Returns only what is really in the database, including when nothing matched.
"""
import re
import sqlite3
from typing import Any, Dict, List

from explorer.config import DEFAULT

ASKED = re.compile(r"\b(yt\s*-?\s*digest|youtube|videos?)\b", re.I)
_STOP = set("""a an the and or but of for to in on at by with from about into over than that this these those what which who
whom whose how why when where is are was were be been being do does did have has had can could would should will shall may
might must some any all good best great new recent recently latest released release past last days day week weeks month months
year me my you your i we our us it its there their them they he she his her please tell show find give list ytdigest youtube
video videos run running""".split())


def asked(transcript: str) -> bool:
    return bool(ASKED.search(transcript or ""))


def _days(transcript: str) -> int:
    t = transcript.lower()
    m = re.search(r"\b(?:past|last)\s+(\d{1,3})\s+days?\b", t)
    if m:
        return max(1, min(int(m.group(1)), 365))
    if re.search(r"\b(?:past|last|this)\s+week\b", t):
        return 7
    if re.search(r"\btoday\b", t):
        return 1
    return 30


def _stem(w: str) -> str:
    for suf in ("ing", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[: -len(suf)]
    return w


def _terms(transcript: str) -> List[str]:
    words = re.findall(r"[a-z0-9][a-z0-9\-\.]+", transcript.lower())
    return list(dict.fromkeys(_stem(w) for w in words if len(w) >= 3 and w not in _STOP))


def _summary(text: str, limit: int = 500) -> str:
    text = text or ""
    if "Executive Summary" in text:
        text = text.split("Executive Summary", 1)[1].lstrip(":\n*# ")
    text = re.sub(r"\s+", " ", text).strip()
    return text[:limit] + ("…" if len(text) > limit else "")


def search(transcript: str, db_path: str = DEFAULT.ytdigest_db, top: int = 8) -> Dict[str, Any]:
    days, terms = _days(transcript), _terms(transcript)
    base = {"source": "YTDigest video summaries (read just now)", "window_days": days, "search_terms": terms}
    try:
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as c:
            rows = c.execute("SELECT v.title, v.author, v.link, s.summary_text, s.created_at FROM videos v "
                             "JOIN video_summaries s ON v.id = s.video_id "
                             "WHERE s.created_at >= datetime('now', ?) ORDER BY s.id DESC", (f"-{days} days",)).fetchall()
    except Exception as exc:
        return {**base, "error": f"could not read YTDigest: {exc}", "matches": []}
    scored = []
    for title, author, link, summary, created in rows:
        tl, sl = (title or "").lower(), (summary or "").lower()
        score = sum(2 * (t in tl) + (t in sl) for t in terms)
        hits = sum(1 for t in terms if t in tl or t in sl)
        if hits >= min(2, len(terms)) and score:
            scored.append((score, title, author, link, summary, created))
    scored.sort(key=lambda r: (r[0], r[5] or ""), reverse=True)
    matches = [{"title": t, "channel": a, "link": l, "summarised_at": (cr or "")[:10], "summary": _summary(s)}
               for _, t, a, l, s, cr in scored[:top]]
    return {**base, "videos_in_window": len(rows), "matches": matches,
            "note": "These are the only videos that matched. Answer only from them; if none fit the question, say so."}
