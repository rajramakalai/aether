"""
Pointing: Master shows her his screen or what his camera sees, asks about it, and she answers pointing at what she
means. Her page puts a numbered marker on the picture at each place, lit as her voice reaches it.

One frame goes, with his question, to a model that can see (the "point" route in llm_routes.json): that is LLM
inference, the one thing allowed to leave his machines. Only models measured to point where things are belong on
that route (2026-12-07: Gemini 3 Flash Preview was within 2.3% of the picture on a test card; Pixtral was off by up
to 12.5%, so it is not on it). Without a "point" route she says she cannot look, rather than ask a model that
cannot see.
"""
import re
from typing import Any, Dict, List, Optional, Tuple

from core.llm_routes import get_routes
from core.omniroute_client import call_llm_gateway
from core import what_master_heard

ROLE = "point"
MAX_IMAGE = 6_000_000            # characters of the data URL (a 1600 px JPEG is well under 1 MB)
IMAGE = re.compile(r"data:image/(?:jpeg|png|webp);base64,[A-Za-z0-9+/=]+")
POINT = re.compile(r"\s*\[POINT:\s*(\d{1,4})\s*,\s*(\d{1,4})\s*(?::\s*([^\]\n]{0,80}))?\]", re.I)
MAX_POINTS = 8

RULES = """Master is showing you a picture: his screen, or what his camera sees. Answer his question about it, in your own voice, briefly — this is spoken.
When you mention something you can see in the picture, put [POINT:x,y:label] right after it: x and y are the centre of that thing in thousandths of the picture's width and height, counted from its top-left corner (0 to 1000), and the label is two or three words. Point only at what is really in the picture, at most a few things, and only where it helps him find it.
If you cannot make something out, say so; never guess at text you cannot read or at what is outside the picture."""


def _system() -> str:
    from core.s2_atlas import HONESTY          # the same honesty rule as her every reply
    return ("You are Aether, Master's companion: calm, warm and curious. Address him as \"Master\". "
            "Speak plainly in short sentences, for the ear.\n\n" + HONESTY + "\n\n" + RULES)


def take_points(text: str) -> Tuple[str, List[Dict[str, Any]]]:
    """Her answer without the marks, and each place she pointed at: x and y (0..1 of the picture), its label, and
    share: how far into what she says it comes (0..1), so the page can show it as her voice gets there."""
    points, parts, last = [], [], 0
    for m in POINT.finditer(text or ""):
        parts.append(text[last:m.start()])
        last = m.end()
        x, y = int(m.group(1)), int(m.group(2))
        if x > 1000 or y > 1000 or len(points) >= MAX_POINTS:
            continue
        points.append({"x": x / 1000, "y": y / 1000, "label": (m.group(3) or "").strip(), "at": len("".join(parts))})
    parts.append((text or "")[last:])
    said = "".join(parts)
    for p in points:
        p["share"] = round(p.pop("at") / max(len(said), 1), 3)
    said = re.sub(r"[ \t]+([,.!?;:])", r"\1", said)
    return re.sub(r"[ \t]{2,}", " ", said).strip(), points


def route_is_set() -> bool:
    return isinstance((get_routes()._load().get("routes") or {}).get(ROLE), list)


def ask(question: str, image: str, history: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Her answer about the picture. Raises ValueError for a request that is not a question with one picture."""
    question = (question or "").strip()
    if not question:
        raise ValueError("no question")
    if not image or len(image) > MAX_IMAGE or not IMAGE.fullmatch(image):
        raise ValueError("the picture must be one JPEG, PNG or WebP data URL under 6 MB")
    if not route_is_set():
        return {"ok": False, "answer": "I can't look at it, Master: no model that can see is set up for me.",
                "points": [], "model": None}
    messages = [{"role": "system", "content": _system()}]
    for turn in (history or [])[-8:]:
        role = "assistant" if turn.get("role") in ("assistant", "agent", "aether") else "user"
        text = what_master_heard.turn_text(turn)
        if text:
            messages.append({"role": role, "content": text})
    messages.append({"role": "user", "content": [{"type": "text", "text": question},
                                                 {"type": "image_url", "image_url": {"url": image}}]})
    res = call_llm_gateway(messages, temperature=0.3, max_tokens=700, timeout=30.0, role=ROLE)
    if not res.get("success"):
        return {"ok": False, "answer": "I can't look at it right now, Master. None of the models that can see answered.",
                "points": [], "model": None}
    answer, points = take_points(res["content"])
    return {"ok": True, "answer": answer, "points": points, "model": res["model"]}
