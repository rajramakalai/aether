"""
What Master heard (design doc 07): when her voice is cut off, she knows what got through and what didn't.

The browser measures how far her voice had played when it stopped (static/js/tts_player.js), splits her reply at
the last whole sentence that played, and works out what cut her off: Master's words, his push-to-talk, a noise that
no words followed, or the audio breaking off. It keeps that on her turn in the conversation window it sends with
every reply ({"role": "assistant", "content": <wanted>, "cut": {...}}). This module reads it back:

- turn_text: what she actually said, which is what the conversation shows as her turn.
- render: the cut-off turns, in her prompt, worded as felt. Her next reply decides whether to come back to it.
- noise_in_a_row: how many times noise has cut her off with nothing from Master in between.

Played is not the same as heard: she only knows what reached the speaker, and the prompt says so.
"""
import time
from typing import Any, Dict, List, Optional
from xml.sax.saxutils import escape

from config import WHAT_MASTER_HEARD

MAX_CHARS = 600            # one side of a cut, as shown to her

# What cut her off, as she reads it.
CAUSES = {
    "speech": "Master's speech",
    "pressed": "Master pressing to talk",
    "pressed_silent": "Master pressing to talk, no words followed",
    "noise": "noise, no words followed",
    "broke_off": "your voice broke off, the audio stopped",
}
NOISY = {"noise", "broke_off"}      # not Master: she may carry on by herself

# The "Master said" of a reply she gives by herself after noise cut her off.
CARRY_ON_PERCEPT = "(No words from Master. Something cut your voice off, probably noise, and nothing followed.)"
SILENT = "(silent)"


def _clip(text: Any) -> str:
    text = str(text or "").strip()
    return text if len(text) <= MAX_CHARS else text[:MAX_CHARS].rstrip() + "…"


def cut_of(turn: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The cut on one of her turns, if it has a usable one."""
    if not WHAT_MASTER_HEARD or turn.get("role") not in ("assistant", "agent", "aether"):
        return None
    cut = turn.get("cut")
    if not isinstance(cut, dict) or cut.get("cause") not in CAUSES:
        return None
    return cut


def turn_text(turn: Dict[str, Any]) -> str:
    """Her turn as Master could have heard it: the part that played, when that is known."""
    content = str(turn.get("content", "")).strip()
    cut = cut_of(turn)
    if cut is None or cut.get("precision") == "unknown":
        return content
    said = str(cut.get("said") or "").strip()
    return said if said else "(cut off before any words got out)"


def noise_in_a_row(history: Optional[List[Dict[str, Any]]]) -> int:
    """Her latest turns that noise cut off, back to the last time Master spoke or she got through."""
    count = 0
    for turn in reversed(history or []):
        if turn.get("role") not in ("assistant", "agent", "aether"):
            break
        cut = cut_of(turn)
        if cut is None or cut["cause"] not in NOISY:
            break
        count += 1
    return count


def _said_line(cut: Dict[str, Any]) -> str:
    precision = cut.get("precision")
    if precision == "none_played":
        return "You actually said: nothing. You were cut off before your voice started."
    if precision == "unknown":
        played = cut.get("played_s")
        about = f" About {float(played):g} seconds of it played." if isinstance(played, (int, float)) else ""
        return f"You actually said: you don't know how much.{about}"
    return f'You actually said: "{escape(_clip(cut.get("said")))}"'


def _one(master: str, wanted: str, cut: Dict[str, Any]) -> str:
    master_line = f'Master: "{escape(_clip(master))}"' if master else "Master: (nothing, you were going on by yourself)"
    return "\n".join([
        master_line,
        f'You wanted to say: "{escape(_clip(wanted))}"',
        _said_line(cut),
        f"Interrupted by: {CAUSES[cut['cause']]}",
    ])


def render(history: Optional[List[Dict[str, Any]]], after_noise: bool = False) -> str:
    """The cut-off turns still in the conversation window, as a block for her prompt. Empty when there are none."""
    if not WHAT_MASTER_HEARD:
        return ""
    turns = (history or [])[-10:]
    blocks, last_master = [], ""
    for turn in turns:
        if turn.get("role") not in ("assistant", "agent", "aether"):
            last_master = str(turn.get("content", "")).strip()
            continue
        cut = cut_of(turn)
        if cut is not None:
            master = cut.get("master") if "master" in cut else last_master
            blocks.append(_one(str(master or ""), turn.get("content", ""), cut))
        last_master = ""        # what Master said before her earlier turn is not what this one answered
    if not blocks:
        return ""

    lines = ["<what_master_heard>",
             "Your voice was cut off, so Master didn't hear all of what you meant to say. "
             "You only know how far your voice had played, not what he actually took in.", ""]
    lines.append("\n\n".join(blocks))
    lines.append("")
    lines.append("If what he missed matters, come back to it in your own words, like \"as I was saying…\" or "
                 "\"I want you to know this…\", now or when it fits, as often as it still matters. "
                 "If it doesn't matter, let it go. If Master spoke over you, answer him first. "
                 "If he tells you he already knows, take his word and drop it. "
                 "If he seems to have misunderstood you because of the part he missed, put that right. "
                 "The conversation shows whether you already came back to an older one.")
    noise = noise_in_a_row(history)
    if noise >= 2:
        lines.append(f"Noise has cut you off {noise} times in a row now. Saying it again may just be cut off again; "
                     "you could tell him so, and that your full words are written in the chat.")
    if after_noise:
        lines.append(f"Nothing came from Master after the last cut. If it's better to stay quiet now, reply with "
                     f"only: {SILENT}")
    lines.append("</what_master_heard>")
    return "\n".join(lines)


def is_silent(answer: str) -> bool:
    return answer.strip().strip(".").lower() in (SILENT, "silent")


def record_text(cut: Dict[str, Any]) -> str:
    """The cut as kept in her trace, in the doc 07 format."""
    master = str(cut.get("master") or "").strip()
    precision = cut.get("precision")
    if precision == "none_played":
        said = "Aether actually said: nothing (cut off before her voice started)"
    elif precision == "unknown":
        said = f"Aether actually said: unknown ({cut.get('played_s')} s played, length of the audio unknown)"
    else:
        said = f'Aether actually said: "{_clip(cut.get("said"))}"'
    return "\n".join([
        f'Master: "{_clip(master)}"' if master else "Master: (nothing, she was going on by herself)",
        f'Aether wanted to say: "{_clip(cut.get("wanted"))}"',
        said,
        f"Interrupted by: {CAUSES.get(cut.get('cause'), 'unknown')}".replace("your voice", "her voice"),
    ])


def felt_note(cut: Dict[str, Any]) -> str:
    """One line for her experience stream: what she noticed when her voice stopped."""
    cause = CAUSES.get(cut.get("cause"), "something")
    unsaid = _clip(cut.get("unsaid"))
    if cut.get("precision") == "unknown":
        return f"Your voice was cut off by {cause}. You don't know how much of it Master heard."
    if not unsaid:
        return f"Your voice was cut off by {cause}, right at the end."
    return f'Your voice was cut off by {cause}. Master didn\'t hear: "{unsaid}"'


def record(cut: Dict[str, Any]) -> Dict[str, Any]:
    """Keeps one cut: a SPEECH_CUT trace under the reply it cut, and a line in her experience stream."""
    if not WHAT_MASTER_HEARD or cut.get("cause") not in CAUSES:
        return {"enabled": WHAT_MASTER_HEARD, "recorded": False, "carry_on": False}
    text = record_text(cut)
    trace_id = None
    try:
        from core.thought_trace_store import get_thought_trace_store
        trace_id = get_thought_trace_store().record_trace(
            category="SPEECH_CUT", thought=text, model="browser playback", turn_type="CONVERSATION_TURN",
            parent_trace_id=cut.get("trace_id") or None,
            telemetry_snapshot={"cut": {k: cut.get(k) for k in
                                        ("cause", "precision", "played_s", "total_s", "said", "unsaid", "wanted", "master")},
                                "at": time.time()})
    except Exception as e:
        print(f"What Master heard: trace not kept: {type(e).__name__}: {e}", flush=True)
    try:
        from mind import service as mind_service
        if mind_service.enabled():
            from mind.events import EventType, Origin
            mind_service.get_mind().note(EventType.PERCEPT, Origin.SENSOR, felt_note(cut), ref=trace_id)
    except Exception as e:
        print(f"What Master heard: not noted in her stream: {type(e).__name__}: {e}", flush=True)
    note_id = _hold_unsaid(cut)
    return {"enabled": True, "recorded": True, "trace_id": trace_id, "carry_on": cut.get("cause") in NOISY,
            "note_id": note_id}


def _hold_unsaid(cut: Dict[str, Any]) -> Optional[int]:
    """Doc 05: what Master didn't hear waits as a note, so it isn't lost when he leaves before she gets back to it.
    Short cut-offs and unknown ones are not kept; the notebook keeps at most a few and lets stale ones go."""
    unsaid = str(cut.get("unsaid") or "").strip()
    if cut.get("precision") in ("unknown", "none_played") and not unsaid:
        return None
    try:
        from mind import notes as notes_mod
        if len(unsaid) < notes_mod.UNSAID_MIN_CHARS or not notes_mod.notes_on():
            return None
        from mind import service as mind_service
        if not mind_service.enabled():
            return None
        book = mind_service.get_mind().notes
        if book is None:
            return None
        note, why = book.add("unsaid", unsaid, by="what master heard", quote=str(cut.get("master") or ""),
                             why=f"cut off by {CAUSES.get(cut.get('cause'), 'something')}")
        return note["note_id"] if note and not why else None
    except Exception as e:
        print(f"What Master heard: the unsaid part was not written down: {type(e).__name__}: {e}", flush=True)
        return None
