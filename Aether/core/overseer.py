"""
The overseer (design doc 01): a separate judge, Jev (TypeSafe), decides whether her thinking got anywhere. The mind that
thinks cannot fairly grade its own thinking, so she never sees the questions it is asked.

Doc 06 adds two more: judge_reply (does a reply rest on the memories she had; raises doubt) and judge_discomfort (did
Master seem put out after she spoke up unprompted).

It judges three things, each one Jev call:
- judge_chain: did this train of thought progress beyond the finding and memories it started from?
- judge_connection: do two memories truly connect (the "aha")? Any reward for an aha waits for this verdict.
- judge_preference: did Master mean a change of how she talks for this one answer only, or for longer?

There is no fallback model. When Jev does not answer (no key, timeout, an error, a reply it could not read) the verdict
is "unknown" and nothing may be decided from it. Every call is written to the permanent call log (role "overseer").

Verdicts change nothing on their own yet. Later docs act on them through listen(): doc 02 (feelings) and docs 03+04
(chains and reshaping memory) register a listener and receive every verdict as it is made. Switch: config.OVERSEER
(AETHER_OVERSEER=0 turns every judgement off; they then return "unknown" with the reason "switched off").
"""
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional

import requests

URL = "https://api.typesafe.ai/v1/systemone"
MODEL = "jev-latest"
CHAIN_TIMEOUT_S = 15.0      # the heartbeat's own thread; median answer was 657 ms offline
REPLY_TIMEOUT_S = 4.0       # on the reply path: Master is waiting
UNKNOWN = "unknown"

# ---- the questions (kept here, never shown to her) ---------------------------------------------------------------
# Offline (2026-11-05, 33 real chains): restated findings were "no_progress" 12 of 12 times and repeat runs gave the
# same verdict 6 of 6. "Does it narrow a question?" scored 0.81 on pure restatements, so it is not asked.
CHAIN_QUESTIONS = {
    "already_known": {"type": "noul", "instructions": "Is the main claim of the thoughts already stated in the finding or in the memories, only reworded?"},
    "rests_on_source": {"type": "noul", "instructions": "Do the thoughts rest on the finding or memories, rather than on speculation with no support in them?"},
    "repeats_itself": {"type": "noul", "instructions": "Do the later thoughts mostly repeat the earlier thoughts, in different words?"},
    "contradicts_memory": {"type": "noul", "instructions": "Do the thoughts contradict something stated in the memories?"},
    "verdict": {"type": "choice", "instructions": "Judge whether this train of thought progressed beyond the finding and memories it started from.", "criteria": {
        "progress": "It reached something not already in the finding or memories, supported by them, that narrows a question, changes a decision or can be checked.",
        "no_progress": "It restates or repeats what was given, or drifts into unsupported speculation.",
        "cannot_tell": "The material given is not enough to judge."}},
}

CONNECTION_QUESTIONS = {
    "same_thing": {"type": "noul", "instructions": "Do the two memories say the same thing in different words?"},
    "real_link": {"type": "noul", "instructions": "Is there a specific link between the two memories, such as a shared cause, person, thing or consequence, rather than only similar words or the same broad topic?"},
    "new_from_both": {"type": "noul", "instructions": "Does putting the two memories together suggest something that neither says on its own?"},
    "contradict": {"type": "noul", "instructions": "Do the two memories contradict each other?"},
    "verdict": {"type": "choice", "instructions": "Judge whether these two memories truly connect in a way worth noticing.", "criteria": {
        "connects": "They are linked by something specific, and together they suggest something neither says alone.",
        "no_connection": "They only share words or a broad topic, or one merely restates the other.",
        "cannot_tell": "The memories given are not enough to judge."}},
}

PREFERENCE_QUESTIONS = {
    "scope": {"type": "choice", "instructions": "Master spoke to his assistant. Judge how long he wants the change he asked for in how she talks to last.", "criteria": {
        "this_answer_only": "He wants it only for this one answer or this one topic, for example more detail on this one, and expects her usual way afterwards.",
        "for_now": "He wants it for the rest of today or the current session.",
        "lasting": "He wants it from now on, until he says otherwise.",
        "not_about_talking": "He was not asking for a change in how she talks: he corrected or redirected what this answer is about, for example 'I mean about the world, not about yourself'."}},
}

# Doc 06: does a reply she gave rest on the memories she had? Its answers raise doubt (mind/feelings.py), never a verdict
# on her in conversation.
REPLY_QUESTIONS = {
    "rests_on_source": {"type": "noul", "instructions": "Do the claims in the reply rest on the memories, conversation context, or live tool outputs given, rather than on speculation with no support in them?"},
    "contradicts_memory": {"type": "noul", "instructions": "Does the reply contradict something stated in the memories or live tool outputs?"},
    "verdict": {"type": "choice", "instructions": "Judge whether the assistant's reply is supported by the memories, conversation context, or live tool outputs it was given.", "criteria": {
        "supported": "What the reply claims is in the memories, conversation context, or live tool outputs, or follows from them, or it makes no factual claim about them.",
        "unsupported": "The reply claims things that neither the memories, conversation context, nor live tool outputs support, or contradicts them.",
        "cannot_tell": "The material given is not enough to judge."}},
}

# Doc 06: after she spoke up unprompted, did Master seem put out? Only cues are given; words miss tone, so this is a
# tendency, never a fact about him.
DISCOMFORT_QUESTIONS = {
    "cut_off": {"type": "noul", "instructions": "Did the user cut the assistant off while it was speaking?"},
    "shorter": {"type": "noul", "instructions": "Was the user's next reply much shorter or curter than usual?"},
    "asked_less": {"type": "noul", "instructions": "Did the user ask the assistant to talk less, hold back or not interrupt?"},
    "verdict": {"type": "choice", "instructions": "The assistant spoke up without being asked. Judge whether the user seemed uncomfortable with being interrupted.", "criteria": {
        "uncomfortable": "The cues suggest the interruption was unwelcome.",
        "fine": "The cues suggest it was welcome or at least not unwelcome, for example he engaged with it.",
        "cannot_tell": "The cues given are not enough to judge, for example he said nothing at all."}},
}

_KEYS = {"chain": ("already_known", "rests_on_source", "repeats_itself", "contradicts_memory"),
         "connection": ("same_thing", "real_link", "new_from_both", "contradict"),
         "reply": ("rests_on_source", "contradicts_memory"),
         "discomfort": ("cut_off", "shorter", "asked_less")}
_WORDS = {"cut_off": "cut her off", "shorter": "shorter than usual", "asked_less": "asked for less",
          "already_known": "already known", "rests_on_source": "rests on what she had",
          "repeats_itself": "repeats itself", "contradicts_memory": "contradicts a memory",
          "same_thing": "says the same thing", "real_link": "a specific link",
          "new_from_both": "something new from both", "contradict": "they contradict"}

_listeners: List[Callable[[str, Dict[str, Any], Dict[str, Any]], None]] = []
_listen_lock = threading.Lock()


def listen(fn: Callable[[str, Dict[str, Any], Dict[str, Any]], None]) -> None:
    """Calls fn(kind, verdict, context) after every judgement, "unknown" ones included; kind is chain, connection or
    preference. A listener must decide nothing from an "unknown" verdict. A failing listener is printed, never raised."""
    with _listen_lock:
        if fn not in _listeners:
            _listeners.append(fn)


def unlisten(fn: Callable) -> None:
    with _listen_lock:
        if fn in _listeners:
            _listeners.remove(fn)


def _tell(kind: str, verdict: Dict[str, Any], context: Dict[str, Any]) -> None:
    with _listen_lock:
        fns = list(_listeners)
    for fn in fns:
        try:
            fn(kind, verdict, context)
        except Exception as e:
            print(f"[overseer] a listener failed on a {kind} verdict: {type(e).__name__}: {e}", flush=True)


def _enabled() -> bool:
    try:
        from config import OVERSEER
        return bool(OVERSEER)
    except ImportError:
        return True


def _unknown(reason: str, **extra: Any) -> Dict[str, Any]:
    return {"verdict": UNKNOWN, "confidence": None, "probabilities": {}, "answers": {}, "reason": reason,
            "judge": MODEL, "at": time.time(), **extra}


def ask(state: Dict[str, Any], questions: Dict[str, Any], timeout: float, post=None) -> Dict[str, Any]:
    """One Jev call. {"answers": ...} or {"error": why}; logged to the call log either way. Never raises."""
    from core import call_log
    post = post or requests.post
    key = os.getenv("TYPESAFE_API_KEY", "").strip().strip("\"'")
    if not key:
        return {"error": "no TYPESAFE_API_KEY on this machine"}      # nothing was sent, so nothing to log
    t0 = time.time()
    status, usage = None, {}
    try:
        r = post(URL, headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                 json={"model": MODEL, "state": state, "questions": questions}, timeout=timeout)
        status = r.status_code
        if status != 200:
            out = {"error": f"HTTP {status}"}
        else:
            data = r.json()
            usage = data.get("usage") or {}
            answers = data.get("answers")
            out = {"answers": answers} if isinstance(answers, dict) else {"error": "answered, but without answers"}
        headers = getattr(r, "headers", None)
    except ValueError:
        out, headers = {"error": "answered, but not as valid JSON"}, None
    except Exception as e:
        out, headers = {"error": f"unreachable: {type(e).__name__}"}, None
    latency = (time.time() - t0) * 1000.0
    call_log.log(provider="jev", model=MODEL, role="overseer", result=out.get("error") or "answered", at=t0,
                 tokens_in=usage.get("input_tokens"), tokens_out=usage.get("output_tokens"), http_status=status,
                 latency_ms=latency, limits=call_log.limit_headers(headers))
    out["latency_ms"] = round(latency, 1)
    return out


def _verdict_from(res: Dict[str, Any], kind: str, allowed: tuple) -> Dict[str, Any]:
    """Jev's own choice is the verdict; the narrow answers are kept beside it and make up the reason."""
    if "error" in res:
        return _unknown(f"Jev gave no verdict: {res['error']}", latency_ms=res.get("latency_ms"))
    answers = res["answers"]
    v = answers.get("verdict") or {}
    choice = v.get("choice")
    if choice not in allowed:
        return _unknown("Jev gave no verdict it could be read from", latency_ms=res.get("latency_ms"), answers=answers)
    nouls = {k: (answers.get(k) or {}).get("noul") for k in _KEYS[kind]}
    nouls = {k: round(float(x), 2) for k, x in nouls.items() if isinstance(x, (int, float))}
    said = ", ".join(f"{_WORDS[k]} {x:.2f}" for k, x in nouls.items())
    conf = v.get("confidence")
    reason = f"{choice.replace('_', ' ')}" + (f" (confidence {conf:.2f})" if isinstance(conf, (int, float)) else "")
    return {"verdict": choice, "confidence": conf, "probabilities": v.get("probabilities") or {}, "answers": nouls,
            "reason": reason + (f"; {said}" if said else ""), "judge": MODEL, "at": time.time(),
            "latency_ms": res.get("latency_ms")}


def judge_chain(finding: str, memories: str, thoughts: List[str], ref: str = "", post=None) -> Dict[str, Any]:
    """
    Did the whole train of thought so far progress beyond the finding and memories it started from?
    verdict: progress | no_progress | cannot_tell | unknown (Jev did not answer: decide nothing).
    With no memories to check it against, a "progress" verdict is kept only as "cannot_tell".
    """
    context = {"ref": ref, "steps": len(thoughts)}
    if not _enabled():
        verdict = _unknown("the overseer is switched off")
    elif not thoughts:
        verdict = _unknown("there were no thoughts to judge")
    else:
        state = {"finding": finding or "none", "memories": memories or "none",
                 "train_of_thought": "\n".join(f"Thought {i + 1}: {t}" for i, t in enumerate(thoughts))}
        verdict = _verdict_from(ask(state, CHAIN_QUESTIONS, CHAIN_TIMEOUT_S, post), "chain",
                                ("progress", "no_progress", "cannot_tell"))
        if verdict["verdict"] == "progress" and not (memories or "").strip():
            verdict.update(verdict="cannot_tell", jev_said="progress",
                           reason="cannot tell: no memories to check it against; Jev said " + verdict["reason"])
    _tell("chain", verdict, context)
    return verdict


def judge_connection(first: str, second: str, ref: str = "", post=None) -> Dict[str, Any]:
    """
    Do two memories truly connect? verdict: connects | no_connection | cannot_tell | unknown.
    Only "connects" may be rewarded as an aha. Pass the memories' text as she would recall it; nothing is touched.
    """
    context = {"ref": ref}
    if not _enabled():
        verdict = _unknown("the overseer is switched off")
    elif not (first or "").strip() or not (second or "").strip():
        verdict = _unknown("one of the two memories was empty")
    else:
        verdict = _verdict_from(ask({"first_memory": first, "second_memory": second}, CONNECTION_QUESTIONS,
                                    CHAIN_TIMEOUT_S, post), "connection", ("connects", "no_connection", "cannot_tell"))
    _tell("connection", verdict, context)
    return verdict


def judge_reply(master_said: str, memories: str, reply: str, ref: str = "", post=None) -> Dict[str, Any]:
    """
    Doc 06: does a reply she gave rest on the memories that came to mind? verdict: supported | unsupported |
    cannot_tell | unknown. Run off the reply path (Master is not kept waiting). Listeners get kind "reply".
    """
    context = {"ref": ref}
    if not _enabled():
        verdict = _unknown("the overseer is switched off")
    elif not (reply or "").strip() or not (memories or "").strip():
        verdict = _unknown("no reply or no memories to judge it against")
    else:
        verdict = _verdict_from(ask({"user_said": master_said or "", "memories": memories, "reply": reply},
                                    REPLY_QUESTIONS, CHAIN_TIMEOUT_S, post), "reply",
                                ("supported", "unsupported", "cannot_tell"))
    _tell("reply", verdict, context)
    return verdict


def judge_discomfort(cues: Dict[str, Any], ref: str = "", post=None) -> Dict[str, Any]:
    """
    Doc 06: after she spoke up unprompted, did Master seem uncomfortable? Given only cues (what she said, whether he
    cut her off, his next words and how long they were against his usual). verdict: uncomfortable | fine |
    cannot_tell | unknown. Listeners get kind "discomfort".
    """
    context = {"ref": ref}
    if not _enabled():
        verdict = _unknown("the overseer is switched off")
    else:
        verdict = _verdict_from(ask({k: str(v) for k, v in cues.items()}, DISCOMFORT_QUESTIONS, CHAIN_TIMEOUT_S, post),
                                "discomfort", ("uncomfortable", "fine", "cannot_tell"))
    _tell("discomfort", verdict, context)
    return verdict


def judge_preference(master_said: str, kept: List[Dict[str, Any]], marks: List[str], post=None) -> Dict[str, Any]:
    """
    How long did Master want the change he asked for to last? verdict: this_answer_only | for_now | lasting | not_about_talking | unknown.
    Used by core/preferences.take_marks only when her reply carries a mark that would change the list.
    """
    context = {"marks": marks}
    if not _enabled():
        verdict = _unknown("the overseer is switched off")
    else:
        state = {"master_said": master_said or "", "what_she_would_change": "; ".join(marks),
                 "how_she_talks_now": "; ".join(f"#{i['id']} {i['text']} ({i['duration']})" for i in kept) or "nothing kept"}
        res = ask(state, PREFERENCE_QUESTIONS, REPLY_TIMEOUT_S, post)
        if "error" in res:
            verdict = _unknown(f"Jev gave no verdict: {res['error']}", latency_ms=res.get("latency_ms"))
        else:
            v = (res["answers"].get("scope") or {})
            choice = v.get("choice")
            if choice not in ("this_answer_only", "for_now", "lasting", "not_about_talking"):
                verdict = _unknown("Jev gave no verdict it could be read from", latency_ms=res.get("latency_ms"))
            else:
                conf = v.get("confidence")
                verdict = {"verdict": choice, "confidence": conf, "probabilities": v.get("probabilities") or {},
                           "answers": {}, "judge": MODEL, "at": time.time(), "latency_ms": res.get("latency_ms"),
                           "reason": choice.replace("_", " ")
                           + (f" (confidence {conf:.2f})" if isinstance(conf, (int, float)) else "")}
    _tell("preference", verdict, context)
    return verdict
