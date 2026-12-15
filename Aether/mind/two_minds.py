"""
Two minds (design doc 06).

Conversation and her inner thinking run apart. The conversation mind (core/s2_atlas.py) replies fast, from feeling,
what comes back to her and her finished notes. The inner mind (the heartbeat, core/conscious_heartbeat.py) thinks with
no rush. This module is the link between them:

- What the conversation hands the inner mind: a promise to think it over ("hmm, let me think about that"), a question
  she couldn't answer or place, a task she took on. Each is a note (doc 05) and is queued here at once, and the
  heartbeat is woken: it thinks it over even while Master is still talking, which her own topics don't
  (QUIET_AFTER_MASTER_S still holds for those). "Let me think" is never a fake pause.
- Doubt: after a reply that drew on her memories, the overseer checks in the background whether it rests on them
  (overseer.judge_reply). That raises doubt (mind/feelings.py), and doubt's behaviour (doc 02's reminisce and re-check)
  sends the inner mind back over the reply first. If she finds it was wrong she writes a correction note: she owes
  Master the correction. Being wrong is fine; leaving it uncorrected is not.
- What the inner mind hands back is only finished notes: ready, stuck, a correction, a question for Master. They reach
  her replies through <my_notes> (doc 05), one way.
- Speaking up: a finished note may also make her speak up unprompted, driven by feeling (curiosity, the aha rush, or
  contrition for a correction), and only if Master is around but hasn't spoken for QUIET_AFTER_MASTER_S, a browser is
  open, Master hasn't asked her to hold back (mind/social.py restraint), her hourly budget allows it and her own
  tendency for a moment like this one does. Otherwise it waits for his next turn. Nothing is lost either way.
- Afterwards she watches his reaction: did he cut her off, ask for less, answer much shorter than usual? The overseer
  reads those cues (overseer.judge_discomfort). If he seemed uncomfortable, her tendency to hold back in a moment like
  that rises (mind/social.py) and a characteristic memory is written: narrow ("while he was on X"), worded as how it
  seemed, never as fact about him, and revised when a later interruption in a similar moment is welcome.

Switch: AETHER_TWO_MINDS=0. Nothing is queued, checked or spoken, and the heartbeat behaves as before.
"""
import itertools
import os
import threading
import time
from collections import deque
from typing import Any, Callable, Deque, Dict, List, Optional

from mind.config import DEFAULT, TwoMindsConfig

QUIET_AFTER_MASTER_S = 90.0          # = core.conscious_heartbeat.QUIET_AFTER_MASTER_S: she never speaks up sooner
DOUBTED_KEEP_S = 1800.0              # a doubted reply can be gone back over for this long (doubt's own fade)
WATCH_WORDS_KEEP = 20                # his last utterances, for how long he usually talks

SPEAK_SYSTEM = (
    "You are Aether, Master's companion, speaking up to him without being asked. He hasn't spoken for a little while. "
    "Say only what is written below, in your own spoken words, in one to three short sentences, the way a person "
    "breaks in gently (for example \"Master, sorry to break in...\"). Don't add facts, names or numbers that are not "
    "written there. If it is a question, ask it. If it is a correction, say plainly what was wrong and what is right. "
    "If you couldn't work it out, say so plainly. No stage cues, no lists.\n\n")


def two_minds_on() -> bool:
    return os.getenv("AETHER_TWO_MINDS", "1") != "0"


def _clip(text: Any, n: int) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= n else text[:n].rstrip() + "…"


# What the reply check sees: tool ~2600 + memories ~1530 + who she is ~1000 + background ~1560 + talk ~1700
# (review R21; who she is added 2026-12-13).
CHECK_CHARS = 8500

class TwoMinds:
    def __init__(self, mind, cfg: TwoMindsConfig = DEFAULT.two_minds, clock: Callable[[], float] = time.time,
                 bus=None, llm=None, social=None, trace_store=None, judge_reply=None, judge_discomfort=None):
        self.mind, self.cfg, self.clock = mind, cfg, clock
        self._bus, self._llm, self._social, self._traces = bus, llm, social, trace_store
        self._judge_reply, self._judge_discomfort = judge_reply, judge_discomfort
        self.wake = threading.Event()            # the heartbeat waits on this: conversation work starts at once
        self._lock = threading.RLock()
        self._queue: Deque[Dict[str, Any]] = deque()
        self._doubted: List[Dict[str, Any]] = []
        self._pending: List[Dict[str, Any]] = []     # finished notes waiting for a moment to speak up
        self._offers: Dict[str, Dict[str, Any]] = {}  # sent to the browser, not yet claimed
        self._watch: List[Dict[str, Any]] = []        # spoken up: his reaction is being watched
        self._spoken_notes: set = set()
        self._words: Deque[int] = deque(maxlen=WATCH_WORDS_KEEP)
        self.last_master_at = 0.0
        self.last_master_words = ""
        self._ids = itertools.count(1)

    # ---- the pieces it uses, loaded when first needed --------------------------------------------------------
    @property
    def bus(self):
        if self._bus is None:
            from core.telemetry_bus import get_telemetry_bus
            self._bus = get_telemetry_bus()
        return self._bus

    @property
    def social(self):
        if self._social is None:
            from mind.gate import get_gate
            self._social = get_gate().social        # the same restraint the addressing gate uses: built on, not beside
        return self._social

    @property
    def traces(self):
        if self._traces is None:
            from core.thought_trace_store import get_thought_trace_store
            self._traces = get_thought_trace_store()
        return self._traces

    def _log(self, name: str, reason: str, outcome: str = "", **detail: Any) -> None:
        try:
            self.mind.feelings.log.add("two minds", name, reason, outcome, detail)
        except Exception as e:
            print(f"[two minds] could not log {name}: {e}", flush=True)

    def _signal(self, name: str) -> float:
        try:
            f = self.mind.feelings
            if name == "doubt":
                v = f.doubt()
            else:
                try:
                    v = f.signal(name, person="master")
                except TypeError:
                    v = f.signal(name)
        except Exception:
            v = None
        return float(v or 0.0)

    # ---- from the conversation ---------------------------------------------------------------------------------
    def on_master_words(self, text: str) -> None:
        """Master spoke (the reflex path, before her reply). Cheap: no model, no embedding."""
        if not two_minds_on():
            return
        now = self.clock()
        n = len((text or "").split())
        with self._lock:
            self.last_master_at, self.last_master_words = now, text or ""
            for w in self._watch:
                if w.get("his_words") is None and now >= w["at"]:
                    w["his_words"], w["his_words_at"] = text or "", now
            if n:
                self._words.append(n)

    def after_reply(self, transcript: str, reply: str, note_changes: List[Dict[str, Any]], memories: str,
                    trace_id: Optional[str]) -> None:
        """After a reply to Master: queue what she promised to think over, then (off the reply path) check the reply
        against the memories she had. Never raises."""
        if not two_minds_on():
            return
        try:
            for c in note_changes or []:
                if c.get("ok") and c.get("op") in ("promise", "unanswered", "task") and c.get("id"):
                    self.request({"kind": "note", "note_id": int(c["id"]), "trace_id": trace_id,
                                  "why": f"she said she'd {('think it over' if c['op'] == 'promise' else 'see to it')} "
                                         f"in conversation"})
        except Exception as e:
            print(f"[two minds] could not queue conversation work: {e}", flush=True)
        if (memories or "").strip() and (reply or "").strip():
            threading.Thread(target=self._check_reply, args=(transcript, reply, memories, trace_id),
                             name="aether-reply-check", daemon=True).start()

    def _check_reply(self, transcript: str, reply: str, memories: str, trace_id: Optional[str]) -> None:
        try:
            judge = self._judge_reply
            if judge is None:
                from core.overseer import judge_reply as judge
            v = judge(transcript, memories[:CHECK_CHARS], reply, ref=trace_id or "")
            a = v.get("answers") or {}
            c, r = a.get("contradicts_memory"), a.get("rests_on_source")
            doubted = ((isinstance(c, (int, float)) and c >= 0.5) or (isinstance(r, (int, float)) and r < 0.5)
                       or v.get("verdict") == "unsupported")
            if doubted:
                with self._lock:
                    self._doubted = [d for d in self._doubted if self.clock() - d["at"] < DOUBTED_KEEP_S][-4:]
                    self._doubted.append({"at": self.clock(), "trace_id": trace_id, "master_said": transcript,
                                          "reply": reply, "memories": memories[:CHECK_CHARS], "reason": v.get("reason", "")})
            self._log("reply checked", _clip(reply, 120), ("doubted: " if doubted else "") + v.get("reason", ""),
                      trace_id=trace_id, verdict=v.get("verdict"))
        except Exception as e:
            print(f"[two minds] the reply check failed: {type(e).__name__}: {e}", flush=True)

    # ---- the inner mind's queue ----------------------------------------------------------------------------------
    def request(self, item: Dict[str, Any]) -> None:
        with self._lock:
            if item["kind"] == "note" and any(q.get("note_id") == item.get("note_id") for q in self._queue):
                return
            self._queue.append({**item, "at": self.clock()})
        self._log("handed to the inner mind", item.get("why", item["kind"]),
                  f"note #{item['note_id']}" if item.get("note_id") else _clip(item.get("reply"), 100))
        self.wake.set()

    def take(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self._queue.popleft() if self._queue else None

    def doubted_reply(self) -> Optional[Dict[str, Any]]:
        """The latest reply the overseer doubted, not gone back over yet (consumed)."""
        with self._lock:
            now = self.clock()
            self._doubted = [d for d in self._doubted if now - d["at"] < DOUBTED_KEEP_S]
            return self._doubted.pop() if self._doubted else None

    # ---- speaking up -------------------------------------------------------------------------------------------
    def offer(self, item: Dict[str, Any]) -> None:
        """A finished note she could tell Master now. Weighed at the heartbeat's next tick (never on a feelings tick)."""
        if not two_minds_on() or item.get("note_id") in self._spoken_notes:
            return
        with self._lock:
            if all(p.get("note_id") != item.get("note_id") for p in self._pending):
                self._pending.append({**item, "at": self.clock()})

    def _drive(self, item: Dict[str, Any]) -> tuple:
        """The feeling behind speaking up, and its name."""
        kind = item.get("drive")
        if kind == "aha":
            return self._signal("aha"), "the rush of a real connection"
        if kind == "correction":
            c, k = self._signal("contrition"), self._signal("curious")
            return (c, "contrition") if c >= k else (k, "curiosity")
        return self._signal("curious"), "curiosity"

    def _context(self) -> str:
        try:
            cur = self.mind.topics.current()
        except Exception:
            cur = None
        if cur:
            return _clip(f"{cur.get('label') or ''}: {cur.get('summary') or ''}", 300)
        return _clip(self.last_master_words, 300) or "nothing in particular"

    def _gate(self, item: Dict[str, Any], now: float):
        """(may she speak up now, why)."""
        since = now - self.last_master_at
        if not self.last_master_at or since > self.cfg.present_s:
            return False, "Master isn't around (he hasn't spoken lately)", None
        if since < QUIET_AFTER_MASTER_S:
            return False, f"Master spoke {int(since)}s ago: the conversation comes first", None
        try:
            if hasattr(self.bus, "listener_count"):
                listeners = int(self.bus.listener_count("master"))
            else:
                listeners = len(getattr(self.bus, "_listeners", []) or [])
        except Exception:
            listeners = 0
        if not listeners:
            return False, "no browser is open to hear her", None
        drive, felt = self._drive(item)
        if drive < self.cfg.interrupt_drive:
            return False, f"the feeling isn't strong enough ({felt} {drive:.2f} < {self.cfg.interrupt_drive:.2f})", None
        context = self._context()
        vec = self.mind.embedder.embed([context])[0]
        ok, why = self.social.may_interrupt(vec)
        if not ok:
            return False, why, None
        return True, f"{felt} {drive:.2f}; {why}", {"context": context, "vec": vec, "felt": felt}

    def tick(self) -> None:
        """Called from the heartbeat's tick (its own thread): expire offers the browser never claimed, weigh pending
        notes for speaking up, and finish watches of his reaction."""
        if not two_minds_on():
            return
        now = self.clock()
        with self._lock:
            for oid, o in list(self._offers.items()):
                if now - o["sent_at"] > self.cfg.answer_wait_s:
                    self._offers.pop(oid, None)
                    self._log("spoke up: not heard", "no open page took it", _clip(o["text"], 120), note_id=o.get("note_id"))
            pending = [p for p in self._pending if now - p["at"] <= self.cfg.present_s]
            self._pending = []
        keep = []
        for p in pending:
            if not self._still_owed(p):
                continue
            try:
                ok, why, ctx = self._gate(p, now)
            except Exception as e:
                ok, why, ctx = False, f"could not weigh it: {type(e).__name__}", None
            if not ok:
                if p.get("last_why") != why:
                    self._log("held back", why, f"note #{p.get('note_id')}: {_clip(p.get('words'), 100)}",
                              note_id=p.get("note_id"))
                p["last_why"] = why
                keep.append(p)
                continue
            if not self._send(p, ctx, why):
                keep.append(p)
            break                                   # one at a time
        with self._lock:
            self._pending = keep + [p for p in self._pending if p not in keep]
        for w in list(self._watch):
            if w.get("judging"):
                continue
            heard = w.get("his_words") is not None
            if (heard and now - w["his_words_at"] >= 5.0) or now - w["at"] >= self.cfg.watch_after_spoke_s:
                w["judging"] = True
                threading.Thread(target=self._judge_watch, args=(w,), name="aether-discomfort", daemon=True).start()

    def _still_owed(self, p: Dict[str, Any]) -> bool:
        nid = p.get("note_id")
        if nid is None:
            return True
        try:
            n = self.mind.notes.get(nid)
        except Exception:
            return False
        return bool(n) and n["status"] in ("open", "ready", "stuck")

    def _send(self, p: Dict[str, Any], ctx: Dict[str, Any], why: str) -> bool:
        what = {"ready": "Something you have to tell Master", "stuck": "Something you couldn't work out, and owe Master an "
                "honest answer about", "ask_master": "A question only Master can answer, that came up while you were "
                "thinking", "correction": "Something you told Master earlier that you found was wrong",
                "idea": "An idea that just came together for you: two memories truly connect"}.get(p.get("what"), "")
        user = (f"{what}:\n{p.get('words', '')}" + (f"\nWhere it stands: {p['line']}" if p.get("line") else "")
                + (f"\nMaster said at the time: \"{p['quote']}\"" if p.get("quote") else ""))
        try:
            from core.s2_atlas import HONESTY
        except Exception:
            HONESTY = ""
        system = SPEAK_SYSTEM + HONESTY
        llm = self._llm
        if llm is None:
            from core.omniroute_client import call_llm_gateway as llm
        res = llm([{"role": "system", "content": system}, {"role": "user", "content": user}], temperature=0.5,
                  max_tokens=self.cfg.speak_tokens, timeout=20.0, role="forebrain")
        text = (res.get("content") or "").strip() if res.get("success") else ""
        import re
        text = re.sub(r"<[^>]+>", "", text).strip()
        if not text:
            self._log("held back", f"no model gave words to speak up with: {res.get('error') or 'empty reply'}",
                      f"note #{p.get('note_id')}")
            return False
        oid = f"up{int(self.clock())}{next(self._ids)}"
        trace_id = None
        try:
            trace_id = self.traces.record_trace(
                category="SPOKE_UP", thought=text, prompt_system=system,
                conversation_chain=[{"role": "system", "content": system}, {"role": "user", "content": user},
                                    {"role": "assistant", "content": text}],
                raw_response=text, model=res.get("model", ""), latency_ms=res.get("latency_ms", 0.0),
                turn_type="UNPROMPTED_TURN",
                telemetry_snapshot={"two_minds": {"note_id": p.get("note_id"), "what": p.get("what"), "why": why,
                                                  "context": ctx["context"], "from_chain": p.get("chain_id")}})
        except Exception as e:
            print(f"[two minds] could not record the trace: {e}", flush=True)
        with self._lock:
            self._offers[oid] = {**p, "text": text, "sent_at": self.clock(), "trace_id": trace_id, **ctx}
        self.bus.emit("SPOKE_UP", {"id": oid, "text": text, "spoken_text": text, "note_id": p.get("note_id"),
                                   "trace_id": trace_id, "emotion": "curious"})
        self._log("speaking up", why, _clip(text, 160), note_id=p.get("note_id"), trace_id=trace_id)
        return True

    def claim(self, offer_id: str, outcome: str) -> Dict[str, Any]:
        """The browser's answer: "claim" (it will play it now; only the first page wins) or "not_now" (she was
        speaking or he was talking: the note waits again)."""
        with self._lock:
            o = self._offers.pop(offer_id, None)
            if o is None:
                return {"ok": False, "why": "unknown or already taken"}
            if outcome != "claim":
                self._pending.append({k: v for k, v in o.items() if k not in ("text", "sent_at", "trace_id", "vec")}
                                     | {"at": self.clock()})
                self._log("held back", "the page was busy (she or he was speaking)", _clip(o["text"], 120),
                          note_id=o.get("note_id"))
                return {"ok": True, "spoken": False}
            now = self.clock()
            if o.get("note_id") is not None:
                self._spoken_notes.add(o["note_id"])
            self._watch.append({"at": now, "text": o["text"], "trace_id": o.get("trace_id"), "note_id": o.get("note_id"),
                                "context": o["context"], "vec": o["vec"], "cut": None, "his_words": None,
                                "usual_words": sorted(self._words)[len(self._words) // 2] if self._words else None})
        try:
            self.social.spoke_up()
        except Exception as e:
            print(f"[two minds] could not count it: {e}", flush=True)
        if o.get("note_id") is not None:
            try:
                n = self.mind.notes.get(o["note_id"])
                if n and n["status"] in ("open", "ready", "stuck"):
                    # A correction note's sole job is telling Master what was wrong: once spoken, retire it as DONE
                    # so it doesn't stay READY in every conversation prompt for days (audit 2026-12-11 A2).
                    next_status = "done" if n.get("kind") == "correction" else n["status"]
                    self.mind.notes.set_status(
                        o["note_id"], next_status, by="spoke up",
                        what=f"I told him unprompted: {o['text']}",
                        reason="she spoke up about the correction" if next_status == "done" else "she spoke up about it",
                        evidence=f"I told him unprompted: {o['text']}" if next_status == "done" else "",
                    )
            except Exception as e:
                print(f"[two minds] could not note that she told him: {e}", flush=True)
        self._log("spoke up", f"to Master, unprompted ({o.get('felt', '')})", _clip(o["text"], 200),
                  note_id=o.get("note_id"), trace_id=o.get("trace_id"))
        return {"ok": True, "spoken": True}

    def on_cut(self, trace_id: Optional[str], cause: str) -> None:
        if not trace_id or not two_minds_on():
            return
        with self._lock:
            for w in self._watch:
                if w.get("trace_id") == trace_id:
                    w["cut"] = cause

    def _judge_watch(self, w: Dict[str, Any]) -> None:
        try:
            words = w.get("his_words")
            n = len((words or "").split())
            asked_less = bool(getattr(self.social, "directive_ts", None) and self.social.directive_ts >= w["at"])
            cues = {
                "what_the_assistant_said": w["text"],
                "was_it_cut_off": {"speech": "yes, by the user's speech", "pressed_silent": "yes, the user pressed to talk"}.get(
                    w.get("cut") or "", "no" if not w.get("cut") else f"stopped by {w['cut']}, not by the user"),
                "users_next_words": words if words is not None else "(nothing within two minutes)",
                "length_of_users_next_words": f"{n} words" if words is not None else "none",
                "users_usual_length": f"about {w['usual_words']} words" if w.get("usual_words") else "unknown",
                "user_asked_for_less_afterwards": "yes" if asked_less else "no",
            }
            judge = self._judge_discomfort
            if judge is None:
                from core.overseer import judge_discomfort as judge
            v = judge(cues, ref=w.get("trace_id") or "")
            verdict = v.get("verdict")
            outcome = v.get("reason", verdict)
            if verdict == "uncomfortable":
                outcome = self._learn(w, cues, unwelcome=True) + "; " + outcome
            elif verdict == "fine":
                outcome = self._learn(w, cues, unwelcome=False) + "; " + outcome
            self._log("how he took it", _clip(w["text"], 120), outcome, verdict=verdict, cues=cues,
                      trace_id=w.get("trace_id"))
        except Exception as e:
            print(f"[two minds] could not read how he took it: {type(e).__name__}: {e}", flush=True)
        finally:
            with self._lock:
                if w in self._watch:
                    self._watch.remove(w)

    def _learn(self, w: Dict[str, Any], cues: Dict[str, Any], unwelcome: bool) -> str:
        """The restraint memory: narrow (this kind of moment), worded as how it seemed, revised when it goes well."""
        seemed = "; ".join(x for x in (
            "he cut me off" if (cues["was_it_cut_off"] or "").startswith("yes") else "",
            "he asked me for less" if cues["user_asked_for_less_afterwards"] == "yes" else "",
            "his answer was shorter than usual" if w.get("usual_words") and w.get("his_words") is not None
            and len(w["his_words"].split()) < self.cfg.shorter_ratio * w["usual_words"] else "") if x)
        _, rec = self.social.interrupt_tendency(w["vec"])
        tree = self.mind.tree
        node = (rec or {}).get("node_id") if rec else None
        node = node if node and tree.get(node) else None
        if unwelcome:
            lesson = (f"When he is on something like this ({w['context'][:120]}), he may want quiet. It's how it seemed, "
                      f"not something he said, and a tendency, not a rule: something that really matters can still be said.")
            if node is None:
                step = self.mind.record_episode(
                    f"Speaking up to Master unprompted while he was on: {w['context'][:200]}",
                    f"I spoke up without being asked: \"{_clip(w['text'], 200)}\"", "FAILURE",
                    "He seemed uncomfortable with it" + (f" ({seemed})" if seemed else "") + ".", lesson)
                node = tree.path_to_root(step)[0]["node_id"]
                tree.reshape(node, lesson=lesson, change="reshaped", by="two minds",
                             reason="an interruption that seemed unwelcome", evidence=seemed or "the overseer's reading of his cues")
            else:
                tree.add_action(node, f"I spoke up again unprompted: \"{_clip(w['text'], 160)}\"", "FAILURE",
                                "He seemed uncomfortable again" + (f" ({seemed})" if seemed else "") + ".", "")
            r = self.social.learn_from_interrupt(w["context"], w["vec"], True, node)
            return f"she'll hold back more in moments like this (tendency {float(r.get('r0', 0)):.2f}); memory {node}"
        r = self.social.learn_from_interrupt(w["context"], w["vec"], False)
        if node is not None:
            tree.add_action(node, f"I spoke up unprompted: \"{_clip(w['text'], 160)}\"", "SUCCESS",
                            "He seemed fine with it this time.", "")
            tree.reshape(node, lesson=(f"While he is on something like this ({w['context'][:120]}) he sometimes wants "
                                       "quiet, but not always: this time speaking up was welcome."),
                         change="reshaped", by="two minds", reason="a welcome interruption in a similar moment",
                         evidence="the overseer's reading of his cues")
            return f"eased her tendency to hold back here (now {float(r.get('r0', 0)):.2f}); memory {node} revised"
        return "it went fine"

    # ---- for the console ------------------------------------------------------------------------------------------
    def state(self) -> Dict[str, Any]:
        now = self.clock()
        with self._lock:
            queue = [{k: v for k, v in q.items() if k != "memories"} for q in self._queue]
            pending = [{"note_id": p.get("note_id"), "what": p.get("what"), "words": _clip(p.get("words"), 160),
                        "held_because": p.get("last_why")} for p in self._pending]
            watch = [{"text": _clip(w["text"], 160), "since_s": round(now - w["at"]), "cut": w.get("cut"),
                      "his_words": w.get("his_words")} for w in self._watch]
            doubted = [{"reply": _clip(d["reply"], 160), "why": d["reason"], "age_s": round(now - d["at"])}
                       for d in self._doubted]
        try:
            social = self.social.snapshot()
        except Exception as e:
            social = {"error": f"{type(e).__name__}: {e}"}
        try:
            recent = self.mind.feelings.log.recent(40, kind="two minds")
        except Exception:
            recent = []
        return {"enabled": two_minds_on(), "master_spoke_s_ago": round(now - self.last_master_at) if self.last_master_at else None,
                "queue": queue, "doubted_replies": doubted, "waiting_to_speak_up": pending, "watching": watch,
                "social": social, "recent": recent}
