"""
Two-way conversation between Aether and her workhorse.

Runs in a daemon thread inside the explorer process: polls active workhorse tasks every 10 s, and whenever a task is
WAITING_ON_AETHER with an unanswered question, Aether answers from her own memories, task brief, and thread so far.
Never invents facts about Master; records the Q&A in her memory tree; retries failed answers up to 3 times before
leaving the workhorse's own timeout to proceed. While Master is talking with her she does not answer: she tells the
workhorse to hold on, and it waits for her instead of guessing (owner, 2026-12-11).
"""
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from explorer.society import SocietyClient, SocietyError
from mind.stream import rough_age

POLL_S = 10.0
MAX_TRIES = 3
_ASK_MASTER_MARK = re.compile(r"\[\[ask_master:\s*([^\]]+?)\s*\]\]", re.I)

_SYSTEM = (
    "You are Aether, answering a clarifying question from your subordinate workhorse agent while it is working on a "
    "task for you. Be direct, practical, and completely honest."
)


def _default_llm(prompt: str) -> Optional[str]:
    from core.omniroute_client import call_llm_gateway
    res = call_llm_gateway(
        [{"role": "system", "content": _SYSTEM}, {"role": "user", "content": prompt}],
        temperature=0.2, max_tokens=1000, timeout=35.0, role="explorer",
    )
    return (res.get("content") or "").strip() if res and res.get("success") else None


class WorkhorseTalk:
    """Polls active workhorse tasks and answers waiting questions from Aether's memories."""

    def __init__(self, society: SocietyClient, tree, ledger=None, *,
                 llm_text: Optional[Callable[[str], Optional[str]]] = None,
                 notes=None, poll_s: float = POLL_S, clock: Callable[[], float] = time.time,
                 master_busy: Optional[Callable[[], bool]] = None):
        self.society = society
        self.tree = tree
        self.ledger = ledger
        self.llm_text = llm_text or _default_llm
        self.notes = notes
        self.poll_s = poll_s
        self.clock = clock
        self.master_busy = master_busy
        self._answered: set = set()
        self._tries: Dict[int, int] = {}
        self._asked_master: set = set()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="workhorse-talk", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.poll_once()
            except Exception as e:      # noqa: BLE001  (never let an exception kill the polling thread)
                print(f"[workhorse-talk] poll error: {e}", flush=True)
            self._stop.wait(self.poll_s)

    def _related_memories(self, queries, now: float, k: int = 5, cap: int = 8, audience: Optional[str] = None) -> str:
        """The closest memories to each query in turn, without repeats. The question alone comes first: with the
        brief added, the brief's words can push out the memories that answer the question itself.
        audience: a guest's task ("g:<id>"): only memories of what that guest said."""
        if isinstance(queries, str):
            queries = [queries]
        queries = [q for q in queries if q]
        if self.tree is None or not queries:
            return "- nothing comes to mind"
        try:
            emb = getattr(self.tree, "embedder", None)
            if emb is None:
                return "- nothing comes to mind"
            vecs = emb.embed(queries)
            seen, lines = set(), []
            for vec in vecs:
                ids, sims = self.tree.similarities(np.asarray(vec, dtype=np.float32))
                if not len(sims):
                    continue
                taken = 0
                for idx in (np.argsort(-sims) if audience else np.argsort(-sims)[:k]):
                    if taken >= k:
                        break
                    node_id = ids[int(idx)]
                    if node_id in seen:
                        continue
                    seen.add(node_id)
                    node = self.tree.get(node_id)
                    if not node:
                        continue
                    if audience and node.get("heard_from") != audience:
                        continue
                    taken += 1
                    age = rough_age(node.get("created_at") or now, now)
                    line = f"- ({age}) {node.get('text') or ''}"
                    if node.get("lesson"):
                        line += f" — lesson: {node['lesson']}"
                    lines.append(line[:420])
            return "\n".join(lines[:cap]) or "- nothing comes to mind"
        except Exception:
            return "- nothing comes to mind"

    def _memory_node_for_task(self, task_id: str) -> Optional[str]:
        if self.ledger is None:
            return None
        try:
            if hasattr(self.ledger, "goal_by_task"):
                g = self.ledger.goal_by_task(task_id)
                if g and g.get("memory_node_id"):
                    return g["memory_node_id"]
        except Exception:
            pass
        try:
            for p in self.ledger.proposals(("building",)):
                spec = p.get("spec") or {}
                if spec.get("task_id") == task_id and spec.get("memory_node_id"):
                    return spec["memory_node_id"]
        except Exception:
            pass
        return None

    def _context_for_task(self, task_id: str) -> str:
        if self.ledger is None:
            return ""
        try:
            if hasattr(self.ledger, "goal_by_task"):
                g = self.ledger.goal_by_task(task_id)
                if g:
                    return f"Original question: {g.get('question') or ''}\nWhy: {g.get('why') or ''}".strip()
        except Exception:
            pass
        try:
            for p in self.ledger.proposals(("building",)):
                spec = p.get("spec") or {}
                if spec.get("task_id") == task_id:
                    return f"Tool build need: {p.get('need') or ''}".strip()
        except Exception:
            pass
        return ""

    def _asked_by(self, task_id: str) -> Optional[str]:
        """The guest a task is for ("g:<id>"), or None when it is hers or Master's."""
        if self.ledger is None or not hasattr(self.ledger, "goal_by_task"):
            return None
        try:
            g = self.ledger.goal_by_task(task_id)
            return (g or {}).get("asked_by") or None
        except Exception:
            return None

    def _origin_for_task(self, task_id: str) -> str:
        """Where the work began: Master's request, a guest's, something she read or watched, or her own thinking."""
        if self.ledger is None or not hasattr(self.ledger, "goal_by_task"):
            return ""
        try:
            g = self.ledger.goal_by_task(task_id)
            if g and g.get("asked_by"):
                from core import access
                return (f"{access.name_of(g['asked_by'])} asked for this: someone Master invited to talk with you, "
                        "not Master.")
            for _ in range(40):
                if not g:
                    return ""
                if str(g.get("why") or "").startswith("Master asked"):
                    return "Master asked for this."
                if not g.get("parent_id"):
                    break
                g = self.ledger.get(g["parent_id"])
            if g and g.get("source"):
                return ("Not Master: it grew out of something you read or watched yourself, "
                        f"\"{str(g['source'])[:160]}\". Master has not seen it.")
            return "Not Master: it grew out of your own thinking."
        except Exception:
            return ""

    def _own_tools(self, limit: int = 15) -> str:
        """Her installed tools, newest first, one line each: what they are for shows what she and Master needed
        (a recall by meaning alone missed the veg-deals memories for a question about his food, 2026-12-11)."""
        if self.ledger is None or not hasattr(self.ledger, "proposals"):
            return ""
        try:
            seen, lines = set(), []
            for p in reversed(self.ledger.proposals(("installed",))):
                name = str(p.get("name") or "").strip()
                if not name or name in seen:
                    continue
                seen.add(name)
                lines.append(f"- {name}: {str(p.get('need') or '')[:110]}")
                if len(lines) >= limit:
                    break
            return "\n".join(lines)
        except Exception:
            return ""

    def _build_prompt(self, task: Dict[str, Any], question: str, memories: str, handoff_ctx: str,
                      origin: str = "", for_guest: bool = False) -> str:
        brief = (task.get("brief") or "")[:3000]
        thread_lines = []
        for m in (task.get("messages") or [])[-12:]:
            who = "Workhorse" if m.get("sender") == "workhorse" else "You (Aether)"
            thread_lines.append(f"- {who} [{m.get('kind', '')}]: {(m.get('text') or '')[:400]}")
        thread = "\n".join(thread_lines) or "- (no earlier messages)"
        return (
            f"Your workhorse is working on a `{task.get('kind', 'find_out')}` task and stopped to ask you a question.\n\n"
            f"Your original brief:\n{brief}\n\n"
            + (f"Hand-off context:\n{handoff_ctx}\n\n" if handoff_ctx else "")
            + (f"Where this work came from: {origin}\n\n" if origin else "")
            + f"Thread so far:\n{thread}\n\n"
            f"What your workhorse is asking now:\n{question}\n\n"
            f"What comes back from your memories:\n{memories}\n\n"
            + (f"Tools you have built so far, newest first:\n{tools}\n\n"
               if not for_guest and (tools := self._own_tools()) else "")
            + "Rules for your answer:\n"
            "- Answer ONLY from what you actually know in the brief, thread, and memories above.\n"
            "- Never invent facts, preferences, or details about Master.\n"
            + ("- This work is for someone Master invited, not Master: nothing about Master or anyone else (where "
               "they live, what they asked for) goes into your answer, and do not guess where this person lives "
               "from anyone else's details.\n" if for_guest else
               "- If your memories clearly point to an answer that nobody stated outright (for example where Master "
               "lives, judged from the places he keeps asking you about), give it as an inference: the answer, that "
               "it is inferred, and what it rests on, e.g. \"Most likely X, judging by Y; he hasn't told me "
               "directly.\" The workhorse may work from it.\n")
            + ""
            "- The workhorse calls you \"you\". Questions about what you meant, wanted, saw or wrote in your brief are "
            "yours to answer from the brief, thread and memories; never pass them on to Master.\n"
            "- If you do not know the answer and your memories do not point to one, say so plainly, and tell the "
            "workhorse what sensible assumption to make (and to say so in its report) or to finish as could_not with "
            "what it found. Never tell it to ask Master or to wait for Master: it cannot reach him.\n"
            "- Only when the question is about Master himself (his preferences, home, devices, accounts, or what he "
            "asked you for) and nothing in your memories points to the answer, add "
            "`[[ask_master: <the question, put to Master in your own words, saying what it is for>]]` at the very "
            "end.\n"
            "Keep your reply concise and actionable."
        )

    def poll_once(self) -> List[Dict[str, Any]]:
        """Checks active tasks once and answers any waiting questions not yet handled. Returns answered entries."""
        answered_now: List[Dict[str, Any]] = []
        try:
            tasks = self.society.active()
        except SocietyError:
            return answered_now
        now = self.clock()
        try:
            busy = bool(self.master_busy and self.master_busy())
        except Exception:       # noqa: BLE001  (cannot tell: answer as before)
            busy = False
        for item in tasks:
            wq = item.get("waiting_question")
            if not isinstance(wq, dict) or wq.get("id") is None:
                continue
            qid = int(wq["id"])
            qtext = str(wq.get("text") or "").strip()
            if not qtext or qid in self._answered or self._tries.get(qid, 0) >= MAX_TRIES:
                continue
            tid = item["task_id"]
            if busy:        # she is with Master: her workhorse holds on for her answer instead of guessing
                try:
                    self.society.hold(tid)
                except SocietyError as e:
                    print(f"[workhorse-talk] hold failed for {tid} q#{qid}: {e}", flush=True)
                continue
            try:
                full = self.society.get(tid)
            except SocietyError:
                full = item
            asked_by = self._asked_by(tid)
            memories = self._related_memories([qtext, f"{qtext} {(full.get('brief') or '')[:300]}"], now,
                                              audience=asked_by)
            print(f"[workhorse-talk] {tid} q#{qid} recalled: "
                  + " | ".join(line[2:82] for line in memories.splitlines()), flush=True)
            ctx = self._context_for_task(tid)
            prompt = self._build_prompt(full, qtext, memories, ctx, self._origin_for_task(tid), for_guest=bool(asked_by))
            try:
                raw = self.llm_text(prompt)
            except Exception as e:      # noqa: BLE001
                print(f"[workhorse-talk] LLM error for {tid} q#{qid}: {e}", flush=True)
                raw = None
            text = (raw or "").strip()
            if not text:
                self._tries[qid] = self._tries.get(qid, 0) + 1
                continue

            # Extract optional [[ask_master: ...]] note if only Master can know.
            ask_master_matches = _ASK_MASTER_MARK.findall(text)
            clean_text = _ASK_MASTER_MARK.sub("", text).strip() or text
            if ask_master_matches and self.notes is not None and tid not in self._asked_master and not asked_by:
                self._asked_master.add(tid)      # one question for Master per task at most
                for q_for_master in ask_master_matches[:1]:
                    try:
                        self.notes.add("ask_master", q_for_master.strip(), by="aether",
                                       why=f"my workhorse asked during {tid} and only Master can answer")
                    except Exception:
                        pass

            try:
                self.society.post_message(tid, "answer", clean_text, reply_to=qid)
            except SocietyError as e:
                print(f"[workhorse-talk] post_message failed for {tid} q#{qid}: {e}", flush=True)
                self._tries[qid] = self._tries.get(qid, 0) + 1
                continue

            self._answered.add(qid)
            node_id = self._memory_node_for_task(tid)
            if node_id and self.tree is not None:
                try:
                    self.tree.add_action(node_id, f"My workhorse asked: {qtext[:200]}", "SUCCESS",
                                         f"I told it: {clean_text[:400]}", "",
                                         **({"heard_from": asked_by} if asked_by else {}))
                except Exception:
                    pass
            answered_now.append({"task_id": tid, "question_id": qid, "question": qtext, "answer": clean_text})
        return answered_now
