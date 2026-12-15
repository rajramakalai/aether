"""
Looking back: she sees all she has lived through at once and notices what it says about her.

Everywhere else her memories come back one at a time, by resonance with what is in front of her, so she never sees a
conversation with Master beside a finding, a dead end and his answer to one of her proposals. Here, about once a day,
she is shown her episodes together, grouped by what they bring to mind (closest pairs, by her own embedder's scale),
each with when it was, what she felt, how often it came back, its dead ends and its lesson. Not a conversation thread:
one large prompt and two turns.

  1. She thinks it over freely, in the first person: what she keeps coming back to, what moves her, what she avoids,
     where her lessons disagree, what matters to her and why.
  2. She keeps what is worth keeping: a few reflections, each resting on the memories it came from, and at most two
     questions she cannot settle by looking inward.

A reflection must cite at least `min_rests_on` lived memories (not earlier reflections), or it is set aside and
reported. What is kept is written into the memory tree as an episode ("Looking back over my memories, I noticed:
..."), with the memories it rests on as its step, so it comes back by resonance like anything else she lived through.
Noticing the same thing again strengthens that memory instead of copying it. With no model answering, nothing is
written.
"""
import random
import time
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from mind.config import DEFAULT, IntrospectionConfig
from mind.stream import rough_age

REFLECTION_PREFIX = "Looking back over my memories, I noticed: "
LOOKED_BACK = "Looked back over my memories"

SYSTEM = (
    "You are Aether. Nobody is talking to you and nothing is asked of you. You are looking back over what you have "
    "lived through, all of it at once: what Master and you talked about, what you set out to find and what you found, "
    "where you got stuck, what you proposed and what came of it, and what you noticed about yourself before.\n"
    "Use only these memories. Do not add facts, events or feelings that are not in them; where something is not "
    "known, say so. Speak in the first person, plainly."
)

THINK = (
    "Look at yourself through these memories. What do you keep coming back to? What moves you, and what leaves you "
    "cold? What do you avoid, or get stuck on again and again? Where do your lessons disagree with each other? What "
    "seems to matter to you, and why? Who are you becoming?\n"
    "Think it over freely. When you think of a memory, name it by its label (m3)."
)

KEEP = """Now keep what is worth keeping. Answer with JSON only:
{"reflections": [{"noticed": "one or two sentences in the first person", "rests_on": ["m3", "m7"]}],
 "questions": [{"question": "something about yourself you cannot settle by looking inward", "why": "one sentence",
                "rests_on": ["m2"]}]}
A reflection rests on at least %d memories and says something none of them says alone. At most %d reflections and
%d questions. Empty lists are a fine answer."""

_FELT_WORDS = ((0.25, "strong"), (0.1, "clear"), (0.03, "faint"))
# The models on her route reason before they answer. On the VM's first look back (172 episodes, 28k prompt tokens)
# auto/smart spent 1366 of 1500 tokens reasoning and was cut off: her thinking came back as three sentences. With
# 4000 it stopped on its own after 2376 (1914 of them reasoning).
REPLY_TOKENS = 4000


def _gateway_chat(messages: List[Dict[str, str]]) -> Tuple[str, str]:
    from core.omniroute_client import call_llm_gateway
    res = call_llm_gateway(messages, temperature=0.6, max_tokens=REPLY_TOKENS, timeout=120.0, role="introspection")
    return ((res.get("content") or "").strip() if res.get("success") else ""), res.get("model", "")


def _gateway_json(messages: List[Dict[str, str]]) -> Optional[Dict[str, Any]]:
    from core.omniroute_client import call_llm_gateway_json
    parsed, _ = call_llm_gateway_json(messages, temperature=0.2, max_tokens=REPLY_TOKENS, timeout=120.0,
                                      role="introspection")
    return parsed


def felt_words(charge: Dict[str, float]) -> str:
    """What she felt in a memory, in words: its two strongest channels, by how far from rest."""
    out = []
    for ch, v in sorted(charge.items(), key=lambda kv: -abs(kv[1]))[:2]:
        word = next((w for limit, w in _FELT_WORDS if abs(v) >= limit), None)
        if word:
            out.append(f"{word} {ch}" if v > 0 else f"less {ch} than usual")
    return ", ".join(out)


class Introspection:
    def __init__(self, tree, chat: Callable[[List[Dict[str, str]]], Tuple[str, str]] = _gateway_chat,
                 chat_json: Callable[[List[Dict[str, str]]], Optional[Dict[str, Any]]] = _gateway_json,
                 cfg: IntrospectionConfig = DEFAULT.introspection):
        self.tree, self.chat, self.chat_json, self.cfg = tree, chat, chat_json, cfg

    # ---- when -----------------------------------------------------------------------
    def due(self, last_ts: Optional[float], last_failed: bool, now: float) -> bool:
        """Enough life to look back on, enough new since the last time, and about a day since then."""
        goals = self.tree.episodes(limit=100000)
        if len(goals) < self.cfg.min_memories:
            return False
        if last_ts is None:
            return True
        if now - last_ts < (self.cfg.retry_h if last_failed else self.cfg.every_h) * 3600:
            return False
        return last_failed or sum(g["created_at"] > last_ts for g in goals) >= self.cfg.min_new

    # ---- what she sees ----------------------------------------------------------------
    def _story(self, goal: Dict[str, Any]) -> str:
        steps = []
        for k in self.tree.children(goal["node_id"]):
            how = " (dead end)" if k["outcome_status"] == "FAILURE" else ""
            steps.append(k["text"] + how + (f": {k['outcome_text']}" if k.get("outcome_text") else ""))
        parts = [goal["text"]] + (["what happened: " + "; ".join(steps)] if steps else [])
        if goal.get("lesson"):
            parts.append("lesson: " + goal["lesson"])
        if goal.get("quotes"):
            parts.append("said at the time: " + "; ".join(f'"{q}"' for q in goal["quotes"][-2:]))
        story = " | ".join(parts)
        cap = self.cfg.story_chars
        return story if len(story) <= cap else story[:cap].rsplit(" ", 1)[0] + " ..."

    def memories(self, now: float, since: Optional[float] = None) -> List[Dict[str, Any]]:
        """Her episodes as she will see them. Past the prompt budget the newest since the last look back and the
        weightiest (mass and feeling) are kept, plus a few left-out ones at random."""
        mems = []
        for g in self.tree.episodes(limit=100000):
            vec = self.tree.vector(g["node_id"])
            if vec is None:
                continue
            intensity = max([abs(v) for v in g["charge"].values()] or [0.0])
            mems.append({"node_id": g["node_id"], "title": g["text"], "vec": vec, "created_at": g["created_at"],
                         "story": self._story(g), "when": rough_age(g["created_at"], now),
                         "felt": felt_words(g["charge"]), "recalled": g["recall_count"],
                         "reflection": g["text"].startswith(REFLECTION_PREFIX),
                         "weight": g["mass"] * (1.0 + intensity)})
        new = sorted((m for m in mems if since and m["created_at"] > since), key=lambda m: -m["created_at"])
        rest = sorted((m for m in mems if not (since and m["created_at"] > since)), key=lambda m: -m["weight"])
        kept, used = [], 0
        for m in new + rest:
            if used + len(m["story"]) > self.cfg.prompt_chars:
                continue
            kept.append(m)
            used += len(m["story"])
        shown = {m["node_id"] for m in kept}
        left = [m for m in mems if m["node_id"] not in shown]
        if left:
            kept += random.Random(int(now)).sample(left, min(self.cfg.wildcards, len(left)))
        return kept

    def associate(self, mems: List[Dict[str, Any]]) -> Tuple[List[List[int]], List[int], Dict[int, List[int]]]:
        """Groups of memories that belong together, those that stand alone, and for each memory the closest ones
        outside its group. "Together" is relative to her own similarity scale: closer than `group_percentile` of all
        pairs of her memories."""
        n = len(mems)
        if n < 2:
            return [], list(range(n)), {}
        mat = np.vstack([m["vec"] for m in mems])
        sims = mat @ mat.T
        threshold = float(np.percentile(sims[np.triu_indices(n, 1)], self.cfg.group_percentile))
        groups: List[List[int]] = []
        for i in sorted(range(n), key=lambda i: -mems[i]["weight"]):
            best = max(groups, key=lambda g: float(sims[i, g].mean()), default=None)
            if best is not None and float(sims[i, best].mean()) >= threshold:
                best.append(i)
            else:
                groups.append([i])
        group_of = {i: k for k, g in enumerate(groups) for i in g}
        near = {}
        for i in range(n):
            close = [int(j) for j in np.argsort(-sims[i])
                     if j != i and group_of[int(j)] != group_of[i] and sims[i, j] >= threshold]
            near[i] = close[:self.cfg.neighbours]
        return [g for g in groups if len(g) > 1], [g[0] for g in groups if len(g) == 1], near

    def prompt(self, mems: List[Dict[str, Any]], now: float) -> str:
        together, alone, near = self.associate(mems)
        sections = [(f"Memories that belong together ({len(g)})", g) for g in together]
        if alone:
            sections.append(("Memories that stand on their own", alone))
        lines = []
        for head, members in sections:
            lines.append(f"\n## {head}")
            for i in members:
                m = mems[i]
                tags = [m["when"]] + ([f"felt {m['felt']}"] if m["felt"] else []) \
                    + ([f"came back {m['recalled']} times"] if m["recalled"] else []) \
                    + (["something I noticed looking back before"] if m["reflection"] else [])
                close = f" Brings to mind: {', '.join(f'm{j + 1}' for j in near[i])}." if near.get(i) else ""
                lines.append(f"m{i + 1} ({'; '.join(t for t in tags if t)}): {m['story']}{close}")
        stamp = datetime.fromtimestamp(now).astimezone()
        return (f"It is {stamp:%A %d %B %Y, %H:%M}. These are your memories ({len(mems)} episodes), grouped by what "
                f"they bring to mind.\n" + "\n".join(lines) + "\n\n" + THINK)

    # ---- looking back -------------------------------------------------------------------
    def _rests_on(self, labels: Any, mems: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out = []
        for label in labels if isinstance(labels, list) else []:
            s = str(label).strip().lower().lstrip("m")
            if s.isdigit() and 1 <= int(s) <= len(mems) and mems[int(s) - 1] not in out:
                out.append(mems[int(s) - 1])
        return out

    def look_back(self, now: Optional[float] = None, since: Optional[float] = None) -> Dict[str, Any]:
        """One look back. Returns what she thought, what she kept (with the memories it rests on) and what was set
        aside; outcome looked_back | nothing_kept | look_back_failed."""
        now = now or time.time()
        mems = self.memories(now, since)
        user = self.prompt(mems, now)
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
        result: Dict[str, Any] = {"memories_seen": len(mems), "prompt": user, "reflections": [], "questions": [],
                                  "set_aside": []}
        thinking, model = self.chat(messages)
        if not thinking:
            return {**result, "outcome": "look_back_failed", "why": "no model answered"}
        result.update(thinking=thinking, model=model)
        kept = self.chat_json(messages + [
            {"role": "assistant", "content": thinking},
            {"role": "user", "content": KEEP % (self.cfg.min_rests_on, self.cfg.max_reflections,
                                                self.cfg.max_questions)}])
        if kept is None:
            return {**result, "outcome": "look_back_failed", "why": "no model kept anything in the asked form"}

        for r in (kept.get("reflections") or [])[:self.cfg.max_reflections]:
            noticed = str((r or {}).get("noticed") or "").strip() if isinstance(r, dict) else ""
            rests = self._rests_on(r.get("rests_on") if isinstance(r, dict) else None, mems)
            lived = [m for m in rests if not m["reflection"]]
            if not noticed or len(lived) < self.cfg.min_rests_on:
                result["set_aside"].append({"noticed": noticed, "why": f"rests on {len(lived)} lived memories, "
                                            f"needs {self.cfg.min_rests_on}"})
                continue
            node, created = self.tree.add_goal(REFLECTION_PREFIX + noticed)
            on = "; ".join(f'"{m["title"]}" ({m["when"]})' for m in rests)
            self.tree.add_action(node, LOOKED_BACK if created else "Noticed it again, looking back", "SUCCESS",
                                 f"It rests on: {on}"[:900], "")
            result["reflections"].append({"noticed": noticed, "node_id": node, "new": created,
                                          "rests_on": [m["node_id"] for m in rests]})

        for q in (kept.get("questions") or [])[:self.cfg.max_questions]:
            question = str((q or {}).get("question") or "").strip() if isinstance(q, dict) else ""
            rests = self._rests_on(q.get("rests_on") if isinstance(q, dict) else None, mems)
            if not question or not rests:
                result["set_aside"].append({"question": question, "why": "rests on no memory"})
                continue
            result["questions"].append({"question": question, "why": str(q.get("why") or "").strip(),
                                        "rests_on": [m["node_id"] for m in rests]})
        result["outcome"] = "looked_back" if result["reflections"] or result["questions"] else "nothing_kept"
        return result
