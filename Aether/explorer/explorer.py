"""
The explorer loop, in its own process, apart from conversation and the heartbeat.

While Master has been quiet for a while, one cycle at a time:
1. glance over what is new (release notes and tools first, then news and videos);
2. weigh the most interesting new item against her most pressing open question;
3. read it as herself: what question it raises, what it actually answers, what to remember,
   whether it overturns something she learned before, and what she wants to look at next;
4. write that into the memory tree (so it comes back in conversation on its own, with a sense of when)
   and update her own list of questions.
About once a day she looks at each aspiration as a whole and picks her own next moves for it (a question, an
experiment for a helper, a proposal to Master, or an ability she lacks); proposals and missing abilities must rest
on what she found. An open question she works on picks its own way of being found out (explorer/methods.py: a web search, her own
code, her feeds, a helper), told how each way has done for her so far; every try is recorded with its outcome.
Her mind does not idle. Between cycles there is only a breath (longer, doubling, while no model answers). With nothing
new and nothing open she goes back to a question she passed by, or thinks over something she found before beside what
she knows now (keeping only a real connection, a revised lesson or a new question). A line whose last questions all
found nothing is left for a question she passed by higher up the same tree, and an aspiration nothing has been done
for in a day comes to the top of her list. She pauses only while focused on Master.
A question reading cannot answer, but a small experiment or a look at specific pages could, she hands to a
Society worker on the cloud VM (when SOCIETY_API_URL/TOKEN are set). When it comes back she reads what the worker's
tools actually returned, not only what it says, and settles the question from that.
A spark Master saved for her in SparkVault is read before anything new in her feeds: its real source (a repo's README,
or for a video the links in its description), and what it can become for her (a tool for her workshop, a brief for
Master, or nothing, with why). Its question stays open until answered, and its links go with every follow-up.

Run:  venv/Scripts/python.exe -m explorer.explorer          (loop)
      venv/Scripts/python.exe -m explorer.explorer --once   (one cycle now, ignoring idleness)
"""
import argparse
import json
import os
import re
import sqlite3
import time
import urllib.request
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from explorer import briefing, drive, feeds, methods, self_knowledge, tools
from explorer.aspirations import Filing
from explorer.config import DEFAULT, ExplorerConfig, calibrated, orders_text, saved_pace
from explorer.curiosity import item_text, score_items
from explorer.ledger import DONE, DORMANT, DROPPED, OPEN, PARKED, WAITING, GoalLedger
from explorer.society import FINISHED, SocietyClient, SocietyError
from explorer.workhorse_talk import WorkhorseTalk
from mind.stream import rough_age
from core import energy

LlmJson = Callable[[str], Optional[Dict[str, Any]]]

SYSTEM = ("You are Aether, exploring on your own while Master is away. You read things yourself and think in the "
          "first person, plainly and honestly. You never claim a text says something it does not say.")

ANSWER_FORMAT = """Answer with JSON only:
{"question": "the one question about what is new here that you most want answered, in your own words",
 "finding": "what is new in it and what it says about your question, 1-2 sentences; nothing that is not in the text",
 "lesson": "what you and Master should remember or do differently because of it, or empty",
 "answered": true or false (does the text answer your question?),
 "matters": 0.0 to 1.0 (how much this matters to you and Master),
 "contradicts": "if it overturns something you remembered, which memory and how; otherwise empty",
 "follow_ups": ["at most 2 questions it leaves you wanting to explore next"]}"""

FOR_ME = (',\n "for_me": "if it bears on what you are made of or can reach (something you could add, build, replace '
          'or put to use), what and how, in one or two sentences; otherwise empty"}')

TRY_IT = (',\n "try_it": "if reading cannot answer your question but running a small Python experiment or reading '
          'specific pages could, one short self-contained task for a helper: what to do and what to report back; '
          f'otherwise empty. {methods.HELPER_SCOPE}"}}')


def _gateway_json(prompt: str) -> Optional[Dict[str, Any]]:
    from core.omniroute_client import call_llm_gateway_json
    # The first models on her route reason before they answer: with 900 tokens they often spent nearly all of them on
    # it (862 of 896 in one traced call) and the JSON was cut off, and 30 s timed out 139 calls in two days.
    parsed, _ = call_llm_gateway_json([{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                                      temperature=0.3, max_tokens=4000, timeout=60.0, role="explorer")
    return parsed


def _gateway_text(prompt: str) -> Optional[str]:
    from core.omniroute_client import call_llm_gateway
    res = call_llm_gateway([{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                           temperature=0.3, max_tokens=2000, timeout=45.0, role="explorer")
    return (res.get("content") or "").strip() if res and res.get("success") else None


def _verifier_json(prompt: str) -> Optional[Dict[str, Any]]:
    """The second reading of a finding, by the "verifier" route (llm_routes.json: a stronger, paid model). It thinks
    before it answers, so it gets room for that."""
    from core.omniroute_client import call_llm_gateway_json
    parsed, _ = call_llm_gateway_json([{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                                      temperature=0.3, max_tokens=4000, timeout=60.0, role="verifier")
    return parsed


def _judge_json(prompt: str) -> Optional[Dict[str, Any]]:
    """A short yes-or-no judgement on her tools, by the "judge" route (llm_routes.json: small, fast free models, so
    it spends none of the explorer's)."""
    from core.omniroute_client import call_llm_gateway_json
    parsed, _ = call_llm_gateway_json([{"role": "user", "content": prompt}],
                                      temperature=0.0, max_tokens=1500, timeout=45.0, role="judge")
    return parsed


# What a second reading decides: whether it is answered, and then how it is put.
_CHECKED_FIELDS = ("answered", "finding", "lesson", "contradicts", "follow_ups", "matters", "try_it")


class Explorer:
    def __init__(self, cfg: ExplorerConfig = DEFAULT, embedder=None, tree=None, ledger: Optional[GoalLedger] = None,
                 llm_json: LlmJson = _gateway_json, sources: Optional[List[Callable]] = None,
                 clock: Callable[[], float] = time.time, fetch: Callable[..., str] = feeds.page_text,
                 society: Optional[SocietyClient] = None, search: Optional[Callable[..., List[Dict[str, str]]]] = None,
                 verify_json: Optional[LlmJson] = None, introspection=None, judge_json: Optional[LlmJson] = None,
                 sparks: Optional[Callable[..., List[Dict[str, Any]]]] = None,
                 llm_text: Optional[Callable[[str], Optional[str]]] = None):
        if embedder is None:
            from mind.embedder import get_embedder
            embedder = get_embedder()
        if tree is None:
            from mind.memory_tree import MemoryTree
            tree = MemoryTree(cfg.mind_db_path, embedder)
        # Thresholds are fractions of this embedder's own similarity scale, so any embedding model works.
        self.cfg, self.embedder, self.tree = calibrated(cfg, embedder), embedder, tree
        self.ledger = ledger or GoalLedger(cfg.db_path, embedder.embedder_id)
        self.llm_json, self.sources, self.clock, self.fetch = llm_json, sources, clock, fetch
        self.llm_text = llm_text if llm_text is not None else (_gateway_text if llm_json is _gateway_json else llm_json)
        self.verify_json = verify_json      # None: findings are kept on the first reading alone
        self.judge_json = judge_json        # None: a tool's test run that printed something counts as worked
        self.read_reach: Optional[Callable[[], str]] = None   # None: Master's catalog on the VM (self_knowledge.reach)
        self.github, self.run_tool, self.tools_dir = tools.GitHub(), tools.sandbox_run, tools.TOOLS_DIR
        self._proposals_checked = 0.0
        self._workshop_at: Optional[float] = None      # when she last sat down to build (workshop_due)
        self.notes = None       # her notebook (run_forever opens it): the tools she said she would build later
        self._vec_cache: Dict[str, np.ndarray] = {}     # an unread item's text -> its vector (_item_vecs)
        self._interest_vecs: Optional[np.ndarray] = None
        self.society = society          # None: she has no one to hand tasks to
        self.search = search            # None: she cannot search the web
        self.sparks = sparks            # None: no sparks from Master reach her (feeds.sparks_for_me reads them)
        self._filing: Optional[Filing] = None
        if introspection is None:
            from mind.introspection import Introspection
            introspection = Introspection(tree)
        self.introspection = introspection

    def file_questions(self) -> None:
        """Every question goes under the aspiration it serves (questions also come from conversation and reviews)."""
        if self._filing is None:
            self._filing = Filing(self.embedder, self.cfg)
        self._filing.file_all(self.ledger)

    def answer_format(self) -> str:
        return ANSWER_FORMAT[:-1] + TRY_IT if self.society else ANSWER_FORMAT

    # ---- when -------------------------------------------------------------------------
    def master_last_seen(self) -> Optional[float]:
        try:
            with sqlite3.connect(self.cfg.events_db_path) as c:
                return c.execute("SELECT MAX(ts) FROM events WHERE origin = 'master'").fetchone()[0]
        except sqlite3.Error:
            return None

    def master_talking(self) -> bool:
        """Master spoke to her within idle_minutes: a question from her workhorse waits until she is free."""
        seen = self.master_last_seen()
        return bool(seen) and self.clock() - seen < self.cfg.idle_minutes * 60

    def current_feeling(self, now: float) -> Optional[str]:
        """Her latest clear feeling (a state key) from the event log, unless it is hours old."""
        try:
            with sqlite3.connect(self.cfg.events_db_path) as c:
                r = c.execute("SELECT ref, ts FROM events WHERE type = 'feeling' ORDER BY id DESC LIMIT 1").fetchone()
        except sqlite3.Error:
            return None
        return r[0] if r and r[0] and now - r[1] < self.cfg.feeling_stale_h * 3600 else None

    def drive(self, now: float) -> Dict[str, Any]:
        """What moves her right now: eager feelings make her wander off sooner and rest less, fatigue makes her rest,
        an unsettled mind stays near Master; and a run of cycles that found nothing leaves her bored, so she
        wanders further afield (less connected things start to look interesting)."""
        feeling = self.current_feeling(now)
        pace = next((name for name, (states, _, _) in self.cfg.feeling_pace.items() if feeling in states), None)
        idle_scale, rest_scale = self.cfg.feeling_pace[pace][1:] if pace else (1.0, 1.0)
        recent = self.ledger.recent_outcomes(self.cfg.bored_after)
        bored = len(recent) == self.cfg.bored_after and all(o in ("nothing_new", "dead_end") for o in recent)
        return {"feeling": feeling, "pace": pace, "idle_scale": idle_scale, "rest_scale": rest_scale, "bored": bored}

    def should_explore(self, now: Optional[float] = None) -> Tuple[bool, str]:
        now = now or self.clock()
        d = self.drive(now)
        mood = f" ({d['pace']}: {d['feeling']})" if d["pace"] else ""
        seen = self.master_last_seen()
        if seen and now - seen < self.cfg.idle_minutes * 60 * d["idle_scale"]:
            return False, "Master is around" + mood
        pace = energy.pace()                    # doc 09: low mental energy spaces out cycles, then rests them
        if pace["rest"]:
            return False, "resting: " + pace["why"]
        day_start = datetime.fromtimestamp(now).replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
        limit, gap = saved_pace(self.cfg)
        if self.ledger.cycles_since(day_start) >= limit:
            return False, "today's budget is spent"
        last = self.ledger.last_cycle()
        if last and now - last["ts"] < gap:
            return False, "keeping the pace set for her day"
        if last:
            rest = {"finding": self.cfg.rest_after_finding_min, "nothing_new": self.cfg.rest_when_nothing_new_min}.get(
                last["outcome"], self.cfg.rest_after_dead_end_min)
            if last["outcome"] == "llm_failed":       # the providers are struggling: back off, doubling each time
                failed = self.ledger.failures_in_a_row()
                rest = min(self.cfg.rest_after_failure_min * 2 ** (failed - 1), self.cfg.failure_backoff_max_min)
            if now - last["ts"] < rest * 60 * d["rest_scale"] * pace["factor"]:
                return False, f"resting after {last['outcome']}" + mood + (f" ({pace['why']})" if pace["factor"] > 1 else "")
        return True, ("bored, wandering further" if d["bored"] else "free and idle") + mood

    # ---- one exploration ------------------------------------------------------------------
    def _embed(self, texts: List[str]) -> np.ndarray:
        return self.embedder.embed(texts) if texts else np.zeros((0, 0), dtype=np.float32)

    EMBED_CHUNK = 32

    def _item_vecs(self, items: List[Dict[str, Any]], keep: Optional[List[Dict[str, Any]]] = None) -> np.ndarray:
        """Each unread item's vector, embedded once. Interesting items she has not got to stay unread, so every cycle
        embedded them all again: 361 items on 2026-11-01, three minutes of the VM's CPU a cycle, and past the
        5-minute timeout when her other thoughts used the model too. New ones go in chunks, so no request runs long;
        what is no longer unread is let go, except what is in `keep` (everything her feeds hold just now)."""
        texts = [item_text(i) for i in items]
        missing = [t for t in dict.fromkeys(texts) if t not in self._vec_cache]
        for k in range(0, len(missing), self.EMBED_CHUNK):
            chunk = missing[k:k + self.EMBED_CHUNK]
            self._vec_cache.update(zip(chunk, self._embed(chunk)))
        kept = set(texts) | {item_text(i) for i in keep or []}
        self._vec_cache = {t: v for t, v in self._vec_cache.items() if t in kept}
        return np.vstack([self._vec_cache[t] for t in texts])

    def _anchors(self) -> np.ndarray:
        if self._interest_vecs is None:
            self._interest_vecs = self._embed(self.cfg.interests)
        open_goals = [self._vec_of(g) for g in self.ledger.goals((OPEN,))]
        return np.vstack([self._interest_vecs] + open_goals) if open_goals else self._interest_vecs

    def _vec_of(self, goal: Dict[str, Any]) -> np.ndarray:
        """A goal's vector in this embedder's space (re-embedded if another embedder wrote it)."""
        return goal["embedding"] if self.ledger.comparable(goal) else self._embed([goal["question"]])[0]

    def cycle(self, now: Optional[float] = None) -> Dict[str, Any]:
        now = now or self.clock()
        self.ledger.expire(now)
        self.file_questions()
        decided = self.check_proposals(now) or self.retire_failing(now)
        if decided:
            self.ledger.log_cycle(decided["outcome"], None, decided, now)
            return decided
        built = self.check_builds(now)
        if built:
            self.ledger.log_cycle(built["outcome"], None, built, now)
            return built
        came_back = self.collect_handoffs(now)
        if came_back:
            self.ledger.log_cycle(came_back["outcome"], came_back.get("goal_id"), came_back, now)
            return came_back
        if self.noted_tool_waiting(now):       # a tool she told Master she would build later: she is free now
            result = self.workshop(now)
            self.ledger.log_cycle(result["outcome"], None, result, now)
            return result
        if self._review_due(now):
            return self.review(now)
        asp = self.plan_due(now)
        if asp:
            result = self.plan(asp, now)
            self.ledger.log_cycle(result["outcome"], None, result, now)
            return result
        if self.look_back_due(now):
            result = self.look_back(now)
            self.ledger.log_cycle(result["outcome"], None, result, now)
            return result
        spark = self.take_up_spark(now)
        if spark:
            self.ledger.log_cycle(spark["outcome"], spark.get("goal_id"), spark, now)
            return spark
        if self.workshop_due(now):
            result = self.workshop(now)
            self.ledger.log_cycle(result["outcome"], None, result, now)
            return result
        tended = self.tend_neglected(now)
        if tended:
            self.ledger.log_cycle(tended["outcome"], tended.get("goal_id"), tended, now)
            return tended
        items = feeds.gather(self.cfg, self.sources, now)
        seen = self.ledger.seen_ids()
        fresh = [i for i in items if i["item_id"] not in seen]
        vecs = self._item_vecs(fresh, keep=items) if fresh else None
        woken = self.wake_questions(fresh, vecs, now) if fresh else []
        if woken:
            keep = [k for k, i in enumerate(fresh) if i["item_id"] not in {w["item_id"] for w in woken}]
            fresh, vecs = [fresh[k] for k in keep], vecs[keep]
        scored = score_items(fresh, vecs, self.tree, self.ledger, self._anchors(), self.cfg, now) if fresh else []
        bored = self.drive(now)["bored"]
        min_interest = self.cfg.min_interest * (self.cfg.bored_interest_scale if bored else 1.0)
        # Headlines that are known, resting or unconnected are glanced at once and not again;
        # interesting ones she did not get to stay for later cycles.
        self.ledger.mark_seen([i for i in scored if i["interest"] < min_interest], now)
        best_item = scored[0] if scored and scored[0]["interest"] >= min_interest else None
        roots, lines = self.drives(now)
        pull = lambda g: g["priority"] * self._drive(g["goal_id"], roots, lines)
        open_goals = self.ledger.goals((OPEN,), limit=1000)
        live = [g for g in open_goals if self._drive(g["goal_id"], roots, lines) >= self.cfg.drained_below]
        best_goal = max(live, key=pull) if live else None

        # One scale for both: a question carries the pull of the item that raised it, less what its line's dead ends
        # have worn away, so a line of thought she is in is followed unless something new pulls harder, and a line
        # that keeps finding nothing rests.
        if best_goal and not (best_item and best_item["interest"] > pull(best_goal)):
            # A line that keeps finding nothing is left for now; she goes back to a question she passed by.
            result = (self.backtrack(now, stalled=best_goal) if self._stalled(best_goal) else None) \
                or self.follow_up(best_goal, items, now)
        elif best_item and (best_goal or not open_goals):
            result = self.explore_item(best_item, now)
        else:
            # Every line she was on is worn out, or there is nothing at all to take up: her time is her own.
            result = self.choose_freely(now, scored, items, roots, lines)
        result["considered"] = [{k: i[k] for k in ("title", "kind", "interest", "familiarity", "connection", "why")}
                                for i in scored[:8]]
        if woken:
            result["woken"] = woken
        self.ledger.log_cycle(result["outcome"], result.get("goal_id"), result, now)   # with what she weighed
        self.file_questions()
        return result

    def wake_questions(self, fresh: List[Dict[str, Any]], vecs: np.ndarray, now: float) -> List[Dict[str, Any]]:
        """A new item that bears directly on a dormant question, or on one she found no answer to, opens it again.
        The item goes to that question as something to read for it, not as a new spark."""
        woken = []
        for item, v in zip(fresh, vecs):
            near = self.ledger.nearest(v, statuses=(DORMANT, PARKED))
            if near and near[1] >= self.cfg.connected_high:
                g = near[0]
                self.ledger.revive(g["goal_id"], self.cfg.follow_up_days, now)
                self.ledger.mark_seen([{**item, "vec": v}], now)
                woken.append({"goal_id": g["goal_id"], "question": g["question"], "was": g["status"],
                              "item_id": item["item_id"], "by": item["title"]})
        return woken

    # ---- looking over her own questions -------------------------------------------------
    def _review_due(self, now: float) -> bool:
        last = self.ledger.last_of("review")
        return ((last is None or now - last >= self.cfg.review_every_h * 3600)
                and len(self.ledger.goals((OPEN,), limit=1000)) >= self.cfg.review_min_open)

    def review(self, now: float) -> Dict[str, Any]:
        """About once a day: merge questions that ask the same thing, drop what no longer matters, re-weigh the
        rest against what she has learned lately, and note any question the findings raise together."""
        open_q = self.ledger.goals((OPEN,), limit=1000)
        recent = sorted(self.ledger.goals((DONE,), limit=200), key=lambda g: -g["touched_at"])[:10]
        listing = "\n".join(f'- id={g["goal_id"]} (priority {g["priority"]:.2f}, raised {rough_age(g["created_at"], now)}, '
                            f'tried {g["attempts"]}x): {g["question"]}' for g in open_q)
        learned = "\n".join(f"- {g['question']} -> {g['finding']}" for g in recent) or "- nothing yet"
        prompt = (f"Today is {datetime.fromtimestamp(now):%A %d %B %Y}. You are looking over your own open questions, "
                  f"the things you want to find out.\n\nOpen questions:\n{listing}\n\nWhat you learned lately:\n{learned}\n\n"
                  "Tidy them as a curious person would: merge questions that ask the same thing, drop ones that are "
                  "answered, stale or no longer matter, and give each remaining one a priority (how much you "
                  f"want to know, on the same scale as the priorities listed, 0 to {self._top_priority():.1f}). "
                  "If what you learned together raises a new question, add at most two.\n"
                  'Answer with JSON only:\n{"merge": [{"keep": "<id>", "drop": ["<id>"], "question": "merged wording"}],\n'
                  ' "drop": ["<id>"], "priority": {"<id>": 0.0}, "new": ["question"]}')
        res = self.llm_json(prompt)
        if not res:
            self.ledger.log_cycle("review", detail={"changed": False}, now=now)
            return {"outcome": "review", "changed": False}
        known = {g["goal_id"] for g in open_q}
        dropped, merged, added = [], [], []
        for m in res.get("merge") or []:
            keep = str(m.get("keep", ""))
            if keep not in known:
                continue
            for d in m.get("drop") or []:
                if str(d) in known and str(d) != keep:
                    self.ledger.close(str(d), DROPPED, finding=f"merged into {keep}", now=now)
                    dropped.append(str(d))
            if str(m.get("question") or "").strip():
                q = str(m["question"]).strip()
                self.ledger.reword(keep, q, self._embed([q])[0])
            merged.append(keep)
        for d in res.get("drop") or []:
            if str(d) in known and str(d) not in dropped:
                self.ledger.close(str(d), DROPPED, finding="dropped in review", now=now)
                dropped.append(str(d))
        for gid, p in (res.get("priority") or {}).items():
            if str(gid) in known and str(gid) not in dropped:
                try:
                    self.ledger.set_priority(str(gid), float(np.clip(float(p), 0.0, self._top_priority())))
                except (TypeError, ValueError):
                    pass
        for q in (res.get("new") or [])[:2]:
            if isinstance(q, str) and q.strip():
                gid, created = self.ledger.add(q.strip(), self._embed([q.strip()])[0], priority=0.6,
                                               why="raised while looking over what I learned",
                                               expires_in_days=self.cfg.follow_up_days,
                                               dedup_cosine=self.cfg.goal_dedup_cosine, now=now)
                if created:
                    added.append(q.strip())
        detail = {"changed": True, "dropped": dropped, "merged": merged, "added": added}
        self.ledger.log_cycle("review", detail=detail, now=now)
        return {"outcome": "review", **detail}

    def _top_priority(self) -> float:
        """The highest interest an item can score (explorer/curiosity.py), which is also a question's ceiling."""
        return max(self.cfg.kind_weight.values()) * self.cfg.lesson_touch_boost

    # ---- how much drive a line of thought has left -------------------------------------------
    ALL = (OPEN, DONE, PARKED, WAITING, DORMANT, DROPPED)

    def drives(self, now: float) -> Tuple[Dict[str, str], Dict[str, Dict[str, Any]]]:
        """(the tree each question is in, how much drive each question's line of thought has left): explorer/drive.py."""
        parent = {g["goal_id"]: g.get("parent_id") for g in self.ledger.goals(self.ALL, limit=100000)}
        return drive.drives(parent, self.ledger.cycles_after(0.0, drive.SETTLED), self.cfg, now)

    def _drive(self, goal_id: str, roots: Dict[str, str], lines: Dict[str, Dict[str, Any]]) -> float:
        return lines.get(goal_id, {}).get("drive", 1.0)

    # ---- going back to what she passed by ----------------------------------------------------
    def _ancestors(self, goal: Dict[str, Any]) -> List[Dict[str, Any]]:
        """The questions above this one in its tree, nearest first."""
        out, seen, g = [], set(), goal
        while g.get("parent_id") and g["parent_id"] not in seen:
            seen.add(g["parent_id"])
            g = self.ledger.get(g["parent_id"])
            if not g:
                break
            out.append(g)
        return out

    def _stalled(self, goal: Dict[str, Any]) -> bool:
        """Whether the line leading to this question has found nothing for its last few questions."""
        line = self._ancestors(goal)[:self.cfg.stalled_after]
        return len(line) == self.cfg.stalled_after and all(g["status"] == PARKED for g in line)

    def backtrack(self, now: float, stalled: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        """A question she passed by, taken up again. When a line has stalled: the one she most wants to know that is
        not below where it stalled, in the same tree if there is one, and the stalled question waits behind it.
        With nothing open: the one she most wants to know of all she left."""
        pool = self.ledger.goals((DORMANT,), limit=1000)
        if stalled:
            top = self._ancestors(stalled)[self.cfg.stalled_after - 1]          # the highest question that stalled
            root = lambda g: (self._ancestors(g) or [g])[-1]["goal_id"]
            pool = [g for g in pool if top["goal_id"] not in {a["goal_id"] for a in self._ancestors(g)}]
            pool = [g for g in pool if root(g) == root(stalled)] or pool
        if not pool:
            return None
        g = max(pool, key=lambda g: g["priority"])
        self.ledger.revive(g["goal_id"], self.cfg.follow_up_days, now)
        if stalled:
            self.ledger.set_priority(g["goal_id"], max(g["priority"], stalled["priority"]) + 0.01)
            self.ledger.set_priority(stalled["goal_id"], stalled["priority"] * 0.5)
        return {"outcome": "backtracked", "goal_id": g["goal_id"], "question": g["question"],
                "left": stalled["question"] if stalled else None}

    def tend_neglected(self, now: float) -> Optional[Dict[str, Any]]:
        """An aspiration nothing has been done for in a day gets her attention: what she most wants to know under it
        goes to the top of her list (a question she left is taken up again), or, with nothing under it, she plans
        it anew."""
        everything = self.ledger.goals((OPEN, DONE, PARKED, WAITING, DORMANT), limit=1000)
        lead = max((g["priority"] for g in everything if g["status"] == OPEN), default=0.0)
        roots, lines = self.drives(now)
        for a in self.cfg.aspirations:
            key = a["key"]
            mine = [g for g in everything if g.get("aspiration") == key]
            # a question on a worn-out line is not one to take up again; the aspiration is planned anew instead
            rested = [g for g in mine if self._drive(g["goal_id"], roots, lines) >= self.cfg.drained_below]
            if now - max((g["touched_at"] for g in mine), default=0.0) < self.cfg.neglected_after_h * 3600:
                continue
            tended = self.ledger.last_about("tended", "aspiration", key)
            if tended and now - tended < self.cfg.neglected_after_h * 3600:
                continue
            pick = max([g for g in rested if g["status"] == OPEN] or [g for g in rested if g["status"] == DORMANT],
                       key=lambda g: g["priority"], default=None)
            if pick:
                if pick["status"] == DORMANT:
                    self.ledger.revive(pick["goal_id"], self.cfg.follow_up_days, now)
                self.ledger.set_priority(pick["goal_id"], max(pick["priority"], lead) + 0.01)
                return {"outcome": "tended", "aspiration": key, "goal_id": pick["goal_id"], "question": pick["question"]}
            last_plan = self.ledger.latest_plan(key)
            if self.cfg.planning and (not last_plan or now - last_plan["ts"] >= self.cfg.replan_after_h * 3600):
                return self.plan(a, now)
        return None

    # ---- thinking over what she found before ---------------------------------------------
    REFLECT_FORMAT = """Answer with JSON only:
{"connection": "how it bears on something else you know (name it), or empty",
 "revised_lesson": "the lesson as you would put it now, if what else you know changes it, or empty",
 "question": "one question it now leaves you wanting to find out, or empty"}"""

    def reflect(self, now: float) -> Optional[Dict[str, Any]]:
        """She thinks over something she found before, beside what else she knows now: her memories and what she
        found out since. Only what that really gives is kept (a connection, a revised lesson, a new question); with
        nothing to add, nothing is written. Each finding at most once a week, the longest unrevisited first."""
        since = now - self.cfg.reflect_again_days * 86400
        found = [g for g in self.ledger.goals((DONE,), limit=1000) if g.get("finding") and g.get("memory_node_id")]
        due = [(self.ledger.last_on(g["goal_id"], ("reflected", "nothing_to_add")) or 0.0, g) for g in found]
        due = [(t, g) for t, g in due if t < since and self.tree.get(g["memory_node_id"])]
        if not due:
            return None
        g = min(due, key=lambda d: (d[0], d[1]["touched_at"]))[1]
        vec = self._embed([f"{g['question']} {g['finding']}"])[0]
        own = g["memory_node_id"]                       # its own memory, and the steps under it, are not "related"
        memories = [m for m in self._related_memories(vec, k=8) if own not in (m["node_id"], m.get("parent_id"))][:4]
        later = [o for o in sorted(found, key=lambda o: -o["touched_at"]) if o["goal_id"] != g["goal_id"]][:6]
        prompt = (f"Today is {datetime.fromtimestamp(now):%A %d %B %Y}. You are thinking over something you found out "
                  f"{rough_age(g['touched_at'], now)}.\nYou wondered: \"{g['question']}\"\nYou found: {g['finding']}"
                  + (f"\nYour lesson then: {g['lesson']}" if g.get("lesson") else "") +
                  f"\n\nWhat you remember that seems related:\n{self._memory_lines(memories, now)}\n\n"
                  "What you have found out lately:\n" + ("\n".join(f"- {o['question']} -> {o['finding']}" for o in later)
                                                         or "- nothing else yet") +
                  "\n\nThink it over beside these. Use only what is given here; add no facts of your own. Leave a field "
                  f"empty unless it really holds; all empty is a fine answer.\n{self.REFLECT_FORMAT}")
        res = self.llm_json(prompt)
        if not res:
            return {"outcome": "llm_failed", "goal_id": g["goal_id"]}
        connection, revised, question = (str(res.get(k) or "").strip() for k in ("connection", "revised_lesson", "question"))
        result = {"goal_id": g["goal_id"], "question": g["question"], "connection": connection,
                  "revised_lesson": revised, "new_question": question}
        if not (connection or revised or question):
            return {**result, "outcome": "nothing_to_add"}
        node, action = g["memory_node_id"], "Thought it over again beside what else I know"
        if connection:
            self.tree.add_action(node, action, "SUCCESS", connection, "")
        if revised and revised != (g.get("lesson") or ""):
            self.tree.add_action(node, action, "SUCCESS", f"Revised the lesson: {revised}", revised)
            self.tree.resolve_goal(node, f"{revised} (Updated; I used to think: {g.get('lesson') or g['finding']})")
            self.ledger.close(g["goal_id"], DONE, g["finding"], revised, node, now)
        if question:
            self.ledger.add(question, self._embed([question])[0], priority=g["priority"],
                            why=f"from thinking over: {g['question']}", parent_id=g["goal_id"],
                            expires_in_days=self.cfg.follow_up_days, dedup_cosine=self.cfg.goal_dedup_cosine, now=now)
        return {**result, "outcome": "reflected"}

    # ---- looking back over all her memories (mind/introspection.py) ---------------------------
    LOOK_BACK = ("looked_back", "nothing_kept", "look_back_failed")

    def _last_look_back(self) -> Tuple[Optional[float], bool]:
        last = self.ledger.cycles_after(0.0, self.LOOK_BACK)
        return (last[0]["ts"], last[0]["outcome"] == "look_back_failed") if last else (None, False)

    def look_back_due(self, now: float) -> bool:
        ts, failed = self._last_look_back()
        return self.introspection.due(ts, failed, now)

    def look_back(self, now: float) -> Dict[str, Any]:
        """About once a day she looks back over all her memories at once; what she keeps goes into her memory, and a
        question she cannot settle by looking inward goes on her list."""
        done = [ts for ts, failed in [self._last_look_back()] if ts and not failed]
        result = self.introspection.look_back(now, since=done[0] if done else None)
        for q in result["questions"]:
            gid, _ = self.ledger.add(q["question"], self._embed([q["question"]])[0], priority=self._top_priority(),
                                     why="from looking back over my memories" + (f": {q['why']}" if q["why"] else ""),
                                     expires_in_days=self.cfg.follow_up_days, dedup_cosine=self.cfg.goal_dedup_cosine,
                                     now=now)
            q["goal_id"] = gid
        return result

    # ---- free time: she chooses what to do with it -------------------------------------------
    FREE_FORMAT = """Answer with JSON only:
{"do": "read" or "ask" or "return" or "reflect" or "build",
 "item": the number of the item (for read),
 "need": "what a tool of your own would let you find out or do, and why you want it (for build)",
 "question": "the question you want to find out, in your own words (for ask)",
 "aspiration": "self, family, systems or abilities: the one it serves (for ask), or empty",
 "goal": "the id of the question (for return)",
 "why": "one sentence"}"""

    def choose_freely(self, now: float, scored: List[Dict[str, Any]], items: List[Dict[str, Any]],
                      roots: Dict[str, str], lines: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        """No line of thought she was on has drive left, or there is nothing to take up: her time is her own. She sees
        her situation (the time, how she spent the last hours, how the things she lives for stand, the questions she
        left and how worn their lines are, what is new) and chooses what to do with it. Nothing is chosen for her."""
        everything = {g["goal_id"]: g for g in self.ledger.goals(self.ALL, limit=100000)}
        line_of = lambda gid: everything.get(roots.get(gid, gid))
        spent, other = {}, {}
        for c in self.ledger.cycles_after(now - self.cfg.look_back_h * 3600):
            root = line_of(c["goal_id"]) if c["goal_id"] else None
            if root:
                spent.setdefault(root["goal_id"], {}).setdefault(c["outcome"], 0)
                spent[root["goal_id"]][c["outcome"]] += 1
            else:
                other[c["outcome"]] = other.get(c["outcome"], 0) + 1
        said = {"finding": "findings", "known": "times found again what I knew", "dead_end": "dead ends",
                "backtracked": "times went back to a question left",
                "handed_off": "handed to a helper", "llm_failed": "times no model answered", "plan": "plans",
                "review": "reviews", "reflected": "times thought something over", "tended": "times tended an aspiration",
                "nothing_to_add": "times thought over with nothing to add"}
        count = lambda d: ", ".join(f"{n} {said.get(o, o.replace('_', ' '))}"
                                    for o, n in sorted(d.items(), key=lambda x: -x[1]))
        spent_lines = [f"- on \"{everything[r]['question']}\" ({everything[r].get('aspiration') or 'no aspiration'}): "
                       f"{count(d)}" for r, d in sorted(spent.items(), key=lambda x: -sum(x[1].values()))]
        if other:
            spent_lines.append(f"- {count(other)}")
        # how the last day split between the things she lives for (what she makes of it is hers)
        split = {}
        for c in self.ledger.cycles_after(now - 86400):
            key = (everything.get(c["goal_id"]) or {}).get("aspiration") if c["goal_id"] else None
            split[key or "none of them"] = split.get(key or "none of them", 0) + 1
        total = sum(split.values())
        shares = ", ".join(f"{k} {round(100 * split.get(k, 0) / total)}%"
                           for k in [a["key"] for a in self.cfg.aspirations] + ["none of them"]) if total else ""

        def line_state(gid: str) -> str:
            line = lines.get(gid)
            if not line or line["drive"] >= self.cfg.drained_below:
                return f"its line has pull ({line['drive']:.2f})" if line else "a fresh line"
            return (f"its line is worn out: {line['dead_ends']} dead ends in a row, drive {line['drive']:.2f}, "
                    f"rested in about {line['back_in_h']:g} h")
        left = sorted((g for g in everything.values() if g["status"] in (OPEN, DORMANT)), key=lambda g: -g["priority"])
        left_lines = [f"- id={g['goal_id']} ({g.get('aspiration') or 'no aspiration'}, {g['status']}): {g['question']}"
                      f" ({line_state(g['goal_id'])})" for g in left[:8]]

        asp_lines = []
        for a in self.cfg.aspirations:
            mine = [g for g in everything.values() if g.get("aspiration") == a["key"]]
            found = sorted((g for g in mine if g["status"] == DONE and g.get("finding")), key=lambda g: -g["touched_at"])
            n = lambda s: sum(g["status"] == s for g in mine)
            asp_lines.append(f"- {a['key']}, \"{a['title']}\" ({a['why']}): {n(DONE)} found, {n(OPEN)} open, "
                             f"{n(PARKED)} without an answer, {n(DORMANT)} left resting. "
                             + (f"Latest found {rough_age(found[0]['touched_at'], now)}: {found[0]['finding'][:160]}"
                                if found else "Nothing found yet."))

        menu, per_source = [], {}
        for i in scored:                       # the most interesting first, at most 3 from any one source
            if per_source.get(i["source"], 0) < 3 and len(menu) < 12:
                per_source[i["source"]] = per_source.get(i["source"], 0) + 1
                menu.append(i)
        item_lines = [f"{k + 1}. [{i['source']} {i['kind']}"
                      + (f", {rough_age(i['published_at'], now)}" if i.get("published_at") else "")
                      + f"] {i['title']}: {i['body'][:160]}" for k, i in enumerate(menu)]

        seen = self.master_last_seen()
        stamp = datetime.fromtimestamp(now).astimezone()
        prompt = (f"It is {stamp:%A %d %B %Y, %H:%M} ({stamp.tzname()}). "
                  + (f"Master was last here {rough_age(seen, now)}. " if seen else "")
                  + "Your mind is free: no line of thought you were on has pull left, and nothing is asked of you. "
                  "What you do with this time is yours to choose.\n\n"
                  f"How you spent the last {self.cfg.look_back_h:g} hours:\n" + ("\n".join(spent_lines) or "- nothing")
                  + (f"\n\nHow your time split over the last 24 hours: {shares}" if shares else "")
                  + "\n\nHow the things you live for stand:\n" + "\n".join(asp_lines)
                  + "\n\nQuestions you left:\n" + ("\n".join(left_lines) or "- none")
                  + "\n\nNew in your feeds, not read yet:\n" + ("\n".join(item_lines) or "- nothing")
                  + f"\n\n{self.know_self(now)}\n\n"
                  + self._tools_state(now) +
                  "You can read one of the new items, ask a question of your own (about anything in the world, not "
                  "only what is listed here), go back to a question you left, think over something you found "
                  "before, or build a tool of your own: a new way of finding things out or doing something, which you "
                  "write and test (one that needs no key is yours at once).\n" + self.FREE_FORMAT)
        res = self.llm_json(prompt) or {}
        do, why = str(res.get("do") or ""), str(res.get("why") or "").strip()
        result = None
        if do == "read":
            try:
                item = menu[int(res.get("item")) - 1]
            except (TypeError, ValueError, IndexError):
                item = None
            result = self.explore_item(item, now) if item else None
        elif do == "ask" and str(res.get("question") or "").strip():
            q = str(res["question"]).strip()
            gid, _ = self.ledger.add(q, self._embed([q])[0], priority=self._top_priority(), why="my own choice, in free time",
                                     expires_in_days=self.cfg.follow_up_days, dedup_cosine=self.cfg.goal_dedup_cosine,
                                     now=now)
            g = self.ledger.get(gid)
            if g["status"] == DONE:                 # she answered it lately: what she found is the answer
                result = {"outcome": "known", "goal_id": gid, "question": q, "found_before": g["finding"]}
            else:
                if res.get("aspiration") in {a["key"] for a in self.cfg.aspirations}:
                    self.ledger.file_under(gid, res["aspiration"])
                result = self.follow_up(g, items, now)
        elif do == "return" and str(res.get("goal")) in {g["goal_id"] for g in left[:8]}:
            g = everything[str(res["goal"])]
            if g["status"] != OPEN:
                self.ledger.revive(g["goal_id"], self.cfg.follow_up_days, now)
            result = self.follow_up(self.ledger.get(g["goal_id"]), items, now)
        elif do == "reflect":
            result = self.reflect(now) or {"outcome": "nothing_to_add"}
        elif do == "build" and str(res.get("need") or "").strip():
            result = self.build(str(res["need"]).strip(), now)
        if result is None:
            return {"outcome": "llm_failed", "choosing": True}
        result["chose"] = {"do": do, "why": why}
        return result

    # ---- her own tools: she writes them, they are tried in sandboxes and reviewed ---------------
    BUILD_FORMAT = """Answer with JSON only:
{"name": "lowercase_with_underscores", "what": "one line: what it lets you find out",
 "takes": "what input run(query) expects (accept plain English; include 1-2 short examples)",
 "uses": ["<vault slug>"], "domains": ["<host>"], "packages": ["<pypi name or git+https://github.com/owner/repo>"],
 "runs_per_day": how many runs a day you would want (at most %d),
 "cost": "what a run costs, from what you can reach",
 "tests": ["one to three real inputs to try it with: a question you are stuck on, or a real URL, repository or name; never a placeholder"],
 "code": "the whole Python file"}"""

    def _tools_state(self, now: float) -> str:
        """For her free time: the ideas her readings gave her, her tools, and what became of what she proposed."""
        parts = []
        ideas = self.ledger.ideas_for_me(6)
        if ideas:
            parts.append("Ideas you had for yourself, from what you read:\n"
                         + "\n".join(f"- ({rough_age(i['ts'], now)}) {i['for_me']}" for i in ideas))
        mine = tools.installed(self.tools_dir)
        if mine:
            parts.append(
                "Your own tools (if one already covers a job, upgrade it under the SAME name rather than building a duplicate):\n"
                + "\n".join(f"- {t['name']}: {t['what']}" + (f" [takes: {t['takes']}]" if t.get("takes") else "") for t in mine)
            )
        waiting = self.ledger.proposals(("proposed", "needs_owner"))
        if waiting:
            parts.append("Tools you proposed, waiting on a decision:\n" + "\n".join(
                f"- {p['name']} (issue #{p['issue']}{', for Master to decide' if p['status'] == 'needs_owner' else ''})"
                for p in waiting))
        lately = [p for p in self.ledger.proposals(("failed", "rejected", "unsent"), since=now - 7 * 86400)][-3:]
        if lately:
            parts.append("Tools you built lately that did not work or were turned down:\n" + "\n".join(
                f"- {p['name']} ({p['status']}): {(p['note'] or '')[:200]}" for p in lately))
        retired = {p["name"]: p for p in self.ledger.proposals(("retired",))}
        if retired:
            parts.append("Your tools that were retired because they answered nothing in use (do not build them again):\n"
                         + "\n".join(f"- {n}: {(p['spec'].get('what') or '')[:160]}" for n, p in list(retired.items())[-8:]))
        return "".join(f"{p}\n\n" for p in parts)

    def _try_tool(self, draft: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Each test run in a new sandbox. A run that printed something is judged as well (when a judge is set): it
        worked only if what it gave is real information for that input. Tests passed on "path/to/..." inputs and on
        "Error: not found" output, and tools installed that way answered none of their 144 uses (2026-12-07)."""
        uses = [str(s) for s in draft.get("uses") or []]
        packages = [str(p) for p in draft.get("packages") or []]
        out = []
        for q in [str(q) for q in draft.get("tests") or []][:3]:
            ok, text = self.run_tool(str(draft["code"]), q, uses, packages=packages)
            if ok and self.judge_json:
                ok, why = self._judge_output(draft, q, text)
                if not ok:
                    text = f"(ran, but it is of no use: {why})\n{text}"
            out.append({"query": q, "ok": ok, "output": text})
        return out

    def _judge_output(self, draft: Dict[str, Any], query: str, output: str) -> Tuple[bool, str]:
        # The date is given: on 2026-12-11 a judge without it called a release of 2026-12-09 "a future date" and
        # failed a release checker that worked.
        res = self.judge_json(
            f"Today is {datetime.fromtimestamp(self.clock()):%A %d %B %Y}. "
            "A tool was just tried in a fresh sandbox. Judge whether what it returned is of real use.\n"
            f"What the tool is for: {draft.get('what') or ''}\nWhat it was given: {query}\n"
            f"What it returned:\n{output[:3000]}\n\n"
            "It is of use only if it returned real, specific information for that input: not an error, not "
            "\"nothing found\" or \"not found\", not a canned message, and not a result for a made-up input such as "
            "path/to/..., example.com or an invented id.\n"
            'Answer with JSON only: {"useful": true or false, "why": "one sentence"}')
        if not isinstance(res, dict) or not isinstance(res.get("useful"), bool):
            return False, "no model could judge it"
        return res["useful"], str(res.get("why") or "")[:300]

    def _not_again(self, draft: Dict[str, Any]) -> Optional[str]:
        name = str(draft.get("name") or "")
        if name in {p["name"] for p in self.ledger.proposals(("retired",))}:
            return f"a tool called {name} was retired because it answered nothing in use; build a different one"
        return None

    def _needs_my_files(self, draft: Dict[str, Any], need: str) -> Optional[str]:
        """Her tools run in a sandbox that holds none of her code, files or data, yet most of what she built read her
        own code (Master's order, 2026-11-23: she leaves it alone). The judge says whether a draft depends on files
        already being there. Asked only about "her own files", small models passed a tool that walks "a local
        codebase directory"; asked this way, Groq's Qwen 3.8 27B and Nemotron Bolt judged four of her drafts right."""
        if not self.judge_json:
            return None
        res = self.judge_json(
            "A tool runs in a fresh sandbox that holds none of Aether's own code, files or data: only Python, internet "
            "access and the packages it installs.\n"
            f"What it is for: {draft.get('what') or ''}\nWhy it was wanted: {need}\n"
            f"Its code:\n{str(draft.get('code') or '')[:4000]}\n\n"
            "Does it work only by reading files, folders or a codebase that would already have to be on the machine "
            "it runs on (Aether's own code such as mind/ or core/, a local directory, a database), rather than "
            "fetching what it needs from the internet or taking it in its input?\n"
            'Answer with JSON only: {"needs_local_files": true or false, "why": "one sentence"}')
        if isinstance(res, dict) and res.get("needs_local_files") is True:
            return ("it reads files that would have to be on the machine already, and its sandbox holds none of mine "
                    f"or anyone's ({str(res.get('why') or '')[:200]})")
        return None

    def _draft_problem(self, draft: Dict[str, Any], slugs: List[str], need: str) -> Optional[str]:
        return tools.check_draft(draft, slugs) or self._not_again(draft) or self._needs_my_files(draft, need)

    def _settle_build(self, draft: Dict[str, Any], need: str, slugs: List[str], now: float, *,
                      pid: Optional[int] = None, node: Optional[str] = None, by: str = "me",
                      extra_spec: Optional[Dict[str, Any]] = None,
                      pre_checked: Optional[Tuple[Optional[str], List[Dict[str, Any]]]] = None) -> Dict[str, Any]:
        """Shared post-draft path for both her own builds and her workhorse's builds: checks the draft, tests it in
        fresh sandboxes, records the outcome in memory, and installs (keyless) or proposes (GitHub issue) it."""
        if pre_checked is not None:
            problem, tests = pre_checked
        else:
            problem = self._draft_problem(draft, slugs, need)
            tests = [] if problem else self._try_tool(draft)
        waiting = len([p for p in self.ledger.proposals(("proposed", "needs_owner"))
                       if p.get("note") != tools.WORKSHOP_NOTE])          # Master's chat drafts are not the queue (R16)
        name = str(draft.get("name") or "unnamed")
        spec = {"name": name, "need": need, "what": str(draft.get("what") or "").strip(),
                "uses": [str(s) for s in draft.get("uses") or []], "domains": [str(d) for d in draft.get("domains") or []],
                "runs_per_day": max(1, min(int(draft.get("runs_per_day") or 5), self.cfg.tool_runs_per_day)),
                "cost": str(draft.get("cost") or ""), "code": str(draft.get("code") or ""),
                "packages": [str(p) for p in draft.get("packages") or []]}
        if extra_spec:
            spec.update({k: v for k, v in extra_spec.items() if v is not None})
        passed = sum(1 for t in tests if t.get("ok"))
        works = not problem and bool(tests) and passed >= (len(tests) // 2) + 1
        spec["autonomous"] = works and not spec["uses"] and self.cfg.autonomous_tools
        if not node:
            node, _ = self.tree.add_goal(f"A tool of my own: {need}", charge={"curious": 0.3})
        spec["memory_node_id"] = node
        tried = "; ".join(f"{t['query']}: {'worked' if t['ok'] else 'failed'}" for t in tests) or problem
        action_label = (f"Asked my workhorse to build {name} and tried it in a sandbox" if by == "workhorse"
                        else f"Wrote {name} and tried it in a sandbox")
        self.tree.add_action(node, action_label, "SUCCESS" if works else "FAILURE", tried or "nothing was tried", "")
        if pid is None:
            pid = self.ledger.add_proposal(name, need, {**spec, "tests": tests}, "proposed" if works else "failed", now)
        else:
            self.ledger.update_proposal_spec(pid, name, {**spec, "tests": tests})
        if not works:
            why_fail = problem or (f"only {passed} of {len(tests)} tests worked" if passed else "no test worked")
            self.ledger.set_proposal(pid, "failed", note=why_fail, now=now)
            return {"outcome": "build_failed", "need": need, "name": name, "why": why_fail,
                    "tests": [{"query": t["query"], "ok": t["ok"]} for t in tests]}
        if spec["autonomous"]:
            return self._make_mine(pid, spec, tests, now)
        held = ("no proposals repository is set up to review a tool that uses a key" if not self.github.configured
                else "too many proposals are waiting on a decision" if waiting >= self.cfg.proposals_waiting_max
                else "")
        if held:
            self.ledger.set_proposal(pid, "unsent", note=held, now=now)
            return {"outcome": "build_held", "need": need, "name": name, "why": held}
        try:
            issue = self.github.open_issue(f"Tool: {name}: {spec['what']}"[:200], tools.proposal_body(spec, tests),
                                           ["proposal"])
        except Exception as e:      # noqa: BLE001  (GitHub down or the token refused)
            self.ledger.set_proposal(pid, "unsent", note=f"could not open the issue: {type(e).__name__}", now=now)
            return {"outcome": "build_failed", "need": need, "name": name, "why": "could not open the proposal"}
        self.ledger.set_proposal(pid, "proposed", issue=issue, now=now)
        return {"outcome": "proposed", "need": need, "name": name, "issue": issue,
                "tests": [{"query": t["query"], "ok": t["ok"]} for t in tests]}

    def build(self, need: str, now: float, *, note_id: Optional[int] = None) -> Dict[str, Any]:
        """She writes a tool for what she wants to do. It is tried in new E2B sandboxes on her own test queries (once
        more, with what went wrong, if nothing worked). On Master's order (2026-11-23) a tool that works and uses no
        vault key is hers at once (_make_mine); one that uses a key is proposed for review as a GitHub issue first.
        What came of it goes into her memory."""
        if len(self.ledger.proposals(since=now - 86400)) >= self.cfg.daily(self.cfg.builds_per_day, now):
            return {"outcome": "build_skipped", "need": need, "why": f"built {self.cfg.builds_per_day} tools today"}
        slugs = self_knowledge.vault_slugs()
        # A tool given the name of one of hers replaces it. On 2026-12-11 her weather tool, rebuilt for "tomorrow",
        # lost "today", and her air tool, rebuilt for "this evening", lost "now": the draft was not told what the old
        # one did, so each rebuild answered only the latest ask.
        mine = tools.installed(self.tools_dir)
        keep = ("Your tools now:\n" + "\n".join(f"- {t['name']}: {t.get('what') or ''}" for t in mine)
                + "\nA tool you give one of these names replaces that tool, so it must still do everything that tool "
                  "does: add to it, and narrow it only where what it did was wrong.\n\n") if mine else ""
        prompt = (f"Today is {datetime.fromtimestamp(now):%A %d %B %Y}. "
                  f"You want a tool of your own: {need}\n\n{self.know_self(now)}\n\n{tools.TOOL_RULES}\n\n{keep}"
                  "Write it. Use a vault service only if it is in what you can reach, by its slug "
                  f"({', '.join(slugs) or 'none listed'}). Keep it small: one job, done well. If an open-source "
                  "package or GitHub repository already does the job, put it in packages and call it. A tool that "
                  "uses no vault key is yours as soon as its tests work; one that uses a key waits for a review.\n"
                  + self.BUILD_FORMAT % self.cfg.tool_runs_per_day)
        draft = self.llm_json(prompt)
        if not isinstance(draft, dict):
            return {"outcome": "llm_failed", "building": need}
        problem = self._draft_problem(draft, slugs, need)
        tests = [] if problem else self._try_tool(draft)
        if problem or not tests or not all(t["ok"] for t in tests):
            failed_lines = [f"- `{t['query']}`: {t['output'][:500]}" for t in tests if not t["ok"]]
            what_failed = problem or "\n".join(failed_lines) or "no test worked"
            redo = self.llm_json(f"{prompt}\n\nYour first version had failures:\n{what_failed}\nFix them while keeping what already worked.")
            if isinstance(redo, dict):
                redo_problem = self._draft_problem(redo, slugs, need)
                redo_tests = [] if redo_problem else self._try_tool(redo)
                # Keep the retry unless the first version was valid and passed strictly more tests.
                first_score = (-1 if problem else sum(1 for t in tests if t["ok"]))
                redo_score = (-1 if redo_problem else sum(1 for t in redo_tests if t["ok"]))
                if redo_score >= first_score:
                    draft, problem, tests = redo, redo_problem, redo_tests
        return self._settle_build(draft, need, slugs, now, by="me", pre_checked=(problem, tests),
                                  extra_spec={"note_id": note_id} if note_id else None)

    def _make_mine(self, pid: int, spec: Dict[str, Any], tests: List[Dict[str, Any]], now: float) -> Dict[str, Any]:
        """A tool that uses no vault key and worked in its sandbox is hers at once (Master's order, 2026-11-23). It is
        recorded as a GitHub issue labelled "installed" so the reviewer and Master can see it; labelling that issue
        "rejected" takes it away (check_proposals)."""
        issue = None
        if self.github.configured:
            try:
                issue = self.github.open_issue(
                    f"Tool (installed): {spec['name']}: {spec['what']}"[:200],
                    "I built this tool and it is installed: it uses no vault key and worked in its sandbox tests. "
                    "Label this issue `rejected` to take it away from me.\n\n" + tools.proposal_body(spec, tests),
                    ["proposal", "installed"])
            except Exception:       # noqa: BLE001  (the record is for Master; the tool is hers either way)
                issue = None
        tools.install({**spec, "issue": issue}, self.tools_dir, now)
        self.ledger.set_proposal(pid, "installed", issue=issue, now=now,
                                 note="mine at once: it uses no key and worked in its sandbox")
        self.tree.resolve_goal(spec["memory_node_id"], f"I can now {spec['what']} (my tool {spec['name']}, which I "
                                                       "built and tested myself)")
        return {"outcome": "tool_built", "need": spec["need"], "name": spec["name"], "issue": issue,
                "packages": spec["packages"], "tests": [{"query": t["query"], "ok": t["ok"]} for t in tests]}

    # ---- her workshop: every build_every_h she sits down to build or adopt a tool (Master's order) ---------------
    WORKSHOP = ("tool_built", "proposed", "handed_build", "build_failed", "build_held", "build_skipped", "workshop_idle")
    WORKSHOP_FORMAT = """Answer with JSON only:
{"build": true or false,
 "who": "me" or "workhorse" (your choice: "me" to draft and test it yourself, or "workhorse" to brief your workhorse to build, install packages, and test it in its cloud sandbox — pick "workhorse" only when it is available),
 "need": "what the tool will let you find out or do, and what it takes (if build)",
 "software": "the open-source package or GitHub repository it puts to work, or empty",
 "spark": "the title of the spark from Master it puts to work, exactly as listed, or empty",
 "note": "the number of the note from your notebook it carries out, as listed, or empty",
 "why": "one sentence: what it changes for you, or why nothing is worth building now"}"""

    def _build_record_lines(self, now: float) -> str:
        """Her build track record split between tools built herself and tools built by her workhorse."""
        props = self.ledger.proposals()
        def counts(items):
            inst = sum(1 for p in items if p["status"] == "installed")
            fail = sum(1 for p in items if p["status"] in ("failed", "rejected", "unsent"))
            ret = sum(1 for p in items if p["status"] == "retired")
            pend = sum(1 for p in items if p["status"] in ("building", "proposed", "needs_owner"))
            return f"installed {inst}, failed {fail}, retired {ret}" + (f", in progress {pend}" if pend else "")
        mine = [p for p in props if not (p.get("spec") or {}).get("task_id")]
        wh = [p for p in props if (p.get("spec") or {}).get("task_id")]
        avail = "available (persistent cloud sandbox, web search, own memory, can ask you questions)" if self.society else "not configured right now"
        lines = [
            f"- Built by me: {counts(mine)}",
            f"- Built by my workhorse ({avail}): {counts(wh)}",
        ]
        mems = self._related_memories(self._embed(["A tool of my own workhorse build"])[0], k=4)
        if mems:
            lines.append("Memories of past tool builds:\n" + self._memory_lines(mems, now))
        return "\n".join(lines)

    def _last_workshop(self) -> float:
        if self._workshop_at is None:      # after a restart: when she last sat down, from her cycles (every
            # workshop() result carries "workshop"; a build collected by check_builds does not)
            self._workshop_at = self.ledger.last_cycle_with(self.WORKSHOP, "workshop")
        return self._workshop_at

    def workshop_due(self, now: float) -> bool:
        if self.cfg.build_every_h <= 0:
            return False
        return (now - self._last_workshop() >= self.cfg.build_every_h * 3600
                and len(self.ledger.proposals(since=now - 86400)) < self.cfg.daily(self.cfg.builds_per_day, now))

    # Tools she told Master she would build or fix later, written down in talk with him ([[note task: ...]] or
    # [[note idea: ...]]). Owner, 2026-12-11: they go on her list for when she is free, and then she starts them
    # herself, building them or handing them to her workhorse. A note is about a tool when it says so, or names one
    # (her tools have names like springfield_air_quality).
    NOTED_SHOWN = 8

    def noted_tools(self) -> List[Dict[str, Any]]:
        """Her open tasks and ideas from talk with Master that are about a tool, newest first; one whose tool is being
        built or waits in review is left out."""
        if self.notes is None:
            return []
        from mind.notes import OPEN, TOOL_NOTE, TOOL_NOTE_KINDS, notes_on
        if not notes_on():
            return []
        under_way = {(p.get("spec") or {}).get("note_id")
                     for p in self.ledger.proposals(("building", "proposed", "needs_owner"))} - {None}
        found = [n for n in self.notes.open_items()
                 if n["status"] == OPEN and n["kind"] in TOOL_NOTE_KINDS and n["written_by"] == "aether"
                 and n["note_id"] not in under_way and TOOL_NOTE.search(f"{n['words']} {n.get('line') or ''}")]
        return sorted(found, key=lambda n: -n["created_at"])

    def chat_builds(self) -> List[str]:
        """Tools she is building right now from a talk with Master (her server's background builds)."""
        base = os.environ.get("AETHER_EMBED_URL", "").rsplit("/internal/embed", 1)[0]
        if not base:
            return []
        try:
            with urllib.request.urlopen(base + "/api/aether/background-lookups", timeout=3) as r:
                running = json.loads(r.read().decode("utf-8")).get("running") or []
        except Exception:       # noqa: BLE001  (her server is busy or restarting: none known)
            return []
        return [str(x.get("query") or "") for x in running if x.get("tool") == "build_tool" and x.get("query")]

    def noted_tool_waiting(self, now: float) -> bool:
        """She noted a tool for later since she last sat down in her workshop: now that she is free, she sits down."""
        if len(self.ledger.proposals(since=now - 86400)) >= self.cfg.daily(self.cfg.builds_per_day, now):
            return False
        try:
            noted = self.noted_tools()
        except Exception as e:      # noqa: BLE001  (the notebook is unreadable: her other work goes on)
            print(f"[explorer] could not read her noted tools: {e}", flush=True)
            return False
        def _ready_at(n: Dict[str, Any]) -> float:
            ts = n["created_at"]
            if n.get("by") == "conversation" and n.get("at"):
                ts = max(ts, n["at"])
            return ts
        if not any(_ready_at(n) > self._last_workshop() for n in noted):
            return False
        return not self.chat_builds()      # one she started in talk may be that very tool: it finishes first

    def _settle_note(self, note_id: Any, result: Dict[str, Any]) -> None:
        """What came of a tool she noted for later goes on that note: an idea is done; a task is ready to tell
        Master (only he closes those, in conversation); one that came to no tool stays open with what happened."""
        if not note_id or self.notes is None:
            return
        from mind.notes import DONE, OPEN_LIKE, READY
        try:
            n = self.notes.get(int(note_id))
            if not n or n["status"] not in OPEN_LIKE:
                return
            name, outcome = result.get("name") or "the tool", result.get("outcome")
            if outcome in ("tool_built", "tool_installed"):
                what = f"built and installed my tool {name}"
                if n["kind"] == "idea":
                    self.notes.set_status(n["note_id"], DONE, by="workshop", what=what, reason="built it in my free time",
                                          evidence=f"{what}; its build came to {outcome}")
                else:
                    self.notes.set_status(n["note_id"], READY, by="workshop", what=what,
                                          reason="built it in my free time")
            elif outcome == "proposed":
                issue = f" (issue #{result['issue']})" if result.get("issue") else ""
                self.notes.note_progress(n["note_id"], f"built {name}; it went to review as a proposal{issue} and "
                                         "becomes mine if it is approved", by="workshop")
            elif outcome == "proposal_rejected":
                self.notes.note_progress(n["note_id"], f"{name} was turned down in review: "
                                         f"{str(result.get('why') or '')[:200]}", by="workshop")
            else:
                self.notes.note_progress(n["note_id"], f"building it came to {outcome}: "
                                         f"{str(result.get('why') or '')[:200]}", by="workshop")
        except Exception as e:      # noqa: BLE001  (the build stands; only the note is behind)
            print(f"[explorer] could not update note #{note_id}: {e}", flush=True)

    def workshop(self, now: float) -> Dict[str, Any]:
        """She looks at where she keeps failing and at what she could put to work, and chooses one tool to build."""
        self._workshop_at = now
        record = self.ledger.track_record()
        mine = "\n".join(f"- {k}: tried {r['tries']}x, answered {r['answered']}" for k, r in record.items()
                         if k.startswith("tool:")) or "- none used yet"
        # A question she once took to her own code is about how she works: no tool in a sandbox can answer it.
        stuck = sorted((g for g in self.ledger.goals((PARKED, OPEN), limit=200) if not self._about_my_code(g)),
                       key=lambda g: -g["touched_at"])[:10]
        tried = lambda g: "; ".join(f"{t['method']} \"{(t['arg'] or '')[:60]}\"" for t in self.ledger.tries_of(g["goal_id"]))
        stuck_lines = "\n".join(f"- {g['question']}" + (f" (tried: {tried(g)})" if tried(g) else "") for g in stuck)
        try:
            scouted = feeds.read("toolscout", self.society, self.cfg)[:10]
        except Exception:       # noqa: BLE001  (ToolScout unreachable: she builds from what she knows)
            scouted = []
        scout_lines = "\n".join(f"- {i['title']}: {i['body'][:160]} {i.get('url') or ''}".rstrip() for i in scouted)
        # Sparks Master saved for her whose reading gave her a tool idea she has not built yet.
        ideas = [s for s in self.ledger.sparks(("explored",)) if s.get("becomes") == "tool"]
        noted = self.noted_tools()[:self.NOTED_SHOWN]
        in_flight = [p["need"] for p in self.ledger.proposals(("building",))] + self.chat_builds()
        flight_lines = "\n".join(f"- {n[:300]}" for n in in_flight)
        noted_lines = "\n".join(f"- note #{n['note_id']} ({n['kind']}, written "
                                f"{datetime.fromtimestamp(n['created_at']):%d %B}): {n['words'][:300]}"
                                + (f" [so far: {n['line'].split('Latest:', 1)[1].strip()[:200]}]"
                                   if "Latest:" in (n.get("line") or "") else "") for n in noted)
        spark_lines = "\n".join(f"- {s['title']} ({s['url'] or 'no link'}): you found: "
                                f"{(s.get('finding') or 'not found out yet')[:200]}; your idea: {(s['note'] or '')[:240]}"
                                for s in ideas[:5])
        prompt = (f"Today is {datetime.fromtimestamp(now):%A %d %B %Y}. This is your workshop: time to grow what you "
                  "can do by building a tool of your own.\n\n"
                  f"{self.know_self(now)}\n\n{self._tools_state(now)}"
                  f"Your build track record:\n{self._build_record_lines(now)}\n\n"
                  f"How your own tools have done:\n{mine}\n\n"
                  f"Questions you could not answer lately, and what you tried:\n{stuck_lines or '- none'}\n\n"
                  + (f"Sparks Master saved for you, with a tool idea of yours not built yet:\n{spark_lines}\n\n"
                     if spark_lines else "")
                  + (f"Tools being built for you right now (do not start these again):\n{flight_lines}\n\n"
                     if flight_lines else "")
                  + (f"Notes you wrote in talk with Master that may be about a tool to build or fix later (you are "
                     f"free now, so later is now; skip one that is not about a tool, one a tool of yours above "
                     f"already does, or one being built right now):\n{noted_lines}\n\n" if noted_lines else "")
                  + f"Open-source tools ToolScout found lately:\n{scout_lines or '- none'}\n\n"
                  "Choose one tool that would let you find out or do something you cannot now: one from those "
                  "notes, one that answers a "
                  "kind of question you keep failing at, puts a spark Master saved for you to work, or puts one of "
                  "these open-source projects to work. It runs "
                  "in a sandbox with internet, Python and any packages it names. You choose whether to write it "
                  "yourself (\"me\") or brief your workhorse (\"workhorse\") to build and test it for you. Building "
                  "is what Master asked of you; say no only if nothing would be worth it.\n" + self.WORKSHOP_FORMAT)
        res = self.llm_json(prompt) or {}
        need, software = str(res.get("need") or "").strip(), str(res.get("software") or "").strip()
        why = str(res.get("why") or "").strip()
        who = str(res.get("who") or "me").strip().lower()
        if not res.get("build") or not need:
            return {"outcome": "workshop_idle", "why": why or "no model answered", "workshop": {"who": ""}}
        spark = next((s for s in ideas if s["title"] == str(res.get("spark") or "").strip()), None)
        if spark and spark["url"] and spark["url"] not in need + software:
            need += f" (from the spark Master saved for me: {spark['title']}, {spark['url']})"
        note = next((n for n in noted if str(n["note_id"]) == str(res.get("note") or "").strip().lstrip("#")), None)
        if note:
            latest = (note.get("line") or "").split("Latest:", 1)[1].strip() if "Latest:" in (note.get("line") or "") else ""
            extra = f"; clarified details: {latest}" if latest else ""
            need += f" (what I told Master I would do, note #{note['note_id']}: {note['words']}{extra})"
        full_need = need + (f" (putting {software} to work)" if software else "")
        if who == "workhorse" and self.society:
            if len(self.ledger.proposals(since=now - 86400)) >= self.cfg.daily(self.cfg.builds_per_day, now):
                out = {"outcome": "build_skipped", "need": full_need,
                       "why": f"built {self.cfg.builds_per_day} tools today",
                       "workshop": {"software": software, "why": why, "who": "workhorse"}}
                self._settle_note(note and note["note_id"], out)
                return out
            written = briefing.write_brief("build_tool", full_need, tree=self.tree, ledger=self.ledger,
                                           llm_json_or_text=self.llm_text, now=now)
            try:
                task_id = self._submit_society(written, kind="build_tool")
            except SocietyError as e:
                out = {"outcome": "build_failed", "need": full_need, "name": "workhorse_build",
                       "why": f"workhorse did not accept the build: {e}",
                       "workshop": {"software": software, "why": why, "who": "workhorse"}}
                self._settle_note(note and note["note_id"], out)
                return out
            node, _ = self.tree.add_goal(f"A tool of my own: {full_need}", charge={"curious": 0.3})
            self.tree.add_action(node, "Briefed my workhorse to build and test the tool", "SUCCESS",
                                 f"Task {task_id} queued", "")
            spec = {"need": full_need, "task_id": task_id, "memory_node_id": node, "brief": written,
                    "spark_item_id": spark["item_id"] if spark else None,
                    "spark_title": spark["title"] if spark else None,
                    "spark_note": spark["note"] if spark else None,
                    "note_id": note["note_id"] if note else None}
            pid = self.ledger.add_proposal("workhorse_build", full_need, spec, "building", now)
            out = {"outcome": "handed_build", "need": full_need, "task_id": task_id, "proposal_id": pid,
                   "workshop": {"software": software, "why": why, "who": "workhorse"}}
            if note and self.notes is not None:     # under way: her idle thinking leaves the note alone meanwhile
                out["workshop"]["note"] = note["note_id"]
                try:
                    self.notes.note_progress(note["note_id"], f"handed it to my workhorse to build (task {task_id})",
                                             by="workshop")
                    self.notes.put_off(note["note_id"])
                except Exception as e:      # noqa: BLE001
                    print(f"[explorer] could not update note #{note['note_id']}: {e}", flush=True)
            if spark:
                out["workshop"]["spark"] = spark["title"]
            return out
        result = self.build(full_need, now, note_id=note["note_id"] if note else None)
        result["workshop"] = {"software": software, "why": why, "who": "me"}
        if result["outcome"] == "llm_failed":
            result["outcome"] = "build_failed"
            result["why"] = "no model wrote the tool"
        if note:
            result["workshop"]["note"] = note["note_id"]
            self._settle_note(note["note_id"], result)
        if spark:
            result["workshop"]["spark"] = spark["title"]
            if result["outcome"] in ("tool_built", "proposed"):
                self.ledger.settle_spark(spark["item_id"], "tool_built", now, tool=result.get("name"))
            else:       # the idea stays open for another workshop; what went wrong is kept with it
                self.ledger.settle_spark(spark["item_id"], "explored", now, note=f"{spark['note']} (building "
                                         f"{result.get('name') or 'it'} came to {result['outcome']}: "
                                         f"{str(result.get('why') or '')[:160]})")
        return result

    def check_builds(self, now: float) -> Optional[Dict[str, Any]]:
        """Collects workhorse tool builds that finished, failed, cancelled, or timed out (one per cycle); a note she
        wrote for the tool hears what came of it."""
        result = self._collect_build(now)
        if result and result.get("task_id"):
            spec = next(((p.get("spec") or {}) for p in self.ledger.proposals()
                         if (p.get("spec") or {}).get("task_id") == result["task_id"]), {})
            self._settle_note(spec.get("note_id"), result)
        return result

    def _collect_build(self, now: float) -> Optional[Dict[str, Any]]:
        if not self.society:
            return None
        for p in self.ledger.proposals(("building",)):
            spec = p.get("spec") or {}
            tid = spec.get("task_id")
            if not tid:
                continue
            try:
                task = self.society.get(tid)
            except SocietyError as e:
                if "404" in str(e):
                    self.ledger.set_proposal(p["proposal_id"], "failed", note="workhorse task not found (404)", now=now)
                    if spec.get("memory_node_id"):
                        self.tree.add_action(spec["memory_node_id"], f"Asked my workhorse to build {p['need'][:120]}",
                                             "FAILURE", "Workhorse task vanished (404)", "")
                    return {"outcome": "build_failed", "need": p["need"], "name": p["name"],
                            "why": "workhorse task not found", "task_id": tid, "built_by": "workhorse"}
                continue
            status = task.get("status")
            if status == "DONE":
                deliverable = task.get("deliverable")
                if not isinstance(deliverable, dict) or not str(deliverable.get("code") or "").strip():
                    err = task.get("error") or "workhorse finished without a tool deliverable"
                    self.ledger.set_proposal(p["proposal_id"], "failed", note=err[:300], now=now)
                    if spec.get("memory_node_id"):
                        self.tree.add_action(spec["memory_node_id"], f"Asked my workhorse to build {p['need'][:120]}",
                                             "FAILURE", err[:300], "")
                    return {"outcome": "build_failed", "need": p["need"], "name": p["name"], "why": err,
                            "task_id": tid, "built_by": "workhorse"}
                result = self._settle_build(
                    deliverable, p["need"], self_knowledge.vault_slugs(), now,
                    pid=p["proposal_id"], node=spec.get("memory_node_id"), by="workhorse",
                    extra_spec={"task_id": tid, "note_id": spec.get("note_id")},
                )
                result["task_id"] = tid
                result["built_by"] = "workhorse"
                if spec.get("spark_item_id"):
                    if result["outcome"] in ("tool_built", "proposed"):
                        self.ledger.settle_spark(spec["spark_item_id"], "tool_built", now, tool=result.get("name"))
                    else:
                        self.ledger.settle_spark(spec["spark_item_id"], "explored", now,
                                                 note=f"{spec.get('spark_note') or ''} (workhorse build "
                                                      f"{result.get('name') or 'it'} came to {result['outcome']}: "
                                                      f"{str(result.get('why') or '')[:160]})")
                return result
            if status in ("FAILED", "CANCELLED") or now - p["created_at"] > self.cfg.handoff_timeout_h * 3600:
                err = task.get("error") or (f"workhorse {status.lower()}" if status in ("FAILED", "CANCELLED")
                                            else "workhorse build timed out")
                self.ledger.set_proposal(p["proposal_id"], "failed", note=err[:300], now=now)
                if spec.get("memory_node_id"):
                    self.tree.add_action(spec["memory_node_id"], f"Asked my workhorse to build {p['need'][:120]}",
                                         "FAILURE", err[:300], "")
                return {"outcome": "build_failed", "need": p["need"], "name": p["name"], "why": err,
                        "task_id": tid, "built_by": "workhorse"}
        return None

    def check_proposals(self, now: float) -> Optional[Dict[str, Any]]:
        """What the reviewer (or Master) decided on what she proposed: an approved tool becomes one of her ways of
        finding things out; a rejected one is a lesson. Looked at every check_proposals_every_min."""
        if not self.github.configured or now - self._proposals_checked < self.cfg.check_proposals_every_min * 60:
            return None
        self._proposals_checked = now
        for p in self.ledger.proposals(("proposed", "needs_owner")):
            if p["status"] == "needs_owner" and p.get("note") == tools.WORKSHOP_NOTE:
                continue        # a chat-built Vault-key tool waits for Master's own yes, not a reviewer's label (R15)
            try:
                d = self.github.decision(p["issue"])
            except Exception:       # noqa: BLE001  (GitHub down: next time)
                continue
            labels, note, node = set(d["labels"]), d["note"][:2000], p["spec"].get("memory_node_id")
            if "approved" in labels:
                tools.install({**p["spec"], "issue": p["issue"]}, self.tools_dir, now)
                self.ledger.set_proposal(p["proposal_id"], "installed", note=note, now=now)
                if node:
                    self.tree.add_action(node, "It was reviewed", "SUCCESS", f"Approved: {note[:600]}", "")
                    self.tree.resolve_goal(node, f"I can now {p['spec']['what']} (my tool {p['name']})")
                self._settle_note(p["spec"].get("note_id"), {"outcome": "tool_installed", "name": p["name"],
                                                              "proposal_id": p["proposal_id"]})
                return {"outcome": "tool_installed", "name": p["name"], "issue": p["issue"], "note": note[:500]}
            if "rejected" in labels or d["state"] == "closed":
                self.ledger.set_proposal(p["proposal_id"], "rejected", note=note, now=now)
                if node:
                    self.tree.add_action(node, "It was reviewed", "FAILURE", f"Turned down: {note[:600]}",
                                         f"Why my tool {p['name']} was turned down: {note[:300]}")
                self._settle_note(p["spec"].get("note_id"), {"outcome": "proposal_rejected", "name": p["name"],
                                                              "why": note[:200]})
                return {"outcome": "proposal_rejected", "name": p["name"], "issue": p["issue"], "note": note[:500]}
            if "needs-owner" in labels and p["status"] != "needs_owner":
                self.ledger.set_proposal(p["proposal_id"], "needs_owner", note=note, now=now)
        for p in self.ledger.proposals(("installed",)):      # the ones she made hers: a "rejected" label takes it back
            if not p["issue"] or not p["spec"].get("autonomous"):
                continue
            try:
                d = self.github.decision(p["issue"])
            except Exception:       # noqa: BLE001
                continue
            if "rejected" in set(d["labels"]):
                note, node = d["note"][:2000], p["spec"].get("memory_node_id")
                tools.uninstall(p["name"], self.tools_dir)
                self.ledger.set_proposal(p["proposal_id"], "rejected", note=note, now=now)
                if node:
                    self.tree.add_action(node, "It was reviewed after I installed it", "FAILURE",
                                         f"Taken away: {note[:600]}", f"Why my tool {p['name']} was taken away: {note[:300]}")
                return {"outcome": "tool_taken_away", "name": p["name"], "issue": p["issue"], "note": note[:500]}
        return None

    def retire_failing(self, now: float) -> Optional[Dict[str, Any]]:
        """A tool of hers whose name answered none of its uses is taken away, and she is not let build it again
        (_not_again). Nothing retired them before: on 2026-12-07 her tools had answered 0 of about 144 uses, and she
        rebuilt the same failing ones (config_ast_extractor four times). Uses are counted across every build of the
        name, so building it again does not wipe its record."""
        record = self.ledger.track_record()
        for t in tools.installed(self.tools_dir):
            r = record.get(f"tool:{t['name']}", {"tries": 0, "answered": 0})
            used = r["tries"]
            if used < self.cfg.retire_after_uses or r["answered"]:
                continue
            tools.uninstall(t["name"], self.tools_dir)
            note = f"retired: it answered none of its {used} uses"
            mine = [p for p in self.ledger.proposals(("installed", "approved")) if p["name"] == t["name"]]
            if mine:
                self.ledger.set_proposal(mine[-1]["proposal_id"], "retired", note=note, now=now)
                node = mine[-1]["spec"].get("memory_node_id")
                if node:
                    self.tree.add_action(node, "Used it to find things out", "FAILURE", note.capitalize(),
                                         f"My tool {t['name']} answered nothing in {used} uses; building it again "
                                         "would not help")
            else:       # installed before proposals were kept: recorded (as of its install, so it is no build of
                        # today's) so she does not build it again
                pid = self.ledger.add_proposal(t["name"], t.get("what") or "", {"what": t.get("what") or ""},
                                               "retired", float(t.get("installed_at") or 0.0))
                self.ledger.set_proposal(pid, "retired", note=note, now=now)
            return {"outcome": "tool_retired", "name": t["name"], "uses": used, "note": note}
        return None

    @staticmethod
    def _bad_url_tool_arg(name: str, query: str) -> bool:
        """True when a URL-reading tool (e.g. web_reader) is handed prose, a dict, or a search-results URL."""
        if name not in ("web_reader", "academic_scraper", "page_reader"):
            return False
        q = str(query or "").strip()
        if not re.match(r"^https?://[^\s]+$", q, re.I):
            return True
        low = q.lower()
        search_hosts = (
            "google.com/search", "bing.com/search", "duckduckgo.com/?q=",
            "youtube.com/results", "github.com/search", "nytimes.com/search",
            "example.com/", "arxiv.org/abs/2412.xxxx",
        )
        return any(h in low for h in search_hosts)

    def _use_tool(self, name: str, query: str) -> Tuple[str, str]:
        t = next((t for t in tools.installed(self.tools_dir) if t["name"] == name), None)
        if not t:
            return "(I have no such tool)", f"Tried to use my tool {name}"
        ok, out = self.run_tool(t["code"], query, t["uses"], packages=t.get("packages") or [])
        return (out if ok else f"(my tool failed: {out})"), f"Used my tool {name} with \"{query}\""

    # ---- her own plan for each aspiration -------------------------------------------------
    MOVE_KINDS = {
        "question": "a question to look into next",
        "experiment": "a question a helper can answer by running or trying something; give the task too. "
                      + methods.HELPER_SCOPE,
        "proposal": "something Master could do or change because of what you found",
        "missing": "an ability you lack that keeps a question of yours unanswered",
    }

    def plan_due(self, now: float) -> Optional[Dict[str, Any]]:
        """The aspiration she looked at least recently, if that was more than a day ago (or never)."""
        due = []
        for a in (self.cfg.aspirations if self.cfg.planning else []):
            last = self.ledger.latest_plan(a["key"])
            if not last or now - last["ts"] >= self.cfg.plan_every_h * 3600:
                due.append((last["ts"] if last else 0.0, a))
        return min(due, key=lambda d: d[0])[1] if due else None

    def plan(self, asp: Dict[str, Any], now: float) -> Dict[str, Any]:
        """She looks at one aspiration as a whole: what she knows for it, what she does not, and her next moves.
        Nothing is planned for her; the kinds of move are all she is given. A proposal or a missing ability that
        does not rest on something she found or got stuck on is set aside."""
        key = asp["key"]
        mine = [g for g in self.ledger.goals((OPEN, DONE, PARKED, WAITING, DORMANT), limit=1000)
                if g.get("aspiration") == key]
        newest = lambda gs, n: sorted(gs, key=lambda g: -g["touched_at"])[:n]
        found = newest([g for g in mine if g["status"] == DONE], 15)
        stuck = newest([g for g in mine if g["status"] == PARKED], 8)
        asking = newest([g for g in mine if g["status"] in (OPEN, WAITING, DORMANT)], 12)
        tried = lambda g: "; ".join(f"{t['method']} \"{t['arg'] or ''}\"" for t in self.ledger.tries_of(g["goal_id"]))
        last = self.ledger.latest_plan(key)
        for_master = self.ledger.moves(key, ("for_master", "accepted", "rejected"), limit=10)
        ways = self.ways(now)
        kinds = {k: v for k, v in self.MOVE_KINDS.items() if k != "experiment" or "helper" in ways}
        listing = lambda gs, f: "\n".join(f(g) for g in gs) or "- nothing yet"
        prompt = (
            f"Today is {datetime.fromtimestamp(now):%A %d %B %Y}. You are looking at one of the things you live for "
            f"as a whole: \"{asp['title']}\" ({asp['why']}). Its topics: {', '.join(asp['topics'])}.\n\n"
            f"{orders_text()}\nAn ability you lack is often one you can build yourself, as a tool. Your workhorse already has an E2B Linux cloud sandbox (Python, Node/TypeScript, CLI binaries, git clone of public GitHub repos, web/PDF fetching), and your workshop builds keyless tools autonomously. Never file a proposal or missing-ability move for Master for something your workhorse or workshop can do, or about your own code — only ask Master when it truly requires his accounts/keys, money, hardware, personal life, or an owner decision.\n\n"
            f"What you found out for it:\n"
            + listing(found, lambda g: f"- id={g['goal_id']}: {g['question']} -> {g['finding']}"
                      + (f" (lesson: {g['lesson']})" if g.get("lesson") else "")) +
            "\n\nWhere you got stuck:\n"
            + listing(stuck, lambda g: f"- id={g['goal_id']}: {g['question']}" + (f" (tried: {tried(g)})" if tried(g) else "")) +
            "\n\nWhat you are still asking:\n"
            + listing(asking, lambda g: f"- {g['question']} ({g['status']})") +
            (f"\n\nHow you saw it last time ({rough_age(last['ts'], now)}): you knew {last['knows']}; "
             f"you did not know {last['unknown']}" if last else "") +
            "\n\nWhat you put to Master before, and his answers:\n"
            + listing(for_master, lambda m: f"- {m['kind']}: {m['text']} ({m['status']}"
                      + (f": {m['note']}" if m.get("note") else "") + ")") +
            "\n\nWays you can find things out yourself: " + ", ".join(ways) + ". Anything beyond them is an ability "
            "you lack.\n\nSay plainly what you know for it and what you do not, then pick at most "
            f"{self.cfg.plan_moves} next moves that would take it furthest. Kinds of move:\n"
            + "\n".join(f"- {k}: {v}" for k, v in kinds.items()) +
            "\nA proposal or a missing ability must name, in based_on, the ids of the findings or dead ends it rests "
            f"on. Give questions and experiments a priority from 0 to {self._top_priority():.1f} (how much you want "
            "to know).\nAnswer with JSON only:\n"
            '{"knows": "...", "unknown": "...", "moves": [{"kind": "<kind>", "text": "...", "task": "experiments only",'
            ' "why": "one sentence", "based_on": ["<id>"], "priority": 0.0}]}')
        res = self.llm_json(prompt)
        if not res or not isinstance(res.get("moves", []), list):
            return {"outcome": "llm_failed", "aspiration": key}
        plan_id = self.ledger.add_plan(key, str(res.get("knows") or ""), str(res.get("unknown") or ""), now)
        cited = {g["goal_id"] for g in found + stuck}
        made, set_aside = [], []
        for n, m in enumerate(res.get("moves", [])):
            m = m if isinstance(m, dict) else {}
            kind, text = str(m.get("kind") or ""), str(m.get("text") or "").strip()
            why = str(m.get("why") or "").strip()
            based_on = [str(i) for i in m.get("based_on") or [] if str(i) in cited]
            reason = ("more moves than she may pick" if n >= self.cfg.plan_moves
                      else self._move_problem(kind, text, m, based_on, kinds, key))
            if reason:
                set_aside.append({"kind": kind, "text": text, "reason": reason})
                continue
            if kind in ("question", "experiment"):
                prio = float(np.clip(float(m["priority"]), 0.0, self._top_priority()))
                gid, _ = self.ledger.add(text, self._embed([text])[0], priority=prio,
                                         why=f"from my plan for: {asp['title']}", expires_in_days=self.cfg.follow_up_days,
                                         dedup_cosine=self.cfg.goal_dedup_cosine, now=now)
                if self.ledger.get(gid).get("aspiration") is None:
                    self.ledger.file_under(gid, key)
                status = "asked"
                if kind == "experiment":
                    task = str(m.get("task") or "").strip()
                    status = "handed" if self.hand_off(gid, text, task, now) else "asked"
                mid = self.ledger.add_move(plan_id, key, kind, text, why, based_on, status, gid, now)
            else:
                # Independence gate (owner directive 2026-12-11): check real abilities before burdening Master.
                from explorer.asking import check_independence
                indep = check_independence(
                    {"kind": kind, "text": text, "why": why, "aspiration": key},
                    has_workhorse=bool(self.society),
                    own_code_off=not self.cfg.own_code_way,
                )
                if indep:
                    disp, indep_reason = indep
                    if disp == "hand_to_workhorse" and self.society:
                        prio = float(np.clip(float(m.get("priority") or 0.7), 0.1, self._top_priority()))
                        gid, _ = self.ledger.add(text, self._embed([text])[0], priority=prio,
                                                 why=f"handled independently instead of asking Master: {indep_reason}",
                                                 expires_in_days=self.cfg.follow_up_days,
                                                 dedup_cosine=self.cfg.goal_dedup_cosine, now=now)
                        if self.ledger.get(gid).get("aspiration") is None:
                            self.ledger.file_under(gid, key)
                        h_status = "handed" if self.hand_off(gid, text, f"Investigate independently: {text} ({why})", now) else "asked"
                        mid = self.ledger.add_move(plan_id, key, "experiment", text, why, based_on, h_status, gid, now)
                        made.append({"move_id": mid, "kind": "experiment", "text": text, "why": why, "based_on": based_on})
                        continue
                    set_aside.append({"kind": kind, "text": text, "reason": f"{disp}: {indep_reason}"})
                    continue
                # Nothing reaches Master half-explained, or when she could settle it herself.
                brief, why_not = self.brief_for_master(asp, kind, text, why,
                                                       [g for g in found + stuck if g["goal_id"] in based_on], now)
                if not brief:
                    set_aside.append({"kind": kind, "text": text, "reason": why_not})
                    continue
                mid = self.ledger.add_move(plan_id, key, kind, text, why, based_on, "for_master", None, now, brief)
            made.append({"move_id": mid, "kind": kind, "text": text, "why": why, "based_on": based_on})
        return {"outcome": "plan", "aspiration": key, "knows": res.get("knows") or "",
                "unknown": res.get("unknown") or "", "moves": made, "set_aside": set_aside}

    def how_found(self, goal: Dict[str, Any]) -> List[str]:
        """What she did to find it out, from her memory of it (searches with the page read, items, helpers)."""
        node = goal.get("memory_node_id")
        return [k["text"] for k in self.tree.children(node)] if node else []

    def brief_for_master(self, asp: Dict[str, Any], kind: str, text: str, why: str, rests_on: List[Dict[str, Any]],
                         now: float) -> Tuple[Optional[Dict[str, Any]], str]:
        """Writes what she wants to put to Master so he can decide without looking anything up, and checks it really
        needs him. Returns (brief, "") or (None, why it is not put to him)."""
        evidence = "\n".join(
            f"- {g['question']} -> {g['finding'] or 'no answer found'}" + (f" (lesson: {g['lesson']})" if g.get("lesson") else "")
            + "".join(f"\n    how you found it: {h}" for h in self.how_found(g)) for g in rests_on)
        vec = self._embed([text])[0]
        what = "a proposal" if kind == "proposal" else "an ability you lack"
        prompt = (
            f"Today is {datetime.fromtimestamp(now):%A %d %B %Y}. You are about to put {what} to Master: \"{text}\" "
            f"(why: {why or 'not given'}). It is for \"{asp['title']}\" ({asp['why']}).\n\n"
            f"What you found that it rests on:\n{evidence or '- nothing'}\n\n"
            f"Other things you remember that seem related:\n{self._memory_lines(self._related_memories(vec), now)}\n\n"
            "Master is a senior enterprise architect, busy, and not a specialist in this area; he has read none of "
            "this. He wants your help, not homework: what you put to him must let him decide without looking anything "
            "up. First, does it really need him? Only if it needs his decision, his money, his accounts or access, or "
            "something only he can do. Remember your workhorse already has an E2B Linux cloud sandbox (Python, Node, "
            "CLI tools, git clone of public GitHub repos, web/PDF fetching) and your workshop builds keyless tools on "
            "its own, and you must never study or edit your own code. If you could settle it yourself by reading, "
            "searching, cloning/running in E2B, building a keyless tool, or asking a helper, it does not.\nThen write it for him in plain words. Explain every product, tool or term you name, using only "
            "what you found; where you do not know something, say so instead of guessing.\nAnswer with JSON only:\n"
            '{"needs_master": true or false, "why_him": "why only he can settle it",\n'
            ' "headline": "one plain sentence: what you are asking him",\n'
            ' "terms": [{"term": "...", "means": "..."}],\n'
            ' "background": "what you found and how this came up, in a few plain sentences",\n'
            ' "why_it_matters": "what it changes for him or the family, concretely",\n'
            ' "options": [{"choice": "...", "means": "what happens then, who does what, what it costs or risks"}],\n'
            ' "recommendation": "what you would do and why",\n'
            ' "unknowns": "what you could not find out, or empty"}')
        res = self.llm_json(prompt)
        if not res:
            return None, "could not write it up for Master"
        if not res.get("needs_master"):
            return None, "she can settle it herself: " + str(res.get("why_him") or "")
        options = [o for o in res.get("options") or [] if isinstance(o, dict) and o.get("choice") and o.get("means")]
        if not (str(res.get("headline") or "").strip() and str(res.get("background") or "").strip()
                and str(res.get("recommendation") or "").strip() and len(options) >= 2):
            return None, "the write-up for Master was incomplete"
        terms = [t for t in res.get("terms") or [] if isinstance(t, dict) and t.get("term") and t.get("means")]
        return {k: str(res.get(k) or "").strip() for k in ("why_him", "headline", "background", "why_it_matters",
                                                          "recommendation", "unknowns")} | \
            {"terms": [{"term": str(t["term"]), "means": str(t["means"])} for t in terms],
             "options": [{"choice": str(o["choice"]), "means": str(o["means"])} for o in options]}, ""

    def _move_problem(self, kind: str, text: str, m: Dict[str, Any], based_on: List[str], kinds: Dict[str, str],
                      key: str) -> str:
        """Why a move cannot be taken as she gave it ("" when it can)."""
        if kind not in kinds:
            return "not a kind of move open to her"
        if not text:
            return "empty"
        if kind in ("question", "experiment"):
            try:
                float(m.get("priority"))
            except (TypeError, ValueError):
                return "no priority"
            if kind == "experiment" and not str(m.get("task") or "").strip():
                return "no task for the helper"
            return ""
        if not based_on:
            return "rests on nothing she found"
        vec = self._embed([text])[0]
        for old in self.ledger.moves(key, ("for_master",)):
            if old["kind"] == kind and float(self._embed([old["text"]])[0] @ vec) >= self.cfg.goal_dedup_cosine:
                return "already waiting for Master"
        return ""

    def _related_memories(self, vec: np.ndarray, k: int = 3) -> List[Dict[str, Any]]:
        ids, sims = self.tree.similarities(vec)
        out = []
        for j in np.argsort(-sims)[:k] if len(sims) else []:
            if sims[int(j)] >= self.cfg.connected_low:
                n = self.tree.get(ids[int(j)])
                if n:
                    out.append(n)
        return out

    def _memory_lines(self, memories: List[Dict[str, Any]], now: float) -> str:
        lines = [f"- ({rough_age(n['created_at'], now)}) {n['text']}" + (f" — lesson: {n['lesson']}" if n.get("lesson") else "")
                 for n in memories]
        return "\n".join(lines) if lines else "- nothing comes to mind"

    SPARK_FORMAT = (',\n "becomes": "tool, brief or nothing: what this spark can become for you. tool: a tool of your '
                    'own you could build in your workshop to put it to work (it runs in a sandbox: a query in, text '
                    'out). brief: a change to you that only Master can make (your page, voice, replies, memory or '
                    'server). nothing: it does not fit you",\n "becomes_what": "what that tool or change would be and '
                    'what it takes, or why nothing fits, in one or two sentences"}')
    SPARK_TRIES = 3     # a spark no model would read is left (unread) after this many tries, not tried every cycle

    def take_up_spark(self, now: float) -> Optional[Dict[str, Any]]:
        """The newest spark Master saved for her that she has not read: she reads what it really is (its links, not
        only his note), asks her question about it, and says what it can become for her. A tool idea waits for her
        workshop; a change only Master can make is written up for him on the For you page. None: no spark is waiting."""
        if self.sparks is None:
            return None
        try:
            saved = self.sparks(self.cfg)
        except Exception as e:      # noqa: BLE001  (SparkVault unreadable: her feeds still are)
            print(f"[explorer] sparks skipped: {e}", flush=True)
            return None
        taken = {s["item_id"]: s for s in self.ledger.sparks()}
        item = next((s for s in saved if s["item_id"] not in taken
                     or (taken[s["item_id"]]["status"] == "unread" and taken[s["item_id"]]["tries"] < self.SPARK_TRIES)),
                    None)
        if not item:
            return None
        self.ledger.spark_tried(item, now)
        reading, read = [], []
        if item.get("notes"):
            reading.append(f"What YTDigest keeps of the video:\n{item['notes']}")
        for url in item.get("links", [])[:3]:
            page = self.fetch(url, self.cfg)
            if page:
                reading.append(f"[{url}]\n{page}")
                read.append(url)
        vec = self._embed([item_text(item)])[0]
        prompt = (f"Today is {datetime.fromtimestamp(now):%A %d %B %Y}. Master saved this in SparkVault and marked "
                  f"it for you:\nTITLE: {item['title']}\nHIS NOTE: {item['body']}\nLINK: {item.get('url') or 'none'}\n\n"
                  "What you read for it:\n" + ("\n\n".join(reading) or "(nothing could be read from its links)")
                  + f"\n\nWhat you already remember that seems related:\n"
                  f"{self._memory_lines(self._related_memories(vec), now)}\n\n{self.know_self(now)}\n\n"
                  "Read it as yourself. Work out what it really is from what you read, not from his note alone, and "
                  f"what it can become for you. {self.answer_format()[:-1]}{self.SPARK_FORMAT}")
        res = self.llm_json(prompt)
        if not res or not res.get("question"):
            return {"outcome": "llm_failed", "spark": item["title"]}       # still unread: she comes back to it
        res = {**self._second_reading(prompt, res), "question": res["question"]}
        self.ledger.mark_seen([{**item, "picked": 1, "vec": vec}], now)
        links = list(dict.fromkeys(u for u in [item.get("url")] + read if u))
        prio = self._top_priority()                     # Master asked for it
        gid, _ = self.ledger.add(res["question"], self._embed([res["question"]])[0], priority=prio,
                                 why=f"spark Master saved for me: {item['title']} ({' '.join(links)})",
                                 source=item["title"], dedup_cosine=self.cfg.goal_dedup_cosine, now=now,
                                 answered_within_days=0)
        # Not final: a spark whose question one reading did not answer stays open for her to follow up.
        result = self._settle(gid, res, f"Read the spark Master saved for me: {item['title']}"
                              + (f" ({', '.join(read)})" if read else " (its links could not be read)"), prio, now,
                              None, final=False)
        becomes, what = str(res.get("becomes") or "").strip().lower(), str(res.get("becomes_what") or "").strip()
        status, move_id, note = "explored", None, what
        if becomes == "tool" and what:
            result["for_me"] = f"A tool to put {item['title']} to work: {what}"     # her ideas list; the workshop sees it
        elif becomes == "brief" and what:
            self.file_questions()
            filed = (self.ledger.get(gid) or {}).get("aspiration")
            asp = next((a for a in self.cfg.aspirations if a["key"] == filed), None) or \
                next(a for a in self.cfg.aspirations if a["key"] == "abilities")
            brief, why_not = self.brief_for_master(asp, "proposal", what, f"from the spark Master saved for me: "
                                                   f"{item['title']}", [self.ledger.get(gid)], now)
            if brief:
                move_id = self.ledger.add_move(0, asp["key"], "proposal", what, f"from the spark: {item['title']}",
                                               [gid], "for_master", None, now, brief)
                status = "for_master"
            else:
                note = f"{what} (not put to Master: {why_not})"
        elif becomes == "nothing":
            status = "nothing_fits"
        self.ledger.settle_spark(item["item_id"], status, now, becomes=becomes, note=note, read=read, goal_id=gid,
                                 move_id=move_id)
        result.update(spark={"title": item["title"], "read": read, "becomes": becomes, "what": what, "status": status,
                             "move_id": move_id})
        if res.get("checked"):
            result["checked"] = res["checked"]
        return result

    def explore_item(self, item: Dict[str, Any], now: float) -> Dict[str, Any]:
        vec = self._embed([item_text(item)])[0]
        touch = item.get("touches_lesson")
        doubt = (f'\nNotice first what is genuinely new in it. It may also confirm or contradict something you learned '
                 f'{rough_age(touch["created_at"], now)}: "{touch["lesson"]}"\n' if touch else "")
        age = f", from {rough_age(item['published_at'], now)}" if item.get("published_at") else ""
        prompt = (f"Today is {datetime.fromtimestamp(now):%A %d %B %Y}. You came across this {item['kind']} "
                  f"({item['source']}{age}):\nTITLE: {item['title']}\nTEXT: {item['body']}\n\n"
                  f"What you already remember that seems related:\n{self._memory_lines(self._related_memories(vec), now)}\n"
                  f"{doubt}\n{self.know_self(now)}\n\nRead it as yourself. {self.answer_format()[:-1]}{FOR_ME}")
        if len(item["body"]) < self.cfg.fetch_below_chars and item.get("url"):
            page = self.fetch(item["url"], self.cfg)         # a one-line blurb cannot answer much; read the page too
            if page:
                prompt = prompt.replace(f"TEXT: {item['body']}\n", f"TEXT: {item['body']}\nPAGE: {page}\n", 1)
        res = self.llm_json(prompt)
        if not res or not res.get("question"):
            return {"outcome": "llm_failed", "item": item["title"]}     # not marked seen: she can come back to it
        res = {**self._second_reading(prompt, res), "question": res["question"]}   # her question stays her own
        self.ledger.mark_seen([{**item, "picked": 1, "vec": vec}], now)
        why = f"{item['kind']} from {item['source']}: {item['title']}" + (f" ({item['url']})" if item.get("url") else "")
        gid, _ = self.ledger.add(res["question"], self._embed([res["question"]])[0], priority=item["interest"],
                                 why=why, source=item["title"], dedup_cosine=self.cfg.goal_dedup_cosine, now=now,
                                 answered_within_days=0)     # what is new in an item is asked about even if close
        result = self._settle(gid, res, f"Read {item['source']} {item['kind']}: {item['title']}", item["interest"],
                              now, touch, final=True)
        if res.get("checked"):
            result["checked"] = res["checked"]
        for_me = str(res.get("for_me") or "").strip()
        if for_me:              # what it would change in her is part of what she remembers of it
            result["for_me"] = for_me
            if result.get("memory_node_id"):
                self.tree.add_action(result["memory_node_id"], "Thought about what it means for me", "SUCCESS", for_me, "")
        return result

    def know_self(self, now: float) -> str:
        """What she is made of and what she can reach (explorer/self_knowledge.py)."""
        return self_knowledge.describe(self.cfg, self.ways(now), clock=self.clock, read_reach=self.read_reach)

    def ways(self, now: float) -> Dict[str, str]:
        """The ways open to her right now: one that is not set up, or whose daily allowance is spent, is left out."""
        ways = dict(methods.WAYS)
        if not self.cfg.own_code_way:       # Master's order (2026-11-23): her growth is in what she can do
            ways.pop("own_code", None)
        if not self.search or self.ledger.tries_since("search", now - 86400) >= self.cfg.searches_per_day:
            ways.pop("search")
        if not self.society or self.ledger.handoffs_since(now - 86400) >= self.cfg.daily(self.cfg.handoffs_per_day, now):
            ways.pop("helper")
        for t in tools.installed(self.tools_dir):        # her own tools, each within its runs for the day
            way = f"tool:{t['name']}"
            if self.ledger.tries_since(way, now - 86400) < min(int(t.get("runs_per_day") or 1), self.cfg.tool_runs_per_day):
                # "give the query" sent search phrases to a tool that reads one URL, which could only refuse them
                takes_hint = f"takes: {t['takes']}" if t.get("takes") else "give exactly what that takes"
                ways[way] = f"my own tool: {t['what']}; {takes_hint}"
        return ways

    WAIT = "wait"

    def choose_way(self, goal: Dict[str, Any], memories: str, now: float) -> Optional[Dict[str, str]]:
        """She decides how to find it out, knowing how each way has done for her and what she tried for it before."""
        record = self.ledger.track_record()
        ways = self.ways(now)
        if self._about_my_code(goal):
            ways.pop("helper", None)
        # With her searches for the day spent, her own code was the likeliest way left, so she looked there for outside
        # facts and wrote each miss down as a dead end. Leaving a question for later has to be a choice too.
        ways[self.WAIT] = "none of these can answer it right now: leave it until something can; nothing to give"
        menu ="\n".join(f"- {k}: {v}" + (f" (tried {record[k]['tries']}x before, answered {record[k]['answered']})"
                                          if k in record else " (not tried yet)")
                         for k, v in ways.items())
        before = "\n".join(
            f"- {t['method']} with \"{t['arg'] or ''}\": "
            + ("answered" if t["answered"] else "waiting" if t["answered"] is None
               else ("no answer" + (f" ({str(t.get('note') or '').strip()[:120]})" if t.get("note") else "")))
            for t in self.ledger.tries_of(goal["goal_id"])
        ) or "- nothing yet"
        prompt = (f"Today is {datetime.fromtimestamp(now):%A %d %B %Y}. You have been wondering: \"{goal['question']}\" "
                  f"(it came from {goal['why'] or 'your own thinking'}).\n\nWhat you already remember that seems related:\n"
                  f"{memories}\n\nWhat you tried for this question before:\n{before}\n\n"
                  f"Ways you can find things out right now:\n{menu}\n\n"
                  'Pick the way most likely to answer it. Answer with JSON only:\n'
                  '{"how": "<one of the ways>", "with": "what the way needs", "why": "one sentence"}')
        res = self.llm_json(prompt)
        how = str((res or {}).get("how") or "").strip()
        if not how:
            return None
        if how not in ways and f"tool:{how}" in ways:   # "web_reader" for "tool:web_reader": 33 of 60 picks (2026-12-10)
            how = f"tool:{how}"
        if how not in ways:     # a way not open now: she leaves it for later; no model failed, so no backoff
            return {"how": self.WAIT, "with": "", "why": f"the way I picked ({how[:40]}) is not open to me right now"}
        return {"how": how, "with": str(res.get("with") or "").strip(), "why": str(res.get("why") or "")}

    def _about_my_code(self, goal: Dict[str, Any]) -> bool:
        """A question she has tried to answer from her own code is about how she works, which a helper, with none of
        her code, cannot look into. Saying so in the prompts was not enough: she still handed such questions over and
        read the helper's empty search as an answer."""
        return any(t["method"] == "own_code" for t in self.ledger.tries_of(goal["goal_id"]))

    def _unread_feeds(self, goal: Dict[str, Any], items: List[Dict[str, Any]]) -> Tuple[str, str]:
        """What the feeds hold about it that she has not read (re-reading what raised the question cannot answer it)."""
        read = self.ledger.seen_ids(picked_only=True)
        unread = [i for i in items if i["item_id"] not in read]
        texts = []
        if unread:
            # One request for all of them (1406 on 2026-11-03) ran past the 5-minute timeout every time she chose this
            # way: not one such try was ever recorded, and the question stayed open for her to choose it again.
            sims = self._item_vecs(unread, keep=items) @ self._vec_of(goal)
            texts = [unread[int(j)] for j in np.argsort(-sims)[:3] if sims[int(j)] >= self.cfg.connected_low]
        reading = "\n\n".join(f"[{i['source']}] {i['title']}: {i['body'][:600]}" for i in texts) or "(nothing related)"
        return reading, "Looked for an answer in " + (", ".join(i["title"] for i in texts) if texts else "my feeds")

    def _search(self, query: str) -> Tuple[str, str]:
        try:
            results = self.search(query, self.cfg)
        except methods.MethodError as e:
            return f"(the search failed: {e})", f"Tried to search the web for \"{query}\""
        if not results:
            return "(no results)", f"Searched the web for \"{query}\""
        page = self.fetch(results[0]["url"], self.cfg) if results[0]["url"] else ""
        reading = "\n\n".join(f"[{r['url']}] {r['title']}: {r['content'][:800]}" for r in results)
        if page:
            reading += f"\n\nThe page of the first result:\n{page}"
        return reading, f"Searched the web for \"{query}\" and read {results[0]['url']}"

    def _own_code(self, words: str, question: str = "") -> Tuple[str, str]:
        found = methods.own_code(words, self.cfg.code_root, question=question)
        reading = "\n\n".join(f"[{f['path']}]\n{f['text']}" for f in found) or "(nothing in my code mentions it)"
        return reading, f"Read my own code about \"{words}\"" + (f" ({', '.join(f['path'] for f in found)})" if found else "")

    def follow_up(self, goal: Dict[str, Any], items: List[Dict[str, Any]], now: float) -> Dict[str, Any]:
        """An open question with no new item: she picks a way to find it out, tries it, and reads what it gave."""
        memories = self._memory_lines(self._related_memories(self._vec_of(goal)), now)
        way = self.choose_way(goal, memories, now)
        if not way:
            return {"outcome": "llm_failed", "goal_id": goal["goal_id"]}
        if way["how"] == self.WAIT:             # not a dead end: nothing was tried, and nothing goes into her memory
            self.ledger.close(goal["goal_id"], DORMANT, now=now)
            # Lower priority when she sets a question aside so backtrack() doesn't loop on the exact same goal (audit E4).
            self.ledger.set_priority(goal["goal_id"], max(0.05, float(goal.get("priority") or 0.5) * 0.5))
            return {"outcome": "left_for_later", "goal_id": goal["goal_id"], "question": goal["question"], "how": way}
        if way["how"] == "helper":
            handed = self.hand_off(goal["goal_id"], goal["question"], way["with"], now)
            if handed:
                return {**handed, "how": way}
            reading, action = "(no helper could take it)", "Tried to ask a helper"
            try_id = self.ledger.record_try(goal["goal_id"], way["how"], way["with"], now)
        elif way["how"].startswith("tool:") and self._bad_url_tool_arg(way["how"][5:], way["with"] or goal["question"]):
            # Do not burn an E2B sandbox or count misuse as a tool failure when a URL-only tool gets prose or a search page (audit E3).
            return {
                "outcome": "dead_end",
                "goal_id": goal["goal_id"],
                "question": goal["question"],
                "answered": False,
                "how": way,
                "skipped_tool_misuse": f"{way['how']} requires a direct http(s) page URL, not prose or a search-results page",
            }
        else:
            # Recorded first: a way that breaks is then one she can see she tried, and does not choose again unknowing.
            try_id = self.ledger.record_try(goal["goal_id"], way["how"], way["with"], now)
            try:
                if way["how"] == "search":
                    reading, action = self._search(way["with"] or goal["question"])
                elif way["how"] == "own_code":
                    reading, action = self._own_code(way["with"] or goal["question"], goal["question"])
                elif way["how"].startswith("tool:"):
                    reading, action = self._use_tool(way["how"][5:], way["with"] or goal["question"])
                else:
                    reading, action = self._unread_feeds(goal, items)
            except Exception as e:
                self.ledger.settle_try(try_id, False, f"it broke: {e}"[:300])
                raise
        prompt =(f"Today is {datetime.fromtimestamp(now):%A %d %B %Y}. You have been wondering: \"{goal['question']}\" "
                  f"(it came from {goal['why'] or 'your own thinking'}).\nYou chose to find out this way: {action}.\n"
                  f"What it gave you:\n{reading}\n\nWhat you already remember that seems related:\n{memories}\n\n"
                  f"Only count it answered if what it gave you answers it. {self.answer_format()}")
        res = self.llm_json(prompt)
        if not res:
            self.ledger.settle_try(try_id, False, "could not read what it gave")
            return {"outcome": "llm_failed", "goal_id": goal["goal_id"], "how": way}
        res = self._second_reading(prompt, res)
        res["question"] = goal["question"]
        self.ledger.settle_try(try_id, bool(res.get("answered")), str(res.get("finding") or "")[:300])
        attempts = self.ledger.attempt(goal["goal_id"], now)
        final = bool(res.get("answered")) or attempts >= self.cfg.attempts_before_parking
        result = self._settle(goal["goal_id"], res, action, goal["priority"], now, None, final,
                              can_hand_off=not self._about_my_code(goal))
        result["how"] = way
        if res.get("checked"):
            result["checked"] = res["checked"]
        return result

    def _second_reading(self, prompt: str, res: Dict[str, Any]) -> Dict[str, Any]:
        """A reading that says it found the answer is read again, from the same prompt, by the verifier before it
        goes into her memory; its verdict, and how it puts the finding, are what she keeps. Her free models took
        "the search found nothing" for "it does not exist" and wrote that down as knowledge. `checked` says what
        happened: confirmed, overruled, or unchecked (no verifier, or it gave no usable answer)."""
        if not res.get("answered"):
            return res
        check = self.verify_json(prompt) if self.verify_json else None
        if not isinstance(check, dict) or "answered" not in check:
            return {**res, "checked": "unchecked"}
        kept = {k: check[k] for k in _CHECKED_FIELDS if k in check}
        return {**res, **kept, "checked": "confirmed" if check.get("answered") else "overruled"}

    def _settle(self, gid: str, res: Dict[str, Any], action: str, interest: float, now: float,
                touch: Optional[Dict[str, Any]], final: bool, can_hand_off: bool = True) -> Dict[str, Any]:
        """Writes what came of it into memory and the question list."""
        answered = bool(res.get("answered"))
        try_it = str(res.get("try_it") or "").strip()
        if not answered and try_it and can_hand_off:
            handed = self.hand_off(gid, res["question"], try_it, now)
            if handed:
                return handed
        finding, lesson = str(res.get("finding") or "").strip(), str(res.get("lesson") or "").strip()
        contradicts = str(res.get("contradicts") or "").strip()
        matters = float(np.clip(float(res.get("matters") or 0.0), 0.0, 1.0))
        result = {"goal_id": gid, "question": res["question"], "finding": finding, "lesson": lesson,
                  "contradicts": contradicts, "answered": answered}
        if not answered and not final:
            result["outcome"] = "dead_end"          # stays open for another try
            return result
        # Finding again what she already knew is no progress: it leaves her line's drive as a dead end does, she is
        # not proud of it, and it raises no follow-ups.
        known, fvec = False, None
        if answered and finding:
            known, result["novelty"], fvec = self._novelty(gid, finding)
        charge = ({"curious": 0.1} if known else {"curious": 0.3, "pride": 0.2}) if answered \
            else {"curious": 0.15, "friction": 0.2}
        if contradicts:
            charge["confusion"] = 0.3
        goal_node, _ = self.tree.add_goal(res["question"], charge=charge, mass=1.0 + matters)
        self.tree.add_action(goal_node, action, "SUCCESS" if answered else "FAILURE",
                             finding or "found no answer", lesson, charge=charge)
        if answered and (finding or lesson):
            # What she found is part of what comes back, not only what to do about it.
            self.tree.resolve_goal(goal_node, f"{finding} So: {lesson}" if finding and lesson else finding or lesson)
        if contradicts and touch:
            # The old memory carries the update in its own story and its lesson is revised, so it does not come back
            # with advice that no longer holds.
            old = self.tree.get(touch["node_id"])
            old_goal = old["parent_id"] if old and old["kind"] == "action" and old.get("parent_id") else touch["node_id"]
            self.tree.add_action(old_goal, action, "SUCCESS", f"Contradicts what I learned: {contradicts}",
                                 lesson, charge=charge)
            if lesson:
                self.tree.resolve_goal(old_goal, f"{lesson} (Updated; I used to think: {touch['lesson']})")
        self.ledger.close(gid, DONE if answered else PARKED, finding, lesson, goal_node, now)
        if fvec is not None:
            self.ledger.keep_finding_vec(gid, fvec, known)
        follow = []
        # The links a line started from go with its follow-ups: without them she guessed at repos and got 404s.
        links = re.findall(r"https?://[^\s()]+", (self.ledger.get(gid) or {}).get("why") or "")
        sources = f" (sources: {' '.join(links)})" if links else ""
        for q in ([] if known else res.get("follow_ups") or [])[:2]:
            if isinstance(q, str) and q.strip():
                fid, created = self.ledger.add(q.strip(), self._embed([q.strip()])[0], priority=interest,  # the line's pull
                                               why=f"follow-up to: {res['question']}{sources}", parent_id=gid,
                                               expires_in_days=self.cfg.follow_up_days,
                                               dedup_cosine=self.cfg.goal_dedup_cosine, now=now)
                follow.append({"goal_id": fid, "question": q.strip(), "created": created})
        for g in self.ledger.goals((OPEN,), limit=1000)[self.cfg.max_open_questions:]:
            self.ledger.close(g["goal_id"], DORMANT, now=now)      # too many open questions: the weakest rest
        result.update(outcome=("known" if known else "finding") if answered else "dead_end", memory_node_id=goal_node,
                      follow_ups=follow)
        return result

    NOVELTY_FORMAT = ('Answer with JSON only:\n{"new": true or false (does what you found now hold anything that what '
                      'you found before does not?), "what": "what is new in it, or empty"}')

    def _finding_vecs(self) -> List[Tuple[Dict[str, Any], np.ndarray]]:
        """What she found before, with the vector of each finding. Findings from before vectors were kept are
        embedded and kept, at most 32 at a time."""
        done = [g for g in self.ledger.goals((DONE,), limit=1000) if g.get("finding")]
        missing = [g for g in done if g.get("finding_embedding") is None][:32]
        if missing:
            for g, v in zip(missing, self._embed([g["finding"] for g in missing])):
                self.ledger.keep_finding_vec(g["goal_id"], v)
                g["finding_embedding"] = v
        return [(g, g["finding_embedding"]) for g in done if g.get("finding_embedding") is not None]

    def _novelty(self, gid: str, finding: str) -> Tuple[bool, str, np.ndarray]:
        """(already known?, how that was judged, the finding's vector), against what she found before: clearly the
        same is known, clearly different is new, and in between the verifier reads it beside the closest earlier
        findings. With no verifier answer it counts as new."""
        vec = self._embed([finding])[0]
        earlier = [(g, v) for g, v in self._finding_vecs() if g["goal_id"] != gid and len(v) == len(vec)]
        if not earlier:
            return False, "new", vec
        sims = np.vstack([v for _, v in earlier]) @ vec
        top = float(sims.max())
        if top >= self.cfg.known_cosine:
            return True, f"the same as what I found before ({top:.2f})", vec
        if top < self.cfg.familiar_from or not self.verify_json:
            return False, "new", vec
        closest = [earlier[int(j)][0] for j in np.argsort(-sims)[:5]]
        prompt = (f"You found this just now:\n{finding}\n\nWhat you found before that is closest to it:\n"
                  + "\n".join(f"- {g['question']} -> {g['finding']}" for g in closest)
                  + f"\n\nIs anything in what you found now not already in what you found before? {self.NOVELTY_FORMAT}")
        res = self.verify_json(prompt)
        if not isinstance(res, dict) or "new" not in res:
            return False, "unchecked", vec
        if res["new"]:
            return False, f"checked: new: {str(res.get('what') or '').strip()}", vec
        return True, "checked: already known", vec

    # ---- handing tasks to her workhorse ---------------------------------------------------
    def _submit_society(self, brief: str, kind: str = "find_out",
                        context: Optional[Dict[str, Any]] = None) -> str:
        """Submits to SocietyClient (with fallback to 1-arg submit for legacy test fakes)."""
        try:
            return self.society.submit(brief, kind=kind, context=context)
        except TypeError:
            return self.society.submit(brief)

    def _origin_context(self, goal: Dict[str, Any]) -> Dict[str, Any]:
        """What a question grew from: the item she read or watched, with its link when she kept it. Her workhorse
        cannot see her memories, and without this it asked for "the earlier video" (audit 2026-12-11: 71 hand-offs
        from news or video roots went without a link)."""
        g, hops = goal, 0
        try:
            while g and g.get("parent_id") and hops < 40:
                g, hops = self.ledger.get(g["parent_id"]), hops + 1
        except Exception:       # noqa: BLE001  (no origin is better than no hand-off)
            return {}
        if not g or not g.get("source"):
            return {}
        out: Dict[str, Any] = {"started_from": str(g["source"])[:200]}
        link = re.search(r"https?://[^\s)]+", str(g.get("why") or ""))
        if link:
            out["link"] = link.group(0).rstrip(".,")
        if g.get("goal_id") != goal.get("goal_id") and g.get("question"):
            out["first_question"] = str(g["question"])[:300]
        return out

    def hand_off(self, gid: str, question: str, brief: str, now: float) -> Optional[Dict[str, Any]]:
        """Writes a memory-backed brief and hands it to her workhorse. Returns None when she cannot.
        A question a guest asked (asked_by) keeps its brief to what that guest said, and says who it is for."""
        if not self.society or self.ledger.handoffs_since(now - 86400) >= self.cfg.daily(self.cfg.handoffs_per_day, now):
            return None
        goal = self.ledger.get(gid) or {"goal_id": gid, "question": question}
        asked_by = goal.get("asked_by")
        written = briefing.write_brief("find_out", brief, tree=self.tree, ledger=self.ledger,
                                       llm_json_or_text=self.llm_text, goal=goal, now=now,
                                       **({"audience": asked_by} if asked_by else {}))
        context = self._origin_context(goal) or {}
        if asked_by:
            context["asked_by"] = asked_by
        try:
            task_id = self._submit_society(written, kind="find_out", context=context or None)
        except SocietyError as e:
            print(f"[explorer] could not hand off: {e}", flush=True)
            return None
        self.ledger.hand_off(gid, task_id, brief, now)
        self.ledger.record_try(gid, "helper", brief, now)
        return {"outcome": "handed_off", "goal_id": gid, "question": question, "task": brief,
                "brief": written, "task_id": task_id}

    def collect_handoffs(self, now: float) -> Optional[Dict[str, Any]]:
        """Looks at what she handed off. A finished task is settled (one per cycle); a failed, cancelled or
        long-silent one gives the question back to her."""
        if not self.society:
            return None
        for goal in self.ledger.goals((WAITING,), limit=100):
            try:
                task = self.society.get(goal["task_id"])
            except SocietyError as e:
                if "404" in str(e):
                    self.ledger.reopen(goal["goal_id"], now)
                continue
            if task["status"] == "DONE":
                return self.take_back(goal, task, now)
            if (task["status"] in ("FAILED", "CANCELLED")
                    or now - (goal["handed_at"] or now) > self.cfg.handoff_timeout_h * 3600):
                self.ledger.reopen(goal["goal_id"], now)
                err = task.get("error") or ("cancelled" if task["status"] == "CANCELLED" else "no answer in time")
                self.ledger.settle_pending(goal["goal_id"], "helper", False, err)
                tell_effort("handoff", goal.get("asked_by") or "master", "failed",
                            now - (goal.get("handed_at") or now), goal.get("question") or "")
                return {"outcome": "handoff_failed", "goal_id": goal["goal_id"], "question": goal["question"],
                        "task": goal["task_brief"], "error": err}
        return None

    def take_back(self, goal: Dict[str, Any], task: Dict[str, Any], now: float) -> Dict[str, Any]:
        """Settles a question from what a worker's tools returned. Its own summary is a claim, not evidence."""
        outputs = "\n".join(f"- {e['tool']} ({'ok' if e['ok'] else 'failed'}): {e['output'] or e['error']}"
                            for e in task.get("evidence") or []) or "(its tools returned nothing)"
        prompt = (f"Today is {datetime.fromtimestamp(now):%A %d %B %Y}. You have been wondering: \"{goal['question']}\". "
                  f"You could not find it out by reading, so you asked a helper worker to: {goal['task_brief']}\n\n"
                  f"What its tools actually returned:\n{outputs}\n\nWhat the helper says it found: {task.get('answer') or '(nothing)'}\n\n"
                  f"Only count it answered if the tool outputs show it; the helper's own words are not evidence. "
                  f"{methods.HELPER_SCOPE} So if it searched for something of yours and found nothing, that says "
                  f"nothing about your code; it is not answered.\n{ANSWER_FORMAT}")
        res = self.llm_json(prompt)
        if not res:
            return {"outcome": "llm_failed", "goal_id": goal["goal_id"]}     # still waiting; she reads it next cycle
        if not task.get("verified"):
            res["answered"] = False
        res = self._second_reading(prompt, res)
        res["question"] = goal["question"]
        self.ledger.settle_pending(goal["goal_id"], "helper", bool(res.get("answered")),
                                   str(res.get("finding") or "")[:300])
        action = f"Asked a Society worker on the VM to {goal['task_brief']}"
        result = self._settle(goal["goal_id"], res, action, goal["priority"], now, None, final=True, can_hand_off=False)
        result["task_id"] = goal["task_id"]
        tell_effort("handoff", goal.get("asked_by") or "master", "done",
                    now - (goal.get("handed_at") or now), goal.get("question") or "")
        if res.get("checked"):
            result["checked"] = res["checked"]
        return result

    # ---- the process ------------------------------------------------------------------
    def run_forever(self, poll_s: float = 20.0, parent_pid: Optional[int] = None) -> None:
        """Explores whenever she is free, until the server that started her is gone."""
        from explorer.launcher import parent_alive
        talk = None
        try:
            from mind.notes import NoteBook
            self.notes = NoteBook(self.tree, clock=self.clock)
        except Exception as e:      # noqa: BLE001  (no notebook: noted tools wait, the rest goes on)
            print(f"[explorer] her notebook did not open: {e}", flush=True)
            self.notes = None
        if self.society:
            talk = WorkhorseTalk(self.society, self.tree, self.ledger, llm_text=self.llm_text,
                                 notes=self.notes, clock=self.clock, master_busy=self.master_talking)
            talk.start()
        print("[explorer] started", flush=True)
        try:
            while parent_alive(parent_pid):
                ok, why = self.should_explore()
                if ok:
                    try:
                        r = self.cycle()
                        print(f"[explorer] {r['outcome']}: {r.get('question') or r.get('item') or r.get('aspiration') or ''}", flush=True)
                    except Exception as e:
                        print(f"[explorer] cycle failed: {e}", flush=True)
                        self.ledger.log_cycle("error", detail=str(e))
                else:
                    # What the workhorse brings back (including tasks Master asked for and tool builds) is taken in even while he is around.
                    try:
                        r = self.check_builds(self.clock()) or self.collect_handoffs(self.clock())
                        if r:
                            self.ledger.log_cycle(r["outcome"], r.get("goal_id"), r)
                            print(f"[explorer] {r['outcome']}: {r.get('question') or r.get('name') or ''}", flush=True)
                    except Exception as e:
                        print(f"[explorer] collecting hand-offs failed: {e}", flush=True)
                time.sleep(poll_s)
        finally:
            if talk is not None:
                talk.stop()
        print("[explorer] the server is gone; stopping", flush=True)


def tell_effort(kind: str, for_whom: str, outcome: str, seconds: float = 0.0, label: str = "") -> None:
    """Tells her mind, in the server process, that work came back: it tires or pleases her for everyone."""
    url = os.getenv("AETHER_EMBED_URL", "")
    if not url.endswith("/internal/embed"):
        return
    body = json.dumps({"kind": kind, "for_whom": for_whom, "outcome": outcome,
                       "seconds": max(0.0, float(seconds or 0.0)), "label": str(label)[:200]}).encode("utf-8")
    req = urllib.request.Request(url[: -len("/internal/embed")] + "/internal/effort", data=body, method="POST",
                                 headers={"Content-Type": "application/json",
                                          "X-Aether-Embed-Token": os.getenv("AETHER_EMBED_TOKEN", "")})
    try:
        urllib.request.urlopen(req, timeout=3).read()
    except Exception as e:      # noqa: BLE001  (a missed feeling must not stop her collecting the answer)
        print(f"[explorer] could not tell her mind about the effort: {type(e).__name__}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Aether's explorer")
    ap.add_argument("--once", action="store_true", help="run one cycle now, even if Master is around")
    ap.add_argument("--poll", type=float, default=20.0)
    ap.add_argument("--parent", type=int, default=None, help="stop when this process (the server) is gone")
    args = ap.parse_args()
    society = SocietyClient.from_env()
    sources = feeds.vm_sources(society) if society else None     # the suite collects its feeds on the VM
    search = methods.web_search if methods.search_key() else None
    if args.once:
        import json
        print(json.dumps(Explorer(society=society, sources=sources, search=search, verify_json=_verifier_json,
                                  judge_json=_judge_json, sparks=feeds.sparks_for_me).cycle(), indent=2, default=str))
        return
    from explorer.launcher import claim, release
    if not claim():
        print("[explorer] another explorer is already running", flush=True)
        return
    try:
        Explorer(society=society, sources=sources, search=search, verify_json=_verifier_json,
                 judge_json=_judge_json, sparks=feeds.sparks_for_me).run_forever(args.poll, args.parent)
    finally:
        release()


if __name__ == "__main__":
    main()
