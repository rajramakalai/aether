"""
Her instinct for tools (owner's ask, 2026-11-23): a small local model decides, in a fraction of a second, whether
something she can look at would help with what Master just said, so the conversation model never carries tool
schemas. Cactus Needle 3 (14 MB, on the VM's CPU) is asked only for its pick, never to run anything: one `complete`
is 150-370 ms there, where its `run` (pick, execute, read back) took 1.0-1.5 s.

Two ways a tool runs in a turn:
- instinct: Needle's pick runs at once, beside her recall, when Needle is sure enough of it (it may also pick "just
  talk", which runs nothing); a helper never comes from instinct alone.
- reach: the reply model sees one line per tool and may ask for one more with [[look: name | input]]. She says what
  she is doing, it runs, and she answers with what came back. One reach per turn.

Every tool here only reads, except hand_to_helper (Society's limits apply) and her own tools, which run in a new
E2B sandbox as the explorer runs them (explorer/tools.py).
"""
import os
import re
import sqlite3
import threading
import time
from typing import Any, Callable, Dict, List, Optional

os.environ.setdefault("NEEDLE_TELEMETRY", "0")

LOCAL, CREDIT, SLOW = "local", "credit", "slow"
# SLOW tools never come from instinct. Right picks scored 0.11-0.86 and wrong ones 0.18-0.63 on 2026-12-10; with
# JUST_TALK to pick, 0.45 ran no tool on 12 talk lines while clear asks scored 0.58-0.86. Not on every line: "how has
# your day been this morning?" still ran the news at 0.53.
MIN_CONFIDENCE = {LOCAL: 0.45, CREDIT: 0.35}
WEB_SEARCHES_PER_DAY = 10                          # her conversation's own share of the Tavily plan
REACH = re.compile(r"\[\[\s*look\s*:\s*([a-z0-9_:]+)\s*(?:\|\s*(.*?))?\s*\]\]", re.I | re.S)
FOLLOW_UP_WORDS = 12          # an utterance this short is read with Master's line before it
FOLLOW_UP_WITHIN_S = 180      # if that line came this recently ("hi" an hour later is not a follow-up, 2026-12-07)
# Needle's way to pick nothing. Only Needle sees it, never the reach menu: with it and the three rewordings below, 21
# and 18 of 25 labelled lines were picked right in two runs, against 17 (2026-12-10). pick() finds no tool by this
# name, so nothing runs.
JUST_TALK = {"name": "just_talk",
             "description": "Just talk: greetings, how I am or my day, feelings, opinions, thanks, or anything to "
                            "answer from my own mind without looking anything up.",
             "parameters": {"type": "object", "properties": {}, "required": []}}


class Tool:
    def __init__(self, name: str, what: str, cost: str, stall: str, run: Callable[[str], Dict[str, Any]],
                 takes: str = "what to look for, in a few words"):
        self.name, self.what, self.cost, self.stall, self.run, self.takes = name, what, cost, stall, run, takes

    owner_only = False                    # set on her own tools from their meta
    keys: tuple = ()                      # Tool Vault slugs one of her own tools uses

    def schema(self) -> Dict[str, Any]:
        props = {"query": {"type": "string", "description": self.takes}} if self.takes else {}
        return {"name": self.name, "description": self.what,
                "parameters": {"type": "object", "properties": props, "required": []}}


ACTING_TOOLS = ("install_built_tool", "build_tool", "hand_to_helper")    # never reached by a fuzzy name
# Guests (invited friends, 2026-12-13) never reach these: his money and compute, his yes to install, and her own
# records, whose goals quote what Master asked. Her tools whose meta says owner_only (his area's air, weather and
# deals) stay his too, and so does any of her tools that uses a Tool Vault key not in AETHER_GUEST_SLUGS.
OWNER_ONLY = ("agenttrader_portfolio", "free_compute", "install_built_tool", "recent_findings")
GUEST_SLUGS = frozenset(s.strip() for s in os.getenv("AETHER_GUEST_SLUGS", "").split(",") if s.strip())
NOT_FOR_GUESTS = "That one is Raj's own, so I can't use it in this conversation."


def recent_findings(query: str = "", limit: int = 8, db_path: Optional[str] = None) -> Dict[str, Any]:
    """What she found out on her own lately (the explorer's answered questions), newest first; with a query, the ones
    that mention its words come first. Walks parent_id chains so she can answer how an interest started."""
    from explorer.config import DEFAULT
    words = [w for w in re.findall(r"[a-z0-9][a-z0-9.\-]{2,}", (query or "").lower())
             if w not in {"what", "lately", "recent", "recently", "latest", "found", "find", "about", "the", "and",
                          "you", "your", "have", "news", "new", "world", "tech", "technology", "advancements",
                          "originally", "started", "start", "got", "onto", "into", "from", "where", "how", "why"}]
    origins: Dict[str, str] = {}
    try:
        with sqlite3.connect(f"file:{db_path or DEFAULT.db_path}?mode=ro", uri=True) as c:
            c.row_factory = sqlite3.Row
            cols = {r[1] for r in c.execute("PRAGMA table_info(goals)")}
            rows = [dict(r) for r in c.execute(
                "SELECT * FROM goals WHERE status IN ('done', 'parked') AND finding IS NOT NULL AND finding != '' "
                "ORDER BY touched_at DESC LIMIT 200")]
            # When searching by topic, also pull older matching done/parked rows beyond the latest 200.
            if words:
                seen_keys = {r.get("goal_id") or r["question"] for r in rows}
                search_cols = [col for col in ("question", "finding", "why", "source") if col in cols]
                clauses = []
                params: List[str] = []
                for w in words[:6]:
                    like = f"%{w}%"
                    clauses.append("(" + " OR ".join(f"lower(coalesce({col}, '')) LIKE ?" for col in search_cols) + ")")
                    params.extend([like] * len(search_cols))
                if clauses:
                    extra = [dict(r) for r in c.execute(
                        "SELECT * FROM goals WHERE status IN ('done', 'parked') AND finding IS NOT NULL AND finding != '' "
                        f"AND ({' OR '.join(clauses)}) ORDER BY touched_at DESC LIMIT 60", params)]
                    for er in extra:
                        k = er.get("goal_id") or er["question"]
                        if k not in seen_keys:
                            seen_keys.add(k)
                            rows.append(er)

            # Trace parent_id chain (memoized PK lookups) so follow-up goals carry their root origin.
            if {"goal_id", "parent_id"} <= cols:
                sel = ", ".join(col for col in ("goal_id", "parent_id", "source", "why", "question") if col in cols)
                cache: Dict[str, Dict[str, Any]] = {r["goal_id"]: r for r in rows if r.get("goal_id")}

                def _fetch(gid: str) -> Optional[Dict[str, Any]]:
                    if gid in cache:
                        return cache[gid]
                    row = c.execute(f"SELECT {sel} FROM goals WHERE goal_id = ?", (gid,)).fetchone()
                    d = dict(row) if row else None
                    if d is not None:
                        cache[gid] = d
                    return d

                for r in rows:
                    gid = r.get("goal_id")
                    if not gid:
                        continue
                    cur, seen = r, {gid}
                    for _ in range(20):
                        pid = cur.get("parent_id")
                        if not pid or pid in seen:
                            break
                        parent = _fetch(pid)
                        if parent is None:
                            break
                        seen.add(pid)
                        cur = parent
                    origin = str(cur.get("why") or cur.get("source") or "").strip()
                    if not origin and cur.get("goal_id") != gid:
                        origin = str(cur.get("question") or "").strip()
                    if origin:
                        origins[gid] = origin[:240]
    except Exception as e:
        return {"source": "my own findings", "error": f"could not read them: {e}", "findings": []}

    def _origin_for(r: Dict[str, Any]) -> str:
        gid = r.get("goal_id")
        if gid and gid in origins:
            return origins[gid]
        return str(r.get("why") or r.get("source") or "").strip()[:240]

    hit = lambda r: sum(
        w in f"{r['question']} {r['finding']} {r.get('why') or ''} {r.get('source') or ''} {_origin_for(r)}".lower()
        for w in words
    )
    if words and any(hit(r) for r in rows):
        rows = sorted(rows, key=lambda r: (-hit(r), -r["touched_at"]))
    out = []
    for r in rows[:limit]:
        item = {"question": r["question"], "found": r["finding"][:600], "aspiration": r.get("aspiration") or "",
                "when": time.strftime("%d %b %H:%M", time.localtime(r["touched_at"]))}
        origin = _origin_for(r)
        if origin:
            item["started_from"] = origin
        if r["status"] == "parked":
            item["answered"] = "only in part; the question is not settled"
        if r.get("task_id"):
            item["by"] = "my helper, on a job I gave it"
        out.append(item)
    res = {"source": "what I found out on my own lately (my explorer), newest first", "findings": out,
           "note": "These are yours: you read and looked into them yourself."}
    built = _tools_built_lately(db_path or DEFAULT.db_path)
    if built:
        res["tools_i_built"] = built        # 2026-12-10: she built one in chat, then said she had built nothing today
    return res


def _tools_built_lately(db_path: str, days: float = 3.0) -> List[Dict[str, Any]]:
    """Tools she built in the last few days that are installed or waiting for Master's yes, newest first."""
    import json as _json
    labels = {"installed": "installed, mine to use", "needs_owner": "built and tested, waiting for Master's yes"}
    try:
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as c:
            rows = c.execute("SELECT name, status, spec, created_at, decided_at FROM proposals WHERE created_at > ? "
                             "AND status IN ('installed', 'needs_owner') ORDER BY created_at DESC LIMIT 6",
                             (time.time() - days * 86400,)).fetchall()
    except Exception:
        return []
    out = []
    for name, status, spec, created, decided in rows:
        try:
            what = str(_json.loads(spec or "{}").get("what") or "")[:200]
        except ValueError:
            what = ""
        out.append({"tool": name, "what": what, "state": labels[status],
                    "when": time.strftime("%d %b %H:%M", time.localtime(decided or created))})
    return out


def _ytdigest(query: str) -> Dict[str, Any]:
    from core import ytdigest_lookup
    return ytdigest_lookup.search(query)


def _web_search(query: str, own_log: bool = True) -> Dict[str, Any]:
    """own_log False: a guest's search, counted on their own allowance (core/access.py), not Master's ten."""
    from explorer import methods
    if own_log:
        if _searches_today() >= WEB_SEARCHES_PER_DAY:
            return {"error": f"I have used my {WEB_SEARCHES_PER_DAY} conversation web searches for today"}
        _note_search()
    try:
        results = methods.web_search(query)
    except methods.MethodError as e:
        return {"error": str(e)}
    return {"source": f"web search for \"{query}\" (Tavily, just now)",
            "results": [{"title": r["title"], "url": r["url"], "text": r["content"][:700]} for r in results]}


_search_log: List[float] = []
_search_lock = threading.Lock()


def _searches_today() -> int:
    with _search_lock:
        cut = time.time() - 86400
        _search_log[:] = [t for t in _search_log if t >= cut]
        return len(_search_log)


def _note_search() -> None:
    with _search_lock:
        _search_log.append(time.time())


class Instinct:
    def __init__(self, suite_bridge=None, delegate: Optional[Callable[[str], Dict[str, Any]]] = None,
                 build_tool: Optional[Callable[[str], Dict[str, Any]]] = None,
                 install_tool: Optional[Callable[[str], Dict[str, Any]]] = None,
                 tools_dir=None, engine_factory=None, ledger_db_path=None):
        b = suite_bridge
        self.tools: Dict[str, Tool] = {t.name: t for t in [
            # Worded so the picker sends "what did you learn today?" here, not to the news (tested 2026-12-07); the
            # news and free compute say when they are wanted: "today" and "free" ran them on chit-chat (2026-12-10).
            Tool("recent_findings", "What I learned, noticed or found out on my own, today or lately, when Master asks "
                 "what I have been up to or what struck or surprised me.", LOCAL, "Let me go over what I've found lately.", lambda q: recent_findings(q)),
            Tool("ytdigest_search", "Search the YouTube video summaries I read every day (YTDigest).", LOCAL,
                 "Let me check YTDigest.", _ytdigest),
            Tool("news_briefing", "Today's AI and technology news headlines from NewsMemory, when Master asks for "
                 "the news.", LOCAL, "Let me pull up the news brief.", lambda q: b.get_news_briefing(max_items=5),
                 takes=""),
            Tool("toolscout_search", "Search ToolScout's list of open-source tools and GitHub repositories.", LOCAL,
                 "Let me look in ToolScout.", lambda q: b.search_toolscout(query=q, limit=5)),
            Tool("agenttrader_portfolio", "Master's AgentTrader paper-trading portfolio: capital, P&L, positions.",
                 LOCAL, "Let me check the AgentTrader desk.", lambda q: b.get_agenttrader_telemetry(), takes=""),
            Tool("free_compute", "GPU credits, sandboxes and compute quotas left in Master's Tool Vault.", LOCAL,
                 "Let me check the free compute.", lambda q: b.get_remote_compute_vault(), takes=""),
            Tool("web_search", "Search the web for something current that my own sources do not have.", CREDIT,
                 "Let me search the web for that.", _web_search),
        ]}
        if delegate is not None:
            self.tools["hand_to_helper"] = Tool(
                "hand_to_helper", "Hand a longer job to a helper worker that runs it in the background and reports "
                "back later.", SLOW, "I'll hand this to a helper.", delegate, takes="the job, self-contained")
        if build_tool is not None:
            self.tools["build_tool"] = Tool(
                "build_tool", "Write and E2B-sandbox-test a new reusable tool of my own in the background (reads any "
                "referenced API docs URL or /path on https://aether.example.com and can use any CloudAuth Tool Vault "
                "slug without exposing secrets). Runs in the background so I keep talking to Master.",
                SLOW, "Let me kick off a tool build in the background.", build_tool,
                takes="what the tool should do, any docs URL/path, and any Tool Vault slug it uses")
        if install_tool is not None:
            self.tools["install_built_tool"] = Tool(
                "install_built_tool", "Install a tool I just built and sandbox-tested, ONLY after Master explicitly "
                "says yes to installing it.", SLOW, "Installing that tool now.", install_tool,
                takes="the tool name")
        self.tools_dir = tools_dir
        self._ledger_db_path = ledger_db_path
        self._engine_factory = engine_factory
        self._engine = None
        self._engine_failed = ""
        self._lock = threading.Lock()      # Needle's native library is not safe to call from two threads at once

    @staticmethod
    def _own_tool_output_failed(text: str) -> bool:
        """Detects when a sandboxed own-tool ran without raising (ok=True) yet returned an error/refusal
        or asked for input instead of answering (audit 2026-12-11 A3)."""
        s = str(text or "").strip()
        if not s:
            return True
        low = s.lower()
        if low.startswith(("failed:", "error:", "exception:", "traceback (most recent call last)")):
            return True
        if s.startswith("{") and s.endswith("}"):
            try:
                import json as _json
                obj = _json.loads(s)
                if isinstance(obj, dict) and (
                    obj.get("ok") is False
                    or obj.get("status") == "error"
                    or (obj.get("error") and not obj.get("results") and not obj.get("data"))
                ):
                    return True
            except Exception:
                pass
        if len(s) < 320 and re.search(
            r"\b(?:please specify|please provide a valid|enter one |query must be a valid|"
            r"could not fetch|failed to fetch|missing required|invalid url|no valid url|usage:)\b",
            low,
        ):
            return True
        return False

    def _own_tool_stats(self) -> Dict[str, tuple]:
        """Fast 1-query (uses, answered) summary per own tool from explorer.db."""
        db_path = self._ledger_db_path
        if db_path is None:
            if self.tools_dir is not None:
                return {}
            from explorer.config import DEFAULT as explorer_cfg
            db_path = explorer_cfg.db_path
        try:
            with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as c:
                rows = c.execute(
                    "SELECT substr(method, 6), COUNT(*), SUM(CASE WHEN answered=1 THEN 1 ELSE 0 END) "
                    "FROM tries WHERE method LIKE 'tool:%' AND answered IS NOT NULL GROUP BY method"
                ).fetchall()
            return {name: (int(u or 0), int(a or 0)) for name, u, a in rows}
        except Exception:
            return {}

    # ---- her own tools (explorer/tools.py), each run in a new E2B sandbox -----------------------------------
    def own_tools(self) -> Dict[str, Tool]:
        from explorer import tools as own
        out = {}
        try:
            mine = own.installed(self.tools_dir) if self.tools_dir else own.installed()
        except Exception:      # noqa: BLE001  (a broken tool file must not break a conversation)
            return out
        stats = self._own_tool_stats()
        for t in mine:
            def run(q, t=t):
                ok, text = own.sandbox_run(t["code"], q, t.get("uses") or [], packages=t.get("packages") or [])
                s_text = str(text or "")
                worked = bool(ok and s_text.strip() and not self._own_tool_output_failed(s_text))
                self._record_own_tool_use(t["name"], q, worked, "" if worked else (s_text[:200] or "failed"))
                return {"source": f"my own tool {t['name']} (run in a sandbox just now)", "worked": worked, "output": text}
            pretty = t["name"].replace("_", " ").strip()
            stall_line = (
                "Hmm, let me check the Swiggy deal app for that."
                if "swiggy" in f"{t['name']} {t.get('what', '')}".lower()
                else f"Hmm, let me check my {pretty} tool for that."
            )
            u, a = stats.get(t["name"], (0, 0))
            rec = f" [{a}/{u} worked]" if u > 0 else ""
            takes = str(t.get("takes") or "").strip()
            tool = Tool(
                f"my_tool:{t['name']}", f"My own tool: {t['what']}{rec}", SLOW,
                stall_line, run, takes=takes,
            )
            tool.owner_only = bool(t.get("owner_only"))
            tool.keys = tuple(t.get("uses") or ())
            out[f"my_tool:{t['name']}"] = tool
        return out

    def _record_own_tool_use(self, name: str, query: str, worked: bool, note: str = "") -> None:
        """Counts chat runs of her own tools in explorer.db tries so /api/aether/tools and retire_failing see them."""
        db_path = self._ledger_db_path
        if db_path is None:
            if self.tools_dir is not None:      # test isolation: custom tools_dir never writes to live explorer.db
                return
            from explorer.config import DEFAULT as explorer_cfg
            db_path = explorer_cfg.db_path
        try:
            from explorer.ledger import GoalLedger
            led = GoalLedger(db_path)
            tid = led.record_try("chat", f"tool:{name}", str(query or "")[:200])
            led.settle_try(tid, worked, "chat run" if worked else str(note or "failed")[:200])
        except Exception as e:      # noqa: BLE001  (usage accounting must never break a live reply)
            print(f"[instinct] could not record use of tool:{name}: {e}", flush=True)

    def is_slow(self, name: str) -> bool:
        tool = self.all_tools().get(name)
        return bool(tool and tool.cost in (SLOW, CREDIT))

    def all_tools(self) -> Dict[str, Tool]:
        return {**self.tools, **self.own_tools()}

    @staticmethod
    def guest_may(tool: Tool) -> bool:
        return (tool.name not in OWNER_ONLY and not tool.owner_only
                and all(k in GUEST_SLUGS for k in tool.keys))

    def tools_for(self, owner: bool = True) -> Dict[str, Tool]:
        """The tools she can reach for while talking with this person: all of them for Master."""
        every = self.all_tools()
        return every if owner else {n: t for n, t in every.items() if self.guest_may(t)}

    def resolve_name(self, name: str) -> Optional[str]:
        """Resolves an exact tool name, a missing `my_tool:` prefix, or a minor LLM spelling slip
        (e.g. `my_tool:sprinfgield_veg_deals` -> `my_tool:springfield_veg_deals`)."""
        import difflib
        all_t = self.all_tools()
        raw = (name or "").strip()
        if not raw:
            return None
        if raw in all_t:
            return raw
        if f"my_tool:{raw}" in all_t:
            return f"my_tool:{raw}"
        bare = raw.removeprefix("my_tool:")
        if bare in all_t:
            return bare
        # Fuzzy match against full names and bare own-tool names (high cutoff prevents wrong-tool jumps). Tools that
        # act need their exact name: "uninstall_built_tool" and "discard_built_tool" fuzzy-matched install_built_tool.
        candidates = [k for k in all_t if k not in ACTING_TOOLS]
        hit = difflib.get_close_matches(raw, candidates, n=1, cutoff=0.75)
        if hit:
            return hit[0]
        bare_map = {k.removeprefix("my_tool:"): k for k in candidates}
        hit_bare = difflib.get_close_matches(bare, list(bare_map.keys()), n=1, cutoff=0.75)
        if hit_bare:
            return bare_map[hit_bare[0]]
        return None

    def menu(self, owner: bool = True) -> str:
        """One line per tool, for the reply model."""
        return "\n".join(f"- {t.name}: {t.what}" + (f" Give {t.takes}." if t.takes else "")
                         for t in self.tools_for(owner).values())

    # ---- the pick ------------------------------------------------------------------------------------------
    def _needle(self):
        if self._engine is None and not self._engine_failed:
            try:
                schemas = [JUST_TALK] + [t.schema() for t in self.tools.values()]   # first, as tested 2026-12-10
                if self._engine_factory:
                    self._engine = self._engine_factory(schemas)
                else:
                    import needle
                    self._engine = needle.Needle(tools=schemas, stateless=True)
                    self._engine.complete("warm up", max_new_tokens=16)
            except Exception as e:     # noqa: BLE001
                self._engine_failed = f"{type(e).__name__}: {e}"
                print(f"[instinct] Needle is not available: {self._engine_failed}", flush=True)
        return self._engine

    def warm(self) -> None:
        with self._lock:
            self._needle()

    @staticmethod
    def heard(transcript: str, history: Optional[List[Dict[str, Any]]] = None) -> str:
        """What the pick reads: a short follow-up ("I mean about the world") is read with Master's line before it, when
        that line came within FOLLOW_UP_WITHIN_S (judged on the page's timestamps, where it sends them)."""
        if len(transcript.split()) > FOLLOW_UP_WORDS or not history:
            return transcript
        said = lambda h: (h.get("content") or h.get("text") or "").strip()
        users = [h for h in history if h.get("role") == "user"]
        now = next((h for h in reversed(users) if said(h) == transcript.strip()), None)
        before = next((h for h in reversed(users) if said(h) and said(h) != transcript.strip()), None)
        if before is None:
            return transcript
        if before.get("timestamp") and now is not None and now.get("timestamp"):
            if (now["timestamp"] - before["timestamp"]) / 1000.0 > FOLLOW_UP_WITHIN_S:
                return transcript
        return f"{said(before)} {transcript}".strip()

    def pick(self, transcript: str, history: Optional[List[Dict[str, Any]]] = None,
             owner: bool = True) -> Dict[str, Any]:
        """{"tool", "query", "confidence", "ms", "why"}: tool is None when nothing is worth running on instinct."""
        if os.getenv("AETHER_INSTINCT_PICK", "1") == "0":
            return {"tool": None, "query": "", "confidence": 0.0, "ms": 0.0,
                    "why": "instinct picker switched off (AETHER_INSTINCT_PICK=0); reply model uses <reach>"}
        t0 = time.perf_counter()
        text = self.heard(transcript, history)
        with self._lock:
            engine = self._needle()
            if engine is None:
                return {"tool": None, "query": "", "confidence": 0.0, "ms": 0.0,
                        "why": f"no instinct: {self._engine_failed}"}
            try:
                res = engine.complete(text, max_new_tokens=96)
            except Exception as e:     # noqa: BLE001
                return {"tool": None, "query": "", "confidence": 0.0,
                        "ms": round((time.perf_counter() - t0) * 1000, 1), "why": f"Needle failed: {e}"}
        ms = round((time.perf_counter() - t0) * 1000, 1)
        conf = float(res.get("confidence") or 0.0)
        calls = res.get("function_calls") or []
        if not calls:
            return {"tool": None, "query": "", "confidence": conf, "ms": ms, "why": "no tool fits"}
        name = str(calls[0].get("name") or "")
        args = calls[0].get("arguments") or {}
        query = str(args.get("query") or args.get("task") or "").strip() or text
        tool = self.tools.get(name)
        if tool is not None and not owner and not self.guest_may(tool):
            tool = None
        if tool is None or tool.cost == SLOW or conf < MIN_CONFIDENCE[tool.cost]:
            return {"tool": None, "query": query, "confidence": conf, "ms": ms, "considered": name,
                    "why": f"{name or 'nothing'} at confidence {conf:.2f} is not worth running on instinct"}
        return {"tool": name, "query": query, "confidence": conf, "ms": ms, "why": "instinct"}

    def run(self, name: str, query: str, person: str = "master") -> Dict[str, Any]:
        """person: who she is talking with. A guest's run of a tool that costs credit counts on their allowance."""
        tool = self.all_tools().get(name)
        if tool is None:
            return {"error": f"I have no tool called {name}"}
        guest = bool(person) and person != "master"
        if guest and not self.guest_may(tool):
            return {"error": NOT_FOR_GUESTS, "_tool": name, "_ms": 0.0}
        if guest and (tool.cost == CREDIT or tool.keys):
            from core import access
            if not access.use(person, "credit"):
                return {"error": access.LIMIT_LINE["credit"], "_tool": name, "_ms": 0.0}
        t0 = time.perf_counter()
        try:
            out = _web_search(query, own_log=False) if (guest and name == "web_search") else tool.run(query)
        except Exception as e:     # noqa: BLE001
            out = {"error": f"{name} broke: {type(e).__name__}: {e}"}
        out = dict(out) if isinstance(out, dict) else {"output": out}
        out["_tool"] = name
        out["_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        return out

    def stall(self, name: str) -> str:
        tool = self.all_tools().get(name)
        return tool.stall if tool else "Let me check."


def take_reach(reply: str) -> tuple:
    """(reply without the mark, (tool, input) or None)."""
    m = REACH.search(reply or "")
    if not m:
        return reply, None
    return REACH.sub(" ", reply).strip(), (m.group(1).strip(), (m.group(2) or "").strip())


_instinct: Optional[Instinct] = None


def get_instinct(suite_bridge=None, delegate=None, build_tool=None, install_tool=None) -> Instinct:
    global _instinct
    if _instinct is None:
        _instinct = Instinct(suite_bridge=suite_bridge, delegate=delegate,
                             build_tool=build_tool, install_tool=install_tool)
    return _instinct
