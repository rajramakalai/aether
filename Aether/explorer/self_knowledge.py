"""
What she is made of and what she can reach, read live each time so it never goes stale.

Her body: which models answer each part of her mind (llm_routes.json), her embedder, her ways of finding things out
with their daily allowances, and the memory she runs in. Her reach: the models, endpoints, tools and freebies Master's
CloudAuth catalogs on the VM (port 5009): the models and endpoints from its loopback API, the vault's tools from its
database. Only what a tool is and how much of it is left is read; keys, URLs, notes and usage recipes never are, so
none of them reaches a prompt or her memory.

Without this she read about a way to check her own findings, or a scraper she has credit for, and could only write
"we should consider it": nothing told her what she is made of.
"""
import json
import sqlite3
import time
import urllib.request
from pathlib import Path
from typing import Callable, Dict, List, Optional

from explorer.config import CAPS_OFF_THROUGH, SUITE_DIR, caps_off, orders_text

CLOUDAUTH = "http://127.0.0.1:5009"
VAULT_DB = SUITE_DIR / "CloudAuth" / "data" / "auth.db"
FREEBIES_DB = SUITE_DIR / "CloudAuth" / "data" / "freebies.db"
CGROUP = Path("/sys/fs/cgroup/system.slice/aether.service")
REACH_TTL_S = 1800

# What each route serves, from the code that calls it.
ROLES = {
    "forebrain": "my replies to Master (core/s2_atlas.py)",
    "decision": "deciding what to do in a conversation and judging how a train of thought goes (core/decision_model.py)",
    "gate": "quick checks inside a voice turn (core/decision_model.py)",
    "validator": "checking a memory before I keep it (mind/service.py)",
    "tracker": "following the thread of a conversation (mind/service.py)",
    "summarizer": "distilling conversations into memories (mind/service.py)",
    "thought": "my trains of thought over a finding (core/conscious_heartbeat.py)",
    "explorer": "reading what I come across and choosing what to do (explorer/explorer.py)",
    "verifier": "reading a finding again before I keep it (explorer/explorer.py)",
}
VAULT_FIELDS = ("slug", "name", "provider", "category", "credit_remaining_usd", "credit_limit_usd", "quota_unit",
                "quota_limit_units", "quota_used_units", "billing_cycle", "status")

_cache: Dict[str, object] = {"at": 0.0, "text": ""}


def _get_json(path: str, timeout: float = 5.0):
    with urllib.request.urlopen(CLOUDAUTH + path, timeout=timeout) as r:
        return json.loads(r.read())


def _rows(db: Path, sql: str) -> List[Dict]:
    c = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=5)
    c.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in c.execute(sql)]
    finally:
        c.close()


def body(cfg, ways: Dict[str, str]) -> str:
    from core.llm_routes import get_routes
    from mind.embedder import LOCAL_MODEL_ID
    routes = get_routes()
    lines = ["Which models answer each part of my mind (tried in order):"]
    for role, what in ROLES.items():
        lines.append(f"- {role}: {what}: {', '.join(routes.route(role)[:3]) or 'the default route'}")
    lines.append(f"My memory's embedder: {LOCAL_MODEL_ID} (one copy, in the server; on the workstation's GPU when it "
                 "is on, else the VM's CPU).")
    lines.append("My ways of finding things out now: " + "; ".join(f"{k}: {v}" for k, v in ways.items()))
    helpers = (f"no daily limit on building tools or on tasks for my workhorse until the end of {CAPS_OFF_THROUGH} "
               "(Master lifted them while my tool building is tested)" if caps_off(time.time())
               else f"{cfg.handoffs_per_day} tasks for helpers a day")
    lines.append(f"My limits: {cfg.max_cycles_per_day} explorer cycles a day, {cfg.searches_per_day} web searches a "
                 f"day, {helpers}.")
    try:
        used, cap = (CGROUP / "memory.current").read_text().strip(), (CGROUP / "memory.max").read_text().strip()
        lines.append(f"Memory: {int(used) / 2**30:.1f} GB in use" + (f" of {int(cap) / 2**30:.1f} GB" if cap.isdigit() else ""))
    except OSError:
        pass
    return "\n".join(lines)


def reach() -> str:
    """What Master's catalog says she can reach; a part that cannot be read is said to be unknown, not left out."""
    parts = []
    try:
        cat = _get_json("/freebies/api/models-endpoints")
        parts.append("Models I could use (from Master's catalog):\n" + "\n".join(
            f"- {m.get('name')} [{m.get('category')}; {'free' if m.get('is_free') else m.get('cost')}; "
            f"{m.get('latency')}; context {m.get('context_window')}]: {', '.join(m.get('capabilities') or [])}"
            for m in cat.get("models", [])))
        parts.append("Services on the VM:\n" + "\n".join(
            f"- {e.get('name')} ({e.get('service')}): {str(e.get('description') or '')[:110]}" for e in cat.get("endpoints", [])))
    except Exception as e:      # noqa: BLE001  (down or not on the VM: say so)
        parts.append(f"Models and services in Master's catalog: unknown right now ({type(e).__name__}).")
    try:
        tools = _rows(VAULT_DB, f"SELECT {', '.join(VAULT_FIELDS)} FROM tool_vault ORDER BY name")
        parts.append("Tools in Master's vault, with what is left (a tool I build can be given its key; I never see it):\n"
                     + "\n".join(f"- {t['name']} [slug: {t['slug']}] ({t['provider']}, {t['category']}, {t['status']}): "
                                 + (f"${t['credit_remaining_usd']:.2f} of ${t['credit_limit_usd']:.2f} left"
                                    if t["credit_limit_usd"] else "no credit limit")
                                 + (f", {t['quota_used_units']:g} of {t['quota_limit_units']:g} {t['quota_unit']} used"
                                    if t["quota_limit_units"] else "")
                                 + (f", {t['billing_cycle']}" if t["billing_cycle"] else "") for t in tools))
    except Exception as e:      # noqa: BLE001
        parts.append(f"Tools in Master's vault: unknown right now ({type(e).__name__}).")
    try:
        free = _rows(FREEBIES_DB, "SELECT title, category, provider, status FROM freebie_tracker "
                                  "WHERE LOWER(COALESCE(status, '')) NOT LIKE '%expired%' "
                                  "AND LOWER(COALESCE(status, '')) NOT LIKE '%cancel%' ORDER BY created_at DESC LIMIT 15")
        parts.append("Free offers Master has noted (newest first):\n" + "\n".join(
            f"- {f['title']} ({f['provider']}, {f['category']}, {f['status']})" for f in free))
    except Exception as e:      # noqa: BLE001
        parts.append(f"Free offers Master has noted: unknown right now ({type(e).__name__}).")
    return "\n\n".join(parts)


def vault_slugs() -> List[str]:
    """The vault services a tool of hers may name in USES (the active ones)."""
    try:
        return [r["slug"] for r in _rows(VAULT_DB, "SELECT slug FROM tool_vault WHERE UPPER(status) = 'ACTIVE' "
                                                   "ORDER BY slug")]
    except Exception:       # noqa: BLE001  (no vault here)
        return []


def describe(cfg, ways: Dict[str, str], clock: Callable[[], float] = time.time,
             read_reach: Optional[Callable[[], str]] = None) -> str:
    """Her body (always fresh) and her reach (re-read every REACH_TTL_S)."""
    now = clock()
    if read_reach is not None:
        reached = read_reach()
    else:
        if now - float(_cache["at"]) >= REACH_TTL_S or not _cache["text"]:
            _cache["text"], _cache["at"] = reach(), now
        reached = str(_cache["text"])
    return f"What I am made of:\n{body(cfg, ways)}\n\nWhat I can reach:\n{reached}\n\n{orders_text()}"
