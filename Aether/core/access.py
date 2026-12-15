"""Who is talking to her, decided here on the server and never taken from what a page says about itself.

- The owner: his CloudAuth session cookie or a CloudAuth API token (`Authorization: Bearer rac_...`), checked by
  asking CloudAuth on loopback. Only his email with the admin role, or a token named in AETHER_OWNER_TOKEN_NAMES
  with the admin role, is the owner. No X-Auth-* header sent to this app is ever read.
- An invited guest: the `aether_guest` cookie set by his invite link. Only the sha256 of each token is stored, and
  it is looked up on every request, so a revoked link stops at once.
- Her own processes (internal): loopback, with none of the headers nginx adds, on three paths only.
- Anyone else is anonymous.

Every route is in one class; a route in no list is the owner's (deny by default).
"""
from __future__ import annotations

import datetime
import hashlib
import os
import secrets
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

CLOUDAUTH_URL = os.environ.get("AETHER_CLOUDAUTH_URL", "http://127.0.0.1:5009/oauth2/auth")
CLOUDAUTH_COOKIE = os.environ.get("AETHER_CLOUDAUTH_COOKIE", "cloud_auth_token")
GUEST_COOKIE = "aether_guest"
GUEST_COOKIE_DAYS = 180
OWNER_YES_CACHE_S = 30.0          # a sign-out reaches her within this; a "no" is never cached
SIGN_IN_URL = "/oauth2/login?rd=/aether/"
JOIN_BASE = os.environ.get("AETHER_PUBLIC_URL", "https://aether.example.com/aether")

# Per guest, per day (the VM's local date). Her own pace of thought is not limited by these.
GUEST_TURNS_PER_DAY = 60
GUEST_ACTS_PER_DAY = 3            # tool builds and workhorse hand-offs started for a guest's need
GUEST_CREDITS_PER_DAY = 5         # web searches and keyed-tool runs on a guest's turns
LIMITS = {"turn": GUEST_TURNS_PER_DAY, "act": GUEST_ACTS_PER_DAY, "credit": GUEST_CREDITS_PER_DAY}

INTERNAL_PATHS = {("GET", "/api/aether/background-lookups"), ("POST", "/api/aether/review-clip"),
                  ("POST", "/internal/embed"), ("POST", "/internal/effort")}
PUBLIC_PREFIXES = ("/static/", "/aether/static/")
PUBLIC_EXACT = {("GET", "/"), ("GET", "/api/aether/mind-stream"), ("GET", "/join"), ("POST", "/join")}
TALK = {("POST", "/api/aether/reflex"), ("POST", "/api/aether/deliberate-stream"),
        ("POST", "/api/aether/deliberate"), ("POST", "/api/aether/arbitrate"), ("POST", "/api/aether/transcribe"),
        ("POST", "/api/aether/end-of-turn"), ("POST", "/api/aether/identify-speaker"),
        ("GET", "/api/aether/voice-features"), ("GET", "/api/aether/tts"), ("GET", "/api/aether/telemetry-stream"),
        ("GET", "/api/aether/language-mode")}
TALK_PREFIXES = (("POST", "/api/aether/background-lookups/"),)     # .../{id}/claim, own jobs only
ROOM_PREFIXES = ("/room", "/api/aether/room/")


@dataclass(frozen=True)
class Who:
    kind: str                      # owner | guest | internal | anon
    person: str = ""               # "master" | "g:<id>" | ""
    name: str = ""
    guest_id: str = ""

    @property
    def is_owner(self) -> bool:
        return self.kind == "owner"

    @property
    def is_guest(self) -> bool:
        return self.kind == "guest"


ANON = Who("anon")
INTERNAL = Who("internal")
OWNER = Who("owner", "master", "Master")


def route_class(method: str, path: str) -> str:
    """public | talk | internal | room | owner, for one request line."""
    method = "GET" if method == "HEAD" else method
    if path.startswith(PUBLIC_PREFIXES) or (method, path) in PUBLIC_EXACT:
        return "public"
    if (method, path) in TALK or any(method == m and path.startswith(p) for m, p in TALK_PREFIXES):
        return "talk"
    if (method, path) in INTERNAL_PATHS:
        return "internal"
    if path == "/room" or path.startswith(ROOM_PREFIXES):
        return "room"
    return "owner"


# ---------------------------------------------------------------- the owner, through CloudAuth

def _owner_email() -> str:
    return os.environ.get("AETHER_OWNER_EMAIL", "").strip().lower()


def _owner_token_names() -> set:
    return {t.strip() for t in os.environ.get("AETHER_OWNER_TOKEN_NAMES", "").split(",") if t.strip()}


_owner_cache: Dict[str, float] = {}
_owner_lock = threading.Lock()


def _bearer(headers) -> str:
    auth = headers.get("authorization", "")
    return auth[7:].strip() if auth[:7].lower() == "bearer " else ""


def _ask_cloudauth(cookie: str, token: str) -> bool:
    """True only when CloudAuth says this credential is the owner. Any error is a no (fail closed)."""
    email, names = _owner_email(), _owner_token_names()
    if not email and not names:
        return False
    headers = {"X-Original-URI": "/aether/"}
    cookies = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    else:
        cookies[CLOUDAUTH_COOKIE] = cookie
    try:
        r = requests.get(CLOUDAUTH_URL, headers=headers, cookies=cookies, timeout=2.0, allow_redirects=False)
    except requests.RequestException:
        return False
    if r.status_code != 200 or r.headers.get("X-Auth-Role", "") != "admin":
        return False
    got = r.headers.get("X-Auth-Email", "").strip().lower()
    if token:
        return got.startswith("token:") and got[6:] in {n.lower() for n in names}
    return bool(email) and got == email


def _is_owner(cookie: str, token: str) -> bool:
    cred = ("t:" + token) if token else ("c:" + cookie)
    key = hashlib.sha256(cred.encode("utf-8")).hexdigest()
    now = time.time()
    with _owner_lock:
        until = _owner_cache.get(key, 0.0)
        if until > now:
            return True
    if not _ask_cloudauth(cookie, token):
        return False
    with _owner_lock:
        _owner_cache[key] = now + OWNER_YES_CACHE_S
        if len(_owner_cache) > 256:
            for k in [k for k, v in _owner_cache.items() if v <= now]:
                _owner_cache.pop(k, None)
    return True


# ---------------------------------------------------------------- invited guests

def _db_path() -> Path:
    from config import BASE_DIR
    return Path(os.environ.get("AETHER_GUESTS_DB", str(Path(BASE_DIR) / "data" / "guests.db")))


_db_lock = threading.Lock()


def _conn() -> sqlite3.Connection:
    p = _db_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(str(p), timeout=10)
    c.row_factory = sqlite3.Row
    c.execute("CREATE TABLE IF NOT EXISTS guests (guest_id TEXT PRIMARY KEY, name TEXT NOT NULL, "
              "token_sha256 TEXT UNIQUE NOT NULL, created_at REAL NOT NULL, revoked_at REAL, last_seen REAL)")
    c.execute("CREATE TABLE IF NOT EXISTS usage (guest_id TEXT NOT NULL, day TEXT NOT NULL, kind TEXT NOT NULL, "
              "n INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (guest_id, day, kind))")
    return c


def _sha(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def person_of(guest_id: str) -> str:
    return f"g:{guest_id}"


def create_guest(name: str) -> Dict[str, Any]:
    """A new invite. The link (with its token) is returned this once; only the token's hash is kept."""
    name = " ".join((name or "").split())[:60]
    if not name:
        raise ValueError("a guest needs a name")
    token = secrets.token_urlsafe(32)
    guest_id = secrets.token_hex(4)
    with _db_lock, _conn() as c:
        c.execute("INSERT INTO guests (guest_id, name, token_sha256, created_at) VALUES (?,?,?,?)",
                  (guest_id, name, _sha(token), time.time()))
    try:
        from core.speaker_profiles import get_speaker_store
        get_speaker_store().create_guest(person_of(guest_id), name)
    except Exception as e:     # noqa: BLE001  (the invite works without a profile row; she just knows less)
        print(f"[access] guest profile not made for {guest_id}: {e}", flush=True)
    return {"guest_id": guest_id, "person": person_of(guest_id), "name": name,
            "link": f"{JOIN_BASE}/join#{token}"}


def guest_by_token(token: str) -> Optional[Dict[str, Any]]:
    if not token:
        return None
    with _db_lock, _conn() as c:
        row = c.execute("SELECT * FROM guests WHERE token_sha256 = ? AND revoked_at IS NULL", (_sha(token),)).fetchone()
        if row is None:
            return None
        now = time.time()
        if not row["last_seen"] or now - row["last_seen"] > 60:
            c.execute("UPDATE guests SET last_seen = ? WHERE guest_id = ?", (now, row["guest_id"]))
        return dict(row)


def name_of(person: str) -> str:
    if not person or person == "master":
        return "Master"
    gid = person[2:] if person.startswith("g:") else person
    with _db_lock, _conn() as c:
        row = c.execute("SELECT name FROM guests WHERE guest_id = ?", (gid,)).fetchone()
    return row["name"] if row else "someone"


def is_guest(person: str) -> bool:
    return bool(person) and person.startswith("g:")


def list_guests() -> List[Dict[str, Any]]:
    day = _today()
    with _db_lock, _conn() as c:
        rows = c.execute("SELECT guest_id, name, created_at, revoked_at, last_seen FROM guests "
                         "ORDER BY created_at DESC").fetchall()
        used = c.execute("SELECT guest_id, kind, n FROM usage WHERE day = ?", (day,)).fetchall()
    today: Dict[str, Dict[str, int]] = {}
    for u in used:
        today.setdefault(u["guest_id"], {})[u["kind"]] = u["n"]
    return [{**dict(r), "person": person_of(r["guest_id"]), "today": today.get(r["guest_id"], {}), "limits": LIMITS}
            for r in rows]


def revoke_guest(guest_id: str) -> bool:
    with _db_lock, _conn() as c:
        cur = c.execute("UPDATE guests SET revoked_at = ? WHERE guest_id = ? AND revoked_at IS NULL",
                        (time.time(), guest_id))
        return cur.rowcount > 0


def _today() -> str:
    return datetime.date.today().isoformat()


def use(person: str, kind: str) -> bool:
    """Counts one use of `kind` for a guest if today's limit allows it. The owner and her own work are not counted."""
    if not is_guest(person):
        return True
    limit = LIMITS[kind]
    gid, day = person[2:], _today()
    with _db_lock, _conn() as c:
        c.execute("INSERT OR IGNORE INTO usage (guest_id, day, kind, n) VALUES (?,?,?,0)", (gid, day, kind))
        cur = c.execute("UPDATE usage SET n = n + 1 WHERE guest_id = ? AND day = ? AND kind = ? AND n < ?",
                        (gid, day, kind, limit))
        return cur.rowcount > 0


LIMIT_LINE = {
    "turn": "We've reached today's limit for our conversations, so I have to stop here. I can talk again tomorrow.",
    "act": "I've already started as many things for you today as I can, so I can't start this one until tomorrow.",
    "credit": "I've used up today's lookups for our conversations, so I can't look that up until tomorrow.",
}


# ---------------------------------------------------------------- one request

def _is_internal(request) -> bool:
    host = getattr(getattr(request, "client", None), "host", "") or ""
    if host not in ("127.0.0.1", "::1"):
        return False
    h = request.headers
    return not h.get("x-real-ip") and not h.get("x-forwarded-for")


def who(request) -> Who:
    """Who sent this request. Blocking (it may ask CloudAuth); call it off the event loop."""
    token = _bearer(request.headers)
    cookie = request.cookies.get(CLOUDAUTH_COOKIE, "")
    if token.startswith("rac_") or cookie:
        if _is_owner(cookie if not token.startswith("rac_") else "", token if token.startswith("rac_") else ""):
            return OWNER
    g = guest_by_token(request.cookies.get(GUEST_COOKIE, ""))
    if g is not None:
        return Who("guest", person_of(g["guest_id"]), g["name"], g["guest_id"])
    if _is_internal(request):
        return INTERNAL
    return ANON


def allowed(klass: str, w: Who, method: str, path: str, room_member: bool = False) -> bool:
    if klass == "public" or w.kind == "owner":
        return True
    if klass == "talk":
        return w.kind == "guest"
    if klass == "internal":
        return w.kind == "internal" and (method, path) in INTERNAL_PATHS
    if klass == "room":
        return room_member
    return False


def guest_view(d: Dict[str, Any], keys) -> Dict[str, Any]:
    """Only the fields a guest's page needs from one of her replies."""
    return {k: d[k] for k in keys if k in d}


GUEST_ANSWER_KEYS = ("answer", "spoken_answer", "prosody", "archetype", "tool_badge", "tool_executed", "ui",
                     "ui_note", "backgrounded", "lookup_id", "limit")
GUEST_ARBITRATE_KEYS = ("action", "should_speak", "clarification_phrase", "proactive_proposal", "response_score",
                        "speaker", "target_address", "transcript", "phrase")


def join_page() -> str:
    """Reads the token from after the #, clears it from the address bar, and posts it to set the cookie."""
    return """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport"
content="width=device-width, initial-scale=1"><meta name="referrer" content="no-referrer"><title>Aether</title>
<style>body{font-family:system-ui,sans-serif;background:#0b0d12;color:#d8dbe2;display:flex;align-items:center;
justify-content:center;height:100vh;margin:0}p{max-width:30em;text-align:center;line-height:1.5}</style></head>
<body><p id="m">Opening Aether…</p><script>
(function () {
  var t = decodeURIComponent((location.hash || "").replace(/^#/, ""));
  history.replaceState(null, "", location.pathname);
  var m = document.getElementById("m");
  if (!t) { m.textContent = "This invite link is incomplete."; return; }
  fetch(location.pathname, {method: "POST", headers: {"Content-Type": "application/json"},
                            body: JSON.stringify({token: t}), credentials: "same-origin"})
    .then(function (r) {
      if (r.ok) { location.replace(location.pathname.replace(/join$/, "")); }
      else { m.textContent = "This invite link is not valid any more. Ask the person who sent it for a new one."; }
    })
    .catch(function () { m.textContent = "Could not reach Aether. Try the link again in a minute."; });
})();
</script></body></html>"""


def landing_page() -> str:
    return """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport"
content="width=device-width, initial-scale=1"><title>Aether</title><style>
body{font-family:system-ui,sans-serif;background:#0b0d14;color:#dfe3ee;display:flex;min-height:100vh;
align-items:center;justify-content:center;margin:0}main{max-width:30rem;padding:2rem;line-height:1.6}
a{color:#8fb4ff}</style></head><body><main><h1>Aether</h1>
<p>Aether talks with people her owner has invited. If you were sent an invite link, open it on this device.</p>
<p>Owner? <a href=\"""" + SIGN_IN_URL + """\">Sign in</a>.</p></main></body></html>"""
