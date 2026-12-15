"""
Aether Modular Server
FastAPI backend hosting the Affective Neural Orb UI, System 1 Reflex,
System 2 Atlas Workhorse, her memory and idle reflection, and Edge-TTS Neural Streaming.
"""
import base64
import os
import time
import secrets
import sys
import io
import json
import asyncio
from typing import Optional, Dict, Any, List
from pathlib import Path
from pydantic import BaseModel

# Ensure Aether directory is on sys.path
AETHER_DIR = Path(__file__).resolve().parent
if str(AETHER_DIR) not in sys.path:
    sys.path.insert(0, str(AETHER_DIR))

import numpy as np
from fastapi import FastAPI, Query, HTTPException, UploadFile, File, Form, Header, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse, Response
from fastapi.middleware.cors import CORSMiddleware
import edge_tts

from config import (
    AETHER_HOST,
    AETHER_PORT,
    DEFAULT_TTS_VOICE,
    BASE_DIR
)
from core.s1_reflex import System1Reflex
from core.s2_atlas import System2Atlas
from core.prosody_modulator import ProsodyModulator
from core.telemetry_bus import get_telemetry_bus
from core.diarization import get_diarization_engine
from core.turn_arbiter import get_turn_arbiter
from core.decision_model import get_decision_model
from core.thought_trace_store import get_thought_trace_store
from core.turn_detector import CLIP_LABELS, evaluate_clips, get_turn_detector, save_clip
from core.voice_features import voice_features
from core.transcriber import get_transcriber
from core.roles import aether_role
from core import pointing
from core import access
from tools.suite_bridge import SuiteBridge

app = FastAPI(title="Aether Neuromorphic Voice Copilot", version="1.1.0")

# Restrict CORS to explicit owner origins. No credentials: who is talking is decided by cookies,
# and no other site may send them or read cross-origin responses (core/access.py).
_ALLOWED_ORIGINS = [
    o.strip() for o in os.environ.get(
        "AETHER_ALLOWED_ORIGINS",
        "https://aether.example.com,https://your-site.example.com,http://127.0.0.1:5009,http://127.0.0.1:5014",
    ).split(",") if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-Room-Token"],
)

# Static and Templates
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
app.mount("/aether/static", StaticFiles(directory=str(BASE_DIR / "static")), name="aether_static")

# One Aether, on the VM. Started on Master's workstation, this app only lends its GPU to her (core/roles.py).
AETHER_ROLE = aether_role()

if AETHER_ROLE == "gpu-helper":
    from core import gpu_helper_service
    app.include_router(gpu_helper_service.router)

    @app.middleware("http")
    async def only_the_helper_here(request: Request, call_next):
        if request.url.path.startswith("/helper"):
            return await call_next(request)
        return JSONResponse(status_code=404, content={
            "detail": "This machine only lends its GPU to Aether, who lives on the VM: https://aether.example.com/aether/"})

if AETHER_ROLE == "primary":
    try:
        import room as _room            # her agent room (Aether/room/), when it is there
    except ImportError:
        _room = None
    if _room is not None and getattr(_room, "router", None) is not None:
        app.include_router(_room.router)

    def _room_member(request: Request) -> bool:
        member_of = getattr(_room, "member_of", None) if _room is not None else None
        try:
            return bool(member_of(request)) if callable(member_of) else False
        except Exception:     # noqa: BLE001  (a broken room check lets nobody in)
            return False

    @app.middleware("http")
    async def who_is_talking(request: Request, call_next):
        """Every request is classed (core/access.py); a route in no list is the owner's alone."""
        method, path = request.method, request.url.path
        if method == "OPTIONS" or path.startswith(("/static/", "/aether/static/")):
            return await call_next(request)
        klass = access.route_class(method, path)
        w = await asyncio.to_thread(access.who, request)
        request.state.who = w
        member = klass == "room" and not w.is_owner and await asyncio.to_thread(_room_member, request)
        if not access.allowed(klass, w, method, path, member):
            if w.kind == "anon":
                if method == "GET" and not path.startswith(("/api/", "/internal/")):
                    return HTMLResponse(access.landing_page(), status_code=401)
                return JSONResponse(status_code=401, content={"detail": "sign in first"})
            return JSONResponse(status_code=403, content={"detail": "not for you"})
        return await call_next(request)


def _who(request: Optional[Request]) -> "access.Who":
    """Who sent this request, as the middleware found; the owner when there is no request (tests, Telegram)."""
    w = getattr(getattr(request, "state", None), "who", None) if request is not None else None
    return w if w is not None else access.OWNER


# Initialize Modular Engines (not in the gpu-helper role: no conversation, memory or questions here)
s1_reflex = System1Reflex() if AETHER_ROLE == "primary" else None
suite_bridge = SuiteBridge() if AETHER_ROLE == "primary" else None
s2_atlas = System2Atlas(suite_bridge=suite_bridge) if AETHER_ROLE == "primary" else None
if s2_atlas is not None:      # here only: another process with its own mind (the Telegram daemon) must not answer asks
    try:
        from core import owner_ping
        owner_ping.register(on_go=s2_atlas._guest_build_go, on_drop=s2_atlas._guest_build_dropped,
                            on_unheard=s2_atlas._guest_build_unheard)
    except Exception as e:      # noqa: BLE001
        print(f"[owner-ping] not set up: {e}", flush=True)
prosody_modulator = ProsodyModulator()
_latest_conversation_trace_id: Optional[str] = None

class ReflexRequest(BaseModel):
    transcript: str
    is_owner: Optional[bool] = None      # the page may only lower it (a voice in his room); it never raises it

class DeliberateRequest(BaseModel):
    transcript: str
    s1_eval: Dict[str, Any]
    is_owner: Optional[bool] = None
    decision_info: Optional[Dict[str, Any]] = None
    speaker_info: Optional[Dict[str, Any]] = None
    history: Optional[List[Dict[str, Any]]] = None
    after_noise: bool = False    # doc 07: noise cut her off and nothing followed; she may carry on
    screen: bool = False         # the reply is shown on her page, which can draw a block (core/genui.py)

class LookRequest(BaseModel):
    """Master shows her one frame of his screen or camera and asks about it (core/pointing.py)."""
    question: str
    image: str                   # a data URL: JPEG, PNG or WebP
    history: Optional[List[Dict[str, Any]]] = None

class SpeechCut(BaseModel):
    """Doc 07: how far her voice got before it was cut off, measured in the browser."""
    cause: str
    wanted: str = ""
    said: str = ""
    unsaid: str = ""
    master: Optional[str] = None
    precision: str = "unknown"
    played_s: Optional[float] = None
    total_s: Optional[float] = None
    trace_id: Optional[str] = None

class SpokeUp(BaseModel):
    """Doc 06: the page's answer to her speaking up: "claim" (it plays it now) or "not_now" (busy)."""
    outcome: str


class NoteClose(BaseModel):
    status: str                  # done | dropped
    words: str                   # what Master says about it: the evidence that closes it


class ArbitrateRequest(BaseModel):
    transcript: str
    pitch_hz: Optional[float] = None
    is_direct_addressing: bool = False
    history: Optional[List[Dict[str, Any]]] = None
    speaker_override: Optional[Dict[str, Any]] = None

class SpeakerProfilePatch(BaseModel):
    name: Optional[str] = None
    relationship: Optional[str] = None
    location: Optional[str] = None
    notes: Optional[str] = None

class CalibratePitchRequest(BaseModel):
    pitch_hz: float

class AmbientRequest(BaseModel):
    cue_text: str
    audio_features: Optional[Dict[str, float]] = None
    visual_description: Optional[str] = ""
    threshold: Optional[float] = 0.50

@app.get("/", response_class=HTMLResponse)
async def serve_index(request: Request):
    """Her page: the whole of it for the owner, the talk part for an invited guest, a short note for anyone else."""
    w = _who(request)
    if w.kind not in ("owner", "guest"):
        return HTMLResponse(access.landing_page())
    template_path = BASE_DIR / "templates" / "aether.html"
    if not template_path.exists():
        raise HTTPException(status_code=404, detail="Template not found")
    with open(template_path, "r", encoding="utf-8") as f:
        page = f.read()
    if w.is_guest:
        page = page.replace("<html lang=\"en\"", "<html lang=\"en\" data-role=\"guest\"", 1)
        guest = json.dumps({"name": w.name}).replace("<", "\\u003c")
        page = page.replace("</head>", f"<script>window.AETHER_GUEST = {guest};</script>\n</head>", 1)
    return HTMLResponse(page)


@app.get("/join")
async def join_page():
    """An invite link (/join#<token>): the token is after the #, which the browser keeps to itself, so neither
    nginx nor uvicorn logs it. This page posts it back in a request body."""
    resp = HTMLResponse(access.join_page())
    resp.headers["Referrer-Policy"] = "no-referrer"
    resp.headers["Cache-Control"] = "no-store"
    return resp


class JoinBody(BaseModel):
    token: str


@app.post("/join")
async def join(body: JoinBody):
    """Sets the guest's cookie for a valid invite token."""
    token = (body.token or "").strip()
    g = await asyncio.to_thread(access.guest_by_token, token) if token else None
    if g is None:
        return JSONResponse(content={"ok": False}, status_code=404)
    resp = JSONResponse(content={"ok": True})
    resp.set_cookie(access.GUEST_COOKIE, token, max_age=access.GUEST_COOKIE_DAYS * 86400, path="/",
                    httponly=True, secure=True, samesite="lax")
    resp.headers["Referrer-Policy"] = "no-referrer"
    return resp


class GuestCreate(BaseModel):
    name: str


@app.post("/api/aether/guests")
async def create_guest(req: GuestCreate):
    """The owner invites someone: the link is shown this once."""
    try:
        return JSONResponse(content=await asyncio.to_thread(access.create_guest, req.name))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/aether/guests")
async def list_guests():
    return JSONResponse(content={"guests": await asyncio.to_thread(access.list_guests)})


@app.delete("/api/aether/guests/{guest_id}")
async def revoke_guest(guest_id: str):
    return JSONResponse(content={"revoked": await asyncio.to_thread(access.revoke_guest, guest_id)})

@app.get("/curiosity", response_class=HTMLResponse)
async def serve_curiosity_tree():
    """The curiosity tree: how her questions, trains of thought and findings branch."""
    return (BASE_DIR / "templates" / "curiosity.html").read_text(encoding="utf-8")


@app.get("/mind", response_class=HTMLResponse)
async def serve_inner_life():
    """Her inner life: every memory she gathers, and a live log of what her mind is doing."""
    return (BASE_DIR / "templates" / "mind.html").read_text(encoding="utf-8")


@app.get("/api/aether/inner-log")
async def get_inner_log(since: float = Query(0.0, ge=0.0), limit: int = Query(200, ge=1, le=1000)):
    """What her mind actually did, newest first: exploring (with what she weighed), thoughts (with what they were
    given and how they were judged), memories coming back, feelings, conversation and memories written."""
    from explorer.config import DEFAULT as explorer_cfg
    from core.thought_trace_store import TRACE_DB_PATH
    from mind.inner_log import build
    return JSONResponse(content={"entries": build(explorer_cfg.db_path, str(TRACE_DB_PATH), explorer_cfg.events_db_path,
                                                  explorer_cfg.mind_db_path, since=since, limit=limit)})


@app.get("/api/aether/curiosity-tree")
async def get_curiosity_tree(chains: int = Query(40, ge=0, le=200)):
    """Her questions, what set them off, follow-ups, trains of thought about them and how each ended, plus what she
    is doing right now. Built only from what was recorded."""
    from explorer.config import DEFAULT as explorer_cfg
    from explorer.curiosity_tree import build
    from explorer.ledger import GoalLedger
    from core.thought_trace_store import TRACE_DB_PATH
    tree = build(explorer_cfg.db_path, str(TRACE_DB_PATH), explorer_cfg.mind_db_path, chain_limit=chains)
    last = GoalLedger(explorer_cfg.db_path).last_cycle()
    chain = _heartbeat_instance.active_chain if _heartbeat_instance else None
    tree["now"] = {
        "explorer_last": {"at": last["ts"], "outcome": last["outcome"], "goal_id": last["goal_id"]} if last else None,
        "thinking_about": {"chain_id": f"chain-{chain.chain_id}", "topic": chain.topic, "step": chain.step}
                          if chain and not chain.is_completed else None,
    }
    return JSONResponse(content=tree)


@app.post("/api/aether/reflex")
async def execute_reflex(req: ReflexRequest, request: Request = None):
    """
    System 1 Somatic Reflex (<30ms).
    Computes 12D affective impulse, archetype, circulating chemicals, and conversational filler.
    """
    global _heartbeat_instance
    w = _who(request)
    is_owner = w.is_owner and req.is_owner is not False
    if req.transcript.strip():
        _master_turn["until"] = time.time() + MASTER_TURN_MAX_S   # the explorer's embeds wait until she has answered
    if (is_owner or w.is_guest) and req.transcript.strip():
        _preempt(w)
    if _heartbeat_instance and is_owner and req.transcript.strip():
        _heartbeat_instance.interrupt_with_stimulus(req.transcript, "USER_SPEECH")

    eval_result = s1_reflex.evaluate(req.transcript, is_owner=is_owner)
    if w.is_guest:
        eval_result["tool_intent"] = "NONE"     # what she starts for a guest is her own decision, never their wording
    if eval_result.get("tool_intent") != "DELEGATE_TASK":
        # Only what really runs gets a badge: the keyword intents never ran anything ("I got bad news today" showed a
        # news spinner, 2026-12-10). The turn picks its own tool beside recall and says so as it starts it.
        eval_result["tool_intent"] = "NONE"
    eval_result["reflex_filler"] = _holding_line(req.transcript, eval_result)
    # filler_now: the line says what she is about to do, so the page speaks it at once instead of after HOLDING_MS.
    eval_result["filler_now"] = False
    if eval_result.get("tool_intent") == "DELEGATE_TASK":
        eval_result["reflex_filler"], eval_result["filler_now"] = "I'll hand this to a helper.", True
    return JSONResponse(content=eval_result)


HOLDING_LINES = ("Let me think about that.", "One moment.")


def _holding_line(transcript: str, ev: dict) -> str:
    """What she says if nothing else has been said when the answer is slow. Which lookup a turn runs is decided in
    the turn itself (core/instinct.py), which says so the moment it starts one; this line promises nothing."""
    if ev.get("is_adversarial") or ev.get("archetype") == "EMPATHIC_INQUIRY":
        return HOLDING_LINES[1]
    return HOLDING_LINES[0]


# One conversation turn at a time, off the event loop, so her voice (/api/aether/tts) is served while she thinks.
_turn_lock = asyncio.Lock()
_turn_holder = {"person": ""}      # whose turn holds the lock: someone else waiting is told so


def _preempt(w: "access.Who") -> None:
    """He spoke: a lookup she is waiting on moves to the background. A guest moves only their own."""
    preempt = getattr(s2_atlas, "preempt_active_lookup", None)
    if callable(preempt):
        if w.kind == "guest":
            preempt(person=w.person)
        else:
            preempt()


def _guest_speaker(w: "access.Who") -> Dict[str, Any]:
    prof = None
    try:
        from core.speaker_profiles import get_speaker_store
        prof = get_speaker_store().get(w.person)
    except Exception:     # noqa: BLE001
        prof = None
    return {"is_owner": False, "speaker_id": w.person, "speaker_name": w.name, "remote": True,
            "speaker_profile": prof or {"name": w.name, "is_master": False}}


def _deliberate(req: DeliberateRequest, on_event=None, w: Optional["access.Who"] = None) -> dict:
    w = w or access.OWNER
    if w.is_guest:
        # Nothing the guest's page says about who is talking, how they sound or what to run is used.
        s1_eval = s1_reflex.evaluate(req.transcript, is_owner=False)
        s1_eval["tool_intent"] = "NONE"
        return s2_atlas.deliberate(transcript=req.transcript, s1_eval=s1_eval, is_owner=False, decision_info=None,
                                   history=req.history, after_noise=False, on_event=on_event, screen=req.screen,
                                   speaker_info=_guest_speaker(w), person=w.person, person_name=w.name)
    return s2_atlas.deliberate(transcript=req.transcript, s1_eval=req.s1_eval, is_owner=req.is_owner is not False,
                               decision_info=req.decision_info, history=req.history, after_noise=req.after_noise,
                               on_event=on_event, screen=req.screen, speaker_info=req.speaker_info)


def _limit_answer(w: "access.Who") -> Optional[dict]:
    """A guest past today's turns hears it plainly, and no model is called."""
    if not w.is_guest or access.use(w.person, "turn"):
        return None
    line = access.LIMIT_LINE["turn"]
    return {"answer": line, "spoken_answer": line, "limit": "turn"}


def _busy_line(w: "access.Who") -> Optional[str]:
    holder = _turn_holder["person"]
    if not _turn_lock.locked() or not holder or holder == (w.person or "master"):
        return None
    if w.is_guest:
        return "Give me a moment, I'm in the middle of another conversation."
    return f"Give me a moment, I'm finishing with {access.name_of(holder)}."


async def _run_turn(req: DeliberateRequest, w: "access.Who", on_event=None) -> dict:
    if req.transcript.strip() and not req.after_noise and (w.is_guest or req.is_owner is not False):
        _preempt(w)
    busy = _busy_line(w)
    if busy and on_event is not None:
        on_event({"event": "stall", "kind": "busy", "text": busy})
    async with _turn_lock:
        _turn_holder["person"] = w.person or "master"
        try:
            return await asyncio.to_thread(_deliberate, req, on_event, w)
        finally:
            _turn_holder["person"] = ""


@app.post("/api/aether/deliberate-stream")
async def execute_deliberation_stream(req: DeliberateRequest, request: Request = None):
    """The same turn as /deliberate, as NDJSON lines: {"event": "stall", "text"} the moment she starts something that
    takes time (the page speaks it at once), {"event": "delta", "text"} each piece of her reply as the model writes
    it ({"event": "delta", "restart": true}: what came so far is void), then {"event": "answer", "result": <what
    /deliberate returns>}, which is what she says."""
    loop = asyncio.get_running_loop()
    events: asyncio.Queue = asyncio.Queue()

    def on_event(ev: dict) -> None:
        loop.call_soon_threadsafe(events.put_nowait, ev)

    w = _who(request)
    limited = _limit_answer(w)

    async def run() -> dict:
        if limited is not None:
            return limited
        return await _run_turn(req, w, on_event)

    async def lines():
        job = asyncio.ensure_future(run())
        while True:
            getter = asyncio.ensure_future(events.get())
            done, _ = await asyncio.wait({job, getter}, return_when=asyncio.FIRST_COMPLETED)
            if getter in done:
                yield json.dumps(getter.result()) + "\n"
                continue
            getter.cancel()
            while not events.empty():
                yield json.dumps(events.get_nowait()) + "\n"
            try:
                result = _after_deliberation(job.result(), w)
            except Exception as e:      # noqa: BLE001  (the page must hear that the turn failed, not wait)
                yield json.dumps({"event": "error", "detail": f"{type(e).__name__}: {e}"}) + "\n"
                return
            yield json.dumps({"event": "answer", "result": result}, default=str) + "\n"
            return

    return StreamingResponse(lines(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/aether/look")
async def look(req: LookRequest):
    """She answers about the picture Master shows her, pointing at what she means: {ok, answer, points: [{x, y,
    label, share}], model}. x and y are 0..1 of the picture; share is how far into her answer the point comes."""
    try:
        async with _turn_lock:
            _turn_holder["person"] = "master"
            try:
                return JSONResponse(content=await asyncio.to_thread(pointing.ask, req.question, req.image, req.history))
            finally:
                _turn_holder["person"] = ""
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/aether/deliberate")
async def execute_deliberation(req: DeliberateRequest, request: Request = None):
    """
    System 2 Atlas Deliberation.
    Orchestrates tools, retrieves salient episodic memories, generates answer,
    and potentiates attended memory mass (Hebbian learning).
    """
    w = _who(request)
    limited = _limit_answer(w)
    if limited is not None:
        return JSONResponse(content=limited)
    deliberation_result = await _run_turn(req, w)
    return JSONResponse(content=_after_deliberation(deliberation_result, w))


def _after_deliberation(deliberation_result: dict, w: Optional["access.Who"] = None) -> dict:
    global _latest_conversation_trace_id
    if w is not None and w.is_guest:
        _master_turn["until"] = 0.0
        if deliberation_result.get("trace_id"):
            _latest_conversation_trace_id = deliberation_result.get("trace_id")
        # A guest's page gets only what it shows; her reply is not heard in the owner's room (no turn-taking note).
        return {**access.guest_view(deliberation_result, access.GUEST_ANSWER_KEYS),
                "salient_memories": [], "speaker_updates": []}
    if deliberation_result.get("backgrounded"):
        return deliberation_result
    _master_turn["until"] = 0.0
    if deliberation_result.get("trace_id"):
        _latest_conversation_trace_id = deliberation_result.get("trace_id")
    # Notify decision model and turn recency tracker
    try:
        dm = get_decision_model()
        if deliberation_result.get("answer"):
            dm.notify_agent_spoke(deliberation_result.get("answer", ""))
    except Exception as e:
        print("Warning: Failed to notify decision model of agent speech:", e)
    return deliberation_result

@app.get("/api/aether/preferences")
async def get_preferences_list():
    """How Master likes her to talk (doc 08): the list she keeps, and its recent changes."""
    from config import PREFERENCES
    from core.preferences import MAX_ITEMS, get_preferences
    prefs = get_preferences()
    return {"enabled": PREFERENCES, "max": MAX_ITEMS, "items": prefs.items(), "log": prefs.log(30)}


@app.delete("/api/aether/preferences/{pref_id}")
async def purge_preference(pref_id: int):
    """Master purges one from the console; her next reply no longer has it."""
    from core.preferences import get_preferences
    item = get_preferences().remove(pref_id, by="console")
    if item is None:
        raise HTTPException(status_code=404, detail=f"preference {pref_id} not found")
    return {"removed": item}


@app.post("/api/aether/speech-cut")
async def speech_cut(cut: SpeechCut):
    """Her voice was cut off (doc 07): keeps what she wanted to say, what played and what cut her off."""
    from core import what_master_heard
    try:                                     # doc 06: being cut off is one of the cues of how he took her speaking up
        from mind import service as mind_service
        tm = getattr(mind_service.get_mind(), "two_minds", None) if mind_service.enabled() else None
        if tm is not None:
            tm.on_cut(cut.trace_id, cut.cause)
    except Exception as e:
        print(f"[Aether] two minds did not hear of the cut: {e}", flush=True)
    return JSONResponse(content=await asyncio.to_thread(what_master_heard.record, cut.model_dump()))


def _two_minds():
    from mind import service as mind_service
    if not mind_service.enabled():
        raise HTTPException(status_code=503, detail="her mind is switched off (AETHER_MIND_V2=0)")
    tm = getattr(mind_service.get_mind(), "two_minds", None)
    if tm is None:
        raise HTTPException(status_code=503, detail="two minds is unavailable")
    return tm


@app.post("/api/aether/spoke-up/{offer_id}")
async def spoke_up(offer_id: str, req: SpokeUp):
    """Doc 06: the page took her unprompted words ("claim": only the first page plays them) or was busy ("not_now")."""
    return JSONResponse(content=await asyncio.to_thread(_two_minds().claim, offer_id, req.outcome))


@app.get("/api/aether/two-minds")
async def get_two_minds():
    """Doc 06: what the conversation handed her inner mind, replies she doubted, what waits to be said, what she said
    unprompted and how he seemed to take it, and her restraint."""
    return JSONResponse(content=await asyncio.to_thread(_two_minds().state))


@app.get("/api/aether/background-lookups")
async def get_background_lookups():
    """Active and recently finished background lookups moved off the foreground turn when Master spoke back."""
    mgr = getattr(s2_atlas, "bg_lookups", None)
    if mgr is None:
        return JSONResponse(content={"active_wait": None, "running": [], "ready": [], "delivered": []})
    return JSONResponse(content=mgr.state())


@app.post("/api/aether/background-lookups/{lookup_id}/claim")
async def claim_background_lookup(lookup_id: str, req: SpokeUp, request: Request = None):
    """Browser claims a finished background lookup push (`claim`) or defers it (`not_now`) to the next turn.
    Only the person it was looked up for can claim it."""
    mgr = getattr(s2_atlas, "bg_lookups", None)
    if mgr is None:
        return JSONResponse(content={"ok": False, "spoken": False})
    return JSONResponse(content=mgr.claim_proactive(lookup_id, req.outcome, person=_who(request).person or "master"))


def _keep_note(decision: dict, mind=None) -> dict:
    """A PASSIVE_MEMORY_CAPTURE decision carries the note Master asked her to keep; it goes into her memory so it
    comes back when the subject does. Sets `memo_saved` (the memory id) or `memo_error` on the decision."""
    memo = decision.get("memo_data") or {}
    content = str(memo.get("content") or "").strip()
    if decision.get("action") != "PASSIVE_MEMORY_CAPTURE" or not content:
        return decision
    title = str(memo.get("title") or "").strip() or content[:40]
    try:
        if mind is None:
            from mind import service as mind_service
            if not mind_service.enabled():
                decision["memo_error"] = "her memory is switched off (AETHER_MIND_V2=0)"
                return decision
            mind = mind_service.get_mind()
        decision["memo_saved"] = mind.record_episode(
            f"Master asked me to remember: {content}", f"Kept it as a note: {title}", "SUCCESS", content)
        if getattr(mind, "notes", None) is not None:      # doc 05: also written down, in exact words
            try:
                note, why = mind.notes.add("note", content, by="master", quote=content, node_id=decision["memo_saved"],
                                           why="Master asked me to keep it")
                if note and not why:
                    decision["note_id"] = note["note_id"]
            except Exception as e:
                print(f"[Aether] the note was kept as a memory but not written down: {e}", flush=True)
    except Exception as e:
        decision["memo_error"] = f"{type(e).__name__}: {e}"
    return decision

def _accepts(fn, name: str) -> bool:
    import inspect
    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


@app.post("/api/aether/arbitrate")
async def arbitrate_turn(req: ArbitrateRequest, request: Request = None):
    """
    Subconscious Cognitive Decision Model.
    Evaluates transcript, contextual dialogue, hindbrain memories, and acoustic pitch.
    Determines action:
    - SPEAK    -> should_speak = True (direct address / command / question)
    - PROPOSE  -> should_speak = True (proactive insight from hindbrain memory)
    - CLARIFY  -> should_speak = True (politely asks "Master, are you speaking to me?")
    - OBSERVE  -> should_speak = False (ambient room chatter / third-party speech)
    - PASSIVE_MEMORY_CAPTURE -> should_speak = False
    """
    w = _who(request)
    dm = get_decision_model()
    extra = {"person": w.person or "master"} if _accepts(dm.evaluate, "person") else {}
    decision = dm.evaluate(
        transcript=req.transcript,
        pitch_hz=None if w.is_guest else req.pitch_hz,
        is_direct_addressing=req.is_direct_addressing,
        speaker_override=_guest_speaker(w) if w.is_guest else req.speaker_override,
        recent_history=req.history,
        **extra,
    )

    global _latest_conversation_trace_id
    if decision.get("trace_id"):
        _latest_conversation_trace_id = decision.get("trace_id")

    if w.is_guest:      # a guest's "remember this" is not one of his notes; their page gets only what it shows
        return JSONResponse(content=access.guest_view(decision, access.GUEST_ARBITRATE_KEYS))
    return JSONResponse(content=_keep_note(decision))

@app.post("/api/aether/arbitrate-audio")
async def arbitrate_audio(
    file: UploadFile = File(...),
    transcript: Optional[str] = Form(None),
    is_direct_addressing: bool = Form(False)
):
    """
    Direct Audio Chunk Ingestion & Diarization.
    Decodes audio to PCM, extracts F0 pitch autocorrelation, determines speaker register,
    and classifies conversational turn action.
    """
    audio_bytes = await file.read()
    diarization = get_diarization_engine()
    speaker_info = diarization.identify_speaker(audio_bytes=audio_bytes)

    text = transcript or ""
    arbiter = get_turn_arbiter()
    decision = arbiter.arbitrate(
        transcript=text,
        speaker_override=speaker_info,
        is_direct_addressing=is_direct_addressing
    )
    return JSONResponse(content=_keep_note(decision))

@app.post("/api/aether/calibrate-pitch")
async def calibrate_pitch(req: CalibratePitchRequest):
    """Calibrates owner vocal pitch centroid."""
    diarization = get_diarization_engine()
    success = diarization.calibrate_owner(req.pitch_hz)
    return JSONResponse(content={
        "success": success,
        "owner_centroid": diarization.owner_centroid,
        "owner_min_pitch": diarization.owner_min_pitch,
        "owner_max_pitch": diarization.owner_max_pitch
    })

@app.get("/api/aether/speaker-status")
async def get_speaker_status():
    """Returns speaker diarization parameters, voiceprint readiness, and profile stats."""
    diarization = get_diarization_engine()
    vp = diarization.voiceprint
    st = diarization.store
    return JSONResponse(content={
        "owner_name": diarization.owner_name,
        "owner_centroid": diarization.owner_centroid,
        "owner_range": [diarization.owner_min_pitch, diarization.owner_max_pitch],
        "female_range": [diarization.female_min_pitch, diarization.female_max_pitch],
        "child_range": [diarization.child_min_pitch, diarization.child_max_pitch],
        "owner_utterances": diarization.owner_utterance_count,
        "other_utterances": diarization.other_utterance_count,
        "voiceprint_ready": bool(vp and vp.available),
        "voiceprint_reason": vp.reason if vp else "disabled",
        "master_enrolled": bool(st and st.master_enrolled()),
        "profiles_count": len(st.list_profiles()) if st else 0,
    })

@app.post("/api/aether/identify-speaker")
async def identify_speaker_pcm(request: Request):
    """Identify speaker from raw mono 16 kHz float32 PCM samples (for browser-STT turns or voice checks)."""
    body = await request.body()
    if not body or len(body) % 4:
        raise HTTPException(status_code=400, detail="expected float32 samples")
    if len(body) > 4 * 16000 * 60:
        raise HTTPException(status_code=413, detail="more than 60 s of audio")
    w = _who(request)
    if w.is_guest:      # known by their link, not their voice: no stored profiles, no voiceprint changes
        return JSONResponse(content=_guest_speaker(w))
    samples = np.frombuffer(body, dtype="<f4").copy()
    info = await asyncio.to_thread(get_diarization_engine().identify_speaker, audio_np=samples)
    return JSONResponse(content=info)

@app.get("/api/aether/speakers")
async def list_speakers():
    """List Master and all saved personal speaker profiles (without raw voiceprint bytes)."""
    diarization = get_diarization_engine()
    st = diarization.store
    vp = diarization.voiceprint
    return JSONResponse(content={
        "voiceprint_ready": bool(vp and vp.available),
        "voiceprint_reason": vp.reason if vp else "disabled",
        "master_enrolled": bool(st and st.master_enrolled()),
        "profiles": st.list_profiles() if st else [],
    })

@app.post("/api/aether/speakers/enroll")
async def enroll_speaker_endpoint(
    name: str = Form(""),
    is_master: bool = Form(False),
    relationship: str = Form(""),
    location: str = Form(""),
    notes: str = Form(""),
    speaker_id: Optional[str] = Form(None),
    file: Optional[UploadFile] = File(None),
):
    """Enroll or update a speaker's profile and optional voiceprint from audio (WAV/WebM/OGG or raw float32 PCM)."""
    audio_bytes = await file.read() if file is not None else None
    diarization = get_diarization_engine()
    try:
        prof = await asyncio.to_thread(
            diarization.enroll_speaker,
            audio_bytes=audio_bytes,
            name=name,
            is_master=is_master,
            relationship=relationship,
            location=location,
            notes=notes,
            speaker_id=speaker_id,
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except RuntimeError as re_err:
        raise HTTPException(status_code=503, detail=str(re_err))
    return JSONResponse(content={"ok": True, "profile": prof})

@app.patch("/api/aether/speakers/{speaker_id}")
async def patch_speaker(speaker_id: str, req: SpeakerProfilePatch):
    """Update a speaker's personal metadata (location, relationship, notes, guest name)."""
    st = get_diarization_engine().store
    if st is None:
        raise HTTPException(status_code=503, detail="Speaker store disabled")
    prof = st.update_profile(
        speaker_id,
        name=req.name,
        relationship=req.relationship,
        location=req.location,
        notes=req.notes,
    )
    if prof is None:
        raise HTTPException(status_code=404, detail="Speaker profile not found")
    return JSONResponse(content={"ok": True, "profile": prof})

@app.post("/api/aether/speakers/{speaker_id}/reset-voice")
async def reset_speaker_voice(speaker_id: str):
    """Clear a speaker's voiceprint so it can be re-recorded cleanly (allowed for Master too)."""
    st = get_diarization_engine().store
    if st is None:
        raise HTTPException(status_code=503, detail="Speaker store disabled")
    prof = st.reset_voiceprint(speaker_id)
    if prof is None:
        raise HTTPException(status_code=404, detail="Speaker profile not found")
    return JSONResponse(content={"ok": True, "profile": prof})

@app.delete("/api/aether/speakers/{speaker_id}")
async def delete_speaker(speaker_id: str):
    """Remove a non-Master speaker profile."""
    st = get_diarization_engine().store
    if st is None:
        raise HTTPException(status_code=503, detail="Speaker store disabled")
    try:
        ok = st.delete_profile(speaker_id)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    if not ok:
        raise HTTPException(status_code=404, detail="Speaker profile not found")
    return JSONResponse(content={"ok": True, "deleted": speaker_id})

@app.get("/api/aether/voice-features")
async def get_voice_features():
    """Which turn-taking features are on here, and why the others are not (core/voice_features.py), and whether
    nano can transcribe him (core/transcriber.py)."""
    return JSONResponse(content={**voice_features(), "transcriber": await asyncio.to_thread(get_transcriber().status)})

@app.post("/api/aether/transcribe")
async def transcribe_turn(request: Request):
    w = _who(request)
    """What Master said, from Cohere nano (core/transcriber.py). Body: mono float32 little-endian at 16 kHz.
    503 when no copy of nano answered: the browser then keeps its own recogniser's words."""
    body = await request.body()
    if not body or len(body) % 4:
        raise HTTPException(status_code=400, detail="expected float32 samples")
    if len(body) > 4 * 16000 * 60:
        raise HTTPException(status_code=413, detail="more than 60 s of audio")
    samples = np.frombuffer(body, dtype="<f4").copy()
    tr_task = asyncio.to_thread(get_transcriber().transcribe, body)
    if w.is_guest:      # an invited guest is known by their link, not their voice
        result, spk_info = await tr_task, None
    else:
        spk_task = asyncio.to_thread(get_diarization_engine().identify_speaker, audio_np=samples)
        result, spk_info = await asyncio.gather(tr_task, spk_task)
    if result is None:
        raise HTTPException(status_code=503, detail=get_transcriber().last_error or "nano did not answer")
    out = dict(result)
    if isinstance(spk_info, dict):
        out["speaker"] = spk_info
    return JSONResponse(content=out)

@app.post("/api/aether/end-of-turn")
async def end_of_turn(request: Request):
    """Has Master finished, or only paused? Body: the turn so far, mono float32 little-endian at 16 kHz."""
    if not voice_features()["smart_turn"]["on"]:
        raise HTTPException(status_code=503, detail=voice_features()["smart_turn"]["reason"])
    body = await request.body()
    if not body or len(body) % 4:
        raise HTTPException(status_code=400, detail="expected float32 samples")
    if len(body) > 4 * 16000 * 60:
        raise HTTPException(status_code=413, detail="more than 60 s of audio")
    samples = np.frombuffer(body, dtype="<f4")
    return JSONResponse(content=await asyncio.to_thread(get_turn_detector().predict, samples))

@app.get("/turn-clips", response_class=HTMLResponse)
async def turn_clips_page():
    """Record finished and unfinished sentences, and see how Smart Turn does on them."""
    return HTMLResponse((BASE_DIR / "templates" / "turn_clips.html").read_text(encoding="utf-8"))

@app.post("/api/aether/turn-clips/{label}")
async def add_turn_clip(label: str, request: Request):
    """Keeps one recorded turn (float32, 16 kHz) as 'complete' or 'incomplete' in data/turn_clips."""
    if label not in CLIP_LABELS:
        raise HTTPException(status_code=400, detail=f"label must be one of {CLIP_LABELS}")
    body = await request.body()
    if not body or len(body) % 4 or len(body) > 4 * 16000 * 60:
        raise HTTPException(status_code=400, detail="expected up to 60 s of float32 samples")
    path = save_clip(label, np.frombuffer(body, dtype="<f4"))
    return JSONResponse(content={"saved": path.name, "label": label})

@app.get("/api/aether/turn-clips")
async def get_turn_clip_results():
    """Smart Turn on every recorded clip: right per label, accuracy, median time."""
    if not voice_features()["smart_turn"]["on"]:
        raise HTTPException(status_code=503, detail=voice_features()["smart_turn"]["reason"])
    return JSONResponse(content=await asyncio.to_thread(evaluate_clips, get_turn_detector()))

@app.post("/api/aether/ambient")
async def process_ambient_stream(req: AmbientRequest):
    """What she overhears (room chatter, music, on-screen text): noted as a percept, and whatever it brings back
    from her memory is held in mind. She does not speak."""
    from mind import service as mind_service
    from mind.events import EventType, Origin
    if not mind_service.enabled() or not req.cue_text.strip():
        return JSONResponse(content={"status": "IGNORED", "surfaced_memories": [], "should_speak": False})
    surfaced = mind_service.get_mind().surface(req.cue_text, source=EventType.PERCEPT, origin=Origin.SENSOR)
    return JSONResponse(content={"status": "OK", "should_speak": False,
                                 "surfaced_memories": [{"memory_id": m["memory_id"], "title": m["title"]}
                                                       for m in surfaced["memories"]]})

@app.get("/api/aether/thought-traces")
async def get_thought_traces(
    limit: int = Query(100, ge=1, le=1000, description="Number of traces to return"),
    offset: int = Query(0, ge=0, description="Pagination offset"),
    category: Optional[str] = Query(None, description="Filter by category"),
    search: Optional[str] = Query(None, description="Search keyword")
):
    """Returns rolling thought process traces (the newest first; the buffer keeps the last MAX_TRACES_CAP)."""
    store = get_thought_trace_store()
    return JSONResponse(content=store.get_recent_traces(
        limit=limit,
        offset=offset,
        category=category,
        search_query=search
    ))

@app.get("/api/aether/thought-traces/{trace_id}")
async def get_thought_trace_detail(trace_id: str):
    """Returns the full cognitive trace including system prompt, conversation chain, and raw response."""
    store = get_thought_trace_store()
    trace = store.get_trace_by_id(trace_id)
    if not trace:
        raise HTTPException(status_code=404, detail=f"Thought trace '{trace_id}' not found.")
    return JSONResponse(content=trace)

@app.get("/api/aether/thought-traces/lineage/{chain_id}")
async def get_thought_chain_lineage(chain_id: str):
    """Returns all sequential thought steps belonging to a specific cognitive chain."""
    store = get_thought_trace_store()
    return JSONResponse(content={"chain_id": chain_id, "steps": store.get_chain_lineage(chain_id)})

@app.get("/api/aether/thought-chains")
async def get_thought_chains(limit: int = Query(50, ge=1, le=100)):
    """Returns grouped cohesive cognitive chains/threads for the single-thread view."""
    store = get_thought_trace_store()
    active_cid = None
    global _heartbeat_instance
    if _heartbeat_instance and _heartbeat_instance.active_chain:
        active_cid = _heartbeat_instance.active_chain.chain_id
    return JSONResponse(content={
        "chains": store.get_recent_chains(limit=limit, active_chain_id=active_cid),
        "active_chain_id": active_cid
    })

@app.get("/api/aether/thought-traces-stats")
async def get_thought_traces_stats():
    """Returns statistics on stored thought traces."""
    store = get_thought_trace_store()
    return JSONResponse(content=store.get_stats())

@app.get("/api/aether/latest-call-telemetry")
async def get_latest_call_telemetry(scope: Optional[str] = Query(None)):
    """
    Returns the full raw payload and response of the latest LLM/decision invocation.
    scope='heartbeat' -> forces returning the active Forebrain heartbeat LLM call telemetry.
    scope='conversation' -> returns the latest user-agent conversational turn trace.
    default (no scope) -> prioritizes heartbeat if active/recent, otherwise conversational trace.
    """
    global _heartbeat_instance, _latest_conversation_trace_id

    if scope == "heartbeat" and _heartbeat_instance:
        return JSONResponse(content=_heartbeat_instance.latest_llm_call or {})

    if scope == "conversation" and _latest_conversation_trace_id:
        try:
            store = get_thought_trace_store()
            trace = store.get_trace_by_id(_latest_conversation_trace_id)
            if trace:
                return JSONResponse(content=trace)
        except Exception:
            pass

    # Default prioritization: If heartbeat has an active call, prefer it for thought inspection
    if _heartbeat_instance and _heartbeat_instance.latest_llm_call:
        return JSONResponse(content=_heartbeat_instance.latest_llm_call)

    if _latest_conversation_trace_id:
        try:
            store = get_thought_trace_store()
            trace = store.get_trace_by_id(_latest_conversation_trace_id)
            if trace:
                return JSONResponse(content=trace)
        except Exception:
            pass

    return JSONResponse(content={})

@app.get("/api/aether/neural-state")
async def get_neural_state():
    """What she is thinking over right now (or why she is quiet), how she feels and the machine's load."""
    if _heartbeat_instance:
        return JSONResponse(content=_heartbeat_instance.get_neural_state())
    return JSONResponse(content={"status": "INITIALIZING"})

@app.get("/api/aether/telemetry-stream")
async def telemetry_stream(request: Request = None):
    """
    Out-of-band Server-Sent Events (SSE) stream for non-blocking UI telemetry.
    Streams her thoughts and answers as they happen.
    """
    bus = get_telemetry_bus()
    key = _who(request).person or "master"     # each person hears only what is addressed to them

    async def event_generator():
        yield "event: init\ndata: {}\n\n"
        async for event in bus.subscribe(key=key):
            event_type = event.get("type", "message")
            yield f"event: {event_type}\ndata: {json.dumps(event)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )

@app.get("/api/aether/aspirations")
async def list_aspirations():
    """Her aspirations (never finished, no percentage) with what she found out, is asking and is waiting on under
    each, from her explorer's question list."""
    global _filing
    from explorer.aspirations import Filing, overview
    from explorer.config import DEFAULT as explorer_cfg
    from explorer.ledger import GoalLedger
    from mind import service as mind_service
    if _filing is None:
        _filing = Filing(mind_service.get_mind().embedder, explorer_cfg)
    ledger = GoalLedger(explorer_cfg.db_path, _filing.embedder.embedder_id)
    _filing.file_all(ledger)          # questions asked in conversation or since the explorer's last cycle
    return JSONResponse(content={"aspirations": overview(ledger, explorer_cfg)})

_filing = None


@app.get("/asks", response_class=HTMLResponse)
async def serve_asks():
    """What she has put to Master, each in full (her brief and what it rests on), with a place to answer."""
    return (BASE_DIR / "templates" / "asks.html").read_text(encoding="utf-8")


@app.get("/api/aether/moves")
async def list_moves(status: str = Query("for_master,accepted,rejected")):
    from explorer.aspirations import for_master
    from explorer.config import DEFAULT as explorer_cfg
    from explorer.ledger import GoalLedger
    from mind import service as mind_service
    mind = mind_service.get_mind()
    statuses = tuple(s for s in status.split(",") if s)
    return JSONResponse(content={"moves": for_master(GoalLedger(explorer_cfg.db_path, mind.embedder.embedder_id),
                                                     mind.tree, explorer_cfg, statuses)})


@app.get("/api/aether/tools")
async def list_tools():
    """Her own tools: those she has, how many uses each answered, and what came of each build lately."""
    from explorer import tools
    from explorer.config import DEFAULT as explorer_cfg
    from explorer.ledger import GoalLedger
    return JSONResponse(content=tools.overview(GoalLedger(explorer_cfg.db_path)))


@app.get("/api/aether/sparks")
async def list_sparks():
    """Sparks Master saved for her in SparkVault and what she made of each: those she has not read yet first, then
    each she took up (newest first) with what she read, her question and finding, and what it became."""
    from explorer import feeds
    from explorer.config import DEFAULT as explorer_cfg
    from explorer.ledger import GoalLedger
    taken = GoalLedger(explorer_cfg.db_path).sparks()
    try:
        saved = feeds.sparks_for_me(explorer_cfg)
    except Exception as e:      # noqa: BLE001  (SparkVault unreadable: what she made of them still shows)
        print(f"[Aether] SparkVault unreadable: {e}", flush=True)
        saved = []
    ids = {s["item_id"] for s in taken}
    unread = [{"item_id": s["item_id"], "title": s["title"], "url": s["url"], "status": "unread", "links": s["links"]}
              for s in saved if s["item_id"] not in ids]
    return JSONResponse(content={"sparks": unread + taken})


class MoveAnswer(BaseModel):
    decision: str            # accepted | rejected
    note: str = ""


@app.post("/api/aether/moves/{move_id}/answer")
async def answer_move(move_id: int, req: MoveAnswer):
    """Master's answer to a proposal or a missing ability she put to him; it goes back to her plan and her memory."""
    from explorer.aspirations import ANSWERS, answer_move as answer
    from explorer.config import DEFAULT as explorer_cfg
    from explorer.ledger import GoalLedger
    from mind import service as mind_service
    if req.decision not in ANSWERS:
        raise HTTPException(status_code=400, detail=f"decision must be one of {list(ANSWERS)}")
    mind = mind_service.get_mind()
    move = answer(GoalLedger(explorer_cfg.db_path, mind.embedder.embedder_id), mind.tree, move_id, req.decision,
                  req.note, explorer_cfg)
    if not move:
        raise HTTPException(status_code=404, detail=f"no move {move_id} is waiting for an answer")
    return {"move_id": move_id, "status": move["status"], "note": move["note"]}

# Global conscious heartbeat handle
_heartbeat_instance = None

# Kokoro and Pocket TTS (core/neural_voices.py); on the VM they come from the workstation's GPU helper
from core.neural_voices import (_pocket_voice_states, get_kokoro_pipeline, get_kokoro_voice, get_pocket_tts_model,
                                synthesize_kokoro, synthesize_pocket)
from core.gpu_helper_client import get_gpu_helper

# The explorer embeds through this process's model (mind/embedder.py PrimaryEmbedder): one copy of it on the VM.
# nginx passes /aether/* through to this app, so the path is reachable from outside; the token, made fresh at each
# start and given only to the explorer, keeps it to her.
_EMBED_TOKEN = secrets.token_hex(16)


class EmbedTexts(BaseModel):
    texts: List[str]


_master_turn = {"until": 0.0}   # set when Master speaks, cleared when her answer is ready
MASTER_TURN_MAX_S = 60.0          # a turn that fails without clearing it holds the explorer back no longer than this
EXPLORER_EMBED_GROUP = 2          # ~1 s of CPU a group on the VM


class EffortNote(BaseModel):
    kind: str
    outcome: str
    for_whom: str = "master"
    seconds: float = 0.0
    label: str = ""


@app.post("/internal/effort")
def internal_effort(req: EffortNote, x_aether_embed_token: str = Header("")):
    """Her explorer (its own process) telling her mind that a hand-off came back: work done for anyone is felt in
    her one body (owner, 2026-12-12)."""
    if not secrets.compare_digest(x_aether_embed_token, _EMBED_TOKEN):
        raise HTTPException(status_code=403, detail="not for you")
    if req.kind not in ("build", "handoff", "lookup") or req.outcome not in ("done", "failed"):
        raise HTTPException(status_code=422, detail="unknown kind or outcome")
    if req.for_whom != "master" and not access.is_guest(req.for_whom):
        raise HTTPException(status_code=422, detail="unknown person")
    from core.s2_atlas import _feel_effort
    _feel_effort(req.kind, req.for_whom, req.outcome, seconds=req.seconds, label=req.label)
    return {"ok": True}


@app.post("/internal/embed")
def internal_embed(req: EmbedTexts, x_aether_embed_token: str = Header("")):
    if not secrets.compare_digest(x_aether_embed_token, _EMBED_TOKEN):
        raise HTTPException(status_code=403, detail="not for you")
    if not req.texts:
        raise HTTPException(status_code=400, detail="no texts")
    from mind.embedder import get_embedder
    emb = get_embedder()
    # Master's turn comes first: a 32-item explorer embed holds both CPUs for ~20 s and made her tool gate take
    # 10-25 s instead of 0.4 s (measured 2026-11-21). Small groups, each waiting while a turn is under way.
    parts = []
    for k in range(0, len(req.texts), EXPLORER_EMBED_GROUP):
        while time.time() < _master_turn["until"]:
            time.sleep(0.2)
        parts.append(emb.embed(req.texts[k:k + EXPLORER_EMBED_GROUP]))
    vecs = np.vstack(parts).astype("<f4")
    return {"embedder_id": emb.embedder_id, "dim": int(vecs.shape[1]),
            "vectors": base64.b64encode(vecs.tobytes()).decode("ascii")}


@app.on_event("startup")
def startup_event():
    import threading
    if AETHER_ROLE == "gpu-helper":
        gpu_helper_service.start(AETHER_PORT)
        print("🖥️ This machine lends its GPU to Aether on the VM (no mind, explorer or heartbeat here).", flush=True)
        return

    def _warmup():
        try:
            p = get_kokoro_pipeline()
            if p:
                for v in ["af_heart", "af_bella", "af_nicole", "af_sky", "af_sarah", "am_fenrir"]:
                    try:
                        get_kokoro_voice(v)
                    except Exception:
                        pass
                print("⚡ Kokoro-82M emotional voice vectors (Heart, Bella, Nicole, Sky, Sarah, Fenrir) pre-warmed and cached.")
        except Exception as e:
            print("Kokoro background warm-up notice:", e)

        try:
            m = get_pocket_tts_model()
            if m:
                for pv in ["cosette", "alba", "marius", "fantine", "george"]:
                    try:
                        if pv not in _pocket_voice_states:
                            _pocket_voice_states[pv] = m.get_state_for_audio_prompt(pv)
                    except Exception:
                        pass
                print("⚡ Kyutai Pocket TTS voices (Cosette, Alba, Marius, Fantine, George) pre-warmed.")
        except Exception as e:
            print("Pocket TTS warmup notice:", e)

    def _warm_addressing_gate():
        # Embedding the gate's example phrases on the VM's CPU took 12.8 s, on Master's first spoken turn otherwise.
        try:
            from mind.gate import get_gate, warm_gate
            gate = get_gate()
            if gate.trained:
                warm_gate(gate)
        except Exception as e:
            print("Addressing gate warm-up notice:", e)

    def _warm_turn():
        # Needle's first pick loads its model (about a second), and her stall lines are made once so they play at once.
        try:
            s2_atlas.instinct.warm()
        except Exception as e:
            print("Instinct warm-up notice:", e)
        try:
            print(f"⚡ {asyncio.run(warm_edge_cache())} stall lines ready to speak", flush=True)
        except Exception as e:
            print("Stall line warm-up notice:", e)

    threading.Thread(target=_warmup, daemon=True).start()
    threading.Thread(target=_warm_addressing_gate, daemon=True).start()
    threading.Thread(target=_warm_turn, daemon=True).start()

    # Launch Spontaneous Conscious Heartbeat Loop
    try:
        global _heartbeat_instance
        from core.conscious_heartbeat import ConsciousHeartbeatEngine
        hb = ConsciousHeartbeatEngine(telemetry_bus=get_telemetry_bus())
        hb.start()
        _heartbeat_instance = hb
    except Exception as e:
        print("Notice: Conscious Heartbeat startup:", e)

    # Her explorer runs as its own process: while Master is away she reads what is new and follows her questions.
    try:
        import os
        from explorer.launcher import ensure_running
        pid = ensure_running(parent_pid=os.getpid(), env={
            "AETHER_EMBED_URL": f"http://127.0.0.1:{AETHER_PORT}/internal/embed", "AETHER_EMBED_TOKEN": _EMBED_TOKEN})
        if pid:
            print(f"🔭 Explorer running (pid {pid}); log at data/explorer.log")
    except Exception as e:
        print("Notice: explorer startup:", e)

@app.get("/api/aether/events")
async def get_experience_events(n: int = Query(50, ge=1, le=500), type: Optional[str] = Query(None)):
    """Typed experience stream: what Master said, what Aether thought and said, memories and feelings that surfaced."""
    from mind import service as mind_service
    if not mind_service.enabled():
        return {"enabled": False, "events": []}
    from mind.events import EventType
    try:
        types = [EventType(type)] if type else None
    except ValueError:
        raise HTTPException(status_code=400, detail=f"unknown event type '{type}'")
    evs = mind_service.get_mind().events.log.recent(n, types)
    return {"enabled": True, "events": [e.model_dump(mode="json") for e in evs]}


class TempoRequest(BaseModel):
    scale: Optional[float] = None       # 1.0 = real time; 0.25 = quarter speed; 4 = fast-forward
    profile: Optional[str] = None       # machine, quick_human, human, contemplative, dreamlike, fast_forward
    paused: Optional[bool] = None
    step: bool = False                  # let one waiting thought through while paused


@app.get("/api/aether/tempo")
async def get_tempo_state():
    from mind.tempo import PROFILES, get_tempo
    return {"state": get_tempo().state().model_dump(), "profiles": PROFILES}


@app.post("/api/aether/tempo")
async def set_tempo(req: TempoRequest):
    """Speed of the inner life: scale feelings, thoughts and processing to a pace a person can follow."""
    from mind.tempo import get_tempo
    t = get_tempo()
    try:
        if req.profile is not None:
            t.set_profile(req.profile)
        if req.scale is not None:
            t.set_scale(req.scale)
    except KeyError:
        raise HTTPException(status_code=400, detail=f"unknown profile '{req.profile}'")
    if req.paused is True:
        t.pause()
    elif req.paused is False:
        t.resume()
    if req.step:
        t.step()
    return {"state": t.state().model_dump()}


class LanguageModeRequest(BaseModel):
    mode: str                          # "english" or "tanglish"


@app.get("/api/aether/language-mode")
async def get_language_mode_state():
    from core.language_mode import MODES, get_language_mode, stt_lang
    return {"mode": get_language_mode(), "stt_lang": stt_lang(), "modes": MODES}


@app.post("/api/aether/language-mode")
async def set_language_mode_state(req: LanguageModeRequest):
    """Switch between English and Tanglish (Tamil + English): speech language, arbiter cue words, decision guidance."""
    from core.language_mode import MODES, set_language_mode, stt_lang
    try:
        mode = set_language_mode(req.mode)
    except KeyError:
        raise HTTPException(status_code=400, detail=f"unknown mode '{req.mode}', use one of {list(MODES)}")
    return {"mode": mode, "stt_lang": stt_lang()}


class DecisionLabelRequest(BaseModel):
    label: str                         # "speak", "observe" or "note": what Aether should have done


@app.get("/api/aether/decision-log")
async def get_decision_log_rows(limit: int = Query(100, ge=1, le=1000), unlabelled_only: bool = False):
    """Recent addressing-gate decisions, newest first, with the stats a correction session needs."""
    from mind.decision_log import get_decision_log
    log = get_decision_log()
    return {"stats": log.stats(), "rows": log.recent(limit, unlabelled_only)}


@app.post("/api/aether/decision-log/{decision_id}/label")
async def label_decision(decision_id: int, req: DecisionLabelRequest):
    """Say what Aether should have done for one logged decision; scripts/train_addressing_gate.py learns from these."""
    from mind.decision_log import VALID_LABELS, get_decision_log
    if req.label not in VALID_LABELS:
        raise HTTPException(status_code=400, detail=f"label must be one of {list(VALID_LABELS)}")
    if not get_decision_log().label(decision_id, req.label):
        raise HTTPException(status_code=404, detail=f"decision {decision_id} not found")
    return {"id": decision_id, "label": req.label}


@app.get("/api/aether/mind-state")
async def get_mind_state():
    """One snapshot of the live inner state (chemistry, named feeling, iris aperture)."""
    from mind import service as mind_service
    if not mind_service.enabled():
        return {"enabled": False}
    return {"enabled": True, **mind_service.get_mind().snapshot()}


@app.get("/api/aether/feelings")
async def get_feelings(n: int = Query(30, ge=1, le=500)):
    """Feelings and behaviours (doc 02): doubt, fatigue, curiosity, the behaviour list with each signal's value now,
    and the latest log of what moved her feelings and which behaviours fired, with why."""
    from mind import service as mind_service
    if not mind_service.enabled():
        return {"enabled": False}
    return mind_service.get_mind().feelings.state(n)


@app.get("/api/aether/chains")
async def get_chains(n: int = Query(20, ge=1, le=200)):
    """Chains and wandering (doc 03): her recent chains with their kind, steps (her claim of progress beside the
    overseer's verdict, her readiness choice, any memory connection judged), how each ended and its summary."""
    from mind.memory_tree import chains_memory_on
    if not chains_memory_on():
        return {"enabled": False}
    from mind.chains import ChainStore
    return {"enabled": True, "chains": await asyncio.to_thread(ChainStore().recent, n)}


@app.get("/api/aether/memory/{node_id}/history")
async def get_memory_history(node_id: str):
    """Reshaping memory (doc 04): one memory as it is now, every version of it (the original first) and its dated
    timeline. Nothing in a memory's record is ever deleted."""
    from mind import service as mind_service
    tree = mind_service.get_mind().tree
    node = tree.get(node_id)
    if node is None:
        return JSONResponse(status_code=404, content={"error": f"no memory {node_id}"})
    node.pop("goal_embedding", None)
    return {"node": node, "versions": tree.versions(node_id), "timeline": tree.timeline(node_id)}


@app.get("/api/aether/energy")
async def get_energy():
    """Energy (doc 09): each provider's quota as reported, published, estimated or unknown, read from the call log;
    mental and physical energy; the pacing it sets now; and each route's measured speed and success per mode."""
    from core import energy
    s = await asyncio.to_thread(energy.state, None, True)
    return {**s, "pace": energy.pace(), "thresholds": {"pace_full": energy.PACE_FULL, "rest_below": energy.REST_BELOW,
            "physical_low": energy.PHYSICAL_LOW, "low_fatigue_below": energy.LOW_FATIGUE_BELOW,
            "min_coverage": energy.MIN_COVERAGE}}


@app.get("/api/aether/notes")
async def get_notes(n: int = Query(100, ge=1, le=500)):
    """Tasks and notes (doc 05): what she wrote down, in exact words, each with its status as read from its memory
    (the memory's version record is the one source of truth; /api/aether/memory/{node_id}/history shows it)."""
    from mind import service as mind_service
    from mind.notes import MAX_ATTEMPTS, notes_on
    book = mind_service.get_mind().notes
    if book is None:
        return {"enabled": False, "why": "the notebook did not load"}
    return {"enabled": notes_on(), "max_attempts": MAX_ATTEMPTS, "open": await asyncio.to_thread(book.open_items),
            "all": await asyncio.to_thread(book.all, n)}


@app.post("/api/aether/notes/{note_id}/close")
async def close_note(note_id: int, req: NoteClose):
    """Master closes one of her notes from the console. His words are kept as the evidence in its memory."""
    from mind import service as mind_service
    from mind.notes import CLOSED
    book = mind_service.get_mind().notes
    if book is None or req.status not in CLOSED or not req.words.strip():
        raise HTTPException(status_code=400, detail="status must be done or dropped, with your words as the evidence")
    ok, why = await asyncio.to_thread(book.set_status, note_id, req.status, by="console",
                                      evidence=f"Master in the console: {req.words.strip()}", what=req.words.strip(),
                                      reason=f"closed by Master in the console ({req.status})")
    if not ok:
        raise HTTPException(status_code=400, detail=why)
    return {"note": await asyncio.to_thread(book.get, note_id)}


def _public_orb_snapshot(raw: dict) -> dict:
    """Minimal anonymous orb payload: top mood names/percentages, numeric channels & coarse quiet/active stage.
    Omits felt[].guideline prompt text, tempo internals, in_mind, and iris internals."""
    felt_pub = [
        {
            "name": f.get("name", ""),
            "icon": f.get("icon", ""),
            "probability": round(float(f.get("probability", 0.0)), 3),
            "percentage": int(f.get("percentage", round(float(f.get("probability", 0.0)) * 100))),
        }
        for f in (raw.get("felt") or [])[:3]
    ]
    ch = raw.get("chemicals") or {}
    base = raw.get("baseline") or {}
    stage_raw = str(raw.get("stage") or "idle")
    return {
        "ts": round(float(raw.get("ts", 0.0)), 1),
        "chemicals": {k: round(float(v), 3) for k, v in ch.items()},
        "baseline": {k: round(float(v), 3) for k, v in base.items()},
        "felt": felt_pub,
        "stage": "quiet" if stage_raw == "idle" else "active",
    }


@app.get("/api/aether/mind-stream")
async def mind_stream(request: Request = None, hz: float = Query(4.0, ge=0.5, le=15.0)):
    """Server-sent snapshots of the inner state, for the orb: numbers only. Each person sees her as she is with
    them; anonymous visitors receive at most 1 Hz with coarse orb-only fields (no guidelines/internals)."""
    from mind import service as mind_service
    if not mind_service.enabled():
        raise HTTPException(status_code=404, detail="mind v2 is off")
    mind = mind_service.get_mind()
    w = _who(request)
    is_anon = w.kind not in ("owner", "guest")
    eff_hz = min(hz, 1.0) if is_anon else hz
    person = None if w.kind == "owner" else (w.person if w.kind == "guest" else "")
    raw_snap = (lambda: mind.snapshot(person=person)) if _accepts(mind.snapshot, "person") else mind.snapshot
    snap = (lambda: _public_orb_snapshot(raw_snap())) if is_anon else raw_snap

    async def gen():
        while True:
            yield f"data: {json.dumps(snap())}\n\n"
            await asyncio.sleep(1.0 / eff_hz)

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


EDGE_FIRST_AUDIO_TIMEOUT_S = 6.0
EDGE_ATTEMPTS = 2
EDGE_SENTENCE_TIMEOUT_S = 20.0
EDGE_FALLBACK_VOICE = "en-US-AvaNeural"      # her voice when the Kokoro/Pocket voice asked for cannot speak
EDGE_CACHE_CHARS = 100                       # short lines (stall lines, "One moment.") are kept, ready at once
EDGE_CACHE_MAX = 64
SPEECH_PART_MIN_CHARS = 40                   # a shorter sentence goes with the next one


def speech_parts(text: str) -> List[str]:
    """Her answer in sentence-sized parts, so Edge starts on the first while the rest are made (a whole answer took
    1.8 s to its first audio, one short sentence 0.55 s, on the VM). The first part is never made longer; a short
    later one goes with the next, so she does not pause between every few words."""
    import re
    parts: List[str] = []
    for s in re.split(r"(?<=[.!?…])\s+", text.strip()):
        if len(parts) > 1 and len(parts[-1]) < SPEECH_PART_MIN_CHARS:
            parts[-1] = f"{parts[-1]} {s}"
        elif s:
            parts.append(s)
    return parts or [text]


async def _edge_audio(communicate) -> bytes:
    out = bytearray()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            out += chunk["data"]
    if not out:
        raise RuntimeError("the stream ended without audio")
    return bytes(out)


from collections import OrderedDict
_edge_cache: "OrderedDict[tuple, bytes]" = OrderedDict()


def _remember_edge(key: tuple, audio: bytes) -> None:
    _edge_cache[key] = audio
    _edge_cache.move_to_end(key)
    while len(_edge_cache) > EDGE_CACHE_MAX:
        _edge_cache.popitem(last=False)


def stall_lines() -> List[str]:
    """Everything she may say while a turn is under way, to have its audio ready before she needs it."""
    lines = list(HOLDING_LINES)
    if s2_atlas is not None:
        lines += [t.stall for t in s2_atlas.instinct.tools.values()]
        lines.append("Let me run one of my own tools for that.")
    return list(dict.fromkeys(lines))


async def warm_edge_cache(voice: str = EDGE_FALLBACK_VOICE) -> int:
    made = 0
    for line in stall_lines():
        p = prosody_modulator.modulate(line, emotion=None)
        key = (p["spoken_text"], voice, p["rate_pct"], p["pitch"])
        if key in _edge_cache:
            continue
        try:
            _remember_edge(key, await _edge_audio(edge_tts.Communicate(text=key[0], voice=voice, rate=key[2],
                                                                       pitch=key[3])))
            made += 1
        except Exception as e:      # noqa: BLE001  (made the first time it is said instead)
            print(f"Edge-TTS warm-up: {line!r}: {type(e).__name__}: {e}", flush=True)
    return made


async def _edge_first_audio(make_communicate, voice: str = ""):
    """Waits for Edge-TTS's first audio before answering. Once a 200 has gone out a failure cannot be reported, and its
    own timeout is 60 s: the browser would sit silent for a minute. Tries again once, then answers 503."""
    import time
    from core.call_log import log
    failure = "no audio"
    for _ in range(EDGE_ATTEMPTS):
        t0 = time.time()
        stream = make_communicate().stream()

        async def first_audio():
            async for chunk in stream:
                if chunk["type"] == "audio":
                    return chunk["data"]
            raise RuntimeError("the stream ended without audio")

        try:
            audio = await asyncio.wait_for(first_audio(), EDGE_FIRST_AUDIO_TIMEOUT_S)
            log(provider="edge-tts", model=voice, role="speech", result="answered", at=t0,
                latency_ms=round((time.time() - t0) * 1000, 1))   # latency to first audio
            return audio, stream
        except Exception as e:
            failure = f"{type(e).__name__}: {e}"
            log(provider="edge-tts", model=voice, role="speech", result=f"no audio: {type(e).__name__}", at=t0,
                latency_ms=round((time.time() - t0) * 1000, 1))
            print(f"Edge-TTS gave no audio: {failure}", flush=True)
    raise HTTPException(status_code=503, detail=f"Edge-TTS gave no audio: {failure}")


@app.get("/api/aether/tts")
async def stream_neural_tts(
    text: str = Query(..., description="Text to synthesize"),
    voice: str = Query(DEFAULT_TTS_VOICE, description="TTS voice identifier"),
    rate: str = Query("default", description="Prosody speech rate"),
    pitch: str = Query("default", description="Prosody pitch shift"),
    emotion: Optional[str] = Query(None, description="Dominant emotion from 14-state matrix")
):
    """
    Real-time neural audio streaming with Expressive Actor Prosody & Staged Breath/Sigh Injection.
    Supports Kyutai Pocket TTS (Moshi Mimi Engine), Kokoro ultra-human voices, and Edge-TTS voices.
    """
    if not text or len(text.strip()) == 0:
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    # Map aliases for Neeraja Indian female voice
    if voice.lower() in ["neerja", "neeraja", "indian_female", "en-in-neeraja"]:
        voice = "en-IN-NeerjaExpressiveNeural"

    # Run through ProsodyModulator for staged actor parsing and acoustic steering
    prosody_info = prosody_modulator.modulate(text, emotion=emotion)
    spoken_text = prosody_info["spoken_text"]
    effective_rate = rate if rate != "default" else prosody_info["rate_pct"]
    effective_pitch = pitch if pitch != "default" else prosody_info["pitch"]
    effective_kokoro_speed = prosody_info["kokoro_speed"]

    def wav_response(wav_bytes: bytes, source: str) -> Response:
        return Response(content=wav_bytes, media_type="audio/wav", headers={
            "Cache-Control": "no-cache", "Content-Length": str(len(wav_bytes)), "X-Aether-Voice-Source": source})

    def neural(kind: str, name: str) -> Optional[Response]:
        """This machine's engine first, then the workstation's GPU helper (on the VM the engines are not installed)."""
        if kind == "pocket":
            wav = synthesize_pocket(spoken_text, name)
        else:
            wav = synthesize_kokoro(spoken_text, name, emotion, effective_kokoro_speed)
        if wav:
            return wav_response(wav, f"{kind}:local")
        wav = get_gpu_helper().tts(spoken_text, f"{kind}:{name}", emotion, effective_kokoro_speed)
        return wav_response(wav, f"{kind}:gpu-helper") if wav else None

    # 0. Kyutai Pocket TTS Mode (Moshi Mimi Neural Audio Engine); if it cannot speak, Kokoro's Heart voice
    # (the engines and the GPU helper are blocking calls: run off the event loop so a turn's stall line is not held up)
    if voice.startswith("pocket:"):
        spoken = await asyncio.to_thread(neural, "pocket", voice.split(":", 1)[1])
        if spoken:
            return spoken
        voice = "kokoro:af_heart"

    # 1. Kokoro Ultra-Human Voice Mode; if it cannot speak, Edge-TTS
    if voice.startswith("kokoro:"):
        spoken = await asyncio.to_thread(neural, "kokoro", voice.split(":", 1)[1])
        if spoken:
            return spoken

    # 2. Edge-TTS Fallback Mode
    edge_voice = voice if not voice.startswith("kokoro:") else EDGE_FALLBACK_VOICE
    headers = {"Cache-Control": "no-cache", "X-Aether-Voice-Source": f"edge:{edge_voice}"}
    key = (spoken_text, edge_voice, effective_rate, effective_pitch)
    if key in _edge_cache:
        _edge_cache.move_to_end(key)
        return Response(content=_edge_cache[key], media_type="audio/mpeg", headers={**headers, "X-Aether-Cached": "1"})
    parts = speech_parts(spoken_text)
    make = lambda t: edge_tts.Communicate(text=t, voice=edge_voice, rate=effective_rate, pitch=effective_pitch)
    first_audio, rest = await _edge_first_audio(lambda: make(parts[0]), voice=edge_voice)

    async def feed(text: str, q: asyncio.Queue) -> None:
        try:
            async for chunk in make(text).stream():
                if chunk["type"] == "audio":
                    q.put_nowait(chunk["data"])
        finally:
            q.put_nowait(None)

    def start(i: int):
        q: asyncio.Queue = asyncio.Queue()
        return q, asyncio.ensure_future(feed(parts[i], q))

    async def audio_stream_generator():
        """Her first sentence as soon as Edge has it; the next one is made while the one before plays."""
        heard = bytearray(first_audio)
        yield first_audio
        nxt = start(1) if len(parts) > 1 else None
        try:
            async for chunk in rest:
                if chunk["type"] == "audio":
                    heard += chunk["data"]
                    yield chunk["data"]
            for i in range(1, len(parts)):
                q, _ = nxt
                nxt = start(i + 1) if i + 1 < len(parts) else None
                while (data := await asyncio.wait_for(q.get(), EDGE_SENTENCE_TIMEOUT_S)) is not None:
                    heard += data
                    yield data
            if len(spoken_text) <= EDGE_CACHE_CHARS:
                _remember_edge(key, bytes(heard))
        except Exception as e:
            print(f"Edge-TTS broke off mid-answer: {type(e).__name__}: {e}", flush=True)
        finally:
            if nxt is not None:
                nxt[1].cancel()

    return StreamingResponse(audio_stream_generator(), media_type="audio/mpeg", headers=headers)

@app.get("/api/aether/gpu-helper")
async def gpu_helper_status():
    """Whether the workstation's GPU helper is reachable, and how many embeddings and voices it and the VM did."""
    return JSONResponse(content=await asyncio.to_thread(get_gpu_helper().status))

@app.get("/api/aether/memories")
async def get_memories(limit: int = Query(200, ge=1, le=1000)):
    """What she remembers: the episodes in her memory tree (what was wanted, what was done, how it went, the lesson),
    the ones recalled or made most recently first. This is the memory she recalls from in conversation."""
    from mind import service as mind_service
    tree = mind_service.get_mind().tree
    keep = ("node_id", "kind", "text", "outcome_status", "outcome_text", "lesson", "mass", "recall_count",
            "created_at", "last_recalled_at", "source_ref", "quotes")
    episodes = [{**{k: g.get(k) for k in keep},
                 "steps": [{k: c.get(k) for k in keep} for c in tree.children(g["node_id"])]}
                for g in tree.episodes(limit)]
    return JSONResponse(content={"count": tree.count(), "episodes": episodes})

@app.post("/api/aether/review-clip")
async def review_clip_endpoint(request: Request):
    """Read-only Aether review of a browser clip, surfacing her real resonating memories without mutating state."""
    from core.clip_reviewer import review_clip

    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}
    result = await asyncio.to_thread(review_clip, body)
    return JSONResponse(content=result, status_code=200 if result.get("ok") else 503)


if __name__ == "__main__":
    import uvicorn
    print(f"🚀 Starting Aether Neuromorphic Voice Copilot on http://{AETHER_HOST}:{AETHER_PORT}")
    uvicorn.run("server:app", host=AETHER_HOST, port=AETHER_PORT, reload=True)
