"""FastAPI router for Aether's Agent Room (`/room` and `/api/aether/room/*`)."""
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from room.service import get_room

PAGE_PATH = Path(__file__).resolve().parent / "page.html"

router = APIRouter(tags=["aether-room"])


class PostMessageReq(BaseModel):
    text: str = Field(..., min_length=1, max_length=4000)
    kind: str = Field(default="chat")
    topic: str = Field(default="")
    reply_to_id: Optional[int] = Field(default=None)
    trigger_helpers: Optional[bool] = Field(default=None)


class CreateMemberReq(BaseModel):
    member_id: str = Field(..., min_length=1, max_length=40)
    name: str = Field(..., min_length=1, max_length=80)
    kind: str = Field(..., description="model | harness | agent")
    config: Dict[str, Any] = Field(default_factory=dict)
    when_to_answer: str = Field(default="puzzled")
    daily_cap: int = Field(default=15, ge=0, le=500)
    enabled: bool = Field(default=True)


class UpdateMemberReq(BaseModel):
    name: Optional[str] = None
    kind: Optional[str] = None
    config: Optional[Dict[str, Any]] = None
    when_to_answer: Optional[str] = None
    daily_cap: Optional[int] = Field(default=None, ge=0, le=500)
    enabled: Optional[bool] = None


def _authorize(request: Request, *, owner_only: bool = False) -> Dict[str, Any]:
    """Defense-in-depth auth: allows owner (`request.state.who.kind == 'owner'`) or valid `room_` member."""
    who = getattr(getattr(request, "state", None), "who", None)
    who_kind = getattr(who, "kind", None)
    if who_kind == "owner":
        return {
            "role": "owner",
            "sender": "owner",
            "sender_kind": "owner",
            "name": getattr(who, "name", None) or "Raj",
        }
    member = get_room().member_of(request)
    if member is not None:
        if owner_only:
            raise HTTPException(status_code=403, detail="Only the owner can manage room members and tokens.")
        return {
            "role": "member",
            "sender": member["member_id"],
            "sender_kind": member["kind"],
            "name": member["name"],
            "member": member,
        }
    if who_kind == "guest":
        raise HTTPException(status_code=403, detail="Aether's agent room is private to Raj and invited helpers.")
    raise HTTPException(status_code=401, detail="Owner sign-in or a valid room_ token is required.")


@router.get("/room", response_class=HTMLResponse)
async def room_page(request: Request):
    _authorize(request, owner_only=False)
    html = PAGE_PATH.read_text(encoding="utf-8")
    return HTMLResponse(content=html)


@router.get("/api/aether/room/messages")
async def list_room_messages(
    request: Request,
    limit: int = Query(50, ge=1, le=200),
    since_id: Optional[int] = Query(None),
    kind: Optional[str] = Query(None),
    topic: Optional[str] = Query(None),
):
    actor = _authorize(request, owner_only=False)
    msgs = get_room().store.list_messages(limit=limit, since_id=since_id, kind=kind, topic=topic)
    return JSONResponse(content={"messages": msgs, "viewer": {"role": actor["role"], "sender": actor["sender"]}})


@router.post("/api/aether/room/messages")
async def post_room_message(request: Request, body: PostMessageReq):
    actor = _authorize(request, owner_only=False)
    trigger = body.trigger_helpers if body.trigger_helpers is not None else (actor["role"] == "owner")
    try:
        msg = get_room().post(
            text=body.text,
            kind=body.kind,
            sender=actor["sender"],
            sender_kind=actor["sender_kind"],
            topic=body.topic,
            reply_to_id=body.reply_to_id,
            trigger_helpers=trigger,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return JSONResponse(content={"status": "ok", "message": msg})


@router.get("/api/aether/room/members")
async def list_room_members(request: Request):
    actor = _authorize(request, owner_only=False)
    return JSONResponse(content={"members": get_room().store.list_members(), "is_owner": actor["role"] == "owner"})


@router.post("/api/aether/room/members")
async def create_room_member(request: Request, body: CreateMemberReq):
    _authorize(request, owner_only=True)
    try:
        m = get_room().store.upsert_member(
            member_id=body.member_id,
            name=body.name,
            kind=body.kind,
            config=body.config,
            when_to_answer=body.when_to_answer,
            daily_cap=body.daily_cap,
            enabled=body.enabled,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return JSONResponse(content={"status": "ok", "member": m})


@router.patch("/api/aether/room/members/{member_id}")
async def update_room_member(request: Request, member_id: str, body: UpdateMemberReq):
    _authorize(request, owner_only=True)
    patch = {k: v for k, v in body.model_dump().items() if v is not None}
    try:
        m = get_room().store.update_member(member_id, **patch)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if m is None:
        raise HTTPException(status_code=404, detail="Member not found.")
    return JSONResponse(content={"status": "ok", "member": m})


@router.delete("/api/aether/room/members/{member_id}")
async def delete_room_member(request: Request, member_id: str):
    _authorize(request, owner_only=True)
    if not get_room().store.delete_member(member_id):
        raise HTTPException(status_code=404, detail="Member not found.")
    return JSONResponse(content={"status": "ok"})


@router.post("/api/aether/room/members/{member_id}/token")
async def mint_member_token(request: Request, member_id: str):
    _authorize(request, owner_only=True)
    try:
        raw_token = get_room().store.mint_token(member_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Member not found.")
    return JSONResponse(content={
        "status": "ok",
        "member_id": member_id,
        "token": raw_token,
        "note": "Shown once. Pass as X-Room-Token or Authorization: Bearer <token>.",
    })


@router.delete("/api/aether/room/members/{member_id}/token")
async def revoke_member_token(request: Request, member_id: str):
    _authorize(request, owner_only=True)
    if not get_room().store.revoke_token(member_id):
        raise HTTPException(status_code=404, detail="Member not found.")
    return JSONResponse(content={"status": "ok", "member_id": member_id})


@router.post("/api/aether/room/presence")
async def ping_room_presence(request: Request):
    actor = _authorize(request, owner_only=False)
    if actor["role"] == "member":
        get_room().store.touch_member(actor["sender"])
    return JSONResponse(content={"status": "ok", "sender": actor["sender"]})


@router.get("/api/aether/room/unread")
async def peek_unread_for_aether(request: Request, limit: int = Query(10, ge=1, le=50)):
    _authorize(request, owner_only=True)
    return JSONResponse(content={"unread": get_room().unread_for_aether(limit=limit)})
