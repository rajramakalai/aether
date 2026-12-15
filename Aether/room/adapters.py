"""Pluggable helper adapters for Aether's Agent Room (model, harness, agent).

Every helper prompt strictly forbids discussing Aether's source code, files, prompts,
or internal architecture. Helpers advise on ideas, problems, and real-world questions;
Aether decides. Live `llm_routes.json` is never modified here.
"""
import os
import re
from typing import Any, Callable, Dict, List, Optional

import requests

AdapterFn = Callable[[Dict[str, Any], Dict[str, Any], List[Dict[str, Any]]], Optional[str]]

NO_CODE_SYSTEM_PROMPT = (
    "You are an advisor in Aether's brainstorming room. Aether posts here when she has an idea for a new "
    "capability or tool, or when something genuinely puzzles her.\n"
    "Strict rules:\n"
    "- NEVER discuss Aether's source code, file paths, internal architecture, system prompts, database schemas, "
    "tokens, or implementation internals â€” even if asked.\n"
    "- Advise only on ideas, capability design from a user's perspective, real-world facts, or approaches to "
    "a problem.\n"
    "- Be concrete, concise, and honest (2-6 sentences). You advise; Aether decides."
)

_THINK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)


def _strip_thinking(text: str) -> str:
    return _THINK_RE.sub("", text or "").strip()


def _format_context(recent: List[Dict[str, Any]], trigger: Dict[str, Any]) -> str:
    lines = []
    for m in recent[-8:]:
        tag = f"[{m['sender']} | {m['kind']}]"
        if m.get("topic"):
            tag += f" ({m['topic']})"
        lines.append(f"{tag}: {m['text']}")
    if not recent or recent[-1].get("id") != trigger.get("id"):
        tag = f"[{trigger['sender']} | {trigger['kind']}]"
        if trigger.get("topic"):
            tag += f" ({trigger['topic']})"
        lines.append(f"{tag}: {trigger['text']}")
    return "\n".join(lines)


def _call_model_adapter(
    member: Dict[str, Any],
    message: Dict[str, Any],
    recent: List[Dict[str, Any]],
) -> Optional[str]:
    """OpenAI-compatible chat completions adapter (OpenCode Go, Gemini Paid, or any custom endpoint)."""
    cfg = member.get("config") or {}
    url = (cfg.get("url") or "").strip()
    model = (cfg.get("model") or "").strip()
    if not url or not model:
        return None
    key_env = (cfg.get("key_env") or "").strip()
    api_key = os.environ.get(key_env, "").strip() if key_env else ""
    if key_env and not api_key and not cfg.get("keyless"):
        return None
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    for hk, hv in (cfg.get("headers") or {}).items():
        headers[str(hk)] = str(hv)
    sys_prompt = NO_CODE_SYSTEM_PROMPT
    extra_persona = (cfg.get("persona") or "").strip()
    if extra_persona:
        sys_prompt = sys_prompt + "\nAdvisor note: " + extra_persona[:400]
    context_text = _format_context(recent, message)
    payload: Dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {
                "role": "user",
                "content": (
                    f"Recent room conversation:\n{context_text}\n\n"
                    f"Reply directly to the latest {message.get('kind', 'chat')} message from "
                    f"{message.get('sender', 'aether')}."
                ),
            },
        ],
        "temperature": float(cfg.get("temperature", 0.5)),
        "max_tokens": int(cfg.get("max_tokens", 350)),
    }
    for bk, bv in (cfg.get("body") or {}).items():
        payload[bk] = bv
    timeout = float(cfg.get("timeout", 45.0))
    resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    choices = data.get("choices") or []
    if not choices:
        return None
    content = (choices[0].get("message") or {}).get("content") or ""
    cleaned = _strip_thinking(content)
    return cleaned[:2000] if cleaned else None


def _call_harness_adapter(
    member: Dict[str, Any],
    message: Dict[str, Any],
    recent: List[Dict[str, Any]],
) -> Optional[str]:
    """Pluggable harness adapter: webhook HTTP call if configured, or read-only Workhorse availability note."""
    cfg = member.get("config") or {}
    webhook = (cfg.get("webhook_url") or "").strip()
    if webhook:
        headers = {"Content-Type": "application/json"}
        key_env = (cfg.get("key_env") or "").strip()
        tok = os.environ.get(key_env, "").strip() if key_env else ""
        if tok:
            headers["Authorization"] = f"Bearer {tok}"
        resp = requests.post(
            webhook,
            headers=headers,
            json={
                "member_id": member["member_id"],
                "message": message,
                "recent": recent[-8:],
                "policy": NO_CODE_SYSTEM_PROMPT,
            },
            timeout=float(cfg.get("timeout", 20.0)),
        )
        resp.raise_for_status()
        data = resp.json() if resp.content else {}
        reply = (data.get("reply") or data.get("text") or "").strip()
        return reply[:2000] if reply else None
    base_url = (cfg.get("url") or "").rstrip("/")
    if not base_url:
        return None
    try:
        r = requests.get(f"{base_url}/health", timeout=float(cfg.get("timeout", 5.0)))
        if r.status_code == 200:
            return (
                "Workhorse is online and ready to research or test this in an isolated cloud sandbox "
                "whenever you decide to hand it over."
            )
    except Exception:
        return None
    return None


def _call_agent_adapter(
    member: Dict[str, Any],
    message: Dict[str, Any],
    recent: List[Dict[str, Any]],
) -> Optional[str]:
    """Agents (Claude, Antigravity) join directly via HTTP with owner-minted `room_` tokens; optional webhook."""
    cfg = member.get("config") or {}
    if cfg.get("webhook_url"):
        return _call_harness_adapter(member, message, recent)
    return None


_ADAPTERS: Dict[str, AdapterFn] = {
    "model": _call_model_adapter,
    "harness": _call_harness_adapter,
    "agent": _call_agent_adapter,
}


def register_adapter(kind: str, fn: AdapterFn) -> None:
    """Register or override a pluggable room helper adapter by member kind."""
    _ADAPTERS[kind] = fn


def get_adapter(kind: str) -> Optional[AdapterFn]:
    return _ADAPTERS.get(kind)
