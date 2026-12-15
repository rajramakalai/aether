"""
LLM gateway for Aether: every pass names a role, core/llm_routes.py (with llm_routes.json) decides which
providers and models serve it, and all of them are called the same OpenAI-compatible way.
"""

import os
import re
import sys
import json
import time
import certifi
import ssl
import urllib.request
import urllib.error
from typing import Callable, Dict, Any, List, Optional, Tuple

try:
    import config
except ImportError:
    from Aether import config

from core.llm_routes import get_routes
from core.call_log import limit_headers
from core import model_health

_SUITE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _SUITE not in sys.path:
    sys.path.insert(0, _SUITE)
from shared.llm_status import is_expired  # noqa: E402

_SSL = ssl.create_default_context(cafile=certifi.where())

DEFAULT_CANDIDATE_PROFILES = [
    "auto/qwen",
    "auto/llama",
    "cf/@cf/meta/llama-3.3-70b-instruct-fp8-fast",
    "cf/@cf/deepseek-ai/deepseek-r1-distill-qwen-32b",
    "auto/smart",
    "auto/reasoning"
]

def _extract_text_content(msg: Dict[str, Any]) -> str:
    """Extracts raw text from message handling strings or arrays. Reasoning is never the reply: when the reply is
    empty the next model answers, rather than her saying and remembering a model's reasoning (2026-12-10)."""
    content = msg.get("content") or ""
    if isinstance(content, list):
        parts = []
        for c in content:
            if isinstance(c, dict):
                parts.append(c.get("text", ""))
            elif isinstance(c, str):
                parts.append(c)
        content = "".join(parts)
    return str(content).strip()

_SENTENCE_END = re.compile(r"""(?<![.…])[.!?](?![.…])["')\]]*(?=\s|$)""")  # an ellipsis is a pause, not an end


def _reply_text(msg: Dict[str, Any], finish_reason: Optional[str]) -> str:
    """Text of a reply, cut back to its last full sentence when the model ran out of tokens.

    Thinking models spend most of max_tokens reasoning, so a capped reply can stop mid-word ("Honestly, Master,
    you"). Unfinished reasoning is never used as the reply. Returns "" when nothing complete is left, so the
    caller moves on to the next model.
    """
    if str(finish_reason).lower() not in ("length", "max_tokens"):
        return _extract_text_content(msg)
    content = msg.get("content") or ""
    text = _extract_text_content({"content": content}) if content else ""
    ends = list(_SENTENCE_END.finditer(text))
    return text[:ends[-1].end()].strip() if ends else ""

def _extract_json_object(raw_str: str) -> Optional[Dict[str, Any]]:
    """Cleanly extracts and parses JSON from markdown codeblocks or raw text."""
    clean = raw_str.strip()
    if "```json" in clean:
        clean = clean.split("```json")[1].split("```")[0].strip()
    elif "```" in clean:
        clean = clean.split("```")[1].split("```")[0].strip()

    try:
        return json.loads(clean)
    except Exception:
        # Fallback regex search for outer braces
        start = clean.find("{")
        end = clean.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(clean[start:end+1])
            except Exception:
                pass
    return None

def call_llm_gateway(
    messages: List[Dict[str, str]],
    temperature: float = 0.65,
    max_tokens: int = 350,
    timeout: float = 12.0,
    candidate_profiles: Optional[List[str]] = None,
    role: str = "default",
    on_delta: Optional[Callable[[Optional[str]], None]] = None
) -> Dict[str, Any]:
    """
    Aether's one door to language models. The caller says what the call is for (`role`); llm_routes.json says
    which "provider:model" refs serve that role, in order. Every provider is spoken to the same way (OpenAI-
    compatible /chat/completions), so no pass is tied to a provider.
    - a provider that answers 429 is skipped for the rest of this call (its other models share the quota); on a
      router such as OmniRoute only that model is skipped, since its models go to different upstream providers;
    - a reply cut off by the token cap is cut back to its last full sentence, or the next model is tried;
    - `candidate_profiles` (older callers) means OmniRoute profiles, tried before nothing else;
    - `on_delta`: the reply is streamed, and each piece of text is handed over as it comes; None means the model
      before failed and the text so far is void. The result is the same as without it.
    Every call is traced (core/call_trace.py), with each model tried and how it went.
    """
    res, attempts = _gateway(messages, temperature, max_tokens, timeout, candidate_profiles, role, on_delta=on_delta)
    _trace(role, messages, res, attempts)
    return res


def _trace(role: str, messages: List[Dict[str, str]], res: Dict[str, Any], attempts: List[Dict[str, Any]],
           json_ok: Optional[bool] = None) -> None:
    from core.call_trace import LLM_CALL, record
    from core.call_log import log_attempts
    log_attempts(role, attempts)          # the permanent log (doc 09): every request sent, never overwritten
    ok = bool(res.get("success")) and json_ok is not False
    tried = ", ".join(f"{a['ref']} {a['result']}" for a in attempts) or "no model on the route could be tried"
    if res.get("success"):
        summary = f"{role}: answered by {res['model']}" + ("" if json_ok is not False else ", but not as valid JSON")
    else:
        summary = f"{role}: no model answered ({tried})"
    detail = {"attempts": attempts}
    if json_ok is not None:
        detail["json_ok"] = json_ok
    record(LLM_CALL, role=role, ok=ok, summary=summary, model=res.get("model", "") if res.get("success") else "",
           latency_ms=sum(a.get("latency_ms", 0.0) for a in attempts), messages=messages,
           reply=res.get("content", ""), detail=detail)


# Routers send each model to its own upstream provider, so a 429 from one of them speaks only for that model.
# Groq sets its limits per model too (8,000 tokens a minute each on the free tier, measured 2026-12-07).
PER_MODEL_LIMITS = {"omniroute", "groq"}

# A reply that opens with a bare "thought"/"thinking" line or a <think> block is the model's reasoning, not its
# answer.
_LEAKED_REASONING = re.compile(r"\s*(?:(?:thought|thinking)\s*\n|<think>)", re.I)


def looks_like_reasoning(text: str) -> bool:
    """A model's reasoning, not words to say or remember (her memory checks with this too)."""
    return bool(_LEAKED_REASONING.match(text or ""))


def _timed_out(e: BaseException) -> bool:
    """A read or connect timeout, as opposed to a refused or failed connection."""
    reason = getattr(e, "reason", None)
    return isinstance(e, TimeoutError) or isinstance(reason, TimeoutError) or "timed out" in str(e)


def _read_stream(resp, deadline: float, on_delta: Callable[[Optional[str]], None]) -> Dict[str, Any]:
    """A streamed reply (server-sent events) read into the shape of a plain one, handing on each piece of text.

    A provider that answers with plain JSON instead is read as it is. Past `deadline` (time.time()) the read is
    given up as a timeout, as the same model would be without streaming.
    """
    if "event-stream" not in (resp.headers.get("Content-Type") or ""):
        return json.loads(resp.read().decode("utf-8"))
    content, reasoning, finish, usage = [], [], None, None
    for raw in resp:
        if time.time() > deadline:
            raise TimeoutError("timed out while streaming")
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        try:
            chunk = json.loads(data)
        except ValueError:
            continue
        usage = chunk.get("usage") or (chunk.get("x_groq") or {}).get("usage") or usage
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            if delta.get("content"):
                content.append(delta["content"])
                on_delta(delta["content"])
            if delta.get("reasoning_content"):
                reasoning.append(delta["reasoning_content"])
            finish = choice.get("finish_reason") or finish
    message = {"content": "".join(content)}
    if reasoning:
        message["reasoning_content"] = "".join(reasoning)
    return {"choices": [{"message": message, "finish_reason": finish}], "usage": usage}


def _gateway(messages: List[Dict[str, str]], temperature: float, max_tokens: int, timeout: float,
             candidate_profiles: Optional[List[str]], role: str,
             skip: Tuple[str, ...] = (),
             on_delta: Optional[Callable[[Optional[str]], None]] = None) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """The gateway's work: the result, and every model it tried with how that went (none of those in `skip`)."""
    routes = get_routes()
    providers = routes.providers()
    refs = [f"omniroute:{p}" for p in candidate_profiles] if candidate_profiles else routes.route(role)
    refs = [r for r in refs if r not in skip]
    throttled = set()
    attempts: List[Dict[str, Any]] = []
    limit_of = lambda ref: ref if ref.split(":", 1)[0] in PER_MODEL_LIMITS else ref.split(":", 1)[0]
    # A model that just failed is not waited on again while the route has another (core/model_health.py).
    held_back = lambda ref: model_health.benched(ref) or model_health.benched(limit_of(ref))
    every_one_benched = bool(refs) and all(held_back(r) for r in refs)

    def health(ref: str, attempt: Dict[str, Any]) -> None:
        account_wide = attempt.get("status") in (429, 401, 402, 403)
        model_health.note(limit_of(ref) if account_wide else ref, attempt)

    streamed = [False]                       # some text of this attempt has been handed on

    def passed_on(piece: str) -> None:
        streamed[0] = True
        on_delta(piece)

    for ref in refs:
        name, model = ref.split(":", 1)
        prov = providers.get(name)
        limit = limit_of(ref)
        if prov is None or limit in throttled or not prov.usable or is_expired(name):
            why = ("unknown provider" if prov is None else "skipped: provider answered 429 earlier in this call"
                   if limit in throttled else "skipped: no key" if not prov.usable else "skipped: marked expired")
            attempts.append({"ref": ref, "result": why})
            continue
        held = None if every_one_benched else held_back(ref)
        if held:
            attempts.append({"ref": ref, "result": f"skipped: benched {held[0]:.0f} s more after {held[1]}"})
            continue
        payload = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens,
                   **(getattr(prov, "body", None) or {})}
        if "gpt-oss" in model:
            payload["reasoning_effort"] = "low"    # else it spends the reply's tokens thinking (348 of 350, 2026-12-07)
        if on_delta:
            payload["stream"] = True
        # An explicit User-Agent: Cloudflare-fronted providers (Groq) reject Python's default one with error 1010.
        headers = {"Content-Type": "application/json", "User-Agent": "Aether/1.0 llm-gateway", **prov.headers}
        if prov.key:
            headers["Authorization"] = f"Bearer {prov.key}"
        for url in prov.urls:
            t0 = time.time()
            if streamed[0]:
                on_delta(None)              # what the model before streamed is void: this one starts over
                streamed[0] = False
            try:
                req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers)
                cap = min(timeout, prov.timeout or timeout)
                with urllib.request.urlopen(req, timeout=cap, context=_SSL) as resp:
                    res = (_read_stream(resp, t0 + cap, passed_on) if on_delta
                           else json.loads(resp.read().decode("utf-8")))
                    status, limits = getattr(resp, "status", 200), limit_headers(getattr(resp, "headers", None))
            except urllib.error.HTTPError as e:
                if e.code == 429:
                    throttled.add(limit)
                try:
                    body = e.read()[:300].decode("utf-8", "replace")
                except Exception:
                    body = ""
                attempts.append({"ref": ref, "url": url, "result": f"HTTP {e.code}", "error": body,
                                 "latency_ms": round((time.time() - t0) * 1000, 1), "at": t0, "status": e.code,
                                 "limits": limit_headers(e.headers)})
                health(ref, attempts[-1])
                break                       # the endpoint answered: a mirror would answer the same
            except Exception as e:
                attempts.append({"ref": ref, "url": url, "result": "unreachable", "error": f"{type(e).__name__}: {e}",
                                 "latency_ms": round((time.time() - t0) * 1000, 1), "at": t0})
                if _timed_out(e) or url == prov.urls[-1]:
                    health(ref, attempts[-1])
                if _timed_out(e):
                    break                   # reached but too slow: the mirror is the same server, so waiting again only doubles the delay
                continue                    # unreachable: try the provider's mirror, if any
            choices = res.get("choices") or []
            finish = choices[0].get("finish_reason") if choices else None
            content = _reply_text(choices[0].get("message", {}), finish) if choices else ""
            attempt = {"ref": ref, "url": url, "finish_reason": finish, "usage": res.get("usage"),
                       "latency_ms": round((time.time() - t0) * 1000, 1), "at": t0, "status": status,
                       "limits": limits, **({"streamed": True} if on_delta else {})}
            if len(content) < 2:
                raw = _extract_text_content(choices[0].get("message", {})) if choices else ""
                attempts.append({**attempt, "result": "cut off by the token cap with no full sentence"
                                 if raw else "empty reply", "reply": raw[:2000]})
                break
            if _LEAKED_REASONING.match(content):
                # Its private reasoning came out as the reply ("thought\nThe user is asking...", 2026-12-10, Nemotron):
                # it must not be said, shown or remembered, so the next model answers instead.
                attempts.append({**attempt, "result": "its reasoning came out as the reply", "reply": content[:2000]})
                model_health.note(ref, attempts[-1])
                break
            attempts.append({**attempt, "result": "answered"})
            health(ref, attempts[-1])
            return {
                "success": True,
                "content": content,
                "model": ref,
                "role": role,
                "latency_ms": round((time.time() - t0) * 1000, 1),
                "raw_response": content,
                "request_payload": payload,
                "status_code": 200,
                "engine_type": f"{name.upper()} ({role})",
                "engine_name": f"{name} ({model})"
            }, attempts

    return {
        "success": False,
        "content": "",
        "model": "offline",
        "role": role,
        "latency_ms": 0.0,
        "raw_response": "",
        "request_payload": {},
        "status_code": 503,
        "engine_type": "OFFLINE_COGNITIVE_PAUSE",
        "engine_name": "Cognitive Pause (Awaiting Model Reconnection)"
    }, attempts

def call_llm_gateway_json(
    messages: List[Dict[str, str]],
    temperature: float = 0.1,
    max_tokens: int = 300,
    timeout: float = 10.0,
    candidate_profiles: Optional[List[str]] = None,
    role: str = "default"
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """
    Calls the LLM gateway with strict JSON output parsing.
    Returns (parsed_dict, full_call_meta). The trace says whether the reply was valid JSON.
    A model that answers in prose or broken JSON is passed over once for the next one on the route.
    """
    res, attempts = _gateway(messages, temperature, max_tokens, timeout, candidate_profiles, role)
    parsed = _extract_json_object(res.get("content", "")) if res.get("success") else None
    if res.get("success") and parsed is None:
        attempts[-1]["result"] = "answered, but not as valid JSON"
        next_res, more = _gateway(messages, temperature, max_tokens, timeout, candidate_profiles, role, skip=(res["model"],))
        attempts += more
        if next_res.get("success"):
            res, parsed = next_res, _extract_json_object(next_res.get("content", ""))
    _trace(role, messages, res, attempts, json_ok=parsed is not None if res.get("success") else None)
    return parsed, res
