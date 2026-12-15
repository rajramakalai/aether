"""
Unified OpenCode Go & Free API client for Aether and FreeComputingManagement services.

Routes across all four verified OpenCode endpoints using OPENCODE_API_KEY (from env,
CloudAuth Tool Vault slug 'opencode-go', or ~/.local/share/opencode/auth.json):
  - Go Chat (+ tool calls): https://opencode.ai/inference/go/openai/v1/chat/completions
  - Free Chat (no tools):   http://127.0.0.1:4095/v1/chat/completions (VM OpenCodeBridge)
  - Go Embeddings:          https://opencode.ai/inference/go/openai/v1/embeddings
  - SystemOne Decisions:    https://opencode.ai/inference/go/systemone/v1/systemone (Go)
                            https://opencode.ai/inference/systemone/v1/systemone (jev-1.13-free)
"""

from __future__ import annotations

import json
import os
import ssl
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

try:
    import certifi

    _SSL_CONTEXT: Optional[ssl.SSLContext] = ssl.create_default_context(cafile=certifi.where())
except Exception:
    _SSL_CONTEXT = None

from shared.vault import vault_token

GO_OPENAI_BASE = "https://opencode.ai/inference/go/openai/v1"
ZEN_MODELS_URL = "https://opencode.ai/zen/v1/models"
GO_MODELS_URL = "https://opencode.ai/zen/go/v1/models"
GO_SYSTEMONE_URL = "https://opencode.ai/inference/go/systemone/v1/systemone"
FREE_SYSTEMONE_URL = "https://opencode.ai/inference/systemone/v1/systemone"
DEFAULT_BRIDGE_URL = os.environ.get("OPENCODE_BRIDGE_URL", "http://127.0.0.1:4095/v1")
DEFAULT_USER_AGENT = "Aether/1.0 llm-gateway"
AUTH_JSON_PATH = Path.home() / ".local" / "share" / "opencode" / "auth.json"

# Live-verified active model catalogs (2026-12-10). Explicit mode="go" / "free" allows newer IDs too.
GO_CHAT_MODELS = frozenset({
    "claude-haiku-5-5",
    "deepseek-v4-pro",
    "deepseek-v4.1-flash",
    "gemini-4-argon",
    "glm-5.3",
    "glm-5.3-flash",
    "glm-5.4",
    "gpt-5.6-luna",
    "gpt-6-luna",
    "grok-4.7",
    "hy4",
    "hy4-flash",
    "kimi-k3",
    "kimi-k3.1-pro",
    "longcat-2.5",
    "mimo-v2.6-flash",
    "mimo-v2.6-pro",
    "minimax-m3",
    "minimax-m3.1-flash",
    "minimax-m4",
    "muse-ember-1.1-free",
    "qwen3.7-plus",
    "qwen3.8-flash",
    "qwen3.8-max",
    "qwen4-max",
    "step-5",
    "subq-savant-1.4-free",
})

GO_CONTRIBUTOR_MODELS = frozenset({
    "beam-contributor",
    "iceman-contributor-free",
    "muse-spark-1.2-contributor",
    "muse-spark-1.3-contributor",
})

GO_EMBEDDING_MODELS = frozenset({
    "gemini-embedding-2",
    "qwen3-embedding-8b",
    "text-embedding-3-small",
})

GO_DECISION_MODELS = frozenset({
    "gemini-decision-1",
    "gpt-6-luna-decision",
    "jev-1.14",
})

FREE_CHAT_MODELS = frozenset({
    "big-pickle",
    "deepseek-v4.1-flash-free",
    "flint-v1.1-free",
    "hy4-flash-free",
    "iceman-free",
    "mimo-v2.6-flash-free",
    "muse-ember-1.1-free",
    "nemotron-3.5-lightning-free",
    "nemotron-3.5-super-vl-free",
    "seaglass-alpha-free",
    "subq-savant-1.4-free",
})

FREE_DECISION_MODELS = frozenset({"jev-1.13-free"})


class OpenCodeError(RuntimeError):
    """Raised when an OpenCode endpoint returns an HTTP or transport error."""

    def __init__(self, status_code: int, message: str, body: str = ""):
        super().__init__(f"HTTP {status_code}: {message}" if status_code else message)
        self.status_code = status_code
        self.body = body


def resolve_api_key(
    api_key: Optional[str] = None,
    auth_json_path: Optional[Path] = AUTH_JSON_PATH,
) -> str:
    """Resolve OPENCODE_API_KEY from explicit arg, env/Tool Vault, or OpenCode's auth.json."""
    if api_key and api_key.strip():
        return api_key.strip()

    key = vault_token("opencode-go", "OPENCODE_API_KEY")
    if key:
        return key

    if auth_json_path and Path(auth_json_path).exists():
        try:
            data = json.loads(Path(auth_json_path).read_text(encoding="utf-8"))
            for provider_id in ("opencode-go", "opencode"):
                entry = data.get(provider_id) or {}
                candidate = (entry.get("key") or "").strip()
                if candidate and candidate != "public":
                    return candidate
        except (OSError, ValueError):
            pass
    return ""


def _resolve_target(model: str, mode: str, has_tools: bool) -> Tuple[str, str]:
    """Return (tier, clean_model_id) where tier is 'go' or 'free'."""
    raw = (model or "").strip()
    if not raw:
        raise ValueError("model must be a non-empty string")

    explicit_tier: Optional[str] = None
    for prefix, tier in (
        ("opencode-go:", "go"),
        ("opencode-go/", "go"),
        ("opencode-free:", "free"),
        ("opencode-free/", "free"),
        ("opencode:", "free"),
        ("opencode/", "free"),
    ):
        if raw.startswith(prefix):
            explicit_tier = tier
            raw = raw[len(prefix):].strip()
            break

    norm_mode = (mode or "auto").strip().lower()
    if norm_mode not in ("auto", "go", "free"):
        raise ValueError(f"mode must be 'auto', 'go', or 'free' (got {mode!r})")

    if norm_mode != "auto":
        tier = norm_mode
    elif explicit_tier is not None:
        tier = explicit_tier
    elif has_tools:
        tier = "go"
    elif raw in FREE_CHAT_MODELS:
        tier = "free"
    else:
        tier = "go"

    if tier == "free" and has_tools:
        raise ValueError("OpenCodeBridge free chat endpoint does not support tool calls; use mode='go'")
    return tier, raw


def extract_text(response: Dict[str, Any]) -> str:
    """Extract assistant reply text from a standard chat completion payload."""
    choices = response.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    content = msg.get("content")
    if isinstance(content, list):
        parts = [c.get("text", "") if isinstance(c, dict) else str(c) for c in content]
        content = "".join(parts)
    if content:
        return str(content).strip()
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    return str(reasoning).strip()


class OpenCodeClient:
    """Client for OpenCode Go chat/embeddings/SystemOne and local VM free chat bridge."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        bridge_url: Optional[str] = None,
        session_id: Optional[str] = None,
        timeout: float = 45.0,
        user_agent: str = DEFAULT_USER_AGENT,
        auth_json_path: Optional[Path] = AUTH_JSON_PATH,
    ):
        self._explicit_key = api_key
        self._auth_json_path = auth_json_path
        self.bridge_url = (bridge_url or os.environ.get("OPENCODE_BRIDGE_URL") or DEFAULT_BRIDGE_URL).rstrip("/")
        self.session_id = session_id or f"aether-{uuid.uuid4().hex[:12]}"
        self.timeout = float(timeout)
        self.user_agent = user_agent

    @property
    def api_key(self) -> str:
        """Lazily resolve API key so env or Tool Vault updates work without recreating the client."""
        return resolve_api_key(self._explicit_key, auth_json_path=self._auth_json_path)

    def _require_key(self) -> str:
        key = self.api_key
        if not key:
            raise OpenCodeError(
                0,
                "OPENCODE_API_KEY is not set in env, CloudAuth Tool Vault ('opencode-go'), or auth.json",
            )
        return key

    def _request_json(
        self,
        url: str,
        payload: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        req_headers = {"Content-Type": "application/json", "User-Agent": self.user_agent}
        if headers:
            req_headers.update(headers)
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(
            url,
            data=data,
            headers=req_headers,
            method="POST" if payload is not None else "GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout, context=_SSL_CONTEXT) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode("utf-8", "replace")
            except Exception:
                pass
            raise OpenCodeError(exc.code, body[:300] or exc.reason, body=body) from exc
        except Exception as exc:
            raise OpenCodeError(0, f"{type(exc).__name__}: {exc}") from exc

    def chat(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        *,
        mode: str = "auto",
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Union[str, Dict[str, Any]] = "auto",
        temperature: Optional[float] = 0.65,
        max_tokens: Optional[int] = 512,
        session_id: Optional[str] = None,
        timeout: Optional[float] = None,
        extra_body: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Send an OpenAI-compatible chat completion to OpenCode Go or the local Free bridge."""
        if not messages:
            raise ValueError("messages must be a non-empty list")

        tier, model_id = _resolve_target(model, mode, has_tools=bool(tools))
        payload: Dict[str, Any] = {"model": model_id, "messages": messages}
        if temperature is not None:
            payload["temperature"] = temperature
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = tool_choice
        if extra_body:
            payload.update(extra_body)

        if tier == "free":
            return self._request_json(
                f"{self.bridge_url}/chat/completions",
                payload=payload,
                timeout=timeout,
            )

        headers = {
            "Authorization": f"Bearer {self._require_key()}",
            "x-opencode-session": session_id or self.session_id,
        }
        return self._request_json(
            f"{GO_OPENAI_BASE}/chat/completions",
            payload=payload,
            headers=headers,
            timeout=timeout,
        )

    def chat_text(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        **kwargs: Any,
    ) -> str:
        """Run chat() and return the assistant reply text."""
        return extract_text(self.chat(model, messages, **kwargs))

    def embed_raw(
        self,
        texts: Union[str, Sequence[str]],
        model: str = "qwen3-embedding-8b",
        *,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Call OpenCode Go /embeddings and return the full JSON response."""
        inputs: Union[str, List[str]] = texts if isinstance(texts, str) else list(texts)
        if not inputs:
            raise ValueError("texts must not be empty")
        return self._request_json(
            f"{GO_OPENAI_BASE}/embeddings",
            payload={"model": model, "input": inputs},
            headers={"Authorization": f"Bearer {self._require_key()}"},
            timeout=timeout,
        )

    def embed(
        self,
        texts: Union[str, Sequence[str]],
        model: str = "qwen3-embedding-8b",
        *,
        timeout: Optional[float] = None,
    ) -> List[List[float]]:
        """Return embedding vectors (one per input text) from OpenCode Go."""
        res = self.embed_raw(texts, model=model, timeout=timeout)
        items = sorted(res.get("data") or [], key=lambda item: item.get("index", 0))
        return [item["embedding"] for item in items]

    def embed_one(self, text: str, model: str = "qwen3-embedding-8b", *, timeout: Optional[float] = None) -> List[float]:
        """Return a single embedding vector for one text string."""
        return self.embed([text], model=model, timeout=timeout)[0]

    def decide(
        self,
        state: Any,
        questions: Dict[str, Dict[str, Any]],
        model: str = "jev-1.14",
        *,
        free: Optional[bool] = None,
        timeout: Optional[float] = 10.0,
    ) -> Dict[str, Any]:
        """Call OpenCode SystemOne decision models (jev-1.14, gemini-decision-1, gpt-6-luna-decision, jev-1.13-free)."""
        use_free = (model in FREE_DECISION_MODELS or model.endswith("-free")) if free is None else bool(free)
        url = FREE_SYSTEMONE_URL if use_free else GO_SYSTEMONE_URL
        return self._request_json(
            url,
            payload={"model": model, "state": state, "questions": questions},
            headers={"Authorization": f"Bearer {self._require_key()}"},
            timeout=timeout,
        )

    def list_models(self, tier: str = "all", *, timeout: Optional[float] = 15.0) -> Dict[str, List[Dict[str, Any]]]:
        """Fetch live model catalogs for 'go', 'free', or 'all'."""
        norm_tier = (tier or "all").strip().lower()
        if norm_tier not in ("all", "go", "free"):
            raise ValueError(f"tier must be 'all', 'go', or 'free' (got {tier!r})")

        out: Dict[str, List[Dict[str, Any]]] = {}
        if norm_tier in ("all", "go"):
            go_res = self._request_json(
                GO_MODELS_URL,
                headers={"Authorization": f"Bearer {self._require_key()}"},
                timeout=timeout,
            )
            out["go"] = go_res.get("data", [])

        if norm_tier in ("all", "free"):
            try:
                bridge_res = self._request_json(f"{self.bridge_url}/models", timeout=timeout)
                out["free_bridge"] = bridge_res.get("data", [])
            except OpenCodeError:
                out["free_bridge"] = []
            if self.api_key:
                zen_res = self._request_json(
                    ZEN_MODELS_URL,
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    timeout=timeout,
                )
                out["zen_free"] = [
                    m for m in zen_res.get("data", [])
                    if (((m.get("cost") or {}).get("text") or {}).get("input") or {}).get("price") == 0
                ]
        return out


_default_client: Optional[OpenCodeClient] = None


def get_client() -> OpenCodeClient:
    """Return a shared default OpenCodeClient instance."""
    global _default_client
    if _default_client is None:
        _default_client = OpenCodeClient()
    return _default_client


def chat(model: str, messages: List[Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
    return get_client().chat(model, messages, **kwargs)


def chat_text(model: str, messages: List[Dict[str, Any]], **kwargs: Any) -> str:
    return get_client().chat_text(model, messages, **kwargs)


def embed(texts: Union[str, Sequence[str]], model: str = "qwen3-embedding-8b", **kwargs: Any) -> List[List[float]]:
    return get_client().embed(texts, model=model, **kwargs)


def decide(state: Any, questions: Dict[str, Dict[str, Any]], model: str = "jev-1.14", **kwargs: Any) -> Dict[str, Any]:
    return get_client().decide(state, questions, model=model, **kwargs)


def list_models(tier: str = "all", **kwargs: Any) -> Dict[str, List[Dict[str, Any]]]:
    return get_client().list_models(tier=tier, **kwargs)
