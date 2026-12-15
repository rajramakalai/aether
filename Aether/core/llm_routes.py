"""
Which models serve which part of Aether's mind, without naming a provider in code.

Every LLM pass asks for a role ("forebrain", "gate", "summarizer", ...). llm_routes.json maps a role to an
ordered list of "provider:model" refs, tried in turn. A provider is just an OpenAI-compatible
/chat/completions endpoint plus where its key comes from, so adding or swapping one is a config change:

    {"providers": {"ollama": {"url": "http://127.0.0.1:11434/v1/chat/completions", "keyless": true}},
     "routes": {"gate": ["ollama:qwen2.5:3b", "groq:llama-3.1-8b-instant"]}}

A role that is missing, or set to "default", uses the default route: today's cascade, built from config.py
(OmniRoute profiles, then Groq, NVIDIA, Mistral, Gemini), so behaviour does not change unless the file says so.
The file is re-read when it changes; AETHER_LLM_ROUTES points at another file.
"""
import json
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import config
except ImportError:
    from Aether import config

ROUTES_PATH = Path(os.getenv("AETHER_LLM_ROUTES", Path(__file__).resolve().parent.parent / "llm_routes.json"))


@dataclass
class Provider:
    name: str
    urls: List[str]                      # tried in order (a mirror only if the first cannot be reached)
    key_attr: Optional[str] = None       # config attribute or environment variable holding the key
    keyless: bool = False
    timeout: Optional[float] = None      # cap per attempt; None uses the caller's timeout
    headers: Dict[str, str] = field(default_factory=dict)
    body: Dict[str, Any] = field(default_factory=dict)   # extra fields sent with every request (e.g. reasoning_effort)

    @property
    def key(self) -> str:
        if not self.key_attr:
            return ""
        return getattr(config, self.key_attr, "") or os.getenv(self.key_attr, "")

    @property
    def usable(self) -> bool:
        return self.keyless or bool(self.key)


def _omniroute_urls() -> List[str]:
    urls = [config.OMNIROUTE_URL]
    if "127.0.0.1" in config.OMNIROUTE_URL:
        urls.append(f"https://{config.PUBLIC_HOST}/v1/chat/completions")
    elif config.PUBLIC_HOST in config.OMNIROUTE_URL:
        urls.append("http://127.0.0.1:20128/v1/chat/completions")
    return urls


def builtin_providers() -> Dict[str, Provider]:
    return {
        "omniroute": Provider("omniroute", _omniroute_urls(), "OMNIROUTE_API_KEY"),
        "groq": Provider("groq", ["https://api.groq.com/openai/v1/chat/completions"], "GROQ_API_KEY", timeout=6.0),
        "nvidia": Provider("nvidia", ["https://integrate.api.nvidia.com/v1/chat/completions"], "NVIDIA_API_KEY", timeout=7.0),
        "mistral": Provider("mistral", ["https://api.mistral.ai/v1/chat/completions"], "MISTRAL_API_KEY", timeout=8.0),
        "gemini": Provider("gemini", ["https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"],
                           "GEMINI_API_KEY", timeout=7.0),
        "openrouter": Provider("openrouter", ["https://openrouter.ai/api/v1/chat/completions"], "OPENROUTER_API_KEY"),
        "cerebras": Provider("cerebras", ["https://api.cerebras.ai/v1/chat/completions"], "CEREBRAS_API_KEY"),
        "ollama": Provider("ollama", ["http://127.0.0.1:11434/v1/chat/completions"], keyless=True),
        "zro": Provider("zro", ["https://zro.moonmath.ai/v1/chat/completions"], "ZRO_API_KEY", timeout=10.0),
        "v0": Provider("v0", ["https://api.v0.dev/v1/chat/completions"], "V0_API_KEY", timeout=15.0),
    }


def default_route() -> List[str]:
    """Today's cascade, from config.py, so existing settings keep working."""
    return ([f"omniroute:{p}" for p in config.OMNIROUTE_DYNAMIC_PROFILES]
            + [f"groq:{m}" for m in getattr(config, "GROQ_CANDIDATE_MODELS", [])]
            + [f"nvidia:{m}" for m in getattr(config, "NVIDIA_CHAT_MODELS", [])]
            + [f"mistral:{m}" for m in getattr(config, "MISTRAL_CANDIDATE_MODELS", [])]
            + ([f"gemini:{config.GEMINI_MODEL}"] if getattr(config, "GEMINI_MODEL", "") else []))


class Routes:
    def __init__(self, path: Path = ROUTES_PATH):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._mtime: Optional[float] = None
        self._data: Dict[str, Any] = {}

    def _load(self) -> Dict[str, Any]:
        try:
            mtime = self.path.stat().st_mtime
        except OSError:
            return {}
        with self._lock:
            if mtime != self._mtime:
                try:
                    self._data = json.loads(self.path.read_text(encoding="utf-8"))
                except (OSError, ValueError) as e:
                    print(f"[llm_routes] {self.path} unreadable, keeping the previous routes: {e}", flush=True)
                self._mtime = mtime
            return self._data

    def providers(self) -> Dict[str, Provider]:
        provs = builtin_providers()
        for name, spec in (self._load().get("providers") or {}).items():
            base = provs.get(name)
            provs[name] = Provider(
                name,
                [spec["url"]] + list(spec.get("fallback_urls", [])) if spec.get("url") else (base.urls if base else []),
                spec.get("key_env", base.key_attr if base else None),
                bool(spec.get("keyless", base.keyless if base else False)),
                spec.get("timeout", base.timeout if base else None),
                dict(spec.get("headers", base.headers if base else {})),
                dict(spec.get("body", base.body if base else {})),
            )
        return provs

    def route(self, role: str) -> List[str]:
        """Ordered "provider:model" refs for a role; a missing role, or "default", is the default route."""
        routes = self._load().get("routes") or {}
        seen, r = set(), routes.get(role, "default")
        while isinstance(r, str) and r != "default" and r not in seen:      # a role may alias another role
            seen.add(r)
            r = routes.get(r, "default")
        if r == "default" or not isinstance(r, list):
            r = routes.get("default") if isinstance(routes.get("default"), list) else default_route()
        return [x for x in r if isinstance(x, str) and ":" in x]


_routes = Routes()


def get_routes() -> Routes:
    return _routes
