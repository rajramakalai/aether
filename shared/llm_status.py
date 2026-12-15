"""
Which LLM providers are marked expired on /freebies/quota, for any code that calls a provider without going through OmniRoute.
OmniRoute itself is told when a provider is marked, so calls through it need no check.

    from shared.llm_status import is_expired
    if not is_expired("gemini"): ...

A missing or unreadable file means nothing is marked: a problem here must not stop the apps calling their models.
"""
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

STATUS_PATH = Path(__file__).resolve().parent.parent / "CloudAuth" / "data" / "llm_provider_status.json"

_cache: Dict[str, Any] = {"mtime": None, "marks": {}}


def _marks() -> Dict[str, Any]:
    try:
        mtime = STATUS_PATH.stat().st_mtime
    except OSError:
        _cache.update(mtime=None, marks={})
        return {}
    if mtime != _cache["mtime"]:
        try:
            data = json.loads(STATUS_PATH.read_text(encoding="utf-8"))
            _cache.update(mtime=mtime, marks=data if isinstance(data, dict) else {})
        except (OSError, ValueError):
            _cache.update(mtime=None, marks={})
    return _cache["marks"]


def is_expired(provider: str, now: Optional[datetime] = None) -> bool:
    """Whether this provider is marked now. A mark with no end date lasts until it is cleared."""
    mark = _marks().get(provider)
    if not isinstance(mark, dict):
        return False
    until = mark.get("until")
    if not until:
        return True
    try:
        return datetime.fromisoformat(str(until).replace("Z", "+00:00")) > (now or datetime.now(timezone.utc))
    except ValueError:
        return False
