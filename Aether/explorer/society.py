"""
Aether's line to the Society on the cloud VM: she can hand a task she cannot do by reading to a helper worker there,
and later fetch what it found, together with the actual tool outputs it found it with. It is also how she reads what
the suite collects there (videos, tools, news, the trading desk) while she runs elsewhere.
Configured by SOCIETY_API_URL and SOCIETY_API_TOKEN; without them there is no delegation.
"""
import json
import os
import ssl
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

import certifi

_SSL = ssl.create_default_context(cafile=certifi.where())
FINISHED = ("DONE", "FAILED", "CANCELLED")


class SocietyError(RuntimeError):
    pass


class SocietyClient:
    def __init__(self, url: str, token: str, timeout: float = 15.0):
        self.url, self.token, self.timeout = url.rstrip("/"), token, timeout

    @classmethod
    def from_env(cls) -> Optional["SocietyClient"]:
        import config  # noqa: F401  (loads Aether/.env)
        url, token = os.getenv("SOCIETY_API_URL", ""), os.getenv("SOCIETY_API_TOKEN", "")
        return cls(url, token) if url and token else None

    def _call(self, method: str, path: str, body: Optional[Dict[str, Any]] = None,
              timeout: Optional[float] = None) -> Dict[str, Any]:
        req = urllib.request.Request(self.url + path, method=method,
                                     data=json.dumps(body).encode("utf-8") if body is not None else None,
                                     headers={"Authorization": f"Bearer {self.token}", "Content-Type": "application/json",
                                              "User-Agent": "aether-explorer"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout if timeout is None else timeout, context=_SSL) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            try:
                detail = json.loads(e.read().decode("utf-8")).get("error", "")
            except Exception:
                detail = ""
            raise SocietyError(f"HTTP {e.code} {detail}".strip()) from e
        except Exception as e:
            raise SocietyError(str(e)) from e

    def submit(self, brief: str, kind: str = "find_out", context: Optional[Dict[str, Any]] = None) -> str:
        """Hands a task over to the workhorse; returns its task_id."""
        body: Dict[str, Any] = {"brief": brief, "kind": kind}
        if context is not None:
            body["context"] = context
        return self._call("POST", "/tasks", body)["task_id"]

    def get(self, task_id: str) -> Dict[str, Any]:
        """status (QUEUED/WORKING/WAITING_ON_AETHER/DONE/FAILED/CANCELLED), answer, error, evidence, verified, deliverable."""
        return self._call("GET", f"/tasks/{task_id}")

    def active(self, timeout: Optional[float] = None) -> List[Dict[str, Any]]:
        """Tasks currently QUEUED, WORKING or WAITING_ON_AETHER on the workhorse."""
        res = self._call("GET", "/tasks?active=1", timeout=timeout)
        return list(res.get("tasks") or [])

    def post_message(self, task_id: str, kind: str, text: str, reply_to: Optional[int] = None) -> int:
        """Sends an answer, instruction or cancel to an active workhorse task; returns message id."""
        body: Dict[str, Any] = {"kind": kind, "text": text}
        if reply_to is not None:
            body["reply_to"] = reply_to
        return int(self._call("POST", f"/tasks/{task_id}/messages", body)["id"])

    def hold(self, task_id: str) -> bool:
        """Tells a task waiting on her question that she is talking with Master, so its wait does not run out."""
        return bool(self._call("POST", f"/tasks/{task_id}/messages", {"kind": "hold", "text": "with Master"})
                    .get("held"))

    def feed(self, source: str, limit: int, days: float) -> Dict[str, Any]:
        """What the suite collected on the VM: ytdigest/toolscout {"rows": [...]}, news {"lines": [...]}."""
        return self._call("GET", f"/feeds/{source}?limit={int(limit)}&days={days:g}")

    def agenttrader_portfolio(self) -> Dict[str, Any]:
        return self._call("GET", "/agenttrader/portfolio")
