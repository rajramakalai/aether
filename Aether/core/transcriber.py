"""
Master's speech to text on Aether's own models, not the browser's (Google's) recogniser (POST /api/aether/transcribe).

Cohere Transcribe 2 nano runs in asr_service.py. It is asked, in order:
  1. the workstation's GPU through the GPU helper (core/gpu_helper_client.py), when the workstation is on: ~0.3 s;
  2. the VM's own copy on its CPU (the aether-asr unit, AETHER_ASR_URL): ~1.1 s.
When neither answers, the browser keeps the words its own recogniser heard, as before. Tanglish (ta-IN) never comes
here: nano has no Tamil.

Nano never hears her name right (asr_eval/RESULTS.md: "Nathan", "Nathar", "Eta", "Ether"), and it takes no word list,
so a misheard name at the very start of what he says is put back (fix_wake_name).

AETHER_VOICE_TRANSCRIBER=off (config.py) leaves the browser's recogniser alone.
"""
import re
import threading
import time
from typing import Any, Dict, Optional

import requests

from config import ASR_URL, VOICE_TRANSCRIBER
from core.gpu_helper_client import get_gpu_helper

LOCAL_TIMEOUT_S = 18.0
STATUS_TTL_S = 30.0

# Heard instead of "Aether" on Master's clips, or close to them. "Either" and "neither" (also heard) are left out on
# purpose: they often start a sentence, and a wrong "Aether" would make the gate think he addressed her.
_MISHEARD = r"nathan|nathar|natha|eta|etha|ethar|aetha|ather|aither|ayther|ether"
_WAKE = re.compile(rf"^(\W*(?:(?:hey|hi|okay|ok|oh)[,!]?\s+)?)({_MISHEARD})\b", re.IGNORECASE)


def fix_wake_name(text: str) -> str:
    """'Nathan, what did you find' -> 'Aether, what did you find'. Only the first word (after a greeting) changes."""
    return _WAKE.sub(lambda m: m.group(1) + "Aether", text, count=1)


class Transcriber:
    def __init__(self, local_url: str = ASR_URL):
        self.local_url = local_url.rstrip("/")
        self._lock = threading.Lock()
        self.counts = {"helper": 0, "vm": 0, "failed": 0}
        self.last_error: Optional[str] = None
        self._status: Optional[Dict[str, Any]] = None
        self._status_at = 0.0

    def _local(self, samples: bytes) -> Optional[Dict[str, Any]]:
        if not self.local_url:
            return None
        try:
            r = requests.post(f"{self.local_url}/transcribe", data=samples, timeout=LOCAL_TIMEOUT_S,
                              headers={"Content-Type": "application/octet-stream"})
            r.raise_for_status()
            return r.json()
        except Exception as e:
            self.last_error = f"vm: {type(e).__name__}: {e}"
            return None

    def transcribe(self, samples: bytes) -> Optional[Dict[str, Any]]:
        """{"text", "heard", "source": "helper"|"vm", "ms"}, or None when no copy of nano answered."""
        t0 = time.perf_counter()
        body, source = get_gpu_helper().transcribe(samples), "helper"
        if body is None:
            body, source = self._local(samples), "vm"
        with self._lock:
            self.counts[source if body else "failed"] += 1
        if body is None:
            return None
        heard = body.get("text", "").strip()
        return {"text": fix_wake_name(heard), "heard": heard, "source": source,
                "device": body.get("device"), "ms": round((time.perf_counter() - t0) * 1000)}

    def status(self) -> Dict[str, Any]:
        """For /api/aether/voice-features: on when either copy of nano is ready. Checked at most every 30 s."""
        if VOICE_TRANSCRIBER == "off":
            return {"on": False, "reason": "switched off (AETHER_VOICE_TRANSCRIBER=off)"}
        if self._status and time.time() - self._status_at < STATUS_TTL_S:
            return self._status
        helper = get_gpu_helper()
        on_helper = False
        if helper.configured:
            try:
                r = requests.get(f"{helper.url}/transcribe-health", timeout=1.5)
                on_helper = r.ok and r.json().get("ready", False)
            except Exception:
                pass
        on_vm = False
        if self.local_url:
            try:
                r = requests.get(f"{self.local_url}/health", timeout=1.5)
                on_vm = r.ok and r.json().get("ready", False)
            except Exception:
                pass
        where = [w for w, ok in (("workstation GPU", on_helper), ("VM CPU", on_vm)) if ok]
        self._status = {"on": bool(where), "where": where, "model": "cohere-transcribe-2.0-nano",
                        "counts": dict(self.counts), "last_error": self.last_error,
                        "reason": None if where else "nano is not running on the workstation or the VM"}
        self._status_at = time.time()
        return self._status


_transcriber: Optional[Transcriber] = None


def get_transcriber() -> Transcriber:
    global _transcriber
    if _transcriber is None:
        _transcriber = Transcriber()
    return _transcriber
