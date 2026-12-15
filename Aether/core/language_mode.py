"""
Language mode: English is the default; Tanglish (Tamil and English mixed) is a separate mode you switch on when needed.

What the mode changes:
  - speech recognition language the browser is asked for (en-IN, or ta-IN in Tanglish mode)
  - whether the Tanglish cue words (note and room-chatter phrases) are matched by the turn arbiter
  - whether the decision prompt carries the code-switching guidance
The choice is persisted so a restart keeps it.
"""
import json
import os
import threading
from pathlib import Path
from typing import Dict

MODES: Dict[str, Dict[str, str]] = {
    "english": {"label": "English", "stt_lang": "en-IN"},
    "tanglish": {"label": "Tanglish (Tamil + English)", "stt_lang": "ta-IN"},
}
_PATH = Path(__file__).resolve().parent.parent / "data" / "language_mode.json"
_lock = threading.Lock()
_mode = None


def _load() -> str:
    try:
        mode = json.loads(_PATH.read_text(encoding="utf-8")).get("mode")
        if mode in MODES:
            return mode
    except (OSError, ValueError):
        pass
    env = os.getenv("AETHER_LANGUAGE_MODE", "english").lower()
    return env if env in MODES else "english"


def get_language_mode() -> str:
    global _mode
    with _lock:
        if _mode is None:
            _mode = _load()
        return _mode


def set_language_mode(mode: str) -> str:
    global _mode
    if mode not in MODES:
        raise KeyError(mode)
    with _lock:
        _mode = mode
        try:
            _PATH.parent.mkdir(parents=True, exist_ok=True)
            _PATH.write_text(json.dumps({"mode": mode}), encoding="utf-8")
        except OSError:
            pass                      # the switch still applies for this run
        return _mode


def is_tanglish() -> bool:
    return get_language_mode() == "tanglish"


def stt_lang() -> str:
    return MODES[get_language_mode()]["stt_lang"]
