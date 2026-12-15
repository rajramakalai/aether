"""
Validators: a second opinion before anything reaches the forebrain or touches the machine.

MemoryValidator  - one batched LLM call decides which surfaced memories are relevant
                   to what is happening now. If no LLM answers, only strong matches pass.
ToolValidator    - deterministic checks first (allowlist, path jail, write confirmation),
                   then an optional LLM check that the call matches what was asked.

`llm` is any callable taking a prompt string and returning text (or raising).
"""
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

from mind.resonance import Intrusion

LLM = Callable[[str], str]
STRICT_COSINE_WITHOUT_LLM = 0.80


def _json_object(text: str) -> Optional[dict]:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


class MemoryValidator:
    def __init__(self, llm: Optional[LLM] = None):
        self.llm = llm
        self._cache: Dict[str, bool] = {}
        self.llm_calls = 0

    @staticmethod
    def _key(percept: str, node_id: str) -> str:
        return hashlib.sha1(f"{percept}\x00{node_id}".encode()).hexdigest()

    def filter(self, percept: str, intrusions: List[Intrusion]) -> List[Intrusion]:
        if not intrusions:
            return []
        unknown = [i for i in intrusions if self._key(percept, i.node["node_id"]) not in self._cache]
        if unknown:
            verdicts = self._ask(percept, unknown)
            for i in unknown:
                self._cache[self._key(percept, i.node["node_id"])] = verdicts[i.node["node_id"]]
        return [i for i in intrusions if self._cache[self._key(percept, i.node["node_id"])]]

    def _ask(self, percept: str, items: List[Intrusion]) -> Dict[str, bool]:
        fallback = {i.node["node_id"]: i.cosine >= STRICT_COSINE_WITHOUT_LLM for i in items}
        if self.llm is None:
            return fallback
        listing = "\n".join(
            f'- id={i.node["node_id"]}: {i.node["text"]}'
            + (f' | outcome: {i.node["outcome_text"]}' if i.node.get("outcome_text") else "")
            + (f' | lesson: {i.node["lesson"]}' if i.node.get("lesson") else "")
            for i in items
        )
        prompt = (
            "Decide which recalled memories a thoughtful person would genuinely be reminded of in the current situation. "
            "Keep a memory if it concerns the same problem, person, place or feeling, even when it does not change "
            "what to do now (a problem that is now solved still recalls the earlier struggle). "
            "Reject a memory only when it merely shares words with the situation but is about something different.\n\n"
            f"Current situation: {percept}\n\nRecalled memories:\n{listing}\n\n"
            'Answer with JSON only: {"keep": ["<id>", ...]}'
        )
        try:
            self.llm_calls += 1
            obj = _json_object(self.llm(prompt))
            if obj is None or not isinstance(obj.get("keep"), list):
                return fallback
            keep = {str(x) for x in obj["keep"]}
            return {i.node["node_id"]: i.node["node_id"] in keep for i in items}
        except Exception:
            return fallback


@dataclass
class Verdict:
    allowed: bool
    reason: str
    needs_confirmation: bool = False


class ToolValidator:
    def __init__(self, allowed_roots: Iterable[str], read_only_tools: Iterable[str],
                 write_tools: Iterable[str] = (), llm: Optional[LLM] = None):
        self.roots = [Path(r).resolve() for r in allowed_roots]
        self.read_only = set(read_only_tools)
        self.write = set(write_tools)
        self.llm = llm

    def _inside_roots(self, raw: str) -> bool:
        try:
            p = Path(raw).expanduser().resolve()   # resolves '..' and symlinks
        except (OSError, RuntimeError):
            return False
        return any(p == root or root in p.parents for root in self.roots)

    def validate(self, request_text: str, tool: str, args: Dict[str, Any]) -> Verdict:
        if tool not in self.read_only and tool not in self.write:
            return Verdict(False, f"tool '{tool}' is not on the allowlist")
        for key, val in args.items():
            if key in ("path", "file", "filepath", "directory", "dir") or key.endswith("_path"):
                if not isinstance(val, str) or not self._inside_roots(val):
                    return Verdict(False, f"argument '{key}' points outside the allowed folders")

        needs_confirm = tool in self.write
        if self.llm is None:
            if needs_confirm:
                return Verdict(False, "write tools need the intent check, which is unavailable")
            return Verdict(True, "read-only tool within allowed folders")

        prompt = (
            "A voice assistant wants to run a tool. Decide whether the call matches what the user asked.\n\n"
            f"User asked: {request_text}\nTool: {tool}\nArguments: {json.dumps(args)}\n\n"
            'Answer with JSON only: {"ok": true|false, "reason": "<short>"}'
        )
        try:
            obj = _json_object(self.llm(prompt))
        except Exception:
            obj = None
        if obj is None:
            if needs_confirm:
                return Verdict(False, "intent check unavailable for a write tool")
            return Verdict(True, "read-only tool within allowed folders (intent check unavailable)")
        if not obj.get("ok"):
            return Verdict(False, f"intent mismatch: {obj.get('reason', 'no reason given')}")
        return Verdict(True, str(obj.get("reason", "matches the request")), needs_confirmation=needs_confirm)
