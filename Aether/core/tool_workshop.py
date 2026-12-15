"""
Conversational tool-building bridge for Aether.

Lets Aether self-initiate building, sandbox-testing, and (with Master's approval
when a Tool Vault key is involved) installing new tools of her own when a
capability gap comes up in conversation — without forcing her or hardcoding
any service.

Security invariants:
- Vault keys NEVER enter prompts, logs, or conversation text; `explorer.tools.sandbox_run`
  fetches them directly from CloudAuth loopback into a fresh E2B sandbox and scrubs output.
- Keyless tools that pass E2B tests + judge follow Master's 2026-11-23 standing order
  and install immediately.
- Tools that declare any Vault slug (`USES = [...]`) pause at `needs_owner` after passing
  real E2B sandbox tests and only install when Master (`is_owner=True`) explicitly approves
  via `approve_pending_tool()`.
"""
from __future__ import annotations

import os
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from explorer import self_knowledge, tools
from explorer.config import DEFAULT as EXPLORER_DEFAULT, ExplorerConfig
from explorer.ledger import GoalLedger

SUITE_ORIGIN = os.getenv("AETHER_SUITE_ORIGIN", "https://aether.example.com").rstrip("/")
DOCS_MAX_CHARS = 8000
WORKSHOP_NOTE = tools.WORKSHOP_NOTE
ONE_DRAFT_FALLBACK_S = 24 * 3600
_URL_RE = re.compile(r"https?://[^\s<>\"')\]}]+", re.I)
_REL_PATH_RE = re.compile(r"(?<![A-Za-z0-9:/])(/[a-z0-9][a-z0-9_./-]{2,120})", re.I)


class _LightweightEmbedder:
    """Avoids loading a second copy of EmbeddingGemma when drafting/testing a tool."""
    embedder_id = "lightweight-workshop"
    dim = 8

    def embed(self, texts: List[str]):
        import numpy as np
        return np.zeros((len(texts), self.dim), dtype=np.float32)


class _NoopTree:
    """Minimal MemoryTree adapter when running Explorer.build() from conversation."""
    def add_goal(self, *args, **kwargs):
        return None, True

    def add_action(self, *args, **kwargs):
        return None

    def resolve_goal(self, *args, **kwargs):
        return None


def extract_doc_urls(text: str, suite_origin: str = SUITE_ORIGIN) -> List[str]:
    """Extracts explicit URLs and suite-relative doc/API paths (e.g. '/swiggy-deals/m2m/docs') from a brief."""
    urls: List[str] = []
    seen = set()

    for m in _URL_RE.finditer(text or ""):
        u = m.group(0).rstrip(".,;:!?")
        if u not in seen:
            seen.add(u)
            urls.append(u)

    # Resolve suite-relative paths like /swiggy-deals/m2m/docs against SUITE_ORIGIN
    # Ignore obvious filesystem paths like /tmp/... or /home/...
    fs_prefixes = ("/tmp", "/home", "/etc", "/usr", "/var", "/opt", "/proc", "/sys", "/dev", "/bin")
    for m in _REL_PATH_RE.finditer(text or ""):
        rel = m.group(1).rstrip(".,;:!?")
        if any(rel == p or rel.startswith(p + "/") for p in fs_prefixes):
            continue
        full = f"{suite_origin}{rel}"
        if full not in seen:
            seen.add(full)
            urls.append(full)

    return urls[:3]


def _public_url(url: str) -> bool:
    """Only http(s) to globally routable public addresses (blocks loopback, private, link-local, CGNAT, multicast)."""
    from core.public_web import check_public
    try:
        check_public(url)
        return True
    except ValueError:
        return False


def fetch_doc_text(url: str, timeout: float = 10.0) -> Optional[str]:
    """Fetches a read-only documentation URL (never sends secrets) from a public address."""
    from core.public_web import build_public_opener
    try:
        if not _public_url(url):
            return None
        req = urllib.request.Request(url, headers={"User-Agent": "Aether-Workshop/1.0", "Accept": "text/markdown, text/plain, application/json, */*"})
        with build_public_opener().open(req, timeout=timeout) as r:
            if r.status != 200:
                return None
            raw = r.read(DOCS_MAX_CHARS * 2).decode("utf-8", errors="replace").strip()
            return raw[:DOCS_MAX_CHARS] if raw else None
    except Exception:
        return None


def build_tool_from_conversation(
    need: str,
    *,
    db_path: Optional[str] = None,
    tools_dir: Optional[Path] = None,
    llm_json: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
    judge_json: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
    run_tool: Optional[Callable[..., Any]] = None,
    fetch_doc: Callable[[str], Optional[str]] = fetch_doc_text,
    suite_origin: str = SUITE_ORIGIN,
    now: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Runs Aether's own tool-building pipeline (draft -> validate -> E2B sandbox test -> judge)
    for a need she herself decided to build in conversation.
    """
    from explorer.explorer import Explorer, _gateway_json, _judge_json

    now = time.time() if now is None else now
    clean_need = str(need or "").strip()
    if not clean_need:
        return {"ok": False, "status": "invalid", "error": "No description of what tool to build was given."}

    # Fetch any referenced read-only documentation pages so Aether can read real API contracts
    docs_attached: List[str] = []
    docs_urls_read: List[str] = []
    for url in extract_doc_urls(clean_need, suite_origin=suite_origin):
        body = fetch_doc(url)
        if body:
            docs_urls_read.append(url)
            docs_attached.append(f"=== Documentation read from {url} ===\n{body}")

    enriched_need = clean_need
    if docs_attached:
        enriched_need += "\n\n" + "\n\n".join(docs_attached)

    cfg = ExplorerConfig(
        db_path=str(db_path or EXPLORER_DEFAULT.db_path),
        builds_per_day=max(EXPLORER_DEFAULT.builds_per_day, 15),
        tool_runs_per_day=max(EXPLORER_DEFAULT.tool_runs_per_day, 30),
        autonomous_tools=EXPLORER_DEFAULT.autonomous_tools,
    )
    ledger = GoalLedger(cfg.db_path)
    exp = Explorer(
        cfg=cfg,
        embedder=_LightweightEmbedder(),
        tree=_NoopTree(),
        ledger=ledger,
        llm_json=llm_json or _gateway_json,
        judge_json=judge_json or _judge_json,
    )
    if tools_dir is not None:
        exp.tools_dir = Path(tools_dir)
    if run_tool is not None:
        exp.run_tool = run_tool

    # Capture proposal count before build so we can inspect the exact created proposal
    before_ids = {p["proposal_id"] for p in ledger.proposals()}
    res = exp.build(enriched_need, now=now)
    # Only this build's proposal: another build finishing meanwhile must not be reported or parked (review R11).
    after_props = [p for p in ledger.proposals() if p["proposal_id"] not in before_ids
                   and (p.get("need") == enriched_need or (res.get("name") and p.get("name") == res.get("name")))]
    latest = after_props[-1] if after_props else None

    outcome = res.get("outcome")
    name = res.get("name") or (latest["name"] if latest else "unnamed")

    # Keyless tool succeeded and auto-installed under Master's standing order
    if outcome == "tool_built":
        return {
            "ok": True,
            "status": "installed",
            "name": name,
            "what": (latest or {}).get("spec", {}).get("what", ""),
            "uses": (latest or {}).get("spec", {}).get("uses", []),
            "domains": (latest or {}).get("spec", {}).get("domains", []),
            "docs_read": docs_urls_read,
            "tests": res.get("tests") or [],
            "output": (
                f"I built, sandbox-tested, and installed my new keyless tool `{name}` "
                f"({(latest or {}).get('spec', {}).get('what', '')}). It is ready to use now."
            ),
        }

    # Vault-keyed tool PASSED sandbox tests! Even if GitHub issue creation failed ("could not open the proposal" /
    # "build_held"), mark it `needs_owner` so Master can approve & install it right in conversation.
    if latest is not None:
        spec = latest.get("spec") or {}
        tests = spec.get("tests") or []
        passed_tests = [t for t in tests if t.get("ok")]
        if passed_tests and (outcome in ("proposed", "build_held") or res.get("why") == "could not open the proposal"):
            ledger.set_proposal(latest["proposal_id"], "needs_owner", note=WORKSHOP_NOTE, now=time.time())
            test_lines = []
            for t in tests:
                status_lbl = "PASSED" if t.get("ok") else "FAILED"
                preview = " ".join(str(t.get("output") or "").split())[:220]
                test_lines.append(f"- query {t.get('query')!r}: {status_lbl} ({preview})")
            tests_block = "\n".join(test_lines)
            uses_list = spec.get("uses") or []
            domains_list = spec.get("domains") or []
            return {
                "ok": True,
                "status": "needs_owner_approval",
                "proposal_id": latest["proposal_id"],
                "name": name,
                "what": spec.get("what", ""),
                "uses": uses_list,
                "domains": domains_list,
                "docs_read": docs_urls_read,
                "tests_passed": len(passed_tests),
                "tests_total": len(tests),
                "tests": [{"query": t.get("query"), "ok": bool(t.get("ok"))} for t in tests],
                "output": (
                    f"Built and sandbox-tested `{name}` ({spec.get('what', '')}). "
                    f"Uses vault slug(s): {', '.join(uses_list) or 'none'}; connects only to: {', '.join(domains_list) or 'none'}. "
                    f"{len(passed_tests)}/{len(tests)} live sandbox tests passed:\n{tests_block}\n\n"
                    f"Waiting for Master's approval before installing (once Master says yes, call install_built_tool with `{name}`)."
                ),
            }

    return {
        "ok": False,
        "status": outcome or "build_failed",
        "name": name,
        "docs_read": docs_urls_read,
        "why": res.get("why") or "sandbox tests did not pass",
        "tests": res.get("tests") or [],
        "output": f"Tool build for `{name}` did not succeed ({res.get('why') or outcome}).",
    }


def approve_pending_tool(
    tool_name: str = "",
    *,
    db_path: Optional[str] = None,
    tools_dir: Optional[Path] = None,
    now: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Installs a sandbox-tested pending tool after Master explicitly approves it in conversation.
    """
    now = time.time() if now is None else now
    ledger = GoalLedger(str(db_path or EXPLORER_DEFAULT.db_path))
    tdir = Path(tools_dir) if tools_dir is not None else tools.TOOLS_DIR

    # Only drafts this workshop built in conversation and told Master about (never the explorer's background or
    # GitHub-reviewed proposals, which Master never saw here), whose sandbox tests actually passed (review 2026-12-10).
    pending = list(reversed(ledger.proposals(("needs_owner",))))
    eligible = [
        p for p in pending
        if p.get("note") == WORKSHOP_NOTE
        and isinstance(p.get("spec"), dict)
        and str(p["spec"].get("code") or "").strip()
        and any(t.get("ok") for t in (p["spec"].get("tests") or []))
    ]
    if not eligible:
        return {"ok": False, "installed": False, "error": "There is no passing pending tool waiting for approval."}

    wanted = re.sub(r"^my_tool:", "", str(tool_name or "").strip().strip("`'\"").lower())
    pick = next((p for p in eligible if p["name"].lower() == wanted), None)
    if pick is None:
        # "yes, install it" with no name: only when one draft is waiting and it was built in the last day, so it is
        # the one just put to Master.
        recent = [p for p in eligible if now - float(p.get("created_at") or 0) < ONE_DRAFT_FALLBACK_S]
        if len(eligible) == 1 and recent and "_" not in wanted:      # a named tool must match by name
            pick = recent[0]
    if pick is None:
        names = ", ".join(p["name"] for p in eligible[:5])
        return {"ok": False, "installed": False,
                "error": f"Which tool? Nothing installed. Waiting for Master's yes: {names}."}

    spec = pick["spec"]
    tools.install({**spec, "issue": pick.get("issue")}, tdir, now)
    ledger.set_proposal(
        pick["proposal_id"],
        "installed",
        note="Approved by Master in conversation and installed.",
        now=now,
    )
    return {
        "ok": True,
        "installed": True,
        "name": pick["name"],
        "tool_id": f"my_tool:{pick['name']}",
        "what": spec.get("what", ""),
        "uses": spec.get("uses") or [],
        "output": (
            f"Installed my new tool `{pick['name']}` ({spec.get('what', '')}). "
            f"It is live right now as `my_tool:{pick['name']}`."
        ),
    }
