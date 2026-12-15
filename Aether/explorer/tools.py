"""
Her own tools: ways of finding things out that she writes herself.

A tool is one Python file with run(query, keys) -> str, and may name open-source packages (PyPI, or a GitHub
repository) that are installed in its sandbox before it runs. She drafts it when she chooses to, or at her workshop
every few hours (explorer.build), and it is tested in a fresh E2B sandbox on queries she gives.

Master's order (2026-11-23): building her own tools is hers to do. A tool that works and uses no vault key is hers at
once, and recorded as a GitHub issue in the proposals repository (AETHER_PROPOSALS_REPO) labelled "installed"; labelling it "rejected"
takes it away. A tool that uses a key is proposed there for review first: a Claude reviewer (a cloud routine woken by
the issue, and once a day) labels it approved, rejected or needs-owner; Master decides the last.

A tool never runs on the VM: every run, test or use, is in a new E2B sandbox, given only the keys of the vault
services it declared (USES). Keys come from the vault's loopback API at run time; they are scrubbed from anything
written down, and never reach a prompt, her memory or an issue.
"""
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from explorer.config import AETHER_DIR

VAULT = os.getenv("AETHER_VAULT_URL", "")
# A tool she built in conversation that needs a Vault key, parked for Master's own yes (core/tool_workshop.py).
WORKSHOP_NOTE = "Passed live E2B sandbox tests; waiting for Master's approval to install (uses Tool Vault key)."
REPO = os.getenv("AETHER_PROPOSALS_REPO", "your-github-user/aether-proposals")
TOOLS_DIR = AETHER_DIR / "data" / "tools"
OUTPUT_CHARS = 4000
NAME = re.compile(r"^[a-z][a-z0-9_]{2,40}$")
PACKAGE = re.compile(r"^(?:[A-Za-z0-9][A-Za-z0-9._-]{0,80}(?:\[[A-Za-z0-9,._-]+\])?(?:[<>=!~]=?[A-Za-z0-9.*+!-]+)?"
                     r"|git\+https://github\.com/[\w.-]+/[\w.-]+(?:\.git)?(?:@[\w./-]+)?)$")
PACKAGES_MAX = 5
INSTALL_TIMEOUT = 180       # seconds for pip inside the sandbox, on top of the run's own

TOOL_RULES = '''A tool is one Python file, run in a fresh E2B sandbox (Python 3 with internet and `requests`; nothing of
mine is in it):

"""<one line: what it lets me find out>"""
USES = ["<vault slug>"]        # the vault services whose keys it is given ([] if none)
DOMAINS = ["<host>"]           # every host it connects to
PACKAGES = ["<pypi name or git+https://github.com/owner/repo>"]   # installed in the sandbox first ([] if none)

def run(query: str, keys: dict) -> str:
    # keys["<slug>"] = {"api_token": ..., "secondary_secret": ..., "base_url": ...} for each slug in USES
    # accepts plain-English queries (and honours any requested time range like now/today/tomorrow, defaulting to
    # now + next 24h when time-based, with sensible defaults instead of asking the caller to reformat);
    # returns what it found, as text for me to read (at most 4000 characters);
    # on failure, returns "FAILED: <one sentence saying what failed>" (it never raises)

It must not print or return a key, write anywhere but /tmp, or connect anywhere but DOMAINS (installing PACKAGES is
done for it). Open-source software that already does the job is better than writing it again: name it in PACKAGES and
call it from run().'''


def vault_keys(slugs: List[str], timeout: float = 10.0) -> Dict[str, Dict[str, str]]:
    """Fetch scoped keys for declared vault slugs from AETHER_VAULT_URL (optional local vault service)."""
    if slugs and not VAULT:
        raise ValueError("AETHER_VAULT_URL is not configured")
    base = VAULT.rstrip("/") + "/"
    out = {}
    for slug in slugs:
        with urllib.request.urlopen(base + urllib.parse.quote(slug), timeout=timeout) as r:
            d = json.loads(r.read())
        out[slug] = {k: d.get(k) or "" for k in ("api_token", "secondary_secret", "base_url")}
    return out


def scrub(text: str, keys: Dict[str, Dict[str, str]]) -> str:
    """Every key value replaced by [key], so nothing written down holds one."""
    for creds in keys.values():
        for k in ("api_token", "secondary_secret"):
            v = creds.get(k) or ""
            if len(v) >= 6:
                text = text.replace(v, "[key]")
    return text


def program(code: str, query: str, keys: Dict[str, Dict[str, str]], packages: Optional[List[str]] = None) -> str:
    """The tool's code and one call of it, as the sandbox runs it (its packages installed first)."""
    install = ""
    if packages:
        install = ("import subprocess as _sp, sys as _sys\n"
                   f"_pip = _sp.run([_sys.executable, '-m', 'pip', 'install', '-q', *{json.dumps(list(packages))}], "
                   f"capture_output=True, text=True, timeout={INSTALL_TIMEOUT})\n"
                   "if _pip.returncode:\n    raise RuntimeError('pip could not install it: ' + _pip.stderr[-800:])\n\n")
    return (f"{install}{code}\n\nimport json as _json\n_keys = _json.loads({json.dumps(json.dumps(keys))})\n"
            f"print(str(run({json.dumps(query)}, _keys))[:{OUTPUT_CHARS}])\n")


def sandbox_run(code: str, query: str, uses: List[str], timeout: int = 60,
                packages: Optional[List[str]] = None) -> Tuple[bool, str]:
    """(worked, what it printed or what failed): one call of the tool in a new E2B sandbox."""
    timeout += INSTALL_TIMEOUT if packages else 0
    try:
        keys = vault_keys([s for s in uses if s])
        e2b = vault_keys(["e2b"])["e2b"]["api_token"]
    except (urllib.error.URLError, OSError, ValueError, KeyError) as e:
        return False, f"could not get the keys it needs from the vault ({type(e).__name__})"
    from e2b_code_interpreter import Sandbox
    sbx = None
    try:
        sbx = Sandbox.create(api_key=e2b, timeout=timeout + 30)
        ex = sbx.run_code(program(code, query, keys, packages), timeout=timeout)
        out = "".join(ex.logs.stdout).strip()
        if ex.error:
            return False, scrub(f"{ex.error.name}: {ex.error.value}\n{out}".strip(), keys)[:OUTPUT_CHARS]
        cleaned = scrub(out or "(it printed nothing)", keys)[:OUTPUT_CHARS]
        ok = bool(out) and not out.lstrip().upper().startswith("FAILED:")
        return ok, cleaned
    except Exception as e:      # noqa: BLE001  (the sandbox service itself failed)
        return False, scrub(f"the sandbox failed: {type(e).__name__}: {e}", keys)[:600]
    finally:
        if sbx is not None:
            try:
                sbx.kill()
            except Exception:   # noqa: BLE001
                pass


class GitHub:
    """Issues in the proposals repo, with AETHER_PROPOSALS_GITHUB_TOKEN (Issues read and write on that repo only)."""

    def __init__(self, token: Optional[str] = None, repo: str = REPO):
        self.token = token if token is not None else os.getenv("AETHER_PROPOSALS_GITHUB_TOKEN", "").strip()
        self.repo = repo

    @property
    def configured(self) -> bool:
        return bool(self.token)

    def _call(self, method: str, path: str, body: Optional[dict] = None) -> Any:
        req = urllib.request.Request(f"https://api.github.com/repos/{self.repo}{path}", method=method,
                                     data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Authorization": f"Bearer {self.token}",
                                              "Accept": "application/vnd.github+json", "User-Agent": "Aether"})
        with urllib.request.urlopen(req, timeout=20) as r:
            return json.loads(r.read() or b"null")

    def open_issue(self, title: str, body: str, labels: List[str]) -> int:
        return int(self._call("POST", "/issues", {"title": title, "body": body, "labels": labels})["number"])

    def decision(self, number: int) -> Dict[str, Any]:
        """{"labels": [...], "state": "open"|"closed", "note": the newest comment (the reviewer's reasons)}."""
        issue = self._call("GET", f"/issues/{number}")
        comments = self._call("GET", f"/issues/{number}/comments?per_page=100") if issue.get("comments") else []
        return {"labels": [l["name"] for l in issue.get("labels", [])], "state": issue.get("state"),
                "note": (comments[-1].get("body") or "") if comments else ""}


def proposal_body(p: Dict[str, Any], tests: List[Dict[str, Any]]) -> str:
    """The issue's text: what the reviewer reads, and a machine-readable line it can rely on."""
    meta = {"name": p["name"], "uses": p["uses"], "domains": p["domains"], "runs_per_day": p["runs_per_day"]}
    if p.get("packages"):
        meta["packages"] = p["packages"]
    lines = [f"## What it lets me do\n{p['what']}", f"## Why I want it\n{p['need']}",
             f"## What it uses\n- vault services (their keys are given to it in the sandbox): "
             f"{', '.join(p['uses']) or 'none'}\n- hosts it connects to: {', '.join(p['domains']) or 'none'}\n"
             f"- open-source packages installed in its sandbox: {', '.join(p.get('packages') or []) or 'none'}\n"
             f"- at most {p['runs_per_day']} runs a day, each in a new E2B sandbox",
             f"## Cost\n{p.get('cost') or 'not stated'}", "## Tests (each run in a new E2B sandbox; keys scrubbed)"]
    for t in tests:
        lines.append(f"### {'worked' if t['ok'] else 'failed'}: `{t['query']}`\n```\n{t['output'][:1500]}\n```")
    lines.append(f"## Code\n```python\n{p['code']}\n```")
    lines.append(f"<!-- aether-proposal {json.dumps(meta)} -->")
    return "\n\n".join(lines)


def installed(tools_dir: Path = TOOLS_DIR) -> List[Dict[str, Any]]:
    """Her tools, newest last: the metadata of each, with its code."""
    out = []
    for meta_file in sorted(tools_dir.glob("*.json")):
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        code_file = meta_file.with_suffix(".py")
        if code_file.exists():
            out.append({**meta, "code": code_file.read_text(encoding="utf-8")})
    return out


def install(p: Dict[str, Any], tools_dir: Path = TOOLS_DIR, now: Optional[float] = None) -> None:
    tools_dir.mkdir(parents=True, exist_ok=True)
    try:        # Master's mark that a tool is his alone (guest mode, 2026-12-13) survives a rebuild
        old = tools_dir / f"{p['name']}.json"
        owner_only = bool(json.loads(old.read_text(encoding="utf-8")).get("owner_only")) if old.exists() else False
    except (OSError, ValueError):
        owner_only = False
    (tools_dir / f"{p['name']}.py").write_text(p["code"], encoding="utf-8")
    meta = {k: p[k] for k in ("name", "what", "uses", "domains", "runs_per_day")}
    if p.get("takes"):
        meta["takes"] = str(p["takes"]).strip()[:200]
    meta.update(packages=list(p.get("packages") or []), issue=p.get("issue"), installed_at=now or time.time())
    if owner_only:
        meta["owner_only"] = True
    (tools_dir / f"{p['name']}.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


def overview(ledger, tools_dir: Path = TOOLS_DIR, days: float = 14, now: Optional[float] = None) -> Dict[str, Any]:
    """For Master's page: the tools she has, how many of their uses answered (every build of the name), and every
    build of the last `days` with what came of it (her GitHub issues are not the only place he can see them)."""
    now = now or time.time()
    record = ledger.track_record()
    have = []
    for t in installed(tools_dir):
        r = record.get(f"tool:{t['name']}", {"tries": 0, "answered": 0})
        have.append({"name": t["name"], "what": t.get("what") or "", "installed_at": t.get("installed_at"),
                     "uses": r["tries"], "answered": r["answered"], "keys": t.get("uses") or [],
                     "packages": t.get("packages") or [], "issue": t.get("issue")})
    builds = [{"name": p["name"], "status": p["status"], "need": p["need"][:300], "note": (p["note"] or "")[:400],
               "issue": p["issue"], "created_at": p["created_at"], "decided_at": p["decided_at"]}
              for p in reversed(ledger.proposals(since=now - days * 86400))]
    return {"installed": have, "builds": builds, "days": days}


def uninstall(name: str, tools_dir: Path = TOOLS_DIR) -> None:
    for suffix in (".py", ".json"):
        (tools_dir / f"{name}{suffix}").unlink(missing_ok=True)


def check_draft(d: Dict[str, Any], known_slugs: List[str]) -> Optional[str]:
    """What is wrong with a drafted tool, or None."""
    name, code = str(d.get("name") or ""), str(d.get("code") or "")
    if not NAME.match(name):
        return f"its name '{name}' is not lowercase_with_underscores"
    if not re.search(r"^def run\(\s*query\b.*,\s*keys\b", code, re.M):
        return "it has no run(query, keys)"
    unknown = [s for s in d.get("uses") or [] if s not in known_slugs]
    if unknown:
        return f"it uses {', '.join(unknown)}, which the vault does not hold"
    if not (d.get("tests") or []):
        return "it has no test queries"
    packages = d.get("packages") or []
    if not isinstance(packages, list) or len(packages) > PACKAGES_MAX:
        return f"PACKAGES must be a list of at most {PACKAGES_MAX}"
    bad = [str(x) for x in packages if not PACKAGE.match(str(x))]
    if bad:
        return f"{', '.join(bad)} is not a PyPI name or a git+https://github.com/owner/repo address"
    return None


Runner = Callable[[str, str, List[str]], Tuple[bool, str]]
