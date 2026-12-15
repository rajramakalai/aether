"""
What is new out there, read only: release notes of the projects Aether runs on, tools ToolScout found,
NewsMemory's dated news timeline and YTDigest's video summaries. A source that is missing or down is skipped.
The suite collects them on the cloud VM; vm_sources() reads them from there when Aether runs elsewhere.
"""
import hashlib
import json
import os
import re
import sqlite3
import ssl
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import certifi

from core.public_web import build_public_opener, check_public
from explorer.config import DEFAULT, ExplorerConfig

_SSL = ssl.create_default_context(cafile=certifi.where())   # the system store fails to verify GitHub here
_opener = build_public_opener(_SSL)

Item = Dict[str, Any]   # item_id, source, kind, title, body, url, published_at (epoch seconds or None)


def _item(source: str, kind: str, title: str, body: str, url: str = "", published_at: Optional[float] = None,
          cfg: ExplorerConfig = DEFAULT) -> Item:
    title, body = title.strip(), re.sub(r"\s+", " ", body or "").strip()
    return {"item_id": hashlib.sha1(f"{source}|{title}".encode("utf-8")).hexdigest()[:16], "source": source,
            "kind": kind, "title": title, "body": body[:cfg.item_chars], "url": url, "published_at": published_at}


def _epoch(s: Any) -> Optional[float]:
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
        return (dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)).timestamp()
    except ValueError:
        return None


_TIMELINE = re.compile(r"^- \*\*\[(\d{4}-\d{2}-\d{2})[^\]]*\]\*\* \*\*(.+?)\*\*:?\s*(.*)$")
_SOURCE = re.compile(r"\(\[Source\]\((.+?)\)\)")


def _news_from_lines(lines, cfg: ExplorerConfig) -> List[Item]:
    items = []
    for line in lines:
        m = _TIMELINE.match(line.strip())
        if not m:
            continue
        date, title, body = m.groups()
        src = _SOURCE.search(body)
        body = re.sub(r"\[\[(.+?)\]\]", r"\1", _SOURCE.sub("", body))
        items.append(_item("NewsMemory", "news", title, body, src.group(1) if src else "", _epoch(date), cfg))
    return items


def news_items(cfg: ExplorerConfig = DEFAULT) -> List[Item]:
    """Dated timeline entries from NewsMemory's knowledge files."""
    files = sorted(Path(cfg.news_dir).glob("**/*.okf.md")) if Path(cfg.news_dir).exists() else []
    return _news_from_lines([l for f in files for l in f.read_text(encoding="utf-8", errors="ignore").splitlines()], cfg)


def _videos_from_rows(rows, cfg: ExplorerConfig) -> List[Item]:
    out = []
    for title, author, link, summary, created in rows:
        summary = summary or ""
        if "Executive Summary" in summary:
            summary = summary.split("Executive Summary", 1)[1].lstrip(":\n*# ")
        out.append(_item("YTDigest", "video", title or "", f"{author or ''}: {summary}", link or "", _epoch(created), cfg))
    return out


def ytdigest_items(cfg: ExplorerConfig = DEFAULT) -> List[Item]:
    if not Path(cfg.ytdigest_db).exists():
        return []
    with sqlite3.connect(cfg.ytdigest_db) as c:
        rows = c.execute("SELECT v.title, v.author, v.link, s.summary_text, s.created_at FROM videos v "
                         "JOIN video_summaries s ON v.id = s.video_id ORDER BY s.id DESC LIMIT ?",
                         (cfg.per_source_limit,)).fetchall()
    return _videos_from_rows(rows, cfg)


def _tools_from_rows(rows, cfg: ExplorerConfig) -> List[Item]:
    return [_item("ToolScout", "tool", name or "", f"{desc or ''} ({cat or 'tool'})", _repo_url(repo) or url or "",
                  _epoch(parsed), cfg) for name, desc, cat, repo, url, parsed in rows if name]


def toolscout_items(cfg: ExplorerConfig = DEFAULT) -> List[Item]:
    if not Path(cfg.toolscout_db).exists():
        return []
    with sqlite3.connect(cfg.toolscout_db) as c:
        rows = c.execute("SELECT t.name, t.description, t.category, t.github_repo, t.url, v.parsed_at FROM tools t "
                         "LEFT JOIN videos v ON v.video_id = t.video_id ORDER BY t.id DESC LIMIT ?",
                         (cfg.per_source_limit,)).fetchall()
    return _tools_from_rows(rows, cfg)


def _repo_url(repo: Optional[str]) -> str:
    """ToolScout stores GitHub repos as "owner/name"; a link is needed to read the README."""
    repo = (repo or "").strip()
    if re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
        return f"https://github.com/{repo}"
    return repo


def _github_headers(accept: str) -> Dict[str, str]:
    """GITHUB_TOKEN, if set, lifts the API limit from 60 to 5000 requests an hour."""
    h = {"Accept": accept, "User-Agent": "aether-explorer"}
    if os.getenv("GITHUB_TOKEN"):
        h["Authorization"] = f"Bearer {os.getenv('GITHUB_TOKEN')}"
    return h


_release_cache: Dict[str, Any] = {"at": 0.0, "repos": None, "items": []}
RELEASE_CACHE_S = 6 * 3600     # releases change slowly; the unauthenticated API allows 60 calls an hour


def release_items(cfg: ExplorerConfig = DEFAULT, timeout: float = 8.0) -> List[Item]:
    """Latest GitHub releases of the projects Aether depends on, fetched at most every few hours."""
    if (_release_cache["repos"] == cfg.release_repos and _release_cache["items"]
            and time.time() - _release_cache["at"] < RELEASE_CACHE_S):
        return list(_release_cache["items"])
    out = []
    for repo in cfg.release_repos:
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo or ""):
            continue
        try:
            url = f"https://api.github.com/repos/{repo}/releases?per_page=2"
            check_public(url)
            req = urllib.request.Request(url, headers=_github_headers("application/vnd.github+json"))
            with _opener.open(req, timeout=timeout) as r:
                releases = json.loads(r.read().decode("utf-8"))
        except Exception:
            continue
        for rel in releases if isinstance(releases, list) else []:
            name = rel.get("name") or rel.get("tag_name") or ""
            out.append(_item("GitHub", "release", f"{repo} {name}", rel.get("body") or "", rel.get("html_url", ""),
                             _epoch(rel.get("published_at")), cfg))
    if out:
        _release_cache.update(at=time.time(), repos=list(cfg.release_repos), items=out)
    return out


def _read(url: str, headers: Dict[str, str], timeout: float) -> str:
    check_public(url)
    with _opener.open(urllib.request.Request(url, headers=headers), timeout=timeout) as r:
        return r.read(400_000).decode("utf-8", errors="ignore")


def page_text(url: str, cfg: ExplorerConfig = DEFAULT, timeout: float = 8.0) -> str:
    """Readable text behind an item's link, read only: a GitHub repo's README, otherwise the page without markup.
    A link to a folder or file in a repo reads that folder's README (or SKILL.md) or that file first.
    Video links are skipped (no transcript here). Returns "" when nothing can be read."""
    m = re.match(r"https?://github\.com/([^/\s]+)/([^/\s#?]+)(?:/(tree|blob)/([^/\s#?]+)/([^\s#?]+))?", url or "")
    if m:
        owner, name = m.group(1), m.group(2).removesuffix(".git")
        ua = {"User-Agent": "aether-explorer"}
        attempts = []
        if m.group(3) == "blob":
            attempts.append((f"https://raw.githubusercontent.com/{owner}/{name}/{m.group(4)}/{m.group(5)}", ua))
        elif m.group(3) == "tree":
            folder = m.group(5).rstrip("/")
            attempts += [(f"https://raw.githubusercontent.com/{owner}/{name}/{m.group(4)}/{folder}/{f}", ua)
                         for f in ("README.md", "SKILL.md")]
        # raw.githubusercontent.com has no API rate limit; the API finds READMEs with other names.
        attempts += [(f"https://raw.githubusercontent.com/{owner}/{name}/HEAD/{f}", ua)
                     for f in ("README.md", "readme.md", "README.rst", "README")]
        attempts.append((f"https://api.github.com/repos/{owner}/{name}/readme", _github_headers("application/vnd.github.raw")))
    elif re.match(r"https?://", url or "") and not re.search(r"youtube\.com|youtu\.be", url):
        attempts = [(url, {"User-Agent": "Mozilla/5.0 (aether-explorer)"})]
    else:
        return ""
    raw = ""
    for u, headers in attempts:
        try:
            raw = _read(u, headers, timeout)
            break
        except Exception:
            continue
    if not raw:
        return ""
    # Pages and READMEs alike: markup (banners, badges, scripts) is noise.
    raw = re.sub(r"(?is)<(script|style|nav|footer|header)\b.*?</\1>", " ", raw)
    raw = re.sub(r"(?s)<[^>]+>", " ", raw)
    return re.sub(r"\s+", " ", raw).strip()[:cfg.fetch_chars]


def _inspirations_from_rows(rows, cfg: ExplorerConfig) -> List[Item]:
    out = []
    for title, url, thought, vibe, where, targets_json, status, updated in rows:
        if not title or str(status or "").upper() in ("PARKED", "INTEGRATED"):
            continue
        try:
            targets = json.loads(targets_json or "[]")
        except ValueError:
            targets = []
        parts = [p for p in (thought, vibe, where) if p]
        if targets:
            parts.append("Targets: " + ", ".join(str(t) for t in targets))
        out.append(_item("SparkVault", "inspiration", title, " | ".join(parts), url or "", _epoch(updated), cfg))
    return out


def inspiration_items(cfg: ExplorerConfig = DEFAULT) -> List[Item]:
    if not getattr(cfg, "sparkvault_db", "") or not Path(cfg.sparkvault_db).exists():
        return []
    with sqlite3.connect(cfg.sparkvault_db) as c:
        rows = c.execute(
            "SELECT title, url, user_thought, experience_vibe, where_to_use, "
            "target_projects_json, status, updated_at FROM sparks ORDER BY updated_at DESC LIMIT ?",
            (cfg.per_source_limit,),
        ).fetchall()
    return _inspirations_from_rows(rows, cfg)


_YOUTUBE_ID = re.compile(r"(?:youtube\.com/(?:watch\?(?:[^#\s]*&)?v=|shorts/)|youtu\.be/)([\w-]{11})")
_GITHUB_LINK = re.compile(r"https?://github\.com/[\w.-]+/[\w.-]+(?:/(?:tree|blob)/[^\s)\]\"'<>]+)?")


def _for_aether(targets_json: Any) -> bool:
    try:
        targets = json.loads(targets_json or "[]")
    except ValueError:
        return False
    return isinstance(targets, list) and any(str(t).strip().lower() == "aether" for t in targets)


def video_notes(url: str, cfg: ExplorerConfig = DEFAULT) -> tuple:
    """What YTDigest keeps of a YouTube video (its description and latest summary) and the GitHub links in them:
    a video's page cannot be read here, and the project it shows is usually linked in its description.
    Returns (text, links); ("", []) when the link is not a video YTDigest has."""
    m = _YOUTUBE_ID.search(url or "")
    if not m or not Path(cfg.ytdigest_db).exists():
        return "", []
    with sqlite3.connect(f"file:{cfg.ytdigest_db}?mode=ro", uri=True) as c:
        v = c.execute("SELECT id, title, author, description FROM videos WHERE video_id = ?", (m.group(1),)).fetchone()
        if not v:
            return "", []
        s = c.execute("SELECT summary_text FROM video_summaries WHERE video_id = ? ORDER BY id DESC LIMIT 1",
                      (v[0],)).fetchone()
    desc, summary = (v[3] or "").strip(), (s[0] if s else "") or ""
    links = list(dict.fromkeys(l.rstrip(".,;:") for l in _GITHUB_LINK.findall(desc + "\n" + summary)))[:3]
    text = (f'Video "{v[1] or ""}" by {v[2] or "unknown"}. Description: ' + (re.sub(r"\s+", " ", desc) or "(none)")
            + (" Summary: " + re.sub(r"\s+", " ", summary) if summary else " (YTDigest has no summary of it.)"))
    return text[:cfg.fetch_chars], links


def sparks_for_me(cfg: ExplorerConfig = DEFAULT) -> List[Item]:
    """Sparks Master saved in SparkVault for Aether (its target projects include Aether), newest first, from this
    machine's SparkVault. Each carries `links`, what to read for it (its GitHub repository or page; for a video, the
    GitHub links in YTDigest's copy of it), and `notes`, what YTDigest keeps of a video."""
    if not getattr(cfg, "sparkvault_db", "") or not Path(cfg.sparkvault_db).exists():
        return []
    with sqlite3.connect(f"file:{cfg.sparkvault_db}?mode=ro", uri=True) as c:
        rows = c.execute("SELECT title, url, user_thought, experience_vibe, where_to_use, target_projects_json, status, "
                         "updated_at, github_repo FROM sparks ORDER BY updated_at DESC LIMIT ?",
                         (cfg.per_source_limit,)).fetchall()
    out = []
    for row in rows:
        made = _inspirations_from_rows([row[:8]], cfg) if _for_aether(row[5]) else []
        if not made:
            continue
        item, url = made[0], row[1] or ""
        notes, video_links = video_notes(url, cfg)
        own = "" if _YOUTUBE_ID.search(url) else url
        item["links"] = [l for l in dict.fromkeys([_repo_url(row[8]), own] + video_links) if l]
        item["notes"] = notes
        out.append(item)
    return out


SOURCES = [release_items, toolscout_items, news_items, ytdigest_items, inspiration_items]


_LOCAL = {"toolscout": toolscout_items, "news": news_items, "ytdigest": ytdigest_items, "inspirations": inspiration_items}
_FROM_VM = {"toolscout": lambda d, cfg: _tools_from_rows(d["rows"], cfg),
            "news": lambda d, cfg: _news_from_lines(d["lines"], cfg),
            "ytdigest": lambda d, cfg: _videos_from_rows(d["rows"], cfg),
            "inspirations": lambda d, cfg: _inspirations_from_rows(d["rows"], cfg)}


def read(source: str, society=None, cfg: ExplorerConfig = DEFAULT) -> List[Item]:
    """One feed (toolscout, news, ytdigest): from the cloud VM through the Society API when a client is given,
    otherwise from this machine's copy."""
    if society is None:
        return _LOCAL[source](cfg)
    return _FROM_VM[source](society.feed(source, cfg.per_source_limit, cfg.feed_days), cfg)


def vm_sources(society) -> List:
    """The explorer's feeds read from the cloud VM, where the suite collects them, for when Aether runs elsewhere.
    Release notes still come straight from GitHub."""
    def on_vm(source):
        def src(cfg: ExplorerConfig = DEFAULT) -> List[Item]:
            return read(source, society, cfg)
        src.__name__ = f"{source}_on_vm"
        return src
    return [release_items] + [on_vm(s) for s in ("toolscout", "news", "ytdigest", "inspirations")]


def gather(cfg: ExplorerConfig = DEFAULT, sources=None, now: Optional[float] = None) -> List[Item]:
    """Everything recent enough to count as news; undated items are kept."""
    now = now or time.time()
    items: List[Item] = []
    for src in sources or SOURCES:
        try:
            items.extend(src(cfg))
        except Exception as e:
            print(f"[explorer] feed {getattr(src, '__name__', src)} skipped: {e}", flush=True)
    cutoff = now - cfg.feed_days * 86400
    return [i for i in items if i["title"] and (i["published_at"] is None or i["published_at"] >= cutoff)]
