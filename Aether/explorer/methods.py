"""
The ways Aether can find something out for an open question. She picks one herself for each try
(explorer.Explorer.follow_up), and every try is recorded with whether it answered (ledger `tries`), so what she knows
of each way comes from her own track record.

- search:   a web search (Tavily, key from env TAVILY_API_KEY or the Tool Vault slug "tavily"); the best result's
            page is read too, since a search snippet rarely answers anything;
- own_code: her own code and docs (Aether/), for questions about how she herself works;
- feeds:    what the suite's feeds hold that she has not read yet;
- helper:   a Society worker on the VM (web_fetch, an E2B sandbox), for what has to be run or tried.
Her memories need no way of their own: the related ones are given with every question.
"""
import json
import re
import ssl
import urllib.request
from pathlib import Path
from typing import Dict, List

import certifi

from explorer.config import DEFAULT, ExplorerConfig

_SSL = ssl.create_default_context(cafile=certifi.where())

WAYS = {
    "search": "search the web; give the search query",
    "own_code": "read my own code and docs, for how I myself work (nothing about the outside world is in them); give "
                "exact names (of a function, variable or file) to see every place they appear, or else the words to "
                "look for",
    "feeds": "look through what my feeds hold that I have not read yet; nothing to give",
    "helper": "hand this to my workhorse (my subordinate agent on the VM with its own memory, web search, page "
              "reading, and a persistent cloud sandbox; it can ask me questions while it works); give what I need "
              "found out or tried",
}

# The workhorse starts from an empty cloud sandbox. Without saying so she sent it questions about her own code, and
# read its empty searches as proof that her code does not contain what she was looking for.
HELPER_SCOPE = ("Your workhorse works in an empty cloud sandbox: it has web search, page reading, a shell, and its "
                "own memory of earlier tasks, and it can ask you questions, but it has none of your code, files or "
                "memories, so it cannot look into how you work.")
WAYS["helper"] += " (it starts from an empty sandbox: none of my code, files or memories, so not for how I work)"

# "vendor": libraries copied in (static/vendor). "results": benchmark reports, which swamped plain-word searches
# ("recall" gave four reports about a mountain trip and no code).
_SKIP_DIRS = {"venv", ".venv", "data", "node_modules", "__pycache__", ".git", "models", "logs", "tests", "vendor",
              "results"}
# The browser acts on her decisions (static/js/aether_client.js runs SPEAK, PROPOSE, CLARIFY). Reading only .py and .md
# she never saw it, and concluded that what carries out her decisions was hidden from her.
_SUFFIXES = (".py", ".md", ".js")


class MethodError(RuntimeError):
    pass


def search_key() -> str:
    import sys
    import config  # noqa: F401  (loads Aether/.env)
    from explorer.config import SUITE_DIR
    if str(SUITE_DIR) not in sys.path:     # shared/ lives beside Aether, in the suite
        sys.path.insert(0, str(SUITE_DIR))
    from shared.vault import vault_token
    return vault_token("tavily", "TAVILY_API_KEY")


def web_search(query: str, cfg: ExplorerConfig = DEFAULT, key: str = "", timeout: float = 20.0) -> List[Dict[str, str]]:
    """Top results [{title, url, content}] for a query. Raises MethodError when the search cannot be done."""
    key = key or search_key()
    if not key:
        raise MethodError("no search key (TAVILY_API_KEY or the Tool Vault slug 'tavily')")
    req = urllib.request.Request("https://api.tavily.com/search", method="POST",
                                 data=json.dumps({"query": query, "max_results": cfg.search_results,
                                                  "search_depth": "basic"}).encode("utf-8"),
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=_SSL) as r:
            data = json.loads(r.read().decode("utf-8"))
    except Exception as e:
        raise MethodError(f"search failed: {e}") from e
    return [{"title": x.get("title") or "", "url": x.get("url") or "", "content": x.get("content") or ""}
            for x in data.get("results") or []]


def _own_files(base: Path):
    """Her own code and docs, as (relative path, lines); stale design docs do not describe her."""
    for p in base.rglob("*"):
        if p.suffix not in _SUFFIXES or _SKIP_DIRS & set(p.relative_to(base).parts) or not p.is_file():
            continue
        try:
            lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            continue
        if lines and lines[0].startswith("> **Out of date"):
            continue
        yield str(p.relative_to(base)), lines


# Words of an instruction ("search the repository for ..., then trace where it is used") that say how to look, not what.
_HOW_WORDS = {"search", "find", "look", "locate", "where", "which", "what", "there", "then", "trace", "across", "repository",
              "codebase", "code", "file", "files", "module", "modules", "defined", "used", "uses", "using", "literal",
              "string", "strings", "identifier", "case", "sensitive", "keyword", "keywords", "throughout", "similar",
              "related", "such", "like", "into", "from", "with", "that", "this", "does", "under", "focusing", "e.g"}
_MAX_PLACES = 15


_FILE = re.compile(r"[\w./\\-]*\w\.(?:py|md|js)\b")
_DEF = r"(?:async\s+)?(?:def|class|function)\s+"     # a definition, in Python or JavaScript
_OUTLINE = re.compile(r"^\s*(?:async\s+)?(?:def|class|function)\s|CREATE\s+(?:TABLE|INDEX)|^[A-Z_][A-Z0-9_]*\s*(?::[^=]*)?=(?!=)")


def _names(words: str) -> List[str]:
    """Exact names to look for: anything quoted or in backticks (a phrase like "CREATE TABLE" too, in backticks or
    double quotes), and words that look like code (snake_case, UPPER_CASE, CamelCase). File names are not among them:
    a file she names is opened (_named_files), not searched for where its name is mentioned."""
    quoted = re.findall(r"[`'\"]([A-Za-z_][\w./]*)[`'\"]", words)
    phrases = re.findall(r"[`\"]([A-Za-z_][\w ]{1,58}\w)[`\"]", words)
    codeish = [w for w in re.findall(r"[A-Za-z_][\w.]*\w", words)
               if "_" in w or (w.isupper() and len(w) > 2) or re.search(r"[a-z][A-Z]", w)]
    names = []
    for n in phrases + quoted + codeish:
        if n not in names and n.lower() not in _HOW_WORDS and not n.endswith(_SUFFIXES):
            names.append(n)
    return names[:4]


def _named_files(words: str, base: Path) -> List[str]:
    """Her own files named in the words (mind/memory_tree.py, mind\\memory_tree.py or just memory_tree.py)."""
    named = {m.replace("\\", "/").lstrip("./") for m in _FILE.findall(words)}
    if not named:
        return []
    out = []
    for path, _ in _own_files(base):
        p = path.replace("\\", "/")
        if any(p == n or p.endswith("/" + n) for n in named):
            out.append(path)
    return out[:2]


def _outline(path: str, lines: List[str], chars: int) -> Dict[str, str]:
    """What is in a file: every class, function, table and top-level constant, with its line."""
    items = [f"{i + 1}: {ln.strip()[:140]}" for i, ln in enumerate(lines) if _OUTLINE.search(ln)]
    text = f"{len(lines)} lines. What it holds:\n" + ("\n".join(items) or "(no classes, functions or tables)")
    return {"path": f"{path} (the whole file, outlined)", "text": text[:chars]}


def _places(names: List[str], base: Path, files: int, chars: int, within: List[str] = ()) -> List[Dict[str, str]]:
    """Every place each name appears (so she can see where it is used, and where it is not), then the whole of each
    definition and the passages where a name first appears in a file (only in the files she named, if she did)."""
    # cfg.name and self.name are uses of the name too: only a longer word around it makes it another name
    pats = {n: re.compile(r"(?<!\w)" + re.escape(n) + r"(?!\w)") for n in names}
    # a def or class anywhere, or an assignment at the top of a module (an indented `name=` is usually an argument)
    defs = {n: re.compile(r"^\s*" + _DEF + re.escape(n) + r"\b|^" + re.escape(n) + r"\s*(?::[^=]*)?=(?!=)")
            for n in names}
    found = {n: [] for n in names}          # name -> [(path, line_no, is_definition)]
    texts = {}
    for path, lines in _own_files(base):
        for i, ln in enumerate(lines):
            for n, pat in pats.items():
                if pat.search(ln):
                    found[n].append((path, i, bool(defs[n].search(ln))))
                    texts[path] = lines
    index = []
    for n, hits in found.items():
        hits.sort(key=lambda h: (not h[2], h[0], h[1]))     # where it is defined first
        if not hits:
            index.append(f"`{n}` appears nowhere in my code or docs.")
            continue
        in_files = sorted({p for p, _, _ in hits})
        # every file once before any file twice: listed in path order, `SPEAK` filled the 15 places with benchmarks
        # and the browser code that acts on it was never named
        firsts, seen = [], set()
        for h in hits:
            if h[0] not in seen:
                seen.add(h[0])
                firsts.append(h)
        order = [h for h in hits if h[2]] + [h for h in firsts if not h[2]]
        order += [h for h in hits if h not in order]
        where = ", ".join(f"{p}:{i + 1}" + (" (defined here)" if d else "") for p, i, d in order[:_MAX_PLACES])
        more = f" and {len(hits) - _MAX_PLACES} more" if len(hits) > _MAX_PLACES else ""
        alone = f" It appears only in {in_files[0]}; nothing else in my code mentions it." if len(in_files) == 1 else ""
        index.append(f"`{n}` appears {len(hits)} time(s) in {len(in_files)} file(s): {where}{more}.{alone}")
    out = [{"path": "where these names appear", "text": "\n".join(index)}]
    # definitions first, then the first mention in each other file: files holding more of her names first, then the
    # names in the order she gave them, code before docs
    holds = {}
    for hits in found.values():
        for p in {p for p, _, _ in hits}:
            holds[p] = holds.get(p, 0) + 1
    spots = sorted({(not d, -holds[p], k, not p.endswith(".py"), p, i)
                    for k, hits in enumerate(found.values()) for p, i, d in hits})
    shown = set()
    for not_def, *_, path, i in spots:
        if len(out) > files:
            break
        lines = texts[path]
        if not not_def:                     # a definition: the whole of it, so she sees what it does
            body = _block(lines, i)
            if len(body) > 1:
                shown.add(path)
                out.append({"path": f"{path}:{i + 1}", "text": "\n".join(body)[:chars]})
                continue
        if path in shown or (within and path not in within):
            continue
        shown.add(path)
        start = max(0, i - 5)
        out.append({"path": f"{path}:{start + 1}", "text": "\n".join(lines[start:start + 30])[:chars]})
    return out


def _block(lines: List[str], i: int) -> List[str]:
    """The definition that starts at line i: every line after it indented deeper (blank lines too), to where the
    code steps back out. A one-line assignment is just that line."""
    indent = len(lines[i]) - len(lines[i].lstrip())
    end = i + 1
    while end < len(lines) and (not lines[end].strip() or len(lines[end]) - len(lines[end].lstrip()) > indent):
        end += 1
    while end > i + 1 and not lines[end - 1].strip():
        end -= 1
    return lines[i:end]


def own_code(words: str, root: str, files: int = 4, chars: int = 4000, question: str = "") -> List[Dict[str, str]]:
    """What her own code and docs say about these words: [{path, text}].
    A file she names is opened: she gets its outline (every class, function, table and constant, with its line).
    With exact names in them (quoted, or code-like: snake_case, UPPER_CASE, CamelCase, or a function or class of a file
    she named) she gets every place each name appears, including that it appears nowhere or in one file only, and the
    whole of each definition.
    Otherwise, the passages that mention the most of the words (within the files she named, if she named any)."""
    base = Path(root)
    named = _named_files(words, base)
    opened = []
    for path, lines in _own_files(base):
        if path in named:
            opened.append(_outline(path, lines, max(chars, 4000)))
    names = _names(words)
    # a plain word that is the name of a function or class in a file she named is a name too (recall, decay), and so is
    # a near miss of one there ("similarity" for similarities): without it she got only the file's outline
    defined = sorted({m for path, lines in _own_files(base) if path in named for ln in lines
                      for m in re.findall(r"^\s*" + _DEF + r"(\w+)", ln)})
    near = lambda w: w if w in defined else next(
        (n for n in defined if len(w) >= 5 and len(n) >= 5 and (n.startswith(w[:-1]) or w.startswith(n))), None)
    names += [n for n in dict.fromkeys(near(w) for w in re.findall(r"\w+", words))
              if n and n not in names][:max(0, 4 - len(names))]
    # she named only a file and the question says what in it she is after ("what does mass do in recall", with
    # "mind/memory_tree.py"): 51 such tries in two days gave her an outline and ended as dead ends
    if named and not names:
        names = list(dict.fromkeys(_names(question) + [n for n in map(near, re.findall(r"\w+", question)) if n]))[:4]
    # one plain word on its own ("recall"), or after def or class ("def recall"), is the name she is asking about
    # when something in her code is defined by it
    alone = re.fullmatch(r"\s*(?:(?:def|class|function)\s+)?(\w+)\s*", words)
    if alone and not names and any(re.search(r"^\s*" + _DEF + re.escape(alone.group(1)) + r"\b", ln)
                                   for _, lines in _own_files(base) for ln in lines):
        names = [alone.group(1)]
    if names:
        return opened + _places(names, base, files, chars, within=named)
    terms = {w for w in re.findall(r"[a-z0-9_]+", words.lower()) if len(w) > 3} - _HOW_WORDS
    terms -= {t for n in named for t in re.findall(r"[a-z0-9_]+", n.lower())}     # the file's own name is not a clue
    if not terms:
        return opened
    scored = []
    for path, lines in _own_files(base):
        if named and path not in named:
            continue
        hits = [sum(t in ln.lower() for t in terms) for ln in lines]
        if not any(hits):
            continue
        # the densest window of lines is the passage
        width = 30
        best = max(range(len(lines)), key=lambda i: sum(hits[i:i + width]))
        covered = {t for ln in lines for t in terms if t in ln.lower()}
        scored.append((len(covered), sum(hits[best:best + width]), path,
                       "\n".join(lines[best:best + width])[:chars]))
    scored.sort(key=lambda s: (s[0], s[1]), reverse=True)
    return opened + [{"path": path, "text": text} for _, _, path, text in scored[:files]]
