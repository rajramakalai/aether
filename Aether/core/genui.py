"""
Generative UI in her replies: whenever an answer carries content, she shows it on Master's screen as a visual beside
what she says, drawn with OpenUI's own chat components (@openuidev/react-ui, MIT): a card with a header, steps,
callouts, tags, tables, bar/line/area/pie/radar charts, tabs, foldable sections and follow-up suggestions.

She writes it in OpenUI Lang inside ```openui fences after her spoken words. static/js/openui/schema.json (written by
scripts/openui/make_schema.py from OpenUI's published spec of that library) is read here for the prompt menu and the
checks; her page draws the block with OpenUI's browser bundle of the same library, so what passes here is what the
page can draw.

The block is checked before it leaves the server:
- it must parse, start from a Card, and give every part its required arguments of the right kind, or it is thrown
  away with the reason. Pictures, forms, buttons and bindings are not on her screen (make_schema.py says why), and
  no text on it may pull in a picture from elsewhere;
- every number in a table or chart must be one she was given this turn (what she looked up, remembers or was told),
  allowing for rounding. A figure from nowhere is a made-up figure, and she never shows one: such a table or chart
  is left out (and the page says so), and the rest of the screen is shown.
What reaches the page is the checked block written out again, so nothing unchecked rides along with it.
The block is never spoken: it is taken out of the answer, and her words answer Master on their own.
"""
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCHEMA_PATH = Path(__file__).resolve().parent.parent / "static" / "js" / "openui" / "schema.json"
MAX_BLOCK = 6000                                 # characters; a block longer than a screen is not a glance

FENCE = re.compile(r"```[ \t]*openui[^\n]*\n(.*?)(?:```|\Z)", re.S | re.I)
# Markdown or HTML that would make the browser fetch a picture (or a frame) from another site.
_FETCHES = re.compile(r"!\[[^\]]*\]\s*[(\[]|<\s*(?:img|picture|source|video|audio|iframe|embed|object|link|script)\b",
                      re.I)

# OpenUI's own wording for these points at $variables, data.x or $bindings, which her screen does not read.
DESCRIPTIONS = {
    "PieChart": "Circular slices for the shares of a whole; labels and values are two lists of the same length",
    "RadialChart": "Radial bars for the shares of a whole; labels and values are two lists of the same length",
    "SingleStackedBarChart": "One horizontal bar split into shares; labels and values are two lists of the same length",
    "Callout": "Callout banner: the one thing to remember, or a warning",
    "ListItem": "Item in a ListBlock: a title with an optional subtitle",
    "ListBlock": "A numbered list of items",
}

# ---- the components ------------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _schema() -> Dict[str, Any]:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def components() -> Dict[str, Dict[str, Any]]:
    """Each component's arguments in order, which are required, and the schema of each."""
    out = {}
    for name, d in _schema()["$defs"].items():
        out[name] = {"args": list(d["properties"]), "required": set(d.get("required", [])),
                     "props": d["properties"], "description": DESCRIPTIONS.get(name, d.get("description", ""))}
    return out


def root_type() -> str:
    return _schema()["root"]


@lru_cache(maxsize=1)
def checked() -> Tuple[str, ...]:
    """The parts that carry figures, whose numbers must come from this turn: OpenUI's tables and charts."""
    return tuple(n for g in _schema()["groups"] if g["name"].startswith(("Tables", "Charts")) for n in g["components"])


def _ref_name(s: Dict[str, Any]) -> Optional[str]:
    ref = s.get("$ref", "")
    return ref.rsplit("/", 1)[-1] if ref.startswith("#/$defs/") else None


def _refs(s: Any) -> List[str]:
    """Every part a schema refers to."""
    if isinstance(s, dict):
        return ([_ref_name(s)] if _ref_name(s) else []) + [r for v in s.values() for r in _refs(v)]
    if isinstance(s, list):
        return [r for v in s for r in _refs(v)]
    return []


@lru_cache(maxsize=1)
def _reachable() -> Tuple[str, ...]:
    """The parts that can stand somewhere under the root (OpenUI's spec also lists a few that cannot, here)."""
    seen, todo = [], [root_type()]
    while todo:
        name = todo.pop()
        if name not in seen and name in components():
            seen.append(name)
            todo += _refs(components()[name]["props"])
    return tuple(seen)


def _type(s: Dict[str, Any]) -> str:
    """An argument's schema, written the way OpenUI's own prompts write it."""
    if _ref_name(s):
        return _ref_name(s)
    if "anyOf" in s:
        return "(" + " | ".join(_ref_name(a) or "?" for a in s["anyOf"]) + ")"
    if "enum" in s:
        return " | ".join(json.dumps(e) for e in s["enum"])
    if s.get("type") == "array":
        return _type(s.get("items", {})) + "[]"
    return s.get("type") or "any"


def _signature(name: str) -> str:
    """Name(arg: type, ...): an argument she does not use is written null where a later one is used, and left off
    the end."""
    c = components()[name]
    shown = []
    for a in c["args"]:
        s = c["props"][a]
        shown.append("null" if "not" in s else f"{a}{'' if a in c['required'] else '?'}: {_type(s)}")
    while shown and shown[-1] == "null":
        shown.pop()
    return f"{name}(" + ", ".join(shown) + ")"


def _line(name: str) -> str:
    return f"{_signature(name)} — {components()[name]['description']}"


def menu() -> str:
    """The prompt block that offers her the screen: what she may draw and the rules it is checked against."""
    root = root_type()
    groups = []
    for g in _schema()["groups"]:
        names = [n for n in g["components"] if n in _reachable()]
        if names:
            groups.append(f"### {g['name']}\n" + "\n".join(_line(n) for n in names)
                          + "".join("\n" + n for n in g["notes"]))
    return (
        "<screen note='Master also sees your replies on his screen. When a picture would really help (he asks how "
        "something works, what to do step by step, to compare options, for a plan, or for figures), you may add ONE "
        "block in OpenUI Lang after your spoken words, between ```openui and ``` lines; it is never read aloud. Your "
        "spoken words come first and must answer him fully on their own, as if there were no screen: the block shows "
        "the same answer at a glance and never carries something you did not say. No block for conversation: a "
        "greeting, how you are, your day, your opinions or feelings, a quick fact, or a question back to him.\n"
        "Make it a picture of the idea, not a page of text: a CardHeader with a title, then the parts that fit: Steps "
        "for what to do or how something unfolds, a ListBlock for key points, a Table or Tabs to compare, a "
        "SectionBlock to split a bigger subject, a Callout for the one thing to remember or a warning, a TagBlock for "
        "keywords, short TextContent where words are needed, and a FollowUpBlock of two or three things he might ask "
        "next. Tables and charts carry figures, and every number in them must be in tool_telemetry, in what comes to "
        "mind here, or in what Master said: a table or chart with any other number is left out, so never make "
        "figures up. Put nothing on the screen you would not say, and no pictures.'>\n"
        f"Syntax: one statement per line, name = Component(arguments). The first line is root = {root}([...]). "
        "Arguments are positional, in the order shown; ? marks one that may be left off the end; where a signature "
        "shows null, write null there. Text in double quotes, lists in [ ], true or false. Name a part on its own "
        "line and use the name in its parent, or write it inline; every named part must be used. Literal values "
        "only: no $variables, no data.x, no @actions, no Query or Mutation.\n"
        f"{_line(root)}\n" + "\n".join(groups) + "\n"
        "Example:\n```openui\n"
        f"root = {root}([head, idea, how, key, words, next])\n"
        "head = CardHeader(\"Why the sky is blue\", \"Rayleigh scattering\")\n"
        "idea = TextContent(\"Sunlight holds every colour. Air molecules are far smaller than light waves, and they "
        "scatter **short blue waves** far more than long red ones.\")\n"
        "how = Steps([StepsItem(\"Sunlight enters the air\", \"white light, every colour at once\"), "
        "StepsItem(\"Blue scatters every way\", \"short waves bounce off the molecules of the air\"), "
        "StepsItem(\"Blue reaches you from the whole sky\", \"so every direction you look glows blue\")])\n"
        "key = Callout(\"info\", \"Sunsets are red\", \"At dusk the light crosses more air, so the blue is scattered "
        "away before it reaches you.\")\n"
        "words = TagBlock([\"light\", \"scattering\", \"atmosphere\"])\n"
        "next = FollowUpBlock([FollowUpItem(\"Why are clouds white?\"), FollowUpItem(\"Why is the sky on Mars "
        "red?\")])\n"
        "```\n</screen>")


# ---- reading OpenUI Lang -------------------------------------------------------------------------

class Unreadable(ValueError):
    pass


_TOKEN = re.compile(r'[ \t\r]*(?:(?P<str>"(?:[^"\\]|\\.)*")|(?P<num>-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)'
                    r'|(?P<name>[A-Za-z_][\w]*)|(?P<punct>[()\[\],=:{}])|(?P<nl>\n))', re.S)


def _tokens(text: str) -> List[Tuple[str, Any]]:
    """The tokens of a block; a line break inside a string is part of the string, any other one is a token."""
    out, i, text = [], 0, text.rstrip()
    while i < len(text):
        m = _TOKEN.match(text, i)
        if not m:
            raise Unreadable(f"cannot read {text[i:i + 20].strip()!r}")
        kind = m.lastgroup
        word = m.group(kind)
        try:
            out.append((kind, json.loads(word, strict=False) if kind in ("str", "num") else word))
        except ValueError:
            raise Unreadable(f"cannot read the text {word[:30]!r}") from None
        i = m.end()
    return out


class _Expr:
    """name = expression, read into ("call", name, args, named args) / ("list", items) / ("ref", name) / plain
    values. OpenUI Lang's arguments are positional; a model sometimes names them (sections=[...] or columns: [...]),
    which is read too and written back in place."""

    def __init__(self, toks: List[Tuple[str, Any]]):
        self.toks, self.i = toks, 0

    def peek(self) -> Tuple[str, Any]:
        return self.toks[self.i] if self.i < len(self.toks) else ("end", None)

    def take(self, kind: str, value: Any = None) -> Any:
        k, v = self.peek()
        if k != kind or (value is not None and v != value):
            raise Unreadable(f"expected {value or kind}, found {v if v is not None else 'the end of the line'}")
        self.i += 1
        return v

    def items(self, close: str, named: Optional[Dict[str, Any]] = None) -> List[Any]:
        out = []
        while self.peek() != ("punct", close):
            if named is not None and self.peek()[0] == "name" and self.toks[self.i + 1:self.i + 2] in (
                    [("punct", "=")], [("punct", ":")]):
                key = self.take("name")
                self.i += 1
                named[key] = self.value()
            elif named:
                raise Unreadable(f"an argument without a name after {', '.join(named)}")
            else:
                out.append(self.value())
            if self.peek() == ("punct", ","):
                self.i += 1
            elif self.peek() != ("punct", close):
                raise Unreadable(f"expected , or {close}")
        self.i += 1
        return out

    def value(self) -> Any:
        k, v = self.peek()
        if k in ("str", "num"):
            self.i += 1
            return v
        if k == "punct" and v == "[":
            self.i += 1
            return ("list", self.items("]"))
        if k == "name":
            self.i += 1
            if v in ("true", "false", "null"):
                return {"true": True, "false": False, "null": None}[v]
            if self.peek() == ("punct", "("):
                self.i += 1
                named: Dict[str, Any] = {}
                return ("call", v, self.items(")", named), named)
            return ("ref", v)
        raise Unreadable(f"unexpected {v!r}")


def parse(text: str) -> Tuple[str, Dict[str, Any]]:
    """The statements of a block, by name. A statement may run over several lines while a bracket is open.
    Raises Unreadable."""
    statements: Dict[str, Any] = {}
    pending: List[Tuple[str, Any]] = []
    depth = 0
    for kind, v in _tokens(text) + [("nl", "\n")]:
        if kind != "nl":
            pending.append((kind, v))
            if kind == "punct":
                depth += (v in "([{") - (v in ")]}")
            continue
        if depth > 0 or not pending:
            continue
        e = _Expr(pending)
        name = e.take("name")
        e.take("punct", "=")
        statements[name] = e.value()
        if e.peek()[0] != "end":
            raise Unreadable(f"more than one expression in the statement of {name}")
        pending, depth = [], 0
    if pending:
        raise Unreadable("the last statement never closes its brackets")
    if "root" not in statements:
        raise Unreadable(f"no root = {root_type()}(...) line")
    return "root", statements


# ---- checking it ---------------------------------------------------------------------------------

def _resolve(v: Any, statements: Dict[str, Any], seen: Tuple[str, ...] = ()) -> Any:
    if isinstance(v, tuple) and v[0] == "ref":
        if v[1] in seen:
            raise Unreadable(f"{v[1]} refers back to itself")
        if v[1] not in statements:
            raise Unreadable(f"{v[1]} is used but never written")
        return _resolve(statements[v[1]], statements, seen + (v[1],))
    if isinstance(v, tuple) and v[0] == "list":
        return [_resolve(x, statements, seen) for x in v[1]]
    if isinstance(v, tuple) and v[0] == "call":
        return {"type": v[1], "args": [_resolve(x, statements, seen) for x in v[2]],
                "named": {k: _resolve(x, statements, seen) for k, x in v[3].items()}}
    return v


def _conforms(v: Any, s: Dict[str, Any], where: str) -> None:
    """v against the schema s (the subset schema.json uses). Raises Unreadable with where it went wrong."""
    if "not" in s:
        raise Unreadable(f"{where} is not used on her screen")
    if isinstance(v, str) and _FETCHES.search(v):
        raise Unreadable(f"{where} would load a picture from elsewhere")
    if not s:                                   # any value: a part inside it is still checked as a part
        if isinstance(v, dict):
            _node(v, where)
        elif isinstance(v, list):
            for k, x in enumerate(v):
                _conforms(x, s, f"{where}[{k}]")
        return
    if _ref_name(s):
        if not (isinstance(v, dict) and v.get("type") == _ref_name(s)):
            raise Unreadable(f"{where} should be a {_ref_name(s)}")
        _node(v, where)
        return
    if "anyOf" in s:
        allowed = [_ref_name(a) for a in s["anyOf"]]
        if not (isinstance(v, dict) and v.get("type") in allowed):
            raise Unreadable(f"{where} should be one of {', '.join(a for a in allowed if a)}")
        _node(v, where)
        return
    types = s.get("type")
    types = types if isinstance(types, list) else [types]
    ok = {"string": isinstance(v, str), "array": isinstance(v, list), "boolean": isinstance(v, bool),
          "number": isinstance(v, (int, float)) and not isinstance(v, bool)}
    if not any(ok.get(t) for t in types):
        raise Unreadable(f"{where} should be {' or '.join(str(t) for t in types)}")
    if "enum" in s and v not in s["enum"]:
        raise Unreadable(f"{where} should be one of {', '.join(map(str, s['enum']))}")
    if isinstance(v, list):
        for k, x in enumerate(v):
            _conforms(x, s.get("items", {}), f"{where}[{k}]")


def _node(n: Dict[str, Any], where: str) -> None:
    c = components().get(n["type"])
    if c is None:
        raise Unreadable(f"there is no {n['type']} on her screen")
    if len(n["args"]) > len(c["args"]):
        raise Unreadable(f"{n['type']} takes at most {len(c['args'])} arguments")
    named = dict(zip(c["args"], n["args"]))
    for a, v in n.get("named", {}).items():
        if a not in c["args"]:
            raise Unreadable(f"{n['type']} has no argument {a}")
        if a in named:
            raise Unreadable(f"{n['type']}.{a} is given twice")
        named[a] = v
    for a in c["required"]:
        if named.get(a) is None:
            raise Unreadable(f"{n['type']} in {where} has no {a}")
    for a, v in named.items():
        if v is not None:
            _conforms(v, c["props"][a], f"{n['type']}.{a}")
    n["props"] = named


_NUMBER = re.compile(r"(?<![\w.])([-−]?)(\d[\d,]*(?:\.\d+)?)(?:\s*(%|k\b|K\b|M\b|B\b|bn\b|million\b|billion\b|thousand\b))?")
_SCALE = {"k": 1e3, "K": 1e3, "thousand": 1e3, "M": 1e6, "million": 1e6, "B": 1e9, "bn": 1e9, "billion": 1e9}


_GROUPED = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d{1,2}(?:,\d{2})*,\d{3}(?:\.\d+)?")   # 1,234,567 or 12,34,567


def numbers_in(text: str) -> List[Tuple[float, float, str]]:
    """(value, half a unit of how precisely it is written, as written) for every number in text.

    "1,234" is one number; "1,2,3" is three.
    """
    out = []
    for m in _NUMBER.finditer(text or ""):
        digits = m.group(2).rstrip(",")
        parts = [digits.replace(",", "")] if _GROUPED.fullmatch(digits) else [p for p in digits.split(",") if p]
        scale = _SCALE.get(m.group(3) or "", 1.0)
        for k, plain in enumerate(parts):
            last = k == len(parts) - 1
            decimals = len(plain.split(".")[1]) if "." in plain else 0
            value = float(plain) * (scale if last else 1.0) * (-1 if m.group(1) and k == 0 else 1)
            out.append((value, 0.5 * 10 ** -decimals * (scale if last else 1.0),
                        m.group(0).strip() if len(parts) == 1 else plain))
    return out


def _precision(v: float) -> float:
    """Half a unit of the last decimal a number written as v shows."""
    shown = repr(float(v))
    if "e" in shown or "E" in shown:
        return abs(v) * 1e-6
    decimals = len(shown.split(".")[1].rstrip("0")) if "." in shown else 0
    return 0.5 * 10 ** -decimals


def _known(value: float, slack: float, given: List[float], signed: bool) -> bool:
    for s in given:
        for g in (s, s * 100):                     # 0.12 given, "12%" written
            a, b = (value, g) if signed else (abs(value), abs(g))
            if abs(a - b) <= slack + 1e-9 * max(1.0, abs(b)):
                return True
    return False


def _strings_and_numbers(v: Any, out: List[Tuple[Any, bool]]) -> None:
    if isinstance(v, dict):
        for x in v.get("props", {}).values():
            _strings_and_numbers(x, out)
    elif isinstance(v, list):
        for x in v:
            _strings_and_numbers(x, out)
    elif isinstance(v, (int, float)) and not isinstance(v, bool):
        out.append((v, True))
    elif isinstance(v, str):
        out.append((v, False))


def unsourced(part: Dict[str, Any], sources: str) -> List[str]:
    """Numbers in a table or chart that were not given to her this turn."""
    given = [v for v, _, _ in numbers_in(sources)]
    found: List[Tuple[Any, bool]] = []
    _strings_and_numbers(part, found)
    missing = []
    for v, typed in found:
        if typed:
            if not _known(float(v), _precision(v), given, signed=True):
                missing.append(f"{v:g}")
        else:
            for value, slack, written in numbers_in(v):
                if not _known(value, slack, given, signed=False):
                    missing.append(written)
    return missing


def _prune(v: Any, sources: str, left: List[Tuple[str, List[str]]]) -> Any:
    """v without the tables and charts whose numbers she was not given (each noted in left); None when nothing of v
    is left: a part whose list of contents emptied (a tab with only such a chart in it) goes with them."""
    if isinstance(v, dict):
        if v["type"] in checked():
            gaps = list(dict.fromkeys(unsourced(v, sources)))
            if gaps:
                left.append((v["type"], gaps))
                return None
            return v
        for a, x in v["props"].items():
            if isinstance(x, (dict, list)):
                kept = _prune(x, sources, left)
                if kept is None:
                    return None
                v["props"][a] = kept
        return v
    if isinstance(v, list):
        kept = [k for k in (_prune(x, sources, left) for x in v) if k is not None]
        return kept if kept or not v else None
    return v


@lru_cache(maxsize=1)
def _unspeakable() -> "re.Pattern[str]":
    """A line of OpenUI Lang outside the fence (a model sometimes repeats a part after it): never spoken."""
    names = "|".join(sorted(components(), key=len, reverse=True))
    return re.compile(rf"^[ \t]*(?:[A-Za-z_]\w*[ \t]*=[ \t]*)?(?:{names})\(.*\)[ \t]*$\n?", re.M)


def take_block(answer: str, sources: str) -> Tuple[str, Optional[str], Optional[str]]:
    """Her answer without the block, the checked block (None if it failed), and what happened to it (None if none).

    sources: everything she was given this turn that a number may come from.
    """
    m = FENCE.search(answer or "")
    if not m:
        return answer, None, None
    spoken = _unspeakable().sub("", answer[:m.start()] + " " + answer[m.end():]).strip()
    spoken = re.sub(r"\n\s*\n\s*\n+", "\n\n", re.sub(r"[ \t]{2,}", " ", spoken))
    block = m.group(1).strip()
    if not m.group(0).endswith("```"):
        return spoken, None, "dropped: the block was cut off before it ended"
    if len(block) > MAX_BLOCK:
        return spoken, None, f"dropped: the block was {len(block)} characters, more than {MAX_BLOCK}"
    try:
        root, statements = parse(block)
        tree = _resolve(("ref", root), statements)
        if not (isinstance(tree, dict) and tree.get("type") == root_type()):
            raise Unreadable(f"root must be a {root_type()}")
        _node(tree, "root")
    except Unreadable as e:
        return spoken, None, f"dropped: {e}"
    left: List[Tuple[str, List[str]]] = []
    kept = _prune(tree, sources, left)
    if kept is None:
        missing = list(dict.fromkeys(g for _, gaps in left for g in gaps))
        verb = "is" if len(missing) == 1 else "are"
        return spoken, None, f"dropped: {', '.join(missing)} {verb} not in what she was given this turn"
    note = "shown"
    if left:
        parts = "; ".join(f"{kind} ({', '.join(gaps)})" for kind, gaps in left)
        note = f"shown without {parts}: not in what she was given this turn"
    return spoken, "root = " + _emit(kept), note


def _emit(v: Any) -> str:
    """A checked part written back as OpenUI Lang, as one inline expression."""
    if isinstance(v, dict):
        args = [v["props"].get(a) for a in components()[v["type"]]["args"]]
        while args and args[-1] is None:
            args.pop()
        return f"{v['type']}(" + ", ".join(_emit(a) for a in args) + ")"
    if isinstance(v, list):
        return "[" + ", ".join(_emit(x) for x in v) + "]"
    return json.dumps(v, ensure_ascii=False)      # strings, numbers, true/false/null are written as in JSON
