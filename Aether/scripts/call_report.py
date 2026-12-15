"""
Daily report of Aether's permanent call log (core/call_log.py, design doc 09). Read-only.

    python scripts/call_report.py              today (UTC)
    python scripts/call_report.py 2026-11-09   one day
    python scripts/call_report.py --days 7     each of the last 7 days

Per provider and per role: calls sent, answered, 429s, other failures, tokens (only what replies reported, with the
number of calls that reported none), median latency, and the last rate-limit headers each provider sent.
"""
import json
import sqlite3
import statistics
import sys
import time
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "call_log.db"


def _table(title, head, rows):
    if not rows:
        return f"{title}\n  (no calls)\n"
    widths = [max(len(str(x)) for x in col) for col in zip(head, *rows)]
    line = lambda r: "  " + "  ".join(str(x).ljust(w) for x, w in zip(r, widths))
    return "\n".join([title, line(head), line(["-" * w for w in widths])] + [line(r) for r in rows]) + "\n"


def _counts(rows):
    ok = sum(r["result"] == "answered" for r in rows)
    limited = sum(r["http_status"] == 429 for r in rows)
    tin = [r["tokens_in"] for r in rows if r["tokens_in"] is not None]
    tout = [r["tokens_out"] for r in rows if r["tokens_out"] is not None]
    lat = [r["latency_ms"] for r in rows if r["latency_ms"] is not None]
    return [len(rows), ok, limited, len(rows) - ok - limited, sum(tin) if tin else "unknown",
            sum(tout) if tout else "unknown", len(rows) - len(tin), round(statistics.median(lat)) if lat else "unknown"]


HEAD = ["calls", "answered", "429", "other fail", "tokens in", "tokens out", "no tokens told", "median ms"]


def report(db_path, day):
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    rows = [dict(r) for r in conn.execute("SELECT * FROM calls WHERE day = ? ORDER BY at", (day,))]
    conn.close()
    out = [f"Aether call log, {day} (UTC): {len(rows)} requests sent\n"]

    def group(key):
        groups = {}
        for r in rows:
            groups.setdefault(key(r), []).append(r)
        return sorted(groups.items(), key=lambda kv: -len(kv[1]))

    by_provider = group(lambda r: r["provider"] + (f" -> {r['upstream']}" if r["upstream"] else ""))
    out.append(_table("By provider (-> where a router says it really went)", ["provider"] + HEAD,
                      [[k] + _counts(v) for k, v in by_provider]))
    out.append(_table("By role", ["role", "pool"] + HEAD, [[k[0], k[1]] + _counts(v) for k, v in
                                                          group(lambda r: (r["role"], r["pool"]))]))
    out.append(_table("By energy pool", ["pool"] + HEAD, [[k] + _counts(v) for k, v in group(lambda r: r["pool"])]))

    last = {}
    for r in rows:
        if r["limits"]:
            limits = {k: v for k, v in json.loads(r["limits"]).items() if not k.startswith("x-omniroute-")}
            if limits:
                last[r["provider"]] = (r["at"], limits)
    out.append("Last rate-limit headers each provider sent")
    if not last:
        out.append("  (none)")
    for prov, (at, limits) in sorted(last.items()):
        out.append(f"  {prov} at {time.strftime('%H:%M:%S', time.gmtime(at))} UTC")
        out += [f"    {k}: {v}" for k, v in sorted(limits.items())]
    silent = sorted({r["provider"] for r in rows} - set(last))
    if silent:
        out.append("  Sent no rate-limit headers today: " + ", ".join(silent))
    return "\n".join(out) + "\n"


def main(argv):
    if not DB_PATH.exists():
        print(f"No call log yet at {DB_PATH}")
        return
    if argv[:1] == ["--days"]:
        n = int(argv[1]) if len(argv) > 1 else 7
        days = [time.strftime("%Y-%m-%d", time.gmtime(time.time() - 86400 * i)) for i in range(n - 1, -1, -1)]
    else:
        days = [argv[0] if argv else time.strftime("%Y-%m-%d", time.gmtime())]
    print("\n".join(report(DB_PATH, d) for d in days))


if __name__ == "__main__":
    main(sys.argv[1:])
