#!/usr/bin/env python3
"""
Modal Labs Real-Time Usage & Cost Telemetry Monitor
Tracks:
- Millisecond execution duration per decision call
- Exact micro-dollar cost calculated from Modal pricing ($0.59/hr for T4 GPU, $0.15/hr for 2-core CPU)
- Real-time rolling hourly spend ($/hr) and 24-hour total ($)
- Remaining balance of the $30.00/month recurring free credit pool
- Automated Safety Circuit Breaker: Automatically trips to local Oracle VM fallback (Port 5015)
  if hourly spend exceeds a strict ceiling (default: $0.08/hr).
"""

import os
import sys
import time
import json
import sqlite3
import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = str(DATA_DIR / "modal_usage.db")

# Modal Hardware Pricing (Standard On-Demand Rates)
# https://modal.com/pricing
RATE_PER_SECOND_T4 = 0.59 / 3600.0       # $0.00016388 / sec
RATE_PER_SECOND_CPU = 0.15 / 3600.0      # $0.00004166 / sec
MONTHLY_FREE_POOL_USD = 30.00
CIRCUIT_BREAKER_HOURLY_MAX = 0.08        # Tripping ceiling: $0.08 / hour ($1.92/day max)

class ModalUsageMonitor:
    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_db(self):
        with self._get_connection() as conn:
            conn.execute("""
            CREATE TABLE IF NOT EXISTS modal_calls (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL NOT NULL,
                time_iso TEXT NOT NULL,
                hour_key TEXT NOT NULL,
                duration_ms REAL NOT NULL,
                gpu_tier TEXT NOT NULL,
                is_cold_start INTEGER DEFAULT 0,
                cost_usd REAL NOT NULL,
                decision_outcome TEXT,
                trace_id TEXT
            );
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_modal_hour ON modal_calls(hour_key);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_modal_time ON modal_calls(timestamp DESC);")
            conn.commit()

    def record_call(
        self,
        duration_ms: float,
        gpu_tier: str = "CPU",
        is_cold_start: bool = False,
        decision_outcome: str = "",
        trace_id: str = ""
    ) -> Dict[str, Any]:
        """Records an individual serverless execution and calculates exact microdollar cost."""
        now = time.time()
        time_iso = datetime.datetime.fromtimestamp(now).strftime("%Y-%m-%d %H:%M:%S IST")
        hour_key = datetime.datetime.fromtimestamp(now).strftime("%Y-%m-%d-%H")

        duration_sec = duration_ms / 1000.0
        # In Modal, container billing is per-millisecond
        if gpu_tier.upper() in ["T4", "GPU"]:
            rate = RATE_PER_SECOND_T4
        else:
            rate = RATE_PER_SECOND_CPU

        cost_usd = duration_sec * rate

        with self._get_connection() as conn:
            conn.execute("""
            INSERT INTO modal_calls (
                timestamp, time_iso, hour_key, duration_ms, gpu_tier, is_cold_start, cost_usd, decision_outcome, trace_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                now, time_iso, hour_key, round(duration_ms, 2), gpu_tier, 1 if is_cold_start else 0,
                round(cost_usd, 7), decision_outcome, trace_id
            ))
            conn.commit()

        # Check circuit breaker
        is_safe, hourly_spend, msg = self.check_circuit_breaker()
        return {
            "duration_ms": round(duration_ms, 1),
            "cost_usd": round(cost_usd, 6),
            "hourly_spend_usd": round(hourly_spend, 4),
            "circuit_breaker_safe": is_safe,
            "message": msg
        }

    def check_circuit_breaker(self, max_hourly_usd: float = CIRCUIT_BREAKER_HOURLY_MAX) -> Tuple[bool, float, str]:
        """
        Calculates rolling spend over the last 60 minutes.
        Trips circuit breaker if current burn rate exceeds safety ceiling.
        """
        one_hour_ago = time.time() - 3600.0
        with self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute("""
            SELECT SUM(cost_usd), COUNT(*) FROM modal_calls WHERE timestamp >= ?
            """, (one_hour_ago,))
            row = cur.fetchone()
            spend = float(row[0] or 0.0)
            calls = int(row[1] or 0)

        if spend >= max_hourly_usd:
            msg = f"🚨 CIRCUIT BREAKER TRIPPED! Spend in last hour: ${spend:.4f} >= ceiling ${max_hourly_usd:.2f} across {calls} calls. Fallback to Local Oracle VM activated."
            return False, spend, msg
        else:
            msg = f"✅ SAFE. Last 1h spend: ${spend:.4f} across {calls} calls (Headroom: ${(max_hourly_usd - spend):.4f})"
            return True, spend, msg

    def get_telemetry_summary(self) -> Dict[str, Any]:
        """Returns comprehensive hourly and daily usage stats."""
        now = time.time()
        one_hour_ago = now - 3600.0
        twenty_four_hours_ago = now - 86400.0
        month_start_timestamp = time.mktime(datetime.datetime.now().replace(day=1, hour=0, minute=0, second=0).timetuple())

        with self._get_connection() as conn:
            cur = conn.cursor()
            # 1. Last 1 hour
            cur.execute("SELECT SUM(cost_usd), COUNT(*), AVG(duration_ms) FROM modal_calls WHERE timestamp >= ?", (one_hour_ago,))
            r_1h = cur.fetchone()
            spend_1h = float(r_1h[0] or 0.0)
            calls_1h = int(r_1h[1] or 0)
            avg_dur_1h = float(r_1h[2] or 0.0)

            # 2. Last 24 hours
            cur.execute("SELECT SUM(cost_usd), COUNT(*), AVG(duration_ms) FROM modal_calls WHERE timestamp >= ?", (twenty_four_hours_ago,))
            r_24h = cur.fetchone()
            spend_24h = float(r_24h[0] or 0.0)
            calls_24h = int(r_24h[1] or 0)
            avg_dur_24h = float(r_24h[2] or 0.0)

            # 3. Month to date
            cur.execute("SELECT SUM(cost_usd), COUNT(*) FROM modal_calls WHERE timestamp >= ?", (month_start_timestamp,))
            r_mtd = cur.fetchone()
            spend_mtd = float(r_mtd[0] or 0.0)
            calls_mtd = int(r_mtd[1] or 0)

            # 4. Hourly breakdown for the last 6 hours
            cur.execute("""
            SELECT hour_key, COUNT(*), SUM(cost_usd), AVG(duration_ms)
            FROM modal_calls
            GROUP BY hour_key
            ORDER BY timestamp DESC
            LIMIT 6
            """)
            hourly_rows = [
                {"hour": r[0], "calls": r[1], "cost_usd": round(r[2], 5), "avg_ms": round(r[3], 1)}
                for r in cur.fetchall()
            ]

        rem_pool = max(0.0, MONTHLY_FREE_POOL_USD - spend_mtd)
        is_safe, current_burn, cb_msg = self.check_circuit_breaker()

        return {
            "last_1_hour": {
                "spend_usd": round(spend_1h, 5),
                "calls": calls_1h,
                "avg_latency_ms": round(avg_dur_1h, 1),
                "projected_daily_spend": round(spend_1h * 24, 4)
            },
            "last_24_hours": {
                "spend_usd": round(spend_24h, 4),
                "calls": calls_24h,
                "avg_latency_ms": round(avg_dur_24h, 1)
            },
            "month_to_date": {
                "spend_usd": round(spend_mtd, 4),
                "calls": calls_mtd,
                "initial_free_pool_usd": MONTHLY_FREE_POOL_USD,
                "remaining_free_pool_usd": round(rem_pool, 4),
                "pct_free_pool_used": round((spend_mtd / MONTHLY_FREE_POOL_USD) * 100, 2)
            },
            "circuit_breaker": {
                "status": "PASS" if is_safe else "TRIPPED",
                "hourly_ceiling_usd": CIRCUIT_BREAKER_HOURLY_MAX,
                "current_burn_rate_usd": round(current_burn, 5),
                "message": cb_msg
            },
            "recent_hours": hourly_rows
        }

_monitor_instance = None

def get_modal_usage_monitor() -> ModalUsageMonitor:
    global _monitor_instance
    if _monitor_instance is None:
        _monitor_instance = ModalUsageMonitor()
    return _monitor_instance
