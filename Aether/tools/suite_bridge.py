"""
FreeComputingManagement Suite Bridge
Enables Aether to query live suite services (AgentTrader, NewsMemoryOKF, ToolScout, Freebies)
and execute tasks for Master as his personal executive copilot.
"""
import os
import sys
import sqlite3
import json
import time
import requests
from typing import Dict, Any, Optional, List
from pathlib import Path

# Ensure Aether root is on sys.path
AETHER_DIR = Path(__file__).resolve().parent.parent
if str(AETHER_DIR) not in sys.path:
    sys.path.insert(0, str(AETHER_DIR))

from config import (
    AGENTTRADER_API,
    CLOUDAUTH_API,
    BASE_DIR
)

class SuiteBridge:
    def __init__(self):
        self.session = requests.Session()
        self.session.timeout = 2.5  # Sub-3s timeout to maintain voice responsiveness

    def _society(self):
        """The cloud VM, where the suite's services and data live; None when Aether runs there itself."""
        from explorer.society import SocietyClient
        society = SocietyClient.from_env()
        if society:
            society.timeout = 6.0     # a voice reply should not hang on a slow link
        return society

    def get_agenttrader_telemetry(self) -> Dict[str, Any]:
        """The paper trading desk's live portfolio (AgentTrader runs on the VM)."""
        try:
            society = self._society()
            if society:
                data = society.agenttrader_portfolio()
            else:
                data = self.session.get(f"{AGENTTRADER_API}/api/portfolio").json()
        except Exception as e:
            return {"status": "OFFLINE", "error": f"AgentTrader did not answer: {e}"}
        opened = data.get("open_trades") or []
        return {
            "status": "ONLINE",
            "cash": data.get("cash"),
            "total_equity": data.get("total_equity"),
            "invested": data.get("invested_capital"),
            "unrealized_pnl": data.get("unrealized_pnl"),
            "realized_pnl_today": data.get("realized_pnl_today"),
            "open_positions": len(opened),
            "open_symbols": [t.get("symbol") for t in opened],
            "closed_today": len(data.get("today_closed_trades") or []),
        }

    def _feed(self, source: str) -> List[Dict[str, Any]]:
        from explorer import feeds
        return feeds.read(source, self._society())

    def get_news_briefing(self, max_items: int = 3) -> Dict[str, Any]:
        """The latest entries of NewsMemory's dated news timeline."""
        try:
            items = sorted(self._feed("news"), key=lambda i: i["published_at"] or 0, reverse=True)[:max_items]
        except Exception as e:
            return {"status": "OFFLINE", "error": f"NewsMemory could not be read: {e}"}
        return {"status": "OK", "items_count": len(items),
                "headlines": [{"title": i["title"], "date": time.strftime("%Y-%m-%d", time.localtime(i["published_at"]))
                               if i["published_at"] else "", "summary": i["body"][:300], "url": i["url"],
                               "source": "NewsMemory"} for i in items]}

    def search_toolscout(self, query: str = "", limit: int = 3) -> Dict[str, Any]:
        """Tools ToolScout found lately, newest first; with a query, those whose name or description mention it."""
        try:
            tools = self._feed("toolscout")
        except Exception as e:
            return {"status": "OFFLINE", "error": f"ToolScout could not be read: {e}"}
        words = [w for w in query.lower().split() if len(w) > 2]
        if words:
            tools = [t for t in tools if any(w in f"{t['title']} {t['body']}".lower() for w in words)]
        return {"status": "OK", "count": len(tools[:limit]),
                "tools": [{"name": t["title"], "description": t["body"][:300], "url": t["url"]} for t in tools[:limit]]}

    def search_inspirations(self, query: str = "", target_project: str = "", limit: int = 5) -> Dict[str, Any]:
        """Saved build inspirations from SparkVault (including OpenUI and items linked to Aether)."""
        try:
            items = self._feed("inspirations")
        except Exception as e:
            return {"status": "OFFLINE", "error": f"SparkVault could not be read: {e}"}
        if target_project:
            tp = target_project.lower()
            items = [i for i in items if tp in f"{i['title']} {i['body']}".lower()]
        words = [w for w in query.lower().split() if len(w) > 2]
        if words:
            items = [i for i in items if any(w in f"{i['title']} {i['body']}".lower() for w in words)]
        return {"status": "OK", "count": len(items[:limit]),
                "inspirations": [{"title": i["title"], "summary": i["body"][:350], "url": i["url"]} for i in items[:limit]]}

    def get_remote_compute_vault(self) -> Dict[str, Any]:
        """Queries Tool Vault database for Aether's active compute, microVM sandboxes, and GPU pools."""
        try:
            from shared.compute_hub import get_compute_hub
            return get_compute_hub().get_portfolio()
        except Exception:
            db_path = BASE_DIR.parent / "CloudAuth" / "data" / "auth.db"
            tools = []
            if db_path.exists():
                try:
                    conn = sqlite3.connect(str(db_path))
                    conn.row_factory = sqlite3.Row
                    cursor = conn.cursor()
                    cursor.execute("""
                        SELECT slug, name, provider, category, credit_remaining_usd, quota_unit, quota_limit_units, status, notes
                        FROM tool_vault
                        WHERE status = 'ACTIVE'
                        ORDER BY id ASC
                    """)
                    rows = cursor.fetchall()
                    tools = [dict(r) for r in rows]
                    conn.close()
                except Exception:
                    pass

            return {
                "status": "OK",
                "compute_providers_count": len(tools),
                "providers": tools
            }

    def execute_cloud_sandbox(self, code: str, language: str = "python", provider: str = "auto", timeout: float = 30.0) -> Dict[str, Any]:
        """Executes code or bash commands inside an isolated Firecracker microVM cloud sandbox."""
        try:
            from shared.compute_hub import get_compute_hub
            return get_compute_hub().execute_sandbox(code, provider=provider, language=language, timeout=timeout)
        except Exception as e:
            return {"success": False, "error": str(e)}

    def run_remote_command(self, cmd: str, sprite_name: str = "aether-probe-1", timeout: float = 30.0) -> Dict[str, Any]:
        """Runs a bash/system command directly inside Aether's Fly.io Firecracker microVM."""
        try:
            from shared.compute_hub import get_compute_hub
            return get_compute_hub().run_sprite_command(cmd, sprite_name=sprite_name, timeout=timeout)
        except Exception as e:
            return {"success": False, "error": str(e)}
