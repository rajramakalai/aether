#!/usr/bin/env python3
"""
Aether Telegram Autonomous Daemon
Elevates Aether as Master's Primary Contact and Sovereign Executive over Telegram.
"""
import os
import sys
import time
import sqlite3
import datetime
import requests
import certifi
from typing import Optional, List, Dict, Any
from pathlib import Path

# Add project root to sys.path
AETHER_DIR = Path(__file__).resolve().parent.parent
WORKSPACE_DIR = AETHER_DIR.parent
if str(AETHER_DIR) not in sys.path:
    sys.path.insert(0, str(AETHER_DIR))
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from config import (
    BASE_DIR,
    DATA_DIR
)
from core.s1_reflex import System1Reflex
from core.s2_atlas import System2Atlas
from core.prosody_modulator import ProsodyModulator
from tools.suite_bridge import SuiteBridge

# Primary Contact Bot Token: @your_aether_bot (now serving as Aether Sovereign Desk)
TELEGRAM_BOT_TOKEN = os.getenv("AETHER_TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

DB_PATH = DATA_DIR / "telegram_aether_conversations.db"

def init_db():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute('''
        CREATE TABLE IF NOT EXISTS telegram_messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            role TEXT NOT NULL,
            text TEXT NOT NULL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    conn.commit()
    conn.close()

def save_telegram_message(role: str, text: str):
    try:
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute("INSERT INTO telegram_messages (role, text) VALUES (?, ?)", (role, text))
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"[Aether Telegram DB Error]: {e}", flush=True)

def send_telegram(text: str, target_chat_id: Optional[str] = None) -> bool:
    """Dispatches a message to Master over Telegram with markdown formatting and plain fallback."""
    chat_id = target_chat_id or TELEGRAM_CHAT_ID
    if not TELEGRAM_BOT_TOKEN or not chat_id:
        print("[Aether Telegram] Missing Telegram credentials.", flush=True)
        return False

    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"

    # 1. Try Markdown formatting
    try:
        resp = requests.post(
            url,
            json={
                "chat_id": chat_id,
                "text": text,
                "parse_mode": "Markdown",
                "disable_web_page_preview": True
            },
            timeout=10,
            verify=certifi.where()
        )
        if resp.status_code == 200 and resp.json().get("ok"):
            return True
    except Exception as e:
        print(f"[Aether Telegram] Markdown send note ({e}), falling back to plain text...", flush=True)

    # 2. Resilient fallback without parse_mode
    try:
        resp = requests.post(
            url,
            json={
                "chat_id": chat_id,
                "text": text,
                "disable_web_page_preview": True
            },
            timeout=10,
            verify=certifi.where()
        )
        if resp.status_code == 200 and resp.json().get("ok"):
            return True
    except Exception as e:
        print(f"[Aether Telegram] Send error: {e}", flush=True)

    return False


class AetherTelegramController:
    """Orchestrates Aether as Master's primary contact on Telegram."""

    def __init__(self):
        init_db()
        self.s1_reflex = System1Reflex()
        self.suite_bridge = SuiteBridge()
        self.s2_forebrain = System2Atlas(suite_bridge=self.suite_bridge)
        self.prosody = ProsodyModulator()
        self.running = True

    def process_master_message(self, text: str) -> str:
        """Processes an incoming message from Master through Aether's complete cognitive pipeline."""
        clean_text = text.strip()
        cmd = clean_text.lower()

        # Command: Status
        if cmd == "/status":
            at_st = self.suite_bridge.get_agenttrader_telemetry()
            desk = (f"{at_st['status']} (realised today: ₹{at_st['realized_pnl_today']:.2f})" if at_st.get("status") == "ONLINE"
                    else "OFFLINE")
            return (
                "🌟 **Aether Executive Status Matrix**\n\n"
                f"• **Primary Executive**: **Aether** (Active on Port 5014)\n"
                f"• **AgentTrader Desk**: {desk}\n\n"
                "_What directives do you have for the desk, Master?_"
            )

        # Command: AgentTrader
        if cmd in ["/trade", "/pnl", "/portfolio"]:
            at_st = self.suite_bridge.get_agenttrader_telemetry()
            if at_st.get("status") != "ONLINE":
                return "⚡ AgentTrader is offline right now, Master."
            return (
                "⚡ **AgentTrader Telemetry Briefing**\n\n"
                f"• **Desk Status**: `{at_st.get('status')}`\n"
                f"• **Total Equity**: ₹{at_st['total_equity']:,.2f}\n"
                f"• **Available Cash**: ₹{at_st['cash']:,.2f}\n"
                f"• **Open Positions**: `{at_st['open_positions']}` active trades\n"
                f"• **Today**: realised ₹{at_st['realized_pnl_today']:.2f}, unrealised ₹{at_st['unrealized_pnl']:.2f}\n"
                f"• **Active Symbols**: {', '.join(at_st.get('open_symbols', [])) or 'None'}"
            )

        # Command: NewsMemory
        if cmd in ["/news", "/briefing"]:
            news = self.suite_bridge.get_news_briefing()
            headlines = "\n".join([f"• *{h.get('title')}* ({h.get('source')})" for h in news.get("headlines", [])[:4]])
            return (
                "📰 **NewsMemory Living Intelligence Dossier**\n\n"
                f"{headlines}\n\n"
                "_Mined from our continuous tech feeds and Living Memory OKF synthesis, Master._"
            )

        # Full Cognitive Turn: System 1 Somatic Reflex + System 2 Forebrain
        s1_eval = self.s1_reflex.evaluate(clean_text, is_owner=True)
        s2_result = self.s2_forebrain.deliberate(
            transcript=clean_text,
            s1_eval=s1_eval,
            is_owner=True
        )

        answer = s2_result.get("answer", "")
        tool_badge = s2_result.get("tool_badge", "")
        prefix = f"_{tool_badge}_\n\n" if tool_badge else ""
        return f"{prefix}{answer}"

    def start_polling(self):
        """Long polling Telegram updates loop."""
        print(f"🌟 [Aether Telegram Controller Initialized] Connecting to Master on Chat ID: {TELEGRAM_CHAT_ID}...", flush=True)

        # Send awakening greeting
        awakening_msg = (
            "🌟 **Aether Online — Sovereign Executive Initialized**\n\n"
            "Master, I have assumed primary executive communication on Telegram.\n"
            "_I am right here with you, Master. What is on your mind?_"
        )
        send_telegram(awakening_msg)
        save_telegram_message("assistant", awakening_msg)

        offset = None
        while self.running:
            try:
                params = {"timeout": 20}
                if offset:
                    params["offset"] = offset
                url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/getUpdates"
                resp = requests.get(url, params=params, timeout=30, verify=certifi.where())
                if resp.status_code != 200:
                    time.sleep(2)
                    continue
                data = resp.json()
                if not data.get("ok"):
                    time.sleep(2)
                    continue

                for update in data.get("result", []):
                    offset = update["update_id"] + 1

                    msg = update.get("message")
                    if not msg:
                        continue

                    chat_id = str(msg.get("chat", {}).get("id"))
                    user_text = msg.get("text", "").strip()

                    # Security check: only converse with Master
                    if chat_id != str(TELEGRAM_CHAT_ID):
                        print(f"[Aether Telegram] Ignored message from unauthorized chat: {chat_id}", flush=True)
                        continue

                    if not user_text:
                        continue

                    print(f"\n[Telegram Inbound from Master]: {user_text}", flush=True)
                    save_telegram_message("user", user_text)

                    # Cognitive processing
                    reply = self.process_master_message(user_text)

                    print(f"[Aether -> Master]: {reply[:80]}...", flush=True)
                    send_telegram(reply, target_chat_id=chat_id)
                    save_telegram_message("assistant", reply)

            except Exception as e:
                print(f"[Aether Telegram Poller Error]: {e}", flush=True)
                time.sleep(3)


if __name__ == "__main__":
    controller = AetherTelegramController()
    controller.start_polling()
