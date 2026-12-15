"""
NeedleToolGate: Tier-1 Speculative Tool & Intent Gate (Cactus Needle 3)
Provides ultra-fast, on-device (CPU), zero-token tool routing with strict grammar constraints.
Features an explicit 'uncertain_escalation' fallback tool to safely escalate ambiguous
or multi-step queries to higher Prefrontal Executive LLMs (Groq GPT-OSS 120B / Gemini).
"""

import os
import time
from typing import Dict, Any, List, Optional, Callable

# Disable anonymous external telemetry to enforce sovereign VM sandbox isolation
os.environ["NEEDLE_TELEMETRY"] = "0"

try:
    import needle
    NEEDLE_AVAILABLE = True
except ImportError:
    NEEDLE_AVAILABLE = False


class NeedleToolGate:
    """
    Tier-1 Tool Calling Arbiter powered by Cactus Needle 3.
    Evaluates raw user or agent queries, routes to defined suite functions,
    and returns structured executions or escalation directives in sub-second CPU time.
    """
    def __init__(self, suite_bridge=None):
        self.suite_bridge = suite_bridge
        self.engine = None
        self._init_engine()

    def _init_engine(self):
        if not NEEDLE_AVAILABLE:
            print("⚠️ [NeedleToolGate] 'needle' library not available, fallback mode enabled.", flush=True)
            return

        # -------------------------------------------------------------
        # Tool Definitions with Google-style Docstrings & Type Hints
        # -------------------------------------------------------------
        @needle.tool
        def query_agenttrader_portfolio() -> dict:
            """Fetches live AgentTrader Indian stock paper trading desk status, capital, P&L, and open positions."""
            if self.suite_bridge and hasattr(self.suite_bridge, "get_agenttrader_telemetry"):
                return self.suite_bridge.get_agenttrader_telemetry()
            return {"success": False, "error": "Not connected."}

        @needle.tool
        def get_ai_news_briefing(max_items: int = 3) -> dict:
            """Retrieves today's AI & technology news synthesis from NewsMemory OKF living dossiers.
            
            Args:
                max_items: Maximum number of briefing items to return (default 3).
            """
            if self.suite_bridge and hasattr(self.suite_bridge, "get_news_briefing"):
                return self.suite_bridge.get_news_briefing(max_items=max_items)
            return {"success": False, "error": "Not connected."}

        @needle.tool
        def search_open_source_tools(query: str = "") -> dict:
            """Scans ToolScout database for curated open-source AI tools, GitHub repositories, and tutorials.
            
            Args:
                query: Search keyword or topic (e.g. 'voice', 'sandbox', 'trading', 'agent').
            """
            if self.suite_bridge and hasattr(self.suite_bridge, "search_toolscout"):
                return self.suite_bridge.search_toolscout(query=query)
            return {"success": False, "error": "Not connected."}

        @needle.tool
        def execute_cloud_sandbox(command: str, provider: str = "fly_sprites") -> dict:
            """Executes an isolated shell or python command inside an ephemeral cloud sandbox.
            
            Args:
                command: The exact bash or python command string to execute.
                provider: Cloud sandbox provider ('fly_sprites', 'e2b', or 'modal').
            """
            if self.suite_bridge and hasattr(self.suite_bridge, "execute_cloud_sandbox"):
                return self.suite_bridge.execute_cloud_sandbox(command, provider=provider)
            return {"success": False, "error": "No cloud sandbox is connected."}

        @needle.tool
        def send_telegram_alert(message: str) -> dict:
            """Sends a real-time Telegram message to Master.
            
            Args:
                message: The message body to deliver.
            """
            try:
                from telegram.aether_telegram_daemon import send_telegram
                sent = send_telegram(message)
            except Exception as e:
                return {"success": False, "error": str(e)}
            return {"success": sent, "status": "DELIVERED" if sent else "NOT_DELIVERED"}

        # -------------------------------------------------------------
        # Designated Escalation & Non-Action Tools (The Escape Hatches)
        # -------------------------------------------------------------
        @needle.tool
        def escalate_to_executive_llm(reason: str, raw_query: str) -> dict:
            """Use this when the query is complex, ambiguous, requires deep philosophical reflection,
            multi-step strategic reasoning, or does not clearly match routine single-action suite tools.
            
            Args:
                reason: Why this query requires higher executive LLM deliberation.
                raw_query: The original user utterance.
            """
            return {"escalate": True, "reason": reason, "raw_query": raw_query}

        @needle.tool
        def conversational_response_only(reason: str) -> dict:
            """Use this when the utterance is purely conversational greeting, banter, empathy,
            or casual chit-chat that requires NO tool execution whatsoever.
            
            Args:
                reason: Explanation of why no operational tool is needed.
            """
            return {"escalate": False, "requires_tool": False, "reason": reason}

        self.tools_list = [
            query_agenttrader_portfolio,
            get_ai_news_briefing,
            search_open_source_tools,
            execute_cloud_sandbox,
            send_telegram_alert,
            escalate_to_executive_llm,
            conversational_response_only
        ]

        try:
            self.engine = needle.Needle(tools=self.tools_list, stateless=True)
            print("🌵 [NeedleToolGate] Cactus Needle 3 Tier-1 Tool Gate initialized successfully (stateless=True).", flush=True)
        except Exception as e:
            print(f"⚠️ [NeedleToolGate] Failed to initialize Needle engine: {e}", flush=True)
            self.engine = None

    def evaluate_and_route(self, query: str, confidence_threshold: float = 0.52) -> Dict[str, Any]:
        """
        Evaluates a query through Cactus Needle 3.
        
        Returns:
            Dict containing:
            - 'routed_action': 'EXECUTE_LOCAL_TOOL', 'ESCALATE_TO_LLM', or 'NO_TOOL_CONVERSATIONAL'
            - 'tool_name': Name of matched tool (if any)
            - 'results': Execution output payload (if executed)
            - 'confidence': Model confidence score in [0.0, 1.0]
            - 'latency_ms': Evaluation latency in ms
            - 'peak_ram_mb': Memory footprint in MB
        """
        if not self.engine or not query.strip():
            return {
                "routed_action": "ESCALATE_TO_LLM",
                "tool_name": None,
                "reason": "Needle engine unavailable or query empty",
                "latency_ms": 0.0,
                "confidence": 0.0
            }

        t0 = time.time()
        try:
            res = self.engine.run(query)
            elapsed_ms = round((time.time() - t0) * 1000, 1)

            confidence = float(res.get("confidence", 0.0))
            reasoning = res.get("reasoning", "")
            results = res.get("results", [])
            ram_mb = res.get("peak_ram_mb", 125.0)

            # Check if execution returned results
            if results:
                first_res = results[0]
                if isinstance(first_res, dict):
                    if "error" in first_res or first_res.get("error"):
                        return {
                            "routed_action": "ESCALATE_TO_LLM",
                            "tool_name": None,
                            "reason": f"Ungrounded tool argument: {first_res.get('error')} — escalating to Prefrontal Executive LLM",
                            "confidence": confidence,
                            "latency_ms": elapsed_ms,
                            "peak_ram_mb": ram_mb
                        }
                    elif first_res.get("escalate") is True:
                        return {
                            "routed_action": "ESCALATE_TO_LLM",
                            "tool_name": "escalate_to_executive_llm",
                            "reason": first_res.get("reason", reasoning),
                            "confidence": confidence,
                            "latency_ms": elapsed_ms,
                            "peak_ram_mb": ram_mb
                        }
                    elif first_res.get("requires_tool") is False:
                        return {
                            "routed_action": "NO_TOOL_CONVERSATIONAL",
                            "tool_name": "conversational_response_only",
                            "reason": first_res.get("reason", reasoning),
                            "confidence": confidence,
                            "latency_ms": elapsed_ms,
                            "peak_ram_mb": ram_mb
                        }

                if confidence >= confidence_threshold:
                    # Valid tool executed successfully by Needle
                    return {
                        "routed_action": "EXECUTE_LOCAL_TOOL",
                        "tool_name": "local_needle_tool",
                        "results": results,
                        "confidence": confidence,
                        "reasoning": reasoning,
                        "latency_ms": elapsed_ms,
                        "peak_ram_mb": ram_mb
                    }

            # If no tool matched or confidence is below threshold, escalate
            if confidence < confidence_threshold or not results:
                return {
                    "routed_action": "ESCALATE_TO_LLM",
                    "tool_name": None,
                    "reason": f"Low confidence ({confidence:.2f} < {confidence_threshold:.2f}) or ambiguous match: {reasoning}",
                    "confidence": confidence,
                    "latency_ms": elapsed_ms,
                    "peak_ram_mb": ram_mb
                }

            return {
                "routed_action": "NO_TOOL_CONVERSATIONAL",
                "tool_name": None,
                "reason": reasoning,
                "confidence": confidence,
                "latency_ms": elapsed_ms,
                "peak_ram_mb": ram_mb
            }

        except Exception as e:
            elapsed_ms = round((time.time() - t0) * 1000, 1)
            print(f"⚠️ [NeedleToolGate Error]: {e}", flush=True)
            return {
                "routed_action": "ESCALATE_TO_LLM",
                "tool_name": None,
                "reason": f"Execution error: {str(e)}",
                "confidence": 0.0,
                "latency_ms": elapsed_ms
            }


# Singleton accessor
_tool_gate_instance = None

def get_needle_tool_gate(suite_bridge=None) -> NeedleToolGate:
    global _tool_gate_instance
    if _tool_gate_instance is None:
        _tool_gate_instance = NeedleToolGate(suite_bridge=suite_bridge)
    return _tool_gate_instance
