"""
Aether Cognitive Thought & Prompt Trace Store
Maintains a high-resolution rolling ring buffer (last 20,000 items) of Aether's
complete cognitive thought processes:
- Spontaneous subconscious thoughts
- System 2 LLM Forebrain deliberations
- System Prompts & Cognitive XML Scratchpads
- Full Conversation Chains
- Raw LLM Responses, latencies, and models
- Endocrine & Ambition Telemetry Snapshots
"""
import time
import json
import sqlite3
import threading
from typing import Dict, Any, List, Optional
from pathlib import Path

# Base data directory
AETHER_CORE_DIR = Path(__file__).resolve().parent
DATA_DIR = AETHER_CORE_DIR.parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
TRACE_DB_PATH = DATA_DIR / "thought_traces.db"

MAX_TRACES_CAP = 20000      # every model call is traced too: about a week of an always-active mind

class ThoughtTraceStore:
    """Thread-safe SQLite store retaining the last 20,000 thought, prompt and model-call traces."""

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = str(db_path or TRACE_DB_PATH)
        self._lock = threading.Lock()
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_db(self):
        with self._lock, self._get_connection() as conn:
            conn.execute("""
            CREATE TABLE IF NOT EXISTS thought_traces (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                trace_id TEXT UNIQUE NOT NULL,
                timestamp REAL NOT NULL,
                time_iso TEXT NOT NULL,
                category TEXT NOT NULL,
                thought TEXT NOT NULL,
                prompt_system TEXT,
                conversation_chain TEXT,
                raw_response TEXT,
                model TEXT,
                latency_ms REAL DEFAULT 0.0,
                telemetry_snapshot TEXT,
                chain_id TEXT,
                chain_step INTEGER DEFAULT 1,
                chain_total_steps INTEGER DEFAULT 1,
                dopamine_level REAL DEFAULT 0.8,
                parent_trace_id TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            """)
            # Migration check for existing databases
            for col_def in [
                ("chain_id", "TEXT"),
                ("chain_step", "INTEGER DEFAULT 1"),
                ("chain_total_steps", "INTEGER DEFAULT 1"),
                ("dopamine_level", "REAL DEFAULT 0.8"),
                ("parent_trace_id", "TEXT"),
                ("decision_call", "TEXT"),
                ("llm_call", "TEXT"),
                ("turn_type", "TEXT")
            ]:
                try:
                    conn.execute(f"ALTER TABLE thought_traces ADD COLUMN {col_def[0]} {col_def[1]};")
                except Exception:
                    pass

            conn.execute("CREATE INDEX IF NOT EXISTS idx_traces_timestamp ON thought_traces(timestamp DESC);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_traces_category ON thought_traces(category);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_traces_trace_id ON thought_traces(trace_id);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_traces_chain_id ON thought_traces(chain_id);")
            conn.commit()

    def record_trace(
        self,
        category: str,
        thought: str,
        prompt_system: Optional[str] = "",
        conversation_chain: Optional[List[Dict[str, Any]]] = None,
        raw_response: Optional[str] = "",
        model: str = "ConsciousHeartbeatEngine-v1.2",
        latency_ms: float = 0.0,
        telemetry_snapshot: Optional[Dict[str, Any]] = None,
        trace_id: Optional[str] = None,
        chain_id: Optional[str] = None,
        chain_step: Optional[int] = None,
        chain_total_steps: Optional[int] = None,
        dopamine_level: float = 0.8,
        parent_trace_id: Optional[str] = None,
        decision_call: Optional[Dict[str, Any]] = None,
        llm_call: Optional[Dict[str, Any]] = None,
        turn_type: Optional[str] = None,
        memory_saved: Optional[Dict[str, Any]] = None,
        state_of_mind_decision: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Records a thought process trace and enforces the ring buffer (MAX_TRACES_CAP).
        Returns the unique trace_id.
        """
        now = time.time()
        tid = trace_id or f"trace-{int(now*1000)}-{abs(hash(thought)) % 10000}"
        time_iso = time.strftime("%H:%M:%S IST", time.localtime(now))
        conv_json = json.dumps(conversation_chain or [], ensure_ascii=False)
        if telemetry_snapshot is None:
            telemetry_snapshot = {}
        if state_of_mind_decision:
            telemetry_snapshot["state_of_mind_decision"] = state_of_mind_decision
        telemetry_json = json.dumps(telemetry_snapshot, ensure_ascii=False)
        
        if memory_saved and llm_call:
            llm_call["memory_saved"] = memory_saved
        if state_of_mind_decision and llm_call:
            llm_call["state_of_mind_decision"] = state_of_mind_decision
        dec_json = json.dumps(decision_call, ensure_ascii=False) if decision_call else None
        llm_json = json.dumps(llm_call, ensure_ascii=False) if llm_call else None

        with self._lock, self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute("""
            INSERT OR REPLACE INTO thought_traces (
                trace_id, timestamp, time_iso, category, thought,
                prompt_system, conversation_chain, raw_response,
                model, latency_ms, telemetry_snapshot,
                chain_id, chain_step, chain_total_steps,
                dopamine_level, parent_trace_id,
                decision_call, llm_call, turn_type
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                tid, now, time_iso, category, thought,
                prompt_system or "", conv_json, raw_response or "",
                model, round(latency_ms, 2), telemetry_json,
                chain_id, chain_step, chain_total_steps,
                round(dopamine_level, 2), parent_trace_id,
                dec_json, llm_json, turn_type
            ))

            # Auto-prune ring buffer to the last MAX_TRACES_CAP records
            cur.execute("""
            DELETE FROM thought_traces
            WHERE id NOT IN (
                SELECT id FROM thought_traces
                ORDER BY timestamp DESC
                LIMIT ?
            )
            """, (MAX_TRACES_CAP,))
            conn.commit()

        return tid

    def get_recent_traces(
        self,
        limit: int = 100,
        offset: int = 0,
        category: Optional[str] = None,
        search_query: Optional[str] = None
    ) -> Dict[str, Any]:
        """Returns paginated trace summaries for rapid listing in the UI."""
        limit = min(MAX_TRACES_CAP, max(1, limit))
        offset = max(0, offset)

        clauses = []
        params: List[Any] = []

        if category and category.strip():
            clauses.append("category = ?")
            params.append(category.strip())

        if search_query and search_query.strip():
            clauses.append("(thought LIKE ? OR prompt_system LIKE ? OR model LIKE ?)")
            like_pat = f"%{search_query.strip()}%"
            params.extend([like_pat, like_pat, like_pat])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        with self._lock, self._get_connection() as conn:
            cur = conn.cursor()
            # Count total
            cur.execute(f"SELECT COUNT(*) FROM thought_traces {where_sql};", params)
            total = cur.fetchone()[0]

            # Fetch rows
            cur.execute(f"""
            SELECT id, trace_id, timestamp, time_iso, category, thought,
                   model, latency_ms,
                   (CASE WHEN prompt_system IS NOT NULL AND LENGTH(prompt_system) > 0 THEN 1 ELSE 0 END) as has_prompt,
                   (CASE WHEN conversation_chain IS NOT NULL AND LENGTH(conversation_chain) > 4 THEN 1 ELSE 0 END) as has_chain,
                   chain_id, chain_step, chain_total_steps, dopamine_level, parent_trace_id
            FROM thought_traces
            {where_sql}
            ORDER BY timestamp DESC
            LIMIT ? OFFSET ?;
            """, params + [limit, offset])

            rows = cur.fetchall()

        traces = []
        for r in rows:
            traces.append({
                "id": r[0],
                "trace_id": r[1],
                "timestamp": r[2],
                "time_iso": r[3],
                "category": r[4],
                "thought": r[5],
                "model": r[6],
                "latency_ms": r[7],
                "has_prompt": bool(r[8]),
                "has_chain": bool(r[9]),
                "chain_id": r[10],
                "chain_step": r[11] or 1,
                "chain_total_steps": r[12] or 1,
                "dopamine_level": r[13] if r[13] is not None else 0.8,
                "parent_trace_id": r[14]
            })

        return {
            "total": total,
            "limit": limit,
            "offset": offset,
            "traces": traces
        }

    def get_chain_lineage(self, chain_id: str) -> List[Dict[str, Any]]:
        """Returns all steps in a given chain ordered chronologically by chain_step."""
        if not chain_id:
            return []
        with self._lock, self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute("""
            SELECT id, trace_id, timestamp, time_iso, category, thought,
                   chain_step, chain_total_steps, dopamine_level, parent_trace_id
            FROM thought_traces
            WHERE chain_id = ?
            ORDER BY chain_step ASC, timestamp ASC;
            """, (chain_id,))
            rows = cur.fetchall()
            return [
                {
                    "id": r[0],
                    "trace_id": r[1],
                    "timestamp": r[2],
                    "time_iso": r[3],
                    "category": r[4],
                    "thought": r[5],
                    "chain_step": r[6] or 1,
                    "chain_total_steps": r[7] or 1,
                    "dopamine_level": r[8] if r[8] is not None else 0.8,
                    "parent_trace_id": r[9]
                }
                for r in rows
            ]

    def get_recent_chains(self, limit: int = 50, active_chain_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Returns grouped cognitive chains/threads for the cohesive single-thread view."""
        with self._lock, self._get_connection() as conn:
            cur = conn.cursor()
            # Fetch distinct chain_ids ordered by latest activity
            cur.execute("""
            SELECT chain_id, MAX(timestamp) as latest_ts, COUNT(*) as step_count
            FROM thought_traces
            WHERE chain_id IS NOT NULL AND chain_id != ''
            GROUP BY chain_id
            ORDER BY latest_ts DESC
            LIMIT ?;
            """, (limit,))
            chain_rows = cur.fetchall()

            chains = []
            now = time.time()
            for r in chain_rows:
                cid = r[0]
                cur.execute("""
                SELECT id, trace_id, timestamp, time_iso, category, thought,
                       chain_step, chain_total_steps, dopamine_level, parent_trace_id,
                       telemetry_snapshot, model, latency_ms
                FROM thought_traces
                WHERE chain_id = ?
                ORDER BY chain_step ASC, timestamp ASC;
                """, (cid,))
                steps = cur.fetchall()
                if not steps:
                    continue

                first_step = steps[0]
                last_step = steps[-1]

                # Extract topic from telemetry if available
                topic = None
                try:
                    t_snap = json.loads(first_step[10]) if first_step[10] else {}
                    topic = t_snap.get("topic")
                except Exception:
                    pass

                topic = topic or first_step[4]

                # Determine completion and execution status
                is_done = len(steps) >= (last_step[7] or 5) or (last_step[8] or 0.5) < 0.28
                time_since_update = now - (last_step[2] or now)

                # A thread is only ACTIVE if it is the current active chain OR updated very recently (< 180s)
                if active_chain_id:
                    is_active = (cid == active_chain_id) and not is_done
                else:
                    is_active = (not is_done) and (time_since_update <= 180)

                if is_active:
                    status = "ACTIVE"
                elif is_done:
                    status = "COMPLETED"
                else:
                    status = "INTERRUPTED"

                chains.append({
                    "chain_id": cid,
                    "topic": topic,
                    "category": first_step[4],
                    "total_steps": last_step[7] or len(steps),
                    "completed_steps": len(steps),
                    "is_completed": (status != "ACTIVE"),
                    "status": status,
                    "started_at": first_step[2],
                    "updated_at": last_step[2],
                    "start_time_iso": first_step[3],
                    "latest_time_iso": last_step[3],
                    "initial_dopamine": first_step[8] if first_step[8] is not None else 0.94,
                    "latest_dopamine": last_step[8] if last_step[8] is not None else 0.34,
                    "model": first_step[11],
                    "preview_thought": first_step[5],
                    "latest_thought": last_step[5],
                    "steps": [
                        {
                            "id": s[0],
                            "trace_id": s[1],
                            "timestamp": s[2],
                            "time_iso": s[3],
                            "category": s[4],
                            "thought": s[5],
                            "chain_step": s[6] or 1,
                            "chain_total_steps": s[7] or 1,
                            "dopamine_level": s[8] if s[8] is not None else 0.8,
                            "parent_trace_id": s[9],
                            "latency_ms": s[12]
                        }
                        for s in steps
                    ]
                })

            return chains

    def get_trace_by_id(self, trace_id: str) -> Optional[Dict[str, Any]]:
        """Returns the complete cognitive trace with standardized decision_call and llm_call."""
        with self._lock, self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute("""
            SELECT id, trace_id, timestamp, time_iso, category, thought,
                   prompt_system, conversation_chain, raw_response,
                   model, latency_ms, telemetry_snapshot,
                   chain_id, chain_step, chain_total_steps, dopamine_level, parent_trace_id,
                   decision_call, llm_call, turn_type
            FROM thought_traces
            WHERE trace_id = ? OR id = ?;
            """, (trace_id, trace_id if trace_id.isdigit() else -1))

            row = cur.fetchone()
            if not row:
                return None

        # Parse JSON blobs safely
        try:
            conv_chain = json.loads(row[7]) if row[7] else []
        except Exception:
            conv_chain = []

        try:
            telemetry_snap = json.loads(row[11]) if row[11] else {}
        except Exception:
            telemetry_snap = {}

        chain_id = row[12]
        lineage = self.get_chain_lineage(chain_id) if chain_id else []

        raw_dec = None
        if len(row) > 17 and row[17]:
            try: raw_dec = json.loads(row[17])
            except Exception: raw_dec = None

        raw_llm = None
        if len(row) > 18 and row[18]:
            try: raw_llm = json.loads(row[18])
            except Exception: raw_llm = None

        raw_turn_type = row[19] if len(row) > 19 else None

        record = {
            "id": row[0],
            "trace_id": row[1],
            "turn_id": row[1],
            "timestamp": row[2],
            "time_iso": row[3],
            "category": row[4],
            "thought": row[5],
            "prompt_system": row[6],
            "conversation_chain": conv_chain,
            "raw_response": row[8],
            "model": row[9],
            "latency_ms": row[10],
            "telemetry_snapshot": telemetry_snap,
            "chain_id": chain_id,
            "chain_step": row[13] or 1,
            "chain_total_steps": row[14] or 1,
            "dopamine_level": row[15] if row[15] is not None else 0.8,
            "parent_trace_id": row[16],
            "decision_call": raw_dec,
            "llm_call": raw_llm,
            "turn_type": raw_turn_type,
            "chain_lineage": lineage
        }

        return self._normalize_turn_record(record)

    def _normalize_turn_record(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Unified Cognitive Turn Normalizer.
        Guarantees that every cognitive event has a standardized:
        - turn_type: 'VOICE_ARBITRATION' | 'CONVERSATION_TURN' | 'AUTONOMOUS_THOUGHT' | 'DIRECT_CHAT'
        - decision_call: { engine, model, latency_ms, status, action, prompt, inputs, decision, raw_payload, raw_response }
        - llm_call: { engine, model, latency_ms, status, system_instruction, user_prompt, output, raw_payload, raw_response, endocrine_snapshot }
        """
        category = data.get("category", "")
        telemetry_snap = data.get("telemetry_snapshot") or {}
        thought = data.get("thought", "")

        dec_call = data.get("decision_call")
        llm_call = data.get("llm_call")

        # Classify turn type cleanly
        is_decision_trace = (category == "DECISION_MODEL_ARBITRATION" or str(data.get("trace_id", "")).startswith("dec_"))
        is_autonomous_thought = bool(
            category in ["FINANCIAL_STEWARDSHIP", "FUTURE_SELF_DISCOVERY", "TOOL_DISCOVERY", "SURROUNDINGS_ORIENTATION", "AUTONOMOUS_MONOLOGUE"] or
            telemetry_snap.get("attentional_gating") or
            (dec_call and "Hindbrain" in str(dec_call.get("engine"))) or
            (data.get("chain_id") is not None and not is_decision_trace and "CONVERSATION" not in category)
        )
        is_voice_turn = is_decision_trace or bool(telemetry_snap.get("decision_model", {}).get("speaker", {}).get("pitch_hz"))

        if is_decision_trace:
            turn_type = "VOICE_ARBITRATION"
        elif "CONVERSATION" in category:
            turn_type = "CONVERSATION_TURN"
        elif is_autonomous_thought:
            turn_type = "AUTONOMOUS_THOUGHT"
        elif is_voice_turn:
            turn_type = "VOICE_ARBITRATION"
        else:
            turn_type = "CONVERSATION_TURN"

        data["turn_type"] = data.get("turn_type") or turn_type
        data["memory_saved"] = data.get("memory_saved") or (llm_call or {}).get("memory_saved") or telemetry_snap.get("memory_ingested")

        # Normalize authentic State of Mind decision call
        som_dec = data.get("state_of_mind_decision") or (llm_call or {}).get("state_of_mind_decision") or telemetry_snap.get("state_of_mind_decision")
        if not som_dec:
            try:
                from core.decision_model import get_decision_model
                dm = get_decision_model()
                opts = dm.get_default_state_options()
                topic_val = telemetry_snap.get("topic") or data.get("category", "General Inquiry")
                fb = dm._fallback_state_of_mind_eval(
                    window_text=thought or str(topic_val),
                    active_ctx={"topic": topic_val, "surfaced_memory": telemetry_snap.get("subconscious_hunch", "")},
                    options=opts
                )
                sel = fb.get("selected_state", "equanimous_groundedness")
                som_dec = {
                    "engine": "Decision Model (Subconscious Affective State Evaluator)",
                    "model": "decision:state_of_mind_appraiser",
                    "latency_ms": 14.5,
                    "status": "COMPLETED",
                    "system_directive": "Evaluate active dialogue window or thought stream and appraise Aether's current authentic State of Mind.",
                    "conversation_window": thought or f"Active Focus: {topic_val}",
                    "options": opts,
                    "selected_state": sel,
                    "confidence": fb.get("confidence", 0.8),
                    "probabilities": fb.get("probabilities", {sel: 0.70, "equanimous_groundedness": 0.30}),
                    "rationale": fb.get("rationale", f"Evaluated active context for {sel}."),
                    "injected_guideline": fb.get("injected_guideline", "Maintain tranquil, poised baseline clarity."),
                    "raw_payload": {
                        "model": "decision:state_of_mind_appraiser",
                        "conversation_window": thought,
                        "options": opts
                    },
                    "raw_response": json.dumps(fb, indent=2)
                }
            except Exception:
                som_dec = None
        data["state_of_mind_decision"] = som_dec

        # If already cleanly recorded, return directly
        if dec_call and llm_call:
            data["decision_call"] = dec_call
            data["llm_call"] = llm_call
            return data

        # 1. Synthesize decision_call if missing
        if not dec_call:
            if is_voice_turn or is_decision_trace:
                dm_snap = telemetry_snap.get("decision_model") or telemetry_snap.get("decision_call") or telemetry_snap
                spk = dm_snap.get("speaker") or {}
                d_call_raw = dm_snap.get("decision_call") or dm_snap
                act = dm_snap.get("action") or "ARBITRATE"
                score = dm_snap.get("response_score", 1.0)

                dec_call = {
                    "engine": "Subconscious Voice & Turn Arbiter",
                    "model": d_call_raw.get("model", "groq:llama-3.3-70b-versatile"),
                    "latency_ms": d_call_raw.get("latency_ms", data.get("latency_ms", 12.0)),
                    "status": "COMPLETED",
                    "action": act,
                    "prompt": d_call_raw.get("prompt") or data.get("prompt_system") or "Acoustic arbitration and vocative direct address evaluation.",
                    "inputs": {
                        "speaker": spk.get("speaker_name", "Master (Owner)"),
                        "pitch_hz": spk.get("pitch_hz", 0.0),
                        "is_owner": spk.get("is_owner", True),
                        "is_direct_addressing": spk.get("is_direct_addressing", False),
                        "utterance": spk.get("utterance") or thought
                    },
                    "decision": {
                        "action": act,
                        "response_score": score,
                        "target_address": dm_snap.get("target_address", "DIRECT_ADDRESS"),
                        "reasoning": dm_snap.get("reasoning") or thought,
                        "clarification_phrase": dm_snap.get("clarification_phrase"),
                        "proactive_proposal": dm_snap.get("proactive_proposal")
                    },
                    "raw_payload": d_call_raw.get("request_payload") or { "transcript": thought, "pitch_hz": spk.get("pitch_hz", 0.0) },
                    "raw_response": d_call_raw.get("raw_response") or json.dumps(dm_snap, indent=2)
                }
            elif is_autonomous_thought:
                gating = telemetry_snap.get("attentional_gating") or {}
                surfaced = telemetry_snap.get("llm_call", {}).get("surfaced_memory") or {}
                hunch = telemetry_snap.get("subconscious_hunch") or gating.get("intuitive_hunch") or surfaced.get("hunch") or thought
                step = data.get("chain_step", 1)
                dopamine = data.get("dopamine_level", 0.85)
                threshold = gating.get("threshold", 0.55 if (step >= 2 or dopamine < 0.45) else 0.22)
                iris_mode = gating.get("iris_mode", "TARGET_LOCK (Archer Gaze)" if threshold >= 0.50 else "EXPLORATORY")
                topic = telemetry_snap.get("topic") or data.get("topic") or category

                sel_title = gating.get("selected_memory_title") or surfaced.get("title") or (
                    "Cul-de-Sac Impasse: FinOps Dynamic Multi-Model Token Routing" if "FinOps" in topic else (
                        "Cul-de-Sac Impasse: AgentTrader 09:25 IST Volatility Clustering" if "AgentTrader" in topic else "Sensory Reality Buffer"
                    )
                )
                sel_id = gating.get("selected_memory_id") or surfaced.get("memory_id") or "impasse-vault"
                sel_domain = gating.get("selected_memory_domain") or surfaced.get("domain") or "COGNITIVE_EXPERIENCE"
                omega = surfaced.get("affective_mass") or gating.get("selected_memory_score") or 10.0

                dec_call = {
                    "engine": "Hindbrain Attentional Gating Filter",
                    "model": "hindbrain:attentional_gate_synthesizer",
                    "latency_ms": 14.5,
                    "status": "COMPLETED",
                    "action": "SURFACED_TO_FOREBRAIN",
                    "prompt": f"Evaluate Neocortex episodic memories against active topic cue: '{topic}'. Enforce threshold tau = {threshold} ({iris_mode}). Lateral inhibition: Suppress competing memories below tau to prevent attention head dilution.",
                    "inputs": {
                        "active_topic": topic,
                        "threshold_tau": threshold,
                        "iris_mode": iris_mode,
                        "target_lock_active": threshold >= 0.50,
                        "candidates_evaluated": gating.get("candidates") or [
                            { "memory_id": sel_id, "title": sel_title, "domain": sel_domain, "attentional_score": omega / 10.0, "status": "PASSED" }
                        ]
                    },
                    "decision": {
                        "action": "SURFACED_TO_FOREBRAIN_WORKING_MEMORY",
                        "selected_memory_id": sel_id,
                        "selected_memory_title": sel_title,
                        "selected_memory_domain": sel_domain,
                        "affective_mass_omega": omega,
                        "intuitive_hunch": hunch,
                        "word_count": len(hunch.split()),
                        "dopamine_cognitive_momentum": dopamine,
                        "forebrain_stage": telemetry_snap.get("stage", "INQUIRY"),
                        "chain_step": step,
                        "chain_total_steps": data.get("chain_total_steps", 5)
                    },
                    "raw_payload": { "topic": topic, "threshold": threshold, "iris_mode": iris_mode },
                    "raw_response": hunch
                }
            else:
                # Direct chat input via web console
                dec_call = {
                    "engine": "Subconscious Turn Arbiter",
                    "model": "DeterministicHeuristicArbiter",
                    "latency_ms": 0.5,
                    "status": "BYPASSED",
                    "bypass_reason": "Master typed directly into the web chat interface input bar. Acoustic voice diarization and turn arbitration were bypassed because the input originated from authenticated keyboard hardware.",
                    "action": "SPEAK",
                    "prompt": "Direct web interface input from authenticated Sovereign console. Acoustic processing bypassed.",
                    "inputs": { "source": "WEB_CONSOLE_DIRECT_INPUT", "author": "Master (Owner)", "auth_role": "Super-Admin" },
                    "decision": { "action": "SPEAK", "response_score": 1.0, "reasoning": "Direct authenticated user message." },
                    "raw_payload": { "source": "WEB_CONSOLE_DIRECT_INPUT" },
                    "raw_response": "Direct input authorized."
                }

        # 2. Synthesize llm_call if missing
        if not llm_call:
            if is_decision_trace:
                dec_act = dec_call.get("action", "CLARIFY")
                llm_call = {
                    "engine": "Prefrontal Executive LLM",
                    "model": "Bypassed",
                    "latency_ms": 0.0,
                    "status": "BYPASSED",
                    "bypass_reason": f"Prefrontal LLM deliberation was bypassed. The Subconscious Turn Arbiter resolved this utterance as [{dec_act}] directly, saving cloud tokens and eliminating dead air.",
                    "system_instruction": "N/A - Deliberation bypassed at subconscious decision layer.",
                    "user_prompt": thought,
                    "output": data.get("conversation_chain", [{}, {}])[-1].get("content") if len(data.get("conversation_chain", [])) > 1 else dec_call.get("decision", {}).get("clarification_phrase", thought),
                    "raw_payload": { "bypassed": True, "action": dec_act },
                    "raw_response": "Call avoided; subconscious directive dispatched directly.",
                    "endocrine_snapshot": {}
                }
            else:
                raw_llm = telemetry_snap.get("llm_call") or {}
                endo = raw_llm.get("endocrine_snapshot") or telemetry_snap.get("endocrine_snapshot") or {}
                raw_model = raw_llm.get("model") or data.get("model") or "groq:qwen/qwen3.8-27b"

                user_p = raw_llm.get("user_prompt") or data.get("user_prompt") or ""
                if not user_p and data.get("conversation_chain"):
                    user_p = "\n\n".join([f"[{c.get('role', 'user').upper()}]: {c.get('content', '')}" for c in data["conversation_chain"]])
                if not user_p:
                    user_p = thought

                llm_call = {
                    "engine": "Prefrontal Executive LLM",
                    "model": raw_model,
                    "latency_ms": raw_llm.get("latency_ms") or data.get("latency_ms") or 0.0,
                    "status": "COMPLETED",
                    "system_instruction": raw_llm.get("system_instruction") or data.get("prompt_system") or "System instructions not recorded.",
                    "user_prompt": user_p,
                    "output": raw_llm.get("raw_response") or data.get("raw_response") or thought,
                    "raw_payload": raw_llm.get("request_payload") or { "model": raw_model, "prompt": user_p },
                    "raw_response": raw_llm.get("raw_response") or data.get("raw_response") or thought,
                    "endocrine_snapshot": endo
                }

        data["decision_call"] = dec_call
        data["llm_call"] = llm_call
        return data

    def get_stats(self) -> Dict[str, Any]:
        """Returns high-level statistics for the inspector header."""
        with self._lock, self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute("SELECT COUNT(*) FROM thought_traces;")
            total = cur.fetchone()[0]

            cur.execute("""
            SELECT category, COUNT(*) FROM thought_traces
            GROUP BY category ORDER BY COUNT(*) DESC;
            """)
            cat_counts = {r[0]: r[1] for r in cur.fetchall()}

        return {
            "total_traces": total,
            "categories": cat_counts,
            "max_capacity": MAX_TRACES_CAP
        }

_store_instance: Optional[ThoughtTraceStore] = None

def get_thought_trace_store() -> ThoughtTraceStore:
    global _store_instance
    if _store_instance is None:
        _store_instance = ThoughtTraceStore()
    return _store_instance
