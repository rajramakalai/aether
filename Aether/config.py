"""
Aether Configuration & Hardware Settings
Modular parameters for System 1 Somatic Arbiter, System 2 Atlas, and the Affective Neural Orb.
"""
import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Base directories
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Try loading .env from Aether, or inherit from root/other services
load_dotenv(BASE_DIR / ".env")
if not os.getenv("GROQ_API_KEY"):
    load_dotenv(BASE_DIR.parent / "AgentTrader" / ".env")
if not os.getenv("GROQ_API_KEY"):
    load_dotenv(BASE_DIR.parent / "SilentHelper" / ".env")

# Server settings
AETHER_HOST = os.getenv("AETHER_HOST", "0.0.0.0")
AETHER_PORT = int(os.getenv("AETHER_PORT", "5014"))

# Voice & Acoustic Settings
DEFAULT_STT_LANG = os.getenv("DEFAULT_STT_LANG", "en-IN")  # Primary: Indian English
FALLBACK_STT_LANG = "en-US"

# Turn-taking switches (core/voice_features.py): "auto" = on where its files are present and it works, "off" = never.
# GET /api/aether/voice-features says which are on on this machine and why the others are not.
VOICE_SPEECH_DETECTOR = os.getenv("AETHER_VOICE_SPEECH_DETECTOR", "auto")  # Silero VAD in the browser
VOICE_SMART_TURN = os.getenv("AETHER_VOICE_SMART_TURN", "auto")            # finished or pausing (core/turn_detector.py)
VOICE_BARGE_IN = os.getenv("AETHER_VOICE_BARGE_IN", "auto")                # talking over her stops her
# His words from Cohere nano (core/transcriber.py, asr_service.py) instead of the browser's recogniser; "off" = browser.
VOICE_TRANSCRIBER = os.getenv("AETHER_VOICE_TRANSCRIBER", "auto")
ASR_URL = os.getenv("AETHER_ASR_URL", "http://127.0.0.1:5118")  # nano on this machine (the VM's aether-asr unit)
# What Master heard (design doc 07): when her voice is cut off, her next reply knows what did not get through.
WHAT_MASTER_HEARD = os.getenv("AETHER_WHAT_MASTER_HEARD", "1") != "0"
# User preferences (design doc 08): a short list of how Master likes her to talk, kept by her, in her instruction.
PREFERENCES = os.getenv("AETHER_PREFERENCES", "1") != "0"
# The overseer (design doc 01): Jev judges whether her thinking progressed and whether two memories connect.
OVERSEER = os.getenv("AETHER_OVERSEER", "1") != "0"
# Generative UI (core/genui.py): on her page she may draw one checked block (OpenUI Lang) beside what she says.
GENERATIVE_UI = os.getenv("AETHER_GENERATIVE_UI", "1") != "0"
# Her reply text appears on her page as the model writes it (/api/aether/deliberate-stream); voice waits for the whole.
STREAM_REPLIES = os.getenv("AETHER_STREAM_REPLIES", "1") != "0"

# Edge-TTS, Kokoro & Kyutai Pocket TTS Neural Voices
DEFAULT_TTS_VOICE = os.getenv("DEFAULT_TTS_VOICE", "kokoro:blend_adaptive")
VOICE_OPTIONS = {
    "kokoro:blend_adaptive": "🌟 Kokoro Dynamic Emotion Blend (Recommended - Zero Lag)",
    "kokoro:af_heart": "❤️ Heart (Warm Female)",
    "kokoro:af_bella": "🎭 Bella (Expressive Female)",
    "kokoro:af_nicole": "🌿 Nicole (Intimate Female)",
    "kokoro:af_sky": "🌤️ Sky (Melodic Female)",
    "kokoro:am_fenrir": "🐺 Fenrir (Authoritative Male)",
    "en-IN-NeerjaExpressiveNeural": "🌸 Neerja (Indian English Female - Expressive)",
    "en-IN-NeerjaNeural": "Neerja (Indian English Female - Standard)",
    "pocket:cosette": "🎭 Cosette (Kyutai Moshi Mimi)",
    "pocket:alba": "Alba (Kyutai Moshi Mimi)",
    "en-US-AvaNeural": "Ava (Microsoft Expressive Female - Fallback)",
    "en-IN-PrabhatNeural": "Prabhat (Indian English Male)",
    "en-GB-RyanNeural": "Ryan (UK Executive Male)"
}

# LLM Providers (via OmniRoute / Groq / Gemini)
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
GROQ_CANDIDATE_MODELS = [
    "llama-3.3-70b-versatile",
    "qwen/qwen3.8-27b",
    "llama-3.1-8b-instant"
]

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

# System 1 & 2 Multi-Provider LLM & Decision Engine Keys
VOYAGE_API_KEY = os.getenv("VOYAGE_API_KEY", "")
JINA_API_KEY = os.getenv("JINA_API_KEY", "")
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY", "")
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY", "")

MISTRAL_CANDIDATE_MODELS = [
    "open-mistral-nemo",
    "ministral-8b-latest",
    "codestral-latest",
    "open-mistral-7b"
]

NVIDIA_CHAT_MODELS = [
    "nvidia/nemotron-3.5-bolt-e4b",
    "nvidia/nemotron-3.5-lightning-30b-a3b"
]

def _load_vault_keys():
    global VOYAGE_API_KEY, JINA_API_KEY, NVIDIA_API_KEY, MISTRAL_API_KEY, GROQ_API_KEY
    auth_db = BASE_DIR.parent / "CloudAuth" / "data" / "auth.db"
    if not auth_db.exists():
        return
    try:
        import sqlite3
        conn = sqlite3.connect(str(auth_db))
        c = conn.cursor()
        c.execute("SELECT slug, api_token FROM tool_vault WHERE status='ACTIVE'")
        for slug, token in c.fetchall():
            if slug == "mistral" and not MISTRAL_API_KEY and token:
                MISTRAL_API_KEY = token.strip()
            elif slug == "nvidia-nim" and not NVIDIA_API_KEY and token:
                NVIDIA_API_KEY = token.strip()
            elif slug == "voyageai" and not VOYAGE_API_KEY and token:
                VOYAGE_API_KEY = token.strip()
            elif slug == "jina" and not JINA_API_KEY and token:
                JINA_API_KEY = token.strip()
            elif slug == "groq" and not GROQ_API_KEY and token:
                GROQ_API_KEY = token.strip()
        conn.close()
    except Exception:
        pass

_load_vault_keys()

# OmniRoute Dynamic Multi-Model Gateway
IS_VM = os.path.exists("/etc/oracle-cloud-agent") or os.environ.get("HOSTNAME") == os.getenv("AETHER_VM_HOSTNAME", "aether-vm")
PUBLIC_HOST = os.getenv("AETHER_PUBLIC_HOST", "aether.example.com")   # the VM's public HTTPS host
DEFAULT_OMNIROUTE_URL = "http://127.0.0.1:20128/v1/chat/completions" if IS_VM else f"https://{PUBLIC_HOST}/v1/chat/completions"
OMNIROUTE_URL = os.getenv("OMNIROUTE_URL", DEFAULT_OMNIROUTE_URL)
# If running on local machine (not cloud VM), use the public gateway URL if env inherited local loopback 127.0.0.1:20128
if not IS_VM and ("127.0.0.1" in OMNIROUTE_URL or "localhost" in OMNIROUTE_URL):
    OMNIROUTE_URL = f"https://{PUBLIC_HOST}/v1/chat/completions"
if not OMNIROUTE_URL.endswith("/chat/completions"):
    OMNIROUTE_URL = OMNIROUTE_URL.rstrip("/") + "/chat/completions"
OMNIROUTE_API_KEY = os.getenv("OMNIROUTE_API_KEY", "")
if not OMNIROUTE_API_KEY:                     # keys live in the env or the Tool Vault, not in code
    if str(BASE_DIR.parent) not in sys.path:
        sys.path.insert(0, str(BASE_DIR.parent))
    from shared.vault import vault_token
    OMNIROUTE_API_KEY = vault_token("omniroute")

OMNIROUTE_DYNAMIC_PROFILES = [
    "auto/qwen",
    "auto/llama",
    "cf/@cf/meta/llama-3.3-70b-instruct-fp8-fast",
    "cf/@cf/deepseek-ai/deepseek-r1-distill-qwen-32b",
    "auto/smart",
    "auto/reasoning"
]

# Inter-Service Bridge URLs
AGENTTRADER_API = os.getenv("AGENTTRADER_API", "http://127.0.0.1:5008")     # when Aether runs on the VM itself
CLOUDAUTH_API = os.getenv("CLOUDAUTH_API", "http://127.0.0.1:5009")
