import sqlite3
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = BASE_DIR.parent

conn = sqlite3.connect(str(REPO_DIR / "CloudAuth" / "data" / "auth.db"))
cursor = conn.cursor()
rows = cursor.execute("SELECT slug, api_token FROM tool_vault").fetchall()
conn.close()

vault = {r[0]: r[1] for r in rows if r[1] and not r[1].startswith("MANAGED_")}

agenttrader_env = REPO_DIR / "AgentTrader" / ".env"
groq_key = ""
gemini_key = ""
if agenttrader_env.exists():
    for l in agenttrader_env.read_text(encoding="utf-8").splitlines():
        if l.startswith("GROQ_API_KEY="):
            groq_key = l.split("=", 1)[1].strip().strip('"').strip("'")
        if l.startswith("GEMINI_API_KEY="):
            gemini_key = l.split("=", 1)[1].strip().strip('"').strip("'")

content = f"""# Aether System 1 & Conscious Heartbeat Environment Configuration
AETHER_HOST=0.0.0.0
AETHER_PORT=5014
LOCAL_JEFF_URL=http://127.0.0.1:5015/decide
DEFAULT_STT_LANG=en-IN
DEFAULT_TTS_VOICE=en-IN-PrabhatNeural
OMNIROUTE_URL=http://127.0.0.1:20128/v1
OMNIROUTE_API_KEY={vault.get('omniroute', '')}
GROQ_API_KEY={groq_key}
GEMINI_API_KEY={gemini_key}

# System 1 Multi-Provider Decision Engine Keys
VOYAGE_API_KEY={vault.get('voyageai', '')}
JINA_API_KEY={vault.get('jina', '')}
NVIDIA_API_KEY={vault.get('nvidia-nim', '')}
"""

with open(BASE_DIR / ".env", "w", encoding="utf-8") as f:
    f.write(content)

print(f"✅ Generated {BASE_DIR / '.env'} with {len(content.splitlines())} lines.")
