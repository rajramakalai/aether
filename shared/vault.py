"""
API keys come from the environment or the Tool Vault (CloudAuth/data/auth.db), never from code.

    from shared.vault import vault_token
    key = vault_token("omniroute", "OMNIROUTE_API_KEY")   # env var first, then the vault row with that slug

Returns "" when neither has it, so callers fail visibly instead of using a stale key baked into a script.
"""
import os
import sqlite3
from pathlib import Path

AUTH_DB = Path(__file__).resolve().parent.parent / "CloudAuth" / "data" / "auth.db"


def vault_token(slug: str, env_var: str = "", column: str = "api_token") -> str:
    """The key for a vault slug: env_var if set, otherwise the vault's api_token (or secondary_secret)."""
    if env_var and os.environ.get(env_var, "").strip():
        return os.environ[env_var].strip()
    if column not in ("api_token", "secondary_secret") or not AUTH_DB.exists():
        return ""
    try:
        with sqlite3.connect(str(AUTH_DB)) as conn:
            row = conn.execute(f"SELECT {column} FROM tool_vault WHERE lower(slug) = ?", (slug.lower(),)).fetchone()
        return (row[0] or "").strip() if row else ""
    except sqlite3.Error:
        return ""
