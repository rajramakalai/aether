"""
Keeps exactly one explorer process running beside the server.

The server calls `ensure_running()` at startup. The explorer records its pid in data/explorer.pid and exits when
the server that started it is gone, so a uvicorn reload simply starts a fresh one (her question list is on disk).
AETHER_EXPLORER=0 turns it off.
"""
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, Optional

import psutil

from explorer.config import AETHER_DIR

PID_PATH = AETHER_DIR / "data" / "explorer.pid"
LOG_PATH = AETHER_DIR / "data" / "explorer.log"


def running_pid(pid_path: Path = PID_PATH) -> Optional[int]:
    """The pid of a live explorer process, if one is running."""
    try:
        pid = int(pid_path.read_text().strip())
        proc = psutil.Process(pid)
        return pid if proc.is_running() and "explorer.explorer" in " ".join(proc.cmdline()) else None
    except (OSError, ValueError, psutil.Error):
        return None


def claim(pid_path: Path = PID_PATH) -> bool:
    """Called by the explorer itself: records its pid, unless another explorer is already running."""
    other = running_pid(pid_path)
    if other is not None and other != os.getpid():
        return False
    pid_path.parent.mkdir(parents=True, exist_ok=True)
    pid_path.write_text(str(os.getpid()))
    return True


def release(pid_path: Path = PID_PATH) -> None:
    try:
        if pid_path.read_text().strip() == str(os.getpid()):
            pid_path.unlink()
    except OSError:
        pass


def parent_alive(parent_pid: Optional[int]) -> bool:
    return parent_pid is None or psutil.pid_exists(parent_pid)


def ensure_running(parent_pid: Optional[int] = None, env: Optional[Dict[str, str]] = None) -> Optional[int]:
    """Starts the explorer unless it is off or already running. Returns the explorer's pid (or None when off).
    `env` is added to the explorer's environment only (the server passes how to reach its embedder)."""
    if os.getenv("AETHER_EXPLORER", "1") == "0":
        return None
    pid = running_pid()
    if pid is not None:
        return pid
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    log = open(LOG_PATH, "a", encoding="utf-8")
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    proc = subprocess.Popen([sys.executable, "-m", "explorer.explorer", "--parent", str(parent_pid or os.getpid())],
                            cwd=str(AETHER_DIR), stdout=log, stderr=subprocess.STDOUT, creationflags=flags,
                            env={**os.environ, **(env or {})})
    return proc.pid
