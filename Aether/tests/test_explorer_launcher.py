"""Exactly one explorer beside the server: it claims a pid file, refuses to run twice, and can be switched off."""
import os
import sys
from pathlib import Path

AETHER_DIR = Path(__file__).resolve().parent.parent
if str(AETHER_DIR) not in sys.path:
    sys.path.insert(0, str(AETHER_DIR))

from explorer import launcher


def test_a_stale_or_foreign_pid_file_is_not_a_running_explorer(tmp_path):
    pid = tmp_path / "explorer.pid"
    assert launcher.running_pid(pid) is None                       # no file
    pid.write_text("not a pid")
    assert launcher.running_pid(pid) is None
    pid.write_text(str(os.getpid()))                               # alive, but this is pytest, not the explorer
    assert launcher.running_pid(pid) is None
    pid.write_text("999999")                                       # no such process
    assert launcher.running_pid(pid) is None


def test_claim_and_release(tmp_path, monkeypatch):
    pid = tmp_path / "explorer.pid"
    assert launcher.claim(pid) and pid.read_text() == str(os.getpid())
    launcher.release(pid)
    assert not pid.exists()
    monkeypatch.setattr(launcher, "running_pid", lambda p=None: 4242)   # another explorer is alive
    assert launcher.claim(pid) is False


def test_ensure_running_starts_one_unless_off_or_already_running(monkeypatch, tmp_path):
    started = []

    class FakeProc:
        pid = 1234
    monkeypatch.setattr(launcher, "LOG_PATH", tmp_path / "explorer.log")
    monkeypatch.setattr(launcher.subprocess, "Popen", lambda cmd, **kw: started.append((cmd, kw)) or FakeProc())
    monkeypatch.setattr(launcher, "running_pid", lambda p=None: None)
    monkeypatch.setenv("AETHER_EXPLORER", "0")
    assert launcher.ensure_running(55) is None and started == []
    monkeypatch.setenv("AETHER_EXPLORER", "1")
    assert launcher.ensure_running(55) == 1234
    cmd, kw = started[0]
    assert cmd[1:] == ["-m", "explorer.explorer", "--parent", "55"] and kw["cwd"] == str(launcher.AETHER_DIR)
    monkeypatch.setattr(launcher, "running_pid", lambda p=None: 777)
    assert launcher.ensure_running(55) == 777 and len(started) == 1


def test_parent_alive():
    assert launcher.parent_alive(None) and launcher.parent_alive(os.getpid())
    assert not launcher.parent_alive(999999)
