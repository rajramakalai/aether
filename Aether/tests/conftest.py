import os
import sys
from pathlib import Path

import pytest

# Tests exercise the whole of Aether, whatever machine they run on (core/roles.py)
os.environ["AETHER_ROLE"] = "primary"

AETHER_DIR = Path(__file__).resolve().parent.parent
if str(AETHER_DIR) not in sys.path:
    sys.path.insert(0, str(AETHER_DIR))


@pytest.fixture(autouse=True)
def calls_are_logged_to_a_test_log(tmp_path, monkeypatch):
    """The permanent call log (core/call_log.py) is Aether's real usage record; tests never write to it."""
    from core import call_log
    monkeypatch.setattr(call_log, "DB_PATH", tmp_path / "call_log.db")
    yield tmp_path / "call_log.db"


@pytest.fixture(autouse=True)
def the_overseer_is_never_really_asked(monkeypatch):
    """Jev (core/overseer.py) is a paid outside judge; without a key it sends nothing and answers "unknown"."""
    monkeypatch.setenv("TYPESAFE_API_KEY", "")


@pytest.fixture(autouse=True)
def calls_are_traced_to_a_test_store(tmp_path, monkeypatch):
    """Every model call is traced; in tests it goes to a store of the test's own, never Aether's real buffer."""
    from core import call_trace
    from core.thought_trace_store import ThoughtTraceStore
    store = ThoughtTraceStore(tmp_path / "call_traces.db")
    monkeypatch.setattr(call_trace, "_store", store)
    yield store
    call_trace.flush()


@pytest.fixture(autouse=True)
def her_reach_is_not_the_real_catalog(tmp_path, monkeypatch):
    """What she can reach is read from Master's catalog on the VM; tests never read a real one."""
    from explorer import self_knowledge
    def unreachable(*a, **k):
        raise ConnectionRefusedError("no catalog in tests")
    monkeypatch.setattr(self_knowledge, "_get_json", unreachable)
    monkeypatch.setattr(self_knowledge, "VAULT_DB", tmp_path / "no-vault.db")
    monkeypatch.setattr(self_knowledge, "FREEBIES_DB", tmp_path / "no-freebies.db")
    monkeypatch.setattr(self_knowledge, "_cache", {"at": 0.0, "text": ""})


@pytest.fixture(autouse=True)
def no_model_is_benched_from_another_test():
    from core import model_health
    model_health.forget()
    yield
    model_health.forget()


@pytest.fixture(autouse=True)
def instinct_picker_is_on_by_default_in_tests(monkeypatch):
    """Live .env may disable Needle (AETHER_INSTINCT_PICK=0); keep it enabled in unit tests unless a test overrides."""
    monkeypatch.setenv("AETHER_INSTINCT_PICK", "1")


def pytest_configure(config):
    config.addinivalue_line("markers", "real_access: the test is about who sent a request (core/access.py)")


@pytest.fixture(autouse=True)
def requests_come_from_master(request, monkeypatch):
    """Since guest mode (2026-12-13) every request is checked for who sent it (core/access.py). A test's TestClient
    is Master, unless the test is about who is talking and is marked real_access."""
    if request.node.get_closest_marker("real_access"):
        return
    from core import access
    monkeypatch.setattr(access, "who", lambda req: access.OWNER)
