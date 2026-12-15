import json
import sys
from pathlib import Path

AETHER_DIR = Path(__file__).resolve().parent.parent
if str(AETHER_DIR) not in sys.path:
    sys.path.insert(0, str(AETHER_DIR))

from core import omniroute_client
from core.omniroute_client import _reply_text, call_llm_gateway


def test_a_finished_reply_is_kept_whole():
    assert _reply_text({"content": "You asked me not to pester you"}, "stop") == "You asked me not to pester you"


def test_a_capped_reply_is_cut_back_to_its_last_full_sentence():
    msg = {"content": "You asked me to hold back today. I did. Honestly, Master, you"}
    assert _reply_text(msg, "length") == "You asked me to hold back today. I did."
    assert _reply_text({"content": 'I said "fine." And then you'}, "MAX_TOKENS") == 'I said "fine."'


def test_a_capped_fragment_or_unfinished_reasoning_is_never_the_reply():
    assert _reply_text({"content": "[hesitate] ... Honestly, Master, you"}, "length") == ""
    assert _reply_text({"content": "", "reasoning_content": "The user is upset. I should"}, "length") == ""


class _Resp:
    def __init__(self, body):
        self.body = json.dumps(body).encode()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return self.body


def test_the_gateway_moves_on_when_a_model_runs_out_mid_sentence(monkeypatch):
    replies = iter([
        {"choices": [{"message": {"content": "Honestly, Master, you"}, "finish_reason": "length"}]},
        {"choices": [{"message": {"content": "You asked me not to pester you today."}, "finish_reason": "stop"}]},
    ])
    monkeypatch.setattr(omniroute_client.urllib.request, "urlopen", lambda req, timeout, **kw: _Resp(next(replies)))
    res = call_llm_gateway([{"role": "user", "content": "why so quiet?"}], candidate_profiles=["a", "b"])
    assert res["content"] == "You asked me not to pester you today." and res["model"] == "omniroute:b"
