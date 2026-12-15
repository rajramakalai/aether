"""She brings up what waits for Master's answer while they talk, and his spoken answer is recorded like a cockpit one."""
import sys
from pathlib import Path
from types import SimpleNamespace

AETHER_DIR = Path(__file__).resolve().parent.parent
if str(AETHER_DIR) not in sys.path:
    sys.path.insert(0, str(AETHER_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.s2_atlas import System2Atlas
from explorer.asking import read_answer, take_mark, to_raise, waiting_xml
from explorer.config import ExplorerConfig
from test_explorer import NOW, ScriptedLLM, world  # noqa: F401  (fixture)

HOUR = 3600.0
CFG = ExplorerConfig(aspirations=[{"key": "systems", "title": "Systems that run reliably at no cost", "why": "", "topics": []}])


def put(led, text, kind="proposal", now=NOW, why="Groq allows only 30 a minute"):
    plan = led.add_plan("systems", "", "", now)
    return led.add_move(plan, "systems", kind, text, why, ["g1"], "for_master", None, now)


def test_what_waits_is_offered_oldest_first_and_not_again_the_same_day(world):
    led = world[3]
    a = put(led, "Fall back from Groq after the first 429.", now=NOW - 2 * HOUR)
    b = put(led, "I cannot sign up to providers.", kind="missing", now=NOW - HOUR)
    put(led, "A third one.", now=NOW)
    assert [m["move_id"] for m in to_raise(led, NOW)] == [a, b]
    led.mark_raised(a, NOW)
    assert a not in [m["move_id"] for m in to_raise(led, NOW + HOUR)]
    assert a in [m["move_id"] for m in to_raise(led, NOW + 25 * HOUR)]
    xml = waiting_xml(to_raise(led, NOW + HOUR), CFG)
    assert f'<to_put_to_master id="{b}" kind="missing" for="Systems that run reliably at no cost">' in xml
    assert "[[ask:ID]]" in xml and waiting_xml([], CFG) == ""


def test_the_mark_leaves_her_words_and_only_an_offered_move_counts():
    offered = [{"move_id": 7}]
    assert take_mark("Master... could we fall back from Groq earlier? [[ask:7]]", offered) == \
        ("Master... could we fall back from Groq earlier?", 7)
    assert take_mark("Something else. [[ask:9]]", offered) == ("Something else.", None)
    assert take_mark("No question here.", offered) == ("No question here.", None)


def test_his_reply_counts_only_when_it_answers():
    move = {"kind": "proposal", "text": "Fall back from Groq after the first 429."}
    yes = ScriptedLLM({"answered": True, "decision": "accepted", "note": "do it in the OmniRoute client"})
    assert read_answer(yes, move, "Could we fall back earlier?", "Yes, do it in the OmniRoute client.") == \
        {"decision": "accepted", "note": "do it in the OmniRoute client"}
    assert "Could we fall back earlier?" in yes.prompts[0] and "Yes, do it in the OmniRoute client." in yes.prompts[0]
    assert read_answer(ScriptedLLM({"answered": False}), move, "?", "Let me think about it.") is None
    assert read_answer(ScriptedLLM({"answered": True, "decision": "maybe"}), move, "?", "Hm.") is None
    assert read_answer(ScriptedLLM(None), move, "?", "Yes.") is None


def test_she_asks_in_conversation_and_his_answer_goes_to_the_move_and_her_memory(world):
    cfg, emb, tree, led = world
    mid = put(led, "Fall back from Groq after the first 429.")
    she = SimpleNamespace(goal_ledger=led, _asked=None)
    offered = System2Atlas._to_raise(she)
    reply = System2Atlas._note_ask(she, "Look— could we fall back from Groq earlier? [[ask:%d]]" % mid, offered)
    assert reply == "Look— could we fall back from Groq earlier?" and led.move(mid)["raised_at"]
    assert she._asked["move_id"] == mid and she._asked["asked"] == reply
    llm = ScriptedLLM({"answered": True, "decision": "accepted", "note": "do it in the OmniRoute client"})
    moved = System2Atlas._settle_reply(she, she._asked, "Yes, do it in the OmniRoute client.", llm_json=llm, tree=tree)
    assert moved["status"] == "accepted" and led.move(mid)["note"] == "do it in the OmniRoute client"
    goal = next(g for g in tree.episodes() if g["text"] == "I proposed to Master: Fall back from Groq after the first 429.")
    assert tree.children(goal["node_id"])[0]["outcome_text"] == "He accepted it: do it in the OmniRoute client"
    # already answered: a later reply changes nothing and costs no model call
    later = ScriptedLLM()
    assert System2Atlas._settle_reply(she, {"move_id": mid, "asked": reply}, "No.", llm_json=later, tree=tree) is None
    assert later.prompts == []


def test_what_waits_is_in_her_reply_prompt():
    she = SimpleNamespace(_curiosity_xml=lambda: "")
    pad = System2Atlas._build_scratchpad(she, query="hi", affect={}, archetype="X", memories=[], tool_data={},
                                         is_owner=True, waiting_xml="<waiting_for_master note='x'>W</waiting_for_master>")
    assert "<waiting_for_master note='x'>W</waiting_for_master>" in pad
