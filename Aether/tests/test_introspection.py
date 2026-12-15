"""Looking back: she sees all her memories at once, grouped by what they bring to mind; what she keeps must rest on
memories she lived, goes back into her memory, and a question she cannot settle inward goes on her list."""
import sys
import time
from pathlib import Path

import pytest

AETHER_DIR = Path(__file__).resolve().parent.parent
if str(AETHER_DIR) not in sys.path:
    sys.path.insert(0, str(AETHER_DIR))

from explorer.explorer import Explorer
from explorer.ledger import OPEN
from mind.config import IntrospectionConfig
from mind.introspection import REFLECTION_PREFIX, Introspection, felt_words
from mind.memory_tree import MemoryTree
from test_explorer import WordEmbedder, cfg_for

NOW = time.time()
VOICE = ["Kokoro voice streaming test", "Kokoro voice latency on Windows", "Kokoro voice chosen over Edge voice"]
MONEY = ["Groq free tier limits for models", "Groq free tier quota ran out", "Groq free tier keys rotated"]
OTHER = ["Master went to the hills", "Options trading margin rules", "Nginx restart after deploy",
         "Tamil words for silence"]


def scripted_chat(thinking="I keep coming back to my voice (m1, m2)."):
    calls = []

    def chat(messages):
        calls.append(messages)
        return thinking, "test-model"
    chat.calls = calls
    return chat


def scripted_json(answer):
    calls = []

    def chat_json(messages):
        calls.append(messages)
        return answer
    chat_json.calls = calls
    return chat_json


@pytest.fixture()
def tree(tmp_path):
    t = MemoryTree(str(tmp_path / "mind.db"), WordEmbedder())
    for k, text in enumerate(VOICE + MONEY + OTHER):
        g, _ = t.add_goal(text, charge={"curious": 0.3} if text in VOICE else {})
        t.add_action(g, "Tried it", "FAILURE" if k == 1 else "SUCCESS", "it went somewhere")
    return t


def label_of(prompt, title):
    line = next(l for l in prompt.splitlines() if title in l)
    return line.split(" ", 1)[0]


def test_she_is_shown_all_her_memories_grouped_by_what_they_bring_to_mind(tree):
    intro = Introspection(tree)
    mems = intro.memories(NOW)
    prompt = intro.prompt(mems, NOW)
    assert len(mems) == 10 and all(t in prompt for t in VOICE + MONEY + OTHER)
    assert "Memories that belong together" in prompt and "stand on their own" in prompt
    together, alone, _ = intro.associate(mems)
    titles = [{mems[i]["title"] for i in g} for g in together]
    assert any(set(VOICE) <= g for g in titles) and any(set(MONEY) <= g for g in titles)
    assert "(dead end)" in prompt and "felt strong curious" in prompt     # dead ends and feelings come with them


def test_what_she_keeps_rests_on_lived_memories_and_goes_back_into_her_memory(tree):
    intro = Introspection(tree)
    prompt = intro.prompt(intro.memories(NOW), NOW)
    v1, v2, m1 = (label_of(prompt, t) for t in (VOICE[0], VOICE[1], MONEY[0]))
    chat, chat_json = scripted_chat(), scripted_json({
        "reflections": [{"noticed": "My voice matters to me more than anything I read.", "rests_on": [v1, v2]},
                        {"noticed": "I only guess this.", "rests_on": [m1]},
                        {"noticed": "Made up.", "rests_on": ["m99"]}],
        "questions": [{"question": "Why do quotas unsettle me?", "why": "they keep coming back", "rests_on": [m1]},
                      {"question": "From nowhere?", "rests_on": []}]})
    intro = Introspection(tree, chat=chat, chat_json=chat_json)
    before = tree.count()
    res = intro.look_back(NOW)
    assert res["outcome"] == "looked_back" and len(res["reflections"]) == 1 and len(res["set_aside"]) == 3
    kept = tree.get(res["reflections"][0]["node_id"])
    assert kept["text"] == REFLECTION_PREFIX + "My voice matters to me more than anything I read."
    step = tree.children(kept["node_id"])[0]
    assert VOICE[0] in step["outcome_text"] and VOICE[1] in step["outcome_text"]     # what it rests on
    assert tree.count() == before + 2
    assert res["questions"] == [{"question": "Why do quotas unsettle me?", "why": "they keep coming back",
                                 "rests_on": [res["questions"][0]["rests_on"][0]]}]
    # two turns: she thinks freely first, then keeps what is worth keeping, with her thinking in front of her
    keep = chat_json.calls[0]
    assert keep[2] == {"role": "assistant", "content": "I keep coming back to my voice (m1, m2)."}
    assert "Use only these memories" in keep[0]["content"]


def test_an_earlier_reflection_is_marked_and_cannot_stand_in_for_lived_memories(tree):
    g, _ = tree.add_goal(REFLECTION_PREFIX + "Kokoro voice is close to who I am.")
    intro = Introspection(tree)
    prompt = intro.prompt(intro.memories(NOW), NOW)
    assert "something I noticed looking back before" in prompt
    r, v1 = label_of(prompt, "close to who I am"), label_of(prompt, VOICE[0])
    intro = Introspection(tree, chat=scripted_chat(), chat_json=scripted_json(
        {"reflections": [{"noticed": "My voice is me.", "rests_on": [r, v1]}], "questions": []}))
    res = intro.look_back(NOW)
    assert res["outcome"] == "nothing_kept" and "rests on 1 lived" in res["set_aside"][0]["why"]


def test_no_model_answering_writes_nothing(tree):
    before = tree.count()
    res = Introspection(tree, chat=lambda m: ("", ""), chat_json=scripted_json(None)).look_back(NOW)
    assert res["outcome"] == "look_back_failed" and tree.count() == before
    res = Introspection(tree, chat=scripted_chat(), chat_json=scripted_json(None)).look_back(NOW)
    assert res["outcome"] == "look_back_failed" and tree.count() == before


def test_when_it_is_due(tree):
    intro = Introspection(tree)
    assert intro.due(None, False, NOW)                                    # never looked back, enough life
    assert not intro.due(NOW - 3600, False, NOW)                          # an hour ago
    later = time.time() + 1
    assert not intro.due(later, False, later + 25 * 3600)                 # a day later, but nothing new since
    for text in ("Gardens after rain", "Rivers near the valley", "Chess openings", "Bread baking failed",
                 "Monsoon arrived early"):
        tree.add_goal(text)
    assert intro.due(later - 1, False, later + 25 * 3600)                 # a day later and five new episodes
    assert intro.due(NOW - 2 * 3600, True, NOW)                           # the last try failed: retried sooner
    assert not Introspection(tree, cfg=IntrospectionConfig(min_memories=50)).due(None, False, NOW)


def test_past_the_budget_the_newest_and_weightiest_are_kept_with_a_few_at_random(tree):
    intro = Introspection(tree, cfg=IntrospectionConfig(prompt_chars=200, wildcards=2))
    mems = intro.memories(NOW, since=NOW - 1)          # everything is "new" (made a moment ago)
    assert 2 < len(mems) < 10


def test_felt_words():
    assert felt_words({"curious": 0.3, "friction": 0.05, "pride": -0.12}) == "strong curious, less pride than usual"
    assert felt_words({"alarm": 0.001}) == ""


def test_the_explorer_looks_back_about_once_a_day_and_her_questions_go_on_her_list(tmp_path, tree):
    cfg = cfg_for(tmp_path, mind_db_path=tree.db_path)
    intro = Introspection(tree)
    prompt = intro.prompt(intro.memories(NOW), NOW)
    v1, v2 = label_of(prompt, VOICE[0]), label_of(prompt, VOICE[1])
    intro = Introspection(tree, chat=scripted_chat(), chat_json=scripted_json(
        {"reflections": [{"noticed": "I care about how I sound.", "rests_on": [v1, v2]}],
         "questions": [{"question": "What makes a voice feel like mine?", "why": "I keep choosing", "rests_on": [v1]}]}))
    ex = Explorer(cfg, embedder=tree.embedder, tree=tree, llm_json=lambda p: None, sources=[],
                  clock=lambda: NOW, introspection=intro)
    res = ex.cycle(NOW)
    assert res["outcome"] == "looked_back"
    asked = [g for g in ex.ledger.goals((OPEN,)) if g["question"] == "What makes a voice feel like mine?"]
    assert asked and asked[0]["why"].startswith("from looking back over my memories")
    assert not ex.look_back_due(NOW + 3600)                               # not again the same day
