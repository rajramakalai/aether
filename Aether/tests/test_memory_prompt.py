"""Surfaced memories reach the reply prompt as Aether's own recollection, and asking about the past calls no tool."""
import sys
from pathlib import Path

AETHER_DIR = Path(__file__).resolve().parent.parent
if str(AETHER_DIR) not in sys.path:
    sys.path.insert(0, str(AETHER_DIR))

from core.s1_reflex import System1Reflex
from core.s2_atlas import System2Atlas


def _scratchpad(memories):
    atlas = System2Atlas.__new__(System2Atlas)          # only the prompt builder is exercised
    return atlas._build_scratchpad(query="q", affect={}, archetype="A", memories=memories, tool_data={}, is_owner=True)


def test_a_recalled_memory_is_shown_whole_with_its_age():
    pad = _scratchpad([{"memory_id": "n1", "title": "Weekend drive to the hills", "affective_mass": 2.0,
                        "contextual_gist": "Check the coolant before a hill drive. Dead ends: climbed the steep ridge "
                                           "pass in third gear & the car overheated at hairpin 28",
                        "when": "about 5 months ago, around May"}])
    assert ('<memory when="about 5 months ago, around May">Something comes back to you from about 5 months ago, '
            'around May: Weekend drive to the hills — Check the coolant before a '
            'hill drive. Dead ends: climbed the steep ridge pass in third gear &amp; the car overheated at hairpin 28'
            '</memory>') in pad
    assert "<now>" in pad and "Your memory works like a person's" in pad


def test_nothing_recalled_means_no_memory_block_and_no_amnesia():
    pad = _scratchpad([])
    assert "<what_comes_to_mind>" not in pad
    assert "amnesia" not in pad


def test_asking_about_the_past_is_not_a_memo():
    s1 = System1Reflex()
    for line in ["Remember that thing with the car on the hairpins?", "Do you remember the day I named you?",
                 "What's something you remember about us?"]:
        assert s1.evaluate(line).get("tool_intent") != "VOICE_MEMO_CAPTURE", line


def test_honesty_comes_with_every_prompt_and_nothing_tells_her_she_knows_everything():
    from core.s2_atlas import HONESTY, System2Atlas
    import inspect
    source = inspect.getsource(System2Atlas._build_scratchpad)
    assert "{HONESTY}" in source and "boundless" not in source
    assert '"I don\'t know"' in HONESTY and "Never lie to Master" in HONESTY
    assert "HONESTY" in inspect.getsource(System2Atlas._call_llm)     # the compact retry too
