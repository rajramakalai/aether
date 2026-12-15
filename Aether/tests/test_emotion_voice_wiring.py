"""Tests for real mind-to-voice emotion wiring, readout calibration, and stage-direction stripping."""
import sys
from pathlib import Path

AETHER_DIR = Path(__file__).resolve().parent.parent
if str(AETHER_DIR) not in sys.path:
    sys.path.insert(0, str(AETHER_DIR))

from core.prosody_modulator import ProsodyModulator
from core.state_of_mind import CANONICAL_STATES
from mind.affect import BASELINE
from mind.readout import read_state


def test_every_canonical_state_maps_to_valid_acoustic_profile():
    pm = ProsodyModulator()
    for key in CANONICAL_STATES:
        emo = pm.STATE_TO_EMOTION[key]
        assert emo in pm.EMOTION_ACOUSTICS, f"{key} -> {emo} missing from EMOTION_ACOUSTICS"
        res = pm.modulate("Testing voice acoustics.", emotion=key)
        assert res["dominant_emotion"] == emo


def test_resting_mind_chemistry_stays_equanimity_never_pride():
    pm = ProsodyModulator()
    res = pm.modulate("Just checking in.", emotion=None, affect=dict(BASELINE))
    assert res["dominant_emotion"] == "equanimity"
    assert res["rate_pct"] == "+0%" and res["kokoro_speed"] == 1.0


def test_live_contrition_and_sadness_steer_voice_acoustics_honestly():
    pm = ProsodyModulator()
    # Real chemistry snapshot from live VM where contrition=0.46 previously read as 81% calm.
    live_chem = dict(BASELINE)
    live_chem.update(contrition=0.4611, equanimity=0.1554, friction=0.1559, pain=0.1352, sadness=0.1304, sooth=0.1985)
    felt = read_state(live_chem, 3)
    assert felt[0]["key"] == "contrition_repair" and felt[0]["dominant"] is True
    emo = pm.emotion_from_mind(felt=felt, chemicals=live_chem)
    assert emo == "contrition"
    mod = pm.modulate("I got that wrong earlier.", emotion=emo, affect=live_chem)
    assert mod["rate_pct"] == "-8%" and mod["pitch"] == "-5Hz" and mod["kokoro_speed"] == 0.90

    # Immediate bad-news appraisal steers voice to sadness even before hormones accumulate past DOMINANT_MIN.
    emo2 = pm.emotion_from_mind(
        felt=[{"key": "equanimous_groundedness", "percentage": 85, "dominant": False}],
        appraisal={"neutral": False, "distribution": {"somber_sorrow": 0.48, "equanimous_groundedness": 0.1}},
        chemicals=dict(BASELINE),
    )
    assert emo2 == "sadness"
    mod2 = pm.modulate("That is brutal.", emotion=emo2, affect=dict(BASELINE))
    assert mod2["dominant_emotion"] == "sadness" and mod2["rate_pct"] == "-12%" and mod2["kokoro_speed"] == 0.86


    # Emotional pivot: lingering sadness in felt mood yields immediately to strong relief appraisal on good news.
    emo3 = pm.emotion_from_mind(
        felt=[{"key": "somber_sorrow", "percentage": 28, "dominant": True}],
        appraisal={"neutral": False, "distribution": {"cathartic_relief": 0.52, "somber_sorrow": 0.08}},
        chemicals=dict(BASELINE),
    )
    assert emo3 == "relief"


def test_actor_cues_never_inject_smiles_warmly_and_stage_directions_are_stripped():
    pm = ProsodyModulator()
    r1 = pm.parse_actor_cues("[chuckle] That one got me.")
    assert r1["spoken_text"] == "... That one got me."
    assert r1["display_text"] == "That one got me."
    assert "smiles warmly" not in r1["display_text"].lower()

    r2 = pm.parse_actor_cues("Nice catch. *smiles warmly* I see what you mean. (nods slowly)")
    assert "smiles" not in r2["display_text"].lower() and "smiles" not in r2["spoken_text"].lower()
    assert "nods" not in r2["display_text"].lower() and "nods" not in r2["spoken_text"].lower()
    assert "Nice catch." in r2["display_text"] and "I see what you mean." in r2["spoken_text"]


def test_reach_xml_omits_tool_already_run_by_instinct():
    from types import SimpleNamespace
    from core.s2_atlas import System2Atlas

    fake_instinct = SimpleNamespace(menu=lambda: "- recent_findings: what you found\n- web_search: search the web")
    she = SimpleNamespace(instinct=fake_instinct)
    xml = System2Atlas._reach_xml(she, True, already_ran="recent_findings")
    assert "web_search:" in xml and "- recent_findings:" not in xml


def test_recent_task_note_stays_visible_even_behind_four_heavier_notes(tmp_path):
    from mind import notes as notes_mod
    from mind.memory_tree import MemoryTree
    from tests.test_explorer import WordEmbedder

    t = [10000.0]
    tree = MemoryTree(str(tmp_path / "m.db"), WordEmbedder())
    book = notes_mod.NoteBook(tree, clock=lambda: t[0])
    # Four older high-weight unanswered notes (weight 3.0)
    for i in range(4):
        book.add("unanswered", f"Older heavy question {i}", by="aether")
    t[0] += 7200.0  # 2 hours later
    fresh, _ = book.add("task", "Check Swiggy Springfield", by="aether")
    shown_ids = [n["note_id"] for n in notes_mod._shown(book)]
    assert fresh["note_id"] in shown_ids
    clean, done = notes_mod.take_marks(f"Dropping it. [[note drop {fresh['note_id']}: user asked to drop it]]",
                                       "drop the Swiggy task", True, book)
    assert done and done[0]["ok"] is True and book.get(fresh["note_id"])["status"] == "dropped"



def test_dominant_equanimity_is_not_hijacked_by_mild_secondary_fatigue_or_weak_blip():
    pm = ProsodyModulator()
    # Dominant calm (30%) with mild secondary fatigue (16%) stays equanimity (not whispering/fatigue)
    emo = pm.emotion_from_mind(
        felt=[
            {"key": "equanimous_groundedness", "percentage": 30, "dominant": True},
            {"key": "cognitive_fatigue", "percentage": 16, "dominant": False},
        ],
        appraisal={"neutral": False, "distribution": {"protective_indignation": 0.31, "_neutral": 0.28}},
        chemicals=dict(BASELINE),
    )
    assert emo == "equanimity"
    # Fatigue acoustics use calm tired cadence, not theatrical whispering
    assert pm.EMOTION_ACOUSTICS["fatigue"]["style"] != "whispering"
