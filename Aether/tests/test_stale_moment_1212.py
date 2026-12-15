"""
2026-12-12: her last thought before a rest was about guilt, rumination and "a fatigue loop". The appraisal loop re-read
that same window four times a second for 13 hours, and its continued pull held fatigue at 0.70 against its 10-minute
fade, so the heartbeat's high-fatigue rest (0.6) never ended and she never thought again. What she appraises now fades
from mind once nothing new comes (mind/config.py AppraiserConfig.window_half_life_s), and so does what she expects from
it (expect_half_life_s).
"""
import sys
from pathlib import Path

AETHER_DIR = Path(__file__).resolve().parent.parent
TESTS_DIR = Path(__file__).resolve().parent
for p in (str(TESTS_DIR), str(AETHER_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from mind.appraiser import AppraisalLoop  # noqa: E402
from mind.chemistry import Chemistry  # noqa: E402
from mind.config import DEFAULT  # noqa: E402
from test_mind_appraiser import Clock, ScriptedAppraiser, make  # noqa: E402

TIRING = {"rumination": ("cognitive_fatigue", 0.6), "rumination, again": ("cognitive_fatigue", 0.6)}
SAD = {"his dog died": ("somber_sorrow", 0.6), "a sad film": ("somber_sorrow", 0.6), "the same loss": ("somber_sorrow", 0.6)}


def run(loop, clk, seconds, step=1.0):
    for _ in range(int(seconds / step)):
        clk.advance(step)
        loop.tick()


def test_a_tiring_thought_left_alone_stops_holding_her_tired():
    loop, chem, clk = make(TIRING)
    loop.set_window("rumination")
    run(loop, clk, 60, 0.25)
    assert chem.chemicals["fatigue"] > DEFAULT.chains.stop_fatigue        # it tires her while it is new
    run(loop, clk, 30 * 60)                                                    # then nothing new for half an hour
    chem.step_time()
    assert chem.chemicals["fatigue"] < 0.05, chem.chemicals["fatigue"]         # rested, so she can think again


def test_the_same_thing_coming_back_keeps_pulling():
    held, h_chem, h_clk = make(TIRING)
    left, l_chem, l_clk = make(TIRING)
    for loop in (held, left):
        loop.set_window("rumination")
    for i in range(15):                     # five minutes: it keeps coming back to one, in new words, not to the other
        held.set_window("rumination, again" if i % 2 == 0 else "rumination")
        run(held, h_clk, 20)
        run(left, l_clk, 20)
    assert h_chem.chemicals["fatigue"] > l_chem.chemicals["fatigue"] + 0.05


def test_a_failed_step_tried_again_is_not_a_new_moment():
    # When the thought model fails, the heartbeat perceives the very same last thought again every 2 minutes.
    loop, chem, clk = make(TIRING)
    loop.set_window("rumination")
    run(loop, clk, 60, 0.25)
    for _ in range(30):                     # an hour of retries
        loop.set_window("rumination")
        run(loop, clk, 120)
    chem.step_time()
    assert chem.chemicals["fatigue"] < 0.05, chem.chemicals["fatigue"]


def test_a_feeling_coming_back_after_a_quiet_spell_moves_her_again():
    loop, chem, clk = make(SAD)
    loop.set_window("his dog died")
    run(loop, clk, 60, 0.25)
    run(loop, clk, 60 * 60)                 # an hour with nothing new
    loop.set_window("a sad film")
    clk.advance(0.25)
    loop.tick()
    first, f_chem, f_clk = make(SAD)        # the same line when nothing came before it
    first.set_window("a sad film")
    f_clk.advance(0.25)
    first.tick()
    assert chem.activation("sadness") > 0.8 * f_chem.activation("sadness"), (chem.activation("sadness"),
                                                                             f_chem.activation("sadness"))


def test_a_run_of_sad_lines_in_a_talk_feels_as_it_did():
    # Lines 30 s apart that all read the same: the expectation hardly relaxes between them, as before 2026-12-12.
    def peaks(cfg):
        clk = Clock()
        chem = Chemistry(clock=clk)
        loop = AppraisalLoop(ScriptedAppraiser(SAD), chem, cfg=cfg, clock=clk)
        out = []
        for i in range(6):
            loop.set_window(list(SAD)[i % 3])
            clk.advance(0.25)
            loop.tick()
            out.append(chem.activation("sadness"))
            run(loop, clk, 29.75, 0.25)
        return out
    now = peaks(DEFAULT.appraiser)
    pinned = peaks(DEFAULT.appraiser.model_copy(update={"expect_half_life_s": 1e12}))
    assert all(abs(a - b) < 0.08 for a, b in zip(now, pinned)), (now, pinned)


def test_master_saying_the_same_again_later_is_a_new_moment():
    loop, chem, clk = make(SAD)
    loop.set_window("his dog died", again_is_new=True)
    run(loop, clk, 60, 0.25)
    run(loop, clk, 60 * 60)
    before = chem.activation("sadness")
    loop.set_window("his dog died", again_is_new=True)     # the very same words from him an hour later
    run(loop, clk, 10, 0.25)
    assert chem.activation("sadness") > before + 0.5, (before, chem.activation("sadness"))


def test_a_tiring_topic_taken_up_after_a_rest_feels_as_it_did():
    # After a 10-minute rest and a 20-minute wander gap the expectation has not worn off yet: no first-time kick that
    # would tire her out again after one thought.
    def after_rest(cfg):
        clk = Clock()
        chem = Chemistry(clock=clk)
        loop = AppraisalLoop(ScriptedAppraiser(TIRING), chem, cfg=cfg, clock=clk)
        loop.set_window("rumination")
        run(loop, clk, 60, 0.25)
        run(loop, clk, 30 * 60 - 60)
        loop.set_window("rumination, again")
        run(loop, clk, 10, 0.25)
        return chem.activation("fatigue")
    now = after_rest(DEFAULT.appraiser)
    pinned = after_rest(DEFAULT.appraiser.model_copy(update={"expect_after_s": 1e12}))
    no_grace = after_rest(DEFAULT.appraiser.model_copy(update={"expect_after_s": 0.0}))
    assert abs(now - pinned) < 0.02, (now, pinned)
    assert no_grace > now + 0.1, (no_grace, now)          # what the grace is for
