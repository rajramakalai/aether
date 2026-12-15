import sys
import threading
import time
from pathlib import Path

import pytest

AETHER_DIR = Path(__file__).resolve().parent.parent
if str(AETHER_DIR) not in sys.path:
    sys.path.insert(0, str(AETHER_DIR))

from mind.chemistry import Chemistry
from mind.tempo import Tempo


class Wall:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def make():
    wall = Wall()
    slept = []
    return wall, slept, Tempo(wall=wall, sleeper=lambda s: slept.append(s))


def test_mind_time_runs_at_scale():
    wall, _, t = make()
    t0 = t.now()
    wall.t += 10
    assert t.now() - t0 == pytest.approx(10.0)
    t.set_scale(0.25)
    wall.t += 10
    assert t.now() - t0 == pytest.approx(12.5)     # 10 at full speed, then 10 wall seconds = 2.5 mind seconds


def test_paused_mind_is_frozen_and_resumes_where_it_stopped():
    wall, _, t = make()
    t.pause()
    frozen = t.now()
    wall.t += 50
    assert t.now() == frozen
    t.resume()
    wall.t += 3
    assert t.now() == pytest.approx(frozen + 3)


def test_feelings_fade_more_slowly_in_slow_motion_and_not_at_all_when_paused():
    def fade(scale=None, pause=False):
        wall, _, t = make()
        if scale:
            t.set_scale(scale)
        chem = Chemistry(clock=t.now)
        chem.chemicals["alarm"] = 0.8
        if pause:
            t.pause()
        wall.t += 60
        chem.step_time()
        return chem.chemicals["alarm"]

    real, slow, frozen = fade(), fade(scale=0.1), fade(pause=True)
    assert slow > real
    assert frozen == pytest.approx(0.8)


def test_dwell_is_free_at_normal_speed_and_lingers_in_slow_motion():
    _, slept, t = make()
    t.dwell()
    assert slept == []                       # real time and faster: no added delay
    t.set_scale(0.25)
    t.dwell(1.0)
    assert slept == [pytest.approx(3.0)]     # 1.0 * (1/0.25 - 1)
    t.set_scale(0.02)
    t.dwell(1.0)
    assert slept[-1] <= 8.0                  # capped, a stage never freezes the mind


def test_step_releases_a_paused_wait():
    t = Tempo()
    t.pause()
    out = []
    th = threading.Thread(target=lambda: out.append(t.sleep(30.0)), daemon=True)
    th.start()
    time.sleep(0.3)
    assert th.is_alive()                     # still paused, still waiting
    t.step()
    th.join(timeout=2)
    assert out == [True] and not th.is_alive()
    assert t.paused                          # one step does not resume the mind


def test_wall_interval_stretches_with_slow_motion():
    _, _, t = make()
    assert t.wall_interval(0.25) == pytest.approx(0.25)
    t.set_scale(0.1)
    assert t.wall_interval(0.25) == pytest.approx(2.0)     # 2.5 s, capped at 2 s
    t.set_scale(4.0)
    assert t.wall_interval(0.25) == pytest.approx(0.0625)


def test_unknown_profile_is_rejected_and_state_names_the_profile():
    _, _, t = make()
    with pytest.raises(KeyError):
        t.set_profile("hyper")
    t.set_profile("human")
    assert t.state().profile == "human" and t.state().scale == 0.25
