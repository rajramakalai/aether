import sys
from pathlib import Path

import numpy as np

AETHER_DIR = Path(__file__).resolve().parent.parent
if str(AETHER_DIR) not in sys.path:
    sys.path.insert(0, str(AETHER_DIR))

from mind.memory_tree import MemoryTree


class FakeEmbedder:
    embedder_id = "fake"
    dim = 4
    def embed(self, texts):
        out = []
        for t in texts:
            v = np.array([len(t) % 7 + 1, len(t) % 5 + 1, len(t) % 3 + 1, 1.0], dtype=np.float32)
            out.append(v / np.linalg.norm(v))
        return np.vstack(out)


def make(tmp_path):
    return MemoryTree(str(tmp_path / "t.db"), FakeEmbedder())


def test_remembered_emotion_deteriorates_but_never_perishes(tmp_path):
    t = make(tmp_path)
    gid, _ = t.add_goal("a painful failure", charge={"pain": 0.8, "sadness": 0.6})
    t.decay(24 * 365 * 5)                      # five years of disuse
    node = t.get(gid)
    assert 0.8 * 0.2 < node["charge"]["pain"] < 0.8 * 0.5     # faded to about the floor share, not zero
    assert node["charge"]["pain"] >= 0.8 * t.cfg.charge_floor_fraction - 1e-3
    assert node["mass"] >= t.cfg.mass_min


def test_heavier_situations_fade_more_slowly(tmp_path):
    t = make(tmp_path)
    heavy, _ = t.add_goal("a devastating loss that changed everything", charge={"sadness": 0.9}, mass=6.0)
    light, _ = t.add_goal("slightly annoying spreadsheet glitch happened", charge={"friction": 0.1}, mass=0.5)
    t.decay(24 * 30)
    h, l = t.get(heavy)["charge"]["sadness"] / 0.9, t.get(light)["charge"]["friction"] / 0.1
    assert h > l


def test_recall_resets_the_floor_to_the_new_charge(tmp_path):
    t = make(tmp_path)
    gid, _ = t.add_goal("something once painful", charge={"pain": 0.8})
    t.decay(24 * 365)
    faded = t.get(gid)["charge"]["pain"]
    t.recall(gid, current_charge={"pain": 0.8})
    assert t.get(gid)["charge"]["pain"] > faded
