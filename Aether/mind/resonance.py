from contextlib import nullcontext
"""
Resonance: involuntary memory surfacing.

A percept (heard speech, one of her own thoughts, a sensor event) is embedded and
compared with every stored node. Nodes that clear the gate surface on their own:
they enter a decaying working buffer, add their stored affect to the live
endocrine basin, and are strengthened by the recall. No LLM is involved here.
"""
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from core.endocrine_basin import EndocrineBasin
from mind.affect import apply_charge, charge_from, congruence
from mind.iris import Iris, IrisState, LoopGuard
from mind.memory_tree import MemoryTree
from mind.tempo import get_tempo

SALIENCE_GAMMA = 0.45
ACTIVATION_HALF_LIFE = 45.0
ACTIVATION_FLOOR = 0.08
AFFECT_GAIN = 0.5            # how strongly a fully active memory colours the mood
NEW_INTRUSION_BELOW = 0.2    # a node counts as newly surfaced (and is recalled) below this activation


@dataclass
class Intrusion:
    node: Dict[str, Any]
    cosine: float
    score: float
    activation: float
    new: bool


@dataclass
class Perception:
    intrusions: List[Intrusion] = field(default_factory=list)
    mood: Dict[str, float] = field(default_factory=dict)


def _with_closest_match(scored: List[Intrusion], top_k: int) -> List[Intrusion]:
    """The top_k by score, with the closest match by similarity always among them: mass and mood rank what is left, so
    however heavy other memories are, a cue that points at one memory still reaches it."""
    top = scored[:top_k]
    if top:
        closest = max(scored, key=lambda x: x.cosine)
        if not any(x is closest for x in top):
            top[-1] = closest
    return top


class Resonance:
    def __init__(self, tree: MemoryTree, basin: EndocrineBasin, floor: float = 0.74,
                 z_gate: float = 1.0, top_k: int = 3, max_buffer: int = 7,
                 iris: Optional[Iris] = None, guard: Optional[LoopGuard] = None):
        self.tree = tree
        self.basin = basin
        self.iris = iris            # contracts the gate and cuts affect injection under overload
        self.guard = guard          # refractory period and habituation per memory
        self.last_iris: Optional[IrisState] = None
        self.floor = floor          # minimum cosine for a node to be a candidate at all
        self.z_gate = z_gate        # also must stand out from the rest of the vault
        self.top_k = top_k
        self.max_buffer = max_buffer
        self._buffer: Dict[str, Dict[str, float]] = {}   # node_id -> {activation, ts}

    def _decay_buffer(self, now: float) -> None:
        for nid in list(self._buffer):
            item = self._buffer[nid]
            item["activation"] *= math.exp(-math.log(2) * (now - item["ts"]) / ACTIVATION_HALF_LIFE)
            item["ts"] = now
            if item["activation"] < ACTIVATION_FLOOR:
                del self._buffer[nid]

    def perceive(self, text: str,
                 accept: Optional[Callable[[List[Intrusion]], List[Intrusion]]] = None,
                 allow: Optional[Callable[[Dict[str, Any]], bool]] = None,
                 person: Optional[str] = None) -> Perception:
        """
        `accept` (the validator) sees the candidates *before* anything happens to them: only accepted
        memories enter the buffer, colour the mood or are recalled. A rejected memory leaves no trace.
        `allow` filters nodes by audience before top_k selection or affect injection.
        """
        now = get_tempo().now()
        self.basin.step_time(now)
        self._decay_buffer(now)

        view_key = person or "master"
        view_chem = (self.basin.chemicals_for(view_key)
                     if hasattr(self.basin, "chemicals_for") else self.basin.chemicals)

        q = self.tree.embedder.embed([text])[0]
        ids, sims = self.tree.similarities(q)
        if not ids:
            return Perception(mood=dict(view_chem))

        top_k, gain_scale, gate = self.top_k, 1.0, self.floor
        if self.iris is not None:
            st = self.iris.update(self.basin.chemicals, [v["activation"] for v in self._buffer.values()])
            self.last_iris = st
            span = self.iris.cfg.tau_locked - self.iris.cfg.tau_open
            gate += 0.10 * (st.tau - self.iris.cfg.tau_open) / span      # a locked iris demands closer matches
            top_k, gain_scale = min(self.top_k, st.top_k), st.gain_scale
        if len(sims) >= 8:
            gate = max(gate, float(sims.mean() + self.z_gate * sims.std()))

        scored: List[Intrusion] = []
        for i in np.flatnonzero(sims >= gate):
            node = self.tree.get(ids[int(i)])
            if node is None:
                continue
            if allow is not None and not allow(node):
                continue
            salience = 1.0 + SALIENCE_GAMMA * math.log(1.0 + node["mass"])
            mood_w = congruence(view_chem, node["charge"])
            cos = float(sims[i])
            score = cos * salience * mood_w
            activation = min(1.0, (cos - self.floor) / (1.0 - self.floor) * salience * mood_w)
            scored.append(Intrusion(node, cos, score, max(0.0, activation), False))
        scored.sort(key=lambda x: x.score, reverse=True)
        surfaced = _with_closest_match(scored, top_k)
        if accept is not None and surfaced:
            surfaced = accept(surfaced)

        newly = []
        for intr in surfaced:
            nid = intr.node["node_id"]
            prev = self._buffer.get(nid, {}).get("activation", 0.0)
            intr.new = prev < NEW_INTRUSION_BELOW
            self._buffer[nid] = {"activation": min(1.0, max(prev, 0.0) + intr.activation), "ts": now}
            if not intr.new and self.iris is not None:
                self.iris.note_resurface()
            if intr.new:        # emotion is injected once, when the memory enters, not on every tick it stays
                g = self.guard.gain(nid) if self.guard is not None else 1.0
                strength = AFFECT_GAIN * intr.activation * gain_scale * g
                node_who = intr.node.get("heard_from") or person
                ctx = self.basin.caused_by(node_who) if hasattr(self.basin, "caused_by") else nullcontext()
                with ctx:
                    if hasattr(self.basin, "add_charge"):
                        self.basin.add_charge(intr.node["charge"], strength)
                    else:
                        apply_charge(self.basin, intr.node["charge"], strength)
                newly.append(nid)

        # Reconsolidate against the mood the memories themselves just evoked.
        post_chem = (self.basin.chemicals_for(view_key)
                     if hasattr(self.basin, "chemicals_for") else self.basin.chemicals)
        felt_now = charge_from(post_chem)
        for nid in newly:
            self.tree.recall(nid, current_charge=felt_now)

        if len(self._buffer) > self.max_buffer:
            for nid, _ in sorted(self._buffer.items(), key=lambda kv: kv[1]["activation"])[: len(self._buffer) - self.max_buffer]:
                del self._buffer[nid]

        return Perception(intrusions=surfaced, mood=dict(post_chem))

    def active(self) -> List[Dict[str, Any]]:
        """Currently active (decayed) buffer contents, strongest first."""
        self._decay_buffer(get_tempo().now())
        out = []
        for nid, item in sorted(self._buffer.items(), key=lambda kv: -kv[1]["activation"]):
            node = self.tree.get(nid)
            if node:
                out.append({"node": node, "activation": round(item["activation"], 3)})
        return out
