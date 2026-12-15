"""
Embedder calibration, so the explorer works with any embedding model.

Each model spreads cosines differently (EmbeddingGemma packs everything into ~0.64-0.89; others use most of
-1..1). Instead of fixed cosines, the explorer's thresholds are fractions of one model's own scale, from
"unrelated" (0) to "the same thing said differently" (1). The scale is measured once per embedder on the pairs
below and cached by embedder id.
"""
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

_ANCHORS = [
    "Restarting nginx after certbot renews the certificates",
    "Groq returns HTTP 429 when the rate limit is hit",
    "Kokoro produces speech audio at 24 kHz",
    "Buy a standing desk with dual motors",
    "Alex enjoyed the quiet lunch after the conference",
    "The training run crashed because it had no checkpoints",
]
_SAME = [
    "After certbot renews the certs, restart nginx",
    "When you exceed Groq's rate limit it answers with a 429 error",
    "Kokoro's audio output sample rate is 24 kHz",
    "Get a dual-motor standing desk",
    "After the conference Alex loved the calm lunch",
    "Without checkpoints the training job was lost when it crashed",
]
_RELATED = [
    "DuckDNS stopped resolving after the VM rebooted",
    "OpenRouter added a new free model this week",
    "Whisper transcribes speech in many languages",
    "An ergonomic chair helps with back pain",
    "Planning the team offsite dinner with Sam",
    "Kaggle gives thirty GPU hours per week",
]
_UNRELATED = [
    "The cricket final was won in Mumbai",
    "Fans gathered for a Bollywood wedding in Udaipur",
    "Heavy rain slowed traffic along the coastal highway",
    "A new pasta recipe uses roasted tomatoes",
    "Penguins huddle together to survive the Antarctic winter",
    "The museum opened an exhibit of Roman coins",
]


def measure(embedder) -> Dict[str, float]:
    """Mean cosine of paraphrases (same), neighbouring facts (related) and unrelated pairs for this embedder."""
    a, s, r, u = (embedder.embed(x) for x in (_ANCHORS, _SAME, _RELATED, _UNRELATED))
    pair = lambda x, y: float(np.mean(np.sum(x * y, axis=1)))
    return {"same": pair(a, s), "related": pair(a, r), "unrelated": pair(a, u)}


def scale(embedder, cache_path: str) -> Tuple[float, float]:
    """(unrelated, same) cosines for this embedder, measured once and cached by embedder id."""
    path = Path(cache_path)
    cache = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    levels = cache.get(embedder.embedder_id)
    if levels is None:
        levels = measure(embedder)
        cache[embedder.embedder_id] = levels
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    return levels["unrelated"], levels["same"]


def to_cosine(fraction: float, unrelated: float, same: float) -> float:
    return unrelated + fraction * (same - unrelated)


def to_fraction(cosine: float, unrelated: float, same: float) -> float:
    return (cosine - unrelated) / (same - unrelated)


CALIBRATION_TEXTS: List[str] = _ANCHORS + _SAME + _RELATED + _UNRELATED
