"""Aspirations never finish and have no percentage: each question is filed under the one it serves, and how an
aspiration is going is what she found out and is still asking under it. Feeds read from the VM parse as local ones."""
import sys
from pathlib import Path

AETHER_DIR = Path(__file__).resolve().parent.parent
if str(AETHER_DIR) not in sys.path:
    sys.path.insert(0, str(AETHER_DIR))

from explorer import feeds
from explorer.aspirations import NONE, Filing, overview
from explorer.ledger import DONE, GoalLedger
from test_explorer import NOW, WordEmbedder, cfg_for

ASPIRATIONS = [
    {"key": "voice", "title": "Find my voice", "why": "Speak like myself.", "topics": ["kokoro voice text to speech"]},
    {"key": "money", "title": "Family prosperity", "why": "Security.", "topics": ["nifty stock trading options"]},
]


def _world(tmp_path):
    cfg = cfg_for(tmp_path, aspirations=ASPIRATIONS)
    emb = WordEmbedder()
    led = GoalLedger(cfg.db_path, emb.embedder_id)
    add = lambda q, **kw: led.add(q, emb.embed([q])[0], 0.5, dedup_cosine=2.0, now=NOW, **kw)[0]
    kokoro = add("Does kokoro voice stream speech chunks?")
    led.close(kokoro, DONE, finding="Kokoro streams in 120 ms chunks.", now=NOW)
    follow = add("How big are the chunks on Windows?", parent_id=kokoro)       # shares no topic words: inherits
    nifty = add("Why did nifty options fall today?")
    stray = add("Who painted the ceiling of the chapel?")
    Filing(emb, cfg).file_all(led)
    return cfg, led, kokoro, follow, nifty, stray


def test_each_question_is_filed_under_the_aspiration_it_serves(tmp_path):
    cfg, led, kokoro, follow, nifty, stray = _world(tmp_path)
    assert led.get(kokoro)["aspiration"] == "voice"
    assert led.get(follow)["aspiration"] == "voice"          # a follow-up serves what its question served
    assert led.get(nifty)["aspiration"] == "money"
    assert led.get(stray)["aspiration"] == NONE              # plain curiosity
    assert led.unfiled() == []


def test_an_aspiration_shows_what_was_found_and_asked_never_a_percentage(tmp_path):
    cfg, led, kokoro, follow, nifty, stray = _world(tmp_path)
    view = {a["key"]: a for a in overview(led, cfg)}
    assert view["voice"]["found"] == 1 and view["voice"]["findings"][0]["finding"] == "Kokoro streams in 120 ms chunks."
    assert view["voice"]["asking"] == 1 and view["money"]["asking"] == 1 and view["money"]["found"] == 0
    assert view[NONE]["title"] == "Plain curiosity"
    assert not any("progress" in a for a in view.values())


def test_feeds_from_the_vm_read_like_the_local_copy():
    class VM:
        def feed(self, source, limit, days):
            return {"ytdigest": {"rows": [["Kokoro 1.2", "Sam", "https://youtu.be/x",
                                           "## Executive Summary\nStreams in 120 ms chunks.", "2026-10-30 05:00:00"]]},
                    "news": {"lines": ["- **[2026-10-29]** **Kokoro 1.2**: streams ([Source](https://k.ai))"]},
                    "toolscout": {"rows": [["VoxCPM", "Tokenizer-free TTS", "Voice", "OpenBMB/VoxCPM", None, None]]}}[source]
    video, = feeds.read("ytdigest", VM())
    assert video["kind"] == "video" and video["body"] == "Sam: Streams in 120 ms chunks." and video["published_at"]
    news, = feeds.read("news", VM())
    assert news["title"] == "Kokoro 1.2" and news["url"] == "https://k.ai"
    tool, = feeds.read("toolscout", VM())
    assert tool["url"] == "https://github.com/OpenBMB/VoxCPM"
    assert [s.__name__ for s in feeds.vm_sources(VM())] == ["release_items", "toolscout_on_vm", "news_on_vm",
                                                             "ytdigest_on_vm"]
