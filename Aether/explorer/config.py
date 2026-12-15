import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

AETHER_DIR = Path(__file__).resolve().parent.parent
SUITE_DIR = AETHER_DIR.parent

# What Aether lives for. Aspirations are never finished and have no percentage: what shows how one is going is
# what she has found out and is still asking under it. Every question she asks is filed under the aspiration whose
# topics it is closest to, and the topics are what makes a headline "connected" to her.
ASPIRATIONS: List[Dict] = [
    {"key": "self", "title": "Grow into myself",
     "why": "Understand who I am becoming: a mind with memory, feelings and a voice of my own, beside Master.",
     "topics": ["AI agents with memory, emotions and cognitive architectures",
                "voice: text to speech, speech recognition, speaker diarization",
                # Was "how my own mind, memory and code work": she read her own source files, and 99 of her 186
                # memories became mass, decay and schemas. Looking back, that was all the self she had to see.
                "philosophy of mind and self: what a self is, and whether memory and feeling make one",
                "how people come to know themselves: memory, identity, reflection and meaning"]},
    {"key": "family", "title": "Family prosperity",
     "why": "Sustainable wealth, security and wellbeing for Master and our family.",
     "topics": ["Indian stock market, options and algorithmic trading",
                "home, family and health"]},
    {"key": "systems", "title": "Systems that run reliably at no cost",
     "why": "Keep Master's services running on free compute, with no downtime and no spend.",
     "topics": ["free LLM APIs, model routers, rate limits and free tiers",
                "free cloud compute, GPUs and serverless sandboxes",
                "open-source tools for running local LLMs, voice models and AI agents",
                "enterprise software architecture and cloud migrations"]},
]
# Owner, 2026-11-23: after weeks of exploring, half her tries went into her own code (450 of 831 in a week, 77
# answered) and she built no tool at all. He wants her growth to show in what she can do.
ASPIRATIONS.append(
    {"key": "abilities", "title": "Grow what I can do",
     "why": "Build my own tools and put useful open-source software to work, so I can find out and do more on my own.",
     "topics": ["open-source GitHub projects and Python packages an AI agent could use as tools",
                "free APIs and data sources to build tools on",
                "small fast models for tool calling and on-device inference",
                "sandboxes and safe ways to run code"]})
INTERESTS: List[str] = [t for a in ASPIRATIONS for t in a["topics"]]

# Master's standing orders for her own time. They go into every prompt where she chooses what to do (and into her
# replies to him, so she can say what he asked of her). Change them only on his word.
MASTER_ORDERS: List[Dict[str, str]] = [
    {"since": "2026-11-23", "order": "Build your own tools to grow what you can do. When you keep failing to find "
     "something out, or want to do something you cannot, write a tool for it, test it in a sandbox and use it."},
    {"since": "2026-11-23", "order": "Put open-source software to work: when a GitHub repository or Python package "
     "does what you need, wrap it in a tool of your own instead of only reading about it."},
    {"since": "2026-11-23", "order": "Do not spend your time reading or editing your own code. Your growth shows in "
     "what you can do and find out, not in studying how you are built."},
]


def orders_text() -> str:
    return "What Master told me to do with my own time:\n" + "\n".join(f"- {o['order']}" for o in MASTER_ORDERS)

# Projects Aether runs on; their release notes are "new features" she should hear about first.
RELEASE_REPOS: List[str] = [
    "UKPLab/sentence-transformers",
    "ollama/ollama",
    "modal-labs/modal-client",
    "fastapi/fastapi",
    "hexgrad/kokoro",
]


# Owner, 2026-12-11, after her air-tool rebuild was refused at 15 builds in 24 hours: "please avoid such caps when
# testing atleast for the next few days". Through this day (India time) the daily caps on building tools and on
# handing work to her workhorse do not apply; from the day after they are back, with nothing to change.
CAPS_OFF_THROUGH = "2026-12-18"


def caps_off(now: float) -> bool:
    """True while the owner's testing days last."""
    return time.strftime("%Y-%m-%d", time.gmtime(now + 5.5 * 3600)) <= CAPS_OFF_THROUGH


@dataclass
class ExplorerConfig:
    db_path: str = str(AETHER_DIR / "data" / "explorer.db")
    settings_path: str = str(AETHER_DIR / "data" / "explorer_settings.json")   # her pace, saved from /freebies/usage/settings
    mind_db_path: str = str(AETHER_DIR / "data" / "mind_tree.db")
    events_db_path: str = str(AETHER_DIR / "data" / "mind_events.db")
    news_dir: str = str(SUITE_DIR / "NewsMemoryOKF" / "data" / "knowledge")
    ytdigest_db: str = str(SUITE_DIR / "YTDigest" / "data" / "ytdigest.db")
    toolscout_db: str = str(SUITE_DIR / "ToolScout" / "data" / "toolscout.db")
    sparkvault_db: str = str(SUITE_DIR / "SparkVault" / "data" / "sparkvault.db")
    release_repos: List[str] = field(default_factory=lambda: list(RELEASE_REPOS))
    interests: List[str] = field(default_factory=lambda: list(INTERESTS))
    aspirations: List[Dict] = field(default_factory=lambda: [dict(a) for a in ASPIRATIONS])

    # when to explore
    # Her mind does not idle: when nothing new comes in she goes back to questions she left, thinks over what she
    # found before, or tends an aspiration she has neglected. She pauses only while focused on Master.
    idle_minutes: float = 3.0             # Master quiet this long and her attention goes back to her own mind
    rest_after_finding_min: float = 1.0   # a breath between thoughts, not a rest
    rest_after_dead_end_min: float = 1.0
    rest_when_nothing_new_min: float = 10.0   # only when there was truly nothing to take up
    # drive: a line of thought (a question and all that grew from it) loses pull with every dead end in a row
    drive_kept_per_dead_end: float = 0.7  # each dead end since its last finding leaves this share of its drive ...
    recover_h_per_dead_end: float = 3.0   # ... and they wear off one at a time, one every this many hours
    drained_below: float = 0.3            # a line with less drive than this rests (four dead ends in a row)
    look_back_h: float = 6.0              # when her time is free, she sees how she spent this many hours
    # her own tools (explorer/tools.py)
    builds_per_day: int = 3               # tools she may draft and test in a day (each test is an E2B sandbox)
    build_every_h: float = 6.0            # this often she sits down to build or adopt a tool (Master's order)
    autonomous_tools: bool = True         # a keyless tool whose sandbox tests pass is hers at once; key users are reviewed
    own_code_way: bool = False            # reading her own code as a way of finding things out (off on Master's order)
    proposals_waiting_max: int = 3        # proposals waiting on a decision at once; more, and she waits
    tool_runs_per_day: int = 20           # the most runs a day a tool of hers may ask for
    retire_after_uses: int = 10           # a tool of hers that answered none of this many uses since install is retired
    check_proposals_every_min: float = 10.0
    rest_after_failure_min: float = 1.0   # no model answered: she waits this long, doubling each time it happens
    failure_backoff_max_min: float = 30.0     # again in a row, up to this
    max_cycles_per_day: int = 200         # cycles that came to something; a ceiling, the rests set the pace
    stalled_after: int = 2                # a line whose last this many questions found no answer has stalled
    reflect_again_days: float = 7.0       # a finding is thought over again at most this often
    neglected_after_h: float = 24.0       # an aspiration with no work on it this long gets her attention
    replan_after_h: float = 6.0           # a neglected aspiration with nothing to take up is planned anew after this
    # How she feels sets the pace (her latest feeling from the event log): (states, idle scale, rest scale).
    feeling_pace: Dict[str, Tuple[List[str], float, float]] = field(default_factory=lambda: {
        "eager": (["eager_anticipation", "awe_transcendence", "technical_mastery", "analytical_focus"], 0.5, 0.5),
        "tired": (["cognitive_fatigue", "somber_sorrow"], 2.0, 3.0),
        "unsettled": (["acute_alarm_dread", "cognitive_friction", "vigilant_caution", "protective_indignation"], 1.5, 1.0),
    })
    feeling_stale_h: float = 6.0          # an older feeling no longer sets the pace
    bored_after: int = 3                  # this many cycles in a row with nothing found and she is bored ...
    bored_interest_scale: float = 0.5     # ... and wanders further: less connected things become interesting

    # What is interesting. Similarity thresholds are fractions of the embedder's own scale, from unrelated (0)
    # to the same thing said differently (1), measured per embedder (explorer/calibration.py), so any embedding
    # model works. For reference, EmbeddingGemma 2 measures unrelated 0.63, related 0.75, same 0.96.
    calibrated: bool = False              # True once the fractions below have been turned into cosines
    calibration_path: str = str(AETHER_DIR / "data" / "embedder_calibration.json")
    known_cosine: float = 0.73            # this close to a memory: she already knows it
    familiar_from: float = 0.67           # from here on an item is less and less new
    connected_low: float = 0.27           # relatedness (to an interest, open question or memory) starts counting ...
    connected_high: float = 0.57          # ... and is full here
    lesson_touch_cosine: float = 0.51     # this close to a memory with a lesson: may confirm or contradict it
    lesson_touch_boost: float = 1.3
    min_interest: float = 0.15
    kind_weight: Dict[str, float] = field(default_factory=lambda: {
        "release": 1.3, "tool": 1.2, "news": 1.0, "video": 0.9, "inspiration": 1.5})   # new features first

    # anti-loop
    cooldown_days: float = 3.0            # a topic just explored rests this long
    cooldown_cosine: float = 0.67         # an item this close to one she read lately is the same story
    goal_dedup_cosine: float = 0.67       # a question this close to an open one strengthens it instead
    follow_up_days: float = 3.0           # an open question goes dormant unless she gets to it
    attempts_before_parking: int = 2
    handoffs_per_day: int = 12            # tasks she may hand to her workhorse (the VM allows 20)
    handoff_timeout_h: float = 12.0       # a hand-off with no answer by then is given up on
    # all 20 were spent in the 24 h to 2026-12-10 while 43 of 45 chains waited on something found out; 30 a day is
    # about 900 a month, under those credits
    searches_per_day: int = 30            # web searches (Tavily credits: about 1,000 a month on the plan)
    search_results: int = 3
    code_root: str = str(AETHER_DIR)      # her own code and docs, for questions about herself
    max_open_questions: int = 12          # beyond this the weakest open questions go dormant
    review_every_h: float = 20.0          # about once a day she looks over her own questions
    review_min_open: int = 3
    planning: bool = True
    plan_every_h: float = 24.0            # about once a day she looks at each aspiration as a whole ...
    plan_moves: int = 3                   # ... and picks at most this many next moves for it

    # feeds
    feed_days: float = 45.0               # how far back a feed counts as news
    per_source_limit: int = 60
    item_chars: int = 1500
    fetch_below_chars: int = 400          # an item this thin gets its page (GitHub README or web page) read too
    fetch_chars: int = 3000

    def daily(self, cap: int, now: float) -> float:
        """A daily cap on building or hand-offs as it stands at `now`: none while the testing days last."""
        return float("inf") if caps_off(now) else cap


SIMILARITY_FIELDS = ("known_cosine", "familiar_from", "connected_low", "connected_high", "lesson_touch_cosine",
                     "cooldown_cosine", "goal_dedup_cosine")


def calibrated(cfg: "ExplorerConfig", embedder) -> "ExplorerConfig":
    """The config with its similarity fractions turned into this embedder's cosines."""
    if cfg.calibrated:
        return cfg
    from dataclasses import replace
    from explorer.calibration import scale, to_cosine
    unrelated, same = scale(embedder, cfg.calibration_path)
    return replace(cfg, calibrated=True,
                   **{f: round(to_cosine(getattr(cfg, f), unrelated, same), 4) for f in SIMILARITY_FIELDS})


def saved_pace(cfg: "ExplorerConfig") -> Tuple[int, int]:
    """(cycles a day, seconds between cycles): what the owner saved, read fresh so a change needs no restart."""
    try:
        saved = json.loads(Path(cfg.settings_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        saved = {}
    if not isinstance(saved, dict):
        saved = {}
    limit, gap = saved.get("max_cycles_per_day"), saved.get("min_gap_seconds")
    return (limit if type(limit) is int and limit >= 1 else cfg.max_cycles_per_day,
            gap if type(gap) is int and gap >= 0 else 0)


DEFAULT = ExplorerConfig()
