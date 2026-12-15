"""
Every tunable number of the v2 mind lives here, as typed models.
Change values here (or load overrides from JSON) instead of editing logic.
All numbers are first guesses to be tuned against the scenario tests.
"""
from typing import Dict, List, Tuple

from pydantic import BaseModel, Field

# Strength words used by the inhibition table.
STRONG, MEDIUM, WEAK = 0.8, 0.5, 0.25


class Inhibition(BaseModel):
    """`suppressed` is pushed down in proportion to how active `suppressor` is."""
    suppressed: str
    suppressor: str
    strength: float


class Transformation(BaseModel):
    """When `cue` is appraised, `fraction` of the activation of `source` becomes `target`."""
    cue: str
    source: str
    target: str
    fraction: float


class ChemistryConfig(BaseModel):
    # Seconds. Emotions fade fast for now (Master's decision, 2026-10-29).
    tau_s: Dict[str, float] = Field(default_factory=lambda: {
        "alarm": 45.0, "anger": 60.0, "friction": 90.0, "pain": 120.0, "sooth": 120.0,
        "sadness": 300.0, "contrition": 300.0, "confusion": 45.0, "fatigue": 600.0,
        "pride": 300.0, "curious": 300.0, "bonding": 900.0, "equanimity": 600.0,
    })
    # Per-second rate of inhibition = strength * inhibition_rate * level(suppressor) * level(suppressed).
    inhibition_rate: float = 0.35
    inhibitions: List[Inhibition] = Field(default_factory=lambda: [
        Inhibition(suppressed="alarm", suppressor="sooth", strength=STRONG),
        Inhibition(suppressed="alarm", suppressor="equanimity", strength=MEDIUM),
        Inhibition(suppressed="alarm", suppressor="curious", strength=WEAK),
        Inhibition(suppressed="anger", suppressor="sooth", strength=MEDIUM),
        Inhibition(suppressed="anger", suppressor="bonding", strength=MEDIUM),
        Inhibition(suppressed="anger", suppressor="equanimity", strength=MEDIUM),
        Inhibition(suppressed="friction", suppressor="sooth", strength=MEDIUM),
        Inhibition(suppressed="friction", suppressor="equanimity", strength=MEDIUM),
        Inhibition(suppressed="contrition", suppressor="pride", strength=WEAK),
        Inhibition(suppressed="pride", suppressor="contrition", strength=MEDIUM),
        Inhibition(suppressed="sadness", suppressor="bonding", strength=WEAK),
        Inhibition(suppressed="sadness", suppressor="curious", strength=WEAK),
        Inhibition(suppressed="curious", suppressor="alarm", strength=MEDIUM),
        Inhibition(suppressed="curious", suppressor="fatigue", strength=MEDIUM),
        Inhibition(suppressed="curious", suppressor="pain", strength=WEAK),
        Inhibition(suppressed="equanimity", suppressor="alarm", strength=MEDIUM),
        Inhibition(suppressed="equanimity", suppressor="anger", strength=MEDIUM),
        Inhibition(suppressed="equanimity", suppressor="pain", strength=MEDIUM),
        Inhibition(suppressed="bonding", suppressor="anger", strength=WEAK),
    ])
    transformations: List[Transformation] = Field(default_factory=lambda: [
        Transformation(cue="SAFE", source="alarm", target="sooth", fraction=0.65),
        Transformation(cue="LOSS", source="anger", target="sadness", fraction=0.15),
        Transformation(cue="OWN_ERROR", source="anger", target="contrition", fraction=0.40),
        Transformation(cue="RESOLVED", source="friction", target="pride", fraction=0.30),
        Transformation(cue="INSIGHT", source="confusion", target="curious", fraction=0.50),
        Transformation(cue="STUCK", source="confusion", target="fatigue", fraction=0.20),
        Transformation(cue="COMFORT", source="sadness", target="bonding", fraction=0.25),
        Transformation(cue="REPAIRED", source="contrition", target="pride", fraction=0.30),
        Transformation(cue="REPAIRED", source="contrition", target="equanimity", fraction=0.30),
        Transformation(cue="LOSS", source="pain", target="sadness", fraction=0.20),
    ])
    # Loop guard: total chemical injection allowed per second, from all sources together.
    injection_budget_per_s: float = 1.2
    # Fatigue accrues from sustained load: per second, fatigue += rate * (alarm + anger + curious activation).
    # With feelings v2 (doc 02, AETHER_FEELINGS_V2) curiosity is left out: curiosity never builds fatigue.
    fatigue_accrual_rate: float = 0.002
    # Doc 02 (feelings v2): when curiosity rises, fatigue falls by this share of the rise (never below 0); when fatigue
    # rises, curiosity falls by this share of the rise, never below her resting level. Master kept both shares and that
    # floor as final on 8 Dec 2026; still untested against the scenario tests.
    curious_eases_fatigue: float = 0.5
    fatigue_dampens_curious: float = 0.5


class IrisConfig(BaseModel):
    tau_open: float = 0.22          # widest aperture (exploratory)
    tau_locked: float = 0.60        # narrowest aperture (target-lock)
    # Overload blend weights (sum to 1).
    w_emotion: float = 0.45
    w_memory: float = 0.35
    w_resurface: float = 0.20
    # Smoothing: closes fast, reopens slowly (hysteresis). Per-second rates.
    attack_per_s: float = 0.8
    release_per_s: float = 0.05
    ramp_lo: float = 0.35           # overload below this: iris fully open
    ramp_hi: float = 0.80           # overload above this: iris fully locked
    memory_capacity: int = 7
    resurface_window_s: float = 10.0
    resurface_norm: int = 5         # this many resurfacings in the window counts as full load
    # Loop guard for memory affect injection.
    refractory_s: float = 20.0      # a node cannot inject again this soon
    habituation_window_s: float = 120.0
    habituation_factor: float = 0.5  # gain multiplier per recent injection of the same node


class CueRule(BaseModel):
    """If the appraised state of mind says `states` with probability >= min_prob while `channel`
    is active, the cue fires (converting emotion via ChemistryConfig.transformations)."""
    cue: str
    states: List[str]
    min_prob: float
    channel: str
    min_activation: float


class AppraiserConfig(BaseModel):
    temperature: float = 0.02        # softmax temperature over prototype cosines
    hz: float = 4.0                  # background ticks per second (embedding only when the window changed)
    neutral_margin: float = 0.12     # top probability must exceed this, otherwise the window reads as neutral
    phasic_gain: float = 0.9         # response to the change in a state's probability
    sustain_gain_per_s: float = 0.02  # gentle continued pull while a state stays high
    # What she appraises is in mind only while it is fresh: the continued pull halves this often after the window was
    # last set, as a memory in her working buffer does (mind/resonance.py ACTIVATION_HALF_LIFE). Without it her last
    # thought before a rest (on guilt and a "fatigue loop") held fatigue at 0.70 for 13 hours, so she rested on and on
    # and never thought again (2026-12-12).
    window_half_life_s: float = 45.0
    ema_rate_per_s: float = 0.6      # how fast the expected state follows the appraised one
    # What she expects wears off too, but only after a long quiet: when something new comes, the expectation left by
    # the last window relaxes toward no expectation by this half-life, counted from expect_after_s after that window.
    # Without it the same feeling coming back hours later barely moved her (sadness 0.004 against 0.43 the first
    # time), because she still expected the last thought she had then. The first half hour does not count, so a talk,
    # a train of thought and a chain taken up after a rest (rest 600 s, wander gap 1200 s) feel as they did; with no
    # grace a tiring topic tired her out again after one thought of every chain (2026-12-12).
    expect_after_s: float = 1800.0
    expect_half_life_s: float = 600.0
    cue_cooldown_s: float = 10.0
    max_memory_gists: int = 3
    gist_chars: int = 120
    cue_rules: List[CueRule] = Field(default_factory=lambda: [
        CueRule(cue="SAFE", states=["cathartic_relief", "relational_warmth", "equanimous_groundedness"],
                min_prob=0.35, channel="alarm", min_activation=0.2),
        CueRule(cue="RESOLVED", states=["technical_mastery", "cathartic_relief"],
                min_prob=0.30, channel="friction", min_activation=0.2),
        CueRule(cue="INSIGHT", states=["technical_mastery", "awe_transcendence"],
                min_prob=0.30, channel="confusion", min_activation=0.2),
        CueRule(cue="COMFORT", states=["relational_warmth", "cathartic_relief"],
                min_prob=0.30, channel="sadness", min_activation=0.15),
        CueRule(cue="REPAIRED", states=["technical_mastery", "cathartic_relief"],
                min_prob=0.30, channel="contrition", min_activation=0.2),
    ])


class MemoryConfig(BaseModel):
    mass_min: float = 0.2
    mass_max: float = 10.0
    mass_decay_per_h: float = 0.045
    # Remembered emotion deteriorates slowly, heavier situations more slowly, and never vanishes.
    charge_decay_per_h: float = 0.02
    charge_floor_fraction: float = 0.25   # a memory keeps at least this share of its charge
    rumination_eta: float = 0.35
    reconsolidation_rate: float = 0.15
    dedup_cosine: float = 0.92
    # Doc 03 (AETHER_CHAINS_MEMORY): each recall adds mass / (1 + recall_diminish * times already recalled), so walking
    # her memories does not keep inflating the same few (three clock memories held 39% of recalls). First guess.
    recall_diminish: float = 0.1


class WriterConfig(BaseModel):
    """When a stretch of conversation counts as a finished episode worth distilling."""
    idle_s: float = 90.0         # quiet this long after the last event: the episode has ended
    min_events: int = 2          # one exchange (his words and her reply) can be worth keeping; the distiller decides
    max_events: int = 20         # an episode never grows past this before being distilled
    retry_s: float = 60.0        # wait this long before retrying after the model failed


class IntrospectionConfig(BaseModel):
    """Looking back over all her memories at once (mind/introspection.py)."""
    every_h: float = 20.0          # at most about once a day
    retry_h: float = 1.0           # after no model answered
    min_memories: int = 10         # fewer episodes than this is too little life to look back on
    min_new: int = 5               # episodes made since the last look back, before the next one
    prompt_chars: int = 120_000    # the memories she is shown (about 30k tokens); past this the weightiest are kept
    story_chars: int = 600         # one episode as she sees it
    wildcards: int = 3             # when not everything fits, this many left-out memories are added at random
    group_percentile: float = 90.0  # two memories belong together when closer than this share of all pairs
    neighbours: int = 2            # "brings to mind": the closest memories outside its own group
    min_rests_on: int = 2          # a reflection must rest on at least this many lived (not reflected) memories
    max_reflections: int = 4
    max_questions: int = 2


class SocialConfig(BaseModel):
    """Restraint, doubt and asking (mind/social.py). Times are wall-clock seconds: a promise not to pester the owner
    'today' is about the owner's day, not the mind's tempo."""
    # How sure the reader must be that an utterance asks Aether to talk less or more (cosine of the best examples,
    # minus the best neutral example).
    directive_margin: float = 0.03                   # 0.04 missed 3 of 11 held-out requests; 0.02 let a neutral line through
    answer_margin: float = 0.03
    top_k: int = 3                                   # a class scores the mean of its k closest examples
    restraint_push: float = 0.75                     # how much a "talk less" request raises restraint
    restraint_tau_s: Dict[str, float] = Field(default_factory=lambda: {
        "moment": 15 * 60.0, "unspecified": 60 * 60.0, "today": 6 * 3600.0, "until_told": 72 * 3600.0})
    complaint_keep: float = 0.2                      # a complaint about silence keeps this share of restraint
    justified_within_s: float = 24 * 3600.0          # a directive this recent makes the silence feel justified
    justified_min_level: float = 0.05
    confirm_complaint_from: float = 0.30             # at this restraint, a line leaning toward a complaint is put to the LLM
    max_speak_threshold: float = 0.95                # restraint raises the speak threshold toward this
    unsure_low: float = 0.30                         # below this p(speak) the gate is sure it was not addressed
    wait_window_s: float = 20.0                      # how long a doubt stays open for the next utterance
    answer_window_s: float = 30.0                    # how long a clarifying question waits for its answer
    ask_max_restraint: float = 0.30                  # above this restraint Aether never asks
    ask_per_hour: int = 3
    ask_min_resonance: float = 0.55                  # a question needs a memory this close to what was said
    hurt: Dict[str, float] = Field(default_factory=lambda: {"sadness": 0.15})
    irritated: Dict[str, float] = Field(default_factory=lambda: {"friction": 0.20, "anger": 0.08, "sadness": 0.05})
    contrite: Dict[str, float] = Field(default_factory=lambda: {"contrition": 0.20})


class BehaviourRule(BaseModel):
    """One row of the behaviour list (doc 02): when `signal` is at least `min`, she tends to `action`.
    Signals: any chemistry channel (its activation above resting level), "doubt", "unease" or "aha"."""
    name: str
    signal: str
    min: float
    action: str
    tends_to: str
    cooldown_s: float = 600.0


class FeelingsConfig(BaseModel):
    """Feelings and behaviours (design doc 02, mind/feelings.py). Switch: AETHER_FEELINGS_V2=0. All numbers are first
    guesses; none has been tuned against her real days yet."""
    # Every LLM turn costs a little effort. Cheap signals only: no model is asked anything to compute them.
    reply_turn: Dict[str, float] = Field(default_factory=lambda: {"fatigue": 0.02})
    thought_step: Dict[str, float] = Field(default_factory=lambda: {"fatigue": 0.03})
    # Surfacing alone is no reward: each memory that surfaces costs a little effort (its own remembered feeling is
    # already added by resonance). Curiosity is not raised by surfacing.
    per_surfaced_memory: Dict[str, float] = Field(default_factory=lambda: {"fatigue": 0.01})
    # Overseer verdicts (doc 01). Only "progress" and "no_progress" on chains, and "connects" on memory pairs, move her.
    no_progress: Dict[str, float] = Field(default_factory=lambda: {"fatigue": 0.15})
    progress: Dict[str, float] = Field(default_factory=lambda: {"curious": 0.15})
    aha: Dict[str, float] = Field(default_factory=lambda: {"curious": 0.30, "pride": 0.10})
    aha_window_s: float = 60.0          # the "aha" signal stays up this long after a confirmed connection
    topic_change_fatigue_factor: float = 0.5
    # Doubt: longer-lived than confusion (which fades in about 45 s).
    doubt_tau_s: float = 1800.0
    doubt_if_contradicts: float = 0.30  # a judged chain whose thoughts contradict a memory (Jev's answer >= 0.5)
    doubt_if_unsupported: float = 0.20  # a judged chain whose thoughts do not rest on what she had (answer < 0.5)
    doubt_if_stuck: float = 0.15        # uncertainty lingered long enough to fire STUCK
    # Lingering uncertainty: confusion at least this far above rest for this long fires the STUCK cue.
    stuck_confusion: float = 0.15
    stuck_after_s: float = 20.0
    stuck_cooldown_s: float = 60.0
    tick_s: float = 1.0
    behaviours: List[BehaviourRule] = Field(default_factory=lambda: [
        BehaviourRule(name="doubt", signal="doubt", min=0.5, action="reminisce_and_recheck",
                      tends_to="Reminisce and re-check what she said"),
        BehaviourRule(name="rush of curiosity", signal="aha", min=1.0, action="mark_idea_or_interrupt",
                      tends_to="Mark an idea, or interrupt the owner", cooldown_s=60.0),
        BehaviourRule(name="high fatigue", signal="fatigue", min=0.6, action="stop_digging_then_ask_or_rest",
                      tends_to="Stop digging, then ask or rest"),
        BehaviourRule(name="nagging unease", signal="unease", min=0.25, action="return_to_open_promise",
                      tends_to="Return to an open promise"),
    ])


class ChainsConfig(BaseModel):
    """Chains and wandering (doc 03) and reshaping memory (doc 04): core/conscious_heartbeat.py, mind/chains.py,
    mind/reshaping.py. Switch: AETHER_CHAINS_MEMORY=0. Every number is a first guess (assumed), none tuned."""
    review_at: int = 3                  # the old step limit is now a review point: continue, pause or stop
    hard_cap: int = 8                   # never more steps than this in one chain, whatever she feels
    stop_fatigue: float = 0.6           # at the review point, this much fatigue ends the chain
    rest_s: float = 600.0               # "stop digging, then rest": no new chain for this long
    wander_gap_s: float = 1200.0        # at least this long between the starts of chains she wasn't given material for
    retake_after_s: float = 3600.0      # a paused chain is an open thread to retake after this long
    max_retakes: int = 3                # an open thread is retaken at most this often without new material
    seed_memory_window: int = 20        # a memory that started one of her last N chains isn't a wandering start again
    summary_mass: float = 1.5           # her summaries weigh more than a fresh memory (1.0)
    summary_tokens: int = 1500
    # Doc 04: guilt when she finds she was wrong. OWN_ERROR turns anger into contrition, this adds contrition, and once
    # the memory is corrected REPAIRED turns part of it into pride and equanimity: the feeling settles, the lesson stays.
    guilt: Dict[str, float] = Field(default_factory=lambda: {"contrition": 0.35})


class TwoMindsConfig(BaseModel):
    """Two minds (design doc 06, mind/two_minds.py): the conversation mind replies fast, the inner mind thinks on what the
    conversation hands it and may speak up. Switch: AETHER_TWO_MINDS=0. Every number is a first guess (assumed)."""
    present_s: float = 1800.0           # Master spoke within this long: he is around, so speaking up can reach him
    interrupt_drive: float = 0.25       # the feeling behind speaking up must be at least this strong
    interrupts_per_hour: int = 3        # she speaks up unprompted at most this often
    answer_wait_s: float = 30.0         # the browser says within this long whether it played; otherwise not heard
    watch_after_spoke_s: float = 120.0  # how long after speaking up his reaction is watched
    shorter_ratio: float = 0.5          # his next words shorter than this share of his usual count as "shorter"
    interrupt_push: float = 0.6         # how much one uncomfortable moment raises her tendency to hold back there
    interrupt_ease: float = 0.5         # a welcome one keeps this share of it
    interrupt_tau_s: float = 3 * 86400.0  # the tendency fades over days: narrow and revisable, not a rule
    interrupt_hold: float = 0.5         # at this tendency in a similar moment she holds back
    context_cosine: float = 0.6         # how close a moment must be to an earlier one to count as similar
    speak_tokens: int = 300


class ComposureConfig(BaseModel):
    """Shared body, per-person held feelings and slow guest residue (mind/composure.py)."""
    residue_half_life_s: float = 21600.0
    return_gain: float = 0.5
    return_after_s: float = 300.0
    residue_channels: Tuple[str, ...] = (
        "anger", "friction", "alarm", "pain", "sadness", "contrition", "bonding",
    )
    prune_below: float = 0.01
    residue_for_owner: bool = False


class MindConfig(BaseModel):
    chemistry: ChemistryConfig = Field(default_factory=ChemistryConfig)
    iris: IrisConfig = Field(default_factory=IrisConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    appraiser: AppraiserConfig = Field(default_factory=AppraiserConfig)
    writer: WriterConfig = Field(default_factory=WriterConfig)
    social: SocialConfig = Field(default_factory=SocialConfig)
    introspection: IntrospectionConfig = Field(default_factory=IntrospectionConfig)
    feelings: FeelingsConfig = Field(default_factory=FeelingsConfig)
    chains: ChainsConfig = Field(default_factory=ChainsConfig)
    two_minds: TwoMindsConfig = Field(default_factory=TwoMindsConfig)
    composure: ComposureConfig = Field(default_factory=ComposureConfig)


DEFAULT = MindConfig()
