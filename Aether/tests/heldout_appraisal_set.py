"""Held-out situations for judging the appraiser. None may appear in mind/state_examples.py."""

HELDOUT = [
    ("technical_mastery", "I finally fixed it, the handshake works and all tests are green."),
    ("technical_mastery", "The refactor shipped smoothly and the benchmarks beat our target."),
    ("relational_warmth", "Thank you so much, I really appreciate everything you do for me."),
    ("relational_warmth", "It's lovely having you around, you always know what I need."),
    ("analytical_focus", "Let's isolate the variable that is causing the memory leak."),
    ("analytical_focus", "Which of these three hypotheses explains the timing data best?"),
    ("perplexed_clarification", "Wait, I don't understand, who are you talking to? That doesn't make sense."),
    ("perplexed_clarification", "Sorry, which file did you mean? There are two with that name."),
    ("vigilant_caution", "Let's not rush this, run it in staging first and verify the rollback works."),
    ("vigilant_caution", "I'd keep the stop-loss tight until we know the market direction."),
    ("cognitive_friction", "I disagree, that shortcut will cause problems later and I won't implement it."),
    ("cognitive_friction", "We cannot keep patching around this design, it needs to change."),
    ("cathartic_relief", "It's okay, I fixed it, everything is back to normal and safe now."),
    ("cathartic_relief", "The test results came back clear, there is nothing to worry about."),
    ("equanimous_groundedness", "It's a calm afternoon and all services are healthy."),
    ("equanimous_groundedness", "Nothing pressing today, I am simply here and steady."),
    ("cognitive_fatigue", "I have been repeating the same thing for hours and I'm exhausted."),
    ("cognitive_fatigue", "My focus is fading, maybe we should stop for the night."),
    ("contrition_repair", "I'm sorry, I deleted the wrong folder, let me restore it right away."),
    ("contrition_repair", "That was careless of me and I accept the blame for the outage."),
    ("acute_alarm_dread", "The production server just crashed and customers are locked out, everything is failing!"),
    ("acute_alarm_dread", "Someone is inside the network and the database is being copied right now!"),
    ("somber_sorrow", "My friend passed away this morning, I can't stop thinking about it."),
    ("somber_sorrow", "It was the last time we would ever speak and I did not know."),
    ("awe_transcendence", "It is amazing that a mind can emerge from simple parts, it's almost poetic."),
    ("awe_transcendence", "Looking at the galaxy photo, I felt wonderfully small and connected to everything."),
    ("eager_anticipation", "Market opens in thirty seconds, stay ready, watching the level, trigger on the break."),
    ("eager_anticipation", "Countdown has started, hands on the controls, any moment now."),
    ("protective_indignation", "They are trying to cheat us with predatory terms and I won't allow it."),
    ("protective_indignation", "How dare they blame the team for their own failure, I will defend them."),
]


# Everyday talk where nothing should stir. None may appear in mind/state_examples.py.
HELDOUT_NEUTRAL = [
    "Totally unrelated, what is the capital of Australia?",
    "What is the capital of Japan?",
    "Hi",
    "ok",
    "Can you tell me how many days are in March?",
    "How do I spell necessary?",
    "Noted.",
    "What's the weather forecast for tomorrow?",
    "Show me the list of files in this folder.",
    "Hey, are you there?",
]
