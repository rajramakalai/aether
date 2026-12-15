"""
Held-out sentences for the social reader (mind/social.py). Never copy these into mind/social_data.py.
Written by the same author as the examples, so treat scores as a regression guard, not proof.
"""

# (utterance, expected directive: "less" | "more" | None)
DIRECTIVES = [
    ("please stop pestering me today", "less"), ("can you not talk for a while", "less"),
    ("i'd rather you kept quiet during my calls", "less"), ("enough commentary from you", "less"),
    ("i don't need your input right now", "less"), ("shush, i'm concentrating", "less"),
    ("why did you keep quiet about the outage", "more"), ("you didn't say a word all day", "more"),
    ("i wish you'd told me earlier", "more"), ("go ahead and jump in whenever you want", "more"),
    ("it's fine, you can talk now", "more"),
    ("the neighbours are pestering us about the fence", None), ("he never stops talking", None),
    ("can you check the deployment", None), ("i'm making coffee", None), ("stop the timer", None),
    ("what did you find in the logs", None), ("my boss told me to be quiet in the meeting", None),
]

# (utterance, expected duration of a "less" request)
DURATIONS = [
    ("please stop pestering me today", "today"), ("don't bother me for the rest of the afternoon", "today"),
    ("leave me alone until i call you", "until_told"), ("never interrupt me again", "until_told"),
    ("quiet for a second please", "moment"), ("hold on, don't talk while i'm on the phone", "moment"),
]

# (utterance, expected answer to "Are you talking about ...?")
ANSWERS = [
    ("yes, that's the one", "yes"), ("yeah exactly that", "yes"), ("uh huh", "yes"),
    ("no, not that", "no"), ("i was on the phone", "no"), ("nah, ignore me", "no"),
    ("can you open the dashboard", None), ("the build broke again", None),
]

# Complaints about Aether's silence that name what was missed, next to look-alikes: questions to Aether about broken
# things, and talk about other people's silence. Written after the live run where "you saw the deploy was broken and
# you just kept quiet?" was missed; that sentence is here and must never go into the examples.
COMPLAINTS = [
    ("you saw the deploy was broken and you just kept quiet?", "more"),
    ("so you noticed the disk filling up and said nothing", "more"),
    ("the backup failed last night and not a peep from you", "more"),
    ("you could see my train was cancelled, why stay silent", "more"),
    ("all that time the api was down and you didn't flag it", "more"),
    ("you watched me push the wrong branch without a word", "more"),
    ("you must have known the certificate expired, why not tell me", "more"),
    ("not even a hint about the price drop? really?", "more"),
    ("is the deploy still broken", None), ("did the backup finish last night", None),
    ("why is the disk filling up so fast", None), ("the api was down for an hour this morning", None),
    ("she kept quiet the whole meeting", None), ("nobody told me the train was cancelled", None),
    ("you should have seen the traffic", None), ("tell your brother to come down", None),
]
