"""Held-out phrasing for the addressing gate. Never train on this file. (text, recent, expected_label)"""

HELDOUT = [
    # said to Aether
    ("how many thoughts did you have overnight", 0, "speak"), ("is the nginx config still broken", 0, "speak"),
    ("please look up the docs for llama cpp", 0, "speak"), ("what should I do about the failing test", 0, "speak"),
    ("could you draft an email to the recruiter", 0, "speak"), ("do you know why the orb turned red", 0, "speak"),
    ("list my open tasks", 0, "speak"), ("what's your opinion on the new model", 0, "speak"),
    ("is anything wrong with the trading agent", 0, "speak"), ("tell me how the memory tree works", 0, "speak"),
    ("andha deploy fail aanadhu ethanaala", 0, "speak"), ("innaiku enna task pending", 0, "speak"),
    ("oru quick update sollu", 0, "speak"), ("server la ethavadhu problem irukka", 0, "speak"),
    ("yeah that makes sense", 1, "speak"), ("not quite, try again", 1, "speak"), ("ok and what next", 1, "speak"),
    ("good point, continue", 1, "speak"), ("no wait, I meant the other server", 1, "speak"),
    ("sari adhu podhum nandri", 1, "speak"), ("seri aprom enna pannalam", 1, "speak"), ("illa adhu vendaam", 1, "speak"),
    # to people, media, oneself, about Aether, quiet requests
    ("honey the food is getting cold", 0, "observe"), ("can you grab my charger from the bedroom", 0, "observe"),
    ("did you take your medicine", 1, "observe"), ("the traffic was terrible this morning", 0, "observe"),
    ("and that wraps up tonight's news", 0, "observe"), ("subscribe to the channel for more videos", 0, "observe"),
    ("hmm I wonder where I left my glasses", 0, "observe"), ("ravi says aether keeps interrupting him", 0, "observe"),
    ("hold on I'm on a call", 1, "observe"), ("shh the baby is sleeping", 0, "observe"),
    ("we need to leave in five minutes", 1, "observe"), ("what time is the movie", 0, "observe"),
    ("ok let me think", 1, "observe"), ("sorry I wasn't talking to you", 1, "observe"),
    ("please stay silent for the next hour", 0, "observe"), ("tell your brother to come down", 0, "observe"),
    ("papa saapida vaanga", 0, "observe"), ("amma enga irukkanga", 0, "observe"), ("tv sound konjam kammi pannunga", 0, "observe"),
    ("naan pesumbodhu nee pesadha", 0, "observe"), ("avanga ennai call pannanga", 1, "observe"),
    ("yaaru phone la", 0, "observe"), ("late aagidum seekiram vaa", 1, "observe"),
    # memos
    ("please remember I have to call the bank on tuesday", 0, "note"), ("note that the demo is at three", 0, "note"),
    ("make sure I do not forget the passport", 0, "note"), ("add buy batteries to my list", 0, "note"),
    ("keep a note that the wifi password changed", 0, "note"), ("remind me about the invoice next week", 0, "note"),
    ("naalaiku bank call pannanum nu note pannu", 0, "note"), ("passport edukanum maranthudaadhe nu ezhuthi vechuko", 0, "note"),
    ("batteries vaanganum list la podu", 0, "note"), ("andha invoice patri gnabagam paduthu", 0, "note"),
]
