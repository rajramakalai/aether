"""
Hand-written training utterances for the addressing gate (mind/gate.py).

Labels:  speak   = said to Aether, who should answer aloud
         observe = said to other people, to a screen, to oneself, about Aether, or a request to be quiet
         note    = a memo to keep silently
Each utterance is used in two contexts: `cold` (Aether has not spoken for a while) and `recent` (Aether spoke a
few seconds ago). Context matters: "yes, go ahead" answers Aether only if Aether just spoke.

These were written by hand (English and romanised Tamil/Tanglish), not recorded from real rooms, so accuracy on
them is an upper bound. Held-out phrasing lives in tests/heldout_addressing_set.py; never train on that file.
"""
from typing import List, Tuple

# Said to Aether without using its name, in any context.
SPEAK_ANY = [
    "what's the status of the deployment", "can you check the logs for me", "could you summarize this thread",
    "what time is my meeting tomorrow", "how much memory is the server using", "is the build passing right now",
    "run the tests again", "remind me what we decided about nginx", "open the dashboard", "why did the trading agent stop",
    "do you remember the websocket issue", "give me a quick summary of today", "what do you think about this approach",
    "show me the last error", "pause the music", "tell me about the embedding benchmark", "how many memories do you have",
    "what is the weather like in chennai", "is the gpu busy", "search for the latest release notes",
    "explain how the iris works", "what did I ask you yesterday", "how is the heartbeat doing", "check disk space on the vm",
    "which model are you running", "summarise my unread emails", "what's on my calendar this afternoon",
    "do you think this is a good idea", "can you explain that again", "find the file where the orb is drawn",
    "how are you feeling right now", "what are you thinking about", "tell me something interesting",
    "is the websocket fixed", "read the error out to me", "what's the price of nvidia right now",
    "how long has the server been up", "write a short reply to that message", "translate that into tamil",
    "what was the lesson from the friday deploy",
    # Tanglish
    "deploy status enna", "indha logs check pannu", "innaiku meeting eppo", "server ok va nu paaru", "athu ennanu sollu",
    "oru summary kudu", "nee enna nenaikira", "build pass aagiducha", "memory evlo use aagudhu", "enakku oru help pannu",
    "inniku weather eppadi irukku", "andha error ennanu padichu sollu", "nethu naan ennanu kettein", "unakku ninaivu irukka andha websocket problem",
    "konjam music pause pannu", "indha code ennanu explain pannu", "gpu busy ah irukka", "innaiku enna pannanum sollu",
]

# Said to Aether only because Aether has just spoken (answers, follow-ups, acknowledgements).
SPEAK_RECENT_ONLY = [
    "yes go ahead", "no stop", "okay thanks", "tell me more", "why", "and the second one", "what about the logs",
    "that's wrong", "make it shorter", "continue", "ok do it", "yes please", "no not that one", "sounds good, do that",
    "wait, say that again", "right, and then", "interesting, go on", "hmm, are you sure", "yes that's the one",
    "perfect, thank you", "no, the other file", "can you do that now", "and what happened after that",
    "sari sollu", "aama pannu", "venaam nirthu", "innum konjam sollu", "adhu thappu", "seri nandri", "aamaa adhe dhaan",
    "ippo pannu", "appuram enna aachu", "illa illa vera file", "sari seri, mudinjadha",
]

# Said to other people, to media, to oneself, about Aether, or telling Aether to hold its tongue.
OBSERVE_ANY = [
    "dinner is ready come and eat", "did you finish your homework", "pass me the salt please", "can you close the door",
    "where are my keys", "i'll be home by seven", "what do you want for lunch", "mom is calling you", "turn off the tv",
    "how was school today", "happy birthday to you", "breaking news the central bank has announced", "and now the weather for tomorrow",
    "welcome back to the show", "this episode is sponsored by", "stay tuned we will be right back",
    "aether is quite slow today", "i think the assistant misheard me", "it keeps answering the wrong question",
    "let me ask ravi about the deploy", "yes sir i will send the report by evening", "can you hear me on the call",
    "hmm where did i put that", "okay let me think about this", "i'm not talking to you", "don't speak now",
    "no need to speak", "be quiet for a while", "just listen quietly", "i was talking to my wife",
    "can you move your car please", "are you coming to the meeting", "he said the release is delayed",
    "did you see the match last night", "let's order pizza tonight", "who left the lights on", "good night see you tomorrow",
    "the client wants the demo on monday", "i will call you back in ten minutes", "what a beautiful day",
    "she asked me to talk to the landlord", "thanks for coming everyone", "please take a seat",
    "i think the system is thinking about something", "do not interrupt me while i am on the phone",
    # Tanglish
    "saapadu ready vaanga", "homework mudichitiya", "keys enga irukku", "tv off pannu", "innaiku school eppadi irundhuchu",
    "amma kupdranga", "tea sapdlaama", "naan unkitta pesala", "pesa vendam", "konjam neram amaidhiya iru",
    "papa nalla irukkingala", "enna pandreenga", "late aagum nu sollitten", "avar nalaiku varuvaar", "vaanga ukkaarunga",
    "ennoda phone enga", "inniku office poganum", "adhu avanga pesara vishayam", "nee yaarta pesara", "ethukku ivlo kovam",
    "aether kitta pesala athu vera vishayam", "indha system konjam slow ah irukku nu ravi sonnaar",
]

# A memo to keep silently.
NOTE_ANY = [
    "remember to renew the domain on friday", "take a note buy milk tomorrow", "note this down call the plumber",
    "don't forget the dentist at five", "remind me to push the fix tonight", "add to my todo review the pull request",
    "write this down the invoice number is four two seven", "make a note that the api quota resets at midnight",
    "keep in mind that ravi prefers email", "save this idea try torch compile on the embedder",
    "i need to remember that the vm restarts on sunday", "put on my list book the flight to chennai",
    "jot down groceries rice dal and oil", "remind me to water the plants in the evening",
    "note to self backup the database before the upgrade", "i should not forget to rotate the keys",
    # Tanglish
    "naalaikku bank pogaanum maranthudaatha", "milk vaanganum note pannu", "friday domain renew pannanum remind pannu",
    "indha idea ah ezhuthi vechuko", "naalaikku morning dentist nu gnabagam vechuko", "electricity bill katanum maranthudaadhe",
    "oru vishayam note pannu andha server password maathanum", "list la add pannu rice paruppu ennai",
]

# Added after a real failure: a plain "do you ..." question and a rambling speech-to-text reply were misjudged.
SPEAK_ANY += [
    "do you have a sense of the time", "do you know what day it is today", "do you know how long that will take",
    "do you have any idea why it failed", "do you have access to my calendar", "are you able to check the server",
    "have you looked at the logs yet", "how many tasks have you finished", "what have you been working on",
    "how are things on your side",
]
SPEAK_RECENT_ONLY += [
    "doing good thank you like uh it has been a long week by the way do you have a sense of how things are going",
    "well uh I am fine I guess just tired anyway what do you think we should do next", "yes yes that question was for you",
    "no no I was asking you not him", "uh huh I see so what happens if it fails", "fine thanks, by the way can you check the time",
]
OBSERVE_ANY += [
    "so uh yesterday we went to the market and like the vegetables were so expensive can you believe it",
    "anyway the plumber said he will come on saturday so we should keep the bathroom free",
]


# Things Aether might have just said; paired at random with the "recent" rows so the gate learns from varied context.
AGENT_TURNS = [
    "The deployment finished and all tests passed.", "I found three errors in the logs. Want me to list them?",
    "The build is still running, about two minutes left.", "Your meeting with Ravi starts at four.",
    "I saved that note about the domain renewal.", "The GPU is at forty percent and the temperature is normal.",
    "I'm not sure about that one, should I search for it?", "Yes, I remember the websocket issue from last week.",
    "The embedding benchmark ran in seventy milliseconds per call.", "I can open the dashboard if you like.",
    "That file is in the Aether folder, under mind.", "Nginx restarted without errors.",
    "Here's a short summary of today: two deploys and one failed test.", "I turned the music down for you.",
    "The trading agent paused because the data feed dropped.", "I can draft that reply now. Shall I?",
    "Disk usage on the VM is at sixty one percent.", "I'm feeling calm, a little curious about the new model.",
]


def examples_with_agent(seed: int = 5) -> List[Tuple[str, str, int, str]]:
    """(text, label, recent, what Aether last said or ''): `examples()` with a varied Aether sentence on the recent rows."""
    import random
    rng = random.Random(seed)
    return [(t, lab, rec, rng.choice(AGENT_TURNS) if rec else "") for t, lab, rec in examples()]


def examples() -> List[Tuple[str, str, int]]:
    """(text, label, recent) rows: every utterance appears in the contexts where its label holds."""
    rows: List[Tuple[str, str, int]] = []
    for t in SPEAK_ANY:
        rows += [(t, "speak", 0), (t, "speak", 1)]
    for t in SPEAK_RECENT_ONLY:
        rows += [(t, "speak", 1), (t, "observe", 0)]
    for t in OBSERVE_ANY:
        rows += [(t, "observe", 0), (t, "observe", 1)]
    for t in NOTE_ANY:
        rows += [(t, "note", 0), (t, "note", 1)]
    return rows
