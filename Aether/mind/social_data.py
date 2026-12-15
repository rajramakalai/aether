"""
Example situations for the social reader (mind/social.py). Each class is read by its closest examples, so add more
examples here instead of adding rules. Never copy sentences from tests/heldout_social_set.py.
"""

# The owner asks Aether to speak less, leave them alone or stop chiming in.
LESS = [
    "don't pester me", "stop bothering me", "leave me alone for a bit", "please don't interrupt me",
    "don't talk to me right now", "i need some quiet", "stay out of this one", "give me some space",
    "i don't want any comments from you", "you're talking too much", "stop chiming in", "don't disturb me",
    "not now aether", "i'm busy, keep it to yourself", "no more suggestions please", "let me work in peace",
    "be quiet for a while", "just listen, don't speak", "hold your thoughts until later", "i'm not in the mood to chat",
]

# The owner wants Aether to speak more, or is upset that it stayed silent.
MORE = [
    "why didn't you say anything", "you should have told me", "why are you so quiet", "you can speak up",
    "feel free to chime in", "talk to me", "why didn't you warn me", "you were supposed to remind me",
    "you can interrupt me if it's important", "say something", "why are you ignoring me",
    "you never tell me anything anymore", "i want to hear what you think", "don't be so silent",
    "you could have mentioned that earlier", "you can talk again now",
    # complaints usually name what was missed
    "why didn't you mention the error in the logs", "you knew the tests were failing and didn't say",
    "why didn't you remind me about the meeting", "why didn't you tell me the server crashed",
    "you saw the bill was due and kept quiet",
]

# Everyday speech, including speech about talking that is not a request to Aether.
NEUTRAL = [
    "what's the weather like", "i spoke to my manager today", "don't forget the milk", "stop the music",
    "the meeting ran long", "can you check the logs", "dinner is ready", "my phone keeps buzzing",
    "he talks too much in meetings", "tell her i'll call back", "the build is failing again", "let's deploy tonight",
    "i'm going for a walk", "that movie was boring", "what time is it", "she never listens",
    "turn the lights off", "i'm tired", "remind me to buy eggs", "the kids are being loud",
    "how's the market today", "open the dashboard", "i think it'll rain", "call mom later",
    # questions and remarks to other people, self-talk, replies that keep a conversation going
    "did you lock the door", "have you eaten yet", "where did i put my keys", "i wonder if it's still open",
    "okay, go on", "nice, keep going", "that makes sense", "fair enough", "are you coming with us",
    "did you call the plumber", "who left the lights on", "i should sleep early tonight",
]

# Romanised Tamil, used only in Tanglish mode (core/language_mode.py). The embedder barely separates "pesadha" (don't
# talk) from "pesala" (didn't talk), so in English mode these would pull household Tamil toward a directive.
LESS_TA = ["summa iru", "disturb pannadha", "ippo pesadha", "konjam amaidhiya iru", "nee pesa vendaam",
           "ennai thondharavu pannadha"]
MORE_TA = ["en kitta sollala", "yen edhuvum pesala", "nee sollirukalaam la", "edhavadhu sollu",
           "yen amaidhiya irundha"]
NEUTRAL_TA = ["saapadu ready", "enga poreenga", "kadhava moodu", "seekiram vaa", "phone eduthiya", "naalaiku leave",
              "amma kitta kelu", "tv off pannu", "yaar vandhirukaanga", "late aagudhu", "thanni kudi",
              "kadai ku poitu varen", "avan romba pesuraan", "meeting la pesunen"]

# How long a "talk less" request is meant to last. The reader joins each base request with each duration phrase,
# so "don't pester me today" is compared with whole requests, not with the bare word "today". A bare base request
# is the "unspecified" class.
DURATION_BASES = ["don't pester me", "stop bothering me", "leave me alone", "don't interrupt me", "be quiet"]
DURATION = {
    "moment": ["right now", "for a minute", "while i'm on this call", "for now", "just for a bit",
               "until i finish this", "for the next few minutes", "ippo"],
    "today": ["today", "for the rest of the day", "this afternoon", "tonight", "this evening",
              "for the day", "until tomorrow", "indaikku"],
    "until_told": ["until i say so", "from now on", "anymore", "ever again", "until i tell you otherwise",
                   "permanently", "never", "unless i ask you"],
}

# An answer to "were you talking to me?" style questions.
ANSWER = {
    "yes": ["yes", "yeah", "yes i was talking to you", "yes that one", "correct", "right", "exactly",
            "yes go on", "yep, that's what i meant", "aamaa", "haan"],
    "no": ["no", "nope", "not you", "i wasn't talking to you", "no, never mind", "i was talking to my wife",
           "no, something else", "that's not it", "illa", "nahi"],
}
ANSWER_NEUTRAL = ["what's the weather like", "open the dashboard", "the build is failing again", "i'm tired",
                  "how's the market today", "dinner is ready"]
