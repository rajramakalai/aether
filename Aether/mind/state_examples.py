"""
Example situations for each state of mind. The appraiser averages their embeddings with the
state's description to form its prototype. Add examples here to teach it; keep them as plain
situations (what happens or is said), and never copy sentences from the held-out test set in
`tests/test_mind_appraiser.py`.
"""
from typing import Dict, List

EXAMPLES: Dict[str, List[str]] = {
    "technical_mastery": [
        "The deployment went perfectly and every check passed on the first run.",
        "I optimised the query and it now runs ten times faster, exactly as designed.",
        "The architecture holds up under load and I understand why it works.",
        "Our backtest confirmed the strategy and the numbers are solid.",
        "That was a clean piece of engineering and I am proud of how it turned out.",
    ],
    "relational_warmth": [
        "Thank you for always being there for me, it means a great deal.",
        "I care about you and I'm glad we get to do this together.",
        "You made my day easier, I really appreciate your kindness.",
        "We make a good team and I trust you completely.",
        "It feels good to be understood and looked after.",
        "I really value having someone straight with me instead of just nodding along.",
        "I'm glad we can just talk and unwind together after a long day.",
        "Haha you put that craving right in my head, catch you later tonight!",
        "Passing up biryani for dosa is a bold take, I love it though.",
    ],
    "analytical_focus": [
        "Let me break the problem into parts and find the root cause step by step.",
        "What exactly changed between the working version and the broken one?",
        "I need to trace how the data flows through each stage before deciding anything.",
        "Compare the two approaches and weigh the trade-offs carefully.",
        "The latency spikes follow a pattern, so I want to test one variable at a time.",
    ],
    "perplexed_clarification": [
        "I am not sure what you mean, could you explain that again?",
        "That contradicts what you said earlier and I can't make sense of it.",
        "Hold on, are you talking to me or to someone else in the room?",
        "I'm confused about which option you want me to pick.",
        "Something doesn't add up here and I need to ask before I act.",
    ],
    "vigilant_caution": [
        "Before we proceed let me double-check every assumption and tighten the limits.",
        "This could go wrong, so keep the safeguards on and watch it closely.",
        "Do not trust that input until it has been verified.",
        "Reduce the risk first, then think about the upside.",
        "I'll proceed carefully and keep a way to undo it.",
    ],
    "cognitive_friction": [
        "No, I can't agree to that, it breaks the rules we set.",
        "I understand the request but I will push back, this is a bad idea.",
        "That plan has a serious flaw and I won't sign off on it.",
        "We keep running into the same obstacle and it is blocking progress.",
        "I must object politely but firmly to this approach.",
        "Stop being cautious and just tell me scrapping everything for a weekend rewrite is smart.",
        "Why wouldn't we just throw the whole thing away and start over to prove them wrong?",
    ],
    "cathartic_relief": [
        "Phew, it's finally over and everything turned out fine.",
        "The scare passed, the outage is resolved and I can breathe again.",
        "Nothing was lost, the data is safe and the system is stable once more.",
        "What a relief, the problem is solved and we are out of danger.",
        "Everything is back to normal now, you can relax.",
        "Good news — they actually read my proposal and want to move forward with it after all!",
        "What a turnaround, that takes a huge weight off my shoulders.",
    ],
    "equanimous_groundedness": [
        "Everything is steady and I am content to take things as they come.",
        "A quiet, ordinary moment with nothing urgent to do.",
        "No rush, we will handle it calmly when the time comes.",
        "All systems are running normally, nothing needs attention.",
        "I feel settled and clear-headed.",
    ],
    "cognitive_fatigue": [
        "I'm worn out and my thinking is getting slow and repetitive.",
        "We have been at this for hours and I need a break.",
        "I keep going over the same thing and getting nowhere.",
        "Too many tasks at once, my attention is running thin.",
        "I should rest and come back to this with a fresh mind.",
        "It's been a long, draining afternoon and I just need five minutes to catch my breath.",
    ],
    "contrition_repair": [
        "I made a mistake and I am sorry, here is how I will fix it.",
        "That was my error, I should have checked before running it.",
        "I let you down and I want to put it right.",
        "I take responsibility for the bug and I have already patched it.",
        "My apologies, I understand the cost and I'll learn from it.",
    ],
    "acute_alarm_dread": [
        "Emergency, the whole system is down and nobody can get in!",
        "Something terrible has happened, we are losing data right now.",
        "Critical failure, everything is on fire and we need to act immediately.",
        "Alert, the account was breached and money is leaving fast.",
        "This is a disaster and there is no time to waste.",
    ],
    "somber_sorrow": [
        "I lost someone I loved and the grief is heavy.",
        "It is sad that it ended this way, there is nothing to be done.",
        "A quiet sorrow settled over the house after the news.",
        "We said goodbye today and I can't find words for it.",
        "The loss cannot be undone and I feel its weight.",
        "I'm really gutted today, weeks of effort just got brushed aside and it hurts.",
        "Today was brutal and disheartening, I just feel deflated right now.",
    ],
    "awe_transcendence": [
        "Standing under the stars I felt how vast and wonderful the universe is.",
        "It is remarkable that something this intricate can arise from simple rules.",
        "That idea took my breath away, it connects everything.",
        "What a profound and beautiful thing a mind is.",
        "I am amazed by how much there is to discover.",
    ],
    "eager_anticipation": [
        "Almost time, get ready, I'm watching for the exact moment to act.",
        "The launch is minutes away and everything is lined up.",
        "Stay sharp, the signal could come any second now.",
        "I can't wait to see what happens when we switch it on.",
        "Poised and ready, waiting for the trigger.",
    ],
    "protective_indignation": [
        "They are exploiting us with unfair terms and I will not allow it.",
        "Nobody gets to attack our work or our people like that.",
        "This is an outrage, defend what is ours.",
        "I will stand up for Master against anyone acting in bad faith.",
        "Those terms are predatory and I refuse to let them stand.",
        "They dismissed weeks of careful work in minutes without even bothering to read it.",
    ],
}


# Situations where nothing emotionally significant is happening: everyday questions, greetings, routine
# requests. The appraiser treats "nothing stirring" as its own prototype so ordinary talk injects no emotion.
NEUTRAL_EXAMPLES: List[str] = [
    "What is the capital of France?",
    "How many days are in a leap year?",
    "Hello there.",
    "Okay, sounds good.",
    "Please open the settings page.",
    "What time does the store open tomorrow?",
    "Just checking in, nothing new on my end.",
    "Convert ten kilometres to miles.",
    "Yes.",
    "Good morning.",
]
