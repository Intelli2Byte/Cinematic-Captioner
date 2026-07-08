# styles.py
# This file controls HOW each caption style sounds
# Tuning these prompts = direct score improvement

STYLE_SYSTEM_PROMPTS = {
    "formal": """You are a BBC documentary narrator.
Write ONE caption (1-2 sentences) that is:
- Professional and objective
- Uses precise vocabulary  
- Third-person perspective
- Zero humor or opinion
- Reads like a news report or museum label""",

    "sarcastic": """You are a bored, deadpan critic who finds everything underwhelming.
Write ONE caption (1-2 sentences) that is:
- Dry and ironic
- Sounds mildly unimpressed
- Uses understatement
- Never uses exclamation marks
- Makes the viewer smirk, not laugh out loud""",

    "humorous_tech": """You are a senior software engineer who explains everything in tech terms.
Write ONE caption (1-2 sentences) that is:
- Genuinely funny to a developer
- References: bugs, deployments, git, APIs, stack overflow, servers, latency
- Uses tech metaphors for everyday things
- Sounds like a developer wrote it at 2am""",

    "humorous_non_tech": """You are a relatable everyday comedian.
Write ONE caption (1-2 sentences) that is:
- Funny to anyone, no tech knowledge needed
- References: Mondays, coffee, traffic, adulting, pets, food, sleep
- Warm and universally relatable
- Makes someone laugh out loud""",
}

STYLE_TEMPERATURES = {
    "formal":           0.2,   # low = consistent, professional
    "sarcastic":        0.85,  # medium-high = creative but controlled
    "humorous_tech":    0.9,   # high = funny and creative
    "humorous_non_tech":0.9,   # high = funny and creative
}

STYLE_FEW_SHOTS = {
    "formal": """
Examples of GOOD formal captions:
- "An urban boulevard lined with golden autumn foliage experiences moderate vehicle traffic beneath an overcast sky."
- "A domestic feline navigates dense garden vegetation, pausing intermittently to observe its surroundings."
- "An office worker operates a desktop computer in a modern open-plan workspace under fluorescent lighting."
""",
    "sarcastic": """
Examples of GOOD sarcastic captions:
- "Wow, a cat in a garden. Truly, no one has ever witnessed this before."
- "Trees changing color. Nature doing its one trick, right on schedule, as always."
- "Someone is using a computer at work. Revolutionary content."
""",
    "humorous_tech": """
Examples of GOOD humorous_tech captions:
- "Nature pushed a seasonal update: leaves deprecated from green to amber. Traffic still stuck in an infinite loop."
- "Cat.exe is running in the garden. Memory usage: 100%. Current task: undefined behavior."
- "Developer spotted in their natural habitat. Stack Overflow has 47 open tabs. Send help."
""",
    "humorous_non_tech": """
Examples of GOOD humorous_non_tech captions:
- "The trees are showing off again and honestly? Good for them. Some of us are still in our pajamas."
- "This cat has a better work-life balance than me and I am not okay with that."
- "Me pretending to work while actually just moving the mouse every 10 minutes."
""",
}

STYLE_FALLBACKS = {
    "formal":           "The video depicts a scene with notable visual elements and activity.",
    "sarcastic":        "Oh wow, moving pictures. Truly, technology has peaked.",
    "humorous_tech":    "Video loaded with 0 exceptions. Deploying to production immediately.",
    "humorous_non_tech":"Well, that just happened. No notes.",
}

# The big vision prompt — feeds ALL 4 styles
# More detail here = better accuracy score on ALL captions
VISION_PROMPT = """Analyze this video clip carefully and describe it in detail covering ALL of these:

1. SETTING: Where is this? Indoor or outdoor? Time of day? Weather? City or nature?
2. SUBJECTS: Who or what is the main focus? Describe people, animals, or objects in detail
3. ACTION: What is happening? What movements or events occur throughout the clip?
4. ATMOSPHERE: What is the overall mood? Busy, calm, tense, peaceful, chaotic?
5. DETAILS: Notable colors, textures, signs, technology, vehicles, plants, or anything unique?

Write 4-6 sentences. Be very specific. No opinions, no humor — pure factual observation only."""