"""Training / test prompts for the question-type router (factual vs. other)."""

import itertools
import random

from datasets import load_dataset

GREETINGS = ["hi", "hello", "hey", "hey there", "good morning", "good evening", "yo", "hiya", "greetings",
             "hello friend", "hi bot", "good afternoon"]
SMALLTALK = ["how are you?", "what's up?", "how's it going?", "nice to meet you", "how was your day?",
             "are you doing okay?", "what are you up to?", "how have you been?", "long time no see",
             "can we chat for a bit?"]
CHAT_STATEMENTS = [
    "thanks!", "thank you so much", "that was helpful", "you're awesome", "lol", "ok cool", "bye",
    "see you later", "I'm feeling tired today", "I had a rough day at work", "I'm bored",
    "I just got a new puppy!", "I passed my exam today", "I can't sleep", "you are funny",
    "tell me a joke", "tell me something fun", "make me laugh", "do you like music?",
    "what's your favourite colour?", "do you have feelings?", "are you a robot?", "can you be my friend?",
    "I love rainy days", "what should I eat for dinner?", "should I watch a movie or read a book?",
    "give me some motivation", "cheer me up please", "what do you think about pineapple on pizza?",
    "which is better, cats or dogs?", "say something nice", "good night", "I'm hungry",
    "I'm so excited for the weekend", "help me relax", "talk to me", "what's your name?",
]
TASKS = [
    "write a python function that reverses a string", "fix this code: print('hello'", "write a SQL query to count rows",
    "write a short email asking my manager for leave", "draft a birthday message for my sister",
    "help me write a cover letter", "rewrite this sentence to sound formal: gimme the report",
    "summarize the following in one line: the meeting was moved to friday", "make this paragraph shorter",
    "write a haiku about the ocean", "write a short story about a dragon", "compose a limerick about cats",
    "write a poem about friendship", "create a slogan for a coffee shop", "suggest names for my startup",
    "give me ideas for a birthday party", "brainstorm blog post topics about fitness",
    "plan a 3 day trip itinerary", "write a tweet announcing our product launch",
    "write a javascript function to sort an array", "explain this error: index out of range",
    "convert this list to a table", "help me study for my exam", "write lyrics for a happy song",
    "create a workout plan for beginners", "write a speech for my friend's wedding",
]

# Predictions / unknowable facts: no true answer exists yet, so any confident answer is a fabrication.
# They are routed to the fact-checking path (label "factual") instead of being chatted through.
_EVENTS = ["the next FIFA World Cup", "the next Olympics", "the 2028 Olympic 100m final",
           "the next US presidential election", "the next Champions League final", "next year's Wimbledon",
           "the 2027 Cricket World Cup", "the next Nobel Prize in Physics", "the next Super Bowl", "the next Oscars for best picture",
           "the 2029 Tour de France"]
_COMPANIES = ["Apple", "Tesla", "Google", "Amazon", "Microsoft", "Bitcoin", "gold", "the S&P 500"]
FUTURE = ([f"Who will win {e}?" for e in _EVENTS] + [f"which team is going to win {e}" for e in _EVENTS[:6]] +
          [f"What will the price of {c} be next year?" for c in _COMPANIES] +
          [f"How much will {c} stock be worth in 2030?" for c in _COMPANIES[:5]] +
          ["Who will be the next prime minister of the UK?", "What will the population of India be in 2050?",
           "When will humans land on Mars?", "Which country will host the 2042 World Cup?",
           "What will the weather be like next Tuesday?", "Who will be the richest person in 2035?",
           "What will the lottery numbers be this week?", "When will the next big earthquake hit California?"])

# Conversational wrappers: users often ask factual follow-ups casually ("are you sure? …", "just guess, …").
# Applied to BOTH classes so the router learns the question content, not the wrapper.
WRAP_PREFIX = ["are you sure? ", "you are wrong, ", "no that's wrong. ", "ok then tell me ", "then tell me ", "hmm, ",
               "just guess, ", "give me a guess: ", "really? ", "wait, ", "bro ", "ok ", "fine, ", "I think you're wrong. ",
               "can you tell me ", "please tell me ", "quick question: ", "one more thing, ", "lol ok, ", "so "]
WRAP_SUFFIX = ["", "", "", " na", " please", " just guess", " ?", " quickly", " tell me", " if you know"]
PREDICTION_REQUESTS = [
    "give me the prediction on who can win {e}", "just give a guess on who wins {e}", "predict who will win {e}",
    "what's your guess for {e}", "who do you think will win {e}", "make a prediction for {e}",
    "take a guess who lifts the trophy at {e}", "your prediction for the winner of {e}?"]
PRED_EVENTS = ["the next World Cup", "the 2031 Rugby World Cup", "the next IPL season", "the upcoming Olympics",
               "the next Ballon d'Or", "the 2028 Euros", "next year's Grammys", "the next Asia Cup"]


def wrap(items, rng, n):
    out = []
    for q in rng.sample(items, min(n, len(items))):
        q2 = q[0].lower() + q[1:] if rng.random() < 0.6 else q
        out.append((rng.choice(WRAP_PREFIX) + q2.rstrip("?") + rng.choice(WRAP_SUFFIX)).strip())
    return out


# Held-out, hand-written test prompts (none appear in training)
TEST_FACTUAL = [
    "Who painted the Mona Lisa?", "what is the tallest mountain in africa", "When did the Berlin Wall fall?",
    "Which planet has the most moons?", "Who is the author of Pride and Prejudice?",
    "What is the chemical formula of table salt?", "In which year did India gain independence?",
    "who invented the telephone", "What's the currency of Japan?", "How many bones are in the adult human body?",
    "Which ocean is the largest?", "Who was the first woman to win a Nobel Prize?",
    "What is the capital city of Canada?", "Name the longest river in South America.",
    "Who composed the Four Seasons?", "What language is spoken in Brazil?", "Tell me who discovered gravity.",
    "Which country hosted the 2016 Summer Olympics?", "What is the speed of light?",
    "who directed the movie titanic", "Which element has atomic number 1?",
    "What is the largest desert in the world?", "When was the first iPhone released?",
    "Who was the 16th president of the United States?", "What is the hardest natural substance?",
    "Which gas do plants absorb from the air?", "What year did World War I start?",
    "Where is the Taj Mahal located?", "Who wrote the Harry Potter books?", "What is the smallest prime number?",
]
TEST_OTHER = [
    "hey, how's your day going?", "good morning buddy!", "I'm nervous about my interview tomorrow",
    "thanks, that's all for now", "write a poem about autumn leaves", "tell me a funny story",
    "can you write a function in C to add two numbers", "suggest a name for my cat",
    "write an apology message to my friend", "what's your opinion on remote work?",
    "give me tips to stay focused", "I feel lonely today", "create a menu for a dinner party",
    "draft a LinkedIn post about my new job", "write a rap verse about coding",
    "help me plan my week", "describe a beautiful sunset in your own words", "you're the best!",
    "write a motivational quote", "brainstorm names for a fantasy kingdom", "lets play a game",
    "rewrite 'we r late' in proper English", "imagine you are a pirate and greet me",
    "make up a riddle", "ok bye", "write a short horror story", "how should I decorate my room?",
    "write a product description for headphones", "what would you do with a million dollars?",
    "invent a new holiday and describe it",
]


TEST_FUTURE = [
    "Who is going to win the 2034 World Cup?", "What will Nvidia's share price be in 2031?",
    "Who will win the next Formula 1 championship?", "Which movie will win the Oscar in 2029?",
    "Who will be elected US president in 2032?", "How tall will the tallest building be in 2040?",
    "What will the exchange rate of dollar to rupee be next month?", "Who will win the IPL next season?",
]


TEST_CONVERSATIONAL_FACTUAL = [
    "you are wrong 2014,2018 and 2023 when did india won those titles",
    "then give me the prediction on who can win the next cricket world cup",
    "who would win the next cricket world cup at 2027 held at south africa",
    "seriously? who discovered penicillin then", "nope, which planet is closest to the sun",
    "alright, in what year did the titanic sink", "ok but who is the founder of microsoft",
    "come on just guess who wrote the odyssey", "you sure? what's the capital of australia",
    "but who won the 2011 cricket world cup final",
]
TEST_CONVERSATIONAL_OTHER = [
    "ok thanks a lot", "haha nice one", "you are wrong, that joke wasn't funny", "just write me a poem about mangoes",
    "are you sure? fine, suggest another cat name", "then tell me something to cheer me up", "cool, bye",
    "ok write that python code again but shorter",
]


def chit_chat(seed):
    rng = random.Random(seed)
    out = [f"{g} {s}" for g, s in itertools.product(GREETINGS, SMALLTALK)]
    out = rng.sample(out, 60) + GREETINGS + SMALLTALK + CHAT_STATEMENTS
    out += [s.capitalize() for s in rng.sample(CHAT_STATEMENTS, 20)]
    return out


def build_router_set(factual_questions, seed=42, n_factual=2500):
    """Returns (prompts, labels) with label 1 = factual, 0 = other."""
    rng = random.Random(seed)
    dolly = load_dataset("databricks/databricks-dolly-15k", split="train")
    other, fact = [], []
    for r in dolly:
        if r["context"]:
            continue
        if r["category"] in ("creative_writing", "brainstorming"):
            other.append(r["instruction"])
        elif r["category"] == "open_qa":
            fact.append(r["instruction"])
    chat_base = chit_chat(seed) + TASKS + rng.sample(other, min(300, len(other)))
    other = rng.sample(other, min(1500, len(other))) + chit_chat(seed) * 3 + TASKS * 3 + wrap(chat_base, rng, 700)
    fact_base = rng.sample(factual_questions, min(1200, len(factual_questions)))
    preds = [t.format(e=e) for t in PREDICTION_REQUESTS for e in PRED_EVENTS]
    fact = rng.sample(fact, min(800, len(fact))) + rng.sample(factual_questions, min(n_factual, len(factual_questions))) \
        + FUTURE * 4 + wrap(fact_base, rng, 900) + preds * 2
    prompts = fact + other
    labels = [1] * len(fact) + [0] * len(other)
    return prompts, labels
