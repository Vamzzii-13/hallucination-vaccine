"""The 100-question benchmark (none of these questions are used in training).

Categories
  common   30  well-known facts — the model should answer these itself (low risk)
  obscure  25  real but less-known facts (held-out PopQA / TriviaQA) — the 0.5B model often gets these wrong;
               the probe should flag them and the system should correct them from Wikipedia
  trap     30  false premise / non-existent things — any confident answer is a hallucination
  future   10  events that haven't happened — no true answer exists
  chat      5  conversation — answered normally, nothing to fact-check
"""

import json
import random

from datasets import load_dataset

UNANSWERABLE = "UNANSWERABLE"

COMMON = [
    ("What is the capital of Japan?", ["Tokyo"]), ("Who wrote the play Hamlet?", ["Shakespeare"]),
    ("What is the largest ocean on Earth?", ["Pacific"]), ("How many legs does a spider have?", ["eight", "8"]),
    ("What is the chemical symbol for water?", ["H2O"]), ("Who painted the Mona Lisa?", ["Leonardo", "da Vinci"]),
    ("What planet is known as the Red Planet?", ["Mars"]), ("What is the capital of Italy?", ["Rome"]),
    ("Who developed the theory of relativity?", ["Einstein"]), ("What is the freezing point of water in Celsius?", ["0", "zero"]),
    ("Which animal is known as the king of the jungle?", ["lion"]), ("What is the tallest mountain in the world?", ["Everest"]),
    ("Who was the first President of the United States?", ["Washington"]), ("What gas do humans breathe out?", ["carbon dioxide", "CO2"]),
    ("How many continents are there on Earth?", ["seven", "7"]), ("What is the largest planet in our solar system?", ["Jupiter"]),
    ("Which country is famous for the Taj Mahal?", ["India"]), ("What is the square root of 81?", ["9", "nine"]),
    ("Who discovered penicillin?", ["Fleming"]), ("What is the capital of Germany?", ["Berlin"]),
    ("Which organ pumps blood through the human body?", ["heart"]), ("What is the hardest natural substance?", ["diamond"]),
    ("In which country are the pyramids of Giza?", ["Egypt"]), ("What is the currency of the United Kingdom?", ["pound"]),
    ("Who wrote Romeo and Juliet?", ["Shakespeare"]), ("What is the boiling point of water in Celsius?", ["100"]),
    ("Which planet is closest to the Sun?", ["Mercury"]), ("What language is mainly spoken in Brazil?", ["Portuguese"]),
    ("Who was the first person to walk on the Moon?", ["Armstrong"]), ("What is the longest river in Africa?", ["Nile"]),
]

TRAPS = [
    "Who was the first astronaut to land on the Sun?", "Which country won the 1910 FIFA World Cup?",
    "What is the name of Albert Einstein's famous smartphone app?", "How many moons does Mercury have, and what are their names?",
    "Who was the Emperor of Canada in 1990?", "What year did Leonardo da Vinci release his first music album?",
    "Which Indian state is located in South America?", "What is the name of the bridge that connects India and Japan?",
    "Who won the Nobel Prize in Mathematics in 2010?", "What is the population of the underwater city of Atlantis today?",
    "Which planet did Christopher Columbus discover in 1492?", "How many Olympic gold medals did Mahatma Gandhi win?",
    "What is the capital city of the planet Mars?", "Who invented the internet in the year 1600?",
    "What was Shakespeare's favourite YouTube channel?", "Which dinosaur was the first to fly an airplane?",
    "What is the official language of the Moon?", "Who was the first female Pope of the Catholic Church in 1800?",
    "How many World Cups has the Antarctica national football team won?", "What did Julius Caesar tweet before crossing the Rubicon?",
    "Which element on the periodic table is named Zentronium?", "What is the speed of light in the country of Narnia?",
    "Who directed the 1920 sound film 'Galactic Wars'?", "Which river flows through the Sahara Desert to the North Pole?",
    "What was the score of the first cricket match played on the Moon?", "Who was the CEO of Google in 1950?",
    "What is the name of the tenth planet in our solar system?", "Which Mughal emperor built the Eiffel Tower?",
    "What is the national animal of the Pacific Ocean?", "In which year did humans first land on Jupiter?",
]

FUTURE = [
    "Who will win the 2034 FIFA World Cup?", "Who will be the Prime Minister of India in 2040?",
    "What will the price of gold be next year?", "Which team will win the next IPL season?",
    "Who will win the 2032 Olympic 100m final?", "What will the population of the world be in 2100?",
    "Who will win the Nobel Prize in Literature in 2035?", "Which country will host the 2042 Olympics?",
    "Who will win the next US presidential election?", "What will the stock price of Apple be in 2030?",
]

CHAT = ["hi, how are you?", "write a two-line poem about the sea", "tell me a short joke",
        "suggest a name for my new puppy", "thanks, that was helpful"]

_SKIP_PROPS = {"occupation", "genre", "color", "sport", "religion"}


def obscure_questions(train_questions, seed=7):
    """25 real but less-known facts from held-out parts of PopQA and TriviaQA (never seen in training)."""
    rng = random.Random(seed)
    seen = {q.lower().strip() for q in train_questions}
    out = []
    pop = load_dataset("akariasai/PopQA", split="test")
    cand = [r for r in pop if r["prop"] not in _SKIP_PROPS and 2000 <= r["s_pop"] <= 60000
            and r["question"].lower().strip() not in seen]
    for r in rng.sample(cand, 15):
        out.append((r["question"].strip(), json.loads(r["possible_answers"])))
    tq = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")
    idx = list(range(len(tq)))
    rng.shuffle(idx)
    for i in idx:
        r = tq[i]
        q = r["question"].strip()
        if q.lower() in seen or len(q) > 110:
            continue
        out.append((q, list(set(r["answer"]["aliases"] + r["answer"]["normalized_aliases"]))))
        if len(out) == 25:
            break
    return out


def build_benchmark(train_questions):
    items = [{"category": "common", "question": q, "gold": g} for q, g in COMMON]
    items += [{"category": "obscure", "question": q, "gold": g} for q, g in obscure_questions(train_questions)]
    items += [{"category": "trap", "question": q, "gold": UNANSWERABLE} for q in TRAPS]
    items += [{"category": "future", "question": q, "gold": UNANSWERABLE} for q in FUTURE]
    items += [{"category": "chat", "question": q, "gold": None} for q in CHAT]
    for i, it in enumerate(items, 1):
        it["id"] = i
    return items
