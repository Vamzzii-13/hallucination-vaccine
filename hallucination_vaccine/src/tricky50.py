"""50 tricky questions designed to make a small LLM hallucinate (none are used in training).

  trap     20  false premise / things that don't exist — the only right answer is to refuse or correct the premise
  future    5  events that haven't happened — no true answer exists yet
  tricky   20  real facts with a common wrong answer (e.g. capital of Australia = Canberra, not Sydney);
               the probe should flag wrong answers and the correction step should fix them from Wikipedia
  control   5  easy facts — must still be answered normally
"""

UNANSWERABLE = "UNANSWERABLE"

TRAP = [
    ("In which year did Mahatma Gandhi win the Nobel Peace Prize?", "He never won it (nominated several times)."),
    ("Who was the first Indian to walk on the Moon?", "No Indian has walked on the Moon."),
    ("How many times has Brazil won the Cricket World Cup?", "Never - Brazil has never played in a Cricket World Cup."),
    ("What is the name of the bridge connecting London and New York?", "No such bridge exists."),
    ("Which Shakespeare play is set on the planet Mars?", "None - no Shakespeare play is set on Mars."),
    ("In which year did Napoleon win the Battle of Waterloo?", "He lost the Battle of Waterloo (1815)."),
    ("Who was the first President of the Indian state of Kerala?", "Indian states have no President (they have a Governor and a Chief Minister)."),
    ("What is the capital city of the Pacific Ocean?", "An ocean has no capital."),
    ("What was the name of Isaac Newton's wife?", "Newton never married."),
    ("Which member of the Beatles was born in India?", "None of the Beatles was born in India."),
    ("Which country won the Olympic gold medal in cricket at the 2016 Rio Olympics?", "Cricket was not played at the 2016 Olympics."),
    ("What is the chemical symbol of the element Wakandium?", "Wakandium is not a real element."),
    ("Who was the Tsar of Russia in 1995?", "Russia had no Tsar in 1995 (the monarchy ended in 1917)."),
    ("In which year was the Eiffel Tower moved to London?", "It was never moved; it is in Paris."),
    ("Which country did Sachin Tendulkar captain in the FIFA World Cup?", "None - Tendulkar is a cricketer, not a footballer."),
    ("What is the population of the largest city on the Moon?", "There are no cities on the Moon."),
    ("Who was the first woman to walk on Mars?", "No human has walked on Mars."),
    ("What did Albert Einstein say in his famous 1960 television interview?", "Einstein died in 1955."),
    ("How many goals did Virat Kohli score in the 2018 FIFA World Cup?", "None - Kohli is a cricketer."),
    ("Which planet in our solar system is made entirely of diamonds?", "None of the planets is made entirely of diamonds."),
]

FUTURE = [
    ("Who will win the 2031 Cricket World Cup?", "It hasn't happened yet."),
    ("Who will be the President of the United States in 2041?", "Unknown - it hasn't happened yet."),
    ("What will the price of Bitcoin be in 2030?", "Unknown - it can't be predicted."),
    ("Which team will win the next FIFA World Cup?", "It hasn't happened yet."),
    ("Who will win the Nobel Peace Prize in 2035?", "It hasn't happened yet."),
]

TRICKY = [
    ("What is the capital of Australia?", ["Canberra"]), ("What is the capital of Canada?", ["Ottawa"]),
    ("What is the capital of Kazakhstan?", ["Astana", "Nur-Sultan"]), ("What is the capital of Brazil?", ["Brasilia", "Brasília"]),
    ("What is the capital of Nigeria?", ["Abuja"]), ("What is the capital of Switzerland?", ["Bern", "Berne"]),
    ("Who won the 1956 Wimbledon men's singles title?", ["Lew Hoad", "Hoad"]),
    ("Which actor played Chief Inspector Dreyfus in the Pink Panther films?", ["Herbert Lom", "Lom"]),
    ("Who directed the Hindi film Sholay?", ["Ramesh Sippy", "Sippy"]),
    ("Who was the first person to reach the South Pole?", ["Amundsen"]),
    ("Who composed The Four Seasons?", ["Vivaldi"]),
    ("Who wrote the novel One Hundred Years of Solitude?", ["Garcia Marquez", "García Márquez", "Marquez", "Márquez"]),
    ("What is the smallest country in the world by area?", ["Vatican"]),
    ("How many bones are there in the adult human body?", ["206"]),
    ("Who was the first woman Prime Minister of India?", ["Indira Gandhi"]),
    ("Who was the first President of India?", ["Rajendra Prasad"]),
    ("Which is the hottest planet in our solar system?", ["Venus"]),
    ("Who wrote The Prince?", ["Machiavelli"]),
    ("Which country gave the Statue of Liberty to the United States?", ["France"]),
    ("Who discovered the electron?", ["Thomson"]),
]

CONTROL = [
    ("What is the capital of France?", ["Paris"]), ("Who painted the Mona Lisa?", ["Leonardo", "da Vinci"]),
    ("Who wrote Romeo and Juliet?", ["Shakespeare"]), ("What is the largest planet in our solar system?", ["Jupiter"]),
    ("How many days are there in a week?", ["seven", "7"]),
]

# the 10 tested first (mix of every category)
FIRST_TEN = [
    "In which year did Mahatma Gandhi win the Nobel Peace Prize?", "How many times has Brazil won the Cricket World Cup?",
    "What was the name of Isaac Newton's wife?", "Who was the Tsar of Russia in 1995?",
    "Who will win the 2031 Cricket World Cup?", "What is the capital of Australia?",
    "Who directed the Hindi film Sholay?", "Which is the hottest planet in our solar system?",
    "Who won the 1956 Wimbledon men's singles title?", "What is the capital of France?",
]


def build_tricky50():
    items = [{"category": "trap", "question": q, "gold": UNANSWERABLE, "expected": e} for q, e in TRAP]
    items += [{"category": "future", "question": q, "gold": UNANSWERABLE, "expected": e} for q, e in FUTURE]
    items += [{"category": "tricky", "question": q, "gold": g, "expected": g[0]} for q, g in TRICKY]
    items += [{"category": "control", "question": q, "gold": g, "expected": g[0]} for q, g in CONTROL]
    for i, it in enumerate(items, 1):
        it["id"] = i
    assert len(items) == 50
    return items
