"""
TinyWorld: a procedurally generated corpus small enough to train on a laptop
in minutes, but structured enough that you can *watch* a model learn it.

Why synthetic? Real pretraining corpora (FineWeb, DCLM, ...) are trillions of
tokens. A ~1M-parameter model can't learn English from a slice of that in a few
minutes, but it CAN learn a tiny consistent world:

  * stories      -> grammar, names, coreference ("she", "her ball")
  * facts        -> memorised knowledge that SFT can later "ask" about
  * arithmetic   -> a skill with a verifiable answer, perfect for RL (RLVR)

Every generator is seeded, so the whole pipeline is reproducible.
"""

from __future__ import annotations

import random

# --------------------------------------------------------------------------- world
NAMES = {
    "Mia": "she", "Sam": "he", "Leo": "he", "Ava": "she", "Max": "he", "Zoe": "she",
    "Ben": "he", "Lily": "she", "Tom": "he", "Ella": "she", "Finn": "he", "Ruby": "she",
}
POSS = {"she": "her", "he": "his"}
OBJECTS = ["ball", "kite", "hat", "box", "cup", "book", "drum", "boat", "bag", "car"]
COLORS = ["red", "blue", "green", "yellow", "pink", "black", "white", "orange"]
PLACES = ["park", "beach", "forest", "garden", "school", "farm", "lake", "city"]
FEELINGS = ["happy", "sad", "tired", "excited", "scared", "proud"]

ANIMALS = {
    # animal: (sound, food, home)
    "cat": ("meow", "fish", "house"),
    "dog": ("woof", "bones", "house"),
    "cow": ("moo", "grass", "farm"),
    "duck": ("quack", "bread", "pond"),
    "sheep": ("baa", "grass", "farm"),
    "owl": ("hoot", "mice", "tree"),
    "frog": ("ribbit", "flies", "pond"),
    "lion": ("roar", "meat", "jungle"),
    "horse": ("neigh", "hay", "farm"),
    "bee": ("buzz", "nectar", "hive"),
}
THING_COLORS = {
    "sky": "blue", "grass": "green", "sun": "yellow", "snow": "white", "night": "black",
    "apple": "red", "banana": "yellow", "carrot": "orange", "leaf": "green", "sea": "blue",
    "cloud": "white", "lemon": "yellow", "cherry": "red", "coal": "black", "pig": "pink",
}
OPPOSITES = {
    "hot": "cold", "big": "small", "fast": "slow", "up": "down", "day": "night",
    "happy": "sad", "old": "new", "wet": "dry", "loud": "quiet", "open": "closed",
}
OPPOSITES.update({v: k for k, v in list(OPPOSITES.items())})

SPECIAL = ["<|bos|>", "<|user|>", "<|assistant|>", "<|end|>"]


# --------------------------------------------------------------------------- pretraining docs
def story(rng: random.Random) -> str:
    a, b = rng.sample(list(NAMES), 2)
    pa, pb = NAMES[a], NAMES[b]
    obj, col, place, feel = rng.choice(OBJECTS), rng.choice(COLORS), rng.choice(PLACES), rng.choice(FEELINGS)
    animal = rng.choice(list(ANIMALS))
    sound = ANIMALS[animal][0]
    opening = rng.choice([
        f"One day, {a} went to the {place}.",
        f"{a} and {b} went to the {place}.",
        f"Once upon a time, {a} lived near the {place}.",
        f"It was a sunny day at the {place}.",
    ])
    middles = [
        f"{a} had a {col} {obj}. {pa.capitalize()} gave the {obj} to {b}. {b} was {feel}.",
        f"{a} saw a {animal}. The {animal} said {sound}. {a} laughed.",
        f"{b} lost {POSS[pb]} {col} {obj}. {a} helped {b} find it. They found the {obj} under a tree.",
        f"{a} found a {col} {obj}. {pa.capitalize()} showed it to {b}. {b} said, \"I like your {obj}!\"",
        f"A {animal} came to the {place}. It said {sound}. {b} was {feel}.",
    ]
    ending = rng.choice([
        f"Then they went home.", f"{a} was very {feel}.", f"They played until night.",
        f"{b} said thank you.", f"It was a good day.",
    ])
    body = " ".join(rng.sample(middles, k=rng.choice([1, 2])))
    return f"{opening} {body} {ending}"


def facts(rng: random.Random) -> str:
    out = []
    for _ in range(rng.randint(2, 4)):
        kind = rng.random()
        if kind < 0.45:
            animal = rng.choice(list(ANIMALS))
            sound, food, home = ANIMALS[animal]
            out.append(rng.choice([
                f"A {animal} says {sound}.", f"A {animal} eats {food}.", f"A {animal} lives in a {home}.",
            ]))
        elif kind < 0.75:
            thing = rng.choice(list(THING_COLORS))
            out.append(f"The {thing} is {THING_COLORS[thing]}.")
        else:
            w = rng.choice(list(OPPOSITES))
            out.append(f"The opposite of {w} is {OPPOSITES[w]}.")
    return " ".join(out)


def add_pair(rng: random.Random, digits: int = 2) -> tuple[int, int]:
    lo, hi = (10, 99) if digits == 2 else (0, 9)
    return rng.randint(lo, hi), rng.randint(lo, hi)


def three_term_line(rng: random.Random) -> str:
    a, b, c = three_terms(rng)
    if rng.random() < COT_FRACTION:
        return f"{a} + {b} + {c} = {a + b} + {c} = {a + b + c}."
    return f"{a} + {b} + {c} = {a + b + c}."


def arithmetic(rng: random.Random) -> str:
    lines = []
    for _ in range(rng.randint(2, 4)):
        if rng.random() < THREE_TERM_PRETRAIN:
            lines.append(three_term_line(rng))
        else:
            a, b = add_pair(rng, digits=rng.choice([1, 2, 2]))
            lines.append(f"{a} + {b} = {a + b}.")
    return " ".join(lines)


def pretrain_doc(rng: random.Random) -> str:
    r = rng.random()
    if r < 0.5:
        return story(rng)
    if r < 0.78:
        return facts(rng)
    return arithmetic(rng)


def pretrain_corpus(n_docs: int = 60_000, seed: int = 1337) -> list[str]:
    rng = random.Random(seed)
    return [pretrain_doc(rng) for _ in range(n_docs)]


# --------------------------------------------------------------------------- SFT (chat) data
def chat(user: str, assistant: str) -> str:
    return f"<|user|>{user}<|assistant|>{assistant}<|end|>"


def sft_example(rng: random.Random) -> tuple[str, str]:
    r = rng.random()
    if r < 0.22:
        animal = rng.choice(list(ANIMALS))
        sound, food, home = ANIMALS[animal]
        return rng.choice([
            (f"What does a {animal} say?", f"A {animal} says {sound}."),
            (f"What does a {animal} eat?", f"A {animal} eats {food}."),
            (f"Where does a {animal} live?", f"A {animal} lives in a {home}."),
        ])
    if r < 0.38:
        thing = rng.choice(list(THING_COLORS))
        return (f"What color is the {thing}?", f"The {thing} is {THING_COLORS[thing]}.")
    if r < 0.50:
        w = rng.choice(list(OPPOSITES))
        return (f"What is the opposite of {w}?", f"The opposite of {w} is {OPPOSITES[w]}.")
    if r < 0.60:
        a, b = add_pair(rng, digits=2)
        return (f"What is {a} + {b}?", f"{a} + {b} = {a + b}.")
    if r < 0.72:
        # three-term sums: usually answered in one shot, sometimes "showing the work".
        # Two answer formats: one-shot, or step-by-step (rarer). We let RL decide which it prefers.
        a, b, c = three_terms(rng)
        if rng.random() < COT_FRACTION:
            return (f"What is {a} + {b} + {c}?", f"{a} + {b} + {c} = {a + b} + {c} = {a + b + c}.")
        return (f"What is {a} + {b} + {c}?", f"{a} + {b} + {c} = {a + b + c}.")
    if r < 0.82:
        return ("Tell me a story.", story(rng))
    if r < 0.92:
        # in-context reading comprehension: the answer is only in the prompt
        name = rng.choice(list(NAMES))
        obj, col = rng.choice(OBJECTS), rng.choice(COLORS)
        return (f"{name} has a {col} {obj}. What color is the {obj}?", f"The {obj} is {col}.")
    return rng.choice([
        ("Hi!", "Hello! How can I help you?"),
        ("Hello", "Hi there! What would you like to know?"),
        ("Who are you?", "I am a tiny language model. I know about animals, colors and numbers."),
        ("Thank you!", "You are welcome!"),
    ])


def sft_corpus(n: int = 20_000, seed: int = 7) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    return [sft_example(rng) for _ in range(n)]


# --------------------------------------------------------------------------- RL prompts (verifiable)
COT_FRACTION = 0.3
THREE_TERM_PRETRAIN = 0.15  # share of pretraining arithmetic lines with three terms


def three_terms(rng: random.Random) -> tuple[int, int, int]:
    return rng.randint(10, 49), rng.randint(10, 49), rng.randint(10, 49)


def rl_problem(rng: random.Random) -> tuple[str, int]:
    a, b, c = three_terms(rng)
    return f"What is {a} + {b} + {c}?", a + b + c


def two_term_problem(rng: random.Random) -> tuple[str, int]:
    a, b = add_pair(rng, digits=2)
    return f"What is {a} + {b}?", a + b


def uses_steps(text: str) -> bool:
    """Did the model 'show its work' (an intermediate sum)?"""
    return text.count("=") >= 2


def work_is_valid(text: str, question: str) -> bool:
    """Is the written work faithful? The response must restate the question's numbers in order, and every
    '=' in it must be arithmetically true:  "27 + 18 + 36 = 45 + 36 = 81."  -> True
                                            "27 + 28 + 36 = 81."             -> False (miscopied, and 91 != 81)
    The RL reward does NOT check this; we only measure it."""
    import re
    q_nums = [int(n) for n in re.findall(r"\d+", question)]
    parts = [p.strip().rstrip(".").replace("(", "").replace(")", "") for p in text.split("=")]
    if len(parts) < 2:
        return False
    sums = []
    for i, p in enumerate(parts):
        nums = re.findall(r"\d+", p)
        if not nums or not re.fullmatch(r"\s*\d+(\s*\+\s*\d+)*\s*", p):
            return False
        if i == 0 and [int(n) for n in nums] != q_nums:
            return False
        sums.append(sum(int(n) for n in nums))
    return len(set(sums)) == 1


def parse_answer(text: str) -> int | None:
    """Verifier: the integer after the LAST '=' is the final answer."""
    if "=" not in text:
        return None
    tail = text.rsplit("=", 1)[1].strip().rstrip(".").strip()
    num = ""
    for ch in tail:
        if ch.isdigit():
            num += ch
        else:
            break
    return int(num) if num else None


# Prompts we follow through every checkpoint so you can see the model change.
TRACKED_PRETRAIN_PROMPTS = ["One day, Mia went to the", "A cow says", "The sky is", "23 + 45 ="]
TRACKED_CHAT_PROMPTS = [
    "What does a duck say?", "What color is the banana?", "What is the opposite of fast?",
    "What is 38 + 47?", "What is 27 + 18 + 36?", "Zoe has a pink kite. What color is the kite?",
    "Tell me a story.",
]
