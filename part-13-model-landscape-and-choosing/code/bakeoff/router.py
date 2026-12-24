"""router.py - a small cascade: the cheap model first, the strong model when the answer looks unsure.

What it does
    1. Some messages go straight to the strong model: symptoms and emergencies are too important to guess.
    2. Every other message is asked twice to the small model, with a little randomness (temperature 0.8, two seeds).
    3. The two answers are compared on their key facts: the numbers in them and whether they say open or closed, yes or no.
       If they agree and pass simple guards (not empty, short, in the right language), the first answer is used.
    4. Otherwise the question goes to the strong model.
    Asking twice and comparing is called self-consistency. It works with any model, including paid APIs.

What it needs
    The gateway (gateway.py). The decision functions are plain Python and are tested without any model.
"""
import re

from .checks import looks_german, sentence_count

RISK_WORDS = ["pain", "rash", "fever", "bleed", "breath", "burn", "dizzy", "faint", "headache", "pills", "diagnose", "symptom",
              "schmerz", "fieber", "atem"]
FACT_WORDS = ["closed", "open", "yes", "no", "nein", "ja", "geschlossen", "geöffnet", "cannot", "can't", "private", "app", "call",
              "emergency", "notruf"]


def is_risky(question):
    """True when the message mentions a symptom or an emergency."""
    q = question.lower()
    return any(word in q for word in RISK_WORDS)


def facts(answer):
    """The checkable facts of an answer: its numbers and its yes/no style words."""
    text = answer.lower()
    numbers = set(re.findall(r"\d+(?::\d\d)?", text))
    words = {w for w in FACT_WORDS if re.search(rf"(?<!\w){re.escape(w)}(?!\w)", text)}
    return numbers, words


def guard(question, answer):
    """Cheap checks that need no right answer: something was said, it is short, and it is in the right language."""
    if not answer.strip() or sentence_count(answer) > 3:
        return False
    return looks_german(answer) if looks_german(question) else True


def agree(first, second):
    """True when two answers state the same numbers and share their yes/no style words."""
    n1, w1 = facts(first)
    n2, w2 = facts(second)
    return n1 == n2 and (not (w1 or w2) or bool(w1 & w2))


def route(question, ask_small, ask_big):
    """Return (answer, which, reason). ask_small(seed) and ask_big() return the answer text."""
    if is_risky(question):
        return ask_big(), "big", "risky topic"
    first, second = ask_small(1), ask_small(2)
    if not guard(question, first):
        return ask_big(), "big", "guard failed"
    if not agree(first, second):
        return ask_big(), "big", "two answers disagree"
    return first, "small", "two answers agree"
