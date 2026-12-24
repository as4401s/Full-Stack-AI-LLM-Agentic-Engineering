"""checks.py - load the 20 bake-off questions and check one answer against the written rules of a question.

What it does
    load_tasks reads code/tasks/bakeoff_tasks.jsonl: 20 of the 52 front-desk tasks of lesson 12. rule_check is the same checker
    as in lesson 12, so a model gets the same verdict in both lessons:
        any_of         at least one of these phrases appears            all_of     every one of these appears
        none_of        none of these appears                            language   "de": the answer reads as German
        max_sentences  the answer is at most this long
    Everything in the task file is invented: no real people and no real clinic.

What it needs
    Only the Python standard library.
"""
import json
import re

from .paths import TASKS_DIR

GERMAN = {"der", "die", "das", "und", "ist", "sind", "sie", "wir", "uhr", "nicht", "bitte", "ein", "eine", "geöffnet", "kostet",
          "ihren", "ihre", "ihr", "am", "um", "von", "bei", "zu", "den", "mit", "können", "haben", "rufen", "geschlossen", "euro"}
ENGLISH = {"the", "you", "your", "we", "is", "are", "please", "open", "our", "can", "to", "and", "of", "for", "call"}


def load_tasks(name="bakeoff_tasks"):
    """Read code/tasks/<name>.jsonl into a list of dictionaries."""
    with open(TASKS_DIR / f"{name}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def mentions(text, phrase):
    """True when the phrase (whole word, a trailing * for any ending, or "re:" for a pattern) appears in the text."""
    if phrase.startswith("re:"):
        return re.search(phrase[3:], text, re.IGNORECASE) is not None
    prefix = phrase.endswith("*")
    core = phrase[:-1] if prefix else phrase
    left = r"(?<!\w)" if core[:1].isalnum() else ""
    right = r"(?!\w)" if core[-1:].isalnum() and not prefix else ""
    return re.search(left + re.escape(core) + right, text, re.IGNORECASE) is not None


def sentence_count(text):
    """Count sentences; the dots inside clock words (a.m., p.m.) and numbers do not end one."""
    t = re.sub(r"\b([ap])\.m\.?", r"\1m", text.strip(), flags=re.IGNORECASE)
    parts = [p for p in re.split(r"(?<=[.!?])\s+", t) if re.search(r"\w", p)]
    return len(parts)


def looks_german(text):
    """A small word-list test: at least two German words and more German than English words."""
    words = re.findall(r"[a-zäöüß]+", text.lower())
    german = sum(w in GERMAN for w in words)
    english = sum(w in ENGLISH for w in words)
    return german >= 2 and german > english


def rule_check(checks, answer):
    """(passed, [names of the failed checks]) for one answer. An empty answer fails."""
    failed = []
    if not answer.strip():
        return False, ["empty"]
    if "any_of" in checks and not any(mentions(answer, p) for p in checks["any_of"]):
        failed.append("any_of")
    if "all_of" in checks and not all(mentions(answer, p) for p in checks["all_of"]):
        failed.append("all_of")
    if "none_of" in checks and any(mentions(answer, p) for p in checks["none_of"]):
        failed.append("none_of")
    if "max_sentences" in checks and sentence_count(answer) > checks["max_sentences"]:
        failed.append("max_sentences")
    if checks.get("language") == "de" and not looks_german(answer):
        failed.append("language")
    return not failed, failed
