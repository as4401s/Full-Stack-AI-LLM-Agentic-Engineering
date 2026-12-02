"""clean.py - the first stages of the pretraining data pipeline: language ID, line rules, quality filters and the PII scrub.

What it does
    * identify_language / keep_language: a tiny language detector built on lists of very common words ("stop words"). Each language gets
      the share of the common words found in the page; the page is kept when English wins with a share of at least 0.65.
      (FineWeb uses a trained fastText model with the same 0.65 cut-off; our detector is small enough to read in one minute.)
    * keep_line / clean_lines: line rules in the style of the C4 dataset: a line is kept only when it has at least three words, ends like a
      sentence, and is not a cookie, privacy or script line. Menus, buttons and banners disappear; the article text stays.
    * quality_metrics / quality_failures: heuristic quality rules in the style of the Gopher paper: number of words, mean word length,
      symbol-to-word ratio, bullet and ellipsis lines, share of words with letters, at least two common English words, repeated lines
      and a repeated three-word phrase.
    * scrub_pii: replaces e-mail addresses, phone numbers, public IP addresses, record numbers, birth dates and known names by placeholders.

What it needs
    Only the Python standard library.

What to expect
    Every function is small and pure (text in, result out), so you can try each one in a Python prompt, for example
    `from pipeline_lab.clean import identify_language; identify_language("The cat sat on the mat and it was happy.")`.
"""
import ipaddress
import re
from collections import Counter

# ---------------------------------------------------------------------------------------------------------------------------------
# 1. language identification with common words
# ---------------------------------------------------------------------------------------------------------------------------------
STOP_WORDS = {
    "en": "the of and to that with is for as are was this by from they it".split(),
    "de": "der die das und ist zu den mit von ein eine sich auf für er sie dem des im wenn oder auch".split(),
    "fr": "le les des et est une du pour avec dans il sur pas qui".split(),
    "es": "el los las y es una por con para se del al su muy lo".split(),
}
LANGUAGE_THRESHOLD = 0.65          # the same cut-off FineWeb applies to its fastText score
WORD_PATTERN = re.compile(r"[a-zà-ÿß']+")


def identify_language(text):
    """Return (language, score). The score is the share of all common-word hits that belong to the winning language.

    A text with no common word from any list gets ('unknown', 0.0): this detector has nothing to say about it.
    """
    words = WORD_PATTERN.findall(text.lower())
    hits = {lang: sum(1 for w in words if w in set(lst)) for lang, lst in STOP_WORDS.items()}
    total = sum(hits.values())
    if total == 0:
        return "unknown", 0.0
    best = max(hits, key=hits.get)
    return best, hits[best] / total


def keep_language(text, threshold=LANGUAGE_THRESHOLD):
    """True when the page should stay in an English collection: English wins with a share of at least `threshold`.

    A page that no list recognises ('unknown') stays for now, so the quality filters can judge it.
    """
    language, score = identify_language(text)
    if language == "unknown":
        return True
    return language == "en" and score >= threshold


# ---------------------------------------------------------------------------------------------------------------------------------
# 2. line rules (C4 style)
# ---------------------------------------------------------------------------------------------------------------------------------
TERMINAL_MARKS = (".", "!", "?", '"', "”")
POLICY_PHRASES = ("terms of use", "privacy policy", "cookie policy", "uses cookies", "use of cookies", "use cookies")


def keep_line(line):
    """A line stays when it has at least 3 words, ends with a sentence mark, and is not a script, template or policy line."""
    text = line.strip()
    if len(text.split()) < 3 or not text.endswith(TERMINAL_MARKS):
        return False
    lowered = text.lower()
    if "javascript" in lowered or "lorem ipsum" in lowered or "{" in text:
        return False
    return not any(phrase in lowered for phrase in POLICY_PHRASES)


def clean_lines(text):
    """Keep only the lines that pass `keep_line`, joined by newlines."""
    return "\n".join(line.strip() for line in text.splitlines() if keep_line(line))


# ---------------------------------------------------------------------------------------------------------------------------------
# 3. quality rules (Gopher style)
# ---------------------------------------------------------------------------------------------------------------------------------
GOPHER_STOP_WORDS = {"the", "be", "to", "of", "and", "that", "have", "with"}     # a text needs at least two of these
BULLETS = ("•", "-", "*", "·", "●")


def top_ngram_char_share(words, n):
    """Share of the characters that sit in the most frequent word n-gram (counted only when it occurs more than once)."""
    if len(words) < n:
        return 0.0
    counts = Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))
    gram, count = counts.most_common(1)[0]
    if count < 2:
        return 0.0
    return count * len(" ".join(gram)) / max(1, len(" ".join(words)))


def quality_metrics(text):
    """Measure a text: words, mean word length, symbol ratio, bullet and ellipsis lines, letters, common words, repeats."""
    words = text.split()
    lines = [line for line in text.splitlines() if line.strip()]
    n_words, n_lines = max(1, len(words)), max(1, len(lines))
    line_counts = Counter(line.strip() for line in lines)
    return {
        "words": len(words),
        "mean_word_length": sum(len(w) for w in words) / n_words,
        "symbol_ratio": (text.count("#") + text.count("...") + text.count("…")) / n_words,
        "bullet_lines": sum(1 for line in lines if line.lstrip().startswith(BULLETS)) / n_lines,
        "ellipsis_lines": sum(1 for line in lines if line.rstrip().endswith(("...", "…"))) / n_lines,
        "alpha_words": sum(1 for w in words if any(c.isalpha() for c in w)) / n_words,
        "common_words": len(GOPHER_STOP_WORDS & {w.lower().strip(".,;:!?\"'()") for w in words}),
        "duplicate_lines": sum(c for c in line_counts.values() if c > 1) / n_lines,
        "top_3gram_share": top_ngram_char_share([w.lower() for w in words], 3),
    }


def quality_failures(text, min_words=50):
    """List the rules a text breaks (an empty list means it passes). `min_words` is 50 for web pages; short notes need a lower value."""
    m = quality_metrics(text)
    failures = []
    if m["words"] < min_words:
        failures.append(f"fewer than {min_words} words ({m['words']})")
    if m["words"] > 100_000:
        failures.append("more than 100,000 words")
    if m["words"] and not 3 <= m["mean_word_length"] <= 10:
        failures.append(f"mean word length {m['mean_word_length']:.1f} outside 3 to 10")
    if m["symbol_ratio"] > 0.10:
        failures.append(f"symbol ratio {m['symbol_ratio']:.2f} above 0.10")
    if m["bullet_lines"] > 0.90:
        failures.append("more than 90% bullet lines")
    if m["ellipsis_lines"] > 0.30:
        failures.append(f"{m['ellipsis_lines']:.0%} of lines end with an ellipsis")
    if m["alpha_words"] < 0.80:
        failures.append(f"only {m['alpha_words']:.0%} of words contain a letter")
    if m["common_words"] < 2:
        failures.append(f"only {m['common_words']} of the 8 common English words")
    if m["duplicate_lines"] > 0.30:
        failures.append(f"{m['duplicate_lines']:.0%} of lines are repeated lines")
    if m["top_3gram_share"] > 0.18:
        failures.append(f"one three-word phrase covers {m['top_3gram_share']:.0%} of the text")
    return failures


# ---------------------------------------------------------------------------------------------------------------------------------
# 4. the PII scrub
# ---------------------------------------------------------------------------------------------------------------------------------
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
RECORD_ID = re.compile(r"\bMRN-\d{4,}\b")
BIRTH_DATE = re.compile(r"(?<=born )\d{1,2} [A-Z][a-z]+ \d{4}")
PHONE = re.compile(r"(?<![\w+])\+?\d[\d ()-]{6,}\d(?!\w)")
IPV4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")


def scrub_pii(text, names=()):
    """Replace personal details by placeholders. Returns (new_text, counts) with one count per kind.

    Order matters: record numbers and birth dates go first, so the phone pattern never sees their digits.
    `names` is a list of known full names (for example from a patient table); a regex cannot find a name that nobody listed.
    """
    counts = Counter()
    for label, pattern in (("EMAIL", EMAIL), ("ID", RECORD_ID), ("DATE_OF_BIRTH", BIRTH_DATE)):
        text, n = pattern.subn(f"<{label}>", text)
        counts[label] += n

    def replace_phone(match):
        """A phone number has 8 to 15 digits; anything else (a year, a count) is left alone."""
        if 8 <= sum(c.isdigit() for c in match.group(0)) <= 15:
            counts["PHONE"] += 1
            return "<PHONE>"
        return match.group(0)

    def replace_ip(match):
        """Only public addresses are replaced; private ones (10.x.x.x, 192.168.x.x) say nothing about a person."""
        try:
            address = ipaddress.ip_address(match.group(0))
        except ValueError:
            return match.group(0)
        if address.is_private or address.is_loopback:
            return match.group(0)
        counts["IP"] += 1
        return "<IP>"

    text = PHONE.sub(replace_phone, text)
    text = IPV4.sub(replace_ip, text)
    for name in names:
        if name in text:
            counts["NAME"] += text.count(name)
            text = text.replace(name, "<NAME>")
    return text, {kind: n for kind, n in counts.items() if n}
