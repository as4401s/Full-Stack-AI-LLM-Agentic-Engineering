"""pipeline.py - run the stages in order on a list of documents and keep a record of what each stage removed.

What it does
    run_pipeline sends documents through four stages, in this order:
        1. language ID          drop pages that are not English (or that the detector finds unsure)
        2. line rules + quality drop menu and banner lines, then drop pages that break a quality rule
        3. de-duplication       drop exact copies, then near copies (MinHash)
        4. PII scrub            replace e-mail addresses, phone numbers, record numbers, birth dates and known names
    It returns the final documents, a funnel (documents in and out of each stage), the reason for every removed page and a summary
    of the scrub.

What it needs
    Only the Python standard library.

What to expect
    On the invented web crawl (76 pages) the funnel reads 76 -> 62 -> 48 -> 30 -> 30, and the scrub changes 8 pages.
"""
import json
from pathlib import Path

from pipeline_lab.clean import clean_lines, identify_language, keep_language, quality_failures, scrub_pii
from pipeline_lab.dedup import deduplicate

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def read_jsonl(path):
    """Read a .jsonl file (one JSON object per line) into a list of dicts."""
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run_pipeline(docs, min_words=50, names=(), language_filter=True):
    """Run the four stages. Returns (final_docs, funnel, removed, scrub_summary).

    funnel         list of (stage name, documents in, documents out)
    removed        list of (stage name, document id, reason)
    scrub_summary  {'pages_changed': pages with at least one replacement, 'replacements': count per kind}
    min_words      the shortest page the quality filter accepts (50 for web pages; short notes need a lower value)
    """
    funnel, removed = [], []
    current = list(docs)

    # stage 1: language ID
    if language_filter:
        kept = []
        for d in current:
            if keep_language(d["text"]):
                kept.append(d)
            else:
                language, score = identify_language(d["text"])
                removed.append(("language ID", d["id"], f"language {language}, share {score:.2f}"))
        funnel.append(("language ID", len(current), len(kept)))
        current = kept

    # stage 2: line rules first, then the quality rules on what is left
    cleaned = []
    for d in current:
        text = clean_lines(d["text"])
        failures = quality_failures(text, min_words=min_words)
        if failures:
            removed.append(("quality filter", d["id"], failures[0]))
        else:
            cleaned.append(dict(d, text=text))
    funnel.append(("line rules + quality filter", len(current), len(cleaned)))
    current = cleaned

    # stage 3: de-duplication (exact copies, then near copies)
    kept, dropped = deduplicate(current)
    removed.extend(("de-duplication", d["id"], why) for d, why in dropped)
    funnel.append(("de-duplication", len(current), len(kept)))
    current = kept

    # stage 4: the PII scrub changes text and removes no page
    final, changed, totals = [], 0, {}
    for d in current:
        text, counts = scrub_pii(d["text"], names)
        if counts:
            changed += 1
            for kind, n in counts.items():
                totals[kind] = totals.get(kind, 0) + n
        final.append(dict(d, text=text, pii=counts))
    funnel.append(("PII scrub", len(current), len(final)))
    return final, funnel, removed, {"pages_changed": changed, "replacements": totals}
