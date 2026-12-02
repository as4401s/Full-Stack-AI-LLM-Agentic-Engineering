"""Demo 2 - the cleaning funnel: language ID, line rules and quality filter, de-duplication, PII scrub.

What it does: runs the four stages on the 76 invented pages and prints how many pages enter and leave each stage, why pages were removed,
and what the scrub changed.
What it needs: only the Python standard library.
What to expect: the funnel reads 76 -> 62 -> 48 -> 30 -> 30; 14 pages leave at language ID (6 German, 4 French, 4 Spanish), 14 at the quality
filter (5 keyword pages, 3 symbol pages, 3 repeated-line pages, 3 very short pages) and 18 in de-duplication (10 exact copies, 8 near copies).
Run it: python -m demos.d02_cleaning_funnel
"""
from collections import Counter

from pipeline_lab.pipeline import DATA_DIR, read_jsonl, run_pipeline
from pipeline_lab.report import run_and_save, save_results


def main():
    pages = read_jsonl(DATA_DIR / "mini_web.jsonl")
    final, funnel, removed, scrub = run_pipeline(pages)
    print("stage                          in -> out   removed")
    for name, n_in, n_out in funnel:
        print(f"  {name:28s} {n_in:3d} -> {n_out:3d}   {n_in - n_out:3d}")
    words_in = sum(len(p["text"].split()) for p in pages)
    words_out = sum(len(p["text"].split()) for p in final)
    print(f"\nwords: {words_in:,} in, {words_out:,} out ({words_out / words_in:.0%} of the words stay)")
    print("\nwhy pages were removed:")
    reasons = Counter()
    for stage, _, why in removed:
        key = why.split(" of page")[0].split(" (")[0]
        key = "fewer than 50 words" if key.startswith("fewer than") else key
        key = "symbol ratio above 0.10" if key.startswith("symbol ratio") else key
        key = "repeated lines" if "repeated lines" in key else key
        key = "only 0 of the 8 common English words" if key.startswith("only 0 of the 8") else key
        key = "not English" if key.startswith("language") else key
        reasons[(stage, key)] += 1
    for (stage, key), n in sorted(reasons.items(), key=lambda kv: (["language ID", "quality filter", "de-duplication"].index(kv[0][0]), -kv[1])):
        print(f"  {stage:15s} {n:3d}  {key}")
    print(f"\nPII scrub: {scrub['pages_changed']} pages changed, replacements {scrub['replacements']}")
    changed = next(d for d in final if d["pii"] and "Written by" in d["text"])
    print("a scrubbed page ends with:")
    print("  " + changed["text"][-150:])
    print("(the name of the author stays: a pattern cannot find a name that nobody listed)")
    save_results("d02_cleaning_funnel", {"funnel": funnel, "words_in": words_in, "words_out": words_out,
                                         "reasons": {f"{s}: {k}": n for (s, k), n in reasons.items()}, "scrub": scrub})


if __name__ == "__main__":
    run_and_save("d02_cleaning_funnel", main)
