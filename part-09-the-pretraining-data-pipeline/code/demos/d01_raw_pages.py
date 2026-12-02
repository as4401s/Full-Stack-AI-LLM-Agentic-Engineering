"""Demo 1 - look at raw pages: what a model would learn from a crawl "as it is".

What it does: prints four raw pages (a page in a frame of menus and banners, a spam page, a copy, a page in German), then measures how
much of the framed pages is frame and how many pages are copies or in another language.
What it needs: only the Python standard library (data/mini_web.jsonl, made by make_corpus.py).
What to expect: 76 pages; in the 18 framed pages about two thirds of the words are article text and a third is menus, banners, ads and footers.
Run it: python -m demos.d01_raw_pages
"""
from collections import Counter

from pipeline_lab.clean import clean_lines
from pipeline_lab.pipeline import DATA_DIR, read_jsonl
from pipeline_lab.report import run_and_save, save_results


def show(page, limit=330):
    """Print the start of one raw page."""
    print(f"--- {page['id']} ({page['kind']}), {len(page['text'].split())} words")
    print(page["text"][:limit] + (" ..." if len(page["text"]) > limit else ""))
    print()


def main():
    pages = read_jsonl(DATA_DIR / "mini_web.jsonl")
    by_kind = {p["kind"]: p for p in reversed(pages)}
    for kind in ("page with menus and banners", "spam: keywords", "other language: German"):
        show(by_kind[kind])
    kinds = Counter(p["kind"].split(":")[0] for p in pages)
    print(f"the crawl has {len(pages)} pages:")
    for kind, n in sorted(kinds.items(), key=lambda kv: -kv[1]):
        print(f"  {n:3d}  {kind}")
    framed = [p for p in pages if p["kind"] == "page with menus and banners"]
    raw_words = sum(len(p["text"].split()) for p in framed)
    kept_words = sum(len(clean_lines(p["text"]).split()) for p in framed)
    print(f"\nin the {len(framed)} framed pages: {raw_words} words as crawled, {kept_words} words of article text ({kept_words / raw_words:.0%}); "
          f"{raw_words - kept_words} words ({1 - kept_words / raw_words:.0%}) are menus, banners, ads and footers")
    save_results("d01_raw_pages", {"pages": len(pages), "kinds": dict(kinds), "framed_pages": len(framed), "framed_raw_words": raw_words,
                                   "framed_article_words": kept_words})


if __name__ == "__main__":
    run_and_save("d01_raw_pages", main)
