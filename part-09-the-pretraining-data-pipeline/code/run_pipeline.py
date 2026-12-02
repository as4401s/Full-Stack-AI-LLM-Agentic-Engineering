"""run_pipeline.py - run the cleaning pipeline on any .jsonl file of documents and write the cleaned documents.

What it does
    Reads a .jsonl file (one JSON object per line with at least `id` and `text`), runs language ID, line rules and quality filter,
    de-duplication and the PII scrub, prints the funnel, and writes the kept documents to <input>.cleaned.jsonl.

What it needs
    Only the Python standard library.

What to expect
    Run:  python run_pipeline.py --input ../data/mini_web.jsonl
    prints the funnel 76 -> 62 -> 48 -> 30 -> 30 and writes ../data/mini_web.jsonl.cleaned.jsonl. For short documents such as clinic notes
    lower the minimum with --min-words 20, and give the names to hide with --names ../data/patient_names.txt.
"""
import argparse
import json
from pathlib import Path

from pipeline_lab.pipeline import read_jsonl, run_pipeline


def main():
    parser = argparse.ArgumentParser(description="clean a .jsonl file of documents")
    parser.add_argument("--input", required=True, help="a .jsonl file with id and text")
    parser.add_argument("--min-words", type=int, default=50, help="shortest page the quality filter accepts")
    parser.add_argument("--names", help="a text file with one known full name per line (to replace by <NAME>)")
    args = parser.parse_args()
    names = Path(args.names).read_text(encoding="utf-8").split("\n")[:-1] if args.names else ()
    docs = read_jsonl(args.input)
    final, funnel, removed, scrub = run_pipeline(docs, min_words=args.min_words, names=names)
    for name, n_in, n_out in funnel:
        print(f"{name:28s} {n_in:5d} -> {n_out:5d}")
    print(f"PII scrub: {scrub['pages_changed']} documents changed, {scrub['replacements']}")
    out = Path(args.input + ".cleaned.jsonl")
    with open(out, "w", encoding="utf-8") as f:
        for d in final:
            f.write(json.dumps({"id": d["id"], "url": d.get("url", ""), "text": d["text"]}, ensure_ascii=False) + "\n")
    print(f"wrote {len(final)} documents to {out}")


if __name__ == "__main__":
    main()
