"""fetch_fineweb_edu.py - SHOWN, NOT RUN in the video: download a small sample of FineWeb-Edu and write it in the format of this lesson.

What it does
    Streams the first `--rows` documents of the "sample-10BT" part of the FineWeb-Edu dataset on Hugging Face (about 10 billion tokens in
    total; we read only a few hundred rows, so only a few megabytes travel) and writes them to data/fineweb_edu_sample.jsonl with the
    fields `id`, `url`, `kind` and `text`, the same fields as data/mini_web.jsonl.

What it needs
    Internet access and the `datasets` package (pip install datasets). It is not needed for any demo or test of this lesson.
    FineWeb-Edu is published under the ODC-By 1.0 licence and its use is also subject to the Common Crawl terms of use.

What to expect
    After it ran, give the new file to the pipeline: `python run_pipeline.py --input ../data/fineweb_edu_sample.jsonl`.
    FineWeb-Edu pages are already filtered and de-duplicated by its authors, so expect far fewer removals than on our invented crawl;
    pages it keeps are long (hundreds of words), so use the default minimum of 50 words.
"""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="write a small FineWeb-Edu sample as .jsonl")
    parser.add_argument("--rows", type=int, default=300, help="how many documents to read")
    parser.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "data" / "fineweb_edu_sample.jsonl"))
    args = parser.parse_args()
    from datasets import load_dataset                      # imported here so the rest of the lesson runs without it
    stream = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for n, row in enumerate(stream):
            if n >= args.rows:
                break
            record = {"id": row["id"], "url": row["url"], "kind": "fineweb-edu", "text": row["text"]}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"wrote {args.rows} documents to {args.out}")


if __name__ == "__main__":
    main()
