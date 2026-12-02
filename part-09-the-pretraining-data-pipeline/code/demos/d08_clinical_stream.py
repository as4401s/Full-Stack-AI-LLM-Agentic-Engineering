"""Demo 8 - domain data: the same pipeline on 60 invented clinic notes, with settings tuned for short, private text.

What it does: runs the notes through the pipeline twice, first with the web setting (at least 50 words) and then with a setting for short
notes (at least 20 words), prints the funnel, the scrub counts and one note before and after.
What it needs: only the Python standard library (data/clinical_notes.jsonl and data/patient_names.txt, made by make_corpus.py).
What to expect: the 50-word rule removes every note (they have 36 to 45 words); with 20 words, 60 notes become 53 (4 exact and 3 near copies
leave) and every one of the 53 loses its name, birth date, record number, phone number and e-mail address.
Run it: python -m demos.d08_clinical_stream
"""
from pipeline_lab.pipeline import DATA_DIR, read_jsonl, run_pipeline
from pipeline_lab.report import run_and_save, save_results


def main():
    notes = read_jsonl(DATA_DIR / "clinical_notes.jsonl")
    names = (DATA_DIR / "patient_names.txt").read_text(encoding="utf-8").split("\n")[:-1]
    lengths = sorted(len(n["text"].split()) for n in notes)
    print(f"{len(notes)} notes, between {lengths[0]} and {lengths[-1]} words each")
    results = {}
    for min_words in (50, 20):
        final, funnel, removed, scrub = run_pipeline(notes, min_words=min_words, names=names)
        print(f"\nminimum {min_words} words:")
        for name, n_in, n_out in funnel:
            print(f"  {name:28s} {n_in:3d} -> {n_out:3d}")
        results[min_words] = {"funnel": funnel, "scrub": scrub}
    print(f"\nscrub on the {len(final)} notes that stay: {scrub['replacements']}")
    kept_ids = {d["id"] for d in final}
    before = next(n for n in notes if n["id"] in kept_ids)
    after = next(d for d in final if d["id"] == before["id"])
    print("\nbefore:", before["text"])
    print("after: ", after["text"])
    save_results("d08_clinical_stream", {"min_words": results})


if __name__ == "__main__":
    run_and_save("d08_clinical_stream", main)
