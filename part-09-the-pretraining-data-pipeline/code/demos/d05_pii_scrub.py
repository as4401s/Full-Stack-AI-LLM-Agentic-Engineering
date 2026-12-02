"""Demo 5 - the PII scrub: what a pattern can find, and what it cannot.

What it does: scrubs a line of invented text with every kind of detail (e-mail, phone, record number, birth date, public and private IP
address, a known name), then scrubs a web page whose author name nobody listed, and counts the placeholders.
What it needs: only the Python standard library.
What to expect: six kinds of detail become placeholders; the private IP address stays; a name that is not in the list stays too.
Run it: python -m demos.d05_pii_scrub
"""
from pipeline_lab.clean import clean_lines, scrub_pii
from pipeline_lab.pipeline import DATA_DIR, read_jsonl
from pipeline_lab.report import run_and_save, save_results


def main():
    line = ("Patient Mara Lindqvist (born 14 March 1984, record MRN-483920) wrote on 2 June 2026 from 8.8.8.8 and from the office computer "
            "192.168.0.7. Contact: mara.lindqvist@example.org or +49 30 5550142. Year 2026, room 12.")
    scrubbed, counts = scrub_pii(line, names=["Mara Lindqvist"])
    print("before:", line)
    print("after: ", scrubbed)
    print("counts:", counts)
    pages = read_jsonl(DATA_DIR / "mini_web.jsonl")
    page = next(p for p in pages if "Written by" in p["text"])
    body = clean_lines(page["text"])                       # the article text without menus, banners and footers
    tail = body[body.index("Written by"):]
    scrubbed_tail, tail_counts = scrub_pii(tail)
    print("\na web page ends with:      ", tail)
    print("after the scrub:           ", scrubbed_tail)
    print("counts:", tail_counts, "- the author's name is still there, because no list and no pattern covers it")
    save_results("d05_pii_scrub", {"line_counts": counts, "tail_counts": tail_counts})


if __name__ == "__main__":
    run_and_save("d05_pii_scrub", main)
