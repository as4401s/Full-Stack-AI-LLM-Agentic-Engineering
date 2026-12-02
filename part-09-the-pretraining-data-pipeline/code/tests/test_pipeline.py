"""Tests for the whole pipeline on the bundled invented data, and for the worked examples."""
import io
from contextlib import redirect_stdout

import worked_examples
from pipeline_lab.pipeline import DATA_DIR, read_jsonl, run_pipeline


def test_funnel_on_the_invented_web_crawl():
    final, funnel, removed, scrub = run_pipeline(read_jsonl(DATA_DIR / "mini_web.jsonl"))
    assert [(n_in, n_out) for _, n_in, n_out in funnel] == [(76, 62), (62, 48), (48, 30), (30, 30)]
    assert scrub["pages_changed"] == 8 and scrub["replacements"] == {"EMAIL": 8, "PHONE": 8}
    assert sum(1 for stage, _, _ in removed if stage == "language ID") == 14
    assert sum(1 for stage, _, why in removed if why.startswith("exact copy")) == 10
    assert sum(1 for stage, _, why in removed if why.startswith("near copy")) == 8


def test_no_menu_or_banner_line_survives():
    final, *_ = run_pipeline(read_jsonl(DATA_DIR / "mini_web.jsonl"))
    for d in final:
        assert "cookie" not in d["text"].lower() and "Accept all" not in d["text"] and "JavaScript" not in d["text"]


def test_clinical_notes_need_the_lower_word_limit():
    notes = read_jsonl(DATA_DIR / "clinical_notes.jsonl")
    names = (DATA_DIR / "patient_names.txt").read_text(encoding="utf-8").split("\n")[:-1]
    assert run_pipeline(notes, min_words=50, names=names)[1][1][2] == 0
    final, funnel, _, scrub = run_pipeline(notes, min_words=20, names=names)
    assert [(a, b) for _, a, b in funnel] == [(60, 60), (60, 60), (60, 53), (53, 53)]
    assert scrub["replacements"] == {"EMAIL": 53, "ID": 53, "DATE_OF_BIRTH": 53, "PHONE": 53, "NAME": 53}
    assert not any("@" in d["text"] or "MRN-" in d["text"] for d in final)


def test_worked_examples_print_the_numbers_of_the_video():
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        worked_examples.main()
    text = buffer.getvalue()
    for expected in ("Jaccard = 4/8 = 0.5", "signature A = (2, 0, 1, 0), signature B = (0, 0, 2, 0)", "chance = 0.0607", "chance = 0.9999",
                     "50,000,000 parameters x 20 = 1,000,000,000 tokens", "1,875 tokens per parameter", "30/200 = 0.15", "share 5/9 = 0.556"):
        assert expected in text
