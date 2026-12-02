"""Tests for clean.py: language ID, line rules, quality rules and the PII scrub."""
from pipeline_lab.clean import (clean_lines, identify_language, keep_language, keep_line, quality_failures, quality_metrics, scrub_pii)

ENGLISH = "The cat sat on the mat and it was happy with this warm place for the whole day."
GERMAN = "Der Fuchs lebt in der Natur und er ist ein Tier, das auch im Winter draußen bleibt."


def test_english_and_german_are_told_apart():
    assert identify_language(ENGLISH)[0] == "en"
    assert identify_language(GERMAN)[0] == "de"
    assert keep_language(ENGLISH) and not keep_language(GERMAN)


def test_text_without_common_words_is_unknown_and_stays_for_the_quality_rules():
    assert identify_language("cheap watches buy online") == ("unknown", 0.0)
    assert keep_language("cheap watches buy online")


def test_a_mixed_text_below_the_cutoff_is_dropped():
    mixed = "the of and to that der die das und ist"          # 5 English and 5 German hits: share 0.5
    assert identify_language(mixed)[1] <= 0.5 + 1e-9
    assert not keep_language(mixed)


def test_line_rules_keep_sentences_and_drop_menus_and_banners():
    assert keep_line("The red fox lives in forests and fields.")
    assert not keep_line("Home")                                        # fewer than 3 words
    assert not keep_line("Share on social media")                       # no sentence mark at the end
    assert not keep_line("We use cookies to give you the best experience.")   # cookie line
    assert not keep_line("Enable JavaScript to see all the features of this page.")
    text = "Menu\nThe fox lives in the forest.\nAccept all\nIt eats mice and berries."
    assert clean_lines(text) == "The fox lives in the forest.\nIt eats mice and berries."


def test_quality_metrics_on_a_known_text():
    m = quality_metrics("one two three\nfour five six")
    assert m["words"] == 6 and abs(m["mean_word_length"] - 22 / 6) < 1e-9 and m["duplicate_lines"] == 0


def test_short_text_fails_the_word_rule_and_passes_with_a_lower_limit():
    note = " ".join(["The nurse booked the visit with care."] * 1)
    assert any("fewer than 50" in f for f in quality_failures(note))
    assert quality_failures(note, min_words=5) == []


def test_symbol_ratio_rule():
    spam = " ".join(["#sale ... win the prize and that is the deal"] * 12)
    assert any("symbol ratio" in f for f in quality_failures(spam))


def test_repeated_lines_rule():
    page = "\n".join(["Click here to read more about the offer with us."] * 10 + ["Thank you for the visit to our page and that is all we have here today."])
    assert any("repeated lines" in f for f in quality_failures(page, min_words=10))


def test_keyword_stuffing_fails_the_common_word_rule():
    stuffing = " ".join(["cheap watches buy online best price discount"] * 10) + "."
    assert any("common English words" in f for f in quality_failures(stuffing))


def test_scrub_replaces_every_kind_and_leaves_private_addresses_and_years():
    text = "Mara Lindqvist (born 14 March 1984, MRN-483920) uses 8.8.8.8 and 192.168.0.7, mail mara@example.org, phone +49 30 5550142, in 2026."
    out, counts = scrub_pii(text, names=["Mara Lindqvist"])
    assert out == "<NAME> (born <DATE_OF_BIRTH>, <ID>) uses <IP> and 192.168.0.7, mail <EMAIL>, phone <PHONE>, in 2026."
    assert counts == {"EMAIL": 1, "ID": 1, "DATE_OF_BIRTH": 1, "PHONE": 1, "IP": 1, "NAME": 1}


def test_scrub_leaves_a_name_nobody_listed():
    out, counts = scrub_pii("Written by Anna Meier. Mail anna@example.org.")
    assert "Anna Meier" in out and counts == {"EMAIL": 1}
