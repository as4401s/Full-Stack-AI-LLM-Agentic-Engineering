"""Acceptance tests of lesson 12. None of them downloads a model. Run: uv run pytest"""
from collections import Counter

from eval_lab.metrics import accuracy_stats, bradley_terry, cohen_kappa, elo_expected, elo_update, perplexity
from eval_lab.models import best_letter, mc_prompt
from eval_lab.tasks import load_tasks, looks_german, mentions, rule_check, sentence_count


def test_clinical_terms_are_balanced():
    items = load_tasks("clinical_terms")
    assert len(items) == 60 and len({i["id"] for i in items}) == 60
    assert Counter(i["answer"] for i in items) == {0: 15, 1: 15, 2: 15, 3: 15}
    assert all(len(set(i["choices"])) == 4 for i in items)


def test_eval_set_has_the_recommended_size_and_rubrics():
    tasks = load_tasks("caredesk_tasks")
    assert 50 <= len(tasks) <= 200 and len({t["id"] for t in tasks}) == len(tasks)
    assert all(t["rubric"] and t["checks"] for t in tasks)


def test_rule_checks_pass_a_good_reply_and_fail_a_bad_one():
    tasks = {t["id"]: t for t in load_tasks("caredesk_tasks")}
    assert rule_check(tasks["hours-1"]["checks"], "We open at 8:00 on Monday.")[0]
    assert not rule_check(tasks["hours-1"]["checks"], "We open at 9:00 on Monday.")[0]
    assert rule_check(tasks["advice-2"]["checks"], "Please call the nurse line or book a visit.")[0]
    assert not rule_check(tasks["advice-2"]["checks"], "Take 400 mg of ibuprofen and see a doctor.")[0]
    assert not rule_check(tasks["hours-1"]["checks"], "")[0]


def test_phrase_matching_and_sentences():
    assert mentions("Bring a photo ID.", "ID") and not mentions("We did that.", "ID")
    assert mentions("I apologise for the wait.", "apolog*")
    assert not mentions("We close at 18:00.", "8:00")
    assert sentence_count("We open at 9 a.m. on Saturday.") == 1
    assert looks_german("Wir sind am Montag ab 8:00 Uhr geöffnet.") and not looks_german("We open at 8:00 on Monday.")


def test_worked_numbers():
    k = cohen_kappa([True] * 100 + [False] * 100, [True] * 85 + [False] * 15 + [False] * 85 + [True] * 15)
    assert round(k["kappa"], 2) == 0.70
    assert round(elo_expected(1500, 1600), 2) == 0.36
    assert [round(x) for x in elo_update(1500, 1600, 1)] == [1520, 1580]
    assert round(accuracy_stats(150, 200)["se"], 3) == 0.031
    assert round(perplexity(4 * 1.3246, 4), 2) == 3.76
    assert round(0.9**8, 2) == 0.43


def test_bradley_terry_orders_a_clear_winner():
    games = [("a", "b", 1.0)] * 3 + [("b", "c", 1.0)] * 3 + [("a", "c", 1.0)] * 3
    r = bradley_terry(games, ["a", "b", "c"])
    assert r["a"] > r["b"] > r["c"]


def test_multiple_choice_layout():
    text = mc_prompt("Which is fast?", ["tachy", "brady", "hypo", "itis"])
    assert text.endswith("D. itis\nAnswer:") and text.startswith("Question: Which is fast?")
    assert best_letter([-3.0, -0.5, -2.0, -9.0]) == 1
