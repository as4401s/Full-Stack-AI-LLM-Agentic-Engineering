"""test_bakeoff.py - checks that need no model: price maths, the catalogue, the task file, the router and the gateway guard."""
import pytest

from bakeoff.catalog import MODELS
from bakeoff.checks import load_tasks, rule_check
from bakeoff.gateway import ask, request_for
from bakeoff.prices import cascade_cost_per_day, cost_per_day
from bakeoff.router import agree, is_risky, route


def test_the_lesson_price_example():
    assert cost_per_day(10_000, 3000, 500, 3, 15) == pytest.approx(165)
    assert cost_per_day(10_000, 3000, 1000, 3, 15) == pytest.approx(240)
    assert cascade_cost_per_day(10_000, 0.2, 5.5, 110) == pytest.approx(33)


def test_six_models_three_run_three_shown():
    assert len(MODELS) == 6
    assert sum(m.run_here for m in MODELS) == 3
    assert all(m.open_weight == m.run_here for m in MODELS)
    assert all(m.in_price >= 0 and m.out_price >= 0 for m in MODELS)


def test_twenty_questions_each_with_rules():
    tasks = load_tasks()
    assert len(tasks) == 20 and len({t["id"] for t in tasks}) == 20
    assert all(t["checks"] for t in tasks)
    assert rule_check(tasks[0]["checks"], "We open at 8:00.")[0]


def test_paid_models_are_not_called_by_default():
    with pytest.raises(ValueError):
        ask("haiku", "Hello")
    request = request_for("qwen", "Hello")
    assert request["model"] == "ollama_chat/qwen3:0.6b" and request["reasoning_effort"] == "none"
    assert "api_key" not in request_for("luna", "Hello")


def test_router_sends_risky_and_unsure_messages_up():
    assert is_risky("I have chest pain right now.") and not is_risky("Where can I park?")
    assert agree("We open at 8:00.", "On Monday we open at 8:00.") and not agree("It is 25 euros.", "It is 30 euros.")
    same = route("How much is a flu shot?", lambda seed: "A flu shot costs 25 euros.", lambda: "BIG")
    assert same[1] == "small"
    different = route("How much is a flu shot?", lambda seed: f"It costs {20 + seed} euros.", lambda: "BIG")
    assert different[:2] == ("BIG", "big")
    assert route("I have a rash.", lambda seed: "x", lambda: "BIG")[2] == "risky topic"
