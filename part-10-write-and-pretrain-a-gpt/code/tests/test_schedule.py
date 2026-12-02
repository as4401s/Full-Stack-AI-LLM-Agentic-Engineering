"""Tests for schedule.py: the learning-rate plan of the video (peak 6e-4, warmup 500, 5,000 steps)."""
import math

import pytest

from gpt_lab.schedule import cosine_lr

PLAN = dict(warmup=500, max_steps=5000, peak=6e-4)


def test_warmup_climbs_in_equal_steps():
    assert cosine_lr(249, **PLAN) == pytest.approx(3.0e-4)          # halfway through warmup: half of the peak
    assert cosine_lr(499, **PLAN) == pytest.approx(6.0e-4)          # the last warmup step reaches the peak
    assert cosine_lr(0, **PLAN) == pytest.approx(6.0e-4 / 500)


def test_glide_starts_at_the_peak_and_ends_at_one_tenth():
    assert cosine_lr(500, **PLAN) == pytest.approx(6.0e-4)
    assert cosine_lr(4999, **PLAN) == pytest.approx(6.0e-5, rel=1e-3)
    assert cosine_lr(5000, **PLAN) == pytest.approx(6.0e-5)


def test_halfway_down_the_glide_is_the_midpoint():
    assert cosine_lr(2750, **PLAN) == pytest.approx(3.3e-4)         # min + 0.5 x (peak - min)


def test_the_plan_never_rises_after_warmup():
    values = [cosine_lr(s, **PLAN) for s in range(500, 5000)]
    assert all(a >= b for a, b in zip(values, values[1:]))


def test_custom_floor():
    assert cosine_lr(5000, warmup=10, max_steps=100, peak=1.0, min_lr=0.25) == 0.25
    assert math.isclose(cosine_lr(10, warmup=10, max_steps=100, peak=1.0, min_lr=0.25), 1.0)
