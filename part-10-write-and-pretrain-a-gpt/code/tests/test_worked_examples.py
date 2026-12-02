"""Tests for worked_examples.py: every hand-calculated number in the video appears in its output."""
import contextlib
import io

import worked_examples


def output():
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        worked_examples.main()
    return buffer.getvalue()


def test_numbers_from_the_video_are_printed():
    text = output()
    for expected in ("ln(1025) = 6.9324", "131,072 ids per optimizer step", "270,976", "336,576", "49,031,680", "3e+17 FLOPs", "3,000 s = 50 minutes",
                     "lr = 3.300e-04", "[0.6, 0.8]", "[0.89, 2.08]", "same gradient: True", "14.0 GB on each GPU", "[0.4, -0.2]"):
        assert expected in text, expected


def test_effective_batch_and_budget_arithmetic():
    assert 16 * 8 * 1024 == 131_072
    assert 6 * 50e6 * 1e9 == 3e17
