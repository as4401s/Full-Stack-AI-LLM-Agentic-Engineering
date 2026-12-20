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
    for expected in ("= 1.5077", "= 1.0500", "6 / 13 = 46.2%", "= 0.7311", "= 0.3133", "= 0.5981", "= 0.60 to two decimals", "= 0.6931", "1.4142", "-0.7071", "2.6458",
                     "-0.3780", "= 0.0851", "16,000 numbers = 1.6%"):
        assert expected in text, expected
