"""Tests for the KV cache, the tiny GPT, generate.py, gpu_calc.py, decoding.py and the demos (NumPy and the standard library only)."""
import contextlib
import io
import re

import numpy as np
import pytest

import gpu_calc
import worked_examples
from demos import d02_operation_counts, d03_kv_memory, d05_bandwidth_speed, d07_speculative, d08_constrained, d09_thinking_budget
from generate import generate_no_cache, generate_with_cache
from inference_lab import report
from inference_lab.decoding import (DigitsGrammar, constrained_generate, expected_tokens_per_pass, masked_softmax, speculative_generate,
                                    thinking_seconds)
from inference_lab.kv_cache import kv_cache_bytes
from inference_lab.tiny_gpt import Config, TinyGPT

GIB = 2 ** 30


@pytest.fixture(scope="module")
def model():
    return TinyGPT(Config())


@pytest.fixture(scope="module")
def prompt():
    return np.random.default_rng(7).integers(0, 256, 32).tolist()


def capture(fn):
    """Run fn and return everything it printed."""
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        fn()
    return buffer.getvalue()


@pytest.fixture(autouse=True)
def keep_data_folder_clean(tmp_path, monkeypatch):
    """Demos save results; point them at a temporary folder so the tests leave data/ untouched."""
    monkeypatch.setattr(report, "RESULTS_DIR", tmp_path / "results")


# ---- the KV-cache memory formula -------------------------------------------------------------------------------------------------

def test_kv_bytes_per_token_and_per_chat():
    assert kv_cache_bytes(32, 8, 128, 1) == 131_072                          # 128 KiB for every token
    assert kv_cache_bytes(32, 8, 128, 8192) == GIB                           # exactly 1 GiB for 8,192 tokens
    assert kv_cache_bytes(32, 8, 128, 8192, batch=3) == 3 * GIB
    assert kv_cache_bytes(32, 32, 128, 8192) == 4 * GIB                      # 32 key-value heads: 4 times more


def test_forty_gb_holds_37_chats():
    assert gpu_calc.conversations_that_fit(40e9, GIB) == 37


def test_real_cache_bytes_equal_the_formula(model, prompt):
    cache = model.new_cache()
    model.forward(prompt, cache)
    c = model.cfg
    assert cache.length == len(prompt)
    assert cache.nbytes_used == kv_cache_bytes(c.n_layers, c.n_heads, c.head_dim, len(prompt), bytes_per=4)


# ---- the generation loop ---------------------------------------------------------------------------------------------------------

def test_cache_gives_the_same_scores_as_recomputing(model, prompt):
    cache = model.new_cache()
    prefill = model.forward(prompt, cache)
    assert np.allclose(prefill, model.forward(prompt), atol=1e-5)
    token = int(np.argmax(prefill))
    cached = model.forward([token], cache)
    assert np.allclose(cached, model.forward(prompt + [token]), atol=1e-4)


def test_both_loops_write_the_same_tokens(model, prompt):
    assert generate_no_cache(model, prompt, 20) == generate_with_cache(model, prompt, 20)
    assert len(set(generate_with_cache(model, prompt, 60))) > 5               # the text really depends on the context


def test_token_passes_are_6225_and_149(model):
    p = np.random.default_rng(3).integers(0, 256, 100).tolist()
    model.token_passes = 0
    generate_no_cache(model, p, 50)
    assert model.token_passes == 6225 == d02_operation_counts.passes_without_cache(100, 50)
    model.token_passes = 0
    generate_with_cache(model, p, 50)
    assert model.token_passes == 149 == d02_operation_counts.passes_with_cache(100, 50)


# ---- the calculator --------------------------------------------------------------------------------------------------------------

def test_calculator_prints_the_lesson_numbers():
    out = capture(lambda: gpu_calc.main(["--preset", "llama3-8b"]))
    for text in ("131,072 bytes", "1.000 GiB", "37 conversations", "62.5 tokens per second", "58.6 tokens per second"):
        assert text in out


def test_decode_speed_limit():
    assert gpu_calc.decode_tokens_per_second(16e9, 0, 1e12) == pytest.approx(62.5)
    assert gpu_calc.decode_tokens_per_second(16e9, GIB, 1e12) == pytest.approx(58.6, abs=0.05)


# ---- speculative decoding ----------------------------------------------------------------------------------------------------------

def test_expected_tokens_formula():
    assert expected_tokens_per_pass(0.8, 4) == pytest.approx(3.3616)
    assert expected_tokens_per_pass(0.8, 4) == pytest.approx(sum(0.8 ** i for i in range(5)))


@pytest.mark.parametrize("noise", [0.0, 0.06])
def test_speculative_text_equals_greedy_text(model, prompt, noise):
    drafter = TinyGPT(Config(), noise=noise)
    text, stats = speculative_generate(model, drafter, prompt, 60, k=4)
    assert text == generate_with_cache(model, prompt, 60)
    assert stats["cycles"] < 59                                              # fewer large passes than one per token
    if noise == 0.0:
        assert stats["accepted"] == stats["drafted"]                         # a perfect drafter is always accepted


# ---- constrained decoding ----------------------------------------------------------------------------------------------------------

def test_mask_gives_zero_to_blocked_tokens():
    shares = masked_softmax(np.array([3.0, 1.0, 0.0, 2.0, -1.0]), [1, 2, 4])
    assert np.allclose(shares, [0, 0.6652, 0.2447, 0, 0.0900], atol=1e-4)
    assert np.isclose(shares.sum(), 1.0)


def test_constrained_text_always_has_the_shape(model):
    shape = re.compile(r'^\{"id": \d{1,3}\}$')
    rng = np.random.default_rng(5)
    for _ in range(10):
        text, sizes = constrained_generate(model, rng.integers(0, 256, 16).tolist(), DigitsGrammar())
        assert shape.match(text)
        assert sizes[:7] == [1] * 7                                          # the fixed start leaves one choice at each step


def test_thinking_seconds():
    assert thinking_seconds(2000, 0.0171) == pytest.approx(34.2)


# ---- demos and worked examples -------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("demo, expected", [
    (d02_operation_counts, "6,225"),
    (d03_kv_memory, "37 whole conversations fit"),
    (d05_bandwidth_speed, "62.5 tokens per second"),
    (d07_speculative, "same text: True"),
    (d08_constrained, "20 of 20"),
    (d09_thinking_budget, "37 chats"),
])
def test_demo_output(demo, expected):
    assert expected in capture(demo.main)


def test_worked_examples_numbers():
    out = capture(worked_examples.main)
    for text in ("= 15 passes", "6,225", "149", "131,072 bytes", "1.000 GiB", "37 whole chats", "62.5 tokens per second", "58.6 tokens per second",
                 "3.3616", "0.6652", "0.2447", "0.0900", "34.1 s"):
        assert text in out
