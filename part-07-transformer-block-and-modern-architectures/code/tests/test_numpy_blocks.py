"""Tests for numpy_blocks.py, count_params.py and worked_examples.py (NumPy and the standard library only)."""
import contextlib
import io
import json
from pathlib import Path

import numpy as np

import worked_examples
from block_lab import numpy_blocks as nb
from block_lab.count_params import blocks_estimate, count_from_config

CONFIGS = Path(__file__).resolve().parents[2] / "data" / "configs"


def load(name):
    return json.loads((CONFIGS / name).read_text(encoding="utf-8"))


def test_rms_norm_of_one_two_three_four():
    out = nb.rms_norm([1, 2, 3, 4])
    assert np.allclose(out, [0.3651, 0.7303, 1.0954, 1.4606], atol=1e-4)
    assert np.isclose((out ** 2).mean(), 1.0)
    assert np.allclose(nb.rms_norm([10, 20, 30, 40]), out)         # the size of the input is removed


def test_layer_norm_has_mean_zero_and_spread_one():
    out = nb.layer_norm([1, 2, 3, 4])
    assert np.allclose(out, [-1.3416, -0.4472, 0.4472, 1.3416], atol=1e-4)
    assert np.isclose(out.mean(), 0.0) and np.isclose(out.std(), 1.0)


def test_swiglu_hand_example():
    x = np.array([1.0, 2.0])
    out, gate, up = nb.swiglu(x, np.array([[1.0, 0.0, -2.0], [0.0, 1.0, 0.0]]), np.array([[1.0, 1.0, 1.0], [1.0, 0.0, 2.0]]),
                              np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]))
    assert np.allclose(gate, [0.7311, 1.7616, -0.2384], atol=1e-4)
    assert np.allclose(out, [1.0011, 0.5696], atol=1e-4)


def test_router_shares_add_up_to_one_and_top_one_is_certain():
    idx, shares = nb.top_k_router([2.0, 0.5, 1.0, -1.0], 2)
    assert idx.tolist() == [0, 2] and np.allclose(shares, [0.7311, 0.2689], atol=1e-4) and np.isclose(shares.sum(), 1)
    idx1, shares1 = nb.top_k_router([2.0, 0.5, 1.0, -1.0], 1)
    assert idx1.tolist() == [0] and shares1.tolist() == [1.0]


def test_kv_memory_ratios_at_mistral_sizes():
    mha, gqa, mqa = (nb.kv_cache_bytes_per_token(32, n, 128) for n in (32, 8, 1))
    assert (mha, gqa, mqa) == (524288, 131072, 16384) and mha // gqa == 4 and gqa * 32768 == 4 * 2 ** 30


def test_reading_rule_cell_counts():
    assert nb.causal_cells(4) == 10 and nb.window_cells(8, 3) == 21 and nb.causal_cells(8) == 36
    assert nb.window_cells(8, 8) == nb.causal_cells(8)               # a window as long as the text changes nothing


def test_parameter_totals_of_the_real_configs():
    assert count_from_config(load("mistral_7b_v0.1.json"))["total"] == 7_241_732_096
    mix = count_from_config(load("mixtral_8x7b_v0.1.json"))
    assert mix["total"] == 46_702_792_704 and mix["active"] == 12_879_925_248
    assert count_from_config(load("gpt2_small.json"))["total"] == 124_439_808


def test_twelve_d_squared_rule_for_gpt2_small_sizes():
    per_layer, blocks = blocks_estimate(768, 12)
    assert per_layer == 7_077_888 and blocks == 84_934_656


def test_worked_examples_print_the_numbers_of_the_video():
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        worked_examples.main()
    text = buffer.getvalue()
    for needle in ("[0.3651, 0.7303, 1.0954, 1.4606]", "84,934,656", "7,241,732,096", "12,879,925,248", "[0.7311, 0.2689]", "16.00 GiB", "373,867,520"):
        assert needle in text, needle
