"""numpy_blocks.py - the small pieces of a Transformer block, with plain NumPy, for the hand calculations in lesson 7.

What it does
    Gives a few short functions for the ideas of the lesson: the two normalizations (LayerNorm and RMSNorm), the SwiGLU gate,
    the router of a mixture of experts, grouped-query attention bookkeeping (which query head reads which key-value head,
    and how much memory the saved keys and values need) and the number of attention cells of each reading rule.

What it needs
    NumPy.

What to expect
    Every function is a few lines long and returns plain numbers, so each result can be checked on a calculator. worked_examples.py
    calls them in the order of the video.
"""
import math

import numpy as np


def layer_norm(x, eps=0.0):
    """LayerNorm: subtract the mean, then divide by the standard deviation (eps keeps the division safe in real models)."""
    x = np.asarray(x, dtype=float)
    centred = x - x.mean()                           # step 1: move the average to zero
    return centred / math.sqrt((centred ** 2).mean() + eps)   # step 2: make the spread (standard deviation) one


def rms_norm(x, gain=None, eps=0.0):
    """RMSNorm: divide by the root of the mean of the squares (no mean subtracted); an optional learned gain scales each slot."""
    x = np.asarray(x, dtype=float)
    rms = math.sqrt((x ** 2).mean() + eps)           # root mean square: the typical size of the numbers
    out = x / rms
    return out if gain is None else out * np.asarray(gain, dtype=float)


def sigmoid(z):
    """The S-shaped curve 1 / (1 + e^-z): close to 0 for very negative z, close to 1 for large z."""
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float)))


def silu(z):
    """SiLU (also called swish): z times sigmoid(z). A smooth dimmer: nearly 0 for negative z, nearly z for large z."""
    z = np.asarray(z, dtype=float)
    return z * sigmoid(z)


def swiglu(x, w_gate, w_up, w_down):
    """SwiGLU feed-forward: down( silu(x.gate) * (x.up) ). The gate decides, slot by slot, how much of the 'up' signal passes."""
    gate = silu(x @ w_gate)                          # the dimmer settings, one per hidden slot
    up = x @ w_up                                    # the proposed signal, one per hidden slot
    return (gate * up) @ w_down, gate, up


def top_k_router(scores, k):
    """Pick the k highest router scores and turn them into shares with softmax (as Mixtral does). Returns (indices, shares)."""
    scores = np.asarray(scores, dtype=float)
    idx = np.argsort(-scores, kind="stable")[:k]     # positions of the k biggest scores, biggest first
    chosen = scores[idx]
    exps = np.exp(chosen - chosen.max())             # subtract the max so big scores cannot overflow
    return idx, exps / exps.sum()


def kv_head_for_query_head(h, n_heads, n_kv_heads):
    """Grouped-query attention: query head h reads key-value head h // (n_heads / n_kv_heads)."""
    assert n_heads % n_kv_heads == 0
    return h // (n_heads // n_kv_heads)


def kv_cache_bytes_per_token(n_layers, n_kv_heads, head_dim, bytes_per_number=2):
    """Memory for the saved keys AND values of one token: 2 (k and v) x layers x kv heads x head size x bytes per number."""
    return 2 * n_layers * n_kv_heads * head_dim * bytes_per_number


def causal_cells(n):
    """How many (listener, speaker) cells a left-to-right reader may use for n tokens: 1 + 2 + ... + n."""
    return n * (n + 1) // 2


def window_cells(n, window):
    """The same count when each token reads at most `window` tokens (itself and the window - 1 before it)."""
    return sum(min(i, window) for i in range(1, n + 1))
