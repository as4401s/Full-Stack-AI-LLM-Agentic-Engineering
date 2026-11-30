"""tiny_gpt.py - a small decoder-only model in NumPy, built to show what generation costs.

What it does
    A GPT with random (untrained) numbers: embeddings plus positions, a few blocks (RMSNorm, causal attention, a feed-forward step),
    a final norm and a table that turns the last vector into one score per token. It can run with or without a KV cache.
    Random numbers give meaningless words; the point is the cost of each way of generating, not the text.

What it needs
    NumPy.

What to expect
    forward(tokens, cache) pushes the new tokens through every block and returns the scores for the new positions. With a cache it
    reads the saved keys and values; without one it recomputes them for the whole text. Both give the same scores.
"""
from dataclasses import dataclass

import numpy as np

from .kv_cache import KVCache


@dataclass
class Config:
    """Sizes of the model. vocab 256 means one token for every byte, so any text can be a prompt."""
    vocab: int = 256
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 512
    max_len: int = 512
    seed: int = 0

    @property
    def head_dim(self):
        return self.d_model // self.n_heads


def rms_norm(x, weight, eps=1e-6):
    """Divide each row by its root mean square, then scale (the norm of lesson 7)."""
    return x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + eps) * weight


def gelu(x):
    """A smooth switch used in the feed-forward step."""
    return 0.5 * x * (1.0 + np.tanh(0.7978845608 * (x + 0.044715 * x ** 3)))


def softmax(scores):
    """Scores to shares that add up to 1 (the largest score is subtracted first for safety)."""
    e = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def positions_table(max_len, d_model):
    """Sinusoidal position numbers (lesson 5), added to the token numbers so the model knows the order."""
    pos = np.arange(max_len)[:, None]
    i = np.arange(d_model // 2)[None, :]
    angle = pos / (10000 ** (2 * i / d_model))
    table = np.zeros((max_len, d_model), dtype=np.float32)
    table[:, 0::2] = np.sin(angle)
    table[:, 1::2] = np.cos(angle)
    return table


class TinyGPT:
    """The model. Every weight is drawn from a seeded random generator, so every run gives the same numbers."""

    def __init__(self, cfg=None, noise=0.0, noise_seed=1):
        self.cfg = cfg or Config()
        c = self.cfg
        rng = np.random.default_rng(c.seed)
        s = 2.0 / np.sqrt(c.d_model)                 # size of the block numbers; large enough that the text depends on the context

        def w(*shape, scale=s):
            return rng.normal(0.0, scale, shape).astype(np.float32)

        self.tok = w(c.vocab, c.d_model, scale=1.0)
        self.pos = positions_table(c.max_len, c.d_model) * 0.5
        self.blocks = []
        for _ in range(c.n_layers):
            self.blocks.append(dict(norm1=np.ones(c.d_model, np.float32), wq=w(c.d_model, c.d_model), wk=w(c.d_model, c.d_model),
                                    wv=w(c.d_model, c.d_model), wo=w(c.d_model, c.d_model), norm2=np.ones(c.d_model, np.float32),
                                    w1=w(c.d_model, c.d_ff), w2=w(c.d_ff, c.d_model)))
        self.final_norm = np.ones(c.d_model, np.float32)
        self.out = w(c.d_model, c.vocab, scale=2.0 / np.sqrt(c.d_model))      # the table that turns a vector into one score per token
        if noise > 0:                                # a drafter: the same model with a little noise on every block number
            nrng = np.random.default_rng(noise_seed)
            for b in self.blocks:
                for key in ("wq", "wk", "wv", "wo", "w1", "w2"):
                    b[key] = b[key] + nrng.normal(0.0, noise * s, b[key].shape).astype(np.float32)
        self.token_passes = 0                        # how many token positions went through all blocks (the cost counter)

    def new_cache(self):
        c = self.cfg
        return KVCache(c.n_layers, c.n_heads, c.head_dim, c.max_len)

    def parameter_count(self):
        """Every learned number: token table, output table, final norm and the numbers of each block."""
        n = self.tok.size + self.out.size + self.final_norm.size
        for b in self.blocks:
            n += sum(v.size for v in b.values())
        return n

    def forward(self, tokens, cache=None, all_logits=False):
        """Push `tokens` (the new positions) through the model.

        With a cache: the new positions start after the saved ones, new keys and values are written to the cache, attention reads the
        cache. Without a cache: `tokens` must be the whole text, and every key and value is computed again.
        Returns the scores of the last position (or of every new position when all_logits is True)."""
        c = self.cfg
        tokens = np.asarray(tokens)
        T = len(tokens)
        start = cache.length if cache is not None else 0
        self.token_passes += T
        x = self.tok[tokens] + self.pos[start:start + T]
        for layer, b in enumerate(self.blocks):
            h = rms_norm(x, b["norm1"])
            q = (h @ b["wq"]).reshape(T, c.n_heads, c.head_dim)
            k = (h @ b["wk"]).reshape(T, c.n_heads, c.head_dim)
            v = (h @ b["wv"]).reshape(T, c.n_heads, c.head_dim)
            if cache is not None:
                cache.append(layer, k, v)
                keys, values = cache.get(layer, extra=T)       # the saved notes plus the new ones
            else:
                keys, values = k, v
            scores = np.einsum("thd,shd->hts", q, keys) / np.sqrt(c.head_dim)          # (heads, new tokens, all tokens so far)
            rows = start + np.arange(T)[:, None]                                       # position of each new token
            cols = np.arange(keys.shape[0])[None, :]
            scores = np.where(cols <= rows, scores, -1e9)                              # a token sees itself and the past only
            attn = np.einsum("hts,shd->thd", softmax(scores), values).reshape(T, c.d_model)
            x = x + attn @ b["wo"]
            h = rms_norm(x, b["norm2"])
            x = x + gelu(h @ b["w1"]) @ b["w2"]
        if cache is not None:
            cache.commit(T)
        x = rms_norm(x, self.final_norm)
        return (x @ self.out) if all_logits else (x[-1] @ self.out)
