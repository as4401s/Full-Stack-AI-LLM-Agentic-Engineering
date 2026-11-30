"""attention.py - causal self-attention with shared keys and values (multi-head, grouped-query or multi-query).

What it does
    The same four steps as lesson 6 (scores, divide by the square root of the head size, softmax with the future switched off,
    weighted sum of the values), with one change: there are n_heads query heads but only n_kv_heads key-value heads.
    Each key-value head is shared by a group of n_heads / n_kv_heads query heads. The keys and values are what a model must
    keep in memory while it writes text, so fewer key-value heads mean a smaller memory.

What it needs
    PyTorch.

What to expect
    n_kv_heads == n_heads: ordinary multi-head attention. n_kv_heads == 1: multi-query attention. In between: grouped-query attention.
    Query head h reads key-value head h // (n_heads // n_kv_heads). The output has the shape of the input.
"""
import math

import torch
from torch import nn


class CausalSelfAttention(nn.Module):
    """Attention for one block: four learned tables (query, key, value, output), a split into heads and a mix at the end."""

    def __init__(self, d_model, n_heads, n_kv_heads):
        super().__init__()
        assert d_model % n_heads == 0 and n_heads % n_kv_heads == 0
        self.n_heads, self.n_kv_heads = n_heads, n_kv_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=False)       # one query per head
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)    # fewer keys: shared by a group of heads
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)    # fewer values: shared by a group of heads
        self.o_proj = nn.Linear(n_heads * self.head_dim, d_model, bias=False)       # mixes the heads back into one vector

    def forward(self, x, return_weights=False):
        batch, seq, _ = x.shape
        q = self.q_proj(x).view(batch, seq, self.n_heads, self.head_dim).transpose(1, 2)      # (batch, heads, seq, head size)
        k = self.k_proj(x).view(batch, seq, self.n_kv_heads, self.head_dim).transpose(1, 2)   # (batch, kv heads, seq, head size)
        v = self.v_proj(x).view(batch, seq, self.n_kv_heads, self.head_dim).transpose(1, 2)
        group = self.n_heads // self.n_kv_heads                       # how many query heads share one key-value head
        k = k.repeat_interleave(group, dim=1)                         # copy each shared key head for its group of query heads
        v = v.repeat_interleave(group, dim=1)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)   # steps 1 and 2: scores, divided by the square root of d
        future = torch.triu(torch.ones(seq, seq, dtype=torch.bool, device=x.device), diagonal=1)
        scores = scores.masked_fill(future, float("-inf"))            # the causal mask: nobody reads the future
        weights = torch.softmax(scores, dim=-1)                       # step 3: each row of shares adds up to 1
        mixed = (weights @ v).transpose(1, 2).reshape(batch, seq, self.n_heads * self.head_dim)   # step 4: weighted sum, heads side by side
        out = self.o_proj(mixed)
        return (out, weights) if return_weights else out
