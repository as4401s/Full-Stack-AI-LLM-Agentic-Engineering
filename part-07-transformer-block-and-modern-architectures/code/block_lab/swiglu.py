"""swiglu.py - the feed-forward network of a modern Transformer block (SwiGLU).

What it does
    Each token vector passes through three tables: a gate table and an up table both widen it, the gate is squeezed through
    SiLU (a smooth dimmer between "closed" and "open"), the two results are multiplied slot by slot, and a down table narrows the
    vector back to the width of the shared notebook. Every token is handled on its own: this is the token's private thinking time.

What it needs
    PyTorch.

What to expect
    SwiGLU(d_model, d_hidden)(x) keeps the shape of x. With d_hidden = 8/3 of d_model the three tables hold 8 x d_model^2 numbers,
    the same as an older network with two tables and a width of 4 x d_model.
"""
import torch.nn.functional as F
from torch import nn


class SwiGLU(nn.Module):
    """down( silu(gate(x)) * up(x) ): three tables, no biases."""

    def __init__(self, d_model, d_hidden):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_hidden, bias=False)   # the dimmer settings
        self.up_proj = nn.Linear(d_model, d_hidden, bias=False)     # the proposed signal
        self.down_proj = nn.Linear(d_hidden, d_model, bias=False)   # back to the width of the notebook

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
