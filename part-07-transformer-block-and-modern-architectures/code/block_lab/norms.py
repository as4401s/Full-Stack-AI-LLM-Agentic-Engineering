"""norms.py - LayerNorm and RMSNorm as small PyTorch modules.

What it does
    Both keep the numbers of a token vector at a steady size before attention or the feed-forward network reads them.
    LayerNorm subtracts the average and divides by the spread. RMSNorm only divides by the root of the mean of the squares,
    which saves one step and works just as well in practice. Both end with a learned gain (a list of numbers, one per slot).

What it needs
    PyTorch.

What to expect
    RMSNorm(4)(tensor([[1., 2., 3., 4.]])) gives about [0.3651, 0.7303, 1.0954, 1.4606] (the gain starts at 1 for every slot).
"""
import torch
from torch import nn


class LayerNorm(nn.Module):
    """LayerNorm: (x - mean) / sqrt(variance + eps), then times a learned gain and plus a learned shift."""

    def __init__(self, d_model, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.gain = nn.Parameter(torch.ones(d_model))      # learned scale, starts at 1
        self.shift = nn.Parameter(torch.zeros(d_model))    # learned shift, starts at 0

    def forward(self, x):
        centred = x - x.mean(dim=-1, keepdim=True)                              # step 1: average becomes zero
        spread = torch.sqrt(centred.pow(2).mean(dim=-1, keepdim=True) + self.eps)   # step 2: the spread of the numbers
        return centred / spread * self.gain + self.shift


class RMSNorm(nn.Module):
    """RMSNorm: x / sqrt(mean(x squared) + eps), then times a learned gain."""

    def __init__(self, d_model, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.gain = nn.Parameter(torch.ones(d_model))      # learned scale, starts at 1

    def forward(self, x):
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)         # the typical size of the numbers
        return x / rms * self.gain
