"""moe.py - a mixture of experts: a router sends each token to a few specialist feed-forward networks.

What it does
    A small table (the router) gives every token one score per expert. The top_k best-scoring experts work on the token, and their
    outputs are blended with shares made by softmax over those top scores. Every expert is an ordinary SwiGLU network. The model
    owns the weights of ALL experts (the total) but each token only uses top_k of them (the active part).

What it needs
    PyTorch.

What to expect
    MoE(d_model, d_hidden, n_experts, top_k)(x) keeps the shape of x. return_routing=True also gives, for every token, the chosen
    experts and their shares (the shares of one token add up to 1).
"""
import torch
from torch import nn

from .swiglu import SwiGLU


class MoE(nn.Module):
    """Router plus experts."""

    def __init__(self, d_model, d_hidden, n_experts, top_k):
        super().__init__()
        self.top_k = top_k
        self.router = nn.Linear(d_model, n_experts, bias=False)                       # one score per expert for each token
        self.experts = nn.ModuleList([SwiGLU(d_model, d_hidden) for _ in range(n_experts)])

    def forward(self, x, return_routing=False):
        shape = x.shape
        flat = x.reshape(-1, shape[-1])                                  # treat every token on its own: (tokens, d_model)
        scores = self.router(flat)                                       # (tokens, experts)
        best_scores, best_experts = scores.topk(self.top_k, dim=-1)      # the top_k highest scores for each token
        shares = torch.softmax(best_scores, dim=-1)                      # shares of the chosen experts add up to 1
        out = torch.zeros_like(flat)
        for e, expert in enumerate(self.experts):
            rows, slot = (best_experts == e).nonzero(as_tuple=True)      # the tokens that chose expert e, and in which slot
            if rows.numel() == 0:
                continue                                                 # nobody chose this expert in this batch
            contribution = shares[rows, slot].unsqueeze(-1) * expert(flat[rows])   # its blend share times its answer
            out.index_add_(0, rows, contribution)                        # add it into the right tokens
        out = out.reshape(shape)
        return (out, best_experts.reshape(*shape[:-1], -1), shares.reshape(*shape[:-1], -1)) if return_routing else out
