"""gpt.py - a small GPT: token table, learned positions, a stack of blocks, a final normalization and an output table.

What it does
    Turns a row of token numbers into a score for every possible next token, at every position. Between the input table and the
    output table, the same block (block.py) is stacked n_layers times, each with its own learned numbers. generate() writes new
    tokens one at a time by always taking the highest score (greedy), so a run is repeatable.

What it needs
    PyTorch.

What to expect
    GPT(cfg)(idx) with idx of shape (batch, seq) returns logits of shape (batch, seq, vocab_size). count_params() adds up every
    learned number; the total matches the formula in count_params.py plus the learned position table.
"""
import torch
from torch import nn

from .block import TransformerBlock
from .norms import RMSNorm


class GPT(nn.Module):
    """Embedding + blocks + final norm + output table."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)       # one row for each token: the start of the notebook
        self.pos_emb = nn.Embedding(cfg.max_seq, cfg.d_model)          # one row for each position (learned)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])   # the same block shape, repeated
        self.final_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)   # notebook -> one score for every token

    def forward(self, idx):
        batch, seq = idx.shape
        positions = torch.arange(seq, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(positions)                # the notebook starts as token + position
        for block in self.blocks:
            x = block(x)                                               # each block adds its notes
        return self.lm_head(self.final_norm(x))                        # scores for the next token

    @torch.no_grad()
    def generate(self, idx, n_new):
        """Write n_new tokens, always taking the highest score. idx: (1, seq) tokens so far."""
        for _ in range(n_new):
            window = idx[:, -self.cfg.max_seq:]                        # the model reads at most max_seq tokens at once
            next_token = self(window)[:, -1].argmax(dim=-1, keepdim=True)
            idx = torch.cat([idx, next_token], dim=1)
        return idx

    def count_params(self):
        """Add up every learned number in the model."""
        return sum(p.numel() for p in self.parameters())
