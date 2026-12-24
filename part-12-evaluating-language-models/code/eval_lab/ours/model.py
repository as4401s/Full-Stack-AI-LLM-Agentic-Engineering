"""model.py - a GPT written out in full: input table, positions, N blocks, final normalization and an output table that shares the input table.

What it does
    Turns a row of token ids into one score for every possible next id, at every position.
        ids -> input table + position table -> N x (normalize, attend, add; normalize, think, add) -> final normalization -> output table
    The output table is the input table used a second time (weight tying), so the model keeps one table of vocab x width numbers
    instead of two. Every block is the pre-norm block of lesson 7: RMSNorm, causal attention and a SwiGLU feed-forward network.
    The class also builds the AdamW optimizer with the usual rule "weight decay only for the big tables, never for the small
    normalization weights", and writes new text one id at a time (generate).

What it needs
    PyTorch.

What to expect
    GPT(cfg)(ids) with ids of shape (batch, seq) returns scores of shape (batch, seq, vocab_size). At the first step the scores are
    nearly equal, so the loss is close to ln(vocab_size): ln(1025) = 6.933 for the lab model.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn


class RMSNorm(nn.Module):
    """Scale every token vector so its root-mean-square is 1, then multiply by one learned number per channel."""

    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))                    # learned scale per channel, starts at 1

    def forward(self, x):
        rms = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()   # 1 / root-mean-square (float32 for safety)
        return (x.float() * rms).type_as(x) * self.weight


class CausalSelfAttention(nn.Module):
    """Every token looks at itself and the tokens before it, and writes a weighted mix of what it finds."""

    def __init__(self, cfg):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0, "d_model must divide evenly by n_heads"
        self.n_heads = cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)  # one matrix makes the query, key and value of every head
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)     # mixes the heads back into one vector
        self.dropout = cfg.dropout

    def forward(self, x):
        batch, seq, width = x.shape
        q, k, v = self.qkv(x).split(width, dim=2)                      # three pieces, each (batch, seq, width)
        # reshape to (batch, heads, seq, head_width)
        q, k, v = (t.view(batch, seq, self.n_heads, width // self.n_heads).transpose(1, 2) for t in (q, k, v))
        # is_causal=True hides the future: position t may only look at positions 0..t
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0)
        out = out.transpose(1, 2).contiguous().view(batch, seq, width)
        return self.proj(out)


class SwiGLU(nn.Module):
    """The feed-forward network: a gate decides how much of each hidden channel passes, then a matrix returns to the model width."""

    def __init__(self, cfg):
        super().__init__()
        self.gate = nn.Linear(cfg.d_model, cfg.d_hidden, bias=False)
        self.up = nn.Linear(cfg.d_model, cfg.d_hidden, bias=False)
        self.down = nn.Linear(cfg.d_hidden, cfg.d_model, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    """Normalize, attend, add; normalize, think, add. Each step writes into the shared notebook instead of replacing it."""

    def __init__(self, cfg):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.ffn = SwiGLU(cfg)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class GPT(nn.Module):
    """Input table + position table, a stack of blocks, a final normalization and an output table that shares the input table."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)       # one row for each token id
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.d_model)       # one row for each position (learned)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)   # notebook -> one score for every token id
        if cfg.tie_weights:
            self.lm_head.weight = self.tok_emb.weight                  # WEIGHT TYING: one table, used for reading ids and for scoring ids
        self.apply(self._init_weights)
        # the two matrices that write into the notebook at the end of every block start smaller, so a deep stack starts calm
        for name, p in self.named_parameters():
            if name.endswith("attn.proj.weight") or name.endswith("ffn.down.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layers))

    @staticmethod
    def _init_weights(module):
        """Start every table and matrix with small random numbers (mean 0, spread 0.02)."""
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, ids):
        """Scores for the next id at every position: (batch, seq) -> (batch, seq, vocab_size)."""
        batch, seq = ids.shape
        assert seq <= self.cfg.block_size, f"the model reads at most {self.cfg.block_size} ids at once"
        positions = torch.arange(seq, device=ids.device)
        x = self.drop(self.tok_emb(ids) + self.pos_emb(positions))     # the notebook starts as token + position
        for block in self.blocks:
            x = block(x)                                               # each block adds its notes
        return self.lm_head(self.final_norm(x))

    def count_params(self):
        """Add up every learned number once (a table that is tied is counted once)."""
        return sum(p.numel() for p in self.parameters())

    def configure_optimizer(self, lr, weight_decay=0.1, betas=(0.9, 0.95)):
        """AdamW with two groups: tables and matrices (2 or more dimensions) are decayed, the small normalization weights are not."""
        decay = [p for p in self.parameters() if p.requires_grad and p.dim() >= 2]
        no_decay = [p for p in self.parameters() if p.requires_grad and p.dim() < 2]
        groups = [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
        return torch.optim.AdamW(groups, lr=lr, betas=betas)

    @torch.no_grad()
    def generate(self, ids, n_new, temperature=0.8, top_k=40, generator=None):
        """Write n_new ids after `ids` (shape (1, seq)), picking each one at random from the top_k best scores.

        A fixed `generator` makes the pick repeatable. temperature below 1 makes likely ids more likely still.
        """
        was_training = self.training
        self.eval()
        for _ in range(n_new):
            window = ids[:, -self.cfg.block_size:]                     # the model reads at most block_size ids at once
            scores = self(window)[:, -1, :] / temperature
            if top_k:
                best = torch.topk(scores, min(top_k, scores.size(-1))).values[:, -1:]
                scores = scores.masked_fill(scores < best, float("-inf"))
            probs = F.softmax(scores, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1, generator=generator)
            ids = torch.cat([ids, next_id], dim=1)
        self.train(was_training)
        return ids
