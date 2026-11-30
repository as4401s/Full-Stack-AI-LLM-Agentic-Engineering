"""block.py - one Transformer block (pre-norm decoder block), the repeating unit of a GPT.

What it does
    Two steps, each written into the shared notebook (the residual stream) instead of replacing it:
        x = x + attention( normalize(x) )     the attention note: tokens read from each other
        x = x + feed_forward( normalize(x) )  the feed-forward note: each token thinks on its own
    Normalization comes BEFORE each step (pre-norm), which keeps training of deep stacks steady. The feed-forward network is
    SwiGLU, or a mixture of experts when the configuration asks for experts. Normalization is RMSNorm.

What it needs
    PyTorch.

What to expect
    TransformerBlock(cfg)(x) keeps the shape of x. block.notes(x) returns the two notes and the new stream, so a demo can show that
    new stream = old stream + note 1 + note 2.
"""
from torch import nn

from .attention import CausalSelfAttention
from .moe import MoE
from .norms import RMSNorm
from .swiglu import SwiGLU


class TransformerBlock(nn.Module):
    """Normalize, attend, add; normalize, think, add."""

    def __init__(self, cfg):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = CausalSelfAttention(cfg.d_model, cfg.n_heads, cfg.n_kv_heads)
        self.norm2 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.ffn = MoE(cfg.d_model, cfg.d_hidden, cfg.n_experts, cfg.top_k) if cfg.n_experts else SwiGLU(cfg.d_model, cfg.d_hidden)

    def notes(self, x):
        """The two notes this block writes, and the stream after both: (attention note, feed-forward note, new stream)."""
        attn_note = self.attn(self.norm1(x))            # tokens read from each other (after normalizing)
        x = x + attn_note                               # write the note into the notebook
        ffn_note = self.ffn(self.norm2(x))              # each token thinks on its own (after normalizing)
        return attn_note, ffn_note, x + ffn_note

    def forward(self, x):
        return self.notes(x)[2]
