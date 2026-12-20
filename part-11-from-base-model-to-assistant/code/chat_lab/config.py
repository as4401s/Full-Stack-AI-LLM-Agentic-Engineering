"""config.py - the size settings of a GPT, and three ready-made sizes.

What it does
    Holds the numbers that fix the shape of the model: how many token ids it knows, how many ids it reads at once, how wide each
    token vector is, how many blocks are stacked, how many attention heads, and how wide the feed-forward network is.
    formula_params() adds up the learned numbers from these settings with plain arithmetic, so the count can be checked against the
    real model (demos/d01_assemble.py does that).

What it needs
    Only the Python standard library.

What to expect
    PRESETS holds three sizes:
        lab_tiny   about 0.27 million learned numbers: small enough to train on a laptop CPU in a few minutes (the lab).
        small_30m  about 30 million learned numbers: the low end of the size range this lesson talks about (shown, not trained).
        mid_50m    about 49 million learned numbers: the 50 million parameter model used for the budget sums (shown, not trained).
"""
from dataclasses import dataclass, replace


@dataclass
class GPTConfig:
    """Size settings of one GPT. The defaults are the lab model."""
    vocab_size: int = 1025        # how many different token ids the model knows (lesson 9: 1,024 pieces plus the end-of-text id)
    block_size: int = 64          # how many ids the model reads at once (its context window); positions are learned up to this
    d_model: int = 64             # width of every token vector (the width of the shared notebook, the residual stream)
    n_layers: int = 4             # how many blocks are stacked
    n_heads: int = 4              # attention heads in every block (d_model must divide evenly by this)
    d_hidden: int = 176           # width inside the feed-forward network (about 8/3 of d_model for the SwiGLU network)
    dropout: float = 0.0          # share of values switched off at random while training (0 = off; the recipe of the video keeps it off)
    tie_weights: bool = True      # True: the output table is the input embedding table, used again (weight tying)
    norm_eps: float = 1e-5        # small number that keeps the normalization division safe

    def with_changes(self, **changes):
        """A copy of these settings with some fields changed, for example cfg.with_changes(dropout=0.1)."""
        return replace(self, **changes)


PRESETS = {
    "lab_tiny": GPTConfig(),
    "small_30m": GPTConfig(vocab_size=32_000, block_size=1024, d_model=384, n_layers=10, n_heads=6, d_hidden=1024),
    "mid_50m": GPTConfig(vocab_size=32_000, block_size=1024, d_model=512, n_layers=10, n_heads=8, d_hidden=1408),
}


def formula_params(cfg):
    """Count the learned numbers from the settings alone, as a dictionary of parts and a total.

    The parts are the input table (vocab x width), the output table (the same size again, unless it is tied to the input table),
    the position table (block size x width), the blocks (attention 4 x width x width, feed-forward 3 x width x hidden, and two
    normalization weights of one value per channel each) and the final normalization (one value per channel).
    """
    d, h = cfg.d_model, cfg.d_hidden
    parts = {
        "input table": cfg.vocab_size * d,
        "output table": 0 if cfg.tie_weights else cfg.vocab_size * d,
        "position table": cfg.block_size * d,
        "attention (all blocks)": cfg.n_layers * 4 * d * d,
        "feed-forward (all blocks)": cfg.n_layers * 3 * d * h,
        "block normalizations": cfg.n_layers * 2 * d,
        "final normalization": d,
    }
    parts["total"] = sum(parts.values())
    return parts
