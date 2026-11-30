"""config.py - the size settings of one small GPT, the same names a Hugging Face config.json uses (almost).

What it does
    Holds the numbers that fix the shape of the model: how many tokens it knows, how wide each token vector is, how many blocks,
    how many query heads and key-value heads, how wide the feed-forward network is, and (optionally) how many experts.

What it needs
    The Python standard library.

What to expect
    GPTConfig(...) objects; hf_dict() turns one into the config.json style that count_params.py reads, so the formula can be checked
    against a real count of the learned numbers.
"""
from dataclasses import dataclass


@dataclass
class GPTConfig:
    """Size settings of a small GPT (defaults are small enough for a laptop CPU)."""
    vocab_size: int = 64          # how many different tokens the model knows
    max_seq: int = 64             # longest text (in tokens) the model reads at once; positions are learned up to this
    d_model: int = 64             # width of every token vector: the width of the shared notebook (the residual stream)
    n_layers: int = 2             # how many blocks are stacked
    n_heads: int = 4              # query heads
    n_kv_heads: int = 2           # key-value heads (equal to n_heads: ordinary multi-head; 1: multi-query; in between: grouped-query)
    d_hidden: int = 168           # width inside the feed-forward network (about 8/3 of d_model for SwiGLU)
    n_experts: int = 0            # 0: one ordinary feed-forward network; 2 or more: a mixture of experts
    top_k: int = 2                # how many experts the router picks for each token
    norm_eps: float = 1e-5        # small number that keeps the normalization division safe

    def hf_dict(self):
        """The same sizes written with the field names of a Hugging Face config.json (llama style, or mixtral when experts are used)."""
        d = dict(model_type="mixtral" if self.n_experts else "llama", hidden_size=self.d_model, intermediate_size=self.d_hidden,
                 num_hidden_layers=self.n_layers, num_attention_heads=self.n_heads, num_key_value_heads=self.n_kv_heads,
                 vocab_size=self.vocab_size, tie_word_embeddings=False)
        if self.n_experts:
            d.update(num_local_experts=self.n_experts, num_experts_per_tok=self.top_k)
        return d
