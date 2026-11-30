"""count_params.py - count the learned numbers of a decoder-only model from its Hugging Face config.json.

What it does
    Reads the size fields of a config.json (hidden_size, num_hidden_layers, num_attention_heads, num_key_value_heads, ...) and adds up
    every weight table of the model: the token embedding, then for each block the attention tables, the feed-forward tables and
    the normalization weights, then the final normalization and the output table. For a mixture of experts it also reports the
    ACTIVE count: only the experts the router picks for one token. Three families are understood: "llama"/"mistral" style
    (RMSNorm, SwiGLU, grouped-query attention), "mixtral" (the same with experts) and "gpt2" (LayerNorm, GELU, learned positions, biases).

What it needs
    Only the Python standard library, so it runs anywhere (no PyTorch, no download).

What to expect
    python -m block_lab.count_params ../data/configs/mistral_7b_v0.1.json
    prints a table: parts, counts and shares, and the total. The total for Mistral-7B-v0.1 is 7,241,732,096.
"""
import json
import sys
from pathlib import Path


def blocks_estimate(d_model, n_layers):
    """The rule of thumb from the video: 4 d^2 for attention plus 8 d^2 for the feed-forward network = 12 d^2 per block."""
    per_layer = 12 * d_model ** 2
    return per_layer, per_layer * n_layers


def _llama_like(cfg, experts=False):
    """Count a model with RMSNorm, SwiGLU (three tables), grouped-query attention and no biases (Mistral, Llama, Mixtral)."""
    d = cfg["hidden_size"]
    n_layers = cfg["num_hidden_layers"]
    n_heads = cfg["num_attention_heads"]
    n_kv = cfg.get("num_key_value_heads", n_heads)               # equal to n_heads means ordinary multi-head attention
    head_dim = cfg.get("head_dim") or d // n_heads
    hidden = cfg["intermediate_size"]
    vocab = cfg["vocab_size"]
    parts = {}
    parts["token embedding"] = vocab * d
    attn = d * (n_heads * head_dim)                              # q table
    attn += 2 * d * (n_kv * head_dim)                            # k and v tables (smaller when keys and values are shared)
    attn += (n_heads * head_dim) * d                             # output table
    one_expert = 3 * d * hidden                                  # gate, up and down tables of one SwiGLU network
    n_exp = cfg.get("num_local_experts", 1) if experts else 1
    mlp = n_exp * one_expert + (d * n_exp if experts else 0)     # all experts, plus the router table (d x experts)
    norms = 2 * d                                                # two RMSNorm weight lists per block
    per_layer = {"attention": attn, "feed-forward": mlp, "normalization": norms}
    parts["blocks"] = n_layers * sum(per_layer.values())
    parts["final normalization"] = d
    parts["output table"] = 0 if cfg.get("tie_word_embeddings", False) else vocab * d
    total = sum(parts.values())
    active = None
    if experts:
        k = cfg["num_experts_per_tok"]
        active_layer = attn + k * one_expert + d * n_exp + norms  # only k experts work for each token
        active = total - n_layers * (sum(per_layer.values()) - active_layer)
    return dict(kind="mixtral" if experts else "llama", d_model=d, n_layers=n_layers, per_layer=per_layer, parts=parts, total=total,
                active=active, n_heads=n_heads, n_kv_heads=n_kv, head_dim=head_dim, hidden=hidden, vocab=vocab)


def _gpt2(cfg):
    """Count GPT-2: LayerNorm (weight and bias), fused q-k-v table, 4d feed-forward with GELU, learned positions, tied output."""
    d = cfg["n_embd"]
    n_layers = cfg["n_layer"]
    vocab = cfg["vocab_size"]
    hidden = cfg.get("n_inner") or 4 * d
    attn = d * 3 * d + 3 * d + d * d + d                         # q-k-v table with biases, output table with bias
    mlp = d * hidden + hidden + hidden * d + d                   # up table and down table with biases
    norms = 2 * (2 * d)                                          # two LayerNorms, each with weight and bias
    per_layer = {"attention": attn, "feed-forward": mlp, "normalization": norms}
    parts = {"token embedding": vocab * d, "position embedding": cfg["n_positions"] * d,
             "blocks": n_layers * sum(per_layer.values()), "final normalization": 2 * d, "output table": 0}   # output table is tied
    return dict(kind="gpt2", d_model=d, n_layers=n_layers, per_layer=per_layer, parts=parts, total=sum(parts.values()), active=None,
                n_heads=cfg["n_head"], n_kv_heads=cfg["n_head"], head_dim=d // cfg["n_head"], hidden=hidden, vocab=vocab)


def count_from_config(cfg):
    """Return a dict with the per-block counts, the parts, the total and (for experts) the active count."""
    kind = cfg.get("model_type", "")
    if kind == "gpt2":
        return _gpt2(cfg)
    if kind == "mixtral":
        return _llama_like(cfg, experts=True)
    if kind in ("mistral", "llama", "qwen2"):
        return _llama_like(cfg)
    raise ValueError(f"model_type {kind!r} is not covered; use mistral, llama, mixtral or gpt2")


def kv_cache_bytes(report, tokens, bytes_per_number=2):
    """Memory for the saved keys and values of `tokens` tokens (bf16 = 2 bytes per number)."""
    per_token = 2 * report["n_layers"] * report["n_kv_heads"] * report["head_dim"] * bytes_per_number
    return per_token, per_token * tokens


def format_report(name, report):
    """A readable table of the counts."""
    total = report["total"]
    lines = [f"{name}  ({report['kind']}, d_model {report['d_model']:,}, {report['n_layers']} blocks)"]
    pl = report["per_layer"]
    lines.append("  one block: " + ", ".join(f"{k} {v:,}" for k, v in pl.items()) + f"  -> {sum(pl.values()):,}")
    for part, n in report["parts"].items():
        lines.append(f"  {part:<22}{n:>18,}  {100 * n / total:5.1f} %")
    lines.append(f"  {'TOTAL':<22}{total:>18,}")
    if report["active"] is not None:
        lines.append(f"  {'ACTIVE per token':<22}{report['active']:>18,}  {100 * report['active'] / total:5.1f} % of the total")
    return "\n".join(lines)


def main(argv=None):
    """Command line: python -m block_lab.count_params config.json [more configs]."""
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print(__doc__)
        return
    for path in argv:
        cfg = json.loads(Path(path).read_text(encoding="utf-8"))
        print(format_report(Path(path).stem, count_from_config(cfg)))
        print()


if __name__ == "__main__":
    main()
