"""d04_gqa_check.py - grouped-query attention is ordinary attention with copied key-value tables, and the memory it saves.

What it does
    Builds a grouped-query attention module (4 query heads, 2 key-value heads), copies its key and value tables twice into an
    ordinary multi-head module (4 key-value heads) and shows that both give the same output. Then prints the memory of the saved
    keys and values per token for multi-head, grouped-query and multi-query attention at Mistral-7B sizes.

What it needs
    PyTorch.

What to expect
    "same output: True"; weights above the diagonal are 0 and every row adds up to 1; 524,288 / 131,072 / 16,384 bytes per token.
"""
import torch

from block_lab.attention import CausalSelfAttention
from block_lab.numpy_blocks import kv_cache_bytes_per_token
from block_lab.report import save_results


def main():
    torch.manual_seed(0)
    d, heads, kv = 32, 4, 2
    gqa = CausalSelfAttention(d, heads, kv)
    mha = CausalSelfAttention(d, heads, heads)
    head_dim, group = d // heads, heads // kv
    with torch.no_grad():
        mha.q_proj.weight.copy_(gqa.q_proj.weight)
        mha.o_proj.weight.copy_(gqa.o_proj.weight)
        for name in ("k_proj", "v_proj"):
            small = getattr(gqa, name).weight.view(kv, head_dim, d)          # one table per shared head
            getattr(mha, name).weight.copy_(small.repeat_interleave(group, dim=0).reshape(heads * head_dim, d))   # copy it for each reader
    x = torch.randn(2, 5, d)
    out_g, w = gqa(x, return_weights=True)
    out_m = mha(x)
    same = torch.allclose(out_g, out_m, atol=1e-6)
    print(f"{heads} query heads, {kv} key-value heads: each shared head serves {group} query heads")
    print(f"same output as ordinary multi-head attention with copied tables: {same}")
    print(f"largest weight above the diagonal: {torch.triu(w, diagonal=1).max().item():.1f}; largest row-sum error: {(w.sum(-1) - 1).abs().max().item():.1e}")
    print("memory of the saved keys and values at Mistral-7B sizes (32 blocks, head size 128, bf16):")
    rows = {}
    for name, n_kv in (("multi-head, 32 kv heads", 32), ("grouped-query, 8 kv heads", 8), ("multi-query, 1 kv head", 1)):
        per_token = kv_cache_bytes_per_token(32, n_kv, 128)
        rows[name] = per_token
        print(f"  {name:<28}{per_token:>9,} bytes per token, {per_token * 32768 / 2 ** 30:5.2f} GiB for 32,768 tokens")
    save_results("d04_gqa_check", dict(same_output=same, bytes_per_token=rows))


if __name__ == "__main__":
    main()
