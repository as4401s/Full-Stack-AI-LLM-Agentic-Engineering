"""d03_kv_memory.py - the memory formula of the KV cache, checked against a real cache and applied to an 8B-style model.

What it does
    1. Fills the tiny GPT's cache with 200 tokens and compares the bytes it really holds with the formula
       2 x blocks x key-value heads x head size x tokens x bytes.
    2. Applies the formula to an 8B-style model (32 blocks, 8 key-value heads, head size 128, 2 bytes per number):
       bytes per token, one 8,192-token conversation, longer contexts, and what sharing key-value heads saves.
    3. Counts how many 8,192-token conversations fit in 40 GB.

What it needs
    NumPy.

What to expect
    "formula equals the real cache: True"; 131,072 bytes per token (128 KiB); 1.000 GiB for 8,192 tokens; 4 times more memory with 32
    key-value heads instead of 8; 37 conversations in 40 GB.
"""
import numpy as np

from gpu_calc import GIB, conversations_that_fit
from inference_lab.kv_cache import kv_cache_bytes
from inference_lab.report import save_results
from inference_lab.tiny_gpt import Config, TinyGPT


def main():
    model = TinyGPT(Config())
    prompt = np.random.default_rng(7).integers(0, model.cfg.vocab, 200).tolist()
    cache = model.new_cache()
    model.forward(prompt, cache)
    c = model.cfg
    formula = kv_cache_bytes(c.n_layers, c.n_heads, c.head_dim, 200, bytes_per=4)
    print(f"tiny GPT after 200 tokens: the cache holds {cache.nbytes_used:,} bytes; formula says {formula:,}; "
          f"formula equals the real cache: {cache.nbytes_used == formula}")
    print()
    layers, kv_heads, head_dim = 32, 8, 128
    per_token = kv_cache_bytes(layers, kv_heads, head_dim, 1)
    per_conversation = kv_cache_bytes(layers, kv_heads, head_dim, 8192)
    print(f"8B-style model: {layers} blocks, {kv_heads} key-value heads, head size {head_dim}, 2 bytes per number")
    print(f"  one token:                {per_token:,} bytes = {per_token // 1024} KiB")
    print(f"  one 8,192-token chat:     {per_conversation:,} bytes = {per_conversation / GIB:.3f} GiB")
    print("  context | cache for one conversation")
    table = {}
    for tokens in (1024, 8192, 32768, 131072):
        size = kv_cache_bytes(layers, kv_heads, head_dim, tokens)
        table[tokens] = size / GIB
        print(f"  {tokens:>7,} | {size / GIB:>7.2f} GiB")
    full = kv_cache_bytes(layers, 32, head_dim, 8192)
    print(f"  with 32 key-value heads (no sharing) one 8,192-token chat needs {full / GIB:.3f} GiB: {full // per_conversation} times more")
    fit = conversations_that_fit(40e9, per_conversation)
    print(f"free memory 40 GB / {per_conversation / 1e9:.4f} GB per chat = {40e9 / per_conversation:.2f}, so {fit} whole conversations fit")
    save_results("d03_kv_memory", dict(tiny_bytes=cache.nbytes_used, tiny_formula=formula, per_token=per_token,
                                       per_conversation_gib=per_conversation / GIB, table_gib=table, fit_40gb=fit))


if __name__ == "__main__":
    main()
