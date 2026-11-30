"""d02_operation_counts.py - how many token positions go through the model with and without a KV cache.

What it does
    For a 100-token prompt and 50 new tokens it counts token passes (one token position through all blocks) by formula and by running
    the tiny GPT with a counter, without and with the cache. It then shows how the gap grows with the number of new tokens.

What it needs
    NumPy.

What to expect
    Without the cache: 100 + 101 + ... + 149 = 6,225 passes. With the cache: 100 (prefill) + 49 (decode) = 149 passes. The counter of the
    model agrees with both formulas.
"""
import numpy as np

from generate import generate_no_cache, generate_with_cache
from inference_lab.report import save_results
from inference_lab.tiny_gpt import Config, TinyGPT


def passes_without_cache(prompt_len, new_tokens):
    """Every step pushes the whole text so far through the model: prompt, prompt + 1, ..., prompt + new - 1."""
    return sum(prompt_len + i for i in range(new_tokens))


def passes_with_cache(prompt_len, new_tokens):
    """Prefill pushes the prompt once; each later step pushes one token (the last new token never has to be pushed again)."""
    return prompt_len + (new_tokens - 1)


def main():
    prompt_len, new_tokens = 100, 50
    print(f"prompt {prompt_len} tokens, {new_tokens} new tokens")
    print(f"without the cache (formula): {passes_without_cache(prompt_len, new_tokens):,} token passes")
    print(f"with the cache (formula):    {passes_with_cache(prompt_len, new_tokens):,} token passes")
    model = TinyGPT(Config())
    prompt = np.random.default_rng(7).integers(0, model.cfg.vocab, prompt_len).tolist()
    model.token_passes = 0
    tokens_a = generate_no_cache(model, prompt, new_tokens)
    counted_no = model.token_passes
    model.token_passes = 0
    tokens_b = generate_with_cache(model, prompt, new_tokens)
    counted_yes = model.token_passes
    print(f"counted by the model: {counted_no:,} without the cache, {counted_yes:,} with the cache, same tokens: {tokens_a == tokens_b}")
    print(f"the cache saves {passes_without_cache(prompt_len, new_tokens) / passes_with_cache(prompt_len, new_tokens):.1f} times the work")
    print()
    print("new tokens | without cache | with cache | times fewer")
    rows = []
    for n in (10, 50, 100, 200, 500):
        a, b = passes_without_cache(prompt_len, n), passes_with_cache(prompt_len, n)
        rows.append(dict(new_tokens=n, without=a, with_cache=b, ratio=a / b))
        print(f"{n:>10} | {a:>13,} | {b:>10,} | {a / b:>11.1f}")
    save_results("d02_operation_counts", dict(prompt_len=prompt_len, new_tokens=new_tokens, without=counted_no, with_cache=counted_yes,
                                              same_tokens=tokens_a == tokens_b, table=rows))


if __name__ == "__main__":
    main()
