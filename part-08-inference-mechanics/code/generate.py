"""generate.py - the generation loop with and without a KV cache, timed side by side.

What it does
    Writes text one token at a time with the tiny GPT of this lab, two ways:
      without a cache: every step pushes the whole text through the model again;
      with a cache:    one prefill step reads the prompt, then every step pushes only the newest token through the model.
    Both ways pick the highest score (greedy), so they must write exactly the same tokens. Then it prints the work done (token passes
    through the model) and the time taken for each way.

What it needs
    NumPy. Run:  uv run python generate.py            (options: --prompt-len 64 --new-tokens 128 --repeats 3)

What to expect
    "same tokens: True", the token passes (thousands without the cache, a few hundred with it) and the time for each way. The
    exact seconds depend on the computer; the ratio of token passes does not.
"""
import argparse
import time

import numpy as np

from inference_lab.tiny_gpt import Config, TinyGPT


def generate_no_cache(model, prompt, n_new):
    """Write n_new tokens, pushing the whole text through the model at every step (no saved notes)."""
    tokens = list(prompt)
    for _ in range(n_new):
        scores = model.forward(tokens)               # every earlier token is processed again
        tokens.append(int(np.argmax(scores)))        # greedy: the highest score wins
    return tokens[len(prompt):]


def generate_with_cache(model, prompt, n_new):
    """Write n_new tokens: prefill reads the prompt once, then each step processes only the newest token."""
    cache = model.new_cache()
    scores = model.forward(prompt, cache)            # prefill: the whole prompt in one pass; fills the cache
    out = []
    for step in range(n_new):
        token = int(np.argmax(scores))
        out.append(token)
        if step < n_new - 1:
            scores = model.forward([token], cache)   # decode: one new token, the saved notes do the rest
    return out


def timed(fn, model, prompt, n_new, repeats):
    """Run fn several times; return the best time in seconds, the tokens, and the token passes of one run."""
    best, tokens, passes = None, None, None
    for _ in range(repeats):
        model.token_passes = 0
        start = time.perf_counter()
        tokens = fn(model, prompt, n_new)
        elapsed = time.perf_counter() - start
        passes = model.token_passes
        best = elapsed if best is None else min(best, elapsed)
    return best, tokens, passes


def main(prompt_len=64, new_tokens=128, repeats=3):
    model = TinyGPT(Config())
    rng = np.random.default_rng(7)
    prompt = rng.integers(0, model.cfg.vocab, prompt_len).tolist()
    t_no, tok_no, p_no = timed(generate_no_cache, model, prompt, new_tokens, repeats)
    t_ca, tok_ca, p_ca = timed(generate_with_cache, model, prompt, new_tokens, repeats)
    print(f"tiny GPT: {model.parameter_count():,} learned numbers, {model.cfg.n_layers} blocks, prompt {prompt_len} tokens, {new_tokens} new tokens")
    print(f"same tokens: {tok_no == tok_ca}")
    print(f"without the cache: {p_no:,} token passes, {t_no:.3f} s ({1000 * t_no / new_tokens:.2f} ms for each new token)")
    print(f"with the cache:    {p_ca:,} token passes, {t_ca:.3f} s ({1000 * t_ca / new_tokens:.2f} ms for each new token)")
    print(f"token passes: {p_no / p_ca:.1f} times fewer with the cache; time: {t_no / t_ca:.1f} times faster")
    return dict(prompt_len=prompt_len, new_tokens=new_tokens, same=tok_no == tok_ca, passes_no_cache=p_no, passes_cache=p_ca,
                seconds_no_cache=t_no, seconds_cache=t_ca, speedup_time=t_no / t_ca, speedup_passes=p_no / p_ca)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--prompt-len", type=int, default=64)
    ap.add_argument("--new-tokens", type=int, default=128)
    ap.add_argument("--repeats", type=int, default=3)
    a = ap.parse_args()
    main(a.prompt_len, a.new_tokens, a.repeats)
