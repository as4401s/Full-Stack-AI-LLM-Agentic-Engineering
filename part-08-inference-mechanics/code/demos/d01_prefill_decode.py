"""d01_prefill_decode.py - the two stages of generation: prefill reads the whole prompt at once, decode adds one token at a time.

What it does
    Feeds a 100-token prompt to the tiny GPT (prefill), then adds 50 new tokens one by one (decode), with a KV cache. For each stage it
    prints how many token positions went through the model per step and how long each step took, then the time to the first new token
    (the pause before the first word) and the time for each later token (the stream).

What it needs
    NumPy.

What to expect
    Prefill: one step with 100 positions. Decode: 50 steps with 1 position each. Time per position is much smaller in prefill because
    the computer handles all prompt positions together. The exact milliseconds depend on the computer; the step counts do not.
"""
import time

import numpy as np

from inference_lab.report import save_results
from inference_lab.tiny_gpt import Config, TinyGPT

PROMPT_LEN, NEW_TOKENS = 100, 50


def main():
    model = TinyGPT(Config())
    prompt = np.random.default_rng(7).integers(0, model.cfg.vocab, PROMPT_LEN).tolist()
    cache = model.new_cache()

    model.token_passes = 0
    start = time.perf_counter()
    scores = model.forward(prompt, cache)                       # prefill: the whole prompt in one step
    prefill_s = time.perf_counter() - start
    prefill_positions = model.token_passes
    first_token = int(np.argmax(scores))                        # the first new token is ready right after prefill

    step_seconds = []
    token = first_token
    for _ in range(NEW_TOKENS - 1):                             # decode: one position per step
        start = time.perf_counter()
        scores = model.forward([token], cache)
        step_seconds.append(time.perf_counter() - start)
        token = int(np.argmax(scores))
    decode_positions = model.token_passes - prefill_positions
    per_step_ms = 1000 * float(np.mean(step_seconds))

    print(f"prompt: {PROMPT_LEN} tokens, new tokens: {NEW_TOKENS}")
    print(f"prefill: 1 step with {prefill_positions} positions, {1000 * prefill_s:.1f} ms in total, "
          f"{1000 * prefill_s / prefill_positions:.3f} ms for each position")
    print(f"decode:  {NEW_TOKENS - 1} steps with 1 position each ({decode_positions} positions), {per_step_ms:.3f} ms for each step")
    print(f"time to the first new token (the pause): {1000 * prefill_s:.1f} ms")
    print(f"time between later tokens (the stream):  {per_step_ms:.3f} ms")
    print(f"a position costs {per_step_ms / (1000 * prefill_s / prefill_positions):.1f} times more time in decode than in prefill")
    save_results("d01_prefill_decode", dict(prompt_len=PROMPT_LEN, new_tokens=NEW_TOKENS, prefill_positions=prefill_positions,
                                            decode_positions=decode_positions, prefill_ms=1000 * prefill_s, decode_step_ms=per_step_ms))


if __name__ == "__main__":
    main()
