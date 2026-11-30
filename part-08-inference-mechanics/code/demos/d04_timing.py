"""d04_timing.py - the generation loop with and without a KV cache, timed side by side.

What it does
    Runs generate.py's two loops for several numbers of new tokens (prompt 64 tokens) and prints the token passes and the seconds of each
    way. Without the cache the time grows faster and faster (every step repeats all earlier work); with the cache it grows in a
    straight line.

What it needs
    NumPy.

What to expect
    Same tokens both ways. Token passes: the formulas of demo 2. Seconds: they depend on the computer; the ratio grows with the number of
    new tokens.
"""
from generate import generate_no_cache, generate_with_cache, timed
from inference_lab.report import save_results
from inference_lab.tiny_gpt import Config, TinyGPT
import numpy as np

PROMPT_LEN = 64


def main():
    model = TinyGPT(Config())
    prompt = np.random.default_rng(7).integers(0, model.cfg.vocab, PROMPT_LEN).tolist()
    print(f"prompt {PROMPT_LEN} tokens; best of 3 runs each")
    print("new tokens | passes (no cache) | passes (cache) | seconds (no cache) | seconds (cache) | faster by")
    rows = []
    for n in (16, 32, 64, 128, 256):
        t_no, tok_no, p_no = timed(generate_no_cache, model, prompt, n, 3)
        t_ca, tok_ca, p_ca = timed(generate_with_cache, model, prompt, n, 3)
        assert tok_no == tok_ca, "the two loops must write the same tokens"
        rows.append(dict(new_tokens=n, passes_no_cache=p_no, passes_cache=p_ca, seconds_no_cache=t_no, seconds_cache=t_ca))
        print(f"{n:>10} | {p_no:>17,} | {p_ca:>14,} | {t_no:>18.3f} | {t_ca:>15.3f} | {t_no / t_ca:>7.1f} x")
    print("same tokens both ways: True")
    save_results("d04_timing", dict(prompt_len=PROMPT_LEN, rows=rows))


if __name__ == "__main__":
    main()
