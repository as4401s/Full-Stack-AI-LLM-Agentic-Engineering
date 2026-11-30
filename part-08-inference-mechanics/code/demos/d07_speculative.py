"""d07_speculative.py - speculative decoding: a cheap drafter writes a few tokens, the large model checks them in one pass.

What it does
    Builds a large model and a drafter (the same model with a little noise on its numbers). Writes 120 tokens two ways: greedy with the
    large model alone, and speculative (drafter writes 4 tokens, the large model checks them in ONE pass and keeps the ones it agrees
    with plus one of its own). Prints that the text is identical, how many large passes each way needed, and the acceptance rate. Then
    prints the formula  (1 - a^(k+1)) / (1 - a)  for the average tokens per large pass.

What it needs
    NumPy.

What to expect
    "same text: True"; 120 large passes for greedy, 38 for speculative (3.2 tokens per check); acceptance rate 0.80, so the formula
    predicts 3.4 tokens per check (it assumes every draft is equally likely to be accepted, so it lands a little above the measured value).
"""
import numpy as np

from generate import generate_with_cache
from inference_lab.decoding import expected_tokens_per_pass, speculative_generate
from inference_lab.report import save_results
from inference_lab.tiny_gpt import Config, TinyGPT

NEW_TOKENS, K, NOISE = 120, 4, 0.06


def main():
    target = TinyGPT(Config())
    drafter = TinyGPT(Config(), noise=NOISE)
    prompt = np.random.default_rng(7).integers(0, 256, 32).tolist()
    greedy = generate_with_cache(target, prompt, NEW_TOKENS)
    spec, stats = speculative_generate(target, drafter, prompt, NEW_TOKENS, k=K)
    rate = stats["accepted"] / stats["tested"]                   # accepted drafts among the drafts the large model really checked
    print(f"large model alone: {NEW_TOKENS} large passes (1 prefill + {NEW_TOKENS - 1} one-token steps)")
    print(f"speculative: drafter writes {K} tokens, the large model checks them in one pass")
    print(f"same text: {greedy == spec}")
    print(f"speculative: {stats['cycles'] + 1} large passes (1 prefill + {stats['cycles']} checks); drafter passes: {stats['drafter_passes']}")
    print(f"drafts checked {stats['tested']}, accepted {stats['accepted']}: acceptance rate {rate:.3f}")
    print(f"tokens per check: measured {(NEW_TOKENS - 1) / stats['cycles']:.2f}; formula with a = {rate:.2f}: {expected_tokens_per_pass(rate, K):.2f}")
    print()
    print("acceptance rate a | tokens per large pass with k = 4 drafts: (1 - a^(k+1)) / (1 - a)")
    table = {}
    for a in (0.5, 0.6, 0.7, 0.8, 0.9):
        table[a] = expected_tokens_per_pass(a, K)
        print(f"{a:>17} | {table[a]:.4f}")
    save_results("d07_speculative", dict(same=greedy == spec, cycles=stats["cycles"], acceptance=rate, formula_table=table, stats=stats,
                                         measured_tokens_per_pass=(NEW_TOKENS - 1) / stats["cycles"]))


if __name__ == "__main__":
    main()
