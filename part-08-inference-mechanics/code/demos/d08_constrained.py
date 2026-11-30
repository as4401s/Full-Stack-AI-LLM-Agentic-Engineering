"""d08_constrained.py - constrained decoding: a grammar mask switches off every token the rule does not allow.

What it does
    1. By hand: 5 tokens with scores, a rule that allows 3 of them, and the shares over the allowed tokens only.
    2. With the tiny GPT: the rule is the text {"id": then a space, one to three digits and a closing brace. At each step the mask lists the allowed byte
       tokens; the model picks the best allowed one. Compares with free generation (no mask) over 20 different prompts.

What it needs
    NumPy.

What to expect
    Hand example: shares 0.6652, 0.2447, 0.0900 and exactly 0 for the others. Constrained text always looks like {"id": 123} (20 of 20);
    free text of the same length matches the shape 0 of 20 times.
"""
import re

import numpy as np

from generate import generate_with_cache
from inference_lab.decoding import DigitsGrammar, constrained_generate, masked_softmax
from inference_lab.report import save_results
from inference_lab.tiny_gpt import Config, TinyGPT

SHAPE = re.compile(r'^\{"id": \d{1,3}\}$')


def by_hand():
    """Five tokens, scores 3, 1, 0, 2, -1. The rule allows tokens 1, 2 and 4 only."""
    scores = np.array([3.0, 1.0, 0.0, 2.0, -1.0])
    allowed = [1, 2, 4]
    shares = masked_softmax(scores, allowed)
    print("by hand: scores", scores.tolist(), "rule allows tokens", allowed)
    print("  shares over the allowed tokens:", [round(float(s), 4) for s in shares], "(sum", round(float(shares.sum()), 4), ")")
    return shares


def main():
    shares = by_hand()
    print()
    model = TinyGPT(Config())
    grammar = DigitsGrammar()
    prompt = np.random.default_rng(7).integers(0, 256, 32).tolist()
    text, sizes = constrained_generate(model, prompt, grammar)
    print(f"rule: {grammar.LITERAL!r} then 1 to 3 digits then '}}'")
    print(f"constrained output: {text}")
    print(f"allowed tokens at each step: {sizes}")
    ok_constrained = ok_free = 0
    rng = np.random.default_rng(11)
    for _ in range(20):
        p = rng.integers(0, 256, 32).tolist()
        t, _ = constrained_generate(model, p, grammar)
        ok_constrained += bool(SHAPE.match(t))
        free = bytes(generate_with_cache(model, p, len(t))).decode("latin-1")
        ok_free += bool(SHAPE.match(free))
    print(f"over 20 prompts: constrained text has the shape {ok_constrained} of 20 times; free text of the same length {ok_free} of 20")
    save_results("d08_constrained", dict(hand_shares=shares, text=text, mask_sizes=sizes, ok_constrained=ok_constrained, ok_free=ok_free))


if __name__ == "__main__":
    main()
