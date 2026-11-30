"""decoding.py - three ways to make decoding smarter: speculative decoding, grammar masks, and thinking budgets.

What it does
    speculative_generate: a cheap drafter proposes k tokens, the large model checks them all in ONE pass and keeps the ones it agrees
        with (plus one token of its own). The text equals what the large model alone would write; only the number of large passes changes.
    expected_tokens_per_pass: the formula for how many tokens one large pass gives on average.
    DigitsGrammar / constrained_generate: a mask switches off every token the grammar does not allow, so the output is always valid.
    thinking_seconds: how long a thinking budget takes when decoding runs at a given speed.

What it needs
    NumPy and tiny_gpt.py.

What to expect
    The speculative text is identical to greedy text from the large model, written with fewer large passes. The grammar output always
    has the shape {"id": 123}.
"""
import numpy as np

from .tiny_gpt import softmax


def expected_tokens_per_pass(accept, k):
    """Average tokens from one large pass when each drafted token is accepted with probability `accept` and k tokens are drafted:
    1 + a + a^2 + ... + a^k = (1 - a^(k+1)) / (1 - a)."""
    return (1 - accept ** (k + 1)) / (1 - accept)


def speculative_generate(target, drafter, prompt, n_new, k=4):
    """Greedy speculative decoding. Returns the new tokens and counts of what each model did."""
    tc, dc = target.new_cache(), drafter.new_cache()
    first = int(np.argmax(target.forward(prompt, tc)))           # prefill of the large model gives the first token for free
    drafter.forward(prompt, dc)                                  # the drafter reads the prompt too
    out = [first]
    stats = dict(cycles=0, drafted=0, tested=0, accepted=0, drafter_passes=0)
    while len(out) < n_new:
        last, drafts, current = out[-1], [], out[-1]
        for _ in range(k):                                       # the drafter writes k tokens, one at a time (cheap)
            current = int(np.argmax(drafter.forward([current], dc)))
            drafts.append(current)
            stats["drafter_passes"] += 1
        scores = target.forward([last] + drafts, tc, all_logits=True)    # the large model checks all k tokens in ONE pass
        wanted = scores.argmax(axis=-1)                          # what the large model would write after each position
        agreed = 0
        while agreed < k and drafts[agreed] == int(wanted[agreed]):
            agreed += 1
        out.extend(drafts[:agreed] + [int(wanted[agreed])])      # keep the agreed tokens, then the large model's own token
        stats["cycles"] += 1; stats["drafted"] += k; stats["accepted"] += agreed
        stats["tested"] += min(agreed + 1, k)                    # drafts after the first mismatch are thrown away unchecked
        tc.length = len(prompt) + len(out) - 1                   # forget the notes of the rejected tokens
        dc.length = min(dc.length, tc.length)
        if agreed == k:                                          # the drafter never saw its last token: show it
            drafter.forward([drafts[-1]], dc)
            stats["drafter_passes"] += 1
    return out[:n_new], stats


class DigitsGrammar:
    """The rule: the text must look like {"id": 123}  (one to three digits). One token for every byte, so tokens are character codes."""
    LITERAL = '{"id": '
    MAX_DIGITS = 3

    def allowed(self, text):
        """The tokens allowed after `text` (a string). Returns a list of byte values; an empty list means the text is complete."""
        if len(text) < len(self.LITERAL):
            return [ord(self.LITERAL[len(text)])]                # inside the fixed start: exactly one choice
        digits = len(text) - len(self.LITERAL)
        if text.endswith("}"):
            return []
        choices = [ord(c) for c in "0123456789"] if digits < self.MAX_DIGITS else []
        if digits >= 1:
            choices.append(ord("}"))
        return choices


def masked_softmax(scores, allowed):
    """Shares over the allowed tokens only: every other token gets share 0 (its score is replaced by minus infinity)."""
    masked = np.full(len(scores), -np.inf)
    masked[allowed] = np.asarray(scores)[allowed]
    return softmax(masked)


def constrained_generate(model, prompt, grammar):
    """Greedy generation where the grammar picks which tokens are allowed at each step. Returns the text and the mask sizes."""
    cache = model.new_cache()
    scores = model.forward(prompt, cache)
    text, sizes = "", []
    while True:
        allowed = grammar.allowed(text)
        if not allowed:
            return text, sizes
        shares = masked_softmax(scores, allowed)
        token = int(np.argmax(shares))
        text += chr(token); sizes.append(len(allowed))
        scores = model.forward([token], cache)


def thinking_seconds(thinking_tokens, seconds_per_token):
    """Time spent on thinking tokens before the answer starts (each one is decoded like any other token)."""
    return thinking_tokens * seconds_per_token
