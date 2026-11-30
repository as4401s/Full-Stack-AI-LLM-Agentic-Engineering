"""worked_examples.py - reproduces every small number calculated by hand in lesson 8.

What it does
    Recomputes, with the Python standard library only, each calculation we do on a calculator in the video: the token passes of the
    generation loop with and without a KV cache, the KV-cache memory formula (131,072 bytes per token, 1 GiB per 8,192-token chat, 37
    chats in 40 GB), the decoding speed limit from memory bandwidth (62.5 tokens per second), time to first token and time per output
    token, the cost of batching, the speculative-decoding average (3.3616 tokens per check), a grammar mask on five scores, and the
    seconds taken by a thinking budget.

What it needs
    Only the Python standard library.

What to expect
    Run:  python worked_examples.py
    Every line printed here is a number you can also get on a calculator. The saved output is in data/expected_output/worked_examples.txt.
"""
import math

GIB = 2 ** 30


def generation_counts():
    """Token passes of the generation loop, first for a tiny prompt (easy to follow), then for the lesson's 100 + 50 example."""
    print("1. THE GENERATION LOOP: how many token positions go through the model")
    prompt, new = 4, 3
    without = [prompt + i for i in range(new)]
    print(f"   tiny example: prompt {prompt} tokens, {new} new tokens")
    print(f"   without a cache every step repeats the whole text: {' + '.join(map(str, without))} = {sum(without)} passes")
    print(f"   with a cache: prefill {prompt} + {new - 1} one-token steps = {prompt + new - 1} passes")
    prompt, new = 100, 50
    total_without = sum(prompt + i for i in range(new))
    total_with = prompt + (new - 1)
    print(f"   lesson example: prompt {prompt}, new {new}")
    print(f"   without: 100 + 101 + ... + 149 = {new} x 100 + (0 + 1 + ... + 49) = {new * prompt:,} + {sum(range(new)):,} = {total_without:,}")
    print(f"   with:    100 + 49 = {total_with}")
    print(f"   the cache does {total_without / total_with:.1f} times less work")
    print()


def kv_memory():
    """The memory formula, one multiplication at a time, for an 8B-style model."""
    print("2. KV-CACHE MEMORY: 2 x blocks x key-value heads x head size x tokens x bytes")
    layers, kv_heads, head_dim, bytes_per = 32, 8, 128, 2
    per_token = 2 * layers * kv_heads * head_dim * bytes_per
    print(f"   one token: 2 x {layers} x {kv_heads} x {head_dim} x {bytes_per} = {per_token:,} bytes = {per_token // 1024} KiB")
    per_chat = per_token * 8192
    print(f"   one 8,192-token chat: {per_token:,} x 8,192 = {per_chat:,} bytes = {per_chat / GIB:.3f} GiB")
    print(f"   free memory 40 GB = {40e9:,.0f} bytes; {40e9:,.0f} / {per_chat:,} = {40e9 / per_chat:.2f} -> {int(40e9 // per_chat)} whole chats")
    print(f"   with 32 key-value heads instead of 8 the cache is {32 // kv_heads} times bigger: {per_chat * 4 / GIB:.1f} GiB per chat")
    print()
    return per_chat


def speed_limit(per_chat):
    """Decoding speed from memory bandwidth, TTFT, TPOT and the throughput of one user."""
    print("3. DECODING SPEED: every new token reads all the weights once")
    weights, bandwidth = 16e9, 1e12
    t = weights / bandwidth
    print(f"   16 GB / 1 TB per second = {1000 * t:.0f} ms per token -> 1 / {t:.3f} = {1 / t:.1f} tokens per second (about 60)")
    t2 = (weights + per_chat) / bandwidth
    print(f"   add the saved notes of one 8,192-token chat: (16 GB + {per_chat / 1e9:.3f} GB) / 1 TB per second = {1000 * t2:.1f} ms -> {1 / t2:.1f} tokens per second")
    prefill = 2 * 8e9 * 1000 / 100e12
    print(f"   prefill of 1,000 tokens: 2 x 8 billion x 1,000 = 1.6e13 operations / 1e14 per second = {prefill:.2f} s  (TTFT)")
    print(f"   TPOT = {1000 * t:.0f} ms; a 200-token answer takes {prefill:.2f} + 199 x {t:.3f} = {prefill + 199 * t:.2f} s -> {200 / (prefill + 199 * t):.1f} tokens per second for this user")
    print()
    return t2


def batching(per_chat):
    """One bus, many passengers: the weights are read once per step whatever the batch size."""
    print("4. BATCHING: step time = (weights + conversations x notes) / bandwidth")
    for b in (1, 32):
        step = (16e9 + b * per_chat) / 1e12
        print(f"   {b:>2} conversation{'s' if b > 1 else ''}: (16 GB + {b} x {per_chat / 1e9:.3f} GB) / 1 TB per second = {1000 * step:.1f} ms per step -> {b / step:.1f} tokens per second for the GPU")
    one = 1 / ((16e9 + per_chat) / 1e12)
    many = 32 / ((16e9 + 32 * per_chat) / 1e12)
    print(f"   cost per token with 32 conversations: {one / many:.2f} of the cost with 1 (about {many / one:.1f} times cheaper); each user waits {1000 * (16e9 + 32 * per_chat) / 1e12:.1f} ms instead of {1000 * (16e9 + per_chat) / 1e12:.1f} ms")
    print()


def speculative():
    """Average tokens from one check when each draft is accepted with probability 0.8 and 4 drafts are written."""
    print("5. SPECULATIVE DECODING: tokens from one large pass with acceptance a = 0.8 and k = 4 drafts")
    a, k = 0.8, 4
    terms = [a ** i for i in range(k + 1)]
    print(f"   1 + a + a^2 + a^3 + a^4 = {' + '.join(f'{x:.4f}' for x in terms)} = {sum(terms):.4f}")
    print(f"   closed form (1 - a^5) / (1 - a) = (1 - {a ** 5:.5f}) / {1 - a:.1f} = {(1 - a ** (k + 1)) / (1 - a):.4f}")
    print(f"   so 100 tokens need about {100 / sum(terms):.1f} large passes instead of 100")
    print()


def grammar_mask():
    """Scores 3, 1, 0, 2, -1; the rule allows tokens 1, 2 and 4; the others are switched off."""
    print("6. GRAMMAR MASK: shares over the allowed tokens only")
    scores, allowed = [3.0, 1.0, 0.0, 2.0, -1.0], [1, 2, 4]
    powers = {i: math.exp(scores[i]) for i in allowed}
    total = sum(powers.values())
    print("   scores", scores, "- the rule allows tokens", allowed)
    print("   e^score of the allowed tokens: " + ", ".join(f"{powers[i]:.4f}" for i in allowed) + f"; sum {total:.4f}")
    print("   shares: " + ", ".join(f"token {i}: {powers[i] / total:.4f}" for i in allowed) + "; every other token: 0")
    print("   token 0 had the highest score (3) but the rule switches it off")
    print()


def thinking(per_chat):
    """Seconds of thinking at the decode speed of the 8,192-token chat, and the notes the thinking tokens add."""
    print("7. THINKING BUDGET: every thinking token is one decode step")
    step = (16e9 + per_chat) / 1e12
    for tokens in (2000, 8000):
        print(f"   {tokens:,} thinking tokens x {1000 * step:.1f} ms = {tokens * step:.1f} s; extra notes {tokens * 131072 / GIB:.2f} GiB")
    print()


def main():
    """Print all seven worked examples."""
    generation_counts()
    per_chat = kv_memory()
    speed_limit(per_chat)
    batching(per_chat)
    speculative()
    grammar_mask()
    thinking(per_chat)


if __name__ == "__main__":
    main()
