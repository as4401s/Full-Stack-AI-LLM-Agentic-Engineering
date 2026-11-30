"""d09_thinking_budget.py - thinking tokens cost time and memory, and the lab question (how many chats fit?).

What it does
    A reasoning model writes thinking tokens before its answer. Each thinking token is decoded like any other token, so it costs one
    step of time and adds one token to the saved notes. For several thinking budgets it prints the seconds of thinking at the decode
    speed of demo 5 and the extra memory the notes need. Then it answers the lab question with the calculator: how many 8,192-token
    chats fit in 40 GB, and how many fit when the thinking budget adds tokens to every chat.

What it needs
    Only the Python standard library.

What to expect
    At about 58.6 tokens per second a budget of 2,000 thinking tokens takes about 34 s. 37 chats of 8,192 tokens fit in 40 GB; 25 fit when
    each chat also holds 4,000 thinking tokens; 18 fit when the context is 16,384 tokens.
"""
from gpu_calc import GIB, conversations_that_fit, decode_tokens_per_second, kv_cache_bytes
from inference_lab.decoding import thinking_seconds
from inference_lab.report import save_results


def main():
    speed = decode_tokens_per_second(16e9, kv_cache_bytes(32, 8, 128, 8192), 1e12)
    sec_per_token = 1 / speed
    print(f"decode speed {speed:.1f} tokens per second = {1000 * sec_per_token:.1f} ms for each token")
    print("thinking tokens | seconds of thinking | extra notes in memory")
    per_token = kv_cache_bytes(32, 8, 128, 1)
    rows = []
    for budget in (0, 500, 2000, 8000, 32000):
        secs = thinking_seconds(budget, sec_per_token)
        extra = budget * per_token / GIB
        rows.append(dict(thinking_tokens=budget, seconds=secs, extra_gib=extra))
        print(f"{budget:>15,} | {secs:>19.1f} | {extra:>17.2f} GiB")
    print()
    print("lab question: how many chats fit in 40 GB of free memory?")
    answers = {}
    for label, tokens in (("8,192 tokens", 8192), ("8,192 + 4,000 thinking tokens", 8192 + 4000), ("16,384 tokens", 16384)):
        size = kv_cache_bytes(32, 8, 128, tokens)
        answers[label] = conversations_that_fit(40e9, size)
        print(f"  {label:<30} {size / GIB:>6.3f} GiB each -> {answers[label]} chats")
    save_results("d09_thinking_budget", dict(speed=speed, rows=rows, fit=answers))


if __name__ == "__main__":
    main()
