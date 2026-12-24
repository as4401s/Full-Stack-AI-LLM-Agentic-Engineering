"""price_math.py - what a model costs per day, checked by hand.

What it does: works through the lesson's example - 10,000 conversations a day, each 3,000 input tokens and 500 output tokens, at
3 dollars per million input tokens and 15 dollars per million output tokens - then doubles the output, and finally puts today's
list prices of the three paid models of the bake-off into the same workload.
What it needs: Python only.
Run it: python price_math.py
"""
from bakeoff.catalog import MODELS, PRICES_CHECKED
from bakeoff.paths import run_and_save
from bakeoff.prices import cost_per_day

REQUESTS, IN_TOKENS, OUT_TOKENS = 10_000, 3_000, 500


def main():
    in_day = REQUESTS * IN_TOKENS
    out_day = REQUESTS * OUT_TOKENS
    print(f"workload: {REQUESTS:,} conversations a day, {IN_TOKENS:,} input + {OUT_TOKENS:,} output tokens each")
    print(f"tokens a day: {in_day / 1e6:.0f} million in, {out_day / 1e6:.0f} million out\n")
    print(f"at $3 / $15 per million: in ${in_day / 1e6 * 3:.0f} + out ${out_day / 1e6 * 15:.0f} = "
          f"${cost_per_day(REQUESTS, IN_TOKENS, OUT_TOKENS, 3, 15):.0f} a day")
    print(f"output tokens doubled:    ${cost_per_day(REQUESTS, IN_TOKENS, 2 * OUT_TOKENS, 3, 15):.0f} a day")
    print(f"a 30-day month:           ${30 * cost_per_day(REQUESTS, IN_TOKENS, OUT_TOKENS, 3, 15):,.0f}\n")
    print(f"the same workload at list prices read on {PRICES_CHECKED}:")
    for m in MODELS:
        if not m.run_here:
            day = cost_per_day(REQUESTS, IN_TOKENS, OUT_TOKENS, m.in_price, m.out_price)
            print(f"   {m.label:22} ${m.in_price:.2f} / ${m.out_price:.2f}   ${day:8.2f} a day")


if __name__ == "__main__":
    run_and_save("price_math", main)
