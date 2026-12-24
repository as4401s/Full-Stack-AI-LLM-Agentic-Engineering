"""worked_examples.py - every number this lesson works out by hand, reproduced.

Run it: python worked_examples.py
"""
import math

from bakeoff.paths import run_and_save
from bakeoff.prices import cascade_cost_per_day, cost_per_day


def main():
    print("price of 10,000 conversations a day, 3,000 input + 500 output tokens each, at $3 / $15 per million")
    print(f"   input:  30 million x $3  = ${30 * 3}")
    print(f"   output:  5 million x $15 = ${5 * 15}")
    print(f"   total:                     ${cost_per_day(10_000, 3000, 500, 3, 15):.0f} a day")
    print(f"   output doubled:            ${cost_per_day(10_000, 3000, 1000, 3, 15):.0f} a day")
    print(f"   a 30-day month:            ${30 * cost_per_day(10_000, 3000, 500, 3, 15):,.0f}")
    small = cost_per_day(10_000, 3000, 500, 0.10, 0.50)
    big = cost_per_day(10_000, 3000, 500, 2, 10)
    print("\ncascade: a small model at $0.10 / $0.50, a big one at $2 / $10, one request in five escalated")
    print(f"   small model alone:  ${small:.2f} a day")
    print(f"   big model alone:    ${big:.2f} a day")
    print(f"   cascade, asking the small model twice: 2 x ${small:.2f} + 0.2 x ${big:.2f} = ${cascade_cost_per_day(10_000, 0.2, small, big):.2f} a day")
    print(f"   half of the requests escalated:        2 x ${small:.2f} + 0.5 x ${big:.2f} = ${cascade_cost_per_day(10_000, 0.5, small, big):.2f} a day")
    print(f"   the saving is gone at a share of ({big:.0f} - 2 x {small:.2f}) / {big:.0f} = {(big - 2 * small) / big:.1f}")

    print("\nthe price of one conversation at $3 / $15 per million")
    print(f"   3,000 input tokens:  ${3000 * 3 / 1e6:.4f}")
    print(f"   500 output tokens:   ${500 * 15 / 1e6:.4f}")
    print(f"   together:            ${3000 * 3 / 1e6 + 500 * 15 / 1e6:.4f}, or 1.65 cents")
    print(f"   with 10 % added for regional processing: ${1.10 * 165:.2f} a day")

    print("\ncaching: 2,000 of the 3,000 input tokens repeat, cached tokens are read at one tenth of the input price")
    cached, fresh, output = 20 * 0.30, 10 * 3, 5 * 15
    print(f"   cached 20 million x $0.30 = ${cached:.0f}, new 10 million x $3 = ${fresh}, output ${output}")
    print(f"   total ${cached + fresh + output:.0f} a day instead of $165")
    print(f"   batch mode at half price: ${165 / 2:.2f} a day")

    print("\nmemory for the weights: parameters x bytes per parameter")
    for billions in (8, 12):
        print(f"   {billions} billion parameters: 16 bits = {billions * 2} GB, 4 bits = {billions * 0.5:.0f} GB")

    print("\ndoes a 40-page record fit? one English token is about three quarters of a word")
    print(f"   20,000 words / 0.75 = {20_000 / 0.75:,.0f} tokens")

    print("\n16 of 20 questions passed: how sure are we?")
    p, n = 16 / 20, 20
    print(f"   pass rate {100 * p:.0f} %, standard error sqrt({p} x {1 - p:.1f} / {n}) = {100 * math.sqrt(p * (1 - p) / n):.1f} points")

    print("\nscorecard with invented scores (quality x 3, price x 2, speed x 1); model A has no EU route, so it is out")
    for name, (quality, price, speed) in {"B": (4, 4, 3), "C": (3, 5, 2)}.items():
        print(f"   {name}: {quality} x 3 + {price} x 2 + {speed} x 1 = {3 * quality + 2 * price + speed}")


if __name__ == "__main__":
    run_and_save("worked_examples", main)
