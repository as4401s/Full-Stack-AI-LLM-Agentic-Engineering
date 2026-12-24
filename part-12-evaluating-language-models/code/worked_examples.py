"""worked_examples.py - every small sum worked in the video, in NumPy, so you can check it with a calculator.

What it does: perplexity from four probabilities, bits per byte, the standard error of an accuracy and of a gap between two
models, Cohen's kappa from a 2 x 2 table, one Elo game, position bias counted over pairs judged in both orders, success on
every one of eight tries, and the range of a score on 52 tasks.
What it needs: NumPy.
What to expect: the printed numbers are the ones on the slides.
Run it: python worked_examples.py
"""
import numpy as np


def perplexity_example():
    p = np.array([0.5, 0.25, 0.1, 0.4])                  # probability the model gave to each real next token
    nll = -np.log(p)                                     # surprise of each token, in nats
    print("1. perplexity")
    print("   -ln p per token:", " ".join(f"{x:.4f}" for x in nll))
    print(f"   average {nll.mean():.4f}, perplexity e^{nll.mean():.4f} = {np.exp(nll.mean()):.2f}")


def perplexity_two_tokens_example():
    p = np.array([0.5, 0.125])                           # the pause-and-try-it slide
    nll = -np.log(p)
    print("   two tokens, 1/2 and 1/8:", " ".join(f"{x:.4f}" for x in nll), f"average {nll.mean():.4f}, perplexity {np.exp(nll.mean()):.2f}")


def bits_per_byte_example():
    nats, n_bytes = 120.0, 60
    print("2. bits per byte")
    print(f"   {nats:.0f} nats of surprise over {n_bytes} bytes: {nats / np.log(2) / n_bytes:.2f} bits per byte")


def standard_error_example():
    p, n = 0.75, 200
    se = np.sqrt(p * (1 - p) / n)
    print("3. how sure is an accuracy")
    print(f"   75 % on 200 questions: standard error {100 * se:.1f} points, about +/- {100 * 1.96 * se:.0f} points at 95 %")
    a, b = 0.71, 0.73
    gap_se = np.sqrt(a * (1 - a) / n + b * (1 - b) / n)
    print(f"   71 % against 73 % on 200 questions each: gap 2 points, standard error of the gap {100 * gap_se:.1f} points")
    need = (a * (1 - a) + b * (1 - b)) / 0.01**2          # questions per model for a standard error of 1 point, half the gap
    print(f"   for a standard error of 1 point, half of that gap: about {need:,.0f} questions per model")
    for m in (50, 800):
        print(f"   75 % on {m} questions: about +/- {100 * 1.96 * np.sqrt(p * (1 - p) / m):.0f} points at 95 %")


def kappa_example():
    table = np.array([[85, 15],                          # judge pass: person pass, person fail
                      [15, 85]])                         # judge fail: person pass, person fail
    n = table.sum()
    observed = np.trace(table) / n
    expected = (table.sum(0) * table.sum(1)).sum() / n**2
    print("4. Cohen's kappa")
    print(f"   agreement {observed:.2f}, chance agreement {expected:.2f}, kappa ({observed:.2f} - {expected:.2f}) / "
          f"(1 - {expected:.2f}) = {(observed - expected) / (1 - expected):.2f}")


def lazy_judge_example():
    observed, judge_pass, person_pass = 0.90, 1.00, 0.90  # the judge passes everything; the person passed 90 of 100
    expected = judge_pass * person_pass + (1 - judge_pass) * (1 - person_pass)
    print("   a judge that always says pass, against a person who passed 90 of 100:")
    print(f"   agreement {observed:.2f}, chance agreement {expected:.2f}, kappa {(observed - expected) / (1 - expected):.2f}")


def elo_example():
    a, b, k = 1500, 1600, 32
    expected = 1 / (1 + 10 ** ((b - a) / 400))
    print("5. one Elo game")
    print(f"   A {a} against B {b}: A is expected to score {expected:.2f}")
    print(f"   A wins: A {a + k * (1 - expected):.0f}, B {b - k * (1 - expected):.0f}")
    gain = k * expected                                   # B, the favourite, was expected to score 1 - expected
    print(f"   B wins: B {b + gain:.0f}, A {a - gain:.0f} (the favourite gains only {gain:.0f} points)")


def product_and_log_example():
    probs = [0.5, 0.25, 0.1, 0.4]                        # the chance the model gave each token of one short sentence
    product = np.prod(probs)
    surprises = -np.log(probs)                           # one surprise per token
    print("   why the logarithm: a product of chances becomes a sum of surprises")
    print(f"   product {product:.3f}, surprises " + " + ".join(f"{x:.2f}" for x in surprises) + f" = {surprises.sum():.2f}")
    print(f"   minus the logarithm of the product: {-np.log(product):.2f}")


def rating_gap_example():
    print("   what a rating gap means (expected score of the leader)")
    for gap in (0, 10, 100, 200, 400):
        print(f"   gap {gap:3d}: {1 / (1 + 10 ** (-gap / 400)):.2f}")


def position_bias_example():
    verdicts = np.array(["1"] * 60 + ["2"] * 40)         # 100 verdicts, each pair asked in both orders
    share = np.mean(verdicts == "1")
    print("6. position bias")
    print(f"   position 1 won {int((verdicts == '1').sum())} of {len(verdicts)} verdicts: {100 * share:.0f} %, a fair judge 50 %")


def pass_k_example():
    p, k = 0.9, 8                                        # one try succeeds nine times in ten; we ask for eight in a row
    print("7. reliability over repeated tries")
    print(f"   {100 * p:.0f} % per try, all {k} tries succeed: {p}^{k} = {p**k:.2f}")


def eval_set_range_example():
    p, n, z = 39 / 52, 52, 1.96                          # 39 of 52 tasks pass; the 95 % Wilson interval
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    print("8. a small eval set has a wide range")
    print(f"   39 of 52 pass: {100 * p:.0f} %, 95 % range {100 * (centre - half):.0f} % to {100 * (centre + half):.0f} %")


def main():
    for example in (perplexity_example, perplexity_two_tokens_example, product_and_log_example, bits_per_byte_example, standard_error_example, kappa_example, lazy_judge_example, elo_example, rating_gap_example, position_bias_example,
                    pass_k_example, eval_set_range_example):
        example()
        print()


if __name__ == "__main__":
    main()
