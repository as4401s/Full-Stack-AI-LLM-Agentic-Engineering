"""metrics.py - the arithmetic of evaluation: perplexity, bits per byte, accuracy with its uncertainty, agreement and ratings.

What it does
    perplexity        e to the power of the average negative log probability per token: "how many equally likely choices"
    bits_per_byte     the same total surprise, divided by the number of bytes of text, so different tokenizers can be compared
    accuracy_stats    share correct, its standard error and a 95 % Wilson interval
    difference_noise  the standard error of the gap between two accuracies measured on the same number of questions
    cohen_kappa       agreement between two pass/fail graders beyond what chance would give
    elo_expected, elo_update, elo_ratings        ratings from a list of pairwise results, one game at a time
    bradley_terry     the same idea fitted to all games at once (the model behind many arena leaderboards)

What it needs
    Only the Python standard library (the worked examples repeat these sums with NumPy).
"""
import math
import random


def perplexity(total_nll_nats, n_tokens):
    """exp(average negative log probability per token), with natural logarithms."""
    return math.exp(total_nll_nats / n_tokens)


def bits_per_byte(total_nll_nats, n_bytes):
    """Total surprise in bits (nats divided by ln 2) per byte of the text."""
    return total_nll_nats / math.log(2) / n_bytes


def accuracy_stats(correct, total):
    """accuracy, standard error sqrt(p(1-p)/n) and the 95 % Wilson interval (it stays inside 0 and 1 for small sets)."""
    p = correct / total
    se = math.sqrt(p * (1 - p) / total)
    z = 1.96
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return {"correct": correct, "total": total, "accuracy": p, "se": se, "low": centre - half, "high": centre + half}


def difference_noise(p1, p2, n):
    """Standard error of p1 - p2 for two separate measurements on n questions each."""
    return math.sqrt(p1 * (1 - p1) / n + p2 * (1 - p2) / n)


def cohen_kappa(a, b):
    """Kappa for two equally long lists of True/False grades: (observed - expected) / (1 - expected)."""
    n = len(a)
    both_yes = sum(x and y for x, y in zip(a, b))
    both_no = sum((not x) and (not y) for x, y in zip(a, b))
    observed = (both_yes + both_no) / n
    pa, pb = sum(a) / n, sum(b) / n
    expected = pa * pb + (1 - pa) * (1 - pb)
    kappa = (observed - expected) / (1 - expected) if expected < 1 else 1.0
    return {"observed": observed, "expected": expected, "kappa": kappa, "n": n}


def elo_expected(rating_a, rating_b):
    """The score A is expected to get against B: 1 / (1 + 10 ^ ((B - A) / 400))."""
    return 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400))


def elo_update(rating_a, rating_b, score_a, k=32):
    """New ratings after one game. score_a is 1 for a win, 0.5 for a tie and 0 for a loss."""
    change = k * (score_a - elo_expected(rating_a, rating_b))
    return rating_a + change, rating_b - change


def elo_ratings(games, players, k=16, start=1500.0, seed=0):
    """Play the games [(a, b, score_a)] in a shuffled order (fixed seed) and return {player: rating}."""
    order = list(games)
    random.Random(seed).shuffle(order)
    ratings = {p: start for p in players}
    for a, b, score in order:
        ratings[a], ratings[b] = elo_update(ratings[a], ratings[b], score, k)
    return ratings


def bradley_terry(games, players, iterations=500, prior=0.5):
    """Fit strengths so that P(i beats j) = s_i / (s_i + s_j); a tie counts half a win for each side.

    The small prior (half a win and half a loss between every pair) keeps a model that wins or loses every game at a finite rating.
    Returns ratings on the Elo scale (400 points = ten-to-one odds), centred on 1500.
    """
    wins = {p: 0.0 for p in players}
    meetings = {(a, b): 0.0 for a in players for b in players if a != b}
    for a, b, score in games:
        wins[a] += score
        wins[b] += 1 - score
        meetings[a, b] += 1
        meetings[b, a] += 1
    for a, b in meetings:
        meetings[a, b] += 2 * prior
    for p in players:
        wins[p] += prior * (len(players) - 1)
    s = {p: 1.0 for p in players}
    for _ in range(iterations):
        s = {p: wins[p] / sum(meetings[p, q] / (s[p] + s[q]) for q in players if q != p) for p in players}
        mean_log = sum(math.log(v) for v in s.values()) / len(s)
        s = {p: v / math.exp(mean_log) for p, v in s.items()}
    return {p: 1500 + 400 * math.log10(v) for p, v in s.items()}
