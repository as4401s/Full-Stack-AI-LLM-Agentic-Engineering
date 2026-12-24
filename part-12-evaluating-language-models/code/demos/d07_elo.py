"""Demo 7 - arena ratings from pairwise verdicts: Elo game by game, and a Bradley-Terry fit to all games at once.

What it does: turns the 312 verdicts of demo 6 into ratings, the way arena leaderboards turn votes into ratings. Elo updates two
ratings after each game; Bradley-Terry finds the ratings that make all the observed results most likely. Both use the same
400-point scale, where 400 points means ten-to-one odds of winning.
What it needs: demo 6 run first. No model is loaded.
What to expect: the same order from both methods, with Elo moving a little with the order of the games.
Run it: python -m demos.d07_elo
"""
from eval_lab.metrics import bradley_terry, elo_expected, elo_ratings
from eval_lab.models import LABELS, MODEL_KEYS
from eval_lab.paths import load_results, run_and_save, save_results


def main():
    games = load_results("d06_position_bias")["games"]
    elo = elo_ratings(games, MODEL_KEYS, k=16, seed=0)
    elo_other = elo_ratings(games, MODEL_KEYS, k=16, seed=1)
    bt = bradley_terry(games, MODEL_KEYS)
    print(f"{len(games)} pairwise games between {len(MODEL_KEYS)} models\n")
    print(f"{'model':24} {'wins':>5} {'ties':>5} {'losses':>7} {'Elo':>6} {'Elo, other order':>17} {'Bradley-Terry':>14}")
    out = {}
    for key in sorted(MODEL_KEYS, key=lambda k: -bt[k]):
        mine = [s if a == key else 1 - s for a, b, s in games if key in (a, b)]
        wins, ties, losses = sum(s == 1 for s in mine), sum(s == 0.5 for s in mine), sum(s == 0 for s in mine)
        out[key] = {"wins": wins, "ties": ties, "losses": losses, "elo": elo[key], "elo_other": elo_other[key], "bt": bt[key]}
        print(f"{LABELS[key]:24} {wins:5d} {ties:5d} {losses:7d} {elo[key]:6.0f} {elo_other[key]:17.0f} {bt[key]:14.0f}")
    top, second = sorted(MODEL_KEYS, key=lambda k: -bt[k])[:2]
    print(f"\nrating gap {bt[top] - bt[second]:.0f} points between the first two: expected score of the leader "
          f"{100 * elo_expected(bt[top], bt[second]):.0f} %")
    save_results("d07_elo", out)


if __name__ == "__main__":
    run_and_save("d07_elo", main)
