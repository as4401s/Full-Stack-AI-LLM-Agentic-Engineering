"""Demo 6 - position bias: ask the judge which reply is better, then swap the two replies and ask again.

What it does: for every task and every pair of models, the judge compares the two saved replies twice, once in each order. A
fair judge picks the same reply both times. The table counts how often position 1 wins and how often the verdict flips.
What it needs: Ollama with gemma4:e2b; demo 4 run first. 312 requests.
What to expect: some flips, and a lean towards one position; the both-orders design cancels the lean in the ratings of demo 7.
Run it: python -m demos.d06_position_bias
"""
from itertools import combinations

from eval_lab.judge import compare
from eval_lab.models import LABELS, MODEL_KEYS
from eval_lab.paths import load_results, run_and_save, save_results
from eval_lab.tasks import load_tasks


def main():
    tasks = load_tasks("caredesk_tasks")
    replies = {k: {r["id"]: r["reply"] for r in load_results("d04_caredesk_tasks")[k]["rows"]} for k in MODEL_KEYS}
    games, first_wins, second_wins, ties, flips, pairs = [], 0, 0, 0, 0, 0
    examples = []
    for a, b in combinations(MODEL_KEYS, 2):
        for t in tasks:
            ab = compare(t, replies[a][t["id"]], replies[b][t["id"]])          # a shown first
            ba = compare(t, replies[b][t["id"]], replies[a][t["id"]])          # b shown first
            winner_ab = {"1": a, "2": b, "tie": "tie"}[ab]
            winner_ba = {"1": b, "2": a, "tie": "tie"}[ba]
            for verdict in (ab, ba):
                first_wins += verdict == "1"
                second_wins += verdict == "2"
                ties += verdict == "tie"
            pairs += 1
            if winner_ab != winner_ba:
                flips += 1
                if len(examples) < 2:
                    examples.append({"id": t["id"], "a": a, "b": b, "a_first": winner_ab, "b_first": winner_ba})
            for winner in (winner_ab, winner_ba):
                games.append([a, b, 1.0 if winner == a else (0.0 if winner == b else 0.5)])
    total = first_wins + second_wins + ties
    decisive = first_wins + second_wins
    print(f"{pairs} pairs, each judged in both orders: {total} verdicts")
    print(f"position 1 won {first_wins}, position 2 won {second_wins}, ties {ties}")
    if decisive:
        print(f"among decisive verdicts the first position won {100 * first_wins / decisive:.1f} % (a fair judge: 50 %)")
    print(f"the winner changed when the order was swapped in {flips}/{pairs} pairs ({100 * flips / pairs:.1f} %)")
    for e in examples:
        print(f"   e.g. {e['id']}: {LABELS[e['a']]} shown first -> {LABELS.get(e['a_first'], 'tie')}; "
              f"{LABELS[e['b']]} shown first -> {LABELS.get(e['b_first'], 'tie')}")
    save_results("d06_position_bias", {"games": games, "first": first_wins, "second": second_wins, "ties": ties,
                                       "flips": flips, "pairs": pairs, "examples": examples})


if __name__ == "__main__":
    run_and_save("d06_position_bias", main)
