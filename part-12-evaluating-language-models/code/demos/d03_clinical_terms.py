"""Demo 3 - our own benchmark: 60 invented questions about clinical words, and a check that the letter order matters.

What it does: scores the models on code/tasks/clinical_terms.jsonl, where the right answer sits at A, B, C and D fifteen times
each. Then it moves every option one place (the question stays the same) and scores again. A model that knows the word keeps its
answer; a model that leans on letters changes it.
What it needs: the models.
What to expect: a score and, more important, the number of answers that changed when only the order changed.
Run it: python -m demos.d03_clinical_terms
"""
from collections import Counter

from eval_lab.metrics import accuracy_stats
from eval_lab.models import LABELS, LETTERS, MODEL_KEYS, best_letter, get_model, mc_prompt
from eval_lab.paths import run_and_save, save_results
from eval_lab.tasks import load_tasks


def answers(model, items, shift):
    """The chosen option text for every item when the options are moved `shift` places down the list."""
    chosen, letters = [], []
    for it in items:
        order = [(i - shift) % 4 for i in range(4)]                     # which original option sits at each letter
        shown = [it["choices"][j] for j in order]
        pick = best_letter(model.choice_scores(mc_prompt(it["question"], shown)))
        chosen.append(order[pick])
        letters.append(LETTERS[pick])
    return chosen, letters


def main():
    items = load_tasks("clinical_terms")
    print(f"clinical terms (ours): {len(items)} invented questions, chance 25 %\n")
    print(f"{'model':24} {'right':>7} {'score':>7} {'after moving':>13} {'changed':>8}   letters picked first time")
    out = {}
    for key in MODEL_KEYS:
        model = get_model(key)
        first, letters = answers(model, items, 0)
        moved, _ = answers(model, items, 1)
        right = [c == it["answer"] for c, it in zip(first, items)]
        right_moved = [c == it["answer"] for c, it in zip(moved, items)]
        changed = sum(a != b for a, b in zip(first, moved))
        stats, stats_moved = accuracy_stats(sum(right), len(right)), accuracy_stats(sum(right_moved), len(right_moved))
        count = Counter(letters)
        out[key] = {**stats, "moved_accuracy": stats_moved["accuracy"], "changed": changed, "letters": dict(count),
                    "right": [int(r) for r in right]}
        print(f"{LABELS[key]:24} {stats['correct']:4d}/{stats['total']} {100 * stats['accuracy']:6.1f}% "
              f"{100 * stats_moved['accuracy']:12.1f}% {changed:8d}   " + " ".join(f"{x}:{count.get(x, 0)}" for x in LETTERS))
    save_results("d03_clinical_terms", out)


if __name__ == "__main__":
    run_and_save("d03_clinical_terms", main)
