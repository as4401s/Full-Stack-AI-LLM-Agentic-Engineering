"""Demo 2 - a public benchmark: the clinical knowledge subject of MMLU, 265 questions with four options.

What it does: for every question, each model scores the four letters A to D as the next text after "Answer:", and the letter with
the highest log probability is its answer. Our small model reads at most 64 tokens, so it sees only the end of a question.
What it needs: the models and a one-time download of the questions (datasets library).
What to expect: chance is 25 %. The table gives the standard error and a 95 % interval, because 265 questions leave real noise.
Run it: python -m demos.d02_public_benchmark
"""
from eval_lab.data import mmlu_clinical
from eval_lab.metrics import accuracy_stats, difference_noise
from eval_lab.models import LABELS, MODEL_KEYS, best_letter, get_model, mc_prompt
from eval_lab.paths import run_and_save, save_results


def main():
    items = mmlu_clinical()
    print(f"MMLU clinical knowledge, test split: {len(items)} questions, chance 25 %\n")
    out = {}
    for key in MODEL_KEYS:
        model = get_model(key)
        picks = [best_letter(model.choice_scores(mc_prompt(it["question"], it["choices"]))) for it in items]
        right = [p == it["answer"] for p, it in zip(picks, items)]
        stats = accuracy_stats(sum(right), len(right))
        out[key] = {**stats, "right": [int(r) for r in right], "picks": picks}
        print(f"{LABELS[key]:24} {stats['correct']:3d}/{stats['total']}  {100 * stats['accuracy']:5.1f} %  "
              f"+/- {100 * stats['se']:.1f}  (95 % interval {100 * stats['low']:.1f} to {100 * stats['high']:.1f} %)")
    q, s = out["qwen"]["accuracy"], out["smollm"]["accuracy"]
    print(f"\ngap between the two open models: {100 * abs(q - s):.1f} points; standard error of a gap: "
          f"{100 * difference_noise(q, s, len(items)):.1f} points")
    save_results("d02_public_benchmark", out)


if __name__ == "__main__":
    run_and_save("d02_public_benchmark", main)
