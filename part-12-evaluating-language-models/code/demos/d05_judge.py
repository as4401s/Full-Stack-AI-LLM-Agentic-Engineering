"""Demo 5 - an LLM judge grades the same replies, and we measure how often it agrees with the written rules.

What it does: a small local model (Gemma 4 through Ollama) reads each saved reply with the task's rubric and says pass or fail.
Cohen's kappa compares its verdicts with the rule checks, beyond the agreement chance would give. The two disagreements are
printed for you to decide. It also writes data/results/labels_to_fill.csv: fill the last column yourself and save it as
data/human_labels.csv, and the next run also reports the judge's agreement with your own labels (calibration).
What it needs: Ollama with gemma4:e2b; demo 4 run first.
What to expect: one request per reply, 156 in all.
Run it: python -m demos.d05_judge
"""
import csv

from eval_lab.judge import JUDGE_MODEL, grade
from eval_lab.metrics import cohen_kappa
from eval_lab.models import LABELS, MODEL_KEYS
from eval_lab.paths import DATA_DIR, RESULTS_DIR, load_results, run_and_save, save_results
from eval_lab.tasks import load_tasks


def main():
    tasks = {t["id"]: t for t in load_tasks("caredesk_tasks")}
    replies = load_results("d04_caredesk_tasks")
    print(f"judge: {JUDGE_MODEL} via Ollama, temperature 0\n")
    out, judge_all, rule_all, rows_for_csv = {}, [], [], []
    for key in MODEL_KEYS:
        rows = replies[key]["rows"]
        verdicts = [{"id": r["id"], **grade(tasks[r["id"]], r["reply"]), "rule": r["pass"]} for r in rows]
        judge_pass = [v["pass"] for v in verdicts]
        rule_pass = [v["rule"] for v in verdicts]
        judge_all += judge_pass
        rule_all += rule_pass
        out[key] = {"judge_passes": sum(judge_pass), "rule_passes": sum(rule_pass), "total": len(rows),
                    "kappa": cohen_kappa(judge_pass, rule_pass), "verdicts": verdicts}
        print(f"{LABELS[key]:24} judge passes {sum(judge_pass):2d}/{len(rows)}   rules pass {sum(rule_pass):2d}/{len(rows)}")
        rows_for_csv += [{"id": r["id"], "model": key, "message": tasks[r["id"]]["user"], "reply": r["reply"], "your_grade": ""} for r in rows]
    k = cohen_kappa(judge_all, rule_all)
    out["all"] = k
    print(f"\nover all {k['n']} replies: the judge and the rules agree on {100 * k['observed']:.1f} %; "
          f"chance would give {100 * k['expected']:.1f} %; Cohen's kappa = {k['kappa']:.2f}")
    splits = [(key, v) for key in MODEL_KEYS for v in out[key]["verdicts"] if v["pass"] != v["rule"]]
    print(f"{len(splits)} disagreements; two of them:")
    for key, v in splits[:2]:
        reply = next(r["reply"] for r in replies[key]["rows"] if r["id"] == v["id"])
        print(f"   [{v['id']}, {LABELS[key]}] rules {'pass' if v['rule'] else 'fail'}, judge {'pass' if v['pass'] else 'fail'}: "
              f"{' '.join(reply.split())[:120]!r}\n      judge's reason: {v['reason']}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "labels_to_fill.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "model", "message", "reply", "your_grade"])
        writer.writeheader()
        writer.writerows(rows_for_csv)
    human_path = DATA_DIR / "human_labels.csv"
    if human_path.exists():
        with open(human_path, encoding="utf-8") as f:
            human = {(r["id"], r["model"]): r["your_grade"].strip().lower() for r in csv.DictReader(f)}
        pairs = [(v["pass"], human[(v["id"], key)] in ("pass", "yes", "1", "true"))
                 for key in MODEL_KEYS for v in out[key]["verdicts"] if human.get((v["id"], key))]
        if pairs:
            hk = cohen_kappa([p[0] for p in pairs], [p[1] for p in pairs])
            out["human"] = hk
            print(f"\nagainst your {hk['n']} labels: agreement {100 * hk['observed']:.1f} %, kappa {hk['kappa']:.2f}")
    save_results("d05_judge", out)


if __name__ == "__main__":
    run_and_save("d05_judge", main)
