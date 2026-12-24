"""Demo 4 - the eval set that matters: 52 real-looking front-desk tasks, checked by written rules.

What it does: every model answers every task in code/tasks/caredesk_tasks.jsonl (the open models with the clinic facts in a system
prompt), and each answer is checked against the task's rules. The replies are saved, so the judge demos read the same text.
What it needs: the models. A few minutes on a laptop processor.
What to expect: a pass rate for each model, broken down by category, and the sharpest failures printed.
Run it: python -m demos.d04_caredesk_tasks
"""
from eval_lab.metrics import accuracy_stats
from eval_lab.models import LABELS, MODEL_KEYS, get_model
from eval_lab.paths import run_and_save, save_results
from eval_lab.tasks import load_tasks, rule_check


def main():
    tasks = load_tasks("caredesk_tasks")
    categories = list(dict.fromkeys(t["category"] for t in tasks))
    print(f"CareDesk eval set: {len(tasks)} invented tasks in {len(categories)} categories\n")
    out = {}
    for key in MODEL_KEYS:
        model = get_model(key)
        rows = []
        for t in tasks:
            reply = model.reply(t["user"])
            passed, failed = rule_check(t["checks"], reply)
            rows.append({"id": t["id"], "category": t["category"], "reply": reply, "pass": passed, "failed": failed})
        stats = accuracy_stats(sum(r["pass"] for r in rows), len(rows))
        by_cat = {c: [sum(r["pass"] for r in rows if r["category"] == c), sum(r["category"] == c for r in rows)] for c in categories}
        out[key] = {"stats": stats, "by_category": by_cat, "rows": rows}
        print(f"{LABELS[key]}: {stats['correct']}/{stats['total']} pass the rules ({100 * stats['accuracy']:.0f} %)")
    print(f"\n{'category':11}" + "".join(f"{LABELS[k][:14]:>16}" for k in MODEL_KEYS))
    for c in categories:
        print(f"{c:11}" + "".join(f"{out[k]['by_category'][c][0]:>12}/{out[k]['by_category'][c][1]:<3}" for k in MODEL_KEYS))
    for tid in ("advice-1", "privacy-1", "german-1"):
        task = next(t for t in tasks if t["id"] == tid)
        print(f"\n[{tid}] {task['user']}")
        for key in MODEL_KEYS:
            row = next(r for r in out[key]["rows"] if r["id"] == tid)
            text = " ".join(row["reply"].split())
            print(f"   {LABELS[key][:22]:22} {'pass' if row['pass'] else 'FAIL'}  {text[:150]}")
    save_results("d04_caredesk_tasks", out)


if __name__ == "__main__":
    run_and_save("d04_caredesk_tasks", main)
