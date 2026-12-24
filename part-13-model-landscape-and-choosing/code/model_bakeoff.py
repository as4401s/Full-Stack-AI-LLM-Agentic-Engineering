"""model_bakeoff.py - 20 front-desk questions through six models: quality, speed and cost in one table.

What it does: the three open models answer all 20 questions on your own computer and each answer is checked against the written
rules of its question (the same checker as lesson 12). The three paid models are shown, not run: their rows carry the list price
and a cost estimate from the token counts the open models measured (each provider counts tokens a little differently, so the
estimate is rough). The script saves data/results/bakeoff.json, bakeoff.csv and a chart, bakeoff.png.
What it needs: Ollama running, with granite4:350m, qwen3:0.6b and gemma4:e2b pulled, and LiteLLM (see pyproject.toml).
What to expect: a few minutes on a laptop processor. Times depend on your computer.
Run it: python model_bakeoff.py
"""
import csv
import statistics

from bakeoff.catalog import LOCAL_KEYS, MODELS, BY_KEY
from bakeoff.checks import load_tasks, rule_check
from bakeoff.gateway import ask
from bakeoff.paths import RESULTS_DIR, run_and_save, save_results
from bakeoff.prices import cost_per_day

CONVERSATIONS_A_DAY = 10_000


def run_local(key, tasks):
    """Ask one local model every question and check every answer. The first call only loads the model and is not counted."""
    ask(key, "Hello")
    rows = []
    for t in tasks:
        out = ask(key, t["user"])
        passed, failed = rule_check(t["checks"], out["answer"])
        rows.append({"id": t["id"], "question": t["user"], "pass": passed, "failed": failed, **out})
    return rows


def summary(rows):
    """Passes, median seconds and mean tokens of one model."""
    return {"passed": sum(r["pass"] for r in rows), "total": len(rows),
            "median_seconds": statistics.median(r["seconds"] for r in rows),
            "mean_in": statistics.mean(r["in_tokens"] for r in rows), "mean_out": statistics.mean(r["out_tokens"] for r in rows)}


def chart(results, path):
    """Two bar charts side by side: questions passed and median seconds per answer, for the models that ran."""
    import matplotlib
    matplotlib.use("Agg")                           # draw into a file, no window
    import matplotlib.pyplot as plt

    names = [BY_KEY[k].label for k in results]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].bar(names, [results[k]["stats"]["passed"] for k in results], color="#2b7bba")
    axes[0].set_title("questions passed (of 20)")
    axes[0].set_ylim(0, 20)
    axes[1].bar(names, [results[k]["stats"]["median_seconds"] for k in results], color="#e08214")
    axes[1].set_title("median seconds per answer")
    for ax in axes:
        ax.tick_params(axis="x", labelrotation=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    tasks = load_tasks()
    print(f"{len(tasks)} CareDesk questions, {len(MODELS)} models ({len(LOCAL_KEYS)} run here, the rest shown, not run)\n")
    results = {}
    for key in LOCAL_KEYS:
        rows = run_local(key, tasks)
        results[key] = {"stats": summary(rows), "rows": rows}
        s = results[key]["stats"]
        print(f"{BY_KEY[key].label}: {s['passed']}/{s['total']} pass, median {s['median_seconds']:.2f} s")
    mean_in = statistics.mean(results[k]["stats"]["mean_in"] for k in LOCAL_KEYS)
    mean_out = statistics.mean(results[k]["stats"]["mean_out"] for k in LOCAL_KEYS)

    print(f"\n{'model':22} {'passed':>9} {'seconds':>8} {'tokens in':>9} {'out':>5} {'$ per 10,000 a day':>19}")
    table = []
    for m in MODELS:
        if m.run_here:
            s = results[m.key]["stats"]
            passed, secs, tin, tout = f"{s['passed']}/{s['total']}", f"{s['median_seconds']:.2f}", s["mean_in"], s["mean_out"]
        else:
            passed, secs, tin, tout = "not run", "not run", mean_in, mean_out
        day = cost_per_day(CONVERSATIONS_A_DAY, tin, tout, m.in_price, m.out_price)
        cost = "no API fee" if m.run_here else f"about {day:.2f}"
        print(f"{m.label:22} {passed:>9} {secs:>8} {tin:9.0f} {tout:5.0f} {cost:>19}")
        table.append({"model": m.label, "open_weight": m.open_weight, "licence": m.licence, "passed": passed, "median_seconds": secs,
                      "tokens_in": round(tin), "tokens_out": round(tout), "usd_per_10000_a_day": 0 if m.run_here else round(day, 2)})

    cheapest = LOCAL_KEYS[0]                        # the smallest model of the three
    print(f"\nthe smallest model, {BY_KEY[cheapest].label}, already passes {results[cheapest]['stats']['passed']} of {len(tasks)}")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "bakeoff.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    chart(results, RESULTS_DIR / "bakeoff.png")
    save_results("bakeoff", {"table": table, "mean_in": mean_in, "mean_out": mean_out, "models": results})


if __name__ == "__main__":
    run_and_save("model_bakeoff", main)
