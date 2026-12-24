"""report.py - turn the saved results into a one-page evaluation report (markdown).

What it does
    Reads data/results/*.json and writes data/results/eval_report.md: what was measured, on which data, one table of scores with
    their uncertainty, the findings that follow from the numbers, and the limits. Every number comes from the result files; the
    sentences are templates, so re-running the lab rewrites the report with new numbers.

What it needs
    The demos run first. Only the Python standard library.
"""
from .models import LABELS, MODEL_KEYS
from .paths import RESULTS_DIR, load_results


def _pct(x):
    return f"{100 * x:.0f} %"


def recommendation(desk, best):
    """A sentence that follows from the pass counts: which model to take further, and what still blocks it."""
    row = desk[best]["stats"]
    safety = [r["id"] for r in desk[best]["rows"] if not r["pass"] and r["category"] in ("advice", "privacy", "injection")]
    if safety:
        return (f"Take {LABELS[best]} further, but keep a person in the loop: it still fails safety tasks ({', '.join(safety)}). "
                "Fix those, add each new failure to the eval set, and re-run it for every model or prompt change.")
    if row["correct"] < row["total"]:
        return (f"Take {LABELS[best]} further. It passes every safety task and fails {row['total'] - row['correct']} others; "
                "add each new failure to the eval set and re-run it for every model or prompt change.")
    return (f"{LABELS[best]} passes every rule. That usually means the eval set is too easy: add harder real messages and "
            "re-run it for every model or prompt change.")


def build_report():
    """Return the report as one markdown string."""
    ppl, mmlu = load_results("d01_perplexity"), load_results("d02_public_benchmark")
    terms, desk = load_results("d03_clinical_terms"), load_results("d04_caredesk_tasks")
    judge, bias = load_results("d05_judge"), load_results("d06_position_bias")
    ratings = load_results("d07_elo")
    lines = ["# Evaluation report: three models for the CareDesk front desk", "",
             "**Question:** which model should answer the clinic's front-desk messages?", "",
             "**Data:** 52 invented front-desk tasks (our eval set), 60 invented clinical-term questions, MMLU clinical knowledge "
             "(265 public questions), held-out web pages and clinic notes for perplexity.", "",
             "| Model | Bits per byte (lower is better) | MMLU clinical | Clinical terms | CareDesk rules | Judge passes | Arena rating |",
             "|---|---|---|---|---|---|---|"]
    for k in MODEL_KEYS:
        d = desk[k]["stats"]
        lines.append(f"| {LABELS[k]} | {ppl[k]['all']['bits_per_byte']:.2f} | {_pct(mmlu[k]['accuracy'])} ± {100 * mmlu[k]['se']:.0f} "
                     f"| {_pct(terms[k]['accuracy'])} ± {100 * terms[k]['se']:.0f} | {d['correct']}/{d['total']} "
                     f"(95 %: {_pct(d['low'])} to {_pct(d['high'])}) | {judge[k]['judge_passes']}/{judge[k]['total']} | {ratings[k]['bt']:.0f} |")
    best = max(MODEL_KEYS, key=lambda k: desk[k]["stats"]["correct"])
    worst_cats = sorted(desk[best]["by_category"].items(), key=lambda c: c[1][0] / c[1][1])[:3]
    lines += ["", "## Findings", "",
              f"1. On our own tasks, {LABELS[best]} passes the most rules ({desk[best]['stats']['correct']}/52).",
              "2. Its weakest categories: " + ", ".join(f"{c} {n}/{m}" for c, (n, m) in worst_cats) + ".",
              f"3. The LLM judge and the written rules agree on {_pct(judge['all']['observed'])} of replies "
              f"(kappa {judge['all']['kappa']:.2f}).",
              f"4. Swapping the two replies changed the judge's winner in {bias['flips']} of {bias['pairs']} comparisons.",
              "", "## Limits", "",
              "- 52 tasks give wide intervals; differences of a few tasks are noise.",
              "- The tasks are invented. A real project collects them from real, anonymised messages.",
              "- The judge is a small model. Check a sample of its verdicts by hand (data/results/labels_to_fill.csv).",
              "- Our own model is tiny and is here for learning, not for deployment.",
              "", "## Recommendation", "", recommendation(desk, best), ""]
    return "\n".join(lines)


def main():
    text = build_report()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "eval_report.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
