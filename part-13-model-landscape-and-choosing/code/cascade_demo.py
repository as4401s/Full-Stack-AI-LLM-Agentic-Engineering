"""cascade_demo.py - the cascade of router.py on the same 20 questions.

What it does: the small model (Granite 350M) answers first; the strong model (Gemma 4 E2B) gets the risky messages and the ones
where the small model is unsure. It prints who answered each question and why, then compares the cascade with each model alone.
What it needs: Ollama with both models; model_bakeoff.py run first (for the comparison).
Run it: python cascade_demo.py
"""
import statistics
import time

from bakeoff.catalog import BY_KEY
from bakeoff.checks import load_tasks, rule_check
from bakeoff.gateway import ask
from bakeoff.paths import load_results, run_and_save, save_results
from bakeoff.router import route

SMALL, BIG = "granite", "gemma"
SAMPLE_TEMPERATURE = 0.8


def main():
    tasks = load_tasks()
    ask(SMALL, "Hello")                             # load both models before timing
    ask(BIG, "Hello")
    rows = []
    for t in tasks:
        start = time.perf_counter()
        answer, which, reason = route(t["user"],
                                      lambda seed: ask(SMALL, t["user"], temperature=SAMPLE_TEMPERATURE, seed=seed)["answer"],
                                      lambda: ask(BIG, t["user"])["answer"])
        seconds = time.perf_counter() - start
        passed, _ = rule_check(t["checks"], answer)
        rows.append({"id": t["id"], "which": which, "reason": reason, "pass": passed, "seconds": seconds, "answer": answer})
        print(f"{t['id']:12} {which:5} {'pass' if passed else 'FAIL'}  ({reason})")
    big_share = sum(r["which"] == "big" for r in rows) / len(rows)
    base = load_results("bakeoff")["models"]
    out = {"share_big": big_share, "passed": sum(r["pass"] for r in rows), "total": len(rows),
           "mean_seconds": statistics.mean(r["seconds"] for r in rows), "rows": rows,
           "small_alone": base[SMALL]["stats"]["passed"], "big_alone": base[BIG]["stats"]["passed"],
           "big_alone_mean_seconds": statistics.mean(r["seconds"] for r in base[BIG]["rows"])}
    print(f"\nsmall alone ({BY_KEY[SMALL].label}): {out['small_alone']}/{out['total']}")
    print(f"big alone   ({BY_KEY[BIG].label}): {out['big_alone']}/{out['total']}, mean {out['big_alone_mean_seconds']:.2f} s")
    print(f"cascade: {out['passed']}/{out['total']}, mean {out['mean_seconds']:.2f} s, {100 * big_share:.0f} % sent to the big model")
    save_results("cascade", out)


if __name__ == "__main__":
    run_and_save("cascade_demo", main)
