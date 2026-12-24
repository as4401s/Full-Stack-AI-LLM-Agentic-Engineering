"""run_all.py - run the nine demos, the report and the worked examples in order.

What it does: imports each demo, runs it and writes its printout to data/expected_output/<demo>.txt and its numbers to
data/results/<demo>.json. Then writes the one-page report and runs the worked examples. Give demo names to run only those:
python run_all.py d01_perplexity d02_public_benchmark
What it needs: Python 3.12 or newer and the packages in pyproject.toml. The open models and the benchmark download on first use.
Demos 5 and 6 need Ollama with gemma4:e2b; without it, run the other demos by name.
What to expect: roughly half an hour on a laptop processor, most of it demos 6, 8 and 9. Seconds depend on your computer, and
model outputs can differ slightly between library versions.
"""
import importlib
import sys
import time

import worked_examples
from eval_lab.paths import run_and_save

DEMOS = ["d01_perplexity", "d02_public_benchmark", "d03_clinical_terms", "d04_caredesk_tasks", "d05_judge", "d06_position_bias",
         "d07_elo", "d08_lm_eval", "d09_inspect"]


def main(only=None):
    """Run every demo (or only the names given on the command line), then the report and the worked examples."""
    for name in (only or DEMOS):
        module = importlib.import_module(f"demos.{name}")
        start = time.perf_counter()
        run_and_save(name, module.main)
        print(f"-- {name} finished in {time.perf_counter() - start:.1f} s\n", flush=True)
    if only:
        return
    from eval_lab import report
    run_and_save("report", report.main)
    run_and_save("worked_examples", worked_examples.main)
    print("-- worked_examples finished")


if __name__ == "__main__":
    main(sys.argv[1:] or None)
