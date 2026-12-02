"""run_all.py - run all eight demos, the budget calculator and the worked examples in order and keep their outputs.

What it does: imports each demo module, runs it, and writes its printed output to data/expected_output/<demo>.txt and its numbers to
data/results/<demo>.json. Then runs budget.py with 50 million parameters and worked_examples.py and keeps their outputs too.
What it needs: Python 3.12 or newer and nothing else (run it with: python run_all.py, or uv run python run_all.py). No downloads are needed.
What to expect: one file per demo in each data folder. The whole run takes a few seconds. Lines with milliseconds depend on your computer;
every count, byte size and Jaccard number is the same everywhere.
"""
import importlib
import sys
import time

import budget
import worked_examples
from pipeline_lab.report import run_and_save

DEMOS = [
    "d01_raw_pages", "d02_cleaning_funnel", "d03_minhash_by_hand", "d04_dedup_real",
    "d05_pii_scrub", "d06_tokenize_and_shard", "d07_data_budget", "d08_clinical_stream",
]


def main():
    for name in DEMOS:
        module = importlib.import_module(f"demos.{name}")
        start = time.perf_counter()
        run_and_save(name, module.main)
        print(f"-- {name} finished in {time.perf_counter() - start:.2f} s\n", flush=True)
    sys.argv = ["budget.py", "--params", "50e6"]
    run_and_save("budget_cli", budget.main)
    run_and_save("worked_examples", worked_examples.main)
    print("-- budget_cli and worked_examples finished")


if __name__ == "__main__":
    main()
