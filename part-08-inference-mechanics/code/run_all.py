"""run_all.py - run all nine demos and the worked examples in order and keep their outputs.

What it does: imports each demo module, runs it, and writes its printed output to data/expected_output/<demo>.txt and its numbers to
data/results/<demo>.json. Then runs worked_examples.py and keeps its output too.
What it needs: the packages in pyproject.toml (run it with: uv run python run_all.py). No downloads are needed.
What to expect: one file per demo in each data folder. The whole run takes about two minutes on a laptop CPU (demo 4 times the slow
loop without the cache). Lines with seconds depend on your computer; every count, byte size and formula result is the same everywhere.
"""
import importlib
import time

import worked_examples
from inference_lab.report import run_and_save

DEMOS = [
    "d01_prefill_decode", "d02_operation_counts", "d03_kv_memory", "d04_timing", "d05_bandwidth_speed",
    "d06_batching", "d07_speculative", "d08_constrained", "d09_thinking_budget",
]


def main():
    for name in DEMOS:
        module = importlib.import_module(f"demos.{name}")
        start = time.perf_counter()
        run_and_save(name, module.main)
        print(f"-- {name} finished in {time.perf_counter() - start:.1f} s\n", flush=True)
    run_and_save("worked_examples", worked_examples.main)
    print("-- worked_examples finished")


if __name__ == "__main__":
    main()
