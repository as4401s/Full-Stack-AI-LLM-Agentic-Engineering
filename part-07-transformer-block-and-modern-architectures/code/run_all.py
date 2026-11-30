"""run_all.py - run all nine demos in order and keep their outputs.

What it does: imports each demo module, runs it, and writes its printed output to data/expected_output/<demo>.txt and its numbers to
data/results/<demo>.json.
What it needs: the packages in pyproject.toml (run it with: uv run python run_all.py). Demo 6 tries to download one small file (the live
Mistral-7B config.json); every other demo runs without any download.
What to expect: one file per demo in each data folder; the whole run takes under a minute on a laptop CPU.
"""
import importlib
import time

from block_lab.report import run_and_save

DEMOS = [
    "d01_norms", "d02_swiglu", "d03_block_notebook", "d04_gqa_check", "d05_moe_router",
    "d06_count_params_real", "d07_tiny_gpt", "d08_reading_rules", "d09_lab_question",
]


def main():
    for name in DEMOS:
        module = importlib.import_module(f"demos.{name}")
        start = time.perf_counter()
        run_and_save(name, module.main)
        print(f"-- {name} finished in {time.perf_counter() - start:.1f} s\n", flush=True)


if __name__ == "__main__":
    main()
