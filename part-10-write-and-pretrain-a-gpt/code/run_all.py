"""run_all.py - run all nine demos, the budget calculator and the worked examples in order and keep their outputs.

What it does: imports each demo module, runs it, and writes its printed output to data/expected_output/<demo>.txt and its numbers to
data/results/<demo>.json. Then runs compute_budget.py with 50 million parameters and worked_examples.py and keeps their outputs too.
Give demo names to run only those, for example: python run_all.py d01_assemble d06_checkpoint_resume.
What it needs: Python 3.12 or newer, PyTorch and NumPy (MLflow is optional). No downloads are needed after the packages are installed.
What to expect: one file per demo in each data folder. The whole run takes about six minutes on a laptop CPU (the longest part is the
5,000-step training run in demo 3). Lines with seconds or ids per second depend on your computer. Every count, FLOP number and
learning-rate value is plain arithmetic and comes out the same everywhere. The loss values come from one recorded run (PyTorch 2.8.0
on a CPU); another computer or PyTorch version can differ in the later decimals.
"""
import importlib
import sys
import time

import compute_budget
import worked_examples
from gpt_lab.report import run_and_save

DEMOS = [
    "d01_assemble", "d02_recipe", "d03_train_main", "d04_lr_sweep", "d05_loss_spike", "d06_checkpoint_resume", "d07_compute_budget", "d08_ddp_run",
    "d09_mlflow_table",
]


def main(only=None):
    """Run every demo (or only the names given on the command line), then the calculator and the worked examples."""
    for name in (only or DEMOS):
        module = importlib.import_module(f"demos.{name}")
        start = time.perf_counter()
        run_and_save(name, module.main)
        print(f"-- {name} finished in {time.perf_counter() - start:.1f} s\n", flush=True)
    if only:
        return
    sys.argv = ["compute_budget.py", "--params", "50e6"]
    run_and_save("compute_budget_cli", compute_budget.main)
    run_and_save("worked_examples", worked_examples.main)
    print("-- compute_budget_cli and worked_examples finished")


if __name__ == "__main__":
    main(sys.argv[1:] or None)            # for example: python run_all.py d01_assemble d02_recipe
