"""run_all.py - run all nine demos and the worked examples in order and keep their outputs.

What it does: imports each demo module, runs it, and writes its printed output to data/expected_output/<demo>.txt and its numbers to
data/results/<demo>.json. Then runs worked_examples.py and keeps its output too. Give demo names to run only those, for example:
python run_all.py d01_base_model d03_sft. The trained models are kept in code/runs/ so later demos start from the same place;
delete that folder to build everything again (the seeds are fixed).
What it needs: Python 3.12 or newer, PyTorch and NumPy. No download is needed after the packages are installed.
What to expect: one file per demo in each data folder. The whole run takes about three minutes on a laptop CPU. Lines with seconds depend on
your computer. Every count and every worked example is plain arithmetic and comes out the same everywhere. The loss and accuracy values come from
one recorded run (PyTorch 2.8.0 on a CPU); another computer or PyTorch version can differ in the later decimals and, with so little data, by a
few answers.
"""
import importlib
import sys
import time

import worked_examples
from chat_lab.report import run_and_save

DEMOS = ["d01_base_model", "d02_chat_template", "d03_sft", "d04_loss_mask", "d05_reward_model", "d06_dpo", "d07_grpo", "d08_safety_spec", "d09_distillation"]


def main(only=None):
    """Run every demo (or only the names given on the command line), then the worked examples."""
    for name in (only or DEMOS):
        module = importlib.import_module(f"demos.{name}")
        start = time.perf_counter()
        run_and_save(name, module.main)
        print(f"-- {name} finished in {time.perf_counter() - start:.1f} s\n", flush=True)
    if only:
        return
    run_and_save("worked_examples", worked_examples.main)
    print("-- worked_examples finished")


if __name__ == "__main__":
    main(sys.argv[1:] or None)
