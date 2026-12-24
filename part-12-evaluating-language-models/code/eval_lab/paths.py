"""paths.py - where this lesson keeps its files, plus two small helpers that save what every demo prints and measures.

What it does
    Names the data folder, the task files and the run cache. run_and_save runs a demo while copying its printout into
    data/expected_output/<name>.txt. save_results writes rounded numbers as JSON into data/results/<name>.json, and load_results
    reads them back, so a later demo (the judge, the ratings, the report) can use what an earlier one produced.

What it needs
    Only the Python standard library.
"""
import contextlib
import io
import json
import sys
from pathlib import Path

PART_ROOT = Path(__file__).resolve().parents[2]        # the part folder: code/ and data/ sit side by side
CODE_DIR = PART_ROOT / "code"
DATA_DIR = PART_ROOT / "data"
RESULTS_DIR = DATA_DIR / "results"
EXPECTED_DIR = DATA_DIR / "expected_output"
SHARD_DIR = DATA_DIR / "shards"
TOKENIZER_PATH = DATA_DIR / "pretraining_bpe_1024.json"
TASKS_DIR = CODE_DIR / "tasks"
RUNS_DIR = CODE_DIR / "runs"                            # saved checkpoints and tool logs (not kept in git)


class _Tee(io.TextIOBase):
    """A writer that sends every piece of text to the screen and also keeps it."""

    def __init__(self, screen):
        self.screen, self.kept = screen, io.StringIO()

    def write(self, text):
        self.screen.write(text)
        self.screen.flush()
        self.kept.write(text)
        return len(text)


def rounded(obj, digits=4):
    """Round every float inside lists, dicts and tuples so saved files stay small and tidy."""
    if isinstance(obj, float):
        return round(obj, digits)
    if isinstance(obj, dict):
        return {str(k): rounded(v, digits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [rounded(v, digits) for v in obj]
    return obj


def save_results(name, obj, digits=4):
    """Write data/results/<name>.json."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{name}.json"
    path.write_text(json.dumps(rounded(obj, digits), ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    return path


def load_results(name):
    """Read data/results/<name>.json, with a clear message when the demo that writes it has not run yet."""
    path = RESULTS_DIR / f"{name}.json"
    if not path.exists():
        raise SystemExit(f"{path.name} is missing: run the demo that writes it first (python run_all.py runs them in order).")
    return json.loads(path.read_text(encoding="utf-8"))


def run_and_save(name, fn):
    """Run fn(), show what it prints as it runs, and keep a copy in data/expected_output/<name>.txt."""
    tee = _Tee(sys.stdout)
    with contextlib.redirect_stdout(tee):
        fn()
    EXPECTED_DIR.mkdir(parents=True, exist_ok=True)
    (EXPECTED_DIR / f"{name}.txt").write_text(tee.kept.getvalue(), encoding="utf-8")
