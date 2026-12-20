"""report.py - small helpers that keep every demo output and its numbers in files, and draw curves as text.

What it does
    run_and_save runs a demo while copying everything it prints into data/expected_output/<name>.txt, and save_results writes
    rounded numbers as JSON into data/results/<name>.json. ascii_curves draws curves as a small text chart. show_text makes
    generated text safe to print. The paths of the shard folder, the tokenizer file and the run cache are defined here too.

What it needs
    Only the Python standard library.

What to expect
    After run_all.py, the two data folders hold one file per demo.
"""
import contextlib
import io
import json
import sys
from pathlib import Path

PART_ROOT = Path(__file__).resolve().parents[2]        # the part folder: code/ and data/ sit side by side
DATA_DIR = PART_ROOT / "data"
RESULTS_DIR = DATA_DIR / "results"
EXPECTED_DIR = DATA_DIR / "expected_output"
SHARD_DIR = DATA_DIR / "shards"
TOKENIZER_PATH = DATA_DIR / "pretraining_bpe_1024.json"
RUNS_DIR = PART_ROOT / "code" / "runs"                  # checkpoints of the base model and of the tuned models (not kept in git)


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
    """Write data/results/<name>.json with compact separators."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{name}.json"
    path.write_text(json.dumps(rounded(obj, digits), separators=(",", ":")) + "\n", encoding="utf-8")
    return path


def run_and_save(name, fn):
    """Run fn(), show what it prints, and keep a copy in data/expected_output/<name>.txt."""
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        fn()
    text = buffer.getvalue()
    sys.stdout.write(text)
    EXPECTED_DIR.mkdir(parents=True, exist_ok=True)
    (EXPECTED_DIR / f"{name}.txt").write_text(text, encoding="utf-8")


def show_text(text, width=240):
    """Make generated text printable: line breaks become ' / ', anything outside plain ASCII becomes '?', and long text is cut."""
    clean = "".join(c if 32 <= ord(c) < 127 else (" / " if c == "\n" else "?") for c in text)
    return clean if len(clean) <= width else clean[:width] + " ..."


def ascii_curves(series, height=10, width=60, y_min=None, y_max=None):
    """Draw curves as text. series: {letter: [(x, y), ...]}; each curve is drawn with its letter. Returns the lines of the chart."""
    points = [p for pts in series.values() for p in pts]
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    lo = min(ys) if y_min is None else y_min
    hi = max(ys) if y_max is None else y_max
    x0, x1 = min(xs), max(xs)
    grid = [[" "] * width for _ in range(height)]
    for letter, pts in series.items():
        for x, y in pts:
            col = round((x - x0) / (x1 - x0) * (width - 1)) if x1 > x0 else 0
            row = height - 1 - round((min(max(y, lo), hi) - lo) / (hi - lo) * (height - 1)) if hi > lo else height - 1
            grid[row][col] = letter
    lines = []
    for i, row in enumerate(grid):
        label = f"{hi - (hi - lo) * i / (height - 1):6.2f} |" if i in (0, height // 2, height - 1) else "       |"
        lines.append(label + "".join(row))
    lines.append("       +" + "-" * width)
    lines.append(f"        step {x0:g}" + " " * max(1, width - 18 - len(f"{x1:g}")) + f"step {x1:g}")
    return lines
