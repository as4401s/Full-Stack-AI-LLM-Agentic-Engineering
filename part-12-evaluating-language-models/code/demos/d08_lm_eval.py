"""Demo 8 - the same benchmark through lm-evaluation-harness, the tool behind many published scores.

What it does: runs the command line tool on the MMLU clinical knowledge task for both open models and puts its accuracy next to
ours from demo 2. The questions are the same; the harness adds one line of description in front and writes no "Question:" label.
What it needs: the lm_eval package (installed by uv) and the two open models. A few minutes on a laptop processor.
What to expect: numbers that differ by a few points from demo 2. A benchmark score belongs to a prompt layout and a tool version,
not only to a model.
Run it: python -m demos.d08_lm_eval
"""
import importlib.metadata
import json
import shutil
import subprocess
import sys

from eval_lab.models import LABELS, OPEN_MODELS
from eval_lab.paths import RUNS_DIR, load_results, run_and_save, save_results

TASK = "mmlu_clinical_knowledge"


def command(repo, out_dir):
    """The exact command shown in the lesson."""
    tool = shutil.which("lm-eval") or str(__import__("pathlib").Path(sys.executable).parent / "lm-eval")
    return [tool, "run", "--model", "hf", "--model_args", f"pretrained={repo},dtype=float32", "--tasks", TASK,
            "--device", "cpu", "--batch_size", "8", "--output_path", str(out_dir)]


def main():
    print("lm-evaluation-harness", importlib.metadata.version("lm_eval"))
    ours = load_results("d02_public_benchmark")
    out = {}
    for key, repo in OPEN_MODELS.items():
        out_dir = RUNS_DIR / f"lm_eval_{key}"
        shutil.rmtree(out_dir, ignore_errors=True)
        cmd = command(repo, out_dir)
        print("\n$ lm-eval " + " ".join(cmd[1:-2]))
        run = subprocess.run(cmd, capture_output=True, text=True)
        if run.returncode != 0:
            raise RuntimeError(f"lm-eval failed:\n{run.stdout[-2000:]}\n{run.stderr[-4000:]}")
        results_file = sorted(out_dir.rglob("results_*.json"))[-1]
        data = json.loads(results_file.read_text())
        metrics = data["results"][TASK]
        acc = next(v for k, v in metrics.items() if k.startswith("acc,"))
        fewshot = data.get("configs", {}).get(TASK, {}).get("num_fewshot", 0) or 0
        n = data.get("n-samples", {}).get(TASK, {}).get("effective", None)
        out[key] = {"accuracy": acc, "ours": ours[key]["accuracy"], "num_fewshot": fewshot, "n": n}
        print(f"{LABELS[key]:24} harness {100 * acc:5.1f} %   our runner {100 * ours[key]['accuracy']:5.1f} %   "
              f"({n} questions, {fewshot} examples shown)")
    print("\nSame model, same questions, a slightly different prompt: a different score. Compare only scores made the same way.")
    save_results("d08_lm_eval", out)


if __name__ == "__main__":
    run_and_save("d08_lm_eval", main)
