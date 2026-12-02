"""Demo 3 - pretrain the GPT on the lesson 9 shards and read the curves.

What it does: trains the lab model for 5,000 steps (8 windows x 2 accumulation steps x 64 ids = 1,024 ids per step, AdamW, 100 warmup steps,
cosine decay from 3e-3, clipping at 1.0), logging every step to CSV files and (when MLflow is installed) to MLflow. It prints the loss curves
as a table and a chart, finds the step with the best validation loss, shows samples of text written at steps 0, 500 and 5,000, and lists
the MLflow runs.
What it needs: PyTorch. MLflow is optional (uv sync --group tracking). About two minutes on a laptop CPU.
What to expect: the loss starts near ln(1025) = 6.93. The training loss falls to about 0.06. The validation loss falls to about 3.2 around
step 200 and then rises to about 4.9: with 6,677 training ids the model starts to memorize them. The samples go from noise to word pieces to
sentences that repeat the training text.
Run it: python -m demos.d03_train_main
"""
import importlib.util
import shutil

from gpt_lab.bpe import ByteBPE
from gpt_lab.config import PRESETS
from gpt_lab.report import DATA_DIR, ascii_curves, run_and_save, save_results, show_text
from gpt_lab.tracking import list_mlflow_runs
from gpt_lab.train import TOKENIZER_PATH, RunConfig, effective_batch_ids, train

RUN_DIR = "runs/main"


def main(use_mlflow=None):
    cfg = PRESETS["lab_tiny"]
    run_cfg = RunConfig(run_name="main", out_dir=RUN_DIR, mlflow=(importlib.util.find_spec("mlflow") is not None) if use_mlflow is None else use_mlflow,
                        eval_every=50, quiet=True)
    tokenizer = ByteBPE.load(TOKENIZER_PATH)
    print(f"model: {cfg.n_layers} blocks, width {cfg.d_model}, {PRESETS['lab_tiny'].vocab_size} ids -> see demo 1 for the count")
    print(f"recipe: AdamW (weight decay {run_cfg.weight_decay}, betas {run_cfg.betas}), peak learning rate {run_cfg.peak_lr:g}, warmup {run_cfg.warmup} steps, "
          f"cosine decay to {run_cfg.peak_lr * run_cfg.min_lr_ratio:g}, clip {run_cfg.clip:g}, {run_cfg.max_steps} steps")
    print(f"batch: {run_cfg.micro_batch} windows x {run_cfg.accum_steps} accumulation steps x {cfg.block_size} ids = {effective_batch_ids(run_cfg, cfg.block_size):,} ids per step")
    history = train(cfg, run_cfg, tokenizer=tokenizer)
    params, train_ids = history["params"], history["train_ids"]
    print(f"data: {train_ids:,} ids to train on, {history['val_ids']:,} ids held back; {train_ids / params:.3f} training ids for every learned number "
          f"(the rule of lesson 9 asks for 20)")
    steps_per_pass = train_ids / history["ids_per_step"]
    print(f"      one pass over the training ids takes {steps_per_pass:.1f} steps, so {run_cfg.max_steps} steps read them {run_cfg.max_steps / steps_per_pass:,.0f} times")

    evals = {int(r["step"]): r for r in history["eval"]}
    train_rows = {r["step"]: r for r in history["train"]}
    print("\ncurves (every number is the loss on the same fixed windows each time):")
    print("  step     lr        train loss   val loss   val web   val clinical   grad norm")
    for step in (0, 50, 100, 150, 200, 300, 500, 1000, 2000, 3000, 4000, 5000):
        e = evals[step]
        lr = train_rows[step]["lr"] if step else 0.0
        gn = f"{train_rows[step]['grad_norm']:9.3f}" if step else "        -"
        print(f"  {step:5d}  {lr:.2e}   {e['train_loss']:9.4f}  {e['val_loss']:9.4f}  {e['val_web']:8.4f}  {e['val_clinical']:12.4f}  {gn}")
    best = min(history["eval"], key=lambda r: r["val_loss"])
    last = history["eval"][-1]
    print(f"\nbest validation loss {best['val_loss']:.4f} at step {int(best['step'])}; at step {int(last['step'])} it is {last['val_loss']:.4f} while the training loss is {last['train_loss']:.4f}")
    print(f"gap between validation and training loss at the end: {last['val_loss'] - last['train_loss']:.2f}")

    print("\nchart: T = training loss, V = validation loss")
    series = {"T": [(r["step"], r["train_loss"]) for r in history["eval"]], "V": [(r["step"], r["val_loss"]) for r in history["eval"]]}
    for line in ascii_curves(series, height=12, width=60, y_min=0, y_max=7):
        print("  " + line)

    print("\nsamples of text after steps 0, 500 and 5000 (prompt 'The ', 60 new ids, temperature 0.8, top 40):")
    for step in (0, 500, 5000):
        print(f"  step {step:4d} (validation loss {evals[step]['val_loss']:.2f}): {show_text(history['samples'][step]['web'])}")
    print("\nthe same for the clinic-note prompt 'Patient ' at step 5000:")
    print(f"  {show_text(history['samples'][5000]['clinical'])}")

    out_copy = DATA_DIR / "results" / "main"
    out_copy.mkdir(parents=True, exist_ok=True)
    for name in ("train_log.csv", "eval_log.csv", "samples.txt"):
        shutil.copy(f"{RUN_DIR}/{name}", out_copy / name)
    print(f"\nlog files copied to data/results/main/ ({len(history['train']):,} training rows, {len(history['eval'])} evaluation rows)")
    if run_cfg.mlflow:
        print("\nMLflow experiment 'gpt-lab' (sqlite:///mlflow.db), runs so far:")
        for name, n_eval, val in list_mlflow_runs():
            print(f"  {name:12s} evaluations logged {n_eval:3d}   last validation loss {val:.4f}")
        print("  open the web page with:  uv run mlflow ui --backend-store-uri sqlite:///mlflow.db")
    else:
        print("\n(MLflow is not installed here, so the run was logged to the CSV files only; add it with: uv sync --group tracking)")
    save_results("d03_train_main", {"params": params, "train_ids": train_ids, "val_ids": history["val_ids"], "best_step": best["step"], "best_val": best["val_loss"],
                                    "final_train": last["train_loss"], "final_val": last["val_loss"], "seconds": history["seconds"],
                                    "eval": history["eval"], "samples": {str(k): v for k, v in history["samples"].items()}})


if __name__ == "__main__":
    run_and_save("d03_train_main", main)
