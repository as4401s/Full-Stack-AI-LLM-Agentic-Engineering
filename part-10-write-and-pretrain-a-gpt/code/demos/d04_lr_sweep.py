"""Demo 4 - a learning-rate sweep: the same short run at seven learning rates.

What it does: trains the lab model for 300 steps at each of seven peak learning rates (1e-4 to 1e-1), with the same starting numbers and the
same batches, and compares how far the loss has fallen and how large the gradient became.
What it needs: PyTorch. About one minute on a laptop CPU.
What to expect: a rate that is too small learns slowly (the loss is still high at step 300), a rate in the middle gets the lowest loss, and
a rate that is too large makes the loss bounce or stop falling and the gradient norm grow.
Run it: python -m demos.d04_lr_sweep
"""
import importlib.util

from gpt_lab.config import PRESETS
from gpt_lab.report import ascii_curves, run_and_save, save_results
from gpt_lab.train import RunConfig, train

RATES = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]


def main():
    cfg = PRESETS["lab_tiny"]
    use_mlflow = importlib.util.find_spec("mlflow") is not None
    print("300 steps, warmup 30, cosine decay to one tenth, clip 1.0; every run starts from the same numbers and sees the same batches\n")
    print("  peak lr   train loss at 100   at 300   best val loss (step)   largest grad norm")
    rows, curves = [], {}
    for lr in RATES:
        run_cfg = RunConfig(run_name=f"sweep_lr_{lr:g}", peak_lr=lr, max_steps=300, warmup=30, eval_every=50, ckpt_every=300, save_ckpts=False,
                            mlflow=use_mlflow, quiet=True)
        h = train(cfg, run_cfg)
        evals = {int(r["step"]): r for r in h["eval"]}
        best = min(h["eval"], key=lambda r: r["val_loss"])
        gmax = max(r["grad_norm"] for r in h["train"])
        rows.append({"lr": lr, "train_100": evals[100]["train_loss"], "train_300": evals[300]["train_loss"], "best_val": best["val_loss"],
                     "best_step": best["step"], "grad_max": gmax})
        curves[lr] = [(r["step"], r["train_loss"]) for r in h["eval"]]
        print(f"  {lr:7.0e}   {evals[100]['train_loss']:17.4f}  {evals[300]['train_loss']:7.4f}   {best['val_loss']:9.4f} ({int(best['step']):3d})   {gmax:15.2f}")
    print("\nreading the table:")
    lowest = min(rows, key=lambda r: r["train_300"])
    print(f"  lowest training loss at step 300: peak learning rate {lowest['lr']:g} ({lowest['train_300']:.4f})")
    slow = [r for r in rows if r["lr"] < lowest["lr"]]
    fast = [r for r in rows if r["lr"] > lowest["lr"]]
    if slow:
        print(f"  below it the steps are too small: at {slow[0]['lr']:g} the loss is still {slow[0]['train_300']:.2f} at step 300")
    if fast:
        print(f"  above it the steps are too big: at {fast[-1]['lr']:g} the loss is {fast[-1]['train_300']:.2f} at step 300")
    letters = dict(zip(RATES, "abcdefg"))
    print("\nchart of the training loss (letters a to g follow the rates from small to large):")
    for line in ascii_curves({letters[lr]: pts for lr, pts in curves.items()}, height=12, width=60, y_min=0, y_max=7):
        print("  " + line)
    print("  " + "   ".join(f"{letters[lr]} = {lr:g}" for lr in RATES))
    save_results("d04_lr_sweep", {"rows": rows, "curves": {f"{k:g}": v for k, v in curves.items()}})


if __name__ == "__main__":
    run_and_save("d04_lr_sweep", main)
