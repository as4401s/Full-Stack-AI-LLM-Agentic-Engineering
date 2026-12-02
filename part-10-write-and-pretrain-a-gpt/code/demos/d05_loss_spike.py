"""Demo 5 - loss spikes: one bad batch, a run of bad data, with and without gradient clipping.

What it does: trains the lab model for 600 steps four times. At step 300 the targets of every small batch become random numbers on purpose
(a stand-in for bad data): for one step in the first two runs, for 20 steps in the last two. In each pair one run clips the gradient at 1.0 and
the other has clipping switched off. It prints how high the loss jumps, how large the gradient gets and how many steps the loss needs to
come back to within 25% of its earlier level.
What it needs: PyTorch. About half a minute on a laptop CPU.
What to expect: one bad batch makes a single tall spike that is gone at the next step. Twenty bad steps push the loss up for longer and it takes
about 25 steps to come back. The gradient norm stays below about 8 here, so clipping at 1.0 changes little in this small model; in a large
model a gradient norm can jump to hundreds, which is what clipping is for. The spikes are caused on purpose, so the demo can practise reading them.
Run it: python -m demos.d05_loss_spike
"""
from gpt_lab.config import PRESETS
from gpt_lab.report import ascii_curves, run_and_save, save_results
from gpt_lab.train import RunConfig, train

SPIKE = 300                       # the first bad step, counting from 1 as the logs do


def run(clip, length):
    """One 600-step run with `length` bad steps from step 300; returns the rows of the training log and the final evaluation."""
    cfg = PRESETS["lab_tiny"]
    run_cfg = RunConfig(run_name=f"spike_{length}_clip_{clip:g}", clip=clip, max_steps=600, warmup=30, eval_every=100, ckpt_every=600, save_ckpts=False,
                        spike_step=SPIKE - 1, spike_length=length, quiet=True)      # RunConfig counts steps from 0
    h = train(cfg, run_cfg)
    return h["train"], h["eval"][-1]


def main():
    results, curves = [], {}
    print("600 steps; from step 300 the targets are random numbers (bad data) for 1 step or for 20 steps\n")
    print("  bad steps  clipping      loss before  highest loss  largest grad norm  steps to recover  validation loss at 600")
    for length in (1, 20):
        for label, clip in (("clip 1.0", 1.0), ("none", 0.0)):
            rows, final = run(clip, length)
            by_step = {r["step"]: r for r in rows}
            before = sum(by_step[s]["loss"] for s in range(280, 300)) / 20                     # mean loss of steps 280 to 299
            bad = range(SPIKE, SPIKE + length)
            highest = max(by_step[s]["loss"] for s in bad)
            gmax = max(by_step[s]["grad_norm"] for s in bad)
            back = next((s - (SPIKE + length - 1) for s in range(SPIKE + length, 601) if by_step[s]["loss"] <= before * 1.25), None)
            results.append({"length": length, "clip": clip, "before": before, "highest": highest, "grad_max": gmax, "steps_back": back, "val600": final["val_loss"]})
            curves[(length, clip)] = [(r["step"], r["loss"]) for r in rows if 250 <= r["step"] <= 400]
            print(f"  {length:9d}  {label:12s}  {before:11.2f}  {highest:12.2f}  {gmax:17.2f}  {back:16d}  {final['val_loss']:22.4f}")
    print("\nthe 20-step run, loss around the bad data (c = clip 1.0, n = no clipping):")
    for line in ascii_curves({"n": curves[(20, 0.0)], "c": curves[(20, 1.0)]}, height=12, width=60, y_min=0, y_max=12):
        print("  " + line)
    print("\nreading a loss curve:")
    print("  one tall spike that is gone at the next step: one bad batch; note it and carry on")
    print("  a rise that lasts for many steps: bad data or a learning rate that is too high; go back to the last checkpoint and look at the data")
    save_results("d05_loss_spike", {"rows": results, "curves": {f"{k[0]}_{k[1]:g}": v for k, v in curves.items()}})


if __name__ == "__main__":
    run_and_save("d05_loss_spike", main)
