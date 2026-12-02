"""Demo 6 - checkpoints and resume: stop a run, continue it, and get the same numbers.

What it does: trains 200 steps in one go (run A). Then trains run B for 100 steps, writes a checkpoint and stops (a pretend crash), and
starts again from that checkpoint to step 200. A checkpoint holds the weights, the optimizer memory (AdamW's averages), the step number and the
random states, so the resumed run reads the same batches. It then lists what a checkpoint holds.
What it needs: PyTorch. About twenty seconds on a laptop CPU.
What to expect: runs A and B agree on every training loss from step 101 to 200 (largest difference 0), and on the final validation loss.
Run it: python -m demos.d06_checkpoint_resume
"""
from pathlib import Path

import torch

from gpt_lab.config import PRESETS
from gpt_lab.report import run_and_save, save_results
from gpt_lab.train import RunConfig, train

COMMON = dict(max_steps=200, warmup=20, eval_every=100, ckpt_every=100, quiet=True)


def main():
    cfg = PRESETS["lab_tiny"]
    a = train(cfg, RunConfig(run_name="resume_a", out_dir="runs/resume_a", **COMMON))
    print(f"run A: 200 steps in one go; final validation loss {a['eval'][-1]['val_loss']:.6f}")

    b1 = train(cfg, RunConfig(run_name="resume_b", out_dir="runs/resume_b", stop_at=100, **COMMON))
    ckpt = Path("runs/resume_b/ckpt_00100.pt")
    print(f"run B, part 1: stopped after step {b1['last_step']}; checkpoint written ({ckpt.stat().st_size / 1e3:,.0f} KB: weights, optimizer memory, step, random states)")
    b2 = train(cfg, RunConfig(run_name="resume_b", out_dir="runs/resume_b", resume_from=str(ckpt), **COMMON))
    print(f"run B, part 2: resumed from the checkpoint, ran steps 101 to {b2['train'][-1]['step']}; final validation loss {b2['eval'][-1]['val_loss']:.6f}")

    a_loss = {r["step"]: r["loss"] for r in a["train"]}
    diffs = [abs(a_loss[r["step"]] - r["loss"]) for r in b2["train"]]
    print(f"\nsteps 101 to 200: {len(diffs)} training losses compared; largest difference {max(diffs):.2e}")
    same_final = abs(a["eval"][-1]["val_loss"] - b2["eval"][-1]["val_loss"]) < 1e-9
    print(f"final validation loss identical: {same_final}")

    state = torch.load(ckpt, weights_only=False)
    print("\nwhat the checkpoint holds:")
    print(f"  model        {len(state['model'])} tensors, {sum(t.numel() for t in state['model'].values()):,} numbers (the weights)")
    averages = state["opt"]["state"]
    print(f"  opt          AdamW's two running averages for {len(averages)} tensors, {2 * sum(v['exp_avg'].numel() for v in averages.values()):,} numbers (twice the size of the weights)")
    print(f"  step         {state['step']}   (the next step to run is step {state['step'] + 1})")
    print("  batcher_state, torch_rng   the random states, so the resumed run reads the same batches")
    results = {"final_a": a["eval"][-1]["val_loss"], "final_b": b2["eval"][-1]["val_loss"], "max_diff": max(diffs), "checkpoint_kb": ckpt.stat().st_size / 1e3}
    save_results("d06_checkpoint_resume", results)


if __name__ == "__main__":
    run_and_save("d06_checkpoint_resume", main)
