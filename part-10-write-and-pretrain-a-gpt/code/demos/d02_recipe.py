"""Demo 2 - the recipe: learning-rate plan, effective batch, gradient accumulation, clipping, bf16 and the two AdamW groups.

What it does: prints the warmup-plus-cosine learning-rate plan (the one from the video and the one used in the lab) as numbers and as a
text chart; shows that four small batches added up give the same gradient as one big batch on the real model; clips a real gradient and
shows the norm before and after; runs the forward pass in bfloat16 and compares it with float32; lists the two AdamW groups.
What it needs: PyTorch.
What to expect: gradients that differ by less than 1e-6 between accumulation and one big batch; a gradient norm cut down to exactly 1.0;
a bfloat16 loss within a few thousandths of the float32 loss (scores differ in the third decimal), with the weights still in float32.
Run it: python -m demos.d02_recipe
"""
import time

import torch
import torch.nn.functional as F

from gpt_lab.config import PRESETS
from gpt_lab.data import Batcher, load_streams
from gpt_lab.model import GPT
from gpt_lab.report import ascii_curves, run_and_save, save_results
from gpt_lab.schedule import cosine_lr
from gpt_lab.train import SHARD_DIR


def loss_of(model, x, y, bf16=False):
    """Mean cross-entropy of the model on one batch, optionally with the forward pass in bfloat16."""
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
        logits = model(x)
    return F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1))


def main():
    results = {}
    print("1. THE LEARNING-RATE PLAN (warmup, then cosine glide to one tenth of the peak)")
    for label, peak, warmup, steps in (("video plan", 6e-4, 500, 5000), ("lab plan", 3e-3, 100, 5000)):
        marks = [0, warmup // 2, warmup - 1, warmup, (warmup + steps) // 2, steps - 1]
        print(f"   {label}: peak {peak:g}, warmup {warmup}, {steps} steps")
        print("     " + "   ".join(f"step {s}: {cosine_lr(s, warmup, steps, peak):.2e}" for s in marks))
    curve = [(s, cosine_lr(s, 500, 5000, 6e-4) * 1e4) for s in range(0, 5000, 50)]
    print("\n   the video plan as a chart (learning rate in units of 1e-4, against step):")
    for line in ascii_curves({"*": curve}, height=10, width=60, y_min=0):
        print("   " + line)
    results["plan_video"] = {str(s): cosine_lr(s, 500, 5000, 6e-4) for s in (0, 249, 499, 500, 2750, 4999)}

    cfg = PRESETS["lab_tiny"]
    torch.manual_seed(1337)
    model = GPT(cfg)
    batcher = Batcher(load_streams(SHARD_DIR), cfg.block_size, micro_batch=16, seed=3)
    x, y = batcher.get_batch()                                       # one batch of 16 windows

    print("\n2. GRADIENT ACCUMULATION: 2 small batches of 8 windows (each loss divided by 2) against 1 batch of 16 windows")
    model.zero_grad(set_to_none=True)
    loss_of(model, x, y).backward()
    big = torch.cat([p.grad.flatten() for p in model.parameters()]).clone()
    model.zero_grad(set_to_none=True)
    for part in (slice(0, 8), slice(8, 16)):
        (loss_of(model, x[part], y[part]) / 2).backward()            # gradients add up inside .grad
    small = torch.cat([p.grad.flatten() for p in model.parameters()]).clone()
    diff = (big - small).abs().max().item()
    print(f"   largest difference between the two gradients: {diff:.2e}  (rounding only)  same: {diff < 1e-6}")
    results["accumulation_max_diff"] = diff

    print("\n3. GRADIENT CLIPPING on the real gradient of that batch")
    norm_before = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.1).item()
    norm_after = torch.sqrt(sum((p.grad ** 2).sum() for p in model.parameters())).item()
    print(f"   norm before clipping {norm_before:.4f}; with a largest allowed norm of 0.1 the norm after is {norm_after:.4f}  (factor {0.1 / norm_before:.3f} on every number)")
    results["clip"] = {"before": norm_before, "after": norm_after}
    model.zero_grad(set_to_none=True)

    print("\n4. bf16: the forward pass in bfloat16, the weights in float32")
    with torch.no_grad():
        l32 = loss_of(model, x, y).item()
        t0 = time.perf_counter()
        for _ in range(5):
            loss_of(model, x, y)
        t32 = (time.perf_counter() - t0) / 5
        l16 = loss_of(model, x, y, bf16=True).item()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            scores16 = model(x).float()
        score_gap = (model(x) - scores16).abs().max().item()
        t0 = time.perf_counter()
        for _ in range(5):
            loss_of(model, x, y, bf16=True)
        t16 = (time.perf_counter() - t0) / 5
        with torch.autocast("cpu", dtype=torch.bfloat16):
            logits_dtype = model(x).dtype
    print(f"   weights dtype: {next(model.parameters()).dtype}   scores dtype inside autocast: {logits_dtype}")
    print(f"   loss float32 {l32:.4f}   loss bfloat16 {l16:.4f}   largest difference between the scores {score_gap:.4f}")
    print(f"   (bfloat16 keeps float32's range with fewer digits; one forward pass took {t32 * 1000:.1f} ms in float32 and {t16 * 1000:.1f} ms in bfloat16 on this CPU)")
    results["bf16"] = {"float32": l32, "bfloat16": l16, "score_gap": score_gap}

    print("\n5. THE TWO ADAMW GROUPS")
    opt = model.configure_optimizer(lr=3e-3, weight_decay=0.1)
    for group, label in zip(opt.param_groups, ("decayed (tables and matrices)", "not decayed (norm weights)")):
        print(f"   {label:32s} {len(group['params']):2d} tensors, {sum(p.numel() for p in group['params']):>8,} numbers, weight decay {group['weight_decay']}")
    results["groups"] = [sum(p.numel() for p in g["params"]) for g in opt.param_groups]
    save_results("d02_recipe", results)


if __name__ == "__main__":
    run_and_save("d02_recipe", main)
