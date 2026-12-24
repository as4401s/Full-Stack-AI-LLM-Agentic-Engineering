"""schedule.py - the learning-rate plan: climb for a short warmup, then glide down along a cosine curve.

What it does
    cosine_lr(step, warmup, max_steps, peak, min_lr) returns the learning rate to use at one step.
        steps 0 .. warmup-1       a straight climb: peak x (step + 1) / warmup, so step warmup-1 reaches the peak
        steps warmup .. max_steps  a smooth glide from the peak down towards min_lr:
                                   min_lr + 0.5 x (peak - min_lr) x (1 + cos(pi x progress)), progress = (step - warmup) / (max_steps - warmup)
    min_lr defaults to one tenth of the peak, a common choice.

What it needs
    Only the Python standard library.

What to expect
    With warmup 500, 5,000 steps and peak 6e-4: step 249 gives 3.0e-4, step 499 gives 6.0e-4, step 500 gives 6.0e-4,
    step 2,750 gives 3.3e-4 (halfway down the glide) and the last steps approach 6.0e-5. The same numbers appear in worked_examples.py.
"""
import math


def cosine_lr(step, warmup, max_steps, peak, min_lr=None):
    """Learning rate at `step` (counting from 0): linear warmup, then cosine decay to min_lr (default peak / 10)."""
    if min_lr is None:
        min_lr = peak / 10
    if step < warmup:
        return peak * (step + 1) / warmup                              # climb in equal small steps
    if step >= max_steps:
        return min_lr                                                  # after the plan ends, stay at the floor
    progress = (step - warmup) / (max_steps - warmup)                  # 0 at the end of warmup, 1 at the last step of the plan
    return min_lr + 0.5 * (peak - min_lr) * (1 + math.cos(math.pi * progress))
