"""worked_examples.py - reproduces every small number calculated by hand in lesson 10.

What it does
    Recomputes, with NumPy only (no PyTorch, no training, no download), each calculation we do on a calculator in the video:
    the loss of a model that knows nothing (ln of the vocabulary size), the count of learned numbers and what weight tying saves,
    the effective batch size, the learning-rate plan at chosen steps, gradient clipping on a small vector, one AdamW step on two
    numbers, why gradient accumulation matches one big batch, the training compute 6 x parameters x tokens, the memory for a model
    and its optimizer (and its share when the work is split over GPUs), and the average of two workers' gradients.

What it needs
    Only NumPy.

What to expect
    Run:  python worked_examples.py
    Every line printed here is a number you can also get on a calculator. The saved output is in data/expected_output/worked_examples.txt.
"""
import math

import numpy as np


def loss_of_a_model_that_knows_nothing():
    """A model that gives every id the same chance has probability 1/V for the right id, so its loss is ln(V)."""
    print("1. THE FIRST LOSS: a model that knows nothing gives every id the chance 1/V, so the loss is ln(V)")
    for label, vocab in (("our lab tokenizer", 1025), ("GPT-2", 50257), ("Llama 3", 128256)):
        print(f"   {label:18s} V = {vocab:>7,}  ->  loss = ln({vocab}) = {math.log(vocab):.4f}")
    print()


def parameter_count_and_tying():
    """Count the learned numbers of the lab model and of a 50 million parameter model, with and without weight tying."""
    print("2. LEARNED NUMBERS (parameters) and WEIGHT TYING")
    print("   parts: input table V x d, position table T x d, per block 4 x d x d (attention) + 3 x d x h (feed-forward) + 2 x d (norms), final norm d")
    for label, (vocab, block, d, layers, hidden) in (("lab model (V 1,025, T 64, d 64, 4 blocks, h 176)", (1025, 64, 64, 4, 176)),
                                                       ("50M model (V 32,000, T 1,024, d 512, 10 blocks, h 1,408)", (32_000, 1024, 512, 10, 1408))):
        table = vocab * d
        rest = block * d + layers * (4 * d * d + 3 * d * hidden + 2 * d) + d
        tied, untied = table + rest, 2 * table + rest
        print(f"   {label}")
        print(f"      input table {vocab:,} x {d} = {table:,}   everything else = {rest:,}")
        print(f"      tied (one table): {tied:,}   untied (two tables): {untied:,}   tying saves {table:,} = {table / untied:.1%} of the untied model")
    print()


def effective_batch():
    """Small batch x accumulation steps x window length = ids for every optimizer step."""
    print("3. EFFECTIVE BATCH SIZE")
    micro, accum, window = 16, 8, 1024
    ids = micro * accum * window
    print(f"   {micro} windows x {accum} accumulation steps x {window:,} ids = {ids:,} ids per optimizer step")
    print(f"   to read 1,000,000,000 ids at {ids:,} per step: 1,000,000,000 / {ids:,} = {1e9 / ids:,.1f} -> {math.ceil(1e9 / ids):,} steps")
    print(f"   our lab: 8 windows x 2 accumulation steps x 64 ids = {8 * 2 * 64:,} ids per optimizer step")
    print()


def cosine_lr(step, warmup, max_steps, peak, floor):
    """The plan of lesson 10: straight climb for `warmup` steps, then a cosine glide from the peak to the floor."""
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / (max_steps - warmup)
    return floor + 0.5 * (peak - floor) * (1 + math.cos(math.pi * progress))


def learning_rate_plan():
    """The learning rate at chosen steps for peak 6e-4, warmup 500, 5,000 steps and floor 6e-5."""
    print("4. LEARNING-RATE PLAN: peak 6e-4, warmup 500 steps, 5,000 steps in all, floor 6e-5 (one tenth of the peak)")
    print("   climb:  lr = peak x (step + 1) / warmup          glide: lr = floor + 0.5 x (peak - floor) x (1 + cos(pi x progress))")
    for step in (0, 249, 499, 500, 1625, 2750, 3875, 4999):
        lr = cosine_lr(step, 500, 5000, 6e-4, 6e-5)
        where = "warmup" if step < 500 else f"progress {(step - 500) / 4500:.3f}"
        print(f"   step {step:5d}  ({where:15s})  lr = {lr:.3e}")
    print()


def clipping():
    """Clip a gradient vector so its length (norm) is at most 1: shrink the whole vector by the same factor."""
    print("5. GRADIENT CLIPPING (largest allowed norm 1.0)")
    for g in (np.array([3.0, 4.0]), np.array([0.3, 0.4])):
        norm = np.linalg.norm(g)
        factor = min(1.0, 1.0 / norm)
        print(f"   gradient {g.tolist()}  norm = sqrt({g[0]:g}^2 + {g[1]:g}^2) = {norm:.1f}  factor = min(1, 1.0 / {norm:.1f}) = {factor:.1f}  ->  {np.round(g * factor, 3).tolist()}")
    print()


def one_adamw_step():
    """One AdamW step on two numbers: the size of the step is about the learning rate, whatever the size of the gradient."""
    print("6. ONE ADAMW STEP (learning rate 0.1, beta1 0.9, beta2 0.95, weight decay 0.1, first step)")
    w = np.array([1.0, 2.0])
    g = np.array([0.5, -2.0])
    lr, b1, b2, eps, wd = 0.1, 0.9, 0.95, 1e-8, 0.1
    m = (1 - b1) * g                       # average gradient (memory starts at zero)
    v = (1 - b2) * g ** 2                  # average squared gradient
    m_hat = m / (1 - b1)                   # correct the start-up bias: the memory began at zero
    v_hat = v / (1 - b2)
    update = m_hat / (np.sqrt(v_hat) + eps)
    new_w = w * (1 - lr * wd) - lr * update  # decay the number a little, then move it by lr x update
    print(f"   numbers {w.tolist()}, gradients {g.tolist()}")
    print(f"   m = (1 - 0.9) x g = {np.round(m, 4).tolist()}    v = (1 - 0.95) x g^2 = {np.round(v, 4).tolist()}")
    print(f"   corrected m = m / (1 - 0.9) = {m_hat.tolist()}    corrected v = v / (1 - 0.95) = {v_hat.tolist()}")
    print(f"   update = m / (sqrt(v) + eps) = {np.round(update, 3).tolist()}   (both are +1 or -1: a gradient 4 times bigger moves the number just as far)")
    print(f"   new number = w x (1 - lr x wd) - lr x update = {np.round(new_w, 3).tolist()}")
    print()


def accumulation_matches_one_big_batch():
    """Four small batches of 2 examples, each loss divided by 4, give exactly the gradient of one batch of 8."""
    print("7. GRADIENT ACCUMULATION: 4 small batches of 2 examples = 1 batch of 8")
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    y = np.array([2.0, 3.0, 7.0, 7.0, 11.0, 11.0, 15.0, 17.0])
    w = 0.5

    def gradient(xs, ys):
        """Gradient of the mean squared error mean((w x - y)^2) with respect to w."""
        return float(np.mean(2 * (w * xs - ys) * xs))

    big = gradient(x, y)
    pieces = [gradient(x[i:i + 2], y[i:i + 2]) / 4 for i in range(0, 8, 2)]   # every small batch is divided by 4 (accum_steps)
    print(f"   one batch of 8: gradient = {big:.4f}")
    print(f"   four batches of 2, each divided by 4: {[round(p, 4) for p in pieces]}  sum = {sum(pieces):.4f}")
    print(f"   same gradient: {math.isclose(big, sum(pieces))}   (we divide each small loss by 4 so the sum is an average, not 4 times too big)")
    print()


def compute_budget():
    """Training compute: about 6 x parameters x tokens floating-point operations."""
    print("8. COMPUTE BUDGET: training FLOPs = 6 x parameters x tokens  (2 for the forward pass, 4 for the backward pass)")
    params, tokens, speed = 50e6, 1e9, 100e12
    flops = 6 * params * tokens
    seconds = flops / speed
    print(f"   6 x {params:.0e} x {tokens:.0e} = {flops:.0e} FLOPs")
    print(f"   at an effective {speed / 1e12:.0f} TFLOP/s: {flops:.0e} / {speed:.0e} = {seconds:,.0f} s = {seconds / 60:.0f} minutes")
    lab_params, lab_ids = 270_976, 5000 * 1024
    lab_flops = 6 * lab_params * lab_ids
    print(f"   our lab: 6 x {lab_params:,} x {lab_ids:,} = {lab_flops:.2e} FLOPs")
    print()


def memory_and_sharding():
    """Bytes per parameter during training with Adam: 16, and what each GPU holds when the state is split."""
    print("9. MEMORY FOR TRAINING: weights 2 + gradients 2 + float32 master copy 4 + Adam m 4 + Adam v 4 = 16 bytes per parameter")
    for label, params, gpus in (("50 million parameters", 50e6, 1), ("7 billion parameters", 7e9, 1), ("7 billion parameters over 8 GPUs", 7e9, 8)):
        total = params * 16
        print(f"   {label:34s} {total / 1e9:8.1f} GB in all, {total / gpus / 1e9:7.1f} GB on each GPU")
    print()


def two_workers():
    """DDP: every worker computes a gradient on its own batch, then all workers average them."""
    print("10. DATA PARALLEL (DDP): two workers, two different batches, one averaged gradient")
    g1, g2 = np.array([0.2, -0.4]), np.array([0.6, 0.0])
    mean = (g1 + g2) / 2
    print(f"   worker 1 gradient {g1.tolist()}, worker 2 gradient {g2.tolist()} -> average {np.round(mean, 2).tolist()} (every worker applies this same average)")
    print(f"   effective batch = 16 windows x 8 accumulation steps x 2 workers x 1,024 ids = {16 * 8 * 2 * 1024:,} ids per optimizer step")
    print()


def lab_data_budget():
    """How far the lab data is from the 20-ids-per-parameter rule of lesson 9."""
    print("11. THE LAB DATA AGAINST THE 20-IDS-PER-PARAMETER RULE")
    params, train_ids = 270_976, 6_677
    print(f"   ids per parameter we have: {train_ids:,} / {params:,} = {train_ids / params:.3f}")
    print(f"   ids the rule asks for: 20 x {params:,} = {20 * params:,}  ({20 * params / train_ids:,.0f} times more than we have)")
    print()


def main():
    loss_of_a_model_that_knows_nothing()
    parameter_count_and_tying()
    effective_batch()
    learning_rate_plan()
    clipping()
    one_adamw_step()
    accumulation_matches_one_big_batch()
    compute_budget()
    memory_and_sharding()
    two_workers()
    lab_data_budget()


if __name__ == "__main__":
    main()
