"""Demo 7 - the compute budget: 6 x parameters x tokens, and how fast this computer really is.

What it does: applies the rule "training FLOPs = 6 x parameters x tokens" to the 50 million parameter model (and to the lab model), times
real training steps of the lab model and of the 30 and 50 million parameter sizes on this computer, and works out how long the 50 million
parameter run (1 billion tokens) would take at the speed it measured and at an effective 100 TFLOP/s.
What it needs: PyTorch. A few seconds on a laptop CPU (the two big models are built and timed for a few steps, not trained).
What to expect: 3e17 FLOPs for the 50 million parameter run, 50 minutes at 100 TFLOP/s; at the speed measured on a 4-core CPU the same run takes
about eleven days. The lines with seconds and speeds depend on your computer; the FLOP counts are the same everywhere.
Run it: python -m demos.d07_compute_budget
"""
from gpt_lab.compute import format_duration, measure_speed, seconds_needed, train_flops
from gpt_lab.config import PRESETS
from gpt_lab.report import run_and_save, save_results


def main():
    print("1. THE RULE: training FLOPs = 6 x parameters x tokens (2 for the forward pass, 4 for the backward pass)")
    budgets = {}
    for label, params, tokens in (("lab model, 5,000 steps of 1,024 ids", 270_976, 5000 * 1024), ("50 million parameters, 20 tokens each", 50e6, 1e9),
                                  ("7 billion parameters, 2 trillion tokens", 7e9, 2e12)):
        flops = train_flops(params, tokens)
        budgets[label] = {"params": params, "tokens": tokens, "flops": flops, "minutes_at_100_tflops": seconds_needed(flops, 100e12) / 60}
        print(f"   {label:42s} 6 x {params:,.0f} x {tokens:,.0f} = {flops:.2e} FLOPs -> {format_duration(seconds_needed(flops, 100e12))} at 100 TFLOP/s")

    print("\n2. HOW FAST IS THIS COMPUTER? (a few real forward-plus-backward steps)")
    speeds = {}
    for name, micro_batch, steps in (("lab_tiny", 8, 5), ("small_30m", 1, 2), ("mid_50m", 1, 2)):
        cfg = PRESETS[name]
        m = measure_speed(cfg, micro_batch=micro_batch, steps=steps)
        speeds[name] = m
        print(f"   {name:10s} {m['params']:>11,} numbers, {m['ids_per_step']:>5,} ids per step: {m['seconds_per_step']:7.3f} s per step, "
              f"{m['ids_per_second']:9,.0f} ids/s, {m['flops_per_second'] / 1e9:6.1f} GFLOP/s")

    print("\n3. THE 50 MILLION PARAMETER RUN (1 billion tokens) AT DIFFERENT SPEEDS")
    flops = train_flops(50e6, 1e9)
    measured = speeds["mid_50m"]["flops_per_second"]
    for label, speed in (("this computer (measured above)", measured), ("one GPU at an effective 100 TFLOP/s", 100e12), ("8 such GPUs", 800e12)):
        print(f"   {label:38s} {speed / 1e12:9.3f} TFLOP/s -> {format_duration(seconds_needed(flops, speed))}")
    print(f"   this computer is {100e12 / measured:,.0f} times slower than the effective 100 TFLOP/s")
    save_results("d07_compute_budget", {"budgets": budgets, "speeds": speeds})


if __name__ == "__main__":
    run_and_save("d07_compute_budget", main)
