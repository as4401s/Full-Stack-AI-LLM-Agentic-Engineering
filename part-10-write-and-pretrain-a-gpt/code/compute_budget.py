"""compute_budget.py - the training-compute calculator (reused in later parts of the course).

What it does
    Works out how many floating-point operations (FLOPs) a training run needs and how long it takes at the speed you give:
        FLOPs = 6 x parameters x tokens          (the tokens default to 20 x parameters, the rule of lesson 9)
        time  = FLOPs / (speed in operations per second)
    It also lists the memory for the model and its optimizer at 16 bytes per parameter.

What it needs
    Only the Python standard library.

What to expect
    uv run python compute_budget.py --params 50e6
        6 x 50,000,000 x 1,000,000,000 = 3.0e+17 FLOPs; at 100 TFLOP/s: 50.0 minutes; memory for weights and optimizer: 0.8 GB
    Try --params 7e9 --tokens 2e12 --tflops 400 for a 7 billion parameter run on one fast GPU (it needs many GPUs in practice).
"""
import argparse

from gpt_lab.compute import format_duration, seconds_needed, train_flops


def main(argv=None):
    """Read the options and print the budget."""
    parser = argparse.ArgumentParser(description="Training compute: 6 x parameters x tokens.")
    parser.add_argument("--params", type=float, default=50e6, help="learned numbers in the model (default 50 million)")
    parser.add_argument("--tokens", type=float, default=None, help="training tokens (default 20 x parameters)")
    parser.add_argument("--tflops", type=float, default=100.0, help="effective speed in TFLOP/s (default 100)")
    parser.add_argument("--gpus", type=int, default=1, help="how many GPUs share the work (default 1)")
    args = parser.parse_args(argv)
    tokens = args.tokens if args.tokens is not None else 20 * args.params
    flops = train_flops(args.params, tokens)
    seconds = seconds_needed(flops, args.tflops * 1e12 * args.gpus)
    print(f"parameters {args.params:,.0f}, tokens {tokens:,.0f}")
    print(f"training FLOPs = 6 x {args.params:,.0f} x {tokens:,.0f} = {flops:.1e}")
    print(f"at an effective {args.tflops:g} TFLOP/s on {args.gpus} GPU(s): {format_duration(seconds)}  (GPU-hours: {seconds * args.gpus / 3600:,.1f})")
    print(f"memory for weights and optimizer at 16 bytes per parameter: {args.params * 16 / 1e9:,.1f} GB in all")


if __name__ == "__main__":
    main()
