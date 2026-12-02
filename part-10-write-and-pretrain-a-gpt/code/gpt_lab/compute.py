"""compute.py - the compute budget of a training run: how many operations, how long, and how fast this computer really is.

What it does
    * train_flops(params, ids) is the rule of thumb: about 6 x parameters x ids floating-point operations in all
      (2 per parameter for the forward pass and 4 for the backward pass, for every id).
    * seconds_needed(flops, flops_per_second) turns the operations into time at a given speed.
    * format_duration(seconds) writes a time in the biggest sensible unit (seconds, minutes, hours, days or years).
    * measure_speed(cfg, micro_batch, steps) times real forward-plus-backward steps of a model on this computer and reports ids per
      second and the speed in operations per second that this implies (the "effective speed" of the budget sums).

What it needs
    PyTorch for measure_speed; the other functions need only the Python standard library.

What to expect
    train_flops(50e6, 1e9) is 3e17. At an effective 100 TFLOP/s that is 3,000 s, which is 50 minutes. A laptop CPU runs the same lab
    model at a few hundred GFLOP/s at best, so the budget for the 50 million parameter model is days, not minutes.
"""
import time


def train_flops(params, ids):
    """Training operations in all: 6 x parameters x ids (2 for the forward pass, 4 for the backward pass)."""
    return 6.0 * params * ids


def seconds_needed(flops, flops_per_second):
    """Time in seconds to do `flops` operations at a given speed."""
    return flops / flops_per_second


def format_duration(seconds):
    """A time written in the biggest unit that keeps the number at 1 or more."""
    for unit, size in (("years", 365.25 * 86400), ("days", 86400), ("hours", 3600), ("minutes", 60)):
        if seconds >= size:
            return f"{seconds / size:,.1f} {unit}"
    return f"{seconds:,.1f} seconds"


def measure_speed(cfg, micro_batch=4, steps=3, warmup_steps=1):
    """Time forward+backward steps of a freshly built GPT on this computer.

    Returns {'params', 'ids_per_step', 'seconds_per_step', 'ids_per_second', 'flops_per_second'} where the speed in operations per
    second is the 6 x parameters x ids rule divided by the measured time.
    """
    import torch
    import torch.nn.functional as F
    from .model import GPT

    torch.manual_seed(0)
    model = GPT(cfg)
    ids = torch.randint(0, cfg.vocab_size, (micro_batch, cfg.block_size))
    targets = torch.randint(0, cfg.vocab_size, (micro_batch, cfg.block_size))

    def one_step():
        """One forward pass, one loss, one backward pass."""
        logits = model(ids)
        F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1)).backward()
        model.zero_grad(set_to_none=True)

    for _ in range(warmup_steps):
        one_step()                                                  # the first step is slower (memory set-up), so it does not count
    start = time.perf_counter()
    for _ in range(steps):
        one_step()
    per_step = (time.perf_counter() - start) / steps
    n_ids = micro_batch * cfg.block_size
    params = model.count_params()
    return {"params": params, "ids_per_step": n_ids, "seconds_per_step": per_step, "ids_per_second": n_ids / per_step,
            "flops_per_second": train_flops(params, n_ids) / per_step}
