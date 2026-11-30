"""d06_batching.py - batching: reading the weights once serves many conversations (the bus and the taxis).

What it does
    Part 1 (model): a decode step reads the weights once plus the saved notes of every conversation in the batch, so
    step time = (weights + conversations x notes) / bandwidth. It prints tokens per second for the whole GPU, the wait between tokens
    for each user, and the relative cost per token for 1 to 37 conversations (37 = how many 8,192-token chats fit in 40 GB).
    Part 2 (measured): multiplies a batch of B vectors by one big weight matrix on your computer and times it. B vectors cost far less
    than B times the time of one vector, because the matrix is read once.

What it needs
    NumPy.

What to expect
    Part 1: about 59 tokens per second for 1 user and about 664 for 37 users; the wait between tokens grows from 17 ms to 56 ms; cost per
    token falls about 11 times. Part 2: time for 64 vectors is a small multiple of the time for 1 vector (the exact numbers depend on the computer).
"""
import time

import numpy as np

from gpu_calc import GIB, kv_cache_bytes
from inference_lab.report import save_results

BANDWIDTH = 1e12
WEIGHT_BYTES = 16e9
CHAT_BYTES = kv_cache_bytes(32, 8, 128, 8192)          # saved notes of one 8,192-token chat
FREE_BYTES = 40e9


def step_seconds(batch):
    """One decode step for `batch` conversations: read the weights once and each conversation's notes once."""
    return (WEIGHT_BYTES + batch * CHAT_BYTES) / BANDWIDTH


def model_table():
    """Throughput and wait between tokens for a growing batch."""
    base = 1 / step_seconds(1)
    rows = []
    print("conversations | step time | tokens per second (GPU) | wait between tokens (user) | cost per token (1 user = 1.00)")
    for b in (1, 2, 4, 8, 16, 32, int(FREE_BYTES // CHAT_BYTES)):
        t = step_seconds(b)
        rate = b / t
        rows.append(dict(batch=b, step_ms=1000 * t, tokens_per_second=rate, relative_cost=base / rate))
        print(f"{b:>13} | {1000 * t:>6.1f} ms | {rate:>23.1f} | {1000 * t:>23.1f} ms | {base / rate:>8.2f}")
    return rows


def measured_matmul():
    """Time B vectors times one big matrix. One matrix read serves all B vectors."""
    rng = np.random.default_rng(0)
    w = rng.standard_normal((4096, 4096), dtype=np.float32)      # 64 MB of "weights"
    rows = []
    print("vectors in the batch | milliseconds for the whole batch | milliseconds for each vector")
    for b in (1, 2, 4, 8, 16, 32, 64):
        x = rng.standard_normal((b, 4096), dtype=np.float32)
        best = min(_time(lambda: x @ w) for _ in range(7))
        rows.append(dict(batch=b, ms=1000 * best, ms_per_vector=1000 * best / b))
        print(f"{b:>20} | {1000 * best:>32.3f} | {1000 * best / b:>28.4f}")
    return rows


def _time(fn):
    start = time.perf_counter()
    fn()
    return time.perf_counter() - start


def main():
    print(f"teaching GPU: 1 TB/s; weights 16 GB; notes of one 8,192-token chat {CHAT_BYTES / GIB:.3f} GiB; free memory 40 GB")
    rows = model_table()
    print()
    print("measured on this computer (one 4096 x 4096 matrix):")
    measured = measured_matmul()
    save_results("d06_batching", dict(model=rows, measured=measured))


if __name__ == "__main__":
    main()
