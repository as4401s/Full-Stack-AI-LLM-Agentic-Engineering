"""train_ddp.py - the same training loop on two workers with DistributedDataParallel (DDP).

What it does
    Starts one process per worker (torchrun does that). Every worker holds a full copy of the model, starting from the same numbers, and
    reads its own batches (a different random seed per worker). After the backward pass the workers average their gradients (all-reduce),
    so every worker takes the same step and the copies stay identical. With gradient accumulation, the gradient average is only done on the
    last small batch of a step (model.no_sync() skips it for the others). Workers talk through the "gloo" backend, which runs on a CPU; on
    GPUs the same code uses "nccl".

What it needs
    PyTorch and the shards. Start it with torchrun (the demo d08_ddp.py does this for you):
        uv run torchrun --nproc_per_node=2 train_ddp.py --steps 300

What to expect
    Rank 0 prints the loss now and then and, at the end, one checksum of the weights from every worker: the checksums are equal. The
    effective batch is 2 workers x 8 windows x 2 accumulation steps x 64 ids = 2,048 ids per step. On a CPU the two workers share the same
    cores, so there is no speed-up: the run shows how DDP works, not how fast it is.
"""
import argparse
import contextlib
import hashlib
import json
import os

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from gpt_lab.config import PRESETS
from gpt_lab.data import Batcher, load_streams
from gpt_lab.model import GPT
from gpt_lab.schedule import cosine_lr
from gpt_lab.train import SHARD_DIR, evaluate


def say(text):
    """Print one whole line with a single write, so lines from the two workers never get mixed up on a shared screen or pipe."""
    os.write(1, (text + "\n").encode("utf-8"))


def weights_checksum(model):
    """A short fingerprint of all weights: equal fingerprints mean equal weights."""
    h = hashlib.sha256()
    for p in model.parameters():
        h.update(p.detach().numpy().tobytes())
    return h.hexdigest()[:16]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--peak-lr", type=float, default=3e-3)
    parser.add_argument("--accum-steps", type=int, default=2)
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    dist.init_process_group(backend="gloo")                          # torchrun sets the address, rank and world size
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.set_num_threads(max(1, (os.cpu_count() or 2) // world))    # share the cores between the workers
    torch.manual_seed(1337)                                          # the same seed on every worker: identical starting numbers
    cfg = PRESETS["lab_tiny"]
    batcher = Batcher(load_streams(SHARD_DIR), cfg.block_size, micro_batch=8, seed=1337 + rank)   # a different seed: different batches
    model = DDP(GPT(cfg))                                            # DDP averages the gradients across workers during backward
    opt = model.module.configure_optimizer(args.peak_lr)
    first_batch = Batcher(load_streams(SHARD_DIR), cfg.block_size, 8, seed=1337 + rank).get_batch()[0]   # the first batch this worker will read
    start_checks = weights_checksum(model.module)
    if rank == 0:
        say(f"{world} workers, effective batch {world} x 8 x {args.accum_steps} x {cfg.block_size} = {world * 8 * args.accum_steps * cfg.block_size:,} ids per step")
    say(f"rank {rank}: first batch fingerprint {hashlib.sha256(first_batch.numpy().tobytes()).hexdigest()[:8]}, weights at the start {start_checks}")
    dist.barrier()
    log = []
    for step in range(args.steps):
        lr = cosine_lr(step, 30, args.steps, args.peak_lr)
        for g in opt.param_groups:
            g["lr"] = lr
        total = 0.0
        for micro in range(args.accum_steps):
            x, y = batcher.get_batch()
            last = micro == args.accum_steps - 1
            with contextlib.nullcontext() if last else model.no_sync():       # average the gradients only on the last small batch
                logits = model(x)
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1)) / args.accum_steps
                loss.backward()
            total += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if rank == 0 and ((step + 1) % 50 == 0 or step == 0):
            ev = evaluate(model.module, batcher, "cpu", False)
            log.append({"step": step + 1, "loss_rank0": total, "val_loss": ev["val_loss"]})
            say(f"step {step + 1:4d}  lr {lr:.2e}  rank 0 loss {total:.4f}  val loss {ev['val_loss']:.4f}")
    end_checks = weights_checksum(model.module)
    gathered = [None] * world
    dist.all_gather_object(gathered, end_checks)                     # every worker sends its fingerprint to all the others
    say(f"rank {rank}: weights at the end {end_checks}")
    if rank == 0:
        say(f"all workers hold the same weights: {len(set(gathered)) == 1}")
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump({"world": world, "checksums": gathered, "same": len(set(gathered)) == 1, "log": log}, f)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
