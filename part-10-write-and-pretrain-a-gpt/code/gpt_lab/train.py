"""train.py - the training loop: warmup plus cosine learning rate, gradient accumulation, clipping, optional bf16, checkpoints and resume.

What it does
    train(model_cfg, run_cfg) runs the loop of the video:
        for step in range(max_steps):
            set the learning rate from the plan (schedule.cosine_lr)
            for micro in range(accum_steps):           # several small batches add up to one big (effective) batch
                loss = cross_entropy(model(x), y) / accum_steps
                loss.backward()                         # gradients of the micro-batches add up
            clip_grad_norm_(model.parameters(), clip)   # cap the size of the whole gradient
            optimizer.step(); optimizer.zero_grad(set_to_none=True)
    Every eval_every steps it measures the loss on the training windows and on the held-back validation windows. At the checkpoint
    steps it also writes a sample of text from the model and saves a checkpoint (weights, optimizer, step and random states), so a
    run can stop and resume exactly where it was.

What it needs
    PyTorch and NumPy. MLflow only when run_cfg.mlflow is True.

What to expect
    At step 0 the loss is close to ln(1025) = 6.93. On the lesson 9 shards the training loss then falls towards zero while the
    validation loss falls first and later rises: the model has only 6,677 ids to learn from, so it starts to memorize them.
"""
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F

from .data import Batcher, load_streams
from .model import GPT
from .schedule import cosine_lr
from .tracking import RunLogger

PART_ROOT = Path(__file__).resolve().parents[2]
SHARD_DIR = PART_ROOT / "data" / "shards"
TOKENIZER_PATH = PART_ROOT / "data" / "pretraining_bpe_1024.json"
PROMPTS = {"web": "The ", "clinical": "Patient "}               # two starting texts for the samples


@dataclass
class RunConfig:
    """Everything that decides how one training run goes."""
    run_name: str = "run"
    seed: int = 1337                  # fixes the starting numbers of the model and the order of the batches
    max_steps: int = 5000             # how many optimizer steps the plan lasts
    warmup: int = 100                 # steps of the straight climb in learning rate
    peak_lr: float = 3e-3             # the top of the learning-rate plan
    min_lr_ratio: float = 0.1         # the floor of the plan, as a share of the peak
    weight_decay: float = 0.1         # how strongly big tables and matrices are pulled towards zero
    betas: tuple = (0.9, 0.95)        # AdamW memory of the average gradient and of the average squared gradient
    clip: float = 1.0                 # largest allowed gradient norm (0 switches clipping off; the norm is still measured)
    micro_batch: int = 8              # windows in one small batch
    accum_steps: int = 2              # small batches added up before every optimizer step
    bf16: bool = False                # True: run the forward pass in bfloat16 (the weights stay in float32)
    eval_every: int = 100             # evaluate every this many steps
    ckpt_every: int = 500             # checkpoint and sample every this many steps
    out_dir: str = ""                 # folder for logs, samples and checkpoints ("" = keep nothing on disk)
    save_ckpts: bool = True           # write checkpoint files into out_dir
    resume_from: str = ""             # path of a checkpoint to continue from
    stop_at: int = 0                  # stop after this step even if the plan is longer (0 = run the whole plan)
    spike_step: int = -1              # on purpose: from this step on, the targets of every small batch are random numbers (a fake run of bad data)
    spike_length: int = 1             # how many steps the bad data lasts
    mlflow: bool = False              # also log to MLflow
    quiet: bool = False               # print less


def effective_batch_ids(run_cfg, block_size):
    """Ids used for every optimizer step: small batch x accumulation steps x window length."""
    return run_cfg.micro_batch * run_cfg.accum_steps * block_size


@torch.no_grad()
def evaluate(model, batcher, device_type, bf16):
    """Average loss on the fixed training windows and the fixed validation windows (mean over ids), plus the validation loss of each source."""
    model.eval()
    out = {}
    for split in ("train", "val"):
        total, count, per_source = 0.0, 0, {}
        for name, (x, y) in batcher.fixed_windows(split).items():
            src_total, src_count = 0.0, 0
            for i in range(0, len(x), 32):                          # chunks of 32 windows keep memory small
                with torch.autocast(device_type, dtype=torch.bfloat16, enabled=bf16):
                    logits = model(x[i:i + 32])
                src_total += F.cross_entropy(logits.float().view(-1, logits.size(-1)), y[i:i + 32].reshape(-1), reduction="sum").item()
                src_count += y[i:i + 32].numel()
            per_source[name] = src_total / src_count
            total, count = total + src_total, count + src_count
        out[split] = total / count
        if split == "val":
            out["val_web"], out["val_clinical"] = per_source["web"], per_source["clinical"]
    model.train()
    return {"train_loss": out["train"], "val_loss": out["val"], "val_web": out["val_web"], "val_clinical": out["val_clinical"]}


def sample_text(model, tokenizer, prompt, seed=7, n_new=60, temperature=0.8, top_k=40):
    """Write n_new ids after the prompt with a fixed random generator and turn them back into text."""
    ids = torch.tensor([tokenizer.encode(prompt, allow_special=False)])
    gen = torch.Generator().manual_seed(seed)
    out = model.generate(ids, n_new, temperature=temperature, top_k=top_k, generator=gen)
    return tokenizer.decode(out[0].tolist())


def save_checkpoint(path, model, opt, step, batcher, model_cfg, run_cfg):
    """Write everything needed to continue later: weights, optimizer memory, the step, and the random states."""
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "batcher_state": batcher.state(),
                "torch_rng": torch.get_rng_state(), "model_cfg": asdict(model_cfg), "run_cfg": asdict(run_cfg)}, path)


def train(model_cfg, run_cfg, tokenizer=None, shard_dir=SHARD_DIR):
    """Run one training run. Returns {'train': [...], 'eval': [...], 'samples': {step: {source: text}}, 'params': n, ...}."""
    torch.manual_seed(run_cfg.seed)                                # same seed -> same starting numbers
    device = "cuda" if torch.cuda.is_available() else "cpu"
    batcher = Batcher(load_streams(shard_dir), model_cfg.block_size, run_cfg.micro_batch, seed=run_cfg.seed)
    model = GPT(model_cfg).to(device)
    opt = model.configure_optimizer(run_cfg.peak_lr, run_cfg.weight_decay, run_cfg.betas)
    min_lr = run_cfg.peak_lr * run_cfg.min_lr_ratio
    start_step = 0
    if run_cfg.resume_from:                                        # continue from a checkpoint
        ckpt = torch.load(run_cfg.resume_from, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        batcher.set_state(ckpt["batcher_state"])
        torch.set_rng_state(ckpt["torch_rng"])
        start_step = ckpt["step"]
    out_dir = Path(run_cfg.out_dir) if run_cfg.out_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        if not run_cfg.resume_from and (out_dir / "samples.txt").exists():
            (out_dir / "samples.txt").unlink()                     # a fresh run starts a fresh samples file
    logger = RunLogger(out_dir, run_cfg.run_name, {**asdict(model_cfg), **asdict(run_cfg), "params": model.count_params()},
                       use_mlflow=run_cfg.mlflow, append=bool(run_cfg.resume_from))
    spike_gen = torch.Generator().manual_seed(run_cfg.seed + 999)  # random numbers for the fake bad batch only
    last_step = min(run_cfg.max_steps, run_cfg.stop_at) if run_cfg.stop_at else run_cfg.max_steps
    checkpoint_steps = {0, run_cfg.max_steps} | set(range(0, run_cfg.max_steps + 1, run_cfg.ckpt_every))
    history = {"train": [], "eval": [], "samples": {}, "params": model.count_params(), "train_ids": batcher.train_tokens(),
               "val_ids": batcher.val_tokens(), "ids_per_step": effective_batch_ids(run_cfg, model_cfg.block_size)}
    ids_per_step = history["ids_per_step"]
    say = (lambda *a: None) if run_cfg.quiet else (lambda *a: print(*a, flush=True))
    started = time.perf_counter()

    def checkpoint_work(step):
        """Evaluate, write a sample and save a checkpoint at this step (called with `step` optimizer steps done)."""
        row = {"step": step, **evaluate(model, batcher, device, run_cfg.bf16)}
        history["eval"].append(row)
        logger.log_eval(row)
        if step in checkpoint_steps:
            history["samples"][step] = {name: sample_text(model, tokenizer, prompt) for name, prompt in PROMPTS.items()} if tokenizer else {}
            if out_dir and tokenizer:                              # keep the samples in a text file, one block per checkpoint
                with open(out_dir / "samples.txt", "a", encoding="utf-8") as f:
                    f.write(f"=== step {step}  (validation loss {row['val_loss']:.4f}) ===\n")
                    for name, text in history["samples"][step].items():
                        f.write(f"--- prompt for {name} text ---\n{text}\n")
            if out_dir and run_cfg.save_ckpts:
                save_checkpoint(out_dir / f"ckpt_{step:05d}.pt", model, opt, step, batcher, model_cfg, run_cfg)
        return row

    if start_step == 0:
        row = checkpoint_work(0)                                   # look at the model before any learning
        say(f"step {0:5d}  lr {0:.2e}  train {row['train_loss']:.4f}  val {row['val_loss']:.4f}   (ln vocab = {math.log(model_cfg.vocab_size):.4f})")
    model.train()
    for step in range(start_step, last_step):
        lr = cosine_lr(step, run_cfg.warmup, run_cfg.max_steps, run_cfg.peak_lr, min_lr)
        for group in opt.param_groups:
            group["lr"] = lr                                        # the plan sets the learning rate for this step
        step_loss = 0.0
        for micro in range(run_cfg.accum_steps):                    # several small batches add up to one big batch
            x, y = batcher.get_batch()
            if run_cfg.spike_step <= step < run_cfg.spike_step + run_cfg.spike_length:
                y = torch.randint(0, model_cfg.vocab_size, y.shape, generator=spike_gen)   # fake bad data: random targets
            x, y = x.to(device), y.to(device)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=run_cfg.bf16):
                logits = model(x)
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1)) / run_cfg.accum_steps   # average over micro-batches
            loss.backward()                                         # gradients add up inside .grad
            step_loss += loss.item()
        max_norm = run_cfg.clip if run_cfg.clip > 0 else float("inf")
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm).item()   # returns the norm from before clipping
        opt.step()
        opt.zero_grad(set_to_none=True)
        row = {"step": step + 1, "lr": lr, "loss": step_loss, "grad_norm": grad_norm, "ids_seen": (step + 1) * ids_per_step,
               "seconds": time.perf_counter() - started}
        history["train"].append(row)
        logger.log_train(row)
        done = step + 1
        if done % run_cfg.eval_every == 0 or done in checkpoint_steps or done == last_step:
            ev = checkpoint_work(done)
            say(f"step {done:5d}  lr {lr:.2e}  train {ev['train_loss']:.4f}  val {ev['val_loss']:.4f}  grad norm {grad_norm:6.3f}  "
                f"{done * ids_per_step / (time.perf_counter() - started):7.0f} ids/s")
    logger.close()
    history["seconds"] = time.perf_counter() - started
    history["last_step"] = last_step
    history["model"] = model
    return history
