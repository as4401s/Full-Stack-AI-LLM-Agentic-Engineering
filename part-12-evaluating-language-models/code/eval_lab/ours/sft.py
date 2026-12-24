"""sft.py - pretrain the small base model, fine-tune it on chat examples, and write answers.

What it does
    pretrain_base       trains the lesson 10 model (270,976 learned numbers) on the lesson 9 token shards with the lesson 10 recipe, but
                        stops early (300 steps, near the best validation loss) so the model has read its text without memorizing it.
    chat_loss           the supervised fine-tuning loss: next-id cross-entropy on the answer ids only (mode "assistant") or on every id
                        (mode "all"). The mask from template.py decides which ids count.
    sft_train           the fine-tuning loop: batches of conversations, AdamW, warmup plus cosine learning rate, gradient clipping.
    sample_answers      writes answers to one prompt, one id at a time, until the end marker (greedy, or sampled with a temperature).
    answer_text         turns the ids of an answer back into text and says whether the model ended it with the end marker.

What it needs
    PyTorch and NumPy.

What to expect
    pretrain_base reaches a validation loss near 3.2 in a few seconds on a CPU. sft_train on the CareDesk examples takes under a minute.
"""
import random

import torch
import torch.nn.functional as F

from .config import PRESETS
from .data import Batcher, load_streams
from .model import GPT
from ..paths import SHARD_DIR                                    # the shard folder of this lesson
from .schedule import cosine_lr
from .template import END_ID, encode_chat, encode_prompt, make_batch


def _set_lr(opt, lr):
    """Put one learning rate into every group of the optimizer."""
    for group in opt.param_groups:
        group["lr"] = lr


@torch.no_grad()
def validation_loss(model, batcher):
    """Average next-id loss on the held-back validation windows of the shards."""
    model.eval()
    total, count = 0.0, 0
    for x, y in batcher.fixed_windows("val").values():
        logits = model(x)
        total += F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum").item()
        count += y.numel()
    model.train()
    return total / count


def pretrain_base(steps=300, seed=1337, peak_lr=3e-3, warmup=50, micro_batch=8, accum=2, log_every=50):
    """Train the lesson 10 model from random numbers. Returns (model, [(step, validation loss), ...]) with the loss at step 0 first."""
    torch.manual_seed(seed)
    cfg = PRESETS["lab_tiny"]
    batcher = Batcher(load_streams(SHARD_DIR), cfg.block_size, micro_batch, seed=seed)
    model = GPT(cfg)
    opt = model.configure_optimizer(peak_lr, 0.1, (0.9, 0.95))
    curve = [(0, validation_loss(model, batcher))]
    for step in range(steps):
        _set_lr(opt, cosine_lr(step, warmup, steps, peak_lr))
        for _ in range(accum):                                          # several small batches add up to one optimizer step
            x, y = batcher.get_batch()
            loss = F.cross_entropy(model(x).view(-1, cfg.vocab_size), y.view(-1)) / accum
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if (step + 1) % log_every == 0:
            curve.append((step + 1, validation_loss(model, batcher)))
    return model, curve


def chat_loss(model, ids, mask, mode="assistant"):
    """Next-id loss on a padded batch. The model reads ids[:, :-1] and must write ids[:, 1:].

    mode "assistant": only the ids marked 1 in the mask count (the answer and the end marker), averaged over those ids.
    mode "all":       every real id counts (the question too), which is what plain pretraining does.
    """
    logits = model(ids[:, :-1])
    targets = ids[:, 1:]
    per_id = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="none").view(targets.shape)
    weight = mask[:, 1:] if mode == "assistant" else (mask[:, 1:] + (1 - mask[:, 1:]) * (ids[:, 1:] != 1024).float())  # 'all': real ids only
    return (per_id * weight).sum() / weight.sum()


def sft_train(model, tok, examples, steps=300, batch=16, peak_lr=1e-3, warmup=20, seed=0, mode="assistant", log_every=25, weight_decay=0.01):
    """Fine-tune on (question, answer) pairs. Returns [(step, loss), ...] with the average loss of every log_every steps."""
    rows = [encode_chat(tok, q, a) for q, a in examples]
    rng = random.Random(seed)
    opt = model.configure_optimizer(peak_lr, weight_decay)
    model.train()
    curve, running = [], []
    for step in range(steps):
        _set_lr(opt, cosine_lr(step, warmup, steps, peak_lr))
        ids, mask = make_batch(rng.sample(rows, min(batch, len(rows))))
        loss = chat_loss(model, ids, mask, mode)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        running.append(loss.item())
        if (step + 1) % log_every == 0:
            curve.append((step + 1, sum(running) / len(running)))
            running = []
    return curve


@torch.no_grad()
def sample_answers(model, tok, question, n=1, temperature=0.0, max_new=32, generator=None):
    """Write n answers to one question. Returns a list of (ids written, stopped) where stopped says the model wrote the end marker.

    temperature 0 means greedy (always the most likely id). Above 0 the next id is drawn at random from the softmax of scores / temperature.
    """
    model.eval()
    prompt = encode_prompt(tok, question)
    ids = torch.tensor([prompt] * n)
    done = torch.zeros(n, dtype=torch.bool)
    written = [[] for _ in range(n)]
    for _ in range(max_new):
        logits = model(ids[:, -model.cfg.block_size:])[:, -1, :]
        if temperature == 0:
            nxt = logits.argmax(-1)
        else:
            nxt = torch.multinomial(F.softmax(logits / temperature, dim=-1), 1, generator=generator)[:, 0]
        nxt = torch.where(done, torch.full_like(nxt, END_ID), nxt)       # a finished answer stays finished
        for i in range(n):
            if not done[i]:
                written[i].append(int(nxt[i]))
        done = done | (nxt == END_ID)
        ids = torch.cat([ids, nxt[:, None]], dim=1)
        if done.all():
            break
    model.train()
    return [(w, bool(d)) for w, d in zip(written, done.tolist())]


def answer_text(tok, ids):
    """The text of an answer without the end marker."""
    return tok.decode([i for i in ids if i != END_ID])


def answer_all(model, tok, items, temperature=0.0, generator=None):
    """One answer (text, stopped) for every item (greedy by default)."""
    out = []
    for it in items:
        ids, stopped = sample_answers(model, tok, it["prompt"], 1, temperature, generator=generator)[0]
        out.append((answer_text(tok, ids), stopped))
    return out
