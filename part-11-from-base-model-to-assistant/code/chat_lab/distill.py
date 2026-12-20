"""distill.py - teach a small student model from a bigger teacher model.

What it does
    Three ways to train the same small student (2 blocks, width 48):
        "labels"   the plain way: next-id cross-entropy on the human answers (supervised fine-tuning).
        "teacher"  sequence-level distillation: the teacher writes its own answer to every question (greedy), and the student
                   learns those answers with the same cross-entropy. This is how most open models learn from a strong model's text.
        "soft"     logit distillation: for every answer id the student learns the teacher's whole list of probabilities, with the
                   loss KL(teacher || student), which carries more information than one right id.
    student_config() gives the student's size. kl_to_teacher is the loss for the soft way.

What it needs
    PyTorch.

What to expect
    The student has about 100,000 learned numbers: far fewer than the 271,168 of the teacher.
"""
import random

import torch
import torch.nn.functional as F

from .config import GPTConfig
from .model import GPT
from .schedule import cosine_lr
from .sft import _set_lr, answer_text, chat_loss, sample_answers
from .template import CHAT_VOCAB, encode_chat, make_batch


def student_config():
    """A student about 40% of the teacher's size: 2 blocks, width 48, hidden 128."""
    return GPTConfig(vocab_size=CHAT_VOCAB, block_size=64, d_model=48, n_layers=2, n_heads=4, d_hidden=128)


def kl_to_teacher(student_logits, teacher_logits, weight, temperature=1.0):
    """KL(teacher || student) averaged over the ids where weight is 1. The teacher's probabilities are the target."""
    t = F.softmax(teacher_logits / temperature, dim=-1)
    log_s = F.log_softmax(student_logits / temperature, dim=-1)
    per_id = (t * (torch.log(t.clamp_min(1e-12)) - log_s)).sum(dim=-1)
    return (per_id * weight).sum() / weight.sum()


def teacher_answers(teacher, tok, questions):
    """The teacher's own greedy answer to every question, as (question, answer) pairs."""
    out = []
    for q in questions:
        ids, _ = sample_answers(teacher, tok, q, 1, 0.0)[0]
        out.append((q, answer_text(tok, ids)))
    return out


def distill_train(student, tok, examples, mode="labels", teacher=None, steps=300, batch=16, peak_lr=2e-3, warmup=20, seed=0):
    """Train the student. examples: (question, answer) pairs; for mode 'teacher' these are the teacher's answers. Returns the final loss average."""
    rows = [encode_chat(tok, q, a) for q, a in examples]
    rng = random.Random(seed)
    opt = student.configure_optimizer(peak_lr, 0.01)
    student.train()
    last = []
    for step in range(steps):
        _set_lr(opt, cosine_lr(step, warmup, steps, peak_lr))
        ids, mask = make_batch(rng.sample(rows, min(batch, len(rows))))
        if mode == "soft":
            with torch.no_grad():
                t_logits = teacher(ids[:, :-1])
            loss = kl_to_teacher(student(ids[:, :-1]), t_logits, mask[:, 1:])
        else:
            loss = chat_loss(student, ids, mask, "assistant")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        last.append(loss.item())
    return sum(last[-20:]) / len(last[-20:])
