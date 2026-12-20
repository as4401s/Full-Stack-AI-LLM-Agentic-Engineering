"""preference.py - learn from comparisons: the reward model (Bradley-Terry) and DPO (direct preference optimization).

What it does
    answer_logprob   adds up the log-probabilities the model gives to the ids of an answer (the mask picks the answer ids).
    dpo_loss         the DPO loss of one batch: -log sigmoid( beta x [ (pi_chosen - ref_chosen) - (pi_rejected - ref_rejected) ] ).
    dpo_train        trains a policy on (prompt, chosen, rejected) triples against a frozen copy of itself, the reference.
    RewardModel      the small GPT with one extra layer that turns the last vector of a conversation into one number, the reward.
    bt_loss          the Bradley-Terry loss of a reward model: -log sigmoid(reward_chosen - reward_rejected).
    reward_train     trains the reward model on the same triples.

What it needs
    PyTorch and NumPy.

What to expect
    dpo_loss with a margin of 2 and beta 0.1 is -ln sigmoid(0.2) = 0.598. A log-probability gap of zero gives ln 2 = 0.693.
"""
import copy
import random

import torch
import torch.nn.functional as F
from torch import nn

from .schedule import cosine_lr
from .template import encode_chat, make_batch


def answer_logprob(model, ids, mask):
    """Sum of the log-probabilities of the answer ids, one number per row. ids and mask come from make_batch."""
    logits = model(ids[:, :-1])
    logp = F.log_softmax(logits.float(), dim=-1).gather(-1, ids[:, 1:, None]).squeeze(-1)        # log-probability of the id that really came next
    return (logp * mask[:, 1:]).sum(dim=1)


def dpo_loss(pi_chosen, pi_rejected, ref_chosen, ref_rejected, beta=0.1):
    """DPO: how much more the policy likes the chosen answer than the reference does, minus the same for the rejected answer."""
    margin = (pi_chosen - ref_chosen) - (pi_rejected - ref_rejected)
    return -F.logsigmoid(beta * margin).mean()


def pair_batch(tok, triples):
    """Two padded batches (chosen, rejected) for a list of (prompt, chosen, rejected)."""
    chosen = make_batch([encode_chat(tok, p, c) for p, c, _ in triples])
    rejected = make_batch([encode_chat(tok, p, r) for p, _, r in triples])
    return chosen, rejected


def frozen_copy(model):
    """The reference model: the same weights, switched to evaluation mode and never trained."""
    ref = copy.deepcopy(model)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    return ref


def dpo_train(policy, reference, tok, triples, beta=0.1, steps=60, batch=8, peak_lr=1e-4, seed=0, log_every=10):
    """Train the policy with DPO. Returns [(step, loss, margin, accuracy), ...]: the mean over every log_every steps.

    accuracy = share of pairs where the policy now likes the chosen answer more than the rejected one, compared with the reference
    (that is, where the margin is above 0).
    """
    rng = random.Random(seed)
    opt = policy.configure_optimizer(peak_lr, 0.0)
    policy.train()
    curve, acc = [], []
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = cosine_lr(step, 5, steps, peak_lr)
        (c_ids, c_mask), (r_ids, r_mask) = pair_batch(tok, rng.sample(triples, min(batch, len(triples))))
        with torch.no_grad():
            ref_c, ref_r = answer_logprob(reference, c_ids, c_mask), answer_logprob(reference, r_ids, r_mask)
        pi_c, pi_r = answer_logprob(policy, c_ids, c_mask), answer_logprob(policy, r_ids, r_mask)
        loss = dpo_loss(pi_c, pi_r, ref_c, ref_r, beta)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        margin = ((pi_c - ref_c) - (pi_r - ref_r)).detach()
        acc.append((loss.item(), margin.mean().item(), (margin > 0).float().mean().item()))
        if (step + 1) % log_every == 0:
            curve.append((step + 1, *[sum(a[i] for a in acc) / len(acc) for i in range(3)]))
            acc = []
    return curve


@torch.no_grad()
def preference_accuracy(model, tok, triples, reference=None):
    """Share of triples where the model gives the chosen answer a higher total log-probability than the rejected one.

    With a reference, the comparison uses the DPO margin instead (how much the model moved towards chosen, relative to the reference).
    """
    model.eval()
    (c_ids, c_mask), (r_ids, r_mask) = pair_batch(tok, triples)
    pc, pr = answer_logprob(model, c_ids, c_mask), answer_logprob(model, r_ids, r_mask)
    if reference is not None:
        pc, pr = pc - answer_logprob(reference, c_ids, c_mask), pr - answer_logprob(reference, r_ids, r_mask)
    model.train()
    return (pc > pr).float().mean().item()


# ------------------------------------------------------------------------------------------------------------ the reward model
class RewardModel(nn.Module):
    """The small GPT plus one linear layer: the vector of the last real id of a conversation becomes one number."""

    def __init__(self, gpt):
        super().__init__()
        self.gpt = gpt
        self.head = nn.Linear(gpt.cfg.d_model, 1)
        nn.init.normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    def forward(self, ids, mask):
        """One reward per row. The vector is read at the last id that is not padding (the end marker of the answer)."""
        g = self.gpt
        pos = torch.arange(ids.size(1))
        x = g.tok_emb(ids) + g.pos_emb(pos)
        for block in g.blocks:
            x = block(x)
        x = g.final_norm(x)
        last = (mask.cumsum(dim=1) == mask.sum(dim=1, keepdim=True)).float().argmax(dim=1)     # index of the last masked id (the end marker)
        return self.head(x[torch.arange(ids.size(0)), last]).squeeze(-1)


def bt_loss(reward_chosen, reward_rejected):
    """Bradley-Terry loss: the chance that 'chosen' wins is sigmoid(reward_chosen - reward_rejected); the loss is minus its log."""
    return -F.logsigmoid(reward_chosen - reward_rejected).mean()


def reward_train(reward_model, tok, triples, steps=80, batch=8, peak_lr=3e-4, seed=0, log_every=20):
    """Train the reward model on (prompt, chosen, rejected). Returns [(step, loss, accuracy), ...] (means over log_every steps)."""
    rng = random.Random(seed)
    opt = torch.optim.AdamW(reward_model.parameters(), lr=peak_lr, weight_decay=0.0)
    reward_model.train()
    curve, acc = [], []
    for step in range(steps):
        (c_ids, c_mask), (r_ids, r_mask) = pair_batch(tok, rng.sample(triples, min(batch, len(triples))))
        rc, rr = reward_model(c_ids, c_mask), reward_model(r_ids, r_mask)
        loss = bt_loss(rc, rr)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(reward_model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        acc.append((loss.item(), (rc > rr).float().mean().item()))
        if (step + 1) % log_every == 0:
            curve.append((step + 1, sum(a[0] for a in acc) / len(acc), sum(a[1] for a in acc) / len(acc)))
            acc = []
    return curve


@torch.no_grad()
def reward_accuracy(reward_model, tok, triples):
    """Share of triples where the reward model scores the chosen answer higher, and the mean reward gap."""
    reward_model.eval()
    (c_ids, c_mask), (r_ids, r_mask) = pair_batch(tok, triples)
    rc, rr = reward_model(c_ids, c_mask), reward_model(r_ids, r_mask)
    reward_model.train()
    return (rc > rr).float().mean().item(), (rc - rr).mean().item()
