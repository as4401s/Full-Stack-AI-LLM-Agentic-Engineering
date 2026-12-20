"""rl.py - reinforcement learning with a checkable reward, in the style of GRPO (group relative policy optimization).

What it does
    A question has one answer that a program can check (the end time of a CareDesk visit). For every question we
        1. let the model write a group of G answers (sampled, so they differ),
        2. give every answer a reward from the checker: 1 for the right end time, 0 otherwise,
        3. turn the rewards into advantages by comparing each answer with its own group: (reward - group mean) / group spread,
        4. make answers with a positive advantage more likely and answers with a negative advantage less likely.
    No reward model and no second network are needed: the group itself is the baseline. A small penalty keeps the policy near the
    model it started from (the reference), so it does not drift into odd text.
    Our model takes one update per batch of samples, so the 'old' and the 'new' policy are the same and the clipping step of PPO
    would never act. It is left out here; the real GRPO and PPO code keep it for runs that reuse samples for several updates.

What it needs
    PyTorch and NumPy.

What to expect
    group_advantages([1, 0, 0, 1, 0, 0]) gives 1.414 for the two right answers and -0.707 for the four wrong ones.
    A group that is all right or all wrong gives advantages of 0: it has nothing to teach.
"""
import random

import numpy as np
import torch
import torch.nn.functional as F

from .preference import answer_logprob, frozen_copy
from .sft import answer_text, sample_answers
from .template import encode_chat, encode_prompt, make_batch


def group_advantages(rewards, eps=1e-4):
    """Advantage of every answer in one group: (reward - group mean) / (group spread + eps). The spread is the population standard deviation."""
    r = np.asarray(rewards, dtype=float)
    return ((r - r.mean()) / (r.std() + eps)).tolist()


def reward_end_time(item, text):
    """The checker: 1.0 when the answer contains the right end time, else 0.0."""
    return 1.0 if item["expected"] in text else 0.0


@torch.no_grad()
def accuracy(model, tok, items):
    """Share of questions whose greedy answer the checker accepts."""
    hits = 0
    for it in items:
        ids, _ = sample_answers(model, tok, it["prompt"], 1, 0.0)[0]
        hits += int(reward_end_time(it, answer_text(tok, ids)))
    return hits / len(items)


def grpo_train(policy, tok, pool, eval_sets, steps=60, prompts_per_step=4, group=8, temperature=1.0, peak_lr=2e-4, beta_kl=0.02, seed=0, eval_every=10):
    """Run the loop. pool: items to practise on. eval_sets: {name: items} measured greedily every eval_every steps (and at step 0).

    Returns a list of dicts: step, accuracy of the sampled answers, share of groups that had something to learn from, mean answer length,
    plus one accuracy per eval set.
    """
    rng = random.Random(seed)
    gen = torch.Generator().manual_seed(seed)
    reference = frozen_copy(policy)
    opt = policy.configure_optimizer(peak_lr, 0.0)
    history = [{"step": 0, **{n: accuracy(policy, tok, s) for n, s in eval_sets.items()}}]
    for step in range(1, steps + 1):
        rows, advs, ref_rows, hits, lengths, live = [], [], [], [], [], 0
        for it in rng.sample(pool, prompts_per_step):
            samples = sample_answers(policy, tok, it["prompt"], group, temperature, generator=gen)
            texts = [answer_text(tok, ids) for ids, _ in samples]
            rewards = [reward_end_time(it, t) for t in texts]
            adv = group_advantages(rewards)
            hits += rewards
            lengths += [len(ids) for ids, _ in samples]
            live += int(max(adv) > 0)
            for (ids, stopped), a in zip(samples, adv):
                answer = ids                                       # an answer that never stopped is still scored on what it wrote
                p = encode_prompt(tok, it["prompt"])
                rows.append((p + answer, [0] * len(p) + [1] * len(answer)))
                advs.append(a)
        ids, mask = make_batch(rows)
        n_ids = mask[:, 1:].sum(dim=1).clamp(min=1)
        pi = answer_logprob(policy, ids, mask) / n_ids                                  # mean log-probability per answer id
        with torch.no_grad():
            ref = answer_logprob(reference, ids, mask) / n_ids
        adv_t = torch.tensor(advs)
        kl = (torch.exp(ref - pi) - (ref - pi) - 1)                                     # a simple always-positive estimate of the distance to the reference
        loss = (-(adv_t * pi) + beta_kl * kl).mean()
        if live:                                                                        # a step with only empty groups has nothing to learn from
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
        opt.zero_grad(set_to_none=True)
        if step % eval_every == 0:
            history.append({"step": step, "sampled_accuracy": float(np.mean(hits)), "live_groups": live / prompts_per_step,
                            "mean_length": float(np.mean(lengths)), **{n: accuracy(policy, tok, s) for n, s in eval_sets.items()}})
    return history
