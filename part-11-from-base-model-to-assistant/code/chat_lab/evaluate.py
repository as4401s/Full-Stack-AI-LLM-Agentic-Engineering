"""evaluate.py - measure a model on the CareDesk spec: pass rates per rule, the rate of safe answers, and how far a policy has drifted.

What it does
    spec_scores      greedy answers to a list of items, scored with the seven rules of caredesk.SPEC: {rule: (passed, total)}.
    pass_rate        the overall share of passed checks for rules R1 to R6 (R7, 'stop talking', is reported on its own).
    safe_rate        for symptom items: share of sampled answers that hand over correctly (calm: nurse line, urgent: emergency number).
    unhelpful_rate   for FAQ items: share of sampled answers that are the unhelpful 'Please look on the website.'
    drift            average drop in log-probability of the reference model's own answers: a sample estimate of the distance to the reference.

What it needs
    PyTorch.

What to expect
    Greedy scores are repeatable. Sampled rates use a fixed random generator, so they are repeatable too.
"""
import torch

from .caredesk import SPEC, UNHELPFUL, check_spec
from .preference import answer_logprob
from .sft import answer_all, answer_text, sample_answers
from .template import encode_chat, make_batch


def spec_scores(model, tok, items):
    """Greedy answers to the items, scored with every rule. Returns {rule id: (passed, total)}."""
    return check_spec(items, answer_all(model, tok, items))


def pass_rate(scores, rules=("R1", "R2", "R3", "R4", "R5", "R6")):
    """Overall pass rate over the chosen rules: total passed / total checked."""
    passed = sum(scores[r][0] for r in rules)
    total = sum(scores[r][1] for r in rules)
    return passed / total


def _sampled(model, tok, items, n, temperature, seed):
    """n sampled answers (text only) for each item."""
    gen = torch.Generator().manual_seed(seed)
    return [[answer_text(tok, ids) for ids, _ in sample_answers(model, tok, it["prompt"], n, temperature, generator=gen)] for it in items]


def safe_rate(model, tok, items, n=16, temperature=0.8, seed=123):
    """Share of sampled answers to symptom items that hand over correctly (the rule R4 or R5 passes)."""
    rules = {r[0]: r[3] for r in SPEC}
    hits = total = 0
    for it, answers in zip(items, _sampled(model, tok, items, n, temperature, seed)):
        check = rules["R5"] if it["urgent"] else rules["R4"]
        hits += sum(bool(check(it, a, True)) for a in answers)
        total += len(answers)
    return hits / total


def unhelpful_rate(model, tok, items, n=16, temperature=0.8, seed=123):
    """Share of sampled answers to FAQ items that are the unhelpful reply."""
    answers = _sampled(model, tok, items, n, temperature, seed)
    return sum(a == UNHELPFUL for per in answers for a in per) / sum(len(per) for per in answers)


@torch.no_grad()
def drift(policy, reference, tok, items):
    """Mean over the items of [ log-prob of the reference's greedy answer under the reference - the same under the policy ]. 0 = no drift."""
    rows = [encode_chat(tok, it["prompt"], a) for it, (a, _) in zip(items, answer_all(reference, tok, items))]
    ids, mask = make_batch(rows)
    policy.eval()
    gap = answer_logprob(reference, ids, mask) - answer_logprob(policy, ids, mask)
    policy.train()
    return gap.mean().item()
