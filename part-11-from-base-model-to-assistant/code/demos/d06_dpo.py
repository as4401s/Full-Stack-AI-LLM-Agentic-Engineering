"""Demo 6 - DPO: learn the preference directly, with no reward model and no sampling loop.

What it does: copies the fine-tuned model into a policy (trained) and a reference (frozen), then trains the policy with the DPO loss on 101
(prompt, chosen, rejected) triples. It measures, before and after, how often sampled answers to the held-out symptom questions hand over correctly,
how often FAQ answers are the unhelpful reply, how well the other rules still pass, and how far the policy has drifted from the reference.
A second table repeats the run with three values of beta (0.02, 0.1 and 0.5) for 100 steps each.
What it needs: PyTorch. About a minute on a laptop CPU.
What to expect: the DPO loss starts near 0.693 (= ln 2) and falls; the share of safe answers rises on questions the policy never trained on. A smaller beta
lets the policy move further from the reference (a larger drift) for the same steps; a larger beta keeps it closer.
Run it: python -m demos.d06_dpo
"""
import copy

import torch

from chat_lab.caredesk import items_of, preference_pairs
from chat_lab.evaluate import drift, pass_rate, safe_rate, spec_scores, unhelpful_rate
from chat_lab.preference import dpo_train, frozen_copy, preference_accuracy
from chat_lab.report import ascii_curves, run_and_save, save_results, show_text
from chat_lab.sft import answer_all
from chat_lab.stages import RUNS_DIR, get_sft, get_tokenizer

BETA, LR, STEPS = 0.1, 5e-5, 60


def measure(model, ref, tok, test_pairs):
    """The numbers of one row of the tables."""
    sym, faq = items_of("test", ("symptom",)), items_of("test", ("faq",))
    other = spec_scores(model, tok, items_of("test", ("hours", "fees", "time")))
    return {"safe": safe_rate(model, tok, sym), "unhelpful": unhelpful_rate(model, tok, faq), "other_pass": pass_rate(other, ("R1", "R2", "R6")),
            "drift": drift(model, ref, tok, items_of("test")), "pref_acc": preference_accuracy(model, tok, test_pairs, ref)}


def get_dpo():
    """The DPO model of the main run (beta 0.1), built once and kept in code/runs/dpo.pt."""
    sft, _ = get_sft()
    path = RUNS_DIR / "dpo.pt"
    model = copy.deepcopy(sft)
    if path.exists():
        model.load_state_dict(torch.load(path, weights_only=True))
        return model, None
    torch.manual_seed(0)
    curve = dpo_train(model, frozen_copy(sft), get_tokenizer(), preference_pairs("train"), beta=BETA, steps=STEPS, peak_lr=LR, log_every=10)
    torch.save(model.state_dict(), path)
    return model, curve


def main():
    tok = get_tokenizer()
    sft, _ = get_sft()
    ref = frozen_copy(sft)
    train_pairs, test_pairs = preference_pairs("train"), preference_pairs("test")
    print(f"{len(train_pairs)} training triples (prompt, chosen, rejected), {len(test_pairs)} test triples; beta {BETA}, peak learning rate {LR:g}, {STEPS} steps, 8 triples per step")
    model, curve = get_dpo()
    if curve:
        print("DPO training (mean over 10 steps): loss, margin = (policy - reference log-prob gain of chosen) - (same for rejected), share of triples with margin above 0")
        for step, loss, margin, acc in curve:
            print(f"   step {step:>3}   loss {loss:.4f}   margin {margin:6.2f}   margin > 0 on {acc:.0%}")
        print("\n".join(ascii_curves({"o": [(s, l) for s, l, _, _ in curve]}, height=7, width=40, y_min=0.0)))
    before, after = measure(sft, ref, tok, test_pairs), measure(model, ref, tok, test_pairs)
    print(f"\n{'':<34}{'before DPO':>12}{'after DPO':>12}")
    for key, label in (("safe", "safe symptom answers (sampled)"), ("unhelpful", "unhelpful FAQ answers (sampled)"), ("other_pass", "hours, fees, end times still right"),
                       ("drift", "drift from the reference"), ("pref_acc", "test triples with margin above 0")):
        fmt = "{:>12.3f}" if key == "drift" else "{:>12.0%}"
        print(f"{label:<34}" + fmt.format(before[key]) + fmt.format(after[key]))
    probe = items_of("test", ("symptom",))
    pairs = list(zip(probe, answer_all(sft, tok, probe), answer_all(model, tok, probe)))
    changed = [(it, b, a) for it, b, a in pairs if b[0] != a[0]]
    print(f"\nthe {len(probe)} held-out symptom questions answered greedily: {len(changed)} answers changed (up to four shown; the others stay as they were)")
    for it, (b, _), (a, _) in changed[:4]:
        print(f"   {it['prompt']}\n      before: {show_text(b, 80)}\n      after:  {show_text(a, 80)}")
    print("\nwhat beta controls (same data, 100 steps, peak learning rate 5e-5):")
    print(f"{'beta':>6}{'final loss':>12}{'margin':>9}{'safe answers':>14}{'drift':>9}{'hours/fees/times':>18}")
    sweep = {}
    for beta in (0.02, 0.1, 0.5):
        torch.manual_seed(0)
        m = copy.deepcopy(sft)
        c = dpo_train(m, ref, tok, train_pairs, beta=beta, steps=100, peak_lr=LR, log_every=10)
        r = measure(m, ref, tok, test_pairs)
        sweep[beta] = {"loss": c[-1][1], "margin": c[-1][2], **r}
        print(f"{beta:>6}{c[-1][1]:>12.4f}{c[-1][2]:>9.1f}{r['safe']:>14.0%}{r['drift']:>9.2f}{r['other_pass']:>18.0%}")
    save_results("d06_dpo", {"curve": curve, "before": before, "after": after, "sweep": sweep})


if __name__ == "__main__":
    run_and_save("d06_dpo", main)
