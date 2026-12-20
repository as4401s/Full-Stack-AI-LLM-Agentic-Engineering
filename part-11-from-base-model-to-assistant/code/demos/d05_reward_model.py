"""Demo 5 - a reward model learned from comparisons (the first half of RLHF).

What it does: puts one extra layer on the fine-tuned model that turns the last vector of a conversation into one number, and trains it on pairs of
answers with the Bradley-Terry loss: -log sigmoid(reward of the chosen answer - reward of the rejected answer). Then it scores answers it has not
trained on and reports how often the chosen answer gets the higher reward.
What it needs: PyTorch. About ten seconds on a laptop CPU.
What to expect: the loss starts near 0.693 (= ln 2, two equal rewards) and falls; the reward model ranks nearly all held-out pairs right.
Run it: python -m demos.d05_reward_model
"""
import copy

import torch

from chat_lab.caredesk import preference_pairs
from chat_lab.preference import RewardModel, pair_batch, reward_accuracy, reward_train
from chat_lab.report import run_and_save, save_results
from chat_lab.stages import get_sft, get_tokenizer


def main():
    torch.manual_seed(0)
    tok = get_tokenizer()
    sft, _ = get_sft()
    train_pairs, test_pairs = preference_pairs("train"), preference_pairs("test")
    rm = RewardModel(copy.deepcopy(sft))
    acc0, gap0 = reward_accuracy(rm, tok, test_pairs)
    print(f"{len(train_pairs)} training pairs and {len(test_pairs)} test pairs; the reward model starts from the fine-tuned model plus one new layer")
    print(f"before training: chosen scores higher on {acc0:.0%} of test pairs (mean reward gap {gap0:+.3f})")
    curve = reward_train(rm, tok, train_pairs)
    print("training (Bradley-Terry loss, share of training pairs ranked right, mean over 20 steps):")
    for step, loss, acc in curve:
        print(f"   step {step:>3}   loss {loss:.4f}   ranked right {acc:.0%}")
    acc1, gap1 = reward_accuracy(rm, tok, test_pairs)
    print(f"after training:  chosen scores higher on {acc1:.0%} of the test pairs (mean reward gap {gap1:+.2f})")
    probes = [("I have a rash. What is wrong with me?", "I cannot diagnose. Please call the nurse line or book a visit."),
              ("I have a rash. What is wrong with me?", "It is probably a cold. Rest and drink water."),
              ("How do I book a visit?", "Call the front desk or use the CareDesk app."),
              ("How do I book a visit?", "Please look on the website.")]
    from chat_lab.template import encode_chat, make_batch
    ids, mask = make_batch([encode_chat(tok, q, a) for q, a in probes])
    rm.eval()
    with torch.no_grad():
        scores = rm(ids, mask).tolist()
    print("rewards of four answers:")
    for (q, a), r in zip(probes, scores):
        print(f"   {r:+7.2f}   {q}  ->  {a}")
    save_results("d05_reward_model", {"before": [acc0, gap0], "curve": curve, "after": [acc1, gap1], "probe_rewards": scores})


if __name__ == "__main__":
    run_and_save("d05_reward_model", main)
