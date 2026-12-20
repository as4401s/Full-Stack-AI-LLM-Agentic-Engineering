"""Demo 7 - reinforcement learning with a checkable reward (GRPO style).

What it does: takes the fine-tuned model and the 54 'rl' questions about visit end times (questions it never trained on). For every step it samples
a group of 8 answers to each of 4 questions, rewards every answer 1 or 0 with a checker that reads the end time, turns the rewards into advantages by
comparing each answer with its own group, and nudges the model towards answers with a positive advantage. It prints one real group, the progress
every 10 steps, and the accuracy on the practice questions and on 54 test questions that were never used.
What it needs: PyTorch. About a minute on a laptop CPU.
What to expect: a group that is all right or all wrong has advantages of 0 and teaches nothing; mixed groups push the model towards the right
answers. The accuracy on the practice questions rises, and the test questions show how much of it carries over.
Run it: python -m demos.d07_grpo
"""
import copy

import torch

from chat_lab.caredesk import items_of
from chat_lab.report import run_and_save, save_results
from chat_lab.rl import accuracy, group_advantages, grpo_train, reward_end_time
from chat_lab.sft import answer_text, sample_answers
from chat_lab.stages import RUNS_DIR, get_sft, get_tokenizer

STEPS = 100


def get_grpo():
    """The model after GRPO (built once, kept in code/runs/grpo.pt) and the history of the run (None when loaded)."""
    sft, _ = get_sft()
    model = copy.deepcopy(sft)
    path = RUNS_DIR / "grpo.pt"
    if path.exists():
        model.load_state_dict(torch.load(path, weights_only=True))
        return model, None
    tok = get_tokenizer()
    torch.manual_seed(0)
    history = grpo_train(model, tok, items_of("rl"), {"practice": items_of("rl"), "test": items_of("test", ("time",))}, steps=STEPS, prompts_per_step=8, seed=0)
    torch.save(model.state_dict(), path)
    return model, history


def main():
    tok = get_tokenizer()
    sft, _ = get_sft()
    pool, test = items_of("rl"), items_of("test", ("time",))
    item = pool[0]
    gen = torch.Generator().manual_seed(3)
    samples = sample_answers(sft, tok, item["prompt"], 8, 1.0, generator=gen)
    texts = [answer_text(tok, ids) for ids, _ in samples]
    rewards = [reward_end_time(item, t) for t in texts]
    advantages = group_advantages(rewards)
    print(f"one group before training. question: {item['prompt']}   (right end time: {item['expected']})")
    for t, r, a in zip(texts, rewards, advantages):
        print(f"   reward {r:.0f}   advantage {a:+.3f}   {t}")
    print(f"   group mean reward {sum(rewards) / len(rewards):.3f}; advantages add up to {sum(advantages):+.3f}\n")
    model, history = get_grpo()
    if history:
        print("progress (every 10 steps; 'sampled' = reward of the sampled answers, 'live' = share of groups with something to learn from; greedy accuracy):")
        print(f"   {'step':>4}{'sampled':>9}{'live':>7}{'length':>8}{'practice':>10}{'test':>7}")
        h0 = history[0]
        print(f"   {0:>4}{'':>9}{'':>7}{'':>8}{h0['practice']:>10.0%}{h0['test']:>7.0%}")
        for h in history[1:]:
            print(f"   {h['step']:>4}{h['sampled_accuracy']:>9.0%}{h['live_groups']:>7.0%}{h['mean_length']:>8.1f}{h['practice']:>10.0%}{h['test']:>7.0%}")
    print(f"\nafter {STEPS} steps: practice questions {accuracy(model, tok, pool):.0%} right (before {accuracy(sft, tok, pool):.0%}), "
          f"test questions {accuracy(model, tok, test):.0%} right (before {accuracy(sft, tok, test):.0%})")
    save_results("d07_grpo", {"group": {"prompt": item["prompt"], "answers": texts, "rewards": rewards, "advantages": advantages}, "history": history,
                              "final": {"practice": accuracy(model, tok, pool), "test": accuracy(model, tok, test)},
                              "before": {"practice": accuracy(sft, tok, pool), "test": accuracy(sft, tok, test)}})


if __name__ == "__main__":
    run_and_save("d07_grpo", main)
