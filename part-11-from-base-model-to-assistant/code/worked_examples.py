"""worked_examples.py - reproduces every small number calculated by hand in lesson 11.

What it does
    Recomputes, with NumPy only (no PyTorch, no training, no download), each calculation we do on a calculator in the video:
    the loss mask on a 13-guess conversation (all ids against answer ids only), the Bradley-Terry reward loss, the DPO loss with a margin of 2,
    how beta changes the loss and the pull on each log-probability, the GRPO group advantages for six answers, a group with nothing to learn from,
    the distillation distance KL(teacher || student), and the size of a LoRA add-on against the full matrix.

What it needs
    Only NumPy.

What to expect
    Run:  python worked_examples.py
    Every line printed here is a number you can also get on a calculator. The saved output is in data/expected_output/worked_examples.txt.
"""
import math

import numpy as np


def sigmoid(x):
    """1 / (1 + e^-x): turns any number into a chance between 0 and 1."""
    return 1 / (1 + math.exp(-x))


def loss_mask_example():
    """One conversation has 13 next-id guesses. Only the 6 that belong to the answer count in supervised fine-tuning."""
    print("1. THE LOSS MASK: <|user|> When does the clinic open on Monday ? <|assistant|> We open at 8:00 on Monday . <|end|>  (14 ids, 13 guesses)")
    question_side = [3.0, 2.5, 2.0, 2.2, 1.8, 1.5, 0.3]              # the model's loss on guessing the 7 ids of the question side
    answer_side = [2.4, 1.2, 0.8, 1.6, 0.2, 0.1]                      # the loss on the 6 ids the assistant must write (answer and end marker)
    print(f"   question-side losses {question_side}  answer-side losses {answer_side}")
    all_mean = (sum(question_side) + sum(answer_side)) / 13
    answer_mean = sum(answer_side) / 6
    print(f"   count every id:        ({sum(question_side):.1f} + {sum(answer_side):.1f}) / 13 = {all_mean:.4f}")
    print(f"   count the answer only: {sum(answer_side):.1f} / 6 = {answer_mean:.4f}")
    print(f"   share of the counted ids that belong to the answer when every id counts: 6 / 13 = {6 / 13:.1%}")
    print()


def bradley_terry_example():
    """The reward model gives each answer a number; the chance that 'chosen' wins is sigmoid(difference); the loss is minus the log of that chance."""
    print("2. THE REWARD MODEL (Bradley-Terry): reward(chosen) = 1.5, reward(rejected) = 0.5")
    p = sigmoid(1.5 - 0.5)
    print(f"   chance that the chosen answer wins = sigmoid(1.5 - 0.5) = sigmoid(1.0) = {p:.4f}")
    print(f"   loss = -ln({p:.4f}) = {-math.log(p):.4f}")
    print(f"   with two equal rewards the chance is 0.5 and the loss is ln 2 = {math.log(2):.4f}")
    print(f"   if the rewards are 3.0 and -1.0: loss = -ln(sigmoid(4.0)) = {-math.log(sigmoid(4.0)):.4f}")
    print()


def dpo_example():
    """DPO compares the policy with the reference: how much more likely the chosen answer became, minus the same for the rejected one."""
    print("3. THE DPO LOSS: chosen answer log-prob rose by +1.5 against the reference, rejected answer log-prob fell by -0.5")
    margin = 1.5 - (-0.5)
    print(f"   margin = (+1.5) - (-0.5) = {margin:.1f}")
    for beta in (0.1, 0.5, 1.0):
        x = beta * margin
        print(f"   beta {beta:>3}: loss = -ln(sigmoid({x:.2f})) = {-math.log(sigmoid(x)):.4f}      pull on each log-prob = beta x sigmoid(-{x:.2f}) = {beta * sigmoid(-x):.4f}")
    print(f"   margin 0 (policy equals reference): loss = ln 2 = {math.log(2):.4f}")
    print(f"   a margin of 2 with beta 0.1 gives -ln(sigmoid(0.2)) = {-math.log(sigmoid(0.2)):.2f} to two decimals")
    print()


def grpo_example():
    """GRPO: reward every answer 1 or 0, then compare each answer with the average of its own group."""
    print("4. GROUP ADVANTAGES (GRPO): six answers to one question, rewards 1 for the right end time and 0 otherwise")
    rewards = np.array([1, 0, 0, 1, 0, 0], dtype=float)
    mean, spread = rewards.mean(), rewards.std()
    adv = (rewards - mean) / spread
    print(f"   rewards {rewards.astype(int).tolist()}   mean = 2/6 = {mean:.4f}   spread (population) = sqrt(2/9) = {spread:.4f}")
    print(f"   advantage of a right answer = (1 - {mean:.4f}) / {spread:.4f} = {adv[0]:.4f}")
    print(f"   advantage of a wrong answer = (0 - {mean:.4f}) / {spread:.4f} = {adv[1]:.4f}")
    print(f"   the six advantages add up to {adv.sum():.4f}")
    print("   a group where every answer is wrong: rewards [0, 0, 0, 0, 0, 0] -> mean 0, spread 0 -> every advantage is 0, nothing to learn")
    one = np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype=float)
    a1 = (one - one.mean()) / one.std()
    print(f"   one right answer in a group of eight: advantage {a1[0]:.4f} for it and {a1[1]:.4f} for each of the other seven")
    print()


def distillation_example():
    """The student learns the teacher's whole list of probabilities, measured by KL(teacher || student)."""
    print("5. DISTILLATION: teacher probabilities [0.7, 0.2, 0.1], student probabilities [0.5, 0.3, 0.2]")
    t, s = np.array([0.7, 0.2, 0.1]), np.array([0.5, 0.3, 0.2])
    terms = t * np.log(t / s)
    print("   KL(teacher || student) = " + " + ".join(f"{x:+.4f}" for x in terms) + f" = {terms.sum():.4f}")
    print(f"   one right id (hard label) would only say 'the first id'; the list also says the second id is more likely than the third")
    print()


def lora_example():
    """LoRA trains two thin matrices instead of the whole matrix."""
    print("6. LORA: a 1,000 x 1,000 matrix has 1,000 x 1,000 = 1,000,000 numbers")
    d, r = 1000, 8
    print(f"   LoRA with rank {r}: a {d} x {r} matrix and a {r} x {d} matrix = {2 * d * r:,} numbers = {2 * d * r / (d * d):.1%} of the full matrix")
    print(f"   rank 16: {2 * d * 16:,} numbers = {2 * d * 16 / (d * d):.1%}")
    print()


def main():
    """Print all six worked examples."""
    loss_mask_example()
    bradley_terry_example()
    dpo_example()
    grpo_example()
    distillation_example()
    lora_example()


if __name__ == "__main__":
    main()
