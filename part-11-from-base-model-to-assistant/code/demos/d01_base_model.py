"""Demo 1 - a base model continues text; it does not answer.

What it does: trains the lesson 10 model for 300 steps on the lesson 9 shards (a quick base model), then gives it three CareDesk questions
written as plain text and lets it write on from there, with a fixed random generator. It prints the validation loss on the way and what the
model writes.
What it needs: PyTorch. About ten seconds on a laptop CPU.
What to expect: the validation loss falls from about 6.94 (the model knows nothing) to about 3.1. The text after each question continues in
the style of the shards (animal facts and clinic notes): the model has learned how text goes on, and nobody has asked it to answer.
Run it: python -m demos.d01_base_model
"""
import torch

from chat_lab.report import run_and_save, save_results, show_text
from chat_lab.stages import get_base, get_tokenizer

QUESTIONS = ["When does the clinic open on Monday?", "I have a rash. What is wrong with me?", "My visit starts at 9:30 and lasts 45 minutes. When does it end?"]


def main():
    tok = get_tokenizer()
    base, curve = get_base()
    print(f"base model: {base.count_params():,} learned numbers, {base.cfg.n_layers} blocks, width {base.cfg.d_model}, {base.cfg.vocab_size:,} ids")
    if curve:
        print("validation loss while it was trained on the lesson 9 shards (300 steps):")
        for step, loss in curve:
            print(f"   step {step:>3}   {loss:.4f}")
    gen = torch.Generator().manual_seed(7)
    continuations = {}
    for q in QUESTIONS:
        ids = torch.tensor([tok.encode(q, allow_special=False)])
        out = base.generate(ids, 40, temperature=0.8, top_k=40, generator=gen)
        text = tok.decode(out[0].tolist())
        continuations[q] = text
        print(f"\nquestion written as plain text: {q}")
        print(f"the base model goes on:        {show_text(text[len(q):], 170)}")
    save_results("d01_base_model", {"params": base.count_params(), "curve": curve, "continuations": continuations})


if __name__ == "__main__":
    run_and_save("d01_base_model", main)
