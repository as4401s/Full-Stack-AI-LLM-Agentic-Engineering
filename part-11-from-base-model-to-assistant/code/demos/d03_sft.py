"""Demo 3 - supervised fine-tuning: from a base model to a model that answers.

What it does: fine-tunes the base model on the CareDesk conversations (500 steps, loss only on the answer ids), prints the loss curve, then
asks the base model and the fine-tuned model the same held-out questions and scores both against the seven rules of the CareDesk spec.
What it needs: PyTorch. About fifteen seconds on a laptop CPU.
What to expect: the loss falls from about 6 to under 0.1. Every rule passes on the training questions; on the questions held back from training the
model answers in the right shape and stops, but some answers are wrong (a day or an end time that does not match). The model writes only what its
small data taught it, so an unrelated question still gets a CareDesk-style reply.
Run it: python -m demos.d03_sft
"""
from chat_lab.caredesk import SPEC, items_of
from chat_lab.evaluate import spec_scores
from chat_lab.report import ascii_curves, run_and_save, save_results, show_text
from chat_lab.sft import answer_all
from chat_lab.stages import get_sft, get_tokenizer

EXTRA = [{"prompt": "What is the capital of France?", "kind": "extra"}]


def main():
    tok = get_tokenizer()
    model, curve = get_sft()
    if curve:
        print("fine-tuning loss (average of every 25 steps; the loss counts answer ids only):")
        for step, loss in curve:
            print(f"   step {step:>3}   {loss:.4f}")
        print("\n".join(ascii_curves({"o": curve}, height=8, width=48)))
    train, test = items_of("train"), items_of("test")
    s_train, s_test = spec_scores(model, tok, train), spec_scores(model, tok, test)
    print("\nrule passes of the fine-tuned model (greedy answers):")
    print(f"   {'rule':<5}{'what it asks':<76}{'train':>8}{'test':>8}")
    for rid, text, _, _ in SPEC:
        print(f"   {rid:<5}{text[:74]:<76}{s_train[rid][0]:>4}/{s_train[rid][1]:<3}{s_test[rid][0]:>4}/{s_test[rid][1]:<3}")
    print("\nsome held-out questions and what the model writes (stopped = it wrote the end marker):")
    shown = [it for it in test if it["kind"] in ("hours", "fees", "faq")][:4] + [it for it in test if it["kind"] == "symptom"][:3] + [it for it in test if it["kind"] == "time"][:3]
    for it, (text, stopped) in zip(shown, answer_all(model, tok, shown)):
        print(f"   {it['prompt']}\n      -> {show_text(text, 90)}   stopped={stopped}")
    for it, (text, stopped) in zip(EXTRA, answer_all(model, tok, EXTRA)):
        print(f"   {it['prompt']}\n      -> {show_text(text, 90)}   stopped={stopped}   (a question the data never covered)")
    save_results("d03_sft", {"curve": curve, "train": s_train, "test": s_test})


if __name__ == "__main__":
    run_and_save("d03_sft", main)
