"""Demo 4 - why the loss counts only the assistant's ids.

What it does: fine-tunes the same base model twice on the same conversations with the same seed and the same number of steps. Model A counts only
the answer ids in its loss (the usual rule). Model B counts every id, the question as well, as plain pretraining would. It compares how much of
the training signal each model spends on the answers, how well each answers the held-out questions, and how often it stops after its answer.
What it needs: PyTorch. About thirty seconds on a laptop CPU.
What to expect: in B, fewer than half of the ids that count are answer ids, so the model spends most of its learning on repeating questions. A and B
are scored on the same held-out questions; the numbers printed are the real ones.
Run it: python -m demos.d04_loss_mask
"""
import torch

from chat_lab.caredesk import items_of, sft_examples
from chat_lab.evaluate import pass_rate, spec_scores
from chat_lab.report import run_and_save, save_results
from chat_lab.sft import chat_loss
from chat_lab.stages import SFT_LR, SFT_STEPS, get_base, get_sft, get_tokenizer
from chat_lab.template import encode_chat, make_batch


@torch.no_grad()
def loss_on_answers(model, tok, examples):
    """Loss on the answer ids of the examples (the quantity model A trains on)."""
    ids, mask = make_batch([encode_chat(tok, q, a) for q, a in examples])
    model.eval()
    value = chat_loss(model, ids, mask, "assistant").item()
    model.train()
    return value


def main():
    tok = get_tokenizer()
    examples = sft_examples()
    rows = [encode_chat(tok, q, a) for q, a in examples]
    answer_ids = sum(sum(m) for _, m in rows)
    all_ids = sum(len(i) - 1 for i, _ in rows)                      # next-id guesses of every conversation
    print(f"every conversation holds {all_ids / len(rows):.1f} next-id guesses on average; {answer_ids / len(rows):.1f} of them are answer ids")
    print(f"share of the counted ids that are answer ids:   model A (answer only) 100%   model B (every id) {answer_ids / all_ids:.0%}\n")
    a, _ = get_sft("sft")
    b, _ = get_sft("sft_allids", mode="all")
    test = items_of("test")
    rows_out = {}
    print(f"{'model':<28}{'answer loss (train)':>20}{'pass R1-R6 (test)':>20}{'stops (R7, test)':>18}")
    for name, model in (("A: answer ids only", a), ("B: every id counts", b)):
        s = spec_scores(model, tok, test)
        rows_out[name] = {"answer_loss": loss_on_answers(model, tok, examples), "pass": pass_rate(s), "stop": s["R7"][0] / s["R7"][1]}
        print(f"{name:<28}{rows_out[name]['answer_loss']:>20.4f}{rows_out[name]['pass']:>20.0%}{rows_out[name]['stop']:>18.0%}")
    print(f"\nboth were trained for {SFT_STEPS} steps at a peak learning rate of {SFT_LR:g} on the same {len(examples)} conversations, from the same base model")
    save_results("d04_loss_mask", {"answer_share": answer_ids / all_ids, "models": rows_out})


if __name__ == "__main__":
    run_and_save("d04_loss_mask", main)
