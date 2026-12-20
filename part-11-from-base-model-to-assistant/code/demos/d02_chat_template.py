"""Demo 2 - the chat template and the loss mask.

What it does: shows how one CareDesk conversation becomes a row of ids with the three chat markers, which ids the loss may look at (the mask),
how three new rows are added to the token table of the base model, and how big the fine-tuning set is.
What it needs: PyTorch. A second on a laptop CPU.
What to expect: the markers get ids 1025, 1026 and 1027; the mask is 0 for the question side and 1 for the answer and the end marker; the model grows
from 270,976 to 271,168 learned numbers and keeps every old row of its token table unchanged.
Run it: python -m demos.d02_chat_template
"""
import torch

from chat_lab.caredesk import all_items, sft_examples
from chat_lab.report import run_and_save, save_results
from chat_lab.stages import get_base, get_tokenizer
from chat_lab.template import CHAT_VOCAB, encode_chat, grow_vocab, render_chat

QUESTION, ANSWER = "When does the clinic open on Monday?", "We open at 8:00 on Monday."


def main():
    tok = get_tokenizer()
    print("the conversation as text:")
    print("   " + render_chat(QUESTION, ANSWER))
    ids, mask = encode_chat(tok, QUESTION, ANSWER)
    print(f"\nthe same conversation as {len(ids)} ids (mask 1 = the assistant must learn to write this id):")
    names = {i: t for t, i in tok.special.items()}
    for i, (t, m) in enumerate(zip(ids, mask)):
        piece = names.get(t) or tok.vocab[t].decode("utf-8", errors="backslashreplace")
        print(f"   {i:>2}  id {t:>4}  {piece!r:<16} mask {m}")
    print(f"   ids with mask 1: {sum(mask)} of {len(ids)}; the loss looks at {sum(mask)} of the {len(ids) - 1} next-id guesses")

    base, _ = get_base()
    bigger = grow_vocab(base, CHAT_VOCAB)
    same = bool(torch.equal(bigger.tok_emb.weight[:1025], base.tok_emb.weight))
    print(f"\nthe token table grows from {base.cfg.vocab_size:,} to {bigger.cfg.vocab_size:,} rows: {base.count_params():,} -> {bigger.count_params():,} learned numbers")
    print(f"the first 1,025 rows are unchanged: {same}; the 3 new rows start small and random (spread {bigger.tok_emb.weight[1025:].std().item():.3f})")

    examples = sft_examples()
    rows = [encode_chat(tok, q, a) for q, a in examples]
    lengths = [len(r[0]) for r in rows]
    answer_ids = sum(sum(r[1]) for r in rows)
    print(f"\nthe fine-tuning set: {len(examples)} conversations, {sum(lengths):,} ids in all, {answer_ids:,} of them answer ids ({answer_ids / sum(lengths):.0%})")
    print(f"   shortest {min(lengths)} ids, longest {max(lengths)} ids (the model reads at most 64 at once), average {sum(lengths) / len(lengths):.1f}")
    kinds = {}
    for it in all_items():
        kinds.setdefault(it["kind"], {}).setdefault(it["split"], 0)
        kinds[it["kind"]][it["split"]] += 1
    print("questions by kind and split (train = used for fine-tuning, rl = reward practice only, test = never used for training):")
    for kind, per in kinds.items():
        print(f"   {kind:<8}" + "".join(f"{s} {n:>4}   " for s, n in per.items()))
    save_results("d02_chat_template", {"ids": ids, "mask": mask, "params_before": base.count_params(), "params_after": bigger.count_params(),
                                       "examples": len(examples), "ids_total": sum(lengths), "answer_ids": answer_ids, "longest": max(lengths), "kinds": kinds})


if __name__ == "__main__":
    run_and_save("d02_chat_template", main)
