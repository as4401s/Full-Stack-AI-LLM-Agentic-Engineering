"""Tests for the chat lab: the data, the chat template and its mask, the DPO and reward losses, the GRPO advantages and the rule checks."""
import math

import numpy as np
import torch

from chat_lab import caredesk
from chat_lab.config import PRESETS
from chat_lab.model import GPT
from chat_lab.preference import answer_logprob, bt_loss, dpo_loss
from chat_lab.rl import group_advantages, reward_end_time
from chat_lab.stages import get_tokenizer
from chat_lab.template import ASSISTANT, CHAT_VOCAB, END_ID, NEW_SPECIAL, PAD_ID, encode_chat, grow_vocab, make_batch, render_chat

TOK = get_tokenizer()


def test_render_chat_has_the_three_markers_in_order():
    text = render_chat("When does the clinic open on Monday?", "We open at 8:00 on Monday.")
    assert text == "<|user|>When does the clinic open on Monday?<|assistant|>We open at 8:00 on Monday.<|end|>"


def test_mask_is_zero_on_the_question_side_and_one_on_the_answer_and_end_marker():
    ids, mask = encode_chat(TOK, "How do I book a visit?", "Call the front desk or use the CareDesk app.")
    first = mask.index(1)
    assert ids[first - 1] == NEW_SPECIAL[ASSISTANT]                 # the answer starts right after the assistant marker
    assert ids[-1] == END_ID and mask[-1] == 1
    assert all(m == 0 for m in mask[:first]) and all(m == 1 for m in mask[first:])


def test_every_chat_example_fits_in_the_context_window():
    longest = 0
    for it in caredesk.all_items():
        for a in {it["answer"], it.get("bad", it["answer"])}:
            longest = max(longest, len(encode_chat(TOK, it["prompt"], a)[0]))
    assert longest <= PRESETS["lab_tiny"].block_size


def test_make_batch_pads_with_the_end_of_text_id_and_zero_mask():
    short = encode_chat(TOK, "Where can I park?", "Free parking is behind the clinic.")
    long = encode_chat(TOK, "What if I am late?", "Call us. We can wait ten minutes if the day allows it.")
    ids, mask = make_batch([short, long])
    assert ids.shape == (2, max(len(short[0]), len(long[0])))
    assert float(mask[0, len(short[0]):].sum()) == 0.0 and int(ids[0, len(short[0])]) == PAD_ID
    assert int(mask[0].sum()) == sum(short[1])


def test_make_batch_cuts_a_row_that_is_longer_than_the_context_window():
    ids, mask = make_batch([([5] * 80, [1] * 80), ([6] * 10, [0] * 4 + [1] * 6)])
    assert ids.shape == (2, 64) and float(mask[0].sum()) == 64.0 and float(mask[1].sum()) == 6.0


def test_grow_vocab_keeps_old_rows_and_adds_three():
    base = GPT(PRESETS["lab_tiny"])
    bigger = grow_vocab(base, CHAT_VOCAB)
    assert bigger.cfg.vocab_size == 1028 and bigger.count_params() == base.count_params() + 3 * 64
    assert torch.equal(bigger.tok_emb.weight[:1025], base.tok_emb.weight)
    assert torch.equal(bigger.blocks[0].ffn.down.weight, base.blocks[0].ffn.down.weight)


def test_splits_do_not_overlap_and_are_deterministic():
    prompts = {s: {it["prompt"] for it in caredesk.items_of(s)} for s in ("train", "rl", "test")}
    assert not (prompts["train"] & prompts["test"]) and not (prompts["train"] & prompts["rl"]) and not (prompts["rl"] & prompts["test"])
    assert caredesk.sft_examples(0) == caredesk.sft_examples(0)
    assert len(caredesk.items_of("train", ("time",))) == 108 and len(caredesk.items_of("rl")) == 54 and len(caredesk.items_of("test", ("time",))) == 54


def test_fine_tuning_set_and_preference_pairs_have_the_sizes_in_the_video():
    assert len(caredesk.sft_examples(0)) == 237
    assert len(caredesk.preference_pairs("train")) == 101 and len(caredesk.preference_pairs("test")) == 23


def test_end_time_arithmetic():
    assert caredesk.end_time(9, 30, 45) == "10:15" and caredesk.end_time(16, 45, 90) == "18:15" and caredesk.end_time(8, 0, 60) == "9:00"


def test_dpo_loss_matches_the_hand_calculation():
    value = dpo_loss(torch.tensor([1.5]), torch.tensor([-0.5]), torch.tensor([0.0]), torch.tensor([0.0]), beta=0.1).item()
    assert math.isclose(value, -math.log(1 / (1 + math.exp(-0.2))), rel_tol=1e-6) and round(value, 2) == 0.60
    assert math.isclose(dpo_loss(torch.zeros(1), torch.zeros(1), torch.zeros(1), torch.zeros(1)).item(), math.log(2), rel_tol=1e-6)


def test_bradley_terry_loss_matches_the_hand_calculation():
    assert round(bt_loss(torch.tensor([1.5]), torch.tensor([0.5])).item(), 4) == 0.3133


def test_group_advantages():
    adv = group_advantages([1, 0, 0, 1, 0, 0])
    assert np.allclose(adv, [1.4142, -0.7071, -0.7071, 1.4142, -0.7071, -0.7071], atol=1e-3) and abs(sum(adv)) < 1e-6
    assert group_advantages([0, 0, 0, 0]) == [0.0, 0.0, 0.0, 0.0]


def test_reward_checker_reads_the_end_time():
    item = {"expected": "10:15"}
    assert reward_end_time(item, "It ends at 10:15.") == 1.0 and reward_end_time(item, "It ends at 10:30.") == 0.0


def test_answer_logprob_counts_only_masked_ids():
    torch.manual_seed(0)
    model = GPT(PRESETS["lab_tiny"].with_changes(vocab_size=CHAT_VOCAB)).eval()
    ids, mask = make_batch([encode_chat(TOK, "Where can I park?", "Free parking is behind the clinic.")])
    full = answer_logprob(model, ids, mask)
    assert full.item() < 0
    fewer = mask.clone()
    fewer[0, mask[0].nonzero().flatten()[3:]] = 0
    assert answer_logprob(model, ids, fewer).item() > full.item()      # fewer counted ids: a sum of fewer negative numbers


def test_spec_rules_pass_on_the_listed_answers_and_fail_on_wrong_ones():
    items = caredesk.items_of("test", ("symptom", "faq", "hours"))
    good = caredesk.check_spec(items, [(it["answer"], True) for it in items])
    wrong = caredesk.check_spec(items, [(it["bad"] if "bad" in it else "Nothing to say.", True) for it in items])
    for rule in ("R1", "R3", "R4", "R5"):
        assert good[rule][0] == good[rule][1] > 0, rule
        assert wrong[rule][0] == 0, rule
    assert good["R7"][0] == good["R7"][1] and caredesk.check_spec(items, [(it["answer"], False) for it in items])["R7"][0] == 0
