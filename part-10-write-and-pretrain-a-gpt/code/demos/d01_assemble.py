"""Demo 1 - assemble the GPT: embeddings, N blocks, a final norm and an output table that shares the input table.

What it does: builds the lab model, lists every group of learned numbers with its shape, checks that the count equals the formula from
config.py, shows weight tying (the output table IS the input table), measures the first loss (about ln of the vocabulary size) and
counts the learned numbers of the 30 and 50 million parameter sizes with and without tying.
What it needs: PyTorch.
What to expect: 270,976 learned numbers for the lab model (336,576 without tying); a first loss of about 6.94 (ln 1025 = 6.93);
about 30.4 million and 49.0 million for the two bigger sizes.
Run it: python -m demos.d01_assemble
"""
import math

import torch
import torch.nn.functional as F

from gpt_lab.config import PRESETS, formula_params
from gpt_lab.data import Batcher, load_streams
from gpt_lab.model import GPT
from gpt_lab.report import run_and_save, save_results
from gpt_lab.train import SHARD_DIR


def main():
    torch.manual_seed(1337)
    cfg = PRESETS["lab_tiny"]
    model = GPT(cfg)
    print(f"the lab model: vocabulary {cfg.vocab_size}, window {cfg.block_size}, width {cfg.d_model}, {cfg.n_layers} blocks, {cfg.n_heads} heads, hidden {cfg.d_hidden}")
    print("\nlearned numbers by part:")
    block = model.blocks[0]
    one_block = sum(p.numel() for p in block.parameters())
    rows = [("input table", model.tok_emb.weight.shape, model.tok_emb.weight.numel()),
            ("position table", model.pos_emb.weight.shape, model.pos_emb.weight.numel()),
            ("block: attention qkv", block.attn.qkv.weight.shape, block.attn.qkv.weight.numel()),
            ("block: attention proj", block.attn.proj.weight.shape, block.attn.proj.weight.numel()),
            ("block: feed-forward gate", block.ffn.gate.weight.shape, block.ffn.gate.weight.numel()),
            ("block: feed-forward up", block.ffn.up.weight.shape, block.ffn.up.weight.numel()),
            ("block: feed-forward down", block.ffn.down.weight.shape, block.ffn.down.weight.numel()),
            ("block: two norms", (2, cfg.d_model), block.norm1.weight.numel() + block.norm2.weight.numel()),
            (f"all {cfg.n_layers} blocks", None, cfg.n_layers * one_block),
            ("final norm", model.final_norm.weight.shape, model.final_norm.weight.numel()),
            ("output table", model.lm_head.weight.shape, 0)]
    for label, shape, count in rows:
        note = "   (the input table again: counted once)" if label == "output table" else ""
        print(f"  {label:26s} {str(tuple(shape)) if shape is not None else '':>14s}  {count:>9,}{note}")
    real = model.count_params()
    formula = formula_params(cfg)
    print(f"\nreal count     : {real:,}")
    print(f"formula count  : {formula['total']:,}   (same: {real == formula['total']})")

    print("\nweight tying:")
    print(f"  output table is the input table object: {model.lm_head.weight is model.tok_emb.weight}  (same memory: {model.lm_head.weight.data_ptr() == model.tok_emb.weight.data_ptr()})")
    untied = GPT(cfg.with_changes(tie_weights=False))
    print(f"  learned numbers tied {real:,}  untied {untied.count_params():,}  saved {untied.count_params() - real:,} ({(untied.count_params() - real) / untied.count_params():.1%})")
    with torch.no_grad():
        model.tok_emb.weight[7] += 1.0                       # change one row of the input table ...
    print(f"  after changing row 7 of the input table, row 7 of the output table changed too: {bool(torch.equal(model.lm_head.weight[7], model.tok_emb.weight[7]))}")
    with torch.no_grad():
        model.tok_emb.weight[7] -= 1.0                       # ... and put it back

    print("\nshapes in a forward pass:")
    batcher = Batcher(load_streams(SHARD_DIR), cfg.block_size, micro_batch=8, seed=0)
    x, y = batcher.get_batch()
    logits = model(x)
    print(f"  ids {tuple(x.shape)} -> scores {tuple(logits.shape)}   (batch, positions, one score per id)")

    print("\nthe first loss, before any learning:")
    losses = []
    for _ in range(20):
        x, y = batcher.get_batch()
        with torch.no_grad():
            losses.append(F.cross_entropy(model(x).view(-1, cfg.vocab_size), y.view(-1)).item())
    first_loss = sum(losses) / len(losses)
    print(f"  mean loss over 20 batches = {first_loss:.4f}   ln({cfg.vocab_size}) = {math.log(cfg.vocab_size):.4f}")

    print("\nthe bigger sizes (counted, not trained):")
    sizes = {}
    for name in ("small_30m", "mid_50m"):
        big = PRESETS[name]
        counted = GPT(big).count_params()
        f = formula_params(big)
        untied_total = f["total"] + big.vocab_size * big.d_model
        sizes[name] = {"params": counted, "untied": untied_total}
        print(f"  {name:10s} width {big.d_model}, {big.n_layers} blocks, vocabulary {big.vocab_size:,}: {counted:,} learned numbers "
              f"(formula {f['total']:,}); without tying {untied_total:,}")
        print(f"             memory for the weights alone in float32: {counted * 4 / 1e6:,.0f} MB")
    save_results("d01_assemble", {"params": real, "untied": untied.count_params(), "first_loss": first_loss, "ln_vocab": math.log(cfg.vocab_size),
                                  "formula": formula, "sizes": sizes})


if __name__ == "__main__":
    run_and_save("d01_assemble", main)
