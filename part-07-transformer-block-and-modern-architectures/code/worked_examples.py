"""worked_examples.py - reproduces every small number calculated by hand in lesson 7.

What it does
    Recomputes, with NumPy and the standard library only, each calculation we do on a calculator in the video: the shared notebook
    (the residual stream), LayerNorm and RMSNorm on [1, 2, 3, 4], the SwiGLU dimmer switch, how many cells each reading rule
    (GPT, BERT, T5, sliding window) uses, grouped-query attention and the memory it saves, a mixture-of-experts router, the number of
    tokens an image or a sound turns into, and the counting of parameters: 12 x d^2 per block, GPT-2 small, and the real
    config.json files of Mistral-7B and Mixtral-8x7B.

What it needs
    NumPy. The three config files in ../data/configs (they are part of this folder).

What to expect
    Run:  python worked_examples.py
    Every line printed here is a number you can also get on a calculator. The saved output is in data/expected_output/worked_examples.txt.
"""
import json
import math
from pathlib import Path

import numpy as np

from block_lab import numpy_blocks as nb
from block_lab.count_params import blocks_estimate, count_from_config, kv_cache_bytes

CONFIG_DIR = Path(__file__).resolve().parents[1] / "data" / "configs"


def load(name):
    """Read one saved config.json from data/configs."""
    return json.loads((CONFIG_DIR / name).read_text(encoding="utf-8"))


def r(values, digits=4):
    """Round a list of numbers for printing."""
    return [round(float(v), digits) for v in values]


def notebook():
    """The residual stream as a shared notebook: every sub-layer adds a note, nothing is overwritten."""
    print("== 1. The shared notebook (the residual stream)")
    stream = np.array([1.0, 2.0, 3.0, 4.0])
    notes = [("block 1 attention", [0.5, -0.5, 0.0, 1.0]), ("block 1 feed-forward", [-1.0, 0.5, 0.5, 0.0]),
             ("block 2 attention", [0.25, 0.25, -0.5, 0.5]), ("block 2 feed-forward", [0.0, -0.25, 0.25, 0.5])]
    print(f"  the notebook starts as the token vector: {stream.tolist()}")
    for name, note in notes:
        stream = stream + np.array(note)
        print(f"  + note of {name}: {note}  -> notebook {stream.tolist()}")
    print("  new notebook = old notebook + note, so the first line of the notebook stays readable all the way")
    print(f"  the slope of x + f(x) is 1 + f'(x): even when f'(x) = 0 the signal passes with factor {1 + 0.0}")
    print(f"  without the shared notebook, a factor 0.9 per layer over 32 layers leaves 0.9^32 = {0.9 ** 32:.4f} of the signal")


def norms():
    """LayerNorm and RMSNorm on [1, 2, 3, 4]."""
    print("\n== 2. LayerNorm versus RMSNorm on [1, 2, 3, 4]")
    x = np.array([1.0, 2.0, 3.0, 4.0])
    mean = x.mean()
    var = ((x - mean) ** 2).mean()
    print(f"  LayerNorm: mean = {mean}, centred = {(x - mean).tolist()}, variance = {var}, standard deviation = {math.sqrt(var):.4f}")
    print(f"             output = centred / {math.sqrt(var):.4f} = {r(nb.layer_norm(x))}")
    ms = (x ** 2).mean()
    print(f"  RMSNorm:   mean of squares = (1 + 4 + 9 + 16) / 4 = {ms}, RMS = sqrt({ms}) = {math.sqrt(ms):.4f}")
    print(f"             output = x / {math.sqrt(ms):.4f} = {r(nb.rms_norm(x))}")
    print(f"  the mean square of the RMSNorm output is {float((nb.rms_norm(x) ** 2).mean()):.4f}: the typical size is 1")
    print(f"  ten times bigger input [10, 20, 30, 40] gives the same output: {r(nb.rms_norm(x * 10))}")
    print("  RMSNorm skips the subtraction of the mean: one step less, and in practice just as steady")


def swiglu():
    """The SwiGLU dimmer switch on a tiny vector, and the parameter count with 8/3 of the width."""
    print("\n== 3. The feed-forward network: SwiGLU as a dimmer switch")
    print("  SiLU(z) = z * sigmoid(z), a smooth dimmer:")
    print("       z    sigmoid(z)    SiLU(z)")
    for z in (-4.0, -2.0, 0.0, 1.0, 2.0, 4.0):
        print(f"  {z:6.1f}    {float(nb.sigmoid(z)):9.4f}   {float(nb.silu(z)):8.4f}")
    x = np.array([1.0, 2.0])
    w_gate = np.array([[1.0, 0.0, -2.0], [0.0, 1.0, 0.0]])
    w_up = np.array([[1.0, 1.0, 1.0], [1.0, 0.0, 2.0]])
    w_down = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    out, gate, up = nb.swiglu(x, w_gate, w_up, w_down)
    print(f"  token vector x = {x.tolist()}; three hidden slots")
    print(f"  gate input  x.gate = {(x @ w_gate).tolist()}  -> SiLU = {r(gate)}   (the third dimmer is almost closed)")
    print(f"  up signal   x.up   = {up.tolist()}")
    print(f"  gate times up      = {r(gate * up)}")
    print(f"  down table gives the new note = {r(out)}")
    d = 768
    old = 2 * d * (4 * d)
    hidden = round(8 * d / 3)
    new = 3 * d * hidden
    print(f"  tables of an older network with width 4d, d = {d}: 2 x {d} x {4 * d} = {old:,}")
    print(f"  SwiGLU with width 8d/3 = {hidden}: 3 x {d} x {hidden} = {new:,}  (both are 8 x d^2 = {8 * d * d:,})")


def reading_rules():
    """How many (listener, speaker) cells each reading rule uses."""
    print("\n== 4. Rounds of discussion: GPT, BERT, T5 and the sliding window")
    n = 4
    print(f"  GPT (decoder-only, left to right), {n} tokens: 1 + 2 + 3 + 4 = {nb.causal_cells(n)} of {n * n} cells")
    print(f"  BERT (encoder-only, reads both ways), {n} tokens: every cell = {n * n} of {n * n}")
    src, tgt = 4, 3
    print(f"  T5 (encoder-decoder), {src} source tokens and {tgt} output tokens: encoder {src * src} + decoder {nb.causal_cells(tgt)} + cross-attention {tgt * src} = "
          f"{src * src + nb.causal_cells(tgt) + tgt * src} cells")
    print(f"  sliding window of 3 on 8 tokens: {nb.window_cells(8, 3)} cells instead of {nb.causal_cells(8)} for the full left-to-right rule")
    n_long, win = 32768, 4096
    full, sliding = nb.causal_cells(n_long), nb.window_cells(n_long, win)
    print(f"  32,768 tokens with a window of 4,096 (the value in the Mistral-7B config): {sliding:,} cells instead of {full:,}  ({full / sliding:.2f} times fewer)")


def grouped_query():
    """Which query head reads which key-value head, and the memory of the saved keys and values."""
    print("\n== 5. Multi-head, grouped-query and multi-query attention (Mistral-7B sizes)")
    cfg = count_from_config(load("mistral_7b_v0.1.json"))
    heads, kv, hd, layers = cfg["n_heads"], cfg["n_kv_heads"], cfg["head_dim"], cfg["n_layers"]
    print(f"  {heads} query heads, {kv} key-value heads, {hd} numbers per head, {layers} blocks")
    groups = {j: [h for h in range(heads) if nb.kv_head_for_query_head(h, heads, kv) == j] for j in range(kv)}
    print(f"  each key-value head is shared by {heads // kv} query heads: kv head 0 serves query heads {groups[0]}, kv head 7 serves {groups[7]}")
    print("  memory for the saved keys and values of ONE token (2 for k and v x blocks x kv heads x head size x 2 bytes in bf16):")
    base = None
    for name, n_kv in (("multi-head (32 kv heads)", 32), ("grouped-query (8 kv heads)", 8), ("multi-query (1 kv head)", 1)):
        per_token = nb.kv_cache_bytes_per_token(layers, n_kv, hd)
        total = per_token * 32768
        base = base or per_token
        print(f"    {name:<28}{per_token:>9,} bytes per token = {per_token / 1024:>5.0f} KiB; 32,768 tokens = {total / 2 ** 30:5.2f} GiB;  {base / per_token:4.0f}x smaller than multi-head")
    per_token, total = kv_cache_bytes(cfg, 32768)
    assert per_token == nb.kv_cache_bytes_per_token(layers, kv, hd)
    d = cfg["d_model"]
    mha_attn, gqa_attn = 4 * d * d, cfg["per_layer"]["attention"]
    print(f"  attention tables of one block: multi-head {mha_attn:,} vs grouped-query {gqa_attn:,}  (the k and v tables shrink 4 times)")
    print(f"  over {layers} blocks the grouped-query version holds {layers * (mha_attn - gqa_attn):,} fewer learned numbers")
    print("  think slide: 32 / 8 = 4, so 8 shared key-value heads need a quarter of the memory of 32")


def router():
    """A mixture-of-experts router, and total versus active parameters of Mixtral-8x7B."""
    print("\n== 6. Mixture of experts: the router, total and active")
    scores = [2.0, 0.5, 1.0, -1.0]
    idx, shares = nb.top_k_router(scores, 2)
    print(f"  router scores for one token over 4 experts: {scores}")
    print(f"  top 2 experts: {idx.tolist()} with scores {[scores[i] for i in idx]}")
    print(f"  softmax over the two scores: e^2 = {math.exp(2.0):.4f}, e^1 = {math.exp(1.0):.4f}, shares = {r(shares)}  (add up to {shares.sum():.0f})")
    e0, e2 = np.array([1.0, 0.0]), np.array([0.0, 2.0])
    print(f"  expert 0 answers {e0.tolist()}, expert 2 answers {e2.tolist()}; blend = {shares[0]:.4f} x {e0.tolist()} + {shares[1]:.4f} x {e2.tolist()} = {r(shares[0] * e0 + shares[1] * e2)}")
    mix = count_from_config(load("mixtral_8x7b_v0.1.json"))
    d, hidden = mix["d_model"], mix["hidden"]
    one_expert = 3 * d * hidden
    print(f"  Mixtral-8x7B: one expert = 3 x {d:,} x {hidden:,} = {one_expert:,} numbers; 8 experts = {8 * one_expert:,} in each block")
    print(f"  total learned numbers  = {mix['total']:,}  (about {mix['total'] / 1e9:.1f} billion)")
    print(f"  active for one token   = {mix['active']:,}  (about {mix['active'] / 1e9:.1f} billion, only 2 of 8 experts per block)")
    print(f"  active share = {100 * mix['active'] / mix['total']:.1f} percent of the total")


def tokens_from_pictures_and_sound():
    """How many tokens an image and a sound clip turn into."""
    print("\n== 7. Pictures and sound as tokens (overview)")
    side, patch = 224, 16
    per_side = side // patch
    print(f"  a {side} x {side} picture cut into {patch} x {patch} patches: {per_side} x {per_side} = {per_side * per_side} patches = {per_side * per_side} tokens")
    print(f"  one patch holds {patch} x {patch} x 3 colours = {patch * patch * 3} numbers; a table maps them to the width of the notebook")
    seconds, frames_per_second = 30, 100
    frames = seconds * frames_per_second
    print(f"  {seconds} seconds of sound at {frames_per_second} frames per second: {frames:,} frames; a convolution with stride 2 halves it: {frames // 2:,} tokens")


def counting():
    """Counting parameters: 12 d^2 per block, GPT-2 small, Mistral-7B."""
    print("\n== 8. Counting parameters")
    d, layers = 768, 12
    per_layer, blocks = blocks_estimate(d, layers)
    print(f"  attention: 4 tables of d x d = 4 x {d}^2 = {4 * d * d:,}")
    print(f"  feed-forward: 8 x d^2 = {8 * d * d:,}")
    print(f"  one block: 12 x {d}^2 = 12 x {d * d:,} = {per_layer:,}  (about {per_layer / 1e6:.1f} million)")
    print(f"  {layers} blocks: {layers} x {per_layer:,} = {blocks:,}  (about {blocks / 1e6:.0f} million) before the embeddings")
    emb, pos = 50257 * d, 1024 * d
    print(f"  token embedding 50,257 x {d} = {emb:,}; positions 1,024 x {d} = {pos:,}")
    print(f"  estimate for the whole model: {blocks + emb + pos:,}")
    gpt2 = count_from_config(load("gpt2_small.json"))
    print(f"  GPT-2 small counted exactly from its config (with biases and norms): {gpt2['total']:,}  (the estimate is {100 * (gpt2['total'] - blocks - emb - pos) / gpt2['total']:.2f} percent short)")
    mis = count_from_config(load("mistral_7b_v0.1.json"))
    pl = mis["per_layer"]
    print(f"  Mistral-7B-v0.1 from its config.json: one block = attention {pl['attention']:,} + feed-forward {pl['feed-forward']:,} + norms {pl['normalization']:,} = {sum(pl.values()):,}")
    print(f"    {mis['n_layers']} blocks = {mis['parts']['blocks']:,};  embedding {mis['parts']['token embedding']:,};  output table {mis['parts']['output table']:,};  final norm {mis['parts']['final normalization']:,}")
    print(f"    total = {mis['total']:,}  (7.24 billion); the {mis['n_layers']} blocks hold {100 * mis['parts']['blocks'] / mis['total']:.1f} percent of it")
    print(f"    one block = {sum(pl.values()) / mis['d_model'] ** 2:.2f} x d^2 (12 x d^2 is the rule for plain multi-head attention and a 4d feed-forward network)")


def answers():
    """The answers to the four pause-and-try slides and the lab question."""
    print("\n== 9. Pause and try it: the answers")
    x = np.array([3.0, 4.0])
    ms = (x ** 2).mean()
    print(f"  RMSNorm of [3, 4]: mean of squares = (9 + 16) / 2 = {ms}, RMS = sqrt({ms}) = {math.sqrt(ms):.4f}, output = {r(nb.rms_norm(x))}")
    print(f"  8 shared key-value heads against 32: 32 / 8 = {32 // 8} times less memory for the saved keys and values")
    d, layers = 512, 6
    per_layer, blocks = blocks_estimate(d, layers)
    print(f"  d = {d}, {layers} blocks: 12 x {d}^2 = {per_layer:,} per block, {layers} blocks = {blocks:,}  (about {blocks / 1e6:.1f} million)")
    idx, shares = nb.top_k_router([2.0, 0.5, 1.0, -1.0], 1)
    print(f"  router scores [2, 0.5, 1, -1] with top 1 instead of top 2: expert {idx.tolist()[0]} gets share {float(shares[0]):.0f} (softmax over a single score is 1)")
    lab = count_from_config(load("lab_config.json"))
    pl = lab["per_layer"]
    print(f"  lab config (d {lab['d_model']:,}, {lab['n_layers']} blocks, {lab['n_heads']} heads): one block = {pl['attention']:,} + {pl['feed-forward']:,} + {pl['normalization']:,} = {sum(pl.values()):,}")
    print(f"    blocks {lab['parts']['blocks']:,}; embedding {lab['parts']['token embedding']:,}; output table {lab['parts']['output table']:,}; total {lab['total']:,} "
          f"(the blocks hold {100 * lab['parts']['blocks'] / lab['total']:.1f} percent)")


def main():
    notebook()
    norms()
    swiglu()
    reading_rules()
    grouped_query()
    router()
    tokens_from_pictures_and_sound()
    counting()
    answers()


if __name__ == "__main__":
    main()
