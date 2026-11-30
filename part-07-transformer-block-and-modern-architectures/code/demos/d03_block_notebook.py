"""d03_block_notebook.py - one block writes two notes into the shared notebook, and a stack keeps adding.

What it does
    Builds a small block with random numbers, checks that new notebook = old notebook + attention note + feed-forward note,
    then stacks 8 blocks and prints the typical size (RMS) of the notebook after each block.

What it needs
    PyTorch.

What to expect
    "identical: True" for the sum check; the printed sizes grow slowly from block to block because each block only adds a note
    (pre-norm: the notebook itself is not normalized, only the copy each sub-layer reads).
"""
import torch

from block_lab.block import TransformerBlock
from block_lab.config import GPTConfig
from block_lab.report import save_results


def main():
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=64, d_model=32, n_layers=8, n_heads=4, n_kv_heads=2, d_hidden=88)
    x = torch.randn(1, 6, cfg.d_model)                      # 6 tokens, each a vector of 32 numbers
    block = TransformerBlock(cfg)
    attn_note, ffn_note, new_stream = block.notes(x)
    ok = torch.allclose(new_stream, x + attn_note + ffn_note, atol=1e-6)
    print(f"notebook shape in and out: {tuple(x.shape)} -> {tuple(new_stream.shape)}")
    print(f"new notebook = old notebook + attention note + feed-forward note, identical: {ok}")
    sizes = [x.pow(2).mean().sqrt().item()]
    stream = x
    for layer in range(cfg.n_layers):
        stream = TransformerBlock(cfg)(stream)              # a fresh random block each time
        sizes.append(stream.pow(2).mean().sqrt().item())
    print("typical size (RMS) of the notebook: start " + f"{sizes[0]:.3f}")
    for i, s in enumerate(sizes[1:], 1):
        print(f"  after block {i}: {s:.3f}")
    save_results("d03_block_notebook", dict(identical=ok, sizes=sizes))


if __name__ == "__main__":
    main()
