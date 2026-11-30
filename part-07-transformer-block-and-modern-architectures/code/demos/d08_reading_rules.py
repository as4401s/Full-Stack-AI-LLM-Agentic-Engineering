"""d08_reading_rules.py - which cells each reading rule fills: GPT, BERT, T5 and a sliding window (NumPy only).

What it does
    Prints a small grid for each rule (rows listen, columns are listened to; X = allowed) and counts the cells. Then counts the cells for
    a long text with and without a sliding window.

What it needs
    NumPy.

What to expect
    GPT: 10 of 16 cells; BERT: 16 of 16; T5: encoder 16 + decoder 6 + cross-attention 12 = 34; window of 3 on 8 tokens: 21 of 36.
"""
import numpy as np

from block_lab import numpy_blocks as nb


def grid(mask):
    """Draw a boolean table as text: X where a listener may read a speaker, a dot elsewhere."""
    return "\n".join("    " + " ".join("X" if v else "." for v in row) for row in mask)


def main():
    n = 4
    gpt = np.tril(np.ones((n, n), dtype=bool))
    print(f"GPT (left to right), {n} tokens: {int(gpt.sum())} of {n * n} cells\n{grid(gpt)}")
    bert = np.ones((n, n), dtype=bool)
    print(f"BERT (both ways), {n} tokens: {int(bert.sum())} of {n * n} cells\n{grid(bert)}")
    tgt, src = 3, 4
    dec = np.tril(np.ones((tgt, tgt), dtype=bool))
    cross = np.ones((tgt, src), dtype=bool)
    print(f"T5: encoder {src}x{src} = {src * src}, decoder {tgt} tokens left to right = {int(dec.sum())}, cross-attention {tgt}x{src} = {int(cross.sum())}; total {src * src + int(dec.sum()) + int(cross.sum())}")
    print("  decoder\n" + grid(dec) + "\n  cross-attention (decoder rows read encoder columns)\n" + grid(cross))
    win = np.array([[(j <= i) and (i - j < 3) for j in range(8)] for i in range(8)])
    print(f"sliding window of 3 on 8 tokens: {int(win.sum())} of {nb.causal_cells(8)} left-to-right cells\n{grid(win)}")
    assert int(win.sum()) == nb.window_cells(8, 3) == 21
    n_long, w = 32768, 4096
    print(f"32,768 tokens: full left-to-right {nb.causal_cells(n_long):,} cells; window of 4,096 {nb.window_cells(n_long, w):,} cells")


if __name__ == "__main__":
    main()
