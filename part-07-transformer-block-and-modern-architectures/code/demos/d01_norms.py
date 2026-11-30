"""d01_norms.py - our LayerNorm and RMSNorm against PyTorch's own, on [1, 2, 3, 4].

What it does
    Runs our two small modules (block_lab/norms.py) and PyTorch's built-in LayerNorm and RMSNorm on the vector [1, 2, 3, 4],
    prints the outputs next to the hand calculation of the video, and shows that a ten times bigger input gives the same RMSNorm output.

What it needs
    PyTorch (version 2.4 or newer has torch.nn.RMSNorm).

What to expect
    RMSNorm output about [0.3651, 0.7303, 1.0954, 1.4606]; LayerNorm output about [-1.3416, -0.4472, 0.4472, 1.3416]; differences of 0.
"""
import torch

from block_lab.norms import LayerNorm, RMSNorm
from block_lab.report import save_results


def main():
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    ours_ln, ours_rms = LayerNorm(4, eps=1e-5), RMSNorm(4, eps=1e-5)
    ref_ln, ref_rms = torch.nn.LayerNorm(4, eps=1e-5), torch.nn.RMSNorm(4, eps=1e-5)
    a, b = ours_ln(x), ref_ln(x)
    c, d = ours_rms(x), ref_rms(x)
    print("input                    ", x.tolist()[0])
    print("our LayerNorm            ", [round(v, 4) for v in a.tolist()[0]])
    print("torch.nn.LayerNorm       ", [round(v, 4) for v in b.tolist()[0]])
    print("our RMSNorm              ", [round(v, 4) for v in c.tolist()[0]])
    print("torch.nn.RMSNorm         ", [round(v, 4) for v in d.tolist()[0]])
    print(f"largest difference, LayerNorm: {(a - b).abs().max().item():.2e}   RMSNorm: {(c - d).abs().max().item():.2e}")
    big = ours_rms(x * 10)
    print("RMSNorm of 10 x input    ", [round(v, 4) for v in big.tolist()[0]], "(the same output: the size of the input is removed)")
    print(f"mean square of the RMSNorm output: {c.pow(2).mean().item():.4f}")
    save_results("d01_norms", dict(layer_norm=a, rms_norm=c, rms_norm_of_ten_times=big))


if __name__ == "__main__":
    main()
