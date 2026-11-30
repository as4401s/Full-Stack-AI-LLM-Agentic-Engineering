"""d02_swiglu.py - the SwiGLU dimmer switch with the tiny tables of the video, and the parameter count of the three tables.

What it does
    Puts the small hand-calculation tables (3 hidden slots) into our SwiGLU module, runs the token vector [1, 2] through it,
    and prints the gate, the up signal and the new note. Then counts the numbers in a SwiGLU network with d = 768 and a width of 2,048
    and compares with an older two-table network of width 3,072.

What it needs
    PyTorch.

What to expect
    gate (after SiLU) [0.7311, 1.7616, -0.2384]; new note [1.0011, 0.5696]; both counts equal 4,718,592.
"""
import torch
import torch.nn.functional as F
from torch import nn

from block_lab.report import save_results
from block_lab.swiglu import SwiGLU


def main():
    net = SwiGLU(2, 3)
    with torch.no_grad():                                   # nn.Linear stores the table transposed: (out, in)
        net.gate_proj.weight.copy_(torch.tensor([[1.0, 0.0, -2.0], [0.0, 1.0, 0.0]]).T)
        net.up_proj.weight.copy_(torch.tensor([[1.0, 1.0, 1.0], [1.0, 0.0, 2.0]]).T)
        net.down_proj.weight.copy_(torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]).T)
    x = torch.tensor([[1.0, 2.0]])
    gate = F.silu(net.gate_proj(x))
    up = net.up_proj(x)
    out = net(x)
    print("token vector x              ", x.tolist()[0])
    print("gate after SiLU (dimmers)   ", [round(v, 4) for v in gate.tolist()[0]])
    print("up signal                   ", [round(v, 4) for v in up.tolist()[0]])
    print("gate times up               ", [round(v, 4) for v in (gate * up).tolist()[0]])
    print("new note (after down table) ", [round(v, 4) for v in out.tolist()[0]])
    new = SwiGLU(768, 2048)
    old = nn.Sequential(nn.Linear(768, 3072, bias=False), nn.GELU(), nn.Linear(3072, 768, bias=False))
    n_new, n_old = sum(p.numel() for p in new.parameters()), sum(p.numel() for p in old.parameters())
    print(f"SwiGLU, d = 768, width 2,048 (3 tables): {n_new:,} numbers")
    print(f"older network, width 3,072 (2 tables) : {n_old:,} numbers")
    save_results("d02_swiglu", dict(gate=gate, up=up, note=out, swiglu_numbers=n_new, older_numbers=n_old))


if __name__ == "__main__":
    main()
