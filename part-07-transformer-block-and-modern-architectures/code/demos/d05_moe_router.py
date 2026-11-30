"""d05_moe_router.py - a mixture of experts: which experts each token picks, the shares, total versus active numbers.

What it does
    Builds a small mixture of experts (4 experts, the best 2 for each token), sends 6 random tokens through it and prints the experts
    each token picked and their shares. Checks one token by hand (blend of two expert answers). Counts all learned numbers (total)
    and the numbers one token really uses (active).

What it needs
    PyTorch.

What to expect
    Every row of shares adds up to 1; "manual blend identical: True"; total and active counts with their ratio.
"""
import torch

from block_lab.moe import MoE
from block_lab.report import save_results


def main():
    torch.manual_seed(1)
    d, hidden, n_experts, k = 16, 24, 4, 2
    moe = MoE(d, hidden, n_experts, k)
    x = torch.randn(1, 6, d)
    out, picked, shares = moe(x, return_routing=True)
    print(f"{n_experts} experts, each token uses its best {k}")
    for t in range(6):
        pairs = ", ".join(f"expert {e} ({s:.4f})" for e, s in zip(picked[0, t].tolist(), shares[0, t].tolist()))
        print(f"  token {t}: {pairs}   shares add up to {shares[0, t].sum().item():.0f}")
    t = 0
    manual = sum(shares[0, t, i] * moe.experts[int(picked[0, t, i])](x[0, t]) for i in range(k))
    same = torch.allclose(manual, out[0, t], atol=1e-6)
    print(f"token 0 by hand: share x answer of the first expert + share x answer of the second, manual blend identical: {same}")
    total = sum(p.numel() for p in moe.parameters())
    one_expert = sum(p.numel() for p in moe.experts[0].parameters())
    active = moe.router.weight.numel() + k * one_expert
    print(f"learned numbers: total {total:,} (router {moe.router.weight.numel():,} + {n_experts} experts x {one_expert:,})")
    print(f"learned numbers used by one token: {active:,}  ({100 * active / total:.1f} percent of the total)")
    save_results("d05_moe_router", dict(experts=picked, shares=shares, manual_identical=same, total=total, active=active))


if __name__ == "__main__":
    main()
