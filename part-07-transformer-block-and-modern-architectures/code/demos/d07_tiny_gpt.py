"""d07_tiny_gpt.py - a whole small GPT: count its numbers, check the peek test, train it for a moment, and let it write.

What it does
    Builds a GPT with 2 blocks (RMSNorm, causal attention with shared key-value heads, SwiGLU), compares the real count of its learned numbers
    with the formula of count_params.py, runs the peek test (changing a later token must not change earlier outputs), trains it for 300
    steps on one short sentence repeated, and then writes new characters from a prompt (always taking the highest score).

What it needs
    PyTorch. A laptop CPU is enough; the run takes a few seconds.

What to expect
    Counts equal (formula + the learned position table, 54,288 numbers); "peek test passed: True"; the loss falls from about 3.1 (step 0)
    to about 0.04 (step 300); the model continues the sentence it was trained on. A model this small learns one sentence by heart, so
    the low loss shows that the pieces train together, not that the model has learned language.
"""
import torch
import torch.nn.functional as F

from block_lab.config import GPTConfig
from block_lab.count_params import count_from_config
from block_lab.gpt import GPT
from block_lab.report import save_results

TEXT = "the animal stayed home because it was tired. "


def main():
    torch.manual_seed(0)
    chars = sorted(set(TEXT))
    stoi = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in TEXT * 20])
    cfg = GPTConfig(vocab_size=len(chars), max_seq=32, d_model=48, n_layers=2, n_heads=4, n_kv_heads=2, d_hidden=128)
    model = GPT(cfg)
    real = model.count_params()
    formula = count_from_config(cfg.hf_dict())["total"] + cfg.max_seq * cfg.d_model
    print(f"vocabulary: {len(chars)} characters; d_model {cfg.d_model}, {cfg.n_layers} blocks, {cfg.n_heads} query heads, {cfg.n_kv_heads} key-value heads")
    print(f"learned numbers, counted in the model: {real:,}")
    print(f"learned numbers, from the formula + position table ({cfg.max_seq} x {cfg.d_model} = {cfg.max_seq * cfg.d_model:,}): {formula:,}   equal: {real == formula}")
    idx = data[:16].unsqueeze(0)
    changed = idx.clone()
    changed[0, -1] = (changed[0, -1] + 1) % len(chars)
    with torch.no_grad():
        a, b = model(idx), model(changed)
    peek = torch.allclose(a[:, :-1], b[:, :-1], atol=1e-6) and not torch.allclose(a[:, -1], b[:, -1])
    print(f"peek test (change the last token: earlier outputs stay, the last one moves) passed: {peek}")
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    losses = []
    for step in range(301):
        starts = torch.randint(0, len(data) - cfg.max_seq - 1, (16,))
        xb = torch.stack([data[s:s + cfg.max_seq] for s in starts])
        yb = torch.stack([data[s + 1:s + cfg.max_seq + 1] for s in starts])
        loss = F.cross_entropy(model(xb).reshape(-1, cfg.vocab_size), yb.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0:
            losses.append((step, loss.item()))
            print(f"  step {step:3d}  loss {loss.item():.4f}")
    prompt = "the animal "
    out = model.generate(torch.tensor([[stoi[c] for c in prompt]]), 34)[0].tolist()
    text = "".join(chars[i] for i in out)
    print(f"prompt {prompt!r} -> {text!r}")
    save_results("d07_tiny_gpt", dict(real=real, formula=formula, peek=peek, losses=losses, text=text))


if __name__ == "__main__":
    main()
