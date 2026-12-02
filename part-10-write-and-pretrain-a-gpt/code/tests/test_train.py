"""Tests for train.py: accumulation, clipping, learning, checkpoint resume and the compute rule."""
import pytest
import torch
import torch.nn.functional as F

from gpt_lab.compute import format_duration, seconds_needed, train_flops
from gpt_lab.config import PRESETS
from gpt_lab.model import GPT
from gpt_lab.train import RunConfig, train

SHORT = dict(max_steps=30, warmup=5, eval_every=15, ckpt_every=15, quiet=True)


def flat_grad(model):
    return torch.cat([p.grad.flatten() for p in model.parameters()])


def test_accumulation_matches_one_big_batch():
    torch.manual_seed(0)
    model = GPT(PRESETS["lab_tiny"])
    x, y = torch.randint(0, 1025, (8, 32)), torch.randint(0, 1025, (8, 32))
    F.cross_entropy(model(x).view(-1, 1025), y.view(-1)).backward()
    big = flat_grad(model).clone()
    model.zero_grad(set_to_none=True)
    for part in (slice(0, 4), slice(4, 8)):
        (F.cross_entropy(model(x[part]).view(-1, 1025), y[part].reshape(-1)) / 2).backward()
    assert torch.allclose(big, flat_grad(model), atol=1e-6)


def test_clipping_caps_the_norm():
    torch.manual_seed(0)
    model = GPT(PRESETS["lab_tiny"])
    x, y = torch.randint(0, 1025, (8, 32)), torch.randint(0, 1025, (8, 32))
    F.cross_entropy(model(x).view(-1, 1025), y.view(-1)).backward()
    before = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1).item()
    assert before > 0.1
    assert flat_grad(model).norm().item() == pytest.approx(0.1, rel=1e-4)


def test_a_short_run_starts_at_ln_vocab_and_learns():
    h = train(PRESETS["lab_tiny"], RunConfig(run_name="t", **SHORT))
    first, last = h["eval"][0], h["eval"][-1]
    assert abs(first["train_loss"] - 6.93) < 0.1
    assert last["train_loss"] < first["train_loss"] - 0.5
    assert h["ids_per_step"] == 8 * 2 * 64


def test_resume_gives_the_same_numbers(tmp_path):
    cfg = PRESETS["lab_tiny"]
    a = train(cfg, RunConfig(run_name="a", out_dir=str(tmp_path / "a"), **SHORT))
    train(cfg, RunConfig(run_name="b", out_dir=str(tmp_path / "b"), stop_at=15, **SHORT))
    b = train(cfg, RunConfig(run_name="b", out_dir=str(tmp_path / "b"), resume_from=str(tmp_path / "b" / "ckpt_00015.pt"), **SHORT))
    a_loss = {r["step"]: r["loss"] for r in a["train"]}
    assert all(abs(a_loss[r["step"]] - r["loss"]) < 1e-9 for r in b["train"]) and len(b["train"]) == 15


def test_logs_and_checkpoints_are_written(tmp_path):
    train(PRESETS["lab_tiny"], RunConfig(run_name="t", out_dir=str(tmp_path), **SHORT))
    names = {p.name for p in tmp_path.iterdir()}
    assert {"train_log.csv", "eval_log.csv", "ckpt_00000.pt", "ckpt_00015.pt", "ckpt_00030.pt"} <= names
    assert len((tmp_path / "train_log.csv").read_text().splitlines()) == 31   # header + 30 steps


def test_compute_rule():
    assert train_flops(50e6, 1e9) == 3e17
    assert seconds_needed(3e17, 100e12) == 3000
    assert format_duration(3000) == "50.0 minutes"


def test_a_run_of_bad_data_makes_the_loss_jump_and_recover():
    h = train(PRESETS["lab_tiny"], RunConfig(run_name="s", max_steps=40, warmup=5, eval_every=40, ckpt_every=40, quiet=True, spike_step=20, spike_length=2))
    loss = {r["step"]: r["loss"] for r in h["train"]}
    assert loss[21] > 6 and loss[22] > 6                        # steps 21 and 22 (counting from 1) used random targets
    assert loss[19] < 6.5 and loss[25] < loss[21]               # the steps around them are normal
