"""Tests for model.py and config.py: shapes, causality, weight tying, parameter count, first loss and the optimizer groups."""
import math

import pytest
import torch
import torch.nn.functional as F

from gpt_lab.config import PRESETS, formula_params
from gpt_lab.model import GPT


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return GPT(PRESETS["lab_tiny"])


def test_output_shape(model):
    ids = torch.randint(0, 1025, (3, 20))
    assert model(ids).shape == (3, 20, 1025)


def test_the_future_does_not_change_the_past(model):
    model.eval()
    ids = torch.randint(0, 1025, (1, 12))
    other = ids.clone()
    other[0, 8:] = (other[0, 8:] + 5) % 1025                          # change only the last four ids
    a, b = model(ids), model(other)
    assert torch.allclose(a[:, :8], b[:, :8], atol=1e-6)              # earlier positions are unchanged
    assert not torch.allclose(a[:, 8:], b[:, 8:])


def test_weight_tying_shares_one_table(model):
    assert model.lm_head.weight is model.tok_emb.weight
    untied = GPT(PRESETS["lab_tiny"].with_changes(tie_weights=False))
    assert untied.count_params() - model.count_params() == 1025 * 64


def test_parameter_count_equals_the_formula(model):
    assert model.count_params() == formula_params(PRESETS["lab_tiny"])["total"] == 270_976


def test_formula_for_the_bigger_sizes():
    assert formula_params(PRESETS["mid_50m"])["total"] == 49_031_680
    assert 30_000_000 < formula_params(PRESETS["small_30m"])["total"] < 31_000_000


def test_first_loss_is_about_ln_vocabulary(model):
    ids = torch.randint(0, 1025, (16, 64))
    targets = torch.randint(0, 1025, (16, 64))
    with torch.no_grad():
        loss = F.cross_entropy(model(ids).view(-1, 1025), targets.view(-1)).item()
    assert abs(loss - math.log(1025)) < 0.1


def test_optimizer_decays_matrices_but_not_norm_weights(model):
    opt = model.configure_optimizer(lr=1e-3, weight_decay=0.1)
    decayed, plain = opt.param_groups
    assert decayed["weight_decay"] == 0.1 and plain["weight_decay"] == 0.0
    assert all(p.dim() >= 2 for p in decayed["params"]) and all(p.dim() == 1 for p in plain["params"])
    assert sum(p.numel() for p in plain["params"]) == 4 * 2 * 64 + 64    # two norms per block, plus the final norm


def test_generate_is_repeatable_with_a_fixed_generator(model):
    ids = torch.tensor([[1, 2, 3]])
    a = model.generate(ids, 10, generator=torch.Generator().manual_seed(1))
    b = model.generate(ids, 10, generator=torch.Generator().manual_seed(1))
    assert a.shape == (1, 13) and (a == b).all()
