"""Tests for the PyTorch block, the grouped-query attention, the mixture of experts and the small GPT (skipped when PyTorch is missing)."""
import pytest

torch = pytest.importorskip("torch")

from block_lab.attention import CausalSelfAttention          # noqa: E402
from block_lab.block import TransformerBlock                  # noqa: E402
from block_lab.config import GPTConfig                        # noqa: E402
from block_lab.count_params import count_from_config          # noqa: E402
from block_lab.gpt import GPT                                 # noqa: E402
from block_lab.moe import MoE                                 # noqa: E402
from block_lab.norms import LayerNorm, RMSNorm                # noqa: E402
from block_lab.swiglu import SwiGLU                           # noqa: E402

CFG = GPTConfig(vocab_size=40, max_seq=16, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, d_hidden=88)


def test_norms_match_pytorch():
    x = torch.randn(3, 7, 16)
    assert torch.allclose(RMSNorm(16, 1e-5)(x), torch.nn.RMSNorm(16, eps=1e-5)(x), atol=1e-5)
    assert torch.allclose(LayerNorm(16, 1e-5)(x), torch.nn.LayerNorm(16, eps=1e-5)(x), atol=1e-5)


def test_swiglu_keeps_the_shape_and_counts_three_tables():
    net = SwiGLU(16, 40)
    assert net(torch.randn(2, 5, 16)).shape == (2, 5, 16)
    assert sum(p.numel() for p in net.parameters()) == 3 * 16 * 40


def test_block_adds_two_notes_to_the_notebook():
    block = TransformerBlock(CFG)
    x = torch.randn(2, 6, CFG.d_model)
    a, f, new = block.notes(x)
    assert torch.allclose(new, x + a + f, atol=1e-6) and torch.allclose(block(x), new, atol=1e-6)


def test_attention_is_causal_and_rows_add_up_to_one():
    attn = CausalSelfAttention(32, 4, 2)
    _, w = attn(torch.randn(2, 7, 32), return_weights=True)
    assert w.shape == (2, 4, 7, 7) and torch.triu(w, diagonal=1).abs().max() == 0
    assert torch.allclose(w.sum(-1), torch.ones(2, 4, 7), atol=1e-6)


def test_grouped_query_equals_multi_head_with_copied_tables():
    torch.manual_seed(0)
    gqa, mha = CausalSelfAttention(32, 4, 2), CausalSelfAttention(32, 4, 4)
    with torch.no_grad():
        mha.q_proj.weight.copy_(gqa.q_proj.weight)
        mha.o_proj.weight.copy_(gqa.o_proj.weight)
        for name in ("k_proj", "v_proj"):
            small = getattr(gqa, name).weight.view(2, 8, 32)
            getattr(mha, name).weight.copy_(small.repeat_interleave(2, dim=0).reshape(32, 32))
    x = torch.randn(2, 5, 32)
    assert torch.allclose(gqa(x), mha(x), atol=1e-6)


def test_moe_output_is_the_blend_of_the_chosen_experts():
    torch.manual_seed(1)
    moe = MoE(16, 24, 4, 2)
    x = torch.randn(1, 5, 16)
    out, picked, shares = moe(x, return_routing=True)
    assert torch.allclose(shares.sum(-1), torch.ones(1, 5), atol=1e-6)
    manual = sum(shares[0, 2, i] * moe.experts[int(picked[0, 2, i])](x[0, 2]) for i in range(2))
    assert torch.allclose(manual, out[0, 2], atol=1e-6)


def test_gpt_parameter_count_matches_the_formula():
    model = GPT(CFG)
    assert model.count_params() == count_from_config(CFG.hf_dict())["total"] + CFG.max_seq * CFG.d_model
    moe_cfg = GPTConfig(vocab_size=40, max_seq=16, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, d_hidden=88, n_experts=4, top_k=2)
    assert GPT(moe_cfg).count_params() == count_from_config(moe_cfg.hf_dict())["total"] + 16 * 32


def test_gpt_passes_the_peek_test():
    model = GPT(CFG)
    idx = torch.randint(0, 40, (1, 10))
    other = idx.clone()
    other[0, -1] = (other[0, -1] + 1) % 40
    with torch.no_grad():
        a, b = model(idx), model(other)
    assert torch.allclose(a[:, :-1], b[:, :-1], atol=1e-6)
