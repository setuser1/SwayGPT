"""Tests for the composed collective input layer (Task 4)."""

import pytest
import torch

from dynamic_gpt2.config import DynamicConfig
from dynamic_gpt2.collective import CollectiveInputLayer

W = torch.tensor([0.01, 0.5, -2.0, 10.0])


def _layer(seed: int = 4, weight_stat: torch.Tensor = W) -> CollectiveInputLayer:
    return CollectiveInputLayer(DynamicConfig(seed=seed), input_width=4, weight_stat=weight_stat)


def test_forward_shapes_dtypes_and_exact_bias_relation():
    layer = _layer()
    x = torch.randn(3, 4)

    G, d, B, a = layer.forward(x)

    assert a.shape == (3, 4) and G.shape == d.shape == B.shape == (3, 1)
    assert a.dtype == G.dtype == d.dtype == B.dtype == torch.float32
    assert torch.isfinite(a).all() and torch.all(a >= -1.0) and torch.all(a <= 1.0)
    assert torch.equal(G, a.sum(dim=-1, keepdim=True))
    assert torch.equal(d.abs(), torch.ones_like(d))
    assert torch.equal(B, d * G)


def test_bias_is_recomputed_for_each_token_without_reuse():
    layer = _layer()
    x = torch.randn(2, 4)

    G1, d1, B1, a1 = layer.forward(x)
    G2, d2, B2, a2 = layer.forward(x)
    G3, d3, B3, a3 = layer.forward(-x)

    # A fresh draw every call; the current G is always the sum of current a.
    assert not torch.equal(a1, a2) and not torch.equal(a2, a3)
    assert torch.equal(G2, a2.sum(dim=-1, keepdim=True))
    assert torch.equal(G3, a3.sum(dim=-1, keepdim=True))
    assert torch.equal(B2, d2 * G2) and torch.equal(B3, d3 * G3)
    assert not torch.equal(B2, B1 + B2)


def test_direction_features_come_from_the_current_token(monkeypatch):
    layer = _layer()
    x = torch.tensor([[1.0, 2.0, -1.0, 0.5]])
    captured: dict[str, torch.Tensor] = {}

    def fake_forward(h: torch.Tensor):
        captured["h"] = h.detach().clone()
        return torch.ones(h.shape[0], 1), torch.full((h.shape[0], 1), 0.5)

    monkeypatch.setattr(layer.direction_selector, "forward", fake_forward)

    G, d, B, a = layer.forward(x)

    h = captured["h"]
    assert h.shape == (1, 3)
    assert torch.allclose(h[0, 0], x.mean(dim=-1))
    assert torch.allclose(h[0, 1], G[0, 0] / layer.input_width)
    assert torch.allclose(h[0, 2], x.norm(p=2, dim=-1))


@pytest.mark.parametrize(
    "mask",
    [
        torch.tensor([1.0, 0.0, 1.0]),
        torch.tensor([[1.0], [0.0], [1.0]]),
        torch.tensor([[True], [False], [True]]),
    ],
    ids=["vector", "column", "bool"],
)
def test_masked_rows_have_zero_offsets_bias_and_direction(mask):
    x = torch.randn(3, 4)
    masked = _layer()
    unmasked = _layer()  # same seed: identical draws, no mask applied

    G, d, B, a = masked.forward(x, mask=mask)
    G_ref, d_ref, _, a_ref = unmasked.forward(x)

    assert torch.equal(a[1], torch.zeros(4))
    assert torch.equal(G[1], torch.zeros(1))
    assert torch.equal(d[1], torch.zeros(1))
    assert torch.equal(B[1], torch.zeros(1))
    assert torch.equal(B, d * G)
    # Unmasked rows are untouched by the mask.
    assert torch.equal(a[[0, 2]], a_ref[[0, 2]])
    assert torch.equal(G[[0, 2]], G_ref[[0, 2]])
    assert torch.equal(d[[0, 2]], d_ref[[0, 2]])


@pytest.mark.parametrize(
    "element_mask",
    [
        torch.tensor([[1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0]]),
        torch.tensor([[False, True, True, False], [False, False, False, False]]),
    ],
    ids=["float-outer", "bool-inner"],
)
def test_per_neuron_mask_zeroes_offsets_and_keeps_partial_row_direction(element_mask):
    x = torch.randn(2, 4)
    masked = _layer()
    unmasked = _layer()  # same seed: identical draws, no mask applied

    G, d, B, a = masked.forward(x, mask=element_mask)
    _, _, _, a_ref = unmasked.forward(x)

    valid = element_mask.bool()
    # Individual masked neurons are zero; valid neurons keep their raw draw.
    assert torch.equal(a[~valid], torch.zeros(int((~valid).sum())))
    assert torch.equal(a[valid], a_ref[valid])
    # Partial row sums valid neurons only; the fully masked row is all zero.
    assert torch.equal(G[0], a[0][valid[0]].sum(dim=0, keepdim=True))
    assert torch.equal(G[1], torch.zeros(1))
    # The partial row keeps one shared ±1 direction; the masked row has none.
    assert torch.equal(d[0].abs(), torch.ones(1))
    assert set(d[0].unique().tolist()) <= {-1.0, 1.0}
    assert torch.equal(d[1], torch.zeros(1))
    assert torch.equal(B, d * G)
    assert torch.equal(B[1], torch.zeros(1))


def test_same_seed_reproduces_outputs():
    x = torch.randn(4, 4)
    first, second = _layer(seed=42), _layer(seed=42)

    out1 = first.forward(x)
    out2 = second.forward(x)

    assert all(torch.equal(a, b) for a, b in zip(out1, out2))
    # Draws advance: a second call differs from the first within one instance.
    second_call = first.forward(x)
    assert any(not torch.equal(a, b) for a, b in zip(out1, second_call))


def test_direction_readout_is_registered_before_any_forward():
    layer = _layer()

    state = layer.state_dict()

    assert "direction_selector.q" in state
    assert state["direction_selector.q"].shape == (1, 3)
    assert torch.equal(state["direction_selector.q"], torch.zeros(1, 3))


def test_statistics_remain_weight_conditioned_through_the_layer():
    cfg = DynamicConfig()
    layer = _layer()
    mu, sigma = layer.statistics(layer.weight_stat)
    small = layer.statistics(torch.full((4,), 0.01))
    large = layer.statistics(torch.full((4,), 10.0))

    assert torch.allclose(mu, torch.tanh(cfg.k_mu * W))
    assert not torch.allclose(small[0], large[0])
    assert not torch.allclose(small[1], large[1])


def test_frozen_weight_statistic_is_copied_not_mutated():
    w = torch.nn.Parameter(W.clone())
    original = w.detach().clone()
    layer = _layer(weight_stat=w)

    layer.forward(torch.randn(2, 4))

    assert torch.equal(w.detach(), original)
    assert layer.weight_stat.data_ptr() != w.data_ptr()
    assert layer.weight_stat.dtype == torch.float32


def test_invalid_shapes_are_rejected():
    with pytest.raises(ValueError, match="input_width"):
        CollectiveInputLayer(DynamicConfig(), input_width=3, weight_stat=W)
    with pytest.raises(ValueError, match="expected input_width"):
        _layer().forward(torch.randn(2, 3))
    with pytest.raises(ValueError, match="mask"):
        _layer().forward(torch.randn(2, 4), mask=torch.ones(3))
