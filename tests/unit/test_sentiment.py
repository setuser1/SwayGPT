"""Unit tests for the V2-A additive sentiment pathway.

The pathway samples one bounded offset per affine-bias element from a
bias-conditioned truncated normal, reduces them to a single whole-tokenization
scalar per batch row, and shifts only affine bias tensors through a learned
bounded gate. These tests pin the math, the zero initialization and the
separation between the labeled head and the valence readout.
"""

import pytest
import torch
from torch.nn import functional as F

from dynamic_gpt2.config import DynamicConfig
from dynamic_gpt2.sentiment import SentimentPathway


SHAPES = {"ln.bias": (4,), "attn.bias": (2, 3)}


def _pathway(**overrides) -> SentimentPathway:
    return SentimentPathway(
        DynamicConfig(seed=9, **overrides), SHAPES, hidden_size=4
    )


def _bias_values(scale: float = 1.0) -> dict[str, torch.Tensor]:
    return {
        "ln.bias": torch.tensor([0.3, -0.7, 0.1, -0.2]) * scale,
        "attn.bias": torch.arange(6, dtype=torch.float32).reshape(2, 3) * scale,
    }


def _flat(values: dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.cat([values[name].reshape(-1) for name in SHAPES])


def test_offsets_are_bounded_seeded_and_reduced_to_one_scalar_per_row():
    pathway = _pathway()
    saved = pathway._generator.get_state().clone()

    offsets = pathway.sample_offsets(_bias_values(), batch=3)

    assert tuple(offsets.shape) == (3, 10)  # 4 + 2*3 bias elements
    assert offsets.dtype == torch.float32
    assert bool((offsets >= -1.0).all() and (offsets <= 1.0).all())
    pathway._generator.set_state(saved)
    assert torch.equal(pathway.sample_offsets(_bias_values(), batch=3), offsets)
    pathway._generator.set_state(saved)
    assert torch.allclose(pathway.sample_S(_bias_values(), batch=3), offsets.sum(-1))

    different = pathway.sample_offsets(_bias_values(), batch=3)
    assert not torch.allclose(different, offsets)  # the private stream advances


def test_mean_and_spread_depend_on_bias_statistic_and_k():
    pathway = _pathway()
    values = _bias_values(0.3)
    flat = _flat(values)
    mu, sigma = pathway.bias_statistics(values)
    slope = pathway.k.detach().item()

    assert torch.allclose(mu, torch.tanh(slope * flat), atol=1e-6)
    expected_sigma = 0.01 + (0.5 - 0.01) * torch.sigmoid(slope * flat.abs())
    assert torch.allclose(sigma, expected_sigma, atol=1e-6)
    assert bool((mu.abs() <= 1.0).all() and (sigma > 0).all())

    with torch.no_grad():
        pathway.k.fill_(4.0)
    changed_k = pathway.bias_statistics(values)
    assert not torch.allclose(mu, changed_k[0])
    assert not torch.allclose(sigma, changed_k[1])

    with torch.no_grad():
        pathway.k.fill_(slope)
    changed_bias = pathway.bias_statistics(_bias_values(1.0))
    assert not torch.allclose(mu, changed_bias[0])
    assert not torch.allclose(sigma, changed_bias[1])

    # Identical uniforms plus different statistics yield different offsets.
    pathway._generator.set_state(torch.Generator(device="cpu").manual_seed(9).get_state())
    with torch.no_grad():
        pathway.k.fill_(slope)
    baseline = pathway.sample_offsets(values, batch=2)
    pathway._generator.set_state(torch.Generator(device="cpu").manual_seed(9).get_state())
    assert not torch.allclose(
        baseline, pathway.sample_offsets(_bias_values(1.0), batch=2)
    )


def test_sampling_does_not_advance_the_global_rng():
    pathway = _pathway()

    torch.manual_seed(123)
    expected = torch.rand(1)
    torch.manual_seed(123)
    pathway.sample_offsets(_bias_values(), batch=2)
    assert torch.equal(torch.rand(1), expected)


def test_valence_and_gate_start_at_zero_and_gate_is_bounded():
    pathway = _pathway(sentiment_lambda=0.25)

    assert torch.equal(pathway.q.weight, torch.zeros_like(pathway.q.weight))
    assert pathway.alpha.detach().item() == 0.0
    assert float(pathway.gate.detach()) == 0.0
    h = torch.randn(3, 4)
    assert torch.equal(pathway.valence(h), torch.zeros(3))
    assert torch.equal(pathway.classify(h), pathway.head(h))

    with torch.no_grad():
        pathway.q.weight.fill_(0.7)
    valence = pathway.valence(h)
    assert valence.shape == (3,)
    assert bool((valence.abs() <= 1.0).all())
    assert not torch.allclose(pathway.classify(h), pathway.head(h))

    s = torch.tensor([3.0, -3.0, 0.0])
    with torch.no_grad():
        pathway.alpha.fill_(2.0)
    assert float(pathway.gate.detach()) == 1.0
    assert torch.allclose(pathway.bias_shift(s, valence), valence * s.abs() * 0.25)
    with torch.no_grad():
        pathway.alpha.fill_(-2.0)
    assert float(pathway.gate.detach()) == -1.0
    assert torch.allclose(pathway.bias_shift(s, valence), -valence * s.abs() * 0.25)


def test_effective_bias_is_per_row_out_of_place_clamped_and_size_checked():
    pathway = _pathway(weight_clamp=0.5, sentiment_lambda=1.0)
    with torch.no_grad():
        pathway.q.weight.fill_(0.5)
        pathway.alpha.fill_(1.0)
    bias = torch.tensor([0.1, -0.2, 0.3])
    original = bias.clone()
    s = torch.tensor([2.0, -1.0])
    v = torch.tensor([0.5, -0.5])
    shift = pathway.bias_shift(s, v)

    effective = pathway.effective_bias(bias, s, v)

    assert tuple(effective.shape) == (2, 3)
    assert torch.allclose(effective[0], (bias + shift[0]).clamp(-0.5, 0.5))
    assert torch.allclose(effective[1], (bias + shift[1]).clamp(-0.5, 0.5))
    assert torch.equal(bias, original)

    per_row = torch.stack((bias, bias + 0.1))
    batched = pathway.effective_bias(per_row, s, v)
    assert torch.allclose(batched[:, 0], (per_row[:, 0] + shift).clamp(-0.5, 0.5))
    assert torch.equal(per_row, torch.stack((bias, bias + 0.1)))

    with pytest.raises(ValueError, match="one scalar per batch row"):
        pathway.bias_shift(torch.ones(2), torch.ones(3))


def test_classifier_head_shape_and_labeled_gradients_reach_valence():
    pathway = _pathway(sentiment_num_labels=3)
    h = torch.randn(2, 4)

    assert pathway.head.out_features == 3
    assert tuple(pathway(h).shape) == (2, 3)
    assert torch.equal(pathway(h), pathway.head(h))  # v == 0 at construction

    loss = F.cross_entropy(pathway(h), torch.tensor([0, 2]))
    loss.backward()

    assert pathway.head.weight.grad is not None
    # The labeled objective must also train q, otherwise valence never learns
    # while the alpha gate is still at its zero initialization.
    assert pathway.q.weight.grad is not None
    assert bool(torch.isfinite(pathway.q.weight.grad).all())


def test_rejects_invalid_shapes_and_missing_bias_defaults():
    with pytest.raises(ValueError, match="positive"):
        SentimentPathway(DynamicConfig(), {"bad.bias": (0,)}, hidden_size=2)
    with pytest.raises(ValueError, match="sigma bounds"):
        _pathway(sentiment_sigma_min=0.5, sentiment_sigma_max=0.1)
    with pytest.raises(ValueError, match="sentiment_eps"):
        _pathway(sentiment_eps=0.5)

    pathway = _pathway()
    with pytest.raises(ValueError, match="bias_values are required"):
        pathway.sample_S(batch=1)
    with pytest.raises(KeyError, match="missing sentiment bias defaults"):
        pathway.sample_offsets({"ln.bias": torch.zeros(4)}, batch=1)
    with pytest.raises(ValueError, match="expected"):
        pathway.sample_offsets(
            {"ln.bias": torch.zeros(5), "attn.bias": torch.zeros(2, 3)}, batch=1
        )
