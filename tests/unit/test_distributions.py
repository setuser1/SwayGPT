"""Tests for the weight-conditioned starting-offset sampler (Task 1)."""

import torch

from dynamic_gpt2.config import DynamicConfig
from dynamic_gpt2.distributions import StartingOffsetSampler


def test_offsets_have_expected_shape_dtype_and_bounds():
    sampler = StartingOffsetSampler(DynamicConfig(seed=3))
    w = torch.linspace(-2.0, 2.0, 9)

    a = sampler.sample(w, batch=7)

    assert a.shape == (7, 9)
    assert a.dtype == torch.float32
    assert torch.isfinite(a).all()
    assert torch.all(a >= -1.0)
    assert torch.all(a <= 1.0)


def test_mu_is_weight_dependent_and_matches_the_formula():
    cfg = DynamicConfig()
    sampler = StartingOffsetSampler(cfg)
    small_w = torch.tensor([0.01])
    large_w = torch.tensor([10.0])

    mu_small, _ = sampler.statistics(small_w)
    mu_large, _ = sampler.statistics(large_w)

    assert not torch.allclose(mu_small, mu_large)
    assert torch.allclose(mu_small, torch.tanh(cfg.k_mu * small_w))
    assert torch.allclose(mu_large, torch.tanh(cfg.k_mu * large_w))


def test_sigma_is_weight_dependent_and_matches_the_formula():
    cfg = DynamicConfig()
    sampler = StartingOffsetSampler(cfg)
    small_w = torch.tensor([0.01])
    large_w = torch.tensor([10.0])

    _, sigma_small = sampler.statistics(small_w)
    _, sigma_large = sampler.statistics(large_w)

    assert not torch.allclose(sigma_small, sigma_large)
    expected_small = cfg.sigma_min + (cfg.sigma_max - cfg.sigma_min) * torch.sigmoid(
        cfg.k_sigma * small_w.abs()
    )
    expected_large = cfg.sigma_min + (cfg.sigma_max - cfg.sigma_min) * torch.sigmoid(
        cfg.k_sigma * large_w.abs()
    )
    assert torch.allclose(sigma_small, expected_small)
    assert torch.allclose(sigma_large, expected_large)


def test_same_seed_is_reproducible_and_draws_advance():
    first = StartingOffsetSampler(DynamicConfig(seed=42))
    second = StartingOffsetSampler(DynamicConfig(seed=42))
    w = torch.tensor([0.01, 1.0, 10.0])

    a1, a2 = first.sample(w, 64), first.sample(w, 64)
    b1, b2 = second.sample(w, 64), second.sample(w, 64)

    assert torch.equal(a1, b1)
    assert torch.equal(a2, b2)
    assert not torch.equal(a1, a2)


def test_both_statistics_are_finite_for_extreme_weights():
    w = torch.tensor([-1e4, -10.0, -0.01, 0.0, 0.01, 10.0, 1e4])
    mu, sigma = StartingOffsetSampler(DynamicConfig()).statistics(w)

    assert torch.isfinite(mu).all()
    assert torch.isfinite(sigma).all()
    # fp32 tanh saturates to exactly +/-1 for |w|=1e4; bounds are inclusive.
    assert torch.all(mu >= -1.0) and torch.all(mu <= 1.0)
    assert torch.all(sigma > 0.0)


def test_near_boundary_weight_is_truncated_not_merely_clamped():
    sampler = StartingOffsetSampler(DynamicConfig(seed=7))
    a = sampler.sample(torch.tensor([10.0]), 2000)

    assert a.std(unbiased=False) > 0.01
    assert torch.all(a > -1.0) and torch.all(a < 1.0)


def test_non_fp32_weight_statistics_are_promoted_to_fp32():
    w = torch.tensor([0.5, 2.0], dtype=torch.float16)
    sampler = StartingOffsetSampler(DynamicConfig(seed=1))

    mu, sigma = sampler.statistics(w)
    a = sampler.sample(w, 4)

    assert mu.dtype == torch.float32 and sigma.dtype == torch.float32
    assert a.dtype == torch.float32
