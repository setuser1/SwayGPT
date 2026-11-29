"""Tests for the shared global-bias direction selector (Task 3)."""

import torch

from dynamic_gpt2.config import DynamicConfig
from dynamic_gpt2.collective import GlobalBiasDirectionSelector


def _selector_and_h(rows: int, seed: int = 0, dim: int = 3):
    selector = GlobalBiasDirectionSelector(DynamicConfig(seed=seed))
    return selector, torch.ones(rows, dim)


def test_initial_policy_is_a_fair_coin_over_2000_samples():
    selector, h = _selector_and_h(2000, seed=5)

    d, p = selector.forward(h)

    assert d.shape == (2000, 1) and p.shape == (2000, 1)
    assert d.dtype == torch.float32 and p.dtype == torch.float32
    assert torch.allclose(p, torch.full_like(p, 0.5), atol=1e-6)
    assert abs((d == 1).float().mean().item() - 0.5) < 0.05


def test_direction_values_are_exactly_minus_or_plus_one():
    selector, h = _selector_and_h(256, seed=1)

    d, _ = selector.forward(h)

    assert torch.equal(d.abs(), torch.ones_like(d))
    assert set(d.unique().tolist()) <= {-1.0, 1.0}


def test_exploration_floor_applies_to_sampling_not_only_to_logged_p():
    cfg = DynamicConfig(seed=11)
    selector = GlobalBiasDirectionSelector(cfg)
    h = torch.ones(2000, 3)
    selector.forward(h)  # materialize the lazy zero-initialized q
    with torch.no_grad():
        selector.q.copy_(torch.full_like(selector.q, 50.0))

    d, p = selector.forward(h)

    eps = cfg.epsilon
    assert p.min() >= eps and p.max() <= 1.0 - eps
    # A saturated logit must still explore the -1 direction at roughly eps.
    assert 0.02 <= (d == -1).float().mean().item() <= 0.10


def test_one_shared_decision_per_batch_row():
    cfg = DynamicConfig(seed=9)
    selector = GlobalBiasDirectionSelector(cfg)
    with torch.no_grad():
        selector.q = torch.nn.Parameter(torch.tensor([[1.0, 0.0, 0.0]]))
    h = torch.tensor([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

    d, p = selector.forward(h)

    assert d.shape == (3, 1) and p.shape == (3, 1)
    assert not torch.allclose(p[0], p[1])
    assert torch.all(p[0] > 0.5) and torch.all(p[1] < 0.5)
    assert torch.equal(d.abs(), torch.ones_like(d))


def test_straight_through_gradient_reaches_q_with_hard_forward_values():
    selector, h = _selector_and_h(64, seed=3)
    selector.forward(h)
    with torch.no_grad():
        selector.q.zero_()
    selector.zero_grad()

    d, _ = selector.forward(h)
    d.sum().backward()

    assert torch.equal(d.abs(), torch.ones_like(d))
    assert selector.q.grad is not None
    assert torch.isfinite(selector.q.grad).all()
    assert selector.q.grad.abs().sum() > 0
    assert torch.equal(selector.q.detach(), torch.zeros_like(selector.q))


def test_same_seed_reproduces_and_draws_advance():
    h = torch.ones(64, 3)
    first = GlobalBiasDirectionSelector(DynamicConfig(seed=42))
    second = GlobalBiasDirectionSelector(DynamicConfig(seed=42))

    d1, p1 = first.forward(h)
    d2, _ = first.forward(h)
    d3, p3 = second.forward(h)
    d4, _ = second.forward(h)

    assert torch.equal(d1, d3) and torch.equal(p1, p3)
    assert torch.equal(d2, d4)
    assert not torch.equal(d1, d2)


def test_entropy_bonus_uses_config_beta():
    cfg = DynamicConfig(entropy_beta=0.02)
    selector = GlobalBiasDirectionSelector(cfg)
    p = torch.tensor([[0.5], [0.25]])

    bonus = selector.entropy_bonus(p)

    expected = -cfg.entropy_beta * (
        p * p.log() + (1.0 - p) * (1.0 - p).log()
    )
    assert torch.allclose(bonus, expected)
    assert bonus.shape == p.shape


def test_temperature_schedule_is_clamped_to_its_floor():
    cfg = DynamicConfig(temperature=0.01, temperature_min=0.1)
    selector = GlobalBiasDirectionSelector(cfg)

    assert selector.temperature == 0.1
    selector.set_temperature(0.05)
    assert selector.temperature == 0.1
    selector.set_temperature(0.5)
    assert selector.temperature == 0.5


def test_fp16_features_are_projected_in_fp32():
    selector, _ = _selector_and_h(8, seed=2)
    selector.forward(torch.ones(8, 3))
    h16 = torch.ones(8, 3, dtype=torch.float16)

    d, p = selector.forward(h16)

    assert d.dtype == torch.float32 and p.dtype == torch.float32
    assert selector.q.dtype == torch.float32


def test_init_registers_q_in_state_dict_before_any_forward():
    selector = GlobalBiasDirectionSelector(DynamicConfig(seed=0))

    selector.init(4)

    state = selector.state_dict()
    assert "q" in state
    assert state["q"].shape == (1, 4)
    assert torch.equal(state["q"], torch.zeros(1, 4))
