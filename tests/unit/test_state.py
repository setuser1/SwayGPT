"""Tests for the exact §2.7 state transition and retention manager.

The transition is deliberately exercised with a stub ``transform_fn`` so the
reset / reverse-bias / clamp / bias-add arithmetic can be isolated from the
operation transformer. Two call conventions are covered: the four-argument
``transform_fn(e, pair, order, c)`` used by ``DynamicWeightTransformer.apply``
and the single-argument closure ``transform_fn(e)`` that captures pair/order/c.
"""

import torch

from dynamic_gpt2.config import DynamicConfig
from dynamic_gpt2.operations import DynamicWeightTransformer
from dynamic_gpt2.state import DynamicNeuronStateManager, transition


def _identity(e, pair, order, c):
    """Four-argument identity transform: z == e."""
    return e


def _add_scalar(value):
    """Return a single-argument closure that adds a fixed scalar to e."""
    return lambda e: e + value


def _biases(default, values):
    """Return S/B_prev for a batch, with S == default broadcast per row."""
    batch = len(values)
    s = default.reshape(1, -1).expand(batch, -1).clone()
    b_prev = torch.tensor(values, dtype=torch.float32).reshape(batch, 1)
    return s, b_prev


def test_reset_to_default_when_state_equals_default():
    default = torch.tensor([2.0, -3.0])
    s, b_prev = _biases(default, [0.0, 0.0])
    before = default.clone()

    z = transition(
        default, s, b_prev, torch.zeros(2, 1), _identity, None, None, None
    )

    assert torch.equal(z, default.reshape(1, -1).expand(2, -1))
    assert torch.equal(default, before)  # frozen W_def is never written in place


def test_reverse_bias_removes_exactly_b_prev():
    default = torch.tensor([1.0, 2.0])
    s, b_prev = _biases(default, [3.0, -4.0])
    s = s + b_prev  # S_{t-1} = W_def + B_{t-1} (bias still embedded in state)

    z = transition(
        default, s, b_prev, torch.zeros(2, 1), _identity, None, None, None
    )

    assert torch.equal(z, default.reshape(1, -1).expand(2, -1))


def test_no_bias_accumulation_over_three_steps():
    config = DynamicConfig()
    default = torch.tensor([1.0, -2.0])
    manager = DynamicNeuronStateManager(config, (2,))
    manager.reset(default, batch=1)
    now = [torch.tensor([[2.0]]), torch.tensor([[-3.0]]), torch.tensor([[0.5]])]

    seen = []
    for b_now in now:
        z = manager.transition(
            default, manager.S, manager.B_prev, b_now, _identity, None, None, None
        )
        manager.step()
        seen.append(z.clone())

    expected = [default + b.reshape(1) for b in now]
    for got, want in zip(seen, expected):
        assert torch.equal(got, want.reshape(1, -1))
    # Each step carries only its own bias, never the sum of previous biases.
    assert not torch.equal(seen[1], seen[0] + now[1].reshape(1, 1))


def test_drift_clamp_rho():
    config = DynamicConfig()  # rho == 1.0
    default = torch.zeros(2)
    s = torch.full((2, 2), 10.0)  # far outside the allowed drift band
    b_prev = torch.zeros(2, 1)

    z = transition(
        default,
        s,
        b_prev,
        torch.zeros(2, 1),
        _identity,
        None,
        None,
        None,
    )

    assert torch.equal(z, torch.full((2, 2), config.rho))


def test_masked_rows_keep_state_and_do_not_write():
    config = DynamicConfig()
    default = torch.zeros(2)
    manager = DynamicNeuronStateManager(config, (2,))
    manager.reset(default, batch=2)
    s_before = manager.S.clone()
    b_before = manager.B_prev.clone()
    mask = torch.tensor([1, 0])

    z = manager.transition(
        default,
        manager.S,
        manager.B_prev,
        torch.tensor([[5.0], [5.0]]),
        _add_scalar(10.0),
        None,
        None,
        None,
        mask=mask,
    )
    manager.step()

    assert torch.equal(z[0], torch.tensor([15.0, 15.0]))
    assert torch.equal(z[1], s_before[1])  # masked row unchanged
    assert torch.equal(manager.S[1], s_before[1])  # no state write
    assert torch.equal(manager.B_prev[1], b_before[1])  # no bias write either


def test_retention_survives_token_boundary():
    config = DynamicConfig()  # rho == 1.0
    default = torch.zeros(2)
    manager = DynamicNeuronStateManager(config, (2,))
    manager.reset(default, batch=1)
    zero_bias = torch.zeros(1, 1)

    first = manager.transition(
        default,
        manager.S,
        manager.B_prev,
        zero_bias,
        _add_scalar(2.0),
        None,
        None,
        None,
    )
    manager.step()
    second = manager.transition(
        default,
        manager.S,
        manager.B_prev,
        zero_bias,
        _add_scalar(2.0),
        None,
        None,
        None,
    )

    assert torch.equal(first, torch.tensor([[2.0, 2.0]]))
    # R = S - B_prev = 2, delta = clip(2) = 1, e = 0 + 1 = 1, z = 1 + 2 = 3.
    # Had S been discarded at the boundary, this would be 2 instead of 3.
    assert torch.equal(second, torch.tensor([[3.0, 3.0]]))


def test_step_commits_z_and_bias_in_full_shape():
    config = DynamicConfig()
    default = torch.zeros(2, 3)
    manager = DynamicNeuronStateManager(config, (2, 3))
    manager.reset(default, batch=2)
    b_now = torch.tensor([[1.0], [-2.0]])

    z = manager.transition(
        default, manager.S, manager.B_prev, b_now, _identity, None, None, None
    )
    manager.step()

    assert manager.S.shape == (2, 2, 3)
    assert manager.B_prev.shape == (2, 2, 3)
    assert torch.equal(manager.S, z)
    assert torch.equal(manager.B_prev, b_now.reshape(2, 1, 1).expand(2, 2, 3))


def test_bias_broadcasts_from_batch_or_leading_singleton_shape():
    default = torch.zeros(2, 3)
    s = default.reshape(1, 2, 3).expand(2, -1, -1).clone()
    b_prev = torch.zeros(2, 1, 1)

    results = []
    for b_now in (
        torch.tensor([2.0, -3.0]),
        torch.tensor([[2.0], [-3.0]]),
        torch.tensor([[2.0], [-3.0]]).reshape(2, 1, 1),
    ):
        results.append(
            transition(default, s, b_prev, b_now, _identity, None, None, None)
        )

    assert torch.equal(results[0], results[1])
    assert torch.equal(results[1], results[2])


def test_transformer_apply_as_transform_fn_with_explicit_pair_order_c():
    config = DynamicConfig()
    shape = (2,)
    default = torch.tensor([1.0, 2.0])
    transformer = DynamicWeightTransformer(config, shape)
    pair = torch.tensor([[3, 4]])  # inv then sqrt: deliberately non-identity
    order = torch.tensor([[0, 1]])
    b_now = torch.tensor([[4.0]])
    s, b_prev = _biases(default, [0.0])

    z = transition(
        default,
        s,
        b_prev,
        b_now,
        transformer.apply,
        pair,
        order,
        transformer.operation_c,
    )

    # The state manager must pass pair/order/c straight through to apply.
    assert z.shape == (1, 2)
    assert z.dtype == torch.float32
    assert bool(torch.isfinite(z).all())
    assert not torch.equal(z, torch.tensor([[5.0, 6.0]]))


def test_single_argument_closure_transform_fn_is_supported():
    default = torch.zeros(2)
    s, b_prev = _biases(default, [0.0])

    z = transition(
        default,
        s,
        b_prev,
        torch.zeros(1, 1),
        _add_scalar(7.0),
        "ignored pair",
        "ignored order",
        "ignored c",
    )

    assert torch.equal(z, torch.tensor([[7.0, 7.0]]))


def test_all_arithmetic_is_fp32_without_mutating_inputs():
    config = DynamicConfig()
    default = torch.tensor([1.0, 2.0], dtype=torch.float64)
    s = torch.zeros(2, 2, dtype=torch.float64)
    b_prev = torch.zeros(2, 1, dtype=torch.float64)
    b_now = torch.tensor([[3.0], [3.0]], dtype=torch.float64)
    snapshots = [t.clone() for t in (default, s, b_prev, b_now)]

    z = transition(default, s, b_prev, b_now, _identity, None, None, None)

    assert z.dtype == torch.float32
    for current, before in zip((default, s, b_prev, b_now), snapshots):
        assert torch.equal(current, before)


def test_rejects_nonfinite_or_negative_rho():
    for rho in (-1.0, float("nan"), float("inf")):
        config = DynamicConfig(rho=rho)
        try:
            DynamicNeuronStateManager(config, (2,))
        except ValueError:
            pass
        else:
            raise AssertionError(f"rho={rho} should be rejected")


def test_step_before_transition_raises():
    manager = DynamicNeuronStateManager(DynamicConfig(), (2,))
    try:
        manager.step()
    except RuntimeError:
        pass
    else:
        raise AssertionError("step() without a staged transition must fail")


def test_forward_convenience_reads_manager_buffers():
    config = DynamicConfig()
    default = torch.zeros(2)
    manager = DynamicNeuronStateManager(config, (2,))
    b_now = torch.tensor([[4.0]])

    z = manager.forward(default, b_now, _identity, None, None, None)
    manager.step()

    assert torch.equal(z, torch.tensor([[4.0, 4.0]]))
    assert torch.equal(manager.S, z)
    assert torch.equal(manager.B_prev, b_now.expand(1, 2))


def test_state_buffers_are_registered_but_non_persistent():
    manager = DynamicNeuronStateManager(DynamicConfig(), (2, 3))
    assert {"S", "B_prev"}.issubset(manager._buffers)
    assert not ({"S", "B_prev"} & set(manager.state_dict()))


def test_post_transition_state_dict_loads_into_a_fresh_manager():
    config = DynamicConfig(seed=61)
    default = torch.tensor([1.0, -2.0])
    manager = DynamicNeuronStateManager(config, (2,))
    manager.reset(default, batch=2)
    b_now = torch.tensor([[3.0], [-1.0]])
    manager.transition(
        default, manager.S, manager.B_prev, b_now, _identity, None, None, None
    )
    manager.step()
    assert manager.S.shape == (2, 2)

    saved = manager.state_dict()
    fresh = DynamicNeuronStateManager(config, (2,))
    result = fresh.load_state_dict(saved)

    assert not result.missing_keys
    assert not result.unexpected_keys
    z = fresh.forward(default, torch.zeros(2, 1), _identity, None, None, None)
    assert bool(torch.isfinite(z).all())


def test_manager_uses_config_rho_not_the_module_default():
    config = DynamicConfig(rho=0.25)
    default = torch.zeros(2)
    manager = DynamicNeuronStateManager(config, (2,))
    manager.reset(default, batch=1)
    manager.S = torch.full((1, 2), 10.0)

    z = manager.transition(
        default,
        manager.S,
        manager.B_prev,
        torch.zeros(1, 1),
        _identity,
        None,
        None,
        None,
    )

    assert torch.equal(z, torch.full((1, 2), 0.25))
