"""Tests for the two-operation dynamic weight transformer (spec §2.6)."""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from dynamic_gpt2.config import DynamicConfig
from dynamic_gpt2.operations import OP_NAMES, DynamicWeightTransformer


def _raw_for_mul(value: float) -> float:
    """Inverse softplus: raw parameter whose softplus equals ``value``."""
    if value > 20.0:  # softplus(x) == x (fp32) well before this point
        return value
    return math.log(math.expm1(value))


def _set_s(
    transformer: DynamicWeightTransformer,
    *,
    add: float = 0.0,
    sub: float = 0.0,
    mul: float | None = 1.0,
    mul_raw: float | None = None,
) -> None:
    """Set the learned scales/raw mul parameter to known test values.

    ``add``/``sub`` are the ``s_j`` scales in ``c = tanh(x_j) * s_j``; ``mul``
    is the *effective* multiplier (converted to its softplus raw value).
    """
    with torch.no_grad():
        transformer.operation_c["add"].fill_(add)
        transformer.operation_c["sub"].fill_(sub)
        if mul_raw is not None:
            transformer.operation_c["mul"].fill_(mul_raw)
        elif mul is not None:
            transformer.operation_c["mul"].fill_(_raw_for_mul(mul))


def _isolation_pair(name: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Pair one op with a different, identity-valued partner op.

    The partner is ``sub`` for ``add`` and ``add`` for everything else; tests
    set that partner's scale to zero, so the observed result is exactly the
    operation under test. Distinctness satisfies the two-distinct-ops rule.
    """
    op = OP_NAMES.index(name)
    partner = 1 if op == 0 else 0  # 0='add', 1='sub'
    return (
        torch.tensor([[op, partner]], dtype=torch.long),
        torch.tensor([[0, 1]], dtype=torch.long),
    )


def test_operation_c_has_one_separate_parameter_per_op():
    transformer = DynamicWeightTransformer(DynamicConfig(), (2, 3))

    assert isinstance(transformer.operation_c, nn.ParameterDict)
    assert set(transformer.operation_c) == set(OP_NAMES)
    assert OP_NAMES == ("add", "sub", "mul", "inv", "sqrt")
    pointers = set()
    for name, param in transformer.operation_c.items():
        assert isinstance(param, nn.Parameter)
        assert param.shape == (2, 3)
        assert param.dtype == torch.float32
        assert param.requires_grad
        pointers.add(param.data_ptr())
    assert len(pointers) == 5  # no parameter storage is shared


def test_add_and_sub_come_from_tanh_of_input_times_learned_scale():
    transformer = DynamicWeightTransformer(DynamicConfig(), (1,))
    x = torch.tensor([[2.0]])
    tanh_x = torch.tanh(x)

    add_pair, add_order = _isolation_pair("add")
    sub_pair, sub_order = _isolation_pair("sub")
    w = torch.tensor([[1.0]])

    _set_s(transformer, add=3.0, sub=0.0)
    added = transformer.apply(w, add_pair, add_order, transformer.operation_c, x=x)
    torch.testing.assert_close(added, torch.tensor([[1.0]]) + tanh_x * 3.0)
    # Not a static learned offset: changing the current-token features changes c.
    other = transformer.apply(
        w, add_pair, add_order, transformer.operation_c, x=torch.tensor([[-2.0]])
    )
    assert not torch.allclose(other, added)

    _set_s(transformer, add=0.0, sub=2.0)
    subtracted = transformer.apply(
        w, sub_pair, sub_order, transformer.operation_c, x=x
    )
    torch.testing.assert_close(subtracted, torch.tensor([[1.0]]) - tanh_x * 2.0)


def test_mul_c_is_input_independent_softplus_bounded_and_positive():
    transformer = DynamicWeightTransformer(DynamicConfig(), (1,))
    x = torch.tensor([[0.5]])
    w = torch.tensor([[2.0]])
    pair, order = _isolation_pair("mul")

    _set_s(transformer, mul=3.0)
    z = transformer.apply(w, pair, order, transformer.operation_c, x=x)
    torch.testing.assert_close(z, torch.tensor([[6.0]]))

    # A very negative raw parameter stays strictly positive, never negative.
    _set_s(transformer, mul_raw=-100.0)
    z_small = transformer.apply(w, pair, order, transformer.operation_c, x=x)
    assert torch.all(z_small > 0.0)
    assert torch.all(z_small < 1e-40)

    # A very large raw parameter is bounded by softplus' linear regime, not by
    # a static learned value that can be negative.
    _set_s(transformer, mul_raw=100.0)
    z_large = transformer.apply(w, pair, order, transformer.operation_c, x=x)
    torch.testing.assert_close(z_large, torch.tensor([[200.0]]))


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("inv", 1.0 / (2.0 + 1e-6)),
        ("sqrt", -2.0),
    ],
)
def test_safeguarded_ops_match_formula(name, expected):
    transformer = DynamicWeightTransformer(DynamicConfig(), (1,))
    _set_s(transformer)
    pair, order = _isolation_pair(name)
    w = -4.0 if name == "sqrt" else 2.0

    z = transformer.apply(
        torch.tensor([[w]]),
        pair,
        order,
        transformer.operation_c,
        x=torch.tensor([[0.0]]),
    )

    assert z.shape == (1, 1)
    assert z.dtype == torch.float32
    torch.testing.assert_close(z, torch.tensor([[expected]], dtype=torch.float32))


def test_inverse_safeguard_is_finite_at_zero_and_differs_from_ideal():
    transformer = DynamicWeightTransformer(DynamicConfig(), (3,))
    _set_s(transformer)
    pair, order = _isolation_pair("inv")
    w = torch.tensor([[0.0, 1e-9, -0.5]])

    z = transformer.apply(
        w, pair, order, transformer.operation_c, x=torch.zeros(1, 3)
    )

    assert torch.isfinite(z).all()
    # Documented deviation: sign(w)/(|w|+eps), not the exact 1/w; the final
    # weight_clamp also caps the near-zero blow-up.
    expected = (torch.sign(w) / (w.abs() + 1e-6)).clamp(-1000.0, 1000.0)
    torch.testing.assert_close(z, expected)
    assert z[0, 0] == 0.0  # sign(0)=0 makes inv(0) finite rather than infinite
    assert z[0, 2] != 1.0 / -0.5
    assert z[0, 1] == 1000.0  # 1/(1e-9+1e-6) would exceed the clamp


def test_sqrt_safeguard_stays_real_and_signed_for_negative_weights():
    transformer = DynamicWeightTransformer(DynamicConfig(), (5,))
    _set_s(transformer)
    pair, order = _isolation_pair("sqrt")
    w = torch.tensor([[-9.0, -4.0, 0.0, 4.0, 9.0]])

    z = transformer.apply(
        w, pair, order, transformer.operation_c, x=torch.zeros(1, 5)
    )

    assert torch.isfinite(z).all()
    torch.testing.assert_close(z, torch.sign(w) * torch.sqrt(w.abs()))


def test_two_operations_use_caller_order_not_a_fixed_order():
    transformer = DynamicWeightTransformer(DynamicConfig(), (1,))
    _set_s(transformer, add=1.0, mul=3.0)
    pair = torch.tensor([[0, 2]], dtype=torch.long)  # add, mul
    w = torch.tensor([[2.0]])
    x = torch.tensor([[10.0]])  # tanh(10) == 1 in fp32

    forward = transformer.apply(
        w, pair, torch.tensor([[0, 1]]), transformer.operation_c, x=x
    )
    reversed_ = transformer.apply(
        w, pair, torch.tensor([[1, 0]]), transformer.operation_c, x=x
    )

    torch.testing.assert_close(forward, torch.tensor([[9.0]]))
    torch.testing.assert_close(reversed_, torch.tensor([[7.0]]))
    assert not torch.equal(forward, reversed_)


def test_exactly_two_operations_are_applied(monkeypatch):
    transformer = DynamicWeightTransformer(DynamicConfig(), (1,))
    _set_s(transformer, add=1.0, mul=3.0)
    pair = torch.tensor([[0, 2]], dtype=torch.long)
    order = torch.tensor([[0, 1]], dtype=torch.long)
    calls = []
    original = transformer._transform_once

    def counting(w, op_index, c):
        calls.append(op_index.clone())
        return original(w, op_index, c)

    monkeypatch.setattr(transformer, "_transform_once", counting)

    transformer.apply(
        torch.tensor([[2.0]]),
        pair,
        order,
        transformer.operation_c,
        x=torch.tensor([[10.0]]),
    )

    assert len(calls) == 2
    assert calls[0].item() == 0 and calls[1].item() == 2


def test_result_is_clamped_to_config_weight_clamp():
    config = DynamicConfig(weight_clamp=2.0)
    transformer = DynamicWeightTransformer(config, (2,))
    _set_s(transformer, mul_raw=1e6)
    pair = torch.tensor([[2, 0], [2, 0]], dtype=torch.long)  # mul, add
    order = torch.tensor([[0, 1], [0, 1]], dtype=torch.long)

    z = transformer.apply(
        torch.tensor([[1.0, -1.0]]),
        pair,
        order,
        transformer.operation_c,
        x=torch.tensor([[10.0, 10.0]]),
    )

    torch.testing.assert_close(z, torch.tensor([[2.0, -2.0]]))


def test_batch_and_per_neuron_pair_and_order_are_honoured():
    transformer = DynamicWeightTransformer(DynamicConfig(), (2,))
    _set_s(transformer, add=1.0, sub=0.5, mul=2.0)
    w = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    pair = torch.tensor([[0, 2], [1, 2]], dtype=torch.long)
    order = torch.tensor(
        [[[0, 1], [1, 0]], [[1, 0], [0, 1]]], dtype=torch.long
    )
    x = torch.full((2, 2), 10.0)  # tanh == 1, so c_add == 1 and c_sub == 0.5

    z = transformer.apply(w, pair, order, transformer.operation_c, x=x)

    # [row0: (1+1)*2, 2*2-0.5], [row1: 3*2+1, (4-0.5)*2]
    torch.testing.assert_close(z, torch.tensor([[4.0, 3.5], [7.0, 7.0]]))


def test_apply_is_fp32_and_does_not_modify_inputs_or_parameters():
    transformer = DynamicWeightTransformer(DynamicConfig(), (2,))
    _set_s(transformer, add=1.0, mul=2.0)
    w = torch.tensor([[1.0, 2.0]], dtype=torch.float64)
    x = torch.tensor([[1.0, -1.0]], dtype=torch.float64)
    w_before = w.clone()
    x_before = x.clone()
    c_before = {k: v.detach().clone() for k, v in transformer.operation_c.items()}
    pair = torch.tensor([[0, 2], [0, 2]], dtype=torch.long)
    order = torch.tensor([[0, 1], [0, 1]], dtype=torch.long)

    z = transformer.apply(w, pair, order, transformer.operation_c, x=x)

    assert z.dtype == torch.float32
    assert torch.equal(w, w_before)
    assert torch.equal(x, x_before)
    for name, before in c_before.items():
        assert torch.equal(transformer.operation_c[name], before)


def test_same_config_is_reproducible_and_apply_is_deterministic():
    config = DynamicConfig(seed=17)
    first = DynamicWeightTransformer(config, (2,))
    second = DynamicWeightTransformer(config, (2,))
    for name in OP_NAMES:
        assert torch.equal(first.operation_c[name], second.operation_c[name])

    pair = torch.tensor([[0, 4], [3, 2]], dtype=torch.long)
    order = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
    w = torch.tensor([[0.5, -2.0]])
    x = torch.tensor([[1.0, -1.0]])
    out1 = first.apply(w, pair, order, first.operation_c, x=x)
    out2 = first.apply(w, pair, order, first.operation_c, x=x)
    out3 = second.apply(w, pair, order, second.operation_c, x=x)
    assert torch.equal(out1, out2)
    assert torch.equal(out1, out3)


@pytest.mark.parametrize(
    ("case", "pair", "order", "message"),
    [
        ("sqrt-unselected", [[0, 2]], [[0, 1]], None),
        ("sqrt-selected", [[0, 4]], [[0, 1]], None),
        ("inv-selected", [[0, 3]], [[0, 1]], None),
    ],
)
def test_backward_at_zero_is_finite_with_sqrt_selected_or_unselected(
    case, pair, order, message
):
    """The unused sqrt branch must not leak NaN into w.grad at w == 0."""
    transformer = DynamicWeightTransformer(DynamicConfig(), (1,))
    _set_s(transformer, add=1.0, mul=3.0)
    w = torch.zeros(1, 1, requires_grad=True)

    z = transformer.apply(
        w,
        torch.tensor(pair),
        torch.tensor(order),
        transformer.operation_c,
        x=torch.zeros(1, 1),
    )
    z.sum().backward()

    assert torch.isfinite(z).all()
    assert torch.isfinite(w.grad).all(), f"{case}: non-finite gradient at w=0"


@pytest.mark.parametrize(
    ("pair", "order", "message"),
    [
        (torch.tensor([[0, 1, 2]]), torch.tensor([[0, 1]]), "pair"),
        (torch.tensor([[0, 1]]), torch.tensor([[0, 1, 2]]), "order"),
        (torch.tensor([[0, 9]]), torch.tensor([[0, 1]]), "operation index"),
        (torch.tensor([[0, 1]]), torch.tensor([[0, 5]]), "order index"),
    ],
)
def test_invalid_pair_or_order_is_rejected(pair, order, message):
    transformer = DynamicWeightTransformer(DynamicConfig(), (1,))
    _set_s(transformer)

    with pytest.raises(ValueError, match=message):
        transformer.apply(
            torch.tensor([[1.0]]),
            pair,
            order,
            transformer.operation_c,
            x=torch.tensor([[1.0]]),
        )


def test_operation_scales_receive_gradients_from_input_derived_c():
    transformer = DynamicWeightTransformer(DynamicConfig(), (2,))
    _set_s(transformer, add=0.5, sub=0.5, mul=2.0)
    e = torch.randn(3, 2).requires_grad_(False)
    x = torch.randn(3, 2)

    transformer.apply(
        e,
        torch.tensor([[0, 2], [1, 2]]),
        torch.tensor([[0, 1], [0, 1]]),
        transformer.operation_c,
        x=x,
    ).sum().backward()

    assert transformer.operation_c["add"].grad is not None
    assert transformer.operation_c["sub"].grad is not None
    assert transformer.operation_c["mul"].grad is not None
    assert transformer.operation_c["add"].grad.abs().sum() > 0
    assert transformer.operation_c["sub"].grad.abs().sum() > 0
    assert transformer.operation_c["mul"].grad.abs().sum() > 0


# ---------------------------------------------------------------------------
# Low-memory mode: one shared operation parameter per operation
# ---------------------------------------------------------------------------


def test_low_memory_operation_c_is_one_shared_value_per_operation():
    transformer = DynamicWeightTransformer(
        DynamicConfig(low_memory=True), (2, 3)
    )

    assert isinstance(transformer.operation_c, nn.ParameterDict)
    assert set(transformer.operation_c) == set(OP_NAMES)
    for name, param in transformer.operation_c.items():
        assert isinstance(param, nn.Parameter)
        assert param.shape == (1,), name
        assert param.dtype == torch.float32
        assert param.requires_grad
        assert param.numel() == 1


def test_low_memory_shared_operation_c_broadcasts_across_every_neuron():
    transformer = DynamicWeightTransformer(
        DynamicConfig(low_memory=True), (3,)
    )
    _set_s(transformer, add=0.5, mul=2.0)
    e = torch.ones(2, 3)
    x = torch.ones(2, 3)  # tanh(1) is the same for every neuron
    pair = torch.tensor([[0, 2]] * 3, dtype=torch.long)
    order = torch.zeros(2, 3, 2, dtype=torch.long)

    z = transformer.apply(e, pair, order, transformer.operation_c, x=x)

    expected = (1.0 + math.tanh(1.0) * 0.5) * 2.0
    torch.testing.assert_close(z, torch.full((2, 3), expected))


def test_low_memory_operation_c_receives_gradients_from_every_neuron():
    transformer = DynamicWeightTransformer(
        DynamicConfig(low_memory=True), (4,)
    )
    _set_s(transformer, add=0.5, mul=2.0)
    e = torch.ones(2, 4)
    x = torch.ones(2, 4)
    pair = torch.tensor([[0, 2]] * 4, dtype=torch.long)
    order = torch.zeros(2, 4, 2, dtype=torch.long)

    transformer.apply(
        e, pair, order, transformer.operation_c, x=x
    ).sum().backward()

    for name in ("add", "mul"):
        grad = transformer.operation_c[name].grad
        assert grad is not None
        assert grad.shape == (1,)
        assert torch.isfinite(grad).all()
        assert grad.abs().sum() > 0


def test_low_memory_add_scale_still_varied_by_current_token_features():
    transformer = DynamicWeightTransformer(
        DynamicConfig(low_memory=True), (2,)
    )
    _set_s(transformer, add=2.0, mul=1.0)
    pair = torch.tensor([[0, 1], [0, 1]], dtype=torch.long)
    order = torch.tensor([[0, 1], [0, 1]], dtype=torch.long)
    w = torch.tensor([[1.0, 1.0]])

    a = transformer.apply(
        w, pair, order, transformer.operation_c, x=torch.tensor([[2.0, 2.0]])
    )
    b = transformer.apply(
        w, pair, order, transformer.operation_c, x=torch.tensor([[-2.0, -2.0]])
    )

    torch.testing.assert_close(a, torch.tensor([[1.0, 1.0]]) + math.tanh(2.0) * 2.0)
    torch.testing.assert_close(b, torch.tensor([[1.0, 1.0]]) - math.tanh(2.0) * 2.0)
