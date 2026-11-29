"""Tests for the two-operation dynamic weight transformer (spec §2.6)."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from dynamic_gpt2.config import DynamicConfig
from dynamic_gpt2.operations import OP_NAMES, DynamicWeightTransformer


def _set_c(
    transformer: DynamicWeightTransformer,
    *,
    add: float = 0.0,
    sub: float = 0.0,
    mul: float = 1.0,
) -> None:
    """Set the three used operation parameters to known test values."""
    with torch.no_grad():
        transformer.operation_c["add"].fill_(add)
        transformer.operation_c["sub"].fill_(sub)
        transformer.operation_c["mul"].fill_(mul)


def _isolation_pair(name: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Pair one op with a different, identity-valued partner op.

    The partner is ``sub`` for ``add`` and ``add`` for everything else; tests
    set that partner's ``c`` to zero, so the observed result is exactly the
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


@pytest.mark.parametrize(
    ("name", "values", "expected"),
    [
        ("add", {"add": 3.0, "sub": 0.0, "mul": 1.0}, 5.0),
        ("sub", {"add": 0.0, "sub": 3.0, "mul": 1.0}, -1.0),
        ("mul", {"add": 0.0, "sub": 0.0, "mul": 3.0}, 6.0),
        ("inv", {"add": 0.0, "sub": 0.0, "mul": 1.0}, 1.0 / (2.0 + 1e-6)),
        ("sqrt", {"add": 0.0, "sub": 0.0, "mul": 1.0}, -2.0),
    ],
)
def test_each_operation_matches_formula(name, values, expected):
    transformer = DynamicWeightTransformer(DynamicConfig(), (1,))
    _set_c(transformer, **values)
    pair, order = _isolation_pair(name)
    w = -4.0 if name == "sqrt" else 2.0

    z = transformer.apply(torch.tensor([[w]]), pair, order, transformer.operation_c)

    assert z.shape == (1, 1)
    assert z.dtype == torch.float32
    torch.testing.assert_close(z, torch.tensor([[expected]], dtype=torch.float32))


def test_inverse_safeguard_is_finite_at_zero_and_differs_from_ideal():
    transformer = DynamicWeightTransformer(DynamicConfig(), (3,))
    _set_c(transformer)
    pair, order = _isolation_pair("inv")
    w = torch.tensor([[0.0, 1e-9, -0.5]])

    z = transformer.apply(w, pair, order, transformer.operation_c)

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
    _set_c(transformer)
    pair, order = _isolation_pair("sqrt")
    w = torch.tensor([[-9.0, -4.0, 0.0, 4.0, 9.0]])

    z = transformer.apply(w, pair, order, transformer.operation_c)

    assert torch.isfinite(z).all()
    torch.testing.assert_close(z, torch.sign(w) * torch.sqrt(w.abs()))


def test_two_operations_use_caller_order_not_a_fixed_order():
    transformer = DynamicWeightTransformer(DynamicConfig(), (1,))
    _set_c(transformer, add=1.0, mul=3.0)
    pair = torch.tensor([[0, 2]], dtype=torch.long)  # add, mul
    w = torch.tensor([[2.0]])

    forward = transformer.apply(
        w, pair, torch.tensor([[0, 1]]), transformer.operation_c
    )
    reversed_ = transformer.apply(
        w, pair, torch.tensor([[1, 0]]), transformer.operation_c
    )

    torch.testing.assert_close(forward, torch.tensor([[9.0]]))
    torch.testing.assert_close(reversed_, torch.tensor([[7.0]]))
    assert not torch.equal(forward, reversed_)


def test_exactly_two_operations_are_applied(monkeypatch):
    transformer = DynamicWeightTransformer(DynamicConfig(), (1,))
    _set_c(transformer, add=1.0, mul=3.0)
    pair = torch.tensor([[0, 2]], dtype=torch.long)
    order = torch.tensor([[0, 1]], dtype=torch.long)
    calls = []
    original = transformer._transform_once

    def counting(w, op_index, c):
        calls.append(op_index.clone())
        return original(w, op_index, c)

    monkeypatch.setattr(transformer, "_transform_once", counting)

    transformer.apply(torch.tensor([[2.0]]), pair, order, transformer.operation_c)

    assert len(calls) == 2
    assert calls[0].item() == 0 and calls[1].item() == 2


def test_result_is_clamped_to_config_weight_clamp():
    config = DynamicConfig(weight_clamp=2.0)
    transformer = DynamicWeightTransformer(config, (2,))
    _set_c(transformer, mul=1e6)
    pair = torch.tensor([[2, 0], [2, 0]], dtype=torch.long)  # mul, add
    order = torch.tensor([[0, 1], [0, 1]], dtype=torch.long)

    z = transformer.apply(
        torch.tensor([[1.0, -1.0]]), pair, order, transformer.operation_c
    )

    torch.testing.assert_close(z, torch.tensor([[2.0, -2.0]]))


def test_batch_and_per_neuron_pair_and_order_are_honoured():
    transformer = DynamicWeightTransformer(DynamicConfig(), (2,))
    _set_c(transformer, add=1.0, sub=0.5, mul=2.0)
    w = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    pair = torch.tensor([[0, 2], [1, 2]], dtype=torch.long)
    order = torch.tensor(
        [[[0, 1], [1, 0]], [[1, 0], [0, 1]]], dtype=torch.long
    )

    z = transformer.apply(w, pair, order, transformer.operation_c)

    # [row0: (1+1)*2, 2*2-0.5], [row1: 3*2+1, (4-0.5)*2]
    torch.testing.assert_close(z, torch.tensor([[4.0, 3.5], [7.0, 7.0]]))


def test_apply_is_fp32_and_does_not_modify_inputs_or_parameters():
    transformer = DynamicWeightTransformer(DynamicConfig(), (2,))
    _set_c(transformer, add=1.0, mul=2.0)
    w = torch.tensor([[1.0, 2.0]], dtype=torch.float64)
    w_before = w.clone()
    c_before = {k: v.detach().clone() for k, v in transformer.operation_c.items()}
    pair = torch.tensor([[0, 2], [0, 2]], dtype=torch.long)
    order = torch.tensor([[0, 1], [0, 1]], dtype=torch.long)

    z = transformer.apply(w, pair, order, transformer.operation_c)

    assert z.dtype == torch.float32
    assert torch.equal(w, w_before)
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
    out1 = first.apply(w, pair, order, first.operation_c)
    out2 = first.apply(w, pair, order, first.operation_c)
    out3 = second.apply(w, pair, order, second.operation_c)
    assert torch.equal(out1, out2)
    assert torch.equal(out1, out3)


@pytest.mark.parametrize(
    ("case", "pair", "order"),
    [
        ("sqrt-unselected", [[0, 2]], [[0, 1]]),  # add, mul
        ("sqrt-selected", [[0, 4]], [[0, 1]]),  # add, sqrt
        ("inv-selected", [[0, 3]], [[0, 1]]),  # add, inv
    ],
)
def test_backward_at_zero_is_finite_with_sqrt_selected_or_unselected(
    case, pair, order
):
    """The unused sqrt branch must not leak NaN into w.grad at w == 0."""
    transformer = DynamicWeightTransformer(DynamicConfig(), (1,))
    _set_c(transformer, add=1.0, mul=3.0)
    w = torch.zeros(1, 1, requires_grad=True)

    z = transformer.apply(
        w, torch.tensor(pair), torch.tensor(order), transformer.operation_c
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
    _set_c(transformer)

    with pytest.raises(ValueError, match=message):
        transformer.apply(
            torch.tensor([[1.0]]), pair, order, transformer.operation_c
        )
