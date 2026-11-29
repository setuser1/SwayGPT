"""Tests for the dynamic parameter module wrapper (Task 8).

The wrapper must compose Tasks 1-7 around an arbitrary ``nn.Module`` while
leaving every original parameter untouched. These tests pin the observable
contract: effective weights differ from the frozen defaults after a step,
checksums are invariant under forward/backward, every parameter element owns
a state, tied parameters share one state, masked rows are never written, and
batch rows evolve independently.
"""

import torch
from torch import nn

from dynamic_gpt2.config import DynamicConfig
from dynamic_gpt2.modules import DynamicParameterModule
from dynamic_gpt2.weight_range import parameter_checksum


class _TiedModule(nn.Module):
    """Two names pointing at one parameter storage (wte / LM-head pattern)."""

    def __init__(self) -> None:
        super().__init__()
        weight = nn.Parameter(torch.randn(3, 3))
        self.a = weight
        self.b = weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.a + x @ self.b


def _linear(in_features: int = 3, out_features: int = 2) -> nn.Linear:
    torch.manual_seed(1234)
    return nn.Linear(in_features, out_features)


def test_wrapped_linear_output_differs_from_original_after_one_step():
    base = _linear()
    x = torch.randn(2, 3)
    original = base(x).detach().clone()
    wrapped = DynamicParameterModule(base, DynamicConfig(seed=27))

    effective = wrapped(x)

    assert effective.shape == original.shape
    assert not torch.allclose(effective.detach(), original)
    # The wrapped module itself still computes with its untouched weights.
    assert torch.equal(base(x), original)
    assert not torch.equal(
        wrapped.state_for("weight").S[0], base.weight.detach().float()
    )


def test_original_parameter_checksum_unchanged_after_forward_and_backward():
    module = _linear()
    wrapped = DynamicParameterModule(module, DynamicConfig(seed=3))
    before = wrapped.frozen_checksum()
    assert before == parameter_checksum(module)

    x = torch.randn(2, 3, requires_grad=True)
    out = wrapped(x)
    out.sum().backward()

    assert wrapped.frozen_checksum() == before
    assert parameter_checksum(module) == before
    assert all(param.grad is None for param in module.parameters())
    assert all(param.requires_grad is False for param in module.parameters())
    trainable = [
        name
        for name, param in wrapped.named_parameters()
        if param.grad is not None and param.requires_grad
    ]
    assert trainable, "mechanism parameters must receive gradients"


def test_every_parameter_element_has_a_state_after_first_call():
    module = _linear(out_features=2)
    wrapped = DynamicParameterModule(module, DynamicConfig())

    expected = {name: tuple(param.shape) for name, param in module.named_parameters()}
    assert set(wrapped.state_keys()) == set(expected)
    for name, shape in expected.items():
        assert wrapped.state_for(name).shape == shape

    wrapped(torch.randn(2, 3))

    total = 0
    for name, shape in expected.items():
        state = wrapped.state_for(name)
        assert tuple(state.S.shape) == (2,) + shape
        assert tuple(state.B_prev.shape) == (2,) + shape
        assert state.S.dtype == torch.float32
        total += state.S[0].numel()
    assert total == sum(param.numel() for param in module.parameters())


def test_tied_parameters_share_one_dynamic_state():
    module = _TiedModule()
    wrapped = DynamicParameterModule(module, DynamicConfig())

    assert wrapped.state_for("a") is wrapped.state_for("b")
    assert len(wrapped.state_managers) == 1

    wrapped(torch.randn(2, 3))
    assert torch.equal(wrapped.state_for("a").S, wrapped.state_for("b").S)


def test_masked_row_does_not_change_state():
    module = _linear()
    wrapped = DynamicParameterModule(module, DynamicConfig(seed=11))
    x = torch.randn(2, 3)
    wrapped(x)  # initialize the per-row state
    state = wrapped.state_for("weight")
    s_before = state.S.detach().clone()
    b_before = state.B_prev.detach().clone()

    wrapped(x, mask=torch.tensor([1.0, 0.0]))

    assert torch.equal(state.S[1], s_before[1])
    assert torch.equal(state.B_prev[1], b_before[1])
    assert not torch.equal(state.S[0], s_before[0])


def test_batch_rows_are_independent_across_repeated_calls():
    # Two fresh wrappers consume the same seeded streams. Changing only row 1
    # of the input must leave row 0's effective output and state untouched.
    torch.manual_seed(19)
    x = torch.randn(2, 3)
    changed = x.clone()
    changed[1] = torch.randn(3) * 5

    def fresh() -> DynamicParameterModule:
        module = _linear()
        return DynamicParameterModule(module, DynamicConfig(seed=19))

    left, right = fresh(), fresh()
    out_left = left(x)
    out_right = right(changed)

    assert torch.allclose(out_left[0], out_right[0])
    assert not torch.allclose(out_left[1], out_right[1])
    for name in ("weight", "bias"):
        assert torch.allclose(
            left.state_for(name).S[0], right.state_for(name).S[0]
        )
    # Row 1's own output changes because its input changed, while row 0's
    # state and output are unaffected (asserted above).


def test_repeated_calls_are_reproducible_and_fp32():
    def build() -> DynamicParameterModule:
        module = _linear()
        return DynamicParameterModule(module, DynamicConfig(seed=5))

    a, b = build(), build()
    x = torch.randn(2, 3)
    out_a, out_b = a(x), b(x)

    assert out_a.dtype == torch.float32
    assert torch.equal(out_a, out_b)
    assert torch.equal(a.state_for("weight").S, b.state_for("weight").S)
    # A later call advances each mechanism's generator, but both agree.
    out_a2, out_b2 = a(x), b(x)
    assert torch.equal(out_a2, out_b2)


def test_direction_readout_is_checkpoint_ready_before_first_call():
    wrapped = DynamicParameterModule(_linear(), DynamicConfig())
    assert "collective.direction_selector.q" in wrapped.state_dict()
    assert wrapped.collective.direction_selector.q.shape == (1, 3)


def test_module_without_parameters_is_rejected():
    try:
        DynamicParameterModule(nn.ReLU(), DynamicConfig())
    except ValueError:
        pass
    else:
        raise AssertionError("a module without parameters must be rejected")
