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

import pytest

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


class _Conv1DLike(nn.Module):
    """HF Conv1D layout: ``weight[input, output]`` and ``bias[output]``."""

    def __init__(self, in_features: int = 4, out_features: int = 3) -> None:
        super().__init__()
        self.nf = out_features
        self.weight = nn.Parameter(torch.randn(in_features, out_features))
        self.bias = nn.Parameter(torch.randn(out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weight + self.bias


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


def test_conv1d_weight_stat_uses_the_input_feature_axis():
    """Finding 3: RMS(W[j, :]) must vary across input neurons, not collapse."""
    torch.manual_seed(77)
    module = _Conv1DLike(in_features=4, out_features=3)
    wrapped = DynamicParameterModule(module, DynamicConfig(seed=5))

    stat = wrapped.collective.weight_stat
    expected = torch.sqrt(module.weight.detach().float().pow(2).mean(dim=1))

    assert wrapped.collective.input_width == 4
    assert stat.shape == (4,)
    torch.testing.assert_close(stat, expected)
    assert stat.std() > 0.0  # not a single scalar broadcast to all neurons
    assert torch.equal(module.weight.detach(), module.weight.detach())


def test_trained_direction_readout_survives_forward_without_rebuild():
    """Finding 3: the first forward must not replace a trained q readout."""
    wrapped = DynamicParameterModule(_linear(), DynamicConfig(seed=9))
    selector = wrapped.collective.direction_selector
    with torch.no_grad():
        selector.q.fill_(0.7)
    before = selector.q.detach().clone()
    q_object = selector.q
    shape_before = wrapped.state_dict()["collective.direction_selector.q"].shape

    out = wrapped(torch.randn(2, 3))

    assert out.shape == (2, 2)
    assert wrapped.collective.direction_selector is selector
    assert wrapped.collective.direction_selector.q is q_object
    assert torch.equal(selector.q.detach(), before)
    assert wrapped.state_dict()["collective.direction_selector.q"].shape == shape_before


def test_module_without_parameters_is_rejected():
    try:
        DynamicParameterModule(nn.ReLU(), DynamicConfig())
    except ValueError:
        pass
    else:
        raise AssertionError("a module without parameters must be rejected")


class _ScalarParamModule(nn.Module):
    """A module whose only parameters are 0-dim (scalar) tensors."""

    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(2.0))
        self.offset = nn.Parameter(torch.tensor(-1.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale + self.offset


def test_zero_dim_parameter_keeps_batch_dimension_through_functional_call():
    module = _ScalarParamModule()
    wrapped = DynamicParameterModule(module, DynamicConfig(seed=31))
    before = wrapped.frozen_checksum()
    x = torch.randn(2, 3)

    out = wrapped(x)
    out.sum().backward()

    assert out.shape == (2, 3)
    assert bool(torch.isfinite(out).all())
    for name in ("scale", "offset"):
        assert tuple(wrapped.state_for(name).S.shape) == (2, 1)
    assert wrapped.frozen_checksum() == before
    assert all(p.grad is None for p in module.parameters())


def test_batch_size_change_raises_instead_of_silently_resetting_state():
    wrapped = DynamicParameterModule(_linear(), DynamicConfig())
    wrapped(torch.randn(2, 3))
    before = wrapped.state_for("weight").S.detach().clone()

    with pytest.raises(ValueError, match="batch"):
        wrapped(torch.randn(1, 3))

    assert torch.equal(wrapped.state_for("weight").S, before)

    wrapped.reset(batch=1)
    assert wrapped.state_batch() == 1
    assert wrapped(torch.randn(1, 3)).shape == (1, 2)


class _MaskAwareModule(nn.Module):
    """A wrapped module whose own forward accepts a ``mask`` keyword."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(3))

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        result = x * self.weight
        return result if mask is None else result * mask


def test_module_forward_mask_keyword_is_not_consumed_by_wrapper():
    module = _MaskAwareModule()
    wrapped = DynamicParameterModule(module, DynamicConfig(seed=41))
    x = torch.ones(2, 3)
    module_mask = torch.tensor([[1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])

    out = wrapped(x, row_mask=torch.tensor([1.0, 1.0]), mask=module_mask)

    assert out.shape == (2, 3)
    assert torch.allclose(out[0, 1], torch.zeros(()))
    assert torch.allclose(out[1, 2], torch.zeros(()))
    assert out[1, 1].abs() > 0


def test_sequence_attention_mask_suppresses_bias_for_padded_rows():
    wrapped = DynamicParameterModule(nn.Linear(4, 2), DynamicConfig(seed=43))
    x = torch.randn(2, 4)
    attention = torch.tensor([[1.0] * 5, [0.0] * 5])  # [batch, seq]

    wrapped(x, attention_mask=attention)

    b = wrapped.state_for("weight").B_prev
    assert torch.equal(b[1], torch.zeros_like(b[1]))
    assert not torch.equal(b[0], torch.zeros_like(b[0]))


@pytest.mark.skipif(
    not (torch.cuda.is_available() or torch.backends.mps.is_available()),
    reason="requires a non-CPU device",
)
def test_reset_after_device_move_uses_moved_defaults():
    device = "mps" if torch.backends.mps.is_available() else "cuda"
    wrapped = DynamicParameterModule(_linear(), DynamicConfig(seed=13)).to(device)

    wrapped.reset(batch=2)

    manager = wrapped.state_for("weight")
    assert manager.S.device.type == device.split(":")[0]
    assert manager.B_prev.device.type == device.split(":")[0]
    out = wrapped(torch.randn(2, 3, device=device))
    assert out.shape == (2, 2)
    assert out.device.type == device.split(":")[0]
    assert bool(torch.isfinite(out).all())


def test_reset_after_dtype_conversion_uses_moved_defaults():
    wrapped = DynamicParameterModule(_linear(), DynamicConfig(seed=17))
    wrapped.to(torch.float64)

    defaults = wrapped._default
    assert defaults["weight"].dtype == torch.float64
    wrapped.reset(batch=2)

    manager = wrapped.state_for("weight")
    assert manager.S.dtype == torch.float32  # dynamic state stays fp32
    assert torch.equal(manager.S[0], defaults["weight"].float())


def test_explicit_features_are_used_for_collective_bias():
    torch.manual_seed(47)
    base = nn.Linear(4, 2)

    def build() -> DynamicParameterModule:
        module = nn.Linear(4, 2)
        module.load_state_dict(base.state_dict())
        wrapped = DynamicParameterModule(module, DynamicConfig(seed=47))
        with torch.no_grad():
            wrapped.collective.direction_selector.q.fill_(0.7)
        return wrapped

    x = torch.randn(2, 4)
    explicit = torch.randn(2, 4) * 3
    using_explicit, using_input, default = build(), build(), build()

    using_explicit(x, features=explicit)
    using_input(explicit)
    default(x)

    assert torch.allclose(
        using_explicit.state_for("weight").B_prev,
        using_input.state_for("weight").B_prev,
    )
    assert not torch.allclose(
        using_explicit.state_for("weight").B_prev,
        default.state_for("weight").B_prev,
    )


# ---------------------------------------------------------------------------
# Low-memory mode
# ---------------------------------------------------------------------------


def test_low_memory_wrapper_has_orders_of_magnitude_fewer_trainable_parameters():
    base = _linear(in_features=32, out_features=32)
    default = DynamicParameterModule(base, DynamicConfig(seed=109))
    low = DynamicParameterModule(base, DynamicConfig(seed=109, low_memory=True))

    default_count = sum(
        param.numel() for param in default.parameters() if param.requires_grad
    )
    low_count = sum(
        param.numel() for param in low.parameters() if param.requires_grad
    )

    assert low_count * 100 < default_count
    # Per parameter tensor the shared selectors/operations cost 17 scalars.
    for key in low.pair_selectors:
        assert low.pair_selectors[key].logits.shape == (10,)
        assert low.order_selectors[key].logits.shape == (2,)
        for name in ("add", "sub", "mul", "inv", "sqrt"):
            assert low.transformers[key].operation_c[name].shape == (1,)


def test_low_memory_wrapper_preserves_per_element_state_and_trains_shared_logits():
    torch.manual_seed(111)
    module = nn.Linear(4, 3)
    wrapped = DynamicParameterModule(module, DynamicConfig(seed=111, low_memory=True))
    before = wrapped.frozen_checksum()
    x = torch.randn(2, 4)

    out = wrapped(x)
    out.sum().backward()

    assert out.shape == (2, 3)
    assert bool(torch.isfinite(out).all())
    assert wrapped.frozen_checksum() == before
    # Dynamic state is still per parameter element, not per shared logit.
    for name in wrapped.state_keys():
        manager = wrapped.state_for(name)
        assert tuple(manager.S.shape) == (2,) + tuple(wrapped._original_shape[name])
    for key in wrapped.pair_selectors:
        grad = wrapped.pair_selectors[key].logits.grad
        assert grad is not None and grad.shape == (10,)
        assert torch.isfinite(grad).all()
        assert grad.abs().sum() > 0
        order_grad = wrapped.order_selectors[key].logits.grad
        assert order_grad is not None and order_grad.shape == (2,)
        assert torch.isfinite(order_grad).all()
        assert order_grad.abs().sum() > 0


def test_low_memory_wrapper_is_reproducible_for_a_fixed_seed():
    def build() -> DynamicParameterModule:
        torch.manual_seed(113)
        return DynamicParameterModule(
            nn.Linear(4, 3), DynamicConfig(seed=113, low_memory=True)
        )

    a, b = build(), build()
    x = torch.randn(2, 4)

    assert torch.equal(a(x), b(x))
    assert torch.equal(a(x), b(x))
