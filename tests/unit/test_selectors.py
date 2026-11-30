"""Tests for the operation-pair and operation-order selectors (Task 6)."""

from __future__ import annotations

import itertools

import pytest
import torch
from torch import nn

from dynamic_gpt2.config import DynamicConfig
from dynamic_gpt2.operations import (
    NUM_PAIRS,
    OP_NAMES,
    PAIRS,
    DynamicWeightTransformer,
    OperationOrderSelector,
    OperationPairSelector,
)
from dynamic_gpt2.state import DynamicNeuronStateManager


def test_pairs_are_the_ten_unordered_distinct_op_pairs():
    expected = tuple(
        (i, j) for i, j in itertools.combinations(range(len(OP_NAMES)), 2)
    )

    assert NUM_PAIRS == 10
    assert PAIRS == expected
    assert len(PAIRS) == len(set(PAIRS)) == 10
    assert all(i != j for i, j in PAIRS)


def test_pair_logits_are_zero_initialized_fp32_with_shape_shape_10():
    selector = OperationPairSelector(DynamicConfig(seed=3), (2, 3))

    assert isinstance(selector, nn.Module)
    assert selector.logits.shape == (2, 3, 10)
    assert selector.logits.dtype == torch.float32
    assert selector.logits.requires_grad
    assert torch.equal(selector.logits, torch.zeros(2, 3, 10))


def test_pair_indices_are_valid_distinct_pairs_in_flat_layout():
    selector = OperationPairSelector(DynamicConfig(seed=1), (5,))
    pair = selector.forward()

    assert pair.shape == (5, 2)
    assert pair.dtype == torch.float32
    assert torch.isfinite(pair).all()
    assert torch.equal(pair, pair.round())
    rows = [tuple(int(v) for v in row) for row in pair]
    assert all(row in PAIRS for row in rows)
    assert all(row[0] != row[1] for row in rows)


def test_all_ten_pairs_sampled_roughly_uniformly_over_500_draws():
    selector = OperationPairSelector(DynamicConfig(seed=123), (1,))
    counts = {pair: 0 for pair in PAIRS}

    for _ in range(500):
        row = tuple(int(v) for v in selector.forward()[0])
        counts[row] += 1

    assert all(count > 0 for count in counts.values())
    frequencies = [count / 500 for count in counts.values()]
    assert min(frequencies) > 0.04 and max(frequencies) < 0.16


def test_pair_is_straight_through_with_hard_integer_forward_values():
    selector = OperationPairSelector(DynamicConfig(seed=5), (4,))
    pair = selector.forward()

    assert torch.equal(pair, pair.round())
    (pair[:, 0] + 2.0 * pair[:, 1]).sum().backward()

    assert selector.logits.grad is not None
    assert selector.logits.grad.shape == selector.logits.shape
    assert torch.isfinite(selector.logits.grad).all()
    assert selector.logits.grad.abs().sum() > 0
    assert torch.equal(selector.logits.detach(), torch.zeros_like(selector.logits))


def test_pair_same_seed_reproduces_and_draws_advance():
    first = OperationPairSelector(DynamicConfig(seed=42), (8,))
    twin = OperationPairSelector(DynamicConfig(seed=42), (8,))
    offset = OperationPairSelector(DynamicConfig(seed=43), (8,))

    a1, a2 = first.forward(), first.forward()
    b1, b2 = twin.forward(), twin.forward()
    c1 = offset.forward()

    assert torch.equal(a1, b1) and torch.equal(a2, b2)
    assert not torch.equal(a1, a2)
    assert not torch.equal(a1, c1)


def test_order_logits_shape_zero_init_and_permutation_output():
    selector = OperationOrderSelector(DynamicConfig(seed=2), (2, 3))

    assert selector.logits.shape == (2, 3, 2)
    assert selector.logits.dtype == torch.float32
    assert selector.logits.requires_grad
    assert torch.equal(selector.logits, torch.zeros(2, 3, 2))

    order = selector.forward(4)

    assert order.shape == (4, 6, 2)
    assert order.dtype == torch.float32
    assert torch.isfinite(order).all()
    assert torch.equal(order, order.round())
    assert torch.all((order == 0) | (order == 1))
    assert torch.equal(order[..., 0], 1 - order[..., 1])


def test_order_changes_across_calls_with_fixed_seed_offset():
    first = OperationOrderSelector(DynamicConfig(seed=7), (6,))
    twin = OperationOrderSelector(DynamicConfig(seed=7), (6,))
    offset = OperationOrderSelector(DynamicConfig(seed=8), (6,))

    a1, a2 = first.forward(2), first.forward(2)
    b1, b2 = twin.forward(2), twin.forward(2)
    c1 = offset.forward(2)

    assert torch.equal(a1, b1) and torch.equal(a2, b2)
    assert not torch.equal(a1, a2)
    assert not torch.equal(a1, c1)


def test_order_is_independent_per_neuron_and_batch_row():
    selector = OperationOrderSelector(DynamicConfig(seed=19), (2, 3))
    first = selector.forward(8)
    second = selector.forward(8)

    flips_first = first[..., 0]
    assert torch.any(flips_first == 0) and torch.any(flips_first == 1)
    row_patterns = {tuple(row.tolist()) for row in flips_first}
    assert len(row_patterns) > 1  # batch rows are not tied together
    assert not torch.equal(first, second)


def test_both_orders_sampled_roughly_uniformly_over_500_calls():
    selector = OperationOrderSelector(DynamicConfig(seed=91), (1,))
    reversed_count = 0

    for _ in range(500):
        order = selector.forward(1)
        reversed_count += int(order[0, 0, 0].item() == 1)

    frequency = reversed_count / 500
    assert 0.4 < frequency < 0.6


def test_order_is_straight_through_with_hard_permutation_forward_values():
    selector = OperationOrderSelector(DynamicConfig(seed=11), (2, 2))
    order = selector.forward(3)

    assert torch.equal(order[..., 0], 1 - order[..., 1])
    order[..., 0].sum().backward()

    assert selector.logits.grad is not None
    assert selector.logits.grad.shape == selector.logits.shape
    assert torch.isfinite(selector.logits.grad).all()
    assert selector.logits.grad.abs().sum() > 0
    assert torch.equal(selector.logits.detach(), torch.zeros_like(selector.logits))


@pytest.mark.parametrize(
    "kind", ["pair", "order"]
)
def test_temperature_floor_is_enforced_and_can_be_raised(kind):
    config = DynamicConfig(temperature=0.01, temperature_min=0.2)
    selector = (
        OperationPairSelector(config, (2,))
        if kind == "pair"
        else OperationOrderSelector(config, (2,))
    )

    assert selector.temperature == 0.2
    selector.set_temperature(0.05)
    assert selector.temperature == 0.2
    selector.set_temperature(0.7)
    assert selector.temperature == 0.7


def test_sampling_uses_private_generator_not_the_global_rng():
    selector = OperationPairSelector(DynamicConfig(seed=6), (4,))
    order_selector = OperationOrderSelector(DynamicConfig(seed=7), (4,))
    torch.manual_seed(0)
    expected = torch.rand(2)
    torch.manual_seed(0)

    selector.forward()
    order_selector.forward(3)

    assert torch.equal(torch.rand(2), expected)


def test_selector_outputs_are_accepted_by_the_transformer():
    config = DynamicConfig(seed=4)
    shape = (2,)
    transformer = DynamicWeightTransformer(config, shape)
    pair = OperationPairSelector(config, shape).forward()
    order = OperationOrderSelector(config, shape).forward(3)

    z = transformer.apply(
        torch.randn(3, *shape), pair, order, transformer.operation_c,
        x=torch.randn(3, 2),
    )

    assert z.shape == (3, *shape)
    assert torch.isfinite(z).all()


def test_transition_routes_gradients_to_both_selector_logits():
    """The hard indices must not sever the straight-through graph (finding 1)."""
    config = DynamicConfig(seed=23)
    shape = (2,)
    transformer = DynamicWeightTransformer(config, shape)
    pair_selector = OperationPairSelector(config, shape)
    order_selector = OperationOrderSelector(config, shape)
    manager = DynamicNeuronStateManager(config, shape)
    default = torch.tensor([1.0, -2.0])
    manager.reset(default, batch=1)
    pair = pair_selector()
    order = order_selector(1)
    x = torch.tensor([[0.5, -0.5]])

    def transform(e):
        return transformer.apply(
            e, pair, order, transformer.operation_c, x=x
        )

    z = manager.transition(
        default,
        manager.S,
        manager.B_prev,
        torch.zeros(1, 1),
        transform,
        None,
        None,
        None,
    )
    z.sum().backward()

    assert pair_selector.logits.grad is not None
    assert torch.isfinite(pair_selector.logits.grad).all()
    assert pair_selector.logits.grad.abs().sum() > 0
    assert order_selector.logits.grad is not None
    assert torch.isfinite(order_selector.logits.grad).all()
    assert order_selector.logits.grad.abs().sum() > 0


@pytest.mark.parametrize("shape", [0, (2, 0)])
def test_invalid_shape_is_rejected(shape):
    with pytest.raises(ValueError, match="shape"):
        OperationPairSelector(DynamicConfig(), shape)


# ---------------------------------------------------------------------------
# Low-memory mode: one shared logit vector, independent per-neuron decisions
# ---------------------------------------------------------------------------


def test_low_memory_pair_logits_are_shared_but_decisions_vary_per_neuron():
    selector = OperationPairSelector(DynamicConfig(seed=101, low_memory=True), (256,))

    assert selector.logits.shape == (NUM_PAIRS,)
    assert selector.logits.numel() == NUM_PAIRS

    pair = selector.forward()
    assert pair.shape == (256, 2)
    assert torch.equal(pair, pair.round())
    rows = {tuple(int(v) for v in row) for row in pair}
    assert len(rows) > 1  # independent Gumbel noise per parameter element
    assert all(row in PAIRS for row in rows)
    assert not torch.equal(selector.forward(), pair)  # fresh draw per activation


def test_low_memory_order_logits_are_shared_but_decisions_vary_per_row_and_neuron():
    selector = OperationOrderSelector(DynamicConfig(seed=102, low_memory=True), (32,))

    assert selector.logits.shape == (2,)
    assert selector.logits.numel() == 2

    order = selector.forward(6)
    assert order.shape == (6, 32, 2)
    assert torch.equal(order, order.round())
    assert torch.all((order == 0) | (order == 1))
    assert torch.equal(order[..., 0], 1 - order[..., 1])

    flips = order[..., 0]
    assert torch.any(flips == 0) and torch.any(flips == 1)
    assert len({tuple(row.tolist()) for row in flips}) > 1
    assert not torch.equal(selector.forward(6), order)


def test_low_memory_straight_through_gradients_reach_shared_logits():
    pair_selector = OperationPairSelector(
        DynamicConfig(seed=103, low_memory=True), (64,)
    )
    order_selector = OperationOrderSelector(
        DynamicConfig(seed=104, low_memory=True), (64,)
    )

    pair = pair_selector.forward()
    order = order_selector.forward(2)
    (pair[:, 0] + 2.0 * pair[:, 1]).sum().backward()
    order[..., 0].sum().backward()

    for selector in (pair_selector, order_selector):
        grad = selector.logits.grad
        assert grad is not None
        assert grad.shape == selector.logits.shape
        assert torch.isfinite(grad).all()
        assert grad.abs().sum() > 0


def test_low_memory_same_seed_reproduces_shared_logit_draws():
    first = OperationPairSelector(DynamicConfig(seed=105, low_memory=True), (8,))
    twin = OperationPairSelector(DynamicConfig(seed=105, low_memory=True), (8,))
    order_first = OperationOrderSelector(DynamicConfig(seed=106, low_memory=True), (8,))
    order_twin = OperationOrderSelector(DynamicConfig(seed=106, low_memory=True), (8,))

    assert torch.equal(first.forward(), twin.forward())
    assert torch.equal(order_first.forward(3), order_twin.forward(3))


def test_nonpositive_batch_is_rejected():
    selector = OperationOrderSelector(DynamicConfig(), (2,))

    with pytest.raises(ValueError, match="batch"):
        selector.forward(0)
