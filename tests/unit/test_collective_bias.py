"""Tests for the exact per-token global bias aggregator (Task 2)."""

import pytest
import torch

from dynamic_gpt2.collective import GlobalBiasAggregator


def test_exact_sum_of_starting_offsets():
    aggregator = GlobalBiasAggregator()
    a = torch.tensor([[0.5, -0.25, 0.75]])

    G = aggregator.forward(a)

    assert G.shape == (1, 1)
    assert G.dtype == torch.float32
    assert torch.equal(G, torch.tensor([[1.0]]))


def test_successive_calls_recompute_from_the_current_token_only():
    aggregator = GlobalBiasAggregator()
    first = torch.tensor([[0.5, -0.25, 0.75], [-0.1, 0.2, -0.3]])
    second = torch.tensor([[0.0, 0.0, 0.0], [0.4, 0.4, 0.4]])

    G1 = aggregator.forward(first)
    G2 = aggregator.forward(second)

    assert not torch.equal(G1, G2)
    assert G2.shape == (2, 1)
    assert torch.equal(G1, first.sum(dim=-1, keepdim=True))
    assert torch.equal(G2, second.sum(dim=-1, keepdim=True))


def test_no_accumulation_across_calls():
    aggregator = GlobalBiasAggregator()
    a = torch.tensor([[0.5, -0.25, 0.75]])

    G1, G2, G3 = (aggregator.forward(a) for _ in range(3))

    assert torch.equal(G1, G2)
    assert torch.equal(G2, G3)
    assert torch.equal(G1, torch.tensor([[1.0]]))


def test_default_lambda_is_exact_and_non_unit_lambda_is_flagged():
    a = torch.tensor([[0.5, -0.25, 0.75]])

    assert torch.equal(GlobalBiasAggregator().forward(a), torch.tensor([[1.0]]))
    with pytest.warns(UserWarning, match="lambda_bias"):
        scaled = GlobalBiasAggregator(lambda_bias=0.5)
    assert torch.equal(scaled.forward(a), torch.tensor([[0.5]]))


def test_fp16_offsets_are_reduced_in_fp32():
    a = torch.tensor([[0.5, -0.25, 0.75]], dtype=torch.float16)

    G = GlobalBiasAggregator().forward(a)

    assert G.dtype == torch.float32
    assert torch.equal(G, torch.tensor([[1.0]]))
