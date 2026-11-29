"""Tests for the human-authorized weight-range override (Variant A)."""

import torch
from torch import nn

from dynamic_gpt2.weight_range import parameter_checksum, reinitialize_parameters_uniform


def test_reinitialize_all_parameters_into_range_and_changes_them():
    torch.manual_seed(123)
    model = nn.Sequential(nn.Linear(3, 4), nn.LayerNorm(4))
    before = [p.detach().clone() for p in model.parameters()]

    meta = reinitialize_parameters_uniform(model, low=-20.0, high=20.0, seed=0)

    for param, old in zip(model.parameters(), before):
        assert param.dtype == torch.float32
        assert torch.all(param >= -20.0)
        assert torch.all(param <= 20.0)
        assert not torch.equal(param, old)
    assert meta["low"] == -20.0 and meta["high"] == 20.0
    assert meta["parameter_tensors"] == len(before)


def test_tied_parameter_is_reinitialized_once():
    shared = nn.Parameter(torch.zeros(3))

    class Tied(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = shared
            self.b = shared

    model = Tied()
    original_ptr = model.a.data_ptr()

    meta = reinitialize_parameters_uniform(model, seed=7)

    assert model.a.data_ptr() == model.b.data_ptr() == original_ptr
    assert torch.equal(model.a, model.b)
    assert meta["parameter_tensors"] == 1


def test_buffers_are_not_modified():
    class WithBuffer(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(2, 2))
            self.register_buffer("mask", torch.ones(2, 2))

    model = WithBuffer()
    mask_before = model.mask.clone()

    reinitialize_parameters_uniform(model, seed=0)

    assert torch.equal(model.mask, mask_before)


def test_parameter_checksum_changes_after_reinit():
    model = nn.Linear(2, 2)
    before = parameter_checksum(model)

    reinitialize_parameters_uniform(model, seed=1)

    assert parameter_checksum(model) != before


def test_same_seed_is_reproducible():
    def make():
        return nn.Sequential(nn.Linear(3, 4), nn.LayerNorm(4))

    first, second = make(), make()
    reinitialize_parameters_uniform(first, seed=42)
    reinitialize_parameters_uniform(second, seed=42)

    for p1, p2 in zip(first.parameters(), second.parameters()):
        assert torch.equal(p1, p2)
