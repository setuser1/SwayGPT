"""Verification tests for the Transformer²-style adjustment comparator.

The comparator is an evaluation tool: it must learn a small pool of adjustments
at ``fit`` time and *select/combine* from that pool at ``adapt`` time.  It must
not recompute per-token dynamics or re-read task examples while adapting.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
from torch import nn

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import evaluation.transformer_squared as ts  # noqa: E402
from evaluation.transformer_squared import (  # noqa: E402
    Adjustment,
    TransformerSquaredAdapter,
)


class TinyParamModel(nn.Module):
    """One 2-D parameter, so target selection is unambiguous."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(3, 4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weight.T


def _examples(task_id: str = "sst2") -> dict[str, list[dict]]:
    """Tiny labelled examples with explicit features (no model internals)."""
    return {
        task_id: [
            {"features": [1.0, 0.0, 0.0, 0.0], "label": 0},
            {"features": [0.9, 0.1, 0.0, 0.0], "label": 0},
            {"features": [0.0, 0.0, 1.0, 0.0], "label": 1},
            {"features": [0.0, 0.1, 0.9, 0.0], "label": 1},
        ]
    }


def _adapter(model: TinyParamModel, seed: int = 0, **kwargs) -> TransformerSquaredAdapter:
    options = dict(rank=4, candidates_per_task=3, max_components=2, scale=0.01)
    options.update(kwargs)
    return TransformerSquaredAdapter(seed=seed, **options).fit(_examples(), model)


# ---------------------------------------------------------------------------
# fit
# ---------------------------------------------------------------------------


def test_fit_on_tiny_examples_prelearns_a_pool_without_touching_the_model():
    model = TinyParamModel()
    with torch.no_grad():
        model.weight.copy_(torch.arange(12, dtype=torch.float32).reshape(3, 4))
    before = model.weight.detach().clone()

    adapter = TransformerSquaredAdapter(seed=0, rank=4, candidates_per_task=3).fit(
        _examples(), model
    )

    assert adapter._tasks  # fitted state exists
    assert torch.equal(model.weight.detach(), before)
    task = adapter._tasks["sst2"]
    assert task.target.shape == (4,)
    assert float(task.target.norm()) == pytest.approx(1.0)
    assert len(task.candidates) == 3
    assert len(task.factors) == 3
    assert (task.target_parameter, task.target_shape) == ("weight", (3, 4))


def test_fit_accepts_flat_text_examples_deterministically():
    model = TinyParamModel()
    flat = [
        {"task_id": "sst2", "text": "great film", "label": 1},
        {"task_id": "sst2", "text": "awful film", "label": 0},
        {"task_id": "imdb", "text": "wonderful acting", "label": 1},
    ]
    first = TransformerSquaredAdapter(seed=7, hash_dim=16).fit(flat, model)
    second = TransformerSquaredAdapter(seed=7, hash_dim=16).fit(flat, model)
    assert set(first._tasks) == {"sst2", "imdb"}
    for task_id in first._tasks:
        assert torch.equal(first._tasks[task_id].target, second._tasks[task_id].target)


def test_fit_rejects_inconsistent_feature_dimensions():
    model = TinyParamModel()
    examples = _examples()
    examples["sst2"].append({"features": [1.0, 2.0], "label": 1})
    with pytest.raises(ValueError, match="Inconsistent feature dimension"):
        TransformerSquaredAdapter(seed=0).fit(examples, model)


# ---------------------------------------------------------------------------
# adapt
# ---------------------------------------------------------------------------


def test_adapt_returns_a_usable_delta_that_can_be_applied_without_mutating_base():
    model = TinyParamModel()
    with torch.no_grad():
        model.weight.copy_(torch.arange(12, dtype=torch.float32).reshape(3, 4))
    before = model.weight.detach().clone()
    adapter = _adapter(model)

    adjustment = adapter.adapt(model, "sst2")

    assert isinstance(adjustment, Adjustment)
    assert adjustment.delta().shape == (3, 4)
    assert adjustment.delta().abs().sum().item() > 0
    assert 0.0 <= adjustment.score <= 1.0

    adapted = adjustment(model)  # callable: deep copy by default
    assert adapted is not model
    assert torch.equal(model.weight.detach(), before)
    expected = before + adjustment.delta()
    assert torch.allclose(adapted.weight.detach(), expected, atol=1e-6)

    inplace_model = TinyParamModel()
    with torch.no_grad():
        inplace_model.weight.copy_(before)
    assert adjustment(inplace_model, inplace=True) is inplace_model
    assert torch.allclose(inplace_model.weight.detach(), expected, atol=1e-6)

    config = adjustment.to_config()
    assert config["target_parameter"] == "weight"
    assert config["target_shape"] == [3, 4]
    assert config["components"]
    assert all(set(component) == {"u", "v", "weight"} for component in config["components"])


def test_adapt_selects_prelearned_factors_and_never_reextracts_features(monkeypatch):
    model = TinyParamModel()
    adapter = _adapter(model)
    task = adapter._tasks["sst2"]

    def fail_on_live_feature_extraction(*args, **kwargs):
        raise AssertionError("adapt() recomputed features on the fly for a fitted task")

    monkeypatch.setattr(ts, "_example_features", fail_on_live_feature_extraction)

    adjustment = adapter.adapt(model, "sst2")

    assert adjustment.selected
    factor_ids = {(id(u), id(v)): index for index, (u, v) in enumerate(task.factors)}
    expected_latent = torch.zeros_like(task.target)
    for u, v, weight in adjustment.selected:
        index = factor_ids[(id(u), id(v))]
        assert u is task.factors[index][0]
        assert v is task.factors[index][1]
        expected_latent = expected_latent + weight * task.candidates[index]
    assert torch.equal(adjustment.latent, expected_latent)
    assert adjustment.score == pytest.approx(adapter._cosine(expected_latent, task.target))


def test_adjustment_does_not_depend_on_examples_after_fit():
    model = TinyParamModel()
    examples = _examples()
    adapter = TransformerSquaredAdapter(seed=2, rank=4, candidates_per_task=3).fit(
        examples, model
    )
    before = adapter.adapt(model, "sst2").to_config()

    for example in examples["sst2"]:
        example["features"] = [100.0, 200.0, 300.0, 400.0]

    after = adapter.adapt(model, "sst2").to_config()
    assert after == before


def test_adapt_and_score_require_a_fitted_adapter_and_known_task():
    model = TinyParamModel()
    adapter = TransformerSquaredAdapter(seed=0)
    with pytest.raises(RuntimeError, match="fit\\(\\) must be called"):
        adapter.adapt(model, "sst2")
    with pytest.raises(RuntimeError, match="fit\\(\\) must be called"):
        adapter.score("sst2", torch.ones(4))

    fitted = _adapter(model)
    with pytest.raises(KeyError, match="Unknown task"):
        fitted.adapt(model, "missing")


# ---------------------------------------------------------------------------
# score
# ---------------------------------------------------------------------------


def test_score_is_deterministic_and_agrees_with_adjustment_score():
    model = TinyParamModel()
    first = _adapter(model, seed=0)
    second = _adapter(model, seed=0)

    adjustment = first.adapt(model, "sst2")
    other = second.adapt(model, "sst2")

    assert adjustment.to_config() == other.to_config()
    value = first.score("sst2", adjustment)
    assert value == first.score("sst2", adjustment)
    assert value == second.score("sst2", other)
    assert value == pytest.approx(adjustment.score)
    assert 0.0 <= value <= 1.0

    zero = torch.zeros_like(adjustment.latent)
    assert first.score("sst2", zero) == 0.0
