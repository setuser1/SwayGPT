"""Tests for the tiny GPT-2 twin mock-up (``dynamic_gpt2.mockup``).

The mock-up isolates the dynamic mechanism from GPT-2's pretraining advantage:
a small GPT-2-shaped static twin and a dynamic twin start from *identical*
weights, see the same batches, and train with the same optimizer settings.
These tests pin the contract that makes that comparison fair:

* identical initial checkpoint weights (including tied ``wte``/LM head),
* standard forward shapes and finite LM losses,
* same-seed training is deterministic,
* the twins update independent storages (frozen dynamic base, trainable
  mechanism parameters only, all static parameters trainable),
* the dynamic trainable count is far below the static count.
"""

from __future__ import annotations

import pytest
import torch

from dynamic_gpt2.config import DynamicConfig
from dynamic_gpt2.mockup import (
    GPT2_VOCAB_SIZE,
    assert_independent_updates,
    assert_initial_weights_match,
    build_twin_models,
    changed_parameter_names,
    detach_dynamic_state,
    initial_weights_match,
    snapshot_parameters,
    training_pair,
)


def _config(**overrides) -> DynamicConfig:
    """Mock-up safeguards mirroring ``configs/mockup.yaml``."""
    fields = {
        "seed": 0,
        "low_memory": True,
        "lambda_bias": 0.001,
        "inverse_eps": 1.0,
        "weight_clamp": 2.0,
        "enable_sentiment": False,
    }
    fields.update(overrides)
    return DynamicConfig(**fields)


@pytest.fixture(scope="module")
def twins():
    """One shared (read-only) twin pair for inspection tests."""
    return build_twin_models(_config(), seed=0)


def _batch(batch: int = 1, seq: int = 3, seed: int = 7) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(2, 1000, (batch, seq), generator=generator)


def _train_steps(dynamic, static, *, steps: int, lr: float, seq: int = 3):
    """Train both twins on the same token batch and return per-step losses."""
    dynamic_optimizer, static_optimizer = training_pair(dynamic, static, lr)
    ids = _batch(seq=seq)
    losses: list[tuple[float, float]] = []
    for _ in range(steps):
        detach_dynamic_state(dynamic)
        dynamic_loss = dynamic(ids, labels=ids).loss
        dynamic_optimizer.zero_grad(set_to_none=True)
        dynamic_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in dynamic.parameters() if p.requires_grad], 1.0
        )
        dynamic_optimizer.step()

        static_loss = static(input_ids=ids, labels=ids).loss
        static_optimizer.zero_grad(set_to_none=True)
        static_loss.backward()
        torch.nn.utils.clip_grad_norm_(static.parameters(), 1.0)
        static_optimizer.step()

        losses.append((float(dynamic_loss.detach()), float(static_loss.detach())))
    return losses


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


def test_build_twin_models_uses_the_small_gpt2_topology(twins):
    dynamic, static, gpt2_config = twins

    assert gpt2_config.n_layer == 4
    assert gpt2_config.n_embd == 128
    assert gpt2_config.n_head == 4
    assert gpt2_config.n_positions == 256
    assert gpt2_config.vocab_size == GPT2_VOCAB_SIZE == 50257
    assert dynamic.base.config is gpt2_config
    assert static.config is gpt2_config


def test_twins_start_from_identical_tied_weights(twins):
    dynamic, static, _ = twins

    assert initial_weights_match(dynamic, static)
    assert_initial_weights_match(dynamic, static)
    # GPT-2 ties the token embedding and LM head; both models preserve that.
    assert (
        dynamic.base.transformer.wte.weight.data_ptr()
        == dynamic.base.lm_head.weight.data_ptr()
    )
    assert (
        static.transformer.wte.weight.data_ptr()
        == static.lm_head.weight.data_ptr()
    )
    # The copy must be real storage, not an alias shared with the dynamic twin.
    assert (
        static.transformer.wte.weight.data_ptr()
        != dynamic.base.transformer.wte.weight.data_ptr()
    )


# ---------------------------------------------------------------------------
# Forward contract
# ---------------------------------------------------------------------------


def test_forward_shapes_and_losses_are_finite(twins):
    dynamic, static, _ = twins
    ids = _batch(batch=2, seq=4)

    dynamic_output = dynamic(ids, labels=ids)
    static_output = static(input_ids=ids, labels=ids)

    assert dynamic_output.logits.shape == (2, 4, GPT2_VOCAB_SIZE)
    assert static_output.logits.shape == (2, 4, GPT2_VOCAB_SIZE)
    assert dynamic_output.loss is not None and dynamic_output.loss.ndim == 0
    assert static_output.loss is not None and static_output.loss.ndim == 0
    assert bool(torch.isfinite(dynamic_output.loss))
    assert bool(torch.isfinite(static_output.loss))
    assert bool(torch.isfinite(dynamic_output.logits).all())
    assert bool(torch.isfinite(static_output.logits).all())


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def test_same_seed_training_is_deterministic():
    first_dynamic, first_static, _ = build_twin_models(_config(), seed=0)
    second_dynamic, second_static, _ = build_twin_models(_config(), seed=0)

    first = _train_steps(first_dynamic, first_static, steps=2, lr=1e-4)
    second = _train_steps(second_dynamic, second_static, steps=2, lr=1e-4)

    assert len(first) == len(second) == 2
    for (dynamic_first, static_first), (dynamic_second, static_second) in zip(
        first, second, strict=True
    ):
        assert dynamic_first == pytest.approx(dynamic_second, rel=1e-6, abs=1e-6)
        assert static_first == pytest.approx(static_second, rel=1e-6, abs=1e-6)


def test_twins_update_independent_parameter_storages():
    dynamic, static, _ = build_twin_models(_config(), seed=0)
    assert_initial_weights_match(dynamic, static)
    dynamic_before = snapshot_parameters(dynamic)
    static_before = snapshot_parameters(static)

    _train_steps(dynamic, static, steps=1, lr=1e-4)

    # The frozen base is untouched; only mechanism parameters move.
    assert dynamic.parameter_checksum() == dynamic.baseline_checksum
    dynamic_changed = changed_parameter_names(dynamic_before, dynamic)
    static_changed = changed_parameter_names(static_before, static)
    assert dynamic_changed and static_changed
    assert not any(name.startswith("base.") for name in dynamic_changed)
    assert_independent_updates(
        dynamic_before, static_before, dynamic, static
    )


def test_dynamic_trainable_count_is_far_below_static(twins):
    dynamic, static, _ = twins

    dynamic_trainable = sum(
        param.numel() for param in dynamic.parameters() if param.requires_grad
    )
    static_trainable = sum(
        param.numel() for param in static.parameters() if param.requires_grad
    )

    assert static_trainable > 1_000_000
    assert dynamic_trainable > 0
    assert dynamic_trainable * 100 < static_trainable
    assert all(
        not param.requires_grad for param in dynamic.base.parameters()
    )

    dynamic_optimizer, static_optimizer = training_pair(dynamic, static, 1e-4)
    assert sum(p.numel() for p in dynamic_optimizer.param_groups[0]["params"]) == (
        dynamic_trainable
    )
    assert sum(p.numel() for p in static_optimizer.param_groups[0]["params"]) == (
        static_trainable
    )
    for optimizer in (dynamic_optimizer, static_optimizer):
        assert isinstance(optimizer, torch.optim.AdamW)
        assert optimizer.defaults["lr"] == 1e-4
