"""Tests for Task 10: Stage 0 training harness and ablation matrix.

The trainer computes ``L_LM + beta*H(p) + kappa*mean(z^2) + eta*drift`` while
keeping the frozen checkpoint byte-identical, truncating per-token grad graphs
between batches, and recording the §8 logging counters.  The ablation runner
toggles exactly one mechanism per condition and writes seed/config-tagged JSON
into ``experiments/results/``.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from dynamic_gpt2.config import DynamicConfig
from dynamic_gpt2.model import DynamicGPT2Model
from dynamic_gpt2.weight_range import parameter_checksum

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments"))


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def _gpt2_config(vocab: int = 64, seq: int = 8) -> GPT2Config:
    """A tiny GPT-2 topology: integration stays fast and deterministic."""
    return GPT2Config(
        vocab_size=vocab,
        n_positions=seq,
        n_ctx=seq,
        n_embd=16,
        n_layer=1,
        n_head=2,
        bos_token_id=1,
        eos_token_id=1,
        pad_token_id=0,
        tie_word_embeddings=True,
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        attn_pdrop=0.0,
        activation_function="gelu_new",
    )


def _model(config: DynamicConfig, vocab: int = 64, seq: int = 8) -> DynamicGPT2Model:
    torch.manual_seed(1234)
    return DynamicGPT2Model(
        config, checkpoint=None, gpt2_config=_gpt2_config(vocab=vocab, seq=seq)
    )


def _batch(batch: int = 2, seq: int = 4, vocab: int = 64) -> dict:
    generator = torch.Generator().manual_seed(999)
    ids = torch.randint(1, vocab, (batch, seq), generator=generator)
    return {
        "input_ids": ids,
        "labels": ids.clone(),
        "attention_mask": torch.ones(batch, seq, dtype=torch.long),
    }


# ---------------------------------------------------------------------------
# coerce_batch
# ---------------------------------------------------------------------------


def test_coerce_batch_accepts_mapping_tuple_and_tensor():
    from dynamic_gpt2.training import coerce_batch

    ids = torch.randint(1, 64, (2, 3))
    mask = torch.ones(2, 3, dtype=torch.long)

    ids_m, labels_m, mask_m = coerce_batch(
        {"input_ids": ids, "labels": ids.clone(), "attention_mask": mask}
    )
    ids_t, labels_t, mask_t = coerce_batch((ids, ids.clone(), mask))
    ids_p, labels_p, mask_p = coerce_batch(ids)

    assert torch.equal(ids_m, ids_t) and torch.equal(ids_m, ids_p)
    assert torch.equal(labels_m, labels_t) and torch.equal(labels_m, labels_p)
    assert torch.equal(mask_m, mask_t) and mask_p is None

    with pytest.raises(ValueError, match="batch"):
        coerce_batch(torch.randint(1, 64, (3,)))
    with pytest.raises(TypeError, match="batch"):
        coerce_batch("not a batch")


# ---------------------------------------------------------------------------
# Stage0Trainer: objective and bookkeeping
# ---------------------------------------------------------------------------


def test_step_loss_is_finite_and_frozen_checksum_unchanged():
    from dynamic_gpt2.training import Stage0Trainer

    config = DynamicConfig(seed=0)
    model = _model(config)
    before = model.parameter_checksum()
    trainable_before = [
        p.detach().clone()
        for p in model.parameters()
        if p.requires_grad
    ]
    trainer = Stage0Trainer(model, config, lr=1e-2)

    result = trainer.step(_batch())

    assert result.finite
    assert math.isfinite(result.loss)
    assert set(("lm", "entropy", "stability", "drift")) <= set(result.components)
    assert all(math.isfinite(v) for v in result.components.values())
    assert model.parameter_checksum() == before
    assert any(
        not torch.equal(old, new.detach())
        for old, new in zip(trainable_before, (p for p in model.parameters() if p.requires_grad))
    ), "trainable mechanism parameters must actually update"


def test_entropy_component_is_beta_times_bernoulli_entropy_of_direction_p():
    from dynamic_gpt2.training import Stage0Trainer

    config = DynamicConfig(seed=4, entropy_beta=0.02)
    model = _model(config)
    n_wrappers = len(model.wrapped_modules)
    batch = _batch(batch=2, seq=4)
    expected = config.entropy_beta * math.log(2) * n_wrappers * 2 * 4

    result = Stage0Trainer(model, config).step(batch)

    assert result.components["entropy"] == pytest.approx(expected, rel=1e-5)
    # Zero beta removes exactly the entropy term, nothing else.
    off_config = DynamicConfig(seed=4, entropy_beta=0.0)
    off_result = Stage0Trainer(_model(off_config), off_config).step(batch)
    assert off_result.components["entropy"] == 0.0
    assert off_result.components["lm"] == pytest.approx(result.components["lm"])


def test_stability_and_drift_penalties_are_reported_and_scaled_by_kappa_eta():
    from dynamic_gpt2.training import Stage0Trainer

    config = DynamicConfig(seed=8)
    batch = _batch()
    full = Stage0Trainer(_model(config), config).step(batch)
    plain = Stage0Trainer(_model(config), config, kappa=0.0, eta=0.0).step(batch)

    assert full.components["stability"] > 0.0
    assert full.components["drift"] >= 0.0
    assert plain.components["stability"] == 0.0
    assert plain.components["drift"] == 0.0
    assert plain.components["lm"] == pytest.approx(full.components["lm"])
    assert plain.loss == pytest.approx(
        full.components["lm"] + full.components["entropy"], rel=1e-5
    )


def test_kd_is_off_by_default_and_optional_with_an_injected_teacher():
    from dynamic_gpt2.training import Stage0Trainer

    off_config = DynamicConfig(seed=12, enable_kd=False)
    off_trainer = Stage0Trainer(_model(off_config), off_config)
    off_result = off_trainer.step(_batch())
    assert off_trainer.teacher is None
    assert "kd" not in off_result.components

    on_config = DynamicConfig(seed=12, enable_kd=True)
    teacher = GPT2LMHeadModel(_gpt2_config()).eval()
    for param in teacher.parameters():
        param.requires_grad_(False)
    model = _model(on_config)
    before = model.parameter_checksum()
    trainer = Stage0Trainer(model, on_config, teacher=teacher)

    result = trainer.step(_batch())

    assert result.finite
    assert "kd" in result.components
    assert result.components["kd"] >= 0.0
    assert model.parameter_checksum() == before


def test_grad_graph_is_truncated_between_steps():
    from dynamic_gpt2.training import Stage0Trainer

    config = DynamicConfig(seed=16)
    model = _model(config)
    trainer = Stage0Trainer(model, config)
    batch = _batch()

    for _ in range(3):
        result = trainer.step(batch)
        assert result.finite
        for wrapper in model.wrapped_modules:
            for name in wrapper.state_keys():
                manager = wrapper.state_for(name)
                assert manager.S.requires_grad is False
                assert manager.S.grad_fn is None
                assert manager.B_prev.grad_fn is None


def test_seed_reproducibility_across_trainers():
    from dynamic_gpt2.training import Stage0Trainer

    left_config = DynamicConfig(seed=21)
    right_config = DynamicConfig(seed=21)
    other_config = DynamicConfig(seed=22)
    batch = _batch()
    left = Stage0Trainer(_model(left_config), left_config).step(batch)
    right = Stage0Trainer(_model(right_config), right_config).step(batch)
    other = Stage0Trainer(_model(other_config), other_config).step(batch)

    assert left.loss == right.loss
    assert left.components == right.components
    assert left.loss != other.loss


def test_nan_counter_increments_and_repairs_state():
    from dynamic_gpt2.training import Stage0Trainer

    config = DynamicConfig(seed=25)
    model = _model(config)
    model(_batch()["input_ids"][:, :1])  # materialize fp32 state buffers
    manager = model.wte.state_for("weight")
    with torch.no_grad():
        manager.S = manager.S.detach().clone()
        manager.S[0, 0, 0] = float("nan")
    trainer = Stage0Trainer(model, config)

    result = trainer.step(_batch())

    assert result.metrics["nan_count"] >= 1
    assert trainer.counters["nan_count"] >= 1
    assert bool(torch.isfinite(manager.S).all())


def test_logging_counters_are_present_and_accumulate():
    from dynamic_gpt2.training import Stage0Trainer

    config = DynamicConfig(seed=29)
    model = _model(config)
    trainer = Stage0Trainer(model, config)
    batch = _batch()

    first = trainer.step(batch)
    second = trainer.step(batch)

    for result in (first, second):
        assert result.metrics["abs_G_mean"] >= 0.0
        assert 0.0 <= result.metrics["p_mean"] <= 1.0
        assert result.metrics["entropy_mean"] >= 0.0
        assert len(result.metrics["op_counts"]) == 5
        assert len(result.metrics["order_counts"]) == 2
        assert sum(result.metrics["op_frequencies"]) == pytest.approx(1.0)
        assert sum(result.metrics["order_frequencies"]) == pytest.approx(1.0)
        assert result.metrics["nan_count"] == 0
        assert result.metrics["max_abs_z"] > 0.0
        assert result.metrics["max_abs_delta"] >= 0.0
        assert sum(result.metrics["order_counts"]) > 0
    assert trainer.counters["steps"] == 2
    assert sum(trainer.counters["op_counts"]) > sum(first.metrics["op_counts"])


# ---------------------------------------------------------------------------
# Ablation matrix: one mechanism per condition
# ---------------------------------------------------------------------------


def _runtime_flags(model: DynamicGPT2Model) -> dict[str, bool]:
    """Describe which mechanisms are locally overridden on a patched model."""
    wrapper = model.wrapped_modules[0]
    manager = next(iter(wrapper.state_managers.values()))
    selector = wrapper.collective.direction_selector
    return {
        "collective_patched": "forward" in wrapper.collective.__dict__,
        "adaptive_patched": any(
            "apply" in transformer.__dict__
            for transformer in wrapper.transformers.values()
        ),
        "rho_disabled": manager.rho == 0.0,
        "direction_random": not selector.q.requires_grad
        and bool(torch.equal(selector.q, torch.zeros_like(selector.q))),
        "reverse_bias_patched": "transition" in manager.__dict__,
        "order_fixed": all(
            "forward" in selector.__dict__
            for selector in wrapper.order_selectors.values()
        ),
    }


def test_build_conditions_each_changes_exactly_one_mechanism_flag():
    from ablate import AblationCondition, build_conditions

    conditions = build_conditions()
    baseline = AblationCondition("both")
    assert baseline in conditions
    assert len({condition.name for condition in conditions}) == len(conditions)
    expected = {
        "collective_only": ("adaptive",),
        "adaptive_only": ("collective",),
        "random_direction": ("direction",),
        "retention_off": ("retention",),
        "reverse_bias_off": ("reverse_bias",),
        "fixed_order": ("order",),
    }
    names = {condition.name for condition in conditions}
    assert set(expected) <= names
    for name, changed in expected.items():
        condition = next(c for c in conditions if c.name == name)
        differing = {
            field
            for field in ("collective", "adaptive", "direction", "retention", "reverse_bias", "order")
            if getattr(condition, field) != getattr(baseline, field)
        }
        assert differing == set(changed), name


def test_apply_ablation_patches_only_the_target_mechanism():
    from ablate import apply_ablation, build_conditions

    baseline_flags = None
    for condition in build_conditions():
        config = DynamicConfig(seed=33)
        model = _model(config)
        apply_ablation(model, condition)
        flags = _runtime_flags(model)
        if condition.name == "both":
            baseline_flags = flags
            assert not any(flags.values()), flags
            continue
        diff = {key for key, value in flags.items() if value != baseline_flags[key]}
        expected = {
            "collective_only": {"adaptive_patched", "rho_disabled"},
            "adaptive_only": {"collective_patched"},
            "random_direction": {"direction_random"},
            "retention_off": {"rho_disabled"},
            "reverse_bias_off": {"reverse_bias_patched"},
            "fixed_order": {"order_fixed"},
        }[condition.name]
        assert diff == expected, condition.name


def test_each_ablation_step_is_finite_and_preserves_checksum():
    from ablate import apply_ablation, build_conditions
    from dynamic_gpt2.training import Stage0Trainer

    for condition in build_conditions():
        config = DynamicConfig(seed=37)
        model = _model(config)
        before = model.parameter_checksum()
        apply_ablation(model, condition)
        result = Stage0Trainer(model, config).step(_batch())
        assert result.finite, condition.name
        assert model.parameter_checksum() == before, condition.name


def test_make_tiny_gpt2_config_matches_the_test_topology():
    from ablate import make_tiny_gpt2_config

    hf = make_tiny_gpt2_config(vocab=64, seq=8)
    assert isinstance(hf, GPT2Config)
    assert (hf.vocab_size, hf.n_positions, hf.n_layer) == (64, 8, 1)
    assert hf.tie_word_embeddings is True


def test_run_ablation_matrix_writes_seed_and_config_tagged_json(tmp_path):
    from ablate import build_conditions, run_ablation_matrix

    config = DynamicConfig(seed=41)
    summary, path = run_ablation_matrix(
        lambda: _model(config),
        config,
        steps=1,
        batch=2,
        seq=4,
        vocab=64,
        results_dir=tmp_path,
    )

    assert path.parent == tmp_path
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["seed"] == 41
    assert data["config"] == config.to_dict()
    assert [c["name"] for c in data["conditions"]] == [
        condition.name for condition in build_conditions()
    ]
    for entry in data["conditions"]:
        assert entry["checksum_unchanged"] is True
        assert entry["steps"][0]["finite"] is True
        assert "metrics" in entry["steps"][0]
    assert summary["seed"] == 41


def test_ablation_cli_writes_results(tmp_path):
    from ablate import main

    code = main(
        [
            "--tiny",
            "--steps",
            "1",
            "--batch",
            "2",
            "--seq",
            "4",
            "--vocab",
            "64",
            "--seed",
            "43",
            "--out",
            str(tmp_path),
        ]
    )

    assert code == 0
    files = list(tmp_path.glob("ablation-seed43*.json"))
    assert len(files) == 1
    assert json.loads(files[0].read_text(encoding="utf-8"))["seed"] == 43
