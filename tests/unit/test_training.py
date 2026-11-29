"""Tests for Task 10: Stage 0 training harness and ablation matrix.

The trainer computes ``L_LM + beta*H(p) + kappa*mean(z^2) + eta*drift`` while
keeping the frozen checkpoint byte-identical, truncating per-token grad graphs
between batches, and recording the §8 logging counters.  The ablation runner
toggles exactly one mechanism per condition and writes seed/config-tagged JSON
into ``evaluation/results/``.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F
from transformers import GPT2Config, GPT2LMHeadModel

from dynamic_gpt2.config import DynamicConfig
from dynamic_gpt2.model import DynamicGPT2Model
from dynamic_gpt2.weight_range import parameter_checksum

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "evaluation"))


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def _gpt2_config(vocab: int = 64, seq: int = 8, layers: int = 1) -> GPT2Config:
    """A tiny GPT-2 topology: integration stays fast and deterministic."""
    return GPT2Config(
        vocab_size=vocab,
        n_positions=seq,
        n_ctx=seq,
        n_embd=16,
        n_layer=layers,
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


def test_trainer_records_baseline_checksum_and_asserts_it_after_step(monkeypatch):
    from dynamic_gpt2.training import Stage0Trainer

    config = DynamicConfig(seed=71)
    model = _model(config)
    trainer = Stage0Trainer(model, config)
    assert trainer.baseline_checksum == model.parameter_checksum()

    result = trainer.step(_batch())
    assert result.finite
    assert model.parameter_checksum() == trainer.baseline_checksum

    monkeypatch.setattr(model, "parameter_checksum", lambda: "corrupted")
    with pytest.raises(RuntimeError, match="checksum"):
        trainer.step(_batch())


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
            "collective_only": {"adaptive_patched"},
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


# ---------------------------------------------------------------------------
# Round 1 fixes: single-mechanism ablation, all-buffer NaN repair, patch
# restoration on setup failure, and direct helper coverage.
# ---------------------------------------------------------------------------


def test_collective_only_keeps_retention_enabled():
    from ablate import AblationCondition, apply_ablation

    config = DynamicConfig(seed=51)
    model = _model(config)
    apply_ablation(model, AblationCondition("collective_only", adaptive=False))

    for wrapper in model.wrapped_modules:
        assert all("apply" in t.__dict__ for t in wrapper.transformers.values())
        assert all(m.rho == config.rho for m in wrapper.state_managers.values())


def test_non_finite_b_prev_is_counted_and_does_not_contaminate_the_step():
    from dynamic_gpt2.training import Stage0Trainer

    config = DynamicConfig(seed=55)
    model = _model(config)
    model(_batch()["input_ids"][:, :1])  # materialize state buffers
    manager = model.wte.state_for("weight")
    with torch.no_grad():
        manager.B_prev = manager.B_prev.detach().clone()
        manager.B_prev[0, 0, 0] = float("nan")
    trainer = Stage0Trainer(model, config)

    result = trainer.step(_batch())

    assert result.metrics["nan_count"] >= 1
    assert trainer.counters["nan_count"] >= 1
    assert result.finite is True
    assert result.updated is True
    assert bool(torch.isfinite(manager.S).all())
    assert bool(torch.isfinite(manager.B_prev).all())


def test_sanitize_state_repairs_both_buffers_and_counts_them():
    from dynamic_gpt2.training import Stage0Trainer

    config = DynamicConfig(seed=59)
    model = _model(config)
    model(_batch()["input_ids"][:, :1])
    trainer = Stage0Trainer(model, config)
    manager = model.wte.state_for("weight")
    with torch.no_grad():
        manager.S = manager.S.detach().clone()
        manager.B_prev = manager.B_prev.detach().clone()
        manager.S[0, 0, 0] = float("nan")
        manager.B_prev[0, 0, 0] = float("inf")

    count = trainer._sanitize_state()

    assert count >= 2
    assert bool(torch.isfinite(manager.S).all())
    assert bool(torch.isfinite(manager.B_prev).all())


def test_record_mechanisms_restores_classes_when_setup_raises():
    from dynamic_gpt2.collective import CollectiveInputLayer, GlobalBiasDirectionSelector
    from dynamic_gpt2.operations import OperationOrderSelector, OperationPairSelector
    from dynamic_gpt2.training import _Recorder, _record_mechanisms

    classes = (
        CollectiveInputLayer,
        GlobalBiasDirectionSelector,
        OperationPairSelector,
        OperationOrderSelector,
    )
    originals = {cls: cls.__dict__["forward"] for cls in classes}

    class _BrokenModel:
        @property
        def wrapped_modules(self):
            raise RuntimeError("setup boom")

    with pytest.raises(RuntimeError, match="setup boom"):
        with _record_mechanisms(_BrokenModel(), _Recorder(DynamicConfig())):
            pass

    for cls, original in originals.items():
        assert cls.__dict__["forward"] is original, cls.__name__


def test_set_seed_reproduces_python_numpy_and_torch_streams():
    from dynamic_gpt2.training import set_seed

    numpy = pytest.importorskip("numpy")

    def sample():
        return (
            __import__("random").random(),
            float(torch.rand(1).item()),
            float(numpy.random.rand()),
        )

    set_seed(7)
    first = sample()
    set_seed(7)
    second = sample()
    set_seed(8)
    third = sample()

    assert first == second
    assert first != third


def test_step_result_to_dict_is_json_safe_and_copies_nested_values():
    from dynamic_gpt2.training import StepResult

    result = StepResult(
        loss=1.0,
        components={"lm": 1.0},
        metrics={"op_counts": [1, 2], "nan_count": 0},
        finite=True,
        updated=True,
    )

    payload = result.to_dict()
    json.dumps(payload)
    result.metrics["op_counts"].append(3)

    assert payload["metrics"]["op_counts"] == [1, 2]
    assert payload["components"] == {"lm": 1.0}


def test_get_teacher_returns_the_injected_frozen_teacher():
    from dynamic_gpt2.training import Stage0Trainer

    config = DynamicConfig(seed=63, enable_kd=True)
    teacher = GPT2LMHeadModel(_gpt2_config()).eval()
    trainer = Stage0Trainer(_model(config), config, teacher=teacher)

    assert trainer._get_teacher(torch.device("cpu")) is teacher
    assert teacher.training is False
    assert all(not param.requires_grad for param in teacher.parameters())


def test_make_batch_is_deterministic_and_shape_correct():
    from ablate import _make_batch

    first = _make_batch(64, 2, 4, 5)
    repeated = _make_batch(64, 2, 4, 5)
    different = _make_batch(64, 2, 4, 6)

    assert first["input_ids"].shape == (2, 4)
    assert first["labels"].shape == first["attention_mask"].shape == (2, 4)
    assert int(first["input_ids"].min()) >= 1
    assert int(first["input_ids"].max()) < 64
    assert torch.equal(first["input_ids"], first["labels"])
    assert bool((first["attention_mask"] == 1).all())
    assert torch.equal(first["input_ids"], repeated["input_ids"])
    assert not torch.equal(first["input_ids"], different["input_ids"])


def test_private_instrumentation_wrappers_delegate_and_record():
    from dynamic_gpt2.training import (
        _Recorder,
        _collective_call,
        _direction_call,
        _order_call,
        _pair_call,
    )

    recorder = _Recorder(DynamicConfig(seed=67))
    G = torch.ones(2, 1)
    d = -torch.ones(2, 1)
    B = torch.zeros(2, 1)
    a = torch.zeros(2, 3)
    p = torch.full((2, 1), 0.5)
    x = torch.zeros(2, 3)

    def collective(x, mask=None):
        return G, d, B, a

    def collective_bound(owner, x, mask=None):
        return G, d, B, a

    assert _collective_call(collective, recorder, None, x, None)[0] is G
    assert _collective_call(collective_bound, recorder, object(), x, None)[0] is G
    assert recorder.G_count == 2 and recorder.d_count == 2

    def direction(h):
        return d, p

    assert _direction_call(direction, recorder, None, x)[1] is p
    assert recorder.p_count == 1

    pair = torch.tensor([[0.0, 1.0], [2.0, 3.0]])
    assert _pair_call(lambda: pair, recorder, None) is pair
    assert sum(recorder.op_counts) == 4

    order = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]])
    assert _order_call(lambda batch: order, recorder, None, 2) is order
    assert recorder.order_counts == [1, 1]


# ---------------------------------------------------------------------------
# V2-B verification: sentiment auxiliary loss (canonical output contract)
# ---------------------------------------------------------------------------


class _StubSentimentModel(nn.Module):
    """Minimal LM whose forward result is supplied by the test.

    The stub keeps a single mechanism parameter so the optimizer has something
    to update, exposes a constant frozen checksum, and records forwarded
    keyword arguments so the test can verify the trainer never hands
    ``sentiment_labels`` to the model (that would double-add the aux term).
    """

    def __init__(self, **output_fields) -> None:
        super().__init__()
        self.probe = nn.Parameter(torch.zeros(1))
        self.output_fields = output_fields
        self.calls: list[dict] = []

    @property
    def wrapped_modules(self):
        return ()

    def parameter_checksum(self) -> str:
        return "stub-frozen-base"

    def forward(self, input_ids, attention_mask=None, labels=None, **kwargs):
        self.calls.append(dict(kwargs))
        fields = dict(self.output_fields)
        fields["loss"] = fields["loss"] + self.probe.sum() * 0
        return SimpleNamespace(**fields)


def _stub_batch(with_sentiment: bool = True) -> dict:
    ids = torch.tensor([[2, 3, 4]])
    batch = {
        "input_ids": ids,
        "labels": ids.clone(),
        "attention_mask": torch.ones_like(ids),
    }
    if with_sentiment:
        batch["sentiment_labels"] = torch.tensor([0])
    return batch


def _aux_logits() -> torch.Tensor:
    """Logits whose CE for label 0 is distinct from the competing logits."""
    return torch.tensor([[2.0, -1.0]])


def _competing_logits() -> torch.Tensor:
    return torch.tensor([[0.0, 5.0]])


def test_model_sentiment_loss_is_preferred_and_never_added_twice():
    from dynamic_gpt2.training import Stage0Trainer

    config = DynamicConfig(seed=101, enable_sentiment=True, sentiment_aux_weight=0.3)
    raw_aux = F.cross_entropy(_aux_logits(), torch.tensor([0]))
    weighted_aux = 0.3 * raw_aux  # model already owns this term in output.loss
    model = _StubSentimentModel(
        loss=torch.tensor(1.0) + weighted_aux,
        logits=torch.zeros(1, 3, 5),
        sentiment_loss=weighted_aux,
        sentiment_logits=_competing_logits(),  # must be ignored when loss exists
    )

    result = Stage0Trainer(model, config).step(_stub_batch())

    assert "sentiment" in result.components
    assert result.components["sentiment"] == pytest.approx(float(weighted_aux))
    assert result.loss == pytest.approx(float(1.0 + weighted_aux), rel=1e-6)
    assert sum(result.components.values()) - result.loss == pytest.approx(
        float(weighted_aux)
    )
    plain = Stage0Trainer(
        _StubSentimentModel(
            loss=torch.tensor(1.0) + weighted_aux,
            logits=torch.zeros(1, 3, 5),
        ),
        config,
    ).step(_stub_batch())
    assert result.loss == pytest.approx(plain.loss, rel=1e-6)


def test_sentiment_logits_fallback_adds_exactly_one_weighted_ce():
    from dynamic_gpt2.training import Stage0Trainer

    config = DynamicConfig(seed=102, enable_sentiment=True, sentiment_aux_weight=0.25)
    model = _StubSentimentModel(
        loss=torch.tensor(1.0),
        logits=torch.zeros(1, 3, 5),
        sentiment_logits=_aux_logits(),
    )

    result = Stage0Trainer(model, config).step(_stub_batch())

    expected = 0.25 * float(F.cross_entropy(_aux_logits(), torch.tensor([0])))
    assert result.components["sentiment"] == pytest.approx(expected)
    assert result.loss == pytest.approx(sum(result.components.values()), rel=1e-6)


def test_sentiment_aux_is_absent_when_the_flag_is_off():
    from dynamic_gpt2.training import Stage0Trainer

    config = DynamicConfig(seed=103, enable_sentiment=False, sentiment_aux_weight=0.5)
    fields = dict(
        loss=torch.tensor(1.0),
        logits=torch.zeros(1, 3, 5),
        sentiment_loss=torch.tensor(4.0),
        sentiment_logits=_competing_logits(),
    )
    with_aux_fields = Stage0Trainer(_StubSentimentModel(**fields), config).step(
        _stub_batch()
    )
    plain = Stage0Trainer(
        _StubSentimentModel(loss=torch.tensor(1.0), logits=torch.zeros(1, 3, 5)),
        config,
    ).step(_stub_batch())

    assert "sentiment" not in with_aux_fields.components
    assert with_aux_fields.components == plain.components
    assert with_aux_fields.loss == plain.loss


def test_sentiment_aux_is_skipped_when_batch_has_no_sentiment_labels():
    from dynamic_gpt2.training import Stage0Trainer

    config = DynamicConfig(seed=104, enable_sentiment=True, sentiment_aux_weight=0.5)
    model = _StubSentimentModel(
        loss=torch.tensor(1.0),
        logits=torch.zeros(1, 3, 5),
        sentiment_loss=torch.tensor(4.0),
        sentiment_logits=_competing_logits(),
    )

    result = Stage0Trainer(model, config).step(_stub_batch(with_sentiment=False))

    assert "sentiment" not in result.components
    assert result.loss == pytest.approx(sum(result.components.values()), rel=1e-6)


def test_trainer_does_not_pass_sentiment_labels_into_the_model_forward():
    from dynamic_gpt2.training import Stage0Trainer

    config = DynamicConfig(seed=105, enable_sentiment=True, sentiment_aux_weight=0.5)
    model = _StubSentimentModel(
        loss=torch.tensor(1.0),
        logits=torch.zeros(1, 3, 5),
        sentiment_loss=torch.tensor(0.2),
    )

    Stage0Trainer(model, config).step(_stub_batch())

    assert len(model.calls) == 1
    assert "sentiment_labels" not in model.calls[0]


def test_non_finite_model_sentiment_loss_skips_the_optimizer_update():
    from dynamic_gpt2.training import Stage0Trainer

    config = DynamicConfig(seed=106, enable_sentiment=True, sentiment_aux_weight=0.5)
    model = _StubSentimentModel(
        loss=torch.tensor(1.0),
        logits=torch.zeros(1, 3, 5),
        sentiment_loss=torch.tensor(float("nan")),
    )

    result = Stage0Trainer(model, config).step(_stub_batch())

    assert "sentiment" in result.components
    assert result.finite is False
    assert result.updated is False


def test_real_sentiment_model_step_keeps_loss_equal_to_components_and_checksum():
    from dynamic_gpt2.training import Stage0Trainer

    config = DynamicConfig(seed=107, enable_sentiment=True, sentiment_aux_weight=0.2)
    model = _model(config)
    before = model.parameter_checksum()
    batch = _batch()
    batch["sentiment_labels"] = torch.tensor([0, 1])

    result = Stage0Trainer(model, config).step(batch)

    assert result.finite
    assert "sentiment" in result.components
    assert result.components["sentiment"] >= 0.0
    assert result.loss == pytest.approx(sum(result.components.values()), rel=1e-5)
    assert model.parameter_checksum() == before


# ---------------------------------------------------------------------------
# V2-B verification: Stage 1 selective unfreezing
# ---------------------------------------------------------------------------


def _layered_model(config: DynamicConfig, layers: int = 3) -> DynamicGPT2Model:
    torch.manual_seed(1234)
    return DynamicGPT2Model(
        config, checkpoint=None, gpt2_config=_gpt2_config(layers=layers)
    )


def _noncheckpoint_trainable(module, model: DynamicGPT2Model) -> list[str]:
    """Trainable parameter names excluding shared frozen checkpoint tensors."""
    base_ids = {id(param) for param in model.base.parameters()}
    return [
        name
        for name, param in module.named_parameters()
        if param.requires_grad and id(param) not in base_ids
    ]


def test_stage1_unfreezes_only_top_block_mechanisms_and_preserves_the_base():
    from dynamic_gpt2.training import Stage0Trainer

    config = DynamicConfig(
        seed=108, enable_stage1=True, stage1_unfreeze_top_n=1
    )
    model = _layered_model(config)
    trainer = Stage0Trainer(model, config)

    changed = trainer.enable_stage1_unfreeze()

    assert all(not param.requires_grad for param in model.base.parameters())
    for module in (model.wte, model.wpe, model.ln_f, model.h[0], model.h[1]):
        assert _noncheckpoint_trainable(module, model) == []
    assert _noncheckpoint_trainable(model.h[2], model)
    assert any(
        name.startswith(("wte.", "wpe.", "ln_f.", "h.0.", "h.1."))
        for name in changed
    )
    optimizer_ids = {id(param) for param in trainer.optimizer.param_groups[0]["params"]}
    assert optimizer_ids == {
        id(param) for param in model.parameters() if param.requires_grad
    }

    top_before = [
        param.detach().clone()
        for name, param in model.h[2].named_parameters()
        if param.requires_grad and not any(param is base for base in model.base.parameters())
    ]
    checksum = model.parameter_checksum()
    batch = _batch()
    batch["sentiment_labels"] = torch.tensor([0, 1])
    result = trainer.step(batch)

    assert result.finite
    assert model.parameter_checksum() == checksum
    top_after = [
        param.detach()
        for name, param in model.h[2].named_parameters()
        if param.requires_grad and not any(param is base for base in model.base.parameters())
    ]
    assert any(
        not torch.equal(old, new) for old, new in zip(top_before, top_after)
    )


def test_stage1_aliases_select_the_requested_number_of_top_blocks():
    from dynamic_gpt2.training import Stage0Trainer, stage1_selective_unfreeze

    config = DynamicConfig(
        seed=109, enable_stage1=True, stage1_unfreeze_top_n=2
    )
    via_module = _layered_model(config)
    via_method = _layered_model(config)

    module_changed = stage1_selective_unfreeze(Stage0Trainer(via_module, config))
    method_changed = Stage0Trainer(via_method, config).stage1_unfreeze()

    assert any(name.startswith("h.0.") for name in module_changed)
    assert {name.split(".")[0] for name in module_changed} == {
        name.split(".")[0] for name in method_changed
    }
    for model in (via_module, via_method):
        assert all(not param.requires_grad for param in model.base.parameters())
        assert _noncheckpoint_trainable(model.h[0], model) == []
        assert _noncheckpoint_trainable(model.h[1], model)
        assert _noncheckpoint_trainable(model.h[2], model)


def test_stage1_is_a_no_op_unless_enabled_with_a_positive_top_n():
    from dynamic_gpt2.training import Stage0Trainer

    for overrides in ({"enable_stage1": False, "stage1_unfreeze_top_n": 1},
                      {"enable_stage1": True, "stage1_unfreeze_top_n": 0}):
        config = DynamicConfig(seed=110, **overrides)
        model = _layered_model(config)
        trainer = Stage0Trainer(model, config)
        before = {
            id(param) for param in model.parameters() if param.requires_grad
        }

        assert trainer.enable_stage1_unfreeze() == []
        assert {
            id(param) for param in model.parameters() if param.requires_grad
        } == before


def test_stage1_rejects_top_n_larger_than_the_block_count():
    from dynamic_gpt2.training import Stage0Trainer

    config = DynamicConfig(
        seed=111, enable_stage1=True, stage1_unfreeze_top_n=4
    )
    trainer = Stage0Trainer(_layered_model(config), config)

    with pytest.raises(ValueError, match="exceeds"):
        trainer.enable_stage1_unfreeze()


# ---------------------------------------------------------------------------
# V2-B verification: original invariants still hold with sentiment enabled
# ---------------------------------------------------------------------------


def test_sentiment_step_keeps_kd_off_bptt_truncated_and_checksum_unchanged():
    from dynamic_gpt2.training import Stage0Trainer

    config = DynamicConfig(seed=112, enable_sentiment=True, sentiment_aux_weight=0.2)
    model = _model(config)
    trainer = Stage0Trainer(model, config)
    before = model.parameter_checksum()
    batch = _batch()
    batch["sentiment_labels"] = torch.tensor([0, 1])

    for _ in range(2):
        result = trainer.step(batch)
        assert result.finite
        assert "kd" not in result.components
        assert trainer.teacher is None
        for wrapper in model.wrapped_modules:
            for name in wrapper.state_keys():
                manager = wrapper.state_for(name)
                assert manager.S.requires_grad is False
                assert manager.S.grad_fn is None
                assert manager.B_prev.grad_fn is None

    assert model.parameter_checksum() == before


def test_sentiment_step_counts_and_repairs_nan_in_both_state_buffers():
    from dynamic_gpt2.training import Stage0Trainer

    config = DynamicConfig(seed=113, enable_sentiment=True, sentiment_aux_weight=0.2)
    model = _model(config)
    model(_batch()["input_ids"][:, :1])  # materialize fp32 state buffers
    manager = model.wte.state_for("weight")
    with torch.no_grad():
        manager.S = manager.S.detach().clone()
        manager.B_prev = manager.B_prev.detach().clone()
        manager.S[0, 0, 0] = float("nan")
        manager.B_prev[0, 0, 0] = float("inf")
    batch = _batch()
    batch["sentiment_labels"] = torch.tensor([0, 1])
    before = model.parameter_checksum()
    trainer = Stage0Trainer(model, config)
    result = trainer.step(batch)

    assert result.metrics["nan_count"] >= 2
    assert trainer.counters["nan_count"] >= 2
    assert result.finite is True
    assert result.updated is True
    assert bool(torch.isfinite(manager.S).all())
    assert bool(torch.isfinite(manager.B_prev).all())
    assert model.parameter_checksum() == before
