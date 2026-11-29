"""Tests for Task 9: GPT-2 model integration.

The controller drives a frozen GPT-2 checkpoint through per-token dynamic
wrappers. These tests pin the observable contract: the checkpoint and its
config/tokenizer are preserved, the frozen checksum survives forward/backward
and generation, the head shares the tied embedding state, prefix logits are
causal, padded rows never write state, the KV-cache path agrees with a full
forward, and 128 decode steps stay finite.
"""

from pathlib import Path

import pytest
import torch
from torch.nn import functional as F
from transformers import GPT2Config, GPT2LMHeadModel

from dynamic_gpt2.config import DynamicConfig
from dynamic_gpt2.model import DynamicGPT2Model, DynamicLMOutput
from dynamic_gpt2.modules import DynamicParameterModule
from dynamic_gpt2.weight_range import parameter_checksum


REPO = Path(__file__).resolve().parents[2]
CHECKPOINT = REPO / "models" / "gpt2-uniform20"


def _gpt2_config(
    *,
    n_layer: int = 2,
    n_embd: int = 32,
    n_head: int = 4,
    n_positions: int = 256,
    vocab: int = 128,
) -> GPT2Config:
    """Tiny GPT-2 topology so integration tests stay fast and deterministic."""
    return GPT2Config(
        vocab_size=vocab,
        n_positions=n_positions,
        n_ctx=n_positions,
        n_embd=n_embd,
        n_layer=n_layer,
        n_head=n_head,
        bos_token_id=1,
        eos_token_id=1,
        pad_token_id=0,
        tie_word_embeddings=True,
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        attn_pdrop=0.0,
        activation_function="gelu_new",
    )


def _model(seed: int = 0, **kwargs) -> DynamicGPT2Model:
    # Identical frozen base weights across models; only the dynamic seed varies.
    torch.manual_seed(1234)
    return DynamicGPT2Model(
        DynamicConfig(seed=seed), checkpoint=None, gpt2_config=_gpt2_config(**kwargs)
    )


def _storage_signature(tensor: torch.Tensor):
    """Storage identity; zero-length buffers have no data_ptr to compare."""
    if tensor.numel() == 0:
        return ("empty", id(tensor))
    return (str(tensor.device), tensor.data_ptr(), tuple(tensor.shape), str(tensor.dtype))


def test_loads_checkpoint_preserves_config_tokenizer_and_tied_weights():
    model = DynamicGPT2Model(DynamicConfig(seed=0))

    assert model.base.config.model_type == "gpt2"
    assert (model.base.config.n_layer, model.base.config.n_embd) == (12, 768)
    assert model.config.seed == 0
    assert model.tokenizer is not None
    assert model.generation_config is model.base.generation_config
    assert len(model.h) == 12
    assert (
        model.base.transformer.wte.weight.data_ptr()
        == model.base.lm_head.weight.data_ptr()
    )
    assert all(not param.requires_grad for param in model.base.parameters())
    # The head consumes the embedding's one dynamic state; it owns no second.
    assert model.lm_head.embedding is model.wte
    assert "weight" in model.wte.state_keys()
    assert len(model.wrapped_modules) == 3 + 12 * 6


def test_hf_config_is_exposed_separately_from_the_dynamic_config():
    dynamic = DynamicConfig(seed=51)
    torch.manual_seed(1234)
    model = DynamicGPT2Model(
        dynamic, checkpoint=None, gpt2_config=_gpt2_config(n_embd=32)
    )

    assert model.config is dynamic
    assert model.config.seed == 51
    assert model.hf_config is model.base.config
    assert model.gpt2_config is model.base.config
    assert model.hf_config.n_embd == 32
    assert not hasattr(model.hf_config, "seed")


def test_state_dict_and_named_parameters_deduplicate_storage():
    model = _model(seed=53)

    seen: dict = {}
    for key, tensor in model.state_dict().items():
        signature = _storage_signature(tensor)
        assert signature not in seen, f"{key} duplicates {seen[signature]}"
        seen[signature] = key
    assert "base.transformer.wte.weight" in seen.values()
    assert "wte.module.weight" not in seen.values()
    assert "lm_head.module.weight" not in seen.values()

    param_seen: set = set()
    for name, param in model.named_parameters():
        signature = _storage_signature(param)
        assert signature not in param_seen, f"{name} duplicates a parameter storage"
        param_seen.add(signature)


def test_deduplicated_state_dict_round_trips_through_load_state_dict():
    model = _model(seed=55)
    saved = model.state_dict()

    result = model.load_state_dict(saved)

    assert not result.missing_keys
    assert not result.unexpected_keys


def test_every_base_parameter_is_wrapped_and_has_a_dynamic_state():
    model = _model(seed=2)

    base_ids = {id(param) for param in model.base.parameters()}
    wrapped_ids = {
        id(param)
        for wrapper in model.wrapped_modules
        for param in wrapper.module.parameters()
    }
    assert base_ids == wrapped_ids
    for wrapper in model.wrapped_modules:
        for name in wrapper.state_keys():
            manager = wrapper.state_for(name)
            assert manager.shape == tuple(wrapper.module.state_dict()[name].shape)
            assert wrapper._default[name].dtype == torch.float32


def test_forward_returns_standard_loss_and_logits():
    model = _model(seed=3)
    ids = torch.randint(1, 128, (2, 5))
    labels = ids.clone()
    labels[1, 4] = -100
    before = parameter_checksum(model.base)

    out = model(ids, labels=labels)

    assert isinstance(out, DynamicLMOutput)
    assert out.logits.shape == (2, 5, 128)
    assert out.loss is not None and out.loss.ndim == 0
    assert bool(torch.isfinite(out.logits).all())
    assert bool(torch.isfinite(out.loss))
    expected = F.cross_entropy(
        out.logits[:, :-1].reshape(-1, 128).float(),
        labels[:, 1:].reshape(-1),
        ignore_index=-100,
    )
    assert torch.allclose(out.loss, expected)
    assert parameter_checksum(model.base) == before


def test_inputs_embeds_are_routed_as_dynamic_embedding_features():
    default = _model(seed=43)
    explicit = _model(seed=43)
    changed = _model(seed=43)
    ids = torch.randint(1, 128, (2, 4))
    embeddings = default.base.transformer.wte(ids)
    other_embeddings = torch.randn_like(embeddings) * 3
    # Features steer B through the learned direction readout (zero at init).
    for model in (default, explicit, changed):
        for wrapper in model.wrapped_modules:
            with torch.no_grad():
                wrapper.collective.direction_selector.q.fill_(0.5)

    baseline = default(ids).logits
    supplied = explicit(ids, inputs_embeds=embeddings).logits
    different = changed(ids, inputs_embeds=other_embeddings).logits

    assert torch.equal(baseline, supplied)
    assert not torch.allclose(baseline, different)


def test_checksum_unchanged_after_forward_and_backward():
    model = _model(seed=5)
    before = parameter_checksum(model.base)
    ids = torch.randint(1, 128, (2, 4))
    labels = ids.clone()

    out = model(ids, labels=labels)
    out.loss.backward()

    assert parameter_checksum(model.base) == before
    assert all(param.grad is None for param in model.base.parameters())
    grads = [
        name
        for name, param in model.named_parameters()
        if param.requires_grad and param.grad is not None
    ]
    assert grads, "dynamic mechanism parameters must receive gradients"


def test_prefix_logits_are_causal_and_ignore_future_tokens():
    full = _model(seed=7)
    truncated = _model(seed=7)
    changed_future = _model(seed=7)
    ids = torch.randint(1, 128, (1, 5))
    other = ids.clone()
    other[0, 3:] = torch.randint(1, 128, (1, 2))

    logits_full = full(ids).logits
    logits_trunc = truncated(ids[:, :3]).logits
    logits_other = changed_future(other).logits

    assert torch.equal(logits_full[:, :3], logits_trunc)
    assert torch.equal(logits_full[:, :3], logits_other[:, :3])
    assert not torch.allclose(logits_full[:, 3:], logits_other[:, 3:])


def test_attention_mask_padded_rows_do_not_change_state():
    model = _model(seed=11)
    ids = torch.randint(1, 128, (2, 4))
    mask = torch.tensor([[1, 1, 1, 1], [0, 0, 0, 0]])
    model(ids[:, :1])  # materialize the fp32 state buffers for both rows
    before = [
        (wrapper, name, wrapper.state_for(name).S.detach().clone(),
         wrapper.state_for(name).B_prev.detach().clone())
        for wrapper in model.wrapped_modules
        for name in wrapper.state_keys()
    ]

    out = model(ids, attention_mask=mask)

    assert bool(torch.isfinite(out.logits).all())
    for wrapper, name, s_before, b_before in before:
        manager = wrapper.state_for(name)
        assert torch.equal(manager.S[1], s_before[1])
        assert torch.equal(manager.B_prev[1], b_before[1])
        assert not torch.equal(manager.S[0], s_before[0])


def test_variable_lengths_match_single_row():
    batched = _model(seed=13)
    single = _model(seed=13)
    ids = torch.randint(1, 128, (2, 4))
    mask = torch.tensor([[1, 1, 1, 1], [0, 0, 1, 1]])

    out_batched = batched(ids, attention_mask=mask).logits
    out_single = single(ids[:, :1]).logits

    assert torch.equal(out_batched[0, :1], out_single[0])
    assert out_batched.shape == (2, 4, 128)


def test_kv_cache_one_token_step_matches_full_forward():
    full = _model(seed=17)
    incremental = _model(seed=17)
    ids = torch.randint(1, 128, (1, 4))

    logits_full = full(ids, use_cache=True).logits
    first = incremental(ids[:, :3], use_cache=True)
    assert first.past_key_values is not None
    assert first.past_key_values[0][0].shape == (1, 4, 3, 8)
    last = incremental(
        ids[:, 3:], past_key_values=first.past_key_values, use_cache=True
    ).logits

    assert torch.equal(logits_full[:, 3:], last)


def test_generate_uses_one_token_at_a_time_and_matches_manual_steps():
    model = _model(seed=19)
    ids = torch.randint(1, 128, (1, 2))

    generated = model.generate(ids, max_new_tokens=3)

    # A fresh model with the same seed: the first one's generators advanced.
    manual = _model(seed=19)
    out = manual(ids, use_cache=True)
    cache = out.past_key_values
    expected = [out.logits[:, -1].argmax(dim=-1, keepdim=True)]
    for _ in range(2):
        step = manual(expected[-1], past_key_values=cache, use_cache=True)
        cache = step.past_key_values
        expected.append(step.logits[:, -1].argmax(dim=-1, keepdim=True))
    expected_ids = torch.cat([ids] + expected, dim=-1)

    assert generated.shape == (1, 5)
    assert torch.equal(generated, expected_ids)


def test_128_step_generation_is_finite_and_preserves_checksum():
    model = _model(seed=23, n_layer=1, n_embd=16, n_head=2, n_positions=256)
    ids = torch.randint(1, 128, (1, 2))
    before = parameter_checksum(model.base)

    generated = model.generate(ids, max_new_tokens=128)

    assert generated.shape == (1, 130)
    assert bool(torch.isfinite(generated).all())
    assert parameter_checksum(model.base) == before


def test_batch_rows_are_state_independent():
    left = _model(seed=29)
    right = _model(seed=29)
    ids = torch.randint(1, 128, (2, 4))
    changed = ids.clone()
    changed[1] = torch.randint(1, 128, (1, 4))

    out_left = left(ids).logits
    out_right = right(changed).logits

    assert torch.equal(out_left[0], out_right[0])
    assert not torch.allclose(out_left[1], out_right[1])
    for wrapper_left, wrapper_right in zip(
        left.wrapped_modules, right.wrapped_modules
    ):
        for name in wrapper_left.state_keys():
            assert torch.equal(
                wrapper_left.state_for(name).S[0],
                wrapper_right.state_for(name).S[0],
            )


def test_reset_state_recovers_from_a_batch_size_change():
    model = _model(seed=47)
    model(torch.randint(1, 128, (2, 3)))

    with pytest.raises(ValueError, match="batch"):
        model(torch.randint(1, 128, (1, 3)))

    model.reset_state(batch=1)
    out = model(torch.randint(1, 128, (1, 3)))
    assert out.logits.shape == (1, 3, 128)


def test_seed_reproducibility_and_fp32_state():
    left = _model(seed=31)
    right = _model(seed=31)
    other = _model(seed=32)
    ids = torch.randint(1, 128, (2, 3))

    logits_left = left(ids).logits
    logits_right = right(ids).logits
    logits_other = other(ids).logits

    assert torch.equal(logits_left, logits_right)
    assert not torch.allclose(logits_left, logits_other)
    for wrapper in left.wrapped_modules:
        for name in wrapper.state_keys():
            manager = wrapper.state_for(name)
            assert manager.S.dtype == torch.float32
            assert manager.B_prev.dtype == torch.float32


def test_tied_head_uses_the_single_dynamic_embedding_state():
    model = _model(seed=37)
    ids = torch.randint(1, 128, (2, 3))
    model(ids)

    assert model.lm_head.module is model.base.lm_head
    assert model.lm_head.embedding is model.wte
    effective = model.effective_head_weight()
    assert effective is model.wte.state_for("weight").S
    assert not torch.equal(effective, model.base.lm_head.weight.float())
    probe = torch.randn(2, 1, 32)
    assert torch.equal(
        model.lm_head(probe), torch.einsum("btd,bvd->btv", probe, effective)
    )


def test_post_forward_checkpoint_loads_into_a_fresh_model():
    original = _model(seed=61)
    ids = torch.randint(1, 128, (2, 4))
    original(ids)  # materialize the batch-shaped dynamic state buffers
    saved = original.state_dict()

    fresh = _model(seed=61)
    result = fresh.load_state_dict(saved)

    assert not result.missing_keys
    assert not result.unexpected_keys
    out = fresh(torch.randint(1, 128, (2, 4)))
    assert bool(torch.isfinite(out.logits).all())


def test_legacy_checkpoint_with_batch_shaped_state_buffers_loads():
    from dynamic_gpt2.state import DynamicNeuronStateManager

    model = _model(seed=63)
    model(torch.randint(1, 128, (2, 4)))
    legacy = type(model.state_dict())(model.state_dict())
    for name, module in model.named_modules():
        if isinstance(module, DynamicNeuronStateManager):
            for buffer in ("S", "B_prev"):
                legacy[f"{name}.{buffer}"] = getattr(module, buffer).clone()

    fresh = _model(seed=63)
    result = fresh.load_state_dict(legacy)

    assert not result.missing_keys
    assert not result.unexpected_keys
    out = fresh(torch.randint(1, 128, (2, 4)))
    assert bool(torch.isfinite(out.logits).all())


def test_generate_records_baseline_checksum_and_asserts_it(monkeypatch):
    model = _model(seed=67, n_layer=1, n_embd=16, n_head=2)
    ids = torch.randint(1, 128, (1, 3))
    assert model.baseline_checksum == model.parameter_checksum()

    generated = model.generate(ids, max_new_tokens=2)

    assert bool(torch.isfinite(generated).all())
    assert model.baseline_checksum == model.parameter_checksum()
    monkeypatch.setattr(model, "parameter_checksum", lambda: "corrupted")
    with pytest.raises(RuntimeError, match="checksum"):
        model.generate(ids, max_new_tokens=1)


def test_wrapped_gpt2_submodule_types_support_forward_and_backward():
    torch.manual_seed(41)
    base = GPT2LMHeadModel(_gpt2_config()).eval()
    x = torch.randn(2, 3, 32)
    wide = torch.randn(2, 3, 128)  # MLP inner width = 4 * n_embd
    ids = torch.randint(0, 128, (2, 3))
    cases = [
        ("wte", base.transformer.wte, (ids,), {"features": x}),
        ("wpe", base.transformer.wpe, (torch.arange(3).expand(2, 3),), {"features": x}),
        ("ln_1", base.transformer.h[0].ln_1, (x,), {}),
        ("ln_2", base.transformer.h[0].ln_2, (x,), {}),
        ("ln_f", base.transformer.ln_f, (x,), {}),
        ("c_attn", base.transformer.h[0].attn.c_attn, (x,), {}),
        ("attn_proj", base.transformer.h[0].attn.c_proj, (x,), {}),
        ("c_fc", base.transformer.h[0].mlp.c_fc, (x,), {}),
        ("mlp_proj", base.transformer.h[0].mlp.c_proj, (wide,), {}),
        ("lm_head", base.lm_head, (x,), {}),
    ]
    for name, module, args, kwargs in cases:
        before = parameter_checksum(module)
        wrapped = DynamicParameterModule(module, DynamicConfig(seed=41))
        out = wrapped(*args, **kwargs)
        out.sum().backward()
        assert bool(torch.isfinite(out).all()), name
        assert parameter_checksum(module) == before, name
