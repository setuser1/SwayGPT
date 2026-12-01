"""Tiny GPT-2 twin mock-up: a fair, small-scale dynamic-vs-static test.

The full-checkpoint comparison in :mod:`evaluation.train_compare` mixes the
dynamic mechanism with GPT-2's ~8M-page pretraining advantage, code maturity
and batch-size differences (see ``spec/ideas.md`` "Mock-up model").  This
module builds two models with the *same* initial GPT-2 weights:

* a **dynamic twin** — :class:`~dynamic_gpt2.model.DynamicGPT2Model` around a
  small GPT-2 topology, training only the new mechanism parameters while the
  checkpoint weights stay frozen;
* a **static twin** — a plain :class:`transformers.GPT2LMHeadModel` with the
  same topology, initialized by copying the dynamic twin's ``.base`` state
  dict, training every parameter.

Both twins therefore start from identical weights and see identical batches.
:func:`training_pair` returns two AdamW optimizers with the same learning rate:
one over the dynamic mechanism parameters only, one over all static parameters.

The mock-up is CPU-only by design (no MPS/GPU) and is a diagnostic, not a
superiority claim: a single seed pair, few steps and a tiny model say nothing
about language ability at GPT-2 scale.
"""

from __future__ import annotations

from dataclasses import replace

import torch
from torch import nn
from transformers import GPT2Config, GPT2LMHeadModel

from .config import DynamicConfig
from .model import DynamicGPT2Model

#: Size of the GPT-2 byte-level BPE vocabulary (``GPT2TokenizerFast``).
GPT2_VOCAB_SIZE = 50257

#: Small topology chosen for the mock-up (spec/ideas.md "Mock-up model").
MOCKUP_N_LAYER = 4
MOCKUP_N_EMBD = 128
MOCKUP_N_HEAD = 4
MOCKUP_N_POSITIONS = 256

DEFAULT_LR = 1e-4


def small_gpt2_config(vocab_size: int = GPT2_VOCAB_SIZE) -> GPT2Config:
    """Return the small GPT-2 topology used by both twins.

    Dropout is disabled so the static twin introduces no hidden RNG stream and
    the two runs differ only by the dynamic mechanism. The vocabulary matches
    the real GPT-2 tokenizer so the Dolly batches need no resized embedding.
    """
    return GPT2Config(
        vocab_size=int(vocab_size),
        n_positions=MOCKUP_N_POSITIONS,
        n_ctx=MOCKUP_N_POSITIONS,
        n_embd=MOCKUP_N_EMBD,
        n_layer=MOCKUP_N_LAYER,
        n_head=MOCKUP_N_HEAD,
        bos_token_id=50256,
        eos_token_id=50256,
        pad_token_id=50256,
        tie_word_embeddings=True,
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        attn_pdrop=0.0,
        activation_function="gelu_new",
    )


def build_twin_models(
    config: DynamicConfig, seed: int = 0
) -> tuple[DynamicGPT2Model, GPT2LMHeadModel, GPT2Config]:
    """Build the dynamic and static twins from identical initial weights.

    Args:
        config: Dynamic mechanism config. Its ``seed`` is replaced by ``seed``
            for the copy used by the dynamic model, so the same ``seed``
            argument always produces the same mechanisms and weights.
        seed: Seed for PyTorch's global RNG (base weight initialization) and
            for the dynamic mechanism's private samplers.

    Returns:
        ``(dynamic_model, static_model, gpt2_config)``. The static model is a
        separate module with real copies of every base weight; it shares no
        parameter storage with the dynamic twin (the tied ``wte``/LM head
        storage is preserved inside each model).
    """
    seeded_config = replace(config, seed=int(seed))
    gpt2_config = small_gpt2_config()

    torch.manual_seed(int(seed))
    dynamic_model = DynamicGPT2Model(
        seeded_config, checkpoint=None, gpt2_config=gpt2_config
    )

    # Build the static twin and overwrite its random init with the dynamic
    # twin's frozen base. ``load_state_dict`` respects GPT-2's tied storage, so
    # ``wte`` and the LM head remain one tensor per model.
    static_model = GPT2LMHeadModel(gpt2_config)
    static_model.load_state_dict(dynamic_model.base.state_dict())
    static_model.train()

    return dynamic_model, static_model, gpt2_config


def training_pair(
    dynamic_model: DynamicGPT2Model,
    static_model: GPT2LMHeadModel,
    lr: float = DEFAULT_LR,
) -> tuple[torch.optim.AdamW, torch.optim.AdamW]:
    """Return AdamW optimizers for the two twins with an identical ``lr``.

    The dynamic optimizer sees only ``requires_grad`` mechanism parameters (the
    frozen base is excluded). The static optimizer sees every static parameter.
    Both use AdamW defaults so the only intended difference is the parameter
    set the mechanism acts on.
    """
    dynamic_params = [
        param for param in dynamic_model.parameters() if param.requires_grad
    ]
    static_params = [
        param for param in static_model.parameters() if param.requires_grad
    ]
    if not dynamic_params:
        raise ValueError("dynamic model has no trainable mechanism parameters")
    if not static_params:
        raise ValueError("static model has no trainable parameters")
    if any(param.requires_grad for param in dynamic_model.base.parameters()):
        raise AssertionError(
            "dynamic base parameters must stay frozen; training_pair only "
            "optimizes the new mechanism parameters"
        )
    return (
        torch.optim.AdamW(dynamic_params, lr=float(lr)),
        torch.optim.AdamW(static_params, lr=float(lr)),
    )


@torch.no_grad()
def detach_dynamic_state(dynamic_model: DynamicGPT2Model) -> None:
    """Cut BPTT at a batch-step boundary, as ``Stage0Trainer`` does.

    The dynamic twin retains its per-token ``S``/``B_prev`` buffers between
    forwards. Without detaching them, a second backward pass would reuse a
    freed graph. Call this before each training step; the retained values still
    carry across steps, only their autograd history is dropped.
    """
    for wrapper in dynamic_model.wrapped_modules:
        for name in wrapper.state_keys():
            manager = wrapper.state_for(name)
            if manager.S is not None:
                manager.S = manager.S.detach()
            if manager.B_prev is not None:
                manager.B_prev = manager.B_prev.detach()


# ---------------------------------------------------------------------------
# Verification helpers
# ---------------------------------------------------------------------------


def _twin_state_pairs(dynamic_model, static_model):
    """Yield ``(key, dynamic_tensor, static_tensor)`` for matching base keys."""
    dynamic_state = dynamic_model.base.state_dict()
    static_state = static_model.state_dict()
    missing = sorted(set(dynamic_state) - set(static_state))
    extra = sorted(set(static_state) - set(dynamic_state))
    if missing or extra:
        raise AssertionError(
            "twin state dicts have different keys: "
            f"missing in static={missing}, extra in static={extra}"
        )
    for key, dynamic_tensor in dynamic_state.items():
        yield key, dynamic_tensor, static_state[key]


def initial_weights_match(
    dynamic_model: DynamicGPT2Model,
    static_model: GPT2LMHeadModel,
    atol: float = 0.0,
    rtol: float = 0.0,
) -> bool:
    """Return whether the twins' initial GPT-2 weights are equal.

    Exact equality is the default: :func:`build_twin_models` copies the state
    dict, so any tolerance indicates a bug rather than numerical drift.
    """
    for _, dynamic_tensor, static_tensor in _twin_state_pairs(
        dynamic_model, static_model
    ):
        if dynamic_tensor.shape != static_tensor.shape:
            return False
        if not torch.allclose(
            dynamic_tensor.detach().to(dtype=torch.float32),
            static_tensor.detach().to(dtype=torch.float32),
            atol=float(atol),
            rtol=float(rtol),
        ):
            return False
    return True


def assert_initial_weights_match(
    dynamic_model: DynamicGPT2Model,
    static_model: GPT2LMHeadModel,
    atol: float = 0.0,
    rtol: float = 0.0,
) -> None:
    """Raise a descriptive ``AssertionError`` unless the twins start equal."""
    mismatched = [
        key
        for key, dynamic_tensor, static_tensor in _twin_state_pairs(
            dynamic_model, static_model
        )
        if dynamic_tensor.shape != static_tensor.shape
        or not torch.allclose(
            dynamic_tensor.detach().to(dtype=torch.float32),
            static_tensor.detach().to(dtype=torch.float32),
            atol=float(atol),
            rtol=float(rtol),
        )
    ]
    if mismatched:
        raise AssertionError(
            "twin initial weights differ for: " + ", ".join(mismatched[:10])
        )
    if (
        static_model.transformer.wte.weight.data_ptr()
        == dynamic_model.base.transformer.wte.weight.data_ptr()
    ):
        raise AssertionError(
            "static twin aliases the dynamic twin's embedding storage; it must "
            "own an independent copy"
        )


def snapshot_parameters(model: nn.Module) -> dict[str, torch.Tensor]:
    """Return a detached copy of every uniquely named parameter.

    ``named_parameters`` is used directly (it de-duplicates tied storages for
    the dynamic model and for GPT-2's tied embedding/head) so before/after
    snapshots compare like with like.
    """
    return {
        name: param.detach().clone() for name, param in model.named_parameters()
    }


def changed_parameter_names(
    before: dict[str, torch.Tensor], model: nn.Module
) -> list[str]:
    """Return sorted names whose values differ from a :func:`snapshot_parameters`."""
    current = snapshot_parameters(model)
    changed = [
        name
        for name, value in before.items()
        if name in current and not torch.equal(value, current[name])
    ]
    return sorted(changed)


def _parameter_storage_ids(model: nn.Module) -> set[tuple[str, int]]:
    return {
        (str(param.device), int(param.data_ptr()))
        for param in model.parameters()
        if param.numel() > 0
    }


def shared_parameter_storages(
    dynamic_model: nn.Module, static_model: nn.Module
) -> set[tuple[str, int]]:
    """Return parameter storages reachable from both twins (should be empty)."""
    return _parameter_storage_ids(dynamic_model) & _parameter_storage_ids(static_model)


def assert_independent_updates(
    dynamic_before: dict[str, torch.Tensor],
    static_before: dict[str, torch.Tensor],
    dynamic_model: DynamicGPT2Model,
    static_model: GPT2LMHeadModel,
) -> None:
    """Assert that a training step updated each twin without crossing over.

    Checks that the dynamic twin's frozen base still matches its construction
    checksum, that its mechanism parameters changed while no ``base.*``
    parameter did, that the static twin's parameters changed, and that the two
    models share no parameter storage.
    """
    if dynamic_model.parameter_checksum() != dynamic_model.baseline_checksum:
        raise AssertionError("dynamic frozen base changed during training")

    dynamic_changed = changed_parameter_names(dynamic_before, dynamic_model)
    static_changed = changed_parameter_names(static_before, static_model)
    if not dynamic_changed:
        raise AssertionError("dynamic mechanism parameters did not update")
    if not static_changed:
        raise AssertionError("static parameters did not update")
    frozen_changed = [
        name for name in dynamic_changed if name.startswith("base.")
    ]
    if frozen_changed:
        raise AssertionError(
            "frozen dynamic base parameters changed: " + ", ".join(frozen_changed[:10])
        )
    overlap = shared_parameter_storages(dynamic_model, static_model)
    if overlap:
        raise AssertionError(
            f"twins share {len(overlap)} parameter storage(s); updates are not independent"
        )


__all__ = [
    "GPT2_VOCAB_SIZE",
    "MOCKUP_N_EMBD",
    "MOCKUP_N_HEAD",
    "MOCKUP_N_LAYER",
    "MOCKUP_N_POSITIONS",
    "assert_independent_updates",
    "assert_initial_weights_match",
    "build_twin_models",
    "changed_parameter_names",
    "detach_dynamic_state",
    "initial_weights_match",
    "shared_parameter_storages",
    "small_gpt2_config",
    "snapshot_parameters",
    "training_pair",
]
