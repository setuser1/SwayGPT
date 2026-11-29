"""GPT-2 integration for the dynamic-neuron mechanisms (Task 9).

A :class:`DynamicGPT2Model` loads a frozen ``GPT2LMHeadModel`` checkpoint and
drives every applicable GPT-2 submodule through
:class:`~dynamic_gpt2.modules.DynamicParameterModule`: token and position
embeddings, both LayerNorms, the four Conv1D projections (QKV/attn-out and
MLP up/down) of every block, and the final LayerNorm. The language head is
*tied* to the token embedding, so it consumes the embedding wrapper's single
dynamic effective weight instead of owning a second state.

The controller does not call the stock ``GPT2Model.forward``. Instead it runs
one token at a time, which is what the §2.7 state transition describes: each
call advances dynamic state exactly once, keys/values computed with earlier
effective weights stay in an explicit KV cache, and causal attention follows
from only exposing cached (past + current) keys. Padded rows are passed to
every wrapper as ``row_mask=0`` so they neither write state nor contribute a
collective bias. All original parameters are frozen and never written.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer, GPT2LMHeadModel
from transformers.activations import ACT2FN

from .config import DynamicConfig
from .modules import DynamicParameterModule
from .state import DynamicNeuronStateManager
from .weight_range import parameter_checksum

DEFAULT_CHECKPOINT = "models/gpt2-uniform20"


def _storage_signature(tensor: torch.Tensor):
    """Identify the storage behind a tensor for deduplicated serialization.

    The frozen base is kept as a submodule for inspection while its modules are
    also wrapped, so the same checkpoint tensor is reachable under several
    names. Zero-length fp32 state buffers share ``data_ptr() == 0`` until the
    first forward, so they are identified by object identity instead.
    """
    if tensor.numel() == 0:
        return ("empty", id(tensor))
    return (
        str(tensor.device),
        int(tensor.data_ptr()),
        tuple(tensor.shape),
        str(tensor.dtype),
    )


@dataclass
class DynamicLMOutput:
    """Minimal standard-ish causal LM output (also exposes ``cache``)."""

    loss: torch.Tensor | None = None
    logits: torch.Tensor | None = None
    past_key_values: tuple | None = None
    cache: tuple | None = None


class _DynamicAttention(nn.Module):
    """QKV and output projections of one attention block, both dynamic."""

    def __init__(self, attn: nn.Module, config: DynamicConfig) -> None:
        super().__init__()
        self.c_attn = DynamicParameterModule(attn.c_attn, config)
        self.c_proj = DynamicParameterModule(attn.c_proj, config)
        self.split_size = int(attn.split_size)
        self.num_heads = int(getattr(attn, "num_heads", getattr(attn, "n_head", 0)))
        self.head_dim = int(attn.head_dim)
        scaling = getattr(attn, "scaling", None)
        if scaling is None:
            scaling = self.head_dim**-0.5
        self.scaling = float(scaling)

    def projections(self, hidden: torch.Tensor, row_mask: torch.Tensor):
        """Return the dynamic QKV tensor for the current token(s)."""
        return self.c_attn(hidden, row_mask=row_mask)

    def output(self, context: torch.Tensor, row_mask: torch.Tensor) -> torch.Tensor:
        """Project attended context back to the residual stream."""
        return self.c_proj(context, row_mask=row_mask)


class _DynamicMLP(nn.Module):
    """Feed-forward up/down projections of one block, both dynamic."""

    def __init__(self, mlp: nn.Module, config: DynamicConfig) -> None:
        super().__init__()
        self.c_fc = DynamicParameterModule(mlp.c_fc, config)
        self.c_proj = DynamicParameterModule(mlp.c_proj, config)


class _DynamicBlock(nn.Module):
    """One GPT-2 block whose affine/projection modules are all dynamic."""

    def __init__(self, block: nn.Module, config: DynamicConfig) -> None:
        super().__init__()
        self.ln_1 = DynamicParameterModule(block.ln_1, config)
        self.ln_2 = DynamicParameterModule(block.ln_2, config)
        self.attn = _DynamicAttention(block.attn, config)
        self.mlp = _DynamicMLP(block.mlp, config)


class _TiedLMHead(nn.Module):
    """LM head sharing the token embedding's one dynamic state.

    ``wte.weight`` and ``lm_head.weight`` are tied in GPT-2, so the head must
    not own a second mechanism/state. It reads the effective weight retained
    by the embedding wrapper for the current token (``S == z`` after the
    wrapper's ``step()``) and applies it as a linear head.
    """

    def __init__(
        self, embedding: DynamicParameterModule, module: nn.Module
    ) -> None:
        super().__init__()
        self.embedding = embedding
        # The frozen head is exposed for inspection/checksums; its weight is
        # the same storage as the embedding's, so no second state is created.
        self.module = module

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        effective = self.embedding.state_for("weight").S
        return torch.einsum("btd,bvd->btv", hidden_states, effective)


def _resolve_checkpoint(checkpoint: str | Path) -> Path:
    path = Path(checkpoint)
    if path.is_dir():
        return path
    candidate = Path(__file__).resolve().parents[2] / checkpoint
    if candidate.is_dir():
        return candidate
    raise FileNotFoundError(f"checkpoint directory not found: {checkpoint}")


class DynamicGPT2Model(nn.Module):
    """Frozen GPT-2 checkpoint driven by per-token dynamic weights."""

    def __init__(
        self,
        config: DynamicConfig,
        checkpoint: str | Path = DEFAULT_CHECKPOINT,
        *,
        gpt2_config: Any | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        if gpt2_config is not None:
            # Testability hook: a tiny topology with the same GPT-2 structure.
            self.base = GPT2LMHeadModel(gpt2_config)
            self.tokenizer = None
        else:
            path = _resolve_checkpoint(checkpoint)
            self.base = GPT2LMHeadModel.from_pretrained(
                str(path), local_files_only=True
            )
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(
                    str(path), local_files_only=True
                )
            except Exception:  # a checkpoint may ship config/weights only
                self.tokenizer = None
        self.generation_config = self.base.generation_config
        for param in self.base.parameters():
            param.requires_grad_(False)
        self.base.eval()
        # §2.1: record the frozen parameter checksum once at load time and
        # assert it after every generation/training step.
        self._baseline_checksum = self.parameter_checksum()
        self._sample_generator = torch.Generator(device="cpu").manual_seed(
            int(config.seed)
        )

        self.wte = DynamicParameterModule(self.base.transformer.wte, config)
        self.wpe = DynamicParameterModule(self.base.transformer.wpe, config)
        self.h = nn.ModuleList(
            [_DynamicBlock(block, config) for block in self.base.transformer.h]
        )
        self.ln_f = DynamicParameterModule(self.base.transformer.ln_f, config)
        self.lm_head = _TiedLMHead(self.wte, self.base.lm_head)
        self._activation = ACT2FN[self.base.config.activation_function]

    @property
    def hf_config(self):
        """The loaded ``GPT2Config``; ``self.config`` is the ``DynamicConfig``."""
        return self.base.config

    @property
    def gpt2_config(self):
        """Alias for :attr:`hf_config`."""
        return self.base.config

    # ------------------------------------------------------------------
    # Deduplicated serialization
    # ------------------------------------------------------------------
    def named_parameters(
        self,
        prefix: str = "",
        recurse: bool = True,
        remove_duplicate: bool = True,
    ):
        """Yield parameters once per storage, keeping the first (canonical) name.

        ``base.*`` is registered before the wrappers, so tied checkpoint weights
        keep their checkpoint-style key and wrapper aliases are skipped.
        """
        seen: set = set()
        for name, param in super().named_parameters(
            prefix=prefix, recurse=recurse, remove_duplicate=remove_duplicate
        ):
            signature = _storage_signature(param)
            if signature in seen:
                continue
            seen.add(signature)
            yield name, param

    def state_dict(self, *args, **kwargs):
        """Return a state dict with one key per unique tensor storage.

        Wrapping modules of the retained ``base`` makes the same frozen tensor
        reachable both as ``base.transformer.wte.weight`` and as wrapper
        aliases such as ``wte.module.weight``/``lm_head.module.weight``. The
        first key wins (the ``base.*`` checkpoint name); saving and loading
        this deduplicated dict round-trips without duplicate weights.
        """
        source = super().state_dict(*args, **kwargs)
        result = type(source)()
        seen: set = set()
        for key, tensor in source.items():
            signature = _storage_signature(tensor)
            if signature in seen:
                continue
            seen.add(signature)
            result[key] = tensor
        return result

    def _full_storage_aliases(self) -> dict:
        """Map every storage to all module-tree names that reach it."""
        aliases: dict = {}
        for module_name, module in self.named_modules(remove_duplicate=False):
            for collection in (module._parameters, module._buffers):
                for local_name, tensor in collection.items():
                    if tensor is None:
                        continue
                    full_name = (
                        f"{module_name}.{local_name}" if module_name else local_name
                    )
                    aliases.setdefault(_storage_signature(tensor), []).append(full_name)
        return aliases

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        """Accept deduplicated checkpoints by expanding canonical keys to aliases.

        ``nn.Module.load_state_dict`` checks against every registered name, not
        ``state_dict()``, so a checkpoint saved with deduplicated keys would
        otherwise report the wrapper aliases as missing. First present alias
        wins; full (non-deduplicated) checkpoints load unchanged.

        Two transient entries are reconciled rather than restored: batch-shaped
        ``S``/``B_prev`` state buffers (non-persistent, rebuilt per forward) and
        a stale ``collective.weight_stat`` whose width changed when a wrapper
        rebuilt its collective layer on first forward. Learned mechanism
        parameters are never skipped.
        """
        expanded = type(state_dict)(state_dict)
        if hasattr(state_dict, "_metadata"):
            expanded._metadata = dict(state_dict._metadata)

        legacy_state = {
            f"{name}.{buffer}"
            for name, module in self.named_modules()
            if isinstance(module, DynamicNeuronStateManager)
            for buffer in ("S", "B_prev")
        }
        buffers = dict(self.named_buffers())
        for key in list(expanded):
            if key in legacy_state:
                del expanded[key]  # runtime state: rebuilt from W_def on forward
            elif key.endswith(".collective.weight_stat"):
                target = buffers.get(key)
                if target is not None and tuple(target.shape) != tuple(
                    expanded[key].shape
                ):
                    expanded[key] = target.detach().clone()

        for names in self._full_storage_aliases().values():
            present = [name for name in names if name in expanded]
            if not present:
                continue
            value = expanded[present[0]]
            for name in names:
                expanded.setdefault(name, value)
        return super().load_state_dict(expanded, strict=strict, assign=assign)

    # ------------------------------------------------------------------
    # Inspection helpers
    # ------------------------------------------------------------------
    @property
    def wrapped_modules(self) -> list[DynamicParameterModule]:
        """All dynamic wrappers, in a stable order (one per module instance)."""
        modules: list[DynamicParameterModule] = [self.wte, self.wpe, self.ln_f]
        for block in self.h:
            modules.extend(
                (
                    block.ln_1,
                    block.ln_2,
                    block.attn.c_attn,
                    block.attn.c_proj,
                    block.mlp.c_fc,
                    block.mlp.c_proj,
                )
            )
        return modules

    @property
    def baseline_checksum(self) -> str:
        """Frozen parameter checksum recorded at construction (§2.1)."""
        return self._baseline_checksum

    def parameter_checksum(self) -> str:
        """Checksum of the frozen original parameters (never modified)."""
        return parameter_checksum(self.base)

    def _assert_frozen_checksum(self) -> None:
        """Raise if any frozen parameter changed since construction (§2.1)."""
        current = self.parameter_checksum()
        if current != self._baseline_checksum:
            raise RuntimeError(
                "frozen parameter checksum changed: "
                f"expected {self._baseline_checksum}, got {current}"
            )

    def effective_head_weight(self) -> torch.Tensor:
        """The one dynamic effective weight shared by embedding and head."""
        return self.wte.state_for("weight").S

    def reset_state(self, batch: int = 1) -> None:
        """Explicitly recover from a changed batch size (Task 8 contract)."""
        for wrapper in self.wrapped_modules:
            wrapper.reset(batch=batch)

    # ------------------------------------------------------------------
    # Token-step forward
    # ------------------------------------------------------------------
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        past_key_values: tuple | None = None,
        use_cache: bool = False,
        **kwargs: Any,
    ) -> DynamicLMOutput:
        if input_ids.ndim != 2:
            raise ValueError(f"input_ids must be [batch, seq], got {tuple(input_ids.shape)}")
        batch, seq = int(input_ids.shape[0]), int(input_ids.shape[1])
        device = input_ids.device
        n_positions = int(self.base.config.n_positions)
        if inputs_embeds is not None:
            if tuple(inputs_embeds.shape) != (
                batch,
                seq,
                int(self.base.config.n_embd),
            ):
                raise ValueError(
                    f"inputs_embeds must be [batch, seq, n_embd], "
                    f"got {tuple(inputs_embeds.shape)}"
                )

        if past_key_values is None:
            past_len = 0
            cache: list[tuple[list[torch.Tensor], list[torch.Tensor]]] = [
                ([], []) for _ in self.h
            ]
        else:
            if len(past_key_values) != len(self.h):
                raise ValueError(
                    f"past_key_values has {len(past_key_values)} layers, "
                    f"expected {len(self.h)}"
                )
            past_len = int(past_key_values[0][0].shape[2])
            # Keep each cached key/value tensor whole: iterating a tensor would
            # split it along the batch axis and break the stacked attention.
            cache = [([k], [v]) for k, v in past_key_values]
        if past_len + seq > n_positions:
            raise ValueError(
                f"sequence length {past_len + seq} exceeds n_positions={n_positions}"
            )

        total = past_len + seq
        if attention_mask is None:
            key_mask = torch.ones(batch, total, dtype=torch.bool, device=device)
        else:
            mask = attention_mask.to(device)
            if mask.shape[0] != batch:
                raise ValueError(
                    f"attention_mask batch {mask.shape[0]} != input batch {batch}"
                )
            if mask.shape[-1] != total:
                raise ValueError(
                    f"attention_mask length {mask.shape[-1]} != {total}"
                )
            key_mask = mask.reshape(batch, total) > 0

        logits_steps: list[torch.Tensor] = []
        for offset in range(seq):
            position = past_len + offset
            valid = key_mask[:, position].to(dtype=torch.float32)
            token_ids = input_ids[:, offset : offset + 1]
            positions = torch.arange(
                position, position + 1, device=device
            ).expand(batch, 1)

            # Explicit activation features keep the collective bias conditioned
            # on the current token, not on integer token IDs.
            token_features = (
                inputs_embeds[:, offset : offset + 1]
                if inputs_embeds is not None
                else self.wte.module(token_ids)
            )
            position_features = self.wpe.module(positions)
            token_emb = self.wte(token_ids, features=token_features, row_mask=valid)
            position_emb = self.wpe(
                positions, features=position_features, row_mask=valid
            )
            hidden = token_emb + position_emb

            for layer_index, block in enumerate(self.h):
                ln1 = block.ln_1(hidden, row_mask=valid)
                qkv = block.attn.projections(ln1, valid)
                query, key, value = qkv.split(block.attn.split_size, dim=2)
                shape = (batch, 1, block.attn.num_heads, block.attn.head_dim)
                query = query.view(shape).transpose(1, 2)
                key = key.view(shape).transpose(1, 2)
                value = value.view(shape).transpose(1, 2)

                # Past keys/values were computed with their own effective
                # weights; the cache is causal by construction.
                keys, values = cache[layer_index]
                keys.append(key)
                values.append(value)
                key_stack = torch.cat(keys, dim=2)
                value_stack = torch.cat(values, dim=2)

                scores = (query * block.attn.scaling) @ key_stack.transpose(-1, -2)
                length = int(key_stack.shape[2])
                allowed = key_mask[:, :length].reshape(batch, 1, 1, length)
                scores = scores.masked_fill(
                    ~allowed, torch.finfo(scores.dtype).min
                )
                weights = torch.softmax(scores, dim=-1)
                weights = torch.where(
                    allowed.any(dim=-1, keepdim=True),
                    weights,
                    torch.zeros_like(weights),
                )
                context = (weights @ value_stack).transpose(1, 2).reshape(
                    batch, 1, -1
                )
                attended = block.attn.output(context, valid)
                hidden = hidden + attended

                ln2 = block.ln_2(hidden, row_mask=valid)
                up = block.mlp.c_fc(ln2, row_mask=valid)
                down = block.mlp.c_proj(self._activation(up), row_mask=valid)
                hidden = hidden + down

            hidden = self.ln_f(hidden, row_mask=valid)
            logits_steps.append(self.lm_head(hidden))

        logits = torch.cat(logits_steps, dim=1)
        loss = None
        if labels is not None:
            shifted_labels = labels.to(device)[:, 1:].contiguous()
            if shifted_labels.numel():
                loss = F.cross_entropy(
                    logits[:, :-1].reshape(-1, logits.shape[-1]).float(),
                    shifted_labels.reshape(-1),
                    ignore_index=-100,
                )
            else:
                loss = logits.sum() * 0
        result_cache = (
            tuple((torch.cat(k, dim=2), torch.cat(v, dim=2)) for k, v in cache)
            if use_cache
            else None
        )
        return DynamicLMOutput(
            loss=loss,
            logits=logits,
            past_key_values=result_cache,
            cache=result_cache,
        )

    # ------------------------------------------------------------------
    # Incremental generation
    # ------------------------------------------------------------------
    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 20,
        attention_mask: torch.Tensor | None = None,
        do_sample: bool = False,
        temperature: float = 1.0,
        top_k: int | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Greedy (or sampled) decode, processing exactly one token per step."""
        if input_ids.ndim != 2:
            raise ValueError("input_ids must be [batch, seq]")
        if "max_length" in kwargs:
            max_new_tokens = int(kwargs["max_length"]) - int(input_ids.shape[1])
        max_new_tokens = int(max_new_tokens)
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be >= 0")
        device = input_ids.device
        batch = int(input_ids.shape[0])
        prompt_len = int(input_ids.shape[1])
        if attention_mask is None:
            mask = torch.ones(batch, prompt_len, dtype=torch.long, device=device)
        else:
            mask = attention_mask.to(device).reshape(batch, prompt_len) > 0

        out = self(
            input_ids, attention_mask=mask.to(dtype=torch.float32), use_cache=True
        )
        cache = out.past_key_values
        generated: list[torch.Tensor] = []
        for _ in range(max_new_tokens):
            logits = out.logits[:, -1].float()
            if do_sample:
                if top_k is not None and top_k > 0:
                    cutoff = torch.topk(logits, min(int(top_k), logits.shape[-1])).values[
                        ..., -1:
                    ]
                    logits = torch.where(
                        logits < cutoff, torch.full_like(logits, -float("inf")), logits
                    )
                probs = torch.softmax(logits / max(float(temperature), 1e-6), dim=-1)
                next_token = torch.multinomial(
                    probs.cpu(), 1, generator=self._sample_generator
                ).to(device)
            else:
                next_token = logits.argmax(dim=-1, keepdim=True)
            generated.append(next_token)
            mask = torch.cat(
                (mask, torch.ones(batch, 1, dtype=torch.bool, device=device)), dim=-1
            )
            out = self(
                next_token,
                attention_mask=mask.to(dtype=torch.float32),
                past_key_values=cache,
                use_cache=True,
            )
            cache = out.past_key_values
        result = (
            torch.cat([input_ids] + generated, dim=-1)
            if generated
            else input_ids
        )
        self._assert_frozen_checksum()
        return result


__all__ = ["DynamicGPT2Model", "DynamicLMOutput"]
