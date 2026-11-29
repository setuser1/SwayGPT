"""Stage 0 training harness (spec §9, Task 10).

Only the newly introduced mechanism parameters are trained: every original
GPT-2 parameter stays frozen and checksummed.  One batch step minimizes::

    L = L_LM + beta * H(p) + kappa * mean(z^2) + eta * drift + tau * KD

where ``z`` is the effective weight produced by §2.7 and ``drift`` is the
mean-squared shift of the retained state from ``W_def`` (our provisional
definition, recorded in ``spec/decisions.md``).  KD is optional and off by
default: the shipped base is randomly reinitialized, so a teacher is only
loaded when ``config.enable_kd`` is explicitly true.

The model advances one token at a time and its state buffers retain grad graphs
(BPTT style).  This harness truncates them at both ends of every ``step`` so a
long training run cannot accumulate an unbounded graph, counts non-finite
elements in **both** §2.7 buffers (§8) and repairs them before they can enter a
forward (``S`` with ``W_def``, the ``B_prev`` bias with zero), skipping the
optimizer update if a forward still produces non-finite values.  All logging
counters required by §8 are returned per step and accumulated in
:attr:`Stage0Trainer.counters`.

When ``config.enable_sentiment`` is true, a batch carrying ``sentiment_labels``
adds ``config.sentiment_aux_weight * CE(sentiment_logits, labels)`` unless the
model already owns that term: a model-provided ``sentiment_loss`` is reported
in the components but never added a second time, because the canonical model
contract includes it in ``output.loss``.  KD remains gated off unless
``config.enable_kd`` is set and a teacher is available.  Stage 1 optional
selective unfreezing is provided by
:meth:`Stage0Trainer.enable_stage1_unfreeze` (a no-op unless
``config.enable_stage1`` is set).
"""

from __future__ import annotations

import math
import random
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch
from torch.nn import functional as F

try:  # numpy is optional for this project; seed it when present (spec §6).
    import numpy as np
except ImportError:  # pragma: no cover - environment dependent
    np = None

from .collective import CollectiveInputLayer, GlobalBiasDirectionSelector
from .config import DynamicConfig
from .operations import OperationOrderSelector, OperationPairSelector
from .weight_range import parameter_checksum

DEFAULT_LR = 1e-3
DEFAULT_KAPPA = 1e-4
DEFAULT_ETA = 1e-4
DEFAULT_MAX_GRAD_NORM = 1.0
DEFAULT_KD_TAU = 1.0


@dataclass
class StepResult:
    """Loss, objective components and §8 logging counters for one batch step."""

    loss: float
    components: dict[str, float]
    metrics: dict[str, Any]
    finite: bool
    updated: bool

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable copy for the ablation runner."""
        return {
            "loss": self.loss,
            "components": dict(self.components),
            "metrics": {
                key: list(value) if isinstance(value, list) else value
                for key, value in self.metrics.items()
            },
            "finite": self.finite,
            "updated": self.updated,
        }


def set_seed(seed: int) -> None:
    """Seed Python, numpy (when installed) and torch from one run seed."""
    value = int(seed)
    random.seed(value)
    if np is not None:
        np.random.seed(value % (2**32))
    torch.manual_seed(value)
    if torch.cuda.is_available():  # pragma: no cover - CPU test environment
        torch.cuda.manual_seed_all(value)


def _frozen_checksum(model: Any) -> str:
    """Read a model's frozen-parameter checksum (§2.1).

    :class:`~dynamic_gpt2.model.DynamicGPT2Model` exposes the checksum of its
    frozen base directly; the fallback supports other checkpointed wrappers.
    """
    checksum = getattr(model, "parameter_checksum", None)
    if callable(checksum):
        return checksum()
    return parameter_checksum(model)


def coerce_batch(batch: Any) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Return ``(input_ids, labels, attention_mask)`` from a supported batch.

    Accepted forms: a mapping with ``input_ids`` (plus optional ``labels`` and
    ``attention_mask``), a ``(input_ids, labels, attention_mask)`` sequence, or
    a bare 2-D token tensor (labels default to the input IDs).
    """
    if isinstance(batch, dict):
        if "input_ids" not in batch:
            raise ValueError("batch mapping must contain 'input_ids'")
        ids = batch["input_ids"]
        labels = batch.get("labels", ids)
        mask = batch.get("attention_mask")
    elif isinstance(batch, (tuple, list)):
        if not batch:
            raise ValueError("batch sequence must contain at least input_ids")
        ids = batch[0]
        labels = batch[1] if len(batch) > 1 else ids
        mask = batch[2] if len(batch) > 2 else None
    elif torch.is_tensor(batch):
        ids, labels, mask = batch, batch, None
    else:
        raise TypeError(f"batch must be a mapping, sequence, or tensor, got {type(batch).__name__}")
    if not torch.is_tensor(ids) or ids.ndim != 2:
        raise ValueError("input_ids must be a 2-D [batch, seq] tensor")
    if labels is not None and not torch.is_tensor(labels):
        raise ValueError("labels must be a tensor or None")
    if mask is not None and not torch.is_tensor(mask):
        raise ValueError("attention_mask must be a tensor or None")
    return ids, labels, mask


def _sentiment_labels_from_batch(batch: Any) -> torch.Tensor | None:
    """Return ``sentiment_labels`` from a mapping batch, if present.

    Non-mapping batches never carry sentiment labels.  A present-but-None value
    is treated as absent; any other value must be a tensor.
    """
    if not isinstance(batch, dict):
        return None
    labels = batch.get("sentiment_labels")
    if labels is None:
        return None
    if not torch.is_tensor(labels):
        raise ValueError("sentiment_labels must be a tensor or None")
    return labels


class _Recorder:
    """Accumulate §8 counters without retaining batch-sized tensors.

    Direction probabilities are the exception: their small ``[batch, 1]``
    tensors are kept *with* their grad graph so the entropy term stays
    differentiable.  Everything else is reduced to Python numbers on arrival.
    """

    def __init__(self, config: DynamicConfig) -> None:
        self.config = config
        self.abs_G_sum = 0.0
        self.G_count = 0
        self.p_sum = 0.0
        self.p_count = 0
        self.entropy_sum = 0.0
        self.d_positive_sum = 0.0
        self.d_count = 0
        self.op_counts = [0] * 5
        self.order_counts = [0] * 2
        self.nan_count = 0
        self.p_tensors: list[torch.Tensor] = []

    @staticmethod
    def _mean(value: torch.Tensor) -> float:
        return float(value.detach().to(dtype=torch.float32).mean())

    def add_collective(self, G: torch.Tensor, d: torch.Tensor) -> None:
        self.abs_G_sum += self._mean(G.abs())
        self.G_count += 1
        self.d_positive_sum += self._mean((d.detach() > 0).to(dtype=torch.float32))
        self.d_count += 1

    def add_direction(self, p: torch.Tensor) -> None:
        self.p_tensors.append(p)
        floor = float(self.config.epsilon)
        p32 = p.detach().to(dtype=torch.float32).clamp(floor, 1.0 - floor)
        entropy = -(p32 * p32.log() + (1.0 - p32) * torch.log1p(-p32))
        self.p_sum += self._mean(p32)
        self.entropy_sum += self._mean(self.config.entropy_beta * entropy)
        self.p_count += 1

    def add_pair(self, pair: torch.Tensor) -> None:
        indices = pair.detach().reshape(-1).round().long().clamp(0, 4)
        counts = torch.bincount(indices, minlength=5)
        for op in range(5):
            self.op_counts[op] += int(counts[op].item())

    def add_order(self, order: torch.Tensor) -> None:
        first = order.detach().long()[..., 0]
        counts = torch.bincount((first == 0).reshape(-1).long(), minlength=2)
        for index in range(2):
            self.order_counts[index] += int(counts[index].item())

    def metrics(self, max_abs_z: float, max_abs_delta: float) -> dict[str, Any]:
        """Return the per-step counter dict (zeros where nothing was sampled)."""
        op_total = sum(self.op_counts) or 1
        order_total = sum(self.order_counts) or 1
        return {
            "abs_G_mean": self.abs_G_sum / self.G_count if self.G_count else 0.0,
            "p_mean": self.p_sum / self.p_count if self.p_count else 0.0,
            "entropy_mean": self.entropy_sum / self.p_count if self.p_count else 0.0,
            "fraction_d_positive": (
                self.d_positive_sum / self.d_count if self.d_count else 0.0
            ),
            "op_counts": list(self.op_counts),
            "order_counts": list(self.order_counts),
            "op_frequencies": [count / op_total for count in self.op_counts],
            "order_frequencies": [count / order_total for count in self.order_counts],
            "nan_count": self.nan_count,
            "max_abs_z": max_abs_z,
            "max_abs_delta": max_abs_delta,
        }


def _collective_call(original, recorder, owner, x, mask):
    """Invoke a collective forward (bound or instance-patched) and record it."""
    output = original(owner, x, mask) if owner is not None else original(x, mask)
    G, d, _B, _a = output
    recorder.add_collective(G, d)
    return output


def _direction_call(original, recorder, owner, h):
    d, p = original(owner, h) if owner is not None else original(h)
    recorder.add_direction(p)
    return d, p


def _pair_call(original, recorder, owner):
    pair = original(owner) if owner is not None else original()
    recorder.add_pair(pair)
    return pair


def _order_call(original, recorder, owner, batch):
    order = original(owner, batch) if owner is not None else original(batch)
    recorder.add_order(order)
    return order


@contextmanager
def _record_mechanisms(model: Any, recorder: _Recorder):
    """Temporarily instrument one forward pass; always restores the callables.

    Class-level patches are required because ``DynamicParameterModule`` may
    rebuild its collective layer mid-forward when the input width changes;
    such a fresh layer would bypass any instance-level patch.  Instance-level
    patches are wrapped as well so ablated (locally overridden) callables are
    still recorded.
    """
    classes = (
        (CollectiveInputLayer, "forward", _collective_call),
        (GlobalBiasDirectionSelector, "forward", _direction_call),
        (OperationPairSelector, "forward", _pair_call),
        (OperationOrderSelector, "forward", _order_call),
    )
    class_patches: list[tuple[Any, str, Callable]] = []
    instance_patches: list[tuple[Any, str, Callable]] = []
    try:
        # Setup itself can fail (e.g. a broken model); every patch installed
        # before the failure must still be restored, so the whole setup lives
        # inside the try and each original is recorded only after installation.
        for cls, name, call in classes:
            original = cls.__dict__[name]

            if call is _collective_call:

                def forward(self, x, mask=None, _call=call, _original=original):
                    return _call(_original, recorder, self, x, mask)

            elif call is _direction_call:

                def forward(self, h, _call=call, _original=original):
                    return _call(_original, recorder, self, h)

            elif call is _pair_call:

                def forward(self, _call=call, _original=original):
                    return _call(_original, recorder, self)

            else:

                def forward(self, batch, _call=call, _original=original):
                    return _call(_original, recorder, self, batch)

            setattr(cls, name, forward)
            class_patches.append((cls, name, original))

        for wrapper in model.wrapped_modules:
            objects = [wrapper.collective, wrapper.collective.direction_selector]
            objects.extend(wrapper.pair_selectors.values())
            objects.extend(wrapper.order_selectors.values())
            for obj in objects:
                for cls, name, call in classes:
                    if not isinstance(obj, cls) or name not in obj.__dict__:
                        continue
                    original = obj.__dict__[name]
                    if call is _collective_call:

                        def patched(x, mask=None, _call=call, _original=original):
                            return _call(_original, recorder, None, x, mask)

                    elif call is _direction_call:

                        def patched(h, _call=call, _original=original):
                            return _call(_original, recorder, None, h)

                    elif call is _pair_call:

                        def patched(_call=call, _original=original):
                            return _call(_original, recorder, None)

                    else:

                        def patched(batch, _call=call, _original=original):
                            return _call(_original, recorder, None, batch)

                    obj.__dict__[name] = patched
                    instance_patches.append((obj, name, original))
        yield
    finally:
        for obj, name, original in reversed(instance_patches):
            obj.__dict__[name] = original
        for cls, name, original in reversed(class_patches):
            setattr(cls, name, original)


class Stage0Trainer:
    """Freeze the base checkpoint and train only the dynamic mechanisms."""

    def __init__(
        self,
        model: Any,
        config: DynamicConfig,
        *,
        lr: float = DEFAULT_LR,
        kappa: float = DEFAULT_KAPPA,
        eta: float = DEFAULT_ETA,
        max_grad_norm: float = DEFAULT_MAX_GRAD_NORM,
        teacher: Any | None = None,
        kd_tau: float = DEFAULT_KD_TAU,
    ) -> None:
        self.model = model
        self.config = config
        self._baseline_checksum = _frozen_checksum(model)
        self.lr = float(lr)
        self.kappa = float(kappa)
        self.eta = float(eta)
        self.max_grad_norm = float(max_grad_norm)
        self.kd_tau = float(kd_tau)
        self._teacher = teacher
        if self._teacher is not None:
            self._teacher.eval()
            for param in self._teacher.parameters():
                param.requires_grad_(False)
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(trainable, lr=self.lr)
        self.counters: dict[str, Any] = {
            "steps": 0,
            "nan_count": 0,
            "op_counts": [0] * 5,
            "order_counts": [0] * 2,
            "abs_G_sum": 0.0,
            "abs_G_count": 0,
            "p_sum": 0.0,
            "p_count": 0,
            "entropy_sum": 0.0,
        }
        self._truncate_state()

    @property
    def baseline_checksum(self) -> str:
        """Frozen parameter checksum recorded at construction (§2.1)."""
        return self._baseline_checksum

    @property
    def teacher(self) -> Any | None:
        """The KD teacher; ``None`` until KD is explicitly requested."""
        return self._teacher

    def _assert_frozen_checksum(self) -> None:
        """Raise if any frozen parameter changed during a step (§2.1)."""
        current = _frozen_checksum(self.model)
        if current != self._baseline_checksum:
            raise RuntimeError(
                "frozen parameter checksum changed: "
                f"expected {self._baseline_checksum}, got {current}"
            )

    def _get_teacher(self, device: torch.device) -> Any:
        if self._teacher is None:
            # Network access only happens under an explicit opt-in.
            from transformers import GPT2LMHeadModel

            try:
                self._teacher = GPT2LMHeadModel.from_pretrained("gpt2")
            except Exception as exc:  # pragma: no cover - needs network
                raise RuntimeError(
                    "enable_kd=True requires the original 'gpt2' checkpoint from "
                    "Hugging Face; pass teacher=... to supply one offline"
                ) from exc
            self._teacher.eval()
            for param in self._teacher.parameters():
                param.requires_grad_(False)
        return self._teacher.to(device)

    @torch.no_grad()
    def _truncate_state(self) -> None:
        """Detach all §2.7 buffers so grad graphs never cross a batch step."""
        for wrapper in self.model.wrapped_modules:
            for name in wrapper.state_keys():
                manager = wrapper.state_for(name)
                if manager.S is not None:
                    manager.S = manager.S.detach()
                if manager.B_prev is not None:
                    manager.B_prev = manager.B_prev.detach()

    @torch.no_grad()
    def _sanitize_state(self) -> int:
        """Count and repair non-finite state buffers *before* a forward pass.

        §8 requires an isfinite check per step with offending elements replaced
        by ``W_def``. Both buffers are checked: a corrupt ``B_prev`` must not
        silently enter the next §2.7 reconstruction. ``B_prev`` is a bias, so
        its replacement value is zero rather than a weight.
        """
        count = 0
        for wrapper in self.model.wrapped_modules:
            for name in wrapper.state_keys():
                manager = wrapper.state_for(name)
                s = manager.S
                if s is not None and s.numel():
                    bad = ~torch.isfinite(s)
                    count += int(bad.sum().item())
                    if bool(bad.any()):
                        default = torch.broadcast_to(
                            wrapper._default[name].to(
                                dtype=torch.float32, device=s.device
                            ),
                            s.shape,
                        )
                        manager.S = torch.where(bad, default.detach(), s.detach())
                bias = manager.B_prev
                if bias is not None and bias.numel():
                    bad = ~torch.isfinite(bias)
                    count += int(bad.sum().item())
                    if bool(bad.any()):
                        manager.B_prev = torch.where(
                            bad, torch.zeros_like(bias.detach()), bias.detach()
                        )
        return count

    def _entropy_term(self, recorder: _Recorder, zero: torch.Tensor) -> torch.Tensor:
        if not recorder.p_tensors:
            return zero
        floor = float(self.config.epsilon)
        terms: list[torch.Tensor] = []
        for p in recorder.p_tensors:
            p32 = p.to(dtype=torch.float32).clamp(floor, 1.0 - floor)
            h = -(p32 * p32.log() + (1.0 - p32) * torch.log1p(-p32))
            terms.append(h.sum())
        return self.config.entropy_beta * torch.stack(terms).sum()

    def _state_terms(
        self, zero: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, list, float, float]:
        """Return stability/drift tensors, state records and counter maxima."""
        stability_terms: list[torch.Tensor] = []
        drift_terms: list[torch.Tensor] = []
        records: list[tuple[Any, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        max_abs_z = 0.0
        max_abs_delta = 0.0
        for wrapper in self.model.wrapped_modules:
            for name in wrapper.state_keys():
                manager = wrapper.state_for(name)
                z = manager.S.to(dtype=torch.float32)
                default = torch.broadcast_to(
                    wrapper._default[name].to(dtype=torch.float32, device=z.device),
                    z.shape,
                )
                delta = z - default
                stability_terms.append(z.pow(2).mean())
                drift_terms.append(delta.pow(2).mean())
                records.append((manager, z, default, manager.B_prev))
                z_det = z.detach()
                max_abs_z = max(max_abs_z, float(z_det.abs().max()))
                max_abs_delta = max(max_abs_delta, float(delta.detach().abs().max()))
        if not stability_terms:  # pragma: no cover - every model has wrappers
            return zero, zero, records, max_abs_z, max_abs_delta
        stability = self.kappa * torch.stack(stability_terms).mean()
        drift = self.eta * torch.stack(drift_terms).mean()
        return stability, drift, records, max_abs_z, max_abs_delta

    def _kd_term(
        self,
        logits: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if not self.config.enable_kd:
            return None
        teacher = self._get_teacher(logits.device)
        with torch.no_grad():
            teacher_logits = teacher(
                input_ids=input_ids, attention_mask=attention_mask
            ).logits
        if tuple(teacher_logits.shape) != tuple(logits.shape):
            raise ValueError(
                f"teacher logits {tuple(teacher_logits.shape)} do not match "
                f"student logits {tuple(logits.shape)}"
            )
        kl = F.kl_div(
            F.log_softmax(logits.to(dtype=torch.float32), dim=-1),
            F.softmax(teacher_logits.to(dtype=torch.float32), dim=-1),
            reduction="batchmean",
        )
        return self.kd_tau * kl

    def _sentiment_term(
        self, output: Any, sentiment_labels: torch.Tensor | None
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Return ``(reported_component, additive_term)`` for the aux loss.

        ``enable_sentiment=False`` returns no component so labeled batches stay
        backward compatible with the base Stage 0 objective.  The canonical
        model contract puts ``sentiment_aux_weight * CE`` into both
        ``output.loss`` and the separate ``output.sentiment_loss`` attribute.
        That value is reported but never added again: the model already owns
        the single aux term.  When only ``sentiment_logits`` are exposed, the
        trainer computes the weighted CE itself and adds it once.  A model with
        sentiment enabled but neither attribute simply contributes no term
        (the pathway itself may be gated off internally).
        """
        if not getattr(self.config, "enable_sentiment", False):
            return None, None
        if sentiment_labels is None:
            return None, None

        weight = float(getattr(self.config, "sentiment_aux_weight", 0.0))
        model_aux = getattr(output, "sentiment_loss", None)
        if torch.is_tensor(model_aux):
            # Already weighted and already included in output.loss by the model.
            # Reporting it must not duplicate it in the objective.
            return model_aux, None

        sentiment_logits = getattr(output, "sentiment_logits", None)
        if torch.is_tensor(sentiment_logits):
            labels = sentiment_labels.to(sentiment_logits.device).reshape(-1).long()
            logits = sentiment_logits.reshape(-1, sentiment_logits.shape[-1]).float()
            if labels.numel() != logits.shape[0]:
                raise ValueError(
                    "sentiment_labels batch size does not match sentiment_logits"
                )
            term = weight * F.cross_entropy(logits, labels)
            return term, term

        aux = getattr(output, "aux_loss", None)
        if torch.is_tensor(aux):
            term = weight * aux
            return term, term

        return None, None

    def enable_stage1_unfreeze(self) -> list[str]:
        """Selectively unfreeze the top N transformer blocks for Stage 1.

        Controlled by ``config.enable_stage1`` and
        ``config.stage1_unfreeze_top_n``.  When disabled (the default) this is a
        no-op and returns an empty list.  When enabled with ``N > 0``, only the
        last N blocks in ``model.h`` keep/train their dynamic mechanism
        parameters: lower blocks and the token/position embedding wrappers are
        frozen, and every frozen checkpoint parameter stays frozen so the §2.1
        checksum assertion remains valid.  This helper never unfreezes a base
        checkpoint parameter (those live under ``model.base``).

        Returns the names of parameters whose ``requires_grad`` flag changed.
        The optimizer is rebuilt from the updated trainable parameter set.
        """
        if not getattr(self.config, "enable_stage1", False):
            return []
        count = int(getattr(self.config, "stage1_unfreeze_top_n", 0) or 0)
        if count <= 0:
            return []

        blocks = getattr(self.model, "h", None)
        if blocks is None:
            raise ValueError(
                "stage1 unfreeze requires a model with an 'h' ModuleList of blocks"
            )
        total = len(blocks)
        if count > total:
            raise ValueError(
                f"stage1_unfreeze_top_n={count} exceeds the number of blocks ({total})"
            )

        changed: list[str] = []
        # Wrappers keep references to the original checkpoint tensors, so a
        # parameter reachable through a wrapper may be shared with ``model.base``.
        # Never flip those flags: doing so would put frozen weights in the
        # optimizer and break the §2.1 checksum invariant.
        base = getattr(self.model, "base", None)
        frozen_ids = (
            {id(param) for param in base.parameters()}
            if base is not None
            else set()
        )

        def set_trainable(module: Any, prefix: str, trainable: bool) -> None:
            for name, param in module.named_parameters():
                if id(param) in frozen_ids or param.requires_grad == trainable:
                    continue
                param.requires_grad_(trainable)
                changed.append(f"{prefix}.{name}")

        # Embeddings and the final norm are frozen in Stage 1 so the top blocks
        # carry the entire adaptation signal.  They are dynamic wrappers, not
        # frozen checkpoint tensors, so flipping them does not touch the base.
        for attr in ("wte", "wpe", "ln_f"):
            module = getattr(self.model, attr, None)
            if module is not None:
                set_trainable(module, attr, False)

        split = total - count
        for index, block in enumerate(blocks):
            set_trainable(block, f"h.{index}", index >= split)

        if changed:
            self._rebuild_optimizer()
        return changed

    # Short alias for callers that prefer the spec's "Stage 1" wording.
    stage1_unfreeze = enable_stage1_unfreeze

    def _rebuild_optimizer(self) -> None:
        """Recreate the optimizer from the model's current trainable parameters."""
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(trainable, lr=self.lr)

    @staticmethod
    def _repair_states(records: Sequence) -> None:
        """Repair both state buffers after a non-finite forward (§8).

        ``S`` entries become ``W_def``; ``B_prev`` is a bias and becomes zero.
        """
        for manager, z, default, bias in records:
            safe_z = z.detach()
            manager.S = torch.where(
                torch.isfinite(safe_z), safe_z, default.detach()
            )
            safe_bias = bias.detach()
            manager.B_prev = torch.where(
                torch.isfinite(safe_bias), safe_bias, torch.zeros_like(safe_bias)
            )

    def step(self, batch: Any) -> StepResult:
        """Run one truncated training step and return its loss and counters."""
        input_ids, labels, attention_mask = coerce_batch(batch)
        sentiment_labels = _sentiment_labels_from_batch(batch)
        self._truncate_state()  # cut BPTT from the previous step
        pre_nan = self._sanitize_state()  # repair/count both buffers before use
        self.optimizer.zero_grad(set_to_none=True)

        recorder = _Recorder(self.config)
        with _record_mechanisms(self.model, recorder):
            output = self.model(
                input_ids, attention_mask=attention_mask, labels=labels
            )
        logits = output.logits
        zero = logits.new_zeros(())
        lm = output.loss if output.loss is not None else zero
        entropy = self._entropy_term(recorder, zero)
        stability, drift, records, max_abs_z, max_abs_delta = self._state_terms(zero)
        kd = self._kd_term(logits, input_ids, attention_mask)
        sentiment_component, sentiment = self._sentiment_term(output, sentiment_labels)

        components = {
            "lm": float(lm.detach()),
            "entropy": float(entropy.detach()),
            "stability": float(stability.detach()),
            "drift": float(drift.detach()),
        }
        if kd is not None:
            components["kd"] = float(kd.detach())
        if sentiment_component is not None:
            components["sentiment"] = float(sentiment_component.detach())
        total = (
            lm
            + entropy
            + stability
            + drift
            + (kd if kd is not None else zero)
            + (sentiment if sentiment is not None else zero)
        )

        nan_count = recorder.nan_count + pre_nan
        for _manager, z, _default, bias in records:
            nan_count += int((~torch.isfinite(z)).sum().item())
            nan_count += int((~torch.isfinite(bias)).sum().item())
        nan_count += int((~torch.isfinite(logits)).sum().item())
        sentiment_logits = getattr(output, "sentiment_logits", None)
        if torch.is_tensor(sentiment_logits):
            nan_count += int((~torch.isfinite(sentiment_logits)).sum().item())

        finite = bool(torch.isfinite(total)) and all(
            math.isfinite(value) for value in components.values()
        )
        updated = False
        if finite:
            total.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in self.model.parameters() if p.requires_grad],
                self.max_grad_norm,
            )
            self.optimizer.step()
            updated = True
        else:
            self._repair_states(records)

        metrics = recorder.metrics(max_abs_z, max_abs_delta)
        metrics["nan_count"] = nan_count
        metrics["max_abs_z"] = max_abs_z
        metrics["max_abs_delta"] = max_abs_delta
        metrics["finite"] = finite

        counters = self.counters
        counters["steps"] += 1
        counters["nan_count"] += nan_count
        for key in ("op_counts", "order_counts"):
            counters[key] = [a + b for a, b in zip(counters[key], metrics[key])]
        counters["abs_G_sum"] += recorder.abs_G_sum
        counters["abs_G_count"] += recorder.G_count
        counters["p_sum"] += recorder.p_sum
        counters["p_count"] += recorder.p_count
        counters["entropy_sum"] += recorder.entropy_sum

        self._truncate_state()  # cut BPTT out of the updated step as well
        self._assert_frozen_checksum()  # §2.1: assert after every training step
        return StepResult(
            loss=float(total.detach()),
            components=components,
            metrics=metrics,
            finite=finite,
            updated=updated,
        )


def stage1_selective_unfreeze(trainer: Stage0Trainer) -> list[str]:
    """Module-level alias for :meth:`Stage0Trainer.enable_stage1_unfreeze`."""
    return trainer.enable_stage1_unfreeze()


__all__ = [
    "Stage0Trainer",
    "StepResult",
    "coerce_batch",
    "set_seed",
    "stage1_selective_unfreeze",
]
