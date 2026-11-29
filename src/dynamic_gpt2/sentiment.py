"""Additive, whole-tokenization sentiment pathway (SwayGPT V2-A).

This module implements `spec/SPEC-sentiment-additive.md` on top of the V1
dynamic-neuron machinery. It is deliberately *additive*: the per-token global
bias that moves every effective **weight** is untouched. This pathway only
changes affine **bias** tensors, and only when
:attr:`DynamicConfig.enable_sentiment` is true.

Definitions used here (all builder choices where the spec says "our call"):

* Every affine bias element ``b_j`` in the model supplies a bias statistic.
  The mean and spread of its sampling distribution are
  ``c_j = tanh(k * b_j)`` and
  ``s_j = sigma_min + (sigma_max - sigma_min) * sigmoid(k * |b_j|)``,
  with ``k`` a learned scalar initialised from ``config.sentiment_k``.
* One offset ``v_j`` per bias element is drawn from
  ``TruncatedNormal(c_j, s_j**2, -1, 1)`` using inverse-CDF sampling from a
  private generator seeded with ``config.seed``. The offsets are bounded in
  ``[-1, 1]`` by construction and clamped once more for numerical safety.
  ``S = sum_j v_j`` is **one scalar per batch sequence**, sampled once for the
  whole tokenization; it is never computed per token and never mixed with the
  V1 ``G_t``.
* The pooled representation ``h`` is the masked mean of the final-layer hidden
  states over the tokens of the sequence. Valence is ``v = tanh(q(h))`` where
  ``q`` is a zero-initialised linear readout, so ``v == 0`` at construction.
* The learned gate ``alpha`` starts at ``config.sentiment_alpha_init`` (zero by
  default) and is clamped to ``[-1, 1]`` when applied, preventing a runaway
  shift. The effective bias used by a forward pass is
  ``b_eff = clamp(b + alpha * v * |S| * sentiment_lambda)``, clamped to the
  V1 ``weight_clamp`` range. Nothing is ever written to a frozen parameter:
  the model thread passes these effective bias tensors through its wrappers'
  existing ``functional_call`` path.
* A separate zero-initialised-free classification head ``head(h)`` produces
  ``sentiment_num_labels`` logits for the labeled auxiliary objective.

The pathway is stateless across tokens within a sequence: ``S`` and ``v`` are
computed once at sequence start and held fixed while tokens are processed. The
sampling generator is the only private state, and it is seeded from the shared
config so runs are reproducible. All parameters and arithmetic are fp32.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import nn

from .config import DynamicConfig

__all__ = ["SentimentPathway"]


def _shape_tuple(shape: Any) -> tuple[int, ...]:
    """Normalize one bias shape to a tuple of positive integers."""
    if isinstance(shape, int):
        raw: Sequence[int] = (shape,)
    else:
        raw = tuple(int(dim) for dim in shape)
    if not raw or any(dim <= 0 for dim in raw):
        raise ValueError(f"bias shapes must contain positive dimensions, got {raw}")
    return tuple(raw)


class SentimentPathway(nn.Module):
    """Bias-conditioned offsets, learned valence and a labeled sentiment head.

    Args:
        config: shared :class:`DynamicConfig`; supplies all sentiment hyper-
            parameters, the seed and ``weight_clamp``.
        bias_shapes: either a mapping of stable bias names to their shapes, or
            a plain sequence of shapes. Names are preserved so the model can
            pass the matching frozen bias defaults when sampling.
        hidden_size: width of the pooled hidden representation. When omitted it
            is inferred from the bias shapes (all GPT-2 affine biases have
            width ``n_embd``), falling back to the first shape's element count.
    """

    def __init__(
        self,
        config: DynamicConfig,
        bias_shapes: Mapping[str, Any] | Sequence[Any],
        hidden_size: int | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        if isinstance(bias_shapes, Mapping):
            shapes = OrderedDict(
                (str(name), _shape_tuple(shape))
                for name, shape in bias_shapes.items()
            )
        else:
            shapes = OrderedDict(
                (f"bias_{index}", _shape_tuple(shape))
                for index, shape in enumerate(bias_shapes)
            )
        if not shapes:
            raise ValueError("bias_shapes must contain at least one bias tensor")
        self.bias_shapes: OrderedDict[str, tuple[int, ...]] = shapes

        offsets: dict[str, tuple[int, int]] = {}
        cursor = 0
        for name, shape in shapes.items():
            count = math.prod(shape)
            offsets[name] = (cursor, cursor + count)
            cursor += count
        self._bias_offsets = offsets
        self.bias_numel = int(cursor)

        sigma_min = float(config.sentiment_sigma_min)
        sigma_max = float(config.sentiment_sigma_max)
        if sigma_min <= 0.0 or sigma_max < sigma_min:
            raise ValueError("sentiment sigma bounds must satisfy 0 < min <= max")
        if not 0.0 <= float(config.sentiment_eps) < 0.5:
            raise ValueError("sentiment_eps must be in [0, 0.5)")

        if hidden_size is None:
            candidates = [
                int(shape[0]) if len(shape) == 1 else math.prod(shape)
                for shape in shapes.values()
            ]
            hidden_size = max(candidates)
        self.hidden_size = int(hidden_size)
        if self.hidden_size <= 0:
            raise ValueError("hidden_size must be positive")

        # f_phi / g_phi share a learned slope; the functional forms themselves
        # are the spec's provisional tanh / sigmoid choices.
        self.k = nn.Parameter(torch.tensor(float(config.sentiment_k), dtype=torch.float32))
        self.q = nn.Linear(self.hidden_size, 1, bias=False)
        nn.init.zeros_(self.q.weight)
        self.alpha = nn.Parameter(
            torch.tensor(float(config.sentiment_alpha_init), dtype=torch.float32)
        )
        self.head = nn.Linear(self.hidden_size, int(config.sentiment_num_labels))

        # Private, seeded generator: no global RNG is touched. Advancing it
        # once per sampled sequence keeps draws reproducible from config.seed.
        self._generator = torch.Generator(device="cpu").manual_seed(int(config.seed))
        self._bias_defaults: dict[str, torch.Tensor] | None = None

    def set_bias_defaults(self, bias_values: Mapping[str, torch.Tensor]) -> None:
        """Remember the frozen bias defaults so sampling can omit the mapping."""
        self._bias_defaults = {
            name: torch.as_tensor(value).detach().float().clone()
            for name, value in bias_values.items()
        }

    # ------------------------------------------------------------------
    # Whole-tokenization offset sampling
    # ------------------------------------------------------------------
    @property
    def gate(self) -> torch.Tensor:
        """Bounded gate actually applied to the sentiment shift."""
        return self.alpha.clamp(-1.0, 1.0)

    def _flatten_bias_values(self, bias_values: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Return the fp32 flattened bias defaults in canonical name order."""
        missing = [name for name in self.bias_shapes if name not in bias_values]
        if missing:
            raise KeyError(f"missing sentiment bias defaults: {sorted(missing)}")
        parts: list[torch.Tensor] = []
        for name in self.bias_shapes:
            value = torch.as_tensor(bias_values[name]).detach().to(
                dtype=torch.float32
            )
            if tuple(value.shape) != self.bias_shapes[name]:
                raise ValueError(
                    f"bias {name!r} has shape {tuple(value.shape)}, "
                    f"expected {self.bias_shapes[name]}"
                )
            parts.append(value.reshape(-1).cpu())
        return torch.cat(parts) if parts else torch.zeros(0, dtype=torch.float32)

    def bias_statistics(
        self, bias_values: Mapping[str, torch.Tensor] | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return bounded mean ``c`` and positive spread ``s`` for every bias element."""
        if bias_values is None:
            if self._bias_defaults is None:
                raise ValueError("bias_values are required until set_bias_defaults is called")
            bias_values = self._bias_defaults
        b = self._flatten_bias_values(bias_values).to(self.k.device)
        slope = self.k.to(dtype=torch.float32)
        mu = torch.tanh(slope * b).clamp(-1.0, 1.0)
        span = float(self.config.sentiment_sigma_max) - float(
            self.config.sentiment_sigma_min
        )
        sigma = (
            float(self.config.sentiment_sigma_min)
            + span * torch.sigmoid(slope * b.abs())
        ).clamp(min=1e-6)
        return mu, sigma

    def sample_offsets(
        self,
        bias_values: Mapping[str, torch.Tensor] | None = None,
        batch: int = 1,
    ) -> torch.Tensor:
        """Draw truncated-normal offsets ``[batch, bias_numel]`` in ``[-1, 1]``."""
        batch = int(batch)
        if batch <= 0:
            raise ValueError(f"batch must be > 0, got {batch}")
        if bias_values is None:
            if self._bias_defaults is None:
                raise ValueError("bias_values are required until set_bias_defaults is called")
            bias_values = self._bias_defaults
        mu, sigma = self.bias_statistics(bias_values)
        lower_z = (torch.full_like(mu, -1.0) - mu) / sigma
        upper_z = (torch.full_like(mu, 1.0) - mu) / sigma
        lower = torch.special.ndtr(lower_z)
        upper = torch.special.ndtr(upper_z)
        eps = float(self.config.sentiment_eps)
        uniforms = torch.rand(
            (batch, mu.numel()),
            generator=self._generator,
            dtype=torch.float32,
            device="cpu",
        ).to(mu.device)
        uniforms = uniforms.clamp(min=eps, max=1.0 - eps)
        quantile = lower + uniforms * (upper - lower)
        quantile = quantile.clamp(min=1e-6, max=1.0 - 1e-6)
        offsets = mu + sigma * torch.special.ndtri(quantile)
        return offsets.clamp(-1.0, 1.0)

    def sample_S(
        self,
        bias_values: Mapping[str, torch.Tensor] | None = None,
        batch: int = 1,
    ) -> torch.Tensor:
        """Return the single whole-tokenization scalar ``S`` per batch row."""
        return self.sample_offsets(bias_values, batch=batch).sum(dim=-1)

    # Friendly aliases used by callers that think in terms of the spec symbols.
    sample = sample_offsets
    sample_bias = sample_S

    # ------------------------------------------------------------------
    # Valence, effective bias, auxiliary head
    # ------------------------------------------------------------------
    def valence(self, pooled_hidden: torch.Tensor) -> torch.Tensor:
        """Return ``v = tanh(q(h))`` with one scalar per batch row."""
        h = torch.as_tensor(pooled_hidden).to(
            dtype=torch.float32, device=self.q.weight.device
        )
        if h.ndim == 1:
            h = h.unsqueeze(0)
        if h.shape[-1] != self.hidden_size:
            raise ValueError(
                f"pooled hidden width {h.shape[-1]} != {self.hidden_size}"
            )
        return torch.tanh(self.q(h).reshape(h.shape[0]))

    def classify(self, pooled_hidden: torch.Tensor) -> torch.Tensor:
        """Return auxiliary sentiment logits ``[batch, sentiment_num_labels]``.

        The head consumes ``head(h)`` as required; the pooled features are also
        modulated by the learned valence (``v == 0`` at construction, so this
        is an identity at start). The modulation deliberately does **not**
        include ``alpha``: the auxiliary labels must be able to train ``q``
        while the gate is still at its zero initialization, otherwise valence
        can never learn and the gate would only ever shift by zero.
        """
        h = torch.as_tensor(pooled_hidden).to(
            dtype=torch.float32, device=self.head.weight.device
        )
        if h.ndim == 1:
            h = h.unsqueeze(0)
        if h.shape[-1] != self.hidden_size:
            raise ValueError(
                f"pooled hidden width {h.shape[-1]} != {self.hidden_size}"
            )
        v = self.valence(h)
        conditioned = h * (1.0 + v.unsqueeze(-1))
        return self.head(conditioned)

    def forward(self, pooled_hidden: torch.Tensor) -> torch.Tensor:
        """The labeled capability: sentiment logits for pooled hidden states."""
        return self.classify(pooled_hidden)

    def bias_shift(self, S: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Return the one bounded per-row shift ``gate * v * |S| * lambda``."""
        s = torch.as_tensor(S).to(dtype=torch.float32).reshape(-1)
        valence = torch.as_tensor(v).to(
            device=s.device, dtype=torch.float32
        ).reshape(-1)
        if s.numel() != valence.numel():
            raise ValueError("S and v must hold one scalar per batch row")
        return self.gate.to(device=s.device) * valence * s.abs() * float(
            self.config.sentiment_lambda
        )

    def effective_bias(
        self,
        bias: torch.Tensor,
        S: torch.Tensor,
        v: torch.Tensor,
        name: str | None = None,
    ) -> torch.Tensor:
        """Return ``b_eff = clamp(b + gate * v * |S| * lambda)`` (out of place).

        ``bias`` may be a plain frozen bias tensor or a per-row effective bias
        tensor with a leading batch dimension. ``S`` and ``v`` each hold one
        scalar per batch row. The shift is broadcast over every bias element;
        no input tensor is modified.
        """
        del name  # names are kept by the model for diagnostics only
        b = torch.as_tensor(bias).to(dtype=torch.float32)
        scale = self.bias_shift(S, v).to(device=b.device)
        rows = int(scale.numel())
        if b.ndim >= 1 and b.shape[0] == rows:
            shift = scale.reshape((rows,) + (1,) * (b.ndim - 1))
        elif rows == 1:
            shift = scale.reshape(())
        else:
            # A plain frozen bias can still be shifted by a batched context.
            b = b.reshape(()) if b.ndim == 0 else b
            b = b.expand((rows,) + tuple(b.shape))
            shift = scale.reshape((rows,) + (1,) * (b.ndim - 1))
        limit = float(self.config.weight_clamp)
        return (b + shift).clamp(min=-limit, max=limit)
