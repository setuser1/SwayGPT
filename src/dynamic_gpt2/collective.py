"""Collective input layer: offset sampling, aggregation, direction (§§2.2-2.5).

``G_t = Σ_j a_{tj}`` is computed from the newly sampled offsets of the current
token only. Nothing is stored between calls, so a second ``forward`` recomputes
from its own input and no prompt-wide bias can accumulate. Reductions are fp32.

``lambda_bias`` defaults to 1.0, the exact equation. A non-unit value is an
experimental attenuation and therefore a deviation from §2.4: it is announced
with a ``UserWarning`` and must be recorded in ``spec/decisions.md``, never
applied as a silent simplification.
"""

from __future__ import annotations

import warnings

import torch
from torch import nn

from .config import DynamicConfig
from .distributions import StartingOffsetSampler


class GlobalBiasAggregator:
    """Sum one token's offsets into a single fp32 scalar per batch row.

    ``forward(a)`` takes ``[batch, D]`` and returns ``[batch, 1]``. Since the
    last dimension is kept, ``[batch, 1, D]`` maps to ``[batch, 1, 1]`` as in
    spec §2.4. Trained weights and input signals are never passed in, and no
    state is retained between calls.
    """

    def __init__(self, lambda_bias: float = 1.0):
        self.lambda_bias = float(lambda_bias)
        if self.lambda_bias != 1.0:
            warnings.warn(
                f"lambda_bias={self.lambda_bias!r} deviates from the exact "
                "G_t = sum_j a_tj (spec §2.4); record this attenuation in "
                "spec/decisions.md",
                UserWarning,
                stacklevel=2,
            )

    def forward(self, a: torch.Tensor) -> torch.Tensor:
        """Return ``lambda_bias * a.sum(dim=-1, keepdim=True)`` in fp32."""
        return a.to(dtype=torch.float32).sum(dim=-1, keepdim=True) * self.lambda_bias


class GlobalBiasDirectionSelector(nn.Module):
    """Sample one shared ``d ∈ {-1,+1}`` per token and batch element (§2.5).

    ``p = sigmoid(q(h))`` starts at exactly 0.5 because the linear readout
    ``q`` is created zero-filled by ``init(features)`` (or lazily on the first
    ``forward``; the feature width is not part of the constructor). Builders
    must call ``init(features)`` before saving a checkpoint, otherwise
    ``state_dict()`` has no ``q`` key yet. ``p`` is clipped to ``[eps, 1-eps]``
    and the Gumbel-Sigmoid draw uses that clipped logit, so the exploration
    floor applies to the sampled direction itself, not only to ``p``.

    The Gumbel noise comes from a seeded CPU generator advanced once per
    call; hard samples are returned exactly, while ``hard + (soft -
    soft.detach())`` routes gradients through the soft Gumbel-Sigmoid path
    (straight-through estimator). All arithmetic is fp32 and ``q`` is only
    read during ``forward``.
    """

    def __init__(self, config: DynamicConfig):
        super().__init__()
        self.config = config
        self.epsilon = float(config.epsilon)
        self.entropy_beta = float(config.entropy_beta)
        self.temperature_min = float(config.temperature_min)
        if not 0.0 < self.epsilon < 0.5:
            raise ValueError("config.epsilon must lie in (0, 0.5)")
        if self.temperature_min <= 0.0:
            raise ValueError("config.temperature_min must be > 0")
        self.temperature = max(float(config.temperature), self.temperature_min)
        self.q: nn.Parameter | None = None
        self._generator = torch.Generator(device="cpu").manual_seed(config.seed)

    def init(self, features: int) -> nn.Parameter:
        """Register the zero-initialized ``q`` so checkpoints include it.

        Idempotent: a second call with the same width leaves the trained
        readout untouched. ``forward`` calls this lazily for compatibility,
        but builders should call it before saving a checkpoint.
        """
        features = int(features)
        if features <= 0:
            raise ValueError("features must be > 0")
        if self.q is None:
            self.q = nn.Parameter(torch.zeros(1, features, dtype=torch.float32))
        elif features != self.q.shape[-1]:
            raise ValueError(f"q expects {self.q.shape[-1]} features, got {features}")
        return self.q

    def set_temperature(self, value: float) -> None:
        """Set the sampling temperature, never below ``config.temperature_min``."""
        self.temperature = max(float(value), self.temperature_min)

    def entropy_bonus(self, p: torch.Tensor) -> torch.Tensor:
        """Return ``entropy_beta * H(p)`` in nats for a Bernoulli policy.

        This is a bonus to be added to the training objective; clipping ``p``
        keeps ``log`` finite at the exploration boundaries.
        """
        p32 = p.to(dtype=torch.float32).clamp(self.epsilon, 1.0 - self.epsilon)
        entropy = -(p32 * p32.log() + (1.0 - p32) * (1.0 - p32).log())
        return self.entropy_beta * entropy

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(d, p)`` shaped ``[*h.shape[:-1], 1]`` in fp32.

        ``h`` is a feature vector of the current token only. Each row (token,
        batch element) gets one shared decision: one logit and one Gumbel draw
        are produced per row, and ``d`` keeps the trailing unit dimension so
        it can be broadcast across all neurons of the module.
        """
        h32 = h.to(dtype=torch.float32)
        self.init(h32.shape[-1])
        logit = (h32 * self.q.to(h32.device)).sum(dim=-1, keepdim=True)
        p = torch.sigmoid(logit).clamp(self.epsilon, 1.0 - self.epsilon)
        clipped_logit = torch.log(p) - torch.log1p(-p)

        # Binary Gumbel-Sigmoid: the difference of two Gumbel noises is
        # logistic, so P(d=+1) = p exactly. A single Gumbel would bias the
        # zero-logit coin to about 0.632 instead of 0.5.
        shape = h32.shape[:-1] + (1,)
        u = torch.rand(
            shape, generator=self._generator, dtype=torch.float32, device="cpu"
        ).clamp(min=1e-6, max=1.0 - 1e-6)
        gumbel = (u.log() - torch.log1p(-u)).to(h32.device)
        soft = torch.sigmoid((clipped_logit + gumbel) / self.temperature)
        hard = torch.where(
            soft >= 0.5, torch.ones_like(soft), -torch.ones_like(soft)
        )
        d = hard + (soft - soft.detach())
        return d, p


class CollectiveInputLayer(nn.Module):
    """Compose Tasks 1-3 into one token-local collective input layer (§§2.2-2.5).

    ``forward(x, mask=None)`` takes ``x`` of shape ``[batch, D]`` and returns
    ``(G, d, B, a)`` with ``a [batch, D]`` and ``G, d, B [batch, 1]``. Offsets
    are sampled afresh from ``weight_stat`` for every call, ``G`` is their exact
    sum, ``d`` is sampled from features of the current token only, and
    ``B = d * G``. No bias, offset, or direction is retained between calls.

    Following decisions.md Q8, the direction readout consumes
    ``h = [mean(x), G/D, ||x||_2]`` (three features). ``q`` is registered in
    ``__init__`` so ``state_dict()`` is checkpoint-safe before any ``forward``.
    ``weight_stat`` is copied into a fp32 buffer: it is a derived statistic of
    the frozen default weights, never a trainable parameter and never written
    in place.

    An optional ``mask`` (1 = valid, 0 = padded) may have shape ``[batch]``,
    ``[batch, 1]``, or ``[batch, D]``. It zeroes the offsets elementwise and
    zeroes the direction of fully masked rows, so ``G``, ``d``, and ``B`` are
    zero there as well. Masked rows still advance the RNG, keeping draws for
    valid rows identical to an unmasked forward with the same seed.
    """

    DIRECTION_FEATURES = 3

    def __init__(
        self, config: DynamicConfig, input_width: int, weight_stat: torch.Tensor
    ):
        super().__init__()
        self.config = config
        self.input_width = int(input_width)
        if self.input_width <= 0:
            raise ValueError("input_width must be > 0")
        if not isinstance(weight_stat, torch.Tensor):
            raise TypeError("weight_stat must be a Tensor")
        if weight_stat.numel() != self.input_width:
            raise ValueError(
                f"weight_stat has {weight_stat.numel()} elements, "
                f"expected input_width={self.input_width}"
            )

        self.register_buffer(
            "weight_stat",
            weight_stat.detach().to(dtype=torch.float32).clone().reshape(self.input_width),
        )
        self.sampler = StartingOffsetSampler(config)
        self.aggregator = GlobalBiasAggregator(config.lambda_bias)
        self.direction_selector = GlobalBiasDirectionSelector(config)
        self.direction_selector.init(self.DIRECTION_FEATURES)

    def statistics(self, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Expose the sampler's ``(mu, sigma)``, both functions of ``w``."""
        return self.sampler.statistics(w)

    def _mask_tensors(
        self, mask: torch.Tensor, batch: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(element_mask [batch,D], row_mask [batch,1])`` in fp32."""
        m = torch.as_tensor(mask, dtype=torch.float32, device=device)
        if m.ndim == 1:
            if m.shape[0] != batch:
                raise ValueError(f"mask batch {m.shape[0]} != x batch {batch}")
            row = m.reshape(batch, 1)
        elif m.ndim >= 2 and m.shape[0] == batch:
            row = m.reshape(batch, -1)
            if row.shape[1] != 1 and row.shape[1] != self.input_width:
                raise ValueError(
                    f"mask must have 1 or {self.input_width} columns, got {row.shape[1]}"
                )
        else:
            raise ValueError(f"mask must have shape [batch], [batch,1] or [batch,D]")

        element = row.expand(batch, self.input_width)
        if row.shape[1] == self.input_width:
            # A row is valid if any of its neurons is valid: a partially
            # masked row still has one shared ±1 direction, while a fully
            # masked row has none.
            row = (row > 0).any(dim=-1, keepdim=True)
        else:
            row = row > 0
        return element.contiguous(), row.to(dtype=torch.float32)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(G, d, B, a)`` for the current token of each batch row."""
        x32 = x.to(dtype=torch.float32)
        if x32.ndim != 2:
            raise ValueError(f"x must be [batch, D], got shape {tuple(x32.shape)}")
        batch, features = x32.shape
        if features != self.input_width:
            raise ValueError(
                f"x has {features} features, expected input_width={self.input_width}"
            )

        # Task 1: fresh offsets from the frozen weight statistic, fp32.
        a = self.sampler.sample(self.weight_stat, batch).to(x32.device)
        if mask is not None:
            element_mask, row_mask = self._mask_tensors(mask, batch, x32.device)
            a = a * element_mask
        else:
            row_mask = None

        # Task 2: exact sum of this token's (possibly masked) offsets.
        G = self.aggregator.forward(a)

        # Task 3: one shared direction from current-token features only.
        h = torch.cat(
            (
                x32.mean(dim=-1, keepdim=True),
                G / self.input_width,
                x32.norm(p=2, dim=-1, keepdim=True),
            ),
            dim=-1,
        )
        d, _ = self.direction_selector.forward(h)
        if row_mask is not None:
            d = d * row_mask

        # One-step bias; anything masked out contributes nothing anywhere.
        B = d * G
        return G, d, B, a
