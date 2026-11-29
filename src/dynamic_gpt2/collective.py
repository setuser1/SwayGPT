"""Global bias aggregation and direction selection (spec §§2.4-2.5).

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
