"""Weight-conditioned starting offsets for dynamic neurons (spec §2.3).

``mu = tanh(k_mu * w)`` and ``sigma = sigma_min + (sigma_max - sigma_min) *
sigmoid(k_sigma * |w|)`` are both functions of the original trained weight
statistic ``w``. Offsets are drawn from a truncated normal on ``[low, high]``
using inverse-CDF sampling: uniform noise is drawn in the CDF interval
``[F(low), F(high)]`` and mapped back through ``Normal.icdf``. A final clamp is
only a floating-point safety net, not the sampling mechanism.
"""

from __future__ import annotations

import torch
from torch.distributions import Normal

from .config import DynamicConfig


class StartingOffsetSampler:
    """Sample per-neuron starting offsets conditioned on ``w_j``.

    The seeded CPU generator is created once and advanced on every ``sample``
    call, so successive tokens receive fresh draws while two samplers built
    from the same config reproduce the same stream. Statistics and sampling
    are computed in fp32; results are returned on the device of ``weight_stat``.
    """

    def __init__(self, config: DynamicConfig):
        if config.high <= config.low:
            raise ValueError("config.high must be > config.low")
        self.config = config
        self.low = float(config.low)
        self.high = float(config.high)
        self._generator = torch.Generator(device="cpu").manual_seed(config.seed)

    def statistics(self, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(mu, sigma)`` in fp32, shaped like ``w``."""
        w32 = w.to(dtype=torch.float32)
        mu = torch.tanh(self.config.k_mu * w32)
        sigma = self.config.sigma_min + (
            self.config.sigma_max - self.config.sigma_min
        ) * torch.sigmoid(self.config.k_sigma * w32.abs())
        return mu, sigma

    def sample(self, weight_stat: torch.Tensor, batch: int) -> torch.Tensor:
        """Draw offsets of shape ``[batch, *weight_stat.shape]`` in ``[low, high]``."""
        mu, sigma = self.statistics(weight_stat)
        device = mu.device

        # The generator lives on the CPU; build the truncated normal there and
        # move only the finished offsets to the caller's device.
        scale = sigma.to("cpu").clamp_min(torch.finfo(torch.float32).tiny)
        dist = Normal(mu.to("cpu"), scale)
        lower = dist.cdf(torch.tensor(self.low, dtype=torch.float32))
        upper = dist.cdf(torch.tensor(self.high, dtype=torch.float32))

        u = torch.rand(
            (batch, *mu.shape),
            generator=self._generator,
            dtype=torch.float32,
            device="cpu",
        )
        a = dist.icdf(lower + (upper - lower) * u)
        return a.clamp(self.low, self.high).to(device)
