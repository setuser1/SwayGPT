"""Global bias aggregation for dynamic neurons (spec §2.4).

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
