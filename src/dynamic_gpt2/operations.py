"""Operation selectors and two-operation transformer with safeguards (§2.6).

``apply(e, pair, order, c, x=None)`` composes exactly two operations on the
effective weight ``e`` and returns the transformed weight ``z`` used for one
activation. Neurons are the flattened elements of ``shape``; ``pair`` holds two
*distinct* operation indices per neuron and ``order`` tells which of the two
runs first. The order is supplied by the caller (Task 6 resamples it per
activation); this module never fixes or permutes it on its own.

Operation indices, in the order of the spec table:

    0 add: ``w + c`` with ``c = tanh(x_j) * s_j`` (learned scale ``s_j``)
    1 sub: ``w - c`` with the same input-derived ``c`` source
    2 mul: ``w * c`` with ``c = softplus(m_j)`` (strictly positive, bounded)
    3 inv: ``sign(w) / (|w| + inverse_eps)``
    4 sqrt: ``sign(w) * sqrt(|w|)``

``x`` is the current-token feature vector. When the caller omits it (standalone
tests and the direct ``state.transition`` convention), ``e`` is used as the
feature proxy; ``DynamicParameterModule`` always supplies the real current-token
features. Feature elements are aligned to flattened neurons by cycling the
last feature dimension with ``j % D`` (a recorded our call in decisions.md).

Selector gradients: the selectors emit hard integer-valued fp32 indices with a
straight-through soft path. The indices are kept in fp32 here and a second
straight-through gather routes ``z`` gradients back through the discrete pair
and order selections instead of truncating them with ``.long()``. The forward
pass is still exactly two operations in the selected order.

Documented deviations from the ideal math (spec §2.6 / §8):

- Inverse replaces the exact ``1/w`` with ``sign(w)/(|w| + inverse_eps)``.
  The epsilon floor bounds the blow-up near zero and ``sign(0) = 0`` makes
  ``inv(0) = 0`` instead of infinite. This is a deviation, not an exact inverse.
- Square root replaces the exact ``sqrt(w)`` (undefined in the reals for
  ``w < 0``) with ``sign(w) * sqrt(|w|)``, which stays real and preserves sign.
- ``c`` parameters are separate learned tensors, never the frozen default
  weights; ``inv`` and ``sqrt`` do not consume ``c``. Scales start at identity
  values (0 for add/sub, the inverse-softplus of 1 for mul), so a freshly built
  transformer starts at the identity transform. Initialization is
  deterministic, so ``apply`` consumes no RNG and is reproducible for any seed.

All arithmetic is fp32 and out-of-place. The result is clamped to
``[-config.weight_clamp, config.weight_clamp]``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import nn

from .config import DynamicConfig

OP_NAMES: tuple[str, ...] = ("add", "sub", "mul", "inv", "sqrt")
_NUM_OPS = len(OP_NAMES)

# The ten unordered pairs of distinct operations (Task 6). The first entry is
# the operation applied first when the sampled order is (0, 1), the second when
# it is (1, 0); the table never contains a repeated operation.
PAIRS: tuple[tuple[int, int], ...] = tuple(
    (i, j) for i in range(_NUM_OPS) for j in range(i + 1, _NUM_OPS)
)
NUM_PAIRS = len(PAIRS)
# The two permutations of a selected pair: slot 0/1 of the pair runs first.
ORDERS: tuple[tuple[int, int], ...] = ((0, 1), (1, 0))


def _normalize_shape(shape: int | Sequence[int]) -> tuple[int, ...]:
    """Return a positive integer shape, treating an int as one dimension."""
    if isinstance(shape, int):
        shape = (shape,)
    result = tuple(int(dim) for dim in shape)
    if any(dim <= 0 for dim in result):
        raise ValueError(f"shape must contain positive dimensions, got {result}")
    return result


def _sampling_temperature(config: DynamicConfig) -> tuple[float, float]:
    """Return ``(temperature, temperature_min)`` with the floor validated."""
    value = float(config.temperature)
    floor = float(config.temperature_min)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("config.temperature must be finite and > 0")
    if not math.isfinite(floor) or floor <= 0.0:
        raise ValueError("config.temperature_min must be finite and > 0")
    return max(value, floor), floor


def _gumbel_noise(
    shape: tuple[int, ...], generator: torch.Generator
) -> torch.Tensor:
    """Return fp32 Gumbel(0, 1) noise from a private seeded CPU generator."""
    u = torch.rand(
        shape, generator=generator, dtype=torch.float32, device="cpu"
    ).clamp(min=1e-6, max=1.0 - 1e-6)
    return -torch.log(-torch.log(u))


def _soft_select(
    candidates: torch.Tensor, index: torch.Tensor, temperature: float
) -> torch.Tensor:
    """Gather by a hard index in forward; route gradients through a soft path.

    ``candidates`` is ``[num_choices, *batch, n]`` and ``index`` is
    ``[*batch, n]`` with hard (integer-valued) fp32 entries. The forward result
    is the exact hard selection. In backward, a distance-based softmax over the
    choices supplies a straight-through estimator for the discrete index, so
    gradients reach the selector logits instead of being cut by ``.long()``.
    """
    idx = index.to(dtype=torch.float32)
    hard = torch.nn.functional.one_hot(
        idx.round().long(), candidates.shape[0]
    ).to(dtype=torch.float32).movedim(-1, 0)
    soft = torch.softmax(
        -(
            idx.unsqueeze(0)
            - torch.arange(
                candidates.shape[0], dtype=torch.float32, device=idx.device
            ).reshape((-1,) + (1,) * idx.ndim)
        ).abs()
        / temperature,
        dim=0,
    )
    weights = hard + (soft - soft.detach())
    return (weights * candidates).sum(dim=0)


def _feature_flat(
    features: torch.Tensor,
    batch_shape: tuple[int, ...],
    numel: int,
    device: torch.device,
) -> torch.Tensor:
    """Align current-token features to ``[*batch, numel]`` neurons.

    Feature elements are cycled with ``j % D`` when the feature width differs
    from the parameter's neuron count. This keeps the mapping deterministic and
    input-derived for every parameter shape without adding unspec'd projections.
    """
    f = torch.as_tensor(features).to(dtype=torch.float32, device=device)
    if not batch_shape:
        f = f.reshape(1, -1)
    elif f.ndim == 1:
        f = f.reshape((1,) * len(batch_shape) + (f.shape[0],)).expand(
            *batch_shape, f.shape[0]
        )
    elif f.ndim > len(batch_shape) and tuple(f.shape[: len(batch_shape)]) == batch_shape:
        f = f.reshape(*batch_shape, -1)
    else:
        raise ValueError(
            f"features must have leading batch shape {batch_shape}, "
            f"got {tuple(f.shape)}"
        )
    width = int(f.shape[-1])
    if width <= 0:
        raise ValueError("features must have at least one value")
    index = torch.arange(numel, device=device) % width
    return f.gather(-1, index.expand(*batch_shape, numel))


class OperationPairSelector(nn.Module):
    """Sample one distinct-operation pair per neuron (spec §2.6, Task 6).

    ``logits`` is fp32 with shape ``[*shape, 10]`` and starts at zero, so all
    ten pairs are equally likely. With ``config.low_memory`` it is one shared
    vector of shape ``(10,)`` instead, while fresh Gumbel noise is still drawn
    per parameter element: the shared logits are only a prior, so every neuron
    keeps its own stochastic decision. ``forward()`` returns *pair indices*
    shaped ``[n_params, 2]``: fp32 values that are exactly integers in the
    forward pass (hence valid inputs to ``DynamicWeightTransformer.apply``,
    which also accepts the shaped ``[*shape, 2]`` layout by reshaping).
    Gradients are routed through the soft Gumbel-Softmax (straight-through
    estimator); in low-memory mode the per-element paths sum into the shared
    logits.

    Sampling draws fresh noise on every call from a generator seeded with
    ``config.seed``; the global RNG is never touched. Temperature is clamped
    to ``config.temperature_min`` and can be annealed with ``set_temperature``.
    """

    def __init__(self, config: DynamicConfig, shape: int | Sequence[int]):
        super().__init__()
        self.config = config
        self.shape = _normalize_shape(shape)
        self.numel = math.prod(self.shape)
        self.low_memory = bool(config.low_memory)
        self.temperature, self.temperature_min = _sampling_temperature(config)
        logits_shape = (NUM_PAIRS,) if self.low_memory else (*self.shape, NUM_PAIRS)
        self.logits = nn.Parameter(
            torch.zeros(logits_shape, dtype=torch.float32)
        )
        self._generator = torch.Generator(device="cpu").manual_seed(config.seed)

    def set_temperature(self, value: float) -> None:
        """Set the sampling temperature, never below ``config.temperature_min``."""
        value = float(value)
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError("temperature must be finite and > 0")
        self.temperature = max(value, self.temperature_min)

    def forward(self) -> torch.Tensor:
        """Return pair indices ``[n_params, 2]`` with a soft gradient path."""
        logits = self.logits
        # Low-memory logits are shared across neurons; expanding them to the
        # work shape keeps one independent Gumbel draw (and therefore one
        # independent hard pair) per parameter element. The gradient of the
        # expansion sums every element's soft path back into the shared logits.
        if self.low_memory:
            logits = logits.expand(*self.shape, NUM_PAIRS)
        noise = _gumbel_noise(tuple(logits.shape), self._generator).to(logits.device)
        soft = torch.softmax((logits + noise) / self.temperature, dim=-1)
        hard = nn.functional.one_hot(soft.argmax(-1), NUM_PAIRS).to(torch.float32)
        straight = hard + (soft - soft.detach())
        table = torch.tensor(PAIRS, dtype=torch.float32, device=logits.device)
        return straight.reshape(self.numel, NUM_PAIRS) @ table


class OperationOrderSelector(nn.Module):
    """Sample the order of the two selected operations afresh every call.

    ``logits`` is fp32 with shape ``[*shape, 2]`` (one per neuron/order) and
    starts at zero. With ``config.low_memory`` it is one shared vector of shape
    ``(2,)``; the expansion to ``[batch, *shape, 2]`` still draws independent
    Gumbel noise for every batch row and neuron, so the order is resampled at
    every activation and never shared across rows. It returns fp32 indices
    ``[batch, n_params, 2]`` that are hard permutations ``(0, 1)`` or
    ``(1, 0)`` in the forward pass, with a straight-through soft gradient path
    that sums per-element gradients into the shared logits. The shaped
    ``[batch, *shape, 2]`` layout expected by ``DynamicWeightTransformer.apply``
    is a reshape.

    The private generator is seeded from ``config.seed``: identical seeds give
    identical sequences and every call advances the generator. Temperature is
    clamped to ``config.temperature_min`` and can be annealed.
    """

    def __init__(self, config: DynamicConfig, shape: int | Sequence[int]):
        super().__init__()
        self.config = config
        self.shape = _normalize_shape(shape)
        self.numel = math.prod(self.shape)
        self.low_memory = bool(config.low_memory)
        self.temperature, self.temperature_min = _sampling_temperature(config)
        logits_shape = (2,) if self.low_memory else (*self.shape, 2)
        self.logits = nn.Parameter(torch.zeros(logits_shape, dtype=torch.float32))
        self._generator = torch.Generator(device="cpu").manual_seed(config.seed)

    def set_temperature(self, value: float) -> None:
        """Set the sampling temperature, never below ``config.temperature_min``."""
        value = float(value)
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError("temperature must be finite and > 0")
        self.temperature = max(value, self.temperature_min)

    def forward(self, batch: int) -> torch.Tensor:
        """Return fresh order permutations ``[batch, n_params, 2]``."""
        batch = int(batch)
        if batch <= 0:
            raise ValueError(f"batch must be > 0, got {batch}")
        logits = self.logits.expand(batch, *self.shape, 2)
        noise = _gumbel_noise(tuple(logits.shape), self._generator).to(logits.device)
        soft = torch.softmax((logits + noise) / self.temperature, dim=-1)
        hard = nn.functional.one_hot(soft.argmax(-1), 2).to(torch.float32)
        straight = hard + (soft - soft.detach())
        table = torch.tensor(ORDERS, dtype=torch.float32, device=logits.device)
        return straight.reshape(batch, self.numel, 2) @ table


class DynamicWeightTransformer(nn.Module):
    """Compose two caller-selected operations per neuron, fp32 and stateless.

    Args:
        config: supplies ``weight_clamp``, ``inverse_eps`` and the straight-
            through temperature used by the discrete-index gather.
        shape: shape of one parameter tensor; its elements are the neurons.
            An integer is treated as a one-dimensional shape.

    ``operation_c`` is an ``nn.ParameterDict`` with one fp32 Parameter of
    ``shape`` per operation. With ``config.low_memory`` each entry is one
    shared scalar of shape ``(1,)`` instead, broadcast across every neuron
    during ``apply``; only the input-derived ``tanh(x_j)`` factor still varies
    per neuron. For add/sub the parameter is the learned scale ``s_j`` in
    ``c = tanh(x_j) * s_j``; for mul it is the raw value whose softplus is the
    strictly positive multiplier. ``inv``/``sqrt`` keep unused identity
    placeholders. ``apply`` accepts ``c`` either as that dict (or any mapping
    with the five names) or as a tensor with leading dimension 5 and the same
    trailing shape, with optional batch dimensions before ``shape``.
    """

    def __init__(self, config: DynamicConfig, shape: int | Sequence[int]):
        super().__init__()
        self.config = config
        self.shape = _normalize_shape(shape)
        self.numel = math.prod(self.shape)
        self.low_memory = bool(config.low_memory)

        self.weight_clamp = float(config.weight_clamp)
        self.inverse_eps = float(config.inverse_eps)
        self.select_temperature, _ = _sampling_temperature(config)
        if not math.isfinite(self.weight_clamp) or self.weight_clamp <= 0.0:
            raise ValueError("config.weight_clamp must be finite and > 0")
        if not math.isfinite(self.inverse_eps) or self.inverse_eps <= 0.0:
            raise ValueError("config.inverse_eps must be finite and > 0")

        # Identity-at-init: add/sub scales are zero (so c = 0 for any x), the
        # mul raw value is inverse-softplus(1), and the two safeguarded ops
        # ignore c. All are separate from W_def. Low-memory builds one shared
        # scalar per operation instead of one value per parameter element.
        param_shape = (1,) if self.low_memory else self.shape
        self.operation_c = nn.ParameterDict(
            {
                "add": nn.Parameter(torch.zeros(param_shape, dtype=torch.float32)),
                "sub": nn.Parameter(torch.zeros(param_shape, dtype=torch.float32)),
                "mul": nn.Parameter(
                    torch.full(
                        param_shape,
                        math.log(math.expm1(1.0)),
                        dtype=torch.float32,
                    )
                ),
                "inv": nn.Parameter(torch.zeros(param_shape, dtype=torch.float32)),
                "sqrt": nn.Parameter(torch.zeros(param_shape, dtype=torch.float32)),
            }
        )

    def _transform_once(
        self, w: torch.Tensor, op_index: torch.Tensor, c_stack: torch.Tensor
    ) -> torch.Tensor:
        """Apply one selected operation elementwise; shapes are ``[*batch, n]``.

        All five formulas are evaluated for vectorization and the straight-
        through gather selects exactly one in forward. ``inv``/``sqrt`` ignore
        ``c``. This helper is invoked exactly twice by ``apply``.
        """
        eps = self.inverse_eps
        add_c, sub_c, mul_c = c_stack[0], c_stack[1], c_stack[2]
        candidates = torch.stack(
            (
                w + add_c,  # add: c = tanh(x_j) * s_j
                w - sub_c,  # sub: same input-derived c source
                w * mul_c,  # mul: c = softplus(raw), strictly positive
                torch.sign(w) / (w.abs() + eps),  # documented epsilon floor
                # sqrt: forward is exactly sign(w)*sqrt(|w|) for every w (0 -> 0).
                # The sentinel replaces only the input to sqrt at w == 0, where
                # sign(0)=0 zeroes the result either way; it keeps sqrt'(0)*0
                # from producing 0/0=NaN in w.grad (also through unused branches).
                torch.sign(w)
                * torch.sqrt(torch.where(w == 0, torch.ones_like(w), w).abs()),
            ),
            dim=0,
        )
        return _soft_select(candidates, op_index, self.select_temperature)

    def _c_stack(
        self,
        c: Mapping[str, torch.Tensor] | torch.Tensor,
        batch_shape: tuple[int, ...],
        device: torch.device,
        features: torch.Tensor,
    ) -> torch.Tensor:
        """Return all five operation parameters, shaped ``[5, *batch, n]``.

        The add/sub entries are learned scales multiplied by ``tanh(x_j)``;
        the mul entry is passed through softplus. Tensor inputs use the same
        interpretation so tests and checkpoints see a single convention.
        """
        if isinstance(c, (Mapping, nn.ParameterDict)):
            missing = set(OP_NAMES) - set(c)
            if missing:
                raise ValueError(f"c is missing operations: {sorted(missing)}")
            stacked = torch.stack(
                [torch.as_tensor(c[name]) for name in OP_NAMES], dim=0
            )
        else:
            stacked = torch.as_tensor(c)
            if stacked.ndim == 0 or stacked.shape[0] != _NUM_OPS:
                raise ValueError(
                    "c must be a mapping of the five op names or a tensor with "
                    f"leading dimension {_NUM_OPS}"
                )
        stacked = stacked.to(dtype=torch.float32, device=device)

        core = tuple(stacked.shape[1:])
        try:
            broadcastable = (
                tuple(torch.broadcast_shapes(core, self.shape)) == self.shape
            )
        except RuntimeError:
            broadcastable = False
        if core == self.shape:
            stacked = stacked.reshape(
                (_NUM_OPS,) + (1,) * len(batch_shape) + self.shape
            ).expand((_NUM_OPS,) + batch_shape + self.shape)
        elif broadcastable:
            # A low-memory operation parameter is one shared scalar (1,); it
            # broadcasts across every neuron. It may also be shaped per output
            # channel as long as it is broadcastable to the parameter shape.
            padding = len(batch_shape) + len(self.shape) - len(core)
            stacked = stacked.reshape(
                (_NUM_OPS,) + (1,) * padding + core
            ).expand((_NUM_OPS,) + batch_shape + self.shape)
        elif (
            len(core) == len(batch_shape) + len(self.shape)
            and (core[-len(self.shape) :] == self.shape or not self.shape)
        ):
            stacked = stacked.expand((_NUM_OPS,) + batch_shape + self.shape)
        else:
            raise ValueError(
                f"operation parameter c has per-op shape {core}, expected "
                f"{self.shape} optionally prefixed by batch {batch_shape}"
            )

        stacked = stacked.reshape(_NUM_OPS, *batch_shape, self.numel)
        tanh_x = torch.tanh(
            _feature_flat(features, batch_shape, self.numel, device)
        )
        return torch.stack(
            (
                stacked[0] * tanh_x,  # add/sub: input-derived c
                stacked[1] * tanh_x,
                torch.nn.functional.softplus(stacked[2]),  # mul: bounded > 0
                stacked[3],
                stacked[4],
            ),
            dim=0,
        )

    def _normalize_pair(
        self, pair: Any, batch_shape: tuple[int, ...], device: torch.device
    ) -> torch.Tensor:
        """Validate and reshape pair indices (fp32, hard-valued) to ``[*batch, n, 2]``."""
        p = torch.as_tensor(pair, device=device).to(dtype=torch.float32)
        if p.ndim == 0 or p.shape[-1] != 2:
            raise ValueError("pair must have last dimension of size 2")
        expected = 2 * self.numel
        if p.numel() == 2:  # one pair shared by every neuron
            p = p.reshape(1, 2).expand(self.numel, 2)
        elif p.numel() == expected:
            p = p.reshape(self.numel, 2)
        else:
            raise ValueError(f"pair has {p.numel()} elements, expected {expected}")
        rounded = p.round()
        if not bool(((rounded >= 0) & (rounded < _NUM_OPS)).all()):
            raise ValueError("operation index in pair must lie in [0, 5)")
        if batch_shape:
            p = p.expand(*batch_shape, self.numel, 2)
        return p

    def _normalize_order(
        self, order: Any, batch_shape: tuple[int, ...], device: torch.device
    ) -> torch.Tensor:
        """Validate and reshape order indices (fp32, hard-valued) to ``[*batch, n, 2]``."""
        o = torch.as_tensor(order, device=device).to(dtype=torch.float32)
        if o.ndim == 0 or o.shape[-1] != 2:
            raise ValueError("order must have last dimension of size 2")
        expected = 2 * self.numel
        if o.numel() == 2:  # one order shared by every neuron
            o = o.reshape(1, 2).expand(self.numel, 2)
        elif o.numel() == expected:
            o = o.reshape(self.numel, 2)
        elif batch_shape and o.numel() == expected * math.prod(batch_shape):
            o = o.reshape(*batch_shape, self.numel, 2)
        else:
            raise ValueError(
                f"order has {o.numel()} elements, expected "
                f"{expected * math.prod(batch_shape)}"
            )
        if batch_shape and o.ndim == 2:
            o = o.expand(*batch_shape, self.numel, 2)
        rounded = o.round()
        if not bool(((rounded == 0) | (rounded == 1)).all()):
            raise ValueError("order index must be 0 or 1")
        return o

    def apply(
        self,
        e: torch.Tensor,
        pair: Any,
        order: Any,
        c: Mapping[str, torch.Tensor] | torch.Tensor,
        x: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return ``z`` = two operations on ``e`` in the caller's order.

        ``e`` has shape ``[*batch, *shape]`` (or just ``*shape``). ``pair`` and
        ``order`` follow the Task 6 layouts ``[n, 2]`` / ``[batch, n, 2]`` and
        may be broadcast across the batch. ``x`` supplies current-token
        features; when omitted, ``e`` is used as the feature proxy. The result
        has the same shape as ``e`` and is clamped to the configured range.
        """
        e32 = torch.as_tensor(e).to(dtype=torch.float32)
        n = self.numel
        if self.shape:
            if (
                e32.ndim < len(self.shape)
                or tuple(e32.shape[-len(self.shape) :]) != self.shape
            ):
                raise ValueError(
                    f"e must end with shape {self.shape}, got {tuple(e32.shape)}"
                )
            batch_shape = tuple(e32.shape[: -len(self.shape)])
        else:
            batch_shape = tuple(e32.shape)

        flat = e32.reshape(*batch_shape, n)
        pair_idx = self._normalize_pair(pair, batch_shape, e32.device)
        order_idx = self._normalize_order(order, batch_shape, e32.device)
        features = e32 if x is None else torch.as_tensor(x).to(
            dtype=torch.float32, device=e32.device
        )
        c_stack = self._c_stack(c, batch_shape, e32.device, features)

        slot0, slot1 = pair_idx[..., 0], pair_idx[..., 1]
        # The selector emits a two-column permutation: column 0 names the pair
        # slot that runs first. Hard values make the interpolations exact
        # integers in forward; in backward they carry the straight-through
        # gradient to both selectors instead of being truncated.
        first_slot = order_idx[..., 0]
        first = slot0 * (1.0 - first_slot) + slot1 * first_slot
        flat = self._transform_once(flat, first, c_stack)
        second = slot1 * (1.0 - first_slot) + slot0 * first_slot
        flat = self._transform_once(flat, second, c_stack)

        z = flat.clamp(-self.weight_clamp, self.weight_clamp)
        return z.reshape(*batch_shape, *self.shape)
