"""Exact §2.7 universal state transition and its retention manager.

One token, one module, one parameter tensor, one batch row at a time::

    reset        W_work^(0) = W_def
    retrieve     S_{t-1}                (S_{-1} = W_def, B_{-1} = 0)
    reverse bias R = S_{t-1} - B_{t-1}
    reconstruct  delta = clip(R - W_def, -rho, +rho); W_work = W_def + delta
    new bias     e = W_work + B_t
    transform    z = T2(T1(e; c1); c2)
    retain       S_t = z;  B_t = d_t * G_t

The reset is **not** a copy of the previous working tensor: the working tensor
is rebuilt from ``W_def`` plus a clamped retained shift. ``B_prev`` is removed
exactly once per step, so a per-token bias cannot accumulate across tokens.

State is Markov in the previous token only and is indexed per batch sequence:
all tensors are shaped ``[batch, *shape]``. A global bias is a scalar per batch
row and is represented canonically as ``[batch, 1, ..., 1]`` before it is added
to the full-shaped working tensor; the manager stores it broadcast to the full
``[batch, *shape]`` buffer shape.

``transform_fn`` follows the Task 5/6 ruling: normally a closure over
``DynamicWeightTransformer.apply`` (i.e. the bound ``apply`` method) called as
``transform_fn(e, pair, order, c)``. A single-argument closure
``transform_fn(e)`` that already captured pair/order/c is also accepted; both
conventions are resolved by inspecting the callable's signature. No arithmetic
here writes in place to ``W_def`` or to any other caller-owned tensor.
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Sequence
from typing import Any, Callable

import torch
from torch import nn

from .config import DynamicConfig


def _normalize_shape(shape: int | Sequence[int]) -> tuple[int, ...]:
    """Return a positive integer shape, treating an int as one dimension."""
    if isinstance(shape, int):
        shape = (shape,)
    result = tuple(int(dim) for dim in shape)
    if any(dim <= 0 for dim in result):
        raise ValueError(f"shape must contain positive dimensions, got {result}")
    return result


def _fp32(value: Any) -> torch.Tensor:
    """Return ``value`` as a floating-point fp32 tensor (no in-place writes)."""
    return torch.as_tensor(value).to(dtype=torch.float32)


def _full_shape(batch: int, shape: tuple[int, ...]) -> tuple[int, ...]:
    return (batch,) + shape


def _canonical_shape(batch: int, shape: tuple[int, ...]) -> tuple[int, ...]:
    return (batch,) + (1,) * len(shape)


def _broadcast_default(
    default: torch.Tensor, batch: int, shape: tuple[int, ...]
) -> torch.Tensor:
    """Broadcast ``W_def`` (``[*shape]`` or full) to ``[batch, *shape]``."""
    d = _fp32(default)
    full = _full_shape(batch, shape)
    try:
        return torch.broadcast_to(d, full)
    except RuntimeError as exc:
        raise ValueError(
            f"default must broadcast to {full}, got {tuple(d.shape)}"
        ) from exc


def _broadcast_bias(
    bias: Any, batch: int, shape: tuple[int, ...], name: str
) -> torch.Tensor:
    """Return a global bias broadcastable against ``[batch, *shape]``.

    Accepted layouts are ``[batch]``, ``[batch, 1, ..., 1]`` and a full
    ``[batch, *shape]`` tensor. The first two become exactly
    ``[batch, 1, ..., 1]``; a full tensor is left as-is.
    """
    b = _fp32(bias)
    canonical = _canonical_shape(batch, shape)
    full = _full_shape(batch, shape)
    if b.numel() == batch:
        return b.reshape(canonical)
    if tuple(b.shape) == full:
        return b
    try:
        torch.broadcast_to(b, full)
    except RuntimeError as exc:
        raise ValueError(
            f"{name} must broadcast to {full}, got {tuple(b.shape)}"
        ) from exc
    return b


def _as_mask(
    mask: Any, batch: int, shape: tuple[int, ...], device: torch.device
) -> torch.Tensor:
    """Return a boolean validity mask shaped ``[batch, *shape]`` (1 = valid)."""
    m = torch.as_tensor(mask, dtype=torch.float32, device=device)
    if m.numel() == batch:
        m = m.reshape(_canonical_shape(batch, shape))
    try:
        m = torch.broadcast_to(m, _full_shape(batch, shape))
    except RuntimeError as exc:
        raise ValueError(
            f"mask must broadcast to {_full_shape(batch, shape)}, "
            f"got {tuple(m.shape)}"
        ) from exc
    return m > 0


def _apply_transform(
    transform_fn: Callable[..., torch.Tensor],
    e: torch.Tensor,
    pair: Any,
    order: Any,
    c: Any,
) -> torch.Tensor:
    """Invoke ``transform_fn`` with the pair/order/c convention it accepts."""
    if not callable(transform_fn):
        raise TypeError("transform_fn must be callable")
    try:
        inspect.signature(transform_fn).bind(None, None, None, None)
    except (TypeError, ValueError):
        # Single-argument closure: pair/order/c were captured by the caller.
        return transform_fn(e)
    return transform_fn(e, pair, order, c)


def transition(
    default: torch.Tensor,
    S: torch.Tensor,
    B_prev: torch.Tensor,
    B_now: torch.Tensor,
    transform_fn: Callable[..., torch.Tensor],
    pair: Any,
    order: Any,
    c: Any,
    mask: Any | None = None,
    *,
    rho: float = 1.0,
) -> torch.Tensor:
    """Return the new state ``z`` for one token, implementing §2.7 exactly.

    Args:
        default: frozen ``W_def`` with trailing shape ``shape``; may also be
            full ``[batch, *shape]``.
        S: retained previous state ``[batch, *shape]``.
        B_prev: previous bias, canonically ``[batch, 1, ..., 1]``.
        B_now: current bias from the collective layer, same layouts as B_prev.
        transform_fn: ``apply(e, pair, order, c)`` or a one-argument closure.
        pair, order, c: Task 6 selections consumed by ``transform_fn``.
        mask: 1 = valid, 0 = padded; masked elements keep their previous state
            and receive no state/bias write. May be ``[batch]``, ``[batch, 1]``
            or full ``[batch, *shape]``.
        rho: drift clamp; defaults to ``DynamicConfig().rho``. The manager
            method passes ``config.rho`` instead.

    The returned tensor is fp32 and has the same shape as ``S``. Nothing is
    written in place.
    """
    rho = float(rho)
    if not math.isfinite(rho) or rho < 0.0:
        raise ValueError("rho must be finite and >= 0")

    s = _fp32(S)
    if s.ndim == 0 or s.shape[0] <= 0:
        raise ValueError(
            f"S must have a positive batch dimension, got {tuple(s.shape)}"
        )
    batch = int(s.shape[0])
    shape = tuple(s.shape[1:])
    d = _broadcast_default(default, batch, shape)
    b_prev = _broadcast_bias(B_prev, batch, shape, "B_prev")
    b_now = _broadcast_bias(B_now, batch, shape, "B_now")

    # §2.7 steps 1-5: rebuild from W_def, remove B_prev once, clamp the shift,
    # then apply only the current bias.
    recovered = s - b_prev
    delta = (recovered - d).clamp(-rho, rho)
    working = d + delta
    e = working + b_now

    # §2.7 step 6: exactly the caller's two operations in the caller's order.
    z = _apply_transform(transform_fn, e, pair, order, c).to(dtype=torch.float32)
    if tuple(z.shape) != _full_shape(batch, shape):
        raise ValueError(
            f"transform_fn returned {tuple(z.shape)}, expected {_full_shape(batch, shape)}"
        )

    # Masked elements are not updated: they keep the retrieved state verbatim.
    if mask is not None:
        valid = _as_mask(mask, batch, shape, z.device)
        z = torch.where(valid, z, s)
    return z


class DynamicNeuronStateManager(nn.Module):
    """Hold the per-batch state ``S`` and previous bias ``B_prev`` of one tensor.

    Buffers are registered at construction as zero-length fp32 tensors, then
    materialized by ``reset`` or the first transition once the batch size is
    known. Both are ``[batch, *shape]``. They are deliberately **non-persistent**:
    batch-sized runtime state is transient and cannot be restored into a fresh
    model, whose buffers still have zero length. Keeping it out of
    ``state_dict()`` makes post-forward checkpoints loadable (and lets the next
    forward rebuild state for its own batch size).

    ``transition`` has the exact brief signature and stages its result;
    ``step()`` then commits ``S = z`` and ``B_prev = B_now``. ``forward`` is a
    convenience wrapper that reads the buffers itself for the common case.
    """

    def __init__(self, config: DynamicConfig, shape: int | Sequence[int]):
        super().__init__()
        self.config = config
        self.shape = _normalize_shape(shape)
        self.rho = float(config.rho)
        if not math.isfinite(self.rho) or self.rho < 0.0:
            raise ValueError("config.rho must be finite and >= 0")

        placeholder = torch.zeros((0,) + self.shape, dtype=torch.float32)
        self.register_buffer("S", placeholder.clone(), persistent=False)
        self.register_buffer("B_prev", placeholder.clone(), persistent=False)
        self._pending_z: torch.Tensor | None = None
        self._pending_B: torch.Tensor | None = None
        self._pending_mask: torch.Tensor | None = None

    def reset(self, default: torch.Tensor, batch: int = 1) -> None:
        """Initialize ``S`` to ``W_def`` broadcast and ``B_prev`` to zero."""
        batch = int(batch)
        if batch <= 0:
            raise ValueError(f"batch must be > 0, got {batch}")
        full = _full_shape(batch, self.shape)
        d = _broadcast_default(default, batch, self.shape)
        self.S = torch.broadcast_to(d, full).contiguous().clone()
        self.B_prev = torch.zeros(full, dtype=torch.float32, device=self.S.device)
        self._clear_pending()

    def _clear_pending(self) -> None:
        self._pending_z = None
        self._pending_B = None
        self._pending_mask = None

    def _has_state(self) -> bool:
        """Whether the buffers hold a real (non-placeholder) batch."""
        return self.S.shape[0] > 0 and self.B_prev.shape[0] > 0

    def transition(
        self,
        default: torch.Tensor,
        S: torch.Tensor,
        B_prev: torch.Tensor,
        B_now: torch.Tensor,
        transform_fn: Callable[..., torch.Tensor],
        pair: Any,
        order: Any,
        c: Any,
        mask: Any | None = None,
    ) -> torch.Tensor:
        """Compute ``z`` via §2.7 using ``config.rho`` and stage it for ``step``."""
        z = transition(
            default,
            S,
            B_prev,
            B_now,
            transform_fn,
            pair,
            order,
            c,
            mask,
            rho=self.rho,
        )
        self._pending_z = z
        self._pending_B = _fp32(B_now)
        self._pending_mask = (
            torch.as_tensor(mask, device=z.device) if mask is not None else None
        )
        return z

    def forward(
        self,
        default: torch.Tensor,
        B_now: torch.Tensor,
        transform_fn: Callable[..., torch.Tensor],
        pair: Any,
        order: Any,
        c: Any,
        mask: Any | None = None,
    ) -> torch.Tensor:
        """Convenience form: transition using the manager's own buffers."""
        if not self._has_state():
            b = _fp32(B_now)
            # A global bias is [batch], [batch,1,...] or full [batch,*shape].
            batch = int(b.shape[0]) if b.ndim >= 2 else int(b.numel())
            self.reset(default, batch=batch)
        return self.transition(
            default,
            self.S,
            self.B_prev,
            B_now,
            transform_fn,
            pair,
            order,
            c,
            mask,
        )

    def step(
        self,
        z: torch.Tensor | None = None,
        B_now: torch.Tensor | None = None,
        mask: Any | None = None,
    ) -> None:
        """Commit a staged ``z``/``B_now`` (or explicit ones) into the buffers.

        Masked elements keep both their previous ``S`` and ``B_prev``, so a
        padded row causes no state write at all. After ``step()`` the buffers
        satisfy ``S == z`` and ``B_prev == B_now`` on valid elements.
        """
        if z is None:
            z = self._pending_z
            B_now = self._pending_B
            mask = self._pending_mask
        if z is None or B_now is None:
            raise RuntimeError("step() requires a prior transition() or explicit z/B_now")
        if not self._has_state():
            raise RuntimeError("state buffers are uninitialized; call reset() first")

        z = _fp32(z)
        batch = int(self.S.shape[0])
        b_full = torch.broadcast_to(
            _broadcast_bias(B_now, batch, self.shape, "B_now"),
            _full_shape(batch, self.shape),
        ).contiguous().clone()
        if tuple(z.shape) != tuple(self.S.shape):
            raise ValueError(
                f"z has shape {tuple(z.shape)}, expected {tuple(self.S.shape)}"
            )

        if mask is None:
            self.S, self.B_prev = z, b_full
        else:
            valid = _as_mask(mask, batch, self.shape, z.device)
            self.S = torch.where(valid, z, self.S)
            self.B_prev = torch.where(valid, b_full, self.B_prev)
        self._clear_pending()


__all__ = ["DynamicNeuronStateManager", "transition"]
