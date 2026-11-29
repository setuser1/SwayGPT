"""Dynamic parameter module wrapper (Task 8).

``DynamicParameterModule(module, config)`` composes the Tasks 1-7 mechanisms
around an arbitrary ``nn.Module``. Every unique parameter tensor gets its own
state manager, pair/order selectors and two-operation transformer at
construction (no neuron is permanently static), while tied parameters share a
single group and therefore a single state. One collective input layer serves
the whole module: a single ``B`` per token and batch row is shared by all of
the module's parameters (``spec/decisions.md`` Q2).

The original module is kept as a submodule with its parameters frozen. Each
forward computes effective weights ``[batch, *shape]`` from the §2.7 state
transition and passes them to ``torch.func.functional_call`` under ``vmap``
over the batch dimension, so ``W_def`` is read but never overwritten -- not
even temporarily. The input tensor's last dimension supplies the collective
layer's input width; for sequence inputs the last token is the current token.
Padded rows are masked out of both the collective bias and the state commit,
and they are given a detached effective weight so they carry no gradient into
the dynamic mechanisms.
"""

from __future__ import annotations

import re
from typing import Any

import torch
from torch import nn
from torch.func import functional_call

from .collective import CollectiveInputLayer
from .config import DynamicConfig
from .operations import (
    DynamicWeightTransformer,
    OperationOrderSelector,
    OperationPairSelector,
)
from .state import DynamicNeuronStateManager
from .weight_range import parameter_checksum

__all__ = ["DynamicParameterModule"]


class DynamicParameterModule(nn.Module):
    """Wrap ``module`` so every parameter element becomes a dynamic neuron.

    Args:
        module: any ``nn.Module`` with at least one parameter. Its parameters
            are frozen in place (their values are never written); all learned
            mechanism parameters live on this wrapper.
        config: shared ``DynamicConfig`` used by every composed mechanism.
    """

    def __init__(self, module: nn.Module, config: DynamicConfig) -> None:
        super().__init__()
        if not isinstance(module, nn.Module):
            raise TypeError(f"module must be an nn.Module, got {type(module).__name__}")
        self.module = module
        self.config = config

        # remove_duplicate=False keeps tied names (e.g. wte / LM head) visible
        # so they can be mapped onto one shared state.
        named = dict(module.named_parameters(remove_duplicate=False))
        if not named:
            raise ValueError("module must have at least one parameter")
        for param in named.values():
            param.requires_grad_(False)  # W_def is frozen; values are untouched.

        # Group tied parameters (same storage) into one dynamic state.
        self._canonical: dict[str, str] = {}
        self._group_names: list[str] = []
        self._default: dict[str, torch.Tensor] = {}
        self._original_shape: dict[str, tuple[int, ...]] = {}
        self._work_shape: dict[str, tuple[int, ...]] = {}
        seen: dict[int, str] = {}
        for name, param in named.items():
            storage = param.data_ptr()
            if storage in seen:
                canonical = seen[storage]
            else:
                canonical = name
                seen[storage] = name
                self._group_names.append(name)
                self._default[name] = param.detach().float().clone()
                original = tuple(param.shape)
                self._original_shape[name] = original
                # A 0-dim parameter still owns one dynamic neuron; reshape at
                # the functional-call boundary.
                self._work_shape[name] = original if original else (1,)
            self._canonical[name] = canonical

        self._safe: dict[str, str] = {}
        for index, canonical in enumerate(self._group_names):
            safe = re.sub(r"[^A-Za-z0-9_]", "__", canonical) or f"p{index}"
            if safe in self._safe.values():
                safe = f"{safe}__{index}"
            self._safe[canonical] = safe

        self.state_managers = nn.ModuleDict(
            {
                self._safe[name]: DynamicNeuronStateManager(
                    config, self._work_shape[name]
                )
                for name in self._group_names
            }
        )
        self.pair_selectors = nn.ModuleDict(
            {
                self._safe[name]: OperationPairSelector(config, self._work_shape[name])
                for name in self._group_names
            }
        )
        self.order_selectors = nn.ModuleDict(
            {
                self._safe[name]: OperationOrderSelector(config, self._work_shape[name])
                for name in self._group_names
            }
        )
        self.transformers = nn.ModuleDict(
            {
                self._safe[name]: DynamicWeightTransformer(
                    config, self._work_shape[name]
                )
                for name in self._group_names
            }
        )

        # Q1 statistic of the first group seeds the collective layer. The
        # input width is only known at forward time; _ensure_collective
        # rebuilds it once if the first token has a different last dimension.
        primary = self._default[self._group_names[0]]
        width = primary.shape[-1] if primary.ndim > 0 else 1
        self.collective = CollectiveInputLayer(config, width, self._weight_stat(primary, width))

    # ------------------------------------------------------------------
    # Public inspection helpers
    # ------------------------------------------------------------------
    def state_keys(self) -> list[str]:
        """Return the canonical parameter names that own a state (tied once)."""
        return list(self._group_names)

    def state_for(self, name: str) -> DynamicNeuronStateManager:
        """Return the state manager for parameter ``name`` (tied names share)."""
        if name not in self._canonical:
            raise KeyError(f"unknown parameter {name!r}")
        return self.state_managers[self._safe[self._canonical[name]]]

    def frozen_checksum(self) -> str:
        """Checksum of the wrapped module's frozen parameters."""
        return parameter_checksum(self.module)

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _weight_stat(default: torch.Tensor, width: int) -> torch.Tensor:
        """RMS over all but the last dimension (decisions.md Q1).

        When the parameter's width does not match the module's input width
        (e.g. a bias standing next to a weight matrix), a scalar RMS is
        broadcast to ``width``. This is plumbing for the module-level
        collective bias, not a change to the offset distribution.
        """
        w = default.detach().to(dtype=torch.float32)
        if w.ndim == 0:
            return w.reshape(1)
        stat = torch.sqrt(w.pow(2).mean(dim=tuple(range(w.ndim - 1))))
        if stat.numel() == width:
            return stat.contiguous()
        return stat.mean().reshape(1).expand(width)

    def _ensure_collective(self, width: int, device: torch.device) -> None:
        width = int(width)
        if self.collective.input_width == width:
            return
        primary = self._default[self._group_names[0]].to(device=device)
        self.collective = CollectiveInputLayer(
            self.config, width, self._weight_stat(primary, width)
        ).to(device=device)

    # ------------------------------------------------------------------
    # Input plumbing
    # ------------------------------------------------------------------
    @staticmethod
    def _find_input_tensor(
        args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> torch.Tensor:
        """Pick the module's input signal: first float tensor, else any tensor."""
        reserved = {"mask", "attention_mask", "labels", "target", "targets"}
        candidates = [value for value in args if isinstance(value, torch.Tensor)]
        candidates += [
            value
            for key, value in kwargs.items()
            if key not in reserved and isinstance(value, torch.Tensor)
        ]
        floats = [value for value in candidates if value.is_floating_point()]
        chosen = floats[0] if floats else candidates[0] if candidates else None
        if chosen is None:
            raise ValueError("forward requires at least one tensor argument")
        return chosen

    @staticmethod
    def _leaf_in_dims(value: Any, batch: int) -> Any:
        """vmap in_dims for an arbitrary nested arg/kwarg structure."""
        if isinstance(value, torch.Tensor):
            return 0 if value.ndim > 0 and value.shape[0] == batch else None
        if isinstance(value, tuple):
            return tuple(DynamicParameterModule._leaf_in_dims(v, batch) for v in value)
        if isinstance(value, list):
            return [DynamicParameterModule._leaf_in_dims(v, batch) for v in value]
        if isinstance(value, dict):
            return {
                key: DynamicParameterModule._leaf_in_dims(v, batch)
                for key, value in value.items()
            }
        return None

    @staticmethod
    def _squeeze_batch(output: Any) -> Any:
        """Undo the synthetic batch dimension added for a 1-D input."""
        if isinstance(output, torch.Tensor):
            return output.squeeze(0) if output.ndim > 0 and output.shape[0] == 1 else output
        if isinstance(output, tuple):
            return tuple(DynamicParameterModule._squeeze_batch(v) for v in output)
        if isinstance(output, list):
            return [DynamicParameterModule._squeeze_batch(v) for v in output]
        if isinstance(output, dict):
            return {k: DynamicParameterModule._squeeze_batch(v) for k, v in output.items()}
        return output

    @staticmethod
    def _row_mask(
        mask: Any, kwargs: dict[str, Any], batch: int, device: torch.device
    ) -> torch.Tensor:
        """Return a per-batch-row validity mask ``[batch]`` (1 = valid)."""
        source = mask
        if source is None:
            candidate = kwargs.get("attention_mask")
            if isinstance(candidate, torch.Tensor):
                source = candidate
        if source is None:
            return torch.ones(batch, dtype=torch.float32, device=device)
        m = torch.as_tensor(source, dtype=torch.float32, device=device)
        if m.numel() % batch:
            raise ValueError(f"mask has {m.numel()} elements, not divisible by batch {batch}")
        return m.reshape(batch, -1).max(dim=-1).values

    @staticmethod
    def _collective_mask(mask: Any, kwargs: dict[str, Any], batch: int) -> Any:
        """Return a mask the CollectiveInputLayer can consume, if compatible."""
        if mask is not None:
            return mask
        candidate = kwargs.get("attention_mask")
        if isinstance(candidate, torch.Tensor) and (
            candidate.numel() == batch
            or (
                candidate.ndim >= 2
                and candidate.shape[0] == batch
                and candidate.shape[1] == 1
            )
        ):
            return candidate
        return None

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def forward(self, *args: Any, mask: Any = None, **kwargs: Any) -> Any:
        chosen = self._find_input_tensor(args, kwargs)

        # Locate the chosen tensor so a 1-D input can be given a batch dim.
        single_input = chosen.ndim == 1
        args = list(args)
        position = next((i for i, value in enumerate(args) if value is chosen), None)
        if position is None:
            position = next(key for key, value in kwargs.items() if value is chosen)
        if single_input:
            with_batch = chosen.unsqueeze(0)
            if isinstance(position, int):
                args[position] = with_batch
            else:
                kwargs[position] = with_batch

        x = with_batch if single_input else chosen
        batch = int(x.shape[0])
        # For a sequence input the last token supplies the current-token
        # signals; a plain [batch, D] tensor is already in that form.
        features = x[:, -1].reshape(batch, -1) if x.ndim > 2 else x
        width = int(features.shape[-1])
        self._ensure_collective(width, features.device)

        row_mask = self._row_mask(mask, kwargs, batch, features.device)
        collective_mask = self._collective_mask(mask, kwargs, batch)
        _, _, B, _ = self.collective(features, collective_mask)
        B = B.to(dtype=torch.float32, device=features.device)

        effective: dict[str, torch.Tensor] = {}
        for name in self._group_names:
            key = self._safe[name]
            default = self._default[name].to(dtype=torch.float32, device=B.device)
            manager = self.state_managers[key]
            if manager.S.shape[0] != batch:
                manager.reset(default, batch=batch)
            pair = self.pair_selectors[key]()
            order = self.order_selectors[key](batch)
            transformer = self.transformers[key]
            z = manager.transition(
                default,
                manager.S,
                manager.B_prev,
                B,
                transformer.apply,
                pair,
                order,
                transformer.operation_c,
                mask=row_mask,
            )
            valid = (row_mask > 0).reshape((batch,) + (1,) * len(manager.shape))
            # Masked rows have no gradient path into the dynamic mechanisms.
            usable = torch.where(valid, z, manager.S.detach())
            manager.step()
            if self._original_shape[name] != self._work_shape[name]:
                usable = usable.reshape(self._original_shape[name])
            effective[name] = usable
        # Tied names deliberately receive the *same* tensor object.
        params = {name: effective[self._canonical[name]] for name in self._canonical}

        def call_one(p: dict[str, torch.Tensor], a: tuple[Any, ...], k: dict[str, Any]) -> Any:
            # Tied names are supplied explicitly with the same tensor object,
            # so functional_call must not try to re-tie them itself.
            return functional_call(self.module, p, a, k, tie_weights=False)

        output = torch.vmap(
            call_one,
            in_dims=(
                {name: 0 for name in params},
                tuple(self._leaf_in_dims(value, batch) for value in args),
                {key: self._leaf_in_dims(value, batch) for key, value in kwargs.items()},
            ),
        )(params, tuple(args), kwargs)
        return self._squeeze_batch(output) if single_input else output
