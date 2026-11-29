"""Dynamic parameter module wrapper (Task 8).

``DynamicParameterModule(module, config)`` composes the Tasks 1-7 mechanisms
around an arbitrary ``nn.Module``. Every unique parameter tensor gets its own
state manager, pair/order selectors and two-operation transformer at
construction (no neuron is permanently static), while tied parameters share a
single group and therefore a single state. One collective input layer serves
the whole module: a single ``B`` per token and batch row is shared by all of
the module's parameters (``spec/decisions.md`` Q2). Its input width and Q1
weight statistic are fixed at construction from the wrapped module, so the
first forward cannot rebuild the layer and discard a trained direction readout.

The original module is kept as a submodule with its parameters frozen. Each
forward computes effective weights ``[batch, *shape]`` from the §2.7 state
transition and passes them to ``torch.func.functional_call`` under ``vmap``
over the batch dimension, so ``W_def`` is read but never overwritten -- not
even temporarily. The input tensor's last dimension supplies the current-token
features; for sequence inputs the last token is the current token. Those
features are threaded into the two-operation transform so add/sub `c` is
input-derived, and into the collective direction readout. Padded rows are
masked out of both the collective bias and the state commit, and they are given
a detached effective weight so they carry no gradient into the mechanisms.
"""

from __future__ import annotations

import inspect
import math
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

    @staticmethod
    def _is_conv1d(module: nn.Module) -> bool:
        """HF ``Conv1D`` stores ``weight[input, output]``, unlike ``nn.Linear``."""
        return "conv1d" in type(module).__name__.lower() or hasattr(module, "nf")

    @staticmethod
    def _infer_input_width(
        module: nn.Module, named: dict[str, nn.Parameter]
    ) -> int | None:
        """Determine the module's input width at construction when possible.

        Returns ``None`` only for modules whose parameters carry no feature
        axis at all (scalar-only), where the width must come from the input.
        """
        if isinstance(module, nn.Linear):
            return int(module.in_features)
        if isinstance(module, nn.Embedding):
            return int(module.embedding_dim)
        if isinstance(module, nn.LayerNorm):
            shape = module.normalized_shape
            return math.prod((shape,) if isinstance(shape, int) else tuple(shape))
        if isinstance(module, nn.GroupNorm):
            return int(module.num_channels)
        weight = named.get("weight")
        if isinstance(weight, nn.Parameter) and weight.ndim >= 2:
            if DynamicParameterModule._is_conv1d(module):
                return int(weight.shape[0])
            return int(weight.shape[-1])
        for param in named.values():
            if param.ndim > 0:
                return int(param.shape[-1])
        return None

    @staticmethod
    def _stat_axis(
        module: nn.Module, name: str, param: nn.Parameter
    ) -> tuple[int, ...]:
        """Axis set to reduce from a parameter to per-input-neuron statistics."""
        if param.ndim == 0:
            return ()
        if DynamicParameterModule._is_conv1d(module) and name == "weight":
            # Conv1D.weight[input, output]: w_j = RMS(W[j, :]).
            return (1,)
        return tuple(range(param.ndim - 1))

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
        # Frozen W_def copies are non-persistent buffers so that .to(device)
        # / .to(dtype) moves them along with the rest of the wrapper. The
        # public _default mapping reads these buffers, never stale copies.
        self._default_keys: dict[str, str] = {}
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
                buffer_name = f"_default_{len(self._group_names)}"
                self.register_buffer(
                    buffer_name,
                    param.detach().float().clone(),
                    persistent=False,
                )
                self._default_keys[name] = buffer_name
                self._group_names.append(name)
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

        # Q1 statistic of the parameter whose neuron axis matches the module's
        # input width seeds the collective layer. Determining that width here
        # (Conv1D.weight.shape[0], Linear.in_features, embedding/norm width)
        # means the trained direction readout is never rebuilt on first forward.
        width_hint = self._infer_input_width(module, named)
        self._width_from_module = width_hint is not None
        width = width_hint if width_hint is not None else 1
        primary, primary_stat = None, None
        for name in self._group_names:
            param = named[name]
            stat = self._weight_stat(
                param, width, self._stat_axis(module, name, param)
            )
            if stat.numel() == width:
                primary, primary_stat = name, stat
                break
        if primary is None:
            primary = self._group_names[0]
            primary_stat = self._weight_stat(
                named[primary], width, self._stat_axis(module, primary, named[primary])
            )
        self.collective = CollectiveInputLayer(config, width, primary_stat)

    # ------------------------------------------------------------------
    # Public inspection helpers
    # ------------------------------------------------------------------
    @property
    def _default(self) -> dict[str, torch.Tensor]:
        """Frozen W_def copies, following the wrapper's device/dtype moves."""
        return {
            name: getattr(self, buffer_name)
            for name, buffer_name in self._default_keys.items()
        }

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

    def reset(self, batch: int = 1) -> None:
        """Clear dynamic state so a different batch size can be used."""
        batch = int(batch)
        if batch <= 0:
            raise ValueError(f"batch must be > 0, got {batch}")
        for name in self._group_names:
            self.state_managers[self._safe[name]].reset(
                self._default[name], batch=batch
            )

    def state_batch(self) -> int:
        """Return the batch size currently held by the dynamic states."""
        sizes = {int(m.S.shape[0]) for m in self.state_managers.values()}
        if len(sizes) != 1:
            raise RuntimeError("dynamic states hold inconsistent batch sizes")
        return sizes.pop()

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _weight_stat(
        default: torch.Tensor, width: int, axis: tuple[int, ...] | None = None
    ) -> torch.Tensor:
        """Per-input-neuron RMS of ``default`` (decisions.md Q1).

        ``axis`` names the dimensions reduced away. For HF ``Conv1D`` weights
        this is ``(1,)`` so each input row keeps its own ``RMS(W[j, :])``; the
        old ``stat.mean()`` broadcast collapsed every neuron to one scalar and
        is deliberately gone. Genuinely scalar parameters are explicitly
        expanded, and other mismatches are tiled, never silently averaged.
        """
        w = default.detach().to(dtype=torch.float32)
        if w.ndim == 0:
            return w.reshape(1).expand(int(width)).contiguous()
        reduce = tuple(range(w.ndim - 1)) if axis is None else axis
        stat = w if not reduce else torch.sqrt(w.pow(2).mean(dim=reduce))
        stat = stat.detach().to(dtype=torch.float32).reshape(-1)
        if stat.numel() == width:
            return stat.contiguous()
        if stat.numel() == 1:
            return stat.expand(width).contiguous()
        if width % stat.numel() == 0:
            return stat.repeat(width // stat.numel()).contiguous()
        raise ValueError(
            f"weight statistic has {stat.numel()} neurons, cannot form width {width}"
        )

    def _ensure_collective(self, width: int, device: torch.device) -> None:
        width = int(width)
        if self.collective.input_width == width:
            if self.collective.weight_stat.device != device:
                self.collective = self.collective.to(device=device)
            return
        if self._width_from_module:
            raise ValueError(
                f"input width {width} differs from the module's canonical "
                f"width {self.collective.input_width}"
            )
        # Scalar-only modules have no inferable width; the first input fixes
        # it. Preserve any already-trained q rather than discarding it.
        old_q = self.collective.direction_selector.q.detach().clone()
        primary = self._default[self._group_names[0]].to(device=device)
        rebuilt = CollectiveInputLayer(
            self.config, width, self._weight_stat(primary, width)
        ).to(device=device)
        with torch.no_grad():
            rebuilt.direction_selector.q.copy_(old_q)
        self.collective = rebuilt

    # ------------------------------------------------------------------
    # Input plumbing
    # ------------------------------------------------------------------
    @staticmethod
    def _find_input_tensor(
        args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> torch.Tensor:
        """Pick the module's input signal: first float tensor, else any tensor."""
        reserved = {
            "row_mask",
            "mask",
            "attention_mask",
            "features",
            "labels",
            "target",
            "targets",
        }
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
    def _collective_mask(
        explicit: Any,
        kwargs: dict[str, Any],
        batch: int,
        width: int,
        rows: torch.Tensor,
    ) -> Any:
        """Return a mask shape the CollectiveInputLayer accepts.

        A ``[batch, seq]`` attention mask is reduced to per-row validity so a
        padded row contributes no offsets (and hence no ``B``). A genuinely
        per-neuron ``[batch, width]`` mask is passed through untouched.
        """
        source = explicit if explicit is not None else kwargs.get("attention_mask")
        if source is None:
            return None
        m = torch.as_tensor(source, dtype=torch.float32)
        if m.numel() == batch:
            return m.reshape(batch)
        if m.ndim >= 2 and m.shape[0] == batch and m.shape[1] == width:
            return m  # element-wise per-neuron mask
        if m.ndim >= 2 and m.shape[0] == batch:
            return m.reshape(batch, -1)[:, -1]  # last-token validity
        return rows  # fall back to the already-reduced row mask

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def forward(
        self,
        *args: Any,
        row_mask: Any = None,
        features: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> Any:
        # ``mask=`` is a deprecated alias for ``row_mask=``. If the wrapped
        # module's own forward accepts ``mask``, forward it there too instead
        # of swallowing it (the Task-8 round-1 review finding).
        module_params = inspect.signature(self.module.forward).parameters
        legacy_mask = kwargs.pop("mask", None)
        if row_mask is None:
            row_mask = legacy_mask
        if legacy_mask is not None and "mask" in module_params:
            kwargs["mask"] = legacy_mask
        # The wrapper can use attention_mask for state/collective masking even
        # when the module's own forward does not accept it (e.g. nn.Linear).
        mask_kwargs = dict(kwargs)
        if "attention_mask" in kwargs and "attention_mask" not in module_params:
            kwargs.pop("attention_mask")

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
        # signals; a plain [batch, D] tensor is already in that form. Callers
        # (Task 9's embedding wrapper) may pass explicit activation features.
        signal = x if features is None else features
        if signal.ndim > 2:
            signal = signal[:, -1].reshape(int(signal.shape[0]), -1)
        width = int(signal.shape[-1])
        self._ensure_collective(width, signal.device)

        rows = self._row_mask(row_mask, mask_kwargs, batch, signal.device)
        collective_mask = self._collective_mask(
            row_mask, mask_kwargs, batch, width, rows
        )
        _, _, B, _ = self.collective(signal, collective_mask)
        B = B.to(dtype=torch.float32, device=signal.device)

        effective: dict[str, torch.Tensor] = {}
        for name in self._group_names:
            key = self._safe[name]
            default = self._default[name].to(dtype=torch.float32, device=B.device)
            manager = self.state_managers[key]
            state_batch = int(manager.S.shape[0])
            if state_batch == 0:
                manager.reset(default, batch=batch)
            elif state_batch != batch:
                raise ValueError(
                    f"parameter {name!r} holds dynamic state for {state_batch} "
                    f"batch rows but forward received batch={batch}; call "
                    "reset() before changing batch size"
                )
            pair = self.pair_selectors[key]()
            order = self.order_selectors[key](batch)
            transformer = self.transformers[key]

            def transform(e: torch.Tensor) -> torch.Tensor:
                # Single-argument closure is the state module's supported
                # convention for carrying extra inputs into the transform.
                return transformer.apply(
                    e, pair, order, transformer.operation_c, x=signal
                )

            z = manager.transition(
                default,
                manager.S,
                manager.B_prev,
                B,
                transform,
                None,
                None,
                None,
                mask=rows,
            )
            valid = (rows > 0).reshape((batch,) + (1,) * len(manager.shape))
            # Masked rows have no gradient path into the dynamic mechanisms.
            usable = torch.where(valid, z, manager.S.detach())
            manager.step()
            # A 0-dim parameter keeps its [batch, 1] working shape through
            # vmap; it is reduced to a scalar per row inside call_one.
            effective[name] = usable
        # Tied names deliberately receive the *same* tensor object.
        params = {name: effective[self._canonical[name]] for name in self._canonical}
        scalar_names = {
            name
            for name in params
            if not self._original_shape[self._canonical[name]]
        }

        def call_one(p: dict[str, torch.Tensor], a: tuple[Any, ...], k: dict[str, Any]) -> Any:
            if scalar_names:
                p = {
                    name: value.reshape(()) if name in scalar_names else value
                    for name, value in p.items()
                }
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
