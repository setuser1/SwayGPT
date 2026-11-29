"""Transformer²-style comparator: select/combine *pre-learned* task adjustments.

This module is an evaluation comparator, not a new dynamics mechanism.  It is
inspired by Transformer²'s observation that task-specific weight adjustments
can be learned offline from a handful of examples and then selected (or
blended) at inference time by searching a small candidate pool.

**This is fundamentally different from SwayGPT's on-the-fly modulation.**
SwayGPT recomputes a stochastic, weight-conditioned shift **per token** during
the forward pass; it creates no per-task parameter deltas and performs no
task-example search.  Here nothing is recomputed per token: ``fit`` precomputes
one small pool of low-rank deltas per task from that task's examples, and
``adapt`` performs a deterministic search over that pool to pick and combine a
few of them.  The result is a static configuration that can be applied to a
(deep-copied) base model.  It should be used to *measure* whether search-based
adaptation beats per-token modulation in the §10 matrix, never to claim that
either method creates abilities from nothing.

Scope and guarantees:
    * No network calls, no I/O, no dependence on Hugging Face APIs.
    * Everything is reproducible from the ``seed`` constructor argument.
    * Deltas are low-rank outer products over a single 2-D parameter tensor of
      the base model (auto-selected as the smallest such parameter, or named
      explicitly).  Base parameters are never modified in place unless the
      caller opts in with ``apply(..., inplace=True)``.
    * Lightweight: a few CPU tensors per task; works with tiny models.

Example formats accepted by ``fit`` / ``adapt`` (all local data)::

    # grouped: mapping task_id -> examples
    examples = {"sst2": [{"text": "great film", "label": 1}, ...]}
    adapter = TransformerSquaredAdapter(seed=0).fit(examples, base_model)
    adjustment = adapter.adapt(base_model, "sst2")   # static config/callable
    adapted_model = adjustment(base_model)           # deep copy + delta
    quality = adapter.score("sst2", adjustment)      # in [0, 1]

    # flat: every example carries a "task_id"
    examples = [{"task_id": "sst2", "features": [...], "label": 1}, ...]

An example may supply a precomputed vector under ``features`` / ``embedding`` /
``x`` (preferred), ``input_ids`` / ``tokens`` (last hidden state is read from
the base model when available, otherwise the ids are feature-hashed), or
``text`` (deterministic hashing).  Optional ``label`` / ``labels`` lets ``fit``
learn a class-contrast direction instead of a simple mean direction.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

__all__ = ["TransformerSquaredAdapter", "TaskAdjustments", "Adjustment"]

_FEATURE_KEYS = ("features", "embedding", "x")
_ID_KEYS = ("input_ids", "tokens", "ids")
_TEXT_KEYS = ("text", "prompt")
_LABEL_KEYS = ("label", "labels")


# ---------------------------------------------------------------------------
# Small deterministic helpers (Python's hash() is salted, so never use it).
# ---------------------------------------------------------------------------


def _fnv1a64(token: str) -> int:
    """Stable 64-bit FNV-1a hash, independent of process and Python version."""
    value = 0xCBF29CE484222325
    for byte in token.encode("utf-8"):
        value ^= byte
        value = (value * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return value


def _hash_features(parts: Sequence[Any], dim: int) -> torch.Tensor:
    """Bag-of-tokens features in a fixed ``dim`` space, keyed by FNV-1a."""
    vector = torch.zeros(dim, dtype=torch.float32)
    for part in parts:
        vector[_fnv1a64(str(part)) % dim] += 1.0
    return vector


def _unit(vector: torch.Tensor) -> torch.Tensor:
    """L2-normalize a flat vector; an all-zero vector stays zero."""
    return torch.nn.functional.normalize(vector.reshape(-1), dim=0, eps=1e-12)


def _flat_vector(value: Any) -> torch.Tensor:
    """Turn a tensor/array/nested sequence into a flat float32 CPU vector."""
    tensor = torch.as_tensor(value, dtype=torch.float32)
    if tensor.ndim == 0:
        return tensor.reshape(1)
    return tensor.reshape(-1, tensor.shape[-1]).mean(dim=0)


def _model_hidden_features(base_model: Any, ids: Any) -> torch.Tensor | None:
    """Mean-pooled last hidden state for ``ids``, or None when unavailable.

    Failures are deliberately tolerated: a tiny custom model may not accept
    ``output_hidden_states``.  The caller then falls back to id hashing.
    """
    if not hasattr(base_model, "named_parameters"):
        return None
    try:
        tensor = torch.as_tensor(ids, dtype=torch.long)
        if tensor.ndim == 1:
            tensor = tensor.unsqueeze(0)
        device = next(base_model.parameters()).device
        was_training = bool(getattr(base_model, "training", False))
        if hasattr(base_model, "eval"):
            base_model.eval()
        try:
            with torch.no_grad():
                out = base_model(tensor.to(device), output_hidden_states=True)
            hidden = None
            if isinstance(out, Mapping) and "hidden_states" in out:
                hidden = out["hidden_states"][-1]
            elif getattr(out, "hidden_states", None):
                hidden = out.hidden_states[-1]
            elif isinstance(out, torch.Tensor):
                hidden = out
            if hidden is None:
                return None
            return hidden.detach().reshape(-1, hidden.shape[-1]).mean(0).float().cpu()
        finally:
            if was_training and hasattr(base_model, "train"):
                base_model.train()
    except Exception:
        return None


def _example_features(
    example: Any,
    base_model: Any | None,
    hash_dim: int,
    expected_dim: int | None = None,
) -> torch.Tensor:
    """Extract one flat feature vector from a supported example format."""
    if isinstance(example, torch.Tensor) or (
        not isinstance(example, (Mapping, str, bytes)) and isinstance(example, Sequence)
    ):
        vector = _flat_vector(example)
    elif isinstance(example, Mapping):
        vector = None
        for key in _FEATURE_KEYS:
            if key in example:
                vector = _flat_vector(example[key])
                break
        if vector is None:
            ids = next((example[key] for key in _ID_KEYS if key in example), None)
            if ids is not None:
                vector = (
                    _model_hidden_features(base_model, ids)
                    if base_model is not None
                    else None
                )
                if vector is None:
                    tensor = torch.as_tensor(ids, dtype=torch.long).reshape(-1)
                    vector = _hash_features(tensor.tolist(), hash_dim)
        if vector is None:
            text = next((example[key] for key in _TEXT_KEYS if key in example), None)
            if text is None:
                raise ValueError(
                    "Example must provide 'features'/'embedding'/'x', "
                    "'input_ids'/'tokens', or 'text'; got keys "
                    f"{sorted(str(k) for k in example)}"
                )
            vector = _hash_features(re.findall(r"\S+", str(text)), hash_dim)
    else:
        raise TypeError(f"Unsupported example type: {type(example).__name__}")

    vector = vector.reshape(-1).to(dtype=torch.float32)
    if expected_dim is not None and vector.numel() != expected_dim:
        raise ValueError(
            f"Inconsistent feature dimension: expected {expected_dim}, "
            f"got {vector.numel()}. Supply explicit same-sized 'features'."
        )
    return vector


def _example_label(example: Any) -> Any:
    if isinstance(example, Mapping):
        for key in _LABEL_KEYS:
            if key in example:
                return example[key]
    return None


def _as_examples(value: Any) -> list[Any]:
    """Normalize a single example or a sequence of examples into a list."""
    if isinstance(value, (Mapping, torch.Tensor, str, bytes)):
        return [value]
    if isinstance(value, Sequence):
        return list(value)
    return [value]


def _parameter_named(base_model: Any, name: str) -> torch.Tensor:
    if not hasattr(base_model, "named_parameters"):
        raise TypeError("base_model must expose named_parameters() (an nn.Module)")
    named = dict(base_model.named_parameters())
    if name not in named:
        raise KeyError(f"base_model has no parameter named {name!r}")
    return named[name]


def _select_target_parameter(base_model: Any, explicit: str | None) -> tuple[str, tuple[int, int]]:
    """Pick the 2-D delta target deterministically (smallest, then by name)."""
    if not hasattr(base_model, "named_parameters"):
        raise TypeError("base_model must expose named_parameters() (an nn.Module)")
    named = dict(base_model.named_parameters())
    if explicit is not None:
        param = _parameter_named(base_model, explicit)
        if param.ndim != 2:
            raise ValueError(f"Target parameter {explicit!r} must be 2-D, got shape {tuple(param.shape)}")
        return explicit, tuple(param.shape)
    candidates = [
        (name, param)
        for name, param in named.items()
        if param.ndim == 2 and param.numel() >= 4
    ]
    if not candidates:
        raise ValueError(
            "No 2-D parameter with >=4 elements found; pass target_parameter=..."
        )
    name, param = min(candidates, key=lambda item: (item[1].numel(), item[0]))
    return name, tuple(param.shape)


# ---------------------------------------------------------------------------
# Public value objects.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TaskAdjustments:
    """Everything precomputed for one task during :meth:`fit`."""

    task_id: Any
    descriptor: torch.Tensor  # mean example features (used for retrieval)
    target: torch.Tensor  # learned latent direction the search reconstructs
    candidates: tuple[torch.Tensor, ...]  # precomputed pool derived from the task examples
    factors: tuple[tuple[torch.Tensor, torch.Tensor], ...]  # (u, v) per candidate
    target_parameter: str
    target_shape: tuple[int, int]


@dataclass(frozen=True)
class Adjustment:
    """A static, search-selected delta configuration.

    Call it with a base model (``adjustment(model)``) to obtain a deep copy with
    the delta added, or use :meth:`apply` for explicit ``inplace`` control.
    ``to_config`` exports a plain dict for logging/evaluation artifacts.
    """

    task_id: Any
    target_parameter: str
    target_shape: tuple[int, int]
    selected: tuple[tuple[torch.Tensor, torch.Tensor, float], ...]  # (u, v, weight)
    latent: torch.Tensor  # combined latent direction, for scoring
    scale: float
    score: float

    def delta(self) -> torch.Tensor:
        """Return the concrete ``[out, in]`` additive delta tensor."""
        if not self.selected:
            return torch.zeros(self.target_shape, dtype=torch.float32)
        delta = torch.zeros(self.target_shape, dtype=torch.float32)
        for u, v, weight in self.selected:
            delta.add_(weight * torch.outer(u, v))
        return self.scale * delta

    def apply(self, base_model: Any, *, inplace: bool = False) -> Any:
        """Apply the delta to ``target_parameter`` (copy by default)."""
        model = base_model if inplace else copy.deepcopy(base_model)
        param = _parameter_named(model, self.target_parameter)
        if tuple(param.shape) != self.target_shape:
            raise ValueError(
                f"Parameter {self.target_parameter!r} shape {tuple(param.shape)} "
                f"does not match fitted shape {self.target_shape}"
            )
        delta = self.delta().to(device=param.device, dtype=param.dtype)
        with torch.no_grad():
            param.add_(delta)
        return model

    def __call__(self, base_model: Any, *, inplace: bool = False) -> Any:
        return self.apply(base_model, inplace=inplace)

    def to_config(self) -> dict[str, Any]:
        """JSON-friendly description of the selected combination."""
        return {
            "task_id": self.task_id,
            "target_parameter": self.target_parameter,
            "target_shape": list(self.target_shape),
            "scale": self.scale,
            "score": self.score,
            "components": [
                {"u": u.tolist(), "v": v.tolist(), "weight": weight}
                for u, v, weight in self.selected
            ],
        }


class TransformerSquaredAdapter:
    """Precompute per-task deltas; search a small pool at adaptation time.

    Args:
        seed: All random projections/perturbations derive from this seed.
        rank: Size of the latent adjustment space.
        candidates_per_task: Number of precomputed candidate deltas per task.
        max_components: At most this many candidates may be combined.
        scale: Multiplier on the final low-rank delta.
        hash_dim: Feature dimension used by the deterministic hashing fallback.
        perturbation: Noise magnitude for non-primary candidates (relative to
            the learned direction); they remain derived from task examples.
        target_parameter: Optional explicit 2-D parameter name.  By default the
            smallest eligible 2-D parameter is chosen (deterministically).
    """

    def __init__(
        self,
        *,
        seed: int = 0,
        rank: int = 8,
        candidates_per_task: int = 4,
        max_components: int = 2,
        scale: float = 1e-3,
        hash_dim: int = 64,
        perturbation: float = 0.35,
        target_parameter: str | None = None,
    ) -> None:
        if rank < 1 or candidates_per_task < 1 or max_components < 1:
            raise ValueError("rank, candidates_per_task and max_components must be >= 1")
        if hash_dim < 1 or perturbation < 0 or scale < 0:
            raise ValueError("hash_dim must be >=1; perturbation and scale must be >= 0")
        self.seed = int(seed)
        self.rank = int(rank)
        self.candidates_per_task = int(candidates_per_task)
        self.max_components = int(max_components)
        self.scale = float(scale)
        self.hash_dim = int(hash_dim)
        self.perturbation = float(perturbation)
        self.target_parameter = target_parameter
        self._tasks: dict[Any, TaskAdjustments] = {}
        self._feature_dim: int | None = None
        self._target_shape: tuple[int, int] | None = None
        self._target_name: str | None = None
        self._projection: torch.Tensor | None = None

    # -- fit -----------------------------------------------------------------

    def fit(self, examples: Any, base_model: Any) -> TransformerSquaredAdapter:
        """Precompute one candidate pool per task from its local examples.

        Returns ``self`` so calls can be chained.  No model parameter is changed.
        """
        grouped = self._group_examples(examples)
        if not grouped:
            raise ValueError("fit() received no examples")

        self._target_name, self._target_shape = _select_target_parameter(
            base_model, self.target_parameter
        )

        generator = torch.Generator().manual_seed(self.seed)
        first_batch = _as_examples(next(iter(grouped.values())))
        first_vector = _example_features(first_batch[0], base_model, self.hash_dim)
        self._feature_dim = first_vector.numel()
        if self._feature_dim == 0:
            raise ValueError("Examples produced empty feature vectors")

        # Fixed seeded projections: examples -> latent space; latent -> low rank.
        self._projection = torch.randn(
            self.rank, self._feature_dim, generator=generator, dtype=torch.float32
        )
        out_dim, in_dim = self._target_shape
        proj_out = torch.randn(out_dim, self.rank, generator=generator, dtype=torch.float32)
        proj_in = torch.randn(in_dim, self.rank, generator=generator, dtype=torch.float32)

        tasks: dict[Any, TaskAdjustments] = {}
        for task_id, raw in grouped.items():
            batch = _as_examples(raw)
            if not batch:
                raise ValueError(f"No examples for task {task_id!r}")
            vectors = [
                _example_features(ex, base_model, self.hash_dim, self._feature_dim)
                for ex in batch
            ]
            descriptor = torch.stack(vectors).mean(dim=0)
            labels = [_example_label(ex) for ex in batch]
            target = self._learn_direction(vectors, labels, descriptor, generator)

            # The pool holds precomputed, seeded perturbations of the learned
            # direction.  The target itself is the search objective, not a
            # directly selectable candidate, so the search must actually pick
            # and (when max_components > 1) blend alternatives.
            directions = []
            for _ in range(self.candidates_per_task):
                noise = torch.randn(self.rank, generator=generator, dtype=torch.float32)
                directions.append(_unit(target + self.perturbation * noise))
            candidates = tuple(directions)
            factors = tuple(
                (_unit(proj_out @ direction), _unit(proj_in @ direction))
                for direction in candidates
            )
            tasks[task_id] = TaskAdjustments(
                task_id=task_id,
                descriptor=descriptor,
                target=target,
                candidates=candidates,
                factors=factors,
                target_parameter=self._target_name,
                target_shape=self._target_shape,
            )

        self._tasks = tasks
        return self

    def _learn_direction(
        self,
        vectors: list[torch.Tensor],
        labels: list[Any],
        descriptor: torch.Tensor,
        generator: torch.Generator,
    ) -> torch.Tensor:
        """Map examples to their pre-learned latent adjustment direction.

        With exactly two distinct labels the direction is the contrast between
        class-mean features (a simple supervised signal); otherwise it is the
        mean-feature direction.  Both are computed only here, at fit time.
        """
        signal = descriptor
        distinct = {str(label): label for label in labels if label is not None}
        if len(distinct) == 2:
            low, high = sorted(distinct.values(), key=str)
            low_mean = torch.stack(
                [v for v, label in zip(vectors, labels) if label == low]
            ).mean(dim=0)
            high_mean = torch.stack(
                [v for v, label in zip(vectors, labels) if label == high]
            ).mean(dim=0)
            signal = high_mean - low_mean

        projected = _unit(self._projection @ signal)
        if float(projected.norm()) > 0:
            return projected
        return _unit(torch.randn(self.rank, generator=generator, dtype=torch.float32))

    # -- adapt ---------------------------------------------------------------

    def adapt(self, base_model: Any, task_id: Any) -> Adjustment:
        """Search the precomputed pool and return a static selected adjustment.

        ``task_id`` may be a fitted task id, or unseen examples (a single dict /
        tensor or a sequence of them), in which case the closest fitted task by
        descriptor similarity is retrieved.  ``base_model`` is used only to
        validate the target parameter shape (and to embed example queries).
        """
        if not self._tasks:
            raise RuntimeError("fit() must be called before adapt()")
        task = self._resolve_task(task_id, base_model)
        param = _parameter_named(base_model, task.target_parameter)
        if tuple(param.shape) != task.target_shape:
            raise ValueError(
                f"Parameter {task.target_parameter!r} shape {tuple(param.shape)} "
                f"does not match fitted shape {task.target_shape}"
            )

        # Greedy matching pursuit over the small candidate pool: each step picks
        # the candidate with the largest positive alignment to the residual and
        # assigns its least-squares coefficient.  This is the entire "search".
        residual = task.target.clone()
        available = list(range(len(task.candidates)))
        picked: list[tuple[int, float]] = []
        for _ in range(self.max_components):
            if not available:
                break
            alignments = [float(torch.dot(task.candidates[idx], residual)) for idx in available]
            best_slot = max(range(len(alignments)), key=lambda slot: alignments[slot])
            weight = alignments[best_slot]
            if weight <= 0.0:
                break
            best = available.pop(best_slot)
            residual = residual - weight * task.candidates[best]
            picked.append((best, weight))

        latent = torch.zeros_like(task.target)
        selected: list[tuple[torch.Tensor, torch.Tensor, float]] = []
        for index, weight in picked:
            latent = latent + weight * task.candidates[index]
            u, v = task.factors[index]
            selected.append((u, v, weight))

        return Adjustment(
            task_id=task.task_id,
            target_parameter=task.target_parameter,
            target_shape=task.target_shape,
            selected=tuple(selected),
            latent=latent,
            scale=self.scale,
            score=self._cosine(latent, task.target),
        )

    # -- score ---------------------------------------------------------------

    def score(self, task_id: Any, adjustment: Any, base_model: Any | None = None) -> float:
        """Return cosine similarity between a selection and the learned task
        direction (higher is better; 1.0 is an exact match).

        ``adjustment`` may be an :class:`Adjustment`, a latent vector, or a
        sequence of ``(candidate_index, weight)`` pairs produced by the search.
        """
        if not self._tasks:
            raise RuntimeError("fit() must be called before score()")
        task = self._resolve_task(task_id, base_model)
        if isinstance(adjustment, Adjustment):
            latent = adjustment.latent
        elif isinstance(adjustment, torch.Tensor):
            latent = adjustment
        else:
            latent = torch.zeros_like(task.target)
            for index, weight in adjustment:
                latent = latent + float(weight) * task.candidates[int(index)]
        return self._cosine(latent, task.target)

    @staticmethod
    def _cosine(lhs: torch.Tensor, rhs: torch.Tensor) -> float:
        numerator = float(torch.dot(lhs.reshape(-1), rhs.reshape(-1)))
        denominator = float(lhs.norm()) * float(rhs.norm())
        return numerator / denominator if denominator > 0 else 0.0

    # -- internal bookkeeping ------------------------------------------------

    @staticmethod
    def _group_examples(examples: Any) -> dict[Any, list[Any]]:
        if isinstance(examples, Mapping) and "task_id" in examples:
            examples = [examples]
        if isinstance(examples, Mapping):
            grouped: dict[Any, list[Any]] = {}
            for task_id, batch in examples.items():
                grouped[task_id] = _as_examples(batch)
            return grouped
        grouped = {}
        for example in _as_examples(examples):
            if not isinstance(example, Mapping) or "task_id" not in example:
                raise ValueError(
                    "Flat examples must each be a mapping containing 'task_id', "
                    "or pass a mapping of task_id -> examples"
                )
            grouped.setdefault(example["task_id"], []).append(example)
        return grouped

    def _is_query(self, value: Any) -> bool:
        if isinstance(value, (Mapping, torch.Tensor)):
            return True
        return isinstance(value, Sequence) and not isinstance(value, (str, bytes)) and all(
            isinstance(item, Mapping) or isinstance(item, torch.Tensor) for item in value
        )

    def _resolve_task(self, query: Any, base_model: Any | None) -> TaskAdjustments:
        if not self._is_query(query):
            if query not in self._tasks:
                raise KeyError(
                    f"Unknown task {query!r}; fitted tasks: {sorted(map(str, self._tasks))}"
                )
            return self._tasks[query]

        if base_model is None:
            raise ValueError("base_model is required when adapting with examples")
        if self._feature_dim is None:
            raise RuntimeError("fit() must be called before adapt()")
        vectors = [
            _example_features(ex, base_model, self.hash_dim, self._feature_dim)
            for ex in _as_examples(query)
        ]
        descriptor = torch.stack(vectors).mean(dim=0)
        similarities = {
            task_id: self._cosine(descriptor, task.descriptor)
            for task_id, task in self._tasks.items()
        }
        best = max(similarities, key=lambda key: similarities[key])
        return self._tasks[best]
