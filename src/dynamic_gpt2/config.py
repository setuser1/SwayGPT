"""Central configuration for the experimental dynamic-neuron GPT-2.

Defaults are fixed by the implementation plan (Task 0). Deviations from the
base spec that these defaults encode are recorded as *our* provisional calls
in ``spec/decisions.md``, never as human decisions.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DynamicConfig:
    """Plain value object shared by every dynamic mechanism.

    Field values mirror ``configs/v1.yaml`` exactly; keep the two in sync.
    This object is not a model parameter and is never written in place by a
    mechanism -- an experiment makes a separate config instance instead.
    """

    low: float = -1.0
    high: float = 1.0
    sigma_min: float = 0.01
    sigma_max: float = 0.5
    k_mu: float = 1.0
    k_sigma: float = 1.0
    epsilon: float = 0.05
    entropy_beta: float = 0.01
    rho: float = 1.0
    weight_clamp: float = 1000.0
    inverse_eps: float = 1e-6
    temperature: float = 1.0
    temperature_min: float = 0.1
    seed: int = 0
    lambda_bias: float = 1.0
    enable_kd: bool = False
    # Share each selector/operation parameter across neurons instead of owning
    # one per parameter element. Sampling stays per element and per batch row.
    low_memory: bool = False
    enable_sentiment: bool = False
    sentiment_lambda: float = 1.0
    sentiment_alpha_init: float = 0.0
    sentiment_k: float = 1.0
    sentiment_sigma_min: float = 0.01
    sentiment_sigma_max: float = 0.5
    sentiment_eps: float = 0.05
    sentiment_aux_weight: float = 0.1
    sentiment_num_labels: int = 2
    enable_stage1: bool = False
    stage1_unfreeze_top_n: int = 0
    dataset_path: str = ""
    dataset_format: str = "jsonl"
    text_field: str = "text"
    label_field: str = "label"

    def to_dict(self) -> dict[str, Any]:
        """Return plain Python values suitable for YAML/JSON serialization."""
        return asdict(self)

    @classmethod
    def from_yaml(cls, path: str | Path) -> DynamicConfig:
        """Load a config from a YAML mapping with the same keys as ``to_dict``."""
        with open(path, "r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle)

        if data is None:
            data = {}
        if not isinstance(data, dict):
            raise ValueError(f"Expected a YAML mapping in {path}, got {type(data).__name__}")

        known = {field.name for field in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown config keys in {path}: {sorted(unknown)}")
        return cls(**data)
