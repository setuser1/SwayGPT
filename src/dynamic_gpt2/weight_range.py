"""Human-authorized override: put every pretrained parameter in [-20, 20].

Variant A (explicitly chosen): reinitialize every unique ``nn.Parameter`` from
``Uniform(low, high)``. This intentionally destroys the pretrained values and
the baseline language capability; see ``spec/SPEC-weight-range-override.md``.
"""

from __future__ import annotations

import hashlib
from typing import Any

import torch
from torch import nn


def parameter_checksum(model: nn.Module) -> str:
    """Stable SHA-256 over every named parameter's metadata and values."""
    digest = hashlib.sha256()
    for name, param in model.named_parameters():
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(param.shape)).encode("ascii"))
        digest.update(str(param.dtype).encode("ascii"))
        tensor = param.detach().contiguous().cpu()
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def reinitialize_parameters_uniform(
    model: nn.Module,
    low: float = -20.0,
    high: float = 20.0,
    seed: int = 0,
) -> dict[str, Any]:
    """Reinitialize each unique parameter tensor in-place from Uniform(low, high).

    Tied parameters (e.g. GPT-2 ``wte``/LM head) share one storage and are
    sampled once. Only ``nn.Parameter`` objects are touched; buffers such as
    attention masks and position ids are left intact.

    Returns metadata describing the transform for the experiment record.
    """
    if high < low:
        raise ValueError("high must be >= low")

    generator = torch.Generator(device="cpu").manual_seed(seed)
    seen_storages: set[int] = set()
    count = 0

    with torch.no_grad():
        for _, param in model.named_parameters():
            storage_id = param.data_ptr()
            if storage_id in seen_storages:
                continue
            seen_storages.add(storage_id)

            sampled = torch.empty(param.shape, dtype=param.dtype, device="cpu")
            sampled.uniform_(low, high, generator=generator)
            param.copy_(sampled.to(param.device))
            count += 1

    return {
        "variant": "A_uniform_reinitialize",
        "low": low,
        "high": high,
        "seed": seed,
        "parameter_tensors": count,
    }
