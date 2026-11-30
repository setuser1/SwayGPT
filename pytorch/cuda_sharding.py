"""Windows-friendly distributed helpers for SwayGPT.

Backend: Gloo, which PyTorch documents as the supported Windows path. NCCL is
explicitly NOT supported on Windows, so this module never requests it.

Sources (official PyTorch docs):
- https://docs.pytorch.org/docs/2.15/distributed.html
  (backends, Windows NCCL limitation, env:// initialization variables)
- https://docs.pytorch.org/docs/2.15/generated/torch.nn.parallel.DistributedDataParallel.html

The functions here are safe to import on any OS. Distributed calls are no-ops
unless torchrun has launched the process with RANK/WORLD_SIZE set.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

try:
    from dynamic_gpt2.data import DatasetSplit
except ImportError:  # allow standalone use from this folder
    DatasetSplit = Any  # type: ignore[assignment,misc]


@dataclass(frozen=True)
class DistState:
    rank: int
    world_size: int
    local_rank: int
    backend: str
    device: torch.device

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def is_distributed() -> bool:
    return dist.is_available() and dist.is_initialized()


def init_distributed(backend: str = "gloo") -> DistState:
    """Initialize Gloo from torchrun environment variables.

    Reads MASTER_ADDR, MASTER_PORT, RANK, WORLD_SIZE and optional LOCAL_RANK.
    CUDA tensors can be used with Gloo collectives, but performance is below
    NCCL; NCCL is unavailable on Windows.
    """
    if backend.lower() not in {"gloo", "nccl"}:
        raise ValueError(f"unsupported backend {backend!r}; use 'gloo' or 'nccl'")
    if backend.lower() == "nccl" and not torch.cuda.is_available():
        raise RuntimeError("NCCL requested but CUDA is unavailable")
    if backend.lower() == "nccl" and os.name == "nt":
        raise RuntimeError("PyTorch does not support NCCL on Windows; use gloo")

    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))

    if world_size > 1:
        if not dist.is_available():
            raise RuntimeError("torch.distributed is not available in this build")
        if not dist.is_initialized():
            dist.init_process_group(backend=backend.lower(), init_method="env://")

    if torch.cuda.is_available():
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")

    return DistState(rank, world_size, local_rank, backend.lower(), device)


def get_rank() -> int:
    return dist.get_rank() if is_distributed() else 0


def get_world_size() -> int:
    return dist.get_world_size() if is_distributed() else 1


def is_main_process() -> bool:
    return get_rank() == 0


def cleanup_distributed() -> None:
    if is_distributed():
        dist.destroy_process_group()


def shard_indices(count: int, rank: int, world_size: int) -> list[int]:
    """Deterministic contiguous shard of ``range(count)`` for one rank."""
    if count < 0:
        raise ValueError("count must be non-negative")
    if rank < 0 or world_size < 1 or rank >= world_size:
        raise ValueError(f"invalid rank {rank} / world_size {world_size}")
    start = (count * rank) // world_size
    end = (count * (rank + 1)) // world_size
    return list(range(start, end))


def shard_dataset_split(split: Any, rank: int, world_size: int) -> Any:
    """Return a new DatasetSplit containing only this rank's examples."""
    if not hasattr(split, "examples") or not hasattr(split, "__class__"):
        raise TypeError("split must be a DatasetSplit-like object")
    indices = shard_indices(len(split.examples), rank, world_size)
    examples = [split.examples[i] for i in indices]
    return split.__class__(
        examples=examples,
        batch_size=split.batch_size,
        shuffle=split.shuffle,
        seed=split.seed,
        pad_token_id=split.pad_token_id,
    )


def scatter_batch_to_cuda(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    """Move a batch to the rank's device without changing its keys."""
    return {
        key: value.to(device, non_blocking=device.type == "cuda")
        for key, value in batch.items()
    }


def wrap_model_ddp(model: torch.nn.Module, state: DistState) -> torch.nn.Module:
    """Wrap with DDP when distributed; otherwise return the model unchanged."""
    if state.world_size <= 1:
        return model
    device_ids = [state.local_rank] if state.device.type == "cuda" else None
    return DistributedDataParallel(model, device_ids=device_ids)


def all_reduce_mean(value: float) -> float:
    """Average a scalar across ranks; no-op when running single-process."""
    if not is_distributed():
        return float(value)
    tensor = torch.tensor(float(value), dtype=torch.float32)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return float(tensor.item() / get_world_size())
