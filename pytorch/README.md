# PyTorch CUDA sharding (Windows)

This folder is a self-contained Windows-oriented layer for sharded SwayGPT training. It does **not** modify the main library.

## Backend choice

PyTorch's official distributed docs state that Windows supports the collective backends **except NCCL**. This folder therefore defaults to **Gloo**. CUDA tensors can be moved to `cuda:LOCAL_RANK` and used with Gloo collectives, but this is slower than NCCL. Use the `nccl` option only on Linux nodes with CUDA.

Sources:
- https://docs.pytorch.org/docs/2.15/distributed.html
- https://docs.pytorch.org/docs/2.15/generated/torch.nn.parallel.DistributedDataParallel.html
- https://docs.pytorch.org/docs/2.15/elastic/torchrun.html

## Files

- `cuda_sharding.py` — env:// Gloo init, deterministic contiguous data sharding, CUDA batch placement, DDP wrapping, scalar all-reduce.
- `train_distributed.py` — spawn-safe torchrun entry point with `multiprocessing.freeze_support()` for Windows.
- `test_cuda_sharding.py` — unit tests that run without launching multiple processes.

## Launch

Single node, one process per CUDA device (Windows PowerShell):

```powershell
torchrun --standalone --nnodes=1 --nproc_per_node=2 `
  pytorch/train_distributed.py --config configs/dolly-lowmem.yaml `
  --steps 5 --seq 4 --batch 1 --seed 0 --low-memory --backend gloo
```

Multi-node (run on each Windows machine, adjusting `LOCAL_RANK` is handled by torchrun):

```powershell
torchrun --nnodes=2 --node_rank=0 --nproc_per_node=2 `
  --master_addr=10.0.0.10 --master_port=29500 `
  pytorch/train_distributed.py --config configs/dolly-lowmem.yaml --low-memory
```

For Linux/CUDA nodes, replace `--backend gloo` with `--backend nccl`.

## Rules

- Launch with `torchrun`, which sets `RANK`, `WORLD_SIZE`, `LOCAL_RANK`, `MASTER_ADDR` and `MASTER_PORT`.
- Each rank trains on a disjoint contiguous shard of the dataset and keeps its own dynamic neuron state — no state is shared between ranks.
- Only rank 0 writes the result JSON to `evaluation/results/`.
- MPS is not a distributed backend here. Do not use this folder for multi-process training on the Mac.
