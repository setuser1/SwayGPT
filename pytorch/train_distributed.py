"""Windows-friendly torchrun entry point for sharded SwayGPT training.

On Windows, launch with torchrun, not torch.multiprocessing.spawn. The
``freeze_support`` call below is required for spawn-safe start methods.

Example (single node, one process per CUDA device):
    torchrun --standalone --nnodes=1 --nproc_per_node=2 \
      pytorch/train_distributed.py --config configs/dolly-lowmem.yaml \
      --steps 5 --seq 4 --batch 1 --seed 0 --low-memory

Sources: https://docs.pytorch.org/docs/2.15/distributed.html
         https://docs.pytorch.org/docs/2.15/elastic/torchrun.html
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from dynamic_gpt2.config import DynamicConfig  # noqa: E402
from dynamic_gpt2.data import load_dataset  # noqa: E402
from dynamic_gpt2.model import DynamicGPT2Model  # noqa: E402
from dynamic_gpt2.training import Stage0Trainer  # noqa: E402
from transformers import GPT2TokenizerFast  # noqa: E402

from pytorch.cuda_sharding import (  # noqa: E402
    all_reduce_mean,
    cleanup_distributed,
    init_distributed,
    is_main_process,
    scatter_batch_to_cuda,
    shard_dataset_split,
    wrap_model_ddp,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/dolly-lowmem.yaml")
    parser.add_argument("--backend", choices=("gloo", "nccl"), default="gloo")
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--seq", type=int, default=4)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--low-memory", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    state = init_distributed(args.backend)

    config = DynamicConfig.from_yaml(ROOT / args.config)
    config.seed = args.seed + state.rank
    if args.low_memory:
        config.low_memory = True

    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    data = load_dataset(
        config,
        tokenizer,
        batch_size=args.batch,
        max_length=args.seq,
        shuffle_train=True,
    )
    local_train = shard_dataset_split(data.train, state.rank, state.world_size)

    model = DynamicGPT2Model(config).to(state.device)
    model = wrap_model_ddp(model, state)
    trainer = Stage0Trainer(model, config, lr=args.lr)

    started = time.monotonic()
    rows: list[dict[str, Any]] = []
    try:
        for index, batch in enumerate(local_train):
            if index >= args.steps:
                break
            moved = scatter_batch_to_cuda(batch, state.device)
            result = trainer.step(moved)
            mean_loss = all_reduce_mean(result.loss)
            rows.append(
                {
                    "rank": state.rank,
                    "step": index,
                    "loss": result.loss,
                    "mean_loss_across_ranks": mean_loss,
                    "finite": result.finite,
                }
            )
            if is_main_process():
                print(f"step {index}: mean_loss={mean_loss:.4f}", flush=True)
    finally:
        cleanup_distributed()

    if is_main_process():
        payload = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "settings": vars(args),
            "world_size": state.world_size,
            "backend": state.backend,
            "device": str(state.device),
            "elapsed_sec": round(time.monotonic() - started, 2),
            "steps": rows,
            "note": "Data sharded contiguously by rank; each process keeps independent dynamic state.",
        }
        out = ROOT / "evaluation" / "results" / f"distributed-seed{args.seed}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    mp.freeze_support()  # required for Windows spawn-safe torchrun workers
    raise SystemExit(main())
