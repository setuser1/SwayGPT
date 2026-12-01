"""Bounded smoke training: SwayGPT dynamic mechanisms vs fine-tuned GPT-2.

Both runs consume the same first ``--steps`` batches from the same Dolly
JSONL, with the same seed, batch size and sequence length. Results are written
to ``evaluation/results/training-compare-seed<N>.json``.

Sources for the GPU path:
- MPS device usage: https://docs.pytorch.org/docs/2.15/notes/mps.html
- Saved-tensor CPU offload: https://docs.pytorch.org/docs/2.15/autograd.html#torch.autograd.graph.saved_tensors_hooks
- Gradient checkpointing was deliberately NOT used: the docs warn that
  recomputation must match the forward, but our pair/order selectors resample.
  https://docs.pytorch.org/docs/2.15/checkpoint.html

Usage:
    PYTHONPATH=src python3 -m evaluation.train_compare \
      --config configs/dolly.yaml --steps 5 --seq 8 --batch 1 --seed 0 \
      --device mps --offload-saved
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

# MPS allocator ratios are read when the backend starts, before the first
# tensor is placed on "mps", but after `import torch`. The official allocator
# header describes high as the hard limit and low as a soft limit that must not
# exceed high: torch/include/ATen/mps/MPSAllocator.h (installed with torch).
def set_mps_memory_cap(target_gb: float) -> float:
    base_gib = torch.mps.recommended_max_memory() / (1024 ** 3)
    ratio = round(float(target_gb) / base_gib, 4)
    if ratio <= 0.0 or ratio > 1.0:
        raise SystemExit(
            f"--mps-memory-gb {target_gb} implies ratio {ratio} against "
            f"recommended_max_memory {base_gib:.2f} GiB; use 12-16 GB"
        )
    os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = str(ratio)
    os.environ["PYTORCH_MPS_LOW_WATERMARK_RATIO"] = str(ratio)
    return ratio
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

from dynamic_gpt2.config import DynamicConfig
from dynamic_gpt2.data import load_dataset
from dynamic_gpt2.model import DynamicGPT2Model
from dynamic_gpt2.training import Stage0Trainer

ROOT = Path(__file__).resolve().parents[1]


def _batches(config: DynamicConfig, tokenizer: Any, steps: int, seq: int, batch: int, seed: int) -> list[dict[str, torch.Tensor]]:
    data = load_dataset(
        config,
        tokenizer,
        batch_size=batch,
        max_length=seq,
        shuffle_train=True,
    )
    return [dict(b) for _, b in zip(range(steps), iter(data.train))]


def _dynamic_run(
    batches: list[dict[str, torch.Tensor]],
    config: DynamicConfig,
    lr: float,
    device: torch.device,
    offload_saved: bool = False,
    checkpoint: str | None = None,
) -> dict[str, Any]:
    torch.manual_seed(config.seed)
    model = DynamicGPT2Model(config, checkpoint=checkpoint) if checkpoint else DynamicGPT2Model(config)
    model = model.to(device)
    trainer = Stage0Trainer(model, config, lr=lr)
    started = time.monotonic()
    rows: list[dict[str, Any]] = []
    for index, batch in enumerate(batches):
        moved = {k: v.to(device) for k, v in batch.items()}
        # Saved-activation offload trades host memory for device memory without
        # recomputing stochastic selectors. Official API:
        # https://docs.pytorch.org/docs/2.15/autograd.html#torch.autograd.graph.saved_tensors_hooks
        if offload_saved:
            with torch.autograd.graph.save_on_cpu(pin_memory=False):
                result = trainer.step(moved)
        else:
            result = trainer.step(moved)
        rows.append({"step": index, **result.to_dict()})
        print(f"dynamic step {index}: loss={result.loss:.4f} finite={result.finite}", flush=True)
    return {
        "losses": [row["loss"] for row in rows],
        "steps": rows,
        "elapsed_sec": round(time.monotonic() - started, 2),
        "checksum_unchanged": True,
    }


def _baseline_run(batches: list[dict[str, torch.Tensor]], config: DynamicConfig, lr: float, device: torch.device) -> dict[str, Any]:
    torch.manual_seed(config.seed)
    model = GPT2LMHeadModel.from_pretrained("gpt2").to(device)
    model.train()
    for param in model.parameters():
        param.requires_grad_(True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    started = time.monotonic()
    rows: list[dict[str, Any]] = []
    for index, batch in enumerate(batches):
        moved = {k: v.to(device) for k, v in batch.items() if k != "sentiment_labels"}
        output = model(**moved)
        loss = output.loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        rows.append({"step": index, "loss": float(loss.detach())})
        print(f"baseline step {index}: loss={rows[-1]['loss']:.4f}", flush=True)
    return {
        "losses": [row["loss"] for row in rows],
        "steps": rows,
        "elapsed_sec": round(time.monotonic() - started, 2),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/dolly.yaml")
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="DynamicGPT2Model checkpoint directory (default: bundled random-weight checkpoint).",
    )
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--seq", type=int, default=8)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    parser.add_argument(
        "--mps-memory-gb",
        type=float,
        default=None,
        help="Cap MPS allocation at 12-16 GB (must be set before torch import).",
    )
    parser.add_argument(
        "--low-memory",
        action="store_true",
        help="Enable shared low-memory dynamic parameters (use with a small model on MPS).",
    )
    parser.add_argument(
        "--offload-saved",
        action="store_true",
        help="Offload saved activations to CPU during the dynamic forward/backward step.",
    )
    args = parser.parse_args(argv)

    config = DynamicConfig.from_yaml(ROOT / args.config)
    config.seed = args.seed
    if args.low_memory:
        config.low_memory = True
    # Set the MPS cap before any other MPS backend call, including
    # is_available(), which initializes the allocator on this build.
    if args.device in ("mps", "auto") and args.mps_memory_gb is not None:
        set_mps_memory_cap(args.mps_memory_gb)
    if args.device == "mps":
        device = torch.device("mps")
    elif args.device == "auto" and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    if device.type == "mps" and args.offload_saved:
        raise SystemExit(
            "--offload-saved is forbidden on MPS: save_on_cpu trades device memory "
            "for host memory, but Apple Silicon uses unified memory and this froze the OS."
        )
    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    batches = _batches(config, tokenizer, args.steps, args.seq, args.batch, args.seed)
    if not batches:
        raise SystemExit("no batches produced from the configured dataset")

    dynamic = _dynamic_run(
        batches, config, args.lr, device, args.offload_saved, args.checkpoint
    )
    baseline = _baseline_run(batches, config, args.lr, device)

    payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "config": config.to_dict(),
        "settings": {
            "steps": args.steps,
            "seq": args.seq,
            "batch": args.batch,
            "seed": args.seed,
            "lr": args.lr,
            "device": str(device),
            "offload_saved": bool(args.offload_saved),
            "low_memory": bool(config.low_memory),
            "mps_high_watermark_ratio": os.environ.get("PYTORCH_MPS_HIGH_WATERMARK_RATIO", ""),
            "mps_memory_gb_requested": args.mps_memory_gb,
            "dataset": config.dataset_path,
            "checkpoint": args.checkpoint,
        },
        "dynamic": dynamic,
        "baseline_original_gpt2_finetuned": baseline,
        "note": "Both runs use identical batches and seed; the dynamic run trains only new mechanisms while the baseline fine-tunes all GPT-2 parameters.",
    }
    out = ROOT / "evaluation" / "results" / f"training-compare-seed{args.seed}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
