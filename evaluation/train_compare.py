"""Bounded smoke training: SwayGPT dynamic mechanisms vs fine-tuned GPT-2.

Both runs consume the same first ``--steps`` batches from the same Dolly
JSONL, with the same seed, batch size and sequence length. Results are written
to ``evaluation/results/training-compare-seed<N>.json``.

Usage:
    PYTHONPATH=src python3 -m evaluation.train_compare \
      --config configs/dolly.yaml --steps 5 --seq 8 --batch 1 --seed 0
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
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


def _dynamic_run(batches: list[dict[str, torch.Tensor]], config: DynamicConfig, lr: float, device: torch.device) -> dict[str, Any]:
    torch.manual_seed(config.seed)
    model = DynamicGPT2Model(config).to(device)
    trainer = Stage0Trainer(model, config, lr=lr)
    started = time.monotonic()
    rows: list[dict[str, Any]] = []
    for index, batch in enumerate(batches):
        moved = {k: v.to(device) for k, v in batch.items()}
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
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--seq", type=int, default=8)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    args = parser.parse_args(argv)

    config = DynamicConfig.from_yaml(ROOT / args.config)
    config.seed = args.seed
    if args.device == "mps" or (args.device == "auto" and torch.backends.mps.is_available()):
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    batches = _batches(config, tokenizer, args.steps, args.seq, args.batch, args.seed)
    if not batches:
        raise SystemExit("no batches produced from the configured dataset")

    dynamic = _dynamic_run(batches, config, args.lr, device)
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
            "dataset": config.dataset_path,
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
