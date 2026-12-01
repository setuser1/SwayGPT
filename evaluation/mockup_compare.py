"""CPU-only training comparison for the tiny GPT-2 twin mock-up.

Both twins are built once from identical initial weights
(:func:`dynamic_gpt2.mockup.build_twin_models`), consume the same Dolly batches,
and train for the same number of steps with the same AdamW learning rate.
Each step logs the language-model loss for both models before its optimizer
update. Results are written to ``evaluation/results/mockup-seed<N>.json``.

This is a diagnostic, not a superiority claim: one seed pair, a handful of
steps and a 4-layer/128-hidden model say nothing about GPT-2-scale language
ability. A fair test still needs multiple seeds, matched token budgets and
identical optimizer schedules.

Usage:
    PYTHONPATH=src python3 -m evaluation.mockup_compare \
      --config configs/mockup.yaml --steps 2 --seq 8 --batch 1 --seed 0 --device cpu
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from transformers import GPT2TokenizerFast

from dynamic_gpt2.config import DynamicConfig
from dynamic_gpt2.data import load_dataset
from dynamic_gpt2.mockup import (
    assert_initial_weights_match,
    build_twin_models,
    detach_dynamic_state,
    training_pair,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LR = 1e-4
CLIP_GRAD_NORM = 1.0

FAIR_TEST_CAVEAT = (
    "Diagnostic only: identical initial weights, batches and AdamW lr isolate "
    "the dynamic mechanism at small scale, but one seed pair and a few steps "
    "do not support a superiority claim. A fair test needs multiple seeds, a "
    "matched token budget and the same optimizer schedule."
)


def _read_batches(
    config: DynamicConfig,
    tokenizer: Any,
    *,
    steps: int,
    seq: int,
    batch: int,
) -> list[dict[str, torch.Tensor]]:
    """Collect the first ``steps`` full batches of ``batch`` rows from Dolly.

    Sequences are truncated to ``seq`` tokens and right-padded within a batch.
    Rows with fewer than two tokens (nothing to predict) and short final
    batches are skipped so both twins always see the same shape.
    """
    data = load_dataset(
        config,
        tokenizer,
        batch_size=batch,
        max_length=seq,
        shuffle_train=True,
    )
    batches: list[dict[str, torch.Tensor]] = []
    for candidate in data.train:
        ids = candidate["input_ids"]
        if int(ids.shape[0]) != int(batch):
            continue
        mask = candidate["attention_mask"]
        if mask.sum(dim=1).min() < 2:
            continue
        batches.append(dict(candidate))
        if len(batches) == int(steps):
            break
    if len(batches) < int(steps):
        raise SystemExit(
            f"only {len(batches)} usable batch(es) available, need {steps}; "
            "use a smaller --steps/--batch or check the dataset"
        )
    return batches


def _load_tokenizer() -> GPT2TokenizerFast:
    try:
        return GPT2TokenizerFast.from_pretrained("gpt2", local_files_only=True)
    except Exception as exc:
        raise SystemExit(
            "the GPT-2 tokenizer is not available locally; cache it first with "
            "`python3 -c \"from transformers import GPT2TokenizerFast; "
            "GPT2TokenizerFast.from_pretrained('gpt2')\"`"
        ) from exc


def run_comparison(
    batches: list[dict[str, torch.Tensor]],
    config: DynamicConfig,
    *,
    lr: float,
    seed: int,
) -> dict[str, Any]:
    """Train both twins on identical batches and return their per-step losses."""
    dynamic_model, static_model, gpt2_config = build_twin_models(config, seed=seed)
    assert_initial_weights_match(dynamic_model, static_model)
    dynamic_model.train()
    static_model.train()
    dynamic_optimizer, static_optimizer = training_pair(
        dynamic_model, static_model, lr=lr
    )

    dynamic_rows: list[dict[str, Any]] = []
    static_rows: list[dict[str, Any]] = []
    started = time.monotonic()
    for index, batch in enumerate(batches):
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        labels = batch["labels"]

        # Cut BPTT at the step boundary without discarding retained values.
        detach_dynamic_state(dynamic_model)
        dynamic_loss = dynamic_model(
            input_ids, attention_mask=attention_mask, labels=labels
        ).loss
        dynamic_finite = bool(torch.isfinite(dynamic_loss))
        dynamic_optimizer.zero_grad(set_to_none=True)
        if dynamic_finite:
            dynamic_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in dynamic_model.parameters() if p.requires_grad],
                CLIP_GRAD_NORM,
            )
            dynamic_optimizer.step()
        dynamic_rows.append(
            {
                "step": index,
                "loss": float(dynamic_loss.detach()),
                "finite": dynamic_finite,
                "updated": dynamic_finite,
            }
        )

        static_loss = static_model(
            input_ids=input_ids, attention_mask=attention_mask, labels=labels
        ).loss
        static_finite = bool(torch.isfinite(static_loss))
        static_optimizer.zero_grad(set_to_none=True)
        if static_finite:
            static_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                static_model.parameters(), CLIP_GRAD_NORM
            )
            static_optimizer.step()
        static_rows.append(
            {
                "step": index,
                "loss": float(static_loss.detach()),
                "finite": static_finite,
                "updated": static_finite,
            }
        )

        print(
            f"step {index}: dynamic_loss={dynamic_rows[-1]['loss']:.6f} "
            f"static_loss={static_rows[-1]['loss']:.6f}",
            flush=True,
        )

    dynamic_trainable = sum(
        p.numel() for p in dynamic_model.parameters() if p.requires_grad
    )
    static_trainable = sum(
        p.numel() for p in static_model.parameters() if p.requires_grad
    )
    return {
        "initial_weights_match": True,
        "frozen_base_checksum_unchanged": (
            dynamic_model.parameter_checksum() == dynamic_model.baseline_checksum
        ),
        "gpt2_config": {
            "vocab_size": int(gpt2_config.vocab_size),
            "n_positions": int(gpt2_config.n_positions),
            "n_embd": int(gpt2_config.n_embd),
            "n_layer": int(gpt2_config.n_layer),
            "n_head": int(gpt2_config.n_head),
        },
        "parameter_counts": {
            "dynamic_trainable": int(dynamic_trainable),
            "static_trainable": int(static_trainable),
        },
        "dynamic": {
            "losses": [row["loss"] for row in dynamic_rows],
            "steps": dynamic_rows,
        },
        "static": {
            "losses": [row["loss"] for row in static_rows],
            "steps": static_rows,
        },
        "elapsed_sec": round(time.monotonic() - started, 2),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/mockup.yaml")
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--seq", type=int, default=8)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--device",
        choices=("cpu",),
        default="cpu",
        help="The mock-up is CPU-only by design (no MPS/GPU).",
    )
    args = parser.parse_args(argv)
    if args.steps <= 0:
        raise SystemExit("--steps must be positive")
    if args.seq <= 0:
        raise SystemExit("--seq must be positive")
    if args.batch <= 0:
        raise SystemExit("--batch must be positive")

    config = DynamicConfig.from_yaml(ROOT / args.config)
    config.seed = int(args.seed)
    tokenizer = _load_tokenizer()
    batches = _read_batches(
        config, tokenizer, steps=args.steps, seq=args.seq, batch=args.batch
    )

    result = run_comparison(
        batches, config, lr=args.lr, seed=args.seed
    )
    payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "config": config.to_dict(),
        "settings": {
            "steps": args.steps,
            "seq": args.seq,
            "batch": args.batch,
            "lr": args.lr,
            "seed": args.seed,
            "device": args.device,
            "dataset": config.dataset_path,
            "clip_grad_norm": CLIP_GRAD_NORM,
        },
        **result,
        "fair_test_caveat": FAIR_TEST_CAVEAT,
    }
    out = ROOT / "evaluation" / "results" / f"mockup-seed{args.seed}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
