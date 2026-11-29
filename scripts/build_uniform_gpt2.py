"""Build the human-authorized Variant A checkpoint: GPT-2 reinitialized in [-20, 20].

Usage (installed package):
    dynamic-gpt2-build-checkpoint

Usage (uninstalled checkout; `PYTHONPATH=src` makes the installed-style import
work without a sys.path bootstrap inside this file):
    PYTHONPATH=src python3 scripts/build_uniform_gpt2.py

This intentionally destroys the pretrained weights. See
spec/SPEC-weight-range-override.md for the signed-off deviation.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

from dynamic_gpt2.weight_range import (
    parameter_checksum,
    reinitialize_parameters_uniform,
)

ROOT = Path(__file__).resolve().parents[1]

MODEL_ID = "gpt2"
OUT_DIR = ROOT / "models" / "gpt2-uniform20"
SENTENCE = "The capital of France is Paris. The quick brown fox jumps over the lazy dog while the sun sets."
SEED = 0
LOW, HIGH = -20.0, 20.0


@torch.no_grad()
def mean_token_loss(model: GPT2LMHeadModel, input_ids: torch.Tensor) -> float:
    model.eval()
    return float(model(input_ids, labels=input_ids).loss.item())


def assert_in_range(model: GPT2LMHeadModel) -> None:
    for name, param in model.named_parameters():
        if not bool(torch.all(param >= LOW)) or not bool(torch.all(param <= HIGH)):
            raise AssertionError(f"parameter {name} escaped [{LOW}, {HIGH}]")


def main() -> None:
    torch.manual_seed(SEED)
    tokenizer = GPT2TokenizerFast.from_pretrained(MODEL_ID)
    model = GPT2LMHeadModel.from_pretrained(MODEL_ID).eval()
    input_ids = tokenizer(SENTENCE, return_tensors="pt").input_ids

    original_checksum = parameter_checksum(model)
    baseline_loss = mean_token_loss(model, input_ids)

    transform_meta = reinitialize_parameters_uniform(
        model, low=LOW, high=HIGH, seed=SEED
    )
    assert_in_range(model)
    transformed_loss = mean_token_loss(model, input_ids)
    transformed_checksum = parameter_checksum(model)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUT_DIR)
    tokenizer.save_pretrained(OUT_DIR)

    reloaded = GPT2LMHeadModel.from_pretrained(OUT_DIR).eval()
    assert_in_range(reloaded)
    assert parameter_checksum(reloaded) == transformed_checksum

    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_model": MODEL_ID,
        "source_checksum_sha256": original_checksum,
        "output_checksum_sha256": transformed_checksum,
        "baseline_loss": baseline_loss,
        "transformed_loss": transformed_loss,
        "evaluation_sentence": SENTENCE,
        "transform": transform_meta,
        "waived_clauses": [
            "original parameters unchanged and recoverable",
            "baseline language capability preserved",
            "parameter checksum invariant",
        ],
        "notes": [
            "Variant A reinitialization; original checkpoint remains available via from_pretrained('gpt2').",
            "Buffers (causal mask, position ids) were not modified.",
            "Only static parameters are bounded; effective weights after bias and operations are not bound by this transform.",
        ],
    }
    (OUT_DIR / "override-metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )

    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
