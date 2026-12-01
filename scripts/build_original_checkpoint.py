"""Create a local checkpoint from the original pretrained GPT-2 weights.

This gives SwayGPT the same starting point as ordinary GPT-2. The earlier
`models/gpt2-uniform20/` checkpoint is left untouched.

Usage:
    python3 scripts/build_original_checkpoint.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from transformers import GPT2LMHeadModel, GPT2TokenizerFast

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dynamic_gpt2.weight_range import parameter_checksum  # noqa: E402

OUT = ROOT / "models" / "gpt2-original"
SOURCE = "gpt2"


def main() -> None:
    model = GPT2LMHeadModel.from_pretrained(SOURCE).eval()
    tokenizer = GPT2TokenizerFast.from_pretrained(SOURCE)
    checksum = parameter_checksum(model)
    OUT.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUT)
    tokenizer.save_pretrained(OUT)

    payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_model": SOURCE,
        "checkpoint_sha256": checksum,
        "note": "Original pretrained GPT-2 weights; no range override applied.",
    }
    (OUT / "checkpoint-metadata.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
