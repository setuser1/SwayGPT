"""Out-of-band smoke: 128 real-checkpoint token steps (NOT part of pytest).

Loads ``models/gpt2-uniform20``, processes one token at a time under
``torch.no_grad()`` with the dynamic KV cache, and checks that logits and
generated IDs stay finite and the frozen checksum does not change. A wall-clock
budget keeps the run inside the controller's 600 s command window; if it is
exhausted early the JSON summary reports the exact completed step count with
``status: "incomplete_time_budget"`` -- never a fabricated completion.

Usage::

    python3 experiments/smoke_full_generation.py \
        --max-steps 128 --time-budget 560 --device cpu
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

# Run directly from a checkout: pytest supplies pythonpath, this script does not.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dynamic_gpt2.config import DynamicConfig
from dynamic_gpt2.model import DynamicGPT2Model


@torch.no_grad()
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-steps", type=int, default=128)
    parser.add_argument("--time-budget", type=float, default=560.0)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    args = parser.parse_args()

    started = time.time()
    torch.manual_seed(0)
    model = DynamicGPT2Model(DynamicConfig(seed=0))
    if args.device == "mps":
        model.to("mps")
    checksum_before = model.parameter_checksum()
    vocab_size = int(model.hf_config.vocab_size)

    # One prompt token means prefill + 127 decode steps = 128 token steps.
    prompt = torch.tensor([[50256]], device=args.device)
    out = model(prompt, use_cache=True)
    steps = 1
    generated: list[torch.Tensor] = []
    all_finite = bool(torch.isfinite(out.logits).all())
    max_abs_logit = float(out.logits.abs().max())
    print(
        json.dumps(
            {
                "step": steps,
                "phase": "prefill",
                "finite": all_finite,
                "max_abs_logit": max_abs_logit,
            }
        ),
        flush=True,
    )

    while steps < args.max_steps and time.time() - started < args.time_budget:
        logits = out.logits[:, -1]
        finite = bool(torch.isfinite(logits).all())
        next_id = logits.argmax(dim=-1, keepdim=True)
        id_finite = bool(torch.isfinite(next_id).all()) and bool(
            ((next_id >= 0) & (next_id < vocab_size)).all()
        )
        all_finite = all_finite and finite and id_finite
        generated.append(next_id)
        out = model(
            next_id, past_key_values=out.past_key_values, use_cache=True
        )
        steps += 1
        step_logits = out.logits[:, -1]
        finite = bool(torch.isfinite(step_logits).all())
        all_finite = all_finite and finite
        max_abs_logit = max(max_abs_logit, float(step_logits.abs().max()))
        print(
            json.dumps(
                {
                    "step": steps,
                    "phase": "decode",
                    "finite": finite,
                    "max_abs_logit": max_abs_logit,
                    "generated_ids": len(generated),
                }
            ),
            flush=True,
        )

    checksum_after = model.parameter_checksum()
    complete = steps >= args.max_steps
    summary = {
        "checkpoint": "models/gpt2-uniform20",
        "status": "complete" if complete else "incomplete_time_budget",
        "requested_steps": args.max_steps,
        "token_steps": steps,
        "generated_ids": len(generated),
        "all_finite": all_finite,
        "checksum_unchanged": checksum_after == checksum_before,
        "max_abs_logit": max_abs_logit,
        "elapsed_sec": round(time.time() - started, 1),
        "device": args.device,
    }
    print(json.dumps(summary), flush=True)
    assert all_finite, "non-finite logits or IDs encountered"
    assert checksum_after == checksum_before, "frozen checksum changed"
    return 0 if complete else 2


if __name__ == "__main__":
    raise SystemExit(main())
