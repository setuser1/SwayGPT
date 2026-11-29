"""Out-of-band smoke: 128 real-checkpoint token steps (NOT part of pytest).

Loads ``models/gpt2-uniform20``, processes one token at a time under
``torch.no_grad()`` with the dynamic KV cache, and checks that logits and
generated IDs stay finite and the frozen checksum does not change. A wall-clock
budget bounds the run; if it is exhausted early the JSON summary reports the
exact completed step count with ``status: "incomplete_time_budget"`` -- never a
fabricated completion.

Usage (installed package, short foreground run)::

    dynamic-gpt2-smoke --max-steps 128 --time-budget 560 --device cpu

Usage (uninstalled checkout; no in-file sys.path bootstrap is needed)::

    PYTHONPATH=src python3 -m evaluation.smoke_full_generation \\
        --max-steps 128 --time-budget 560 --device cpu

Long background run that can close the 37/128-step waiver::

    # Run with NO short command timeout: at the observed ~15 s/step pace
    # 128 steps need roughly 30-35 min, so a 3600 s budget leaves margin.
    # From an uninstalled checkout, prefix with PYTHONPATH=src.
    nohup python3 -m evaluation.smoke_full_generation \\
        --max-steps 128 --time-budget 3600 --device cpu \\
        > evaluation/results/smoke-128.log 2>&1 &

``--time-budget 3600`` is accepted directly (and by the installed
``dynamic-gpt2-smoke`` CLI); it is a per-run budget, not a timeout flag. Do not
wrap the background command in a 600 s controller timeout or any other short
timeout -- just launch it, then inspect the log. One JSON line per step is
printed with ``flush=True`` (fields ``step``, ``max_steps``, ``elapsed_sec``,
``time_budget_sec``, ``remaining_sec``, ``fraction``) so progress is visible
while the job runs. The final JSON summary reports ``status: "complete"`` only
when all 128 steps finish; that completed summary is what closes the waiver.
"""

from __future__ import annotations

import argparse
import json
import time

import torch

from dynamic_gpt2.config import DynamicConfig
from dynamic_gpt2.model import DynamicGPT2Model


def _progress(
    step: int,
    max_steps: int,
    elapsed: float,
    budget: float,
    **extra: object,
) -> dict[str, object]:
    """Build one JSON-serializable progress record with time-budget context."""
    record: dict[str, object] = {
        "step": step,
        "max_steps": max_steps,
        "elapsed_sec": round(elapsed, 1),
        "time_budget_sec": budget,
        "remaining_sec": round(max(0.0, budget - elapsed), 1),
        "fraction": round(step / max_steps, 4) if max_steps > 0 else 0.0,
    }
    record.update(extra)
    return record


@torch.no_grad()
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-steps", type=int, default=128)
    parser.add_argument(
        "--time-budget",
        type=float,
        default=560.0,
        help=(
            "wall-clock seconds for this run (default 560 for short foreground "
            "smokes; use 3600 for the background run that can close the "
            "37/128-step waiver; no short command timeout should wrap it)"
        ),
    )
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    args = parser.parse_args()
    if args.time_budget <= 0:
        parser.error("--time-budget must be positive")
    if args.max_steps <= 0:
        parser.error("--max-steps must be positive")

    started = time.time()
    print(
        json.dumps(
            {
                "phase": "start",
                "checkpoint": "models/gpt2-uniform20",
                "max_steps": args.max_steps,
                "time_budget_sec": args.time_budget,
                "device": args.device,
                "long_run": args.time_budget >= 3600,
                "note": (
                    "waiver-closing background run; launch without a short timeout"
                    if args.time_budget >= 3600
                    else "short smoke; a 3600 s background run can close the waiver"
                ),
            }
        ),
        flush=True,
    )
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
            _progress(
                steps,
                args.max_steps,
                time.time() - started,
                args.time_budget,
                phase="prefill",
                finite=all_finite,
                max_abs_logit=max_abs_logit,
            )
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
                _progress(
                    steps,
                    args.max_steps,
                    time.time() - started,
                    args.time_budget,
                    phase="decode",
                    finite=finite,
                    max_abs_logit=max_abs_logit,
                    generated_ids=len(generated),
                )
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
        "time_budget_sec": args.time_budget,
        "waiver_note": (
            (
                "closed: 128/128 steps completed"
                if args.max_steps == 128
                else f"complete at {steps}/{args.max_steps} steps, but the waiver requires 128"
            )
            if complete
            else (
                f"not closed: {steps}/{args.max_steps} steps; rerun with "
                "--time-budget 3600 and no short timeout"
            )
        ),
    }
    print(json.dumps(summary), flush=True)
    assert all_finite, "non-finite logits or IDs encountered"
    assert checksum_after == checksum_before, "frozen checksum changed"
    return 0 if complete else 2


if __name__ == "__main__":
    raise SystemExit(main())
