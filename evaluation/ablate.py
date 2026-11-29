"""§10 ablation matrix runner for the Stage 0 training harness (Task 10).

Every non-baseline condition differs from ``both`` in **exactly one** mechanism
field: collective layer, adaptive neurons, direction policy, retention,
reverse-bias handling, or operation order.  Conditions are applied to freshly
built models so patches never stack, and each condition is trained with the
same seed, data and schedule.  A JSON record (seed + full config + per-step
§8 counters + checksum proof) is written to ``evaluation/results/``.  Each
condition also records mean per-step ``latency_ms`` and ``peak_memory_mib`` so
the visualizer can chart resource cost alongside quality.

Usage (installed package)::

    dynamic-gpt2-ablate --tiny --steps 2 --seed 0
    dynamic-gpt2-ablate --steps 2 --seed 0 --out evaluation/results

Usage (uninstalled checkout; no in-file sys.path bootstrap is needed)::

    PYTHONPATH=src python3 -m evaluation.ablate --tiny --steps 2 --seed 0
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import torch
from transformers import GPT2Config

from dynamic_gpt2.config import DynamicConfig
from dynamic_gpt2.model import DynamicGPT2Model
from dynamic_gpt2.training import (
    DEFAULT_ETA,
    DEFAULT_KAPPA,
    DEFAULT_LR,
    DEFAULT_MAX_GRAD_NORM,
    Stage0Trainer,
    set_seed,
)

REPO = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = REPO / "evaluation" / "results"


@dataclass(frozen=True)
class AblationCondition:
    """One row of the §10 matrix; only one field differs from the baseline."""

    name: str
    collective: bool = True
    adaptive: bool = True
    direction: str = "hybrid"
    retention: bool = True
    reverse_bias: bool = True
    order: str = "random"


def build_conditions() -> tuple[AblationCondition, ...]:
    """Return the baseline plus one single-mechanism change per remaining axis.

    ``both`` is the full model: hybrid (learned) direction, retention on,
    reverse bias on, randomized operation order.  Its aliases in the spec --
    "hybrid direction", "retention on", "reverse-bias on" and "random order" --
    are the baseline settings, not separate rows.
    """
    return (
        AblationCondition("both"),
        AblationCondition("collective_only", adaptive=False),
        AblationCondition("adaptive_only", collective=False),
        AblationCondition("random_direction", direction="random"),
        AblationCondition("retention_off", retention=False),
        AblationCondition("reverse_bias_off", reverse_bias=False),
        AblationCondition("fixed_order", order="fixed"),
    )


def _identity_transform(e, pair, order, c, x=None):
    """Adaptive-off replacement: two operations become the identity.

    ``x`` is the current-token feature tensor passed by the dynamic wrapper to
    operation transforms; it is unused here but must be accepted so the patch
    stays call-compatible with the real ``apply(e, pair, order, c, x=...)``.
    """
    return e.to(dtype=torch.float32)


def _zero_collective(width: int) -> Callable:
    """Collective-off replacement returning zero offsets/bias/direction."""

    def forward(x: torch.Tensor, mask: torch.Tensor | None = None):
        batch = int(x.shape[0])
        ones = x.new_zeros((batch, 1))
        return ones, ones, ones, x.new_zeros((batch, int(width)))

    return forward


def _no_reverse_transition(manager: Any) -> Callable:
    """Reverse-bias-off replacement: pass a zero ``B_prev`` to §2.7."""
    original = manager.transition

    def transition(default, S, B_prev, B_now, transform_fn, pair, order, c, mask=None):
        return original(
            default,
            S,
            torch.zeros_like(B_prev),
            B_now,
            transform_fn,
            pair,
            order,
            c,
            mask=mask,
        )

    return transition


def _fixed_order(selector: Any) -> Callable:
    """Order-off replacement: always use ``(0, 1)`` for every neuron."""
    order = torch.tensor([[0.0, 1.0]], dtype=torch.float32, device=selector.logits.device)

    def forward(batch: int) -> torch.Tensor:
        return order.expand(int(batch), int(selector.numel), 2)

    return forward


def apply_ablation(model: DynamicGPT2Model, condition: AblationCondition) -> DynamicGPT2Model:
    """Patch ``model`` in place so exactly one mechanism is disabled/changed.

    Patches are local to this model instance; callers build a fresh model per
    condition.  All original checkpoint parameters remain frozen.
    """
    for wrapper in model.wrapped_modules:
        if not condition.collective:
            wrapper.collective.forward = _zero_collective(wrapper.collective.input_width)
        if condition.direction == "random":
            # Stage A (spec §7): q == 0 gives p = 0.5, an exact fair coin.
            readout = wrapper.collective.direction_selector.q
            with torch.no_grad():
                readout.zero_()
            readout.requires_grad_(False)
        if not condition.adaptive:
            for transformer in wrapper.transformers.values():
                transformer.apply = _identity_transform
        for manager in wrapper.state_managers.values():
            # Retention is its own axis: only retention_off changes rho.  The
            # identity transform disables adaptive neurons without touching it.
            if not condition.retention:
                manager.rho = 0.0
            if not condition.reverse_bias:
                manager.transition = _no_reverse_transition(manager)
        if condition.order == "fixed":
            for selector in wrapper.order_selectors.values():
                selector.forward = _fixed_order(selector)
    return model


def make_tiny_gpt2_config(vocab: int = 64, seq: int = 8) -> GPT2Config:
    """Tiny GPT-2 topology for fast, deterministic matrix smoke runs."""
    return GPT2Config(
        vocab_size=int(vocab),
        n_positions=max(int(seq), 8),
        n_ctx=max(int(seq), 8),
        n_embd=16,
        n_layer=1,
        n_head=2,
        bos_token_id=1,
        eos_token_id=1,
        pad_token_id=0,
        tie_word_embeddings=True,
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        attn_pdrop=0.0,
        activation_function="gelu_new",
    )


def _make_batch(vocab: int, batch: int, seq: int, seed: int) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(int(seed))
    ids = torch.randint(1, int(vocab), (int(batch), int(seq)), generator=generator)
    return {
        "input_ids": ids,
        "labels": ids.clone(),
        "attention_mask": torch.ones(int(batch), int(seq), dtype=torch.long),
    }


def _peak_memory_mib() -> float:
    """Peak memory in MiB for the current process/device.

    CUDA reports the allocated-memory high-water mark for this device (reset
    per condition by the caller).  On CPU, POSIX ``ru_maxrss`` is the process
    lifetime high-water mark in KiB on Linux and bytes on macOS, converted to
    MiB; it is cumulative across conditions and labelled as such.  Timing and
    memory reads never touch the torch RNG stream used by training.
    """
    if torch.cuda.is_available():  # pragma: no cover - CPU test environment
        return float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
    try:
        import resource
    except ImportError as exc:  # pragma: no cover - non-POSIX
        raise RuntimeError(
            "Peak-memory recording needs CUDA or the POSIX 'resource' module; "
            "pass record_resources=False to skip resource fields."
        ) from exc
    high_water = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    divisor = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0
    return high_water / divisor


def run_ablation_matrix(
    model_factory: Callable[[], DynamicGPT2Model],
    config: DynamicConfig,
    *,
    steps: int = 1,
    batch: int = 2,
    seq: int = 4,
    vocab: int = 64,
    conditions: Sequence[AblationCondition] | None = None,
    results_dir: str | Path = DEFAULT_RESULTS,
    trainer_kwargs: dict[str, Any] | None = None,
    record_resources: bool = True,
) -> tuple[dict[str, Any], Path]:
    """Train every condition at matched compute and write a JSON record.

    Returns ``(summary, path)``.  The summary is also the JSON payload; it
    includes the run seed, the full ``config.to_dict()``, trainer settings and
    per-condition step logs (loss components, §8 counters, checksum proof).

    When ``record_resources`` is true (the default), each condition's
    ``summary`` additionally carries ``latency_ms`` (mean wall-clock time per
    step) and ``peak_memory_mib`` (CUDA peak allocation, or the process RSS
    high-water mark on CPU).  Measurement reads clocks and resource counters
    only, so every pre-existing field remains deterministic; passing ``False``
    reproduces the original schema exactly.
    """
    rows = tuple(build_conditions() if conditions is None else conditions)
    options = dict(trainer_kwargs or {})
    directory = Path(results_dir)
    directory.mkdir(parents=True, exist_ok=True)

    entries: list[dict[str, Any]] = []
    for row in rows:
        set_seed(config.seed)
        model = model_factory()
        checksum_before = model.parameter_checksum()
        apply_ablation(model, row)
        trainer = Stage0Trainer(model, config, **options)
        if record_resources and torch.cuda.is_available():  # pragma: no cover - CPU host
            torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        step_logs = []
        for index in range(int(steps)):
            result = trainer.step(_make_batch(vocab, batch, seq, config.seed + index))
            step_logs.append(result.to_dict())
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        resources: dict[str, Any] = {}
        if record_resources:
            resources = {
                "latency_ms": round(elapsed_ms / max(int(steps), 1), 6),
                "peak_memory_mib": round(_peak_memory_mib(), 6),
            }
        checksum_after = model.parameter_checksum()
        entries.append(
            {
                "name": row.name,
                "flags": asdict(row),
                "checksum_before": checksum_before,
                "checksum_after": checksum_after,
                "checksum_unchanged": checksum_before == checksum_after,
                "steps": step_logs,
                "summary": {
                    "final_loss": step_logs[-1]["loss"] if step_logs else None,
                    "all_finite": all(log["finite"] for log in step_logs),
                    "nan_count": sum(log["metrics"]["nan_count"] for log in step_logs),
                    "counters": {
                        key: list(value) if isinstance(value, list) else value
                        for key, value in trainer.counters.items()
                    },
                    **resources,
                },
            }
        )

    summary: dict[str, Any] = {
        "seed": config.seed,
        "config": config.to_dict(),
        "trainer": {
            "lr": options.get("lr", DEFAULT_LR),
            "kappa": options.get("kappa", DEFAULT_KAPPA),
            "eta": options.get("eta", DEFAULT_ETA),
            "max_grad_norm": options.get("max_grad_norm", DEFAULT_MAX_GRAD_NORM),
        },
        "steps": int(steps),
        "batch_size": int(batch),
        "seq_len": int(seq),
        "vocab_size": int(vocab),
        "conditions": entries,
    }
    path = directory / f"ablation-seed{config.seed}.json"
    path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary, path


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point; ``--tiny`` selects the fast synthetic topology."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiny", action="store_true", help="use a tiny GPT-2 topology")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--seq", type=int, default=4)
    parser.add_argument("--vocab", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None, help="results directory")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--kappa", type=float, default=1e-4)
    parser.add_argument("--eta", type=float, default=1e-4)
    args = parser.parse_args(argv)

    config = DynamicConfig(seed=args.seed)
    vocab = args.vocab
    if vocab is None:
        if args.tiny:
            vocab = 64
        else:
            vocab = int(DynamicGPT2Model(config).hf_config.vocab_size)
    if args.tiny:
        factory: Callable[[], DynamicGPT2Model] = lambda: DynamicGPT2Model(
            config, checkpoint=None, gpt2_config=make_tiny_gpt2_config(vocab, args.seq)
        )
    else:
        factory = lambda: DynamicGPT2Model(config)

    summary, path = run_ablation_matrix(
        factory,
        config,
        steps=args.steps,
        batch=args.batch,
        seq=args.seq,
        vocab=vocab,
        results_dir=Path(args.out) if args.out else DEFAULT_RESULTS,
        trainer_kwargs={"lr": args.lr, "kappa": args.kappa, "eta": args.eta},
    )
    print(
        json.dumps(
            {
                "path": str(path),
                "conditions": [entry["name"] for entry in summary["conditions"]],
                "all_finite": all(
                    entry["summary"]["all_finite"] for entry in summary["conditions"]
                ),
                "all_checksums_unchanged": all(
                    entry["checksum_unchanged"] for entry in summary["conditions"]
                ),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
