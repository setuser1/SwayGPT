# DynamTransform

Experimental dynamic-neuron architecture on GPT-2 — **V1 implemented**.

**Status:** V1 is implemented and covered by a unit suite
(`python3 -m pytest -q`). The mathematical
spec (`spec/SPEC-dynamic-gpt2.md`) is still the source of truth, and its §19
open questions remain open: the calls made to execute V1 are recorded as
*our provisional decisions* in `spec/decisions.md`, not as human approvals.
The human-authorized weight-range override is recorded in
`spec/SPEC-weight-range-override.md`; it waives the original-parameter
checksum and baseline-capability clauses of the base spec.

## What V1 does

- `W_def` is the frozen `models/gpt2-uniform20/` checkpoint: all 124,439,808
  parameters reinitialized from `Uniform(-20, 20)` with seed 0. Baseline
  language capability is **intentionally destroyed**; this is the approved
  Variant A override, not a regression.
- A per-module **collective input layer** samples weight-conditioned offsets
  `a ∈ [-1,1]`, sums them into one token-local global bias `G` (no prompt-wide
  accumulation), and multiplies it by a shared learned direction `d ∈ {±1}`.
- Every affine scalar parameter is a dynamic neuron: the working tensor resets
  to `W_def`, reconstructs the retained bias-free shift with a clamped drift
  `Δ`, applies the current bias, executes **exactly two distinct operations**
  from {add, sub, mul, inv, sqrt} in a freshly randomized order, and retains
  the resulting effective weight. Inverse/sqrt use documented numerical
  safeguards; masked rows do not write state.
- State is Markov per batch sequence (previous token only), not a per-position
  history. Tied `wte`/LM-head storage shares **one** dynamic state; buffers
  (causal mask, position ids) are never neurons.
- `DynamicGPT2Model` wraps the checkpoint with standard forward/loss/logits,
  causal masking and KV-cache decode; `Stage0Trainer` trains only the new
  mechanisms (LM loss plus entropy/stability/drift terms). Knowledge
  distillation from the original `gpt2` is available but **off by default**.
- Deviations from the base spec, including the override and the provisional
  answers to §19, are recorded in `spec/decisions.md` and
  `spec/SPEC-weight-range-override.md`.

## Prerequisites

- Python ≥ 3.11 (developed and validated on 3.14), PyTorch ≥ 2.13,
  `transformers` ≥ 5.24, PyYAML ≥ 6 — all declared in `pyproject.toml`.
- One-time **checkpoint bootstrap**: `models/gpt2-uniform20/` is generated,
  not source-controlled. Run the builder once with network access to Hugging
  Face (`gpt2`) before using the full-checkpoint model or smoke test. It
  records original/transformed checksums and measured loss in
  `models/gpt2-uniform20/override-metadata.json`.
- MPS is optional; the smoke CLI defaults to CPU.

## Quickstart

```bash
python3 -m pip install -e ".[dev]"           # installs torch, transformers, pytest if needed
dynamic-gpt2-build-checkpoint               # one-time checkpoint bootstrap (network)
python3 -m pytest -q                         # unit suite
dynamic-gpt2-ablate --tiny --steps 2 --seed 0    # fast §10 matrix smoke
dynamic-gpt2-smoke --max-steps 128 --time-budget 560 --device cpu
```

The last command is an **out-of-band** long-running smoke, not part of pytest:
it loads the real checkpoint, decodes one token at a time and checks finiteness
plus the frozen checksum. A previous run completed 37/128 steps inside its
time budget (all finite, checksum unchanged); the 128-step completion remains
a documented waiver.

## CLI examples

Console scripts are installed by `pip install -e .`:

```bash
dynamic-gpt2-ablate --tiny --steps 2 --seed 0 --out evaluation/results
dynamic-gpt2-ablate --steps 2 --seed 0 --batch 2 --seq 4 --lr 1e-3
dynamic-gpt2-smoke --max-steps 128 --time-budget 560 --device mps
dynamic-gpt2-build-checkpoint
```

From an uninstalled checkout, the same entry points run as modules. The
`PYTHONPATH=src` prefix is needed **only** because the package is not installed
(pytest sets `pythonpath = ["src"]` itself); no in-file `sys.path` bootstrap
is used:

```bash
PYTHONPATH=src python3 -m evaluation.ablate --tiny --steps 2 --seed 0
PYTHONPATH=src python3 -m evaluation.smoke_full_generation --max-steps 128
PYTHONPATH=src python3 scripts/build_uniform_gpt2.py
```

Ablation JSON is written to `evaluation/results/ablation-seed<N>.json`
(generated results and `*.log` files are git-ignored).

## Repository map

- `spec/` — base spec, weight-range override delta, decisions, ideas.
- `configs/v1.yaml` — defaults mirroring `DynamicConfig`.
- `src/dynamic_gpt2/` — sampler, collective layer, operations, state, wrappers,
  model, trainer, weight-range helper.
- `tests/unit/` — mechanism unit tests (`python3 -m pytest -q`).
- `scripts/build_uniform_gpt2.py` — one-time checkpoint builder.
- `evaluation/ablate.py`, `evaluation/smoke_full_generation.py` — CLIs above.
- `docs/superpowers/plans/2026-11-29-dynamic-gpt2.md` — execution plan
  (Tasks 0–10 complete).

  *This Repository Contains AI Generated Code
