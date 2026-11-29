# SwayGPT

**An experimental adaptive-weight transformer built on GPT-2.**

> **What about also adding shifts in thought like humans? Because weights are fixed or shifted values, they don't move unless in training.**

That was the original question behind SwayGPT. Ordinary model weights sit still at inference; only training moves them. SwayGPT (formally, an Adaptive-Weight Transformer / AWT) is an attempt to give a transformer a *shift* during computation instead: stored parameters stay fixed, while effective weights are rebuilt per token from a frozen default, moved by a token-local global bias, transformed by two randomly ordered operations, and retained as a private dynamic state for the next token. A separate, still-proposed pathway would add whole-prompt "sentiment" by shifting bias terms rather than weights.

This is a research artifact, not a claim of human-like thought or a better model. No superiority over ordinary GPT-2 or other local models has been demonstrated. The ablation matrix in `spec/SPEC-dynamic-gpt2.md` §10 is what would decide whether these shifts buy anything.

**Repository:** https://github.com/setuser1/SwayGPT

---

## Why the name

The name describes the mechanism: GPT-2's parameters stay in place, but the weights actually used during computation **sway** with each incoming token. The proposed sentiment pathway sways bias terms at the whole-prompt level. "Homeostatic Dynamic Transformer" was considered and rejected because that term already names a different architecture — a low-dimensional controller that routes computation rather than performing it.

---

## Status

V1 is implemented and covered by the unit suite (`python3 -m pytest` → 166 passed). The mathematical spec (`spec/SPEC-dynamic-gpt2.md`) remains the source of truth, and its §19 open questions are still open. Decisions made to execute V1 are recorded as *our provisional decisions* in `spec/decisions.md`, not as human approvals.

The human-authorized weight-range override in `spec/SPEC-weight-range-override.md` intentionally waives two base-spec clauses: original-parameter preservation and baseline language capability. The foundation checkpoint `models/gpt2-uniform20/` is GPT-2 reinitialized from `Uniform(-20, 20)` with seed 0 — training from it is **not** fine-tuning the original pretrained GPT-2. Original `gpt2` weights remain available from Hugging Face if genuine fine-tuning is pursued later.

---

## What V1 does

- `W_def` is the frozen `models/gpt2-uniform20/` checkpoint: all 124,439,808 parameters in `[-20, 20]`. Baseline language capability is intentionally destroyed by the approved Variant A override.
- A per-module **collective input layer** samples weight-conditioned offsets `a ∈ [-1,1]`, sums them into one token-local global bias `G` (no prompt-wide accumulation), and multiplies it by a shared learned direction `d ∈ {±1}`.
- Every affine scalar parameter is a dynamic neuron: the working tensor resets to `W_def`, reconstructs the retained bias-free shift with a clamped drift `Δ`, applies the current bias, executes **exactly two distinct operations** from {add, sub, mul, inv, sqrt} in a freshly randomized order, and retains the resulting effective weight. Inverse/sqrt use documented numerical safeguards; masked rows do not write state.
- Operation parameters are input-derived where specified (`c = tanh(x_j)·s_j` for add/sub; softplus-bounded mul), and straight-through Gumbel-Softmax keeps pair/order/direction decisions trainable.
- State is Markov per batch sequence (previous token only), not a per-position history. Tied `wte`/LM-head storage shares **one** dynamic state; buffers (causal mask, position ids) are never neurons.
- `DynamicGPT2Model` wraps the checkpoint with standard forward/loss/logits, causal masking and KV-cache decode; `Stage0Trainer` trains only the new mechanisms (LM loss plus entropy/stability/drift terms). Knowledge distillation from the original `gpt2` is available but **off by default**.
- Deviations and provisional calls are recorded in `spec/decisions.md` and `spec/SPEC-weight-range-override.md`.

---

## Prerequisites

- Python ≥ 3.11 (developed and validated on 3.14), PyTorch ≥ 2.13, `transformers` ≥ 5.24, PyYAML ≥ 6 — declared in `pyproject.toml`.
- One-time **checkpoint bootstrap**: `models/gpt2-uniform20/` is generated, not source-controlled. Run the builder once with network access to Hugging Face (`gpt2`) before using the full-checkpoint model or smoke test. It records original/transformed checksums and measured loss in `models/gpt2-uniform20/override-metadata.json`.
- MPS is optional; the smoke CLI defaults to CPU.

## Quickstart

```bash
python3 -m pip install -e ".[dev]"
dynamic-gpt2-build-checkpoint                 # one-time checkpoint bootstrap (network)
python3 -m pytest                             # 166 unit tests
dynamic-gpt2-ablate --tiny --steps 2 --seed 0 # fast §10 matrix smoke
dynamic-gpt2-smoke --max-steps 128 --time-budget 560 --device cpu
```

The last command is an **out-of-band** long-running smoke, not part of pytest. It loads the real checkpoint, decodes one token at a time and checks finiteness plus the frozen checksum. A previous run completed 37/128 steps inside its time budget (all finite, checksum unchanged); the 128-step completion remains a documented waiver.

## CLI examples

Console scripts are installed by `pip install -e .`:

```bash
dynamic-gpt2-ablate --tiny --steps 2 --seed 0 --out evaluation/results
dynamic-gpt2-ablate --steps 2 --seed 0 --batch 2 --seq 4 --lr 1e-3
dynamic-gpt2-smoke --max-steps 128 --time-budget 560 --device mps
dynamic-gpt2-build-checkpoint
```

From an uninstalled checkout, the same entry points run as modules. The `PYTHONPATH=src` prefix is needed **only** because the package is not installed (pytest sets `pythonpath = ["src"]` itself):

```bash
PYTHONPATH=src python3 -m evaluation.ablate --tiny --steps 2 --seed 0
PYTHONPATH=src python3 -m evaluation.smoke_full_generation --max-steps 128
PYTHONPATH=src python3 scripts/build_uniform_gpt2.py
```

Ablation JSON is written to `evaluation/results/ablation-seed<N>.json` (generated results and `*.log` files are git-ignored).

---

## Repository map

- `spec/` — base spec, weight-range override delta, decisions, ideas, proposed sentiment delta.
- `configs/v1.yaml` — defaults mirroring `DynamicConfig`.
- `src/dynamic_gpt2/` — sampler, collective layer, operations, state, wrappers, model, trainer, weight-range helper.
- `tests/unit/` — mechanism unit tests.
- `scripts/build_uniform_gpt2.py` — one-time checkpoint builder.
- `evaluation/ablate.py`, `evaluation/smoke_full_generation.py` — ablation and smoke CLIs.
- `docs/superpowers/plans/2026-11-29-dynamic-gpt2.md` — execution plan (Tasks 0–10 complete).

## What is not done yet

- A trained model. All 39 dynamic mechanisms are implemented but no Kaggle/other training data has been applied.
- A comparison visualizer against original GPT-2 and locally installed models.
- The additive sentiment pathway: its shape is chosen in `spec/ideas.md`, but "sentiment" still needs an operational definition, training signal, and evaluation criterion.
- Full §10 ablation results and the 128-step real-checkpoint generation run.

---

*This repository contains AI-generated experimental code.*
