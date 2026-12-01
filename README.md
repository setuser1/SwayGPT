# SwayGPT

**An experimental adaptive-weight transformer built on GPT-2.**

> **What about also adding shifts in thought like humans? Because weights are fixed or shifted values, they don't move unless in training.**

That was the original question behind SwayGPT. Ordinary model weights sit still at inference; only training moves them. SwayGPT (formally, an Adaptive-Weight Transformer / AWT) is an attempt to give a transformer a *shift* during computation instead: stored parameters stay fixed, while effective weights are rebuilt per token from a frozen default, moved by a token-local global bias, transformed by two randomly ordered operations, and retained as a private dynamic state for the next token. A separate, still-proposed pathway would add whole-prompt "sentiment" by shifting bias terms rather than weights.

This is a research artifact, not a claim of human-like thought or a better model. No superiority over ordinary GPT-2 or other local models has been demonstrated. The ablation matrix in `spec/SPEC-dynamic-gpt2.md` §10 is what would decide whether these shifts buy anything.

**Repository:** https://github.com/setuser1/SwayGPT

---

## Why the name

The name describes the mechanism: GPT-2's parameters stay in place, but the weights actually used during computation **sway** with each incoming token. The proposed sentiment pathway sways bias terms at the whole-prompt level. "Homeostatic Dynamic Transformer" was considered and rejected because that term already names a different architecture — a low-dimensional controller that routes computation rather than performing it.

In this project we call the per-token dynamic weight-shift neuron **Reasoning**, and the whole-prompt valence that shifts bias terms **Prompt Sentiment**. Those are local terms, not claims of human-like reasoning or emotion; see `GLOSSARY.md`.

---

## Status

V1 is implemented and covered by the unit suite (`python3 -m pytest` → 166 passed). The V2 modules described below are implemented in code but **not yet verified**: no tests were written or run for them in this implementation phase, and verification is a separate phase. The mathematical spec (`spec/SPEC-dynamic-gpt2.md`) remains the source of truth, and its §19 open questions are still open. Decisions made to execute V1 and V2 are recorded as *our provisional decisions* in `spec/decisions.md`, not as human approvals.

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

## V2 (implemented in code, pending verification)

These additions are off by default where they could change V1 behavior; no
superiority, training, or comparison result is claimed yet.

- **Additive sentiment** (`src/dynamic_gpt2/sentiment.py`, config-gated by `enable_sentiment`): a whole-tokenization bias statistic feeds a learned valence that shifts **bias terms only**, behind a zero-initialized gate. The human decided that "sentiment" means *both* this valence signal and a labeled sentiment-classification head; the unchosen shape/hyperparameters are *our calls* in `spec/decisions.md`. The head contributes a weighted auxiliary cross-entropy term in `Stage0Trainer` when labels are present.
- **Local training data** (`src/dynamic_gpt2/data.py`): `load_dataset` reads JSONL/CSV text and label fields with seeded train/validation splits; `Stage0Trainer` also has a Stage 1 selective-unfreeze helper (`enable_stage1`, off by default). No Kaggle or other corpus has been trained on yet.
- **Comparator** (`evaluation/transformer_squared.py`): a Transformer²-style selector over pre-learned task adjustments, used only as a comparison point against SwayGPT's on-the-fly modulation.
- **Visualizer generator** (`evaluation/visualize.py`): builds a standalone `.canvas.tsx` with embedded ablation/result data (no network), with titles, units, legends, and source captions; it refuses to emit an empty chart when no results exist. No final comparison canvas exists until real data does.
- **Long smoke** (`dynamic-gpt2-smoke --time-budget 3600`): the existing 128-step real-checkpoint smoke accepts a 3600 s budget for a background run intended to close the 37/128-step waiver. Launch it with **no short command timeout** and read the flushed per-step progress JSON from the log; do not wrap it in a 600 s window.

No tests have been run for these V2 additions in this phase; see `spec/ideas.md` and `spec/decisions.md` for status and provisional choices.

---

## Tiny GPT-2 twin mock-up

`src/dynamic_gpt2/mockup.py` builds a small 4-layer/128-hidden GPT-2-shaped pair from **identical initial weights**: a dynamic twin (only the new mechanism parameters are trainable) and a static `GPT2LMHeadModel` twin (all parameters trainable). Both consume the same Dolly batches with AdamW at the same learning rate, which isolates the dynamic mechanism from GPT-2's pretraining and code-maturity advantages. Run the CPU-only comparison:

```bash
PYTHONPATH=src python3 -m evaluation.mockup_compare \
  --config configs/mockup.yaml --steps 2 --seq 8 --batch 1 --lr 1e-4 \
  --seed 0 --device cpu
```

Per-step LM losses for both twins are written to `evaluation/results/mockup-seed<N>.json`.

**Fair-test caveat:** matched initial weights, batches and learning rate make this a controlled diagnostic, not a superiority claim. One seed pair and a handful of steps say nothing about GPT-2-scale language ability; a fair test needs multiple seeds, a matched token budget and the same optimizer schedule.

---

## Prerequisites

- Python ≥ 3.11 (developed and validated on 3.14), PyTorch ≥ 2.13, `transformers` ≥ 5.24, PyYAML ≥ 6 — declared in `pyproject.toml`.
- One-time **checkpoint bootstrap**: `models/gpt2-uniform20/` is generated, not source-controlled. Run the builder once with network access to Hugging Face (`gpt2`) before using the full-checkpoint model or smoke test. It records original/transformed checksums and measured loss in `models/gpt2-uniform20/override-metadata.json`.
- MPS is optional; the smoke CLI defaults to CPU.

## Training data

Research and license details are in `spec/research/llm-training-datasets.md`.
The recommended training corpus is `databricks/databricks-dolly-15k` (CC BY-SA 3.0, 15,011 rows). The recommended evaluation benchmark is `MathArena/arxivmath-0826` (ArXivMath August 2026, evaluation only).

Download and convert the training corpus to the loader's `text`/`label` schema:

```bash
hf download databricks/databricks-dolly-15k databricks-dolly-15k.jsonl \
  --repo-type dataset --local-dir data/training/databricks-dolly-15k
python3 - <<'PY'
import json
from pathlib import Path
src = Path("data/training/databricks-dolly-15k/databricks-dolly-15k.jsonl")
dst = Path("data/training/databricks-dolly-15k/dolly-text-label.jsonl")
with src.open(encoding="utf-8") as fin, dst.open("w", encoding="utf-8") as fout:
    for line in fin:
        row = json.loads(line)
        text = "### Instruction:\n" + row["instruction"]
        if row.get("context"):
            text += "\n\n### Context:\n" + row["context"]
        text += "\n\n### Response:\n" + row["response"]
        fout.write(json.dumps({"text": text, "label": row["category"]}) + "\n")
PY
```

Then set `dataset_path: data/training/databricks-dolly-15k/dolly-text-label.jsonl` in your config. Data files are git-ignored; re-run the commands on a fresh clone. The benchmark can be fetched with:

```bash
hf download MathArena/arxivmath-0826 data/train-00000-of-00001.parquet \
  --repo-type dataset --local-dir data/benchmarks/arxivmath-0826
```

## Quickstart

```bash
python3 -m pip install -e ".[dev]"
dynamic-gpt2-build-checkpoint                 # one-time checkpoint bootstrap (network)
python3 -m pytest                             # 166 unit tests
dynamic-gpt2-ablate --tiny --steps 2 --seed 0 # fast §10 matrix smoke
dynamic-gpt2-smoke --max-steps 128 --time-budget 560 --device cpu
```

### GPU / MPS training

The comparison runner supports `--device mps`. **Do not use `--offload-saved` on Apple Silicon.** PyTorch documents `save_on_cpu` as trading device memory for host memory; on Apple Silicon's unified memory there is no separate host pool, so it can duplicate tensors and drive the whole system into swap. A low-memory MPS run using that flag froze the OS after reporting ~77 GiB allocated (2026-11-30).

For MPS, use the shared-parameter mode and a short sequence:

```bash
PYTHONPATH=src python3 -m evaluation.train_compare \
  --config configs/dolly-lowmem.yaml --steps 2 --seq 4 --batch 1 --seed 0 \
  --device mps --mps-memory-gb 14
```

`--mps-memory-gb` accepts 12–16 and sets **both** `PYTORCH_MPS_HIGH_WATERMARK_RATIO` and `PYTORCH_MPS_LOW_WATERMARK_RATIO` to `target / torch.mps.recommended_max_memory()` **before any other MPS call**. On this host `recommended_max_memory()` is 17.76 GiB, so 14 GB gives ratio ~0.788. Setting only the high ratio fails with `invalid low watermark ratio 1.4`; the allocator header requires low ≤ high. Calling `torch.backends.mps.is_available()` before the cap silently initializes the allocator with the default 30.19 GiB limit, so the runner now sets the cap first. The effective ratio is recorded in the result JSON. Source: installed `torch/include/ATen/mps/MPSAllocator.h`.

If MPS still hits its high-water limit, the runtime suggests `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0`; do **not** use `SWAYGPT_MPS_UNLIMITED=1` on this 24 GB machine without a deliberate memory budget. Gradient checkpointing is deliberately not used: PyTorch warns that recomputation must match the forward, but SwayGPT's pair/order selectors resample each call.

For MPS, use `--low-memory` (or `configs/dolly-lowmem.yaml`). It shares the learned operation parameters and selector logits while keeping per-neuron stochastic pair/order decisions; trainable parameters drop from ~2.12 B to 2,741, so AdamW state fits comfortably. Low-memory checkpoints are only shape-compatible with `low_memory=True` models.

Sources: https://docs.pytorch.org/docs/2.15/notes/mps.html · https://docs.pytorch.org/docs/2.15/autograd.html#torch.autograd.graph.saved_tensors_hooks · https://docs.pytorch.org/docs/2.15/checkpoint.html

The last command is an **out-of-band** long-running smoke, not part of pytest. It loads the real checkpoint, decodes one token at a time and checks finiteness plus the frozen checksum. A previous run completed 37/128 steps inside its 560 s budget (all finite, checksum unchanged); the 128-step completion remains a documented waiver. The waiver-closing run uses `--time-budget 3600` as a background job with **no short timeout** (see CLI examples below).

## CLI examples

Console scripts are installed by `pip install -e .`:

```bash
dynamic-gpt2-ablate --tiny --steps 2 --seed 0 --out evaluation/results
dynamic-gpt2-ablate --steps 2 --seed 0 --batch 2 --seq 4 --lr 1e-3
dynamic-gpt2-smoke --max-steps 128 --time-budget 560 --device mps
dynamic-gpt2-build-checkpoint

# Waiver-closing background run: no 600 s (or other short) timeout around it.
nohup python3 -m evaluation.smoke_full_generation \
    --max-steps 128 --time-budget 3600 --device cpu \
    > evaluation/results/smoke-128.log 2>&1 &
```

The background smoke flushes one JSON progress line per step plus a final
summary; `status: "complete"` with `token_steps: 128` is the evidence that
closes the waiver.

From an uninstalled checkout, the same entry points run as modules. The `PYTHONPATH=src` prefix is needed **only** because the package is not installed (pytest sets `pythonpath = ["src"]` itself):

```bash
PYTHONPATH=src python3 -m evaluation.ablate --tiny --steps 2 --seed 0
PYTHONPATH=src python3 -m evaluation.smoke_full_generation --max-steps 128
dynamic-gpt2-visualize --help                 # after pip install -e .
PYTHONPATH=src python3 -m evaluation.visualize --help
PYTHONPATH=src python3 scripts/build_uniform_gpt2.py
```

Ablation JSON is written to `evaluation/results/ablation-seed<N>.json` (generated results and `*.log` files are git-ignored).

---

## Repository map

- `spec/` — base spec, weight-range override delta, decisions, ideas, proposed sentiment delta.
- `configs/v1.yaml` — defaults mirroring `DynamicConfig`.
- `src/dynamic_gpt2/` — sampler, collective layer, operations, state, wrappers, model, trainer, weight-range helper, plus the V2 sentiment pathway and local dataset loader.
- `tests/unit/` — mechanism unit tests (V1).
- `scripts/build_uniform_gpt2.py` — one-time checkpoint builder.
- `evaluation/ablate.py`, `evaluation/smoke_full_generation.py` — ablation and smoke CLIs (the latter supports `--time-budget 3600`).
- `evaluation/transformer_squared.py`, `evaluation/visualize.py` — V2 comparator and standalone visualizer generator.
- `docs/superpowers/plans/2026-11-29-dynamic-gpt2.md` — V1 execution plan (Tasks 0–10 complete); `docs/superpowers/plans/2026-11-29-swaygpt-v2.md` — V2 plan.

## What is not done yet

- A trained model. All V1 mechanisms plus the V2 modules are implemented in code, but no Kaggle/other training data has been applied and no V2 tests have been run in this phase.
- Real comparison data and a generated visualizer against original GPT-2 and locally installed models; the generator exists, but there is no data or canvas yet.
- Verification of the additive sentiment pathway: the human chose both the valence signal and the labeled head, and the code exists, but its provisional details and evaluation criteria still need measured results (see `spec/ideas.md` and `spec/SPEC-sentiment-additive.md`).
- Full §10 ablation results and the 128-step real-checkpoint generation run (37/128 steps completed so far; `--time-budget 3600` is the waiver-closing path).

---

*This repository contains AI-generated experimental code.*
