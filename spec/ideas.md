# Proposed ideas (V1 implemented; V2 implemented in code, pending verification)

Status (2026-11-29): the V1 ideas are implemented and unit-tested. The V2 ideas
below have implementation code in the tree (landed by the parallel V2
workstreams), but they are **pending verification** — no tests were written or
run in this implementation phase, no model has been trained, and no superiority
claim is made. Details the human did not choose are recorded as *our calls* in
`spec/decisions.md`.

## Sentiment via prompt-wide global bias applied to biases

Human proposal (2026-11-28, verbatim intent): "allow such architecture to have sentiment by tokenizing everything as a whole and using the global bias idea to adjust biases to the actual bias and not the weight so it has sentiment."

Human clarification (2026-11-28): the **old global-bias method stays exactly as specified** — it shifts the weight of every neuron per token. The new idea is **additional**, not a replacement.

Human choice (2026-11-28): **Separate additive pathway** — a new module computes one bias over the full tokenization and applies it only to bias parameters behind a learned gate; the §2 weight dynamics are untouched.

Human choice (2026-11-29): "sentiment" means **both** (a) a learned valence signal that shifts bias terms and (b) an auxiliary sentiment-classification capability trained with labeled data. This is a **human decision**, recorded as approved in `spec/SPEC-sentiment-additive.md`; it resolves the previously open question about the operational definition and training signal. It does **not** approve any of the provisional shape/hyperparameter details, which remain our calls.

Implementation status (V2-A/V2-B): the additive pathway (valence, gate, labeled
head), its wiring into the model, the auxiliary cross-entropy term in the
trainer, and local labeled-data loading are implemented in code but **pending
verification**. Sentiment is disabled by default (`enable_sentiment=False`), so
the base V1 behavior is unchanged. Evaluation criteria from the base §10 matrix
and the sentiment delta §7 still need measured results; no claim is made that
the pathway improves language capability or behaves human-like.

## External research context (reported by GPT-6, 2026-11-29, unverified here)

- Transformer² adaptive weight adjustments gave modest, task-dependent gains (example: Llama 3 8B MATH 24.54 → 25.47 in a few-shot setup); other adaptation settings scored below baseline.
- Strongest results used task-specific examples and a search process; simpler approaches added an inference pass without reliable gains.
- Those methods select/combine adjustments learned in advance; they do not create new abilities from nothing.
- Relevance to this project: our mechanism differs (per-token stochastic weight-conditioned shifts, no task-example search), so these results cannot be assumed to transfer. They reinforce the requirement to measure, not claim, improvements in the §10 ablation matrix.

Implementation status (V2-C): a Transformer²-style comparator that selects or
combines pre-learned adjustment vectors from task examples is implemented in
code (`evaluation/transformer_squared.py`), pending verification. It is a
comparison point only: it does **not** replace SwayGPT's on-the-fly modulation,
and no comparative results exist yet.

## Iteration strategy for testing adaptive-AI benefits (human direction, 2026-11-29)

The human wants multiple adaptive methods compared, not a single configuration
declared a win. Planned comparison axes (extensions of base spec §10):

1. Baselines and ablations: unmodified foundation model; collective-only; adaptive-neurons-only; both; random vs hybrid direction; retention on/off; reverse-bias on/off; fixed vs randomized operation order.
2. Mechanism variants: offset distribution family (truncated normal vs bounded uniform/beta); lambda attenuation sweep; operation-pair policies; learned vs fixed direction gate; state-retention gate.
3. Additive sentiment pathway on/off (see `SPEC-sentiment-additive.md`).
4. External-method comparator: a Transformer²-style select/combine pre-learned adjustments approach, to distinguish on-the-fly modulation from search-based adaptation.
5. Evaluation discipline: matched parameter count AND matched inference compute/memory; multiple seeds; held-out LM loss/perplexity; reasoning benchmarks if any "intelligence" claim is made; report negative and unstable results alongside positive ones.

Implementation status (V1 + V2): the ablation axes in (1), the distribution and
lambda controls in (2), the sentiment on/off switch in (3), and the comparator
in (4) are implemented in code, pending verification. Item (5) is a discipline
for future evaluation, not a finished result: matched compute/memory, multi-seed
runs and reasoning benchmarks have not been produced. No superiority claim is
valid until this matrix produces evidence.

## V3 improvement opportunities (human brainstorm, 2026-11-30; not implemented)

- Apply **Prompt Sentiment** only to the input layer instead of all affine bias terms.
- Provide more tokens to Prompt Sentiment (larger context for the whole-prompt valence).
- Change how Prompt Sentiment is calculated (alternate pooling, direction, or gate formulation).
- Make **Reasoning** a one-time operation per token that snaps straight back to default weights — this would replace the current reset-and-retention lifecycle and needs a spec change before implementation.
- Token assumption / speculative execution: predict the next token while the current one is still running, increasing tokens per second.
- Error correction from the prediction to the result: use the speculative prediction's residual to correct the next step.

Status: captured only. Each item needs its own spec/design decision before code; do not silently fold them into V1/V2 behavior.

## Original-weight baseline (2026-11-30)

- Built `models/gpt2-original/` from the real pretrained `gpt2` checkpoint; checksum matches the source. This does not overwrite `models/gpt2-uniform20/`.
- `configs/original.yaml` uses `low_memory: true`, `lambda_bias: 0.001`, `inverse_eps: 1.0`, `weight_clamp: 2.0` as our provisional calls (to be recorded in `spec/decisions.md`), keeping dynamic shifts comparable to GPT-2's ~0.02 weight scale.
- 1-step CPU check (seed 0, batch 1, seq 2): dynamic LM loss improved from 16,596 → 98.3 as safeguards tightened; baseline GPT-2 loss 13.6. Still far from baseline; no superiority claim.
- Confounders noted by the human (2026-11-30): original GPT-2 was trained on roughly 8 million scraped web pages with cleaner, faster code and much larger batches. Our comparison uses 15k Dolly examples, batch 1, a 1-step untrained dynamic mechanism, and a much slower Python implementation. The gap therefore reflects training scale, engineering maturity, and batch size at least as much as architecture.
- Fair-test requirements before any superiority claim: same original weights, same token budget, matched batch/gradient-accumulation, same optimizer schedule, multiple seeds, and clean code paths for both models.

## Mock-up model (decided 2026-11-30, explicitly deferred)

Human chose the **tiny GPT-2 twin** approach, but said "not now". When implemented later:
- Build a small GPT-2-shaped model (proposed: 4 layers, 128 hidden, 4 heads) with a static twin and a dynamic twin using the same initial weights.
- Train both on the same data, same seed, same token budget, matched effective batch, and the same optimizer schedule.
- Compare LM loss/perplexity with multiple seeds; this isolates the dynamic mechanism from GPT-2's ~8M-page pretraining advantage and from differences in code maturity.

Status: implemented 2026-12-01 as `src/dynamic_gpt2/mockup.py`, `configs/mockup.yaml`, `evaluation/mockup_compare.py`, and `tests/unit/test_mockup.py`. Tiny topology: 4 layers / 128 hidden / 4 heads; 965 dynamic trainable params vs 7,259,008 static params.

First smoke (2026-12-01, CPU, seed 0, batch 1, seq 8, 2 steps): step 0 dynamic 30.39 / static 10.96; step 1 dynamic 31.99 / static 10.48. Initial weights matched and frozen dynamic checksum unchanged. Dynamic loss rose while static fell. This is a 2-step single-seed diagnostic, not a result; no superiority claim. Longer matched-budget/multi-seed runs remain required.

## Comparison visualizer (planned → generator implemented, data pending)

Human direction (2026-11-29): build a visualizer showing how the dynamic architecture compares with original GPT-2 and locally installed models (`huihui-qwen3.5-9b-abliterated`, `gemma4:e4b-mlx`, plus others). Requirements when built:
- Compare at matched inference compute/memory as well as parameter count; label model sizes explicitly.
- Show LM loss/perplexity, latency, memory, and any reasoning metric with multiple seeds and uncertainty.
- Include the ablation variants from the iteration matrix, not just one dynamic config.
- Mark "not yet trained" states honestly; do not render placeholder or empty charts.
- Deliver as a standalone canvas artifact (`.canvas.tsx`) once real evaluation data exists.

Implementation status (V2-D, pending verification): `evaluation/visualize.py`
generates a standalone `.canvas.tsx` with result data embedded inline (no
fetch/network), with titles, axis labels including units, legends, and
source/time-range captions. It fails with an actionable message when no result
JSON exists in `evaluation/results/` and never emits an empty placeholder
canvas. There is still **no trained dynamic model and no real comparison data**,
so no final comparison canvas has been generated; the local models above remain
targets for a future matched-compute evaluation.

## Training-data plan (human direction, 2026-11-29)

- Train the dynamic architecture afterwards on data from Kaggle and other sources.
- Human describes the result as "a fine-tuned retrained GPT-2".
- Important correction to record: the current foundation checkpoint (`models/gpt2-uniform20/`) was randomly reinitialized by the approved Variant A override, so training from it is training from random weights, **not** fine-tuning the original pretrained GPT-2. Original GPT-2 remains available from Hugging Face if the human later wants true fine-tuning.
- Requirements before training: dataset licensing/terms review, deduplication, contamination check against evaluation sets, fixed held-out split, GPT-2 tokenizer, seed/multi-seed logging, and the §10 ablation matrix at matched compute/memory.
- Human direction (2026-11-29): future training should use MLX or the GPU, not CPU. Current PyTorch code runs on MPS/CPU; an MLX run requires an MLX-specific backend or port.
- INCIDENT (2026-11-30): a low-memory MPS run with `--offload-saved` froze the OS at ~77 GiB allocated. PyTorch's `save_on_cpu` trades device memory for host memory; on Apple Silicon unified memory this can duplicate tensors and exhaust system memory. Do not use saved-activation offload on MPS here. Gradient checkpointing is also unsafe because our selectors resample on recompute. Use `configs/dolly-lowmem.yaml` (2,741 trainable params), short sequences, and no offload.

### First bounded comparison (2026-11-29, Dolly 15k, seed 0, batch 1, seq 2, 5 steps, CPU)

`evaluation/train_compare.py` ran SwayGPT and original GPT-2 on identical first-5 batches:
- SwayGPT objective loss: 367572 → 250545 → 395143 → 200382 → 240931; LM components nearly identical to objective. Elapsed 1317 s.
- Original GPT-2 fine-tuned LM loss: 13.65 → 4.86 → 0.30 → 11.22 → 10.86. Elapsed 3.6 s.
- Interpretation: the dynamic model's random `Uniform(-20,20)` base produces enormous logits and ~4 orders of magnitude worse loss; this reflects the approved weight-range override, not a controlled test of the mechanism on pretrained weights. Baseline losses are noisy at lr 1e-4 with batch 1. No superiority claim is supported. Full result JSON: `evaluation/results/training-compare-seed0.json` (git-ignored).
- Stage 0 (freeze base parameters, train new mechanisms only) is planned in the base spec; with a random base this may be insufficient — record results honestly and revisit if loss does not decrease.

Implementation status (V2-B, pending verification): `src/dynamic_gpt2/data.py`
loads local JSONL/CSV corpora with configured text/label fields, deterministic
seeded train/validation splits, and batches carrying `sentiment_labels` for the
auxiliary head. The trainer adds the weighted sentiment cross-entropy term and
a Stage 1 selective-unfreeze helper, both off by default. No Kaggle dataset has
been downloaded, licensed, deduplicated, or trained on in this phase; the
requirements above still apply before any training run.
