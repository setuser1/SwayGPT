# Provisional implementation decisions (our calls — not human decisions)

Status: **provisional and reversible**. Every call below was made by the
implementing agent so the plan in `docs/superpowers/plans/2026-11-29-dynamic-gpt2.md`
could be executed. **None of these were approved, requested, or decided by the
human.** They are recorded here, rather than silently folded into the code, so
that a reviewer can overturn them.

## Human decisions on record (shown only for contrast)

- The weight-range override, Variant A — reinitialize every unique parameter
  from `Uniform(-20, 20)` — is a **human decision**
  (`spec/SPEC-weight-range-override.md`).
- The clarification that `W_def` is the operating point and dynamics learn a
  *shift* relative to it (base spec §2.7 / Open Question 4) is a **human
  decision** (`spec/SPEC-dynamic-gpt2.md`).

All other open questions in §19 of the base spec were answered by the calls
below. Each item is marked as our call.

## Calls on the base spec's open questions

### Q1 — scalar `w_j` for an input neuron
**Our call (provisional, not a human decision):** For a tensor `P`, the input
neurons are the indices of the last dimension, and `w_j = RMS(P[..., j])`.
Embeddings use row-wise RMS; LayerNorm uses its 1-D weight directly.

### Q2 — scope of the shared direction `d_t`
**Our call (provisional, not a human decision):** Per module instance — one
direction draw per module, token, and batch element, shared by every neuron in
that module (not per layer, not model-wide).

### Q3 — magnitude of `G_t`
**Our call (provisional, not a human decision):** Keep the exact equation with
`lambda_bias = 1.0`. Attenuation is exposed in config as `lambda_bias` but is
**off** by default; any non-unit value is a deviation that must be logged.

### Q5 — when `B_t` is removed from state
**Our call (provisional, not a human decision):** Retained state `S` includes
the bias. The previous bias is removed at the next token via `R = S − B_prev`,
exactly as written in base spec §2.7.

### Q6 — which parameters count as neurons
**Our call (provisional, not a human decision):** LayerNorm weight and bias and
the embedding tables are included; all affine parameters are dynamic neurons.
Buffers (causal mask, position ids) are never neurons.

### Q8 — direction features `h_t`
**Our call (provisional, not a human decision):** `h_t = [mean(X_t), G_t/D,
||X_t||₂]`, computed from the current token only.

### Q9 — source of add/sub parameter `c`
**Our call (provisional, not a human decision):** `c = tanh(X_j) · s_j`, with a
learned per-element `s_j` separate from `W_def`. Implemented exactly in
`DynamicWeightTransformer`: `operation_c["add"]`/`["sub"]` are `s_j`, and the
current-token feature vector `x` is threaded into `apply` by the module wrapper.
Mul uses `c = softplus(m_j)` with `m_j` the learned raw parameter (identity at
init via `m = log(e − 1)`), as specified in §2.6.

### Q10 — discrete estimator
**Our call (provisional, not a human decision):** Straight-through
Gumbel-Softmax with an entropy bonus (`entropy_beta = 0.01`). A temperature
schedule is available but off by default (`temperature = 1.0`,
`temperature_min = 0.1`); REINFORCE with a baseline is held in reserve.

### Q11 — state indexing under KV cache
**Our call (provisional, not a human decision):** State is Markov per batch
sequence — only the previous token's state is retained, not a per-absolute-
position history. This differs from the base spec's absolute-position sketch.

### Q12 — "generation quality"
**Our call (provisional, not a human decision):** Held-out LM loss plus a fixed
prompt-completion smoke test. Human evaluation is deferred, not silently
replaced by a superiority claim.

## Knowledge distillation (KD) note

**Our call (provisional, not a human decision):** KD from the original GPT-2 is
optional and **off by default** (`enable_kd = False`). The student base is the
reinitialized `Uniform(-20, 20)` checkpoint, so a KD signal from the original
model is not a sensible default gate; LM loss is primary. Turning KD on remains
available as an experimental condition and must be reported explicitly.

## Task 10 — training harness and ablation matrix (our calls, provisional)

None of the following were human decisions. They are implementation calls made
to execute Task 10 and are reversible.

- **Loss bookkeeping:** `Stage0Trainer.step(batch)` performs forward, backward
  and one AdamW optimizer step together, and returns the loss components and
  §8 counters. `step` detaches every §2.7 state buffer at both its start and
  end so the per-token graphs cannot chain across batches (no BPTT retention).
- **Objective terms:** `stability = mean(z^2)` over the post-step effective
  weights and `drift = mean((S - W_def)^2)` over the retained shift. The spec
  names a stability and a drift penalty but does not define them; using the
  retained shift for drift is **our call**. The entropy term follows the brief
  literally as `beta * H(p)` (added, not subtracted); no claim is made that
  this maximizes entropy.
- **Trainer-only defaults (not added to `DynamicConfig`):** `lr = 1e-3`,
  `kappa = 1e-4`, `eta = 1e-4`, `max_grad_norm = 1.0`, `tau_kd = 1.0`. The spec
  leaves exact hyperparameters to the builder; keeping them on the trainer
  avoids changing the config/YAML contract pinned in Task 0.
- **KD gate:** off by default as already recorded. When `enable_kd=True` the
  teacher is the original `gpt2` checkpoint fetched from Hugging Face on first
  use, or an injected `teacher=` for offline runs. Fetching never happens while
  the flag is false.
- **NaN handling (§8 safeguard):** non-finite state entries are replaced with
  `W_def` and the optimizer update is skipped for that step; the event is
  counted in both the step metrics and the trainer counters.
- **Ablation axes:** "random direction" is spec §7 Stage A (`q = 0`, `p = 0.5`,
  exact fair coin) and "hybrid" is Stage B (learned `q` with an entropy floor).
  Collective-only disables the adaptive path via an identity two-operation
  transform and leaves `rho` (retention) untouched, so it changes exactly one
  mechanism; adaptive-only zeroes the collective bias;
  retention-off sets the drift clamp to zero; reverse-bias-off passes a zero
  `B_prev` into §2.7; fixed order always uses `(0, 1)`. The baseline row
  "both" also stands for the spec's hybrid-direction / retention-on /
  reverse-bias-on / random-order settings, so the matrix has one row per
  changed axis rather than duplicate rows.

## Fix wave F1 — implementation calls (2026-11-29)

These are explicit, dated **our calls** made while repairing findings 1–3. None
was requested or approved by the human; all are reversible.

- **Feature-to-neuron alignment for `c` (2026-11-29, our call):** a parameter
  with `n` flattened neurons and a current-token feature vector of width `D`
  uses `x_j = x[j % D]`. This keeps `c = tanh(x_j) · s_j` input-derived for
  every parameter shape (weights, biases, embeddings, norms) without inventing
  an unspec'd learned projection. `DynamicParameterModule` always passes the
  real current-token features; standalone `apply` calls without `x` use `e` as
  the feature proxy (identity at init is preserved because `s = 0`).
- **Discrete-index gradient estimator (2026-11-29, our call):** pair/order
  indices stay fp32 hard values in forward; their gradients come from a
  straight-through distance-softmax gather (temperature from
  `config.temperature`, floored by `config.temperature_min`) plus linear
  interpolation of the two pair slots through the sampled order bit. Forward
  still applies exactly two distinct operations in the caller's order. This is
  an implementation choice for the Q10 straight-through estimator, not a new
  spec equation.
- **Canonical collective width (2026-11-29, our call):** the input width is
  fixed at construction from the wrapped module (`Conv1D.weight.shape[0]`,
  `Linear.in_features`, embedding/norm width) and the Q1 statistic is RMS along
  the actual input-feature axis (`RMS(W[j, :])` for HF `Conv1D`). The former
  first-forward rebuild is gone for these modules, so a trained direction
  readout `q` is never discarded. Only scalar-only modules (no feature axis to
  infer from) still take the width from the first input; even there the
  direction readout is copied forward instead of reset. Scalar/one-element
  statistics are expanded explicitly and longer mismatches are tiled; the old
  silent `stat.mean()` broadcast was removed.

## V2 provisional choices (2026-11-29, our calls)

These were inferred by the implementing agent from the V2 plan
(`docs/superpowers/plans/2026-11-29-swaygpt-v2.md`) and the config fields added
in Task 0. **None was requested or approved by the human; all are reversible.**
The only V2 sentiment decision the human made is that "sentiment" means *both*
the learned valence signal that shifts bias terms and a labeled
sentiment-classification head (`spec/SPEC-sentiment-additive.md`, 2026-11-29).

- **Sentiment attenuation and gating (2026-11-29, our call):** the whole-tokenization
  bias statistic uses attenuation `sentiment_lambda = 1.0` (no attenuation by
  default), bias-statistic scale `sentiment_k = 1.0`, and bounded spread
  `sentiment_sigma_min = 0.01`, `sentiment_sigma_max = 0.5`, `sentiment_eps = 0.05`.
  Valence is `tanh(q(h))` with `q` zero-initialized, and the bias-shift gate
  `alpha` starts at `sentiment_alpha_init = 0.0` so the pathway begins as an
  identity. Non-default values are experimental deviations that must be logged;
  this call does not approve any particular attenuation schedule.
- **Auxiliary loss weight (2026-11-29, our call):** the labeled sentiment
  cross-entropy enters the objective as `sentiment_aux_weight * CE`, with
  `sentiment_aux_weight = 0.1` and `sentiment_num_labels = 2` by default, added
  to the LM loss and base regularizers only when `enable_sentiment=True` and a
  batch actually carries `sentiment_labels`. Unlabeled batches contribute no
  auxiliary term; 0.1 is a starting value, not a tuned or human-chosen weight.
- **Dataset formats and split (2026-11-29, our call):** `src/dynamic_gpt2/data.py`
  reads local JSONL (default; `jsonlines`/`ndjson` aliases) or CSV (`tsv`
  alias) with `text_field = "text"`, `label_field = "label"`, and a fixed
  10% validation fraction derived from `DynamicConfig.seed`. String labels are
  mapped to stable first-seen class indices; the tokenizer is injected by the
  caller so loading makes no network calls. No Kaggle dataset or licensing
  choice was approved by the human here.
- **Comparator scope (2026-11-29, our call):** `evaluation/transformer_squared.py`
  implements only a Transformer²-style selector/search over **pre-learned**
  per-task adjustment vectors, using task examples to select or combine them.
  It does not train new capabilities from scratch, does not modify SwayGPT's
  per-token weight modulation, and is not a claim that the external method
  works better here; it exists as a comparison point in the §10 matrix.
- **Visualizer content (2026-11-29, our call):** `evaluation/visualize.py`
  summarizes ablation/result JSON from `evaluation/results/` into a standalone
  `.canvas.tsx` with all data embedded inline (no fetch, no network). It
  reports available LM loss/perplexity, latency, memory, and reasoning metrics
  with seeds/uncertainty when present, with titles, axis labels including units,
  legends, and source/time-range captions. It fails with an actionable message
  when there are no result files and never emits an empty placeholder chart;
  marking "not yet trained" states honestly remains a content requirement.

No tests were written or run for these V2 calls in the implementation phase;
verification is a separate phase.

## 2026-11-30 calls: original-weight baseline

- **Our call (provisional, not a human decision):** build `models/gpt2-original/` from the pretrained `gpt2` checkpoint instead of overwriting `models/gpt2-uniform20/`. Reason: the human asked to restore original weights for a fair baseline; keeping the old checkpoint preserves the earlier approved override as an experiment.
- **Our call (provisional):** `configs/original.yaml` sets `low_memory=true`, `lambda_bias=0.001`, `inverse_eps=1.0`, `weight_clamp=2.0`. Reason: the summed per-token bias and inverse on near-zero GPT-2 weights otherwise saturate effective weights at the clamp and destroy the baseline. Cost if wrong: these attenuations weaken the literal §2.4/§2.6 math and must be treated as documented deviations, never as the faithful mechanism.

## Not our calls

- Q4 is already resolved by the human clarification (above); we made no call.
- Q7 (tied `wte`/LM-head storage) is pinned by the plan's review focus to a
  single shared dynamic state and a tying test (Task 8); this is an
  implementation constraint from the plan, not a human decision and not a new
  call invented here.
- Nothing in this file grants approval to change the exact equations in §2 of
  the base spec. Any change to a call above must be recorded here with a date
  and a reason.
