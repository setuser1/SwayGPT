# Spec: Dynamic GPT-2 (Experimental Architecture) — V1

Status: **implemented V1 — open questions remaining**. The mechanisms below
have been implemented and exercised by the unit suite; §19 questions that were
not settled by the human were answered by *provisional implementation calls*
recorded in `spec/decisions.md`, and the human-authorized weight-range override
(`spec/SPEC-weight-range-override.md`) waives the original-weight preservation
and checksum clauses. §§0–11 remain the mathematical/design description;
§§12–13 and §20 have been updated to describe the implemented tree and commands.
This status is not a claim that the open questions were human-approved.

Implementation note (2026-11-29): `W_def` is the reinitialized
`models/gpt2-uniform20` checkpoint (all parameters in `[-20,20]`), not the
pretrained GPT-2 tensors; state is Markov per batch sequence (Q11) rather than
a per-position history; KD is off by default. All of these are attributed in
`spec/decisions.md` or the override delta.

Human clarification (2026-11-28): the model runs at its **normal (pretrained) weights**; what the new mechanisms learn is **how to shift those weights**, conditioned on the input. Therefore the operating point remains `W_def` and every dynamic quantity is a *shift* relative to `W_def`. This does not remove reset-and-retention; it fixes the representation of retained state as a delta, not a replacement weight. See §2.7 and Open Question 4.

Date: 2026-11-28
Location: `/Users/tink/Documents/DynamTransform/spec/SPEC-dynamic-gpt2.md`

---

## 0. Assumptions carried into the implementation (provisional calls see `spec/decisions.md`)

1. Foundation is Hugging Face `GPT2LMHeadModel` (`gpt2`, 12 layers, 768 hidden), not a from-scratch reimplementation.
2. PyTorch 2.13, Python 3.14, Apple MPS device; `transformers` 5.24.1 installed. No CUDA available here.
3. Original pretrained parameters are frozen and never overwritten; all new parameters are separate tensors. (Superseded as the *operating point* by the human-authorized weight-range override: `W_def` is the reinitialized checkpoint. See `spec/SPEC-weight-range-override.md`.)
4. "Neuron" means **one scalar parameter** (one matrix element, one bias element, one embedding-table element). A linear layer is a collection of neurons.
5. The collective input layer is instantiated **per dynamic module**, over that module's input features. A single scalar `G_t` cannot meaningfully serve both a 768-wide embedding and a 768×3072 MLP matrix without a defined mapping.
6. Dynamic state is **per (module, parameter element, batch sequence, token position)** — never shared across unrelated sequences.
7. The spec's operations and bias are applied to **weights**, while forward computation uses the resulting effective weights normally. No parameter is permanently non-dynamic after initialization.
8. **Human clarification:** `W_def` remains the model's operating point; the learned mechanism produces an input-conditioned **shift** on top of it. Retained state is a shift/delta, not a replacement weight.
9. Where your spec leaves a mechanism mathematically underdetermined, I have written down a **provisional** equation and listed it under Open Questions. I have not silently resolved those questions.

---

## 1. Objective

Build an experimental GPT-2 variant in which every neuron's effective weights change **during inference**, per token, without modifying the pretrained parameters. Two mechanisms are mandatory and inseparable in the final design:

- **Collective input layer**: per-token, weight-conditioned stochastic offsets summed into one global bias, with a shared, learned ± direction.
- **Universal adaptive neurons**: every neuron selects exactly two operations from {addition, subtraction, multiplication, inverse, square root}, executes them in a freshly randomized order on every activation, and follows a reset-and-retention lifecycle with explicit reverse-bias bookkeeping.

Success is **faithfulness first**: the implementation must be demonstrably consistent with the equations in this document, numerically stable enough to run autoregressive generation, and accompanied by the full comparison matrix in §10. Superior language quality relative to GPT-2 is **not** assumed and must be measured, not claimed.

### Goals / non-goals / anti-goals

- **Goals:** exact preservation of original weights; per-token recomputation; universal dynamic participation; auditable state transitions; reproducibility; batched/causal/KV-cache-compatible; unit tests for every mechanism.
- **Non-goals:** beating GPT-2 perplexity, production deployment, fine-tuning the whole model in V1, changing the tokenizer or architecture topology.
- **Anti-goals (would make this a failure):** silently normalizing away `G_t = Σ a_tj`; permanently exempting any neuron from dynamics; reusing a prompt-wide bias across tokens; losing retained dynamic state at a token boundary; letting `d_{t-1}G_{t-1}` accumulate indefinitely; replacing inverse/sqrt with softer operations without documenting the deviation.

---

## 2. Complete mathematical specification

### 2.1 Parameter taxonomy (explicit, non-overlapping)

| Symbol | Meaning | Trainable? | Lifetime |
|---|---|---|---|
| `W_def, b_def` | Original GPT-2 pretrained parameters | **No** (frozen) | Permanent, recoverable |
| `w_j` | Original trained weight statistic used to parameterize a distribution (derived from `W_def`) | No | Permanent |
| `a_{t,j}` | Starting offset sampled for token `t`, neuron `j` | No (stochastic) | Current token only |
| `G_t` | Collective global bias for token `t`, one scalar per module instance | No (computed) | Current token only |
| `d_t` | Shared direction in {−1,+1} for token `t` | No (stochastic from learned logit) | Current token; stored for reverse operation |
| `B_t = d_t G_t` | Bias contribution stored for reverse bookkeeping | No | One-step memory |
| `e_{t,j}` | Effective weight **before** the two operations | No (computed) | Current activation |
| `z_{t,j}` | Result of the two operations; the weight used for this token's compute | No (computed) | Current activation |
| `S_{t,j}` | Retained dynamic state = `z_{t,j}` | No (state) | Carries to next token |
| `R_{t,j}` | Recovered state = `S_{t,j} − B_t` | No (computed) | Current transition |
| `Δ_{t,j}` | Retained deviation from default = `R_{t,j} − W_def,j` | No (computed/clamped) | Current transition |
| `μ_θ, σ_θ` | Distribution parameters; both functions of `w_j` | **Yes** | Trained |
| `q_θ` | Direction-selector logit | **Yes** | Trained |
| `c_{j,o}` | Operation parameter for operation `o` of neuron `j` | **Yes** | Trained |
| `α, λ, ρ` | Retention clamp, bias attenuation, drift clamp | **Yes** (or config) | Trained/config |
| `ψ_θ` | Operation-pair and operation-order logits | **Yes** | Trained |

Original weights are recoverable by construction: no in-place writes to `W_def` anywhere; a checksum is recorded at load time and asserted after every training step and generation.

### 2.2 Input neuron representation

For module `m` at token `t`, batch element `b`:

```
X_{m,t,b} ∈ R^{D_m}       (D_m = module input width)
X_{m,t,b,j}                (individual input signal)
```

`X` is separate from `a` and from `W_def`. Padded positions carry a mask; masked positions do not update state.

### 2.3 Weight-conditioned starting offsets

For each input neuron `j`:

```
μ_{m,j} = f_θ(w_{m,j})       σ_{m,j} = g_θ(w_{m,j})
a_{m,t,b,j} ~ TruncatedNormal(μ_{m,j}, σ_{m,j}², -1, 1)
```

Both mean and spread depend on the original trained weight. Concrete provisional parameterization (configurable):

```
f_θ(w) = tanh(k_μ · w)                        ∈ (-1, 1)
g_θ(w) = σ_min + (σ_max − σ_min) · sigmoid(k_σ · |w|)
```

`k_μ, k_σ` may be learned or fixed. Sampling uses inverse-CDF truncated normal; a hard clamp to `[−1,1]` is a fallback, not the primary sampler, because clamping distorts the distribution. Every offset satisfies `−1 ≤ a_{t,j} ≤ 1`.

### 2.4 Global bias (per token, exact)

```
G_{m,t,b} = Σ_{j=1}^{D_m} a_{m,t,b,j}
```

This is a **single scalar**. It uses only newly sampled offsets of the current token. It does not sum trained weights, does not sum input signals, and there is no prompt-wide accumulated bias. A configurable attenuation `λ` may be applied in experiments, but `λ = 1` (exact equation) is the default; any non-unit λ is a documented deviation, never a silent simplification.

### 2.5 Dynamic direction selection

```
p_{m,t,b} = sigmoid(q_θ(h_{m,t,b}))          initialized so p = 0.5
d_{m,t,b} ~ Categorical(p, 1−p) ∈ {+1, −1}
```

`h` is a feature vector derived from the **current token only** (provisional: `[mean(X_t), G_t/D_m, ||X_t||₂]`). `q_θ` is initialized to zero. One `d` is sampled per module/token/batch element and shared by every neuron in that collective input layer. Stochasticity is preserved by a minimum exploration probability `ε` and entropy regularization on `q_θ`; a temperature schedule is available but off by default.

Stage A (pure random, `p=0.5`) and Stage B (hybrid adaptive) are separate experimental conditions, not merged.

### 2.6 Bias application and two-operation transformation

Reset, then apply bias to the reset default (or to the reconstructed state — see §2.7):

```
W_work,m,t,b,j^(0) = W_def,m,j
e_{m,t,b,j}        = W_work,m,t,b,j + d_{m,t,b} · G_{m,t,b}
```

Each neuron holds exactly two operations `O_{m,j} = {o₁, o₂}`, `o₁ ≠ o₂`, drawn from {add, sub, mul, inv, sqrt}. Order `π_{m,t,b,j}` is sampled **fresh at every activation**, independently per neuron:

```
z_{m,t,b,j} = T_{o_{π₂}}( T_{o_{π₁}}( e_{m,t,b,j} ; c_{m,j,o_{π₁}} ) ; c_{m,j,o_{π₂}} )
```

Operation definitions and required safeguards:

| op | ideal | implemented (safeguarded) | deviation to document |
|---|---|---|---|
| add | `w + c` | `w + c` where `c = tanh(x_j)·s_j` (input-derived, `s_j` learned) | none |
| sub | `w − c` | `w − c`, same `c` source | none |
| mul | `w · c` | `w · c`, `c` learned via softplus-bounded parameter | none |
| inv | `1/w` | `sign(w)/(|w|+ε)` | domain-aware ε floor |
| sqrt | `√w` | `sign(w)·√|w|` | signed sqrt keeps real values and sign |

Operation parameters `c` are **separate from `W_def`**. The transformed tensor `z` is what the module's forward pass uses for this token. Operations are never removed; every safeguard is recorded above.

### 2.7 Universal state transition (exact, provisional where marked)

Per neuron `j`, module `m`, token `t`:

```
1. reset:            W_work,m,t,b,j^(0) = W_def,m,j
2. retrieve:         S_{m,t−1,b,j}            (initial S_{−1} = W_def, B_{−1} = 0)
3. reverse bias:     R_{m,t−1,b,j} = S_{m,t−1,b,j} − B_{m,t−1,b}
4. reconstruct:      Δ_{m,t−1,b,j} = clip( R_{m,t−1,b,j} − W_def,m,j , −ρ, +ρ )
                     W_work,m,t,b,j^(rec) = W_def,m,j + Δ_{m,t−1,b,j}
5. apply new bias:   e_{m,t,b,j} = W_work,m,t,b,j^(rec) + B_{m,t,b}
6. transform:        z_{m,t,b,j} = T_{o₂}( T_{o₁}( e_{m,t,b,j} ; c₁ ) ; c₂ )
7. compute:          y_t = f( X_t ; z_{m,t,b} )     (normal module forward with effective weights)
8. retain:           S_{m,t,b,j} = z_{m,t,b,j};  B_{m,t,b} = d_{m,t,b}·G_{m,t,b}
```

This satisfies, in order: default reset; retained state survives the boundary; previous bias is removed once (`R = S − B`) so it cannot accumulate; current bias is applied; two operations execute in a fresh random order; the updated state is retained. The reset is not vacuous: the working tensor is rebuilt from `W_def` plus a clamped retained deviation, not copied from the previous working tensor.

**Resolved by human clarification:** the operating point is `W_def`; the learned mechanism produces a **shift** applied to it. Consequently `S_t`/`z_t` are interpreted as *shifted weights* and `Δ = R − W_def` is the retained **shift**; reconstruction is `W_def + Δ` with identity coefficient (no learned retention gate in V1). Reset-and-retention, two operations, and reverse-bias handling are unchanged.

**Still provisional (need your decision — see Open Questions):** whether `B_t` should be removed before or after the two operations (shown: state `S` includes bias, removed at next token); whether `λ` should multiply `G_t` (shown: λ=1). The clarification does not settle those two items.

### 2.8 Lifecycle invariant (testable)

For every neuron and every token:

```
W_def unchanged
S_{t} = z_t                      (never discarded at t → t+1)
R_{t} = S_t − B_t                (exactly one reverse-bias operation)
B_{t+1} never equals B_t + B_{t+1}
π_t resampled independently of π_{t−1}
```

---

## 3. Architecture diagram

```text
                        ┌──────────────────────────────────────────────┐
 token t, batch b ─────▶│ COLLECTIVE INPUT LAYER (per dynamic module) │
 X_{m,t,b} ∈ R^D        │                                              │
                        │ w_j from W_def ─▶ f_θ → μ_j                 │
                        │                └▶ g_θ → σ_j                 │
                        │ a_j ~ TruncNormal(μ_j, σ_j², −1, 1)        │
                        │ G = Σ_j a_j            (one scalar)          │
                        │ h(X,G) → sigmoid(q_θ) → d ∈ {−1,+1}         │
                        │ B = d·G                                      │
                        └───────────────┬──────────────────────────────┘
                                        │
        ┌───────────────────────────────┴───────────────────────────────┐
        │ UNIVERSAL ADAPTIVE NEURON (every scalar parameter)            │
        │                                                              │
        │ W_def ─┐                     S_{t−1} ──▶ R = S_{t−1} − B_{t−1}│
        │        ├─ reset ─▶ Δ = clip(R − W_def, −ρ, ρ)                 │
        │        └─ W_def + Δ ──▶ e = W_work + B_t                     │
        │                                                              │
        │ pair {o1,o2} (learned) + order π_t (resampled every token)   │
        │ z = T_{o_{π2}}( T_{o_{π1}}(e; c1); c2 )                       │
        │ y = module_forward(X; z)                                     │
        │ S_t ← z          B_t ← d_t·G_t                               │
        └───────────────────────────────┬───────────────────────────────┘
                                        │
                  GPT-2 block: LN → causal attn → residual → LN → MLP → residual
                                        │
                          LM head (tied embeddings) → logits → next token
```

Text sketch of the per-token timeline:

```
t−1:  ... e_{t−1} → z_{t−1}=S_{t−1}, B_{t−1}
      ───────────── boundary ─────────────
t:    reset W_work=W_def; retrieve S_{t−1}; R=S_{t−1}−B_{t−1};
      reconstruct W_def+Δ; sample a_t; G_t=Σa_t; sample d_t; B_t=d_tG_t;
      e_t=W_work+B_t; sample order π_t; z_t=T2(T1(e_t)); y_t=f(X_t;z_t); S_t←z_t
```

---

## 4. Mapping onto GPT-2

| GPT-2 component | Original parameter | Dynamic treatment | Notes |
|---|---|---|---|
| Token embedding | `wte.weight` `[50257,768]` | Every element is a dynamic neuron; lookup uses effective weight row | Tied to LM head in `gpt2`; one state per (row, col, seq, position) |
| Positional embedding | `wpe.weight` `[1024,768]` | Dynamic neurons; position index selects row | Max context 1024; state per position |
| `ln_1`, `ln_2` | `weight`, `bias` `[768]` | Dynamic neurons (affine scalars) | Whether LN participates is flagged as open |
| Attention `c_attn` | `Conv1D` weight `[768,2304]`, bias `[2304]` | Every scalar dynamic; Q/K/V projections | Causal mask untouched; KV cache uses effective weights at the cached step |
| Attention `c_proj` | `[768,768]` | Same | Residual path unchanged |
| MLP `c_fc` | `[768,3072]` | Same | GELU applied normally |
| MLP `c_proj` | `[3072,768]` | Same | |
| Final LN / LM head | tied to `wte` | Tied weight must have **one** dynamic state, not two independent ones | Explicit sharing rule required |
| Attention mask / bias buffers | non-trainable buffers | Not neurons; unchanged | |

**Shared parameters across token positions:** the same physical weight (e.g. `c_attn.weight[i,j]`) is activated at every position. Because state is indexed by `(module, element, batch sequence, position)`, position `t` sees only its own `S_{t−1}` and its own `B_{t−1}`. No cross-sequence sharing. For incremental generation with KV cache, only one new position is processed per call, and its state is read/written at that position; the cache stores past keys/values computed with past effective weights, which is correct for causality.

**Broadcasting:** `B_t` is a scalar per module/token/batch element and broadcasts over the whole parameter tensor `[..., D_out]`. `a_t` has shape `[batch, 1, D_in]`; `G_t = a_t.sum(dim=−1, keepdim=True)` → `[batch, 1, 1]`. `d_t` shape `[batch, 1, 1]`. Operation parameters `c_{j,o}` have the same shape as the corresponding parameter tensor and are learned per element (or per channel, configurable). All reductions are over input features only.

---

## 5. Trainable and non-trainable parameters

**Non-trainable / frozen:** all original GPT-2 parameters; tokenizer; causal mask; position ids; buffers. Checksummed.

**Trainable (new only):**
- `f_θ`, `g_θ`: distribution mean/spread heads (per module or shared, configurable); initialized so `μ` and `σ` are weight-dependent and `σ>0`.
- `q_θ`: direction logit (one per module; zero-init → `p=0.5`).
- `ψ_θ`: operation-pair logits (10 unordered pairs) and operation-order logits (2 per neuron) — concrete-parameterized with Gumbel-Softmax/straight-through.
- `c_{j,o}`: operation parameters, one per neuron per operation (5 possible; only the two selected are used, but parameters exist for all five).
- `α` (retention gate, if adopted), `λ` (bias attenuation, experimental), `ρ` (drift clamp, if learned).
- Optional small integration adapters if §12 Stage 1 is approved — not part of V1 default.

Parameter count is reported by the builder at implementation time; the spec does not invent a number.

---

## 6. Stochastic sampling specification

1. Seed: `torch.manual_seed`, `numpy`, and Python `random`; a per-run seed recorded in config. MPS deterministic algorithms are enabled where supported; nondeterminism from MPS is logged.
2. `a`: inverse-CDF truncated normal on `[-1,1]`; validate bounds in tests with tolerance `1e-6`.
3. `d`: Gumbel-Sigmoid / straight-through Bernoulli with exploration floor `ε`; `p` clipped to `[ε, 1−ε]`.
4. Pair and order: Gumbel-Softmax over 10 pairs and over 2 orders with temperature annealing; straight-through in forward, soft in backward.
5. All stochastic draws occur per token and per batch element; none are cached across tokens.
6. During evaluation, sampling remains stochastic (this is part of the architecture); a separate `deterministic=True` mode is available for reproducibility by fixing the RNG state, **not** by replacing distributions with their means.

---

## 7. Direction-selection specification

- Stage A: `q_θ ≡ 0`, `p = 0.5`, exact fair coin. Required as an ablation and as the initial state.
- Stage B: `p_t = sigmoid(q_θ(h_t))`, `q_θ` zero-initialized; gradients through `d_t` via straight-through estimator; entropy bonus `β·H(p_t)` and exploration floor `ε` to prevent collapse.
- Shared direction: one draw per module/token/batch element, applied to every neuron in that module. A model-wide single `d_t` is listed as an open alternative, not silently adopted.
- Logging: `p_t` histogram, fraction of `+1`, entropy, and `G_t` magnitude per step.

---

## 8. Numerical-stability analysis

| Hazard | Safeguard | Documented deviation |
|---|---|---|
| `a` outside `[−1,1]` | inverse-CDF truncated normal + assertion; clamp fallback | none |
| `|G| ≤ D` can be ≫ `|w|` (e.g. D=768 vs w≈0.02) | exact `G` by default; optional explicit `λ` attenuation; module-local scope; weight clamp `C` | any λ≠1 is a deviation and must be logged |
| inverse division by zero | `sign(w)/(|w|+ε)` | ε floor replaces exact `1/w` |
| `√w` for `w<0` | `sign(w)·√|w|` | signed sqrt replaces exact `√w` |
| exploding / vanishing `z` | clamp `z` to `[−C,C]`; penalty `κ·mean(z²)`; bounded `c` via softplus/tanh | clamp is a deviation from unconstrained ops |
| accumulation across tokens | reverse bias `R = S − B`; drift clamp `ρ`; optional gate `α` | see §2.7 open items |
| NaN/Inf | per-step `isfinite` check; replace offending element with `W_def`; increment counter | none |
| gradient instability | straight-through with clamped gradients; gradient clipping; fp32 state | none |
| mixed precision | dynamic state and all reductions fp32; cast to fp16/bf16 only for matmul if MPS supports it and finite checks pass | none |
| mask / padding | masked positions produce zero gradient and no state write | none |

Metrics to log: `max|z|`, `max|Δ|`, `|G|`, `p`, entropy, op/order frequencies, NaN count.

---

## 9. Training strategy (Stage 0 implemented; Stage 1 deferred)

- **Stage 0 (required first):** freeze all GPT-2 parameters. Train only new
  mechanisms with LM loss on a small fixed corpus plus knowledge-distillation
  KL against the frozen original model on the same inputs. This protects
  language capability while the dynamics are learned. **Implemented** in
  `src/dynamic_gpt2/training.py` (`Stage0Trainer`); KD is optional and off by
  default because the student base is reinitialized (see `spec/decisions.md`).
- **Stage 1 (optional, after Stage 0 evidence):** selectively unfreeze upper transformer blocks or adapters with a small LR; compare against Stage 0.
- **Loss:** `L = L_LM + β·H(p) + κ·stability_penalty + η·drift_penalty + τ·KD`.
- **Discrete decisions:** straight-through Gumbel-Softmax in V1; policy-gradient with a baseline held in reserve if estimator bias proves harmful. Stochasticity preserved with `ε` and entropy throughout.
- **Optimizer:** AdamW, LR schedule with warmup; exact hyperparameters remain a builder decision recorded in config, not invented here.
- **Baselines:** unmodified GPT-2 with identical seed/data/schedule. No superiority claim without the §10 table filled in.

---

## 10. Experiments and evaluation (required matrix)

Conditions: (1) original GPT-2; (2) collective layer only; (3) adaptive neurons only; (4) both; (5) random direction; (6) hybrid direction; (7) reset-and-retention on vs off; (8) reverse-bias handling on vs off; (9) fixed vs randomized operation order.

Metrics per condition: LM loss, perplexity, generation quality (human or held-out heuristic — criterion to be chosen), training stability curves, inference latency, peak memory, effective-weight distributions, `|G_t|`, direction probabilities, operation-pair frequencies, operation-order frequencies, dynamic-state evolution, sequence-length sensitivity, long-generation stability (e.g. 512+ tokens), NaN counts.

No condition is dropped to make results look better; ablations that are unstable are reported as unstable.

---

## 11. Incremental implementation plan (all steps executed; see the SDD ledger)

0. **Foundations (this turn):** install deps; create structure; approve this spec.
1. Synthetic network: weight-conditioned offset sampling; test both μ and σ depend on `w_j`; bounds test.
2. Per-token global-bias aggregator; test exact `Σa`, per-token recomputation, no prompt-wide sum.
3. Direction selector; test 50/50 init, shared direction, exploration floor.
4. Weight-preservation harness: checksum original params; assert unchanged after steps/generation.
5. State manager: reset, retrieve, reverse bias, reconstruct, retain; unit test each invariant from §2.8.
6. Adaptive neuron: two ops, order randomized per activation; numerical safeguards; tests for inv/sqrt domains.
7. Combine mechanisms in a small synthetic transformer; causal/batch/mask tests.
8. GPT-2 integration via modular wrappers; tied-embedding sharing rule; KV-cache compatibility test.
9. Stage 0 training harness + KD + logging; smoke run.
10. Stage 1 optional selective unfreeze.
11. Full experiment matrix §10 and report.

Each step is a separate reviewed task with tests before the next step.

---

## 12. Project structure (implemented V1)

```
spec/SPEC-dynamic-gpt2.md      this document (design source of truth)
spec/decisions.md              provisional calls answering §19 (not human approvals)
spec/SPEC-weight-range-override.md   human-authorized W_def deviation
configs/v1.yaml                default DynamicConfig values
src/dynamic_gpt2/
    config.py                  DynamicConfig
    distributions.py           StartingOffsetSampler
    collective.py              GlobalBiasAggregator, GlobalBiasDirectionSelector, CollectiveInputLayer
    operations.py              operation transforms, pair/order selectors
    state.py                   DynamicNeuronStateManager (§2.7 transition)
    modules.py                 DynamicParameterModule (functional_call wrapper)
    model.py                   DynamicGPT2Model (checkpoint + KV-cache decode)
    training.py                Stage0Trainer, set_seed, counters
    weight_range.py            checkpoint reinitialization helper
tests/unit/                    mechanism unit tests (python3 -m pytest -q)
scripts/build_uniform_gpt2.py  one-time checkpoint bootstrap
experiments/ablate.py          §10 ablation matrix runner (CLI)
experiments/smoke_full_generation.py  out-of-band 128-step full-checkpoint smoke
pyproject.toml                 dependencies and console-script entry points
```

Implemented module names: `StartingOffsetSampler`, `GlobalBiasAggregator`,
`GlobalBiasDirectionSelector`, `CollectiveInputLayer`, adaptive operation
transform and pair/order selectors, `DynamicNeuronStateManager`,
`DynamicParameterModule`, `DynamicGPT2Model`.

---

## 13. Commands (implemented)

```
python3 -m pip install -e ".[dev]"               # torch, transformers, PyYAML, pytest
dynamic-gpt2-build-checkpoint                    # one-time bootstrap (network)
python3 -m pytest -q
python3 -m pytest -q --cov=dynamic_gpt2
dynamic-gpt2-ablate --tiny --steps 2 --seed 0
dynamic-gpt2-smoke --max-steps 128 --time-budget 560 --device cpu
```

From an uninstalled checkout the same CLIs run as modules with
`PYTHONPATH=src python3 -m experiments.ablate ...` (and
`PYTHONPATH=src python3 scripts/build_uniform_gpt2.py`); see the README.

---

## 14. Code style (example of intended style)

```python
def transition(self, default, state, bias_prev, bias_now, ops, order, c):
    # Shapes: default, state, bias_prev, bias_now -> [batch, 1, *param_shape]
    recovered = state - bias_prev          # reverse previous global bias
    delta = (recovered - default).clamp(-self.rho, self.rho)
    working = default + delta              # reset from default, retain transformation
    effective = working + bias_now
    return self.apply_ops(effective, ops, order, c)  # -> new state z
```

Conventions: snake_case; explicit shape comments; no in-place ops on frozen parameters; every stochastic draw takes an explicit `generator`; every new tensor registered as a submodule parameter or buffer.

---

## 15. Testing strategy

- `pytest`, unit tests in `tests/unit/`, one file per module in §12.
- Required tests: weight checksum invariance; μ/σ weight dependence; offset bounds; `G=Σa`; shared direction; every-neuron participation; working-weight reset; state persistence; reverse-bias non-accumulation; op/order randomization; inverse/sqrt domain safety; NaN handling; causal mask; KV-cache; batch state independence; variable sequence lengths with masks.
- Coverage target: 100% of mathematical mechanisms; integration smoke test for generation.
- Reproducibility: same seed → identical sampled tensors on CPU; MPS nondeterminism documented.

---

## 16. Boundaries

- **Always:** preserve original weights; log stochastic statistics; run tests before proceeding to the next incremental step; document deviations.
- **Ask first:** changing the exact equations in §2; adding learnable scaling of `G_t`; unfreezing GPT-2 parameters; adding new dependencies beyond installed PyTorch/transformers/pytest; changing the experiment matrix.
- **Never:** overwrite or delete pretrained weights; silently drop inverse or sqrt; silently normalize `G_t`; share dynamic state across sequences; claim superiority without measured evidence.

---

## 17. Success criteria

1. Original GPT-2 parameter checksum unchanged after training and generation.
2. Every original scalar parameter has a dynamic state after initialization; none permanently static.
3. Per-token `G_t` recomputed; no prompt-wide bias in the primary path.
4. Reverse-bias test proves `B_t` is subtracted exactly once and does not accumulate.
5. Two operations applied in a freshly randomized order per activation, independently per neuron.
6. No NaN/Inf escapes a step; generation runs for 512+ tokens.
7. Causal masking, attention masks, KV cache, and batch-state independence pass tests.
8. Full §10 matrix produces a report; no superiority claim without it.

---

## 18. Out of scope (deferred, not silently included)

- Fine-tuning all GPT-2 parameters in V1.
- Replacing GPT-2 with another foundation model.
- Production serving/quantization of the dynamic mechanism.
- Making operation pairs fixed after training (kept as an ablation only).
- A model-wide single direction selector (kept as an unresolved alternative).
- Learned λ attenuation as default (experiment-only until approved).

---

## 19. Open questions (unresolved — your input required, not invented answers)

1. **How should an input neuron's "original trained weight" be defined for a 2-D weight matrix?** Options: row norm over outputs, column norm over inputs, or the individual weight element connecting that input to a canonical output. The offset distribution must be conditioned on a scalar `w_j`; the spec does not say which scalar.
2. **What is the scope of the shared direction `d_t`?** Per module instance (provisional here), per layer, or one decision for the whole model at token `t`?
3. **Should `G_t` be used at full magnitude (`λ=1`) even though `|G|` can reach `D` while weights are ~0.02?** This likely destabilizes training. An explicit `λ` is proposed as an experiment, but its default needs your decision.
4. ~~State reconstruction~~ **RESOLVED (human clarification 2026-11-28):** the model runs at its normal weights and learns a *shift* conditioned on the input. The retained state is therefore a shift relative to `W_def`, reconstructed as `W_def + Δ` with identity coefficient (α=1, no learned retention gate in V1). The two operations still execute on the effective weight; they produce the shifted weight used for that token. If you meant something narrower — e.g. *only* a learned additive delta with no transformed weight state — say so, because that would change §2.7.
5. **Should `B_t` be removed from `S_t` before or after the two operations?** Shown: state includes bias, removed at the next token. Alternative: state stores transformation-only weights.
6. **Do layer-norm weight/bias and embedding tables count as "neurons" for this mechanism?** Shown: yes for all affine parameters. Embedding state at 50k×768 is large; a restricted scope may be needed.
7. **How should tied `wte`/LM-head weights share one dynamic state?** Shown: single shared state; alternative: independent states with a tie after transformation.
8. **What exactly is `h_t` for the direction selector?** Shown: `[mean(X_t), G_t/D, ||X_t||₂]`; alternatives include hidden states or `G_t` only.
9. **Where should addition/subtraction parameter `c` come from?** Shown: input-derived `tanh(x_j)·s_j`; alternatives: learned constant per neuron, or a separate small network.
10. **Which discrete estimator for pair/order/direction in V1?** Shown: straight-through Gumbel-Softmax with entropy floor; alternative: REINFORCE with baseline.
11. **Should dynamic state be indexed by absolute position or by generation step when KV cache rolls?** Shown: absolute position, which bounds state to `n_positions`.
12. **What counts as "generation quality" for the comparison table?** Human eval, held-out likelihood, or a fixed heuristic benchmark needs your choice.

---

## 20. Approval gate — historical; V1 gate closed

This document was originally the pre-code deliverable. V1 has since been
implemented task-by-task against the plan in
`docs/superpowers/plans/2026-11-29-dynamic-gpt2.md`; the current state is
**implemented V1 with open questions remaining**. The gate now applies only to
changes beyond V1: changing the exact equations in §2, adopting a learned
`λ`, unfreezing checkpoint parameters, or changing the §10 matrix requires
explicit human approval. Any further provisional call must be recorded in
`spec/decisions.md` with a date and a reason — never attributed to the human.
