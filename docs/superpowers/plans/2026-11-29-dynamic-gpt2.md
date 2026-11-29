# Dynamic GPT-2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Status (2026-11-29): COMPLETE.** Tasks 0–10 were implemented, reviewed and
committed. The checked boxes below are the historical task-by-task TDD record;
the authoritative per-task commits, review rounds, rulings and open waivers are
in the SDD ledger at `.superpowers/sdd/2026-11-29-dynamic-gpt2/progress.md`
(notably the 37/128-step real-checkpoint smoke waiver and the pending
post-skill lean-repo cleanup, which require human confirmation). The current
user-facing entry points are documented in `README.md`.

**Goal:** Implement the specified dynamic-neuron mechanisms on top of the human-authorized `[-20,20]` GPT-2 checkpoint, incrementally and test-first.

**Architecture:** Frozen parameter tensors stay as `W_def`; a per-module collective input layer samples weight-conditioned offsets and produces one token-local global bias with a shared learned direction; every parameter tensor is wrapped by a dynamic module that resets to `W_def`, reconstructs the retained bias-free shift, applies the token's bias, executes exactly two randomly ordered operations, uses the resulting effective weights for that module's forward pass, and retains the new state. State is Markov (previous token per batch sequence), not per-position history.

**Tech Stack:** Python 3.14, PyTorch 2.13 (MPS), transformers 5.24.1, pytest.

**Spec:** `spec/SPEC-dynamic-gpt2.md`, override `spec/SPEC-weight-range-override.md`, reviews in `docs/`.

## Global Constraints

- Foundation checkpoint: `models/gpt2-uniform20/` (all 124,439,808 parameters in `[-20,20]`, seed 0). Original `gpt2` weights are **not** the operating point; the override waived preservation/checksum/baseline-capability clauses.
- `W_def` = the frozen, loaded checkpoint parameters. No in-place writes to `W_def` anywhere; checksum asserted after every training step and generation.
- Every scalar parameter is a dynamic neuron after initialization. No permanently static neuron category.
- `G_t = Σ_j a_{tj}` exactly (λ=1 default); offsets in `[-1,1]`; both `μ` and `σ` depend on `w_j`.
- One shared direction per module/token/batch element; `p` initialized to 0.5; exploration floor `ε=0.05`.
- Exactly two distinct operations per neuron from {add, sub, mul, inv, sqrt}; order resampled every activation, independently per neuron.
- State transition: `reset→retrieve→R=S−B_prev→Δ=clip(R−W_def,−ρ,ρ)→W_def+Δ→+B_t→T2(T1(e))→S_t=z_t`.
- Buffers (attention mask, position ids) are never treated as neurons.
- Causal masking, attention masks, variable lengths, KV cache, and batch-sequence state independence must hold.
- All stochastic draws reproducible from an explicit seed; state/reductions in fp32.
- TDD: every new function has a test that was watched failing first; full `pytest` green before task handoff.
- Deviations from base spec are recorded in `spec/decisions.md` as **our calls**, never presented as human decisions.

## Provisional calls for open questions (record in `spec/decisions.md` before Task 1)

- Q1: for tensor `P`, input neurons are indices of the last dim; `w_j = RMS(P[..., j])`. Embeddings use row-wise RMS; LN uses its 1-D weight directly.
- Q2: direction scope = per module instance. Q3: λ=1, exposed but off. Q5: state includes bias; reverse at next token.
- Q6: LN weight/bias and embeddings included (all affine parameters).
- Q8: `h_t = [mean(X_t), G_t/D, ||X_t||₂]`. Q9: add/sub `c = tanh(X_j)·s_j` with learned `s_j`.
- Q10: straight-through Gumbel-Softmax with entropy bonus. Q11: state is Markov per batch sequence (previous token only), not per absolute position.
- Q12: "generation quality" = held-out LM loss plus a fixed prompt-completion smoke test; human eval deferred.
- KD from original GPT-2 is optional and **off** by default because the student base is random; LM loss is primary. Document this in `spec/decisions.md`.

## Review Focus

- **Zero/constant parameters in the reinitialized checkpoint:** some LN or bias tensors may be near zero; inverse must not blow up. Pinned by Task 5 inverse-domain test.
- **Tied `wte`/LM-head storage:** must have one dynamic state, not two. Pinned by Task 8 tying test.
- **Masked/padded positions:** must not write dynamic state or produce gradient. Pinned by Task 8 mask test.
- **KV-cache incremental decode:** effective weights at step `t` must not depend on future tokens. Pinned by Task 9 causal/KV test.
- **State drift over long generation:** reverse-bias must prevent accumulation. Pinned by Task 7 reverse-bias test and Task 9 128-step smoke test.

## File Structure

```
spec/decisions.md                         provisional calls (created Task 0)
src/dynamic_gpt2/config.py                DynamicConfig dataclass
src/dynamic_gpt2/distributions.py         StartingOffsetSampler
src/dynamic_gpt2/collective.py            GlobalBiasAggregator, GlobalBiasDirectionSelector, CollectiveInputLayer
src/dynamic_gpt2/operations.py            OperationPairSelector, OperationOrderSelector, DynamicWeightTransformer
src/dynamic_gpt2/state.py                 DynamicNeuronStateManager
src/dynamic_gpt2/modules.py               DynamicParameterModule (wraps one nn.Module)
src/dynamic_gpt2/model.py                 DynamicGPT2Model
tests/unit/test_*.py                      one file per module above
configs/v1.yaml                           default config
experiments/ablate.py                     §10 matrix runner (Task 10)
```

---

### Task 0: Record decisions and config

**Files:** Create `spec/decisions.md`, `src/dynamic_gpt2/config.py`, `configs/v1.yaml`; Test `tests/unit/test_config.py`.

**Interfaces:** Produces `DynamicConfig` with fields: `low=-1.0, high=1.0, sigma_min=0.01, sigma_max=0.5, k_mu=1.0, k_sigma=1.0, epsilon=0.05, entropy_beta=0.01, rho=1.0, weight_clamp=1000.0, inverse_eps=1e-6, temperature=1.0, temperature_min=0.1, seed=0, lambda_bias=1.0, enable_kd=False`.

- [x] **Step 1: Write failing test** asserting `DynamicConfig().epsilon == 0.05` and `from_yaml`/`to_dict` round-trip.
- [x] **Step 2:** `pytest tests/unit/test_config.py -v` → FAIL (module missing).
- [x] **Step 3:** Implement dataclass + `to_dict`/`from_yaml` in `config.py`; write `configs/v1.yaml` matching defaults.
- [x] **Step 4:** `pytest tests/unit/test_config.py -v` → PASS.
- [x] **Step 5:** Commit.

### Task 1: Weight-conditioned starting-offset sampler

**Files:** Create `src/dynamic_gpt2/distributions.py`; Test `tests/unit/test_distributions.py`.

**Interfaces:** Consumes `DynamicConfig`. Produces `StartingOffsetSampler(config)` with `sample(weight_stat: Tensor, batch: int) -> Tensor` returning `a` shape `[batch, D]` in `[-1,1]`, and `statistics(w) -> (mu, sigma)`.

- [x] **Step 1:** Tests: bounds; `mu` differs for w=0.01 vs w=10; `sigma` differs; same seed reproducible; both means finite.
- [x] **Step 2:** Run → FAIL.
- [x] **Step 3:** Implement `mu=tanh(k_mu*w)`, `sigma=σ_min+(σ_max−σ_min)·sigmoid(k_sigma·|w|)`, inverse-CDF truncated normal `Normal(mu,sigma).cdf` bounds, CPU generator seeded, `.to(device)`.
- [x] **Step 4:** `pytest tests/unit/test_distributions.py -v` → PASS.
- [x] **Step 5:** Commit.

### Task 2: Global bias aggregator

**Files:** Create `collective.py` (aggregator only); Test `tests/unit/test_collective_bias.py`.

**Interfaces:** Produces `GlobalBiasAggregator(lambda_bias: float)` with `forward(a: Tensor) -> Tensor` summing last dim, shape `[batch, 1]`, exact `λ·Σa`.

- [x] **Step 1:** Test `a=[[0.5,-0.25,0.75]]` → `1.0`; test per-token recomputation with two successive calls giving different results; test no accumulation.
- [x] **Step 2:** Run → FAIL.
- [x] **Step 3:** Implement sum + optional λ multiply (default 1.0).
- [x] **Step 4:** PASS; commit.

### Task 3: Direction selector

**Files:** Modify `collective.py`; Test `tests/unit/test_direction.py`.

**Interfaces:** Produces `GlobalBiasDirectionSelector(config)` with `forward(h: Tensor) -> (d, p)` where `d ∈ {-1,+1}` shape `[batch,1]`, `p` shape `[batch,1]`; `q` zero-initialized; straight-through Gumbel-Sigmoid; `p` clipped to `[ε,1−ε]`.

- [x] **Step 1:** Tests: initial mean `p≈0.5` over 2000 samples; `d` values only ±1; exploration floor; shared within a batch row.
- [x] **Step 2:** Run → FAIL.
- [x] **Step 3:** Implement module with `q` parameter zero-init, sample `u~Uniform`, `d=sign(2·sigmoid((logit+gumbel)/τ)−1)` straight-through.
- [x] **Step 4:** PASS; commit.

### Task 4: Collective input layer composition

**Files:** Modify `collective.py`; Test `tests/unit/test_collective_layer.py`.

**Interfaces:** `CollectiveInputLayer(config, input_width, weight_stat)` composes Tasks 1–3; `forward(x: Tensor) -> (G, d, B, a)` with `a [batch,D]`, `G [batch,1]`, `d [batch,1]`, `B [batch,1]`.

- [x] **Step 1:** Tests: `B == d*G`; no cross-token reuse; masked positions produce zero `a` (test with `mask` argument).
- [x] **Step 2:** Run → FAIL.
- [x] **Step 3:** Implement composition; add optional `mask` that multiplies `a` by mask and returns zeros for masked rows.
- [x] **Step 4:** PASS; commit.

### Task 5: Operations and numerical safeguards

**Files:** Create `operations.py` (transformer only); Test `tests/unit/test_operations.py`.

**Interfaces:** Produces `DynamicWeightTransformer(config, shape)` with `apply(e, pair, order, c) -> z` and `operation_c` Parameters for all five ops. Supports ops: add, sub, mul, inv, sqrt with safeguards `sign(w)/(|w|+eps)` and `sign(w)*sqrt(|w|)`.

- [x] **Step 1:** Tests: each op alone matches formula with documented safeguards; inv at w=0 finite; sqrt at w<0 real; two ops applied in given order differ from reversed order; exactly two applied.
- [x] **Step 2:** Run → FAIL.
- [x] **Step 3:** Implement `apply` dispatch using `inverse_eps` and clamp `z` to `[−weight_clamp, weight_clamp]` from `DynamicConfig`; return z.
- [x] **Step 4:** PASS; commit.

### Task 6: Pair and order selectors

**Files:** Modify `operations.py`; Test `tests/unit/test_selectors.py`.

**Interfaces:** Produces `OperationPairSelector(config, shape)` returning pair indices `[n_params,2]` and `OperationOrderSelector(config, shape)` returning order indices `[batch,n_params,2]`, both straight-through Gumbel-Softmax; order resampled every call.

- [x] **Step 1:** Tests: 10 possible pairs; no duplicate op in pair; order changes across calls with fixed seed offset; frequencies roughly uniform over 500 samples.
- [x] **Step 2:** Run → FAIL.
- [x] **Step 3:** Implement logits and sampling; pair logits shape `[*shape, 10]`; order logits shape `[batch,*shape,2]`.
- [x] **Step 4:** PASS; commit.

### Task 7: State manager and exact transition

**Files:** Create `state.py`; Test `tests/unit/test_state.py`.

**Interfaces:** `DynamicNeuronStateManager(config, shape)` holds `S` and `B_prev` buffers shaped `[batch,*shape]`; `transition(default, S, B_prev, B_now, transform_fn, pair, order, c, mask) -> z` implementing §2.7 exactly, returning new z; `step()` commits `S=z, B_prev=B_now`.

- [x] **Step 1:** Tests: reset to default when state equals default; reverse-bias removes exactly `B_prev`; no accumulation over 3 steps; drift clamp ρ; masked rows unchanged; retention survives boundary.
- [x] **Step 2:** Run → FAIL.
- [x] **Step 3:** Implement transition + commit; assert shapes/broadcast `[batch,1,...,1]` for B.
- [x] **Step 4:** PASS; commit.

### Task 8: Dynamic parameter module wrapper

**Files:** Create `modules.py`; Test `tests/unit/test_modules.py`.

**Interfaces:** `DynamicParameterModule(module, config)` wraps any `nn.Module` with parameters; `forward(*args, **kwargs)` uses effective weights computed by Tasks 1–7 and delegates to the original module via `torch.func.functional_call` (or a temporary weight swap guarded by no_grad and restored); exposes `frozen_checksum()`.

- [x] **Step 1:** Tests: wrapped Linear output differs from original after one step; original parameter checksum unchanged; every parameter element has a state after first call (no permanently static neuron); tied parameter wrapper shared; mask with padded row does not change its state; repeated calls independent per batch row.
- [x] **Step 2:** Run → FAIL.
- [x] **Step 3:** Implement wrapper using `functional_call` with a dict of effective params; state keyed per batch row; collect input signals from the module's input tensor last dim.
- [x] **Step 4:** PASS; commit.

### Task 9: GPT-2 model integration

**Files:** Create `model.py`; Test `tests/unit/test_model.py`.

**Interfaces:** `DynamicGPT2Model(config, checkpoint="models/gpt2-uniform20")` wraps every applicable `GPT2LMHeadModel` module (embeddings, LN, Conv1D attention/MLP); `forward(input_ids, attention_mask=None, labels=None)` returns standard loss/logits; `generate(...)` works with KV cache one token at a time; `parameter_checksum()` returns frozen checksum.

- [x] **Step 1:** Tests: loads checkpoint; checksum unchanged after forward and backward; causal mask respects future tokens (compare logits with truncated sequence); attention-mask padded rows do not change state; 128-step generation finite; batch rows state-independent.
- [x] **Step 2:** Run → FAIL.
- [x] **Step 3:** Implement model wrapping and generation loop; freeze base params; route `inputs_embeds` through dynamic embeddings; preserve `model.config`.
- [x] **Step 4:** PASS; commit.

### Task 10: Training harness and ablation runner

**Files:** Create `experiments/ablate.py`, `src/dynamic_gpt2/training.py`; Test `tests/unit/test_training.py`.

**Interfaces:** `Stage0Trainer(model, config)` with `step(batch)` computing `L_LM + β·H(p) + κ·mean(z²)+η·drift`; `ablate.py` toggles: collective-only, adaptive-only, both, random vs hybrid direction, retention on/off, reverse-bias on/off, fixed vs random order.

- [x] **Step 1:** Tests: loss finite on a tiny batch; KL optional off by default; each ablation flag changes exactly one mechanism; logging counters present.
- [x] **Step 2:** Run → FAIL.
- [x] **Step 3:** Implement trainer + ablation config matrix; write metrics to `experiments/results/` with seed and config.
- [x] **Step 4:** PASS; commit.

---

## Final verification

- `python3 -m pytest` fully green.
- `python3 -m pytest -q --cov=src/dynamic_gpt2` shows every mechanism module covered.
- `python3 -c "from dynamic_gpt2.model import DynamicGPT2Model; DynamicGPT2Model(DynamicConfig())"` loads.
- `spec/decisions.md` lists every provisional call; no open question is presented as human-approved.
