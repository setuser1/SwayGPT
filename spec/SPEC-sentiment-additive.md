# Spec Delta: Additive Sentiment Pathway — proposed V1

Status: **approved for implementation** (2026-11-29). Human decisions: (1) separate additive pathway; (2) "sentiment" means **both** — a learned valence signal that shifts bias terms **and** an auxiliary sentiment-classification capability trained with labels. Every definition still marked **our call (provisional)** is a builder choice, not a human decision. Open questions in §9 that were not explicitly answered remain open.

Base spec: `spec/SPEC-dynamic-gpt2.md`. Idea record: `spec/ideas.md`.

## 1. Objective

Add a second, independent pathway that gives the architecture an input-conditioned valence ("sentiment") by adjusting **bias terms** with a bias computed over the **whole tokenization**. It must not replace or alter the existing per-token global-bias weight shift from base spec §2.

## 2. Invariant from human clarification

The old global-bias method stays exactly as specified: for every token, `G_t = Σ_j a_tj` and `w' = w + d_t G_t` on every neuron's weight. The sentiment pathway is **additional**, touches bias parameters only, and is gated so it can be disabled cleanly.

## 3. Current behavior

Base spec §2.4/§2.6 apply `G_t` to weights. Bias terms have no collective treatment. No prompt-wide bias exists in the primary path (§7).

## 4. New behavior (provisional definitions)

### 4.1 Scope
- Input: the complete tokenization `T = [t_1, ..., t_N]` for one sequence (whole prompt, not per token).
- Target: every affine bias parameter `b` in the model (Conv1D/Linear biases, LayerNorm biases). Embedding tables have no bias term and are untouched by this pathway.
- Existing weight dynamics are untouched.

### 4.2 Whole-tokenization bias
For each bias parameter element `j`:

```
c_j = f_phi(b_j)            # our call: tanh(k * b_j), bounded
s_j = g_phi(b_j)            # our call: sigma_min + (sigma_max-sigma_min)*sigmoid(k*|b_j|)
v_j ~ TruncatedNormal(c_j, s_j^2, -1, 1)     # sampled once per sequence
S = Σ_j v_j                                  # one scalar per sequence
```

`S` is computed once from the whole tokenization, not per token. It is never mixed with `G_t`.

### 4.3 Valence and direction (our call, provisional)
"Sentiment" becomes a learned scalar valence `v ∈ [-1,1]` per sequence:
- `h_sent` = pooled representation of the whole tokenization (our call: mean of final-layer hidden states over valid tokens).
- `v = tanh(q_phi(h_sent))`, `q_phi` zero-initialized so `v ≈ 0` at start.
- Effective sentiment bias: `B_sent = v * |S|`, sign carried by `v`.
- One shared valence per sequence (not per neuron), analogous to the shared direction rule in base spec §8.

### 4.4 Application to biases
```
b' = b + alpha_phi * B_sent
```
`alpha_phi` is a learned gate initialized to 0 so the pathway starts as identity and cannot destabilize the base model. Bias parameters remain frozen copies; `b'` is the effective bias used by the forward pass, never written back to `b`.

### 4.5 Interaction with reset-and-retention
The sentiment pathway is **stateless across tokens** within a sequence: `S` and `v` are computed once at sequence start and held fixed. It does not participate in base spec §2.7 reverse-bias bookkeeping, because `B_sent` is applied to biases, not weights, and is not accumulated.

## 5. Trainable parameters (new only)
- `f_phi`, `g_phi`: bias-conditioned distribution mean/spread (weight statistic now a bias statistic).
- `q_phi`: valence readout (zero-init).
- `alpha_phi`: gate (zero-init).
- No changes to base-spec trainable parameters.

## 6. Training signal (our call, provisional)
LM loss alone does not teach valence. Proposed:
- Add a sentiment-classification auxiliary head on `h_sent`, trained on labeled sentiment data if available.
- If no labels exist: use a fixed lexicon/weak-supervision seed, recorded as a documented deviation.
- Total loss: `L = L_LM + beta * L_sent + base-spec regularizers`.
- `alpha_phi` stays frozen for the first N steps, then unfreezes, to protect language capability.

## 7. Evaluation
- Base §10 matrix must be rerun with sentiment pathway on/off.
- New metrics: valence distribution, `B_sent` magnitude, sentiment-classification accuracy (if labels exist), effect on LM loss, and whether gated-off sentiment reproduces base-spec results bit-for-bit.

## 8. Numerical stability
- `v` bounded by tanh; `|S|` bounded by sequence length times 1 (whole-tokenization sum can be large) — require explicit attenuation `lambda_sent` (our call: `1/N`), documented as a deviation.
- Biases are fp32; clamp effective bias to `[-weight_clamp, weight_clamp]` from `DynamicConfig`.
- Gate `alpha_phi` bounded via sigmoid/tanh to prevent runaway shifts.

## 9. Open questions requiring the human

1. **What does "sentiment" mean operationally?** A learned valence signal that shifts biases (as proposed here), an actual sentiment-classification capability, or something else?
2. **What training signal is available?** Labeled sentiment data, weak supervision, or LM loss only?
3. **Whole-tokenization unit:** a single sequence, a document chunk, or the entire training corpus?
4. **Should the sentiment direction use the same shared ± rule as §8, or a continuous valence as proposed?**
5. **Should the auxiliary sentiment head exist at all, or should valence be derived only from `G_t`-style offsets?**

## 10. Boundaries
- Always: leave base spec §2 weight dynamics untouched; document deviations; keep original checkpoint recoverable.
- Ask first: changing base §2 equations; adding labeled-data dependencies; any non-unit attenuation default.
- Never: silently replace the per-token weight global bias with the sentiment pathway; claim sentiment capability without evaluation.
