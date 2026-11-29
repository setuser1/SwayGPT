# Spec Delta: Weight-range override — V1

Status: **implemented** (human override approved 2026-11-28; built 2026-11-29). Variant A selected by the human: every unique parameter reinitialized from `Uniform(-20, 20)`.

This delta supersedes selected clauses of `SPEC-dynamic-gpt2.md`. It is intentionally a small, reviewable change record: the base spec still describes the intended architecture; this delta records what the human has authorized us to violate.

## Objective

Make every weight and bias of the provided GPT-2 model lie in `[-20, 20]`, so that the magnitude of `W_def` is comparable to the proposed shifts.

## Current behavior (base spec)

- §0.3 / §1 / §16: original pretrained parameters are frozen, unchanged, recoverable, checksummed.
- §2.3: `w_j` is derived from the original trained weight; `μ_θ`, `σ_θ` depend on it.
- §8: `|G| ≫ |w|` is handled on the shift side (`λ`, module-local scope, weight clamp), not by rewriting `W_def`.
- §17.1: original parameter checksum must be unchanged.

## New behavior (human override)

1. The pretrained weights are transformed at load so every parameter value lies in `[-20, 20]`. The chosen transform must be named and recorded in config before execution.
2. The checksum-invariant success criterion is **waived** for this override. `W_def` now means the transformed tensor; the original pretrained tensor is retained only as a separate reference copy if recoverability is still desired.
3. Language-capability preservation is **waived** as a gate for this variant. Measured degradation must still be reported, not hidden.
4. All other clauses of the base spec remain in force: reset-and-retention, two randomized operations, reverse-bias handling, per-token bias, causal/batched/KV-cache compatibility, numerical-stability safeguards, and the requirement to document deviations.
5. Because `w_j` changes, the offset distributions, global bias, direction features, and operation-param calibration all change with it. This delta explicitly acknowledges that coupling.

## Success criteria

- Every parameter of the loaded model satisfies `min ≥ -20` and `max ≤ 20` (asserted in code).
- The chosen transform, its parameters, and its effect on LM loss are recorded.
- The original pretrained reference copy/checksum is preserved separately if recoverability is requested.
- No dynamic mechanism from the base spec is removed.

## Boundaries (delta only; all other base boundaries inherit)

- **Ask first:** switching transform variant; unfreezing parameters; changing `G_t` equations.
- **Never:** claim the result preserves GPT-2 language capability without measured evidence; silently drop inverse/sqrt; silently normalize `G_t`.

## Evidence recorded before approval

| Variant | LM loss (fixed sentence) | Range outcome |
|---|---|---|
| Original gpt2 | 4.5258 | min -11.05, max 17.42 — already inside `[-20,20]` |
| Clamp to `[-20,20]` | 4.5258 | no-op |
| Global affine rescale to max_abs=20 | 5.3226 | scale ≈1.148× |
| Reinitialize `Uniform(-20,20)` | 22997.9941 | in range, language destroyed |

## Cross-model review (Codex `gpt-6-luna`, medium reasoning, read-only)

Run with the exact command confirmed by the human. Findings, reconciled against this artifact:

1. **Valid + actionable:** the three options do not satisfy the base contract; the override must explicitly name each waived clause (done above) and record the deviation rule (done: "Never claim preservation without measurement").
2. **Valid + actionable:** "observed range" is undefined. The chosen variant must state **global vs per-tensor** mapping, handling of constant tensors (LN bias zeros, LN weight ones), and outlier sensitivity. Added as a required field of the variant decision below.
3. **Valid + actionable:** recoverability needs an operational definition. Added: if recovery is desired, the original checkpoint must be retained separately; the transform parameters must be persisted; lossless recovery under reduced precision is not guaranteed.
4. **Valid + actionable:** a parameter bound does not bound activations, `B_t`, attention logits, or accumulated dynamic offsets. Added: the override does **not** claim numerical stability; base-spec §8 safeguards remain mandatory.
5. **Valid + trade-off:** bounding static weights does not fix the shift-magnitude mismatch by itself. Accepted knowingly: the human has overridden the preservation clause; `λ` attenuation (base spec Open Q3) remains available but is not a substitute for this override.
6. **Contract misread (from the reviewer's side):** the review artifact did not include the dynamic-mechanism definitions, so it could not verify those clauses. Not a defect in this delta — the base spec §2 holds them; this delta changes only `W_def`.

Stop condition met: two independent adversarial reviews produced consistent substantive findings, all classified above; the human decision to override stands.

## Implemented variant (human choice)

**(A) reinitialize** every unique parameter from `Uniform(-20,20)`.

Implementation record:
- Transform: independent `Uniform(-20,20)` per unique parameter tensor, seed 0, CPU generator, in-place `copy_` into fp32 parameters. Tied `wte`/LM-head storage sampled once (148 unique tensors, 124,439,808 parameters).
- Runs **once** in `scripts/build_uniform_gpt2.py`; the resulting checkpoint is saved to `models/gpt2-uniform20/`. It is not reapplied on every load.
- Buffers (causal mask, position ids) untouched.
- Effective weights after `B_t` and the two operations are **not** bounded by this transform — base spec does not require it; §8 safeguards remain mandatory.
- Original checkpoint remains recoverable via `from_pretrained("gpt2")`; source checksum recorded in `models/gpt2-uniform20/override-metadata.json`. No separate local reference copy was stored (recoverability was waived).
- Verified after reload: min −20.000000, max 19.999998; all parameters inside `[-20,20]`.
- Measured LM loss on the fixed sentence: baseline 4.5258 → transformed 22997.9941 (language capability destroyed, as acknowledged in the override).
