# SDD ledger — plan: docs/superpowers/plans/2026-11-29-dynamic-gpt2.md

Execution mode: subagent-driven, **no git repository** (human instruction). Progress is tracked by this ledger and by file snapshots under `docs/superpowers/reviews/`. No commits are created.

## Pre-flight conflict scan

| Pair / task | What one produces vs what the other consumes | Finding |
|---|---|---|
| Task 0 ↔ Tasks 1–10 | `DynamicConfig` fields consumed by all later tasks | Added `weight_clamp`, `inverse_eps` to Task 0 after self-review; all references consistent. |
| Task 1 ↔ Task 4 | `sample(weight_stat,batch)->[batch,D]` consumed by collective layer | Consistent. |
| Task 2 ↔ Task 4 | `forward(a)->[batch,1]` consumed by collective layer | Consistent. |
| Task 3 ↔ Task 4 | `forward(h)->(d,p)` consumed by collective layer | Consistent. |
| Task 4 ↔ Task 8 | `(G,d,B,a)` consumed by wrapper | Consistent; wrapper takes `x` and optional mask. |
| Task 5 ↔ Task 7 | `apply(e,pair,order,c)->z` used as `transform_fn` | Ruling: `transform_fn` is a closure over `apply` with task-selected pair/order/c. |
| Task 6 ↔ Tasks 7–8 | pair `[*shape,2]`, order `[batch,*shape,2]` | Consistent. |
| Task 7 ↔ Task 8 | `transition(...)->z`, `step()` commits | Consistent. |
| Task 8 ↔ Task 9 | wrapper applied to every GPT-2 parameter module | Consistent. |
| Task 9 ↔ Task 10 | model exposes `forward`, `parameter_checksum` | Consistent. |
| Task 0 self | tests assert defaults; yaml must match | Consistent after edit. |
| Task 5 self | tests require inv/sqrt safeguards; config supplies `inverse_eps`, `weight_clamp` | Consistent after edit. |
| Task 8 self | test asserting every parameter has a state requires wrapper to allocate state for all params | Ruling: wrapper allocates state buffers at construction, not lazily. |

Rulings:
- `transform_fn` in Task 7 = closure over `DynamicWeightTransformer.apply` with pair/order/c from Task 6 — no signature change needed.
- Wrapper state buffers allocated eagerly so the "every neuron participates" test is meaningful.
- No git commits: review packages are `diff -ru` snapshots of files touched by each task.

## Task progress

(no tasks completed yet)
