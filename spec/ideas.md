# Proposed ideas (not approved, not implemented)

## Sentiment via prompt-wide global bias applied to biases

Human proposal (2026-11-28, verbatim intent): "allow such architecture to have sentiment by tokenizing everything as a whole and using the global bias idea to adjust biases to the actual bias and not the weight so it has sentiment."

Human clarification (2026-11-28): the **old global-bias method stays exactly as specified** — it shifts the weight of every neuron per token. The new idea is **additional**, not a replacement.

Open issues before this can become a spec delta:
- The current spec requires the global bias to be recomputed **per token** and to modify **weights** (`w' = w + dG`). The proposed *additional* pathway applies a whole-tokenization bias to **bias terms** instead, so it is a separate mechanism that must coexist without altering §2.4, §2.6 or §2.7.
- "Sentiment" is undefined as an architectural quantity: learned valence signal, sentiment-classification output, or a bias-term polarity.
- No training signal or evaluation criterion has been specified.

Human choice (2026-11-28): **Separate additive pathway** — a new module computes one bias over the full tokenization and applies it only to bias parameters behind a learned gate; the §2 weight dynamics are untouched.

Still unresolved: the operational definition of "sentiment" (learned valence signal vs. sentiment-classification capability), its training signal, and its evaluation criterion. Do not write a spec delta until those are answered.

Status: design shape chosen, no code or spec delta yet. Current plan execution (Tasks 0–5) is unaffected.

## External research context (reported by GPT-6, 2026-11-29, unverified here)

- Transformer² adaptive weight adjustments gave modest, task-dependent gains (example: Llama 3 8B MATH 24.54 → 25.47 in a few-shot setup); other adaptation settings scored below baseline.
- Strongest results used task-specific examples and a search process; simpler approaches added an inference pass without reliable gains.
- Those methods select/combine adjustments learned in advance; they do not create new abilities from nothing.
- Relevance to this project: our mechanism differs (per-token stochastic weight-conditioned shifts, no task-example search), so these results cannot be assumed to transfer. They reinforce the requirement to measure, not claim, improvements in the §10 ablation matrix.

## Iteration strategy for testing adaptive-AI benefits (human direction, 2026-11-29)

The human wants multiple adaptive methods compared, not a single configuration declared a win. Planned comparison axes (extensions of base spec §10; none implemented yet):
1. Baselines and ablations: unmodified foundation model; collective-only; adaptive-neurons-only; both; random vs hybrid direction; retention on/off; reverse-bias on/off; fixed vs randomized operation order.
2. Mechanism variants: offset distribution family (truncated normal vs bounded uniform/beta); lambda attenuation sweep; operation-pair policies; learned vs fixed direction gate; state-retention gate.
3. Additive sentiment pathway on/off once its definition is settled (see `SPEC-sentiment-additive.md`).
4. External-method comparator: a Transformer²-style select/combine pre-learned adjustments approach, to distinguish on-the-fly modulation from search-based adaptation.
5. Evaluation discipline: matched parameter count AND matched inference compute/memory; multiple seeds; held-out LM loss/perplexity; reasoning benchmarks if any "intelligence" claim is made; report negative and unstable results alongside positive ones.

No superiority claim is valid until this matrix produces evidence.

## Comparison visualizer (planned, not built)

Human direction (2026-11-29): build a visualizer showing how the dynamic architecture compares with original GPT-2 and locally installed models (`huihui-qwen3.5-9b-abliterated`, `gemma4:e4b-mlx`, plus others). Requirements when built:
- Compare at matched inference compute/memory as well as parameter count; label model sizes explicitly.
- Show LM loss/perplexity, latency, memory, and any reasoning metric with multiple seeds and uncertainty.
- Include the ablation variants from the iteration matrix, not just one dynamic config.
- Mark "not yet trained" states honestly; do not render placeholder or empty charts.
- Deliver as a standalone canvas artifact (`.canvas.tsx`) once real evaluation data exists.

Status: planned. No data or canvas yet because the dynamic model is untrained.

## Training-data plan (human direction, 2026-11-29)

- Train the dynamic architecture afterwards on data from Kaggle and other sources.
- Human describes the result as "a fine-tuned retrained GPT-2".
- Important correction to record: the current foundation checkpoint (`models/gpt2-uniform20/`) was randomly reinitialized by the approved Variant A override, so training from it is training from random weights, **not** fine-tuning the original pretrained GPT-2. Original GPT-2 remains available from Hugging Face if the human later wants true fine-tuning.
- Requirements before training: dataset licensing/terms review, deduplication, contamination check against evaluation sets, fixed held-out split, GPT-2 tokenizer, seed/multi-seed logging, and the §10 ablation matrix at matched compute/memory.
- Stage 0 (freeze base parameters, train new mechanisms only) is planned in the base spec; with a random base this may be insufficient — record results honestly and revisit if loss does not decrease.
