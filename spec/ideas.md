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
