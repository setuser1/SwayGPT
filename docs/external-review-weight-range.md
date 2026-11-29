# Manual external review unit — weight range override

Paste everything below this line into another model. Do not add your own conclusion first.

---

Adversarial review. Find what is wrong with this artifact.
Assume the author is overconfident. Look for:
- Unstated assumptions
- Edge cases not handled
- Hidden coupling or shared state
- Ways the contract could be violated
- Existing conventions this might break
- Failure modes under unexpected input

Do NOT validate. Do NOT summarize. Find issues, or state explicitly that you cannot find any after thorough examination.

ARTIFACT:
Proposal: change an experimental Dynamic GPT-2 specification so that every weight and bias of the provided pretrained GPT-2 model is made to lie in the range [-20, 20]. Motivation: GPT-2 weights are around 0.01-0.05, while the proposed per-token global bias is the sum of offsets bounded in [-1, 1] across 768+ input neurons, so shifts are much larger than weights and numerically unusable. The implementation options under consideration are (a) reinitialize all model parameters from Uniform(-20, 20) at load, (b) affinely rescale every pretrained parameter so the observed range maps into [-20, 20], or (c) clamp all parameters into [-20, 20]. The dynamic mechanisms (per-token global bias, two randomized operations per neuron, reset-and-retention with reverse-bias handling) remain as previously specified.

CONTRACT:
The original pretrained GPT-2 parameters must remain unchanged and recoverable. GPT-2 language capability must be preserved at baseline. All dynamic mechanisms must remain faithful to their specification: default reset, retained state, reverse global-bias handling, exactly two operations per neuron with randomized order, per-token bias recomputation, numerical stability, causal/batched/KV-cache compatibility. Any deviation must be documented explicitly, never silently introduced. The foundation model must remain GPT-2.

---

Supporting measurement already obtained (include only if you want the reviewer to see it; it is evidence, not a conclusion):
- Original gpt2 parameter range: min -11.05045, max 17.41932, max_abs 17.41932 — already inside [-20, 20].
- Mean token cross-entropy on a fixed sentence: baseline 4.5258; Uniform(-20,20) reinit 22997.9941; affine rescale by global max_abs factor ~1.148 to max_abs=20 gives 5.3226.
