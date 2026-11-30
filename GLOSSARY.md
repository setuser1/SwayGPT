# SwayGPT

SwayGPT studies input-conditioned changes to a transformer's effective parameters while its stored parameters stay fixed.

## Language

**Reasoning**:
In SwayGPT, the per-token dynamic weight-shift neuron: the mechanism that rebuilds a neuron's effective weight from its frozen default, applies the token-local global bias and two operations, and retains the result as that neuron's state for the next token. This is a project-specific name for the mechanism, not a claim of human-like or general AI reasoning.
_Avoid_: thought shift, adaptive neuron, dynamic neuron

**Prompt Sentiment**:
In SwayGPT, the whole-tokenization valence computed once at the beginning of a prompt and applied to affine bias terms through the sentiment gate. It is not the per-token **Reasoning** mechanism.
_Avoid_: prompt reasoning, beginning input sentiment, sentiment

**Shift**:
The input-conditioned change applied to a default weight or bias during computation; the unit operated on by **Reasoning**.
_Avoid_: update, adjustment, delta
