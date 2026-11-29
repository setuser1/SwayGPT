# DynamTransform

Experimental dynamic-neuron architecture on GPT-2.

**Status:** specification + human-authorized weight-range override implemented.

- Full design + mathematical specification: `spec/SPEC-dynamic-gpt2.md` (open questions in §19).
- Weight-range override record: `spec/SPEC-weight-range-override.md`.
- Reinitialized checkpoint: `models/gpt2-uniform20/` (all 124,439,808 parameters in `[-20,20]`; baseline language capability intentionally destroyed).
- Builder: `scripts/build_uniform_gpt2.py`; tests: `tests/unit/test_weight_range.py`.

Environment: Python 3.14, PyTorch 2.13 (MPS), transformers 5.24.1. Run `python3 -m pytest` from this directory.
