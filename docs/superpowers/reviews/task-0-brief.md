### Task 0: Record decisions and config

**Files:** Create `spec/decisions.md`, `src/dynamic_gpt2/config.py`, `configs/v1.yaml`; Test `tests/unit/test_config.py`.

**Interfaces:** Produces `DynamicConfig` with fields: `low=-1.0, high=1.0, sigma_min=0.01, sigma_max=0.5, k_mu=1.0, k_sigma=1.0, epsilon=0.05, entropy_beta=0.01, rho=1.0, weight_clamp=1000.0, inverse_eps=1e-6, temperature=1.0, temperature_min=0.1, seed=0, lambda_bias=1.0, enable_kd=False`.

- [ ] **Step 1: Write failing test** asserting `DynamicConfig().epsilon == 0.05` and `from_yaml`/`to_dict` round-trip.
- [ ] **Step 2:** `pytest tests/unit/test_config.py -v` → FAIL (module missing).
- [ ] **Step 3:** Implement dataclass + `to_dict`/`from_yaml` in `config.py`; write `configs/v1.yaml` matching defaults.
- [ ] **Step 4:** `pytest tests/unit/test_config.py -v` → PASS.
- [ ] **Step 5:** Commit.

