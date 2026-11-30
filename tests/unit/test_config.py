"""Tests for the central DynamicConfig and its YAML round-trip."""

from pathlib import Path

import yaml

from dynamic_gpt2.config import DynamicConfig

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_default_epsilon_matches_spec():
    assert DynamicConfig().epsilon == 0.05


def test_all_defaults_match_the_brief():
    cfg = DynamicConfig()
    assert cfg.low == -1.0
    assert cfg.high == 1.0
    assert cfg.sigma_min == 0.01
    assert cfg.sigma_max == 0.5
    assert cfg.k_mu == 1.0
    assert cfg.k_sigma == 1.0
    assert cfg.epsilon == 0.05
    assert cfg.entropy_beta == 0.01
    assert cfg.rho == 1.0
    assert cfg.weight_clamp == 1000.0
    assert cfg.inverse_eps == 1e-6
    assert cfg.temperature == 1.0
    assert cfg.temperature_min == 0.1
    assert cfg.seed == 0
    assert cfg.lambda_bias == 1.0
    assert cfg.enable_kd is False


def test_to_dict_from_yaml_round_trip(tmp_path):
    original = DynamicConfig()
    path = tmp_path / "round_trip.yaml"
    path.write_text(yaml.safe_dump(original.to_dict(), sort_keys=False))

    loaded = DynamicConfig.from_yaml(path)

    assert loaded == original
    assert loaded.to_dict() == original.to_dict()
    assert isinstance(loaded.enable_kd, bool)
    assert isinstance(loaded.inverse_eps, float)


def test_v1_yaml_matches_defaults():
    cfg = DynamicConfig.from_yaml(REPO_ROOT / "configs" / "v1.yaml")
    assert cfg == DynamicConfig()


def test_low_memory_defaults_to_false_and_is_explicitly_configurable():
    assert DynamicConfig().low_memory is False
    assert DynamicConfig(low_memory=True).low_memory is True


def test_low_memory_round_trips_through_yaml(tmp_path):
    original = DynamicConfig(low_memory=True)
    path = tmp_path / "low_memory.yaml"
    path.write_text(yaml.safe_dump(original.to_dict(), sort_keys=False))

    loaded = DynamicConfig.from_yaml(path)

    assert loaded == original
    assert loaded.low_memory is True
