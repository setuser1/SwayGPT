"""Verification tests for the ablation canvas generator and resource recording.

Synthetic result JSONs drive the generator end to end: the emitted canvas must
be self-contained, labelled and deterministic.  The ablation runner must also
record real latency/peak-memory fields additively so those charts can exist.
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from evaluation.visualize import (  # noqa: E402
    VisualizeError,
    generate_canvas,
    load_results,
    summarize,
)


def _result(seed: int, *, latency_ms: float = 2.5, peak_memory_mib: float = 128.0) -> dict:
    """A complete, realistic result payload with two conditions and real metrics."""
    conditions = []
    for name, adaptive, lat, mem, lm in (
        ("both", True, latency_ms, peak_memory_mib, 1.20),
        ("adaptive_only", False, latency_ms + 0.5, peak_memory_mib + 32.0, 1.35),
    ):
        conditions.append(
            {
                "name": name,
                "flags": {
                    "name": name,
                    "collective": True,
                    "adaptive": adaptive,
                    "direction": "hybrid",
                    "retention": True,
                    "reverse_bias": True,
                    "order": "random",
                },
                "checksum_before": "abc123",
                "checksum_after": "abc123",
                "checksum_unchanged": True,
                "steps": [
                    {
                        "loss": lm + 0.2,
                        "components": {
                            "lm": lm,
                            "entropy": 0.1,
                            "stability": 0.0,
                            "drift": 0.0,
                        },
                        "metrics": {"nan_count": 0},
                        "finite": True,
                        "updated": True,
                    }
                ],
                "summary": {
                    "final_loss": lm + 0.2,
                    "final_lm_loss": lm,
                    "all_finite": True,
                    "nan_count": 0,
                    "latency_ms": lat,
                    "peak_memory_mib": mem,
                    "counters": {},
                },
            }
        )
    return {
        "seed": seed,
        "config": {"seed": seed},
        "trainer": {},
        "steps": 1,
        "batch_size": 2,
        "seq_len": 4,
        "vocab_size": 64,
        "conditions": conditions,
    }


def _write_results(directory: Path, seeds=(0, 1), **kwargs) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        (directory / f"ablation-seed{seed}.json").write_text(
            json.dumps(_result(seed, **kwargs)), encoding="utf-8"
        )
    return directory


def _imported_components(text: str) -> set[str]:
    match = re.search(r'import \{([^}]+)\} from "cursor/canvas";', text)
    assert match is not None, "canvas must import UI components from cursor/canvas"
    return {part.strip() for part in match.group(1).split(",") if part.strip()}


# ---------------------------------------------------------------------------
# Generated canvas content
# ---------------------------------------------------------------------------


def test_canvas_embeds_inline_data_with_titles_units_legends_and_captions(tmp_path):
    results = _write_results(tmp_path / "results")
    out = tmp_path / "ablation.canvas.tsx"

    generate_canvas(out, results)
    text = out.read_text(encoding="utf-8")

    # Inline data, no runtime data access.
    assert '"both"' in text
    assert '"adaptive_only"' in text
    assert "2.5" in text and "128.0" in text
    assert "fetch(" not in text
    assert "XMLHttpRequest" not in text
    assert "axios" not in text
    assert len(re.findall(r"^import ", text, flags=re.MULTILINE)) == 1
    assert '"cursor/canvas"' in text

    # Every chart is titled and both axes are labelled; Y axes carry units.
    for title in (
        "Final-step LM loss by ablation condition",
        "Perplexity by ablation condition",
        "Latency by ablation condition",
        "Peak memory by ablation condition",
    ):
        assert title in text
    for label in (
        "Ablation condition",
        "LM loss (nats/token)",
        "Perplexity (unitless; exp of nats/token)",
        "Latency (ms)",
        "Peak memory (MiB)",
    ):
        assert label in text

    # Multi-seed series, mean series and per-chart legends/source captions.
    assert "seed 0" in text and "seed 1" in text
    assert "mean across 2 seeds" in text
    assert text.count("legend=[") >= 4
    assert text.count('caption="') >= 4
    assert "Result files:" in text
    assert "result files modified" in text
    assert "ablation-seed0.json" in text and "ablation-seed1.json" in text

    # Every rendered component is imported (ChartFrame is local to the file).
    used = set(re.findall(r"<([A-Z][A-Za-z0-9]*)", text))
    assert used <= (_imported_components(text) | {"ChartFrame"})


def test_canvas_is_deterministic_and_contains_no_placeholders(tmp_path):
    results = _write_results(tmp_path / "results", seeds=(1, 0))  # reverse creation order
    first = tmp_path / "first.canvas.tsx"
    second = tmp_path / "second.canvas.tsx"

    assert generate_canvas(first, results) == first
    assert generate_canvas(second, results) == second
    text = first.read_text(encoding="utf-8")
    assert second.read_text(encoding="utf-8") == text

    for marker in ("TODO", "FIXME", "lorem ipsum", "placeholder", "Not recorded"):
        assert marker not in text


def test_generate_canvas_fails_actionably_when_no_results_exist(tmp_path):
    out = tmp_path / "empty.canvas.tsx"
    with pytest.raises(VisualizeError, match="No ablation result JSON files found") as exc:
        generate_canvas(out, tmp_path / "missing-results")
    message = str(exc.value)
    assert "ablation-seed*.json" in message
    assert "evaluation.ablate" in message
    assert "missing-results" in message
    assert not out.exists()


def test_unnamed_ablation_conditions_fail_actionably(tmp_path):
    results = _write_results(tmp_path / "results", seeds=(0,))
    path = results / "ablation-seed0.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["conditions"][1].pop("name")
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(VisualizeError, match="named ablation conditions") as exc:
        summarize(load_results(results))
    assert "Refusing to emit an empty canvas" in str(exc.value)


def test_canvas_refuses_a_non_canvas_output_path(tmp_path):
    with pytest.raises(VisualizeError, match="must end with"):
        generate_canvas(tmp_path / "report.tsx", _write_results(tmp_path / "results"))


# ---------------------------------------------------------------------------
# Resource recording in the ablation runner
# ---------------------------------------------------------------------------


def _run_matrix(results_dir: Path, **kwargs) -> tuple[dict, Path]:
    from dynamic_gpt2.config import DynamicConfig
    from dynamic_gpt2.model import DynamicGPT2Model

    from evaluation.ablate import make_tiny_gpt2_config, run_ablation_matrix

    config = DynamicConfig(seed=5)
    factory = lambda: DynamicGPT2Model(
        config, checkpoint=None, gpt2_config=make_tiny_gpt2_config(64, 8)
    )
    return run_ablation_matrix(
        factory,
        config,
        steps=1,
        batch=2,
        seq=4,
        vocab=64,
        results_dir=results_dir,
        **kwargs,
    )


def test_ablation_records_finite_latency_and_peak_memory_additively(tmp_path):
    measured, measured_path = _run_matrix(tmp_path / "measured")
    legacy, legacy_path = _run_matrix(tmp_path / "legacy", record_resources=False)

    for entry in measured["conditions"]:
        summary = entry["summary"]
        assert math.isfinite(summary["latency_ms"]) and summary["latency_ms"] > 0
        assert math.isfinite(summary["peak_memory_mib"]) and summary["peak_memory_mib"] > 0

    # New fields are additive: legacy JSON keeps its exact old schema, and every
    # pre-existing value is unchanged by the measurement (no RNG perturbation).
    legacy_json = json.loads(legacy_path.read_text(encoding="utf-8"))
    measured_json = json.loads(measured_path.read_text(encoding="utf-8"))
    for old, new in zip(legacy_json["conditions"], measured_json["conditions"]):
        assert old["name"] == new["name"]
        assert old["steps"] == new["steps"]
        assert old["checksum_before"] == new["checksum_before"]
        assert old["checksum_after"] == new["checksum_after"]
        assert set(new["summary"]) - set(old["summary"]) == {"latency_ms", "peak_memory_mib"}
        for key, value in old["summary"].items():
            assert new["summary"][key] == value
    assert {key for key in legacy["conditions"][0]["summary"]} == set(
        legacy_json["conditions"][0]["summary"]
    )


def test_visualizer_charts_latency_and_peak_memory_recorded_by_ablate(tmp_path):
    _summary, result_path = _run_matrix(tmp_path / "results")
    out = tmp_path / "ablation.canvas.tsx"

    generate_canvas(out, result_path.parent)
    text = out.read_text(encoding="utf-8")

    assert "LATENCY_CATEGORIES" in text and "LATENCY_SERIES" in text
    assert "MEMORY_CATEGORIES" in text and "MEMORY_SERIES" in text
    assert "Latency by ablation condition" in text
    assert "Peak memory by ablation condition" in text
    assert "Latency (ms)" in text and "Peak memory (MiB)" in text
    assert "Not recorded" not in text
