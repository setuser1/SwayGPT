"""Build a standalone canvas from the §10 ablation result JSONs.

The runner in :mod:`evaluation.ablate` writes one ``ablation-seed<N>.json`` per
seed into ``evaluation/results/``.  This module aggregates those files by
condition and seed and emits a self-contained ``.canvas.tsx``: every value is
embedded inline, the generated file imports only from ``cursor/canvas``, and it
never fetches or computes data at render time.

Usage (installed or uninstalled checkout)::

    python3 -m evaluation.visualize --out /path/to/ablation.canvas.tsx
    python3 -m evaluation.visualize --results evaluation/results \\
        --pattern 'ablation-seed*.json' --out /path/to/ablation.canvas.tsx

Design notes:

* Loss/perplexity use the final step's LM component (``components.lm``), not the
  total Stage 0 objective, so perplexity is ``exp(lm)`` in nats/token.  A
  ``summary.final_loss`` fallback is labelled explicitly if components are absent.
* ``ablate.py`` records latency and peak memory under each condition's
  ``summary`` (``latency_ms``, ``peak_memory_mib``).  The extractor also accepts
  common alternative field names with unit conversion, and renders those charts
  only when real values exist; missing metrics get an honest "not recorded"
  callout, never zero-filled or placeholder bars.
* Files, conditions and series are sorted, floats are rounded, and labels are
  embedded with JSON string escaping, so identical inputs yield identical TSX.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

REPO = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = REPO / "evaluation" / "results"
DEFAULT_PATTERN = "ablation-seed*.json"
CANVAS_SUFFIX = ".canvas.tsx"

_RUN_CMD = (
    "PYTHONPATH=src python3 -m evaluation.ablate --tiny --steps 2 --seed 0 "
    "--out evaluation/results"
)
_MISSING_RESULTS = (
    "No ablation result JSON files found in {directory!s} (pattern: {pattern!r}). "
    "Generate them first, e.g. `{command}`, then re-run the visualizer with "
    "--results <directory>. Refusing to emit an empty or placeholder canvas."
)

# Canonical units in the canvas: milliseconds for latency, MiB for memory.
_MIB = 1024.0 * 1024.0
_MB_TO_MIB = 1_000_000.0 / _MIB
_GB_TO_MIB = 1_000_000_000.0 / _MIB

# Alias -> multiplier into the canonical unit.  Unit-less keys are excluded:
# guessing a unit would mislabel an axis.
_METRIC_ALIASES: dict[str, dict[str, float]] = {
    "latency_ms": {
        "latency_ms": 1.0,
        "mean_latency_ms": 1.0,
        "avg_latency_ms": 1.0,
        "step_latency_ms": 1.0,
        "latency_per_token_ms": 1.0,
        "ms_per_token": 1.0,
        "latency_s": 1000.0,
        "mean_latency_s": 1000.0,
        "seconds_per_token": 1000.0,
        "s_per_token": 1000.0,
        "latency_us": 0.001,
    },
    "peak_memory_mib": {
        "peak_memory_mib": 1.0,
        "max_memory_mib": 1.0,
        "peak_memory_mb": _MB_TO_MIB,
        "max_memory_mb": _MB_TO_MIB,
        "peak_memory_bytes": 1.0 / _MIB,
        "max_memory_bytes": 1.0 / _MIB,
        "peak_memory_gib": 1024.0,
        "peak_memory_gb": _GB_TO_MIB,
    },
}

# Explicit paths checked before the recursive lookup: (path, multiplier, source label).
# Negative integers index from the end of a list (e.g. the last recorded step).
_METRIC_PATHS: dict[str, tuple[tuple[tuple[Any, ...], float, str], ...]] = {
    "latency_ms": (
        (("summary", "latency_ms"), 1.0, "summary.latency_ms"),
        (("summary", "mean_latency_ms"), 1.0, "summary.mean_latency_ms"),
        (("summary", "latency_s"), 1000.0, "summary.latency_s -> ms"),
        (("benchmark", "latency_ms"), 1.0, "benchmark.latency_ms"),
        (("benchmark", "latency_s"), 1000.0, "benchmark.latency_s -> ms"),
        (("latency_ms",), 1.0, "latency_ms"),
        (("steps", -1, "metrics", "latency_ms"), 1.0, "steps[-1].metrics.latency_ms"),
    ),
    "peak_memory_mib": (
        (("summary", "peak_memory_mib"), 1.0, "summary.peak_memory_mib"),
        (("summary", "peak_memory_mb"), _MB_TO_MIB, "summary.peak_memory_mb -> MiB"),
        (("summary", "peak_memory_bytes"), 1.0 / _MIB, "summary.peak_memory_bytes -> MiB"),
        (("benchmark", "peak_memory_mib"), 1.0, "benchmark.peak_memory_mib"),
        (("benchmark", "peak_memory_mb"), _MB_TO_MIB, "benchmark.peak_memory_mb -> MiB"),
        (("peak_memory_mib",), 1.0, "peak_memory_mib"),
        (("steps", -1, "metrics", "peak_memory_mib"), 1.0, "steps[-1].metrics.peak_memory_mib"),
    ),
}

_FLAG_ORDER = ("collective", "adaptive", "direction", "retention", "reverse_bias", "order")


class VisualizeError(Exception):
    """Actionable failure: malformed input or no data worth drawing."""


@dataclass(frozen=True)
class ResultFile:
    """One validated ablation JSON file and its identity in the chart legends."""

    path: Path
    seed: int | None
    payload: dict[str, Any]
    modified_utc: str
    series_name: str


@dataclass(frozen=True)
class ChartData:
    """Matrix ready for ``BarChart``: categories, aligned series and omissions."""

    categories: tuple[str, ...]
    series: tuple[dict[str, Any], ...]
    excluded: tuple[str, ...]
    source_keys: tuple[str, ...]

    @property
    def renderable(self) -> bool:
        return bool(self.categories) and bool(self.series)


@dataclass
class Summary:
    """Everything the renderer needs, fully derived from the input files."""

    files: tuple[ResultFile, ...]
    conditions: tuple[str, ...]
    flag_keys: tuple[str, ...]
    flags: dict[str, dict[str, str]]
    charts: dict[str, ChartData]
    source_caption: str
    run_caption: str
    time_range: str
    stat_values: dict[str, str]


# --------------------------------------------------------------------------- #
# Loading and extraction
# --------------------------------------------------------------------------- #
def _finite_number(value: Any) -> float | None:
    """Return a finite float, or None for bools, strings, NaN and infinities."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _lookup(record: Any, path: Sequence[Any]) -> Any:
    """Follow a tuple path through mappings and lists; missing keys yield None."""
    current = record
    for part in path:
        if isinstance(current, Mapping):
            if part not in current:
                return None
            current = current[part]
        elif isinstance(current, list) and isinstance(part, int):
            try:
                current = current[part]
            except IndexError:
                return None
        else:
            return None
    return current


def _display_path(path: Path) -> str:
    """Prefer a repo-relative path in captions; fall back to the absolute path."""
    try:
        return path.resolve().relative_to(REPO).as_posix()
    except ValueError:
        return str(path.resolve())


def _modified_utc(path: Path) -> str:
    moment = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def _seed_of(payload: Mapping[str, Any], path: Path) -> int | None:
    seed = _finite_number(payload.get("seed"))
    if seed is not None and seed.is_integer():
        return int(seed)
    match = re.search(r"seed(-?\d+)", path.stem)
    return int(match.group(1)) if match else None


def load_results(
    results_dir: str | Path = DEFAULT_RESULTS, pattern: str = DEFAULT_PATTERN
) -> list[ResultFile]:
    """Load and validate every matching result file, sorted by filename.

    A matched file without a non-empty ``conditions`` array, or with an unnamed
    condition, is an actionable error rather than a silently dropped input: the
    canvas must describe all files it claims as its source.
    """
    directory = Path(results_dir)
    if not directory.is_dir():
        raise VisualizeError(_MISSING_RESULTS.format(directory=directory, pattern=pattern, command=_RUN_CMD))
    paths = sorted((p for p in directory.glob(pattern) if p.is_file()), key=lambda p: p.name)
    if not paths:
        raise VisualizeError(_MISSING_RESULTS.format(directory=directory, pattern=pattern, command=_RUN_CMD))

    loaded: list[ResultFile] = []
    invalid: list[str] = []
    for path in paths:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise VisualizeError(
                f"Could not read result file {_display_path(path)}: {exc}. "
                "Fix or remove the file, then re-run the visualizer."
            ) from exc
        raw = payload.get("conditions") if isinstance(payload, dict) else None
        if not isinstance(raw, list):
            raw = []
        entries = [e for e in raw if isinstance(e, dict) and e.get("name")]
        if not entries or len(entries) != len(raw):
            invalid.append(_display_path(path))
            continue
        loaded.append(
            ResultFile(
                path=path,
                seed=_seed_of(payload, path),
                payload=payload,
                modified_utc=_modified_utc(path),
                series_name="",  # assigned below, once duplicate seeds are known
            )
        )
    if not loaded:
        detail = ", ".join(invalid) or "none"
        raise VisualizeError(
            f"Matched files in {directory!s} but none have fully named ablation conditions "
            f"({detail}). Every condition must be an object with a non-empty 'name'. "
            f"Point --results at the directory written by `{_RUN_CMD}` "
            "(or narrow --pattern). Refusing to emit an empty canvas."
        )

    ordered = sorted(loaded, key=lambda f: (f.seed is None, f.seed or 0, f.path.name))
    seed_counts: dict[int | None, int] = {}
    for result in ordered:
        seed_counts[result.seed] = seed_counts.get(result.seed, 0) + 1
    named: list[ResultFile] = []
    for result in ordered:
        label = f"seed {result.seed}" if result.seed is not None else _display_path(result.path)
        if seed_counts[result.seed] > 1:
            label = f"{label} ({_display_path(result.path)})"
        named.append(
            ResultFile(result.path, result.seed, result.payload, result.modified_utc, label)
        )
    return named


def _deep_metric(record: Any, aliases: Mapping[str, float]) -> tuple[float | None, str | None]:
    """Find the first numeric value whose key is a known unit-suffixed alias.

    Candidate paths are sorted so repeated runs pick the same field.  Only
    exact alias matches count, so spread fields such as ``latency_ms_std``
    cannot be mistaken for the central measurement.
    """
    found: list[tuple[str, float]] = []

    def walk(obj: Any, path: tuple[str, ...]) -> None:
        if isinstance(obj, Mapping):
            for key, value in obj.items():
                name = str(key).lower()
                here = path + (str(key),)
                if name in aliases:
                    number = _finite_number(value)
                    if number is not None:
                        found.append((".".join(here), number))
                        continue
                walk(value, here)
        elif isinstance(obj, list):
            for index, value in enumerate(obj):
                walk(value, path + (str(index),))

    walk(record, ())
    if not found:
        return None, None
    path, value = sorted(found, key=lambda item: item[0])[0]
    alias = path.split(".")[-1].lower()
    return value * aliases[alias], path


def _extract_lm_loss(entry: Mapping[str, Any]) -> tuple[float | None, str | None]:
    """Prefer the final LM component; label a total-objective fallback clearly."""
    for path, label in (
        (("steps", -1, "components", "lm"), "steps[-1].components.lm"),
        (("summary", "final_lm_loss"), "summary.final_lm_loss"),
        (("lm_loss",), "lm_loss"),
    ):
        value = _finite_number(_lookup(entry, path))
        if value is not None:
            return value, label
    value, deep_path = _deep_metric(entry, {"lm_loss": 1.0, "final_lm_loss": 1.0})
    if value is not None and deep_path:
        return value, "conditions[]." + deep_path
    total = _finite_number(_lookup(entry, ("summary", "final_loss")))
    if total is not None:
        return total, "summary.final_loss (total objective; LM component absent)"
    return None, None


def _extract_metric(entry: Mapping[str, Any], metric: str) -> tuple[float | None, str | None]:
    """Return a value in the canonical unit plus the exact source field."""
    for path, factor, label in _METRIC_PATHS[metric]:
        value = _finite_number(_lookup(entry, path))
        if value is not None:
            converted = value * factor
            if math.isfinite(converted):
                return converted, f"conditions[].{label}"
    value, deep_path = _deep_metric(entry, _METRIC_ALIASES[metric])
    if value is not None and deep_path and math.isfinite(value):
        return value, "conditions[]." + deep_path
    return None, None


def _condition_sort_key(name: str) -> tuple[int, str]:
    return (0 if name == "both" else 1, name)


def _flag_cell(values: set[str]) -> str:
    if len(values) == 1:
        return next(iter(values))
    return f"varies ({len(values)} values)"


def _normalize_flag(value: Any) -> str:
    if isinstance(value, bool):
        return "on" if value else "off"
    if value is None:
        return "n/a"
    return str(value)


def _build_chart(
    values: Mapping[str, Mapping[str, float]],
    series_names: Sequence[str],
    condition_names: Sequence[str],
    mean_label: str,
    source_keys: Iterable[str],
) -> ChartData:
    """Align a condition x seed matrix and append an across-seed mean series."""
    complete = tuple(
        name
        for name in condition_names
        if all(name in values.get(series, {}) for series in series_names)
    )
    excluded = tuple(name for name in condition_names if name not in complete)
    series: list[dict[str, Any]] = [
        {"name": name, "data": [round(values[name][condition], 6) for condition in complete]}
        for name in series_names
    ]
    if len(series_names) > 1:
        series.append(
            {
                "name": mean_label,
                "data": [
                    round(statistics.fmean(values[name][condition] for name in series_names), 6)
                    for condition in complete
                ],
            }
        )
    return ChartData(complete, tuple(series), excluded, tuple(sorted(source_keys)))


def _caption(source_keys: Iterable[str], time_range: str, detail: str) -> str:
    keys = ", ".join(sorted(source_keys)) or "no source field"
    return f"Source: {keys} · {time_range} · {detail}"


def summarize(results: Sequence[ResultFile]) -> Summary:
    """Aggregate condition/seed metrics and build all chart matrices."""
    if not results:
        raise VisualizeError("No validated result files to summarize.")

    series_names = tuple(result.series_name for result in results)
    condition_names: list[str] = []
    flags: dict[str, dict[str, set[str]]] = {}
    raw_values: dict[str, dict[str, dict[str, float]]] = {
        name: {} for name in ("lm_loss", "perplexity", "latency_ms", "peak_memory_mib")
    }
    value_sources: dict[str, set[str]] = {name: set() for name in raw_values}
    finite_counts: list[bool] = []
    checksum_counts: list[bool] = []

    for result in results:
        for entry in result.payload["conditions"]:
            name = str(entry["name"])
            if name not in flags:
                condition_names.append(name)
                flags[name] = {}
            flag_source = entry.get("flags") if isinstance(entry.get("flags"), Mapping) else {}
            for key, value in flag_source.items():
                if key != "name":
                    flags[name].setdefault(str(key), set()).add(_normalize_flag(value))

            summary = entry.get("summary") if isinstance(entry.get("summary"), Mapping) else {}
            finite_counts.append(summary.get("all_finite") is True)
            checksum_counts.append(entry.get("checksum_unchanged") is True)

            series = result.series_name
            lm, lm_source = _extract_lm_loss(entry)
            if lm is not None:
                raw_values["lm_loss"].setdefault(series, {})[name] = lm
                value_sources["lm_loss"].add(lm_source or "unknown")
                if lm < 700.0:  # exp(700) is the last finite double
                    raw_values["perplexity"].setdefault(series, {})[name] = math.exp(lm)
                    value_sources["perplexity"].add("exp of " + (lm_source or "unknown"))
            for metric in ("latency_ms", "peak_memory_mib"):
                value, source = _extract_metric(entry, metric)
                if value is not None:
                    raw_values[metric].setdefault(series, {})[name] = value
                    value_sources[metric].add(source or "unknown")

    condition_names.sort(key=_condition_sort_key)
    if not condition_names:
        raise VisualizeError("Result files contain no named conditions; nothing to draw.")

    ordered_conditions = tuple(condition_names)
    mean_label = f"mean across {len(series_names)} seeds"
    charts = {
        metric: _build_chart(
            raw_values[metric],
            series_names,
            ordered_conditions,
            mean_label,
            value_sources[metric],
        )
        for metric in raw_values
    }
    if not charts["lm_loss"].renderable:
        raise VisualizeError(
            "No condition has a finite final LM loss in "
            + ", ".join(_display_path(r.path) for r in results)
            + f". The canvas needs real values; run `{_RUN_CMD}` or fix the result files. "
            "Refusing to emit an empty canvas."
        )

    flag_keys = tuple(
        [key for key in _FLAG_ORDER if any(key in flags[name] for name in ordered_conditions)]
        + sorted(
            key
            for name in ordered_conditions
            for key in flags[name]
            if key not in _FLAG_ORDER
        )
    )
    flag_rows = {
        name: {key: _flag_cell(flags[name][key]) for key in flag_keys if key in flags[name]}
        for name in ordered_conditions
    }

    modified = [result.modified_utc for result in results]
    time_range = f"result files modified {min(modified)} to {max(modified)}"
    source_names = ", ".join(_display_path(r.path) for r in results)
    source_caption = f"Result files: {source_names} · {time_range}"

    config_bits: list[str] = []
    for key, label in (
        ("steps", "steps/run"),
        ("batch_size", "batch"),
        ("seq_len", "seq"),
        ("vocab_size", "vocab"),
    ):
        distinct = sorted(
            str(result.payload[key])
            for result in results
            if key in result.payload and result.payload[key] is not None
        )
        if distinct:
            shown = distinct[0] if len(distinct) == 1 else "-".join(distinct)
            config_bits.append(f"{label} {shown}")
    run_caption = (
        f"Run: {len(ordered_conditions)} conditions × {len(series_names)} seeds · "
        + (", ".join(config_bits) if config_bits else "configuration not recorded")
        + f" · {time_range}"
    )
    stat_values = {
        "conditions": str(len(ordered_conditions)),
        "seeds": str(len(series_names)),
        "finite": f"{sum(finite_counts)}/{len(finite_counts)}",
        "checksums": f"{sum(checksum_counts)}/{len(checksum_counts)}",
    }
    return Summary(
        files=tuple(results),
        conditions=ordered_conditions,
        flag_keys=flag_keys,
        flags=flag_rows,
        charts=charts,
        source_caption=source_caption,
        run_caption=run_caption,
        time_range=time_range,
        stat_values=stat_values,
    )


# --------------------------------------------------------------------------- #
# TSX rendering
# --------------------------------------------------------------------------- #
def _ts(value: Any) -> str:
    """JSON stringify with ASCII escaping: valid TS literal for data values."""
    return json.dumps(value, ensure_ascii=True, allow_nan=False, indent=2)


def _chart_constants(variable: str, chart: ChartData) -> list[str]:
    series = [
        {"name": item["name"], "data": [round(float(v), 6) for v in item["data"]]}
        for item in chart.series
    ]
    return [
        f"const {variable}_CATEGORIES: string[] = {_ts(list(chart.categories))};",
        f"const {variable}_SERIES: Array<{{ name: string; data: number[] }}> = {_ts(series)};",
    ]


def _chart_markup(
    variable: str,
    chart: ChartData,
    title: str,
    x_label: str,
    y_label: str,
    suffix: str,
    detail: str,
    time_range: str,
) -> list[str]:
    omitted = (
        " Omitted conditions (missing this metric): " + ", ".join(chart.excluded) + "."
        if chart.excluded
        else ""
    )
    caption = _caption(chart.source_keys, time_range, detail + omitted)
    legend = [item["name"] for item in chart.series]
    zoom = " beginAtZero={false}" if variable in ("LOSS", "PPL") else ""
    return [
        "<ChartFrame",
        f"  title={_ts(title)}",
        f"  xLabel={_ts(x_label)}",
        f"  yLabel={_ts(y_label)}",
        f"  legend={_ts(legend)}",
        f"  caption={_ts(caption)}",
        ">",
        f"  <BarChart categories={{{variable}_CATEGORIES}} series={{{variable}_SERIES}} "
        f'height={{260}}{zoom} valueSuffix={_ts(suffix)} />',
        "</ChartFrame>",
    ]


# (variable, chart, title, x axis, y axis, value suffix, caption detail)
ChartSpec = tuple[str, ChartData, str, str, str, str, str]


def render_canvas(summary: Summary) -> str:
    """Render a deterministic, self-contained ``.canvas.tsx`` source string."""
    loss = summary.charts["lm_loss"]
    mean_label = f"mean across {len(summary.files)} seeds"
    specs: list[ChartSpec] = [
        (
            "LOSS",
            loss,
            "Final-step LM loss by ablation condition",
            "Ablation condition",
            "LM loss (nats/token)",
            " nats/token",
            "Final training step; " + mean_label + " shown when multiple seeds exist.",
        ),
        (
            "PPL",
            summary.charts["perplexity"],
            "Perplexity by ablation condition",
            "Ablation condition",
            "Perplexity (unitless; exp of nats/token)",
            " x",
            "exp of final-step LM loss; lower is better.",
        ),
        (
            "LATENCY",
            summary.charts["latency_ms"],
            "Latency by ablation condition",
            "Ablation condition",
            "Latency (ms)",
            " ms",
            "Values read from result JSON and converted to milliseconds.",
        ),
        (
            "MEMORY",
            summary.charts["peak_memory_mib"],
            "Peak memory by ablation condition",
            "Ablation condition",
            "Peak memory (MiB)",
            " MiB",
            "Values read from result JSON and converted to MiB (1 MiB = 1048576 bytes).",
        ),
    ]
    active = [spec for spec in specs if spec[1].renderable]

    lines: list[str] = [
        'import { BarChart, Callout, Card, CardBody, CardHeader, Code, Grid, H1, H2, H3, '
        'Row, Stack, Stat, Table, Text } from "cursor/canvas";',
        "",
        "// All values are embedded from evaluation/results at generation time.",
        "// No fetch, no network, and no imports outside cursor/canvas.",
        f"const RESULT_FILES: string[] = {_ts([_display_path(r.path) for r in summary.files])};",
        f"const SOURCE_CAPTION: string = {_ts(summary.source_caption)};",
        f"const RUN_CAPTION: string = {_ts(summary.run_caption)};",
        "",
    ]
    for variable, chart, *_rest in active:
        lines.extend(_chart_constants(variable, chart))
    lines.append("")

    lines.extend(
        [
            "function ChartFrame(props: {",
            "  title: string;",
            "  xLabel: string;",
            "  yLabel: string;",
            "  legend: string[];",
            "  caption: string;",
            "  children: any;",
            "}) {",
            "  return (",
            "    <Stack gap={8}>",
            "      <H3>{props.title}</H3>",
            '      <Row gap={12} justify="space-between" wrap>',
            '        <Text size="small" tone="secondary">X axis: {props.xLabel}</Text>',
            '        <Text size="small" tone="secondary">Y axis: {props.yLabel}</Text>',
            "      </Row>",
            "      {props.children}",
            "      {props.legend.length > 1 ? (",
            '        <Text size="small" tone="secondary">Legend: {props.legend.join(" · ")}</Text>',
            "      ) : null}",
            '      <Text size="small" tone="tertiary">{props.caption}</Text>',
            "    </Stack>",
            "  );",
            "}",
            "",
            "function AblationVisualization() {",
            "  return (",
            '    <Stack gap={16} style={{ padding: 24, maxWidth: 1120 }}>',
            "      <H1>SwayGPT §10 ablation comparison</H1>",
            '      <Text tone="secondary">{SOURCE_CAPTION}</Text>',
            '      <Text tone="tertiary">{RUN_CAPTION}</Text>',
            '      <Text size="small" tone="tertiary">',
            "        Embedded from {RESULT_FILES.length} result file(s); all data is inline.",
            "      </Text>",
            "      <Grid columns={4} gap={12}>",
            f'        <Stat value={_ts(summary.stat_values["conditions"])} label="Conditions" />',
            f'        <Stat value={_ts(summary.stat_values["seeds"])} label="Runs" />',
            f'        <Stat value={_ts(summary.stat_values["finite"])} label="Conditions finite" />',
            f'        <Stat value={_ts(summary.stat_values["checksums"])} label="Checksums unchanged" />',
            "      </Grid>",
            "      <H2>Language modeling quality</H2>",
        ]
    )

    def emit(spec: ChartSpec) -> None:
        variable, chart, title, x_label, y_label, suffix, detail = spec
        for line in _chart_markup(
            variable, chart, title, x_label, y_label, suffix, detail, summary.time_range
        ):
            lines.append("      " + line)

    emit(active[0])  # loss is guaranteed renderable by summarize()
    ppl_spec = next((spec for spec in active if spec[0] == "PPL"), None)
    if ppl_spec is not None:
        emit(ppl_spec)

    lines.append("      <H2>Resource cost</H2>")
    resource_specs = [spec for spec in active if spec[0] in ("LATENCY", "MEMORY")]
    if resource_specs:
        for spec in resource_specs:
            emit(spec)
    missing = [
        label
        for label, key in (("latency", "latency_ms"), ("peak memory", "peak_memory_mib"))
        if not summary.charts[key].renderable
    ]
    if missing:
        noun = " and ".join(missing)
        lines.extend(
            [
                f'      <Callout tone="warning" title="Not recorded: {noun}">',
                f"        These result files contain no finite per-condition {noun} values. "
                "Charts are omitted rather than filled with placeholder bars. Record "
                "<Code>summary.latency_ms</Code> and <Code>summary.peak_memory_mib</Code> "
                "per condition, then regenerate.",
                "      </Callout>",
            ]
        )

    flag_headers = ["Condition"] + [key.replace("_", " ") for key in summary.flag_keys] + ["Runs"]
    flag_rows = [
        [name]
        + [summary.flags[name].get(key, "n/a") for key in summary.flag_keys]
        + [str(len(summary.files))]
        for name in summary.conditions
    ]
    lines.extend(
        [
            "      <H2>Condition flags</H2>",
            "      <Card>",
            "        <CardHeader>§10 ablation matrix · one mechanism changed per row</CardHeader>",
            "        <CardBody>",
            f"          <Table headers={_ts(flag_headers)} rows={_ts(flag_rows)} striped />",
            '          <Text size="small" tone="tertiary">',
            "            Flags as recorded in the result JSONs; on/off are booleans, "
            "'varies' means seeds disagree. Runs counts matched files.",
            "          </Text>",
            "        </CardBody>",
            "      </Card>",
            "    </Stack>",
            "  );",
            "}",
            "",
            "export default AblationVisualization;",
            "",
        ]
    )
    return "\n".join(lines)


def generate_canvas(
    out_path: str | Path,
    results_dir: str | Path = DEFAULT_RESULTS,
    *,
    pattern: str = DEFAULT_PATTERN,
) -> Path:
    """Summarize ``results_dir`` and write the standalone canvas to ``out_path``.

    Raises :class:`VisualizeError` before any file is written when there is no
    usable data, so a failed run cannot leave an empty canvas behind.
    """
    destination = Path(out_path)
    if not destination.name.endswith(CANVAS_SUFFIX):
        raise VisualizeError(
            f"Output path must end with {CANVAS_SUFFIX!r}, got {destination!s}."
        )
    summary = summarize(load_results(results_dir, pattern))
    source = render_canvas(summary)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(source, encoding="utf-8")
    return destination


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Embed ablation results in a standalone .canvas.tsx report."
    )
    parser.add_argument(
        "--results", default=str(DEFAULT_RESULTS), help="directory with ablation-seed*.json files"
    )
    parser.add_argument(
        "--pattern", default=DEFAULT_PATTERN, help="glob for result files (default: %(default)s)"
    )
    parser.add_argument("--out", required=True, help="output .canvas.tsx path")
    args = parser.parse_args(argv)
    try:
        path = generate_canvas(args.out, args.results, pattern=args.pattern)
    except VisualizeError as exc:
        parser.exit(2, f"error: {exc}\n")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
