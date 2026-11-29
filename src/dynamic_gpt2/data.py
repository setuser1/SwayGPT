"""Offline dataset loading for labeled sentiment/LM training.

Reads a local JSONL or CSV file, encodes its text with a GPT-2 tokenizer, and
produces deterministic train/validation splits derived from ``DynamicConfig.seed``.
No network calls are made: the tokenizer is passed in by the caller and the
dataset path must be a local file.

A batch is a plain ``dict`` of tensors with the keys ``input_ids``,
``attention_mask``, ``labels`` and (when labels are present in the source data)
``sentiment_labels``.  These batches are accepted directly by
:class:`~dynamic_gpt2.training.Stage0Trainer`.
"""

from __future__ import annotations

import csv
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import torch

from .config import DynamicConfig

DEFAULT_BATCH_SIZE = 1
DEFAULT_MAX_LENGTH = 0  # no truncation unless the tokenizer imposes a limit
DEFAULT_VALID_FRACTION = 0.1


def _read_jsonl(path: Path, text_field: str, label_field: str) -> list[dict[str, Any]]:
    """Parse one JSON object per non-empty line; fail with an actionable error."""
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"invalid JSON on line {line_number} of {path}: {exc.msg}"
                ) from exc
            if not isinstance(obj, dict):
                raise ValueError(
                    f"line {line_number} of {path} must be a JSON object, "
                    f"got {type(obj).__name__}"
                )
            records.append(obj)
    return records


def _read_csv(path: Path, text_field: str, label_field: str) -> list[dict[str, Any]]:
    """Parse a CSV file with a header row containing the configured fields."""
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV file {path} has no header row")
        missing = [
            field for field in (text_field, label_field) if field not in reader.fieldnames
        ]
        if missing:
            raise ValueError(
                f"CSV file {path} is missing column(s) {missing}; "
                f"available columns: {list(reader.fieldnames)}"
            )
        return [dict(row) for row in reader]


def _coerce_label(value: Any) -> int:
    """Map a sentiment label to a non-negative integer class index.

    Integer labels (including numeric strings) are used directly.  Strings that
    are not integers are assigned stable indices in first-seen order by the
    caller (see :func:`load_dataset`).
    """
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        result = value
    elif isinstance(value, float) and value.is_integer():
        result = int(value)
    elif isinstance(value, str):
        try:
            result = int(value.strip())
        except ValueError:
            raise ValueError(f"label {value!r} is not an integer class index") from None
    else:
        raise ValueError(
            f"label {value!r} must be an integer class index or a string"
        )
    if result < 0:
        raise ValueError(f"label class index must be >= 0, got {result}")
    return result


@dataclass
class EncodedExample:
    """One encoded sequence and its optional sentiment class index."""

    input_ids: list[int]
    attention_mask: list[int]
    labels: list[int]
    sentiment_label: int | None = None


@dataclass
class DatasetSplit:
    """A deterministic slice of the encoded corpus, iterable as batches.

    Each iteration yields a dict of ``[batch, seq]`` ``torch.Tensor`` objects
    with keys ``input_ids``, ``attention_mask``, ``labels`` and (when labels
    exist) ``sentiment_labels``.  Variable-length examples are right-padded to
    the longest sequence in the batch; padded label positions use ``-100`` so
    the model's cross-entropy ignores them.  Unlabeled sentiment rows also use
    ``-100``.  Batches are rebuilt on every iteration, so a split can be reused
    for multiple epochs. ``shuffle`` uses a dedicated seeded ``random.Random``
    instance and does not disturb global RNG state.
    """

    examples: list[EncodedExample]
    batch_size: int = DEFAULT_BATCH_SIZE
    shuffle: bool = False
    seed: int = 0
    pad_token_id: int = 0

    def __len__(self) -> int:
        if not self.examples:
            return 0
        return math.ceil(len(self.examples) / int(self.batch_size))

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        order = list(range(len(self.examples)))
        if self.shuffle:
            random.Random(int(self.seed)).shuffle(order)
        size = max(1, int(self.batch_size))
        for start in range(0, len(order), size):
            chunk = [self.examples[index] for index in order[start : start + size]]
            width = max(len(example.input_ids) for example in chunk)
            input_ids: list[list[int]] = []
            attention_mask: list[list[int]] = []
            labels: list[list[int]] = []
            for example in chunk:
                padding = width - len(example.input_ids)
                input_ids.append(
                    list(example.input_ids) + [int(self.pad_token_id)] * padding
                )
                attention_mask.append(list(example.attention_mask) + [0] * padding)
                labels.append(
                    [
                        token if mask else -100
                        for token, mask in zip(example.labels, example.attention_mask)
                    ]
                    + [-100] * padding
                )
            batch: dict[str, torch.Tensor] = {
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long),
            }
            if any(example.sentiment_label is not None for example in chunk):
                # -100 is the model's ignore_index for rows without a label.
                batch["sentiment_labels"] = torch.tensor(
                    [
                        -100 if example.sentiment_label is None else example.sentiment_label
                        for example in chunk
                    ],
                    dtype=torch.long,
                )
            yield batch


@dataclass
class LoadedDataset:
    """Train/validation splits plus metadata about the source corpus."""

    train: DatasetSplit
    validation: DatasetSplit
    num_examples: int
    num_labels: int | None


def load_dataset(
    config: DynamicConfig,
    tokenizer: Any,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_length: int = DEFAULT_MAX_LENGTH,
    valid_fraction: float = DEFAULT_VALID_FRACTION,
    shuffle_train: bool = True,
) -> LoadedDataset:
    """Load, encode, and split a local JSONL/CSV corpus.

    Args:
        config: Configuration supplying ``dataset_path``, ``dataset_format``,
            ``text_field``, ``label_field`` and ``seed``.
        tokenizer: A GPT-2 tokenizer with a ``__call__`` encode API.  It is
            supplied by the caller so this module never downloads anything.
        batch_size: Number of examples per yielded batch.
        max_length: Optional truncation length; ``0`` uses the tokenizer's
            model limit while still never fetching anything from the network.
        valid_fraction: Fraction of examples reserved for validation (clamped
            to ``[0, 1)``); at least one validation example is kept when any
            exist and the fraction is positive.
        shuffle_train: Whether each training epoch is shuffled with a reseeded
            local RNG.

    Raises:
        ValueError: If ``dataset_path`` is empty, the format is unsupported,
            the file cannot be parsed, or a field is missing.
        FileNotFoundError: If the configured path does not exist.
    """
    raw_path = str(getattr(config, "dataset_path", "") or "").strip()
    if not raw_path:
        raise ValueError(
            "dataset_path is empty: set config.dataset_path to a local JSONL "
            "or CSV file (see config.dataset_format / text_field / label_field)"
        )
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        # Resolve relative paths against the current working directory, which
        # is where CLI users expect relative config paths to be interpreted.
        path = Path.cwd() / path
    if not path.is_file():
        raise FileNotFoundError(
            f"dataset_path does not point to a file: {path} "
            "(set config.dataset_path to an existing local JSONL/CSV file)"
        )

    fmt = str(getattr(config, "dataset_format", "jsonl") or "jsonl").strip().lower()
    if fmt in {"jsonl", "jsonlines", "ndjson"}:
        records = _read_jsonl(path, str(config.text_field), str(config.label_field))
    elif fmt in {"csv", "tsv"}:
        records = _read_csv(path, str(config.text_field), str(config.label_field))
    else:
        raise ValueError(
            f"unsupported dataset_format {fmt!r} in {path}; use 'jsonl' or 'csv'"
        )

    text_field = str(config.text_field)
    label_field = str(config.label_field)
    missing_text = [
        index
        for index, record in enumerate(records)
        if text_field not in record or not isinstance(record[text_field], str)
    ]
    if missing_text:
        raise ValueError(
            f"missing or non-string {text_field!r} field in record(s) "
            f"{missing_text[:5]} of {path}"
        )

    # Map string labels to stable, deterministic class indices in first-seen
    # order; numeric labels pass through as integers.
    label_to_index: dict[str, int] = {}
    labels: list[int | None] = []
    for record in records:
        raw_label = record.get(label_field)
        if raw_label is None:
            labels.append(None)
            continue
        if isinstance(raw_label, str) and not raw_label.strip().lstrip("-").isdigit():
            key = str(raw_label)
            if key not in label_to_index:
                label_to_index[key] = len(label_to_index)
            labels.append(label_to_index[key])
        else:
            labels.append(_coerce_label(raw_label))

    if tokenizer is None:
        raise ValueError(
            "load_dataset requires a tokenizer; pass the GPT-2 tokenizer from "
            "the model checkpoint (no tokenizer is downloaded here)"
        )

    limit = int(max_length) if int(max_length) > 0 else None
    if limit is None:
        model_max = getattr(tokenizer, "model_max_length", None)
        if isinstance(model_max, int) and 0 < model_max < 10**8:
            limit = model_max

    examples: list[EncodedExample] = []
    for text, sentiment_label in zip(
        (record[text_field] for record in records), labels, strict=True
    ):
        encoded = tokenizer(
            text,
            truncation=limit is not None,
            max_length=limit,
        )
        input_ids = list(encoded["input_ids"])
        attention_mask = list(
            encoded.get("attention_mask", [1] * len(input_ids))
        )
        if len(attention_mask) != len(input_ids):
            raise ValueError(
                "tokenizer returned attention_mask/input_ids of different lengths"
            )
        examples.append(
            EncodedExample(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=list(input_ids),
                sentiment_label=sentiment_label,
            )
        )
    if not examples:
        raise ValueError(f"dataset {path} contains no usable examples")

    seed = int(getattr(config, "seed", 0))
    order = list(range(len(examples)))
    random.Random(seed).shuffle(order)

    fraction = float(valid_fraction)
    if not 0.0 <= fraction < 1.0:
        raise ValueError(f"valid_fraction must be in [0, 1), got {fraction}")
    valid_count = int(len(examples) * fraction) if fraction > 0 else 0
    if fraction > 0 and valid_count == 0:
        valid_count = 1
    valid_count = min(valid_count, len(examples) - 1) if len(examples) > 1 else 0
    valid_order = order[:valid_count]
    train_order = order[valid_count:]

    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    if pad_token_id is None:
        pad_token_id = getattr(tokenizer, "eos_token_id", 0)

    def split(indices: Sequence[int], is_train: bool) -> DatasetSplit:
        return DatasetSplit(
            examples=[examples[index] for index in indices],
            batch_size=max(1, int(batch_size)),
            shuffle=bool(is_train and shuffle_train),
            seed=seed + (1 if is_train else 2),
            pad_token_id=int(pad_token_id or 0),
        )

    num_labels: int | None = None
    if labels and any(label is not None for label in labels):
        numeric = [label for label in labels if label is not None]
        num_labels = max(max(numeric) + 1, len(label_to_index))
        num_labels = max(num_labels, int(getattr(config, "sentiment_num_labels", 0) or 0))

    return LoadedDataset(
        train=split(train_order, True),
        validation=split(valid_order, False),
        num_examples=len(examples),
        num_labels=num_labels,
    )


__all__ = ["DatasetSplit", "EncodedExample", "LoadedDataset", "load_dataset"]
