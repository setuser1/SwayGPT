"""Offline dataset loader tests (V2-B verification).

The loader must read only local JSONL/CSV files, use the caller-supplied
tokenizer, and produce deterministic batches whose labels are usable by the
trainer's sentiment auxiliary term.  These tests use a small fake tokenizer so
no checkpoint download or network access is involved.
"""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path

import pytest
import torch

from dynamic_gpt2.config import DynamicConfig
from dynamic_gpt2.data import load_dataset

_TOKEN_IDS = {
    "alpha": [11],
    "beta": [12, 13],
    "gamma": [14],
    "delta": [15],
    "epsilon": [16],
}


class _FakeTokenizer:
    """Deterministic in-memory tokenizer; records every encode call."""

    model_max_length: int | None = None
    pad_token_id = 0
    eos_token_id = 1

    def __init__(self) -> None:
        self.calls: list[tuple[str, bool, int | None]] = []

    def __call__(self, text, truncation=False, max_length=None):
        self.calls.append((text, truncation, max_length))
        ids = [token for word in text.split() for token in _TOKEN_IDS[word]]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )


def _all_batches(split) -> list[dict]:
    return [batch for batch in split]


def test_load_dataset_reads_jsonl_and_emits_labeled_batches(tmp_path):
    path = tmp_path / "corpus.jsonl"
    rows = [
        {"text": "alpha", "label": 0},
        {"text": "beta", "label": 1},
        {"text": "gamma", "label": 2},
        {"text": "delta", "label": 0},
        {"text": "epsilon", "label": 1},
        {"text": "alpha beta", "label": 2},
    ]
    _write_jsonl(path, rows)
    config = DynamicConfig(seed=0, dataset_path=str(path), dataset_format="jsonl")
    tokenizer = _FakeTokenizer()

    data = load_dataset(
        config, tokenizer, batch_size=2, valid_fraction=1 / 3, shuffle_train=False
    )

    assert data.num_examples == 6
    assert data.num_labels == 3
    assert len(data.train.examples) + len(data.validation.examples) == 6
    assert len(_all_batches(data.train)) == 2
    assert len(_all_batches(data.validation)) == 1

    seen: list[tuple[int, ...]] = []
    for split in (data.train, data.validation):
        for batch in _all_batches(split):
            assert batch["input_ids"].dtype == torch.long
            assert batch["sentiment_labels"].dtype == torch.long
            for ids, labels, mask, sentiment in zip(
                batch["input_ids"],
                batch["labels"],
                batch["attention_mask"],
                batch["sentiment_labels"],
            ):
                real_ids = ids[mask == 1].tolist()
                assert labels[mask == 1].tolist() == real_ids
                assert labels[mask == 0].tolist() == [-100] * int((mask == 0).sum())
                assert ids[mask == 0].tolist() == [0] * int((mask == 0).sum())
                expected_label = next(
                    row["label"]
                    for row in rows
                    if [t for word in row["text"].split() for t in _TOKEN_IDS[word]]
                    == real_ids
                )
                assert int(sentiment) == expected_label
                seen.append(tuple(real_ids))
    assert sorted(seen) == sorted(
        tuple(t for word in row["text"].split() for t in _TOKEN_IDS[word])
        for row in rows
    )


def test_load_dataset_reads_csv_and_pads_variable_length_batches(tmp_path):
    path = tmp_path / "corpus.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sentence", "polarity"])
        writer.writerow(["alpha", "positive"])
        writer.writerow(["beta", "negative"])
        writer.writerow(["gamma", "positive"])
    config = DynamicConfig(
        seed=3,
        dataset_path=str(path),
        dataset_format="csv",
        text_field="sentence",
        label_field="polarity",
    )

    data = load_dataset(
        config, _FakeTokenizer(), batch_size=3, valid_fraction=0, shuffle_train=False
    )
    batch = next(iter(data.train))

    assert data.num_examples == 3
    assert data.num_labels == 2  # "positive" -> 0, "negative" -> 1
    assert batch["input_ids"].shape == (3, 2)
    assert sorted(batch["attention_mask"].tolist()) == [[1, 0], [1, 0], [1, 1]]
    assert batch["labels"].tolist() == [
        [token if mask else -100 for token, mask in zip(ids, mask_row)]
        for ids, mask_row in zip(batch["input_ids"], batch["attention_mask"])
    ]
    assert sorted(
        zip(
            [ids[mask == 1].tolist() for ids, mask in zip(batch["input_ids"], batch["attention_mask"])],
            batch["sentiment_labels"].tolist(),
        )
    ) == [([11], 0), ([12, 13], 1), ([14], 0)]


def test_string_labels_get_stable_indices_and_numeric_labels_pass_through(tmp_path):
    path = tmp_path / "corpus.jsonl"
    _write_jsonl(
        path,
        [
            {"text": "alpha", "label": "pos"},
            {"text": "beta", "label": "neg"},
            {"text": "gamma", "label": "pos"},
            {"text": "delta", "label": "neutral"},
            {"text": "epsilon", "label": 7},
        ],
    )
    config = DynamicConfig(seed=4, dataset_path=str(path))

    data = load_dataset(
        config, _FakeTokenizer(), batch_size=5, valid_fraction=0, shuffle_train=False
    )
    batch = next(iter(data.train))

    assert sorted(
        zip(
            [ids[mask == 1].tolist() for ids, mask in zip(batch["input_ids"], batch["attention_mask"])],
            batch["sentiment_labels"].tolist(),
        )
    ) == [([11], 0), ([12, 13], 1), ([14], 0), ([15], 2), ([16], 7)]
    assert data.num_labels == 8


def test_split_is_deterministic_for_a_seed_and_leaves_global_rng_untouched(tmp_path):
    path = tmp_path / "corpus.jsonl"
    _write_jsonl(
        path,
        [{"text": name, "label": index % 2} for index, name in enumerate(_TOKEN_IDS)],
    )
    config = DynamicConfig(seed=11, dataset_path=str(path))
    tokenizer = _FakeTokenizer()

    random.seed(1234)
    before = random.getstate()
    left = load_dataset(config, tokenizer, valid_fraction=0.4)
    assert random.getstate() == before
    right = load_dataset(config, _FakeTokenizer(), valid_fraction=0.4)
    other = load_dataset(
        DynamicConfig(seed=12, dataset_path=str(path)),
        _FakeTokenizer(),
        valid_fraction=0.4,
    )

    def examples(data):
        return [example.input_ids for example in data.train.examples], [
            example.input_ids for example in data.validation.examples
        ]

    assert examples(left) == examples(right)
    assert examples(left) != examples(other)
    assert len(left.validation.examples) >= 1
    assert len(left.train.examples) + len(left.validation.examples) == len(_TOKEN_IDS)


def test_tokenizer_receives_model_limit_and_no_network_is_used(tmp_path, monkeypatch):
    path = tmp_path / "corpus.jsonl"
    _write_jsonl(path, [{"text": "alpha", "label": 0}])
    config = DynamicConfig(seed=5, dataset_path=str(path))
    tokenizer = _FakeTokenizer()
    tokenizer.model_max_length = 5

    def _no_network(*_args, **_kwargs):
        raise AssertionError("load_dataset attempted network access")

    monkeypatch.setattr("socket.socket", _no_network)
    monkeypatch.setattr("urllib.request.urlopen", _no_network)

    data = load_dataset(config, tokenizer)
    assert tokenizer.calls == [("alpha", True, 5)]
    assert next(iter(data.train))["input_ids"].tolist() == [[11]]

    limited = _FakeTokenizer()
    load_dataset(config, limited, max_length=3)
    assert limited.calls == [("alpha", True, 3)]


def test_empty_dataset_path_raises_actionable_error(tmp_path):
    config = DynamicConfig(dataset_path="   ", dataset_format="jsonl")

    with pytest.raises(ValueError, match="dataset_path") as excinfo:
        load_dataset(config, _FakeTokenizer())

    message = str(excinfo.value)
    assert "local" in message
    assert "JSONL" in message and "CSV" in message


def test_mixed_labeled_and_unlabeled_rows_use_ignore_index(tmp_path):
    path = tmp_path / "corpus.jsonl"
    _write_jsonl(
        path,
        [
            {"text": "alpha", "label": 0},
            {"text": "beta"},
            {"text": "gamma", "label": 1},
        ],
    )
    config = DynamicConfig(seed=6, dataset_path=str(path))
    data = load_dataset(
        config, _FakeTokenizer(), batch_size=3, valid_fraction=0, shuffle_train=False
    )
    batch = next(iter(data.train))

    assert "sentiment_labels" in batch
    assert sorted(
        zip(
            [ids[mask == 1].tolist() for ids, mask in zip(batch["input_ids"], batch["attention_mask"])],
            batch["sentiment_labels"].tolist(),
        )
    ) == [([11], 0), ([12, 13], -100), ([14], 1)]
    assert data.num_labels == 2


def test_unlabeled_corpus_omits_sentiment_labels_and_num_labels(tmp_path):
    path = tmp_path / "corpus.jsonl"
    _write_jsonl(path, [{"text": "alpha"}, {"text": "beta"}])
    config = DynamicConfig(seed=7, dataset_path=str(path))

    data = load_dataset(
        config, _FakeTokenizer(), batch_size=2, valid_fraction=0, shuffle_train=False
    )
    batch = next(iter(data.train))

    assert "sentiment_labels" not in batch
    assert data.num_labels is None


def test_malformed_jsonl_and_missing_csv_column_report_actionable_errors(tmp_path):
    bad_jsonl = tmp_path / "bad.jsonl"
    bad_jsonl.write_text('{"text": "alpha", "label": 0}\nnot json\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 2"):
        load_dataset(
            DynamicConfig(dataset_path=str(bad_jsonl)), _FakeTokenizer()
        )

    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("text,other\nalpha,0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="label"):
        load_dataset(
            DynamicConfig(dataset_path=str(bad_csv), dataset_format="csv"),
            _FakeTokenizer(),
        )
