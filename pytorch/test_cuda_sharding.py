"""Standalone tests for the Windows/CUDA sharding helpers.

Run with: python3 -m unittest discover -s pytorch -p 'test_*.py'
"""

from __future__ import annotations

import sys
import unittest
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from pytorch.cuda_sharding import (  # noqa: E402
    all_reduce_mean,
    get_rank,
    get_world_size,
    is_distributed,
    is_main_process,
    shard_dataset_split,
    shard_indices,
)


@dataclass
class FakeSplit:
    examples: list[int]
    batch_size: int = 2
    shuffle: bool = False
    seed: int = 0
    pad_token_id: int = 0


class ShardingTests(unittest.TestCase):
    def test_shard_indices_are_disjoint_and_complete(self):
        shards = [shard_indices(11, rank, 4) for rank in range(4)]
        self.assertEqual(sorted(x for shard in shards for x in shard), list(range(11)))
        for i, shard in enumerate(shards):
            for other in shards[i + 1 :]:
                self.assertFalse(set(shard) & set(other))

    def test_shard_indices_deterministic(self):
        self.assertEqual(shard_indices(10, 1, 3), shard_indices(10, 1, 3))

    def test_invalid_rank_raises(self):
        with self.assertRaises(ValueError):
            shard_indices(4, 3, 3)
        with self.assertRaises(ValueError):
            shard_indices(4, 0, 0)

    def test_shard_dataset_split_preserves_metadata(self):
        split = FakeSplit(list(range(9)), batch_size=3, shuffle=True, seed=7, pad_token_id=1)
        shard = shard_dataset_split(split, 1, 3)
        self.assertEqual(shard.examples, [3, 4, 5])
        self.assertEqual(shard.batch_size, 3)
        self.assertTrue(shard.shuffle)
        self.assertEqual(shard.seed, 7)
        self.assertEqual(shard.pad_token_id, 1)

    def test_non_distributed_helpers(self):
        self.assertFalse(is_distributed())
        self.assertEqual(get_rank(), 0)
        self.assertEqual(get_world_size(), 1)
        self.assertTrue(is_main_process())
        self.assertEqual(all_reduce_mean(3.5), 3.5)


if __name__ == "__main__":
    unittest.main()
