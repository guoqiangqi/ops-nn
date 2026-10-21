"""CPU unit tests for the UnionSparseMeta metadata contract."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from golden import build_union_sparse_meta


def test_reference_example():
    indices = torch.tensor([[[0, -1], [0, 1], [1, -1]]], dtype=torch.int32)
    counts = torch.tensor([[1, 2, 1]], dtype=torch.int32)
    result = build_union_sparse_meta(
        indices,
        counts,
        torch.tensor([0, 3], dtype=torch.int32),
        torch.tensor([0, 10], dtype=torch.int32),
        max_union_sparse_count=16,
    )
    assert result.union_sparse_idx[0, 0, :3].tolist() == [0, 1, -1]
    assert result.union_sparse_count.tolist() == [[2]]
    assert result.exact_mask[0, 0, :10].tolist() == [3] * 8 + [6, 4]
    assert torch.count_nonzero(result.exact_mask[0, 0, 10:]).item() == 0


def test_duplicates_are_deduplicated():
    indices = torch.tensor(
        [[[0, 0, -1], [0, 1, 1], [1, 1, -1]]],
        dtype=torch.int32,
    )
    counts = torch.tensor([[2, 3, 2]], dtype=torch.int32)
    result = build_union_sparse_meta(
        indices,
        counts,
        torch.tensor([0, 3], dtype=torch.int32),
        torch.tensor([0, 10], dtype=torch.int32),
        max_union_sparse_count=16,
    )
    assert result.union_sparse_idx[0, 0, :3].tolist() == [0, 1, -1]
    assert result.union_sparse_count.tolist() == [[2]]


def test_empty_queries_have_zero_groups():
    result = build_union_sparse_meta(
        torch.empty((2, 0, 3), dtype=torch.int32),
        torch.empty((2, 0), dtype=torch.int32),
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([0], dtype=torch.int32),
        max_union_sparse_count=8,
    )
    assert result.union_sparse_idx.shape == (2, 0, 8)
    assert result.union_sparse_count.shape == (2, 0)
    assert result.exact_mask.shape == (2, 0, 64)
