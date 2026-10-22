"""CPU unit tests for the UnionSparseMeta metadata contract."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from golden import build_union_sparse_meta, build_union_sparse_meta_fast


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


def test_seq_used_limits_query_padding_and_kv_tail():
    indices = torch.zeros((1, 16, 2), dtype=torch.int32)
    counts = torch.ones((1, 16), dtype=torch.int32)
    result = build_union_sparse_meta(
        indices,
        counts,
        torch.tensor([0, 8, 16], dtype=torch.int32),
        torch.tensor([0, 16, 32], dtype=torch.int32),
        seq_used_q=torch.tensor([6, 4], dtype=torch.int32),
        seq_used_kv=torch.tensor([8, 4], dtype=torch.int32),
        union_size=8,
        max_union_sparse_count=8,
    )
    assert result.union_sparse_idx.shape == (1, 2, 8)
    assert result.union_sparse_count.tolist() == [[1, 1]]
    assert result.exact_mask.shape == (1, 2, 64)
    assert result.exact_mask[0, 0, :8].tolist() == [63, 63, 63, 62, 60, 56, 48, 32]
    assert result.exact_mask[0, 1, :8].tolist() == [15, 14, 12, 8, 0, 0, 0, 0]


def test_vectorized_reference_matches_scalar_reference():
    generator = torch.Generator().manual_seed(20261022)
    heads, total_q, top_k = 2, 69, 12
    indices = torch.full((heads, total_q, top_k), -1, dtype=torch.int32)
    counts = torch.zeros((heads, total_q), dtype=torch.int32)
    for head in range(heads):
        for row in range(total_q):
            count = int(torch.randint(0, top_k + 1, (), generator=generator))
            values = torch.randint(0, 40, (count,), generator=generator)
            indices[head, row, :count] = torch.sort(values).values
            counts[head, row] = count

    arguments = (
        indices,
        counts,
        torch.tensor([0, 64, total_q], dtype=torch.int32),
        torch.tensor([0, 257, 321], dtype=torch.int32),
    )
    options = {
        "seq_used_q": torch.tensor([61, 5], dtype=torch.int32),
        "seq_used_kv": torch.tensor([250, 64], dtype=torch.int32),
        "union_size": 32,
        "max_union_sparse_count": 41,
    }
    expected = build_union_sparse_meta(*arguments, **options)
    actual = build_union_sparse_meta_fast(*arguments, **options)

    assert torch.equal(actual.union_sparse_idx, expected.union_sparse_idx)
    assert torch.equal(actual.union_sparse_count, expected.union_sparse_count)
    assert torch.equal(actual.exact_mask, expected.exact_mask)
