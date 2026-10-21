"""A5 precision tests for UnionSparseMeta through the torch.ops wrapper."""

from __future__ import annotations

import pytest
import random
import torch
import torch_npu  # noqa: F401

try:
    import cann_ops_nn as cann_ops_nn
    if not hasattr(cann_ops_nn, "union_sparse_meta"):
        raise ImportError("cann_ops_nn does not expose union_sparse_meta")
except ImportError:
    import cann_ops_nn_custom as cann_ops_nn

from golden import build_union_sparse_meta


def _packed_inputs(heads, q_lengths, kv_lengths, top_k, union_size, seed):
    generator = torch.Generator().manual_seed(seed)
    total_q = sum(q_lengths)
    cu_q = [0]
    cu_kv = [0]
    for length in q_lengths:
        cu_q.append(cu_q[-1] + length)
    for length in kv_lengths:
        cu_kv.append(cu_kv[-1] + length)
    max_blocks = max(1, max((v + 7) // 8 for v in kv_lengths))
    indices = torch.full((heads, total_q, top_k), -1, dtype=torch.int32)
    counts = torch.zeros((heads, total_q), dtype=torch.int32)
    q_offset = 0
    for q_len, kv_len in zip(q_lengths, kv_lengths):
        valid_blocks = (kv_len + 7) // 8
        for local in range(q_len):
            causal_limit = max(0, min(valid_blocks, (kv_len - q_len + local) // 8 + 1))
            count = min(top_k, causal_limit)
            counts[:, q_offset + local] = count
            if count:
                sampled = torch.randint(0, causal_limit, (heads, count), generator=generator).sort(dim=1).values
                indices[:, q_offset + local, :count] = sampled
        q_offset += q_len
    return (
        indices,
        counts,
        torch.tensor(cu_q, dtype=torch.int32),
        torch.tensor(cu_kv, dtype=torch.int32),
        max_blocks,
    )


@pytest.mark.parametrize("union_size", [8, 16, 32])
def test_union_sparse_meta_exact(union_size):
    heads = 2
    q_lengths = [1, 17, 3, 0, 9]
    kv_lengths = [17, 33, 8, 0, 41]
    top_k = 6
    indices, counts, cu_q, cu_kv, max_blocks = _packed_inputs(
        heads, q_lengths, kv_lengths, top_k, union_size, 20261020 + union_size
    )
    capacity = min(union_size * top_k, max_blocks)
    expected = build_union_sparse_meta(
        indices,
        counts,
        cu_q,
        cu_kv,
        union_size=union_size,
        max_union_sparse_count=capacity,
    )
    actual = cann_ops_nn.union_sparse_meta(
        indices.npu(),
        counts.npu(),
        cu_q,
        cu_kv,
        union_size=union_size,
        max_union_sparse_count=capacity,
    )
    for got, want in zip(
        actual,
        (
            expected.union_sparse_idx,
            expected.union_sparse_count,
            expected.exact_mask,
        ),
    ):
        torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0, equal_nan=False)


def test_rejects_capacity_below_static_bound():
    indices, counts, cu_q, cu_kv, max_blocks = _packed_inputs(2, [8], [64], 16, 32, 1)
    capacity = min(32 * 16, max_blocks)
    with pytest.raises(RuntimeError, match="safe lower bound"):
        cann_ops_nn.union_sparse_meta(
            indices.npu(),
            counts.npu(),
            cu_q,
            cu_kv,
            union_size=32,
            max_union_sparse_count=capacity - 1,
        )


def test_union_size_32_sets_sign_bit():
    indices, counts, cu_q, cu_kv, max_blocks = _packed_inputs(
        1, [32], [64], 5, 32, 31031
    )
    capacity = min(32 * 5, max_blocks)
    expected = build_union_sparse_meta(
        indices,
        counts,
        cu_q,
        cu_kv,
        union_size=32,
        max_union_sparse_count=capacity,
    )
    actual = cann_ops_nn.union_sparse_meta(
        indices.npu(),
        counts.npu(),
        cu_q,
        cu_kv,
        union_size=32,
        max_union_sparse_count=capacity,
    )
    assert any(int(v) < 0 for v in actual[2].cpu().flatten())
    for got, want in zip(
        actual,
        (
            expected.union_sparse_idx,
            expected.union_sparse_count,
            expected.exact_mask,
        ),
    ):
        torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0, equal_nan=False)


def test_all_empty_queries_produce_zero_groups():
    indices, counts, cu_q, cu_kv, max_blocks = _packed_inputs(
        2, [0, 0], [0, 8], 3, 8, 0
    )
    capacity = min(8 * 3, max_blocks)
    actual = cann_ops_nn.union_sparse_meta(
        indices.npu(),
        counts.npu(),
        cu_q,
        cu_kv,
        union_size=8,
        max_union_sparse_count=capacity,
    )
    assert tuple(actual[0].shape) == (2, 0, capacity)
    assert tuple(actual[1].shape) == (2, 0)
    assert tuple(actual[2].shape) == (2, 0, capacity * 8)


def test_seq_used_mismatch_is_rejected():
    indices, counts, cu_q, cu_kv, _ = _packed_inputs(1, [8], [16], 2, 8, 7)
    with pytest.raises(RuntimeError, match="seq_used_q"):
        cann_ops_nn.union_sparse_meta(
            indices.npu(),
            counts.npu(),
            cu_q,
            cu_kv,
            seq_used_q=torch.tensor([7], dtype=torch.int32),
        )


def test_matching_seq_used_inputs_are_accepted():
    indices, counts, cu_q, cu_kv, max_blocks = _packed_inputs(
        2, [8, 3], [64, 32], 4, 8, 13
    )
    capacity = min(8 * 4, max_blocks)
    expected = build_union_sparse_meta(
        indices,
        counts,
        cu_q,
        cu_kv,
        union_size=8,
        max_union_sparse_count=capacity,
    )
    actual = cann_ops_nn.union_sparse_meta(
        indices.npu(),
        counts.npu(),
        cu_q,
        cu_kv,
        seq_used_q=torch.tensor([8, 3], dtype=torch.int32),
        seq_used_kv=torch.tensor([64, 32], dtype=torch.int32),
        union_size=8,
        max_union_sparse_count=capacity,
    )
    for got, want in zip(actual, (
        expected.union_sparse_idx,
        expected.union_sparse_count,
        expected.exact_mask,
    )):
        torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0, equal_nan=False)


def test_duplicate_indices_are_deduplicated():
    indices = torch.tensor(
        [[[0, 0, -1, -1], [0, 1, 1, -1], [1, 1, -1, -1]]],
        dtype=torch.int32,
    )
    counts = torch.tensor([[2, 3, 2]], dtype=torch.int32)
    cu_q = torch.tensor([0, 3], dtype=torch.int32)
    cu_kv = torch.tensor([0, 10], dtype=torch.int32)
    expected = build_union_sparse_meta(
        indices, counts, cu_q, cu_kv, max_union_sparse_count=16
    )
    actual = cann_ops_nn.union_sparse_meta(
        indices.npu(),
        counts.npu(),
        cu_q,
        cu_kv,
        max_union_sparse_count=16,
    )
    for got, want in zip(actual, (
        expected.union_sparse_idx,
        expected.union_sparse_count,
        expected.exact_mask,
    )):
        torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0, equal_nan=False)


def test_non_divisible_work_distribution():
    indices, counts, cu_q, cu_kv, max_blocks = _packed_inputs(
        3, [264], [1024], 4, 8, 26499
    )
    capacity = min(8 * 4, max_blocks)
    expected = build_union_sparse_meta(
        indices,
        counts,
        cu_q,
        cu_kv,
        union_size=8,
        max_union_sparse_count=capacity,
    )
    actual = cann_ops_nn.union_sparse_meta(
        indices.npu(),
        counts.npu(),
        cu_q,
        cu_kv,
        union_size=8,
        max_union_sparse_count=capacity,
    )
    assert expected.union_sparse_idx.shape[1] == 33
    for got, want in zip(actual, (
        expected.union_sparse_idx,
        expected.union_sparse_count,
        expected.exact_mask,
    )):
        torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0, equal_nan=False)


def test_block_mask_ub_chunk_fallback():
    indices = torch.zeros((1, 1, 1), dtype=torch.int32)
    counts = torch.ones((1, 1), dtype=torch.int32)
    cu_q = torch.tensor([0, 1], dtype=torch.int32)
    # More logical blocks than fit in one A5 UB block-mask buffer.
    cu_kv = torch.tensor([0, 262144], dtype=torch.int32)
    expected = build_union_sparse_meta(
        indices,
        counts,
        cu_q,
        cu_kv,
        union_size=8,
        max_union_sparse_count=8,
    )
    actual = cann_ops_nn.union_sparse_meta(
        indices.npu(),
        counts.npu(),
        cu_q,
        cu_kv,
        union_size=8,
        max_union_sparse_count=8,
    )
    for got, want in zip(
        actual,
        (
            expected.union_sparse_idx,
            expected.union_sparse_count,
            expected.exact_mask,
        ),
    ):
        torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0, equal_nan=False)


def test_randomized_small_cases():
    rng = random.Random(20261020)
    for case_id in range(20):
        heads = rng.randint(1, 3)
        batch = rng.randint(1, 4)
        top_k = rng.randint(1, 10)
        union_size = rng.choice([8, 16, 32])
        q_lengths = [rng.randint(0, 25) for _ in range(batch)]
        kv_lengths = [
            rng.randint(max(q_len, 0), max(q_len, 0) + 70)
            for q_len in q_lengths
        ]
        indices, counts, cu_q, cu_kv, max_blocks = _packed_inputs(
            heads,
            q_lengths,
            kv_lengths,
            top_k,
            union_size,
            9000 + case_id,
        )
        capacity = min(union_size * top_k, max_blocks)
        expected = build_union_sparse_meta(
            indices,
            counts,
            cu_q,
            cu_kv,
            union_size=union_size,
            max_union_sparse_count=capacity,
        )
        actual = cann_ops_nn.union_sparse_meta(
            indices.npu(),
            counts.npu(),
            cu_q,
            cu_kv,
            union_size=union_size,
            max_union_sparse_count=capacity,
        )
        for got, want in zip(
            actual,
            (
                expected.union_sparse_idx,
                expected.union_sparse_count,
                expected.exact_mask,
            ),
        ):
            torch.testing.assert_close(
                got.cpu(), want, rtol=0, atol=0, equal_nan=False
            )
