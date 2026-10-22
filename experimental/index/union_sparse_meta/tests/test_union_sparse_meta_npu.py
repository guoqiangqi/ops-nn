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


def _model_like_topk512_inputs(heads, q_lengths, kv_lengths, top_k, seed):
    """Build sorted model-shaped indices with variable sparse counts."""
    generator = torch.Generator().manual_seed(seed)
    total_q = sum(q_lengths)
    cu_q = [0]
    cu_kv = [0]
    for length in q_lengths:
        cu_q.append(cu_q[-1] + length)
    for length in kv_lengths:
        cu_kv.append(cu_kv[-1] + length)

    indices = torch.full((heads, total_q, top_k), -1, dtype=torch.int32)
    counts = torch.zeros((heads, total_q), dtype=torch.int32)
    desired_counts = (0, 1, 63, 128, 256, 512)
    row_linear = 0
    for q_len, kv_len in zip(q_lengths, kv_lengths):
        for local_q in range(q_len):
            causal_blocks = max(
                0,
                min((kv_len + 7) // 8, (kv_len - q_len + local_q) // 8 + 1),
            )
            desired = min(desired_counts[row_linear % len(desired_counts)], top_k)
            count = min(desired, causal_blocks)
            counts[:, row_linear] = count
            if count:
                for head in range(heads):
                    selected = torch.randperm(causal_blocks, generator=generator)[:count].sort().values
                    indices[head, row_linear, :count] = selected
            row_linear += 1
    return (
        indices,
        counts,
        torch.tensor(cu_q, dtype=torch.int32),
        torch.tensor(cu_kv, dtype=torch.int32),
        max(1, max((length + 7) // 8 for length in kv_lengths)),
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


@pytest.mark.parametrize("union_size", [8, 16, 32])
def test_model_like_topk512_generalization(union_size):
    heads = 16
    q_lengths = [17, 33, 9, 1]
    kv_lengths = [8192, 4096, 2048, 6144]
    top_k = 512
    indices, counts, cu_q, cu_kv, max_blocks = _model_like_topk512_inputs(
        heads,
        q_lengths,
        kv_lengths,
        top_k,
        20261021 + union_size,
    )
    assert int(counts.min()) == 0
    assert int(counts.max()) == top_k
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


def test_model_like_topk512_with_shorter_effective_lengths():
    heads = 16
    q_storage_lengths = [24, 40, 16, 8]
    kv_storage_lengths = [8192, 4096, 2048, 6144]
    seq_q = torch.tensor([13, 29, 7, 1], dtype=torch.int32)
    seq_kv = torch.tensor([7168, 3072, 1536, 5120], dtype=torch.int32)
    indices, counts, cu_q, cu_kv, max_blocks = _model_like_topk512_inputs(
        heads,
        q_storage_lengths,
        kv_storage_lengths,
        512,
        20262021,
    )
    capacity = min(32 * 512, max((int(v) + 7) // 8 for v in seq_kv))
    expected = build_union_sparse_meta(
        indices,
        counts,
        cu_q,
        cu_kv,
        seq_used_q=seq_q,
        seq_used_kv=seq_kv,
        union_size=32,
        max_union_sparse_count=capacity,
    )
    actual = cann_ops_nn.union_sparse_meta(
        indices.npu(),
        counts.npu(),
        cu_q,
        cu_kv,
        seq_used_q=seq_q,
        seq_used_kv=seq_kv,
        union_size=32,
        max_union_sparse_count=capacity,
    )
    assert max_blocks == 1024
    assert expected.union_sparse_idx.shape[1] == 4
    assert actual[0].shape[1] == 4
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


def test_seq_used_shorter_than_storage_is_accepted():
    indices, counts, cu_q, cu_kv, _ = _packed_inputs(1, [8], [16], 2, 8, 7)
    expected = build_union_sparse_meta(
        indices,
        counts,
        cu_q,
        cu_kv,
        seq_used_q=torch.tensor([7], dtype=torch.int32),
        seq_used_kv=torch.tensor([12], dtype=torch.int32),
        max_union_sparse_count=16,
    )
    actual = cann_ops_nn.union_sparse_meta(
        indices.npu(),
        counts.npu(),
        cu_q,
        cu_kv,
        seq_used_q=torch.tensor([7], dtype=torch.int32),
        seq_used_kv=torch.tensor([12], dtype=torch.int32),
        max_union_sparse_count=16,
    )
    for got, want in zip(actual, (
        expected.union_sparse_idx,
        expected.union_sparse_count,
        expected.exact_mask,
    )):
        torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0, equal_nan=False)


@pytest.mark.parametrize("value", [-1, 17])
def test_rejects_seq_used_outside_storage_capacity(value):
    indices, counts, cu_q, cu_kv, _ = _packed_inputs(1, [8], [16], 2, 8, 8)
    with pytest.raises(RuntimeError, match="seq_used_q"):
        cann_ops_nn.union_sparse_meta(
            indices.npu(),
            counts.npu(),
            cu_q,
            cu_kv,
            seq_used_q=torch.tensor([value], dtype=torch.int32),
            max_union_sparse_count=16,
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


def test_effective_lengths_control_groups_causal_and_kv_tail():
    indices, counts, cu_q, cu_kv, _ = _packed_inputs(
        1, [40, 40], [8192, 16384], 8, 32, 20261022
    )
    seq_q = torch.tensor([33, 17], dtype=torch.int32)
    seq_kv = torch.tensor([4096, 2048], dtype=torch.int32)
    expected = build_union_sparse_meta(
        indices,
        counts,
        cu_q,
        cu_kv,
        seq_used_q=seq_q,
        seq_used_kv=seq_kv,
        union_size=32,
        max_union_sparse_count=256,
    )
    actual = cann_ops_nn.union_sparse_meta(
        indices.npu(),
        counts.npu(),
        cu_q,
        cu_kv,
        seq_used_q=seq_q,
        seq_used_kv=seq_kv,
        union_size=32,
        max_union_sparse_count=256,
    )
    assert expected.union_sparse_idx.shape[1] == 3
    assert actual[0].shape[1] == 3
    for got, want in zip(actual, (
        expected.union_sparse_idx,
        expected.union_sparse_count,
        expected.exact_mask,
    )):
        torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0, equal_nan=False)


@pytest.mark.parametrize(
    ("use_q", "use_kv"),
    [(False, False), (True, False), (False, True), (True, True)],
)
def test_seq_used_inputs_are_independently_optional(use_q, use_kv):
    indices, counts, cu_q, cu_kv, _ = _packed_inputs(
        1, [40, 40], [4096, 8192], 8, 32, 2200 + int(use_q) * 2 + int(use_kv)
    )
    seq_q = torch.tensor([33, 17], dtype=torch.int32) if use_q else None
    seq_kv = torch.tensor([3072, 2048], dtype=torch.int32) if use_kv else None
    expected = build_union_sparse_meta(
        indices,
        counts,
        cu_q,
        cu_kv,
        seq_used_q=seq_q,
        seq_used_kv=seq_kv,
        union_size=32,
        max_union_sparse_count=256,
    )
    actual = cann_ops_nn.union_sparse_meta(
        indices.npu(),
        counts.npu(),
        cu_q,
        cu_kv,
        seq_used_q=seq_q,
        seq_used_kv=seq_kv,
        union_size=32,
        max_union_sparse_count=256,
    )
    for got, want in zip(actual, (
        expected.union_sparse_idx,
        expected.union_sparse_count,
        expected.exact_mask,
    )):
        torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0, equal_nan=False)


def test_zero_effective_lengths_ignore_packed_padding():
    indices, counts, cu_q, cu_kv, _ = _packed_inputs(
        1, [8, 8], [8192, 8192], 4, 8, 20261023
    )
    expected_q0 = build_union_sparse_meta(
        indices,
        counts,
        cu_q,
        cu_kv,
        seq_used_q=torch.tensor([0, 0], dtype=torch.int32),
        union_size=8,
        max_union_sparse_count=32,
    )
    actual_q0 = cann_ops_nn.union_sparse_meta(
        indices.npu(),
        counts.npu(),
        cu_q,
        cu_kv,
        seq_used_q=torch.tensor([0, 0], dtype=torch.int32),
        union_size=8,
        max_union_sparse_count=32,
    )
    assert actual_q0[0].shape[1] == 0
    assert expected_q0.union_sparse_idx.shape[1] == 0

    expected_kv0 = build_union_sparse_meta(
        indices,
        counts,
        cu_q,
        cu_kv,
        seq_used_kv=torch.tensor([0, 0], dtype=torch.int32),
        union_size=8,
        max_union_sparse_count=1,
    )
    actual_kv0 = cann_ops_nn.union_sparse_meta(
        indices.npu(),
        counts.npu(),
        cu_q,
        cu_kv,
        seq_used_kv=torch.tensor([0, 0], dtype=torch.int32),
        union_size=8,
        max_union_sparse_count=1,
    )
    assert actual_kv0[1].count_nonzero().item() == 0
    assert actual_kv0[2].count_nonzero().item() == 0
    for got, want in zip(actual_kv0, (
        expected_kv0.union_sparse_idx,
        expected_kv0.union_sparse_count,
        expected_kv0.exact_mask,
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


def test_wide_block_mask_path_crosses_half_and_upper_boundary():
    indices = torch.tensor([[[511, 512, 1023]]], dtype=torch.int32)
    counts = torch.tensor([[3]], dtype=torch.int32)
    cu_q = torch.tensor([0, 1], dtype=torch.int32)
    cu_kv = torch.tensor([0, 8192], dtype=torch.int32)
    expected = build_union_sparse_meta(
        indices,
        counts,
        cu_q,
        cu_kv,
        union_size=8,
        max_union_sparse_count=32,
    )
    actual = cann_ops_nn.union_sparse_meta(
        indices.npu(),
        counts.npu(),
        cu_q,
        cu_kv,
        union_size=8,
        max_union_sparse_count=32,
    )
    assert expected.union_sparse_idx[0, 0, :3].tolist() == [511, 512, 1023]
    for got, want in zip(
        actual,
        (
            expected.union_sparse_idx,
            expected.union_sparse_count,
            expected.exact_mask,
        ),
    ):
        torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0, equal_nan=False)


def test_warp_merge_path_crosses_2048_block_region_boundaries():
    indices = torch.tensor(
        [[[1007, 1008, 2015, 2016, 2047]]],
        dtype=torch.int32,
    )
    counts = torch.tensor([[5]], dtype=torch.int32)
    cu_q = torch.tensor([0, 1], dtype=torch.int32)
    cu_kv = torch.tensor([0, 16384], dtype=torch.int32)
    expected = build_union_sparse_meta(
        indices,
        counts,
        cu_q,
        cu_kv,
        union_size=8,
        max_union_sparse_count=40,
    )
    actual = cann_ops_nn.union_sparse_meta(
        indices.npu(),
        counts.npu(),
        cu_q,
        cu_kv,
        union_size=8,
        max_union_sparse_count=40,
    )
    assert expected.union_sparse_idx[0, 0, :5].tolist() == [
        1007,
        1008,
        2015,
        2016,
        2047,
    ]
    for got, want in zip(
        actual,
        (
            expected.union_sparse_idx,
            expected.union_sparse_count,
            expected.exact_mask,
        ),
    ):
        torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0, equal_nan=False)


@pytest.mark.parametrize(
    ("heads", "q_lengths", "kv_lengths", "top_k", "union_size"),
    [
        (1, [32], [0], 1, 8),
        (1, [1], [1], 1, 8),
        (1, [7], [7], 3, 8),
        (2, [8], [8], 4, 16),
        (2, [9], [8], 8, 16),
        (2, [8], [9], 8, 16),
        (3, [15, 16, 17], [7, 8, 9], 6, 8),
        (4, [31, 32, 33], [63, 64, 65], 8, 32),
        (2, [0, 0, 1, 0], [0, 3, 8, 16], 5, 8),
        (4, [65, 66], [511, 513], 16, 16),
        (2, [127], [1023], 32, 32),
        (1, [128], [1024], 16, 32),
    ],
    ids=[
        "empty-kv",
        "single-token",
        "partial-kv-block",
        "full-block",
        "q-tail",
        "kv-tail",
        "multi-request-small-tail",
        "slot-31-and-request-boundaries",
        "zero-query-requests",
        "kv-511-513",
        "kv-1023",
        "wide-1024",
    ],
)
def test_generalized_boundary_length_matrix(
    heads, q_lengths, kv_lengths, top_k, union_size
):
    indices, counts, cu_q, cu_kv, max_blocks = _packed_inputs(
        heads,
        q_lengths,
        kv_lengths,
        top_k,
        union_size,
        0xB10C0000 + top_k * 131 + union_size + heads,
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


def test_blocks_beyond_effective_kv_are_filtered_from_union():
    indices = torch.tensor([[[1], [1]]], dtype=torch.int32)
    counts = torch.ones((1, 2), dtype=torch.int32)
    cu_q = torch.tensor([0, 2], dtype=torch.int32)
    cu_kv = torch.tensor([0, 16], dtype=torch.int32)
    seq_used_kv = torch.tensor([0], dtype=torch.int32)
    expected = build_union_sparse_meta(
        indices,
        counts,
        cu_q,
        cu_kv,
        seq_used_kv=seq_used_kv,
        union_size=8,
        max_union_sparse_count=1,
    )
    actual = cann_ops_nn.union_sparse_meta(
        indices.npu(),
        counts.npu(),
        cu_q,
        cu_kv,
        seq_used_kv=seq_used_kv,
        union_size=8,
        max_union_sparse_count=1,
    )
    assert expected.union_sparse_count.tolist() == [[0]]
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
    for case_id in range(60):
        heads = rng.randint(1, 4)
        batch = rng.randint(1, 4)
        top_k = rng.randint(1, 16)
        union_size = rng.choice([8, 16, 32])
        q_lengths = [rng.randint(0, 33) for _ in range(batch)]
        kv_lengths = [
            rng.randint(max(q_len, 0), max(q_len, 0) + 300)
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
