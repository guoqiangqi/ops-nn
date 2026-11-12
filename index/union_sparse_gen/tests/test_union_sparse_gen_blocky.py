# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Full-output NPU regression for blockY specializations and metadata bounds."""

import pytest
import torch
import torch_npu  # noqa: F401
import cann_ops_nn_custom as ops

from golden import build_union_sparse_gen_fast


def check(idx, count, cq, ck, *, block_y, union_size, sq=None, sk=None):
    expected = build_union_sparse_gen_fast(
        idx,
        count,
        cq,
        ck,
        seq_used_q=sq,
        seq_used_kv=sk,
        block_shape=[1, block_y],
        union_size=union_size,
        mask_type=1,
    )
    actual = ops.union_sparse_gen(
        idx.npu(),
        count.npu(),
        cq,
        ck,
        sq,
        sk,
        block_shape=[1, block_y],
        union_size=union_size,
        mask_type=1,
    )
    for got, want in zip(
        actual,
        (expected.union_sparse_idx, expected.union_sparse_count, expected.exact_mask),
    ):
        assert got.dtype == torch.int32
        assert torch.equal(got.cpu(), want)
    return actual


@pytest.mark.parametrize("block_y", [128])
@pytest.mark.parametrize("union_size", [8])
@pytest.mark.parametrize("optional", ["none", "q", "kv", "both"])
def test_mixed_effective_lengths(block_y, union_size, optional):
    caps = [union_size + 3, 0, union_size + 1, 5]
    used = [union_size + 1, 0, union_size, 3]
    kcap = [3 * block_y + 1, 0, block_y + 3, 2 * block_y + 1]
    kused = [2 * block_y - 1, 0, block_y + 1, 0]
    cq, ck = [0], [0]
    for q, kv in zip(caps, kcap):
        cq.append(cq[-1] + q)
        ck.append(ck[-1] + kv)
    idx = torch.full((2, sum(caps), 6), -1, dtype=torch.int32)
    count = torch.full((2, sum(caps)), 6, dtype=torch.int32)
    for b, cap in enumerate(caps):
        n = (kcap[b] + block_y - 1) // block_y
        # Duplicates, the last storage block, and stale blocks beyond this request.
        values = torch.tensor([0, 0, max(0, n - 1), n, n + 1, n + 2], dtype=torch.int32)
        idx[:, cq[b] : cq[b + 1]] = values
        if optional in ("q", "both"):
            idx[:, cq[b] + used[b] : cq[b + 1]] = 123456
    check(
        idx,
        count,
        torch.tensor(cq, dtype=torch.int32),
        torch.tensor(ck, dtype=torch.int32),
        sq=torch.tensor(used, dtype=torch.int32) if optional in ("q", "both") else None,
        sk=torch.tensor(kused, dtype=torch.int32)
        if optional in ("kv", "both")
        else None,
        block_y=block_y,
        union_size=union_size,
    )


@pytest.mark.parametrize("block_y", [128])
@pytest.mark.parametrize("union_size", [8])
@pytest.mark.parametrize("mode", ["full", "partial", "masked", "kv_tail"])
def test_all_token_lanes_and_causal(block_y, union_size, mode):
    q = union_size
    kv = dict(full=block_y + q, partial=block_y, masked=1, kv_tail=block_y + 1)[mode]
    block = 1 if mode == "kv_tail" else 0
    idx = torch.full((1, q, 1), block, dtype=torch.int32)
    count = torch.ones((1, q), dtype=torch.int32)
    check(
        idx,
        count,
        torch.tensor([0, q], dtype=torch.int32),
        torch.tensor([0, kv], dtype=torch.int32),
        block_y=block_y,
        union_size=union_size,
    )


@pytest.mark.parametrize("block_y", [128])
def test_large_kv_int64_offsets(block_y):
    kv = 2147483647
    block = (kv + block_y - 1) // block_y - 1
    check(
        torch.tensor([[[block], [block], [block]]], dtype=torch.int32),
        torch.ones((1, 3), dtype=torch.int32),
        torch.tensor([0, 3], dtype=torch.int32),
        torch.tensor([0, kv], dtype=torch.int32),
        block_y=block_y,
        union_size=8,
    )


@pytest.mark.parametrize("block_y", [128])
def test_meta_shape(block_y):
    out = torch.ops.cann_ops_nn.union_sparse_gen_launch(
        torch.empty((2, 17, 4), device="meta", dtype=torch.int32),
        torch.empty((2, 17), device="meta", dtype=torch.int32),
        torch.empty((2,), device="meta", dtype=torch.int32),
        torch.empty((2,), device="meta", dtype=torch.int32),
        None,
        None,
        [1, block_y],
        8,
        1,
        -1,
        -1,
        4,
        True,
        0,
        2,
        7,
    )
    assert [tuple(x.shape) for x in out] == [(2, 2, 7), (2, 2), (2, 2, 7 * block_y)]


@pytest.mark.parametrize("block_y", [0, 1, 4, 8, 16, 32, 64, 127, 256])
def test_reject_unsupported_block_y(block_y):
    with pytest.raises(RuntimeError, match="block_shape"):
        ops.union_sparse_gen(
            torch.zeros((1, 1, 1), dtype=torch.int32).npu(),
            torch.ones((1, 1), dtype=torch.int32).npu(),
            torch.tensor([0, 1], dtype=torch.int32),
            torch.tensor([0, 1], dtype=torch.int32),
            block_shape=[1, block_y],
            mask_type=1,
        )


def test_reject_metadata_cast_overflow():
    with pytest.raises(RuntimeError, match="int32"):
        ops.union_sparse_gen(
            torch.zeros((1, 1, 1), dtype=torch.int32).npu(),
            torch.ones((1, 1), dtype=torch.int32).npu(),
            torch.tensor([0, 1], dtype=torch.int64),
            torch.tensor([0, 2147483648], dtype=torch.int64),
            mask_type=1,
        )


def test_meta_rejects_output_byte_overflow():
    with pytest.raises(RuntimeError, match="overflow"):
        torch.ops.cann_ops_nn.union_sparse_gen_launch(
            torch.empty((2, 1, 512), device="meta", dtype=torch.int32),
            torch.empty((2, 1), device="meta", dtype=torch.int32),
            torch.empty((2,), device="meta", dtype=torch.int32),
            torch.empty((2,), device="meta", dtype=torch.int32),
            totalq_union_num=1 << 60,
            mask_type=1,
        )
