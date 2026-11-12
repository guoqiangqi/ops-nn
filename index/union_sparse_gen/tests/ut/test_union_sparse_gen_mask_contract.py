# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Independent expected masks for GBSA-compatible noncausal/causal semantics."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from golden import build_union_sparse_gen as scalar, build_union_sparse_gen_fast as fast


@pytest.mark.parametrize("reference", [scalar, fast])
def test_default_noncausal_preserves_membership_and_kv_tail(reference):
    idx = torch.tensor([[[0, 2], [0, -1], [1, 2]]], dtype=torch.int32)
    count = torch.tensor([[2, 1, 2]], dtype=torch.int32)
    args = (idx, count, torch.tensor([0, 3]), torch.tensor([0, 259]))
    noncausal = reference(*args)
    causal = reference(*args, block_shape=[1, 128], mask_type=1)
    assert noncausal.union_sparse_idx.tolist() == [[[0, 1, 2]]]
    assert noncausal.union_sparse_count.tolist() == [[3]]
    assert torch.equal(noncausal.union_sparse_idx, causal.union_sparse_idx)
    assert torch.equal(noncausal.union_sparse_count, causal.union_sparse_count)
    for output, tail in [(noncausal, [5, 5, 5]), (causal, [5, 4, 4])]:
        expected = torch.tensor(
            [3] * 128 + [4] * 128 + tail + [0] * 125, dtype=torch.int32
        )
        assert torch.equal(output.exact_mask, expected.reshape(1, 1, 384))


@pytest.mark.parametrize("mask_type", [0, 1])
def test_fixed_prefix_scalar_fast_with_empty_request_and_padding(mask_type):
    rng = torch.Generator().manual_seed(20261112)
    idx = (
        torch.randint(-1, 10, (2, 48, 7), generator=rng, dtype=torch.int32)
        .sort()
        .values
    )
    counts = torch.randint(0, 8, (2, 48), generator=rng, dtype=torch.int32)
    options = dict(
        seq_used_q=torch.tensor([3, 0, 9]),
        seq_used_kv=torch.tensor([259, 0, 1023]),
        mask_type=mask_type,
    )
    baseline = scalar(idx, counts, **options)
    for reference in [scalar, fast]:
        for prefix in [None, torch.tensor([0, 16, 32, 48])]:
            output = reference(idx, counts, prefix, **options)
            for name in ["union_sparse_idx", "union_sparse_count", "exact_mask"]:
                assert torch.equal(getattr(output, name), getattr(baseline, name))


@pytest.mark.parametrize("reference", [scalar, fast])
def test_causal_zero_mask_keeps_explicit_block_and_zero_count_does_not_select(
    reference,
):
    idx = torch.tensor([[[1], [1]]], dtype=torch.int32)
    count = torch.tensor([[1, 0]], dtype=torch.int32)
    args = (idx, count, torch.tensor([0, 2]), torch.tensor([0, 129]))
    causal = reference(*args, mask_type=1)
    noncausal = reference(*args, mask_type=0)
    assert causal.union_sparse_idx.tolist() == [[[1, -1]]]
    assert causal.union_sparse_count.tolist() == [[1]]
    assert not causal.exact_mask.any()
    expected = torch.zeros((1, 1, 256), dtype=torch.int32)
    expected[0, 0, 0] = 1
    assert torch.equal(noncausal.exact_mask, expected)


@pytest.mark.parametrize("shape", [None, [], [1], [1, 128, 1], [1, 4], [2, 128]])
def test_invalid_block_shape(shape):
    args = (
        torch.zeros((1, 1, 1), dtype=torch.int32),
        torch.ones((1, 1), dtype=torch.int32),
        torch.tensor([0, 1]),
        torch.tensor([0, 128]),
    )
    for reference in [scalar, fast]:
        with pytest.raises(ValueError, match="block_shape"):
            reference(*args, block_shape=shape)
