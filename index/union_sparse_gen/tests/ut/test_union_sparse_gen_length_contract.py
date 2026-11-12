# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""M01-M03 length sources and fixed-slot addressing."""

import sys
from pathlib import Path
import torch
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from golden import build_union_sparse_gen as scalar, build_union_sparse_gen_fast as fast


def sample():
    idx = torch.full((1, 32, 2), 7, dtype=torch.int32)
    idx[:, :3] = 0
    idx[:, 16:25] = 2
    counts = torch.full((1, 32), 2, dtype=torch.int32)
    return (
        idx,
        counts,
        torch.tensor([3, 9], dtype=torch.int32),
        torch.tensor([257, 1024], dtype=torch.int32),
    )


def equal(a, b):
    for name in ("union_sparse_idx", "union_sparse_count", "exact_mask"):
        assert torch.equal(getattr(a, name), getattr(b, name)), name


@pytest.mark.parametrize("maximum", [-2, -1, 0, 1, 999999])
def test_fixed_slots_prefix_equivalence_and_manual_outputs(maximum):
    idx, cnt, uq, uk = sample()
    opts = dict(
        seq_used_q=uq,
        seq_used_kv=uk,
        block_shape=[1, 128],
        mask_type=1,
        max_q_seqlen=maximum,
        max_kv_seqlen=maximum,
    )
    fixed = scalar(idx, cnt, None, None, **opts)
    equal(fixed, fast(idx, cnt, None, None, **opts))
    equal(
        fixed,
        scalar(
            idx, cnt, torch.tensor([0, 16, 32]), torch.tensor([0, 257, 1281]), **opts
        ),
    )
    equal(fixed, fast(idx, cnt, None, torch.tensor([-100, -200, -300]), **opts))
    expected = torch.full((1, 3, 8), -1, dtype=torch.int32)
    expected[0, :, 0] = torch.tensor([0, 2, 2])
    assert torch.equal(fixed.union_sparse_idx, expected)
    assert fixed.union_sparse_count.tolist() == [[1, 1, 1]]
    mask = torch.zeros((1, 3, 1024), dtype=torch.int32)
    mask[0, 0, :128] = 7
    mask[0, 1, :128] = 255
    mask[0, 2, :128] = 1
    assert torch.equal(fixed.exact_mask, mask)


@pytest.mark.parametrize("fn", [scalar, fast])
@pytest.mark.parametrize("batch", [0, 2])
def test_empty_fixed_slots(fn, batch):
    result = fn(
        torch.empty((1, 0, 2), dtype=torch.int32),
        torch.empty((1, 0), dtype=torch.int32),
        seq_used_q=torch.zeros(batch, dtype=torch.int32),
        seq_used_kv=torch.zeros(batch, dtype=torch.int32),
        block_shape=[1, 128],
        mask_type=1,
    )
    assert result.union_sparse_idx.shape == (1, 0, 1)
    assert result.exact_mask.shape == (1, 0, 128)


@pytest.mark.parametrize("fn", [scalar, fast])
def test_fixed_slots_invalid_sources(fn):
    idx, cnt, uq, uk = sample()
    for q, k in (
        (None, uk),
        (uq, None),
        (torch.tensor([17, 9]), uk),
        (torch.tensor([-1, 9]), uk),
        (uq, torch.tensor([1])),
    ):
        with pytest.raises(ValueError):
            fn(idx, cnt, seq_used_q=q, seq_used_kv=k, max_q_seqlen=99999, mask_type=1)
    with pytest.raises(ValueError, match="divisible"):
        fn(idx[:, :31], cnt[:, :31], seq_used_q=uq, seq_used_kv=uk, mask_type=1)
    for mode in (2, 3, -1):
        with pytest.raises(ValueError, match="mask_type"):
            fn(idx, cnt, seq_used_q=uq, seq_used_kv=uk, mask_type=mode)
