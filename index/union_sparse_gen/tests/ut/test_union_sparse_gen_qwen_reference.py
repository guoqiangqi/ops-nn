# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Contract tests independent of either device implementation."""

import importlib.util
import os
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from golden import build_union_sparse_gen as scalar, build_union_sparse_gen_fast as fast


def same(a, b):
    for key in ("union_sparse_idx", "union_sparse_count", "exact_mask"):
        assert torch.equal(getattr(a, key), getattr(b, key)), key


@pytest.mark.parametrize("y", [4, 8, 16, 128])
@pytest.mark.parametrize("w", [8, 16, 32])
@pytest.mark.parametrize("residual", [0, 1])
def test_composite_contract(y, w, residual):
    rng = torch.Generator().manual_seed(20261109)
    idx = torch.randint(-2, 10, (2, 45, 17), generator=rng, dtype=torch.int32)
    count = torch.randint(-1, 19, (2, 45), generator=rng, dtype=torch.int32)
    q = torch.tensor([0, 40, 40, 45], dtype=torch.int32)
    kv = torch.tensor([0, 6 * y - 1, 6 * y - 1, 6 * y + 2], dtype=torch.int32)
    uq = torch.tensor([33, 0, 4], dtype=torch.int32)
    uk = torch.tensor([6 * y - 2, 0, 2], dtype=torch.int32)
    opts = dict(
        seq_used_q=uq,
        seq_used_kv=uk,
        block_y=y,
        union_size=w,
        is_input_idx_sorted=False,
        residual_block_mode=residual,
    )
    a = scalar(idx, count, q, kv, **opts)
    same(a, fast(idx, count, q, kv, **opts))
    same(a, fast(idx, count, q, None, **opts))
    ordered = idx.clone()
    for h in range(2):
        for row in range(45):
            n = max(0, min(17, int(count[h, row])))
            ordered[h, row, :n] = torch.sort(idx[h, row, :n]).values
    opts["is_input_idx_sorted"] = True
    same(a, scalar(ordered, count, q, kv, **opts))


def test_tail_and_complete_block_boundary():
    idx = torch.full((1, 2, 1), -1, dtype=torch.int32)
    count = torch.zeros((1, 2), dtype=torch.int32)
    a = scalar(
        idx,
        count,
        torch.tensor([0, 2]),
        None,
        seq_used_kv=torch.tensor([12]),
        block_y=4,
        residual_block_mode=1,
    )
    assert a.union_sparse_count.tolist() == [[1]]
    assert a.union_sparse_idx[0, 0, 0].item() == 2
    assert a.exact_mask[0, 0, :4].tolist() == [1, 1, 1, 0]


def test_bit31_and_nonadjacent_duplicates():
    idx = torch.tensor([[[1, 0, 1]]] * 32, dtype=torch.int32).transpose(0, 1)
    a = scalar(
        idx,
        torch.full((1, 32), 3),
        torch.tensor([0, 32]),
        torch.tensor([0, 128]),
        union_size=32,
        block_y=4,
        is_input_idx_sorted=False,
    )
    same(
        a,
        fast(
            idx,
            torch.full((1, 32), 3),
            torch.tensor([0, 32]),
            torch.tensor([0, 128]),
            union_size=32,
            block_y=4,
            is_input_idx_sorted=False,
        ),
    )
    assert a.exact_mask[0, 0, 0].item() == -1


def test_missing_kv_and_maximum_bound():
    idx = torch.zeros((1, 1, 1), dtype=torch.int32)
    count = torch.ones((1, 1), dtype=torch.int32)
    with pytest.raises(ValueError, match="required"):
        scalar(idx, count, torch.tensor([0, 1]), max_kv_seqlen=16)
    same(
        fast(idx, count, torch.tensor([0, 1]), torch.tensor([0, 16]), max_kv_seqlen=8),
        scalar(idx, count, torch.tensor([0, 1]), torch.tensor([0, 16])),
    )


def test_old_default_contract():
    path = os.environ.get("USM_OLD_GOLDEN")
    if not path:
        pytest.skip("old source snapshot only needed for migration audit")
    spec = importlib.util.spec_from_file_location("golden_c41", path)
    old = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = old
    spec.loader.exec_module(old)
    rng = torch.Generator().manual_seed(711)
    for y in [8, 16, 128]:
        idx = torch.sort(
            torch.randint(0, 9, (2, 35, 17), generator=rng, dtype=torch.int32)
        ).values
        count = torch.randint(0, 18, (2, 35), generator=rng, dtype=torch.int32)
        args = (idx, count, torch.tensor([0, 32, 35]), torch.tensor([0, 47, 52]))
        for w in [8, 16, 32]:
            same(
                old.build_union_sparse_meta(*args, block_y=y, union_size=w),
                scalar(*args, block_y=y, union_size=w),
            )
