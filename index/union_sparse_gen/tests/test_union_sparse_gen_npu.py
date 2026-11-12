# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Current delivery: one shared 200-case matrix for ATK and public-wrapper pytest.

Full-scope Y4/W16/32 and unsorted/tail tests are retained in Git history; those
attributes are rejected by this delivery. Shape/count/length coverage is shared
with the frozen ATK generator instead of maintaining a second case registry.
"""

from pathlib import Path
import sys
import pytest
import torch
import torch_npu  # noqa: F401
import cann_ops_nn_custom as ops

sys.path.insert(0, str(Path(__file__).parent / "st/aclnnUnionSparseGen"))
from gen_atk_union_sparse_gen import spec_at
from union_sparse_gen_data import build_inputs
from golden import build_union_sparse_gen_fast


@pytest.mark.parametrize("case_id", range(200))
def test_public_delivery_full_outputs(case_id):
    spec = spec_at(case_id)
    cpu = build_inputs(spec)
    reference = build_union_sparse_gen_fast(**cpu, mask_type=1)
    actual = ops.union_sparse_gen(
        cpu["sparse_block_idx"].npu(),
        cpu["sparse_block_count"].npu(),
        cpu["cu_sqlen_q"],
        cpu["cu_sqlen_kv"],
        cpu["seq_used_q"],
        cpu["seq_used_kv"],
        mask_type=1,
    )
    expected = (
        reference.union_sparse_idx,
        reference.union_sparse_count,
        reference.exact_mask,
    )
    assert all(
        a.dtype == torch.int32 and torch.equal(a.cpu(), b)
        for a, b in zip(actual, expected)
    )
