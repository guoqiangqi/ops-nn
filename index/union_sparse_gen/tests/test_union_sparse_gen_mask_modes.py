# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Each reachable resource key supports both mask modes without changing the union."""

import sys
from pathlib import Path
import pytest
import torch
import torch_npu  # noqa: F401
import cann_ops_nn_custom as ops

sys.path.insert(0, str(Path(__file__).parent / "st/aclnnUnionSparseGen"))
from gen_atk_union_sparse_gen import spec_at
from union_sparse_gen_data import build_inputs, geometry
from golden import build_union_sparse_gen_fast


@pytest.mark.parametrize("case_id", [72, 1, 125])
@pytest.mark.parametrize("mode", [0, 1])
def test_modes_full_outputs_for_resource_keys(case_id, mode):
    spec = spec_at(case_id)
    cpu = build_inputs(spec)
    options = dict(block_shape=spec["block_shape"], mask_type=mode)
    expected = build_union_sparse_gen_fast(**cpu, **options)
    tensors = tuple(cpu.values())
    npu = [v.npu() if v is not None else None for v in tensors]
    g, logical, _ = geometry(spec)
    formal = torch.ops.cann_ops_nn.union_sparse_gen_launch(
        *npu, spec["block_shape"], 8, mode, -1, -1, 4, True, 0, g, logical
    )
    public = ops.union_sparse_gen(npu[0], npu[1], *tensors[2:], **options)
    reference = (
        expected.union_sparse_idx,
        expected.union_sparse_count,
        expected.exact_mask,
    )
    for actual in (formal, public):
        assert all(torch.equal(a.cpu(), b) for a, b in zip(actual, reference))
    other = build_union_sparse_gen_fast(**cpu, mask_type=1 - mode)
    assert torch.equal(expected.union_sparse_idx, other.union_sparse_idx)
    assert torch.equal(expected.union_sparse_count, other.union_sparse_count)


def test_public_default_is_noncausal():
    idx = torch.tensor([[[0, 2], [0, -1], [1, 2]]], dtype=torch.int32)
    count = torch.tensor([[2, 1, 2]], dtype=torch.int32)
    lengths = (
        torch.tensor([0, 3], dtype=torch.int32),
        torch.tensor([0, 259], dtype=torch.int32),
    )
    expected = build_union_sparse_gen_fast(idx, count, *lengths)
    actual = ops.union_sparse_gen(idx.npu(), count.npu(), *lengths)
    assert all(
        torch.equal(a.cpu(), b)
        for a, b in zip(
            actual,
            (
                expected.union_sparse_idx,
                expected.union_sparse_count,
                expected.exact_mask,
            ),
        )
    )


@pytest.mark.parametrize("mode", [0, 1])
@pytest.mark.parametrize("fixed", [False, True])
def test_masks_empty_request_negative_causal_boundary_and_kv_tail(mode, fixed):
    spec = dict(
        spec_at(72),
        heads=2,
        top_k=17,
        q_storage_lengths=[16] * 4,
        kv_storage_lengths=[259, 0, 512, 1023],
        seq_used_q=[3, 0, 1, 9],
        seq_used_kv=[259, 0, 1, 1023],
        pattern="boundary",
        fixed_slots=fixed,
    )
    # build_inputs uses the fixed flag to omit the storage prefix, preserving slots.
    cpu = build_inputs(spec)
    if fixed:
        cpu["cu_sqlen_q"] = cpu["cu_sqlen_kv"] = None
    expected = build_union_sparse_gen_fast(**cpu, mask_type=mode)
    actual = ops.union_sparse_gen(
        cpu["sparse_block_idx"].npu(),
        cpu["sparse_block_count"].npu(),
        cpu["cu_sqlen_q"],
        cpu["cu_sqlen_kv"],
        cpu["seq_used_q"],
        cpu["seq_used_kv"],
        mask_type=mode,
    )
    assert all(
        torch.equal(a.cpu(), b)
        for a, b in zip(
            actual,
            (
                expected.union_sparse_idx,
                expected.union_sparse_count,
                expected.exact_mask,
            ),
        )
    )
