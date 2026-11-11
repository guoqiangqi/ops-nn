# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""QLI MXFP8 metadata interface checks; full precision is checked with QLI."""

import os

import pytest
import torch

from _samples_path import load_sample


def _inputs():
    pytest.importorskip("torch_npu")
    device = torch.device("npu", int(os.environ.get("NPU_DEVICE_ID", "0")))
    torch.npu.set_device(device)
    module = load_sample(
        "quant_lightning_indexer_metadata/quant_lightning_indexer_metadata.py"
    )
    attrs = dict(
        cu_seqlens_q=torch.tensor([0, 3, 11], dtype=torch.int32, device=device),
        seqused_k=torch.tensor([513, 4099], dtype=torch.int32, device=device),
        causal_seqlens_kv_global=torch.tensor(
            [8192, 16384], dtype=torch.int32, device=device
        ),
        topk=2048,
        mask_mode=3,
        enable_dcp=True,
        cp_world=2,
        cp_rank=1,
        cp_kv_cache_interleave_size=128,
    )
    return module.quant_lightning_indexer_metadata, attrs


@pytest.mark.npu
@pytest.mark.parametrize("lengths", [[], [3, 8]], ids=["empty", "full_prefix"])
def test_seqused_q_equivalent_to_none(lengths):
    make_metadata, attrs = _inputs()
    baseline = make_metadata(**attrs)
    used = torch.tensor(lengths, dtype=torch.int32, device=attrs["cu_seqlens_q"].device)
    explicit = make_metadata(**attrs, seqused_q=used)
    torch.npu.synchronize()
    assert baseline.dtype == torch.int32 and baseline.shape == (1024,)
    assert torch.equal(baseline.cpu(), explicit.cpu())


@pytest.mark.npu
def test_all_query_padding_retains_empty_initialization_record():
    make_metadata, attrs = _inputs()
    used = torch.zeros(2, dtype=torch.int32, device=attrs["cu_seqlens_q"].device)
    metadata = make_metadata(**attrs, seqused_q=used)
    torch.npu.synchronize()
    records = metadata.cpu().view(-1, 8)
    active = records[:36][(records[:36, 0] & 1) != 0]
    assert active.shape[0] == 1
    assert active[0, 1:4].tolist() == [0, 0, 0]
    assert active[0, 4:7].tolist() == [attrs["seqused_k"].numel(), 0, 0]
    assert not records[36:108, 0].any()


@pytest.mark.npu
def test_mask_zero_ignores_cp_positions():
    make_metadata, attrs = _inputs()
    attrs.update(mask_mode=0, causal_seqlens_kv_global=None)
    cp = make_metadata(**attrs)
    attrs.update(enable_dcp=False, cp_world=1, cp_rank=0, cp_kv_cache_interleave_size=1)
    local = make_metadata(**attrs)
    torch.npu.synchronize()
    assert torch.equal(cp.cpu(), local.cpu())


@pytest.mark.npu
@pytest.mark.parametrize(
    "name,value", [("cmp_ratio", 2), ("layout_k", "TND"), ("cp_rank", -1)]
)
def test_unsupported_metadata_attributes(name, value):
    make_metadata, attrs = _inputs()
    attrs[name] = value
    with pytest.raises(ValueError):
        make_metadata(**attrs)
