#!/usr/bin/env python3
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Validate torch.ops.ascend_ops_nn.fast_hadamard_quant: FHT then whole-row static
int4 quant. out is int8 [batch, n/2] (two int4 per byte). Reference dequantizes the
packed nibbles and compares (cosine) against the unnormalized Hadamard transform.
"""
import logging

import torch
import torch_npu  # noqa: F401
import ascend_ops_nn  # noqa: F401

logging.basicConfig(level=logging.INFO)


def hadamard_matrix(n, dtype=torch.float32):
    h = torch.ones(1, 1, dtype=dtype)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h


def unpack_int4(packed):  # int8 [b, n/2] -> int8 [b, n] signed nibbles
    low = (packed & 0xF).to(torch.int8)
    high = ((packed >> 4) & 0xF).to(torch.int8)
    low = torch.where(low >= 8, low - 16, low)
    high = torch.where(high >= 8, high - 16, high)
    out = torch.empty(packed.shape[0], packed.shape[1] * 2, dtype=torch.int8)
    out[:, 0::2] = low
    out[:, 1::2] = high
    return out


def run_case(batch, n):
    x = torch.randn(batch, n, dtype=torch.float16)
    y = torch.empty(batch, n // 2, dtype=torch.int8)

    h = hadamard_matrix(n)
    ref = x.float() @ h.t()
    # Quant step q = round(FHT / scale); pick scale so the FHT range maps into signed
    # int4 [-7, 7] without saturation (FHT(x) has std ~sqrt(n) for unit-normal x).
    scale = ref.abs().max().item() / 7.0

    x_npu, y_npu = x.npu(), y.npu()
    # group_scales/group_offsets absent -> uniform scale, whole-row (group_size=0).
    torch.ops.ascend_ops_nn.fast_hadamard_quant(x_npu, None, None, scale, 0, 0.0, y_npu)

    deq = unpack_int4(y_npu.cpu()).float() * scale
    cos = torch.nn.functional.cosine_similarity(
        deq.reshape(-1), ref.reshape(-1), dim=0
    ).item()
    logging.info(f"batch={batch} n={n} scale={scale:.4f}: cosine={cos:.6f}")
    assert cos > 0.98, f"cosine {cos} too low for batch={batch} n={n}"


if __name__ == "__main__":
    for n in [128, 256, 512, 1024]:
        run_case(8, n)
    logging.info("fast_hadamard_quant torch.ops test PASSED")
