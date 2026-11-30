#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Validate torch.ops.ascend_ops_nn.fast_hadamard_quant by EXACT bit-equality against a
reference (mirrors pto-kernels' test_hadamard_quant.py). The op is a deterministic
quantizer -- unnormalized Hadamard transform, then int4 quant q = clamp(round(x*scale +
q_offset), -8, 7), packed two-per-byte (even idx -> low nibble, odd idx -> high nibble).
The reference runs the same fp16 butterfly on-device, so the bytes match exactly.
"""

import logging
import math

import torch
import torch_npu
import ascend_ops_nn

torch_npu.__name__
ascend_ops_nn.__name__

logging.basicConfig(level=logging.INFO)
DTYPE = torch.float16


def hadamard_butterfly(x):
    """Unnormalized H_n . x via the same fp16 even/odd butterfly the kernel uses."""
    x = x.clone()
    n = x.shape[-1]
    n_half = n // 2
    for _ in range(int(math.log2(n))):
        even = x[..., 0::2].clone()
        odd = x[..., 1::2].clone()
        x[..., :n_half] = even + odd
        x[..., n_half:] = even - odd
    return x


def quantize_int4_values(x, scale, q_offset=0.0):
    s = torch.tensor(scale, device=x.device, dtype=DTYPE)
    o = torch.tensor(q_offset, device=x.device, dtype=DTYPE)
    q = torch.round((x * s + o).float()).to(torch.int32)
    return torch.clamp(q, -8, 7).to(torch.int8)


def pack_int4(q):
    """q int8 [batch, n] in [-8, 7] -> packed int8 [batch, n/2]."""
    q = q.to(torch.int32)
    low = torch.bitwise_and(q[:, 0::2], 0xF)
    high = torch.bitwise_and(q[:, 1::2], 0xF)
    packed = torch.bitwise_or(low, torch.bitwise_left_shift(high, 4)).to(torch.int16)
    packed = torch.where(packed >= 128, packed - 256, packed)
    return packed.to(torch.int8)


def run_case(batch, n, scale, q_offset=0.0):
    x = torch.randn(batch, n, dtype=DTYPE).npu()
    y = torch.empty(batch, n // 2, dtype=torch.int8).npu()

    y_ref = pack_int4(quantize_int4_values(hadamard_butterfly(x), scale, q_offset))

    # group_scales/group_offsets absent, group_size=0 -> uniform scale over the whole row.
    torch.ops.ascend_ops_nn.fast_hadamard_quant(x, None, None, scale, 0, q_offset, y)

    assert torch.equal(y, y_ref), (
        f"mismatch batch={batch} n={n} scale={scale} q_offset={q_offset}: "
        f"{(y != y_ref).sum().item()} of {y.numel()} bytes differ"
    )
    logging.info(f"batch={batch} n={n} scale={scale} q_offset={q_offset}: EXACT match")


def expect_rejected(call, expected_message):
    try:
        call()
    except RuntimeError as exc:
        assert expected_message in str(exc), (
            f"expected {expected_message!r}, got {str(exc)!r}"
        )
    else:
        raise AssertionError(f"expected RuntimeError containing {expected_message!r}")


def run_group_tensor_validation():
    x = torch.randn(1, 128, dtype=DTYPE).npu()
    y = torch.empty(1, 64, dtype=torch.int8).npu()
    valid_scales = torch.ones(2, dtype=DTYPE).npu()

    # group_size=64 needs two scales per row. Before the Host check, this
    # accepted [1, 1] and the kernel read group_scales[1] out of bounds.
    short_scales = torch.ones(1, 1, dtype=DTYPE).npu()
    expect_rejected(
        lambda: torch.ops.ascend_ops_nn.fast_hadamard_quant(
            x, short_scales, None, 1.0, 64, 0.0, y
        ),
        "group_scales last dimension must equal groups per row (2)",
    )

    wrong_batch = torch.ones(2, 2, dtype=DTYPE).npu()
    expect_rejected(
        lambda: torch.ops.ascend_ops_nn.fast_hadamard_quant(
            x, wrong_batch, None, 1.0, 64, 0.0, y
        ),
        "group_scales first dimension must be 1 or batch (1)",
    )

    wrong_dtype = torch.ones(2, dtype=torch.float32).npu()
    expect_rejected(
        lambda: torch.ops.ascend_ops_nn.fast_hadamard_quant(
            x, wrong_dtype, None, 1.0, 64, 0.0, y
        ),
        "group_scales dtype must be float16",
    )

    cpu_scales = torch.ones(2, dtype=DTYPE)
    expect_rejected(
        lambda: torch.ops.ascend_ops_nn.fast_hadamard_quant(
            x, cpu_scales, None, 1.0, 64, 0.0, y
        ),
        "group_scales must be on the NPU device",
    )

    noncontiguous_scales = torch.ones(2, 2, dtype=DTYPE).npu().transpose(0, 1)
    expect_rejected(
        lambda: torch.ops.ascend_ops_nn.fast_hadamard_quant(
            x, noncontiguous_scales, None, 1.0, 64, 0.0, y
        ),
        "group_scales must be contiguous",
    )

    short_offsets = torch.ones(1, 1, dtype=DTYPE).npu()
    expect_rejected(
        lambda: torch.ops.ascend_ops_nn.fast_hadamard_quant(
            x, valid_scales, short_offsets, 1.0, 64, 0.0, y
        ),
        "group_offsets last dimension must equal groups per row (2)",
    )

    wrong_offset_dtype = torch.ones(2, dtype=torch.float32).npu()
    expect_rejected(
        lambda: torch.ops.ascend_ops_nn.fast_hadamard_quant(
            x, valid_scales, wrong_offset_dtype, 1.0, 64, 0.0, y
        ),
        "group_offsets dtype must be float16",
    )
    logging.info("group scale/offset validation tests PASSED")


def run_grouped_case():
    x = torch.randn(2, 128, dtype=DTYPE).npu()
    scales = torch.tensor([[0.5, 1.0]], dtype=DTYPE).npu()
    y = torch.empty(2, 64, dtype=torch.int8).npu()

    transformed = hadamard_butterfly(x)
    transformed[:, :64] = transformed[:, :64] * scales[:, :1]
    transformed[:, 64:] = transformed[:, 64:] * scales[:, 1:]
    y_ref = pack_int4(quantize_int4_values(transformed, 1.0))
    torch.ops.ascend_ops_nn.fast_hadamard_quant(x, scales, None, 1.0, 64, 0.0, y)
    assert torch.equal(y, y_ref), (
        "valid [1, groups] group_scales must broadcast across rows"
    )
    logging.info("grouped broadcast quantization test PASSED")
    # [batch, groups] per-row group scales
    row_scales = torch.tensor([[0.5, 1.0], [1.5, 0.25]], dtype=DTYPE).npu()
    y_row = torch.empty(2, 64, dtype=torch.int8).npu()
    transformed_row = hadamard_butterfly(x)
    for row in range(x.shape[0]):
        transformed_row[row, :64] = transformed_row[row, :64] * row_scales[row, 0]
        transformed_row[row, 64:] = transformed_row[row, 64:] * row_scales[row, 1]
    y_row_ref = pack_int4(quantize_int4_values(transformed_row, 1.0))
    torch.ops.ascend_ops_nn.fast_hadamard_quant(
        x, row_scales, None, 1.0, 64, 0.0, y_row
    )
    assert torch.equal(y_row, y_row_ref), (
        "valid [batch, groups] group scales must apply per row"
    )
    logging.info("grouped per-row quantization test PASSED")
    # group_offsets: [1, groups] broadcast
    offsets = torch.tensor([[0.5, -0.5]], dtype=DTYPE).npu()
    y_offsets = torch.empty(2, 64, dtype=torch.int8).npu()
    transformed_offsets = hadamard_butterfly(x)
    transformed_offsets[:, :64] = transformed_offsets[:, :64] * scales[:, :1]
    transformed_offsets[:, :64] = transformed_offsets[:, :64] + offsets[:, :1]
    transformed_offsets[:, 64:] = transformed_offsets[:, 64:] * scales[:, 1:]
    transformed_offsets[:, 64:] = transformed_offsets[:, 64:] + offsets[:, 1:]
    y_offsets_ref = pack_int4(quantize_int4_values(transformed_offsets, 1.0))
    torch.ops.ascend_ops_nn.fast_hadamard_quant(
        x, scales, offsets, 1.0, 64, 0.0, y_offsets
    )
    assert torch.equal(y_offsets, y_offsets_ref), (
        "valid [1, groups] group offsets must broadcast across rows"
    )
    logging.info("grouped broadcast offsets test PASSED")
    # group_offsets: [batch, groups] per-row
    row_offsets = torch.tensor([[0.5, -0.5], [-1.0, 1.0]], dtype=DTYPE).npu()
    y_row_offsets = torch.empty(2, 64, dtype=torch.int8).npu()
    transformed_off_row = hadamard_butterfly(x)
    for row in range(x.shape[0]):
        transformed_off_row[row, :64] = (
            transformed_off_row[row, :64] * row_scales[row, 0]
        )
        transformed_off_row[row, :64] = (
            transformed_off_row[row, :64] + row_offsets[row, 0]
        )
        transformed_off_row[row, 64:] = (
            transformed_off_row[row, 64:] * row_scales[row, 1]
        )
        transformed_off_row[row, 64:] = (
            transformed_off_row[row, 64:] + row_offsets[row, 1]
        )
    y_row_offsets_ref = pack_int4(quantize_int4_values(transformed_off_row, 1.0))
    torch.ops.ascend_ops_nn.fast_hadamard_quant(
        x, row_scales, row_offsets, 1.0, 64, 0.0, y_row_offsets
    )
    assert torch.equal(y_row_offsets, y_row_offsets_ref), (
        "valid [batch, groups] group offsets must apply per row"
    )
    logging.info("grouped per-row offsets test PASSED")


if __name__ == "__main__":
    run_group_tensor_validation()
    run_grouped_case()
    for n in [128, 256, 512, 1024]:
        for scale in [0.5, 1.0, 2.0]:
            run_case(7, n, scale)
    run_case(7, 1024, 1.25, q_offset=1.5)  # offset path
    logging.info("fast_hadamard_quant torch.ops test PASSED")
