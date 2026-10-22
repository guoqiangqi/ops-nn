#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and
# conditions of CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the
# License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A
# PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""CPU golden for the dense and grouped MACAQ device tests.

BF16 rounding is applied after diagonal multiplication and each Hadamard
stage. MXFP4 uses the kernel's clamped shared exponent and ties-to-even codes.
This module imports neither torch_npu nor the built extension.
"""

import math

import torch

MX_BLOCK = 32
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
BF16_RTOL = 2.0**-7
BF16_ATOL = 2.0**-7
REQUIRED_MATCHED_RATIO = 0.99


def mixed_tolerance(actual, golden):
    """BF16 mixed tolerance and the maximum absolute error guard."""
    err = (actual - golden).abs()
    matched = err <= BF16_ATOL + BF16_RTOL * golden.abs()
    max_abs = err.max().item()
    worst_golden = golden.reshape(-1)[err.reshape(-1).argmax()].abs().item()
    ulp = (
        2.0 ** (math.floor(math.log2(worst_golden)) - 7) if worst_golden else 2.0**-133
    )
    return matched.double().mean().item(), max_abs, max(1e-1, 32.0 * ulp)


def check_precision(actual, golden):
    matched_ratio, max_abs, max_abs_limit = mixed_tolerance(actual, golden)
    assert matched_ratio >= REQUIRED_MATCHED_RATIO, (
        f"matched_ratio={matched_ratio:.6f} below {REQUIRED_MATCHED_RATIO}"
    )
    assert max_abs <= max_abs_limit, f"max_abs_error={max_abs} exceeds {max_abs_limit}"
    return matched_ratio, max_abs, max_abs_limit


def hadamard_matrix(n):
    h = torch.ones(1, 1, dtype=torch.float32)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h


def rotate_bf16(xd):
    """Block-32 Sylvester butterfly; additions preserve the input dtype."""
    t = xd.reshape(-1, MX_BLOCK)
    for _ in range(5):
        t = torch.cat([t[:, 0::2] + t[:, 1::2], t[:, 0::2] - t[:, 1::2]], dim=1)
    return t


def check_butterfly_ordering():
    probe = torch.eye(MX_BLOCK, dtype=torch.float32)
    torch.testing.assert_close(
        rotate_bf16(probe), probe @ hadamard_matrix(MX_BLOCK), rtol=0, atol=0
    )


def mx_scale_exp(amax):
    # Read BF16 exponent bits exactly like derive_scales(), including its
    # finite reciprocal clamp. This also assigns scale byte 0 to zero blocks.
    bits = (
        amax.to(torch.bfloat16).contiguous().view(torch.int16).to(torch.int32) & 0x7FFF
    )
    return ((bits >> 7).clamp(2, 254) - 2 - 127).to(torch.int32)


def fp4_codes(values):
    """Magnitude ties choose the even E2M1 code; preserve the sign of zero."""
    magnitude = values.abs().contiguous()
    boundaries = values.new_tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    lower = torch.bucketize(magnitude, boundaries)
    tie = magnitude == boundaries[lower.clamp_max(6)]
    code = lower + (tie & (lower % 2 == 1)).to(lower.dtype)
    return code.to(torch.uint8) | (torch.signbit(values).to(torch.uint8) << 3)


def pack_weights(w):
    """Pack (N,K) weights and return the exact FP32 decoded values."""
    n, k = w.shape
    blocks = w.to(torch.bfloat16).float().reshape(-1, MX_BLOCK)
    exp = mx_scale_exp(blocks.abs().amax(-1, keepdim=True))
    scale = torch.ldexp(torch.ones_like(exp, dtype=torch.float32), exp)
    code = fp4_codes(blocks / scale)
    grid = E2M1.to(w.device)
    decoded = grid[(code & 7).long()] * torch.where((code & 8) != 0, -1.0, 1.0) * scale
    code = code.reshape(n, k)
    packed = (code[:, 0::2] | (code[:, 1::2] << 4)).contiguous()
    e8m0 = (exp.reshape(n, k // MX_BLOCK) + 127).to(torch.uint8).contiguous()
    return packed, e8m0, decoded.reshape(n, k)


def quantize_mxfp4(t):
    """Decode the quantized activations for the FP32 GEMM golden."""
    return pack_weights(t.reshape(-1, t.shape[-1]))[2].reshape(t.shape)


def expect_rejection(op, args, replacements, message):
    """Exercise the public entry rather than issuing an invalid device launch."""
    bad = list(args)
    for index, value in replacements.items():
        bad[index] = value
    try:
        op(*bad)
    except RuntimeError as error:
        assert message in str(error), str(error)
    else:
        raise AssertionError(f"invalid input accepted: expected {message}")


def check_row_precision(actual, golden):
    """A small set of incorrect expert rows must not disappear in an average."""
    matched = (actual - golden).abs() <= BF16_ATOL + BF16_RTOL * golden.abs()
    worst_row = matched.double().mean(dim=-1).min().item()
    assert worst_row >= REQUIRED_MATCHED_RATIO, (
        f"worst_row_matched_ratio={worst_row:.6f}"
    )
    return worst_row
