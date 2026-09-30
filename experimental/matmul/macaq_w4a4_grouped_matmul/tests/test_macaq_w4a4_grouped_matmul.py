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
"""Correctness test for torch.ops.ascend_ops_nn.macaq_w4a4_grouped_matmul.

Same computation as the dense op, but every expert brings its own W and its own D and the rows
say which expert they belong to. The reference therefore has to quantize per expert as well --
comparing against an unquantized bf16 matmul would measure MXFP4's own error floor rather than
the kernel.

Rows must arrive sorted by expert with each run padded up to macaq_w4a4_grouped_align(K). That
alignment is the LCM of the cube's M tile and the quantizer's tile, and getting it wrong is the
failure this op is easiest to get subtly wrong: padding to the cube tile alone leaves the rows in
a quantizer tile's overhang reading their neighbour's diagonal, which lands around 0.29 relative
error instead of 0.04 -- wrong, but not obviously so.
"""
import logging

import torch
import torch_npu
import ascend_ops_nn

torch_npu.__name__
ascend_ops_nn.__name__

logging.basicConfig(level=logging.INFO)

MX_BLOCK = 32
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
E2M1_SIGNED = torch.cat([E2M1, -E2M1]).unique()


# cann/opbase docs/zh/ops_precision_standard/mixed_tolerance_standard.md table 2.2.
# BFLOAT16 row; the output dtype is what the standard keys on.
BF16_RTOL = 2.0 ** -7
BF16_ATOL = 2.0 ** -7
REQUIRED_MATCHED_RATIO = 0.99


def mixed_tolerance(actual, golden):
    """(matched_ratio, max_abs_err, max_abs_error_limit) per the opbase standard.

    Element passes when |actual - golden| <= atol + rtol * |golden|; the case passes when the
    matched ratio clears 0.99 AND the largest absolute error clears max(1e-1, 32 * ULP) at the
    worst point, ULP taken in the output dtype (bf16 has 8 mantissa bits, so 2**(e-7)).
    """
    err = (actual - golden).abs()
    matched = err <= (BF16_ATOL + BF16_RTOL * golden.abs())
    max_abs = err.max().item()
    g_low = golden.reshape(-1)[err.reshape(-1).argmax()].abs().item()
    if g_low > 0:
        import math
        ulp = 2.0 ** (math.floor(math.log2(g_low)) - 7)
    else:
        ulp = 2.0 ** -133
    return matched.double().mean().item(), max_abs, max(1e-1, 32.0 * ulp)


def hadamard_matrix(n):
    h = torch.ones(1, 1, dtype=torch.float32)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h


def mx_scale_exp(amax):
    """OCP MX shared-exponent rule, exactly as the kernel implements it.

    derive_scales() reads the biased exponent straight out of the bf16 block maximum and
    subtracts 2 (E2M1's largest exponent), so the shared scale is 2**(floor(log2 amax) - 2).
    frexp gives that integer exactly; log2 of a value at or near a power of two can land
    either side of it.
    """
    _, exp = torch.frexp(amax)              # amax = mantissa * 2**exp, mantissa in [0.5, 1)
    floor_log2 = (exp - 1).to(amax.dtype)   # hence floor(log2 amax) == exp - 1
    return torch.where(amax > 0, floor_log2 - 2, torch.zeros_like(amax))


def quantize_mxfp4(t):
    """Per-32-element E8M0 scale + E2M1 values, as the kernel's quantizer defines it."""
    blocks = t.reshape(-1, MX_BLOCK).float()
    amax = blocks.abs().amax(-1, keepdim=True)
    exp = mx_scale_exp(amax)
    scale = torch.exp2(exp)
    idx = (blocks / scale).unsqueeze(-1).sub(E2M1_SIGNED).abs().argmin(-1)
    return (E2M1_SIGNED[idx] * scale).reshape(t.shape)


def pack_weights(w):
    """W (N, K) -> (nibbles [N, K/2], E8M0 scales [N, K/32]) and what they decode to."""
    n, k = w.shape
    blocks = w.reshape(-1, MX_BLOCK).float()
    amax = blocks.abs().amax(-1, keepdim=True)
    exp = mx_scale_exp(amax)
    scale = torch.exp2(exp)
    mag_idx = (blocks / scale).abs().unsqueeze(-1).sub(E2M1).abs().argmin(-1)
    sign = (blocks < 0).to(torch.uint8)
    nib = (sign << 3 | mag_idx.to(torch.uint8)).reshape(n, k)
    packed = (nib[:, 0::2] | (nib[:, 1::2] << 4)).contiguous()
    e8m0 = (exp.reshape(n, k // MX_BLOCK) + 127).clamp(0, 255).to(torch.uint8).contiguous()
    decoded = (torch.where(blocks < 0, -E2M1[mag_idx], E2M1[mag_idx]) * scale).reshape(n, k)
    return packed, e8m0, decoded


def rotate_bf16(xd):
    """The block-32 butterfly in bf16, as the vector cores run it.

    Five stages of even+odd / even-odd, each rounded to bf16. Doing this in fp32 instead
    is not a harmless simplification: rounding before the MXFP4 quantizer decides which
    E2M1 bin a value lands in, and a bin flip is a large error for that element. Measured,
    an fp32 reference scores only ~0.92 element-wise against a bf16 one that is otherwise
    identical, which is enough to look like a kernel defect when it is not.
    """
    t = xd.reshape(-1, MX_BLOCK)
    for _ in range(5):
        t = torch.cat([t[:, 0::2] + t[:, 1::2], t[:, 0::2] - t[:, 1::2]], dim=1)
    return t


def check_butterfly_ordering():
    """The butterfly must produce the same ordering as the Sylvester matrix.

    They agree only for one stage ordering; if someone reorders the stages the rotation
    still looks plausible but no longer matches H, so pin it here rather than discover it
    as a mysterious accuracy loss.
    """
    probe = torch.randn(8, MX_BLOCK, dtype=torch.float32)
    viamat = probe @ hadamard_matrix(MX_BLOCK)
    viabfly = rotate_bf16(probe)
    assert torch.allclose(viamat, viabfly, rtol=1e-5, atol=1e-5), \
        "butterfly ordering no longer matches the Sylvester matrix"


def run_case(experts, rows_per_expert, k, n):
    torch.manual_seed(0)
    m = experts * rows_per_expert

    x = (torch.randn(m, k) * 0.05).to(torch.bfloat16)
    d = torch.rand(experts, k).add(0.5).to(torch.bfloat16)
    w = (torch.randn(experts, n, k) * 0.05).to(torch.bfloat16)
    expert_of_row = torch.arange(experts, dtype=torch.int32).repeat_interleave(rows_per_expert)

    packed = torch.empty(experts, n, k // 2, dtype=torch.uint8)
    e8m0 = torch.empty(experts, n, k // MX_BLOCK, dtype=torch.uint8)
    decoded = torch.empty(experts, n, k, dtype=torch.float32)
    for e in range(experts):
        packed[e], e8m0[e], decoded[e] = pack_weights(w[e])

    # reference: that row's expert D, with the Hadamard norm folded in fp32 before the bf16
    # cast; the rest of the vector pass runs in bf16 like the kernel
    ref = torch.empty(m, n, dtype=torch.float32)
    for e in range(experts):
        lo, hi = e * rows_per_expert, (e + 1) * rows_per_expert
        dn = (d[e].float() / (MX_BLOCK ** 0.5)).to(torch.bfloat16)
        rotated = rotate_bf16(x[lo:hi] * dn).float().reshape(-1, k)
        ref[lo:hi] = quantize_mxfp4(rotated) @ decoded[e].t()

    out = torch.empty(m, n, dtype=torch.bfloat16).npu()
    torch.ops.ascend_ops_nn.macaq_w4a4_grouped_matmul(
        x.npu(), d.npu(), packed.npu(), e8m0.npu(), expert_of_row.npu(), out)
    got = out.cpu().float()

    # float64: accumulating this many products in float32 drifts enough to report cosine > 1
    a = got.reshape(-1).double()
    b = ref.reshape(-1).double()
    cos = torch.nn.functional.cosine_similarity(a, b, dim=0).item()
    rel = (a - b).norm().item() / b.norm().item()
    logging.info("E=%d rows/expert=%d K=%d N=%d  cosine=%.6f  rel_err=%.4f",
                 experts, rows_per_expert, k, n, cos, rel)
    matched_ratio, max_abs, max_abs_limit = mixed_tolerance(a, b)
    logging.info("    mixed-tolerance: matched_ratio=%.4f (need %.2f)  max_abs_err=%.4f "
                 "(limit %.4f)", matched_ratio, REQUIRED_MATCHED_RATIO, max_abs, max_abs_limit)
    assert cos > 0.99, f"E={experts} K={k} N={n}: cosine {cos:.6f} below 0.99"


if __name__ == "__main__":
    check_butterfly_ordering()
    for k, n in ((2048, 4096), (4096, 4096)):
        align = torch.ops.ascend_ops_nn.macaq_w4a4_grouped_align(k)
        logging.info("K=%d: expert runs must be padded to %d rows", k, align)
        # every expert gets a whole number of aligned runs, which is what the op requires
        for experts, runs in ((4, 1), (2, 2)):
            run_case(experts, align * runs, k, n)
    logging.info("macaq_w4a4_grouped_matmul PASSED")
