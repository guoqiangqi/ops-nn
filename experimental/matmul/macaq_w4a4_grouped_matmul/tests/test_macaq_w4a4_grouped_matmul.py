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
from pathlib import Path
import sys

import torch
import torch_npu
import ascend_ops_nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common/macaq/tests"))
from macaq_reference import (  # noqa: E402
    MX_BLOCK,
    REQUIRED_MATCHED_RATIO,
    check_butterfly_ordering,
    check_precision,
    check_row_precision,
    expect_rejection,
    pack_weights,
    quantize_mxfp4,
    rotate_bf16,
)

torch_npu.__name__
ascend_ops_nn.__name__

logging.basicConfig(level=logging.INFO)


def run_case(experts, rows_per_expert, k, n):
    torch.manual_seed(0)
    m = experts * rows_per_expert

    x = (torch.randn(m, k) * 0.05).to(torch.bfloat16)
    d = torch.rand(experts, k).add(0.5).to(torch.bfloat16)
    w = (torch.randn(experts, n, k) * 0.05).to(torch.bfloat16)
    expert_of_row = torch.arange(experts, dtype=torch.int32).repeat_interleave(
        rows_per_expert
    )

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
        dn = (d[e].float() / (MX_BLOCK**0.5)).to(torch.bfloat16)
        rotated = rotate_bf16(x[lo:hi] * dn).float().reshape(-1, k)
        ref[lo:hi] = (
            (quantize_mxfp4(rotated) @ decoded[e].t()).to(torch.bfloat16).float()
        )

    out = torch.empty(m, n, dtype=torch.bfloat16).npu()
    torch.ops.ascend_ops_nn.macaq_w4a4_grouped_matmul(
        x.npu(), d.npu(), packed.npu(), e8m0.npu(), expert_of_row.npu(), out
    )
    got = out.cpu().float()

    # float64: accumulating this many products in float32 drifts enough to report cosine > 1
    a = got.reshape(-1).double()
    b = ref.reshape(-1).double()
    cos = torch.nn.functional.cosine_similarity(a, b, dim=0).item()
    rel = (a - b).norm().item() / b.norm().item()
    logging.info(
        "E=%d rows/expert=%d K=%d N=%d  cosine=%.6f  rel_err=%.4f",
        experts,
        rows_per_expert,
        k,
        n,
        cos,
        rel,
    )
    matched_ratio, max_abs, max_abs_limit = check_precision(a, b)
    worst_row = check_row_precision(got, ref)
    logging.info("    worst-row matched_ratio=%.6f", worst_row)
    logging.info(
        "    mixed-tolerance: matched_ratio=%.4f (need %.2f)  max_abs_err=%.4f (limit %.4f)",
        matched_ratio,
        REQUIRED_MATCHED_RATIO,
        max_abs,
        max_abs_limit,
    )
    assert cos > 0.99, f"E={experts} K={k} N={n}: cosine {cos:.6f} below 0.99"


def check_invalid_expert_ids():
    """Malformed tile IDs must use expert 0 without reading outside the bank."""
    torch.manual_seed(7)
    experts, k, n = 2, 768, 2560
    align = torch.ops.ascend_ops_nn.macaq_w4a4_grouped_align(k)
    # Include -1 first: it used to collide with the uninitialized-D sentinel.
    ids = torch.tensor(
        [-1, 1, experts, 0, -(1 << 31), (1 << 31) - 1], dtype=torch.int32
    )
    routes = ids.repeat_interleave(align)
    safe_routes = routes.clone()
    safe_routes[(safe_routes < 0) | (safe_routes >= experts)] = 0
    m = routes.numel()
    x = (torch.randn(m, k) * 0.05).to(torch.bfloat16).npu()
    d = torch.rand(experts, k).add(0.5).to(torch.bfloat16).npu()
    weights = (torch.randn(experts, n, k) * 0.05).to(torch.bfloat16)
    packed, scales = [], []
    for weight in weights:
        nibble, scale, _ = pack_weights(weight)
        packed.append(nibble)
        scales.append(scale)
    packed = torch.stack(packed).npu()
    scales = torch.stack(scales).npu()
    expected = torch.empty(m, n, dtype=torch.bfloat16).npu()
    actual = torch.empty_like(expected)
    op = torch.ops.ascend_ops_nn.macaq_w4a4_grouped_matmul
    op(x, d, packed, scales, safe_routes.npu(), expected)
    op(x, d, packed, scales, routes.npu(), actual)
    torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)
    logging.info("macaq_w4a4_grouped_matmul invalid expert IDs PASSED")


def check_input_contract():
    schema = torch.ops.ascend_ops_nn.macaq_w4a4_grouped_matmul.default._schema
    assert schema.arguments[-1].alias_info.is_write, "out must be declared mutable"
    k, n = 2048, 1024
    m = torch.ops.ascend_ops_nn.macaq_w4a4_grouped_align(k)
    x = torch.empty(m, k, dtype=torch.bfloat16).npu()
    d = torch.ones(1, k, dtype=torch.bfloat16).npu()
    b = torch.empty(1, n, k // 2, dtype=torch.uint8).npu()
    scales = torch.empty(1, n, k // 32, dtype=torch.uint8).npu()
    routes = torch.zeros(m, dtype=torch.int32).npu()
    out = torch.empty(m, n, dtype=torch.bfloat16).npu()
    args = (x, d, b, scales, routes, out)
    op = torch.ops.ascend_ops_nn.macaq_w4a4_grouped_matmul
    expect_rejection(op, args, {1: d.cpu()}, "all tensors must be on the NPU")
    expect_rejection(op, args, {2: b.float()}, "must be uint8")
    expect_rejection(op, args, {3: scales.int()}, "must be uint8")
    expect_rejection(op, args, {2: b.flatten()}, "b_nibbles must hold")
    expect_rejection(op, args, {4: routes.cpu()}, "all tensors must be on the NPU")
    expect_rejection(op, args, {4: routes.long()}, "int32 entries")
    expect_rejection(op, args, {1: d[:0]}, "at least one expert")
    # Distinct data pointers can still overlap through offset views of one storage.
    for index, tensor in enumerate(args[:-1]):
        input_bytes = tensor.numel() * tensor.element_size()
        output_bytes = out.numel() * out.element_size()
        storage = torch.empty(
            max(input_bytes, output_bytes + 2), dtype=torch.uint8
        ).npu()
        shared_input = storage[:input_bytes].view(tensor.dtype).reshape(tensor.shape)
        shared_output = storage[2 : output_bytes + 2].view(out.dtype).reshape(out.shape)
        expect_rejection(
            op,
            args,
            {index: shared_input, len(args) - 1: shared_output},
            "out must not share storage",
        )
    for invalid_k in (0, -1, (1 << 32) + k, k - (1 << 32)):
        expect_rejection(
            torch.ops.ascend_ops_nn.macaq_w4a4_grouped_align,
            (invalid_k,),
            {},
            "K must fit a positive uint32",
        )
    logging.info("macaq_w4a4_grouped_matmul input contract PASSED")


if __name__ == "__main__":
    check_butterfly_ordering()
    check_input_contract()
    check_invalid_expert_ids()
    for k, n in ((2048, 4096), (4096, 4096), (768, 2560), (1280, 4096)):
        align = torch.ops.ascend_ops_nn.macaq_w4a4_grouped_align(k)
        logging.info("K=%d: expert runs must be padded to %d rows", k, align)
        # every expert gets a whole number of aligned runs, which is what the op requires
        for experts, runs in ((4, 1), (2, 2)):
            run_case(experts, align * runs, k, n)
    logging.info("macaq_w4a4_grouped_matmul PASSED")
