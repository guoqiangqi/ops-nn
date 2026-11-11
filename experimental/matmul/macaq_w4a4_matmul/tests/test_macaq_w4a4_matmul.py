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
"""Correctness test for torch.ops.ascend_ops_nn.macaq_w4a4_matmul.

The kernel computes y = ((x * D) @ H) @ W with the activations quantized to MXFP4 between the
rotation and the matmul, so the reference must quantize too -- comparing against an unquantized
bf16 matmul would measure MXFP4's own error floor (~0.15 relative) rather than the kernel.

H here is the UNNORMALIZED block-32 Sylvester Hadamard; its 1/sqrt(32) is folded into D on the
host, which the op does internally, so the reference folds it the same way.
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
    expect_rejection,
    pack_weights,
    quantize_mxfp4,
    rotate_bf16,
)

torch_npu.__name__
ascend_ops_nn.__name__

logging.basicConfig(level=logging.INFO)


def run_case(m, k, n):
    torch.manual_seed(0)
    x = (torch.randn(m, k) * 0.05).to(torch.bfloat16)
    d = torch.rand(k).add(0.5).to(torch.bfloat16)
    w = (torch.randn(n, k) * 0.05).to(torch.bfloat16)
    packed, e8m0, w_decoded = pack_weights(w)

    # reference: fold the Hadamard norm into D in fp32 before the bf16 cast -- which is what
    # the op does on the host -- then run the rest of the vector pass in bf16 like the kernel
    dn = (d.float() / (MX_BLOCK**0.5)).to(torch.bfloat16)
    rotated = rotate_bf16(x * dn).float().reshape(m, k)
    a_q = quantize_mxfp4(rotated)
    ref = (a_q @ w_decoded.t()).to(torch.bfloat16).float()

    out = torch.empty(m, n, dtype=torch.bfloat16).npu()
    torch.ops.ascend_ops_nn.macaq_w4a4_matmul(
        x.npu(), d.npu(), packed.npu(), e8m0.npu(), out
    )
    got = out.cpu().float()

    # float64: accumulating 16M products in float32 drifts enough to report cosine > 1
    a = got.reshape(-1).double()
    b = ref.reshape(-1).double()
    cos = torch.nn.functional.cosine_similarity(a, b, dim=0).item()
    rel = (a - b).norm().item() / b.norm().item()
    logging.info("M=%d K=%d N=%d  cosine=%.6f  rel_err=%.4f", m, k, n, cos, rel)
    matched_ratio, max_abs, max_abs_limit = check_precision(a, b)
    logging.info(
        "    mixed-tolerance: matched_ratio=%.4f (need %.2f)  max_abs_err=%.4f (limit %.4f)",
        matched_ratio,
        REQUIRED_MATCHED_RATIO,
        max_abs,
        max_abs_limit,
    )
    # bf16 accumulation and the kernel's own rounding put this near but not at 1.0
    assert cos > 0.99, f"M={m} K={k} N={n}: cosine {cos:.6f} below 0.99"


def check_input_contract():
    schema = torch.ops.ascend_ops_nn.macaq_w4a4_matmul.default._schema
    assert schema.arguments[-1].alias_info.is_write, "out must be declared mutable"
    m, k, n = 16, 2048, 1024
    x = torch.empty(m, k, dtype=torch.bfloat16).npu()
    d = torch.ones(k, dtype=torch.bfloat16).npu()
    b = torch.empty(n, k // 2, dtype=torch.uint8).npu()
    scales = torch.empty(n, k // 32, dtype=torch.uint8).npu()
    out = torch.empty(m, n, dtype=torch.bfloat16).npu()
    args = (x, d, b, scales, out)
    op = torch.ops.ascend_ops_nn.macaq_w4a4_matmul
    expect_rejection(op, args, {1: d.cpu()}, "all tensors must be on the NPU")
    expect_rejection(op, args, {2: b.float()}, "must be uint8")
    expect_rejection(op, args, {3: scales.int()}, "must be uint8")
    expect_rejection(op, args, {2: b.flatten()}, "b_nibbles must hold")
    expect_rejection(op, args, {1: d.reshape(1, k)}, "d must be bfloat16")
    expect_rejection(op, args, {4: out.float()}, "must be bfloat16")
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
    logging.info("macaq_w4a4_matmul input contract PASSED")


if __name__ == "__main__":
    check_butterfly_ordering()
    check_input_contract()
    for m, k, n in (
        (4096, 2048, 4096),
        (2048, 4096, 4096),
        (1024, 2048, 1024),
        (128, 768, 2560),
        (128, 1280, 4096),
    ):
        run_case(m, k, n)
    logging.info("macaq_w4a4_matmul PASSED")
