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
"""Device-context regression test; requires both operators and two available NPUs."""

import torch
import torch_npu
import ascend_ops_nn

from macaq_reference import check_precision, pack_weights, quantize_mxfp4, rotate_bf16

torch_npu.__name__
ascend_ops_nn.__name__


def run_case(grouped):
    torch.manual_seed(31)
    k, n = (768, 2560) if grouped else (2048, 1024)
    experts = 2 if grouped else 1
    rows = torch.ops.ascend_ops_nn.macaq_w4a4_grouped_align(k) if grouped else 16
    m = experts * rows
    x = (torch.randn(m, k) * 0.05).bfloat16()
    d = torch.rand(experts, k).add(0.5).bfloat16()
    weights = (torch.randn(experts, n, k) * 0.05).bfloat16()
    packed, scales, golden = [], [], []
    for expert in range(experts):
        b, s, decoded = pack_weights(weights[expert])
        packed.append(b)
        scales.append(s)
        dn = (d[expert].float() / (32**0.5)).bfloat16()
        activation = (
            rotate_bf16(x[expert * rows : (expert + 1) * rows] * dn)
            .float()
            .reshape(rows, k)
        )
        golden.append((quantize_mxfp4(activation) @ decoded.t()).bfloat16().float())
    packed, scales = torch.stack(packed), torch.stack(scales)
    if grouped:
        route = torch.arange(experts, dtype=torch.int32).repeat_interleave(rows)
        inputs = (x, d, packed, scales, route)
        op = torch.ops.ascend_ops_nn.macaq_w4a4_grouped_matmul
    else:
        inputs = (x, d[0], packed[0], scales[0])
        op = torch.ops.ascend_ops_nn.macaq_w4a4_matmul
    inputs = [value.to("npu:0") for value in inputs]
    out = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device="npu:0")
    torch.npu.synchronize(0)
    # The operator must select the input device and restore the caller's device.
    with torch.npu.device(1):
        op(*inputs, out)
        assert torch.npu.current_device() == 1
        got = out.cpu().float()
    check_precision(got, torch.cat(golden))
    print("DEVICE_CONTEXT_PASS", "grouped" if grouped else "dense", flush=True)


if __name__ == "__main__":
    if torch.npu.device_count() < 2:
        print("SKIP: device-context regression requires two NPUs")
    else:
        with torch.npu.device(0):
            run_case(False)
            run_case(True)
        print("MACAQ_DEVICE_CONTEXT_PASS")
