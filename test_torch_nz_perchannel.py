#!/usr/bin/env python3
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""A16S4 INT4 torch 单算子 e2e: NZ per-channel 非转置
flow: npu_weight_quant_preprocess (ND -> NZ_C0_16) -> npu_weight_quant_batchmatmul
"""

import torch
import torch_npu  # noqa: F401

M, K, N = 16, 256, 128
torch.manual_seed(42)


def pack_int4(weight_unpacked):
    # [K, N] int8 (-8..7) -> uint8 [K, N/2], low nibble = even n
    K_, N_ = weight_unpacked.shape
    w = (weight_unpacked & 0xF).astype("uint8")
    return (w[:, 1::2] << 4) | w[:, 0::2]


def main():
    # ---- data ----
    w_np = torch.randint(-8, 8, (K, N), dtype=torch.int8)
    w_packed = pack_int4(w_np.numpy())  # uint8 [K, N/2]
    scale_f = torch.tensor([0.5, 1.0, 1.5, 2.0] * (N // 4), dtype=torch.float16)
    x_f = torch.tensor(
        [0.5, -0.5, 1.0, -1.0] * (M * K // 4), dtype=torch.float16
    ).reshape(M, K)

    # CPU golden: y = x @ (w * scale)
    y_golden = (x_f.float() @ (w_np.float() * scale_f.float())).numpy()

    # ---- npu tensors ----
    weight = torch.from_numpy(w_packed).npu()  # uint8 [K, N/2] 非转置
    weight_scale = scale_f.npu()  # fp16 [N]
    x = x_f.npu()  # fp16 [M, K]

    # ---- preprocess: ND -> NZ_C0_16 ----
    out_weight, out_scale, _, _ = torch.ops.npu.npu_weight_quant_preprocess(
        weight,
        weight_scale,
        5,  # x_dtype = torch ScalarType Half (FP16)
        285,  # weight_dtype = torch_npu.int4
        5,  # weight_scale_dtype = Half (FP16)
        None,
        None,
        None,
        0,
    )
    print(
        "out_weight:",
        out_weight.shape,
        out_weight.dtype,
        "format:",
        torch_npu.get_npu_format(out_weight),
    )
    print("out_scale:", out_scale.shape, out_scale.dtype)

    # ---- wqbmm ----
    y = torch.ops.npu.npu_weight_quant_batchmatmul(
        x,
        out_weight,
        out_scale,
        antiquant_group_size=0,
        weight_dtype=285,
    )
    y_actual = y.cpu().float().numpy()

    diff = abs(y_golden - y_actual)
    rel = diff / (abs(y_golden) + 1e-8)
    bad = ((diff > 1e-2) & (rel > 1e-3)).sum()
    print(f"max abs diff: {diff.max()}, mismatch: {bad} / {y_golden.size}")
    print("y_golden[0,:8]:", y_golden[0, :8])
    print("y_actual[0,:8]:", y_actual[0, :8])
    print("PASS" if bad == 0 else "FAIL")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
