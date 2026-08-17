#!/usr/bin/env python3
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
#!/usr/bin/env python3
"""Test A16S4 weight_quant_preprocess ND/NZ routing（无 out_weight_format 参数，接口内部判定）.

- per-tensor（scale 单元素）：不支持 NZ，一律 ND 直拷
- per-channel：非转置 → NZ_C0_16 转换；转置 → ND 直拷
"""

import torch
import torch_npu  # noqa: F401


def pack_int4(w_np):
    # [K, N] int8 -> uint8 [K, N/2], low nibble = even n
    w = (w_np.numpy() & 0xF).astype("uint8")
    return (w[:, 1::2] << 4) | w[:, 0::2]


def test_pertensor_nd():
    """per-tensor（scale {1}）-> ND 直拷输出."""
    K, N = 256, 128
    w_np = torch.randint(-8, 8, (K, N), dtype=torch.int8)
    weight = torch.from_numpy(pack_int4(w_np)).npu()
    weight_scale = torch.tensor([1.5], dtype=torch.float16).npu()

    print("=== Test per-tensor -> ND ===")
    try:
        out_weight, out_scale, out_offset, out_bias = (
            torch.ops.npu.npu_weight_quant_preprocess(
                weight,
                weight_scale,
                5,  # x_dtype = torch Half（judge 按 torch ScalarType 解析）
                285,  # weight_dtype = ACL_INT4 (torch_npu.int4 = 285)
                5,  # weight_scale_dtype = torch Half
                None,  # weight_offset
                None,  # bias
                None,  # x_scale_dtype
                0,  # k_group_size
            )
        )
        ok = torch_npu.get_npu_format(out_weight) == 2 and torch.equal(
            out_weight.cpu(), weight.cpu()
        )
        print(
            f"  out_weight shape: {out_weight.shape} format: {torch_npu.get_npu_format(out_weight)}"
        )
        print(f"  out_scale shape: {out_scale.shape}")
        print(f"  {'PASS' if ok else 'FAIL: 非 ND 或直拷不一致'}")
        return 0 if ok else 1
    except Exception as e:
        print(f"  FAIL: {e}")
        return 1


def test_nz_perchannel():
    """per-channel 非转置 -> NZ_C0_16."""
    K, N = 256, 128
    w_np = torch.randint(-8, 8, (K, N), dtype=torch.int8)
    weight = torch.from_numpy(pack_int4(w_np)).npu()
    weight_scale = torch.randn(N, dtype=torch.float16).npu()

    print("\n=== Test per-channel -> NZ ===")
    try:
        out_weight, out_scale, out_offset, out_bias = (
            torch.ops.npu.npu_weight_quant_preprocess(
                weight,
                weight_scale,
                5,  # x_dtype = torch Half（judge 按 torch ScalarType 解析）
                285,  # weight_dtype = ACL_INT4
                5,  # weight_scale_dtype = torch Half
                None,  # weight_offset
                None,  # bias
                None,  # x_scale_dtype
                0,  # k_group_size
            )
        )
        ok = torch_npu.get_npu_format(out_weight) != 2
        print(
            f"  out_weight shape: {out_weight.shape} format: {torch_npu.get_npu_format(out_weight)}"
        )
        print(f"  out_scale shape: {out_scale.shape}")
        print(f"  {'PASS' if ok else 'FAIL: 期望 NZ 输出'}")
        return 0 if ok else 1
    except Exception as e:
        print(f"  FAIL: {e}")
        return 1


if __name__ == "__main__":
    raise SystemExit(test_pertensor_nd() | test_nz_perchannel())
