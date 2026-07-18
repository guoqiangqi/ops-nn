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

import sys
import os
import numpy as np


def parse_str_to_shape_list(shape_str):
    shape_str = shape_str.strip().strip("(").strip(")")
    return [int(x) for x in shape_str.split(",") if x.strip() != ""]


def gelu(x):
    """GELU (tanh approximation)，与 kernel 保持一致。"""
    return 0.5 * x * (1.0 + np.tanh(0.79788456 * (x + 0.044715 * x**3)))


# ---- bfloat16 纯 numpy 支持（numpy 无原生 bf16，用 uint16 位表示）----
def pack_as_bf16(arr_fp32):
    """float32 -> bfloat16 的 uint16 位表示（截断低 16 位尾数）。"""
    u32 = np.asarray(arr_fp32, dtype=np.float32).view(np.uint32)
    return (u32 >> 16).astype(np.uint16)


def bf16_round(arr_fp32):
    """把 float32 舍入到 bf16 精度再还原为 float32（模拟 device 读入 bf16）。"""
    u16 = pack_as_bf16(arr_fp32)
    return (u16.astype(np.uint32) << 16).view(np.float32)


def gen_data_and_golden(input_shape_str, hidden_str, num_layers_str, d_type="float16"):
    x_shape = parse_str_to_shape_list(input_shape_str)  # 支持 2D~8D
    hidden = int(hidden_str)
    num_layers = int(num_layers_str)
    patch = x_shape[-1]
    n_total = int(np.prod(x_shape[:-1]))

    is_bf16 = (d_type == "bfloat16")
    np_type = {"float32": np.float32,
               "float16": np.float16}.get(d_type, np.float32)

    np.random.seed(42)
    x = (np.random.randn(*x_shape) * 0.5).astype(np.float32)

    in_dims = [patch] + [hidden] * (num_layers - 1)
    weights = []
    biases = []
    for layer_idx in range(num_layers):
        weights.append(
            (np.random.randn(hidden, in_dims[layer_idx]) * 0.02).astype(np.float32))
        biases.append(np.zeros(hidden, dtype=np.float32))

    # bf16：先把输入舍入到 bf16 精度，golden 用舍入后的输入计算，贴近 device 行为
    if is_bf16:
        x = bf16_round(x)
        weights = [bf16_round(w) for w in weights]
        biases = [bf16_round(b) for b in biases]

    cur = x.reshape(n_total, patch)
    for layer_idx in range(num_layers - 1):
        z = cur @ weights[layer_idx].T + biases[layer_idx]
        if is_bf16:
            z = bf16_round(z)          # 每层 matmul 输出（CType=bf16）
        cur = gelu(z)
        if is_bf16:
            cur = bf16_round(cur)      # GELU 输出落 bf16（ws 中间缓冲）
    z = cur @ weights[-1].T + biases[-1]
    golden = bf16_round(z) if is_bf16 else z

    # weights 按层展平（转置后行主序，匹配 kernel 的 w[k, :] 布局）
    flat_w = np.concatenate([w.T.reshape(-1) for w in weights])
    flat_b = np.concatenate([b for b in biases])

    if is_bf16:
        pack_as_bf16(x).tofile(f"{d_type}_x_fused_patch_mlp.bin")
        pack_as_bf16(flat_w).tofile(f"{d_type}_weights_fused_patch_mlp.bin")
        # bf16 的 bias 必须是 fp32（bf16 matmul 的 bias 表为 fp32），存成 float32
        flat_b.astype(np.float32).tofile(
            f"{d_type}_biases_fused_patch_mlp.bin")
        pack_as_bf16(golden).tofile(f"{d_type}_golden_fused_patch_mlp.bin")
    else:
        x.astype(np_type).tofile(f"{d_type}_x_fused_patch_mlp.bin")
        flat_w.astype(np_type).tofile(f"{d_type}_weights_fused_patch_mlp.bin")
        flat_b.astype(np_type).tofile(f"{d_type}_biases_fused_patch_mlp.bin")
        golden.astype(np_type).tofile(f"{d_type}_golden_fused_patch_mlp.bin")


if __name__ == "__main__":
    if len(sys.argv) != 5:
        print("Param num must be 5, actually is ", len(sys.argv))
        exit(1)
    # 清理 bin 文件
    os.system("rm -rf *.bin")
    gen_data_and_golden(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4])
