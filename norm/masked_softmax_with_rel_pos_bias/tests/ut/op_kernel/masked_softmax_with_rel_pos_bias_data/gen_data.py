# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import numpy as np
import ml_dtypes
import sys


def softmax(x, dtype):
    x = x.astype(np.float32)
    x_max = x.max(axis=-1, keepdims=True)
    x_sub = x - x_max
    y = np.exp(x_sub)
    x_sum = y.sum(axis=-1, keepdims=True)
    ans = y / x_sum
    ans = ans.astype(dtype)
    x_max = x_max.astype(np.float16)
    x_sum = x_sum.astype(np.float16)
    return ans, x_max, x_sum


def gen_special_value_data(x_shape, atten_mask_shape, bias_shape, dtype):
    """特殊值/边界值数据：±0、dtype最大/最小值、孤立-Inf、NaN行、-10000掩码位。"""
    x = np.random.uniform(-1.0, 1.0, x_shape).astype(np.float32)
    # dtype 最大/最小边界值（np.finfo 不支持 ml_dtypes.bfloat16，bf16 与 fp32 指数域一致，
    # 取 bf16 可表示的最大有限值；linspace 在 float64 域计算避免 fp32 端点相减溢出）
    if dtype == ml_dtypes.bfloat16:
        vmax = 3.3895313892515355e38
    elif dtype in (np.float16, "half"):
        vmax = 65504.0
    else:
        vmax = 3.4028234663852886e38
    boundary_row = (np.linspace(-1.0, 1.0, x_shape[-1]) * vmax).astype(np.float32)
    # 行0：+0/-0 全零行（softmax 应输出均匀分布 1/S2）
    x[0, 0, 0, 0, :] = 0.0
    x[0, 0, 0, 0, ::2] = -0.0
    # 行1：dtype 最大/最小边界值
    x[0, 0, 0, 1, :] = boundary_row
    # 行2：孤立 -Inf（该位 softmax 应为 0，其余有限值正常归一化）
    x[0, 0, 0, 2, 0] = -np.inf
    # 行3：NaN 行（NaN 按位传播）
    x[0, 0, 0, 3, :] = np.nan
    x = x.astype(dtype)
    atten_mask = np.zeros(atten_mask_shape).astype(np.float32)
    # 掩码按行内隔位注入 -10000 大负数（被掩码位 softmax 应趋零，未掩码位正常归一化）
    atten_mask[0, 0, 0, 0, ::2] = -10000.0
    atten_mask = atten_mask.astype(dtype)
    bias = np.random.uniform(-1.0, 1.0, bias_shape).astype(dtype)
    return x, atten_mask, bias


def masked_softmax_with_rel_pos_bias_data(
    BS, W, N, S1, S2, dtype, tilingkey, special=False
):
    x_shape = [BS, W, N, S1, S2]
    atten_mask_shape = [1, W, 1, S1, S2]
    bias_shape = [1, 1, N, S1, S2]

    if dtype == "bfloat16":
        dtype = ml_dtypes.bfloat16
    if special:
        x, atten_mask, bias = gen_special_value_data(
            x_shape, atten_mask_shape, bias_shape, dtype
        )
        x.tofile("x.bin")
        atten_mask.tofile("atten_mask.bin")
        bias.tofile("bias.bin")
        # special 模式与 tilingkey%10==2（mask 存在、scale 不生效）对齐，scaleValue 固定 1.0
        scaleValue = 1.0
    else:
        x = np.random.uniform(-1.0, 1.0, x_shape).astype(dtype)
        x.tofile("x.bin")
        scaleValue = 1.0
        atten_mask = np.zeros(atten_mask_shape).astype(dtype)
        if (tilingkey % 10) == 1:
            atten_mask = np.random.uniform(-1.0, 1.0, atten_mask_shape).astype(dtype)
            scaleValue = 2.0
        elif (tilingkey % 10) == 2:
            atten_mask = np.random.uniform(-1.0, 1.0, atten_mask_shape).astype(dtype)
        elif (tilingkey % 10) == 3:
            scaleValue = 2.0

        atten_mask.tofile("atten_mask.bin")
        bias = np.random.uniform(-1.0, 1.0, bias_shape).astype(dtype)
        bias.tofile("bias.bin")

    y = np.multiply(x, scaleValue)
    y = np.add(y, atten_mask)
    y = np.add(y, bias)
    y, x_mas, x_sum = softmax(y, dtype)
    y.astype(dtype).tofile("golden_y.bin")


if __name__ == "__main__":
    BS, W, N, S1, S2 = [int(p) for p in sys.argv[1:6]]
    dtype = sys.argv[6]
    tilingkey = int(sys.argv[7])
    special = len(sys.argv) > 8 and sys.argv[8] == "special"
    print(
        "BS",
        BS,
        "W",
        W,
        "N",
        N,
        "S1",
        S1,
        "S2",
        S2,
        "dtype",
        dtype,
        "tilingkey",
        tilingkey,
        "special",
        special,
    )
    masked_softmax_with_rel_pos_bias_data(BS, W, N, S1, S2, dtype, tilingkey, special)
