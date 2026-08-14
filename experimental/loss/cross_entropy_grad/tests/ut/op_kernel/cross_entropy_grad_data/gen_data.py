# This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
# and is contributed to the CANN Open Software.

# Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).
# All Rights Reserved.

# Authors (accounts):
# - Pei Haobo<@xiaopei-1>
# - Su Tonghua <@sutonghua>

# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


import sys
import os
import numpy as np


def parse_str_to_shape_list(shape_str):
    shape_str = shape_str.strip("(").strip(")")
    shape_list = [int(x) for x in shape_str.split(",")]
    return np.array(shape_list)


def cross_entropy_grad_golden(logits, target, ignore_index=-100):
    """纯 numpy 实现 cross_entropy_grad golden 计算：
    grad = softmax(logits) - one_hot(target)
    target[i] 是第 i 行的正确类别索引；target[i] == ignore_index 的样本 grad 整行置 0（对齐 PyTorch）。
    """
    logits_f32 = logits.astype(np.float32)
    num_classes = logits_f32.shape[-1]

    # stable softmax
    max_vals = np.max(logits_f32, axis=-1, keepdims=True)
    exp_vals = np.exp(logits_f32 - max_vals)
    softmax_vals = exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)

    # one_hot（跳过 ignore_index 与越界 target）
    one_hot = np.zeros_like(softmax_vals)
    rows = logits_f32.shape[0]
    for i in range(rows):
        t = int(target[i])
        if t != ignore_index and 0 <= t < num_classes:
            one_hot[i, t] = 1.0

    grad = softmax_vals - one_hot

    # ignore_index 命中的样本 grad 整行置 0（忽略样本不传梯度）
    for i in range(rows):
        if int(target[i]) == ignore_index:
            grad[i, :] = 0.0

    return grad


def pack_as_bf16(arr_fp32):
    """将 float32 数组转换为 bfloat16 的 uint16 表示（截断低16位尾数）。"""
    tmp = np.asarray(arr_fp32, dtype=np.float32)
    view_32 = tmp.view(np.uint32)
    bf16_u16 = (view_32 >> 16).astype(np.uint16)
    return bf16_u16


def gen_data_and_golden(shape_str, d_type="float32", ignore_index=-100):
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
        "bfloat16": "bfloat16",
    }
    np_type = d_type_dict[d_type]
    shape = parse_str_to_shape_list(shape_str)
    size = np.prod(shape)
    num_rows = shape[0]
    num_classes = shape[1]

    # 生成随机测试数据
    val_pool = [-2.0, -0.5, 0.0, 0.5, 1.0, 2.0, 10.0]
    tmp_logits = np.random.choice(val_pool, size=size).reshape(shape)
    tmp_target = np.random.randint(0, num_classes, size=num_rows)

    # 确定性地注入 ignore_index 样本（每隔 8 行），覆盖忽略语义
    # （target == ignore_index → 该样本 grad 整行 0）
    if ignore_index is not None:
        tmp_target[::8] = ignore_index

    # 确定性注入越界 target 样本，覆盖 kernel 防御分支：
    #   target = num_classes → 覆盖 idx >= rowLen 分支
    #   target = 负值（非 ignore_index）→ 覆盖 idx < 0 分支
    # golden 对这两类行输出 softmax（防御跳过），与 kernel 行为一致；
    # 行号 4::16 / 12::16 与 ::8 的 ignore 行（0,8 mod 16）互不重叠
    if ignore_index is not None:
        oobVal = num_classes if num_classes != ignore_index else num_classes + 1
        negVal = -1 if ignore_index != -1 else -2
        tmp_target[4::16] = oobVal
        tmp_target[12::16] = negVal

    if d_type == "bfloat16":
        # golden 在 float32 下计算
        golden = cross_entropy_grad_golden(tmp_logits, tmp_target, ignore_index)
        pack_as_bf16(tmp_logits).tofile("bfloat16_logits_t_cross_entropy_grad.bin")
        tmp_target.astype(np.int32).tofile("bfloat16_target_t_cross_entropy_grad.bin")
        pack_as_bf16(golden).tofile("bfloat16_golden_t_cross_entropy_grad.bin")
    else:
        tmp_logits = tmp_logits.astype(np_type)
        golden = cross_entropy_grad_golden(tmp_logits, tmp_target, ignore_index)

        tmp_logits.tofile(f"{d_type}_logits_t_cross_entropy_grad.bin")
        tmp_target.astype(np.int32).tofile(f"{d_type}_target_t_cross_entropy_grad.bin")
        golden.astype(np_type).tofile(f"{d_type}_golden_t_cross_entropy_grad.bin")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: gen_data.py <shape_str> <d_type> [ignore_index]")
        exit(1)
    # 清理旧 bin 文件
    os.system("rm -rf *.bin")
    ignore_index = int(sys.argv[3]) if len(sys.argv) > 3 else -100
    gen_data_and_golden(sys.argv[1], sys.argv[2], ignore_index)
