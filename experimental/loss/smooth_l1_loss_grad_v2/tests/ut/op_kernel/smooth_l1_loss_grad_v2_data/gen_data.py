#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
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
    shape_str = shape_str.strip('(').strip(')')
    shape_list = [int(x) for x in shape_str.split(",") if x.strip() != ""]
    return np.array(shape_list, dtype=np.int64)

def float32_to_bfloat16(x):
    x_fp32 = x.astype(np.float32, copy=False)
    u32 = x_fp32.view(np.uint32)
    return (u32 >> 16).astype(np.uint16)

def bfloat16_to_float32(x):
    u32 = x.astype(np.uint32) << 16
    return u32.view(np.float32)

def smooth_l1_loss_grad_v2(predict, label, dout, sigma=1.0, reduction="none"):
    diff = predict - label
    abs_diff = np.abs(diff)
    mask = abs_diff < sigma

    grad = np.where(mask, diff / sigma, np.sign(diff))
    grad = grad * dout
    # 根据 reduction 缩放
    if reduction == "mean":
        N = predict.size
        grad = grad / N
    elif reduction == "sum":
        pass  # sum 模式已经通过 dout 标量体现（dout 为常数），无需额外操作
    # 注意：sum 模式下，如果 dout 是标量，相当于对每个元素乘以 dout，然后 sum 由前向完成，反向梯度就是 grad * dout（dout 标量）
    return grad

def gen_data_and_golden(shape_str, d_type="float32", sigma=1.0, reduction="none"):
    if d_type not in ("float32", "float16", "bfloat16"):
        raise ValueError(f"Unsupported dtype: {d_type}")
    shape = parse_str_to_shape_list(shape_str)
    size = np.prod(shape)

    np.random.seed(0)
    predict_f = np.random.uniform(-2, 2, size).reshape(shape).astype(np.float32)
    label_f   = np.random.uniform(-2, 2, size).reshape(shape).astype(np.float32)

    # 生成 dout：根据 reduction 决定形状
    if reduction == "none":
        dout_f = np.random.uniform(0.5, 1.5, size).reshape(shape).astype(np.float32)
    else:
        dout_f = np.array([np.random.uniform(0.5, 1.5)]).astype(np.float32)

    grad_f = smooth_l1_loss_grad_v2(predict_f, label_f, dout_f, sigma=sigma, reduction=reduction)

    # 转换为目标类型并保存
    if d_type == "float32":
        predict = predict_f
        label   = label_f
        dout    = dout_f
        grad    = grad_f
    elif d_type == "float16":
        predict = predict_f.astype(np.float16)
        label   = label_f.astype(np.float16)
        dout    = dout_f.astype(np.float16)
        grad    = grad_f.astype(np.float16)
    else:
        predict = float32_to_bfloat16(predict_f)
        label   = float32_to_bfloat16(label_f)
        dout    = float32_to_bfloat16(dout_f)
        grad    = float32_to_bfloat16(grad_f)

    predict.tofile(f"{d_type}_input_t_predict.bin")
    label.tofile(f"{d_type}_input_t_label.bin")
    dout.tofile(f"{d_type}_input_t_dout.bin")
    grad.tofile(f"{d_type}_golden_t_gradient.bin")

if __name__ == "__main__":
    if len(sys.argv) != 5:
        print("Usage: python3 gen_data.py '(shape)' dtype sigma reduction")
        print("Example: python3 gen_data.py '(128,64)' float32 1.0 none")
        exit(1)
    os.system("rm -rf *.bin")
    shape_str = sys.argv[1]
    dtype = sys.argv[2]
    sigma = float(sys.argv[3])
    reduction = sys.argv[4]
    gen_data_and_golden(shape_str, dtype, sigma, reduction)