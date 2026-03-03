#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# ----------------------------------------------------------------------------

import sys
import os
import numpy as np
try:
    import tensorflow as tf  # 用于 bfloat16 支持（可选）
except Exception:
    tf = None

def parse_str_to_shape_list(shape_str):
    shape_str = shape_str.strip('(').strip(')')
    if not shape_str:
        return []
    shape_list = [int(x) for x in shape_str.split(",") if x.strip() != ""]
    return np.array(shape_list)

def _float32_to_bf16_bits(arr_fp32: np.ndarray) -> np.ndarray:
    u32 = arr_fp32.view(np.uint32)
    bf16 = (u32 >> 16).astype(np.uint16)
    return bf16

def gen_data_and_golden(shape_str, d_type="float32", reduction="mean"):
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
        "bfloat16": tf.bfloat16.as_numpy_dtype if tf is not None else np.float32
    }
    np_type = d_type_dict[d_type]
    shape = parse_str_to_shape_list(shape_str)
    size = np.prod(shape)
    
    # 生成随机输入数据
    # predict, label, grads
    predict = np.random.uniform(-10, 10, size=size).reshape(shape).astype(np_type)
    label = np.random.uniform(-10, 10, size=size).reshape(shape).astype(np_type)
    grads = np.random.uniform(-1, 1, size=size).reshape(shape).astype(np_type)

    # 保存输入二进制文件
    if d_type == "bfloat16" and tf is None:
        _float32_to_bf16_bits(predict.astype(np.float32)).tofile(f"{d_type}_predict.bin")
        _float32_to_bf16_bits(label.astype(np.float32)).tofile(f"{d_type}_label.bin")
        _float32_to_bf16_bits(grads.astype(np.float32)).tofile(f"{d_type}_grads.bin")
    else:
        predict.tofile(f"{d_type}_predict.bin")
        label.tofile(f"{d_type}_label.bin")
        grads.tofile(f"{d_type}_grads.bin")

    # 计算 Golden 数据 (使用 float32 进行高精度计算)
    predict_f32 = predict.astype(np.float32)
    label_f32 = label.astype(np.float32)
    grads_f32 = grads.astype(np.float32)

    # 逻辑: y = grads * sign(predict - label)
    # numpy.sign: x>0 -> 1, x<0 -> -1, x=0 -> 0 (符合算子逻辑)
    diff = predict_f32 - label_f32
    sign_val = np.sign(diff)
    golden = grads_f32 * sign_val

    # 处理 reduction
    if reduction == "mean":
        scale = 1.0 / size
        golden = golden * scale
    elif reduction == "sum":
        pass # sum 实际上是把所有元素加起来还是逐元素保留？
             # 注意：设计文档中的 Element-wise 算子通常是指 Output Shape = Input Shape
             # 如果 reduction="mean" 是 "Global Reduce" (输出一个标量)，那通常不是 Element-wise 算子。
             # 但根据 L1LossGrad 的 TBE 逻辑，这里的 mean 实际上是 "Gradients divide by N"，
             # 即每个位置的梯度都除以 N，输出形状依然保持不变。
             # 所以：
             # reduction="mean" -> y_i = y_i / N
             # reduction="sum" or "none" -> y_i = y_i
    
    # 保存 Golden 输出
    if d_type == "bfloat16" and tf is None:
        _float32_to_bf16_bits(golden.astype(np.float32)).tofile(f"{d_type}_output_golden.bin")
    else:
        golden.astype(np_type).tofile(f"{d_type}_output_golden.bin")

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: gen_data.py <shape> <dtype> [reduction]")
        exit(1)
    
    shape = sys.argv[1]
    dtype = sys.argv[2]
    reduction = "mean"
    if len(sys.argv) > 3:
        reduction = sys.argv[3]

    # 清理旧文件
    os.system("rm -rf *.bin")
    gen_data_and_golden(shape, dtype, reduction)