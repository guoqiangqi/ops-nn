#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
GLU 算子 UT 测试数据生成脚本（迭代一：FP16 核心路径）

Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
"""

import numpy as np
import struct
import sys
import os


def generate_glu_data(dim0, dim1, dim2, dtype_str):
    """
    生成 GLU 测试数据

    Args:
        dim0: 第0维度大小
        dim1: 第1维度大小
        dim2: 第2维度大小
        dtype_str: 数据类型字符串（"float16", "float32", "float64"）
    """
    # 生成随机输入数据（范围 [-1, 1]）
    input_data = np.random.uniform(-1.0, 1.0, (dim0, dim1, dim2)).astype(np.float32)

    # 转换为目标数据类型
    if dtype_str == "float16":
        input_data = input_data.astype(np.float16)
    elif dtype_str == "float32":
        input_data = input_data.astype(np.float32)
    elif dtype_str == "float64":
        input_data = input_data.astype(np.float64)
    else:
        raise ValueError(f"Unsupported dtype: {dtype_str}")

    # 计算 GLU golden 结果（沿 dim=1 拆分）
    # 输入 shape: [dim0, dim1, dim2] -> 输出 shape: [dim0, dim1//2, dim2]
    split_size = dim1 // 2
    a = input_data[:, :split_size, :]  # 前半部分
    b = input_data[:, split_size:, :]  # 后半部分
    golden_output = a * (1.0 / (1.0 + np.exp(-b)))  # a * sigmoid(b)

    # 保存输入数据
    input_file = "input_x.bin"
    input_data.tofile(input_file)

    # 保存 golden 输出数据
    golden_file = "golden.bin"
    golden_output.tofile(golden_file)

    print(f"生成测试数据完成:")
    print(f"  输入 shape: [{dim0}, {dim1}, {dim2}]")
    print(f"  输出 shape: [{dim0}, {dim1//2}, {dim2}]")
    print(f"  数据类型: {dtype_str}")
    print(f"  输入文件: {input_file}")
    print(f"  Golden 文件: {golden_file}")


def compare_glu_data(dtype_str, rtol=0.001, atol=0.001):
    """
    比较 GLU 测试结果与 golden

    Args:
        dtype_str: 数据类型字符串（"float16", "float32", "float64"）
        rtol: 相对误差
        atol: 绝对误差
    """
    # 读取 golden 数据
    golden_file = "golden.bin"
    if not os.path.exists(golden_file):
        print(f"错误: Golden 文件不存在: {golden_file}")
        return False

    golden_data = np.fromfile(golden_file, dtype=np.float32)

    # 读取输出数据
    output_file = "output.bin"
    if not os.path.exists(output_file):
        print(f"错误: 输出文件不存在: {output_file}")
        return False

    output_data = np.fromfile(output_file, dtype=np.float32)

    # 检查数据大小
    if golden_data.shape != output_data.shape:
        print(f"错误: 数据大小不匹配")
        print(f"  Golden 数据大小: {golden_data.shape}")
        print(f"  输出数据大小: {output_data.shape}")
        return False

    # 计算误差
    abs_error = np.abs(output_data - golden_data)
    rel_error = np.abs((output_data - golden_data) / (golden_data + 1e-10))

    max_abs_error = np.max(abs_error)
    max_rel_error = np.max(rel_error)

    print(f"精度验证结果:")
    print(f"  最大绝对误差: {max_abs_error:.6f} (阈值: {atol})")
    print(f"  最大相对误差: {max_rel_error:.6f} (阈值: {rtol})")

    # 检查是否满足精度要求
    if max_abs_error <= atol and max_rel_error <= rtol:
        print(f"  ✅ 精度验证通过")
        return True
    else:
        print(f"  ❌ 精度验证失败")
        return False


if __name__ == "__main__":
    if len(sys.argv) < 5:
        print("用法: python3 gen_data.py <dim0> <dim1> <dim2> <dtype>")
        print("示例: python3 gen_data.py 2 4 6 float16")
        sys.exit(1)

    dim0 = int(sys.argv[1])
    dim1 = int(sys.argv[2])
    dim2 = int(sys.argv[3])
    dtype_str = sys.argv[4]

    # 检查 dim1 是否能被 2 整除
    if dim1 % 2 != 0:
        print(f"错误: dim1 ({dim1}) 必须能被 2 整除")
        sys.exit(1)

    # 生成测试数据
    generate_glu_data(dim0, dim1, dim2, dtype_str)
