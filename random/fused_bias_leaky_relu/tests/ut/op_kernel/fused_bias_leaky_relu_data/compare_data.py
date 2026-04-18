#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file in in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
"""

import numpy as np
import os
import sys

# 数据类型映射
d_type_dict = {
    "float32": np.float32,
    "float16": np.float16,
}

def compare_data(dtype_str="float32", shape=(32, 4, 4, 4)):
    """
    比较fused_bias_leaky_relu kernel输出与golden数据
    
    Args:
        dtype_str: 数据类型字符串
        shape: 张量shape
    """
    dtype = d_type_dict[dtype_str]
    total_elements = np.prod(shape)
    
    # 读取golden数据
    output_dir = os.path.dirname(os.path.abspath(__file__))
    golden_file = os.path.join(output_dir, f"{dtype_str}_golden_fused_bias_leaky_relu.bin")
    
    if not os.path.exists(golden_file):
        print(f"Error: Golden file not found: {golden_file}")
        return False
    
    golden_data = np.fromfile(golden_file, dtype=dtype)
    
    # 读取kernel输出数据（假设输出文件名为output.bin）
    output_file = os.path.join(output_dir, f"{dtype_str}_output_fused_bias_leaky_relu.bin")
    
    if not os.path.exists(output_file):
        print(f"Error: Output file not found: {output_file}")
        return False
    
    output_data = np.fromfile(output_file, dtype=dtype)
    
    # 检查数据大小是否匹配
    if golden_data.size != output_data.size:
        print(f"Error: Data size mismatch. Golden: {golden_data.size}, Output: {output_data.size}")
        return False
    
    # 转换为float32进行比较（确保精度）
    golden_f32 = golden_data.astype(np.float32)
    output_f32 = output_data.astype(np.float32)
    
    # 计算相对误差
    # 对于float32，允许相对误差 < 1e-6
    # 对于float16，允许相对误差 < 1e-3
    if dtype_str == "float32":
        rtol = 1e-6
        atol = 1e-6
    else:  # float16
        rtol = 1e-3
        atol = 1e-3
    
    # 使用np.isclose进行比较
    is_close = np.isclose(output_f32, golden_f32, rtol=rtol, atol=atol)
    
    # 计算通过率
    pass_rate = np.sum(is_close) / is_close.size
    
    # 计算最大误差
    abs_diff = np.abs(output_f32 - golden_f32)
    max_abs_diff = np.max(abs_diff)
    
    # 对于非零值，计算相对误差
    nonzero_mask = golden_f32 != 0
    if np.any(nonzero_mask):
        rel_diff = abs_diff[nonzero_mask] / np.abs(golden_f32[nonzero_mask])
        max_rel_diff = np.max(rel_diff)
    else:
        max_rel_diff = 0.0
    
    print(f"Comparison results for {dtype_str}:")
    print(f"  Total elements: {total_elements}")
    print(f"  Pass rate: {pass_rate * 100:.2f}%")
    print(f"  Max absolute error: {max_abs_diff:.6e}")
    print(f"  Max relative error: {max_rel_diff:.6e}")
    print(f"  Tolerance: rtol={rtol}, atol={atol}")
    
    if pass_rate >= 0.99:  # 99%通过率视为成功
        print(f"  Result: PASS")
        return True
    else:
        print(f"  Result: FAIL")
        return False

if __name__ == "__main__":
    # 默认比较float32数据
    dtype = "float32"
    if len(sys.argv) > 1:
        dtype = sys.argv[1]
    
    shape = (32, 4, 4, 4)
    if len(sys.argv) > 2:
        shape = tuple(map(int, sys.argv[2:]))
    
    compare_data(dtype_str=dtype, shape=shape)