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

# 数据类型映射
d_type_dict = {
    "float32": np.float32,
    "float16": np.float16,
}

def gen_data(dtype_str="float32", shape=(32, 4, 4, 4), scale=1.0, negative_slope=0.1):
    """
    生成fused_bias_leaky_relu测试数据和golden数据
    
    Args:
        dtype_str: 数据类型字符串
        shape: 张量shape
        scale: 缩放因子
        negative_slope: Leaky ReLU负斜率
    """
    dtype = d_type_dict[dtype_str]
    total_elements = np.prod(shape)
    
    # 生成输入数据（包含正负值以测试两个分支）
    # 生成-2到2之间的随机数，确保有正负值
    np.random.seed(42)  # 固定随机种子以保证可重复性
    tmp_input_x = np.random.uniform(-2.0, 2.0, shape).astype(dtype)
    tmp_input_bias = np.random.uniform(-1.0, 1.0, shape).astype(dtype)
    
    # 计算golden数据
    # 公式: temp = x + bias; y = (temp >= 0) ? temp * scale : temp * negative_slope * scale
    temp = tmp_input_x.astype(np.float32) + tmp_input_bias.astype(np.float32)
    tmp_golden = np.where(temp >= 0, 
                          temp * scale, 
                          temp * negative_slope * scale)
    tmp_golden = tmp_golden.astype(dtype)
    
    # 保存数据到二进制文件
    output_dir = os.path.dirname(os.path.abspath(__file__))
    
    x_file = os.path.join(output_dir, f"{dtype_str}_input_x_fused_bias_leaky_relu.bin")
    bias_file = os.path.join(output_dir, f"{dtype_str}_input_bias_fused_bias_leaky_relu.bin")
    golden_file = os.path.join(output_dir, f"{dtype_str}_golden_fused_bias_leaky_relu.bin")
    
    tmp_input_x.tofile(x_file)
    tmp_input_bias.tofile(bias_file)
    tmp_golden.tofile(golden_file)
    
    print(f"Generated test data for {dtype_str}:")
    print(f"  x shape: {shape}, dtype: {dtype_str}")
    print(f"  bias shape: {shape}, dtype: {dtype_str}")
    print(f"  golden shape: {shape}, dtype: {dtype_str}")
    print(f"  scale: {scale}, negative_slope: {negative_slope}")
    print(f"  Files saved to: {output_dir}")

if __name__ == "__main__":
    # 生成float32测试数据
    gen_data(dtype_str="float32", shape=(32, 4, 4, 4), scale=1.0, negative_slope=0.1)
    
    # 生成float16测试数据
    gen_data(dtype_str="float16", shape=(32, 4, 4, 4), scale=1.0, negative_slope=0.1)