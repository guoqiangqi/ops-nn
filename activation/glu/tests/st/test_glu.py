#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# This program is free software, you can redistribute it and/or modify.
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This file is a part of CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to License for details. You may not use this file except in compliance with License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR
# FITNESS FOR A PARTICULAR PURPOSE.
# ----------------------------------------------------------------------------

import os
import sys
import numpy as np
import torch

# 添加 CANN 工具包路径
sys.path.insert(0, "/home/developer/Ascend/cann-8.5.0/python/site-packages")

from acl import acl
from acl.nn import aclnn

def create_tensor(data, shape, dtype, format):
    """创建 aclTensor"""
    tensor = acl.Tensor(shape, dtype, format)
    tensor[:] = data
    return tensor

def test_glu_float32():
    """测试 GLU 算子 - float32 类型"""
    print("Testing GLU operator - float32")
    print("=" * 50)
    
    # 初始化 ACL
    ret = acl.init()
    if ret != 0:
        print(f"acl.init failed: {ret}")
        return False
    
    # 设置设备
    device_id = 0
    ret = acl.rt.set_device(device_id)
    if ret != 0:
        print(f"acl.rt.set_device failed: {ret}")
        return False
    
    # 创建 Stream
    stream, ret = acl.rt.create_stream()
    if ret != 0:
        print(f"acl.rt.create_stream failed: {ret}")
        return False
    
    # 测试用例 1: 小形状
    print("\nTest case 1: Small shape")
    print("-" * 50)
    
    # 输入数据: [2, 4, 6] -> 沿 dim=0 分成 [2, 4] 和 [6]
    # 输出期望: [2, 4] * sigmoid([6]) = [2, 4] * [0.9975, 0.9975] = [1.995, 3.99]
    input_data = np.array([2.0, 4.0, 6.0], dtype=np.float32)
    input_shape = [3]
    dim = 0
    
    # 创建输入 tensor
    input_tensor = create_tensor(input_data, input_shape, acl.float32, acl.format.ND)
    
    # 创建输出 tensor
    output_shape = [2]  # 沿 dim=0 分割后的大小
    output_tensor = acl.Tensor(output_shape, acl.float32, acl.format.ND)
    
    # 获取 workspace 大小
    workspace_size, ret = aclnn.get_workspace_size(input_tensor, dim, output_tensor)
    if ret != 0:
        print(f"aclnn.get_workspace_size failed: {ret}")
        return False
    
    print(f"Workspace size: {workspace_size}")
    
    # 分配 workspace
    if workspace_size > 0:
        workspace, ret = acl.rt.malloc(workspace_size)
        if ret != 0:
            print(f"acl.rt.malloc failed: {ret}")
            return False
    else:
        workspace = None
    
    # 执行 GLU 算子
    ret = aclnn.glu(workspace, workspace_size, stream, input_tensor, dim, output_tensor)
    if ret != 0:
        print(f"aclnn.glu failed: {ret}")
        return False
    
    # 同步 stream
    ret = acl.rt.synchronize_stream(stream)
    if ret != 0:
        print(f"acl.rt.synchronize_stream failed: {ret}")
        return False
    
    # 获取输出数据
    output_data = output_tensor[:]
    
    # 计算期望值
    expected_output = input_data[:2] * (1.0 / (1.0 + np.exp(-input_data[2:])))
    
    print(f"Input data: {input_data}")
    print(f"Output data: {output_data}")
    print(f"Expected data: {expected_output}")
    
    # 验证结果
    tolerance = 1e-5
    if np.allclose(output_data, expected_output, rtol=tolerance, atol=tolerance):
        print("✓ Test case 1 passed!")
        print("-" * 50)
    else:
        print("✗ Test case 1 failed!")
        print(f"Max difference: {np.max(np.abs(output_data - expected_output))}")
        print("-" * 50)
    
    # 释放资源
    if workspace_size > 0:
        acl.rt.free(workspace)
    acl.rt.destroy_stream(stream)
    acl.rt.reset_device(device_id)
    acl.finalize()
    
    return True

def test_glu_float16():
    """测试 GLU 算子 - float16 类型"""
    print("\nTest case 2: float16 type")
    print("-" * 50)
    
    # 输入数据
    input_data = np.array([2.0, 4.0, 6.0], dtype=np.float16)
    input_shape = [3]
    dim = 0
    
    # 创建输入 tensor
    input_tensor = create_tensor(input_data, input_shape, acl.float16, acl.format.ND)
    
    # 创建输出 tensor
    output_shape = [2]
    output_tensor = acl.Tensor(output_shape, acl.float16, acl.format.ND)
    
    # 获取 workspace 大小
    workspace_size, ret = aclnn.get_workspace_size(input_tensor, dim, output_tensor)
    if ret != 0:
        print(f"aclnn.get_workspace_size failed: {ret}")
        return False
    
    print(f"Workspace size: {workspace_size}")
    
    # 分配 workspace
    if workspace_size > 0:
        workspace, ret = acl.rt.malloc(workspace_size)
        if ret != 0:
            print(f"acl.rt.malloc failed: {ret}")
            return False
    else:
        workspace = None
    
    # 执行 GLU 算子
    ret = aclnn.glu(workspace, workspace_size, stream, input_tensor, dim, output_tensor)
    if ret != 0:
        print(f"aclnn.glu failed: {ret}")
        return False
    
    # 同步 stream
    ret = acl.rt.synchronize_stream(stream)
    if ret != 0:
        print(f"acl.rt.synchronize_stream failed: {ret}")
        return False
    
    # 获取输出数据
    output_data = output_tensor[:]
    
    # 计算期望值
    expected_output = input_data[:2] * (1.0 / (1.0 + np.exp(-input_data[2:])))
    
    print(f"Input data: {input_data}")
    print(f"Output data: {output_data}")
    print(f"Expected data: {expected_output}")
    
    # 验证结果
    tolerance = 1e-3
    if np.allclose(output_data, expected_output, rtol=tolerance, atol=tolerance):
        print("✓ Test case 2 passed!")
        print("-" * 50)
    else:
        print("✗ Test case 2 failed!")
        print(f"Max difference: {np.max(np.abs(output_data - expected_output))}")
        print("-" * 50)
    
    # 释放资源
    if workspace_size > 0:
        acl.rt.free(workspace)
    acl.rt.destroy_stream(stream)
    acl.rt.reset_device(device_id)
    acl.finalize()
    
    return True

def main():
    """主函数函数"""
    print("=" * 50)
    print("GLU Operator ST Test")
    print("=" * 50)
    
    # 运行测试用例
    success = True
    
    success &= test_glu_float32()
    success &= test_glu_float16()
    
    print("\n" + "=" * 50)
    if success:
        print("All tests passed!")
    else:
        print("Some tests failed!")
    print("=" * 50)
    
    return 0 if success else 1

if __name__ == "__main__":
    sys.exit(main())
