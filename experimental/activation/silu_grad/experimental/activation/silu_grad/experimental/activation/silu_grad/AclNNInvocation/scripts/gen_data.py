#!/usr/bin/python3
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

import numpy as np


def gen_golden_data_simple():
    # 生成两个输入：dy（梯度）和 x（原始输入）
    shape = [2048, 2048]
    
    # 生成dy输入（梯度）
    input_dy = np.random.uniform(-10, 10, shape).astype(np.float16)
    
    # 生成x输入（原始输入）
    input_x = np.random.uniform(-10, 10, shape).astype(np.float16)
    
    # 计算silu梯度: dx = dy * sigmoid(x) * (1 + x * (1 - sigmoid(x)))
    # 为了精度，使用float32计算
    x_f32 = input_x.astype(np.float32)
    dy_f32 = input_dy.astype(np.float32)
    
    # 计算sigmoid(x)
    sigmoid_x = 1.0 / (1.0 + np.exp(-x_f32))
    
    # 计算梯度
    one_minus_sigmoid = 1.0 - sigmoid_x
    x_mul_one_minus = x_f32 * one_minus_sigmoid
    one_plus_x_mul = 1.0 + x_mul_one_minus
    sigmoid_mul = sigmoid_x * one_plus_x_mul
    golden = dy_f32 * sigmoid_mul
    
    # 转换回float16
    golden = golden.astype(np.float16)
    
    # 保存文件
    input_dy.tofile("./input/input_dy.bin")
    input_x.tofile("./input/input_x.bin")
    golden.tofile("./output/golden.bin")

if __name__ == "__main__":
    gen_golden_data_simple()