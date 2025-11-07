# This program is free software, you can redistribute it and/or modify.
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

#!/usr/bin/python3
import sys
import os
import numpy as np
import re
import torch
import tensorflow as tf


def parse_str_to_shape_list(shape_str):
    shape_str = shape_str.strip('(').strip(')')
    shape_list = [int(x) for x in shape_str.split(",")]
    return np.array(shape_list), shape_list

def gen_data_and_golden(input_shape_str, output_size_str, d_type="float32"):
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
        "bfloat16_t": tf.bfloat16.as_numpy_dtype
    }
    np_type = d_type_dict[d_type]
    input_shape, _ = parse_str_to_shape_list(input_shape_str)
    _, output_size = parse_str_to_shape_list(output_size_str)

    size = np.prod(input_shape)
    # 生成 sigmoid 输出值 (0, 1) 范围内的随机数
    tmp_y = np.random.uniform(0.1, 0.9, size).reshape(input_shape).astype(np_type)
    # 生成梯度输出
    tmp_grad_output = np.random.random(size).reshape(input_shape).astype(np_type)

    y_tensor = torch.tensor(tmp_y.astype(np.float32), dtype=torch.float32, requires_grad=True)
    grad_output_tensor = torch.tensor(tmp_grad_output.astype(np.float32), dtype=torch.float32)

    # SigmoidGrad 的计算逻辑: grad_input = grad_output * y * (1 - y)
    # 使用 PyTorch 自动微分验证
    # 假设 x = sigmoid^(-1)(y)，则 sigmoid(x) = y
    # sigmoid_grad = grad_output * y * (1 - y)
    grad_input = grad_output_tensor * y_tensor * (1 - y_tensor)
    
    tmp_golden = np.array(grad_input.detach()).astype(np_type)

    # 保存输入和输出文件
    # x: sigmoid 的输出 (y)
    # y: 梯度输出 (grad_output)
    # z: 梯度输入 (grad_input) - golden
    tmp_y.astype(np_type).tofile(f"{d_type}_input_sigmoid_grad_x.bin")
    tmp_grad_output.astype(np_type).tofile(f"{d_type}_input_sigmoid_grad_y.bin")
    tmp_golden.astype(np_type).tofile(f"{d_type}_golden_sigmoid_grad.bin")

if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Param num must be 4, actually is ", len(sys.argv))
        exit(1)
    # 清理bin文件
    os.system("rm -rf *.bin")
    gen_data_and_golden(sys.argv[1], sys.argv[2], sys.argv[3])