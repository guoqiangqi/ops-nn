#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# This program is free software, you can redistribute it and/or modify it.
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
# BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
# the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import sys
import os
import numpy as np
import re
import tensorflow as tf


def parse_str_to_shape_list(shape_str):
    shape_str = shape_str.strip('(').strip(')')
    shape_list = [int(x) for x in shape_str.split(",")]
    return np.array(shape_list)

def sigmoid(x):
    
    # 记录原始数据类型
    original_dtype = x.dtype
    
    # 将输入上转型为 float64 以进行稳定和精确的计算
    x_64 = np.asarray(x, dtype=np.float64)
    
    # 使用 np.where 实现数值稳定的 Sigmoid 公式：
    # 当 x >= 0, 使用 1 / (1 + exp(-x))
    # 当 x < 0,  使用 exp(x) / (1 + exp(x))
    result_64 = np.where(
        x_64 >= 0,
        1 / (1 + np.exp(-x_64)),
        np.exp(x_64) / (1 + np.exp(x_64))
    )
    
    # 将计算结果转换回原始的数据类型并返回
    return result_64.astype(original_dtype)

def gen_data_and_golden(shape_str, d_type="float32"):
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
        "bfloat16": tf.bfloat16.as_numpy_dtype
    }
    np_type = d_type_dict[d_type]
    shape = parse_str_to_shape_list(shape_str)
    size = np.prod(shape)
    tmp_input = np.random.choice([0, 0.5, 1, 65504, np.nan, np.inf], size=size)
    tmp_input = tmp_input.reshape(shape).astype(np_type)
    tmp_golden = sigmoid(tmp_input)

    tmp_input.astype(np_type).tofile(f"{d_type}sigmoid.bin")
    tmp_golden.astype(np_type).tofile(f"{d_type}sigmoid.bin")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Param num must be 3.")
        exit(1)
    # 清理bin文件
    os.system("rm -rf *.bin")
    gen_data_and_golden(sys.argv[1], sys.argv[2])



