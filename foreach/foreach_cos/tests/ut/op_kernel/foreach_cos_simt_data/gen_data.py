#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# This program is free software, you can redistribute it and/or modify it.
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
# BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import sys
import os
import numpy as np


# Tensor shapes for the test (matching test_foreach_cos.cpp)
TENSOR_SHAPES = [
    (4, 4),   # 16 elements
    (2, 3),   # 6 elements
]


def gen_data_and_golden(d_type="float32"):
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
        "bfloat16": np.float32,  # bfloat16 在 numpy 中用 float32 表示
    }
    np_type = d_type_dict[d_type]

    for i, shape in enumerate(TENSOR_SHAPES):
        size = int(np.prod(shape))
        # Generate test input data (弧度值用于 cos 计算)
        # 使用 -π 到 π 范围内的随机值
        tmp_input = np.random.uniform(-np.pi, np.pi, size).reshape(shape).astype(np_type)

        # Golden: y = cos(x) (余弦函数)
        tmp_golden = np.cos(tmp_input)

        tmp_input.astype(np_type).tofile(f"{d_type}_input_{i}_foreach_cos.bin")
        tmp_golden.astype(np_type).tofile(f"{d_type}_golden_{i}_foreach_cos.bin")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Param num must be 2. Usage: gen_data.py <dtype>")
        exit(1)
    # Clean up old bin files
    os.system("rm -rf *.bin")
    gen_data_and_golden(sys.argv[1])