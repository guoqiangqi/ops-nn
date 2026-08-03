# This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
# and is contributed to the CANN Open Software.

# Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).
# All Rights Reserved.

# Authors (accounts):
# - Pei Haobo<@xiaopei-1>
# - Su Tonghua <@sutonghua>

# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


import sys
import os
import numpy as np


def parse_str_to_shape_list(shape_str):
    shape_str = shape_str.strip("(").strip(")")
    shape_list = [int(x) for x in shape_str.split(",")]
    return np.array(shape_list)


def squared_relu_golden(x):
    """纯 numpy 实现 squared_relu golden 计算： y = relu(x)^2 = (max(x,0))^2"""
    relu_x = np.maximum(x, 0.0)
    return relu_x * relu_x


def gen_data_and_golden(shape_str, d_type="float32"):
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
    }
    np_type = d_type_dict[d_type]
    shape = parse_str_to_shape_list(shape_str)
    size = np.prod(shape)

    # 生成随机测试数据（含边界值、特殊值）
    val_pool = [-2.0, -0.5, 0.0, 0.5, 1.0, 2.0]
    tmp_x = np.random.choice(val_pool, size=size).reshape(shape)

    # golden 在 float32 下计算，再截断回目标 dtype
    tmp_x = tmp_x.astype(np_type)
    golden = squared_relu_golden(tmp_x.astype(np.float32)).astype(np_type)

    tmp_x.tofile(f"{d_type}_x_t_squared_relu.bin")
    golden.tofile(f"{d_type}_golden_t_squared_relu.bin")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: gen_data.py <shape_str> <d_type>")
        exit(1)
    # 清理旧 bin 文件
    os.system("rm -rf *.bin")
    gen_data_and_golden(sys.argv[1], sys.argv[2])
