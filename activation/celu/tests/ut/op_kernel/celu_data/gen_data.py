#!/usr/bin/env python3
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
import sys

import numpy as np
import torch


def gen_golden_data_simple(shape_str, alpha1, alpha2, alpha3, dtype, pattern="random"):
    dtype_dict = {
        "float32": np.float32,
        "float16": np.float16,
    }
    np_dtype = dtype_dict[dtype]

    if shape_str in {"()", "", "scalar"}:
        shape = ()
    else:
        shape_list = [int(x) for x in shape_str.strip("(").strip(")").split(",")]
        shape = tuple(shape_list)

    if pattern == "special":
        special_values = np.array(
            [0.0, -0.0, 1.0, -1.0, np.inf, -np.inf, np.nan, 87.0, -87.0],
            dtype=np.float32,
        )
        if shape == ():
            data_x = np.array(special_values[0], dtype=np_dtype)
        elif np.prod(shape) == 0:
            data_x = np.empty(shape, dtype=np_dtype)
        else:
            data_x = np.resize(special_values, shape).astype(np_dtype)
    else:
        data_x = np.random.uniform(-2, 2, shape).astype(np_dtype)

    tensor_x = torch.tensor(data_x.astype(np.float32), dtype=torch.float32)
    golden_neg = torch.where(
        tensor_x >= 0,
        float(alpha3) * tensor_x,
        float(alpha1) * (torch.exp(tensor_x / float(alpha2)) - 1),
    )
    golden = golden_neg.numpy().astype(np_dtype)

    data_x.tofile("./input_x.bin")
    golden.tofile("./golden.bin")


if __name__ == "__main__":
    if len(sys.argv) not in (6, 7):
        print(
            "Usage: python gen_data.py <shape> <alpha1> <alpha2> <alpha3> <dtype> [pattern]"
        )
        print("Example: python gen_data.py '(128, 64)' 1.0 1.0 1.0 float32 special")
        exit(1)
    pattern = sys.argv[6] if len(sys.argv) == 7 else "random"
    gen_golden_data_simple(
        sys.argv[1],
        float(sys.argv[2]),
        float(sys.argv[3]),
        float(sys.argv[4]),
        sys.argv[5],
        pattern,
    )
