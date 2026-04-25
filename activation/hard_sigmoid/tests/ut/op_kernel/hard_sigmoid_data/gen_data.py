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
import re


def parse_str_to_shape_list(shape_str):
    shape_str = shape_str.strip('(').strip(')')
    shape_list = [int(x) for x in shape_str.split(",")]
    return np.array(shape_list)


def hard_sigmoid(x, alpha=1.0/6.0, beta=0.5):
    """Golden implementation: y = clamp(x * alpha + beta, 0, 1)"""
    return np.clip(x * alpha + beta, 0.0, 1.0)


def gen_data_and_golden(shape_str, d_type="float32"):
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
        "bfloat16": None,  # numpy doesn't natively support bfloat16
        "int32": np.int32
    }
    np_type = d_type_dict[d_type]
    shape = parse_str_to_shape_list(shape_str)
    size = np.prod(shape)

    # Generate diverse test data including boundary values
    tmp_input = np.random.uniform(-6, 6, size=size).astype(np.float32)
    # Add some special values
    if size > 10:
        tmp_input[0] = -3.0   # boundary: should output 0
        tmp_input[1] = 3.0    # boundary: should output 1
        tmp_input[2] = 0.0    # zero point
        tmp_input[3] = -4.0   # below range
        tmp_input[4] = 4.0    # above range
        tmp_input[5] = -3.001 # just below boundary
        tmp_input[6] = 2.999  # just below boundary
    tmp_input = tmp_input.reshape(shape)

    # Compute golden
    golden = hard_sigmoid(tmp_input)

    # Convert to target dtype
    if d_type == "bfloat16":
        # For bfloat16, store as float32 since numpy doesn't support bfloat16 natively
        tmp_input_bf16 = tmp_input.astype(np.float32)
        golden_bf16 = golden.astype(np.float32)
        tmp_input_bf16.tofile(f"{d_type}_input_hard_sigmoid.bin")
        golden_bf16.tofile(f"{d_type}_golden_hard_sigmoid.bin")
    elif d_type == "int32":
        # int32 input -> float32 output
        tmp_input_int = tmp_input.astype(np.int32)
        golden_float = golden.astype(np.float32)
        tmp_input_int.tofile(f"{d_type}_input_hard_sigmoid.bin")
        golden_float.tofile(f"{d_type}_golden_hard_sigmoid.bin")
    else:
        tmp_input_type = tmp_input.astype(np_type)
        golden_type = golden.astype(np_type)
        tmp_input_type.tofile(f"{d_type}_input_hard_sigmoid.bin")
        golden_type.tofile(f"{d_type}_golden_hard_sigmoid.bin")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Param num must be 3.")
        exit(1)
    # 清理bin文件
    os.system("rm -rf *.bin")
    gen_data_and_golden(sys.argv[1], sys.argv[2])
