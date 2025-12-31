#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import numpy as np
from gendata import load_case_by_index
import csv
import ast
import sys
import tensorflow as tf
import toolss

npy_dtype_map = {
    "float16": np.float16,
    "float": np.float32,
    "bfloat16": tf.bfloat16.as_numpy_dtype
}

def load_fp16_bin_as_fp32(bin_path):
    data_fp16 = np.fromfile(bin_path, dtype=np.float16)
    data_fp32 = data_fp16.astype(np.float32)
    return data_fp32


def load_fp32_bin(bin_path):
    data_fp32 = np.fromfile(bin_path, dtype=np.float32)
    return data_fp32


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(1)
    csv_path = sys.argv[1]
    line_idx = int(sys.argv[2])
    (   
        in_dtype,
        input_shape,
        weight_shape,
        bias_shape,
        dilation,
        stride,
        padding,
        groups,
        input_np,
        weight_np,
        bias_np,
    ) = load_case_by_index(csv_path, line_idx)
    output_path = "output/result.bin"
    golden_path = "output/golden.bin"
    if in_dtype == "bfloat16":
        golden_np = np.fromfile(golden_path, dtype=tf.bfloat16.as_numpy_dtype).astype(np.float32)
        result_np = np.fromfile(output_path, dtype=tf.bfloat16.as_numpy_dtype).astype(np.float32)
    else:
        golden_np = np.fromfile(golden_path, dtype=npy_dtype_map[in_dtype])
        result_np = np.fromfile(output_path, dtype=npy_dtype_map[in_dtype])
    result_pass, _ = toolss.dataCompare(result_np, golden_np, 0.001, 0.001)
