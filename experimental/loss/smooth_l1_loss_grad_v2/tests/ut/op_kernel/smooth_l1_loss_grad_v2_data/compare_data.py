#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import sys
import numpy as np
import os

curr_dir = os.path.dirname(os.path.realpath(__file__))

def compare_data(d_type):
    golden_file = os.path.join(curr_dir, f"{d_type}_golden_t_gradient.bin")
    output_file = os.path.join(curr_dir, f"{d_type}_output_t_gradient.bin")

    if not os.path.exists(golden_file) or not os.path.exists(output_file):
        print("Golden or output file not found!")
        return False

    if d_type == "bfloat16":
        golden = np.fromfile(golden_file, np.uint16)
        output = np.fromfile(output_file, np.uint16)
        golden = (golden.astype(np.uint32) << 16).view(np.float32)
        output = (output.astype(np.uint32) << 16).view(np.float32)
    else:
        np_dtype = np.float16 if d_type == "float16" else np.float32
        golden = np.fromfile(golden_file, np_dtype)
        output = np.fromfile(output_file, np_dtype)

    if golden.shape != output.shape:
        print("Shape mismatch!")
        return False

    if d_type == "float32":
        rtol, atol = 1e-5, 1e-6
    else:
        rtol, atol = 1e-2, 1e-3

    diff_res = np.isclose(output, golden, rtol=rtol, atol=atol, equal_nan=True)
    diff_idx = np.where(~diff_res)[0]

    if len(diff_idx) == 0:
        print("PASSED!")
        return True
    else:
        print("FAILED!")
        for idx in diff_idx[:5]:
            print(f"index: {idx}, output: {output[idx]}, golden: {golden[idx]}")
        return False

if __name__ == '__main__':
    if len(sys.argv) != 2:
        print("Usage: python3 compare_data.py float16|float32|bfloat16")
        exit(1)
    ret = compare_data(sys.argv[1])
    print("compare result:", ret)
    exit(0 if ret else 1)