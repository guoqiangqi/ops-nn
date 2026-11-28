#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# This program is free software, you can redistribute it and/or modify.
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
import sys

import numpy as np


def calculate_golden_data(data_x, alpha1, alpha2, alpha3):
    data_x_float64 = np.asarray(data_x, dtype=np.float64)
    golden = np.where(
        data_x_float64 >= 0,
        float(alpha3) * data_x_float64,
        float(alpha1) * np.expm1(data_x_float64 / float(alpha2)),
    )
    return golden.astype(np.asarray(data_x).dtype)


def gen_golden_data_simple(shape_str, alpha1, alpha2, alpha3, dtype):
    dtype_dict = {
        "float32": np.float32,
        "float16": np.float16,
    }
    np_dtype = dtype_dict[dtype]

    shape_list = [int(x) for x in shape_str.strip("(").strip(")").split(",")]
    shape = tuple(shape_list)

    data_x = np.random.uniform(-2, 2, shape).astype(np_dtype)

    golden = calculate_golden_data(data_x, alpha1, alpha2, alpha3).astype(np_dtype)

    data_x.tofile("./input_x.bin")
    golden.tofile("./golden.bin")


if __name__ == "__main__":
    if len(sys.argv) != 6:
        print("Usage: python gen_data.py <shape> <alpha1> <alpha2> <alpha3> <dtype>")
        print("Example: python gen_data.py '(128, 64)' 1.0 1.0 1.0 float32")
        exit(1)
    gen_golden_data_simple(
        sys.argv[1],
        float(sys.argv[2]),
        float(sys.argv[3]),
        float(sys.argv[4]),
        sys.argv[5],
    )
