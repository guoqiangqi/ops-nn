#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import sys
import os
import numpy as np

LAMBD = 0.5


def parse_str_to_shape_list(shape_str):
    shape_str = shape_str.strip('(').strip(')').rstrip(',')
    shape_list = [int(x) for x in shape_str.split(",") if x.strip() != ""]
    return np.array(shape_list)


def gen_data_and_golden(shape_str, d_type="float32"):
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
    }
    np_type = d_type_dict[d_type]
    shape = parse_str_to_shape_list(shape_str)
    size = int(np.prod(shape))

    input_grad = np.random.uniform(-2.0, 2.0, size).astype(np_type)
    input_x = np.random.uniform(-1.0, 1.0, size).astype(np_type)

    # SoftshrinkGrad golden：与算子内核保持一致的计算路径
    # output_y = (|input_x| > lambd) ? input_grad : 0
    mask = np.abs(input_x.astype(np.float32)) > LAMBD
    golden = np.where(mask, input_grad.astype(np.float32), 0.0).astype(np_type)

    input_grad.astype(np_type).tofile(f"{d_type}_input_grad_soft_shrink_grad.bin")
    input_x.astype(np_type).tofile(f"{d_type}_input_x_soft_shrink_grad.bin")
    golden.astype(np_type).tofile(f"{d_type}_golden_y_soft_shrink_grad.bin")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Param num must be 3.")
        exit(1)
    os.system("rm -rf *.bin")
    gen_data_and_golden(sys.argv[1], sys.argv[2])
