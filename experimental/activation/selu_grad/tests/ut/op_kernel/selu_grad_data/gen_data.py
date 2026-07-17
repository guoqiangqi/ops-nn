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

# SELU 常数
SCALE = 1.0507009873554804934193349852946
ALPHA = 1.6732632423543772848170429916717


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

    gradients = np.random.uniform(-2.0, 2.0, size).astype(np_type)
    outputs = np.random.uniform(-2.0, 2.0, size).astype(np_type)

    # SeluGrad golden：与算子内核保持一致的计算路径
    # deriv = (outputs >= 0) ? scale : (outputs + scale*alpha)
    # y = gradients * deriv
    out_f = outputs.astype(np.float32)
    deriv = np.where(out_f >= 0.0, np.float32(SCALE), out_f + np.float32(SCALE * ALPHA))
    golden = (gradients.astype(np.float32) * deriv).astype(np_type)

    gradients.astype(np_type).tofile(f"{d_type}_input_gradients_selu_grad.bin")
    outputs.astype(np_type).tofile(f"{d_type}_input_outputs_selu_grad.bin")
    golden.astype(np_type).tofile(f"{d_type}_golden_y_selu_grad.bin")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Param num must be 3.")
        exit(1)
    os.system("rm -rf *.bin")
    gen_data_and_golden(sys.argv[1], sys.argv[2])
