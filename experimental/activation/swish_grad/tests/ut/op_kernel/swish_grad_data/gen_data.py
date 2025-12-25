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
import os
import numpy as np
import re
import tensorflow as tf


def parse_str_to_shape_list(shape_str):
    shape_str = shape_str.strip('(').strip(')')
    shape_list = [int(x) for x in shape_str.split(",")]
    return np.array(shape_list)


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
    scale = np.float32(1.0)
    tmp_input_grad = tmp_input.reshape(shape).astype(np_type)
    tmp_input_x = tmp_input.reshape(shape).astype(np_type)
    tmp_input_y = tmp_input.reshape(shape).astype(np_type)
    compute_dtype = np.float32 if np_type != np.float32 else np_type
    grad_compute = tmp_input_grad.astype(compute_dtype)
    x_compute = tmp_input_x.astype(compute_dtype)
    tmp_golden = ((1.0 - (1.0 / (np.exp(scale * x_compute * (-1.0)) + 1.0))) * (scale * x_compute) + 1.0) * (1.0 / (np.exp(scale * x_compute * (-1.0)) + 1.0)) * grad_compute
    tmp_golden = tmp_golden.astype(np_type)
    tmp_input_grad.astype(np_type).tofile(f"{d_type}_input_grad_swish_grad.bin")
    tmp_input_x.astype(np_type).tofile(f"{d_type}_input_x_swish_grad.bin")
    tmp_input_y.astype(np_type).tofile(f"{d_type}_input_y_swish_grad.bin")
    tmp_golden.astype(np_type).tofile(f"{d_type}_golden_grad_x_swish_grad.bin")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Param num must be 3.")
        exit(1)
    # 清理bin文件
    os.system("rm -rf *.bin")
    gen_data_and_golden(sys.argv[1], sys.argv[2])



