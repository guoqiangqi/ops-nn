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
        "int32": np.int32,
        "int8": np.int8,
        "uint8": np.uint8,
        "bfloat16": tf.bfloat16.as_numpy_dtype
    }
    np_type = d_type_dict[d_type]
    shape = parse_str_to_shape_list(shape_str)
    size = np.prod(shape)
    tmp_input = np.random.choice([0, 0.5, 1, 65504, np.nan, np.inf], size=size)

    tmp_input_gradients = tmp_input.reshape(shape).astype(np_type)
    tmp_input_features = tmp_input.reshape(shape).astype(np_type)

    if np_type == np.float16 or np_type==np.float32:
        mask = (features <= 0).astype(int)
        golden = np.where(mask == 1, 0, tmp_input_gradients)
    else:
        tmp_input_gradients = tmp_input_gradients.astype(np.float32) if ((np_type != np.float32 and np_type != np.float16) and np_type != np.int32) and (np_type != np.int8 or np_type != np.uint8) else tmp_input_gradients
        tmp_input_gradients = tmp_input_gradients.astype(np.float16) if np_type == np.int8 or np_type == np.uint8 else tmp_input_gradients
        tmp_input_features = tmp_input_features.astype(np.float32) if ((np_type != np.float32 and np_type != np.float16) and np_type != np.int32) and (np_type != np.int8 or np_type != np.uint8) else tmp_input_features
        tmp_input_features = tmp_input_features.astype(np.float16) if np_type == np.int8 or np_type == np.uint8 else tmp_input_features
        comdtype = tmp_input_gradients.np_type
        if comdtype == np.float32:
            help_min = np.float32(2**(-126))
            help_rec_one = np.float32(2**38)
            help_rec_sec = np.float32(2**44)
            zero = np.float32(0)
        if comdtype == np.float16:
            help_min = np.float16(2**(-24))
            help_rec_one = np.float16(2**12)
            help_rec_sec = help_rec_one
            zero = np.float16(0)
        if comdtype == np.int32:
            help_min = np.int32(1)
            help_rec_one = help_min
            help_rec_sec = help_min
            zero = np.int32(0)
        golden = np.minimum(features, help_min)
        golden = np.maximum(golden, zero)
        golden = golden * help_rec_one
        golden = golden * help_rec_sec if comdtype == np.float32 else golden
        golden = golden * help_rec_sec * tmp_input_gradients
    
    tmp_golden = golden.astype(np_type)

    tmp_input_gradients.astype(np_type).tofile(f"{d_type}_input_gradients_relu_grad.bin")
    tmp_input_features.astype(np_type).tofile(f"{d_type}_input_features_relu_grad.bin")
    tmp_golden.astype(np_type).tofile(f"{d_type}_golden_backprops_relu_grad.bin")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Param num must be 3.")
        exit(1)
    # 清理bin文件
    os.system("rm -rf *.bin")
    gen_data_and_golden(sys.argv[1], sys.argv[2])



