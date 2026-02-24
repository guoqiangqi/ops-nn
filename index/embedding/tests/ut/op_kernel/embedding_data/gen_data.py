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
import numpy as np
import torch
import tensorflow.compat.v1 as tf


case_list = {
    "case1": {"params_shape": [7, 8], "indices_shape": [450], "y_shape": [450, 8]},
    "case2": {"params_shape": [2, 18], "indices_shape": [130], "y_shape": [130, 18]},
    "case3": {"params_shape": [11, 69], "indices_shape": [800], "y_shape": [800, 69]},
    "case4": {"params_shape": [12, 69], "indices_shape": [780], "y_shape": [780, 69]}
}


def gen_golden_data_simple(param, params_type, indices_type):

    tf.disable_v2_behavior()
    params = np.random.randint(0, 100, size=param["params_shape"]).astype(params_type)
    indices = np.random.randint(0, 1, size=param["indices_shape"]).astype(indices_type)
    axis = np.asarray(0)
    y_shape_data = param["y_shape"]
    params.tofile("params.bin")
    indices.tofile("indices.bin")
    np.array(y_shape_data).astype(params_type).tofile("y.bin")
    params_data = tf.constant(params, params_type)
    indices_data = tf.constant(indices, indices_type)
    gather_res = tf.gather(params_data, indices_data, axis=axis)

    with tf.Session() as sess:
        res = sess.run(gather_res)
        res.tofile("y_golden.bin")
    
DTYPE_MAP = {
    "float32": np.float32,
    "float16": np.float16,
    "int64": np.int64,
    "int32": np.int32,
    "int16": np.int16,
    "int8": np.int8,
    "bool": np.bool_
}

if __name__ == "__main__":
    case_name = sys.argv[1]
    params_dtype = sys.argv[2]
    indices_dtype = sys.argv[3]
    param = case_list.get(case_name)
    params_type = DTYPE_MAP.get(params_dtype)
    indices_type = DTYPE_MAP.get(indices_dtype)
    print("[case_name]: ", case_name, "[params_type]: ", params_type, "[indices_type]: ", indices_type)
    print("param:", param)
    gen_golden_data_simple(param, params_type, indices_type)