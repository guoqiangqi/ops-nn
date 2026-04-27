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
import tensorflow as tf

def parse_str_to_shape_list(shape_str):
    shape_str = shape_str.strip('(').strip(')')
    shape_list = [int(x) for x in shape_str.split(",")]
    return np.array(shape_list), shape_list

def gen_data_and_golden(grad_shape_str, output_shape_str, d_type="float32"):
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
        "bfloat16": tf.bfloat16.as_numpy_dtype
    }
    np_type = d_type_dict[d_type]
    grad_shape, _ = parse_str_to_shape_list(grad_shape_str)
    output_shape, _ = parse_str_to_shape_list(output_shape_str)
    
    size = np.prod(grad_shape)
    grad_input = np.random.uniform(-1, 1, size).reshape(grad_shape).astype(np_type)
    output_input = np.random.uniform(-3, 3, size).reshape(output_shape).astype(np_type)
    
    tf.compat.v1.disable_eager_execution()
    
    grad_placeholder = tf.compat.v1.placeholder(shape=grad_shape, dtype=np.float32)
    output_placeholder = tf.compat.v1.placeholder(shape=output_shape, dtype=np.float32)
    
    out = tf.nn.elu_grad(grad_placeholder, output_placeholder)
    
    feed_dict = {grad_placeholder: grad_input.astype(np.float32), 
                 output_placeholder: output_input.astype(np.float32)}
    init_op = tf.compat.v1.global_variables_initializer()
    
    with tf.compat.v1.Session() as sess:
        sess.run(init_op)
        y_golden = sess.run(out, feed_dict=feed_dict)
    
    tmp_golden = y_golden.astype(np_type)
    
    grad_input.astype(np_type).tofile(f"{d_type}_grad_input.bin")
    output_input.astype(np_type).tofile(f"{d_type}_output_input.bin")
    tmp_golden.astype(np_type).tofile(f"{d_type}_golden.bin")

if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Param num must be at least 4, actually is ", len(sys.argv))
        exit(1)
    
    os.system("rm -rf *.bin")
    gen_data_and_golden(sys.argv[1], sys.argv[2], sys.argv[3])