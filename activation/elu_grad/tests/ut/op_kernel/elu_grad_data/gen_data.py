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
import os
import numpy as np
import argparse


def parse_str_to_shape_list(shape_str):
    shape_str = shape_str.strip('(').strip(')')
    shape_list = [int(x) for x in shape_str.split(",")]
    return np.array(shape_list), shape_list


def elu_grad_golden(grads, activations, alpha=1.0):
    calc_dtype = grads.dtype
    
    result = np.where(
        activations > 0,
        grads,
        grads * (activations + alpha)
    )
    return result


def gen_data_and_golden(grads_shape_str, activations_shape_str, d_type="float32", alpha=1.0):
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
        "bfloat16": np.float16
    }
    np_type = d_type_dict[d_type]
    grads_shape, _ = parse_str_to_shape_list(grads_shape_str)
    activations_shape, _ = parse_str_to_shape_list(activations_shape_str)
    
    size = np.prod(grads_shape)
    grads_input = np.random.uniform(-1, 1, size).reshape(grads_shape).astype(np_type)
    activations_input = np.random.uniform(-3, 3, size).reshape(activations_shape).astype(np_type)
    
    y_golden = elu_grad_golden(grads_input.astype(np.float32), activations_input.astype(np.float32), alpha)
    tmp_golden = y_golden.astype(np_type)
    
    grads_input.astype(np_type).tofile(f"{d_type}_grads_input.bin")
    activations_input.astype(np_type).tofile(f"{d_type}_activations_input.bin")
    tmp_golden.astype(np_type).tofile(f"{d_type}_golden.bin")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Generate ELU_GRAD test data')
    parser.add_argument('grads_shape', type=str, help='Grads shape string, e.g., "(2, 4)"')
    parser.add_argument('activations_shape', type=str, help='Activations shape string, e.g., "(2, 4)"')
    parser.add_argument('dtype', type=str, help='Data type, e.g., "float32"')
    parser.add_argument('--alpha', type=float, default=1.0, help='Alpha parameter for ELU')
    
    args = parser.parse_args()
    
    os.system("rm -rf *.bin")
    gen_data_and_golden(args.grads_shape, args.activations_shape, args.dtype, args.alpha)