#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
import os
import numpy as np

def parse_str_to_shape_list(shape_str):
    shape_str = shape_str.strip('(').strip(')')
    shape_list = [int(x) for x in shape_str.split(",")]
    return np.array(shape_list)

def gen_data_and_golden(shape_str, d_type="float32"):
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16
    }
    np_type = d_type_dict[d_type]
    shape = parse_str_to_shape_list(shape_str)
    size = np.prod(shape)
    
    # Generate random inputs
    input1 = np.random.uniform(-10, 10, size=size).reshape(shape).astype(np_type)
    input2 = np.random.uniform(-10, 10, size=size).reshape(shape).astype(np_type)
    
    # Calculate golden: |x - y|^p, p=1 default
    # Note: If reduction is enabled in kernel, this logic needs to change.
    # Based on tiling, we assume element-wise behavior for UT.
    golden = np.abs(input1 - input2)
    # golden = np.power(golden, 1) # p=1
    
    input1.tofile(f"{d_type}_input1_predict.bin")
    input2.tofile(f"{d_type}_input2_label.bin")
    golden.astype(np_type).tofile(f"{d_type}_golden_y.bin")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Param num must be 3.")
        exit(1)
    os.system("rm -rf *.bin")
    gen_data_and_golden(sys.argv[1], sys.argv[2])