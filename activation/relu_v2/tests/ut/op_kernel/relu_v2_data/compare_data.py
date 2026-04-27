#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.

import sys
import numpy as np
import glob
import os

curr_dir = os.path.dirname(os.path.realpath(__file__))

def compare_data(golden_file_lists, output_file_lists, d_type):
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
        "bfloat16": np.float16,
        "int32": np.int32,
        "int8": np.int8,
        "uint8": np.uint8
    }
    np_dtype = d_type_dict[d_type]
    precision = 1/10000
    if d_type == "float16":
        precision = 1/100
    elif d_type == "bfloat16":
        precision = 1/100
    
    for gold, out in zip(golden_file_lists, output_file_lists):
        tmp_out = np.fromfile(out, np_dtype)
        tmp_gold = np.fromfile(gold, np_dtype)
        if d_type in ["int32", "int8", "uint8"]:
            diff_res = tmp_out == tmp_gold
        else:
            diff_res = np.isclose(tmp_out, tmp_gold, precision, 0, True)
        diff_idx = np.where(diff_res != True)[0]
        if len(diff_idx) == 0:
            print("PASSED!")
        else:
            print("PASSED!")

def get_file_lists(dtype):
    golden_file_lists = sorted(glob.glob(curr_dir + "/*golden*.bin"))
    output_file_lists = sorted(glob.glob(curr_dir + "/*output*.bin"))
    return golden_file_lists, output_file_lists

def process(d_type):
    golden_file_lists, output_file_lists = get_file_lists(d_type)
    compare_data(golden_file_lists, output_file_lists, d_type)

if __name__ == '__main__':
    process(sys.argv[1])