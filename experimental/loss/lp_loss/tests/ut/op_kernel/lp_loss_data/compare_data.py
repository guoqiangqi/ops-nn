#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
import numpy as np
import glob
import os

curr_dir = os.path.dirname(os.path.realpath(__file__))

def compare_data(golden_file_lists, output_file_lists, d_type):
    if d_type == "float16":
        np_dtype = np.float16
    elif d_type == "float32":
        np_dtype = np.float32
    else:
        raise ValueError("d_type must be float16 or float32")
    
    data_same = True
    for gold, out in zip(golden_file_lists, output_file_lists):
        tmp_out = np.fromfile(out, np_dtype)
        tmp_gold = np.fromfile(gold, np_dtype)
        
        # 允许一定误差
        diff_res = np.isclose(tmp_out, tmp_gold, rtol=1e-3, atol=1e-3, equal_nan=True)
        diff_idx = np.where(diff_res != True)[0]
        
        if len(diff_idx) == 0:
            print("PASSED!")
        else:
            print("FAILED!")
            for idx in diff_idx[:5]:
                print(f"index: {idx}, output: {tmp_out[idx]}, golden: {tmp_gold[idx]}")
            data_same = False
    return data_same

def get_file_lists(dtype):
    golden_file_lists = sorted(glob.glob(curr_dir + f"/{dtype}*golden*.bin"))
    output_file_lists = sorted(glob.glob(curr_dir + f"/{dtype}*output*.bin"))
    return golden_file_lists, output_file_lists

def process(d_type):
    golden_file_lists, output_file_lists = get_file_lists(d_type)
    if not golden_file_lists or not output_file_lists:
        print("Error: No binary files found.")
        return False
    result = compare_data(golden_file_lists, output_file_lists, d_type)
    print("compare result:", result)
    return result

if __name__ == '__main__':
    ret = process(sys.argv[1])
    exit(0 if ret else 1)