#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# ----------------------------------------------------------------------------

import sys
import numpy as np
import glob
import os

curr_dir = os.path.dirname(os.path.realpath(__file__))

def _bf16_to_float32(arr_u16: np.ndarray) -> np.ndarray:
    u32 = arr_u16.astype(np.uint32) << 16
    return u32.view(np.float32)

def compare_data(golden_file, output_file, d_type):
    try:
        if d_type == "float16":
            tmp_gold = np.fromfile(golden_file, np.float16)
            tmp_out = np.fromfile(output_file, np.float16)
        elif d_type == "float32":
            tmp_gold = np.fromfile(golden_file, np.float32)
            tmp_out = np.fromfile(output_file, np.float32)
        elif d_type == "bfloat16":
            tmp_gold = _bf16_to_float32(np.fromfile(golden_file, np.uint16))
            tmp_out = _bf16_to_float32(np.fromfile(output_file, np.uint16))
        else:
            print("Unsupported dtype")
            return False
    except FileNotFoundError:
        print("File not found!")
        return False

    # 精度要求: float32 1e-4, float16/bfloat16 1e-3
    atol = 1e-4 if d_type == "float32" else 1e-3
    rtol = 1e-4 if d_type == "float32" else 1e-3
    
    diff_res = np.isclose(tmp_out, tmp_gold, rtol, atol, equal_nan=True)
    
    if np.all(diff_res):
        print("PASSED!")
        return True
    else:
        print("FAILED!")
        diff_idx = np.where(diff_res == False)[0]
        for i in range(min(5, len(diff_idx))):
            idx = diff_idx[i]
            print(f"index: {idx}, output: {tmp_out[idx]}, golden: {tmp_gold[idx]}")
        return False

if __name__ == '__main__':
    # usage: compare_data.py <dtype>
    d_type = sys.argv[1]
    
    # 查找文件
    golden_files = glob.glob(os.path.join(curr_dir, "*output_golden.bin"))
    output_files = glob.glob(os.path.join(curr_dir, "*output_kernel.bin")) # Kernel 输出名为 output_kernel
    
    if not golden_files or not output_files:
        print("No binary files found.")
        exit(1)

    ret = compare_data(golden_files[0], output_files[0], d_type)
    exit(0 if ret else 1)