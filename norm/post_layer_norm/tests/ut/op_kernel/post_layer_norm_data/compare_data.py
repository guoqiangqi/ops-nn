#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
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
import glob
import os

curr_dir = os.path.dirname(os.path.realpath(__file__))


def compare_data(golden_file_lists, output_file_lists, d_type, rtol=1e-3, atol=1e-8):
    d_type_dict = {"float32": np.float32, "float16": np.float16}
    np_dtype = d_type_dict[d_type]

    data_same = True
    for gold, out in zip(golden_file_lists, output_file_lists):
        tmp_out = np.fromfile(out, np_dtype)
        tmp_gold = np.fromfile(gold, np_dtype)
        # post_layer_norm 容差策略：fast 模式（常规 numCol）默认 rtol=1e-3 / atol=1e-8；
        # slice 模式（大 numCol 分段归约误差累积）放宽为 rtol=2e-2 / atol=2e-2，
        # 由 test_post_layer_norm.cpp 按用例传入
        diff_res = np.isclose(tmp_out, tmp_gold, rtol=rtol, atol=atol, equal_nan=True)
        diff_idx = np.where(~diff_res)[0]
        if len(diff_idx) == 0:
            print("PASSED!")
        else:
            print("FAILED!")
            for idx in diff_idx[:5]:
                print(f"index: {idx}, output: {tmp_out[idx]}, golden: {tmp_gold[idx]}")
            data_same = False
    return data_same


def get_file_lists(dtype):
    golden_file_lists = sorted(glob.glob(curr_dir + "/*golden*.bin"))
    output_file_lists = sorted(glob.glob(curr_dir + "/*output*.bin"))
    return golden_file_lists, output_file_lists


def process(d_type, rtol=1e-3, atol=1e-8):
    golden_file_lists, output_file_lists = get_file_lists(d_type)
    result = compare_data(golden_file_lists, output_file_lists, d_type, rtol, atol)
    print("compare result:", result)
    return result


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: compare_data.py <d_type> [rtol] [atol]")
        exit(1)
    rtol_arg = float(sys.argv[2]) if len(sys.argv) > 2 else 1e-3
    atol_arg = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-8
    ret = process(sys.argv[1], rtol_arg, atol_arg)
    exit(0 if ret else 1)
