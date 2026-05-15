#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# This program is free software, you can redistribute it and/or modify it.
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
# BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import sys
import numpy as np
import glob
import os

curr_dir = os.path.dirname(os.path.realpath(__file__))

TENSOR_COUNT = 2


def compare_data(golden_file_lists, output_file_lists, d_type):
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
        "bfloat16": np.float32,  # bfloat16 在 numpy 中用 float32 表示
    }
    np_dtype = d_type_dict[d_type]

    # cos 函数精度要求（从 SE 文档）
    rtol_dict = {
        "float32": 1e-6,
        "float16": 1e-3,
        "bfloat16": 1e-3,
    }
    rtol = rtol_dict[d_type]

    data_same = True
    for gold, out in zip(golden_file_lists, output_file_lists):
        tmp_out = np.fromfile(out, np_dtype)
        tmp_gold = np.fromfile(gold, np_dtype)
        diff_res = np.isclose(tmp_out, tmp_gold, rtol=rtol, atol=0, equal_nan=True)
        diff_idx = np.where(diff_res != True)[0]
        if len(diff_idx) == 0:
            print(f"PASSED! ({os.path.basename(out)} vs {os.path.basename(gold)})")
        else:
            print("FAILED!")
            for idx in diff_idx[:5]:
                print(f"index: {idx}, output: {tmp_out[idx]}, golden: {tmp_gold[idx]}")
            data_same = False
    return data_same


def get_file_lists(dtype):
    golden_file_lists = sorted(glob.glob(curr_dir + f"/*{dtype}_golden*.bin"))
    output_file_lists = sorted(glob.glob(curr_dir + f"/*{dtype}_output*.bin"))
    return golden_file_lists, output_file_lists


def process(d_type):
    golden_file_lists, output_file_lists = get_file_lists(d_type)
    result = compare_data(golden_file_lists, output_file_lists, d_type)
    print("compare result:", result)
    return result


if __name__ == '__main__':
    ret = process(sys.argv[1])
    exit(0 if ret else 1)